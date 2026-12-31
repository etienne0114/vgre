# Test CMakeLists.txt
# Unit tests and integration tests for VGRE

# Tests check results with assert(). Release-type configurations add -DNDEBUG /
# /DNDEBUG, which would compile every check out and let a broken build "pass".
# Strip it for every target defined in this directory (the libraries under test
# keep their release flags).
foreach(_vgre_cfg RELEASE RELWITHDEBINFO MINSIZEREL)
    foreach(_vgre_lang C CXX)
        string(REGEX REPLACE "(^| )[/-]DNDEBUG( |$)" " "
               CMAKE_${_vgre_lang}_FLAGS_${_vgre_cfg} "${CMAKE_${_vgre_lang}_FLAGS_${_vgre_cfg}}")
    endforeach()
endforeach()

vgre_test_library_path_env(VGRE_TEST_LIB_ENV)

# ── Pre-test cleanup fixture ─────────────────────────────────────────────────
# Cleans stale OpenMP (libomp) KMP registration files left by killed processes.
# Linux: /dev/shm; macOS: TMPDIR (libomp registers under the temp dir). Windows
# has no libomp path here at all (VGRE_ENABLE_OPENMP=OFF / no libomp package —
# see the in-tree work-stealing thread pool used instead), and no bash on PATH
# by default, so `bash -c ...` just fails the fixture and skips every test
# that requires it. Use CMake's own -E true as a no-op setup on Windows.
if(WIN32)
    add_test(NAME KMPCleanup COMMAND ${CMAKE_COMMAND} -E true)
else()
    add_test(NAME KMPCleanup
        COMMAND bash -c "rm -f /dev/shm/__KMP_REGISTERED_LIB_* 2>/dev/null; \
            find \"\${TMPDIR:-/tmp}\" -maxdepth 1 -name '__KMP_REGISTERED_LIB_*' -delete 2>/dev/null; \
            rm -f \$HOME/.vgre_cache/*.ll.tmp.* 2>/dev/null; exit 0")
endif()
set_tests_properties(KMPCleanup PROPERTIES FIXTURES_SETUP KMPRegistrationClean)

# ── Unit tests ──────────────────────────────────────────────────────────────
add_executable(test_virtual_gpu_device unit/test_virtual_gpu_device.cpp)
target_link_libraries(test_virtual_gpu_device PRIVATE vgre)
add_test(NAME VirtualGPUDevice COMMAND test_virtual_gpu_device)

add_executable(test_memory_manager unit/test_memory_manager.cpp)
target_link_libraries(test_memory_manager PRIVATE vgre)
add_test(NAME MemoryManager COMMAND test_memory_manager)

add_executable(test_scheduler unit/test_scheduler.cpp)
target_link_libraries(test_scheduler PRIVATE vgre)
add_test(NAME Scheduler COMMAND test_scheduler)

add_executable(test_vector_engine unit/test_vector_engine.cpp)
target_link_libraries(test_vector_engine PRIVATE vgre)
add_test(NAME VectorEngine COMMAND test_vector_engine)

# cuDNN activation backward numerical gradient tests
add_executable(test_cudnn_activation_backward unit/test_cudnn_activation_backward.cpp)
target_link_libraries(test_cudnn_activation_backward PRIVATE vgre)
add_test(NAME CUDNNActivationBackward COMMAND test_cudnn_activation_backward)

# Chase-Lev work-stealing deque stress test (QUEUE-02)
add_executable(test_chase_lev_stress unit/test_chase_lev_stress.cpp)
target_link_libraries(test_chase_lev_stress PRIVATE vgre)
add_test(NAME ChaseLevStress COMMAND test_chase_lev_stress)
set_tests_properties(ChaseLevStress PROPERTIES TIMEOUT 120)

# cuDNN backward conv: group + dilated + depthwise gradient check (QUEUE-03)
add_executable(test_cudnn_conv_group_dilated api/test_cudnn_conv_group_dilated.cpp)
target_link_libraries(test_cudnn_conv_group_dilated PRIVATE vgre)
add_test(NAME CUDNNConvGroupDilated COMMAND test_cudnn_conv_group_dilated)
set_tests_properties(CUDNNConvGroupDilated PROPERTIES TIMEOUT 60)

# ── Integration tests ──────────────────────────────────────────────────────
add_executable(test_vector_addition integration/test_vector_addition.cpp)
target_link_libraries(test_vector_addition PRIVATE vgre)
add_test(NAME VectorAdditionIntegration COMMAND test_vector_addition)

add_executable(test_uvm_managed integration/test_uvm_managed.cpp)
target_link_libraries(test_uvm_managed PRIVATE vgre)
add_test(NAME UVMManagedIntegration COMMAND test_uvm_managed)

add_executable(test_cuda_graphs integration/test_cuda_graphs.cpp)
target_link_libraries(test_cuda_graphs PRIVATE vgre)
add_test(NAME CUDAGraphsIntegration COMMAND test_cuda_graphs)

# Phase 3, P3-14: CUDA-graph capture-from-stream fidelity (memset node capture).
add_executable(test_graph_capture_fidelity integration/test_graph_capture_fidelity.cpp)
target_link_libraries(test_graph_capture_fidelity PRIVATE vgre)
add_test(NAME GraphCaptureFidelity COMMAND test_graph_capture_fidelity)
set_tests_properties(GraphCaptureFidelity PROPERTIES TIMEOUT 30)

# Phase 3, P3-13: Triton IR (TTIR) frontend — parse + run from IR.
add_executable(test_triton_frontend integration/test_triton_frontend.cpp)
target_link_libraries(test_triton_frontend PRIVATE vgre)
add_test(NAME TritonFrontend COMMAND test_triton_frontend)
set_tests_properties(TritonFrontend PROPERTIES TIMEOUT 30)

# Phase-3 extension API (vgre::ext) — capability modules through the shipped lib.
add_executable(test_vgre_ext integration/test_vgre_ext.cpp)
target_link_libraries(test_vgre_ext PRIVATE vgre)
add_test(NAME Phase3ExtAPI COMMAND test_vgre_ext)
set_tests_properties(Phase3ExtAPI PROPERTIES TIMEOUT 30)

add_executable(test_graph_c_api integration/test_graph_c_api.cpp)
target_link_libraries(test_graph_c_api PRIVATE vgre)
add_test(NAME GraphCAPIIntegration COMMAND test_graph_c_api)

add_executable(test_multi_device integration/test_multi_device.cpp)
target_link_libraries(test_multi_device PRIVATE vgre)
add_test(NAME MultiDeviceIntegration COMMAND test_multi_device)
# Force ≥2 virtual devices so the multi-device path is actually exercised even on
# single-NUMA-node CI hosts (otherwise the test SKIPs).
set_tests_properties(MultiDeviceIntegration PROPERTIES
    ENVIRONMENT "VGRE_VIRTUAL_DEVICE_COUNT=2")

if(VGRE_ENABLE_JIT)  # JIT-only / broader-CUDA-C-subset / dual-registry follow-on
    add_executable(test_multi_device_cooperative_comprehensive integration/test_multi_device_cooperative_comprehensive.cpp)
    target_link_libraries(test_multi_device_cooperative_comprehensive PRIVATE vgre)
    add_test(NAME MultiDeviceCooperativeComprehensive COMMAND test_multi_device_cooperative_comprehensive)
    set_tests_properties(MultiDeviceCooperativeComprehensive PROPERTIES
        TIMEOUT 300
        RESOURCE_LOCK vgre_llvm_jit)
endif()

if(VGRE_ENABLE_JIT)  # JIT-only / broader-CUDA-C-subset / dual-registry follow-on
    add_executable(test_cooperative_groups_partition unit/test_cooperative_groups_partition.cpp)
    target_link_libraries(test_cooperative_groups_partition PRIVATE vgre)
    add_test(NAME CooperativeGroupsPartition COMMAND test_cooperative_groups_partition)
    set_tests_properties(CooperativeGroupsPartition PROPERTIES
        TIMEOUT 120
        RESOURCE_LOCK vgre_llvm_jit)
endif()

add_executable(test_stream_concurrency integration/test_stream_concurrency.cpp)
target_link_libraries(test_stream_concurrency PRIVATE vgre)
add_test(NAME test_stream_concurrency COMMAND test_stream_concurrency)

add_executable(test_cudart_shim_regression integration/test_cudart_shim_regression.cpp)
target_link_libraries(test_cudart_shim_regression PRIVATE vgre_cudart)
add_test(NAME CUDARTShimRegression COMMAND test_cudart_shim_regression)

add_executable(test_tcp_cluster integration/test_tcp_cluster.cpp)
target_link_libraries(test_tcp_cluster PRIVATE vgre)
add_test(NAME TCPClusterIntegration COMMAND test_tcp_cluster)

add_executable(test_p2p_performance integration/test_p2p_performance.cpp)
target_link_libraries(test_p2p_performance PRIVATE vgre)
add_test(NAME P2PPerformanceIntegration COMMAND test_p2p_performance)

add_executable(test_igpu_backend integration/test_igpu_backend.cpp)
target_link_libraries(test_igpu_backend PRIVATE vgre)
add_test(NAME IGPUBackendIntegration COMMAND test_igpu_backend)

add_executable(test_complex_jit integration/test_complex_jit.cpp)
target_link_libraries(test_complex_jit PRIVATE vgre)
add_test(NAME ComplexJITIntegration COMMAND test_complex_jit)
set_tests_properties(ComplexJITIntegration PROPERTIES RESOURCE_LOCK vgre_llvm_jit)

add_executable(test_syncthreads integration/test_syncthreads.cpp)
target_link_libraries(test_syncthreads PRIVATE vgre)
add_test(NAME SyncthreadsIntegration COMMAND test_syncthreads)
set_tests_properties(SyncthreadsIntegration PROPERTIES FIXTURES_REQUIRED KMPRegistrationClean)

if(VGRE_ENABLE_JIT)  # JIT-only / broader-CUDA-C-subset / dual-registry follow-on
    add_executable(test_warp_shuffle_jit integration/test_warp_shuffle.cpp)
    target_link_libraries(test_warp_shuffle_jit PRIVATE vgre)
    add_test(NAME WarpShuffleJITIntegration COMMAND test_warp_shuffle_jit)
    set_tests_properties(WarpShuffleJITIntegration PROPERTIES
        TIMEOUT 120
        FIXTURES_REQUIRED KMPRegistrationClean
        RESOURCE_LOCK vgre_llvm_jit)
endif()

if(VGRE_ENABLE_JIT)  # JIT-only / broader-CUDA-C-subset / dual-registry follow-on
    add_executable(test_device_intrinsics integration/test_device_intrinsics.cpp)
    target_link_libraries(test_device_intrinsics PRIVATE vgre)
    add_test(NAME DeviceIntrinsicsIntegration COMMAND test_device_intrinsics)
    set_tests_properties(DeviceIntrinsicsIntegration PROPERTIES
        TIMEOUT 180
        FIXTURES_REQUIRED KMPRegistrationClean
        RESOURCE_LOCK vgre_llvm_jit)
endif()

add_executable(test_extern_shared integration/test_extern_shared.cpp)
target_link_libraries(test_extern_shared PRIVATE vgre)
add_test(NAME ExternSharedIntegration COMMAND test_extern_shared)
set_tests_properties(ExternSharedIntegration PROPERTIES FIXTURES_REQUIRED KMPRegistrationClean)

if(VGRE_ENABLE_JIT)  # JIT-only / broader-CUDA-C-subset / dual-registry follow-on
    add_executable(test_device_curand integration/test_device_curand.cpp)
    target_link_libraries(test_device_curand PRIVATE vgre)
    add_test(NAME DeviceCurandIntegration COMMAND test_device_curand)
    set_tests_properties(DeviceCurandIntegration PROPERTIES
        TIMEOUT 120
        FIXTURES_REQUIRED KMPRegistrationClean
        RESOURCE_LOCK vgre_llvm_jit)
endif()

add_executable(test_extern_c_kernel integration/test_extern_c_kernel.cpp)
target_link_libraries(test_extern_c_kernel PRIVATE vgre)
add_test(NAME ExternCKernelIntegration COMMAND test_extern_c_kernel)

add_executable(test_static_shared integration/test_static_shared.cpp)
target_link_libraries(test_static_shared PRIVATE vgre)
add_test(NAME StaticSharedIntegration COMMAND test_static_shared)

add_executable(test_cuda_api_attrs integration/test_cuda_api_attrs.cpp)
target_link_libraries(test_cuda_api_attrs PRIVATE vgre)
add_test(NAME CUDAAPIAttributesIntegration COMMAND test_cuda_api_attrs)

add_executable(test_stream_urgency integration/test_stream_priority.cpp)
target_link_libraries(test_stream_urgency PRIVATE vgre)
add_test(NAME StreamPriorityOfScheduler COMMAND test_stream_urgency)

add_executable(test_jit_fusion integration/test_jit_fusion.cpp)
target_link_libraries(test_jit_fusion PRIVATE vgre)
add_test(NAME GraphKernelFusion COMMAND test_jit_fusion)

add_executable(test_lz4_compression advanced/test_lz4_compression.cpp)
target_link_libraries(test_lz4_compression PRIVATE vgre)
add_test(NAME MemoryCompressionLZ4 COMMAND test_lz4_compression)

add_executable(test_driver_api integration/test_driver_api.cpp)
target_link_libraries(test_driver_api PRIVATE vgre_cudart)
add_test(NAME DriverAPIIntegration COMMAND test_driver_api)
add_executable(test_driver_api_enhanced integration/test_driver_api_enhanced.cpp)
target_link_libraries(test_driver_api_enhanced PRIVATE vgre_cudart)
add_test(NAME DriverAPIEnhanced COMMAND test_driver_api_enhanced)
add_executable(test_cubin_load integration/test_cubin_load.cpp)
target_link_libraries(test_cubin_load PRIVATE vgre_cudart)
add_executable(test_texture_driver_api integration/test_texture_driver_api.cpp)
target_link_libraries(test_texture_driver_api vgre_cudart)

add_executable(test_async_sync integration/test_async_sync.cpp)
target_link_libraries(test_async_sync vgre)

add_executable(test_graph_cycle integration/test_graph_cycle.cpp)
target_link_libraries(test_graph_cycle vgre)

add_executable(test_struct_args integration/test_struct_args.cpp)
target_link_libraries(test_struct_args vgre)
add_test(NAME StructArgsIntegration COMMAND test_struct_args)

add_test(NAME test_cubin_load COMMAND test_cubin_load)
add_test(NAME test_texture_driver_api COMMAND test_texture_driver_api)
add_test(NAME test_async_sync COMMAND test_async_sync)
add_test(NAME test_graph_cycle COMMAND test_graph_cycle)

add_executable(test_uvm_hints integration/test_uvm_hints.cpp)
target_link_libraries(test_uvm_hints PRIVATE vgre)
add_test(NAME test_uvm_hints COMMAND test_uvm_hints)

add_executable(test_graph_update integration/test_graph_update.cpp)
target_link_libraries(test_graph_update PRIVATE vgre)
add_test(NAME test_graph_update COMMAND test_graph_update)

# QUEUE-27: cudaGraph full replay — topological sort + dependency-ordered
# kernel execution.  Five tests: diamond, multi-root, relaunch, memcpy chain,
# and disconnected components.
add_executable(test_graph_topo_advanced integration/test_graph_topo_advanced.cpp)
target_link_libraries(test_graph_topo_advanced PRIVATE vgre)
add_test(NAME GraphTopoAdvanced COMMAND test_graph_topo_advanced)
set_tests_properties(GraphTopoAdvanced PROPERTIES TIMEOUT 60)

add_executable(test_phase3_cluster integration/test_phase3_cluster.cpp)
target_link_libraries(test_phase3_cluster PRIVATE vgre)
add_test(NAME test_phase3_cluster COMMAND test_phase3_cluster)
set_tests_properties(test_phase3_cluster PROPERTIES
    TIMEOUT 600
    RESOURCE_LOCK vgre_tcp_cluster_port
    RUN_SERIAL TRUE)

# ── Phase 5 tests ───────────────────────────────────────────────────────────
add_executable(test_phase5_secure_channel unit/test_phase5_secure_channel.cpp)
target_link_libraries(test_phase5_secure_channel PRIVATE vgre)
add_test(NAME test_phase5_secure_channel COMMAND test_phase5_secure_channel)

add_executable(test_phase5_workload_partition unit/test_phase5_workload_partition.cpp)
target_link_libraries(test_phase5_workload_partition PRIVATE vgre)
add_test(NAME test_phase5_workload_partition COMMAND test_phase5_workload_partition)

add_executable(test_phase5_resource_ledger unit/test_phase5_resource_ledger.cpp)
target_link_libraries(test_phase5_resource_ledger PRIVATE vgre)
add_test(NAME test_phase5_resource_ledger COMMAND test_phase5_resource_ledger)
add_executable(test_texture_depth unit/test_texture_depth.cpp)
target_link_libraries(test_texture_depth PRIVATE vgre)
add_test(NAME TextureDepth COMMAND test_texture_depth)

add_executable(test_clang_parser unit/test_clang_parser.cpp)
target_link_libraries(test_clang_parser PRIVATE vgre)
add_test(NAME ClangParser COMMAND test_clang_parser)
set_tests_properties(ClangParser PROPERTIES TIMEOUT 300)

if(VGRE_ENABLE_JIT)  # JIT-only / broader-CUDA-C-subset / dual-registry follow-on
    add_executable(test_clang_enhanced compiler/test_clang_enhanced.cpp)
    target_link_libraries(test_clang_enhanced PRIVATE vgre)
    add_test(NAME ClangEnhanced COMMAND test_clang_enhanced)
    set_tests_properties(ClangEnhanced PROPERTIES TIMEOUT 600 RESOURCE_LOCK vgre_llvm_jit)
endif()

if(VGRE_ENABLE_JIT)  # JIT-only / broader-CUDA-C-subset / dual-registry follow-on
    add_executable(test_kernel_parser_enhanced compiler/test_kernel_parser_enhanced.cpp)
    target_link_libraries(test_kernel_parser_enhanced PRIVATE vgre)
    add_test(NAME KernelParserEnhanced COMMAND test_kernel_parser_enhanced)
    set_tests_properties(KernelParserEnhanced PROPERTIES TIMEOUT 600 RESOURCE_LOCK vgre_llvm_jit)
endif()

# Uses the LLVM IRBuilder API directly — only meaningful in a JIT-enabled build.
if(VGRE_ENABLE_JIT)
    add_executable(test_flop_counting compiler/test_flop_counting.cpp)
    # Calls raw llvm:: APIs directly (IRBuilder, Type, ...) rather than going
    # through VGRE's exported C API. On Windows, vgre is a DLL whose import lib
    # only exposes VGRE's own dllexport'd symbols — LLVM's statically-linked-in
    # symbols aren't re-exported, so link against LLVM directly too.
    target_link_libraries(test_flop_counting PRIVATE vgre vgre_llvm_iface)
    add_test(NAME FLOPCounting COMMAND test_flop_counting)
    set_tests_properties(FLOPCounting PROPERTIES TIMEOUT 600 RESOURCE_LOCK vgre_llvm_jit)
endif()

if(VGRE_ENABLE_JIT)  # JIT-only / broader-CUDA-C-subset / dual-registry follow-on
    add_executable(test_vectorization_hints compiler/test_vectorization_hints.cpp)
    target_link_libraries(test_vectorization_hints PRIVATE vgre)
    add_test(NAME VectorizationHints COMMAND test_vectorization_hints)
    set_tests_properties(VectorizationHints PROPERTIES TIMEOUT 30)
endif()

add_executable(test_texture_view unit/test_texture_view.cpp)
target_link_libraries(test_texture_view PRIVATE vgre)
add_test(NAME TextureView COMMAND test_texture_view)

add_executable(test_texture_view_advanced unit/test_texture_view_advanced.cpp)
target_link_libraries(test_texture_view_advanced PRIVATE vgre)
add_test(NAME TextureViewAdvanced COMMAND test_texture_view_advanced)

add_executable(test_dirty_page_tracking core/test_dirty_page_tracking.cpp)
target_link_libraries(test_dirty_page_tracking PRIVATE vgre)
add_test(NAME DirtyPageTracking COMMAND test_dirty_page_tracking)

# FP8 (E4M3/E5M2) minifloat codec — round-trip + subnormal correctness.
add_executable(test_fp8_minifloat core/test_fp8_minifloat.cpp)
target_link_libraries(test_fp8_minifloat PRIVATE vgre)
target_include_directories(test_fp8_minifloat PRIVATE ${PROJECT_SOURCE_DIR}/src/core/math)
add_test(NAME FP8Minifloat COMMAND test_fp8_minifloat)
set_tests_properties(FP8Minifloat PROPERTIES TIMEOUT 30)

# Mixed-precision module + its C API: converters, matmul, quantize, INT4, and
# the vgre_* mixed-precision C entry points (host/device/cluster surface).
add_executable(test_mixed_precision core/test_mixed_precision.cpp)
target_link_libraries(test_mixed_precision PRIVATE vgre)
target_include_directories(test_mixed_precision PRIVATE ${PROJECT_SOURCE_DIR}/src/core/math)
add_test(NAME MixedPrecision COMMAND test_mixed_precision)
set_tests_properties(MixedPrecision PROPERTIES TIMEOUT 30)

# Newly C-API-wired vgre::math kernels: INT8 tensor-core GEMM, block-sparse
# SpMV, cache-oblivious dense GEMM (public C API surface, no internal headers).
add_executable(test_math_kernels_capi core/test_math_kernels_capi.cpp)
target_link_libraries(test_math_kernels_capi PRIVATE vgre)
add_test(NAME MathKernelsCApi COMMAND test_math_kernels_capi)
set_tests_properties(MathKernelsCApi PROPERTIES TIMEOUT 30)

# MIG C API — previously-unexported FFI surface for multi-instance-GPU control.
add_executable(test_mig_c_api core/test_mig_c_api.cpp)
target_link_libraries(test_mig_c_api PRIVATE vgre)
add_test(NAME MigCApi COMMAND test_mig_c_api)
set_tests_properties(MigCApi PROPERTIES TIMEOUT 30)

# nvcuda::wmma tile MMA (self-contained, no JIT). Exercises the scalar path
# natively and the AVX-512 mma kernel under SDE (`sde64 -spr`).
add_executable(test_wmma_mma core/test_wmma_mma.cpp)
target_link_libraries(test_wmma_mma PRIVATE vgre)
add_test(NAME WmmaMma COMMAND test_wmma_mma)
set_tests_properties(WmmaMma PROPERTIES TIMEOUT 30)

# QUEUE-60: Blelloch (1990) parallel prefix scan
add_executable(test_prefix_scan core/test_prefix_scan.cpp)
target_link_libraries(test_prefix_scan PRIVATE vgre)
add_test(NAME BlellochPrefixScan COMMAND test_prefix_scan)

# QUEUE-62: LSD radix sort O(n) for uint32_t keys
add_executable(test_radix_sort core/test_radix_sort.cpp)
target_link_libraries(test_radix_sort PRIVATE vgre)
add_test(NAME RadixSort COMMAND test_radix_sort)

# Benchmarks real kernel launches through the JIT — requires VGRE_ENABLE_JIT.
if(VGRE_ENABLE_JIT)
    add_executable(test_roofline_autotuner core/test_roofline_autotuner.cpp)
    target_link_libraries(test_roofline_autotuner PRIVATE vgre)
    add_test(NAME RooflineAutoTuner COMMAND test_roofline_autotuner)
    set_tests_properties(RooflineAutoTuner PROPERTIES
        TIMEOUT 120
        RESOURCE_LOCK vgre_llvm_jit)
endif()

add_executable(test_memory_concurrency unit/test_memory_concurrency.cpp)
target_link_libraries(test_memory_concurrency PRIVATE vgre)
add_test(NAME MemoryConcurrency COMMAND test_memory_concurrency)

# QUEUE-22: Michael-Scott two-lock queue concurrency tests
add_executable(test_pool_two_lock unit/test_pool_two_lock.cpp)
target_link_libraries(test_pool_two_lock PRIVATE vgre)
add_test(NAME PoolTwoLock COMMAND test_pool_two_lock)
set_tests_properties(PoolTwoLock PROPERTIES TIMEOUT 60)

# QUEUE-23: Halley's method fast inverse square root
add_executable(test_vector_engine_rsqrt unit/test_vector_engine_rsqrt.cpp)
target_link_libraries(test_vector_engine_rsqrt PRIVATE vgre)
add_test(NAME VectorEngineRsqrt COMMAND test_vector_engine_rsqrt)
set_tests_properties(VectorEngineRsqrt PROPERTIES TIMEOUT 30)

# QUEUE-24: cuBLAS GemmBatched all precisions (FP16, BF16, INT8, FP64)
add_executable(test_cublas_gemm_ex_batched api/test_cublas_gemm_ex_batched.cpp)
target_link_libraries(test_cublas_gemm_ex_batched vgre)
add_test(NAME CublasGemmExBatched COMMAND test_cublas_gemm_ex_batched)
set_tests_properties(CublasGemmExBatched PROPERTIES TIMEOUT 30 ENVIRONMENT "VGRE_BENCHMARK=OFF;VGRE_IPC_MODE=OFF")

# QUEUE-25: mTLS — certificate pinning + ECDSA-P256 verify
# All 5 tests are self-contained (in-memory keys/certs via OpenSSL EVP APIs).
# The OpenSSL-dependent tests are guarded by #ifdef VGRE_ENABLE_SSL inside the
# source file; the fallback test runs on every build.
add_executable(test_mtls unit/test_mtls.cpp)
target_link_libraries(test_mtls PRIVATE vgre)
# test_mtls directly calls OpenSSL EVP APIs (keygen, sign, etc.) to generate
# in-memory test keys — it must link OpenSSL::Crypto directly.
find_package(OpenSSL QUIET)
if(OpenSSL_FOUND)
    target_link_libraries(test_mtls PRIVATE OpenSSL::SSL OpenSSL::Crypto)
endif()
add_test(NAME mTLSCertPinningECDSA COMMAND test_mtls)
set_tests_properties(mTLSCertPinningECDSA PROPERTIES TIMEOUT 30)

# Identity: OIDC/JWT verification (RS256/ES256) + RBAC. Generates in-memory keys
# via OpenSSL EVP, so it links OpenSSL::Crypto directly (like test_mtls).
add_executable(test_jwt_rbac identity/test_jwt_rbac.cpp)
target_link_libraries(test_jwt_rbac PRIVATE vgre)
if(OpenSSL_FOUND)
    target_link_libraries(test_jwt_rbac PRIVATE OpenSSL::SSL OpenSSL::Crypto)
endif()
add_test(NAME IdentityJwtRbac COMMAND test_jwt_rbac)
set_tests_properties(IdentityJwtRbac PROPERTIES TIMEOUT 30)

# Identity: in-tree RSA / ECDSA / SHA-2 verification against fixed OpenSSL-made
# vectors — runs in every build profile (no OpenSSL required).
add_executable(test_pk_verify identity/test_pk_verify.cpp)
target_link_libraries(test_pk_verify PRIVATE vgre)
add_test(NAME IdentityPkVerify COMMAND test_pk_verify)
set_tests_properties(IdentityPkVerify PROPERTIES TIMEOUT 60)

# Identity: end-to-end /metrics Bearer-JWT protection (real HTTP server + token).
add_executable(test_metrics_jwt identity/test_metrics_jwt.cpp)
target_link_libraries(test_metrics_jwt PRIVATE vgre)
if(OpenSSL_FOUND)
    target_link_libraries(test_metrics_jwt PRIVATE OpenSSL::SSL OpenSSL::Crypto)
endif()
add_test(NAME IdentityMetricsJwt COMMAND test_metrics_jwt)
set_tests_properties(IdentityMetricsJwt PROPERTIES TIMEOUT 30)

add_executable(test_events api/test_events.cpp)
target_link_libraries(test_events PRIVATE vgre_cudart)
add_test(NAME Events COMMAND test_events)

add_executable(test_stream_wait_event api/test_stream_wait_event.cpp)
target_link_libraries(test_stream_wait_event PRIVATE vgre_cudart)
add_test(NAME StreamWaitEvent COMMAND test_stream_wait_event)

add_executable(test_event_query api/test_event_query.cpp)
target_link_libraries(test_event_query PRIVATE vgre_cudart)
add_test(NAME EventQuery COMMAND test_event_query)

add_executable(test_stream_add_callback api/test_stream_add_callback.cpp)
target_link_libraries(test_stream_add_callback PRIVATE vgre_cudart)
add_test(NAME StreamAddCallback COMMAND test_stream_add_callback)

add_executable(test_launch_host_func api/test_launch_host_func.cpp)
target_link_libraries(test_launch_host_func PRIVATE vgre_cudart)
add_test(NAME LaunchHostFunc COMMAND test_launch_host_func)

add_executable(test_stream_order api/test_stream_order.cpp)
target_link_libraries(test_stream_order PRIVATE vgre_cudart)
add_test(NAME StreamOrder COMMAND test_stream_order)

add_executable(test_error_name_string api/test_error_name_string.cpp)
target_link_libraries(test_error_name_string PRIVATE vgre_cudart)
add_test(NAME ErrorNameString COMMAND test_error_name_string)

add_executable(test_memcpy_symbol api/test_memcpy_symbol.cpp)
target_link_libraries(test_memcpy_symbol PRIVATE vgre_cudart)
add_test(NAME MemcpySymbol COMMAND test_memcpy_symbol)

add_executable(test_malloc_array api/test_malloc_array.cpp)
target_link_libraries(test_malloc_array PRIVATE vgre_cudart)
add_test(NAME MallocArray COMMAND test_malloc_array)

add_executable(test_pointer_attributes api/test_pointer_attributes.cpp)
target_link_libraries(test_pointer_attributes PRIVATE vgre_cudart)
add_test(NAME PointerAttributes COMMAND test_pointer_attributes)

add_executable(test_cudart api/test_cudart.cpp)
target_link_libraries(test_cudart PRIVATE vgre_cudart)
add_test(NAME CudartDeviceProperties COMMAND test_cudart)

add_executable(test_cublas_level1 api/test_cublas_level1.cpp)
target_link_libraries(test_cublas_level1 PRIVATE vgre)
add_test(NAME CublasLevel1 COMMAND test_cublas_level1)
# every cuBLAS routine against its column-major definition (src/api/cublas is generated by
# tools/gen_cublas_api.py; the header the test includes too)
add_executable(test_cublas_reference api/test_cublas_reference.cpp)
target_link_libraries(test_cublas_reference PRIVATE vgre)
add_test(NAME CublasReference COMMAND test_cublas_reference)

add_executable(test_cublas_pointer_atomics_mode api/test_cublas_pointer_atomics_mode.cpp)
target_link_libraries(test_cublas_pointer_atomics_mode PRIVATE vgre)
add_test(NAME CublasPointerAtomicsMode COMMAND test_cublas_pointer_atomics_mode)

add_executable(test_cublas_workspace api/test_cublas_workspace.cpp)
target_link_libraries(test_cublas_workspace PRIVATE vgre)
add_test(NAME CublasWorkspace COMMAND test_cublas_workspace)

add_executable(test_cublas_strassen api/test_cublas_strassen.cpp)
target_link_libraries(test_cublas_strassen PRIVATE vgre)
add_test(NAME CublasStrassen COMMAND test_cublas_strassen)

# cuDNN RNN peephole LSTM (QUEUE-38)
add_executable(test_cudnn_rnn_peephole api/test_cudnn_rnn_peephole.cpp)
target_link_libraries(test_cudnn_rnn_peephole PRIVATE vgre)
add_test(NAME CudnnRNNPeephole COMMAND test_cudnn_rnn_peephole)

# Secure memory zeroing (QUEUE-39)
add_executable(test_secure_zero unit/test_secure_zero.cpp)
target_link_libraries(test_secure_zero PRIVATE vgre)
add_test(NAME SecureZero COMMAND test_secure_zero)

# cuBLAS DGMM diagonal matrix scaling (QUEUE-42)
add_executable(test_cublas_dgmm api/test_cublas_dgmm.cpp)
target_link_libraries(test_cublas_dgmm PRIVATE vgre)
add_test(NAME CublasDGMM COMMAND test_cublas_dgmm)

# cuBLAS GEAM general matrix add/transpose (QUEUE-43)
add_executable(test_cublas_geam api/test_cublas_geam.cpp)
target_link_libraries(test_cublas_geam PRIVATE vgre)
add_test(NAME CublasGEAM COMMAND test_cublas_geam)

add_executable(test_cublas_level2 api/test_cublas_level2.cpp)
target_link_libraries(test_cublas_level2 PRIVATE vgre)
add_test(NAME CublasLevel2 COMMAND test_cublas_level2)

add_executable(test_cublas_level3 api/test_cublas_level3.cpp)
target_link_libraries(test_cublas_level3 PRIVATE vgre)
add_test(NAME CublasLevel3 COMMAND test_cublas_level3)

add_executable(test_cublas_complex api/test_cublas_complex.cpp)
target_link_libraries(test_cublas_complex PRIVATE vgre)
add_test(NAME CublasComplex COMMAND test_cublas_complex)

add_executable(test_cufft api/test_cufft.cpp)
target_link_libraries(test_cufft PRIVATE vgre_cudart)
add_test(NAME CufftFFT COMMAND test_cufft)

add_executable(test_cufft_xt api/test_cufft_xt.cpp)
target_link_libraries(test_cufft_xt PRIVATE vgre_cudart)
add_test(NAME CufftXt COMMAND test_cufft_xt)
# four virtual devices: the multi-GPU plans spread over them
set_tests_properties(CufftXt PROPERTIES ENVIRONMENT "VGRE_VIRTUAL_DEVICE_COUNT=4")
add_executable(test_cufft_layouts api/test_cufft_layouts.cpp)
target_link_libraries(test_cufft_layouts PRIVATE vgre_cudart)
add_test(NAME CufftLayouts COMMAND test_cufft_layouts)

# Radix-4 FFT correctness (QUEUE-04)
add_executable(test_cufft_radix4 api/test_cufft_radix4.cpp)
target_link_libraries(test_cufft_radix4 PRIVATE vgre_cudart)
add_test(NAME CufftRadix4 COMMAND test_cufft_radix4)
set_tests_properties(CufftRadix4 PROPERTIES TIMEOUT 60)

# cuFFT 2D/3D test coverage — C2C roundtrip, R2C/C2R, 3D C2C, batched, single-frequency (QUEUE-26)
add_executable(test_cufft_2d_3d unit/test_cufft_2d_3d.cpp)
target_link_libraries(test_cufft_2d_3d PRIVATE vgre_cudart)
add_test(NAME CufftFFT2D3D COMMAND test_cufft_2d_3d)
set_tests_properties(CufftFFT2D3D PROPERTIES TIMEOUT 60)

# Winograd F(4x4,3x3) forward-pass correctness (QUEUE-05)
add_executable(test_cudnn_winograd api/test_cudnn_winograd.cpp)
target_link_libraries(test_cudnn_winograd PRIVATE vgre)
add_test(NAME CUDNNWinograd COMMAND test_cudnn_winograd)
set_tests_properties(CUDNNWinograd PROPERTIES TIMEOUT 120)

# AES-256-GCM authenticated encryption (QUEUE-06)
add_executable(test_aes_gcm api/test_aes_gcm.cpp)
target_link_libraries(test_aes_gcm PRIVATE vgre)
add_test(NAME AES256GCM COMMAND test_aes_gcm)
set_tests_properties(AES256GCM PROPERTIES TIMEOUT 60)

# QUEUE-64: ChaCha20-Poly1305 AEAD
add_executable(test_chacha20_poly1305 api/test_chacha20_poly1305.cpp)
target_link_libraries(test_chacha20_poly1305 PRIVATE vgre)
add_test(NAME ChaCha20Poly1305 COMMAND test_chacha20_poly1305)

# QUEUE-65: cuFFT DCT-II/III via FFT embedding
add_executable(test_cufft_dct api/test_cufft_dct.cpp)
target_link_libraries(test_cufft_dct PRIVATE vgre_cudart)
add_test(NAME CuFFTDCT COMMAND test_cufft_dct)

# QUEUE-66: SkipList ordered event tracker
add_executable(test_skip_list core/test_skip_list.cpp)
target_include_directories(test_skip_list PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(test_skip_list PRIVATE vgre)
add_test(NAME SkipList COMMAND test_skip_list)

# QUEUE-67: cudnnNormalizationBackward full BN backward
add_executable(test_cudnn_bn_backward_full api/test_cudnn_bn_backward_full.cpp)
target_link_libraries(test_cudnn_bn_backward_full PRIVATE vgre)
add_test(NAME CuDNNBNBackwardFull COMMAND test_cudnn_bn_backward_full)

# QUEUE-69: cudaStreamCreateWithPriority / cudaStreamGetPriority
add_executable(test_stream_priority api/test_stream_priority.cpp)
target_link_libraries(test_stream_priority PRIVATE vgre_cudart)
add_test(NAME StreamPriority COMMAND test_stream_priority)

# QUEUE-70: Auth rate-limiting — exponential backoff for cluster auth failures
add_executable(test_auth_rate_limit unit/test_auth_rate_limit.cpp)
target_link_libraries(test_auth_rate_limit PRIVATE vgre)
add_test(NAME AuthRateLimit COMMAND test_auth_rate_limit)

# Exact erf-based GELU forward/backward and activation descriptor behavior.
add_executable(test_cudnn_gelu_exact unit/test_cudnn_gelu_exact.cpp)
target_link_libraries(test_cudnn_gelu_exact PRIVATE vgre)
add_test(NAME ExactGELUActivation COMMAND test_cudnn_gelu_exact)

# Min-segment tree stream dependency tracker (QUEUE-07)
add_executable(test_stream_dep_tracker unit/test_stream_dep_tracker.cpp)
target_link_libraries(test_stream_dep_tracker PRIVATE vgre)
add_test(NAME StreamDepTracker COMMAND test_stream_dep_tracker)
set_tests_properties(StreamDepTracker PROPERTIES TIMEOUT 30)

# NCCL Ring AllReduce — 2(N-1) step bandwidth-optimal ring (QUEUE-09)
add_executable(test_nccl_ring_allreduce unit/test_nccl_ring_allreduce.cpp)
target_link_libraries(test_nccl_ring_allreduce PRIVATE vgre)
add_test(NAME NCCLRingAllReduce COMMAND test_nccl_ring_allreduce)
set_tests_properties(NCCLRingAllReduce PROPERTIES TIMEOUT 60)

# NCCL ReduceScatter — flat-barrier + ring path correctness
add_executable(test_nccl_reduce_scatter unit/test_nccl_reduce_scatter.cpp)
target_link_libraries(test_nccl_reduce_scatter PRIVATE vgre)
add_test(NAME NCCLReduceScatter COMMAND test_nccl_reduce_scatter)
set_tests_properties(NCCLReduceScatter PROPERTIES TIMEOUT 60)

# PTX warp shuffle emulation — group-aware permutation network (QUEUE-10)
# Self-contained: provides its own JIT runtime stubs; does not link vgre.
if(VGRE_ENABLE_JIT)  # JIT-only test (uses vgre_jit_* runtime intrinsics)
    add_executable(test_warp_shuffle unit/test_warp_shuffle.cpp)
    target_include_directories(test_warp_shuffle PRIVATE
        ${CMAKE_SOURCE_DIR}/include)
    add_test(NAME WarpShuffle COMMAND test_warp_shuffle)
    set_tests_properties(WarpShuffle PROPERTIES TIMEOUT 30)
endif()

# cuBLAS DOT/NRM2/ASUM Kahan summation + cublasDnrm2 (QUEUE-08)
add_executable(test_kahan_level1 api/test_kahan_level1.cpp)
target_link_libraries(test_kahan_level1 PRIVATE vgre)
add_test(NAME KahanLevel1 COMMAND test_kahan_level1)
set_tests_properties(KahanLevel1 PROPERTIES TIMEOUT 60)

add_executable(test_curand api/test_curand.cpp)
target_link_libraries(test_curand PRIVATE vgre_cudart)
add_test(NAME CuRANDFunctional COMMAND test_curand)

add_executable(test_cusolver_dn api/test_cusolver_dn.cpp)
target_link_libraries(test_cusolver_dn PRIVATE vgre_cudart)
add_test(NAME CusolverDnReference COMMAND test_cusolver_dn)

add_executable(test_cusolver_sp api/test_cusolver_sp.cpp)
target_link_libraries(test_cusolver_sp PRIVATE vgre_cudart)
add_test(NAME CusolverSparse COMMAND test_cusolver_sp)

add_executable(test_cusolver_rf api/test_cusolver_rf.cpp)
target_link_libraries(test_cusolver_rf PRIVATE vgre_cudart)
add_test(NAME CusolverRefactorization COMMAND test_cusolver_rf)

add_executable(test_cusolver_mg api/test_cusolver_mg.cpp)
target_link_libraries(test_cusolver_mg PRIVATE vgre_cudart)
add_test(NAME CusolverMultiGpu COMMAND test_cusolver_mg)
# three virtual devices: grids of logical devices on one GPU and of distinct GPUs
set_tests_properties(CusolverMultiGpu PROPERTIES ENVIRONMENT "VGRE_VIRTUAL_DEVICE_COUNT=3")

add_executable(test_cusolver_sp_lowlevel api/test_cusolver_sp_lowlevel.cpp)
target_link_libraries(test_cusolver_sp_lowlevel PRIVATE vgre_cudart)
add_test(NAME CusolverSparseLowLevel COMMAND test_cusolver_sp_lowlevel)

add_executable(test_cusparse_api api/test_cusparse_api.cpp)
target_link_libraries(test_cusparse_api PRIVATE vgre_cudart)
add_test(NAME CuSPARSE COMMAND test_cusparse_api)

add_executable(test_nccl_api api/test_nccl_api.cpp)
target_link_libraries(test_nccl_api PRIVATE vgre_cudart)
add_test(NAME NCCL COMMAND test_nccl_api)

# NCCL between processes joined by the TCP cluster (forks; skipped on Windows)
add_executable(test_nccl_cluster integration/test_nccl_cluster.cpp)
target_link_libraries(test_nccl_cluster PRIVATE vgre)
add_test(NAME NCCLCluster COMMAND test_nccl_cluster)
set_tests_properties(NCCLCluster PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)

if(VGRE_ENABLE_JIT)  # JIT-only test (uses vgre_jit_* runtime intrinsics)
    add_executable(test_ptx_translate api/test_ptx_translate.cpp)
    target_link_libraries(test_ptx_translate PRIVATE vgre)
    add_test(NAME PTXTranslate COMMAND test_ptx_translate)
    set_tests_properties(PTXTranslate PROPERTIES TIMEOUT 30)
endif()

add_executable(test_metrics_server api/test_metrics_server.cpp)
target_link_libraries(test_metrics_server PRIVATE vgre_cudart)
add_test(NAME MetricsServer COMMAND test_metrics_server)
set_tests_properties(MetricsServer PROPERTIES TIMEOUT 120)

add_executable(test_config_buildinfo api/test_config_buildinfo.cpp)
target_link_libraries(test_config_buildinfo PRIVATE vgre_cudart)
add_test(NAME ConfigBuildInfo COMMAND test_config_buildinfo)
set_tests_properties(ConfigBuildInfo PROPERTIES TIMEOUT 30)

if(VGRE_ENABLE_JIT)  # JIT-only / broader-CUDA-C-subset / dual-registry follow-on
    add_executable(test_flash_attention integration/test_flash_attention.cpp)
    target_link_libraries(test_flash_attention PRIVATE vgre)
    add_test(NAME FlashAttention COMMAND test_flash_attention)
    # JIT-compiles its kernels, so serialise it against the other LLVM-JIT tests:
    # under -j2 CI load a concurrent clang fork can transiently fail the first
    # (cold) compile, which surfaced as a non-deterministic non-causal failure.
    set_tests_properties(FlashAttention PROPERTIES TIMEOUT 120 RESOURCE_LOCK vgre_llvm_jit)
endif()

if(VGRE_ENABLE_JIT)  # JIT-only test (uses vgre_jit_* runtime intrinsics)
    add_executable(test_tensorcore_mma integration/test_tensorcore_mma.cpp)
    target_link_libraries(test_tensorcore_mma PRIVATE vgre)
    add_test(NAME TensorCoreMMA COMMAND test_tensorcore_mma)
    # JIT-compiles warp-collective mma kernels — serialise with the other JIT tests.
    set_tests_properties(TensorCoreMMA PROPERTIES TIMEOUT 120 RESOURCE_LOCK vgre_llvm_jit)
endif()

# Phase 3, P3-4: Hopper warp-group MMA (wgmma).
if(VGRE_ENABLE_JIT)  # JIT-only test (uses vgre_jit_* runtime intrinsics)
    add_executable(test_wgmma integration/test_wgmma.cpp)
    target_link_libraries(test_wgmma PRIVATE vgre)
    add_test(NAME WgmmaWarpGroup COMMAND test_wgmma)
    set_tests_properties(WgmmaWarpGroup PROPERTIES TIMEOUT 60)
endif()

add_executable(test_cublaslt api/test_cublaslt.cpp)
target_link_libraries(test_cublaslt PRIVATE vgre_cudart)
add_test(NAME CuBLASLtFunctional COMMAND test_cublaslt)

add_executable(test_cudnn_backward_data api/test_cudnn_backward_data.cpp)
target_link_libraries(test_cudnn_backward_data PRIVATE vgre)
add_test(NAME CudnnBackwardData COMMAND test_cudnn_backward_data)

add_executable(test_cudnn_backward_filter api/test_cudnn_backward_filter.cpp)
target_link_libraries(test_cudnn_backward_filter PRIVATE vgre)
add_test(NAME CudnnBackwardFilter COMMAND test_cudnn_backward_filter)

add_executable(test_cudnn_bn_forward_training api/test_cudnn_bn_forward_training.cpp)
target_link_libraries(test_cudnn_bn_forward_training PRIVATE vgre)
add_test(NAME CudnnBnForwardTraining COMMAND test_cudnn_bn_forward_training)

add_executable(test_cudnn_bn_backward api/test_cudnn_bn_backward.cpp)
target_link_libraries(test_cudnn_bn_backward PRIVATE vgre)
add_test(NAME CudnnBnBackward COMMAND test_cudnn_bn_backward)

add_executable(test_cudnn_softmax_backward api/test_cudnn_softmax_backward.cpp)
target_link_libraries(test_cudnn_softmax_backward PRIVATE vgre)
add_test(NAME CudnnSoftmaxBackward COMMAND test_cudnn_softmax_backward)

add_executable(test_cudnn_pooling_backward api/test_cudnn_pooling_backward.cpp)
target_link_libraries(test_cudnn_pooling_backward PRIVATE vgre)
add_test(NAME CudnnPoolingBackward COMMAND test_cudnn_pooling_backward)

add_executable(test_cudnn_dropout api/test_cudnn_dropout.cpp)
target_link_libraries(test_cudnn_dropout PRIVATE vgre)
add_test(NAME CudnnDropout COMMAND test_cudnn_dropout)

add_executable(test_cudnn_tensor_ops api/test_cudnn_tensor_ops.cpp)
target_link_libraries(test_cudnn_tensor_ops PRIVATE vgre)
add_test(NAME CudnnTensorOps COMMAND test_cudnn_tensor_ops)

add_executable(test_cudnn_rnn api/test_cudnn_rnn.cpp)
target_link_libraries(test_cudnn_rnn PRIVATE vgre)
add_test(NAME CudnnRNN COMMAND test_cudnn_rnn)

add_executable(test_cudnn_attention api/test_cudnn_attention.cpp)
target_link_libraries(test_cudnn_attention PRIVATE vgre)
add_test(NAME CudnnAttention COMMAND test_cudnn_attention)

add_executable(test_cudnn_backend_v8 api/test_cudnn_backend_v8.cpp)
target_link_libraries(test_cudnn_backend_v8 PRIVATE vgre)
add_test(NAME CudnnBackendV8 COMMAND test_cudnn_backend_v8)

# CTC loss forward + backward terminal-state constraint
add_executable(test_cudnn_ctc_loss unit/test_cudnn_ctc_loss.cpp)
target_link_libraries(test_cudnn_ctc_loss PRIVATE vgre)
add_test(NAME CudnnCTCLoss COMMAND test_cudnn_ctc_loss)
set_tests_properties(CudnnCTCLoss PROPERTIES TIMEOUT 30)

# cuDNN tensor layouts and types: N-d / strided descriptors, NHWC, half / bfloat16 staging,
# 1-d and 3-d convolution and pooling, CUDNN_CONVOLUTION mode, double refused
add_executable(test_cudnn_layouts api/test_cudnn_layouts.cpp)
target_link_libraries(test_cudnn_layouts PRIVATE vgre)
add_test(NAME CudnnLayouts COMMAND test_cudnn_layouts)
set_tests_properties(CudnnLayouts PROPERTIES TIMEOUT 60)

add_executable(test_cudnn_resample_bwd api/test_cudnn_resample_bwd.cpp)
target_link_libraries(test_cudnn_resample_bwd PRIVATE vgre)
add_test(NAME CudnnResampleBwd COMMAND test_cudnn_resample_bwd)

add_executable(test_cudnn_graph_v9 api/test_cudnn_graph_v9.cpp)
target_link_libraries(test_cudnn_graph_v9 PRIVATE vgre)
add_test(NAME CudnnGraphV9 COMMAND test_cudnn_graph_v9)

# Both libraries in one process share one engine through ELF symbol interposition; Mach-O and
# PE bind each library to its own copy (docs/missingFeatures.md, 2.1).
if(UNIX AND NOT APPLE)
    add_executable(test_cudnn_with_cudart api/test_cudnn_with_cudart.cpp)
    target_link_libraries(test_cudnn_with_cudart PRIVATE vgre vgre_cudart)
    add_test(NAME CudnnWithCudart COMMAND test_cudnn_with_cudart)
endif()

# Track Q: Nsight .nsys-rep export (links SQLite for read-back verification).
add_executable(test_profiler_timeline unit/test_profiler_timeline.cpp)
target_link_libraries(test_profiler_timeline PRIVATE vgre)
add_test(NAME ProfilerTimeline COMMAND test_profiler_timeline)
set_tests_properties(ProfilerTimeline PROPERTIES TIMEOUT 30)

# Security: device-memory bounds checker (red-zone canaries).
add_executable(test_bounds_checker core/test_bounds_checker.cpp)
target_link_libraries(test_bounds_checker PRIVATE vgre)
add_test(NAME BoundsChecker COMMAND test_bounds_checker)
set_tests_properties(BoundsChecker PROPERTIES TIMEOUT 30)

# HIP/ROCm compatibility layer (delegates to the cuda* runtime → links vgre_cudart).
add_executable(test_hip_compat integration/test_hip_compat.cpp)
target_link_libraries(test_hip_compat PRIVATE vgre_cudart)
add_test(NAME HipCompat COMMAND test_hip_compat)
set_tests_properties(HipCompat PROPERTIES TIMEOUT 30)

# QA: chaos fault injector.
add_executable(test_fault_injector common/test_fault_injector.cpp)
target_link_libraries(test_fault_injector PRIVATE vgre)
add_test(NAME ChaosFaultInjector COMMAND test_fault_injector)
set_tests_properties(ChaosFaultInjector PROPERTIES TIMEOUT 30)

# QA: mutation-testing runner — must kill 100% of demo mutants (strong test).
find_program(Python3_EXECUTABLE NAMES python3 python)
# Prefer the project .venv interpreter (has the project's deps); fall back to a
# system python. validate_iac/validate_chart use the in-tree minyaml loader when
# PyYAML is absent, so these pass with any reasonably-complete interpreter.
if(EXISTS "${PROJECT_SOURCE_DIR}/.venv/bin/python")
    set(_vgre_py "${PROJECT_SOURCE_DIR}/.venv/bin/python")
else()
    set(_vgre_py "${Python3_EXECUTABLE}")
endif()
if(Python3_EXECUTABLE)
    add_test(NAME MutationTesting COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tools/testing/mutate.py
        --target ${PROJECT_SOURCE_DIR}/tools/testing/mutation_demo/target.cpp
        --test   ${PROJECT_SOURCE_DIR}/tools/testing/mutation_demo/test.cpp
        --cxx    ${CMAKE_CXX_COMPILER}
        --min-score 1.0)
    set_tests_properties(MutationTesting PROPERTIES TIMEOUT 60)

    # Deploy: validate the VGRE Helm chart (structural + helm lint when present).
    add_test(NAME HelmChart COMMAND ${_vgre_py}
        ${PROJECT_SOURCE_DIR}/deploy/helm/validate_chart.py)
    # helm lint + template can take >30 s on a loaded Windows runner.
    set_tests_properties(HelmChart PROPERTIES TIMEOUT 120)

    # Deploy: validate Terraform module + GitOps (ArgoCD/Kustomize/Flux) manifests.
    add_test(NAME IaCManifests COMMAND ${_vgre_py}
        ${PROJECT_SOURCE_DIR}/deploy/validate_iac.py)
    set_tests_properties(IaCManifests PROPERTIES TIMEOUT 30)
endif()

# PyTorch backend (§4.2): runs a real PyTorch program on VGRE via a PrivateUse1
# device (alloc/copy → emulated CUDA, matmul → emulated cuBLAS). Uses the project
# .venv python (which has torch); skipped if that interpreter isn't present. The
# first run JIT-compiles the extension against libtorch (hence the long timeout).
if(EXISTS ${PROJECT_SOURCE_DIR}/.venv/bin/python)
    add_test(NAME PyTorchBackend COMMAND ${PROJECT_SOURCE_DIR}/.venv/bin/python
        ${PROJECT_SOURCE_DIR}/frameworks/pytorch/test_vgre_backend.py)
    set_tests_properties(PyTorchBackend PROPERTIES TIMEOUT 600
        ENVIRONMENT "VGRE_BUILD_DIR=${CMAKE_BINARY_DIR}")

    # JAX end-to-end (§4.2 step 3): lower a jax.jit fn to StableHLO, translate it to
    # VGRE HLO via the builder C ABI, execute on the engine, and assert the result
    # matches jax's own CPU backend. Self-skips at runtime if jax isn't installed.
    add_test(NAME JaxStableHloBackend COMMAND ${PROJECT_SOURCE_DIR}/.venv/bin/python
        ${PROJECT_SOURCE_DIR}/frameworks/jax/test_jax_e2e.py)
    set_tests_properties(JaxStableHloBackend PROPERTIES TIMEOUT 300
        ENVIRONMENT "VGRE_BUILD_DIR=${CMAKE_BINARY_DIR}")

    # TensorFlow end-to-end (§4.2): XLA-compile a tf.function, dump its StableHLO in
    # an isolated subprocess (TF + jaxlib MLIR cannot co-load), translate to VGRE HLO
    # and execute, asserting against TF's own result. Self-skips if tf isn't present.
    add_test(NAME TensorFlowStableHloBackend COMMAND ${PROJECT_SOURCE_DIR}/.venv/bin/python
        ${PROJECT_SOURCE_DIR}/frameworks/tf/test_tf_e2e.py)
    set_tests_properties(TensorFlowStableHloBackend PROPERTIES TIMEOUT 400
        ENVIRONMENT "VGRE_BUILD_DIR=${CMAKE_BINARY_DIR}")

    # Keras 3 high-level models end-to-end (§4.2): full CNN / BatchNorm & LayerNorm
    # MLPs / a Transformer (MultiHeadAttention) block lowered via the Keras JAX
    # backend and run on VGRE vs Keras. Self-skips if keras isn't installed.
    add_test(NAME KerasModelsBackend COMMAND ${PROJECT_SOURCE_DIR}/.venv/bin/python
        ${PROJECT_SOURCE_DIR}/frameworks/keras/test_keras_e2e.py)
    set_tests_properties(KerasModelsBackend PROPERTIES TIMEOUT 500
        ENVIRONMENT "VGRE_BUILD_DIR=${CMAKE_BINARY_DIR}")
endif()

# WASM target (§3.3): compile VGRE compute kernels to wasm32 (clang) and run them
# in a WebAssembly sandbox (node). The test self-skips if clang can't target wasm.
find_program(NODE_EXE NAMES node nodejs)
if(NODE_EXE)
    add_test(NAME WasmKernels COMMAND ${NODE_EXE} ${PROJECT_SOURCE_DIR}/frameworks/wasm/test_wasm.mjs)
    set_tests_properties(WasmKernels PROPERTIES TIMEOUT 60)
endif()

# RISC-V target (§3.3): cross-compile the same kernels to riscv64 and run them
# under QEMU. Self-skips if the riscv64 toolchain / qemu-riscv64 isn't installed.
if(Python3_EXECUTABLE)
    add_test(NAME RiscvKernels COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/frameworks/riscv/test_riscv.py)
    set_tests_properties(RiscvKernels PROPERTIES TIMEOUT 60)
endif()

# Compliance: tamper-evident audit log + GDPR crypto-erasure.
add_executable(test_audit_log compliance/test_audit_log.cpp)
target_link_libraries(test_audit_log PRIVATE vgre)
add_test(NAME ComplianceAuditLog COMMAND test_audit_log)
set_tests_properties(ComplianceAuditLog PROPERTIES TIMEOUT 30)

# Compliance: data classification + policy-as-code engine.
add_executable(test_policy_engine compliance/test_policy_engine.cpp)
target_link_libraries(test_policy_engine PRIVATE vgre)
add_test(NAME CompliancePolicyEngine COMMAND test_policy_engine)
set_tests_properties(CompliancePolicyEngine PROPERTIES TIMEOUT 30)

# Secrets: sealed, versioned secret store (rotation + access policy).
add_executable(test_secret_store secrets/test_secret_store.cpp)
target_link_libraries(test_secret_store PRIVATE vgre)
add_test(NAME SecretsStore COMMAND test_secret_store)
set_tests_properties(SecretsStore PROPERTIES TIMEOUT 30)

# Backup / DR: content-addressed snapshot archive.
add_executable(test_backup_archive backup/test_backup_archive.cpp)
target_link_libraries(test_backup_archive PRIVATE vgre)
add_test(NAME BackupArchive COMMAND test_backup_archive)
set_tests_properties(BackupArchive PROPERTIES TIMEOUT 30)

# MIG: multi-instance GPU partitioning (multi-tenant isolation).
add_executable(test_mig mig/test_mig.cpp)
target_link_libraries(test_mig PRIVATE vgre)
add_test(NAME MigPartitioning COMMAND test_mig)
set_tests_properties(MigPartitioning PROPERTIES TIMEOUT 30)

# Fuzzing: deterministic smoke test over the JSON/JWT/PTX fuzz-target cores.
add_executable(test_fuzz_smoke fuzzing/test_fuzz_smoke.cpp)
target_link_libraries(test_fuzz_smoke PRIVATE vgre_fuzz_targets)
add_test(NAME FuzzSmoke COMMAND test_fuzz_smoke)
set_tests_properties(FuzzSmoke PROPERTIES TIMEOUT 60)

# PQC: FIPS-202 Keccak KATs + ML-KEM-768 (FIPS 203) + X25519 hybrid KEM.
add_executable(test_pqc pqc/test_pqc.cpp)
target_link_libraries(test_pqc PRIVATE vgre)
add_test(NAME PostQuantumKEM COMMAND test_pqc)
set_tests_properties(PostQuantumKEM PROPERTIES TIMEOUT 60)

# XLA HLO interpreter (§4.2): the compute engine JAX/TF/PyTorch-XLA lower into.
add_executable(test_hlo xla/test_hlo.cpp)
target_link_libraries(test_hlo PRIVATE vgre)
add_test(NAME XlaHloInterpreter COMMAND test_hlo)
set_tests_properties(XlaHloInterpreter PROPERTIES TIMEOUT 30)
# HLO Reduce: every rank 1-4 shape / reduced-dimension subset / kind, bit for bit
# against a row-major reference (NaN, inf, -0 included); timing printed.
add_executable(test_hlo_reduce xla/test_hlo_reduce.cpp)
target_link_libraries(test_hlo_reduce PRIVATE vgre)
add_test(NAME XlaHloReduce COMMAND test_hlo_reduce)
set_tests_properties(XlaHloReduce PROPERTIES TIMEOUT 120)
# HLO integer arithmetic on exact I32 / I64 tensors (wrap, truncating division, exact
# compares) instead of rejecting it; integer + float still rejected.
add_executable(test_hlo_int_arith xla/test_hlo_int_arith.cpp)
target_link_libraries(test_hlo_int_arith PRIVATE vgre)
add_test(NAME XlaHloIntArith COMMAND test_hlo_int_arith)
set_tests_properties(XlaHloIntArith PROPERTIES TIMEOUT 60)
# Fused elementwise regions (incl. block evaluation) == materialized evaluation over
# random DAGs of every elementwise op, scalar operands, special values, block/chunk edges.
add_executable(test_hlo_elementwise_fuzz xla/test_hlo_elementwise_fuzz.cpp)
target_link_libraries(test_hlo_elementwise_fuzz PRIVATE vgre)
add_test(NAME XlaHloElementwiseFuzz COMMAND test_hlo_elementwise_fuzz)
set_tests_properties(XlaHloElementwiseFuzz PROPERTIES TIMEOUT 120)

# Native code for fused HLO regions: every op at every executable code shape
# (SSE / AVX lanes, System V / Win64) against the materialized evaluator.
add_executable(test_fusion_jit xla/test_fusion_jit.cpp)
target_link_libraries(test_fusion_jit PRIVATE vgre)
add_test(NAME XlaFusionJit COMMAND test_fusion_jit)
# Fused regions on the Vulkan tier (lavapipe/MoltenVK in CI; skips the GPU checks without a device).
add_executable(test_fusion_gpu xla/test_fusion_gpu.cpp)
target_link_libraries(test_fusion_gpu PRIVATE vgre)
add_test(NAME XlaFusionGpu COMMAND test_fusion_gpu)
set_tests_properties(XlaFusionJit PROPERTIES TIMEOUT 120)

# evaluate(std::vector<Literal>&&): f32 parameters taken over instead of copied.
add_executable(test_hlo_param_takeover xla/test_hlo_param_takeover.cpp)
target_link_libraries(test_hlo_param_takeover PRIVATE vgre)
add_test(NAME XlaHloParamTakeover COMMAND test_hlo_param_takeover)

# XLA executable C ABI: serialize → compile → execute (PJRT lifecycle substrate).
add_executable(test_xla_c_api xla/test_xla_c_api.cpp)
target_link_libraries(test_xla_c_api PRIVATE vgre)
add_test(NAME XlaExecutableCApi COMMAND test_xla_c_api)
set_tests_properties(XlaExecutableCApi PROPERTIES TIMEOUT 30)

# From-scratch HNSW ANN index (local-RAG retrieval): recall@10 vs brute force,
# self-retrieval, save/load roundtrip, error paths — cosine + squared-L2.
add_executable(test_vector_index xla/test_vector_index.cpp)
target_link_libraries(test_vector_index PRIVATE vgre)
add_test(NAME XlaVectorIndex COMMAND test_vector_index)
set_tests_properties(XlaVectorIndex PROPERTIES TIMEOUT 60)

# Work-stealing thread pool: parallel coverage, reentrancy, concurrent jobs.
add_executable(test_thread_pool xla/test_thread_pool.cpp)
target_link_libraries(test_thread_pool PRIVATE vgre Threads::Threads)
add_test(NAME XlaThreadPool COMMAND test_thread_pool)
set_tests_properties(XlaThreadPool PROPERTIES TIMEOUT 60)

# Real BLAS/tiled GEMM: correctness (all transpose combos + batched) + >=10x
# throughput vs the naive triple loop (milestone L2).
add_executable(test_blas_gemm xla/test_blas_gemm.cpp)
target_link_libraries(test_blas_gemm PRIVATE vgre Threads::Threads)
add_test(NAME XlaBlasGemm COMMAND test_blas_gemm)
set_tests_properties(XlaBlasGemm PROPERTIES TIMEOUT 120)

# In-tree bf16 GEMM: bf16 storage, f32 accumulation — correctness vs a double
# ground truth computed from the same bf16-rounded inputs.
# Small-M (decode GEMV) path of the in-tree GEMM: bit-identical to the blocked GEMM.
add_executable(test_gemm_small_m xla/test_gemm_small_m.cpp)
target_link_libraries(test_gemm_small_m PRIVATE vgre Threads::Threads)
add_test(NAME XlaGemmSmallM COMMAND test_gemm_small_m)
set_tests_properties(XlaGemmSmallM PROPERTIES TIMEOUT 120)
add_test(NAME XlaGemmSmallMOddBlocking COMMAND test_gemm_small_m)
set_tests_properties(XlaGemmSmallMOddBlocking PROPERTIES TIMEOUT 120 ENVIRONMENT "VGRE_GEMM_BLOCKING=112,30,80")

add_executable(test_thread_pool_numa xla/test_thread_pool_numa.cpp)
target_link_libraries(test_thread_pool_numa PRIVATE vgre Threads::Threads)
add_test(NAME XlaThreadPoolNuma COMMAND test_thread_pool_numa)

add_executable(test_gemm_bf16 xla/test_gemm_bf16.cpp)
target_link_libraries(test_gemm_bf16 PRIVATE vgre Threads::Threads)
add_test(NAME XlaGemmBf16 COMMAND test_gemm_bf16)
set_tests_properties(XlaGemmBf16 PROPERTIES TIMEOUT 120)

# VGRE-Autograd: reverse-mode autodiff; every backward rule checked vs a central
# finite difference of the same forward graph.
add_executable(test_autograd xla/test_autograd.cpp)
target_link_libraries(test_autograd PRIVATE vgre Threads::Threads)
add_test(NAME XlaAutograd COMMAND test_autograd)
set_tests_properties(XlaAutograd PROPERTIES TIMEOUT 120)

# Vision ops: conv2d / max_pool2d gradients + a real CNN that learns quadrant
# classification (the autograd engine is general, not transformer-only).
add_executable(test_conv xla/test_conv.cpp)
target_link_libraries(test_conv PRIVATE vgre Threads::Threads)
add_test(NAME XlaConv COMMAND test_conv)
set_tests_properties(XlaConv PROPERTIES TIMEOUT 180)

# VGRE-Train: AdamW on a quadratic + overfitting a 1-layer transformer end-to-end
# (proves autograd + attention + optimizer actually learn).
add_executable(test_train xla/test_train.cpp)
target_link_libraries(test_train PRIVATE vgre Threads::Threads)
add_test(NAME XlaTrain COMMAND test_train)
set_tests_properties(XlaTrain PROPERTIES TIMEOUT 180)

# VGRE-LM: a real multi-layer Llama-style GPT — train to memorize a sequence,
# greedily regenerate it, and check the ~100M-config parameter count.
add_executable(test_model xla/test_model.cpp)
target_link_libraries(test_model PRIVATE vgre Threads::Threads)
add_test(NAME XlaModel COMMAND test_model)
# Runs several independent 300-step training loops (baseline, a fresh "serve"
# copy, flash-attention, weight-tied) plus KV-cache/bf16/int8/sampling checks —
# substantially more work than sibling Xla tests. Measured up to ~300s+ on a
# loaded/weak host, so 240s is too tight; verified functionally correct
# (deterministic PASS) standalone and under synthetic contention every time —
# the one observed failure under full-suite load was a timing flake, not a
# reproducible logic bug.
set_tests_properties(XlaModel PROPERTIES TIMEOUT 480)

# Batched prefill == sequential prefill, bit-identical (fp32/bf16/int8).
add_executable(test_batched_prefill xla/test_batched_prefill.cpp)
target_link_libraries(test_batched_prefill PRIVATE vgre Threads::Threads)
add_test(NAME XlaBatchedPrefill COMMAND test_batched_prefill)
set_tests_properties(XlaBatchedPrefill PROPERTIES TIMEOUT 60)

add_executable(test_batch_decoder xla/test_batch_decoder.cpp)
target_link_libraries(test_batch_decoder PRIVATE vgre Threads::Threads)
add_test(NAME XlaBatchDecoder COMMAND test_batch_decoder)

# Shared-weight recurrent depth: unrolled equivalence, gradients, early exit.
add_executable(test_recurrent_depth xla/test_recurrent_depth.cpp)
target_link_libraries(test_recurrent_depth PRIVATE vgre Threads::Threads)
add_test(NAME XlaRecurrentDepth COMMAND test_recurrent_depth)
set_tests_properties(XlaRecurrentDepth PROPERTIES TIMEOUT 300)

# Routed MoE experts on the Vulkan compute tier vs the CPU tier, every MoE layout
# and weight format (lavapipe/MoltenVK in CI; checks the refusal without a device).
add_executable(test_moe_vulkan xla/test_moe_vulkan.cpp)
target_link_libraries(test_moe_vulkan PRIVATE vgre Threads::Threads)
add_test(NAME XlaMoeVulkan COMMAND test_moe_vulkan)
set_tests_properties(XlaMoeVulkan PROPERTIES TIMEOUT 600 RUN_SERIAL TRUE)
set_tests_properties(XlaBatchDecoder PROPERTIES TIMEOUT 120)

add_executable(test_sliding_window xla/test_sliding_window.cpp)
target_link_libraries(test_sliding_window PRIVATE vgre Threads::Threads)
add_test(NAME XlaSlidingWindow COMMAND test_sliding_window)
set_tests_properties(XlaSlidingWindow PROPERTIES TIMEOUT 120)

add_executable(test_phi3_loader xla/test_phi3_loader.cpp)
target_link_libraries(test_phi3_loader PRIVATE vgre Threads::Threads)
add_test(NAME XlaPhi3Loader COMMAND test_phi3_loader ${CMAKE_SOURCE_DIR}/tests/data/phi3_tiny)
add_executable(test_gemma_loader xla/test_gemma_loader.cpp)
target_link_libraries(test_gemma_loader PRIVATE vgre Threads::Threads)
add_test(NAME XlaGemmaLoader COMMAND test_gemma_loader ${CMAKE_SOURCE_DIR}/tests/data/gemma_tiny)
add_executable(test_rope_scaling xla/test_rope_scaling.cpp)
target_link_libraries(test_rope_scaling PRIVATE vgre Threads::Threads)
add_test(NAME XlaRopeScaling COMMAND test_rope_scaling ${CMAKE_SOURCE_DIR}/tests/data/rope_tiny)
add_executable(test_moe_loader xla/test_moe_loader.cpp)
target_link_libraries(test_moe_loader PRIVATE vgre Threads::Threads)
add_test(NAME XlaMoeLoader COMMAND test_moe_loader ${CMAKE_SOURCE_DIR}/tests/data/moe_tiny)
add_executable(test_hybrid_loader xla/test_hybrid_loader.cpp)
target_link_libraries(test_hybrid_loader PRIVATE vgre Threads::Threads)
add_test(NAME XlaHybridLoader COMMAND test_hybrid_loader ${CMAKE_SOURCE_DIR}/tests/data/hybrid_tiny)
add_executable(test_qwen3next_loader xla/test_qwen3next_loader.cpp)
target_link_libraries(test_qwen3next_loader PRIVATE vgre Threads::Threads)
add_test(NAME XlaQwen3NextLoader COMMAND test_qwen3next_loader ${CMAKE_SOURCE_DIR}/tests/data/qwen3next_tiny)
add_executable(test_mamba1_loader xla/test_mamba1_loader.cpp)
target_link_libraries(test_mamba1_loader PRIVATE vgre Threads::Threads)
add_test(NAME XlaMamba1Loader COMMAND test_mamba1_loader ${CMAKE_SOURCE_DIR}/tests/data/mamba1_tiny)
add_executable(test_granite_loader xla/test_granite_loader.cpp)
target_link_libraries(test_granite_loader PRIVATE vgre Threads::Threads)
add_test(NAME XlaGraniteLoader COMMAND test_granite_loader ${CMAKE_SOURCE_DIR}/tests/data/granite_tiny)
add_executable(test_falcon_h1_loader xla/test_falcon_h1_loader.cpp)
target_link_libraries(test_falcon_h1_loader PRIVATE vgre Threads::Threads)
add_test(NAME XlaFalconH1Loader COMMAND test_falcon_h1_loader ${CMAKE_SOURCE_DIR}/tests/data/falcon_h1_tiny)
add_executable(test_kimi_linear_loader xla/test_kimi_linear_loader.cpp)
target_link_libraries(test_kimi_linear_loader PRIVATE vgre Threads::Threads)
add_test(NAME XlaKimiLinearLoader COMMAND test_kimi_linear_loader ${CMAKE_SOURCE_DIR}/tests/data/kimi_linear_tiny)

# vgre_lm C ABI: speculative decode lossless + batched-prefill toggle.
add_executable(test_lm_c_api xla/test_lm_c_api.cpp)
target_link_libraries(test_lm_c_api PRIVATE vgre Threads::Threads)
add_test(NAME XlaLmCApi COMMAND test_lm_c_api)
set_tests_properties(XlaLmCApi PROPERTIES TIMEOUT 60)

# HF Llama safetensors loader: verified against a self-contained HF reference.
add_executable(test_hf_loader xla/test_hf_loader.cpp)
target_link_libraries(test_hf_loader PRIVATE vgre Threads::Threads)
add_test(NAME XlaHfLoader COMMAND test_hf_loader)
set_tests_properties(XlaHfLoader PROPERTIES TIMEOUT 60)

# Grouped-query attention: repeat_kv gradient + native-GQA == replicated-MHA.
add_executable(test_gqa xla/test_gqa.cpp)
target_link_libraries(test_gqa PRIVATE vgre Threads::Threads)
add_test(NAME XlaGqa COMMAND test_gqa)
set_tests_properties(XlaGqa PROPERTIES TIMEOUT 30)

# VGRE-LM full pipeline: real text → BPE → train → checkpoint round-trip →
# generate + decode (all offline, embedded public-domain corpus).
add_executable(test_lm_pipeline xla/test_lm_pipeline.cpp)
target_link_libraries(test_lm_pipeline PRIVATE vgre Threads::Threads)
add_test(NAME XlaLmPipeline COMMAND test_lm_pipeline)
set_tests_properties(XlaLmPipeline PROPERTIES TIMEOUT 240)

# Memory-mapped safetensors checkpoint loader (F32/F16/BF16/E4M3 FP8/int dtypes) — L1.
add_executable(test_safetensors xla/test_safetensors.cpp)
target_link_libraries(test_safetensors PRIVATE vgre)
add_test(NAME XlaSafetensors COMMAND test_safetensors)
set_tests_properties(XlaSafetensors PROPERTIES TIMEOUT 30)

# bf16/f16 native Literal storage (the rest of L1) — half-width weights + engine
# decompression; matmul with bf16 params matches fp32.
add_executable(test_bf16_literal xla/test_bf16_literal.cpp)
target_link_libraries(test_bf16_literal PRIVATE vgre)
add_test(NAME XlaBf16Literal COMMAND test_bf16_literal)
set_tests_properties(XlaBf16Literal PROPERTIES TIMEOUT 30)

# int4/GGUF (L3): Q8_0/Q4_0/Q4_1 block dequant, native quantized Literal storage,
# memory-mapped GGUF loader, int4 weight through the engine.
add_executable(test_gguf_quant xla/test_gguf_quant.cpp)
target_link_libraries(test_gguf_quant PRIVATE vgre)
add_test(NAME XlaGgufQuant COMMAND test_gguf_quant)
# This test compares vector and scalar GEMM paths bit-for-bit. Match the GEMM
# source's non-contracting multiply/add semantics on FMA-capable targets.
if(MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set_source_files_properties(xla/test_gguf_quant.cpp
        PROPERTIES COMPILE_OPTIONS /clang:-ffp-contract=off)
elseif(MSVC)
    set_source_files_properties(xla/test_gguf_quant.cpp
        PROPERTIES COMPILE_OPTIONS /fp:precise)
else()
    set_source_files_properties(xla/test_gguf_quant.cpp
        PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()

add_executable(test_gguf_metadata_c_api xla/test_gguf_metadata_c_api.cpp)
target_link_libraries(test_gguf_metadata_c_api PRIVATE vgre)
add_test(NAME XlaGgufMetadataCAPI COMMAND test_gguf_metadata_c_api)
add_executable(test_gguf_c_api unit/test_gguf_c_api.c)
target_link_libraries(test_gguf_c_api PRIVATE vgre)
add_test(NAME XlaGgufCAPI COMMAND test_gguf_c_api)
set_tests_properties(XlaGgufQuant PROPERTIES TIMEOUT 30)
set_tests_properties(XlaGgufMetadataCAPI XlaGgufCAPI PROPERTIES TIMEOUT 30)

# Dequant-inside-the-GEMM (L3): gemm_q == gemm_f32(dequant) without materializing
# the full f32 weight.
add_executable(test_quant_gemm xla/test_quant_gemm.cpp)
target_link_libraries(test_quant_gemm PRIVATE vgre Threads::Threads)
add_test(NAME XlaQuantGemm COMMAND test_quant_gemm)
set_tests_properties(XlaQuantGemm PROPERTIES TIMEOUT 30)

# GPTQ / AWQ 4-bit safetensors weight dequant (L3): round-trip vs canonical pack.
add_executable(test_gptq xla/test_gptq.cpp)
target_link_libraries(test_gptq PRIVATE vgre)
add_test(NAME XlaGptq COMMAND test_gptq)
set_tests_properties(XlaGptq PROPERTIES TIMEOUT 30)

# Generation (L4): samplers + autoregressive loop + paged KV-cache integration.
add_executable(test_generation xla/test_generation.cpp)
target_link_libraries(test_generation PRIVATE vgre)
add_test(NAME XlaGeneration COMMAND test_generation)
set_tests_properties(XlaGeneration PROPERTIES TIMEOUT 30)

# Byte-level BPE tokenizer (L4 text front end): train / encode / decode.
add_executable(test_tokenizer xla/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE vgre)
add_test(NAME XlaTokenizer COMMAND test_tokenizer)
set_tests_properties(XlaTokenizer PROPERTIES TIMEOUT 30)

# In-tree JSON (vgre::common::json): parser + serializer completeness, so the
# engine needs no third-party JSON dependency (Track Z).
add_executable(test_json common/test_json.cpp)
target_link_libraries(test_json PRIVATE vgre Threads::Threads)
add_test(NAME CommonJson COMMAND test_json)
set_tests_properties(CommonJson PROPERTIES TIMEOUT 30)

# Track Z (Zero-Burden Engine): the from-scratch CUDA-C front-end lexer.
add_executable(test_cuda_lexer compiler/test_cuda_lexer.cpp)
target_link_libraries(test_cuda_lexer PRIVATE vgre Threads::Threads)
add_test(NAME CudaLexer COMMAND test_cuda_lexer)
set_tests_properties(CudaLexer PROPERTIES TIMEOUT 30)

# Track Z: the CUDA-C front-end parser -> AST.
add_executable(test_cuda_parser compiler/test_cuda_parser.cpp)
target_link_libraries(test_cuda_parser PRIVATE vgre Threads::Threads)
add_test(NAME CudaParser COMMAND test_cuda_parser)
set_tests_properties(CudaParser PROPERTIES TIMEOUT 30)

# Track Z: END-TO-END — CUDA-C source -> our PTX -> interpreter backend, no LLVM.
add_executable(test_cuda_e2e compiler/test_cuda_e2e.cpp)
target_link_libraries(test_cuda_e2e PRIVATE vgre Threads::Threads)
add_test(NAME CudaEndToEnd COMMAND test_cuda_e2e)
set_tests_properties(CudaEndToEnd PROPERTIES TIMEOUT 30)

# Track Z: broader CUDA-C subset — shared memory, __syncthreads, loops, ++/--,
# math intrinsics, all end-to-end with no LLVM.
add_executable(test_cuda_subset compiler/test_cuda_subset.cpp)
target_link_libraries(test_cuda_subset PRIVATE vgre Threads::Threads)
add_test(NAME CudaSubset COMMAND test_cuda_subset)
set_tests_properties(CudaSubset PROPERTIES TIMEOUT 30)

# Track Z: ternary ?:, C-style casts, expanded intrinsics — verified on BOTH the
# interpreter and the compiled tier.
add_executable(test_cuda_subset2 compiler/test_cuda_subset2.cpp)
target_link_libraries(test_cuda_subset2 PRIVATE vgre Threads::Threads)
add_test(NAME CudaSubset2 COMMAND test_cuda_subset2)
set_tests_properties(CudaSubset2 PROPERTIES TIMEOUT 30)

# Track Z: atomicAdd (histogram/scatter-reduce) on both tiers.
add_executable(test_cuda_atomic compiler/test_cuda_atomic.cpp)
target_link_libraries(test_cuda_atomic PRIVATE vgre Threads::Threads)
add_test(NAME CudaAtomic COMMAND test_cuda_atomic)
set_tests_properties(CudaAtomic PROPERTIES TIMEOUT 30)

# Track Z: double precision — compiled tier runs it; codegen rejects cleanly.
add_executable(test_cuda_double compiler/test_cuda_double.cpp)
target_link_libraries(test_cuda_double PRIVATE vgre Threads::Threads)
add_test(NAME CudaDouble COMMAND test_cuda_double)
set_tests_properties(CudaDouble PROPERTIES TIMEOUT 30)

# Track Z: a real GEMM kernel on both tiers (no LLVM).
add_executable(test_cuda_gemm compiler/test_cuda_gemm.cpp)
target_link_libraries(test_cuda_gemm PRIVATE vgre Threads::Threads)
add_test(NAME CudaGemm COMMAND test_cuda_gemm)
set_tests_properties(CudaGemm PROPERTIES TIMEOUT 60)

# Track Z: tiled shared-memory GEMM (cooperative __syncthreads) on the interpreter.
add_executable(test_cuda_gemm_tiled compiler/test_cuda_gemm_tiled.cpp)
target_link_libraries(test_cuda_gemm_tiled PRIVATE vgre Threads::Threads)
add_test(NAME CudaGemmTiled COMMAND test_cuda_gemm_tiled)
set_tests_properties(CudaGemmTiled PROPERTIES TIMEOUT 60)

# Track Z: __device__ helper functions (inlined) on the interpreter tier.
add_executable(test_cuda_device_fn compiler/test_cuda_device_fn.cpp)
target_link_libraries(test_cuda_device_fn PRIVATE vgre Threads::Threads)
add_test(NAME CudaDeviceFn COMMAND test_cuda_device_fn)
set_tests_properties(CudaDeviceFn PROPERTIES TIMEOUT 30)

add_executable(test_cuda_recursion compiler/test_cuda_recursion.cpp)
target_link_libraries(test_cuda_recursion PRIVATE vgre Threads::Threads)
add_test(NAME CudaRecursion COMMAND test_cuda_recursion)
set_tests_properties(CudaRecursion PROPERTIES TIMEOUT 30)

add_executable(test_ptx_mul64hi compiler/test_ptx_mul64hi.cpp)
target_link_libraries(test_ptx_mul64hi PRIVATE vgre Threads::Threads)
add_test(NAME PtxMul64Hi COMMAND test_ptx_mul64hi)
set_tests_properties(PtxMul64Hi PROPERTIES TIMEOUT 30)

# Track Z: by-value struct kernel parameters (interpreter tier).
add_executable(test_cuda_struct compiler/test_cuda_struct.cpp)
target_link_libraries(test_cuda_struct PRIVATE vgre Threads::Threads)
add_test(NAME CudaStruct COMMAND test_cuda_struct)
set_tests_properties(CudaStruct PROPERTIES TIMEOUT 30)

# Track Z: per-thread local (.local) arrays — register scratch (interpreter tier).
add_executable(test_cuda_local_array compiler/test_cuda_local_array.cpp)
target_link_libraries(test_cuda_local_array PRIVATE vgre Threads::Threads)
add_test(NAME CudaLocalArray COMMAND test_cuda_local_array)
set_tests_properties(CudaLocalArray PROPERTIES TIMEOUT 30)

# Track Z: flash-attention capstone (shared tiles + local acc + online softmax).
add_executable(test_cuda_flash_attention compiler/test_cuda_flash_attention.cpp)
target_link_libraries(test_cuda_flash_attention PRIVATE vgre Threads::Threads)
add_test(NAME CudaFlashAttention COMMAND test_cuda_flash_attention)
set_tests_properties(CudaFlashAttention PROPERTIES TIMEOUT 30)

# Track Z: multi-dimensional array syntax (2D __shared__ tiles + 2D local arrays).
add_executable(test_cuda_array2d compiler/test_cuda_array2d.cpp)
target_link_libraries(test_cuda_array2d PRIVATE vgre Threads::Threads)
add_test(NAME CudaArray2D COMMAND test_cuda_array2d)
set_tests_properties(CudaArray2D PROPERTIES TIMEOUT 30)

# Track Z: warp-shuffle intrinsics (__shfl[_up|_down|_xor]_sync) on the interpreter.
add_executable(test_cuda_warp_shuffle compiler/test_cuda_warp_shuffle.cpp)
target_link_libraries(test_cuda_warp_shuffle PRIVATE vgre Threads::Threads)
add_test(NAME CudaWarpShuffle COMMAND test_cuda_warp_shuffle)
set_tests_properties(CudaWarpShuffle PROPERTIES TIMEOUT 30)
# The same cases with the SSA tier on its portable evaluator (what hosts without a native
# SSA emitter run).
add_test(NAME CudaWarpShuffleSsaEvaluator COMMAND test_cuda_warp_shuffle)
set_tests_properties(CudaWarpShuffleSsaEvaluator PROPERTIES TIMEOUT 30 ENVIRONMENT "VGRE_SSA_NATIVE=0")

# Legacy (pre-CUDA-9) warp intrinsics without a mask (__shfl*/__ballot/__any/__all),
# desugared to the _sync forms by the parser.
add_executable(test_cuda_warp_legacy compiler/test_cuda_warp_legacy.cpp)
target_link_libraries(test_cuda_warp_legacy PRIVATE vgre Threads::Threads)
add_test(NAME CudaWarpLegacy COMMAND test_cuda_warp_legacy)
set_tests_properties(CudaWarpLegacy PROPERTIES TIMEOUT 30)

# Mul-free ternary GEMM: correctness gate (+ prints the CPU timing evidence).
# Small dims keep it fast; the tool itself is in tools/ and reruns at any size.
add_test(NAME BenchTernaryGemm COMMAND bench_ternary_gemm 16 256 256 5)
# Roofline benchmark smoke run (small sizes; numbers reported, never asserted).
add_test(NAME BenchRooflineSmoke COMMAND bench_roofline --quick)
# Quantized GEMM benchmark checks bitwise agreement with the scalar path before timing.
add_test(NAME BenchQuantGemmSmoke COMMAND bench_quant_gemm --quick --iters 1)
# HLO fusion benchmark checks bitwise agreement with materialized evaluation before timing.
add_test(NAME BenchHloFusionSmoke COMMAND bench_hlo_fusion --quick --iters 1)
set_tests_properties(BenchRooflineSmoke PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
set_tests_properties(BenchTernaryGemm PROPERTIES TIMEOUT 30)
set_tests_properties(BenchQuantGemmSmoke PROPERTIES TIMEOUT 30)
set_tests_properties(BenchHloFusionSmoke PROPERTIES TIMEOUT 30)

# 2-bit packed ternary weight-only inference wired into the GPT decode path.
add_executable(test_ternary_inference xla/test_ternary_inference.cpp)
target_link_libraries(test_ternary_inference PRIVATE vgre Threads::Threads)
add_test(NAME TernaryInference COMMAND test_ternary_inference)
set_tests_properties(TernaryInference PROPERTIES TIMEOUT 30)

# Track Z / Stage 3.2: 64-bit warp shuffle (double / long) — split into two .b32
# shuffles + recombine. Frontend-only (interpreter), so it runs in the LLVM-free
# build too.
add_executable(test_cuda_warp_shuffle64 compiler/test_cuda_warp_shuffle64.cpp)
target_link_libraries(test_cuda_warp_shuffle64 PRIVATE vgre Threads::Threads)
add_test(NAME CudaWarpShuffle64 COMMAND test_cuda_warp_shuffle64)
set_tests_properties(CudaWarpShuffle64 PROPERTIES TIMEOUT 30)

# Track Z / Stage 3.2: warp vote/ballot (__ballot_sync/__any_sync/__all_sync).
# Frontend + interpreter rendezvous, so it runs in the LLVM-free build too.
add_executable(test_cuda_warp_vote compiler/test_cuda_warp_vote.cpp)
target_link_libraries(test_cuda_warp_vote PRIVATE vgre Threads::Threads)
add_test(NAME CudaWarpVote COMMAND test_cuda_warp_vote)
set_tests_properties(CudaWarpVote PROPERTIES TIMEOUT 30)

add_executable(test_cuda_warp_divergent compiler/test_cuda_warp_divergent.cpp)
target_link_libraries(test_cuda_warp_divergent PRIVATE vgre Threads::Threads)
add_test(NAME CudaWarpDivergent COMMAND test_cuda_warp_divergent)
set_tests_properties(CudaWarpDivergent PROPERTIES TIMEOUT 60)

# Track Z / Stage 3.2: bit-count intrinsics (__popc/__popcll/__clz/__clzll) +
# the ballot-popc active-lane-count idiom. Frontend + interpreter, LLVM-free too.
add_executable(test_cuda_bit_intrinsics compiler/test_cuda_bit_intrinsics.cpp)
target_link_libraries(test_cuda_bit_intrinsics PRIVATE vgre Threads::Threads)
add_test(NAME CudaBitIntrinsics COMMAND test_cuda_bit_intrinsics)
set_tests_properties(CudaBitIntrinsics PROPERTIES TIMEOUT 30)

# Track Z / Stage 3.2: extra float math intrinsics (exp2/log2/tanh). Frontend +
# interpreter, so it runs in the LLVM-free build too.
add_executable(test_cuda_math_intrinsics compiler/test_cuda_math_intrinsics.cpp)
target_link_libraries(test_cuda_math_intrinsics PRIVATE vgre Threads::Threads)
add_test(NAME CudaMathIntrinsics COMMAND test_cuda_math_intrinsics)
set_tests_properties(CudaMathIntrinsics PROPERTIES TIMEOUT 30)

# Track Z / Stage 3.2: atomic RMW family (min/max/exch/cas/and/or/xor/sub).
# Frontend + interpreter + shared atomic_rmw.h; runs in the LLVM-free build too.
add_executable(test_cuda_atomics compiler/test_cuda_atomics.cpp)
target_link_libraries(test_cuda_atomics PRIVATE vgre Threads::Threads)
add_test(NAME CudaAtomics COMMAND test_cuda_atomics)
set_tests_properties(CudaAtomics PROPERTIES TIMEOUT 30)

# Track Z / Stage 3.2: warp-sync primitives (__activemask/__syncwarp).
# Frontend + interpreter rendezvous; runs in the LLVM-free build too.
add_executable(test_cuda_warp_sync compiler/test_cuda_warp_sync.cpp)
target_link_libraries(test_cuda_warp_sync PRIVATE vgre Threads::Threads)
add_test(NAME CudaWarpSync COMMAND test_cuda_warp_sync)
set_tests_properties(CudaWarpSync PROPERTIES TIMEOUT 30)

# Track Z / Stage 3.2: bit-reinterpret intrinsics (__float_as_int/int_as_float/…).
# Frontend-only (mov.b bitcast); runs in the LLVM-free build too.
add_executable(test_cuda_reinterpret compiler/test_cuda_reinterpret.cpp)
target_link_libraries(test_cuda_reinterpret PRIVATE vgre Threads::Threads)
add_test(NAME CudaReinterpret COMMAND test_cuda_reinterpret)
set_tests_properties(CudaReinterpret PROPERTIES TIMEOUT 30)

# Track Z / Stage 3.2: rounding-mode conversions (__float2int_{rn,rz,ru,rd}/…).
# Frontend (cvt) + interpreter floor/ceil modes; runs in the LLVM-free build too.
add_executable(test_cuda_convert compiler/test_cuda_convert.cpp)
target_link_libraries(test_cuda_convert PRIVATE vgre Threads::Threads)
add_test(NAME CudaConvert COMMAND test_cuda_convert)
set_tests_properties(CudaConvert PROPERTIES TIMEOUT 30)

# Track Z / Stage 3.2: dynamic shared memory (extern __shared__, launch-sized).
# Parser + codegen + interpreter arena sizing; runs in the LLVM-free build too.
add_executable(test_cuda_dynamic_shared compiler/test_cuda_dynamic_shared.cpp)
target_link_libraries(test_cuda_dynamic_shared PRIVATE vgre Threads::Threads)
add_test(NAME CudaDynamicShared COMMAND test_cuda_dynamic_shared)
set_tests_properties(CudaDynamicShared PROPERTIES TIMEOUT 30)

# Track Z / Stage 3.2: half precision (__half type + __float2half/__half2float).
# Type system + codegen + interpreter cvt f16; runs in the LLVM-free build too.
add_executable(test_cuda_half compiler/test_cuda_half.cpp)
target_link_libraries(test_cuda_half PRIVATE vgre Threads::Threads)
add_test(NAME CudaHalf COMMAND test_cuda_half)
set_tests_properties(CudaHalf PROPERTIES TIMEOUT 30)

# __half on the compiled tier, bit-exact vs the interpreter.
add_executable(test_cuda_half_compiled compiler/test_cuda_half_compiled.cpp)
target_link_libraries(test_cuda_half_compiled PRIVATE vgre Threads::Threads)
add_test(NAME CudaHalfCompiled COMMAND test_cuda_half_compiled)
set_tests_properties(CudaHalfCompiled PROPERTIES TIMEOUT 120)

add_executable(test_cuda_half_math compiler/test_cuda_half_math.cpp)
target_link_libraries(test_cuda_half_math PRIVATE vgre Threads::Threads)
add_test(NAME CudaHalfMath COMMAND test_cuda_half_math)
set_tests_properties(CudaHalfMath PROPERTIES TIMEOUT 30)

add_executable(test_cuda_ldg compiler/test_cuda_ldg.cpp)
target_link_libraries(test_cuda_ldg PRIVATE vgre Threads::Threads)
add_test(NAME CudaLdg COMMAND test_cuda_ldg)
set_tests_properties(CudaLdg PROPERTIES TIMEOUT 30)

add_executable(test_cuda_rounded_arith compiler/test_cuda_rounded_arith.cpp)
target_link_libraries(test_cuda_rounded_arith PRIVATE vgre Threads::Threads)
add_test(NAME CudaRoundedArith COMMAND test_cuda_rounded_arith)
set_tests_properties(CudaRoundedArith PROPERTIES TIMEOUT 30)

add_executable(test_cuda_syncthreads_reduce compiler/test_cuda_syncthreads_reduce.cpp)
target_link_libraries(test_cuda_syncthreads_reduce PRIVATE vgre Threads::Threads)
add_test(NAME CudaSyncthreadsReduce COMMAND test_cuda_syncthreads_reduce)
set_tests_properties(CudaSyncthreadsReduce PROPERTIES TIMEOUT 30)

add_executable(test_cuda_warp_reduce compiler/test_cuda_warp_reduce.cpp)
target_link_libraries(test_cuda_warp_reduce PRIVATE vgre Threads::Threads)
add_test(NAME CudaWarpReduce COMMAND test_cuda_warp_reduce)
set_tests_properties(CudaWarpReduce PROPERTIES TIMEOUT 30)

add_executable(test_cuda_threadfence compiler/test_cuda_threadfence.cpp)
target_link_libraries(test_cuda_threadfence PRIVATE vgre Threads::Threads)
add_test(NAME CudaThreadfence COMMAND test_cuda_threadfence)
# Cross-block grid reductions need free thread-pool cores to make progress; under
# `-j` load the parallel CTAs starve and the test overruns its timeout. RUN_SERIAL
# gives it the machine to itself so it finishes in its usual ~5-10s.
set_tests_properties(CudaThreadfence PROPERTIES TIMEOUT 60 RUN_SERIAL TRUE)

add_executable(test_cuda_shared_scalar compiler/test_cuda_shared_scalar.cpp)
target_link_libraries(test_cuda_shared_scalar PRIVATE vgre Threads::Threads)
add_test(NAME CudaSharedScalar COMMAND test_cuda_shared_scalar)
set_tests_properties(CudaSharedScalar PROPERTIES TIMEOUT 30)

add_executable(test_cuda_unsigned compiler/test_cuda_unsigned.cpp)
target_link_libraries(test_cuda_unsigned PRIVATE vgre Threads::Threads)
add_test(NAME CudaUnsigned COMMAND test_cuda_unsigned)
set_tests_properties(CudaUnsigned PROPERTIES TIMEOUT 30)

add_executable(test_cuda_control_flow compiler/test_cuda_control_flow.cpp)
target_link_libraries(test_cuda_control_flow PRIVATE vgre Threads::Threads)
add_test(NAME CudaControlFlow COMMAND test_cuda_control_flow)
set_tests_properties(CudaControlFlow PROPERTIES TIMEOUT 30)

add_executable(test_cuda_compound_assign compiler/test_cuda_compound_assign.cpp)
target_link_libraries(test_cuda_compound_assign PRIVATE vgre Threads::Threads)
add_test(NAME CudaCompoundAssign COMMAND test_cuda_compound_assign)
set_tests_properties(CudaCompoundAssign PROPERTIES TIMEOUT 30)

# An indexed store evaluates its right-hand side once (side effects: atomics, j++).
add_executable(test_compiled_store_once compiler/test_compiled_store_once.cpp)
target_link_libraries(test_compiled_store_once PRIVATE vgre)
add_test(NAME CompiledStoreOnce COMMAND test_compiled_store_once)
set_tests_properties(CompiledStoreOnce PROPERTIES TIMEOUT 30)

# 64-bit integers, 64-bit switches, ~, and 64-bit/float warp matches on every CPU tier.
add_executable(test_cuda_int64 compiler/test_cuda_int64.cpp)
target_link_libraries(test_cuda_int64 PRIVATE vgre Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # the host reference wraps on signed overflow, as the device tiers do
    target_compile_options(test_cuda_int64 PRIVATE -fwrapv)
endif()
add_test(NAME CudaInt64 COMMAND test_cuda_int64)
add_executable(test_cuda_struct_arrays compiler/test_cuda_struct_arrays.cpp)
target_link_libraries(test_cuda_struct_arrays PRIVATE vgre Threads::Threads)
add_test(NAME CudaStructArrays COMMAND test_cuda_struct_arrays)
set_tests_properties(CudaStructArrays PROPERTIES TIMEOUT 60)
set_tests_properties(CudaInt64 PROPERTIES TIMEOUT 60)

add_executable(test_cuda_switch compiler/test_cuda_switch.cpp)
target_link_libraries(test_cuda_switch PRIVATE vgre Threads::Threads)
add_test(NAME CudaSwitch COMMAND test_cuda_switch)
set_tests_properties(CudaSwitch PROPERTIES TIMEOUT 30)

add_executable(test_cuda_tokens compiler/test_cuda_tokens.cpp)
target_link_libraries(test_cuda_tokens PRIVATE vgre Threads::Threads)
add_test(NAME CudaTokens COMMAND test_cuda_tokens)
set_tests_properties(CudaTokens PROPERTIES TIMEOUT 30)

add_executable(test_cuda_qualifiers compiler/test_cuda_qualifiers.cpp)
target_link_libraries(test_cuda_qualifiers PRIVATE vgre Threads::Threads)
add_test(NAME CudaQualifiers COMMAND test_cuda_qualifiers)
set_tests_properties(CudaQualifiers PROPERTIES TIMEOUT 30)

add_executable(test_cuda_narrow_types compiler/test_cuda_narrow_types.cpp)
target_link_libraries(test_cuda_narrow_types PRIVATE vgre Threads::Threads)
add_test(NAME CudaNarrowTypes COMMAND test_cuda_narrow_types)
set_tests_properties(CudaNarrowTypes PROPERTIES TIMEOUT 30)

add_executable(test_cuda_logical compiler/test_cuda_logical.cpp)
target_link_libraries(test_cuda_logical PRIVATE vgre Threads::Threads)
add_test(NAME CudaLogical COMMAND test_cuda_logical)
set_tests_properties(CudaLogical PROPERTIES TIMEOUT 30)

add_executable(test_cuda_pointer_cmp compiler/test_cuda_pointer_cmp.cpp)
target_link_libraries(test_cuda_pointer_cmp PRIVATE vgre Threads::Threads)
add_test(NAME CudaPointerCmp COMMAND test_cuda_pointer_cmp)
set_tests_properties(CudaPointerCmp PROPERTIES TIMEOUT 30)

add_executable(test_cuda_shared_incdec compiler/test_cuda_shared_incdec.cpp)
target_link_libraries(test_cuda_shared_incdec PRIVATE vgre Threads::Threads)
add_test(NAME CudaSharedIncdec COMMAND test_cuda_shared_incdec)
set_tests_properties(CudaSharedIncdec PROPERTIES TIMEOUT 30)

add_executable(test_cuda_half_coerce compiler/test_cuda_half_coerce.cpp)
target_link_libraries(test_cuda_half_coerce PRIVATE vgre Threads::Threads)
add_test(NAME CudaHalfCoerce COMMAND test_cuda_half_coerce)
set_tests_properties(CudaHalfCoerce PROPERTIES TIMEOUT 30)
# __half / narrow-int / float updates (assignment, compound, ++, --) on each CPU tier and the
# default, against a host reference built on the CPU codec.
add_executable(test_cuda_half_update compiler/test_cuda_half_update.cpp)
target_link_libraries(test_cuda_half_update PRIVATE vgre Threads::Threads)
add_test(NAME CudaHalfUpdate COMMAND test_cuda_half_update)
foreach(_tier compiled interp ssa)
  add_test(NAME CudaHalfUpdate_${_tier} COMMAND test_cuda_half_update)
  set_tests_properties(CudaHalfUpdate_${_tier} PROPERTIES ENVIRONMENT "VGRE_EXEC_BACKEND=${_tier}")
endforeach()
if(VGRE_ENABLE_JIT)   # the LLVM JIT (any tier name the from-scratch ladder does not know)
  add_test(NAME CudaHalfUpdate_llvm COMMAND test_cuda_half_update)
  set_tests_properties(CudaHalfUpdate_llvm PROPERTIES ENVIRONMENT "VGRE_EXEC_BACKEND=llvm")
endif()
# __shared__ of every shape is block-shared, with the LLVM JIT selected in LLVM builds.
add_executable(test_llvm_jit_shared compiler/test_llvm_jit_shared.cpp)
target_link_libraries(test_llvm_jit_shared PRIVATE vgre Threads::Threads)
add_test(NAME LlvmJitShared COMMAND test_llvm_jit_shared)
if(VGRE_ENABLE_JIT)
  set_tests_properties(LlvmJitShared PROPERTIES ENVIRONMENT "VGRE_EXEC_BACKEND=llvm")
endif()

add_executable(test_cuda_device_inline compiler/test_cuda_device_inline.cpp)
target_link_libraries(test_cuda_device_inline PRIVATE vgre Threads::Threads)
add_test(NAME CudaDeviceInline COMMAND test_cuda_device_inline)
set_tests_properties(CudaDeviceInline PROPERTIES TIMEOUT 30)

add_executable(test_cuda_deref compiler/test_cuda_deref.cpp)
target_link_libraries(test_cuda_deref PRIVATE vgre Threads::Threads)
add_test(NAME CudaDeref COMMAND test_cuda_deref)
set_tests_properties(CudaDeref PROPERTIES TIMEOUT 30)

add_executable(test_cuda_ptr_arith compiler/test_cuda_ptr_arith.cpp)
target_link_libraries(test_cuda_ptr_arith PRIVATE vgre Threads::Threads)
add_test(NAME CudaPtrArith COMMAND test_cuda_ptr_arith)
set_tests_properties(CudaPtrArith PROPERTIES TIMEOUT 30)

add_executable(test_cuda_local_struct compiler/test_cuda_local_struct.cpp)
target_link_libraries(test_cuda_local_struct PRIVATE vgre Threads::Threads)
add_test(NAME CudaLocalStruct COMMAND test_cuda_local_struct)
set_tests_properties(CudaLocalStruct PROPERTIES TIMEOUT 30)

add_executable(test_cuda_math_ext compiler/test_cuda_math_ext.cpp)
target_link_libraries(test_cuda_math_ext PRIVATE vgre Threads::Threads)
add_test(NAME CudaMathExt COMMAND test_cuda_math_ext)
set_tests_properties(CudaMathExt PROPERTIES TIMEOUT 30)

add_executable(test_cuda_math_trig compiler/test_cuda_math_trig.cpp)
target_link_libraries(test_cuda_math_trig PRIVATE vgre Threads::Threads)
add_test(NAME CudaMathTrig COMMAND test_cuda_math_trig)
add_executable(test_cuda_sincos compiler/test_cuda_sincos.cpp)
target_link_libraries(test_cuda_sincos PRIVATE vgre Threads::Threads)
add_test(NAME CudaSinCos COMMAND test_cuda_sincos)
set_tests_properties(CudaMathTrig PROPERTIES TIMEOUT 30)

add_executable(test_cuda_arrow compiler/test_cuda_arrow.cpp)
target_link_libraries(test_cuda_arrow PRIVATE vgre Threads::Threads)
add_test(NAME CudaArrow COMMAND test_cuda_arrow)
set_tests_properties(CudaArrow PROPERTIES TIMEOUT 30)

add_executable(test_cuda_hostdevice compiler/test_cuda_hostdevice.cpp)
target_link_libraries(test_cuda_hostdevice PRIVATE vgre Threads::Threads)
add_test(NAME CudaHostDevice COMMAND test_cuda_hostdevice)
set_tests_properties(CudaHostDevice PROPERTIES TIMEOUT 30)

add_executable(test_cuda_atomic_validation compiler/test_cuda_atomic_validation.cpp)
target_link_libraries(test_cuda_atomic_validation PRIVATE vgre Threads::Threads)
add_test(NAME CudaAtomicValidation COMMAND test_cuda_atomic_validation)
set_tests_properties(CudaAtomicValidation PROPERTIES TIMEOUT 30)

add_executable(test_cuda_switch_validation compiler/test_cuda_switch_validation.cpp)
target_link_libraries(test_cuda_switch_validation PRIVATE vgre Threads::Threads)
add_test(NAME CudaSwitchValidation COMMAND test_cuda_switch_validation)
set_tests_properties(CudaSwitchValidation PROPERTIES TIMEOUT 30)

add_executable(test_cuda_int_promote compiler/test_cuda_int_promote.cpp)
target_link_libraries(test_cuda_int_promote PRIVATE vgre Threads::Threads)
add_test(NAME CudaIntPromote COMMAND test_cuda_int_promote)
set_tests_properties(CudaIntPromote PROPERTIES TIMEOUT 30)

add_executable(test_cuda_cast_validation compiler/test_cuda_cast_validation.cpp)
target_link_libraries(test_cuda_cast_validation PRIVATE vgre Threads::Threads)
add_test(NAME CudaCastValidation COMMAND test_cuda_cast_validation)
set_tests_properties(CudaCastValidation PROPERTIES TIMEOUT 30)

add_executable(test_cuda_codegen_options compiler/test_cuda_codegen_options.cpp)
target_link_libraries(test_cuda_codegen_options PRIVATE vgre Threads::Threads)
add_test(NAME CudaCodegenOptions COMMAND test_cuda_codegen_options)
set_tests_properties(CudaCodegenOptions PROPERTIES TIMEOUT 30)

add_executable(test_cuda_ptx_verifier compiler/test_cuda_ptx_verifier.cpp)
target_link_libraries(test_cuda_ptx_verifier PRIVATE vgre Threads::Threads)
add_test(NAME CudaPtxVerifier COMMAND test_cuda_ptx_verifier)
set_tests_properties(CudaPtxVerifier PROPERTIES TIMEOUT 30)

add_executable(test_cuda_const_fold compiler/test_cuda_const_fold.cpp)
target_link_libraries(test_cuda_const_fold PRIVATE vgre Threads::Threads)
add_test(NAME CudaConstFold COMMAND test_cuda_const_fold)
set_tests_properties(CudaConstFold PROPERTIES TIMEOUT 30)

add_executable(test_cuda_diagnostics compiler/test_cuda_diagnostics.cpp)
target_link_libraries(test_cuda_diagnostics PRIVATE vgre Threads::Threads)
add_test(NAME CudaDiagnostics COMMAND test_cuda_diagnostics)
set_tests_properties(CudaDiagnostics PROPERTIES TIMEOUT 30)

# The differential fuzzers run thousands of compile+launch cycles, so they are
# CPU-heavy; RUN_SERIAL keeps ctest from scheduling them alongside the rest of a
# `-j` run (where full-core contention could starve them past their timeout).
add_executable(test_cuda_fuzz_diff compiler/test_cuda_fuzz_diff.cpp)
target_link_libraries(test_cuda_fuzz_diff PRIVATE vgre Threads::Threads)
add_test(NAME CudaFuzzDiff COMMAND test_cuda_fuzz_diff)
set_tests_properties(CudaFuzzDiff PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

add_executable(test_cuda_fuzz_float compiler/test_cuda_fuzz_float.cpp)
target_link_libraries(test_cuda_fuzz_float PRIVATE vgre Threads::Threads)
add_test(NAME CudaFuzzFloat COMMAND test_cuda_fuzz_float)
set_tests_properties(CudaFuzzFloat PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

add_executable(test_cuda_fuzz_double compiler/test_cuda_fuzz_double.cpp)
target_link_libraries(test_cuda_fuzz_double PRIVATE vgre Threads::Threads)
add_test(NAME CudaFuzzDouble COMMAND test_cuda_fuzz_double)
set_tests_properties(CudaFuzzDouble PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

add_executable(test_cuda_fuzz_cast compiler/test_cuda_fuzz_cast.cpp)
target_link_libraries(test_cuda_fuzz_cast PRIVATE vgre Threads::Threads)
add_test(NAME CudaFuzzCast COMMAND test_cuda_fuzz_cast)
set_tests_properties(CudaFuzzCast PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

add_executable(test_cuda_fuzz_toint compiler/test_cuda_fuzz_toint.cpp)
target_link_libraries(test_cuda_fuzz_toint PRIVATE vgre Threads::Threads)
add_test(NAME CudaFuzzToInt COMMAND test_cuda_fuzz_toint)
set_tests_properties(CudaFuzzToInt PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

add_executable(test_cuda_fuzz_compiled compiler/test_cuda_fuzz_compiled.cpp)
target_link_libraries(test_cuda_fuzz_compiled PRIVATE vgre Threads::Threads)
add_test(NAME CudaFuzzCompiled COMMAND test_cuda_fuzz_compiled)
set_tests_properties(CudaFuzzCompiled PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

add_executable(test_cuda_fuzz_loop compiler/test_cuda_fuzz_loop.cpp)
target_link_libraries(test_cuda_fuzz_loop PRIVATE vgre Threads::Threads)
add_test(NAME CudaFuzzLoop COMMAND test_cuda_fuzz_loop)
set_tests_properties(CudaFuzzLoop PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

add_executable(test_cuda_fuzz_array compiler/test_cuda_fuzz_array.cpp)
target_link_libraries(test_cuda_fuzz_array PRIVATE vgre Threads::Threads)
add_test(NAME CudaFuzzArray COMMAND test_cuda_fuzz_array)
set_tests_properties(CudaFuzzArray PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

add_executable(test_cuda_fuzz_atomic compiler/test_cuda_fuzz_atomic.cpp)
target_link_libraries(test_cuda_fuzz_atomic PRIVATE vgre Threads::Threads)
add_test(NAME CudaFuzzAtomic COMMAND test_cuda_fuzz_atomic)
set_tests_properties(CudaFuzzAtomic PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

add_executable(test_cuda_fuzz_device compiler/test_cuda_fuzz_device.cpp)
target_link_libraries(test_cuda_fuzz_device PRIVATE vgre Threads::Threads)
add_test(NAME CudaFuzzDevice COMMAND test_cuda_fuzz_device)
set_tests_properties(CudaFuzzDevice PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

add_executable(test_cuda_fuzz_struct compiler/test_cuda_fuzz_struct.cpp)
target_link_libraries(test_cuda_fuzz_struct PRIVATE vgre Threads::Threads)
add_test(NAME CudaFuzzStruct COMMAND test_cuda_fuzz_struct)
set_tests_properties(CudaFuzzStruct PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

add_executable(test_cuda_fuzz_structarr compiler/test_cuda_fuzz_structarr.cpp)
target_link_libraries(test_cuda_fuzz_structarr PRIVATE vgre Threads::Threads)
add_test(NAME CudaFuzzStructArr COMMAND test_cuda_fuzz_structarr)
set_tests_properties(CudaFuzzStructArr PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

add_executable(test_cuda_fuzz_ptr compiler/test_cuda_fuzz_ptr.cpp)
target_link_libraries(test_cuda_fuzz_ptr PRIVATE vgre Threads::Threads)
add_test(NAME CudaFuzzPtr COMMAND test_cuda_fuzz_ptr)
set_tests_properties(CudaFuzzPtr PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

# Track Z (native tier): from-scratch x86-64 JIT — real machine code for the
# elementwise idiom. Differential-fuzzed against the Tier-1 compiled backend
# (bit-exact) plus a saxpy correctness check. On non-x86-64/Linux hosts the
# native tier compiles nothing and the test passes trivially. CPU-heavy: serial.
add_executable(test_cuda_native compiler/test_cuda_native.cpp)
target_link_libraries(test_cuda_native PRIVATE vgre Threads::Threads)
add_test(NAME CudaNative COMMAND test_cuda_native)
set_tests_properties(CudaNative PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
# Same differential suite with the Win64 code shape (prologue/frame/unwind layout,
# Win64 argument registers, ms_abi libm calls). Windows runs it natively; System V
# x86-64 hosts execute it through an ms_abi call, so every x86-64 lane covers the
# Windows code path. Skipped by the test itself on non-x86-64 hosts.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    add_test(NAME CudaNativeWin64Abi COMMAND test_cuda_native)
    set_tests_properties(CudaNativeWin64Abi PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE
        ENVIRONMENT "VGRE_NATIVE_ABI=win64;VGRE_EXPECT_NATIVE_ABI=win64")
    # The vector loop at 8 lanes (AVX) where the host would pick 16 (AVX-512): every
    # width the host can run gets the whole differential suite.
    add_test(NAME CudaNativeAvx2 COMMAND test_cuda_native)
    set_tests_properties(CudaNativeAvx2 PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE ENVIRONMENT "VGRE_NATIVE_VECTOR=8")
    # And at 4 lanes, as on an SSE-only host (x86-64 code under Rosetta 2): bodies with
    # branches or lane-varying loops must stay scalar there, the rest vectorize.
    add_test(NAME CudaNativeSse COMMAND test_cuda_native)
    set_tests_properties(CudaNativeSse PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE ENVIRONMENT "VGRE_NATIVE_VECTOR=4")
endif()

# Native tier speedup demo: times native vs compiled vs interpreter on saxpy.
# Gate is cross-tier bit-exactness (timing is printed, never asserted). RUN_SERIAL
# so the numbers aren't skewed by other tests sharing cores.
add_executable(test_native_perf compiler/test_native_perf.cpp)
target_link_libraries(test_native_perf PRIVATE vgre Threads::Threads)
add_test(NAME NativePerf COMMAND test_native_perf)
set_tests_properties(NativePerf PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

# Cooperative __shared__/__syncthreads kernels on the compiled tier's fiber
# executor, checked bit-exact against the interpreter (block reduction + tiled GEMM).
add_executable(test_cuda_coop compiler/test_cuda_coop.cpp)
target_link_libraries(test_cuda_coop PRIVATE vgre Threads::Threads)
add_test(NAME CudaCoop COMMAND test_cuda_coop)
set_tests_properties(CudaCoop PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

# Function templates on the from-scratch front-end (monomorphization): deduced /
# explicit / non-type args, chained templates, pointer deduction — compiled tier
# == interpreter, bit-exact.
add_executable(test_cuda_templates compiler/test_cuda_templates.cpp)
target_link_libraries(test_cuda_templates PRIVATE vgre Threads::Threads)
add_test(NAME CudaTemplates COMMAND test_cuda_templates)
set_tests_properties(CudaTemplates PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

# Texture/surface intrinsics on the from-scratch tiers (tex1D/2D/1Dfetch, surf2D
# read/write) — compiled tier + interpreter, both via the shared TextureManager.
# Atomics on plain pointer targets and &sharedScalar; scalar and dynamic
# extern __shared__ — compiled tier and interpreter must agree.
add_executable(test_cuda_shared_atomics compiler/test_cuda_shared_atomics.cpp)
target_link_libraries(test_cuda_shared_atomics PRIVATE vgre Threads::Threads)
add_test(NAME CudaSharedAtomics COMMAND test_cuda_shared_atomics)
set_tests_properties(CudaSharedAtomics PROPERTIES TIMEOUT 60)

# Device printf: shared formatter vs the C library, and identical output from the
# compiled tier and the PTX interpreter (extern "C" blocks, variadic prototype).
add_executable(test_cuda_printf compiler/test_cuda_printf.cpp)
target_link_libraries(test_cuda_printf PRIVATE vgre Threads::Threads)
add_test(NAME CudaPrintf COMMAND test_cuda_printf)
set_tests_properties(CudaPrintf PROPERTIES TIMEOUT 60)

add_executable(test_cuda_texture compiler/test_cuda_texture.cpp)
target_link_libraries(test_cuda_texture PRIVATE vgre Threads::Threads)
add_test(NAME CudaTexture COMMAND test_cuda_texture)
set_tests_properties(CudaTexture PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

# CUDA built-in vector types (float4/int2/…): make_ constructors, member access,
# vectorized whole-struct load/store — compiled tier == interpreter == reference.
add_executable(test_cuda_vectypes compiler/test_cuda_vectypes.cpp)
target_link_libraries(test_cuda_vectypes PRIVATE vgre Threads::Threads)
add_test(NAME CudaVecTypes COMMAND test_cuda_vectypes)
set_tests_properties(CudaVecTypes PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

# Full atomic set on the COMPILED tier (add/sub/exch/min/max/and/or/xor/cas) vs the
# interpreter — commutative ops under concurrency, exch/cas single-threaded.
add_executable(test_cuda_compiled_atomics compiler/test_cuda_compiled_atomics.cpp)
target_link_libraries(test_cuda_compiled_atomics PRIVATE vgre Threads::Threads)
add_test(NAME CudaCompiledAtomics COMMAND test_cuda_compiled_atomics)
set_tests_properties(CudaCompiledAtomics PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)

# Tier-2 SSA backend, increment 1: VGRE-IR lowering + verifier + evaluator, diffed
# against the compiled tier over the scalar elementwise subset.
add_executable(test_ssa_ir compiler/test_ssa_ir.cpp)
target_link_libraries(test_ssa_ir PRIVATE vgre Threads::Threads)
add_test(NAME SsaIr COMMAND test_ssa_ir)
set_tests_properties(SsaIr PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
# NEON lanes of the SSA backend (AArch64; elsewhere scalar against scalar).
add_executable(test_ssa_vector compiler/test_ssa_vector.cpp)
target_link_libraries(test_ssa_vector PRIVATE vgre Threads::Threads)
add_test(NAME SsaVector COMMAND test_ssa_vector)
set_tests_properties(SsaVector PROPERTIES TIMEOUT 300)

# Tier-2 AArch64 native emitter: its instruction encodings verified against llvm-mc
# (baked-in bytes), runnable on any host incl. x86-64 CI.
add_executable(test_ssa_arm64_enc compiler/test_ssa_arm64_enc.cpp)
target_link_libraries(test_ssa_arm64_enc PRIVATE vgre Threads::Threads)
add_test(NAME SsaArm64Enc COMMAND test_ssa_arm64_enc)
set_tests_properties(SsaArm64Enc PROPERTIES TIMEOUT 60)

# Track Z: Tier-1 compiled backend (AST -> bound closures) — correctness +
# speed vs the interpreter + clean barrier-kernel fallback.
add_executable(test_compiled_kernel compiler/test_compiled_kernel.cpp)
target_link_libraries(test_compiled_kernel PRIVATE vgre Threads::Threads)
add_test(NAME CompiledKernel COMMAND test_compiled_kernel)
set_tests_properties(CompiledKernel PROPERTIES TIMEOUT 60)

# Track Z: the real CUDA-on-CPU C-ABI (register+launch) routed through the
# interpreter backend via VGRE_EXEC_BACKEND — no LLVM for this kernel.
add_executable(test_backend_dispatch api/test_backend_dispatch.cpp)
target_link_libraries(test_backend_dispatch PRIVATE vgre Threads::Threads)
add_test(NAME BackendDispatch COMMAND test_backend_dispatch)
set_tests_properties(BackendDispatch PROPERTIES TIMEOUT 60)

# Native x86-64 JIT tier wired into the runtime: a C-ABI kernel launch lands on
# native and produces bit-exact output; a __syncthreads kernel falls back.
add_executable(test_native_backend api/test_native_backend.cpp)
target_link_libraries(test_native_backend PRIVATE vgre Threads::Threads)
add_test(NAME NativeBackend COMMAND test_native_backend)
set_tests_properties(NativeBackend PROPERTIES TIMEOUT 60)

# VGRE_EXEC_BACKEND=interp|cp|unset select where the engine's tier ladder starts
# (LLVM-free engine path; the JIT build routes these through its side dispatch).
if(NOT VGRE_ENABLE_JIT)
    add_executable(test_exec_backend_modes api/test_exec_backend_modes.cpp)
    target_link_libraries(test_exec_backend_modes PRIVATE vgre Threads::Threads)
    add_test(NAME ExecBackendModes COMMAND test_exec_backend_modes)
    set_tests_properties(ExecBackendModes PROPERTIES TIMEOUT 60)
endif()

# Conversions to bool and floating truth values follow C on every execution mode.
add_executable(test_bool_conversion compiler/test_bool_conversion.cpp)
target_link_libraries(test_bool_conversion PRIVATE vgre Threads::Threads)
add_test(NAME BoolConversion COMMAND test_bool_conversion)
set_tests_properties(BoolConversion PROPERTIES TIMEOUT 120)

# Tier-2 SSA backend wired into the runtime: VGRE_EXEC_BACKEND=ssa routes C-ABI
# kernel launches onto the SSA optimizing backend (bit-exact), and a __syncthreads
# kernel falls back. Portable — the SSA subset is accepted on every host.
add_executable(test_ssa_backend api/test_ssa_backend.cpp)
target_link_libraries(test_ssa_backend PRIVATE vgre Threads::Threads)
add_test(NAME SsaBackend COMMAND test_ssa_backend)
set_tests_properties(SsaBackend PROPERTIES TIMEOUT 60)

# Track Z (Zero-Burden Engine): the pluggable ExecutionBackend seam — runs a
# real saxpy PTX kernel through the Tier-0 interpreter backend via the public
# interface + registry, with NO LLVM/codegen on the path.
add_executable(test_execution_backend compiler/test_execution_backend.cpp)
target_link_libraries(test_execution_backend PRIVATE vgre Threads::Threads)
add_test(NAME ExecutionBackend COMMAND test_execution_backend)
set_tests_properties(ExecutionBackend PROPERTIES TIMEOUT 60)

# CUDA-GDB debug stepping (§6.1): PTX single-step interpreter (saxpy across
# CTAs, bar.sync shared-memory reduction, breakpoint/step semantics) + the GDB
# remote-serial-protocol server exercised over a real localhost socket.
add_executable(test_ptx_debugger debug/test_ptx_debugger.cpp)
target_link_libraries(test_ptx_debugger PRIVATE vgre Threads::Threads)
add_test(NAME DebugPtxDebugger COMMAND test_ptx_debugger)
set_tests_properties(DebugPtxDebugger PROPERTIES TIMEOUT 60)

# Same stack driven by a real, unmodified gdb client in batch mode over TCP
# (threads-as-lanes, break/continue/stepi, register + memory inspection).
# The debugger is gdb-multiarch, gdb or lldb (see the test); CI installs one on every platform.
# Host-memory probe behind interpreter global access and debugger memory packets.
add_executable(test_host_memory_probe debug/test_host_memory_probe.cpp)
target_link_libraries(test_host_memory_probe PRIVATE vgre Threads::Threads)
add_test(NAME DebugHostMemoryProbe COMMAND test_host_memory_probe)

add_executable(test_gdb_client debug/test_gdb_client.cpp)
target_link_libraries(test_gdb_client PRIVATE vgre Threads::Threads)
add_test(NAME DebugGdbClient COMMAND test_gdb_client)
set_tests_properties(DebugGdbClient PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77
    ENVIRONMENT "VGRE_RSP_TRACE=1")   # packet trace on stderr (shown only on failure)

# Third-party fixtures (Hugging Face tokenizers, Khronos Vulkan headers) are
# fetched by scripts/ci/fetch_test_fixtures.py into this directory (CI does it
# on every platform).
if(WIN32)
    set(_vgre_fixtures_default "$ENV{USERPROFILE}/.vgre_cache")
else()
    set(_vgre_fixtures_default "$ENV{HOME}/.vgre_cache")
endif()
set(VGRE_TEST_FIXTURES_DIR "${_vgre_fixtures_default}" CACHE PATH
    "Directory with the test fixtures from scripts/ci/fetch_test_fixtures.py")

# Unified HF tokenizer.json engine: synthetic full-surface checks always run;
# token-for-token parity vs the HF `tokenizers` reference ids (tests/data/)
# runs when the real GPT-2/Qwen2.5 tokenizer files are present (else skip 77).
add_executable(test_tokenizer_hf xla/test_tokenizer_hf.cpp)
target_link_libraries(test_tokenizer_hf PRIVATE vgre)
add_test(NAME XlaTokenizerHf COMMAND test_tokenizer_hf
         ${CMAKE_SOURCE_DIR}/tests/data
         ${VGRE_TEST_FIXTURES_DIR}/hf_gpt2/tokenizer.json
         ${VGRE_TEST_FIXTURES_DIR}/hf_qwen2/tokenizer.json
         ${VGRE_TEST_FIXTURES_DIR}/hf_gpt2/vocab.json
         ${VGRE_TEST_FIXTURES_DIR}/hf_gpt2/merges.txt)
set_tests_properties(XlaTokenizerHf PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)

# Tensor + pipeline parallelism (L5): sharded matmul + collectives == single node.
add_executable(test_parallel xla/test_parallel.cpp)
target_link_libraries(test_parallel PRIVATE vgre Threads::Threads)
add_test(NAME XlaParallel COMMAND test_parallel)
set_tests_properties(XlaParallel PROPERTIES TIMEOUT 30)

# L5 over the real transport: tensor-parallel collectives via SoftwareRDMA.
add_executable(test_parallel_rdma xla/test_parallel_rdma.cpp)
target_link_libraries(test_parallel_rdma PRIVATE vgre Threads::Threads)
add_test(NAME XlaParallelRdma COMMAND test_parallel_rdma)
set_tests_properties(XlaParallelRdma PROPERTIES TIMEOUT 60)

# L5 GSPMD: auto-partition an annotated HloModule (propagate sharding + insert
# collectives) == single-node.
add_executable(test_gspmd xla/test_gspmd.cpp)
target_link_libraries(test_gspmd PRIVATE vgre Threads::Threads)
add_test(NAME XlaGspmd COMMAND test_gspmd)
set_tests_properties(XlaGspmd PROPERTIES TIMEOUT 30)

# Lightweight libvgre_nn distributed collective: real 2-process TCP all-reduce
# (cluster_collective.cpp), proving the LLVM-free ML library is not single-node.
if(TARGET vgre_nn)
    add_executable(test_cluster_collective xla/test_cluster_collective.cpp)
    target_link_libraries(test_cluster_collective PRIVATE vgre_nn Threads::Threads)
    add_test(NAME XlaClusterCollective COMMAND test_cluster_collective)
    set_tests_properties(XlaClusterCollective PROPERTIES TIMEOUT 30)

    # Ternary / BitNet b1.58 multiplication-free GEMM (roadmap T1): kernel
    # exactness vs the dense dequantized GEMM + quantization sanity.
    add_executable(test_ternary_gemm xla/test_ternary_gemm.cpp)
    target_link_libraries(test_ternary_gemm PRIVATE vgre_nn Threads::Threads)
    add_test(NAME XlaTernaryGemm COMMAND test_ternary_gemm)
    set_tests_properties(XlaTernaryGemm PROPERTIES TIMEOUT 30)
    # W8A8 (int8 weights x int8 activations): AVX-VNNI / AVX2 / NEON kernels bit-identical,
    # exact integer formula, error within the documented bound.
    add_executable(test_w8a8_gemm xla/test_w8a8_gemm.cpp)
    target_link_libraries(test_w8a8_gemm PRIVATE vgre_nn Threads::Threads)
    add_test(NAME XlaW8A8Gemm COMMAND test_w8a8_gemm)
    set_tests_properties(XlaW8A8Gemm PROPERTIES TIMEOUT 120)

    # MXFP4 (OCP microscaling 4-bit, roadmap T5): dequant-in-GEMM exactness +
    # codec round-trip + footprint.
    add_executable(test_mxfp4 xla/test_mxfp4.cpp)
    target_link_libraries(test_mxfp4 PRIVATE vgre_nn Threads::Threads)
    add_test(NAME XlaMxfp4 COMMAND test_mxfp4)
    set_tests_properties(XlaMxfp4 PROPERTIES TIMEOUT 30)
endif()

# Perf analytics: roofline model + flamegraph collapsed-stack.
add_executable(test_perf_analytics advanced/test_perf_analytics.cpp)
target_link_libraries(test_perf_analytics PRIVATE vgre)
add_test(NAME PerfAnalytics COMMAND test_perf_analytics)
set_tests_properties(PerfAnalytics PROPERTIES TIMEOUT 30)

# Capacity planner: Holt-Winters forecasting + FFD bin-packing.
add_executable(test_capacity_planner advanced/test_capacity_planner.cpp)
target_link_libraries(test_capacity_planner PRIVATE vgre)
add_test(NAME CapacityPlanner COMMAND test_capacity_planner)
set_tests_properties(CapacityPlanner PROPERTIES TIMEOUT 30)

# Fault tolerance: Byzantine-robust aggregation + elastic membership.
add_executable(test_fault_tolerance advanced/test_fault_tolerance.cpp)
target_link_libraries(test_fault_tolerance PRIVATE vgre)
add_test(NAME FaultTolerance COMMAND test_fault_tolerance)
set_tests_properties(FaultTolerance PROPERTIES TIMEOUT 30)

# API management: HMAC-signed webhook delivery + OpenAPI spec.
add_executable(test_api_management advanced/test_api_management.cpp)
target_link_libraries(test_api_management PRIVATE vgre)
add_test(NAME ApiManagement COMMAND test_api_management)
set_tests_properties(ApiManagement PROPERTIES TIMEOUT 30)

# Traffic management: load balancing + circuit breaker + rate limiting.
add_executable(test_traffic_manager advanced/test_traffic_manager.cpp)
target_link_libraries(test_traffic_manager PRIVATE vgre)
add_test(NAME TrafficManager COMMAND test_traffic_manager)
set_tests_properties(TrafficManager PROPERTIES TIMEOUT 30)

# Distributed: consistent hashing + distributed lock + leader election.
add_executable(test_distributed advanced/test_distributed.cpp)
target_link_libraries(test_distributed PRIVATE vgre)
add_test(NAME DistributedPrimitives COMMAND test_distributed)
set_tests_properties(DistributedPrimitives PROPERTIES TIMEOUT 30)

# AIOps + security analytics: anomaly detection + audit-log threat analysis.
add_executable(test_aiops advanced/test_aiops.cpp)
target_link_libraries(test_aiops PRIVATE vgre)
add_test(NAME AIOpsAnalytics COMMAND test_aiops)
set_tests_properties(AIOpsAnalytics PROPERTIES TIMEOUT 30)

# ETL pipeline: extract/validate/transform/load + data quality + lineage.
add_executable(test_etl advanced/test_etl.cpp)
target_link_libraries(test_etl PRIVATE vgre)
add_test(NAME ETLPipeline COMMAND test_etl)
set_tests_properties(ETLPipeline PROPERTIES TIMEOUT 30)

# IPCManager: a second OS process authenticates the shared state written by the
# first (shared per-user HMAC secret; fresh-segment initialization).
add_executable(test_ipc_manager advanced/test_ipc_manager.cpp)
target_link_libraries(test_ipc_manager PRIVATE vgre)
add_test(NAME IPCManagerCrossProcess COMMAND test_ipc_manager)
set_tests_properties(IPCManagerCrossProcess PROPERTIES TIMEOUT 60
    RESOURCE_LOCK vgre_tcp_cluster_port)

# Nsight export: the runtime resolves the OS SQLite at runtime (no link
# dependency), and the test reads the database back through the same API, so
# it runs in every build configuration, including the LLVM-free one.
add_executable(test_nsight_export api/test_nsight_export.cpp)
target_link_libraries(test_nsight_export PRIVATE vgre ${CMAKE_DL_LIBS})
add_test(NAME NsightExport COMMAND test_nsight_export)
set_tests_properties(NsightExport PROPERTIES
    TIMEOUT 120
    FIXTURES_REQUIRED KMPRegistrationClean
    RESOURCE_LOCK vgre_llvm_jit)

# Raw PTX modules execute (driver API) on the PTX interpreter in every build.
add_executable(test_ptx_module_exec api/test_ptx_module_exec.cpp)
target_link_libraries(test_ptx_module_exec PRIVATE vgre_cudart)
add_test(NAME PTXModuleExec COMMAND test_ptx_module_exec)
set_tests_properties(PTXModuleExec PROPERTIES TIMEOUT 120)

add_executable(test_ptx_cross_module_link api/test_ptx_cross_module_link.cpp)
target_link_libraries(test_ptx_cross_module_link PRIVATE vgre_cudart)
add_test(NAME PTXCrossModuleLink COMMAND test_ptx_cross_module_link)

if(VGRE_ENABLE_JIT)  # JIT-only / broader-CUDA-C-subset / dual-registry follow-on
    add_executable(test_llvm_bitcode_module api/test_llvm_bitcode_module.cpp)
    target_link_libraries(test_llvm_bitcode_module PRIVATE vgre_cudart)
    add_test(NAME LLVMBitcodeModuleDirect COMMAND test_llvm_bitcode_module)
    set_tests_properties(LLVMBitcodeModuleDirect PROPERTIES TIMEOUT 120 RESOURCE_LOCK vgre_llvm_jit)
endif()

add_executable(test_ptx_fp8 api/test_ptx_fp8.cpp)
target_link_libraries(test_ptx_fp8 PRIVATE vgre_cudart)
add_test(NAME PTXFp8Translation COMMAND test_ptx_fp8)

# ── HIP/ROCm compatibility layer (src/hip/hip_runtime.cpp) ───────────────────
add_executable(test_hip_runtime api/test_hip_runtime.cpp)
target_link_libraries(test_hip_runtime PRIVATE vgre_cudart)
add_test(NAME HIPRuntimeLayer COMMAND test_hip_runtime)
set_tests_properties(HIPRuntimeLayer PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR}"
    TIMEOUT 120 RESOURCE_LOCK vgre_llvm_jit)

add_executable(test_sass_detection api/test_sass_detection.cpp)
target_link_libraries(test_sass_detection PRIVATE vgre_cudart)
add_test(NAME SASSDetection COMMAND test_sass_detection)
set_tests_properties(SASSDetection PROPERTIES TIMEOUT 120 RESOURCE_LOCK vgre_llvm_jit)

add_executable(test_cupti_hw_counters api/test_cupti_hw_counters.cpp)
target_link_libraries(test_cupti_hw_counters PRIVATE vgre_api vgre_cudart)
add_test(NAME CuptiHwCounters COMMAND test_cupti_hw_counters)

add_executable(test_hgemm_batched api/test_hgemm_batched.cpp)
target_link_libraries(test_hgemm_batched PRIVATE vgre_cudart)
add_test(NAME HgemmBatched COMMAND test_hgemm_batched)



add_executable(test_cudnn_spatial_tf api/test_cudnn_spatial_tf.cpp)
target_link_libraries(test_cudnn_spatial_tf PRIVATE vgre)
add_test(NAME CuDNNSpatialTf COMMAND test_cudnn_spatial_tf)

add_executable(test_cublas_complex_batched api/test_cublas_complex_batched.cpp)
target_link_libraries(test_cublas_complex_batched PRIVATE vgre_cudart)
add_test(NAME CuBLASComplexBatched COMMAND test_cublas_complex_batched)

# QUEUE-59: cuBLAS HEMM/HERK/HER2K batched variants
add_executable(test_cublas_hermitian_batched api/test_cublas_hermitian_batched.cpp)
target_link_libraries(test_cublas_hermitian_batched PRIVATE vgre_cudart)
add_test(NAME CuBLASHermitianBatched COMMAND test_cublas_hermitian_batched)

# QUEUE-61: cudaMemcpyPeerAsync cross-device async copy
add_executable(test_memcpy_peer_async api/test_memcpy_peer_async.cpp)
target_link_libraries(test_memcpy_peer_async PRIVATE vgre_cudart)
add_test(NAME MemcpyPeerAsync COMMAND test_memcpy_peer_async)

# QUEUE-63: cublasStrsmStridedBatched / cublasDtrsmStridedBatched
add_executable(test_cublas_trsm_strided api/test_cublas_trsm_strided_batched.cpp)
target_link_libraries(test_cublas_trsm_strided PRIVATE vgre_cudart)
add_test(NAME CuBLASTrsmStridedBatched COMMAND test_cublas_trsm_strided)

add_executable(test_cudnn_normalization api/test_cudnn_normalization.cpp)
target_link_libraries(test_cudnn_normalization PRIVATE vgre)
add_test(NAME CuDNNNormalization COMMAND test_cudnn_normalization)

add_executable(test_curand_mtgp32 api/test_curand_mtgp32.cpp)
target_link_libraries(test_curand_mtgp32 PRIVATE vgre_cudart)
add_test(NAME CuRANDMTGP32Uniformity COMMAND test_curand_mtgp32)

# every kind of graph node, capture, updates, conditions, graph memory, user objects, semaphores
add_executable(test_cuda_graph_api api/test_cuda_graph_api.cpp)
target_link_libraries(test_cuda_graph_api PRIVATE vgre_cudart)
add_test(NAME CudaGraphApi COMMAND test_cuda_graph_api)
foreach(_tier interp cp ssa)
  add_test(NAME CudaGraphApi_${_tier} COMMAND test_cuda_graph_api)
  set_tests_properties(CudaGraphApi_${_tier} PROPERTIES ENVIRONMENT "VGRE_EXEC_BACKEND=${_tier}")
endforeach()

add_executable(test_memset2d_graph_kernelnode api/test_memset2d_graph_kernelnode.cpp)
target_link_libraries(test_memset2d_graph_kernelnode PRIVATE vgre_cudart)
add_test(NAME Memset2DGraphKernelNode COMMAND test_memset2d_graph_kernelnode)

add_executable(test_token_storage unit/test_token_storage.cpp)
target_link_libraries(test_token_storage PRIVATE vgre)
add_test(NAME TokenStorage COMMAND test_token_storage)

add_executable(test_tcp_poll advanced/test_tcp_poll.cpp)
target_link_libraries(test_tcp_poll PRIVATE vgre)
add_test(NAME TCPPoll COMMAND test_tcp_poll)

add_executable(test_cost_benefit_model advanced/test_cost_benefit_model.cpp)
target_link_libraries(test_cost_benefit_model PRIVATE vgre)
add_test(NAME CostBenefitModel COMMAND test_cost_benefit_model)

add_executable(test_hardware_token_manager advanced/test_hardware_token_manager.cpp)
target_link_libraries(test_hardware_token_manager PRIVATE vgre)
add_test(NAME HardwareTokenManager COMMAND test_hardware_token_manager)
set_tests_properties(HardwareTokenManager PROPERTIES TIMEOUT 60)

add_executable(test_mps_quota advanced/test_mps_quota.cpp)
target_link_libraries(test_mps_quota PRIVATE vgre)
add_test(NAME MPSQuota COMMAND test_mps_quota)
set_tests_properties(MPSQuota PROPERTIES TIMEOUT 60)

# Portable software RDMA — one-sided WRITE/READ over TCP on every platform.
add_executable(test_software_rdma advanced/test_software_rdma.cpp)
target_link_libraries(test_software_rdma PRIVATE vgre)
add_test(NAME SoftwareRDMA COMMAND test_software_rdma)
set_tests_properties(SoftwareRDMA PROPERTIES TIMEOUT 60)

add_executable(test_adaptive_partition advanced/test_adaptive_partition.cpp)
target_link_libraries(test_adaptive_partition PRIVATE vgre)
add_test(NAME AdaptivePartition COMMAND test_adaptive_partition)
set_tests_properties(AdaptivePartition PROPERTIES TIMEOUT 60)

add_executable(test_input_validation unit/test_input_validation.cpp)
target_link_libraries(test_input_validation PRIVATE vgre)
add_test(NAME InputValidation COMMAND test_input_validation)

# CUDA Virtual Memory unit tests (QUEUE-13)
add_executable(test_virtual_memory unit/test_virtual_memory.cpp)
target_link_libraries(test_virtual_memory PRIVATE vgre_cudart)
add_test(NAME VirtualMemory COMMAND test_virtual_memory)
set_tests_properties(VirtualMemory PROPERTIES TIMEOUT 60
    ENVIRONMENT "VGRE_VIRTUAL_DEVICE_COUNT=2")

# TCP reconnect decorrelated jitter backoff (QUEUE-16)
add_executable(test_reconnect_backoff unit/test_reconnect_backoff.cpp)
add_test(NAME ReconnectBackoff COMMAND test_reconnect_backoff)
set_tests_properties(ReconnectBackoff PROPERTIES TIMEOUT 30)

# QUEUE-28: JIT disk cache — SHA-256 key, atomic write, integrity footer, corruption detection.
# Standalone: no LLVM linkage, no vgre linkage — header-only jit_cache_utils.h only.
add_executable(test_jit_disk_cache unit/test_jit_disk_cache.cpp)
target_include_directories(test_jit_disk_cache PRIVATE
    ${CMAKE_SOURCE_DIR}/include)
add_test(NAME JITDiskCache COMMAND test_jit_disk_cache)
set_tests_properties(JITDiskCache PROPERTIES TIMEOUT 30)

# OpenCL NDRange arithmetic: 3D grid, local_size, offset (QUEUE-18)
add_executable(test_opencl_ndrange unit/test_opencl_ndrange.cpp)
add_test(NAME OpenCLNDRange COMMAND test_opencl_ndrange)
set_tests_properties(OpenCLNDRange PROPERTIES TIMEOUT 30)

# AVX2 blocked matrix transpose with cache-oblivious tiling (QUEUE-19)
add_executable(test_cache_oblivious_transpose unit/test_cache_oblivious_transpose.cpp)
target_link_libraries(test_cache_oblivious_transpose PRIVATE vgre)
add_test(NAME CacheObliviousTranspose COMMAND test_cache_oblivious_transpose)
set_tests_properties(CacheObliviousTranspose PROPERTIES TIMEOUT 30)

# cudaMemcpy3D / cudaMemcpy3DAsync all 4 transfer directions (QUEUE-21)
add_executable(test_memcpy3d unit/test_memcpy3d.cpp)
target_link_libraries(test_memcpy3d PRIVATE vgre)
add_test(NAME Memcpy3D COMMAND test_memcpy3d)
set_tests_properties(Memcpy3D PROPERTIES TIMEOUT 30)

add_executable(test_tcp_cluster_preservation advanced/test_tcp_cluster_preservation.cpp)
target_link_libraries(test_tcp_cluster_preservation PRIVATE vgre)
add_test(NAME TCPClusterPreservation COMMAND test_tcp_cluster_preservation)

add_executable(test_tcp_cluster_security_policy advanced/test_tcp_cluster_security_policy.cpp)
target_link_libraries(test_tcp_cluster_security_policy PRIVATE vgre)
add_test(NAME TCPClusterSecurityPolicy COMMAND test_tcp_cluster_security_policy)

add_executable(test_tcp_cluster_architecture advanced/test_tcp_cluster_architecture.cpp)
target_link_libraries(test_tcp_cluster_architecture PRIVATE vgre)
add_test(NAME TCPClusterArchitecture COMMAND test_tcp_cluster_architecture
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(test_tcp_cluster_comprehensive_preservation advanced/test_tcp_cluster_comprehensive_preservation.cpp)
target_link_libraries(test_tcp_cluster_comprehensive_preservation PRIVATE vgre)
add_test(NAME TCPClusterComprehensivePreservation COMMAND test_tcp_cluster_comprehensive_preservation)

add_executable(test_tcp_cluster_hybrid_auth advanced/test_tcp_cluster_hybrid_auth.cpp)
target_link_libraries(test_tcp_cluster_hybrid_auth PRIVATE vgre)
add_test(NAME TCPClusterHybridAuth COMMAND test_tcp_cluster_hybrid_auth)

# D2: Wire up the security hybrid integration test (was on disk but not in CTest)
add_executable(test_tcp_cluster_security_hybrid integration/test_tcp_cluster_security_hybrid.cpp)
target_link_libraries(test_tcp_cluster_security_hybrid PRIVATE vgre)
add_test(NAME TCPClusterSecurityHybrid COMMAND test_tcp_cluster_security_hybrid)
set_tests_properties(TCPClusterSecurityHybrid PROPERTIES TIMEOUT 60)

add_executable(test_texture_manager core/test_texture_manager.cpp)
target_link_libraries(test_texture_manager PRIVATE vgre)
add_test(NAME TextureManager COMMAND test_texture_manager)

add_executable(test_graph_dce core/test_graph_dce.cpp)
target_link_libraries(test_graph_dce PRIVATE vgre)
add_test(NAME GraphDCE COMMAND test_graph_dce)
set_tests_properties(GraphDCE PROPERTIES TIMEOUT 120)

add_executable(test_kv_cache core/test_kv_cache.cpp)
target_link_libraries(test_kv_cache PRIVATE vgre)
add_test(NAME KVCachePaged COMMAND test_kv_cache)
set_tests_properties(KVCachePaged PROPERTIES TIMEOUT 30)

# Header-only utility (gradient_checkpointing.h) — wires it into the build/tests.
add_executable(test_gradient_checkpointing core/test_gradient_checkpointing.cpp)
target_link_libraries(test_gradient_checkpointing PRIVATE vgre)
add_test(NAME GradientCheckpointing COMMAND test_gradient_checkpointing)
set_tests_properties(GradientCheckpointing PROPERTIES TIMEOUT 30)

# Phase 3, P3-2: weight-only INT4 (AWQ/GPTQ, W4A16).
add_executable(test_int4_weight_quant core/test_int4_weight_quant.cpp)
target_link_libraries(test_int4_weight_quant PRIVATE vgre)
add_test(NAME Int4WeightQuant COMMAND test_int4_weight_quant)
set_tests_properties(Int4WeightQuant PROPERTIES TIMEOUT 30)

# Phase 3, P3-9: MoE top-k router + grouped expert GEMM.
add_executable(test_moe core/test_moe.cpp)
target_link_libraries(test_moe PRIVATE vgre)
add_test(NAME MoEGroupedGemm COMMAND test_moe)
set_tests_properties(MoEGroupedGemm PROPERTIES TIMEOUT 30)

# Phase 3, P3-12: Mamba/SSM selective scan.
add_executable(test_ssm_scan core/test_ssm_scan.cpp)
target_link_libraries(test_ssm_scan PRIVATE vgre)
add_test(NAME SSMSelectiveScan COMMAND test_ssm_scan)
set_tests_properties(SSMSelectiveScan PROPERTIES TIMEOUT 30)

add_executable(test_mamba xla/test_mamba.cpp)
target_link_libraries(test_mamba PRIVATE vgre)
add_test(NAME MambaModel COMMAND test_mamba)
set_tests_properties(MambaModel PROPERTIES TIMEOUT 30)

add_executable(test_i2s_quant xla/test_i2s_quant.cpp)
target_link_libraries(test_i2s_quant PRIVATE vgre)
add_test(NAME BitNetI2S COMMAND test_i2s_quant)
set_tests_properties(BitNetI2S PROPERTIES TIMEOUT 30)

# BitNet-b1.58 SubLN transformer forward (attn_sub_norm/ffn_sub_norm) vs an
# independent reference + decode/prefill consistency.
add_executable(test_bitnet_subln xla/test_bitnet_subln.cpp)
target_link_libraries(test_bitnet_subln PRIVATE vgre Threads::Threads)
add_test(NAME BitNetSubLN COMMAND test_bitnet_subln)
set_tests_properties(BitNetSubLN PROPERTIES TIMEOUT 60)

# Phase 3, P3-11: structured attention masks (sliding-window/sink/ALiBi).
add_executable(test_attention_masks core/test_attention_masks.cpp)
target_link_libraries(test_attention_masks PRIVATE vgre)
add_test(NAME StructuredAttentionMasks COMMAND test_attention_masks)
set_tests_properties(StructuredAttentionMasks PROPERTIES TIMEOUT 30)

# Phase 3, P3-3: OCP Microscaling (MX) format family.
add_executable(test_mx_quant core/test_mx_quant.cpp)
target_link_libraries(test_mx_quant PRIVATE vgre)
add_test(NAME MXFormats COMMAND test_mx_quant)
set_tests_properties(MXFormats PROPERTIES TIMEOUT 30)

# Phase 3, P3-17: tensor/pipeline parallel primitives (Megatron-LM).
add_executable(test_tensor_parallel core/test_tensor_parallel.cpp)
target_link_libraries(test_tensor_parallel PRIVATE vgre)
add_test(NAME TensorParallel COMMAND test_tensor_parallel)
set_tests_properties(TensorParallel PROPERTIES TIMEOUT 30)

# Phase 3, P3-8: speculative decoding (draft + verify).
add_executable(test_speculative core/test_speculative.cpp)
target_link_libraries(test_speculative PRIVATE vgre)
add_test(NAME SpeculativeDecoding COMMAND test_speculative)
set_tests_properties(SpeculativeDecoding PROPERTIES TIMEOUT 60)

# Phase 3, P3-15: interconnect topology + collective cost model.
add_executable(test_interconnect core/test_interconnect.cpp)
target_link_libraries(test_interconnect PRIVATE vgre)
add_test(NAME InterconnectCostModel COMMAND test_interconnect)
set_tests_properties(InterconnectCostModel PROPERTIES TIMEOUT 30)

# Phase 3, P3-21: SM occupancy calculator + roofline.
add_executable(test_occupancy core/test_occupancy.cpp)
target_link_libraries(test_occupancy PRIVATE vgre)
add_test(NAME OccupancyRoofline COMMAND test_occupancy)
set_tests_properties(OccupancyRoofline PROPERTIES TIMEOUT 30)

# Phase 3, P3-16: NVSHMEM symmetric memory + one-sided collectives.
add_executable(test_nvshmem core/test_nvshmem.cpp)
target_link_libraries(test_nvshmem PRIVATE vgre)
add_test(NAME NvshmemSymmetricMem COMMAND test_nvshmem)
set_tests_properties(NvshmemSymmetricMem PROPERTIES TIMEOUT 30)

# Phase 3, P3-19: differential / property-based testing harness.
add_executable(test_differential api/test_differential.cpp)
target_link_libraries(test_differential PRIVATE vgre)
add_test(NAME DifferentialFuzz COMMAND test_differential)
set_tests_properties(DifferentialFuzz PROPERTIES TIMEOUT 60)

# Phase 3, P3-18: bit-deterministic mode.
add_executable(test_deterministic core/test_deterministic.cpp)
target_link_libraries(test_deterministic PRIVATE vgre)
add_test(NAME DeterministicMode COMMAND test_deterministic)
set_tests_properties(DeterministicMode PROPERTIES TIMEOUT 30)

# Phase 3, P3-10: prefix caching (content-addressed KV-block sharing).
add_executable(test_prefix_cache core/test_prefix_cache.cpp)
target_link_libraries(test_prefix_cache PRIVATE vgre)
add_test(NAME PrefixCaching COMMAND test_prefix_cache)
set_tests_properties(PrefixCaching PROPERTIES TIMEOUT 30)

# Phase 3, P3-5: Tensor Memory Accelerator (TMA).
add_executable(test_tma core/test_tma.cpp)
target_link_libraries(test_tma PRIVATE vgre)
add_test(NAME TensorMemoryAccelerator COMMAND test_tma)
set_tests_properties(TensorMemoryAccelerator PROPERTIES TIMEOUT 30)

# Phase 3, P3-6: Thread-block clusters + Distributed Shared Memory (DSMEM).
add_executable(test_cluster core/test_cluster.cpp)
target_link_libraries(test_cluster PRIVATE vgre Threads::Threads)
add_test(NAME ThreadBlockCluster COMMAND test_cluster)
set_tests_properties(ThreadBlockCluster PROPERTIES TIMEOUT 30)

# Phase 3, P3-6: end-to-end cluster execution via the executor (executeClustered).
if(VGRE_ENABLE_JIT)  # JIT-only test (uses vgre_jit_* runtime intrinsics)
    add_executable(test_cluster_exec integration/test_cluster_exec.cpp)
    target_link_libraries(test_cluster_exec PRIVATE vgre Threads::Threads)
    add_test(NAME ClusterExecution COMMAND test_cluster_exec)
    set_tests_properties(ClusterExecution PROPERTIES TIMEOUT 30)
endif()

# Phase 3, P3-7: Blackwell tcgen05 Tensor Memory (TMEM) data path.
add_executable(test_tmem core/test_tmem.cpp)
target_link_libraries(test_tmem PRIVATE vgre)
add_test(NAME TensorMemoryTcgen05 COMMAND test_tmem)
set_tests_properties(TensorMemoryTcgen05 PROPERTIES TIMEOUT 30)

# Phase 3, P3-20: UVM oversubscription via disk-backed LRU eviction.
add_executable(test_page_evictor core/test_page_evictor.cpp)
target_link_libraries(test_page_evictor PRIVATE vgre)
add_test(NAME UVMPageEvictor COMMAND test_page_evictor)
set_tests_properties(UVMPageEvictor PROPERTIES TIMEOUT 30)

# Phase 3, P3-20: end-to-end oversubscription through the live MemoryManager.
add_executable(test_uvm_oversubscription integration/test_uvm_oversubscription.cpp)
target_link_libraries(test_uvm_oversubscription PRIVATE vgre)
add_test(NAME UVMOversubscription COMMAND test_uvm_oversubscription)
set_tests_properties(UVMOversubscription PROPERTIES TIMEOUT 60)

# Header-only test of the device cuRAND skip-ahead (no JIT/link needed).
add_executable(test_curand_skipahead unit/test_curand_skipahead.cpp)
target_include_directories(test_curand_skipahead PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME CurandSkipAhead COMMAND test_curand_skipahead)
set_tests_properties(CurandSkipAhead PROPERTIES TIMEOUT 30)

# Header-only FP8/FP4 quantized GEMM test.
add_executable(test_fp_quant unit/test_fp_quant.cpp)
target_include_directories(test_fp_quant PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME FPQuantGemm COMMAND test_fp_quant)
set_tests_properties(FPQuantGemm PROPERTIES TIMEOUT 30)

add_executable(test_golden_vectors api/test_golden_vectors.cpp)
target_link_libraries(test_golden_vectors PRIVATE vgre_cudart)
add_test(NAME GoldenVectors COMMAND test_golden_vectors)
set_tests_properties(GoldenVectors PROPERTIES TIMEOUT 60)

# The iGPU transpiler compile-check needs the OpenCL backend: the executor
# header includes <CL/cl.h> and transpileToOpenCL lives in the OpenCL-gated .cpp.
# Only build it when the backend is enabled (otherwise the OpenCL headers are
# absent, e.g. on CI runners without an OpenCL SDK).
if(VGRE_USE_OPENCL_BACKEND)
    add_executable(test_igpu_transpile integration/test_igpu_transpile.cpp)
    target_link_libraries(test_igpu_transpile PRIVATE vgre)
    add_test(NAME IGPUTranspileCompile COMMAND test_igpu_transpile)
    set_tests_properties(IGPUTranspileCompile PROPERTIES TIMEOUT 60)
endif()

# PyTorch end-to-end validation harness (Track 24): runs VGRE's cuBLAS via
# ctypes and compares to torch. Prefers the project .venv (which has torch); the
# script self-SKIPs if torch/numpy are unavailable.
if(EXISTS "${CMAKE_SOURCE_DIR}/.venv/bin/python")
    set(_vgre_py "${CMAKE_SOURCE_DIR}/.venv/bin/python")
else()
    find_program(_vgre_py NAMES python3 python)
endif()
if(_vgre_py)
    add_test(NAME PyTorchValidation
             COMMAND ${_vgre_py} ${CMAKE_CURRENT_SOURCE_DIR}/integration/pytorch_validation.py)
    set_tests_properties(PyTorchValidation PROPERTIES TIMEOUT 120)
endif()

add_executable(test_memory_pool unit/test_memory_pool.cpp)
target_link_libraries(test_memory_pool PRIVATE vgre)
add_test(NAME MemoryPool COMMAND test_memory_pool)

add_executable(test_memory_scheduler_benchmarks unit/test_memory_scheduler_benchmarks.cpp)
target_link_libraries(test_memory_scheduler_benchmarks PRIVATE vgre)
add_test(NAME MemorySchedulerBenchmarks COMMAND test_memory_scheduler_benchmarks)
set_tests_properties(MemorySchedulerBenchmarks PROPERTIES TIMEOUT 180)

add_executable(test_scheduler_benchmark unit/test_scheduler_benchmark.cpp)
target_link_libraries(test_scheduler_benchmark PRIVATE vgre)
add_test(NAME SchedulerBenchmark COMMAND test_scheduler_benchmark)
set_tests_properties(SchedulerBenchmark PROPERTIES TIMEOUT 120)

add_executable(test_vector_engine_benchmark unit/test_vector_engine_benchmark.cpp)
target_link_libraries(test_vector_engine_benchmark PRIVATE vgre)
add_test(NAME VectorEngineBenchmark COMMAND test_vector_engine_benchmark)
set_tests_properties(VectorEngineBenchmark PROPERTIES TIMEOUT 120)

add_executable(test_matmul_amx unit/test_matmul_amx.cpp)
target_link_libraries(test_matmul_amx PRIVATE vgre)
add_test(NAME MatMulAMX COMMAND test_matmul_amx)
set_tests_properties(MatMulAMX PROPERTIES TIMEOUT 60)

add_executable(test_memory_manager_benchmark unit/test_memory_manager_benchmark.cpp)
target_link_libraries(test_memory_manager_benchmark PRIVATE vgre)
add_test(NAME MemoryManagerBenchmark COMMAND test_memory_manager_benchmark)
set_tests_properties(MemoryManagerBenchmark PROPERTIES TIMEOUT 180)

# ── TCP Cluster Module Unit Tests (Phase 5, Tasks 33.4–39.4) ──────────────
add_executable(test_packet_handler
    advanced/tcp_cluster/test_packet_handler.cpp)
target_link_libraries(test_packet_handler PRIVATE vgre)
add_test(NAME PacketHandler COMMAND test_packet_handler)

add_executable(test_collective_ops_manager
    advanced/tcp_cluster/test_collective_ops_manager.cpp)
target_link_libraries(test_collective_ops_manager PRIVATE vgre)
add_test(NAME CollectiveOpsManager COMMAND test_collective_ops_manager)
set_tests_properties(CollectiveOpsManager PROPERTIES TIMEOUT 180)

add_executable(test_connection_manager
    advanced/tcp_cluster/test_connection_manager.cpp)
target_link_libraries(test_connection_manager PRIVATE vgre)
add_test(NAME ConnectionManager COMMAND test_connection_manager)

add_executable(test_security_manager
    advanced/tcp_cluster/test_security_manager.cpp)
target_link_libraries(test_security_manager PRIVATE vgre)
add_test(NAME SecurityManager COMMAND test_security_manager)

add_executable(test_discovery_manager
    advanced/tcp_cluster/test_discovery_manager.cpp)
target_link_libraries(test_discovery_manager PRIVATE vgre)
add_test(NAME DiscoveryManager COMMAND test_discovery_manager)

add_executable(test_dispatch_manager
    advanced/tcp_cluster/test_dispatch_manager.cpp)
target_link_libraries(test_dispatch_manager PRIVATE vgre)
add_test(NAME DispatchManager COMMAND test_dispatch_manager)

add_executable(test_memory_sync_manager
    advanced/tcp_cluster/test_memory_sync_manager.cpp)
target_link_libraries(test_memory_sync_manager PRIVATE vgre)
add_test(NAME MemorySyncManager COMMAND test_memory_sync_manager)

# ── TCP Cluster Modular Unit Tests (Hardening Phase) ──────────────────────
add_executable(test_tcp_cluster_testability
    advanced/test_tcp_cluster_testability.cpp
    advanced/tcp_cluster/mocks.cpp)
target_link_libraries(test_tcp_cluster_testability PRIVATE vgre)
target_include_directories(test_tcp_cluster_testability PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME TCPClusterTestability COMMAND test_tcp_cluster_testability)
set_tests_properties(TCPClusterTestability PROPERTIES TIMEOUT 60)

add_executable(test_tcp_cluster_preservation_testability
    advanced/test_tcp_cluster_preservation_testability.cpp
    advanced/tcp_cluster/mocks.cpp)
target_link_libraries(test_tcp_cluster_preservation_testability PRIVATE vgre)
target_include_directories(test_tcp_cluster_preservation_testability PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME TCPClusterPreservationTestability COMMAND test_tcp_cluster_preservation_testability)
set_tests_properties(TCPClusterPreservationTestability PROPERTIES TIMEOUT 60)

add_executable(test_tcp_cluster_all_operations_preservation
    advanced/test_tcp_cluster_all_operations_preservation.cpp
    advanced/tcp_cluster/mocks.cpp)
target_link_libraries(test_tcp_cluster_all_operations_preservation PRIVATE vgre)
target_include_directories(test_tcp_cluster_all_operations_preservation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME TCPClusterAllOpsPreservation COMMAND test_tcp_cluster_all_operations_preservation)
set_tests_properties(TCPClusterAllOpsPreservation PROPERTIES TIMEOUT 600 RESOURCE_LOCK vgre_tcp_cluster_port)

add_executable(test_diagnostic_logger
    advanced/test_diagnostic_logger.cpp)
target_link_libraries(test_diagnostic_logger PRIVATE vgre)
add_test(NAME DiagnosticLogger COMMAND test_diagnostic_logger)

# QUEUE-29: B-tree region lookup — O(log n) std::map<uintptr_t, ManagedRegion>
# Standalone: no vgre linkage — pure std::map instrumented comparison test.
add_executable(test_btree_region_lookup unit/test_btree_region_lookup.cpp)
add_test(NAME BTreeRegionLookup COMMAND test_btree_region_lookup)
set_tests_properties(BTreeRegionLookup PROPERTIES TIMEOUT 30)

# QUEUE-34: Robin Hood open-addressing hash table — 10k-entry stress test.
# Standalone: header-only, no vgre linkage needed.
add_executable(test_robin_hood_hash_table unit/test_robin_hood_hash_table.cpp)
target_include_directories(test_robin_hood_hash_table PRIVATE
    ${CMAKE_SOURCE_DIR}/include)
add_test(NAME RobinHoodHashTable COMMAND test_robin_hood_hash_table)
set_tests_properties(RobinHoodHashTable PROPERTIES TIMEOUT 30)

# QUEUE-50: SipHash-2-4 — known test vector + collision resistance in RobinHoodHashTable.
add_executable(test_siphash unit/test_siphash.cpp)
target_link_libraries(test_siphash PRIVATE vgre_common)
target_include_directories(test_siphash PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME SipHash24 COMMAND test_siphash)
set_tests_properties(SipHash24 PROPERTIES TIMEOUT 30)

# QUEUE-51: Fibonacci Max-Heap — O(1) insert, O(log n) pop, O(1) increase_key.
add_executable(test_fib_heap unit/test_fib_heap.cpp)
target_link_libraries(test_fib_heap PRIVATE vgre)
target_include_directories(test_fib_heap PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME FibHeap COMMAND test_fib_heap)
set_tests_properties(FibHeap PROPERTIES TIMEOUT 30)

# QUEUE-58: Treiber stack — LIFO, empty-pop, reclamation, and 8-thread concurrency.
add_executable(test_treiber_stack unit/test_treiber_stack.cpp)
target_include_directories(test_treiber_stack PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME TreiberStack COMMAND test_treiber_stack)
set_tests_properties(TreiberStack PROPERTIES TIMEOUT 60)

# ── QUEUE-47/52: TRMM strided-batched + TRSV batched ─────────────────────────
add_executable(test_trmm_trsv_batched unit/test_trmm_trsv_batched.cpp)
target_link_libraries(test_trmm_trsv_batched PRIVATE vgre)
add_test(NAME TrmmTrsvBatched COMMAND test_trmm_trsv_batched)
set_tests_properties(TrmmTrsvBatched PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR}" TIMEOUT 30)

# ── QUEUE-49: Event creation flags + elapsed time ────────────────────────────
add_executable(test_event_flags unit/test_event_flags.cpp)
target_link_libraries(test_event_flags PRIVATE vgre)
add_test(NAME EventFlags COMMAND test_event_flags)
set_tests_properties(EventFlags PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR}" TIMEOUT 30)

# ── Runtime block-threading toggle (vgre_set_block_threads is a real control) ─
if(VGRE_ENABLE_JIT)  # JIT-only test (uses vgre_jit_* runtime intrinsics)
    add_executable(test_block_threads_toggle unit/test_block_threads_toggle.cpp)
    target_link_libraries(test_block_threads_toggle PRIVATE vgre)
    add_test(NAME BlockThreadsToggle COMMAND test_block_threads_toggle)
    set_tests_properties(BlockThreadsToggle PROPERTIES
        ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR}"
        TIMEOUT 120 RESOURCE_LOCK vgre_llvm_jit)
endif()

# ── Cross-Platform Integration Tests ────────────────────────────────────────
add_executable(test_cross_platform_tcp_cluster
    integration/test_cross_platform_tcp_cluster.cpp)
target_link_libraries(test_cross_platform_tcp_cluster PRIVATE vgre)
add_test(NAME CrossPlatformTCPCluster COMMAND test_cross_platform_tcp_cluster)
set_tests_properties(CrossPlatformTCPCluster PROPERTIES TIMEOUT 120)

add_executable(test_cross_platform_networking
    integration/test_cross_platform_networking.cpp)
target_link_libraries(test_cross_platform_networking PRIVATE vgre)
add_test(NAME CrossPlatformNetworking COMMAND test_cross_platform_networking)
set_tests_properties(CrossPlatformNetworking PROPERTIES TIMEOUT 60)

add_executable(test_cross_platform_socket_compatibility
    integration/test_cross_platform_socket_compatibility.cpp)
target_link_libraries(test_cross_platform_socket_compatibility PRIVATE vgre)
add_test(NAME CrossPlatformSocketCompat COMMAND test_cross_platform_socket_compatibility)
set_tests_properties(CrossPlatformSocketCompat PROPERTIES TIMEOUT 60)

add_executable(test_cross_platform_error_handling
    integration/test_cross_platform_error_handling.cpp)
target_link_libraries(test_cross_platform_error_handling PRIVATE vgre)
add_test(NAME CrossPlatformErrorHandling COMMAND test_cross_platform_error_handling)

add_executable(test_cross_platform_memory_management
    integration/test_cross_platform_memory_management.cpp)
target_link_libraries(test_cross_platform_memory_management PRIVATE vgre)
add_test(NAME CrossPlatformMemoryManagement COMMAND test_cross_platform_memory_management)

add_executable(test_cross_platform_windows_access_violation_prevention
    integration/test_cross_platform_windows_access_violation_prevention.cpp)
target_link_libraries(test_cross_platform_windows_access_violation_prevention PRIVATE vgre)
add_test(NAME CrossPlatformWinAVPrevention
    COMMAND test_cross_platform_windows_access_violation_prevention)

add_executable(test_tcp_cluster_preservation_integration
    integration/test_tcp_cluster_preservation.cpp)
target_link_libraries(test_tcp_cluster_preservation_integration PRIVATE vgre)
add_test(NAME TCPClusterPreservationIntegration
    COMMAND test_tcp_cluster_preservation_integration)
set_tests_properties(TCPClusterPreservationIntegration PROPERTIES TIMEOUT 120)

add_executable(test_tcp_cluster_windows_bug_exploration
    integration/test_tcp_cluster_windows_bug_exploration.cpp)
target_link_libraries(test_tcp_cluster_windows_bug_exploration PRIVATE vgre)
add_test(NAME TCPClusterWindowsBugExploration
    COMMAND test_tcp_cluster_windows_bug_exploration)
set_tests_properties(TCPClusterWindowsBugExploration PROPERTIES TIMEOUT 60)

# ── Unit Safety Tests ────────────────────────────────────────────────────────
add_executable(test_tcp_cluster_struct_packing
    unit/test_tcp_cluster_struct_packing.cpp)
target_link_libraries(test_tcp_cluster_struct_packing PRIVATE vgre)
add_test(NAME TCPClusterStructPacking COMMAND test_tcp_cluster_struct_packing)

add_executable(test_security_handshake_buffer_safety
    unit/test_security_handshake_buffer_safety.cpp)
target_link_libraries(test_security_handshake_buffer_safety PRIVATE vgre)
add_test(NAME SecurityHandshakeBufferSafety
    COMMAND test_security_handshake_buffer_safety)

add_executable(test_udp_discovery_buffer_safety
    unit/test_udp_discovery_buffer_safety.cpp)
target_link_libraries(test_udp_discovery_buffer_safety PRIVATE vgre)
add_test(NAME UDPDiscoveryBufferSafety COMMAND test_udp_discovery_buffer_safety)

# ── Kernel Fusion Integration Test ─────────────────────────────────────────
if(VGRE_ENABLE_JIT)  # JIT-only / broader-CUDA-C-subset / dual-registry follow-on
    add_executable(test_kernel_fusion integration/test_kernel_fusion.cpp)
    target_link_libraries(test_kernel_fusion PRIVATE vgre)
    add_test(NAME KernelFusionIntegration COMMAND test_kernel_fusion)
    set_tests_properties(KernelFusionIntegration PROPERTIES TIMEOUT 30)
endif()

# ── WebSocket Transport Integration Test ───────────────────────────────────
add_executable(test_websocket_transport integration/test_websocket_transport.cpp)
target_link_libraries(test_websocket_transport PRIVATE vgre)
add_test(NAME WebSocketTransportIntegration COMMAND test_websocket_transport)
set_tests_properties(WebSocketTransportIntegration PROPERTIES TIMEOUT 10)

# ── Python end-to-end test (CUDA-on-CPU via C API) ─────────────────────────
# Use the project .venv interpreter so numpy and other dependencies are available.
set(VGRE_VENV_PYTHON "${CMAKE_SOURCE_DIR}/.venv/bin/python3")
if(EXISTS "${VGRE_VENV_PYTHON}")
    add_test(NAME PythonCAPIVectorAdd
        COMMAND "${VGRE_VENV_PYTHON}" ${CMAKE_SOURCE_DIR}/test_cuda_on_cpu.py)
    set_tests_properties(PythonCAPIVectorAdd PROPERTIES
        ENVIRONMENT "VGRE_BENCHMARK=OFF;VGRE_IPC_MODE=OFF;VGRE_BUILD_DIR=${CMAKE_BINARY_DIR};LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR}"
        LABELS "python;e2e"
        SKIP_RETURN_CODE 77
    )
else()
    # Fallback: use the system Python3 found by CMake.
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        add_test(NAME PythonCAPIVectorAdd
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/test_cuda_on_cpu.py)
        set_tests_properties(PythonCAPIVectorAdd PROPERTIES
            ENVIRONMENT "VGRE_BENCHMARK=OFF;VGRE_IPC_MODE=OFF;VGRE_BUILD_DIR=${CMAKE_BINARY_DIR};LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR}"
            LABELS "python;e2e"
            SKIP_RETURN_CODE 77
        )
    endif()
endif()

# VGRE-LM Python bindings: train a tiny GPT + tokenizer, generate, checkpoint
# round-trip — all through the ctypes wheel API, offline.
if(EXISTS "${VGRE_VENV_PYTHON}")
    add_test(NAME PythonLmBindings
        COMMAND "${VGRE_VENV_PYTHON}" ${CMAKE_SOURCE_DIR}/tests/python/test_lm_bindings.py)
    set_tests_properties(PythonLmBindings PROPERTIES
        # VGRE_LIB_PATH is _find_library()'s first, highest-priority check
        # (bindings/python/vgre/_native.py) and, unlike LD_LIBRARY_PATH/
        # DYLD_LIBRARY_PATH, is honored on every platform including Windows,
        # where _find_library() otherwise checks %LOCALAPPDATA%\VGRE\vgre.dll
        # BEFORE the build directory — silently running the test against
        # whatever was last installed there instead of this build, however
        # stale (this cost hours of chasing a phantom "missing symbol" that
        # was really "missing from that unrelated older DLL").
        ENVIRONMENT "VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python"
        LABELS "python;e2e"
        TIMEOUT 240
        SKIP_RETURN_CODE 77
    )
elseif(Python3_FOUND)
    add_test(NAME PythonLmBindings
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/python/test_lm_bindings.py)
    set_tests_properties(PythonLmBindings PROPERTIES
        ENVIRONMENT "VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python"
        LABELS "python;e2e"
        TIMEOUT 240
        SKIP_RETURN_CODE 77
    )
endif()

# Token streaming + the OpenAI-compatible `vgre serve` HTTP API (loopback only).
if(EXISTS "${VGRE_VENV_PYTHON}")
    set(_vgre_serve_python "${VGRE_VENV_PYTHON}")
elseif(Python3_FOUND)
    set(_vgre_serve_python "${Python3_EXECUTABLE}")
endif()
if(_vgre_serve_python)
    add_test(NAME PythonServe
        COMMAND "${_vgre_serve_python}" ${CMAKE_SOURCE_DIR}/tests/python/test_serve.py)
    set_tests_properties(PythonServe PROPERTIES
        ENVIRONMENT "VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python"
        LABELS "python;e2e"
        TIMEOUT 300
        SKIP_RETURN_CODE 77
    )
    # Phi-3 GGUF through LanguageModel.from_gguf vs the Hugging Face reference.
    add_test(NAME PythonPhi3Gguf
        COMMAND "${_vgre_serve_python}" ${CMAKE_SOURCE_DIR}/tests/python/test_phi3_gguf.py)
    set_tests_properties(PythonPhi3Gguf PROPERTIES
        ENVIRONMENT "VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python"
        LABELS "python;e2e"
        TIMEOUT 120
        SKIP_RETURN_CODE 77
    )
    add_test(NAME PythonGemma
        COMMAND "${_vgre_serve_python}" ${CMAKE_SOURCE_DIR}/tests/python/test_gemma.py)
    set_tests_properties(PythonGemma PROPERTIES
        ENVIRONMENT "VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python"
        LABELS "python;e2e"
        TIMEOUT 120
        SKIP_RETURN_CODE 77
    )
    add_test(NAME PythonRopeScaling
        COMMAND "${_vgre_serve_python}" ${CMAKE_SOURCE_DIR}/tests/python/test_rope_scaling.py)
    set_tests_properties(PythonRopeScaling PROPERTIES
        ENVIRONMENT "VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python"
        LABELS "python;e2e"
        TIMEOUT 120
        SKIP_RETURN_CODE 77
    )
    add_test(NAME PythonHybridModels
        COMMAND "${_vgre_serve_python}" ${CMAKE_SOURCE_DIR}/tests/python/test_hybrid_models.py)
    set_tests_properties(PythonHybridModels PROPERTIES
        ENVIRONMENT "VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python"
        LABELS "python;e2e"
        TIMEOUT 120
        SKIP_RETURN_CODE 77
    )
    add_test(NAME PythonMoeModels
        COMMAND "${_vgre_serve_python}" ${CMAKE_SOURCE_DIR}/tests/python/test_moe_models.py)
    set_tests_properties(PythonMoeModels PROPERTIES
        ENVIRONMENT "VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python"
        LABELS "python;e2e"
        TIMEOUT 120
        SKIP_RETURN_CODE 77
    )
endif()

# GGUF auto-configuration: parse a real typed-metadata fixture, load its weights,
# apply RoPE/norm settings, then run generation through the Python bindings.
if(EXISTS "${VGRE_VENV_PYTHON}")
    add_test(NAME PythonGgufAutoConfig
        COMMAND "${VGRE_VENV_PYTHON}" ${CMAKE_SOURCE_DIR}/tests/python/test_gguf_auto_config.py)
    set_tests_properties(PythonGgufAutoConfig PROPERTIES
        ENVIRONMENT "VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python"
        LABELS "python;e2e"
        TIMEOUT 240
        SKIP_RETURN_CODE 77
    )
elseif(Python3_FOUND)
    add_test(NAME PythonGgufAutoConfig
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/python/test_gguf_auto_config.py)
    set_tests_properties(PythonGgufAutoConfig PROPERTIES
        ENVIRONMENT "VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python"
        LABELS "python;e2e"
        TIMEOUT 240
        SKIP_RETURN_CODE 77
    )
endif()

set(_vgre_cli_test_python "${VGRE_VENV_PYTHON}")
if(NOT EXISTS "${_vgre_cli_test_python}")
    set(_vgre_cli_test_python "${Python3_EXECUTABLE}")
endif()
if(UNIX AND _vgre_cli_test_python)
    add_test(NAME VgreCliNativeLibrarySelection
        COMMAND ${_vgre_cli_test_python}
            ${CMAKE_SOURCE_DIR}/tests/python/test_vgre_cli_native_library_selection.py)
    set_tests_properties(VgreCliNativeLibrarySelection PROPERTIES
        LABELS "python;cli"
        TIMEOUT 30)
endif()

# vgre.nn: build + train an MLP and a CNN from pure Python on the autograd C ABI.
set(_vgre_nn_py "${VGRE_VENV_PYTHON}")
if(NOT EXISTS "${_vgre_nn_py}")
    set(_vgre_nn_py "${Python3_EXECUTABLE}")
endif()
if(_vgre_nn_py)
    add_test(NAME PythonNn COMMAND "${_vgre_nn_py}" ${CMAKE_SOURCE_DIR}/tests/python/test_nn.py)
    set_tests_properties(PythonNn PROPERTIES
        # See PythonLmBindings above for why VGRE_LIB_PATH is required on
        # Windows specifically (bindings/python/vgre/_native.py checks
        # %LOCALAPPDATA%\VGRE\vgre.dll before the build directory).
        ENVIRONMENT "VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python"
        LABELS "python;e2e"
        # This exercises ~50 independent nn ops/module checks plus several small
        # training loops (transformer, GPT, MoE, Mamba, …) end-to-end through
        # ctypes. Runtime is highly variable on constrained/thermally-loaded
        # hosts — measured anywhere from ~675s to ~1190s for byte-identical,
        # fully-correct output on the same machine depending on system load —
        # so this needs a generous margin rather than a tight bound.
        TIMEOUT 1800
        # This is CPU-bound for its entire ~675s run (native training loops
        # driven from Python); running any other test concurrently with it
        # starves both under ctest's parallel scheduling and can push
        # unrelated tests past their own TIMEOUT. Force it to run alone.
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
    )

    # Real 2-process data-parallel training over the lightweight libvgre_nn
    # collective: spawns rank 0 + rank 1, each trains a data shard, then
    # all_reduce_gradients() syncs over a real TCP socket. Requires the
    # vgre_nn target (env points the workers at libvgre_nn.so).
    if(TARGET vgre_nn)
        add_test(NAME PythonNnDistributed
                 COMMAND "${_vgre_nn_py}" ${CMAKE_SOURCE_DIR}/tests/python/test_nn_distributed.py)
        set_tests_properties(PythonNnDistributed PROPERTIES
            ENVIRONMENT "VGRE_IPC_MODE=OFF;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python;VGRE_NN_LIB=$<TARGET_FILE:vgre_nn>"
            LABELS "python;e2e"
            TIMEOUT 120
            SKIP_RETURN_CODE 77
        )

        # Multi-step DP: 8 full train iterations across 2 real processes with
        # AdamW state under gradient sync — catches cross-step drift and is
        # checked against a single-process full-batch run of the same loop.
        add_test(NAME PythonNnDistributedMultistep
                 COMMAND "${_vgre_nn_py}" ${CMAKE_SOURCE_DIR}/tests/python/test_nn_distributed_multistep.py)
        set_tests_properties(PythonNnDistributedMultistep PROPERTIES
            ENVIRONMENT "VGRE_IPC_MODE=OFF;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python;VGRE_NN_LIB=$<TARGET_FILE:vgre_nn>"
            LABELS "python;e2e"
            TIMEOUT 120
            SKIP_RETURN_CODE 77
        )

        # LoRA adapters (CPU fine-tuning: grad-correctness vs NumPy, frozen
        # base, training, merge, adapter save/load) + HNSW VectorIndex binding
        # (recall vs brute force, save/load) — the local-AI additions.
        add_test(NAME PythonNnLoraVector
                 COMMAND "${_vgre_nn_py}" ${CMAKE_SOURCE_DIR}/tests/python/test_nn_lora_vector.py)
        set_tests_properties(PythonNnLoraVector PROPERTIES
            ENVIRONMENT "VGRE_IPC_MODE=OFF;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python;VGRE_LIB_PATH=$<TARGET_FILE:vgre_nn>"
            LABELS "python;e2e"
            TIMEOUT 120
            SKIP_RETURN_CODE 77
        )

        # Tensor parallelism across 2 real processes: sharded-weight forward
        # reconstructs the full matmul via the TCP all_reduce, shard gradients
        # match the row-blocks of the full gradient, and a sharded SGD run
        # reassembles to the single-process full-model trajectory.
        add_test(NAME PythonNnTensorParallel
                 COMMAND "${_vgre_nn_py}" ${CMAKE_SOURCE_DIR}/tests/python/test_nn_tensor_parallel.py)
        set_tests_properties(PythonNnTensorParallel PROPERTIES
            ENVIRONMENT "VGRE_IPC_MODE=OFF;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python;VGRE_NN_LIB=$<TARGET_FILE:vgre_nn>"
            LABELS "python;e2e"
            TIMEOUT 120
            SKIP_RETURN_CODE 77
        )

        # Expert-parallel MoE across 2 real processes: experts sharded by rank,
        # each rank's partial summed via the TCP all_reduce reconstructs the
        # single-process output; router-gradient sum and sharded expert gradients
        # match the single-process run.
        add_test(NAME PythonNnExpertParallel
                 COMMAND "${_vgre_nn_py}" ${CMAKE_SOURCE_DIR}/tests/python/test_nn_expert_parallel.py)
        set_tests_properties(PythonNnExpertParallel PROPERTIES
            ENVIRONMENT "VGRE_IPC_MODE=OFF;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python;VGRE_NN_LIB=$<TARGET_FILE:vgre_nn>"
            LABELS "python;e2e"
            TIMEOUT 120
            SKIP_RETURN_CODE 77
        )
    endif()
endif()

# ── Global Test Configuration ──────────────────────────────────────────────
# Disable background hardware benchmarks and optional IPC services during
# tests to ensure deterministic performance and prevent CPU resource
# contention/leakage.
#
# LD_LIBRARY_PATH: Force tests to use the freshly-built libvgre.so from the
# build tree. On Linux, RUNPATH is searched after the ldconfig cache, so a
# stale system-installed libvgre (e.g. /usr/local/lib/libvgre.so.0) would
# otherwise be loaded instead of the current build — causing ABI mismatches
# and hard-to-diagnose SEGFAULTs.
#
# APPEND (not set_tests_properties, which REPLACES the property) so per-test
# variables declared with add_test above — e.g. VGRE_NATIVE_ABI for
# CudaNativeWin64Abi, PYTHONPATH for the Python suites — survive.
get_directory_property(vgre_full_test_list TESTS)
set_property(TEST ${vgre_full_test_list} APPEND PROPERTY
    ENVIRONMENT "VGRE_BENCHMARK=OFF;VGRE_IPC_MODE=OFF;VGRE_BUILD_DIR=${CMAKE_BINARY_DIR};LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR}"
)

# HardwareTokenManager validates token encrypt/decrypt/store *correctness*, not
# KDF strength, so run it with the minimum PBKDF2 iteration count instead of the
# deliberately-expensive 600k production default (the test was the suite's single
# biggest time sink). Re-set ENVIRONMENT here, AFTER the global setter above
# (which replaces — not appends — the property), preserving the global vars.
# Production code is unaffected; only this test process gets the override.
if("HardwareTokenManager" IN_LIST vgre_full_test_list)
    set_tests_properties(HardwareTokenManager PROPERTIES
        ENVIRONMENT "VGRE_BENCHMARK=OFF;VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_PBKDF2_ITERATIONS=10000")
endif()

# The Python e2e tests need VGRE_LIB_PATH/PYTHONPATH (see the comments where
# they were originally add_test()'d, above), but those got silently replaced
# by the global ENVIRONMENT setter above (set_tests_properties REPLACES the
# property, it does not merge/append) — same class of bug already called out
# for HardwareTokenManager. Re-set them here, after the global setter, still
# preserving the global vars.
if("PythonLmBindings" IN_LIST vgre_full_test_list)
    set_tests_properties(PythonLmBindings PROPERTIES
        ENVIRONMENT "VGRE_BENCHMARK=OFF;VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python")
endif()
if("PythonGgufAutoConfig" IN_LIST vgre_full_test_list)
    set_tests_properties(PythonGgufAutoConfig PROPERTIES
        ENVIRONMENT "VGRE_BENCHMARK=OFF;VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python")
endif()
if("PythonNn" IN_LIST vgre_full_test_list)
    set_tests_properties(PythonNn PROPERTIES
        ENVIRONMENT "VGRE_BENCHMARK=OFF;VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python")
endif()
if("PythonNnExpertParallel" IN_LIST vgre_full_test_list)
    set_tests_properties(PythonNnExpertParallel PROPERTIES
        ENVIRONMENT "VGRE_BENCHMARK=OFF;VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python;VGRE_NN_LIB=$<TARGET_FILE:vgre_nn>")
endif()

# ── Network/TCP serialization ──────────────────────────────────────────────
# All tests that bind to TCP/UDP ports share vgre_tcp_cluster_port so CTest
# never runs two of them at the same time, preventing port conflicts and
# SEGFAULT/timeout under parallel -j execution.
# Network-binding tests — serialized via RESOURCE_LOCK to prevent port conflicts.
# Only tests that actually bind TCP/UDP sockets to localhost ports are listed.
# Pure in-memory unit tests (PacketHandler, ConnectionManager, etc.) are excluded.
set_tests_properties(
    TCPClusterIntegration
    P2PPerformanceIntegration
    test_phase3_cluster
    TCPClusterPreservation
    TCPClusterSecurityPolicy
    TCPClusterArchitecture
    TCPClusterComprehensivePreservation
    TCPClusterHybridAuth
    TCPClusterSecurityHybrid
    TCPClusterPreservationIntegration
    TCPClusterWindowsBugExploration
    TCPClusterTestability
    TCPClusterPreservationTestability
    TCPClusterAllOpsPreservation
    CrossPlatformNetworking
    CrossPlatformSocketCompat
    WebSocketTransportIntegration
    PROPERTIES RESOURCE_LOCK vgre_tcp_cluster_port
)

# ── Heaviest JIT + multi-device tests (Track 6) ────────────────────────────
# A *small* curated set that each fork clang AND spin multiple device worker
# pools (multi-device tests double the thread count). Even under `ctest -j2
# --test-load`, two of these running together can oversubscribe a small runner
# and time one out. Serialize ONLY these few with a shared lock (measured to
# remove the residual flake) — not a blanket lock, which previously backfired.
foreach(_jh
        MultiDeviceCooperativeComprehensive MultiDeviceIntegration
        ClangEnhanced SASSDetection DeviceCurandIntegration)
    if("${_jh}" IN_LIST vgre_full_test_list)
        set_tests_properties(${_jh} PROPERTIES RESOURCE_LOCK vgre_jit_heavy)
    endif()
endforeach()

# ── Python integration tests ─────────────────────────────────────────────────
# Prefer the project .venv (has numpy/torch/tf); fall back to a system python.
if(EXISTS "${CMAKE_SOURCE_DIR}/.venv/bin/python")
    set(_vgre_intpy "${CMAKE_SOURCE_DIR}/.venv/bin/python")
else()
    find_program(_vgre_intpy NAMES python3 python)
endif()
if(_vgre_intpy)
    add_test(NAME PyTorchIntegration
             COMMAND ${_vgre_intpy} ${CMAKE_SOURCE_DIR}/tests/python/test_pytorch.py
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(PyTorchIntegration PROPERTIES
                         ENVIRONMENT "VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python"
                         TIMEOUT 120
                         LABELS "python"
                         SKIP_REGULAR_EXPRESSION "ModuleNotFoundError|ImportError|No module named|SKIP:")
    add_test(NAME TensorFlowIntegration
             COMMAND ${_vgre_intpy} ${CMAKE_SOURCE_DIR}/tests/python/test_tensorflow.py
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(TensorFlowIntegration PROPERTIES
                         ENVIRONMENT "VGRE_IPC_MODE=OFF;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR};DYLD_LIBRARY_PATH=${CMAKE_BINARY_DIR};VGRE_LIB_PATH=$<TARGET_FILE:vgre>;PYTHONPATH=${CMAKE_SOURCE_DIR}/bindings/python"
                         TIMEOUT 120
                         LABELS "python"
                         SKIP_REGULAR_EXPRESSION "ModuleNotFoundError|ImportError|No module named|SKIP:")
endif()

# Vulkan compute tier: the in-tree Vulkan ABI declarations against the official
# headers (skips without them), and the SPIR-V tier against the compiled CPU tier
# on whatever Vulkan device is present (skips without one).
add_executable(test_vulkan_abi_layout compiler/test_vulkan_abi_layout.cpp)
target_include_directories(test_vulkan_abi_layout PRIVATE ${PROJECT_SOURCE_DIR}/include)
if(EXISTS "${VGRE_TEST_FIXTURES_DIR}/vulkan-headers/include/vulkan/vulkan_core.h")
    target_include_directories(test_vulkan_abi_layout PRIVATE "${VGRE_TEST_FIXTURES_DIR}/vulkan-headers/include")
endif()
add_test(NAME VulkanAbiLayout COMMAND test_vulkan_abi_layout)
set_tests_properties(VulkanAbiLayout PROPERTIES SKIP_RETURN_CODE 77)
# Metal compute tier (MSL generated in-tree): translation checks everywhere, GPU runs on Apple.
add_executable(test_metal_backend compiler/test_metal_backend.cpp)
target_link_libraries(test_metal_backend PRIVATE vgre Threads::Threads)
add_test(NAME MetalBackend COMMAND test_metal_backend)
set_tests_properties(MetalBackend PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600)

add_executable(test_vulkan_backend compiler/test_vulkan_backend.cpp)
target_link_libraries(test_vulkan_backend PRIVATE vgre Threads::Threads)
add_test(NAME VulkanBackend COMMAND test_vulkan_backend)
set_tests_properties(VulkanBackend PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600)
# The same tests with 64-bit integers emulated as 32-bit pairs (as on Apple GPUs and
# devices without shaderInt64), on whatever device the lane has, and every buffer copied
# in and out (host import off) where the first run uses host memory in place.
add_test(NAME VulkanBackendInt64Emulated COMMAND test_vulkan_backend)
set_tests_properties(VulkanBackendInt64Emulated PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600
                     ENVIRONMENT "VGRE_VULKAN_INT64_EMULATION=1;VGRE_VULKAN_HOST_IMPORT=0")

# Every API entry point that may touch device memory starts with VGRE_HOST_ACCESS()
# (a source scan: resident GPU data is synchronised around each of them).
add_executable(test_api_host_access_hooks unit/test_api_host_access_hooks.cpp)
target_compile_definitions(test_api_host_access_hooks PRIVATE VGRE_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
add_test(NAME ApiHostAccessHooks COMMAND test_api_host_access_hooks)

# Device memory resident on the GPU between launches under CUDA's memcpy rule (host
# import off, so any Vulkan device takes the discrete-GPU path): every host access path.
add_executable(test_vulkan_residency api/test_vulkan_residency.cpp)
target_link_libraries(test_vulkan_residency PRIVATE vgre Threads::Threads)
add_test(NAME VulkanResidency COMMAND test_vulkan_residency)
set_tests_properties(VulkanResidency PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)

# The same rule for the Metal tier's resident buffers (Apple; skips elsewhere).
add_executable(test_metal_residency api/test_metal_residency.cpp)
target_link_libraries(test_metal_residency PRIVATE vgre Threads::Threads)
add_test(NAME MetalResidency COMMAND test_metal_residency)
set_tests_properties(MetalResidency PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)
# Zero copy on the Metal tier: allocations kept in place, and wrapped per launch.
add_executable(test_metal_no_copy api/test_metal_no_copy.cpp)
target_link_libraries(test_metal_no_copy PRIVATE vgre Threads::Threads)
add_test(NAME MetalNoCopy COMMAND test_metal_no_copy)
set_tests_properties(MetalNoCopy PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)
add_test(NAME MetalNoCopyPerLaunch COMMAND test_metal_no_copy)
set_tests_properties(MetalNoCopyPerLaunch PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300
                     ENVIRONMENT "VGRE_METAL_RESIDENT=0")

# Automatic GPU selection's tier choice under drifting timings.
add_executable(test_tier_chooser unit/test_tier_chooser.cpp)
target_include_directories(test_tier_chooser PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME TierChooser COMMAND test_tier_chooser)

# Integer literal types (int / unsigned / long long / unsigned long long) as C, every CPU tier.
add_executable(test_int_literal_types compiler/test_int_literal_types.cpp)
target_link_libraries(test_int_literal_types PRIVATE vgre Threads::Threads)
add_test(NAME IntLiteralTypes COMMAND test_int_literal_types)

# break / continue / do-while / switch on the compiled tier == the interpreter.
add_executable(test_compiled_control_flow compiler/test_compiled_control_flow.cpp)
target_link_libraries(test_compiled_control_flow PRIVATE vgre Threads::Threads)
add_test(NAME CompiledControlFlow COMMAND test_compiled_control_flow)

# Pointer variables into global memory (&p[i], p += n, ++p, p - q) on every tier.
add_executable(test_cuda_pointer_locals compiler/test_cuda_pointer_locals.cpp)
target_link_libraries(test_cuda_pointer_locals PRIVATE vgre Threads::Threads)
add_test(NAME CudaPointerLocals COMMAND test_cuda_pointer_locals)

# Must run last: patches every test added above (Windows only — see the
# function's definition for why).
vgre_fixup_test_dll_search_path()
