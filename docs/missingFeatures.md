# VGRE — Open Work

**Last updated:** 2026-12-03

This file lists **only what is not done yet**, in priority order for the mission (CUDA and
large models on any CPU, lightweight, built in-tree). Delivered capabilities are in
[`PROJECT_STATUS.md`](PROJECT_STATUS.md); the history is in [`CHANGELOG.md`](CHANGELOG.md).
Every item names what exists today, so nothing here is a placeholder in the code: where a
capability is absent, the code reports a clear error or falls back to a slower tier that is
correct.

## 1. Performance — closing the gap to the CPU's own peak (in-tree, buildable now)

Background and research basis: [`zeroBurdenRoadmap.md`](zeroBurdenRoadmap.md) §7.

| # | Item | Today | Next step |
|---|---|---|---|
| 1.1 | **Warp-as-SIMD execution** — run 8/16 CUDA threads per AVX2/AVX-512/NEON instruction | the native x86-64 JIT runs a whole x-range of threads per call (no per-thread call overhead; saxpy at ~56% of the memory roofline, `bench_roofline`), but each thread is still scalar code | vectorize the native JIT's thread loop across lanes with per-lane masks; then the SSA backend |
| 1.3 | **Reduced-precision matmul by default** — AMX-BF16 and AVX-VNNI/NEON-dot int8 micro-kernels inside the in-tree GEMM | AMX/VNNI exist in `vector_engine_amx` and the C API; the in-tree GEMM packs to f32 | add bf16/int8 micro-kernels to `intree_gemm_f32.cpp` behind the same runtime dispatch |
| 1.4 | **Quantized-weight decode at the memory roofline** | ternary and MXFP4 decode run register-resident column strips (AVX2 and NEON) with table decoding — 34 and 24 GFLOP/s, ~23% and ~30% of their bounds on the 12-thread laptop (`bench_roofline`); int8 GEMVs are vectorized (AVX2/NEON); the standalone GGUF block GEMM (`gemm_q`) decodes scalar (models dequantize at load) | VNNI/NEON-dot integer paths where an int8-activation contract is acceptable; AVX-512 strips |
| 1.5 | **Fusion by default** for elementwise → GEMM → activation → norm chains | pattern-based fusion (flash attention, LayerNorm, GEMM+GELU, transformer block) on the LLVM path | graph-level fusion in the from-scratch tiers |

## 2. Breadth — in-tree, buildable now

| # | Item | Today | Next step |
|---|---|---|---|
| 2.1 | **Pointers into `__shared__` / per-thread arrays on the compiled tier** (`float* p = xs + i;`) | such kernels run correctly on the PTX interpreter (generic addresses) and the Vulkan tier; the compiled tier stores those arrays as typed cells, so it declines them and they run at interpreter speed | byte-addressable shared/local storage on the compiled tier |
| 2.2 | **More GGUF architectures** (Phi-3, Gemma) | Llama, Mistral (Llama tensors + sliding-window attention, read from `<arch>.attention.sliding_window`), Qwen2, BitNet b1.58, Mamba | Phi-3's fused QKV / gate-up tensors; Gemma's GeGLU, embedding scale, `(1+g)` RMSNorm and head_dim ≠ d_model/n_head — each verified against a real checkpoint |

## 3. Real GPU execution

The Vulkan compute tier (`VGRE_EXEC_BACKEND=vulkan`, in-tree SPIR-V, loader opened at run
time) runs the scalar/pointer/shared-memory subset of CUDA-C on any Vulkan GPU — see
[`supportedCudaSubset.md`](supportedCudaSubset.md#gpu-execution-vulkan). Open work:

| # | Item | Today | Next step |
|---|---|---|---|
| 3.1 | **Wider GPU subset** | kernels with pointers re-pointed between buffers, structs/vector types, 8/16/64-bit integers, `__half`, float atomics, warp intrinsics, textures or `printf` stay on the CPU tiers | struct/vector types; warp intrinsics through subgroup operations; `VK_EXT_shader_atomic_float`; `Int64`/`Float16` capabilities where the device has them |
| 3.2 | **GPU-resident memory** | each launch copies the argument allocations to host-visible GPU memory and back | keep allocations resident in device-local memory between launches and copy only on host access, so chains of kernels stay on the GPU |
| 3.3 | **Default-on GPU selection** | opt-in, because results follow Vulkan's (not IEEE-exact) precision for transcendental functions | a per-kernel cost model that picks the GPU for compute-heavy launches, with an exact-math mode |
| 3.4 | **Metal backend** for Apple GPUs without MoltenVK | Apple GPUs run the Vulkan tier through MoltenVK when it is installed | MSL emission from the same front-end |

## 4. Blocked on external hardware, accounts or auditors

| Item | Blocker |
|---|---|
| SEV-SNP / TDX enclaves, HSM, FIPS-140 certification | confidential-computing hardware and an external auditor |
| Homomorphic / threshold cryptography, Intel QAT offload | research scope / accelerator hardware |
| DirectML backend, AD/Kerberos, Windows containers | Windows-specific SDKs and infrastructure |
| `jax.jit(backend='vgre')` PJRT plugin | upstream PJRT C API and MLIR libraries (JAX/TF already run through the StableHLO path) |
| TensorRT-LLM / vLLM compatibility layers | those external runtimes |
| Live AWS/Azure/GCP deployment | cloud accounts (the Terraform module is built) |
| Intel oneAPI (SYCL) and ROCm library shims | those SDKs (the HIP core runtime is done) |
| Physical GPU PMU counters (IPC, occupancy, DRAM traffic) | a physical GPU; VGRE never fabricates them |

## 5. External content and infrastructure

| Item | What is ready | Blocker |
|---|---|---|
| Frontier checkpoints (Llama-3 8B/70B/405B) | the same code path verified on GPT-2 124M and SmolLM2-135M | licence-gated multi-GB downloads |
| Physical multi-node training/inference (70B tensor-parallel, 405B pipeline) | transport, collectives, tensor/pipeline/expert parallelism verified across real OS processes | networked machines |
