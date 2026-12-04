# VGRE — Open Work

**Last updated:** 2026-12-04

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
| 2.4 | **Dense and QK-norm variants** | `Config`/`GPT` and safetensors/GGUF loaders cover Llama, Mistral, Qwen2/3, Phi-3 and Gemma 1/2/3; the C++ Phi-3 loader also handles Phi-4-mini fused projections, while Python config dispatch lists Phi-3. Qwen3 per-head Q/K RMSNorm uses unshifted gains and supports explicit `head_dim`; Gemma 3 uses `1+g`. Both paths have loader coverage. BitNet has a separate GGUF loader. | Add Gemma 4 dense configuration and loader support; Gemma 4 PLE is tracked in 2.8. |
| 2.5 | **MoE checkpoints and shared-expert routing** | `core/moe.h` has CPU grouped single-linear expert math and SwiGLU FFNs, softmax/sigmoid top-k routing, selection-only router bias, optional top-k gate renormalization and route scaling; its SwiGLU path supports an always-active shared expert. The legacy API retains softmax with renormalization. Python `nn.MoELayer` has softmax top-k, two-linear ReLU experts, auxiliary load balancing and expert-parallel sharding, but no shared expert. Neither path loads MoE checkpoints or is integrated into C++ `GPT` training, cached decode, batched prefill, `BatchDecoder` or Vulkan. | Map Mixtral, Qwen2/3-MoE, DeepSeek-V2/V3/R1 and Llama 4 Scout/Maverick tensors in safetensors and GGUF; add shared-expert support to Python `nn.MoELayer` and integrate architecture-specific routing and experts with model training, cached decode, batched prefill, `BatchDecoder` and supported execution backends. |
| 2.6 | **Compressed and latent attention (DeepSeek MLA)** | `Config` and `GPT::Layer` represent ordinary MHA/GQA with full Q/K/V projections; cached decode and `BatchDecoder` store full per-layer K/V. There are no MLA rank fields, latent KV projections or decoupled RoPE-key path, and neither loader dispatches DeepSeek architectures. | Add MLA configuration, low-rank Q/KV projections and decoupled RoPE; load DeepSeek safetensors/GGUF and use the compressed cache in forward, cached decode, batched prefill and `BatchDecoder`. |
| 2.7 | **Hybrid linear/SSM and attention architectures** | The separate C++ Mamba-1 model has a safetensors loader; `ssm.h` also has tested Mamba-3 MIMO scan primitives. Python provides `SSMBlock`, `MambaBlock` and a generic periodic `hybrid_blocks()` builder. C++ `GPT` config, cache and `BatchDecoder` are transformer-only; no Mamba-2, Gated DeltaNet or checkpoint-driven hybrid schedule is mapped. | Implement Mamba-2 and Gated DeltaNet state/update paths, represent per-layer SSM/linear/full/sliding-attention and MoE schedules, and load Nemotron-H/3, Qwen3-Next/4 and Jamba checkpoints for prefill and cached/batched decode. |
| 2.8 | **Per-layer embeddings, native MTP and recursive depth** | No PLE tensors or layer injection exist. Python `MTPHeads`, `mtp_loss` and `mtp_draft_fn` are tested with Python speculative generation; C++ `GPT` speculative verification uses bigram or early-exit drafts, not checkpoint MTP heads. No shared-weight recursive layer or dynamic-depth loop is implemented. | Add PLE tables, injection and checkpoint loading (including Gemma 4/Qwen 4); load and train native MTP heads and connect them to C++ verification and `BatchDecoder`; implement shared-weight recurrence and dynamic test-time depth. |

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

| # | Item | Today | Next step |
|---|---|---|---|
| 4.1 | SEV-SNP / TDX enclaves, HSM, FIPS-140 certification | No certified implementation; validation requires confidential-computing hardware and an external auditor. | Implement and certify after the hardware and auditor are available. |
| 4.2 | Homomorphic / threshold cryptography, Intel QAT offload | Not implemented; these require additional cryptographic work and, for QAT, accelerator hardware. | Develop and validate against the required algorithms and hardware. |
| 4.3 | DirectML backend, AD/Kerberos, Windows containers | Not implemented; Windows SDKs and infrastructure are required. | Add and validate against the Windows SDKs and deployment environment. |
| 4.4 | `jax.jit(backend='vgre')` PJRT plugin | No PJRT plugin; JAX/TF use the StableHLO path. The plugin depends on upstream PJRT C API and MLIR libraries. | Implement the plugin when the required upstream interfaces and libraries are available. |
| 4.5 | TensorRT-LLM / vLLM compatibility layers | No compatibility layer; both target external runtimes. | Implement and validate adapters against those runtimes. |
| 4.6 | Live AWS/Azure/GCP deployment | The Terraform module is built; no live deployment is configured because cloud accounts are unavailable. | Deploy and validate when cloud accounts are available. |
| 4.7 | Intel oneAPI (SYCL) and ROCm library shims | HIP core runtime exists; oneAPI/SYCL and ROCm library shims are not implemented and require their SDKs. | Add and validate each shim against its SDK. |
| 4.8 | Physical GPU PMU counters (IPC, occupancy, DRAM traffic) | No physical-GPU PMU measurements; VGRE does not fabricate these counters. | Implement hardware counter collection and validate on a physical GPU. |

## 5. External content and infrastructure

| # | Item | Today | Next step |
|---|---|---|---|
| 5.1 | Frontier checkpoints (Llama-3 8B/70B/405B) | The same code path is verified on GPT-2 124M and SmolLM2-135M. | Licence-gated multi-GB checkpoint downloads. |
| 5.2 | Physical multi-node training/inference (70B tensor-parallel, 405B pipeline) | Transport, collectives and tensor/pipeline/expert parallelism are verified across real OS processes. | Networked machines for multi-node validation. |
