# VGRE — Open Work

**Last updated:** 2026-12-07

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
| 1.3 | **Reduced-precision matmul by default** — AMX-BF16 and AVX-VNNI/NEON-dot int8 micro-kernels inside the in-tree GEMM | XLA `gemm_bf16_rows` keeps operands bf16 and widens packed panels to f32 (contiguous panels use AVX2 widening where available); the shared dot-product core accumulates f32. Model int8 inference widens int8 weights to f32 with AVX2/NEON, not integer dot instructions. Separate AMX/VNNI APIs exist in `vector_engine_amx`, but XLA GEMM does not dispatch them; `gemm_q` has SIMD decoders for all six supported GGUF block formats | connect runtime- and OS-gated AMX-BF16, AVX-VNNI and ARM dot-product kernels to the XLA GEMM path; retain the current portable fallback and validate each ISA on hardware that supports it |
| 1.4 | **Quantized-weight decode at the memory roofline** | ternary and MXFP4 decode run register-resident column strips (AVX2 and NEON) with table decoding — 34 and 24 GFLOP/s, ~23% and ~30% of their bounds on the 12-thread laptop (`bench_roofline`); int8 GEMVs are vectorized (AVX2/NEON); `gemm_q` decodes all six supported GGUF block formats and updates 8 output columns per AVX2 operation or 4 per NEON operation, with explicit fp32 multiply/add in the original k order and scalar fallback. `bench_quant_gemm` reports bitwise-equal results and 1.07–1.62× vs scalar at 12 threads, 1.28–1.80× at one thread for 32×2048×512 on this Alder Lake host | measure across CPU families and working sets; measure AVX-512 and add VNNI/NEON-dot paths where an int8-activation contract is acceptable |
| 1.5 | **Fusion by default** for elementwise → GEMM → activation → norm chains | pattern-based fusion (flash attention, LayerNorm, GEMM+GELU, transformer block) on the LLVM path | graph-level fusion in the from-scratch tiers |

## 2. Breadth — in-tree, buildable now

No breadth items are currently open. Delivered model architectures and execution paths are
listed in [`PROJECT_STATUS.md`](PROJECT_STATUS.md) and [`CHANGELOG.md`](CHANGELOG.md).

## 3. Real GPU execution

The Vulkan compute tier (`VGRE_EXEC_BACKEND=vulkan`, in-tree SPIR-V, loader opened at run
time) runs the scalar/pointer/shared-memory subset of CUDA-C on any Vulkan GPU — see
[`supportedCudaSubset.md`](supportedCudaSubset.md#gpu-execution-vulkan). Open work:

| # | Item | Today | Next step |
|---|---|---|---|
| 3.1 | **Wider GPU subset** | 32-bit scalar integer operations and float/integer bit reinterpretation (`__float_as_int/uint`, `__int/uint_as_float`, `__double_as_longlong`, `__longlong_as_double`) run on Vulkan; `long long` / `unsigned long long` run on every device — natively with `shaderInt64`, otherwise (and on Apple GPUs, whose Metal compiler fails 64-bit integer loops) as pairs of 32-bit words with all arithmetic, shifts, comparisons, division and conversions lowered to 32-bit operations — with every 64-bit atomic on every device — native where the device has `shaderBufferInt64Atomics` / `shaderSharedInt64Atomics`, otherwise (and wherever 64-bit integers are emulated) `atomicAdd`/`Sub`/`And`/`Or`/`Xor` statements as two 32-bit atomics with the carry or borrow passed to the high word and every other 64-bit atomic (min, max, exchange, compare-and-swap, used old values, `double` add/exchange) under a spin lock taken and released in one loop iteration; pointers represented as a buffer plus offset work while they stay in one allocation. Structs and CUDA vector types (`float4`, `int2`, `uchar4`, user structs) run as runs of 32-bit words with any mix of 32-bit, 64-bit (`long long`, `double`: two words) and 8/16-bit or `__half` members (packed fields of their word) and padding, including by-value parameters, `__shared__` and per-thread structs and arrays of them, whole-struct copies, `float*`↔`float4*` views, and 64-bit atomics on a struct member in global memory (through the buffer's 64-bit view). `atomicAdd`/`atomicExch` on floats in global and `__shared__` memory run as compare-and-swap on the bits. Warp intrinsics (shuffles, votes, ballots, reductions, matches, `__activemask`, `__syncwarp`) run as subgroup operations on devices with 32-wide subgroups (lane layout probed per block shape). `char`/`short` (signed and unsigned) and `__half` run on every device without the `Int8`/`Int16`/`Float16` capabilities: buffers of them are packed 4 or 2 to a 32-bit word, a store sets its byte(s) with an atomic and/or pair so neighbouring threads never lose each other's writes, values wrap (or round to half, round-to-nearest-even with subnormals, bit-exact with the CPU tiers' codec) on every store, cast, parameter and return; the `__half` intrinsics (`__hadd`…`__hfma`, comparisons, `hsqrt`/`hexp`/`hlog`/`hsin`/… families) compute in float and round to half like the CPU tiers. Structs whose size is not a multiple of 4 bytes (`char2`, `uchar3`, `short3`, user structs of 8/16-bit members) are byte-addressed in buffers and word-padded elsewhere. Kernels with pointers re-pointed between buffers, pointers to an 8/16/64-bit struct member, atomics on 8/16-bit or `__half` data (which the CPU tiers do not offer either), `double` textures on a device without `shaderFloat64`, and 1D/3D/layered surfaces (which the CPU tiers lack too) stay on the CPU tiers; device `printf` runs on the GPU through a record buffer formatted on the host, and `tex1Dfetch`/`tex1D`/`tex2D`/`tex3D` on a texture-object parameter run with every element type (`double` where the device has it, sRGB decoding), address mode, point / linear / cubic / anisotropic filtering, as do vector fetches (`float4 v = tex2D<float4>(…)`, 1D/2D/3D) `tex1DLayered` / `tex2DLayered` / `texCubemap` / `texCubemapLayered`, `tex2DLod` / `tex2DLayeredLod` (also on mipmapped textures), and `surf2Dread` / `surf2Dwrite`. On devices whose subgroups are not 32 wide, warp intrinsics are emulated through shared memory — directly when every call is in block-uniform control flow, otherwise with the kernel emitted predicated (each thread carries active / alive / per-loop break and continue flags, warp calls are reached by the whole block and inactive lanes take no part, loops run while any thread of the block still iterates), so lane-divergent warp code — calls after a per-thread `return`, in per-lane branches, in loops with per-lane trip counts, `break`/`continue` and do-while — runs there too | in divergent code on such devices: a warp call on the right of `&&`/`||` or in a branch of `?:`, a `switch` containing one, and a `__device__` helper that calls one stay on the CPU tiers |
| 3.2 | **GPU-resident memory** | zero copy where the device imports host memory (`VK_EXT_external_memory_host` — integrated GPUs such as Intel and Apple share the host's memory, and lavapipe): argument allocations, surfaces and the `printf` records are used in place at any host address, so a chain of kernels never copies; other devices copy the argument allocations to host-visible GPU memory and back at each launch | on discrete GPUs, keep allocations resident in device-local VRAM between launches and copy only on host access (needs host-access tracking of VGRE allocations) |
| 3.3 | **Default-on GPU selection** | on by default on a hardware GPU (`VGRE_EXEC_BACKEND=auto` on any Vulkan device, any explicit tier opts out): kernels the GPU can run bit-identically to the CPU tiers (exact-math mode: IEEE +, −, × never contracted, exact conversions, integer, warp and shared-memory code) get a GPU tier, and each launch size runs on the tier measured faster (first launch on the CPU, second on the GPU), by a moving average of its times — so a tier that slows down is left as soon as its average passes the other's — while the other tier is re-measured at intervals doubling from 16 to 1024 launches (restarting at 16 when the choice flips). Float division and `sqrtf` (correctly rounded in 32-bit integer arithmetic, on every device) qualify; transcendental and fused functions, float atomics, atomics whose returned value is used, `printf` and filtered textures keep a kernel on the CPU tiers | — |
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
