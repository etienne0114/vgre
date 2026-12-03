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
| 1.1 | **Warp-as-SIMD execution** — run 8/16 CUDA threads per AVX2/AVX-512/NEON instruction | every tier runs threads one at a time (the native tiers emit scalar code per thread) | vectorize the native x86-64 JIT's elementwise subset across lanes with per-lane masks; then the SSA backend |
| 1.2 | **Native SSA code on Windows and Intel macOS** | the elementwise native JIT covers these hosts; SSA kernels with loops/shared memory/barriers run on the compiled tier there | Win64 calling convention + Win32 fibers for the SSA x86-64 emitter; enable it on macOS x86-64 |
| 1.3 | **Reduced-precision matmul by default** — AMX-BF16 and AVX-VNNI/NEON-dot int8 micro-kernels inside the in-tree GEMM | AMX/VNNI exist in `vector_engine_amx` and the C API; the in-tree GEMM packs to f32 | add bf16/int8 micro-kernels to `intree_gemm_f32.cpp` behind the same runtime dispatch |
| 1.4 | **SIMD unpack kernels for ternary / MXFP4 / int4** | ternary has AVX2 + scalar; MXFP4 is scalar; Arm64 uses scalar (the fp32 GEMM has a NEON micro-kernel) | AVX2 MXFP4 unpack; NEON versions of `ternary_gemm.cpp` and `mxfp4.cpp` |
| 1.5 | **Fusion by default** for elementwise → GEMM → activation → norm chains | pattern-based fusion (flash attention, LayerNorm, GEMM+GELU, transformer block) on the LLVM path | graph-level fusion in the from-scratch tiers |
| 1.6 | **Roofline benchmark** reporting achieved vs peak FLOP/s and GB/s per kernel | ad-hoc benches (`NativePerf`, `BenchTernaryGemm`, generation bench) | a `bench_roofline` tool run in the nightly workflow |

## 2. Breadth — in-tree, buildable now

| # | Item | Today | Next step |
|---|---|---|---|
| 2.1 | **Serving endpoint** — bind the continuous-batching scheduler to a loaded model, sampler and an OpenAI-compatible streaming HTTP API | scheduler, paged int8/int4 KV cache, cancellation and the model are each done and tested; `vgre chat` serves one session | a serving adapter + HTTP server in the package |
| 2.2 | **More GGUF architectures** (Phi-3, Gemma, Mistral sliding window) | Llama, Qwen2, BitNet b1.58, Mamba | per-architecture tensor maps and attention variants |
| 2.3 | **Device printf in nvcc-built binaries** (PTX `vprintf`) | from-scratch kernels print on the compiled and interpreter tiers; the machine-code tiers decline printf kernels so the ladder falls through | implement the `vprintf` call ABI (format in `.global` data, packed argument buffer) in the PTX interpreter and translator |
| 2.4 | **`__half` element memory on the compiled tier**, and dynamic `extern __shared__` arrays that alias different element types | the compiled tier declines these kernels and the interpreter runs them (correct, slower) | f16↔f32 load/store closures; byte-addressed dynamic shared memory |
| 2.5 | **JWT signature verification without OpenSSL** | RS256/ES256 verification requires an OpenSSL build; lean builds return `ERR_NOT_SUPPORTED` | in-tree RSA (PKCS#1 v1.5) and ECDSA P-256 verification on the existing SHA-256 |
| 2.6 | **Sparse direct factorization with fill-in** (cuSOLVER sparse LU/Cholesky) | sparse systems are solved through a dense factorization | an in-tree supernodal or left-looking sparse LU |

## 3. Real GPU execution (new track)

VGRE is a CPU runtime today. To also use GPUs people already own without vendor SDKs:

| # | Item | Today | Next step |
|---|---|---|---|
| 3.1 | **Vulkan compute backend** with an in-tree SPIR-V emitter from the SSA IR (NVIDIA, AMD, Intel, Arm Mali/Adreno; Apple through MoltenVK) | an optional OpenCL path for integrated GPUs (`VGRE_USE_OPENCL_BACKEND`) | SPIR-V code generation for the elementwise subset, loader resolved at run time like SQLite |
| 3.2 | **Metal backend** for Apple Silicon GPUs | none | MSL or AIR emission from the SSA IR |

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
