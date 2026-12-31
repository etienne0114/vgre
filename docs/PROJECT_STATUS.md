# VGRE Project Status

**Last updated:** 2026-12-31

This page is the single source of truth for what VGRE does today and how it is verified.
How it works is in [`ARCHITECTURE.md`](ARCHITECTURE.md); what is still open is in
[`missingFeatures.md`](missingFeatures.md); the history of changes is in
[`CHANGELOG.md`](CHANGELOG.md).

## Mission

Make advanced computing accessible on the computer people already own: run CUDA programs
and run or train language models on any CPU — Linux, macOS or Windows, x86-64 or Arm64 —
with no GPU, no CUDA SDK and no heavyweight toolchain, by building the engine's pieces from
scratch and keeping the shipped package small.

## Verification

| Lane | What runs | Latest result |
|---|---|---|
| Linux x86-64 (full, LLVM 18 + OpenMP) | full CTest suite, Python integration, pretrained GGUF smoke | ✅ |
| Linux x86-64 LLVM-free | full CTest suite without LLVM or OpenMP | ✅ |
| Linux x86-64 lean wheel profile | full CTest suite on `VGRE_MINIMAL`, link-set assertion | ✅ |
| Linux Arm64 lean wheel profile | same, on a native Arm64 runner | ✅ |
| macOS Arm64 (`macos-15`) | full CTest suite, Python, SSA native execution | ✅ |
| Windows x86-64 | full CTest suite, pretrained GGUF CLI smoke, Python | ✅ |

All six lanes passed in [CI run 47283229849](https://github.com/etienne0114/vgre/actions/runs/47283229849)
(commit `72abe2af`, 2026-12-04) with **no skipped tests on any lane** — the debugger, Hugging Face
tokenizer, Vulkan ABI and Vulkan GPU tests run everywhere (Vulkan on lavapipe, MoltenVK on the macOS
runner's GPU) — and test assertions active in every configuration.
Later commits are verified by their own CI runs (recurrent depth: run 47514428757; the GPU-tier widening of 2026-12-07/08 — 64-bit and 8/16-bit data, `__half`, mixed and packed structs, `printf`, every texture form, surfaces, automatic GPU selection: run 48022761078 at `17d8ff26`, all six lanes, VulkanBackend on lavapipe and on the macOS runner's Apple GPU; 64-bit integers emulated as 32-bit pairs on that Apple GPU, integer literal types, split 64-bit atomics: run 48113606321 at `c195bbc7`, all six lanes; every 64-bit atomic under spin locks, lane-divergent warp code on every tier: run 48260159074 at `7685b7f9`, all six lanes, VulkanBackend and VulkanBackendInt64Emulated on the Apple GPU).

Local verification of the 2026-12 changes on Linux x86-64 (Alder Lake):

| Build | Tests |
|---|---|
| LLVM-free Release (`build_portable`) | 471 / 471 passed (2026-12-31); 446 / 446 passed (2026-12-15, including `XlaFusionJit`, `XlaHloParamTakeover`, `XlaHloIntArith`, `XlaHloElementwiseFuzz`, `XlaHloReduce`, `XlaW8A8Gemm`, `SsaVector`, `CudaNativeAvx2`, `CudaNativeSse` and masked lane-varying loops; including `CudaNative`'s eight-lane AVX and four-lane SSE thread loops checked bit-for-bit against the scalar loop and the XLA fusion/exact-integer tests; earlier 436 / 436 on 2026-12-09, Vulkan tier on an Intel Iris Xe GPU; `VulkanBackend` also run on lavapipe — 64-bit atomics under spin locks, lane-divergent warp code predicated, `CudaWarpDivergent` on every CPU tier) |
| Lean wheel profile (`VGRE_MINIMAL`, `build_min`) | 470 / 470 passed (2026-12-31); 445 / 445 passed (2026-12-15; 439 / 439 on 2026-12-14; the SSA/NEON subset also cross-built for AArch64 and run under qemu; earlier 435 / 435 on 2026-12-09); `libvgre` links only libc, libm, libstdc++, libgcc, libkeyutils |
| Full build with LLVM 18 + OpenMP (`build`, Debug) | 490 / 490 passed (2026-12-31); 464 / 464 passed (2026-12-16; 463 / 463 on 2026-12-15; 458 / 458 on 2026-12-14; 455 / 455 earlier that day; 454 / 454 on 2026-12-09; earlier 450 / 450 on 2026-12-07, including the Vulkan MoE experts, float atomics, 64-bit integers, 8/16-bit and `__half` data, mixed-member structs, SIMD `gemm_q`, bf16 panel widening, `TokenStorage`, the CPU-tier struct-array and 64-bit fixes) |

The Vulkan MoE experts were checked on the Intel Iris Xe GPU and on lavapipe, and with no
device (refusal path); mutation checks (perturbed activation, dropped bf16 rounding, dropped
input gate, wrong ternary unpacking, dropped int8 scale, broken CPU fallback) each make
`XlaMoeVulkan` fail. `bench_quant_gemm --iters 10` reported bitwise equality with its scalar
reference and 1.07–1.62× speedups at 12 threads (32×2048×512), 1.28–1.80× single-threaded —
one Alder Lake host, not a cross-platform performance claim.
The current HLO fusion change passes its local interpreter checks, including exact fused vs
materialized comparisons for shared intermediates, broadcast bias epilogues, reshapes,
rectangular and shape-preserving transpose/broadcast maps, positive- and negative-stride
slices, reversed axes, runtime-start dynamic slices, edge and interior padding, interior-axis
concatenation, clamped explicit-vector Gather and paired operand/index batch maps, exact I32/I64
payload preservation through layout transforms and exact Gather, Scatter, DynamicSlice, and
DynamicUpdateSlice indices in fused/materialized/serialized paths, and a parallel 32,768-element
region. Nine related XLA and fusion-smoke CTests pass in the full Debug build;
the interpreter and benchmark smoke pass in the LLVM-free Release build. This worktree has not yet been
verified by cross-platform CI. `bench_hlo_fusion --iters 10` measured bitwise-equal outputs
and a 1.69× speedup at 1,048,576 elements on one local Alder Lake host run; this is not a
cross-platform performance result. Since 2026-12-15 regions are DAGs compiled into block
programs with affine index maps and in-place outputs (see the CHANGELOG for the four new
`bench_hlo_fusion` graphs, all bitwise equal to materialized execution). The aligned elementwise part of each
region now runs as native code on x86-64 and AArch64 (`src/xla/fusion_jit.cpp`, `XlaFusionJit`). Exp / tanh /
log / logistic / erf are VGRE's own vectorizable implementations (identical bits on every host).
Every elementwise group of a region is native, including subtrees under layout maps, and
regions that transpose their innermost dimension run in 2-D output tiles (2026-12-16). Regions also run as exact-math Vulkan kernels (`src/xla/fusion_gpu.cpp`, `XlaFusionGpu`: bitwise on Iris Xe and lavapipe but for NaN payloads), placed per region and size on the tier measured faster.
The latest LLVM-free Release build passed all 48 XLA CTests. The full 437-test local Release
suite also passed after rerunning the tests whose first attempts were blocked by sandbox socket,
service-startup, or external-cache permissions; the PyTorch extension cache was redirected to
`/tmp`. This is local Linux verification; Windows/macOS CI has not verified the current worktree.

XLA BF16 GEMM now dispatches complete untransposed AMX tile row slices to the runtime AMX
kernel when the host reports OS-enabled AMX. The aligned row-slice test and existing BF16
matrix tests pass locally through the portable path; this Alder Lake host lacks AMX, so the
AMX instruction path still needs validation on capable hardware.

Test binaries are now always compiled with assertions enabled, including in Release
configurations (previously 72 test files had their checks compiled out under `-DNDEBUG`).
Enabling them exposed real defects that are now fixed — see [`CHANGELOG.md`](CHANGELOG.md)
(2026-12): device `printf`, `extern "C"` blocks, `long long`/`<stdint.h>` types, pointer
atomics, scalar/dynamic shared memory on the compiled tier, sub-word memory access, and the
IPC shared-state key.

## Platform and CPU support

| | Linux x86-64 | Linux Arm64 | macOS Arm64 | macOS x86-64 | Windows x86-64 |
|---|---|---|---|---|---|
| Builds and passes CI | ✅ | ✅ (lean lane) | ✅ | native-code suites run under Rosetta 2 on the macOS lane | ✅ |
| PyPI wheel | ✅ manylinux_2_35 | ✅ (next release) | ✅ universal2 | ✅ universal2 | ✅ |
| Native kernel code | x86-64 JIT + SSA | SSA (AArch64) | SSA (AArch64) | x86-64 JIT + SSA | x86-64 JIT (Win64 ABI) + SSA |
| GEMM micro-kernel | AVX2/AVX-512, AMX/VNNI paths | NEON | NEON | AVX2/AVX-512 | AVX2/AVX-512 |

Kernels run on every host; "native kernel code" is where they compile to machine code
rather than the portable compiled-closure tier. With `VGRE_EXEC_BACKEND=vulkan`, kernels in
the GPU subset also run on any Vulkan 1.1 device (verified on an Intel Iris Xe GPU and on
Mesa's lavapipe; CI runs it on lavapipe on Linux), with no Vulkan SDK at build time. Integrated
GPUs use the host's allocations in place; on discrete GPUs `cudaMalloc` memory stays resident
in device memory between launches, under CUDA's memcpy rule (2026-12-16); since 2026-12-22
every library execution call syncs only the allocations it touches.

## Capabilities

### CUDA emulation
- **Runtime API** (~101 of the ~110 commonly used functions) and **Driver API** (~56 of ~60):
  memory (including managed, pitched, arrays, async pools), streams, events, graphs (all node
  types, capture, update), cooperative and dynamic-parallelism launches, texture/surface
  objects, IPC, external memory/semaphores, peer access, occupancy, device attributes.
- **Libraries:** cuBLAS (all 539 functions of NVIDIA's `cublas_api.h` and the 157 of the legacy `cublas.h` on their signatures, column-major as cuBLAS defines them), cuBLASLt (all 50 functions of `cublasLt.h` on their signatures and enum values: the matmul over every element and compute type, the COL / ROW / COL32 / COL32_2R_4R4 orders, strided and pointer-array batches, FP8 / FP4 tensorwide and block scales with D's output scales, every epilogue and gradient, the SYRK fill modes, the matrix transform, algorithm / heuristic / preference / logger calls), cuDNN
  (all 220 functions of cuDNN 9.19 on their signatures and enum values, and the RNN calls of cuDNN 8: convolution, pooling, activations with exact GELU, normalization, softmax, dropout, RNN,
  multi-head attention, CTC, fused ops, tensor transforms; the backend graph API with plan serialization, ragged tensors and CUDA graph capture, on which NVIDIA's `cudnn_frontend` runs unchanged), cuFFT (all 56 functions of NVIDIA's `cufft.h` / `cufftXt.h` on their
  signatures; multi-GPU plans over virtual devices), cuRAND, cuSOLVER (all 377 functions of NVIDIA's `cusolverDn.h` on their signatures, on an in-tree solver with no LAPACK dependency: factorizations, eigensolvers, SVDs, `Xgeev`, mixed-precision iterative refinement, the 64-bit X API; all 62 functions of `cusolverSp.h`: sparse LU, Cholesky, QR, least squares, eigenvalues, orderings, batched QR; all 26 functions of `cusolverRf.h`: refactorization on a fixed pattern, single and batched; all 19 functions of `cusolverMg.h` on the documented block-cyclic layout; all 110 of the low-level preview `cusolverSp_LOWLEVEL_PREVIEW.h`: staged LU, Cholesky and QR with their factors kept between calls), cuSPARSE (all 460 functions of NVIDIA's `cusparse.h` on their signatures: the generic API over COO / CSR / CSC / BSR / Blocked-ELL / Sliced-ELL, SpMV / SpMM / SpSV / SpSM / SDDMM / SpGEMM, and the legacy BSR, triangular, incomplete-factorization, tridiagonal, conversion and pruning calls; `SpMMOp` is not supported),
  NCCL (the 2.28 interface: collectives, point-to-point, groups, split / shrink / abort, non-blocking communicators, between the threads of a process and between processes over the TCP cluster).
- **PTX:** raw PTX modules (nvcc output, fat binaries) execute on the in-house PTX
  interpreter in every build: calls, recursion, indirect calls, module variables, video
  instructions, nvcc's `printf`; NVIDIA's Thrust and CUB, compiled by clang, run on it; fat
  binaries are read in NVIDIA's layout, compressed or not; `cuLink*` links modules; inline-asm
  PTX translation of the mapped instruction set (including `mma.sync`, WGMMA, `tcgen05`,
  TMA, FP8/BF16/TF32 conversions with explicit rounding); a GDB stub for the interpreter.
- **Profiling:** VGRE-specific CUPTI-shaped counters (launch count, duration, threads), Chrome
  trace and Nsight `.nsys-rep` export (SQLite resolved at run time from the OS).

### From-scratch kernel compiler
Own CUDA-C front-end and four bit-exact execution tiers (native x86-64 JIT for System V and
Win64, SSA backend with x86-64 and AArch64 code generation, compiled closures with fibers, PTX
interpreter), held together by differential fuzzing. Device `printf` is supported on the
compiled and interpreter tiers. An opt-in **Vulkan GPU tier** emits SPIR-V in-tree and runs
kernels on real GPUs (any vendor, Apple through MoltenVK) or lavapipe, falling back to the
CPU tiers for anything outside its subset; an opt-in **Metal GPU tier**
(`VGRE_EXEC_BACKEND=metal`) emits Metal Shading Language in-tree and runs kernels on Apple GPUs
without MoltenVK, using `cudaMalloc` memory in place (zero copy) or resident in Metal buffers between launches. The accepted language is in
[`supportedCudaSubset.md`](supportedCudaSubset.md).

### Machine learning on CPU
In-tree GEMM (fp32/bf16/ternary/MXFP4), autograd, AdamW/SGD, Llama-style transformers (Llama,
Mistral, Qwen2, Qwen3 with per-head QK-norm, Phi-3/4, Gemma 1/2/3, Gemma 4 (per-kind
head sizes, K = V, cross-layer KV sharing, per-layer embeddings, the 26B-A4B MoE block), the Mixtral,
Qwen2-MoE and Qwen3-MoE mixtures of experts, DeepSeek-V2/V3 with multi-head latent
attention and grouped sigmoid/softmax routing, and Llama 4 with interleaved input-gated
experts, NoPE layers and chunked attention, the hybrid Mamba-2 / attention / MoE schedules
of Mamba-2 and Nemotron-H (including the Nemotron 3 latent MoE), the Gated DeltaNet / gated-attention hybrids Qwen3-Next,
Qwen3.5 and Qwen3.5-MoE, the Mamba-1 models Jamba (with attention and MoE layers), Mamba
and FalconMamba, and IBM Granite 3.x dense/MoE, Granite-4 hybrids and Bamba (with the µP
embedding/residual/attention/logit scalars), and Falcon-H1 (attention and Mamba-2 in parallel in
every layer, µP multipliers folded on load), and Kimi Linear (Kimi Delta Attention with
per-channel decay between NoPE latent-attention layers, DeepSeek-style MoE) — checked logit-for-logit against transformers on
tiny fixtures), BitNet b1.58, Mamba-1/3, CPU MoE grouped SwiGLU experts with softmax/sigmoid
routing, selection bias and an optional (gated) shared expert, trainable and served by every
decode path (routed experts optionally on the Vulkan GPU tier in every weight format),
speculative decoding, native MTP auxiliary training loss and greedy verified drafting, a shared-weight recurrent block with per-token test-time depth and early exit
(DeepSeek-V2/V3 and Qwen3-Next checkpoint loaders), int8/int4 KV cache, continuous-batching scheduler,
single-file and indexed-shard safetensors, GGUF and GPTQ loaders and a Hugging Face–compatible
BPE tokenizer. Verified end to end
against real checkpoints: GPT-2 124M (matches Hugging Face), SmolLM2-135M (GGUF Q8_0/Q4_K),
Mamba-130M (cosine similarity 1.0 vs a NumPy reference), BitNet b1.58 2B (I2_S).

### Serving and identity
`vgre serve` exposes a model through an OpenAI-compatible HTTP API with token streaming
(concurrent requests are decoded together by continuous batching — one forward per step for
every active request, each request's tokens identical to running it alone). OIDC/JWT verification (RS256/384/512, ES256/384) uses an in-tree
RSA/ECDSA implementation, so it works in every build without OpenSSL.

### Distribution
`pip install vgre` (0.1.4 on PyPI) with a `vgre` CLI (`chat`, `serve`, `pull`, `generate`,
`train`, `tokenize`, `info`); Docker images for amd64/arm64; Helm, Terraform, Kubernetes device plugin
and SLURM GRES plugin; a public demo at https://vgrengine.streamlit.app; documentation at
https://vgre.vercel.app.

## Known limitations

- CPUs are slower than GPUs for compute-bound kernels. The remaining performance work
  (executing warps as SIMD vectors, AMX/VNNI as the default reduced-precision matmul) is in
  [`missingFeatures.md`](missingFeatures.md) §1.
- Physical GPU counters (IPC, occupancy, DRAM traffic) are not reported; VGRE never fabricates
  them.
- Kernels that need nested class templates (CUB, Thrust, Cooperative Groups internals) use
  VGRE's fallback headers or the optional LLVM path.
- Hardware- or account-gated items (DirectML backend, confidential computing, live
  cloud deployment, physical multi-node runs) are listed in
  [`missingFeatures.md`](missingFeatures.md) §4–§5.

## Building and testing

```bash
# Lean, dependency-free build (what the wheels ship)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DVGRE_MINIMAL=ON -DVGRE_ENABLE_JIT=OFF -DVGRE_ENABLE_OPENMP=OFF
cmake --build build
ctest --test-dir build --output-on-failure -j4

# Full build (LLVM 18 + OpenMP + auto-detected optional libraries)
cmake -S . -B build-full -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-full
```
