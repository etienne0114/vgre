# VGRE Architecture

**Last updated:** 2026-12-03

VGRE (Virtual GPU Runtime Engine) runs CUDA programs and machine-learning workloads on
ordinary CPUs, with no GPU, no CUDA SDK and, in its default build, no compiler toolchain
beyond the one that built it. This document describes how the pieces fit together. What is
verified today is in [`PROJECT_STATUS.md`](PROJECT_STATUS.md); open work is in
[`missingFeatures.md`](missingFeatures.md).

## Design rules

1. **From scratch, in-tree.** Compilers, code generators, GEMM, autograd, tokenizers, model
   loaders, crypto and transports are implemented in this repository. Third-party libraries
   (LLVM, OpenMP, BLAS, FFTW, OpenSSL, gRPC, …) are optional accelerators, never requirements.
2. **Lightweight by default.** The `VGRE_MINIMAL` profile (what the PyPI wheels ship) links
   only the C/C++ runtime (plus `libkeyutils` on Linux).
3. **Every platform, every CPU.** Linux, macOS and Windows; x86-64 and Arm64. Native code
   paths exist per ISA/ABI; portable paths exist everywhere.
4. **Correct before fast.** Each execution tier is differentially tested bit-exact against the
   others; anything a fast tier cannot handle falls to a slower tier that can — never to a
   silent approximation.

## System overview

```
 Application: CUDA C/C++ (runtime/driver API), PTX, PyTorch/JAX/TF, Python `vgre`, `vgre` CLI
        │
        ▼
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │ API layer (src/api)                                                          │
 │  CUDA Runtime + Driver API · cuBLAS/cuBLASLt · cuDNN · cuFFT · cuRAND ·       │
 │  cuSOLVER · cuSPARSE · NCCL · CUPTI (virtual) · NVTX · OpenCL · HIP · C ABI  │
 └───────────────┬───────────────────────────────┬──────────────────────────────┘
                 │ kernels                        │ memory / streams / graphs
                 ▼                                ▼
 ┌───────────────────────────────┐  ┌───────────────────────────────────────────┐
 │ Kernel compiler (src/compiler)│  │ Runtime engine (src/core, src/runtime)    │
 │  own CUDA-C front-end         │  │  memory manager + UVM · streams · events  │
 │  PTX translator / interpreter │  │  CUDA graphs · scheduler · thread pool    │
 │  execution-tier ladder        │  │  texture/surface manager · KV cache       │
 │  optional LLVM ORC JIT        │  └───────────────────────────────────────────┘
 └───────────────────────────────┘
                 │
                 ▼
 Host CPU: x86-64 (SSE…AVX-512, AMX, VNNI) or Arm64 (NEON), one or many machines
 Optional: any Vulkan 1.1 GPU through the SPIR-V tier (loader opened at run time)
           Apple GPUs through the Metal tier (MSL generated in-tree, Metal opened at run time)
```

The library shims export NVIDIA's symbols on NVIDIA's signatures, checked against the real
headers by `tools/check_library_abi.py <library>`. cuBLAS is generated:
`tools/gen_cublas_api.py` writes `src/api/cublas/cublas_api.cpp` (every `cublas_api.h` and legacy
`cublas.h` function: argument checks, residency hook, logging, then a call into the
column-major engine `src/api/cublas/blas_engine.h`) and `include/vgre/api/cublas_shim.h` from the
signatures in `tools/cublas_api_signatures.json` / `cublas_legacy_signatures.json`; float and
double GEMM go to the blocked kernels of `cublas_level3.cpp`.

Alongside the CUDA path sit the **in-tree ML stack** (`src/xla`, `include/vgre/core`) and the
**cluster layer** (`src/advanced`), described below.

## Kernel compilation and execution

### Front-end (`src/compiler/frontend`)

A hand-written lexer (`lexer.cpp`) and recursive-descent parser (`parser.cpp`) turn CUDA-C into
an AST (`include/vgre/compiler/frontend/ast.h`). The accepted language is documented feature by
feature in [`supportedCudaSubset.md`](supportedCudaSubset.md): scalar/pointer/struct/vector
types (including multi-word C specifiers and `<stdint.h>` typedefs), full control flow,
`__device__` helpers (inlined; recursion on the compiled tier), function templates
(monomorphized), `__shared__` (static and dynamic), atomics, warp intrinsics, textures and
surfaces, `extern "C" { … }` blocks, and device `printf`.

### Execution-tier ladder

`RuntimeEngine::makeBackendKernel` (`src/core/runtime_engine_backend.cpp`) compiles each kernel
with the fastest tier that accepts it, falling through on rejection:

| Order | Tier | Where it emits native code | Accepts |
|---|---|---|---|
| 1 | **Native x86-64 JIT** (`native_kernel_x64.cpp`) | every x86-64 host: System V (Linux, macOS) and Win64 (Windows) | elementwise / gather / scatter / bounded-loop / 2-D GEMM kernels |
| 2 | **SSA optimizing backend** (`ssa_ir.cpp`) — taken when it produced machine code | x86-64 (Linux, macOS, Windows) and AArch64 (macOS, Linux) | the scalar subset plus loops, `__shared__`, barriers, warp intrinsics |
| 3 | **Compiled-closure tier** (`compiled_kernel.cpp`) | portable C++ closures; cooperative kernels on fibers (ucontext / Win32 Fibers) | everything the front-end accepts except dynamic `extern __shared__` arrays of structs, `__half` or mixed element types |
| 4 | **PTX interpreter** (`src/debug/ptx_interpreter.cpp`, via `codegen.cpp`) | portable | everything the front-end accepts |

`VGRE_EXEC_BACKEND=ssa` puts the SSA backend first (including its portable evaluator);
`VGRE_DISABLE_NATIVE=1` skips both native tiers.

**Vulkan GPU tier (automatic on a hardware GPU, forced with `VGRE_EXEC_BACKEND=vulkan`).** `spirv_codegen.cpp` lowers the AST to
a SPIR-V 1.3 compute shader (structured control flow, storage buffers per pointer argument,
push constants for scalars and the launch geometry, Workgroup memory and barriers, 64-bit
integers (native with `shaderInt64`; elsewhere, and on Apple GPUs whose Metal compiler fails 64-bit
loops, as pairs of 32-bit words with every operation lowered to 32-bit arithmetic), 8/16-bit integers and `__half` packed in 32-bit
words (stores as atomic and/or pairs; values wrapped or rounded to half in 32-bit registers, so no
`Int8`/`Int16`/`Float16` capability is needed), structs as runs of 32-bit words with 64-bit
members split over two words and narrow members as packed fields, integer atomics (64-bit with
`VK_KHR_shader_atomic_int64`, otherwise under spin locks in a launch-supplied lock buffer, tried by one elected lane per subgroup, taken
and released in one loop iteration) and float/double atomics as compare-and-swap on the bits,
warp intrinsics as 32-wide subgroup operations — or, without them, through shared memory between
workgroup barriers, with the kernel emitted predicated (per-thread active/alive and per-loop
break/continue flags, warp calls reached by the whole block) where lanes diverge — GLSL.std.450 math), and `vulkan_kernel.cpp` runs it through the Vulkan loader opened
at run time against an in-tree declaration of the Vulkan ABI (`vulkan_abi.h`, checked against
the Khronos headers by `VulkanAbiLayout`). A kernel keeps its CPU tier as well: launches the
GPU cannot run faithfully (no device, unknown pointers, over-limit shapes, warp kernels where a
probe finds the device's subgroups are not CUDA warps for that block shape) run there without
any memory having been touched. Where the device imports host memory
(`VK_EXT_external_memory_host`) the argument allocations and surfaces are used in place: their
pages (merged where they overlap) are imported as device memory and each buffer bound at the
alignment boundary at or below its allocation, the pointers' push-constant element offsets (a
surface's first-byte word) skipping the slack, so nothing is copied; buffers whose slack is
not whole elements, texture snapshots, and every buffer on devices without the extension (or
with `VGRE_VULKAN_HOST_IMPORT=0`) are copied to host-visible GPU memory and back. A GPU error
after the dispatch was submitted with an imported allocation it writes leaves that memory
possibly changed, so the launch fails (`ERR_LAUNCH_FAILURE`,
`VulkanKernel::lastFailureWroteInPlace`) instead of running again on a CPU tier. On such
devices (discrete GPUs) the runtime's launches keep `cudaMalloc` allocations resident in
device-local memory between launches instead, under CUDA's rule that the host reaches device
memory only through the API: an allocation is uploaded (through a staging buffer, by transfer
commands) when first used or after the host changed it, and what a kernel writes stays on the
GPU until something on the host needs it. The hooks of `vgre/core/device_residency.h` carry
that: `MemoryManager`'s copies and the memsets sync or invalidate just their range,
allocation and free drop the GPU copy, graph launches sync per node when each runs on the
stream (memcpy nodes through those copies, memset and fused copy nodes their range, GPU kernel
nodes through the engine, JIT CPU kernel nodes everything), and CPU-tier launches and every other
API entry point (`VGRE_HOST_ACCESS()`, checked over the sources by `ApiHostAccessHooks`)
bring GPU-written data back and mark the rest for re-upload. Library calls whose operands are
all pointer arguments (cuBLAS, cuDNN, cuSOLVER, cuFFT, cuRAND and legacy cuSPARSE) start with
`VGRE_HOST_ARGS(...)` instead, naming each named pointer parameter (a parameter without a name
cannot be used): only the allocations they point into are synced, a pointer to const only read.
cuSPARSE's generic API starts with `VGRE_SPARSE_OPERANDS(...)`, which also names each sparse /
dense matrix and vector descriptor as `vgre_sp::in(d)` or `vgre_sp::out(d)` and syncs the device
arrays it refers to; `cublasLtMatmul` starts with `VGRE_LT_OPERANDS(...)`, naming its matmul
descriptor as `vgre_lt::desc(d)` so the bias, scale, amax and epilogue-aux pointers it holds are
synced; NCCL's calls start with `VGRE_NCCL_OPERANDS(...)`, naming their buffers and the
communicator as `vgre_nccl::comm(c)`, which syncs nothing (the other ranks' buffers it reaches
were synced by their own calls before being published to it); cuDNN's dropout, RNN and multi-head attention calls start with
`VGRE_DNN_OPERANDS(...)`, naming the dropout / RNN descriptor as `vgre_dnn::dropout(d)` /
`vgre_dnn::rnn(d)`, which sync nothing, and the attention descriptor as `vgre_dnn::attn(d)`,
which syncs the weights it keeps from the forward call for backward-weights; cufftXt calls
start with `VGRE_XT_OPERANDS(...)`, naming each `cudaLibXtDesc*` as `vgre_xt::desc(d)`, which
syncs the allocations its `cudaXtDesc` holds (one per GPU of a multi-GPU plan) (`cufftXtMemcpy` names its pointers as `vgre_xt::copyDst(type, p)` /
`copySrc(type, p)`: a descriptor or plain memory, by the copy kind); cuDNN's backend API and graph calls start with
`VGRE_DNN_BACKEND_OPERANDS(...)`, naming a backend descriptor or graph as `vgre_dnn::backend(d)`
and an attribute array or a create call's out-parameter as `vgre_dnn::hostData(p)` (both host
data, nothing synced), and a variant pack as `vgre_dnn::pack(vp)`, which syncs every data
pointer, intermediate and workspace it holds, as written (forward and backward never read a dropout descriptor's
`states`; set and restore take `states` as an argument; an RNN descriptor holds no device
memory); their tensor, filter and RNN-data descriptors hold only shapes and are not named. Batched calls list each pointer array as `VGRE_PTR_ARRAY(array, count)`: the array, then
the allocation each entry points into. 526 entry points sync this way. `ApiHostAccessHooks` enforces where that is
allowed: every named pointer parameter listed and pointing to plain values (numbers, complex,
half; `void` for data), every named cuSPARSE data descriptor, cublasLt matmul descriptor, NCCL communicator, cuDNN dropout / RNN / attention descriptor, cufftXt descriptor and cuDNN backend descriptor / variant pack listed, no other handle that holds
device pointers (cuDNN fused-op descriptors, other cublasLt
handles), and in the files whose calls reach memory through handles only `VGRE_DNN_BACKEND_OPERANDS` (cuDNN's backend API and graph); a pointer to a
pointer outside `VGRE_PTR_ARRAY`, or a bare descriptor in an operand macro, does not compile. Managed memory never stays
resident; `VGRE_VULKAN_RESIDENT=0` turns residency off. The model's routed MoE experts can run on this tier too
(`GPT::set_expert_backend`, `src/xla/model/moe_vulkan.cpp`): all routed rows of a layer go
through two in-tree expert kernels in the active weight format, with routing and the gated
sum kept on the CPU. Automatic selection compiles kernels in *exact-math mode*, which accepts
only code whose GPU results are the CPU tiers' bit for bit: float +, −, × and comparisons marked
`NoContraction`, subnormals kept (`DenormPreserve`, or a probe kernel shows the device keeps
them), float division and `sqrtf` lowered to 32-bit integer long division / digit-by-digit
square root with round-to-nearest-even and gradual underflow; transcendental functions, float
atomics and filtered textures are declined. All tiers are held bit-exact against each
other by differential fuzzers (`tests/compiler/test_cuda_fuzz*.cpp`, `test_cuda_native.cpp`,
`test_ssa_*.cpp`).

**Metal GPU tier (`VGRE_EXEC_BACKEND=metal`).** Apple GPUs also run kernels through Metal
directly, without MoltenVK. `msl_codegen.cpp` writes the AST out as Metal Shading Language
source: both are C++ dialects, so statements and expressions carry over one for one, and the
generator makes the differences explicit — every pointer gets its address space (`device`,
`threadgroup`, `thread`) from what it points into, `__device__` helpers are instantiated once
per combination of pointer-argument spaces and read the built-in indices from a context
argument, `__shared__` variables become kernel-scope `threadgroup` variables (`extern
__shared__` views the launch's threadgroup memory), structs keep the front-end's byte layout
through explicit padding checked by `static_assert`, atomics are MSL's relaxed atomics (float
add / exchange, `atomicCAS`, `atomicInc` / `atomicDec` as compare-exchange loops on the bits),
warp intrinsics are SIMD-group functions (Apple GPUs run 32-wide SIMD-groups; the pipeline's
`threadExecutionWidth` is checked), and math uses MSL's precise functions with fast math off.
`metal_kernel.cpp` compiles the source with the system's Metal compiler at load time and runs
it through the Objective-C runtime (`objc_msgSend` on `MTLDevice`, `MTLComputePipelineState`,
`MTLComputeCommandEncoder`; `Metal.framework`, Foundation and `libobjc` opened at run time, so
the tier builds on every platform and reports "no Metal device" off Apple). A launch copies each
distinct argument allocation into one shared-storage buffer (pointers into the same allocation
bind it at their byte offsets, read from a `setBytes` argument block), dispatches, waits and
copies back the allocations a non-const pointer refers to; a launch it cannot run faithfully
(no device, block shape or threadgroup memory over the pipeline's limits, unknown pointers, a
GPU error) leaves memory untouched and runs on the kernel's CPU tier. The runtime's launches keep
`cudaMalloc` allocations in resident shared-storage buffers instead (CUDA's memcpy rule, the
same `device_residency.h` hooks as the Vulkan tier: the hooks hold one set per GPU tier and a
launch on either tier first syncs what the other holds), so a chain of kernels uploads each
input once and copies nothing back until the host asks. By default neither copies at all: an
allocation's own pages become its buffer (`newBufferWithBytesNoCopy` over the whole pages that
hold it; pointers into it add the allocation's offset in its first page), which Apple GPUs read
and write in place — kept between the runtime's launches (dropped when the allocation is freed)
and made per launch otherwise. A GPU error after a launch wrote memory in place cannot leave it
untouched: the launch then fails (`ERR_LAUNCH_FAILURE`, as CUDA reports it) instead of running
again on the CPU tier. `VGRE_METAL_NO_COPY=0` restores the copies. `__half` runs
through the CPU tiers' binary16 codec written in MSL; 64-bit atomics run on 32-bit words (split
statements, otherwise a per-address spin lock in a runtime-bound lock buffer, one SIMD-group lane
at a time); `__activemask` is a ballot of the active lanes, and `__match_*_sync` broadcasts one
lane's value per pass with `simd_shuffle` and ballots the lanes holding it; `printf` appends
records to a buffer bound after the lock buffer, formatted on the host after the launch by the
code the Vulkan tier uses (`common::emitDevicePrintfRecords`); textures and surfaces are
TextureManager's sampling ported to MSL over buffers the launch fills from the TextureManager
(texels, a mip chain behind a table of level offsets, or surface elements copied back when
written) with each object's descriptor in the argument block. `double` is software binary64: a
struct of the value's two 32-bit words that only the prelude's functions compute on (a missed
conversion fails the Metal compiler), with add/sub/mul/div/sqrt/fma rounded as SoftFloat rounds
them, on 32-bit integer operations only (Apple's Metal compiler fails loops carrying 64-bit
integers); an atomic add on a double runs under the 64-bit atomics' lock. The double
transcendentals (`exp`, `log`, `pow`, `sin`, `atan2`, `erf`, `fmod`, `sinpi`, `lgamma`,
`tgamma`, … ; `sincos` is rewritten by the parser into `sin` and `cos`) are FreeBSD msun's (fdlibm's) algorithms on those
operations, written once in `tools/msl_double_math.dsl` with a type `D` and decimal literals;
`tools/gen_msl_double_math.py` turns them into `msl_double_math.inc`, where `D` is the soft
double (whose operators call the soft operations) and each literal its bits. Since every soft
operation rounds as hardware does, they compute what fdlibm computes with hardware doubles
(`--hard` writes the double version to compare). Recursion stays on the CPU tiers.

**Native x86-64 JIT.** A direct machine-code emitter with W^X memory (the emitter and
executable memory live in `vgre/compiler/frontend/x64_emitter.h`, shared with the HLO
fused-region JIT `src/xla/fusion_jit.cpp`, which compiles a fused region's elementwise part
into one AVX / SSE loop — or, on AArch64, one NEON loop from its own encoders — with the
evaluator's exact scalar semantics; `src/xla/fusion_gpu.cpp` writes the same region as an
exact-math CUDA-C kernel for the Vulkan tier, registered with the evaluator only in builds
that link the front-end). The body is written
against one internal register convention; on Win64 a prologue saves `rdi`/`rsi`, moves the
Win64 argument registers and reserves a fixed 168-byte frame (shadow space plus spill area), so
no memory below `rsp` is used and libm calls are ABI-correct. Its unwind data is registered with
`RtlAddFunctionTable`. The `CudaNativeWin64Abi` test runs the whole differential suite in the
Win64 shape on every x86-64 lane through `ms_abi` calls. Where a kernel body is only float
or int locals, float/int loads and stores at `col` or `col + <offset fixed for the call>` (e.g.
`row * W + col`), literals, the thread index, `+ - * /`, unary `-`, `sqrtf`, `fabsf`,
`fminf`/`fmaxf`, comparisons and `?:` on floats, wrapping int `+ - * & | ^ ~`, literal
shifts (per-lane counts masked to 5 bits like the scalar shift; one `shl` / `sar` per lane on SSE), comparisons
and `min`/`max`, int `/` and `%` (each half of the lanes divided in double and truncated: exact
for 32-bit operands; a zero divisor gives 0 as in the scalar code; operations on values the same
in every lane are computed once and broadcast), int→float and saturating float→int casts, libm calls (the scalar code's libm function called once
per lane, its argument and result lanes in vector slots), loads at any per-lane int index
(AVX2 / AVX-512 gathers under the lane mask, so inactive lanes read nothing; one scalar load
per lane on SSE, where no mask is active), and `if`/`else` (lane masks, with
masked AVX loads/stores so short-circuit `&&`/`||` and branches touch only the memory their
threads would), and `for` loops (the loop
variable is a scalar; `w[j]` loads broadcast one element, `x[i + j]` loads stay contiguous; a
trip count that differs between lanes runs under a loop mask that a lane leaves for good when its
test first fails), the thread loop runs sixteen threads per pass in EVEX-encoded
AVX-512 zmm lanes when the CPU and OS support AVX-512F+DQ, eight in VEX-encoded AVX ymm lanes
when they support AVX2 (checked at JIT time with CPUID/XGETBV), and four per pass in SSE xmm
lanes otherwise (SSE2 is part of every x86-64 CPU); each packed
instruction is the per-lane twin of the scalar code, so results are bit-identical, and the
scalar loop runs the leftover threads. `VGRE_NATIVE_VECTOR=0` keeps every kernel scalar,
`VGRE_NATIVE_VECTOR=4` keeps to SSE.

**SSA backend.** VGRE-IR in SSA form (Braun et al. phi construction) → constant folding,
dominator-scoped GVN, LICM, DCE → linear-scan register allocation (GPR + XMM/V registers,
loop-carried phis) → x86-64 or AArch64 machine code. Shared memory, barriers and warp
operations run on fibers (ucontext; Win32 fibers on Windows) with a per-block scheduler that
releases a warp's parked lanes in member-mask groups (as the interpreter and compiled tiers do:
a group goes once every live lane its mask names has parked under that mask, so divergent
branches rendezvous separately). The x86-64 code uses the System V convention everywhere; on Windows the
C++ side and the runtime helpers cross into it through `sysv_abi` declarations, so the
compiler preserves the Win64 callee-saved state at the boundary. Launches run
blocks in parallel on the in-tree thread pool. On AArch64 a kernel without shared memory,
barriers, warp operations or per-thread arrays also gets a four-lane NEON variant that runs consecutive
x-threads together: lane-uniform values stay scalar, branches are if-converted under lane
masks (blocks no lane reaches are skipped; loads and stores touch only active lanes), loops
run while any lane takes the back edge, and
operations NEON computes exactly as the scalar code does run four lanes per instruction while
the rest run the scalar code per lane.

**Compiled tier.** Each statement/expression becomes a pre-bound closure over slot-indexed
registers (no string work at run time). Barrier-free kernels run threads directly in parallel;
cooperative kernels run each CUDA thread as a fiber with block/warp rendezvous.

**PTX interpreter.** The guaranteed fallback and the reference oracle. The front-end's
code generator emits PTX (with in-house ops for textures and `printf`) and the interpreter
executes it with full predication, memory spaces, barriers and warp semantics.

**Optional LLVM path** (`VGRE_ENABLE_JIT=ON`). Clang parses kernels against a CUDA prelude and
LLVM ORC JITs them at `-O3 -march=native`, with a persistent kernel cache. `VGRE_EXEC_BACKEND`
can route registration through the from-scratch tiers in this build too.

### PTX and SASS

`src/compiler/ptx` translates PTX (from fat binaries or `cuModuleLoadData`) into C++ for the
LLVM path, covering the mapped instruction set including tensor-core `mma.sync`, WGMMA,
`tcgen05`, TMA and FP8/BF16/TF32 conversions with explicit rounding. `src/compiler/sass` decodes
the explicitly mapped SASS opcodes and refuses anything else rather than running a truncated
kernel.

## Runtime engine

- **Memory** (`src/core/memory`): device allocations, pinned/host memory, pitch/3-D/array
  allocations, stream-ordered pools, and **unified memory** via page protection and a fault
  handler (`SIGSEGV`/`SIGBUS` on POSIX, a vectored exception handler on Windows) with a
  3-level TLB for address translation and background migration.
- **Streams, events, graphs** (`src/core`): ordered per-stream work with lock-free SPSC
  rings, cross-stream events, and CUDA graphs (capture, instantiate, update, all node types)
  with dependency tracking and optimization.
- **Threading:** an in-tree work-stealing thread pool (`src/xla/thread_pool.cpp`); OpenMP is an
  optional accelerator. Blocks are distributed across cores; NUMA-aware placement where the OS
  exposes it.
- **Textures/surfaces:** `TextureManager` implements the CUDA sampling model (filtering,
  addressing, layered, cubemap, mipmapped LOD) shared by every tier.
- **Device printf:** `common/device_printf` formats CUDA `printf` calls from any tier with C
  semantics and writes each call atomically (redirectable with `setDevicePrintfSink`).

## In-tree ML stack (`src/xla`, `include/vgre/core`)

- **GEMM:** BLIS-style register-blocked fp32/bf16 kernels with runtime CPU dispatch (AVX2,
  AVX-512, AMX, VNNI, NEON), cache blocking derived at start-up from the detected L1/L2/L3
  sizes (`VGRE_GEMM_BLOCKING=kc,mc,nc` overrides), packed ternary (2-bit) and MXFP4 kernels.
- **Autograd and training:** reverse-mode autograd over a full transformer, AdamW/SGD,
  gradient clipping, cosine schedules, checkpointing, data/tensor/expert parallelism over the
  cluster collectives.
- **Models:** Llama-style decoder (GQA, RoPE with linear/llama3/YaRN/LongRoPE scaling and partial rotary, SwiGLU, RMSNorm, sliding window) covering Llama, Mistral, Qwen2, Qwen3 (per-head QK-norm) and Phi-3/4,
  with sparse mixture-of-experts FFN layers (top-k router, optional sigmoid-gated shared
  expert; softmax or sigmoid gates, selection bias, grouped top-k, leading dense layers) for
  Mixtral, Qwen2-MoE, Qwen3-MoE, DeepSeek-V2/V3 and Llama 4 (interleaved dense/MoE layers,
  input-gated experts), multi-head latent attention (low-rank Q/KV, decoupled rotary key,
  latent KV cache with absorbed decode) for DeepSeek, and Llama 4's NoPE layers with
  attention temperature, chunked attention and L2 QK-norm;
  the same block with the Gemma options (decoupled head size, GeGLU, embedding scale, sandwich
  norms, logit soft caps, local/global layer patterns and RoPE bases, QK-norm) for Gemma 1/2/3,
  plus Gemma 4's per-kind head geometry, K = V global layers, value norm, proportional
  partial RoPE, per-layer output scalars, cross-layer KV sharing, per-layer
  embeddings (E2B/E4B) and its MoE block (dense MLP and experts side by side);
  per-layer schedules of attention, Mamba-2 (causal conv + SSD scan), Gated DeltaNet
  (causal conv + gated delta rule) or Mamba-1 (causal conv + selective scan; Jamba, Mamba,
  FalconMamba) mixers, Kimi Delta Attention (per-channel decay, low-rank gates; Kimi
  Linear, with NoPE latent attention), or attention and Mamba-2 side by side (Falcon-H1) — recurrent
  state in every decode path with
  speculative rollback — and dense/MoE FFN layers, with relu² FFNs for Mamba-2 and
  Nemotron-H, output-gated attention for Qwen3-Next and Qwen3.5, and Granite's µP
  embedding/residual/logit scalars (Granite 3.x, Granite-4 hybrids, Bamba); BitNet b1.58 (SubLN), Mamba-1
  and Mamba-3 MIMO scans, MoE routing, speculative decoding (linear, tree, early-exit);
  native multi-token-prediction modules (trained as an auxiliary loss, drafting for lossless
  greedy verification; DeepSeek and Qwen3-Next checkpoints) and a shared-weight recurrent
  block run a chosen number of passes per token, with per-token early exit at decode time
  (one KV cache per pass; a position that stopped early lends its last pass to later ones).
- **I/O:** mmap safetensors, GGUF (F32/F16/BF16, Q4_0/Q4_1/Q8_0, K-quants, I2_S), GPTQ, a
  byte-level BPE tokenizer compatible with Hugging Face `tokenizer.json`.
- **Serving:** `BatchDecoder` continuous batching (one forward per step over every active
  request's next token plus chunked prompt prefill, per-request KV caches in fp32/int8/int4,
  tokens identical to single-request generation; also the path for MTP draft-and-verify and
  recurrent-depth models) behind `vgre serve`; also a paged KV cache
  and a continuous-batching scheduler with capacity-indexed admission and cancellation.
- **Frameworks:** a StableHLO interpreter runs JAX/TensorFlow programs; PyTorch runs through the
  CUDA interception layer.

## Cluster layer (`src/advanced`)

TCP cluster with discovery, authenticated encrypted channels (HMAC-SHA256 + AES-256-CTR with
X25519 key agreement implemented in-tree; OpenSSL adds mTLS when present), partitioned kernel
dispatch, telemetry aggregation, collectives (all-reduce, all-gather, reduce-scatter,
all-to-all) and optional RDMA/gRPC transports. Local processes share an authenticated
shared-memory state (`IPCManager`) keyed by a per-user secret.

## Python package and CLI (`bindings/python`)

`pip install vgre` provides `import vgre` (device, memory, kernels, streams, graphs, the
language-model API, `vgre.nn`) and a `vgre` command (`version`, `info`, `chat`, `pull`,
`generate`, `train`, `tokenize`). The package loads the bundled native library through
`ctypes`.

## Build profiles

| Profile | Flags | Links | Use |
|---|---|---|---|
| Wheel / lean | `-DVGRE_MINIMAL=ON -DVGRE_ENABLE_JIT=OFF -DVGRE_ENABLE_OPENMP=OFF -DVGRE_SIMD_BASELINE=off` | C/C++ runtime (+ `libkeyutils` on Linux) | PyPI wheels, embedded use |
| LLVM-free | `-DVGRE_ENABLE_JIT=OFF` | C/C++ runtime + auto-detected optional libraries | source installs without LLVM |
| Full | default | LLVM 18, OpenMP, and auto-detected optional libraries | development, maximum compatibility |

`VGRE_SIMD_BASELINE=off` compiles at the universal ISA baseline; hot kernels still select
AVX2/AVX-512/AMX at run time through CPUID, so one binary is portable and fast per CPU.

## Testing

`ctest` runs about 400 tests: unit tests for data structures and APIs, differential fuzzers
across the execution tiers, numerical tests against independent references (NumPy, Hugging
Face checkpoints), Python integration, cross-process cluster and IPC tests. Test targets are
always compiled with assertions enabled, even in Release configurations. CI runs the suite on
Linux x86-64 (full and LLVM-free), the lean wheel profile on Linux x86-64 and Arm64, macOS
Arm64 and Windows x86-64.
