# Supported CUDA-C subset (the from-scratch front-end)

**Updated:** 2026-12-06

VGRE's own CUDA-C front-end (`src/compiler/frontend/`: lexer → parser → PTX
codegen) compiles kernels with **no Clang/LLVM**. This is the compiler used when
`-DVGRE_ENABLE_JIT=OFF`, and whenever `VGRE_EXEC_BACKEND` selects a non-JIT
backend.

> **Execution tiers, fastest-first.** A parsed kernel runs on the fastest tier that
> accepts it: the **native x86-64 JIT** (`native_kernel_x64.cpp` — hand-emitted machine code
> in the System V ABI on Linux/macOS and the Win64 ABI on Windows) for the scalar/
> elementwise/gather/scatter/loop/GEMM subset; then the **SSA backend** (`ssa_ir.cpp`) when it
> produces machine code (x86-64 Linux/macOS/Windows, AArch64) — loops, `__shared__`, barriers and the full
> warp-intrinsic surface included; then the portable **compiled-closure tier**
> (`compiled_kernel.cpp`) with its fiber executor for cooperative kernels; and finally the
> **PTX interpreter**, the guaranteed fallback. Every tier is held **bit-exact** against the
> others by differential fuzzers, so *the supported subset below is the same on every host*;
> the tiers differ only in speed. `VGRE_EXEC_BACKEND=ssa` puts the SSA backend first
> (including its portable evaluator); `VGRE_DISABLE_NATIVE=1` skips both native tiers.
>
> **GPU tier.** On a hardware GPU, kernels the GPU runs bit-identically to the CPU tiers are placed automatically, per launch size, on whichever tier is measured faster — re-measured as timings drift (exact-math mode: IEEE +, −, × with subnormals kept — on devices reporting `shaderDenormPreserveFloat32`, or measured keeping them by a probe kernel — and division and `sqrtf` correctly rounded in 32-bit integer arithmetic on every device; `VGRE_EXEC_BACKEND=auto` also on a CPU Vulkan device such as lavapipe, any explicit tier turns it off). `VGRE_EXEC_BACKEND=vulkan` forces the GPU tier for every kernel in its subset: it additionally lowers each kernel to SPIR-V
> in-tree and runs it on a Vulkan device (any vendor's GPU, Apple GPUs through MoltenVK, or
> Mesa's lavapipe) — see [GPU execution](#gpu-execution-vulkan) below. Results follow
> Vulkan's floating-point precision rules rather than being bit-identical (on Apple GPUs VGRE asks MoltenVK for precise rather than fast Metal math, `MVK_CONFIG_FAST_MATH_ENABLED=0`, unless the variable is set); anything outside
> the GPU subset, and any launch it cannot run faithfully, runs on the CPU tiers.
>
> **Performance.** The native tiers remove interpretation overhead (~18–118× over the
> compiled tier, ~1800–5700× over the interpreter). The next lever — executing a warp as a
> SIMD vector — is tracked in [`missingFeatures.md`](missingFeatures.md) §1.

It targets the practical subset of CUDA-C that real compute kernels use;
anything outside it returns a **located error** (never wrong code) — enriched with
the offending source line and a caret under the column. Integer constant
subexpressions are **constant-folded** to a single immediate (`5*5*5*5` → `625`;
array indices and integer casts fold too). Every emitted kernel is run through a
**structural PTX verifier** (labels resolve, registers are declared and in range,
no malformed operands) as a self-check, so a codegen bug surfaces as an internal
error instead of bad PTX at runtime. Folding is **width-correct**: a 32-bit
subexpression wraps at 32 bits exactly as the runtime does (e.g.
`(1131161835 << 3) >> 10` overflows `int` identically whether folded or computed
at runtime), and only signed integer expressions fold. This is continuously
checked by **differential fuzzers**: thousands of random valid kernels are
compiled, run on the interpreter, and compared element-by-element against an
independent reference — so a silently-wrong codegen or fold is a test failure,
not a latent bug. `tests/compiler/test_cuda_fuzz_diff.cpp` covers signed-integer
expressions; `test_cuda_fuzz_float.cpp` and `test_cuda_fuzz_double.cpp` cover
`float` and `double` arithmetic (`+ - * /`, unary `-`), which is **bit-exact**
against the host — the front-end lowers to `add.f32`/`mul.f32`/`div.rn.f32` (and
the `.f64` forms) with no fma contraction and no `.ftz`, so every op is a single
IEEE-754 rounding step. `test_cuda_fuzz_cast.cpp` covers **mixed int/float/double**
expressions with widening casts — the `cvt` conversion class and
usual-arithmetic-conversion promotion — also bit-exact (every conversion used is
exact or single-rounded). `test_cuda_fuzz_toint.cpp` covers **float/double → int**,
which is *not* a plain truncation: PTX `cvt.rzi.s32.f32` rounds toward zero then
**saturates** to the destination range and maps NaN → 0 (so `(int)3e9f` is
`INT_MAX`, `(int)(1.0f/0.0f)` is `INT_MAX`, `(int)nanf` is `0`), and the
interpreter implements exactly that (so do the other tiers; the LLVM tier compiles
with `-fno-strict-float-cast-overflow`, without which clang leaves it undefined and x86
gives `INT_MIN`). Finally eight cross-tier fuzzers run each random
kernel on **both** execution tiers — the Tier-0 interpreter and the Tier-1
compiled backend — and require identical output, holding the compiled tier to the
same bit-exact standard (float32 arithmetic rounds to float, 32-bit int ops wrap,
float→int saturates, usual-arithmetic-conversions applied per op):
`test_cuda_fuzz_compiled.cpp` over expressions, `test_cuda_fuzz_loop.cpp` over
the reduction / accumulator-in-a-`for`-loop shape real compute kernels are built
from (local vars, `if`, `for`, compound assignment), `test_cuda_fuzz_array.cpp`
over per-thread **local arrays** (`float acc[M]` — the register-tile shape of
flash-attention / GEMM blocks), `test_cuda_fuzz_atomic.cpp` over the
cross-CTA **`atomicAdd`** histogram/scatter pattern (256 threads contending on a
few bins across parallel CTAs — integer, so the bin sums are order-independent
and must equal a serial reference on both tiers, proving no lost updates), and
`test_cuda_fuzz_device.cpp` over **`__device__` helper inlining** (random helpers
with branches, early returns and nesting), `test_cuda_fuzz_struct.cpp` over
**struct values** (by-value struct params + local structs, member reads/writes),
`test_cuda_fuzz_structarr.cpp` over **struct arrays** (`arr[i].field` reads +
writes), and `test_cuda_fuzz_ptr.cpp` over **explicit pointer arithmetic**
(`*(a+j)`, `*(j+a)`, `p-q`, `*p = v` — element-scaled). The PTX header's
`.target` (SM arch), `.version` (PTX ISA) and `.address_size` are configurable via
`CodegenOptions` (defaults `sm_52` / `7.0` / `64`). And — in a JIT-enabled build —
falls back to the LLVM path.

Every feature below is verified end-to-end on **both** execution tiers
(Tier-0 PTX interpreter and Tier-1 compiled) unless noted.

**Both** execution tiers run a grid's thread-blocks (CTAs) **in parallel** across
the in-tree work-stealing thread pool (`include/vgre/xla/thread_pool.h`) — no
OpenMP, so the multi-core path is live in *every* build, including the bare
no-LLVM/no-OpenMP one:

* **Tier-1 compiled** parallelises over CTAs directly in `CompiledKernel::launch`.
* **Tier-0 interpreter** partitions the grid into contiguous CTA ranges, each run
  by its own interpreter instance (`PtxInterpreter::runCtaRange`) with private
  shared memory + thread state, so `__shared__`/`__syncthreads` kernels
  (tiled GEMM, reductions) scale too. The single-instance debugger surface
  (`resume`/`stepThread`) is untouched.

Barrier-free CTAs are independent, so this is safe; the only cross-CTA sharing,
`atomicAdd`, is a real hardware atomic RMW on both tiers — the compiled tier via
`__atomic_fetch_add` / a bit-CAS loop for floats, the interpreter via a real
`atom.global.add` (`__atomic` builtins, locked fallback for other compilers) —
so results are correct regardless of CTA scheduling. Measured **~5.4×**
(compiled, compute-bound elementwise) and **~4.9×** (interpreter, tiled GEMM) on
an 8-worker pool, both bit-identical to the serial result.

## Types
| Type | Interpreter tier | Compiled tier |
|---|---|---|
| `int`, `unsigned`, `bool`, `char`, `short` (compiled tier: 1/2-byte element loads/stores are width-exact) | ✅ — **integer promotions**: `char`/`short`/`bool` promote to `int` in arithmetic (`(char)100 + (char)100 == 200`, no 8-bit wrap); **unsigned semantics** honored (ordered compares, `/ % >>`, `min`/`max`, widening use unsigned rules when an operand is unsigned; the rank rule makes `unsigned int + long` a *signed* long); `char`/`short`/`bool` load and store at their **real width** (1/2 bytes) with signed loads **sign-extended** and unsigned/bool zero-extended (`ld.s8`/`u8`/`s16`/`u16`, `st.u8`/`u16`) — so `char*`/`short*` buffers and narrow struct members are correct; **conversion to `bool`** is C's `v != 0` stored as 0/1 on every tier (0.5 and NaN true, `256` true), `!x` is `x == 0` and a floating condition is true for NaN (`test_bool_conversion`) | ✅ |
| multi-word specifiers — `long long`, `unsigned long long`, `long int`, `short int`, `signed char`, `long unsigned int`, `long double` | ✅ (`long`/`long long` are 64-bit, as in CUDA's LP64 device model; device `long double` is `double`) | ✅ |
| `<stdint.h>`/`<stddef.h>` typedefs — `int8_t`…`uint64_t`, `size_t`, `ssize_t`, `intptr_t`, `uintptr_t`, `ptrdiff_t` | ✅ (expanded to the equivalent C types) | ✅ |
| `float` | ✅ | ✅ |
| `double`, `long` (64-bit) | ✅ full f64 / i64 (real `.f64`/`.s64` PTX, `cvt`, 64-bit literals) | ✅ full f64 / i64 |
| pointers (`T*`, `const T* __restrict__`) | ✅ incl. pointer arithmetic `p ± i` (element-scaled, 64-bit); **64-bit comparisons** `== != < <= > >=` and `== nullptr` (full address width, `setp.*.u64`), pointer truthiness `if (p)`, and pointer-typed `cond ? p : q`; and cache-hinted loads/stores `__ldg`/`__ldca`/`__ldcs`/`__ldcg`/`__ldlu`/`__ldcv`/`__ldg_nc` and `__stwb`/`__stcg`/`__stcs`/`__stwt` (plain `ld.global`/`st.global` on the CPU — no cache hierarchy) | ✅ |
| `__half` (fp16, 16-bit storage) | ✅ `__half` variables + `__half*` load/store (`ld/st.b16`); arithmetic and comparisons on the float value, every assignment, compound assignment (`+=`, `-=`, `*=`, `/=`), `++` and `--` rounding back to half (`++h` is `h = __hadd(h, 1)`), checked on each tier by `CudaHalfUpdate` (kernels with `__half` values run on the compiled tier rather than the SSA tier, which does not model them; in LLVM builds the Clang prelude declares cuda_fp16's `__half` operators and intrinsics); `__float2half`/`__half2float` (`cvt.rn.f16.f32` / `cvt.f32.f16`, IEEE binary16 round-to-nearest-even); and half **arithmetic** `__hadd`/`__hsub`/`__hmul`/`__hdiv`/`__hfma`/`__hneg`/`__hmax`/`__hmin` + comparisons `__heq`/`__hne`/`__hlt`/`__hle`/`__hgt`/`__hge`, each computed in float and narrowed back to fp16 (result rounds to fp16, comparisons return `int`); and the half **unary math** family `hsqrt`/`hrsqrt`/`hrcp`/`__habs`/`hceil`/`hfloor`/`htrunc`/`hrint`/`hexp`/`hexp2`/`hexp10`/`hlog`/`hlog2`/`hlog10`/`hsin`/`hcos` (promote to float, apply the f32 op, narrow to fp16). **Implicit conversions** work too: `float f = h;` and `__half h = f;` convert through f32 (not a bit reinterpret), and a plain operator on `__half` (`a + b`) promotes to float, computes, and narrows back on assignment. | ✅ bit-identical to the interpreter (`test_cuda_half_compiled.cpp`) |
| by-value `struct` params (scalar members, `.member` reads) | ✅ | ✅ member slots (bytes loaded at each member's offset) |
| **local** `struct` variables (`Vec p;`) | ✅ register-per-field: `p.x` read, `p.x = …`/`p.x += …` write, and whole-struct copy `Vec q = p;` (from a local or by-value-param struct). Scalar members. | ✅ one Cell slot per member; `p.x` read/write and `Vec q = p;` copy |
| `struct*` in memory — `p->field` | ✅ `p->x` loads / `p->y = v` stores at `ptr + member_offset` | ✅ same (scalar load/store at `ptr + offset`) |
| struct arrays (`data[i].field`) | ✅ read + write of a struct-array element's member — element address `arr + i*sizeof(struct)` (from the layout table) plus the member offset, in global or `__shared__` memory | ✅ same (address `arr + i*stride + offset`) |
| arrays of structs in per-thread and `__shared__` memory (`Rec loc[3]; __shared__ Rec sh[64];`), scalar `__shared__` structs and `__half` | ✅ member reads/writes, whole-struct copies in and out, `&loc[i]` / `&sh[i].f` (also as an atomic target); `__shared__` struct arrays are sized from the struct table; a scalar `__shared__` struct or `__half` is a one-element array | ✅ held as bytes in real per-thread / block memory, so pointers, members, copies and atomics use the ordinary memory paths (not in recursive `__device__` functions) |

## Expressions
| Feature | Status |
|---|---|
| int/float literals (hex, suffixes) | ✅ |
| **device `printf(fmt, …)`** | ✅ compiled tier and interpreter (the machine-code tiers decline such kernels, so they fall through). C/CUDA formatting: `%d %i %u %x %X %o %c %s %p %f %F %e %E %g %G %a %A %%`, flags, width, precision, `*`, `hh h l ll j z t L`; arguments promoted as C variadics (float→double, char/short→int); string-literal `%s` arguments; each call is written as one unit (`vgre::common::setDevicePrintfSink` redirects it). The format must be a string literal (adjacent literals concatenate). Returns the argument count, as CUDA does. |
| `cudaGraphSetConditional(handle, value)`, `cudaGraphConditionalHandle` | ✅ every CPU tier, the LLVM JIT and PTX: the value a conditional graph node decides by; the GPU tiers leave such a kernel to the CPU |
| character literals `'a'`, `'\n'`, `'\x41'`; `true` / `false` / `nullptr` | ✅ (char → its int value; `true`/`false` → 1/0; `nullptr` → null pointer constant) |
| arithmetic `+ - * / %` | ✅ |
| comparison `== != < <= > >=` | ✅ |
| logical `&& || !`, bitwise `& \| ^ ~ << >>` | ✅ — `&&`/`||` are true C logical ops (each side tested for truthiness `!= 0`, result 0/1) and **short-circuit** the RHS (`p && p->x` won't deref a null `p`; `a != 0 && 100/a > 3` won't divide by zero) |
| assignment `=` and compound `+= -= *= /= %= &= \|= ^= <<= >>=` | ✅ (compound op is honored for the LHS's type, incl. unsigned) |
| pre/post increment/decrement `++ --` | ✅ incl. **pointers** (`p++`/`p--` advance/retreat by one element) |
| pointer `-` pointer (ptrdiff) | ✅ element-count difference (byte difference ÷ element size) |
| ternary `cond ? a : b` (nested) | ✅ |
| C-style casts `(int)x`, `(float)y` | ✅ numeric conversions, `int`↔pointer, and pointer↔pointer. **Validated:** casts to/from a `struct`, or between a floating type and a pointer (which need a bit reinterpret like `__float_as_int`, not a value cast), are located errors. |
| `sizeof(type)` | ✅ folds to the type's byte size at parse time (`sizeof(float)`→4, `sizeof(double)`→8, any pointer→8); `sizeof expr` is a located error (no type inference) |
| declaration qualifiers `static` / `inline` / `volatile`; function qualifiers `__host__` / `__forceinline__` / `__noinline__` / `__inline_hint__` / `__launch_bounds__(…)` | ✅ accepted (no effect on lowering) — so `static __shared__`, `volatile` locals, and `__host__ __device__` helpers compile verbatim |
| indexing `p[i]`, member `threadIdx.x` | ✅ |
| unary dereference `*p` / `*(a+i)` and address-of `&a[i]` | ✅ — `*p` loads (and `*p = v` / `*p += v` store) through a pointer; `&a[i]` yields the element's 64-bit address (global, `__shared__` and per-thread arrays; `&scalar` is a located error) |
| pointer variables into global memory (`const float* row = A + i*K;`, `p += n`, `p -= n`, `++p`, `&p[i]`, `p - q`) | ✅ every tier — `CudaPointerLocals` checks each form against a C++ reference on the interpreter and compiled tiers, and on the SSA tier for the kernels it accepts (the SSA tier scaled `p ± n` by bytes and wrapped native pointer results to 32 bits until 2026-12-07; it has no unary `*p`); (before 2026-12 the compiled tier returned the element value for `&p[i]` and stepped `p += n` / `++p` by bytes, and the interpreter emitted invalid PTX for `p += n`). Pointers into a `__shared__` or per-thread array (`xs + i`, `&xs[i]`) work too: the PTX path gives those arrays generic addresses (`cvta.shared`/`cvta.local`), and the compiled tier, which stores them as typed cells, uses tagged cell-space addresses that its loads, stores and atomics resolve |
| `atomicAdd`, `atomicSub`, `atomicMin`, `atomicMax`, `atomicExch`, `atomicAnd`, `atomicOr`, `atomicXor` and `atomicCAS(target, cmp, v)` — target `&p[i]`, any pointer expression (`counter`, `p + i`), or `&sharedScalar` | ✅ real lock-free RMW on both tiers — correct under parallel CTAs; each returns the OLD value. add/sub take int **or** float; min/max are integer (signed/unsigned by the pointee); exch/and/or/xor/cas are 32/64-bit. On `__shared__`/local memory they lower to a sequential ld/compute/st (already atomic within a CTA). **Validated:** atomics require a 32- or 64-bit type, and `min`/`max`/`and`/`or`/`xor` require an integer type — invalid combinations (e.g. `atomicMin` on a `float*`, or any atomic on a `char*`) are located errors, not invalid PTX. |
| address-of `&p[i]` (as an atomic target) | ✅ |

## Statements / control flow
| Feature | Status |
|---|---|
| variable declarations (with init) | ✅ incl. multiple declarators (`int a, b = 1, c;`) |
| `if` / `else` (chained) | ✅ |
| `for`, `while`, `do`-`while` | ✅ every tier (the compiled tier gained `do`-`while`, `break`, `continue` and `switch` in 2026-12; `CompiledControlFlow` holds it bit-exact against the interpreter) |
| `switch` / `case` / `default` | ✅ integer selector; C fall-through (no implicit break); `default` optional; `break` exits the switch. **Validated:** `case` labels are constant-folded (constant expressions like `case 1+2:` work); duplicate case values, a non-constant label, or more than one `default` are located errors. |
| `break`, `continue` | ✅ `break` exits the nearest loop **or** switch; `continue` targets the nearest enclosing loop (`for`-increment / `while`-retest), skipping switches; misuse outside a loop/switch is a located error |
| `return` | ✅ |
| `extern "C" { … }` linkage blocks; prototypes including variadic ones (`int printf(const char*, ...);`) | ✅ declarations inside the block are ordinary top-level items; a variadic function may be declared but not defined |
| blocks / scopes | ✅ (single flat scope) |
| **function templates** — `template<typename T>` / `template<int N>` `__device__` helpers | ✅ **on both tiers** via monomorphization in the from-scratch front-end (no Clang). Deduced (`foo(x)`) and explicit (`foo<float>(x)`) type args, non-type params (`bar<4>()`), chained templates (a template calling another), and pointer-parameter deduction (`const T*`) all work; each distinct argument set is instantiated once, substituted, and compiled as an ordinary concrete function. `test_cuda_templates.cpp` proves the compiled tier == the interpreter, bit-exact. The `<` disambiguation only treats `name<…>(…)` as a template call for a known template or a `tex`/`surf` builtin, so ordinary comparison chains (`a < b`) are unaffected. (Nested angle args `foo<bar<int>>` and templated `__global__` launch entries are not yet supported.) |
| **built-in vector types** — `float{1,2,3,4}`, `int/uint/char/uchar/short/ushort/long/ulong{1,2,3,4}`, `double{1,2,3,4}` | ✅ **on both tiers**. Modelled as auto-registered structs with `x`/`y`/`z`/`w` components (registered on first use, natural CUDA layout), so all the struct machinery applies: `make_<T>(…)` constructors, `.x/.y/.z/.w` access, and **vectorized whole-struct loads/stores** — `float4 v = p[i];` and `p[i] = v;` (or `= make_float4(…)`) move all lanes at once. Held bit-exact compiled-tier == interpreter == reference by `test_cuda_vectypes.cpp`. (No built-in vector **operators** — CUDA itself needs `helper_math.h` for `float4 + float4`; write component-wise.) |
| **texture / surface fetches** — `tex1D`, `tex2D`, `tex3D`, `tex1Dfetch`, `surf2Dread`, `surf2Dwrite` (incl. the `tex2D<float>` object-API spelling) | ✅ **on both tiers**, scalar-`float` path. Handles are `cudaTextureObject_t`/`cudaSurfaceObject_t` (opaque `u64` params). Both tiers dispatch to the shared `TextureManager` (address/filter modes, normalized coords, mipmaps) that the LLVM tier already uses: the **Tier-1 compiled** backend calls it from a bound closure; the **Tier-0 interpreter** lowers to in-house `vgretex*`/`vgresurf*` PTX ops that call the same sampler — so both match `TextureManager` bit-for-bit (`test_cuda_texture.cpp`). Objects are created as `cudaCreateTextureObject` describes them: over linear memory, pitch-linear memory, arrays and mipmapped arrays, with resource views, normalized-float reads, an address mode per dimension and a border colour per channel, and mip filter, bias and clamp (`test_texture_view_advanced.cpp`). Not supported: block-compressed, video and 10-bit formats, sparse arrays. |
| `__device__` / `__host__ __device__` helper functions | ✅ **on both tiers** (inlined; nested calls OK; recursion rejected). The interpreter inlines into PTX; the **Tier-1 compiled** backend inlines into closures — a fresh param/local slot range per call site, the return value stashed in a slot, `ts.returned` saved/restored so `return` unwinds only the callee — and `test_cuda_fuzz_device.cpp` proves the two tiers agree bit-for-bit over random helpers (branches, early returns, nesting, mixed types). Hygienic: each inline gets its own variable/array scope; a non-void helper that falls through without a `return` yields a defined 0. A `__host__`-only function is **not** device-callable (calling it from a kernel is a located error); the launch entry must be a `__global__` kernel. |

**Token vocabulary:** the lexer recognizes the **complete** C++ reserved-keyword set (through C++26, incl. the alternative operator spellings `and`/`or`/…), every CUDA qualifier/annotation (`__host__`/`__device__`/`__global__`/`__shared__`/`__constant__`/`__managed__`/`__restrict__`/`__forceinline__`/`__launch_bounds__`/`__grid_constant__`/`__cluster_dims__`/…), all operators and punctuators (`-> :: ... .* ->* <=> <<< >>>` included), character literals and `true`/`false`/`nullptr`. Each token carries a source byte span; the keyword table, spellings, names and classifiers are centralized in `token.cpp`. Tokens outside the parsed subset lex cleanly and produce a **located** error if used — never wrong code.

## Memory & builtins
| Feature | Status |
|---|---|
| global load/store | ✅ |
| per-thread **local** arrays (`float tmp[4];`, register scratch) | ✅ **both tiers** — Tier-0: PTX `.local` per-thread arena; Tier-1 compiled: a private run of Cell slots (so no-barrier local-array kernels stay on the fast path). Constant + dynamic indexing. |
| **multi-dimensional** arrays (`float As[16][16]`, `As[ty][tx]`) | ✅ N-D declarations + N-D indexing flatten to row-major offsets, so textbook tiled kernels compile verbatim. Works for both `__shared__` and local arrays. |
| `__shared__` arrays + `__syncthreads()` | ✅ On the **Tier-1 compiled fiber executor** (fast) as well as the Tier-0 interpreter: each CUDA thread runs as a stackful fiber, and a per-block scheduler releases `__syncthreads()` once every thread arrives. Barriers anywhere (loops, ifs) work with no kernel transformation; `__shared__` is a block-wide buffer. Held bit-exact against the interpreter by `test_cuda_coop.cpp` (block reduction, tiled GEMM). ~30–200× faster than the interpreter. Portable to every host (`ucontext` on POSIX incl. macOS, the Win32 Fibers API on Windows). Scalar `__shared__` variables and launch-sized `extern __shared__` arrays run on the compiled tier too (`test_cuda_shared_atomics.cpp`); dynamic arrays that alias different element types, or hold structs/`__half`, run on the interpreter. |
| scalar `__shared__` variables (`__shared__ int flag;`) | ✅ a single block-wide cell (`.shared` symbol, `ld.shared`/`st.shared` on bare read/write), so a write by one thread is seen by the whole CTA — the flag/leader-election pattern used by single-pass grid reductions. Distinct scalars occupy distinct cells; compound assignment (`+=`) and `++`/`--` (prefix/postfix, via a shared read-modify-write) are supported. |
| **dynamic** shared memory — `extern __shared__ T s[];` | ✅ byte size comes from the launch (`LaunchConfig.sharedBytes`), not the source → `.extern .shared`; the interpreter sizes the per-CTA arena as static shared **+** the launch's dynamic bytes (which alias the region after the static area). Textbook launch-sized reductions/scans compile verbatim. |
| `threadIdx/blockIdx/blockDim/gridDim.{x,y,z}` | ✅ (full 3D) |
| **warp shuffle** — `__shfl_sync`, `__shfl_up_sync`, `__shfl_down_sync`, `__shfl_xor_sync` | ✅ Tier-0 interpreter (32-lane warp rendezvous; optional power-of-two `width`; `__shfl_xor_sync` follows PTX `shfl.bfly`: it reads lane `lane ^ (laneMask & 31)` when that lane is at or before the end of the caller's `width`-lane segment — so earlier segments are readable, as CUDA documents — and keeps the caller's value otherwise, on every tier). **32-bit and 64-bit** values: `double`/`long` shuffle as two `.b32` words (low/high) recombined — bit-exact (a `double` moves through an integer register, shuffling its raw IEEE-754 bits). Runs on the **compiled fiber tier** (per-warp rendezvous with a publish→snapshot buffer, matching the interpreter's width/subgroup/wrap rules) as well as Tier-0 — bit-exact, see `test_cuda_coop.cpp`. In lane-divergent code every tier (interpreter, compiled, SSA native and evaluator) groups the rendezvous by member mask: lanes parked under the same mask go together once every live lane that mask names has parked under it, so lanes of different branches never exchange values; see `test_cuda_warp_divergent.cpp`. |
| **warp vote** — `__ballot_sync`, `__any_sync`, `__all_sync` | ✅ Tier-0 interpreter. The predicate becomes a real `.pred` (`setp.ne`); a warp-wide rendezvous collects every active lane's bit into a ballot mask, then each lane reads its result (`ballot` = the masked lane bitmask; `any`/`all` = reductions over the membership mask). Runs on the **compiled fiber tier** and Tier-0, bit-exact. |
| **warp reduce** — `__reduce_{add,min,max,and,or,xor}_sync` | ✅ Tier-0 interpreter. Lowers to `redux.sync.<op>.<type>` (add/min/max honour the value's signedness → `s32`/`u32`; bitwise → `b32`); the warp rendezvous folds `value` over the lanes selected by the membership mask and delivers the result to every calling lane. Runs on the **compiled fiber tier** and Tier-0, bit-exact. |
| **warp match** — `__match_any_sync(mask, v)`, `__match_all_sync(mask, v, &pred)` (sm_70+) | ✅ Tier-0 interpreter. Lowers to `match.any.sync.b32`/`match.all.sync.b32` (32-bit key); the warp rendezvous snapshots every lane's key. `any` → each lane gets the bitmask of membership-mask lanes holding **its** key; `all` → the membership mask if every participating lane's key agrees (else 0), with `*pred` set to that all-agree flag. Runs on the **compiled fiber tier** (publish→snapshot per-warp compare; `&pred` as a local int or `&out[i]`) and Tier-0, bit-exact — see `test_cuda_coop.cpp`. |
| **warp sync** — `__syncwarp([mask])`, `__activemask()` | ✅ Tier-0 interpreter. `__syncwarp(mask)` → `bar.warp.sync`, a barrier among the live lanes `mask` names (lanes in other branches synchronize separately); `__activemask` → `activemask.b32`, the bitmask of the warp's non-exited lanes. Runs on the **compiled fiber tier** and Tier-0, bit-exact — the fiber scheduler resumes lanes in order, reproducing the interpreter's sequential live-lane mask. |
| **block barrier reductions** — `__syncthreads_count(pred)`, `__syncthreads_and(pred)`, `__syncthreads_or(pred)` | ✅ Tier-0 interpreter. A CTA-wide barrier fused with a reduction over the predicate: `__syncthreads_count` → `bar.red.popc.u32` (number of threads with a nonzero predicate); `__syncthreads_and`/`_or` → `bar.red.and`/`or.pred` (nonzero iff the predicate holds for **all** / **any** thread). The whole block rendezvouses, the parked threads' predicates are reduced, and the result is broadcast to every thread. Runs on the **compiled fiber tier** (the block-barrier release computes count/any/all) and Tier-0, bit-exact. |
| **memory fences** — `__threadfence_block()`, `__threadfence()`, `__threadfence_system()` | ✅ Lowered to PTX `membar.cta`/`membar.gl`/`membar.sys`. The interpreter issues a **real** CPU barrier (`std::atomic_thread_fence`): within a CTA the cooperative scheduler already orders a thread's memory ops, but the backend runs different CTAs on parallel host threads, so a device/system-scope fence does real work — it orders global writes a concurrently-scheduled block observes. This makes the canonical single-pass grid reduction (last block, chosen by an atomic counter, sums every block's fenced partial) correct, not merely accepted. |

## Intrinsics
`sqrt`, `rsqrt`, `fabs`, `abs` (int/float, width-preserving), `exp`/`__expf`,
`log`/`__logf`, `exp2`, `log2`, `tanh`, `sin`, `cos`, `floor`, `ceil`, `trunc`,
`rint`, `nearbyint`, `hypot`, `fmod`, `fdividef`, `copysign`, `__saturatef`,
`fmin`,
`fmax`, `min`, `max`, `fma`, `pow` — each in both the **f32** `…f`-suffixed
spelling and the **f64** (double) bare-C spelling (`sqrtf`↔`sqrt`, `fmaf`↔`fma`,
`tanhf`↔`tanh`, …), picked by the name. (`exp2`/`log2` map directly to PTX
`ex2.approx`/`lg2.approx`; `tanh` is a dedicated interpreter op — together they
cover activation kernels like tanh-GELU.)
On the interpreter tier the transcendentals use PTX approximate ops
(`sin.approx`, `ex2.approx`, …) evaluated at the operand's width; the compiled
tier uses libm.

`sincos(x, &s, &c)`, `sincosf`, `__sincosf` (and `sincospi`/`sincospif`, where `sinpi`/`cospi`
exist — the Metal tier) are rewritten by the parser into `{ T t = x; s = sin(t); c = cos(t); }`
(the argument evaluated once; a pointer that is not `&v` is written through), so every tier —
interpreter, compiled, SSA, Vulkan, Metal — runs them as its sin/cos (`test_cuda_sincos`; the
SSA tier takes the `&v` / `&a[i]` forms, other pointers keep the kernel on another tier).

**Extended math (built by composition, so both tiers support them):** `exp10`,
`log10`, `sinh`, `cosh`, `expm1`, `log1p` — each in the f32 (`…f`) and f64 spelling
— lowered via `ex2`/`lg2` (e.g. `sinh(x)=(e^x−e^−x)/2`, `log1p(x)=log2(1+x)·ln2`).

**Inverse trig / special (interpreter-tier — the interpreter computes these via
libm; no PTX approx op exists):** `atan`, `asin`, `acos`, `atan2`, `cbrt`, `erf`
(f32 and f64). Emitted as `<op>.approx.<ty>`; usable on the always-available Tier-0
interpreter (the compiled tier does not provide these).

**Explicit-rounding arithmetic:** `__fadd`/`__fsub`/`__fmul`/`__fdiv`,
`__fmaf`, `__frcp`, `__fsqrt`, `__frsqrt` (f32) and `__dadd`/`__dsub`/`__dmul`/
`__ddiv`, `__fma`, `__drcp`, `__dsqrt` (f64), each in the `_rn`/`_rz`/`_ru`/`_rd`
rounding-mode spellings. These name the rounding a plain operator would leave to
the compiler — e.g. `__fmul_rn(a,b)` then `__fadd_rn(_,c)` stays un-contracted,
while `__fmaf_rn(a,b,c)` forces a single-rounding fused multiply-add. Lowered to
the rounding-tagged PTX op (`add.rn.f32`, `fma.rn.f32`, `div.rn.f32`, …).
Each rounds as its name says, on the interpreter and in the host headers alike
(`test_cuda_rounded_arith` compares both with the host's rounding modes).

**Bit-reinterpret (type-punning):** `__float_as_int`/`__float_as_uint`,
`__int_as_float`/`__uint_as_float`, `__double_as_longlong`, `__longlong_as_double`
— copy the raw bits between a float and a same-width integer register (`mov.b32`/
`mov.b64`). Used for fast-math bit tricks and float atomics via `atomicCAS`. The
32-bit forms run on the interpreter, the compiled tier and the Vulkan GPU
tier (`OpBitcast`).

**Rounding-mode conversions (value casts):** `__A2B_{rn,rz,ru,rd}` between
`float`, `double`, `int`, `uint`, `ll` and `ull`: to integers PTX
`cvt.{rni,rzi,rpi,rmi}` (nearest-even / toward-zero / +∞ / −∞; NaN gives 0 and
values out of range saturate), to floating point `cvt.{rn,rz,rp,rm}`. Common in quantization / mixed-precision code.

**Bit intrinsics:** `__popc`/`__popcll` (population count), `__clz`/`__clzll`
(count leading zeros; `clz(0)` = bit width), `__brev`/`__brevll` (bit reversal,
width-preserving), and `__ffs`/`__ffsll` (1-indexed lowest set bit, `0` for a zero
operand). `popc`/`clz`/`brev` map to PTX `*.b{32,64}`; `ffs` is composed as
`clz(brev(x)) + 1` guarded for `x == 0`. All return a 32-bit `int` except `__brev`
(width-preserving). `__popc(__ballot_sync(mask, pred))` — the canonical count of
lanes whose predicate is set — works end to end.

## GPU execution (Vulkan)

`src/compiler/frontend/spirv_codegen.cpp` emits a SPIR-V 1.3 compute shader directly from the
AST, and `vulkan_kernel.cpp` runs it through the Vulkan loader opened at run time (no SDK, no
link dependency; `VGRE_VULKAN_DEVICE=<index|name>` picks a device, otherwise discrete >
integrated > virtual > CPU). Enabled with `VGRE_EXEC_BACKEND=vulkan`; every kernel also keeps
its CPU tier.

| Accepted on the GPU tier | Mapping |
|---|---|
| `int`, `unsigned`, `bool`, `float` scalars; `char` / `signed char` / `unsigned char` / `short` / `unsigned short` and `__half` (no `Int8`/`Int16`/`Float16` capability needed); `long long` / `unsigned long long` / `long` on every device (native with `shaderInt64`; as pairs of 32-bit words on Apple GPUs, on devices without it, or with `VGRE_VULKAN_INT64_EMULATION=1`); `double` where it has `shaderFloat64` | 32- and 64-bit integer / float SPIR-V types; C promotions and signedness select the opcodes (`OpSConvert`/`OpUConvert` widen by the source's signedness, a 64-bit `switch` selector is compared with each label at full width and switches on the matching label's 32-bit index, which Metal also accepts). Emulated 64-bit integers are `uvec2` (low, high word: the same bytes in buffers, push constants and shared memory) with add/subtract by carry, multiply from 16-bit partial products, shifts, comparisons, min/max/abs, float conversions in 32-bit arithmetic and division as a 64-step shift-and-subtract loop |
| pointer parameters `float*`, `int*`, `unsigned*`, `long long*`, `unsigned long long*`, `double*`, `char*`, `unsigned char*`, `short*`, `unsigned short*`, `__half*` | storage buffers; pointers into one allocation share a buffer at their element offsets, so aliasing behaves as on a GPU. Where the device imports host memory (`VK_EXT_external_memory_host`: integrated GPUs, lavapipe, MoltenVK where present) the allocation's own pages are the buffer — bound at the alignment boundary below it, the pointers' element offsets skipping the bytes in between — so nothing is copied; otherwise (or when those bytes are not whole elements of every pointer into it, or with `VGRE_VULKAN_HOST_IMPORT=0`) it is copied in and back — except for launches through the runtime, which on such devices (discrete GPUs) keep `cudaMalloc` allocations resident in device memory between launches, under CUDA's rule (see *GPU-resident memory* below). 8/16-bit and `__half` elements are packed 4 or 2 to a 32-bit word: a load shifts its field out and sign/zero-extends (or decodes the half), a store clears and sets its field with an `OpAtomicAnd`/`OpAtomicOr` pair so threads writing neighbouring elements of one word never lose each other's bytes |
| 8/16-bit and `__half` values in locals, per-thread and `__shared__` arrays, scalar parameters (1- and 2-byte push constants), `__device__` parameters and returns, casts | held in a 32-bit integer or a float: every store, cast, parameter and return wraps to the type's width (sign- or zero-extending) or rounds to half — round to nearest even, subnormals, overflow to infinity, quiet NaN — bit-exact with the CPU tiers' fp16 codec |
| `__float2half`/`__float2half_rn`, `__half2float`, `__hadd`/`__hsub`/`__hmul`/`__hdiv`/`__hfma`, `__hneg`, `__habs`, `__hmax`/`__hmin`, `__heq`/`__hne`/`__hlt`/`__hle`/`__hgt`/`__hge`, `hsqrt`, `hrsqrt`, `hrcp`, `hceil`, `hfloor`, `htrunc`, `hrint`, `hexp`, `hexp2`, `hexp10`, `hlog`, `hlog2`, `hlog10`, `hsin`, `hcos` | computed in float and rounded to half, as on the CPU tiers (`hexp(x)` = exp2(x·log2 e) etc.); the exactly rounded operations agree bit for bit, the float functions within one half ulp |
| scalar parameters | push constants (with the launch's `gridDim` and dispatch base) |
| `threadIdx`, `blockIdx`, `blockDim`, `gridDim`, `warpSize` | built-ins; grids beyond `maxComputeWorkGroupCount` run as several dispatches |
| locals, per-thread arrays, fixed-size `__shared__` arrays and scalars, `__syncthreads()`, `__threadfence()` | Function / Workgroup variables, `OpControlBarrier`, `OpMemoryBarrier` |
| `if`, `for`, `while`, `do`-`while`, `switch`, `break`, `continue`, `return`, `&&`, `\|\|`, `?:` | structured control flow (`OpSelectionMerge`, `OpLoopMerge`, `OpSwitch`) |
| integer `atomicAdd/Sub/Min/Max/And/Or/Xor/Exch/CAS` on buffers and shared memory, 32- and 64-bit, on every device | `OpAtomic*`; 64-bit ones with the `Int64Atomics` capability where the device has `shaderBufferInt64Atomics` (global) / `shaderSharedInt64Atomics` (`__shared__`). Without them — and wherever 64-bit integers are emulated as 32-bit pairs — an `atomicAdd`/`Sub`/`And`/`Or`/`Xor` statement on emulated integers is two 32-bit atomics (carry or borrow passed to the high word), and every other 64-bit atomic runs under a spin lock: a word of a lock buffer the launch supplies (hashed from the 64-bit word's index in global memory, from the workgroup for `__shared__`), taken by a compare-and-swap with acquire semantics and released with release semantics in the same loop iteration as it was won, attempted by one elected lane of a subgroup at a time (`OpGroupNonUniformElect`), so no lane spins against a lane of its own subgroup; the value is read and written inside as two 32-bit atomic words (or, natively in `__shared__`, as the whole element), so the returned old value is one snapshot. A kernel with both forms puts all of them under the lock |
| `atomicAdd` / `atomicExch` on `float` in global or `__shared__` memory (returning the old value); on `double` where the device has `shaderFloat64` (natively with the 64-bit atomics for that memory, else under the 64-bit spin lock) | on the bits: a buffer gets a 32- or 64-bit integer view (a second Aliased variable on the binding), and `__shared__` floats (and doubles) are stored as their bit patterns (loads and stores bitcast); exchange swaps the bits, add is an `OpAtomicCompareExchange` loop — no `VK_EXT_shader_atomic_float` needed |
| `__device__` helpers with scalar parameters | SPIR-V functions |
| pointer variables (`row = A + i*K`, `p += n`, `&p[i]`) | an element offset kept beside a fixed buffer or array |
| structs and CUDA vector types (`float4`, `int2`, `uint3`, `uchar4`, user structs) with integer, `float`, `double`, `long long`, 8/16-bit and `__half` members and padding — and of any size when every member is 8/16-bit or `__half` (`char2`, `uchar3`, `short3`): `T*` parameters, by-value parameters, locals, per-thread and `__shared__` arrays and scalars; `.`, `->`, `p[i].f`, `*p`, whole-struct copies (`a = b`, `p[i] = q[j]`, `= make_float4(…)`), `&p[i].f` (also as an atomic target), struct pointer locals stepped by whole structs, and pointer casts between `float*` and `float4*` (any view of the same 32-bit words) | a struct is a run of size/4 32-bit words in the same buffer or array: a 32-bit member is the word at its offset (a float member of integer storage is bitcast), a 64-bit member the two words at its offset (loads and stores split; atomics on one in a buffer go through the buffer's 64-bit view, which needs the pointer 8-byte aligned), an 8/16-bit or `__half` member a field of its word (stores by atomic and/or in global and `__shared__` memory, by read-modify-write in per-thread memory); by-value parameters are their raw push-constant words copied into a local. A struct whose size is not a multiple of 4 (only 8/16-bit members) is byte-addressed in a buffer — element i at byte i·sizeof, each member a field of the word holding it, the pointer aligned to the struct's alignment — and padded to whole words in per-thread and `__shared__` storage |
| float math (`sqrtf`, `expf`, `logf`, `sinf`, `powf`, `tanhf`, `fmaf`, `fminf`, `rsqrtf`, `floorf`, …, the `__expf`-style fast forms, `min`/`max`/`abs`, `__float2int_r*`) | GLSL.std.450 |
| `tex1Dfetch`, `tex1D`, `tex2D` / `tex2D<float>`, `tex3D` on a `cudaTextureObject_t` kernel parameter — float, half, 8/16/32-bit signed and unsigned texels (and a `float4` texture's first channel), clamp / wrap / mirror / border addressing, point, linear, cubic (Catmull-Rom) and anisotropic filtering, sRGB decoding, `double` texels where the device has `shaderFloat64`, normalized coordinates | the texture's texels are uploaded as a storage buffer and its descriptor passed in push constants at each launch; the shader repeats `TextureManager`'s sampling — address mode per axis, the border colour outside a border texture, element conversion, and the bilinear/trilinear blend at `coordinate − 0.5`, in double where the device has `shaderFloat64` (as `TextureManager`) and in float otherwise. Vector fetches (`float4 v = tex2D<float4>(t, x, y)`, `tex1D<…>`, `tex3D<…>`, into any float or int vector type) read each member from a texel channel as `TextureManager::tex*Chan`: 1D and 3D the nearest texel, 2D also bilinear (in float). Cubic filtering (tex1D, tex2D) sums the 4 / 16 Catmull-Rom taps with `TextureManager`'s weights in its evaluation order, anisotropic filtering (tex2D; tex1D treats it as cubic, tex3D as trilinear) averages `maxAnisotropy` (≤ 16) bilinear samples along each axis, sRGB decoding of 8/16-bit unsigned texels uses a float `pow`. A `double` texture on a device without `shaderFloat64` runs on the CPU |
| `tex1DLayered`, `tex2DLayered`, `texCubemap`, `texCubemapLayered`, `tex2DLod` / `tex2DLayeredLod` | as `TextureManager`: all layers are uploaded; the layer is clamped; a cube direction picks its face and face coordinates (a zero direction gives the border colour); layered and cubemap blends are in float, `tex2DLod` blends bilinearly in double where available. Their float divisions (`x / width`, `u / major axis`) are rounded to nearest as on the host — in double where the device has it, else by a two-product correction of the approximate Vulkan quotient. On a mipmapped texture a LOD fetch uploads the whole mip chain with its level offsets (and layer stride) and blends the LOD's two levels as `TextureManager` does. A texture's descriptor travels after its texels in the uploaded buffer (only its word index is a push constant), so a kernel may sample many textures |
| `surf2Dread<float>(s, x, y)` and `surf2Dwrite(v, s, x, y)` on a `cudaSurfaceObject_t` kernel parameter, every element type but `double` | the surface's memory is bound as a storage buffer — in place where host memory is imported (its first byte passed in push constants), else copied back when the kernel writes it — and its size and element type passed in push constants; elements convert as `TextureManager` (half rounds to nearest even, integers truncate), writes of sub-word elements by neighbouring threads use the atomic and/or pair, a read outside the surface gives 0 and a write there does nothing |
| device `printf` (integers of every width, `float`/`double`/`__half`, `char`, string literals for `%s`; returns the argument count) | each call reserves its words in a record buffer (1 MiB by default, `VGRE_VULKAN_PRINTF_BYTES`) with an atomic add and writes its call index and argument words; after the launch the host formats the records with the CPU tiers' formatter, in the order the device reserved them (one thread's lines in program order). Records that do not fit are dropped whole, as CUDA drops output past its FIFO. A pointer argument (`%p`) is rejected: on the GPU it is a buffer offset |
| `__float_as_int`/`__float_as_uint`/`__int_as_float`/`__uint_as_float`, `__double_as_longlong`/`__longlong_as_double` | `OpBitcast` |
| warp intrinsics: `__shfl_sync`/`_up`/`_down`/`_xor` (with sub-warp `width`; legacy `__shfl*` too), `__ballot_sync`, `__any_sync`, `__all_sync`, `__activemask`, `__syncwarp`, `__reduce_{add,min,max,and,or,xor}_sync`, `__match_any_sync`, `__match_all_sync` — on devices with 32-wide subgroups, and on any device when every call is in block-uniform control flow | `OpGroupNonUniform*` (ballot, shuffle, arithmetic reduce) with the CPU tiers' rules: an inactive or out-of-segment source lane gives the caller's own value; masks restrict ballots, votes, reductions (other lanes contribute the identity) and matches. 64-bit values shuffle as two 32-bit halves (no `shaderSubgroupExtendedTypes` needed) and match by their full 64-bit pattern. The subgroup size is requested as 32 through `VK_EXT_subgroup_size_control` where available, and a probe kernel checks once per block shape that subgroup lanes are the CUDA warp's lanes (thread 32·w + l) before such a kernel runs. Without 32-wide subgroups (lavapipe's are 8 wide; or when the probe finds the lanes are not CUDA warps for that block shape; or with `VGRE_VULKAN_WARP_EMULATION=1`) the intrinsics exchange values through a `__shared__` word per thread between two workgroup barriers, and lanes are the 32 consecutive linear thread ids — exchanged directly when an analysis shows every call (also inside `__device__` helpers) is reached by the whole block together; otherwise the kernel is emitted predicated — per-thread active/alive flags and per-loop break/continue flags, every warp call reached by the whole block with inactive lanes taking no part (their mask and operands read as 0), statements guarded by the active flag, and loops that run while any thread of the block still iterates (a shared flag between barriers) — so warp calls after a per-thread `return`, in per-lane branches, in loops with per-lane trip counts with `break`/`continue`, and in do-while loops run on such devices too, with CUDA's mask semantics (lanes rendezvous with the lanes naming the same mask) |

Pointer variables are supported as (buffer or array, element offset) pairs: `p = A + i*K`,
`&p[i]`, `p += n`, `++p`, `*(p + i)`, as long as a pointer keeps pointing into the same buffer.
Rejected with a reason (the kernel then runs on the CPU tiers): a pointer re-pointed at a
different buffer, pointer differences, structs with pointer or nested-struct members, structs whose size is not a multiple of 4 bytes but that have a 32/64-bit member, the address of an 8/16/64-bit struct member, atomics on `char` / `short` /
`__half` data (the CPU tiers have none either), float atomics on per-thread variables, dynamic `extern __shared__`, multi-dimensional
arrays, LOD fetches of mipmapped textures, 1D / 3D / layered surfaces, a texture handle that is not a kernel parameter, recursion, and (on devices without 32-wide subgroups, in divergent code) a
`__device__` helper with warp intrinsics that takes a pointer (the reason names the call and its line). A launch is also run on the CPU
when a pointer argument is not a VGRE allocation or is misaligned, or the block shape, shared
memory or parameters exceed the device's limits. Unsigned literals such as `0xffffffffu` are
`unsigned int` (32-bit) on this tier, as in C. Float literals with an `f` suffix are rounded
to float once, from their text, on every tier.

Exact-math mode and signed zeros: Mesa's shader compiler (seen on Intel's ANV and on lavapipe)
matches a float select between the constants −1.0 and ±0.0, or 1.0 and −0.0, by value and
rewrites it as ±(float)condition. That gives −0 where +0 is due, whether or not the kernel asks
for signed-zero preservation, and the constants reach the select through `?:`, `if`/`else` and
variables alike. In exact-math mode, a zero float literal (and an integer 0 used as a float) is
therefore read from a launch-header word that is always 0, not emitted as a constant. The
driver cannot see it as zero, so `x < 0.0f ? -1.0f : 0.0f` and its variants give the CPU
tiers' bits (`test_vulkan_backend`, eight forms over 262,144 inputs).

GPU-resident memory: on a device that cannot use host memory in place (a discrete GPU: no
`VK_EXT_external_memory_host`), kernels launched through the runtime keep their `cudaMalloc`
allocations in device-local memory between launches. They follow CUDA's rule: the host sees
device memory only through VGRE — `cudaMemcpy`/`cudaMemset` and their variants, CPU-tier
kernels, the cuBLAS/cuDNN/… libraries and the C API — which bring the GPU's results back first
and send host changes to the GPU before its next launch. A program that dereferences a
`cudaMalloc` pointer on the host (undefined on CUDA) reads stale data there; use managed memory
(never resident) or set `VGRE_VULKAN_RESIDENT=0`. A chain of launches uploads each input once
and downloads only what the program copies back (`test_vulkan_residency`, run with host import
off so every Vulkan device takes this path). Library calls whose operands are all pointer arguments
(cuBLAS, and cuDNN / cuSOLVER / cuFFT / cuRAND / legacy cuSPARSE calls of that shape) and
cuSPARSE's generic API (the arrays its matrix and vector descriptors refer to) and
`cublasLtMatmul` / `cublasLtMatrixTransform` (plus the bias / scale / amax / aux / output-scale pointers in its descriptor, and each pointer-array batch's array and matrices) and cuBLAS / cuSOLVER batched calls (each pointer array and what its entries point to) sync only
the allocations they use (other GPU-written data stays on the GPU), NCCL's collectives and
point-to-point calls sync each rank's own send and receive buffers (each rank's call syncs its
buffers before the communicator hands them to the other ranks, and a rank writes only its own), cuDNN dropout syncs its tensors, mask and `states` buffer, cuDNN's RNN calls their data,
weights, states and reserve space, multi-head attention its tensors, sequence lengths, weights and reserve space, its fused ops every pointer of their variant packs, `cufftXtExecDescriptor` the
data of its two descriptors (allocated by `cufftXtMalloc` as device memory), cuDNN's backend
API (`cudnnBackendExecute`) and graph execution every pointer their variant pack holds (data,
intermediates, workspace; descriptor and attribute calls sync nothing),
and a graph launch syncs per node,
when each node runs: what a graph does not touch stays on the GPU. Graph host-node and conditional
callbacks follow CUDA's rule (no `cudaMalloc` memory on the host). `cufftXtMemcpy` syncs its descriptor's data (and a plain pointer, if it is an allocation), by the
copy kind. Only library set-up calls (handle creation, `cufftXtMalloc`) still bring everything back
and re-upload it afterwards.

`test_vulkan_backend` compares every case
with the compiled tier (integers exactly, floats within Vulkan's precision) on an Intel Iris
Xe GPU and on lavapipe.

## GPU execution (Metal)

`src/compiler/frontend/msl_codegen.cpp` writes a kernel out as Metal Shading Language and
`metal_kernel.cpp` compiles it with the system's Metal compiler and runs it on the Mac's GPU
through the Objective-C runtime (Metal.framework opened at run time, nothing linked).
Enabled with `VGRE_EXEC_BACKEND=metal`; every kernel also keeps its CPU tier, which runs any
kernel or launch the Metal tier declines. The Metal subset:

- `bool`, `char`/`short`/`int`/`long long` (signed and unsigned), `float`, `__half`, `double`; pointers to
  them and to structs; user structs and CUDA vector types (`float4`, `int2`, …) with the front-end's
  layout, by-value struct parameters, `make_<vector>(…)`.
- All statements of the front-end (`if`/`for`/`while`/`do`/`switch`/`break`/`continue`/
  `return`), local arrays (multi-dimensional), pointer arithmetic, pointers into one
  allocation at any offset (aliasing as on a CUDA device), `__device__` helpers taking
  pointers to global, shared or per-thread memory (not recursive).
- `__shared__` scalars and arrays (multi-dimensional), `extern __shared__` arrays sized by the
  launch, `__syncthreads()`.
- `atomicAdd`/`Sub`/`Min`/`Max`/`And`/`Or`/`Xor`/`Exch`/`CAS`/`Inc`/`Dec` on 32-bit integers in
  global and shared memory, `atomicAdd`/`atomicExch` on floats (`_block` / `_system` variants too).
- 64-bit integer atomics (`atomicAdd`/`Sub`/`Min`/`Max`/`And`/`Or`/`Xor`/`Exch`/`CAS` on
  `long long` / `unsigned long long`, struct members included) in global and shared memory, on
  the value's two 32-bit words: a statement whose value is unused adds, subtracts, ands, ors or
  xors them as two 32-bit atomics (the carry or borrow passed to the high word); every other one
  runs under a spin lock (a word of a lock buffer the runtime binds, hashed from the address, or
  per threadgroup for shared memory) that one lane of a SIMD-group at a time takes and releases
  in a single loop iteration, so no lane waits on its own SIMD-group. Device-scope fences (MSL
  3.2) order the critical sections. A kernel with both kinds runs every one under the lock.
  Locked atomics on one address run one at a time. A launch that uses them runs in several
  command buffers, blocks of the grid at a time (8,192 threads first, then more or fewer by the
  time the last one took), so that threads contending for one address stay few and none reaches
  the GPU's command-buffer watchdog; a single block still can. Statements run as one.
- Warp intrinsics as SIMD-group functions: `__shfl_sync` / `_up` / `_down` / `_xor` (with a
  width), `__ballot_sync`, `__any_sync`, `__all_sync`, `__reduce_{add,min,max,and,or,xor}_sync`,
  `__syncwarp` (32-bit values; the device's SIMD-groups must be 32 wide, as Apple GPUs' are);
  `__activemask()` (the SIMD-group's lanes executing the call), `__match_any_sync` and
  `__match_all_sync` on 32-bit ints, floats (compared bit for bit) and 64-bit ints, over the
  lanes in the mask that execute the call (lanes of the mask that do not are left out, where
  CUDA would wait for them).
- Math with fast math off: `sqrtf`, `rsqrtf`, `expf`, `exp2f`, `exp10f`, `logf`, `log2f`,
  `log10f`, `powf`, trigonometric and hyperbolic functions and their inverses, `fmodf`, `fmaf`,
  `floorf`/`ceilf`/`roundf`/`truncf`/`rintf`, `fabsf`, `fminf`/`fmaxf`, `copysignf`, `fdimf`,
  `__fdividef`, `isnan`/`isinf`/`isfinite`/`signbit`, `min`/`max`/`abs`; `__popc`, `__clz`,
  `__ffs`, `__brev` (and `ll` forms), `__mulhi`/`__umulhi`/`__mul64hi`/`__umul64hi`, float/int bit
  reinterpretation.
- `__half` as on the CPU tiers: a binary16 value in memory, parameters, `__shared__` arrays and
  struct members; arithmetic and comparisons on its float value; every store, assignment
  (`+=`, `-=`, `*=`, `/=`, `++`, `--` too), cast, argument and return rounds to half by the CPU
  tiers' codec (round to nearest even, subnormals, overflow to infinity), written in MSL with
  integer operations so the bits do not depend on the GPU's own conversions; `__float2half`,
  `__half2float`, `__hadd`/`__hsub`/`__hmul`/`__hdiv`/`__hfma`/`__hneg`/`__habs`/`__hmax`/`__hmin`,
  the comparisons `__heq`…`__hge`, and `hsqrt`/`hrsqrt`/`hrcp`/`hceil`/`hfloor`/`htrunc`/`hrint`/
  `hexp`/`hexp2`/`hexp10`/`hlog`/`hlog2`/`hlog10`/`hsin`/`hcos` (computed in float with MSL's
  precise math, then rounded to half). Atomics on `__half` stay on the CPU tiers (which lack
  them too). A copied NaN keeps its payload on the GPU, as on CUDA; the CPU tiers quieten it.

- Device `printf` (in kernels and helpers) with `int`, `unsigned`, `char`/`short`/`bool`
  (promoted to `int`), `long long` / `unsigned long long`, `float`, `double`, `__half` and string-literal arguments,
  returning the argument count: each call appends a record to a buffer (1 MiB, CUDA's default
  FIFO size; `VGRE_METAL_PRINTF_BYTES` changes it) that the host formats after the launch with
  the CPU tiers' printf, in the order the GPU reserved the records; a record that does not fit
  is dropped whole, as CUDA drops output past its FIFO.

- Textures and surfaces on texture / surface object parameters passed straight to the fetch:
  `tex1Dfetch`, `tex1D`, `tex2D`, `tex3D`, vector fetches (`tex1D/2D/3D<float4>`, `<int4>`, …),
  `tex1DLayered`, `tex2DLayered`, `texCubemap`, `texCubemapLayered`, `tex2DLod` and
  `tex2DLayeredLod` (also on mipmapped textures: the mip chain is bound), `surf2Dread<float>`
  and `surf2Dwrite`, with every element type but `double`, every address mode, point / linear /
  cubic / anisotropic filtering, normalized coordinates and sRGB decoding — TextureManager's
  sampling written in MSL over buffers of texels (no Metal texture objects, so the results are
  the CPU tiers': point sampling exactly, filtered blends in float where the CPU tiers blend in
  double). A `double` texture or surface, and a mipmapped texture sampled both with and
  without a LOD, run on the CPU tiers.

- `double` in software (Apple GPUs have no 64-bit floating point): storage, parameters,
  `__shared__` arrays, struct members and locals of it, unsuffixed literals (so `x * 0.5` on a
  float computes in double, as C says), `+ - * /` and `sqrt`, `fma` correctly rounded to nearest
  even (subnormals, infinities and NaNs as IEEE 754), comparisons, `!`/`&&`/`||`/`?:`/conditions,
  compound assignments and `++`/`--` (also a double into a float, int or `__half` lvalue),
  conversions to and from every integer type (to one: toward zero, saturating, NaN -> 0, as the
  CPU tiers), float and `__half`, `floor`, `ceil`, `trunc`, `round`, `rint`, `fabs`, `fmin`,
  `fmax`, `copysign`, `fdim`, `min`/`max`/`abs`, `isnan`/`isinf`/`isfinite`/`signbit`,
  `__double_as_longlong`/`__longlong_as_double`, `atomicAdd`/`atomicExch` (under the 64-bit
  atomics' lock), `__shfl*_sync` (64-bit integers too) and `__match_any/all_sync`, and `printf`.
  Results are bit-exact with the CPU tiers' doubles; the arithmetic uses 32-bit integer
  operations only, so loops carrying doubles compile on Apple GPUs, at a cost of tens of
  instructions per operation (a divide or square root: a 63-step loop).
  The double transcendentals — `exp`, `exp2`, `exp10`, `expm1`, `log`, `log2`, `log10`,
  `log1p`, `pow`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`,
  `asinh`, `acosh`, `atanh`, `cbrt`, `rcbrt`, `rsqrt`, `hypot`, `fmod`, `remainder`, `erf`,
  `erfc`, `sinpi`, `cospi`, `lgamma`, `tgamma` — are fdlibm's (and 4.3BSD's `tgamma`)
  algorithms on that arithmetic (trigonometric arguments reduced exactly, Payne-Hanek above
  2^20·π/2): within 1 ulp of the correctly rounded result (2 for `sinh`, `tanh`, `acosh`,
  `erfc`, `rcbrt`; 3 for `tgamma`; 4 for `lgamma` outside (−23, −2.26), larger near its zeros
  there, as CUDA's), `fmod` and `remainder` exact — CUDA's own bounds are 1-10 ulps; `sincos` /
  `sincospi` as those (rewritten by the parser), float `sinpi`/`cospi` as MSL's.

Kernels with `printf` of a pointer or a struct stay on the CPU tiers.
Integer and double arithmetic results equal the CPU tiers'; double transcendentals are within
their ulp bounds; float results follow MSL's precise-math accuracy.

Resident memory: kernels launched through the runtime keep their `cudaMalloc` allocations in
shared-storage Metal buffers between launches, under the same CUDA rule as the Vulkan tier's
GPU-resident memory: a launch copies in only what the host changed since the GPU last held it,
and what the kernel writes stays in the buffer until `cudaMemcpy`/`cudaMemset`, a CPU-tier
kernel, a library call, a Vulkan-tier kernel or any other API entry needs it. Managed memory is
never resident; `VGRE_METAL_RESIDENT=0` copies every allocation in and out per launch instead.
Zero copy (the default; `VGRE_METAL_NO_COPY=0` turns it off): the GPU uses each allocation's own
pages as its buffer, so nothing is copied in or out at all, whether the allocation is kept
between launches or wrapped per launch (`test_metal_no_copy`). A GPU error after such a launch
wrote memory fails the launch with `cudaErrorLaunchFailure`, as on CUDA, rather than running
the kernel again on the CPU tier from inputs it may have changed.
On the macOS CI runner's GPU a chain of three launches makes 2 uploads and no download
(`test_metal_residency`).
`test_metal_backend` runs every case on the GPU and on the compiled tier (or a host reference
for functions no CPU tier offers) and compares them — integers exactly, floats within MSL's
precision — on the macOS CI runner's Apple GPU; elsewhere it checks the translation.

## Worked example: FlashAttention

These pieces compose. `tests/compiler/test_cuda_flash_attention.cpp` compiles a
real **flash-attention** kernel — `__shared__` K/V tiles + `__syncthreads()`
cooperative loading, a per-thread local `acc[D]` accumulator, the online-softmax
running-max/running-sum rescale (no N² score matrix), and `expf`/`fmaxf` — with
**no LLVM**, runs it on the Tier-0 interpreter, and matches a CPU
softmax-attention reference to ~5e-8 (float rounding). The canonical transformer
workload runs on the from-scratch front-end.

## Out of scope for the function-template model (falls back to JIT when available)
- **nested template arguments** `foo<bar<int>>` — a type argument that is itself a
  template-id (`bar<int>`) requires **class templates**, which the from-scratch
  front-end does not implement: it targets **function** templates on `__device__`
  helpers (deduced / explicit / non-type / chained / pointer — all supported, see the
  helper-functions row), the common CUDA kernel pattern. Kernels that lean on nested
  *class* templates (CUB / Cooperative Groups / Thrust) use VGRE's fallback headers
  (`cub_fallback.h`, `cooperative_groups.h`) or the LLVM/Clang path. With legacy warp
  intrinsics now supported, there is **no remaining gap within the function-template
  model** — the CUDA-C *language* subset is at its practical ceiling; what is left of
  "CUDA coverage" is the hardware-bound *runtime-API* functions (real PMU counters,
  SASS, physical GPUDirect), documented in `missingFeatures.md`.

*(No longer here — now supported on the from-scratch tiers: the **legacy (pre-CUDA-9)
warp intrinsics without a mask** — `__shfl`/`__shfl_up`/`__shfl_down`/`__shfl_xor`/
`__ballot`/`__any`/`__all` — which the parser desugars to their `_sync` forms with an
implicit full-warp mask (0xffffffff), so all three backends run them (the whole `_sync`
surface — `__shfl_*_sync`, `__ballot_sync`/`__any_sync`/`__all_sync`, `__reduce_*_sync`,
`__match_*_sync`, `__activemask`, incl. 64-bit `__shfl_*_sync` of `double`/`long` — was
already supported); **recursion** in `__device__` helpers incl. **mutual recursion** via
function prototypes/forward declarations (Tier-1 compiled); the full **texture/surface**
surface — vector fetches `texND<float4>`, `tex2DLod`, layered/cubemap/cubemap-array/
layered-LOD sampling; and PTX `mul.hi.64`.)*

Grow this set test-first: add a kernel test under `tests/compiler/`, implement it
in `src/compiler/frontend/{parser,codegen}.cpp` **and** the compiled tier
(`compiled_kernel.cpp`), and verify both tiers against a reference.

## Test status of the two builds (2026-10-02)

The latest hosted run [37042616142](https://github.com/etienne0114/vgre/actions/runs/37042616142)
passed Linux with LLVM, the dedicated Linux LLVM-free build, macOS ARM64, and Windows x86-64.
The Linux LLVM-free lane builds with `VGRE_ENABLE_JIT=OFF` and `VGRE_ENABLE_OPENMP=OFF`.

| Build | Result |
|---|---|
| `-DVGRE_ENABLE_JIT=ON` (default) | Full Linux CTest suite passed in the latest hosted run, exercising LLVM JIT and the from-scratch backends. |
| **bare: `-DVGRE_ENABLE_JIT=OFF -DVGRE_ENABLE_OPENMP=OFF`** | The dedicated LLVM-free Linux CTest lane passed, exercising the from-scratch stack without LLVM or OpenMP. |
| macOS ARM64 and Windows x86-64 | Full platform CTest jobs passed in the same hosted run. |

The whole engine kernel path is routed through the from-scratch backends when
LLVM is absent (`RuntimeEngine::registerKernel`/`launchKernel` +
`runtime_engine_backend.cpp`), through a **single unified kernel registry** — the
no-LLVM C-ABI (`vgre_register_kernel`/`vgre_launch_kernel`) registers with the
engine rather than a side store — so **`cudaLaunchKernel`, the C++ engine API,
UVM, stream concurrency, capture-based CUDA graphs, AND C-API graphs
(`GraphCAPIIntegration`) all execute correctly with no LLVM**.

The tests **excluded** from the no-LLVM build (guarded on `VGRE_ENABLE_JIT` in
`tests/CMakeLists.txt`) genuinely require the JIT and fall into two groups:

1. **LLVM-only machinery** — bitcode modules (`LLVMBitcodeModuleDirect`), Clang
   AST analysis (`ClangEnhanced`, `KernelParserEnhanced`, `VectorizationHints`,
   `FLOPCounting`), IR-level kernel fusion (`KernelFusionIntegration`), FLOP/
   profiling export (`NsightExport`), and the JIT warp/device intrinsics
   (`WarpShuffleJIT`, `DeviceIntrinsics`, `DeviceCurand`, `wgmma`, `tensorcore`,
   `ptx_translate`, `warp_shuffle`, `cluster_exec`, `block_threads_toggle`).
2. **Interpreter-incompatible** — cooperative groups with grid-wide sync
   (`CooperativeGroupsPartition`, `MultiDeviceCooperativeComprehensive`): the
   sequential interpreter cannot provide a resident-grid barrier.

(`struct` kernel params, `__device__` helpers, per-thread local arrays, and a
full **flash-attention** kernel are now supported on the from-scratch front-end;
the dual-registry split is fixed — both graph paths work with no LLVM.)
