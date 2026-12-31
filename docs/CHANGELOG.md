# VGRE Changelog

Chronological record of notable changes. The current state of the project is in
[`PROJECT_STATUS.md`](PROJECT_STATUS.md); open work is in
[`missingFeatures.md`](missingFeatures.md). Commit-level detail is in the git history.

## 2026-12-31 — Virtual memory management, multicast and packed halves

`cuMemMap` gave addresses nothing could use: no copy or fill took them, and two mappings of one
allocation did not share its bytes. Checked by `VirtualMemory` on two virtual devices and by
`PtxModuleExec`, whose packed-half kernel follows what NVIDIA's `ptxas` makes of it.

- **Virtual memory.** Physical memory is an object of the operating system that every mapping
  shows, so aliases share their bytes. The calls take NVIDIA's structs, with 2 MiB granularity.
  A mapping has no access until `cuMemSetAccess` gives it; copies respect that and run on
  from one mapping into the next. Memory stays until its last handle and mapping are gone, and
  counts against the device.
- **Sharing.** `cuMemExportToShareableHandle` gives a file descriptor (a `HANDLE` on Windows) that
  another process can import.
- **Multicast objects** (`cuMulticast*`) and the PTX instructions `multimem.ld_reduce`, `.st` and
  `.red`.
- **Copies between devices** failed with an invalid-value error: `cudaMemcpy` device to device, in
  the default direction, and `cudaMemcpyPeer`. They work, with or without peer access.
- **PTX.** `f16x2` and `bf16x2` arithmetic ran as 64-bit integer arithmetic, and `setp` compared
  the pairs as integers. Both work on halves now, as do `cvt` into a pair and `cvt.relu`. A type
  the interpreter does not know is an error; it was read as another type.
- **Exit.** With `VGRE_IPC_MODE=OFF` a program could abort when it ended on macOS: the engine's exit
  handler shut down an `IPCManager` that was already destroyed.
- Not supported, and reported so: tile pools, RDMA handles, hardware decompression, export of
  multicast objects, `cuMemGetHandleForAddressRange`.

## 2026-12-31 — Every call in its place on its stream

Library calls overtook the work queued on their stream, and the null stream synchronized with
nothing. Both could compute with old data. Checked by `StreamOrder`; `ApiHostAccessHooks` now also
fails on a library function that works on device memory without taking its turn.

- **Null stream.** Its work follows all earlier work of the other streams and they follow its work,
  except streams made with `cudaStreamNonBlocking`. `cudaMemcpy`, `cudaMemset` and the pitched
  copies and fills take their place there, and `cudaFree` waits for the device. During a capture
  they give `cudaErrorStreamCaptureImplicit`, as every use of the null stream does.
- **Libraries.** cuBLAS (its first interface included), cuBLASLt, cuDNN, cuFFT, cuRAND, cuSOLVER,
  cuSPARSE and NCCL compute after the work queued on their stream.
- **Library calls in a capture** become nodes (`include/vgre/api/library_call.h`). A node keeps
  copies of the handle, the descriptors and the numbers behind host pointers, so the program may
  change or destroy them afterwards. A call that writes a result into the program's memory cannot be
  captured: it fails and invalidates the capture. The same holds for cuSPARSE's SpGEMM, cuSolverRF,
  cuSolverMG, cuDNN's algorithm searches, `curandGenerateSeeds`, cufftXt's multi-GPU transforms and
  NCCL groups.
- **Asynchronous copies** return before they are done. They always waited. A copy out of pageable
  memory takes the bytes first; one into pageable memory still waits.
- `cudaMemcpyPeerAsync` and the batch copy can be captured, and the batch no longer reads the
  caller's arrays after the call returned.
- An unknown copy direction gives `cudaErrorInvalidMemcpyDirection` everywhere.
- New calls: `curandSetStream`, `cudaMallocHost`.

## 2026-12-31 — Graphs and stream capture as CUDA defines them

The graph calls of the runtime and driver APIs take NVIDIA's structs, argument order and numbers
(the signatures of CUDA 13, with the `_v2` names CUDA 12 programs call), and one graph manager is
behind both. Checked by `CudaGraphApi`, on the PTX interpreter and each CPU tier.

- **Nodes.** Every type: kernels (parameter arrays and `extra` blocks), 1-D to 3-D and array
  copies, fills, host functions, child graphs (copied or moved), events, external semaphores,
  allocations and frees, batches of memory operations and conditional nodes (`if`/`else`, `while`,
  `switch`). Each can be asked for its parameters and changed, in the graph or in an executable one.
- **Conditions.** `cudaGraphSetConditional` works in PTX and in kernels compiled from source.
- **Memory of graphs.** Allocations keep their address over launches; `cudaMallocAsync` and
  `cudaFreeAsync` on a capturing stream become nodes; freeing outside the graph, automatic frees,
  the memory attributes and `cudaDeviceGraphMemTrim` follow CUDA's rules.
- **Capture** spreads over streams through events and has to be joined again; the errors 900 to 908
  are CUDA's. A call that cannot be captured (a synchronization, a query, the launch of a graph)
  fails and invalidates the capture. Fills, pitched copies, `cuStreamWaitValue`, `WriteValue` and
  semaphores are captured; they were refused or ran at once.
- **Updates.** `cudaGraphExecUpdate` compares the topology first and changes everything or nothing.
- **Edges** can carry port data, and queries that would lose it say so. An edge that closes a cycle
  is refused when it is added; before, instantiation failed later.
- **User objects** are counted references that graphs, clones and executable graphs hold.
- **External semaphores** are real: event descriptors and DRM sync objects (binary and timeline) on
  Linux, events and Direct3D fences on Windows; not supported on macOS. They run in stream order.
- Streams have attributes, and `cudaStreamCopyAttributes` copies them.
- Calls NVIDIA does not have, such as `cudaGraphAddConditionalNode` and
  `cudaExternalSemaphoreGetSignalNodeParams`, are gone.
- **Fixed on the way:** opening an interprocess event from another process on Windows.
- **Process exit.** The texture manager, the kernel cache, the credit ledger, the adaptive engine and
  the parser's cache are no longer destroyed while worker threads or the exit handler can still use
  them. A test on the macOS runner aborted at exit with a destroyed mutex; it did not reproduce on
  Linux, so whether this was its cause is for the macOS runs to show.

## 2026-12-31 — Contexts, memory pools, IPC and stock PyTorch on the driver API

An unmodified PyTorch 2.11 (`+cu130`, `LD_PRELOAD` of `libvgre_cudart.so`, also as `libcuda.so.1`)
now finds the device and does its copies, streams, events, allocator, matrix products,
convolutions and FFTs through VGRE. Its own kernels do not run: the wheel holds GPU machine code
only, no PTX, and a launch returns CUDA's "no kernel image is available". See `missingFeatures.md`,
2.10. Checked by `CudartDeviceProperties`, which starts itself again as the second process.

- **Errors.** A failing runtime call is what `cudaGetLastError` reports until it is asked, whatever
  succeeds in between. Most failures were not recorded, and a successful call cleared the record.
- **Contexts** are objects with a stack per thread: `cuCtxCreate_v2/_v3/_v4`, push, pop, set, attach,
  flags, limits and the primary context's calls. Destroying one frees its memory. There was one
  global handle.
- **Memory pools.** `cudaMallocAsync` and `cudaFreeAsync` are ordered by the stream: a freed block
  serves its own stream at once and another when the free is reached. They called `malloc` and
  `free`. Every pool call of both APIs, with NVIDIA's structs and attribute numbers (they were
  VGRE's own), maximum size, release threshold, access, and export to other processes (POSIX).
- **IPC.** A handle opens the same pages in the other process; it held the name of a copy.
  Interprocess events are shared as well. Memory handles are not supported on Windows.
- **Fills.** `cudaMemset2D/3D` and `cuMemsetD*`, with `D2D` and `Async`, check their bounds, overflow
  included, and keep the GPU's copy coherent; they wrote whatever they were given.
- **Events.** One never recorded is complete; elapsed time without timing is an error.
- **Streams.** `cuStreamWaitValue`, `WriteValue` and `BatchMemOp` take their turn in the stream.
  Priorities follow CUDA: 0 is the least urgent, -2 the most, others are clamped. They were reversed.
- **Device properties** have the layout of CUDA 12 (`_v2`) and 13; attributes are answered for what
  VGRE does. The API version reported is 13.0.
- **Symbols.** `cuPointerGetAttribute(s)`, `cuMemGetAddressRange`, the `_v2` names of memory, copy,
  stream, event and context calls, `cudaGetDriverEntryPoint(ByVersion)`, and all of cuDNN are in
  `libvgre_cudart`.
- `ApiHostAccessHooks` skipped definitions written as `extern "C" type name(...)` on one line.

## 2026-12-31 — Arrays, textures, surfaces and shared memory on NVIDIA's structs

Checked with a program compiled by clang against NVIDIA's headers (every texture and surface
kind) and by `TextureViewAdvanced`, `test_texture_driver_api`, `MallocArray` and `Memcpy3D`.

- **Structs.** `cudaResourceDesc`, `cudaTextureDesc`, the channel format kinds, `CUDA_RESOURCE_DESC`,
  `CUDA_TEXTURE_DESC` and the `CU_AD_FORMAT_*` values had layouts and numbers of VGRE's own: a
  compiled program's texture object read the wrong memory. They are NVIDIA's now.
- **Arrays** are created with their flags and report their format, extent and flags as created. A
  mip level is an array over its mipmapped array's bytes, and a texture object keeps its array's
  bytes and its own sampling state. New: `cudaMemcpyArrayToArray`, `cudaMemcpy2DArrayToArray`,
  `cudaMemcpy3DPeer(Async)`, `cudaGetChannelDesc`, `cudaCreateChannelDesc`, `cudaArrayGetPlane`,
  and in the driver API `cuArray*`, `cuMipmappedArray*`, the `HtoA`, `AtoH`, `DtoA`, `AtoD` and
  `AtoA` copies, `cuMemcpy3DPeer(Async)`, `cuMemcpy2DUnaligned` and the queries of objects.
- **Copies.** Every 2-D, 3-D and array copy of both APIs is one bounds-checked operation
  (`core::PitchedCopy`). `cudaMemcpy3D` ignored the positions in an array and assumed slices as
  tall as the copy; the driver's copies ignored arrays. Asynchronous ones keep their place in the
  stream, and on a capturing stream they become graph nodes; 3-D and array copies ran at once.
  `cudaMemcpyDefault` is accepted.
- **Sampling.** Reads as normalized floats, an address mode per dimension, a border colour per
  channel, pitch-linear memory, the mip filter, bias and clamp, views of layers and levels,
  `tex2Dgather` of layered textures and cubemaps, surfaces over layered and 3-D arrays, and
  filtering of 1-D layered textures (on every tier). The GPU tiers leave textures with mixed
  modes to the CPU tiers.
- **Texture and surface references.** `cuModuleGetTexRef` and `cuModuleGetSurfRef` return the
  reference a module declares (they made one up for any name), and its kernels sample what is
  bound to it.
- **External memory.** An import maps the shared file descriptor or Win32 handle; it ignored it and
  allocated fresh memory, so nothing was shared. Buffers and mipmapped arrays are the shared
  bytes, in both APIs. An offset near 2^64 passed the bounds check.
- **Page-locked host memory** is a device address in every copy and fill, as `cudaHostRegister` and
  `cudaHostAlloc` promise; copies refused it. Registering a range twice, unregistering one that is
  not registered and freeing a pointer `cudaHostAlloc` did not return are errors, and unregistering
  unlocks the pages. `cuMemHostGetFlags` is new.
- **`cudaPointerGetAttributes`** wrote 4 bytes past CUDA 12's struct, over the caller's stack. It
  finds memory of every device and pointers inside registered ranges, and reports ordinary host
  memory as unregistered, as CUDA 11 and later do; programs took all host memory for pinned.
- `cudaMemset` checked its length against the whole allocation, not what follows the pointer.
- `CrossPlatformNetworking` binds free ports; it failed when a runner used port 7778.
- `test_driver_api_enhanced` was not part of the build; it is now.

## 2026-12-30 — Programs built by CUDA compilers: fat binaries, launches, PTX

Checked with programs compiled by clang's CUDA front-end against VGRE's `libcudart`, among them
NVIDIA's own Thrust and CUB (sort, scan, reduce, select, run-length and more), and with the
fat binaries inside NVIDIA's shipped libraries.

- **Fat binaries.** The entry layout was wrong (kind 1 is PTX and 2 a cubin, not the reverse), so
  no fat binary written by nvcc loaded. The layout is now the real one, LZ4 and Zstandard entries
  are decoded (`src/common/decompress.cpp`), and the PTX of the newest architecture is used.
- **Launches.** `__cudaRegisterFatBinary`, `__cudaRegisterFunction`, `__cudaRegisterVar`,
  `cudaLaunchKernel` and the `_ptsz` variants a compiled program calls work together; kernels of
  one name in two modules stay apart; `__device__` and `__constant__` variables are one memory
  for the kernel and the host, with their initial values.
- **PTX interpreter** rewritten: a kernel is decoded once into a compact program, and what it
  cannot run is refused by name when the kernel is prepared. New: functions with calls, recursion and calls
  through pointers, `brx.idx`, module variables with addresses in their initial values, nested
  scopes, `mov` of register pairs, the video (SIMD-in-a-word) instructions, sign extension of
  narrow loads into wide registers, `vprintf`, `malloc`/`free`, `__assertfail`. A bad address, a
  trap or a failed assertion ends the launch with an error that names the instruction; under gdb
  it is a SIGSEGV stop.
- **Modules.** `cuModuleLoadData` reads an image's size from its own header (it copied up to 8 MB
  past the image), and tells apart an invalid image (200), invalid PTX (218) and machine code
  only (209, at the load). `cuModuleLoad` takes PTX, cubin and fat binary files.
  `cuModuleLoadDataEx` and `cuLink*` fill the JIT log and wall-time options. An unknown kernel or
  variable is `CUDA_ERROR_NOT_FOUND`. `cuLaunchKernel` takes its parameters as one buffer
  (`extra`) too. `cuModuleGetGlobal_v2` is exported.
- **Linking.** `cuLinkComplete` links PTX as a linker does: `.extern` meets its definition, one of
  several `.weak` definitions is kept, module-local names that clash are renamed, and a symbol
  defined twice is an error. Host objects and archives are searched for all their fat binaries.
- **Errors.** Every CUDA error code of both APIs has its number, name and text.
- **Attributes.** `cudaFuncGetAttributes` and `cuFuncGetAttribute` report the kernel's own values
  (CUB picks its algorithms by them); `cudaFuncSetAttribute` and `cuFuncSetAttribute` keep what is set.
- **Streams.** The reserved handles `cudaStreamLegacy` and `cudaStreamPerThread` are accepted, and
  each host thread has its own per-thread stream.
- **Source front-ends.** Directed rounding (`_rz`, `_ru`, `_rd`) and every `__A2B_r{n,z,u,d}`
  conversion round as named; `__byte_perm` ignores the selector's top bit; a conditional between
  double-valued calls stays double; NaN comparisons.
- **Vector texture fetches** (`tex1D<float4>` …) filter in one and three dimensions too (they took
  the nearest texel), read every channel of half, 8-bit and 16-bit textures, and give 0 for a
  channel the texture does not have, on the CPU, Vulkan and Metal tiers alike.
- The ELF reader checks every offset against the image's size.
- `test_cudnn_rnn` read past its own weights (one bias where cuDNN's default is two).

## 2026-12-30 — Streams wait for as long as the work takes

- `cudaStreamSynchronize` returned success after 5 seconds, and `cudaDeviceSynchronize` after 30,
  with the kernel still running. Both now wait for the work, on the stream's own lock (its state
  was read without one).
- An asynchronous copy queued behind more than 5 seconds of work was made at once, out of order,
  and a second time when its turn came. It keeps its place now.
- `cudaStreamWaitEvent` let its stream go on after 5 seconds, and `cudaEventSynchronize` failed. The
  wait is for the event's recording at the time of the call, so the event can be recorded again
  or destroyed. `VGRE_EVENT_TIMEOUT_MS` is gone.
- Tasks waiting for events cannot use up the worker threads: a spare thread takes a waiting
  worker's place (`Scheduler::blockOn`).
- A stream callback that waits for its own stream gets `cudaErrorNotPermitted` at once.
- With several virtual devices, asynchronous copies, events and callbacks went to device 0's
  queue, unordered with the kernels of the same stream on another device. They use the stream's.
- A process using the runtime took up to 5 seconds to exit: shutdown waited for the cluster's
  worker announcer without waking it, and for the CPU measurement made at start-up. It now
  takes about half a second.
- Idle workers woke 100 times a second each; they wake 10 times a second and still see work
  queued on another worker at once.
- `VGRE_DEFAULT_MEMORY_GB` and `VGRE_MAX_MEMORY_GB` set the memory of the virtual devices; both
  were read and then ignored.
- `test_stream_wait_event` covers the waits; `test_scheduler` and a stress test ran under
  ThreadSanitizer.

## 2026-12-30 — cuDNN on NVIDIA's API

- `include/vgre/api/cudnn_shim.h` is generated from NVIDIA's headers (`tools/extract_cudnn_interface.py`
  → `cudnn_interface.json` → `gen_cudnn_header.py`), with every enum on its value.
  `tools/check_library_abi.py cudnn`: 220 of 220 functions of cuDNN 9.19 match (14 differed and
  74 were missing). The RNN calls that cuDNN 9 removed stay, on their cuDNN 8 signatures.
- New or rewritten: multi-head attention and sequence data, RNNs (every cell, direction, bias
  mode, layout, projection and peephole, with weight parameters and temporary space), fused ops,
  LRN and divisive normalization (its parameters came from environment variables), the
  normalization and spatial-transformer calls, tensor transforms, im2col, filter reordering,
  convolution with bias and activation, algorithm lists, error strings, callbacks.
- The backend graph API is one graph engine: attributes, finalization checks, plans, kernel
  caches and device properties as JSON, ragged and vectorized tensors, shape overrides, and
  graphs captured into or added to a CUDA graph (which owns what its host nodes refer to).
- NVIDIA's `cudnn_frontend` 1.13, compiled unchanged against the real headers, runs on it:
  convolution, layer and batch normalization, attention and softmax graphs, also after
  serialization. It found two mistakes, now fixed: a null array in `cudnnBackendGetAttribute`
  asks for the count whatever count is requested, and a plan made from an engine
  configuration needs no handle.
- Pooling is one implementation for 1-d, 2-d and 3-d. The 2-d backward pass divided by the
  elements inside the tensor for `AVERAGE_COUNT_INCLUDE_PADDING` too; 8-bit integers were scaled
  by `alpha` and ignored `beta`; `INT8x4` read a quarter of its data; NaN handling was ignored.
- Softmax with `beta` 0 read its destination, so uninitialized memory there could turn into NaN.
- `cudnnSetCallback` could deadlock when the callback was called for the call itself.
- A process that loads both `libvgre` and `libvgre_cudart`, as an application using cuDNN and the
  CUDA runtime does, crashed at exit: three variables were built and destroyed by each library.
  `test_cudnn_with_cudart` runs cuDNN on the runtime's memory, stream and graphs.
- `tools/check_library_abi.py` reads the declarations it needs one at a time: about 220 MB
  and 7 seconds for cuDNN, where it kept whole syntax trees before (over 6 GB of memory and 63 GB of
  cache files).

## 2026-12-30 — Metal tier: launches with locked 64-bit atomics run in several command buffers

- `hot64` (32,768 threads adding, exchanging and compare-and-swapping one word) ran past the CI
  GPU's command-buffer watchdog in some runs: a compare-and-swap loop succeeds only if no other
  SIMD-group changed the word since it was read, so its lock acquisitions grow faster than the
  threads. A kernel that uses the lock buffer now runs blocks of the grid at a time
  (`mslNextBatch`), 8,192 threads first, then twice as many after a command buffer under 20 ms
  and half after one over 200 ms; `blockIdx` and `gridDim` are the whole launch's.

## 2026-12-30 — NCCL on NVIDIA's API, across processes; the cluster's collectives rewritten

- `include/nccl.h` is NCCL 2.28's interface, and every function works on it: all data types
  (FP8 to double, bfloat16 included), sum / product / max / min / average and the user-defined
  pre-multiplied sum with a host or device scalar, the collectives, all-to-all / gather /
  scatter, send / receive, groups with simulation, non-blocking communicators with
  `ncclCommGetAsyncError`, split, shrink, revoke, abort, memory and window registration,
  `ncclGetLastError(comm)` (it took no argument before), and the `pnccl` profiling names.
  Ranks that call different operations, counts or types all get `ncclInvalidUsage`; a rank that
  never joins ends the creation with `ncclSystemError` after `VGRE_NCCL_INIT_TIMEOUT` seconds
  (default 600, 0 waits for ever).
- Ranks of one communicator may be in different processes joined by VGRE's TCP cluster: every
  call above works across them. A process that ends, or an abort, gives the others
  `ncclRemoteError` at once instead of a hang. The data goes over TCP (encrypted if the cluster
  is); NCCL does not use RDMA.
- The cluster's own all-reduce and barrier never worked between real nodes. They are rewritten
  (`collective_ops_manager.cpp` and `collective_ops_node.cpp`) on a new `COLLECTIVE_PART` packet: eight data types, data of any
  size in chunks, mismatched calls and time-outs reported on both sides, a node that leaves
  noticed by the next server turn. A worker sends from its own thread and without Nagle's delay
  (about 45 ms per small operation before).
- Several workers on one machine can join one master: a second connection from an address was
  taken for a duplicate and refused. Only both ends dialling each other is one now.
- Shared-memory segments of local workers and `cudaIpc*` handles carry the process id (two
  processes on one machine could get the same segment) and are removed when closed (they stayed
  in `/dev/shm`). Exporting an allocation twice gives the same handle, as CUDA does.
- Starting the runtime no longer restarts a cluster the application has already started.
  `addMeshPeer` took two locks in the opposite order to the server loop.
- `test_nccl_api` (2298 checks against independent references), `test_nccl_cluster` (two
  processes of two ranks each, about 3900 checks) and `test_collective_ops_manager` (a master
  and one or two workers, encrypted and plain). Mutation tests: 43 of 48 mutants of the
  in-process engine and 42 of 47 of the cross-process code caught; the rest do not change a result.

## 2026-12-29 — cuSPARSE on NVIDIA's ABI: all 460 functions of cusparse.h

- The shim had 95 functions, several on signatures of its own (generic `SpMV` / `SpVV` / `Axpby` /
  `Gather` / `Scatter` / `Rot` read an unrelated argument, `CreateBsr` wrote a 64-bit handle into an
  `int`), and functions CUDA 12 removed (`csrmv`, `csrmm`, `axpyi`, `CreateEll`) or never had
  (`SpMV_bsr`, `SpMM_batched`). `include/vgre/api/cusparse_shim.h` is now generated
  (`tools/extract_cusparse_interface.py` → `tools/cusparse_interface.json` →
  `tools/gen_cusparse_header.py`) with NVIDIA's enums and values, and all 460 functions are defined
  on NVIDIA's signatures (`tools/check_library_abi.py cusparse`: 460 of 460).
- Generic API (`cusparse_descr.cpp`, `cusparse_generic.cpp`): vector and matrix descriptors for
  COO / CSR / CSC / BSR / Blocked-ELL / Sliced-ELL with 32- and 64-bit indices and batches;
  `Axpby`, `Gather`, `Scatter`, `Rot`, `SpVV`, `SpMV`, `SpMM` (row and column order, batched),
  `SpSV` / `SpSM` with `UpdateMatrix`, `SDDMM`, `SpGEMM` (every algorithm, size queries and the
  insufficient-buffer status) and `SpGEMMreuse`, sparse ↔ dense, `Csr2cscEx2`, each on the
  documented type combinations (half, bfloat16, int8 inputs). `SpMMOp` needs NVVM LTO-IR, which
  VGRE cannot run: its calls return `CUSPARSE_STATUS_NOT_SUPPORTED`.
- Legacy API (`cusparse_legacy.cpp`, 323 wrappers generated by `tools/gen_cusparse_legacy.py` onto
  the templates of `cusparse_legacy.h`): BSR products (`bsrmv`, `bsrxmv`, `bsrmm`, `gemvi`), the
  `bsrsv2` / `bsrsm2` triangular solves with their structural and numerical zero pivots,
  `csric02` / `csrilu02` / `bsric02` / `bsrilu02` with boosting, `gtsv2` (partial pivoting),
  `gtsv2_nopivot`, strided and interleaved batches, `gpsvInterleavedBatch`, `csrgeam2`,
  `csrcolor`, every format conversion (CSR / COO / CSC / BSR / general BSR / unsorted CSR),
  the sorts, `nnz`, compression and pruning by threshold or percentage.
- `cudaMalloc` returns 256-byte aligned memory as CUDA guarantees (it was 64; cuSPARSE's
  128-byte buffer checks exposed it).
- `test_cusparse_api` replaces the four old cuSPARSE tests: 8583 checks against dense references
  for every format, base, operation and type; 40 mutations, 39 caught, the other equivalent
  (the triangle filter of a view already restricted to that triangle); valgrind clean (its one
  leak record is LLVM ORC's EH-frame registration). `cusparseSetMatIndexBase` refuses a base other
  than 0 / 1, as cuSPARSE does, so `test_cusolver_sp_lowlevel` checks that instead of handing
  cuSOLVER a descriptor with base 7.

## 2026-12-29 — cuSolverSP's low-level preview: all of cusolverSp_LOWLEVEL_PREVIEW.h

- The low-level sparse API was declared from NVIDIA's header but not defined. Its 110 functions
  now exist on NVIDIA's signatures (`src/api/cusolver/cusolver_sp_lowlevel.cpp`, generated by
  `tools/gen_cusolver_lowlevel.py` from the interface NVIDIA's headers give, onto the templates
  of `sp_lowlevel.h`), for S / D / C / Z: the info objects of the host LU, the host and device
  Cholesky and the host and device QR (`csrqrInfo_t` is the one the batched QR uses), and each
  family's analysis, size query, factorization, zero-pivot query and solve.
- LU (host): Gilbert-Peierls with threshold partial pivoting (the diagonal stays the pivot when
  it is at least `pivot_threshold` times the column's largest entry; 1 is partial pivoting, 0
  keeps it unless it is zero). `csrluNnzHost` and `csrluExtractHost` give P, Q, L with its unit
  diagonal stored and U as CSR in each descriptor's index base, with A(P, Q) = L U — the input
  cuSolverRF's setup takes. The size query reports the factors' bound from the symbolic
  analysis (twice R's pattern, George and Ng).
- Cholesky: G G^H for the Hermitian matrix whose lower triangle is A's (the upper part is not
  read), the size query exact from the elimination tree, `csrcholDiag` G's diagonal, the zero
  pivot also where the matrix is not positive definite. QR: `csrqrSetup` takes the values and a
  shift mu, `csrqrFactor` factors A - mu I (and solves, given b and x), `csrqrSolve` gives the
  least-squares solution; b is not modified.
- Each step takes values on the analyzed pattern; calls out of order, another pattern, factors
  of another element type, a NULL buffer and a threshold outside [0, 1] are
  `CUSOLVER_STATUS_INVALID_VALUE`; a NULL handle `NOT_INITIALIZED`; a non-general descriptor
  `MATRIX_TYPE_NOT_SUPPORTED`. cuSolverSP's two sources share `sp_api.h`.
- `test_cusolver_sp_lowlevel` (`CusolverSparseLowLevel`): A(P, Q) = L U from the extracted
  factors and the solve's residual for two thresholds, the threshold rule on a 2 x 2 matrix,
  both index bases either way round, a singular matrix's zero pivot, the extracted LU driving
  cuSolverRF through a refactorization, Cholesky against a dense Cholesky (diagonal, residual,
  the factor's size counted independently) with garbage above the diagonal, a matrix that is
  not positive definite, QR least squares by the normal equations, a shifted system and a
  rank-deficient matrix's zero pivot, host and device variants of every call; 558 checks, 26
  of 28 mutations caught (the other two remove a stage check another check makes redundant),
  valgrind clean. `tools/check_library_abi.py cusolver` reads `cusolverSp_LOWLEVEL_PREVIEW.h`
  too: 596 of 596 defined functions match.

## 2026-12-29 — Vulkan tier: the 64-bit atomic spin lock orders its critical section

- On Apple GPUs (MoltenVK) VulkanBackend's `structatom`, `i64atomic` and `i64lock` lost a 64-bit
  atomic update now and then (macOS CI, 12-16 and 12-29). All three run under the SPIR-V spin
  lock (a kernel mixing split and locked emulated 64-bit atomics puts every one under it), which
  relied only on Acquire on its compare-and-swap and Release on its unlocking store. Metal's
  atomics are relaxed only, so the next holder could read the value from before the previous
  holder's write. Device-scope `OpMemoryBarrier`s (AcquireRelease) now follow taking the lock and
  precede releasing it, the pair the Metal tier already emits (`VGRE_FENCE64`). Checked on Intel
  and lavapipe with `VGRE_VULKAN_INT64_EMULATION=1`, which takes Apple's lock path; those drivers
  honor the atomics' semantics, so only the macOS runs can show the difference.

## 2026-12-29 — cuSolverMG: all of cusolverMg.h

- cuSolverMG was declared but not defined. All 19 functions of `cusolverMg.h` now exist on
  NVIDIA's signatures (`src/api/cusolver/cusolver_mg.cpp`): the handle and `DeviceSelect`
  (up to 32 logical devices; a physical device may repeat), device grids (1 x G) and matrix
  descriptors (`numRows == rowBlockSize`, S / D / C / Z), and `potrf` / `potrs` / `potri` /
  `getrf` / `getrs` / `syevd` with their `_bufferSize` queries.
- Matrices are in the documented layout: 1-D column block cyclic, PACKED, local leading
  dimension equal to the global row count, column tile t on grid device t mod G. `IA` / `JA`
  locate sub(A); getrf's pivots are a distributed 1 x N array laid out like A's columns holding
  global row numbers (ScaLAPACK's convention), and getrs reads them back the same way. Each
  routine gathers sub(A) from the devices' memory, runs the in-tree LAPACK shared with
  cuSolverDN, and writes the result back in place; the other triangle and everything outside
  sub(A) are left alone.
- Arguments are checked with NVIDIA's numbering (`info = -i`), including what the documentation
  does not support (uplo other than lower, `TRANS` other than N, syevd's IA = JA = 1, tiles over
  512 / 1024), its type combinations, a grid that does not match `DeviceSelect`, and `lwork`
  below the `_bufferSize` answer (one tile column per device).
- `test_cusolver_mg` (`CusolverMultiGpu`, three virtual devices): every routine for all four
  types on three logical devices of one GPU, on one device, and on distinct devices, with a
  distribution written independently of the library and tiles split unevenly; potrf against
  L L^H, potri against A X = I, potrs / getrs by residual, getrf against P A = L U with and
  without pivoting, syevd against A V = V W and V^H V = I; 455 checks, 24 of 24 mutations caught,
  valgrind clean. `tools/check_library_abi.py cusolver` now reads `cusolverMg.h` too: 486 of
  486 defined functions match.

## 2026-12-29 — cuSolverRF: all of cusolverRf.h

- cuSolverRF was declared (from NVIDIA's header) but not defined: a program calling it did not
  link. All 26 functions of `cusolverRf.h` now exist on NVIDIA's signatures
  (`src/api/cusolver/cusolver_rf.cpp`):
  - Setup (host and device) takes A, the factors L and U of A(P, Q) and the permutations; it
    checks that L is lower and U upper, that the unit diagonal is stored or absent as the
    unit-diagonal setting says, that A(P, Q) lies inside the factors' pattern and that the
    pattern is closed under the fill of LU without pivoting, so every later matrix factors in it.
  - Analyze builds the rows' level schedule; Refactor runs the row-oriented elimination over it
    on the fixed pattern — unit L (Doolittle) for the `*_L` settings, unit U (Crout) for the
    `*_U` ones. A pivot with |pivot| <= `zero` is a zero pivot (`CUSOLVER_STATUS_ZERO_PIVOT`),
    or is replaced by `boost` when boost > 0 (`GetNumericBoostReport`). Solve computes
    z = f(P), L U y = z, x(Q) = y for any number of right-hand sides, using `Temp`.
  - ResetValues checks the sizes and, unless fast mode is on, that the pattern and permutations
    are setup's. CSR and CSC formats apply to Setup, ResetValues and the extractions;
    `ExtractBundledFactorsHost` (M = (L - I) + U, or L + (U - I)), `ExtractSplitFactorsHost`
    (with or without the unit diagonal), `AccessBundledFactorsDevice` (device arrays the handle
    owns, updated by each later refactorization).
  - The batched calls (CSR only, as documented): one pattern, each matrix's values;
    `BatchZeroPivot` gives each matrix's first zero-pivot row. The documented compatible
    factorization / solve algorithm pairs are enforced (the others are `INVALID_VALUE`).
- `test_cusolver_rf` (`CusolverRefactorization`): every function; each refactorization compared
  entry by entry with an independent dense LU without pivoting of the new A(P, Q), each solve
  with its residual and a dense solve, both formats, all four unit-diagonal settings, host and
  device setup, zero pivots and boosting, the batched calls with a matrix failing at a known
  row; 1234 checks, 29 of 29 mutations caught. `tools/check_library_abi.py cusolver`: 467 of 467
  defined functions match.

## 2026-12-28 — cuSolverSP: all of cusolverSp.h on an in-tree sparse engine

- cuSolverSP had 12 of its 62 functions, and two of them disagreed with the documentation:
  `csrlsvchol` factored the whole matrix (cuSolverSP reads only the lower triangle when
  `reorder` is 0, A = L + D + L^H), and `csreigvsi` updated its eigenvalue estimate from the
  iteration instead of taking the Rayleigh quotient x^H A x and stopping on ||A x - mu x|| < tol.
  All 62 functions of `cusolverSp.h` now exist on NVIDIA's signatures, for S / D / C / Z, over a
  new engine (`src/api/cusolver/sp_engine.h`, `sp_order.h`; `sparse_lu.cpp` is gone):
  - LU with partial pivoting (Gilbert-Peierls: the pattern of each column from a depth-first
    search over L, so the work follows the flops), up-looking Cholesky over the elimination
    tree, and a row-merging Givens QR (George-Heath) that records its rotations so Q^H b can be
    applied again; `csrlsvlu(Host)`, `csrlsvqr(Host)`, `csrlsvchol(Host)` solve P A P^T with
    `reorder` 0-3 and report `singularity` as the documentation defines it (the first U(j,j) /
    R(j,j) at or below the tolerance, the first k where A(0:k, 0:k) is not positive definite).
  - `csrlsqvqrHost`: rank-revealing Householder QR that moves a column whose remaining part is
    within the tolerance to the end (P = I for a full-rank A), the minimum-norm solution of a
    rank-deficient problem, `min_norm` = ||c2||.
  - `csreigvsi(Host)`: the documented shift-inverse iteration (a shift equal to an eigenvalue
    is moved by sqrt(eps) max(1, |mu0|)); `csreigsHost`: the winding number of det(A - z I)
    along the box's boundary at 1200 uniformly spaced points, from the LU's pivots and sign.
  - The orderings: `symrcm` (George-Liu pseudo-peripheral nodes), `symmdq` (quotient-graph
    minimum degree, exact degrees), `symamd` (Amestoy-Davis-Duff approximate degrees),
    `metisnd` (nested dissection by middle BFS levels; METIS's options are not interpreted);
    `csrzfdHost` (MC21 maximum transversal; an explicit zero is not a nonzero),
    `csrperm(_bufferSize)Host` (B = A(p, q) in place with the value map, 128-byte buffer
    alignment checked), `csrissymHost` (four-array CSR).
  - The batched QR: `CreateCsrqrInfo` / `DestroyCsrqrInfo`, `XcsrqrAnalysisBatched` (symbolic R),
    `csrqrBufferInfoBatched` (remembers the batch size), `csrqrsvBatched` (square systems and
    least squares; a pattern other than the analyzed one, or a larger batch, is invalid).
  - Every call checks what the documentation lists: m, n, nnz <= 0, the index base, a
    non-general matrix type (`MATRIX_TYPE_NOT_SUPPORTED`), `reorder` outside 0-3.
- `test_cusolver_sp` rewritten (`CusolverSparse`): every function for all four types, against
  residuals, normal equations, the closed-form minimum-norm solution, known spectra, the fill and
  envelope the orderings exist to reduce, and the documentation's `csrperm` example; 392 checks,
  25 of 29 mutations caught (the survivors change only ordering quality, or are equivalent);
  the engine runs clean under AddressSanitizer and UBSan over random permutations.
  `tools/check_library_abi.py cusolver`: 441 of 441 defined functions match.

## 2026-12-28 — cuSolverDN on NVIDIA's ABI and LAPACK definitions

- The old cuSOLVER took `int` sizes in the 64-bit `cusolverDnX*` calls, `char` options where
  NVIDIA passes enums, returned its own statuses, and reached LAPACK through a type-erasure
  layer with an in-tree fallback for some routines. It is replaced by an in-tree dense solver
  with no LAPACK dependency (`VGRE_USE_LAPACK` and `cmake/FindLAPACK.cmake` are gone; cuSOLVER
  was LAPACK's only user):
  - `la_dense.h`: Cholesky (`potrf` / `potrs` / `potri` / `lauum` / `trtri`), LU with
    partial pivoting on |Re| + |Im| (or none, as `getrf` with a NULL `devIpiv`), `laswp`,
    Householder QR (`geqrf` / `orgqr` / `ormqr`, QL, LQ, `larft`), Bunch-Kaufman `sytrf` /
    `sytrs` / `sytri`, bidiagonal and tridiagonal reductions (`gebrd` / `orgbr`, `sytrd` /
    `orgtr` / `ormtr`), for S / D / C / Z.
  - `la_eig.h`: implicit-shift tridiagonal QR (`syevd`, `syevdx` by value or index range,
    `sygvd` / `sygvdx` for the three problem types), one- and two-sided Jacobi (`syevj`,
    `sygvj`, `gesvdj` for any shape, batched, residual and sweep reports, sorting on or off),
    `gesvd`, the randomized `gesvdr`, `gesvdaStridedBatched` with its residual norm, and
    Hessenberg QR for the general eigenproblem (`Xgeev`: real matrices' conjugate pairs as
    Re / Im columns, left and right vectors).
  - `la_irs.h` / `dn_irs.h`: the mixed-precision iterative-refinement solvers — all 72
    `cusolverDn<t1><t2>gesv` / `gels` functions and `cusolverDnIRSXgesv` / `IRSXgels`. The
    factor is computed from the matrix rounded to the low format (half: 11 bits with its
    subnormals and 65504 limit, bfloat16: 8 bits, TF32: 11 bits, single) and refined in the
    main precision by classical refinement or flexible GMRES (`CLASSICAL_GMRES`,
    `GMRES_GMRES`); overflow or non-convergence falls back to the main precision (or returns
    `IRS_OUT_OF_RANGE` with `niters = -maxIters` when the fallback is disabled); `dipiv` gets
    the low-precision LU's pivots; residual history, iteration counts and the IRS params
    statuses as NVIDIA documents them. `gels` refines on the normal equations.
- `include/vgre/api/cusolver_shim.h` is generated from NVIDIA's headers
  (`tools/extract_cusolver_interface.py` → `tools/cusolver_interface.json`, 596 functions of
  `cusolverDn.h`, `cusolverSp.h`, `cusolverSp_LOWLEVEL_PREVIEW.h`, `cusolverRf.h`,
  `cusolverMg.h`; `tools/gen_cusolver_header.py`), every enum on NVIDIA's values.
  `src/api/cusolver/cusolver_dn_api.cpp` is generated by `tools/gen_cusolver_api.py`: the 220
  S / D / C / Z functions and the 72 IRS ones, each a residency hook and a call into the
  engine (`dn_engine.h`), which checks arguments with NVIDIA's numbering (`info = -i`).
  `cusolver_dn.cpp` holds the handle, stream, math / deterministic / emulation modes,
  `cusolverDnParams` and `SetAdvOptions`, the syevj / gesvdj infos, the logger
  (`CUSOLVERDN_LOG_LEVEL` / `_MASK` / `_FILE` with `%i`, callback, file), the IRS params and
  infos, and the 64-bit X API (`Xpotrf` / `Xpotrs` / `Xgetrf` / `Xgetrs` / `Xgeqrf` /
  `Xtrtri` / `Xsytrs` / `Xlarft` / `Xsyevd` / `Xsyevdx` / `XsyevBatched` / `Xgesvd` /
  `Xgesvdp` / `Xgesvdr` / `Xgeev` with their size queries; a data / compute type
  combination it does not compute returns `NOT_SUPPORTED`). `tools/check_library_abi.py
  cusolver`: all 391 functions defined so far match NVIDIA's signatures (all 377 of cuSolverDN, the
  two common getters, 12 of cuSolverSP).
- cuSolverSP keeps the in-tree sparse LU / Cholesky under NVIDIA's names (`csrlsvluHost`,
  `csrlsvchol(Host)`, `csreigvsi`) with a real `cusparseMatDescr_t` (index base, general
  matrices only); the rest of cuSolverSP, its low-level preview, cuSolverRF and cuSolverMG are
  declared from NVIDIA's headers and are the next step.
- `test_cusolver_dn` (`CusolverDnReference`) checks every routine on all four types against
  the factorization's definition (P A = L U, A = Q R, A = Q T Q^H, A V = V W, A = U S V^H,
  orthogonality, backward error of the IRS solutions), every size query, argument numbering,
  pivots, the Jacobi options, the logger and the handle settings: 1732 checks; 18 of 19
  mutations of the engine fail it (the survivor is `Xgeev`'s QR iteration limit, which no
  input reaches). The six old cuSOLVER tests used non-NVIDIA calls and are removed.
- `cusparse_shim.h` shares the guarded `cudaDataType_t` block with `cublas_shim.h`, so the
  cuSOLVER and cuSPARSE headers can be included together; the residency lint accepts
  `cusolver_int_t` pointees.

## 2026-12-28 — cuBLASLt on NVIDIA's ABI and matmul definition

- Every enum value of the old `cublaslt_shim.h` differed from NVIDIA's `cublasLt.h` (epilogues,
  descriptor attributes, compute types, pointer modes, `CUDA_R_4F_E2M1`), the version getters
  took arguments, and 29 of the 50 functions were missing. The header is now generated
  (`tools/extract_cublaslt_types.py` reads NVIDIA's header into `tools/cublaslt_interface.json`,
  `tools/gen_cublaslt_header.py` writes `include/vgre/api/cublaslt_shim.h`):
  `tools/check_library_abi.py cublasLt`: 50 of 50 functions match. The descriptors live in the
  caller's opaque storage, so the `*Init` calls work on stack objects.
- The matmul wrote into C instead of D, added the bias per column of a row-major result (cuBLASLt
  adds it per row of a column-major D), replaced the result with 0 / 1 for `DRELU` / `DGELU`
  (they multiply by the activation gradient from aux), reduced the output for `BGRADA` /
  `BGRADB` (they sum op(A) / op(B)), ignored leading dimensions, batches and the ROW order, and
  truncated half results. `src/api/cublaslt/cublaslt.cpp` replaces it with cuBLASLt's definition:
  every element type (half, bfloat16, float, double, int8 → int32 / int8, complex interleaved
  and planar, FP8 E4M3 / E5M2, FP4 E2M1), each compute type's accumulator (half accumulation for
  `16F`, input rounding for `FAST_16F` / `FAST_16BF` / `FAST_TF32`), the COL / ROW / COL32 /
  COL32_2R_4R4 orders, strided and pointer-array batches, C broadcast (`ld` 0), the pointer
  modes (alpha / beta vectors), FP8 tensorwide scales and amax, outer-vector, 128-element and
  128×128 FP32 scales, 16 / 32-element UE4M3 / UE8M0 block scales in the 128×4-tiled layout with
  D quantized in blocks and its output scales written, every epilogue (bias, ReLU with the bit
  mask, GELU with its input in aux, their gradients, bias gradients of D, A or B), the SYRK fill
  modes and `cublasLtMatrixTransform` between any of those layouts (in place too). `COL4_4R2_8C`
  and `TRANSC` other than N return `CUBLAS_STATUS_NOT_SUPPORTED`. Algorithm, heuristic,
  preference (`IMPL_MASK`, search modes), capability / configuration, heuristics cache, CPU
  instruction mask and logger calls (`CUBLASLT_LOG_LEVEL` / `_MASK` / `_FILE`) follow NVIDIA's
  status and size rules. `test_cublaslt` (499 checks) compares everything with an independent
  reference; 23 mutations of the implementation are all caught.
- `vgre::quant::f32_to_e4m3` / `f32_to_e5m2` rounded ties away from zero while documented as
  round-to-nearest-even; they round to even now (`test_fp_quant`).
- The residency lint names a cuBLASLt matrix with its layout (`vgre_lt::mat(layout, p)`: a
  pointer-array batch syncs the array and every matrix it lists) and the emulation descriptor's
  output as `vgre_lt::emu(e)`.

## 2026-12-28 — cuBLAS on NVIDIA's ABI and BLAS definitions

- cuBLAS read its matrices row-major (element (i, j) at `A[i * lda + j]`), so a program built
  against NVIDIA's `cublas_v2.h` got the transpose of every Level 2 / Level 3 result, and
  `cublasSet/GetMatrix` copied rows. Every routine is now column-major as cuBLAS defines it,
  with its transposes (N / T / C), fill modes, sides, unit diagonals, band and packed storage,
  padded leading dimensions, negative and zero increments where BLAS allows them.
- `tools/check_library_abi.py cublas`: all 539 functions of NVIDIA's `cublas_api.h` (CUDA 13)
  are exported on their signatures, 0 mismatched — the `_v2` names, the 64-bit `_64` forms,
  every S/D/C/Z/H Level 1–3 routine, the batched and strided-batched forms, `gemm3m`,
  `GemmEx` / `GemmBatchedEx` / `GemmStridedBatchedEx` / `GemmGroupedBatched(Ex)` over
  half / bfloat16 / int8 / float / double / complex data and compute types (int32 scalars for
  `CUBLAS_COMPUTE_32I`), the `Ex` Level 1 calls, `HSH` / `HSS` / `TST` / `TSS` batched gemv,
  `getrf` / `getrs` / `getri` / `matinv` / `geqrf` / `gels` batched (1-based pivots, no pivoting
  when the pivot array is NULL, `info` the first zero pivot), `geam`, `dgmm`, `tpttr` / `trttp`,
  `trmm` out of place with its `C`, `RotEx` on NVIDIA's argument order, status names and
  strings, properties, SM count target, emulation settings and the logger (`cublasLoggerConfigure`
  to stdout / stderr / a file, `cublasSetLoggerCallback`). `cublasUint8gemmBias`, deprecated and
  undocumented, returns `CUBLAS_STATUS_NOT_SUPPORTED`.
- The legacy API of `cublas.h` (`tools/check_library_abi.py cublas-legacy`: 157 functions,
  0 mismatched): `cublasInit` / `cublasShutdown`, character options (either case),
  scalars and complex results by value, errors read back with `cublasGetError`, in-place `trmm`,
  `cublasAlloc` / `cublasFree`. The plain names (`cublasSgemm`, `cublasCreate`, …) are the legacy
  ones now, as in NVIDIA's library; `cublas_v2.h` maps to the `_v2` symbols (the PyTorch backend
  looks those up).
- NVIDIA's statuses: a NULL handle is `CUBLAS_STATUS_NOT_INITIALIZED`, empty sizes and a zero
  batch count succeed, negative ones and short leading dimensions are
  `CUBLAS_STATUS_INVALID_VALUE`, as are NULL operands a call would read (A and B may be NULL
  when `k == 0`, and in `geam` when their scalar is 0); `beta == 0` never reads C.
- `src/api/cublas/cublas_api.cpp` and `include/vgre/api/cublas_shim.h` are generated by
  `tools/gen_cublas_api.py` from NVIDIA's signatures (`tools/cublas_api_signatures.json`,
  `tools/cublas_legacy_signatures.json`, extracted by `tools/extract_cublas_signatures.py`) onto
  one column-major engine (`src/api/cublas/blas_engine.h`); float / double GEMM keeps the
  blocked AVX2 / Strassen kernels. VGRE's batched extensions (`trsmStridedBatched`,
  `trmmBatched`, `trsvBatched`, `syrkBatched`, `herkBatched`, …) remain, column-major.
- `test_cublas_reference` checks every routine against its definition computed from dense
  column-major matrices in `complex<double>` (2 671 checks over all four types); the earlier
  cuBLAS tests now use cuBLAS's layout and statuses. Mutation testing of the engine and the
  generated layer: 10 of 13 mutants killed, the others equivalent or on `Cgemm3m`'s `k == 0` path.

## 2026-12-28 — cuFFT on NVIDIA's ABI and transform definitions

- A binary built against NVIDIA's `cufft.h` passes a 4-byte `int` handle; VGRE's was 64-bit.
  `cufftHandle` is an `int` now (ids reused once freed). `tools/check_library_abi.py cufft`
  finds all 56 of NVIDIA's functions, every one with NVIDIA's signature: `cufftCreate`,
  `cufftMakePlan1d/2d/3d/Many64`, `cufftGetSize(Many64)`, `cufftEstimateMany`,
  `cufftSetAutoAllocation`, `cufftGetProperty`, `cufftSet/Get/ResetPlanPropertyInt64`
  (`MAX_NUM_HOST_THREADS` bounds the OpenMP threads of a transform), `cufftXtExec`,
  `cufftXtExecDescriptorC2C/R2C/C2R/Z2Z/D2Z/Z2D`, `cufftXtSetGPUs`, `cufftXtSetWorkArea(Policy)`,
  `cufftXtQueryPlan`, `cufftXtSetCallbackSharedSize`, `cufftXtSetJITCallback`, and
  `cufftXtGetSizeMany` on its 14 arguments. `cufftResult` values past 14
  (`CUFFT_NOT_SUPPORTED` is 16), `cufftXtCopyType` (0 based) and `cudaLibXtDesc` (a pointer to a
  `cudaXtDesc` of 64 GPUs) have NVIDIA's values and layouts.
- The transforms were not cuFFT's: the inverse was scaled by 1/n (cuFFT's is unnormalized),
  real-to-complex transforms wrote all n outputs and complex-to-real ones read n (cuFFT: the
  n/2 + 1 non-redundant ones, distances of the halved side, real rows padded to 2 (n/2 + 1) in
  place), and `inembed` / `onembed` were ignored while strides applied to plans without them.
  They now follow cuFFT's definitions and layouts for rank 1–3, every type (with bfloat16
  real-to-complex and complex-to-real for `cufftXtMakePlanMany`, whose half / bfloat16 / unknown
  type triples used to become C2C), checked against a direct DFT. Twiddles are computed in
  double; FFTW runs the 1-d lines when VGRE is built with it (new-array execute of one plan per
  length), the in-tree radix-2 / Bluestein transforms otherwise.
- Multi-GPU plans: `cufftXtSetGPUs` (2–16 distinct virtual devices) spreads batched transforms
  by batch and single 2-d / 3-d transforms along x, returning the spectrum split along y
  (`CUFFT_XT_FORMAT_INPLACE_SHUFFLED`), as cuFFT documents; `cufftXtMemcpy` scatters host data
  and gathers it back in natural order; `cufftExec*` on such a plan takes descriptors. A single
  1-d transform over GPUs (cuFFT's string order) returns `CUFFT_NOT_SUPPORTED`, as do callbacks
  (device code), instead of being accepted and ignored.
- Tests: `test_cufft_layouts` (new), `test_cufft_xt` (rewritten, four virtual devices), the
  roundtrip tests on the unnormalized inverse. Mutations of the Hermitian fill, in-place
  padding, embedding strides, multi-GPU split and format, FFTW sign, radix-2 twiddles and
  Bluestein chirp were all caught.

## 2026-12-28 — cuDNN reads tensors as their descriptors say; CTC on cuDNN's own ABI

- The legacy cuDNN calls read every tensor as packed NCHW `float`, whatever its descriptor:
  NHWC, strided, `half` and `bfloat16` tensors gave wrong results without an error, and the
  `Ex` / `Nd` descriptor calls did not exist. Tensor descriptors now hold their dims and strides
  (`cudnnSetTensor4dDescriptorEx`, `cudnnSet/GetTensorNdDescriptor(Ex)`,
  `cudnnGetTensorSizeInBytes`, `cudnnDeriveBNTensorDescriptor`; `cudnnGetTensor4dDescriptor`
  reports the real strides), filters their format (`cudnnSet/GetFilterNdDescriptor`,
  `cudnnGetFilterSizeInBytes`; NHWC filters are KRSC), convolutions and pooling 1 to 3 spatial
  dims (`cudnnSet/GetConvolutionNdDescriptor`, `cudnnGetConvolutionNdForwardOutputDim`,
  `cudnnSet/GetPoolingNdDescriptor`, `cudnnGetPoolingNdForwardOutputDim`).
- A stage (`DnnStage`, `cudnn_internal.h`) in front of the 46 data calls hands each operation
  its tensors packed — a tensor already in that form is used in place, any other copied in and
  the outputs copied back to the caller's layout — and `half` / `bfloat16` as `float` (cuDNN
  computes those in float too). A type an operation does not implement (`double`) returns
  `CUDNN_STATUS_NOT_SUPPORTED` with the outputs untouched. `cudnnTransformTensor` is now a
  real layout and type conversion.
- `CUDNN_CONVOLUTION` mode (filter flipped) was taken as cross-correlation: the stage now flips
  the filter, and the filter gradient back. 3-d convolution (forward, backward data and filter,
  groups, dilation) and 3-d pooling (max, both averages, NaN propagation) on 5-d tensors; 1-d on
  3-d tensors. A convolution or pooling descriptor whose spatial dims do not match the tensor's
  is refused.
- `cudnnCTCLoss` had an invented signature (`ctcDesc` third from the end, a blank label set
  through `cudnnSetCTCLossDescriptor`), so a program built against cuDNN's header passed its
  `costs` as the descriptor. It now has cuDNN's (`cudnnCTCLoss`, `cudnnCTCLoss_v8`,
  `cudnnGetCTCLossWorkspaceSize(_v8)`, the descriptor setters `Ex`/`_v8`/`_v9`): blank 0,
  labels concatenated across the batch (each sample read its labels at `b * L`, wrong for unequal
  lengths), `CUDNN_LOSS_NORMALIZATION_SOFTMAX`, an infeasible sample's infinite loss with zero
  or skipped gradient, gradients past a sample's input length zero, and the posterior computed
  as `exp(log α + log β - log p)` (it was the ratio of two exponentials that underflow on long
  sequences).
- Tests: `test_cudnn_layouts` (descriptors; NHWC / padded-stride activation, softmax, transform;
  NHWC + KRSC convolution, `CUDNN_CONVOLUTION` and its filter gradient, half and bfloat16
  against float; double refused; 3-d convolution against a direct sum and its two gradients by
  adjointness; 1-d convolution; 3-d pooling in each mode; NHWC half batch normalization) and
  `test_cudnn_ctc_loss` (a batch of three against a brute-force sum over every alignment,
  SOFTMAX gradients against central differences, the infeasible sample, strided and half
  tensors). Mutations — no copy-back, no flip, a dropped dilation, the wrong average divisor,
  NHWC strides, per-sample label offsets, the occupancy scale — each fail them. Two tests that
  passed `CUDNN_CONVOLUTION` expecting a cross-correlation now pass `CUDNN_CROSS_CORRELATION`;
  two that built descriptors as structs of their own use the API.
- Also: the C API's status codes for an invalid device, a compilation failure, a timeout, a
  missing object, a busy device and a network error (`VGRE_ERROR_INVALID_DEVICE` … `NETWORK`,
  -10 … -15; they were `INVALID_VALUE` or `GENERIC`); `cudaGetTextureObjectResourceDesc` /
  `TextureDesc` / `ResourceViewDesc` return the descriptors the object was created with (they
  returned `cudaErrorNotSupported`); the cuDNN backend's signal operation copies strided tensors.

## 2026-12-22 — Metal: contended 64-bit atomics aggregated per SIMD-group

- A locked 64-bit atomic (min, max, exchange, CAS, a used old value) in device memory took the
  spin lock once per thread; with every thread of a grid on one word, 8 192 threads ran past
  the CI Apple GPU's command-buffer watchdog (`hot64`, a302bd36: "Caused GPU Timeout Error").
  Now the SIMD-group elects the word of its first active lane, the lanes on that word take the
  lock once, and the leader applies their operations in lane order, handing each lane its old
  value through shuffles; the other lanes go round again. `hot64` on the CI GPU: 8 192 threads
  in 708 ms, 32 768 in 5.0 s, every old value chained, every exchanged value returned once.
  With exponential backoff for a SIMD-group that misses the lock (f60bd3ff, measured in CI run
  52267930019): 8 192 threads in 54 ms, 32 768 in 363 ms.
- `dmath` found macOS's libm `tgamma` 307 ulps off at −170.44 (4.3BSD's error-sign bug, which
  the Metal port fixes: it equals the long-double result there); the GPU comparison of `tgamma`
  stays above −170.

## 2026-12-22 — sincos on every tier

- `sincos`, `sincosf`, `__sincosf`, `sincospi`, `sincospif` were unknown to the from-scratch
  front-end (a kernel calling one needed the LLVM tier) and rejected by the Metal tier. The
  parser now rewrites the call statement into `{ T t = x; *s = sin(t); *c = cos(t); }` with a
  fresh `t` of the function's type — the argument evaluated once — and `*&v` as `v`, so
  pointers to locals need no address. Every tier compiles the result as the `sin`/`cos` it has;
  on Metal double `sincos` is fdlibm's on the soft binary64 and `sincospi` its `sinpi`/`cospi`.
- `test_cuda_sincos` on the compiled, interpreter and SSA tiers: pointers to locals and to
  global elements, a `__device__` helper, a loop, an argument with a side effect (evaluated
  once), an int argument, and pointer arithmetic (the SSA tier has no store through a computed
  pointer and declines that kernel). Mutations — sin/cos swapped, float temporary for `sincos`,
  both results to one pointer — fail it. `test_metal_backend` gains a `sincosk` case.

## 2026-12-22 — Metal: double sinpi, cospi, lgamma, tgamma

- Double `sinpi`, `cospi`, `lgamma` and `tgamma` kept a kernel off the Metal tier; they now run
  on the GPU's soft binary64, added to `tools/msl_double_math.dsl`: `sinpi`/`cospi` are FreeBSD
  msun's (exact reduction to |x| ≤ 1/4, π split in two parts, fdlibm's sin/cos kernels with a
  tail), `lgamma` fdlibm's `e_lgamma_r.c` (its `sin_pi` reflection), `tgamma` 4.3BSD's
  `b_tgamma.c` with its `b_log.c`/`b_exp.c` (log and exp carrying a second word, the 2×129-entry
  log table as constant arrays). Metal has no recursion, so `tgamma`'s reflection for negative
  arguments calls the positive-argument part directly.
- `b_tgamma.c` adds the rounding error of `-(lgamma + log(π/|sin|))` back with the wrong sign
  below −170, doubling it instead of cancelling it: `tgamma(-170.5)` was 290 ulps off (the
  same in the original C). The port subtracts it — 0 ulps there.
- Checked off the GPU against long-double references, 2 million operands per function: `sinpi`
  and `cospi` within 0.8 ulp, `lgamma` within 3.6 ulps outside (−23, −2.26) (fdlibm's error
  grows near its zeros between the poles, as CUDA documents for its own), `tgamma` within
  2.9 ulps; the soft versions, compiled as C++ from the generated MSL, bit-identical to the
  same code on hardware doubles (1.5 million operands). `dmath` gains the four functions (the
  gamma functions against the host's libm within 16 ulps, which is itself up to 6 ulps off).
  `sincos` and `sincospi` (pointer outputs) still keep a kernel on the CPU tiers.

## 2026-12-22 — Metal: double transcendentals

- The Metal tier kept every kernel calling a double `exp`, `log`, `sin`, `pow`, … on the CPU
  tiers (Apple GPUs have no double; the soft binary64 had only the correctly rounded
  operations). Thirty functions now run on the GPU: `exp`, `exp2`, `exp10`, `expm1`, `log`,
  `log2`, `log10`, `log1p`, `pow`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`,
  `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `cbrt`, `rcbrt`, `rsqrt`, `hypot`, `fmod`,
  `remainder`, `erf`, `erfc`. They are FreeBSD msun's (fdlibm's) algorithms — argument reduction
  by Cody-Waite below 2^20·π/2 and Payne-Hanek above — on the soft operations, which round as
  hardware does, so they compute what fdlibm computes on hardware doubles.
- They are written once, in `tools/msl_double_math.dsl` (a type `D`, decimal literals, word
  accessors), and `tools/gen_msl_double_math.py` generates `src/compiler/frontend/msl_double_math.inc`:
  `D` becomes the soft double, whose operators call the soft operations, and each literal its
  bits (Metal has no double literal); `--hard` writes the same code on `double`. The prelude is
  added only to kernels that call one of them.
- Checked off the GPU: 100 000 random and special operands per function, the soft version
  bit-identical to the hardware-double version, and that within 1 ulp of a long-double
  reference (2 for `sinh`, `tanh`, `acosh`, `erfc`, `rcbrt`), `fmod` and `remainder` exact; and
  the MSL that the codegen writes for `test_metal_backend`'s new `dmath` kernel, compiled as
  C++, within 4 ulps of the host's libm (glibc's `cbrt` is itself 4 ulps off at times). The
  `dmath` case compares the GPU with the host's libm within 4 ulps: on the CI's Apple GPU all
  143 360 results pass (the Metal compiler takes the operator overloads and generated constants). `lgamma`, `tgamma`, `sincos`, `sinpi` and `cospi` on doubles still keep a kernel on the CPU.

## 2026-12-22 — cufftXtMemcpy syncs only its descriptors

- `cufftXtMemcpy` synced everything because its two `void*` arguments are a descriptor or plain
  memory depending on the copy kind. It now names them as `vgre_xt::copyDst(type, p)` /
  `vgre_xt::copySrc(type, p)`, which sync a descriptor's data (the destination as written) or the
  plain pointer, by the kind; an unknown kind syncs nothing (the call rejects it). The lint test
  accepts a pointer named as the last argument of one of the macro's wrappers.
- `test_cufft_xt` test 6 checks each kind with the recording hooks (host-to-device, a new
  device-to-device copy whose result is read back, device-to-host): no full sync, the right
  descriptor's data, nothing else. A full sync, a dropped destination or source, a wrapper that
  never sees a descriptor and one with the kinds swapped each fail it.

## 2026-12-22 — cuDNN's backend API and graph sync only their variant packs

- Every `cudnnBackend*` call (create, set / get attribute, finalize, execute, …) and every
  `cudnnGraph*` call brought all GPU-written data back first, so building a variant pack between
  two kernels, or executing a plan, cost a full download and re-upload. They now start with
  `VGRE_DNN_BACKEND_OPERANDS(...)`: a backend descriptor or graph (`vgre_dnn::backend(d)`, an id
  into a host registry) and attribute arrays or a create call's out-parameter
  (`vgre_dnn::hostData(p)`) sync nothing; a variant pack (`vgre_dnn::pack(vp)`) syncs every data
  pointer, intermediate and workspace it holds, as written. This was the last library whose
  execution calls synced everything.
- The lint test allows this macro (only) in the files whose calls reach memory through handles,
  accepts a create call's `void**` / `CudnnGraph**` out-parameter as `vgre_dnn::hostData(p)`,
  and its list of handles that hold device pointers now names the backend descriptor and fused-op
  types instead of matching every `cudnnBackend*_t` (which included the attribute-name enum).
- `test_vulkan_residency` / `test_metal_residency` case 6f6: a pointwise add built and executed
  through the backend API, its two inputs existing only on the GPU and its output GPU-written,
  equals the same plan on host memory, and z stays on the GPU. A pack that syncs nothing or only
  its first pointer fails it, and so does a full sync in `cudnnBackendExecute`. (Graph execution
  runs its unfused ops through `cudnnBackendExecute`, which syncs the same pack again.)

## 2026-12-22 — cufftXt: device-memory descriptors, precise sync

- `cufftXtMalloc` allocated a descriptor's data with `malloc()`: host memory the runtime did not
  know, so a kernel launched on it (CUDA allows that: it is device memory) did not see it as an
  allocation and a GPU tier could not keep it resident. It now comes from the runtime's device
  allocator, and `cufftXtFree` returns it there.
- `cufftXtExecDescriptor`, `cufftXtFree`, the size and plan queries and `cufftXtClearCallback`
  no longer sync everything: an exec syncs its two descriptors' data (`VGRE_XT_OPERANDS`,
  `vgre_xt::desc(d)`; the transform it runs syncs the same pointers again). `cufftXtMemcpy`
  (whose pointers are a descriptor or host memory depending on the copy kind) and
  `cufftXtMalloc` keep the full sync. The lint test accepts a descriptor named by pointer for
  this macro, and `long long int` pointees.
- `test_cufft_xt` installs a recording hook set: the descriptors' data is made and released
  through the allocator, an exec syncs the input's and (as written) the output's data, never
  everything, and not a third descriptor's. Allocating with `malloc()` again fails it, and so
  does a full sync in the exec. (An exec hook that names nothing still passes: the transform it
  calls syncs the same pointers.)

## 2026-12-22 — cuDNN multi-head attention syncs only its operands on GPU-resident memory

- `cudnnMultiHeadAttnForward`, `...BackwardData` and `...BackwardWeights` (and the descriptor's
  set / destroy) brought all GPU-written data back on every call. They now sync their tensors
  and weights, and name the descriptor as `vgre_dnn::attn(d)`, which syncs the one device
  pointer it holds: the weights its last forward call used, which backward-weights reads.
  503 entry points sync only their operands.
- `test_vulkan_residency` / `test_metal_residency` run forward, change the weights and inputs on
  the GPU, then backward-weights, against the same calls on host memory: dropping the weights,
  any input, the output, the output gradient or the weight gradient from a hook fails it, as
  does a descriptor wrapper that syncs nothing or the old full sync. (The first test data left
  every value row of V equal, so q and k had no gradient and their mutants passed; then a large
  change saturated the softmax to one-hot with the same effect. The case now checks that the
  `Wq` gradient is nonzero.)

## 2026-12-22 — cuDNN RNN calls sync only their operands on GPU-resident memory

- The RNN API (legacy and `Ex` forward / backward-data / backward-weights, `cudnnRNNForward`,
  size queries, RNN and RNN-data descriptors) brought all GPU-written data back to the host on
  every call. An RNN descriptor holds no device memory and tensor, filter and RNN-data
  descriptors hold only shapes and host arrays, so each call now syncs only its pointer
  arguments (data, weights, hidden / cell states, reserve space), with the RNN descriptor
  named as `vgre_dnn::rnn(d)`. 19 more entry points sync this way (498).
- `ApiHostAccessHooks`: an operand macro can list descriptor types that hold no device memory
  (they need not be named, even as host arrays), and the list of handles that hold device
  pointers now names cuDNN's descriptor types rather than every `cudnnRNN*_t` (it caught the
  `cudnnRNNMode_t` and `cudnnRNNDataLayout_t` enums).
- `test_vulkan_residency` / `test_metal_residency` run an LSTM whose input, weights and initial
  states exist only on the GPU (a kernel copies them in) into GPU-written outputs, against the
  same call on host memory: dropping any one of the seven operands from the hook fails it, and
  so does the old full sync.

## 2026-12-22 — cuDNN dropout: caller-owned generator state, restore, precise sync

- `cudnnDestroyDropoutDescriptor` called `free()` on the `states` buffer the caller passed to
  `cudnnSetDropoutDescriptor` — memory the caller owns (in CUDA, a `cudaMalloc` allocation it
  frees itself), so a program that freed its own states crashed on a double free. Destroying a
  descriptor now leaves it alone.
- `cudnnDropoutGetStatesSize` and `cudnnRestoreDropoutDescriptor` were missing (PyTorch calls
  both). The mask is a counter-based hash of the seed, so the generator state is the seed:
  `cudnnSetDropoutDescriptor` writes it into `states` (with a marker) and
  `cudnnRestoreDropoutDescriptor` continues from the states it is given — the same mask, whatever
  seed it is passed, as in cuDNN; states never set are rejected. A probability outside [0, 1]
  or a `states` buffer smaller than the size query is rejected.
- On GPU-resident memory the dropout calls sync only their tensors, mask and `states`
  (`VGRE_DNN_OPERANDS`), instead of bringing everything back.
- `test_cudnn_dropout` checks the size query, set / restore giving the same mask, a different
  seed giving another, and frees the caller's buffer after destroying the descriptors (a double
  free with the old destroy). `test_vulkan_residency` / `test_metal_residency` set a
  descriptor over a GPU-written `states` allocation, copy it with a kernel, restore from the
  copy and run forward on GPU-written tensors: dropping `states` from the set or the restore's
  hook, or the input, output or mask from forward's, fails it, and so does a full sync.

## 2026-12-22 — NCCL calls sync only their own buffers on GPU-resident memory

- With device memory resident on the GPU (Vulkan on a discrete GPU, Metal), every NCCL call
  brought all GPU-written data back to the host and re-uploaded it afterwards. Now each
  collective (`ncclAllReduce`, `ncclBroadcast`, `ncclReduce`, `ncclAllGather`,
  `ncclReduceScatter`) and point-to-point call (`ncclSend`, `ncclRecv`, `ncclAllToAll`,
  `ncclGather`, `ncclScatter`) syncs only its own send and receive buffers
  (`VGRE_NCCL_OPERANDS`, `nccl_internal.h`): the communicator hands a rank the other ranks'
  buffers only during the call, after their own calls synced them, and every rank writes only
  its own receive buffer. Calls that touch no device memory (`ncclCommCount`,
  `ncclGroupStart`, ...) no longer sync at all. `ApiHostAccessHooks` checks the new macro.
- Found on the way: a process that took the cluster's worker role (another VGRE process held
  the master slot) but never reached a master sent every NCCL collective to the TCP cluster,
  where it failed (`ncclSystemError`); a worker now uses the cluster only while connected to
  its master.
- `test_vulkan_residency` (and `test_metal_residency`, for the CI's Apple GPU) all-reduce
  GPU-written buffers over two ranks on threads: both results are right, a launch after it
  sees the new data, and an unrelated GPU-written allocation stays on the GPU. Dropping the
  send buffer, the receive buffer or both from the hook fails it, and so does the old full
  sync.

## 2026-12-22 — Conversions to `bool` and floating truth values follow C on every CPU tier

- Found while checking the Metal tier's `double`: the from-scratch CPU tiers disagreed with C
  (and with each other) on conversions to `bool`. The compiled tier truncated a float first
  (`bool b = 0.5f` was false); the PTX interpreter and the SSA tier stored the converted
  value unnormalized (a `bool` holding 2, 127, 300 or 2147483647, and `bool b = 256` false
  through its low byte); the SSA tier's native code read a float operand of `!`, of a
  condition (`if (x)`, `while (x)`, `x ? a : b`) as integer bits; and the interpreter's
  truth test was ordered, so a NaN was false. The Vulkan and Metal tiers were right; the LLVM
  tier was right about `bool` but compiled the kernel's C++ with clang's default, under which an
  out-of-range float -> integer conversion is undefined (x86 gave `INT_MIN` for NaN and 1e30
  where CUDA's `cvt.rzi` and every other tier saturate and give 0 for NaN); it now compiles
  with `-fno-strict-float-cast-overflow` (saturating, NaN -> 0), and its disk cache key changed
  with it.
- Now every tier converts to `bool` as C's `v != 0` stored as 0 or 1 (0.5 and NaN true, -0.0
  false, any nonzero integer true), `!x` is `x == 0`, and a floating condition is true for
  NaN: PTX code generation converts through an unordered `setp.neu` and `selp`, the compiled
  tier's and SSA evaluator's coercions test the value, the SSA lowering turns a floating
  condition or `!` into a comparison with 0, and its x86-64 / AArch64 code tests an integer
  (`test`+`setne` / `cmp`+`cset`) instead of keeping its low byte.
- `test_bool_conversion` runs one kernel of these forms (float, double, int, 64-bit and byte
  sources; declarations, assignments, casts, stores to `bool*`, helper arguments, `!`, `&&`,
  `||`, `if`, `while`, `?:`) under every execution mode against the C answer; restoring any
  one tier's old code fails it (41 to 81 mismatches).

## 2026-12-22 — Metal tier: `double` in software

- Kernels with `double` run on the Metal tier. Apple GPUs have no 64-bit floating point, so a
  double is a struct of its two 32-bit words (`vgre_dbl`) that only the MSL prelude's
  soft-double functions compute on; a conversion the code generator missed fails the Metal
  compiler instead of computing something else.
- Add, subtract, multiply, divide, square root and `fma` are correctly rounded to nearest even
  with SoftFloat's structure (the 128-bit product of `fma` exact before its one rounding),
  subnormals, infinities and NaNs included, so results are bit-exact with the CPU tiers'
  hardware doubles. Every function uses 32-bit integer operations only (divide and square root
  are 63-step bit loops): Apple's Metal compiler fails loops that carry 64-bit integers.
- Also: comparisons, truth values (`if (d)`, `!d`, `&&`, `?:`), conversions to and from every
  integer type (to an integer toward zero and saturated, NaN -> 0, as the CPU tiers convert),
  float and `__half`; unsuffixed literals (`float y = x * 0.1` computes in double, as C and the
  CPU tiers do; a double literal stored to a float is folded); compound assignments and
  `++`/`--` of double lvalues and of float / int / `__half` lvalues with a double operand;
  `floor`, `ceil`, `trunc`, `round`, `rint`, `fabs`, `fmin`, `fmax`, `copysign`, `fdim`,
  `min`/`max`/`abs`, `isnan`/`isinf`/`isfinite`/`signbit`, `__double_as_longlong` /
  `__longlong_as_double`; `atomicAdd` / `atomicExch` on doubles under the 64-bit atomics' lock;
  `__shfl*_sync` of doubles and 64-bit integers (as two words); `__match_any/all_sync` on
  doubles; `printf` of doubles. The other double math functions (`exp`, `sin`, `pow`, …) keep
  the kernel on the CPU tiers.
- Checked before CI: the prelude compiled as C++ against the host's doubles on 20 million
  random and special operands (subnormals, infinities, NaNs, ties, cancellation, conversion
  limits) for every function, 0 differences; deliberately broken rounding, sticky bits, carries,
  normalization and conversions were caught (the few survivors change nothing observable); and the
  generated MSL of seven test kernels compiled as C++ and run thread by thread against the
  compiled tier: 364,553 values, 0 differences. `test_metal_backend` gains `darith`, `dcmp`,
  `dconv`, `dloop`, `dmixed`, `datomic`, `dfn`, `dsum` and `dshfl` and a double line in its
  `printf` kernel.
- On the CI's Apple GPU (run 51031754138) every double case matches after two fixes the local
  C++ harness could not see: Apple's compiler takes no struct in `as_type` (the double -> 64-bit
  integer conversions now reinterpret a `uint2`) and `half` is a type name there, not a
  variable name. The harness now rejects both.
- Found on the way: the CPU tiers' conversions to `bool` were wrong (next entry, fixed).

## 2026-12-22 — Metal tier: textures and surfaces

- Texture and surface objects passed to a kernel run on the Metal tier: `tex1Dfetch`,
  `tex1D`, `tex2D`, `tex3D`, vector fetches (`tex2D<float4>`, `tex3D<float2>`, `tex2D<int4>`,
  …), `tex1DLayered`, `tex2DLayered`, `texCubemap`, `texCubemapLayered`, `tex2DLod`,
  `tex2DLayeredLod`, `surf2Dread<float>` and `surf2Dwrite`.
- They are TextureManager's sampling written in MSL (the MSL prelude's texture part), not
  Metal texture objects, so they compute what the CPU tiers compute: element types (half
  through the binary16 codec, 8/16/32-bit integers, sRGB decoding of 8/16-bit unsigned
  texels), clamp / wrap / mirror / border addressing, point, linear, Catmull-Rom cubic and
  anisotropic filtering, normalized coordinates, layers, cube faces, a mip chain's trilinear
  LOD blend. Point sampling and surface reads and writes are exact; the blends run in float
  (Metal has no double) where the CPU tiers use double.
- The launch copies each texture's texels from the TextureManager into a buffer (a mipmapped
  texture sampled at a LOD: its mip chain behind a table of the levels' offsets) and writes
  its descriptor into the argument block; a surface's elements are copied in, and back when
  the kernel writes it. GPU tiers first bring back the allocations they hold, as for the
  Vulkan tier. `double` textures and surfaces, and a mipmapped texture sampled both with and
  without a LOD, are declined (they run on the CPU tiers).
- Checked before CI by compiling the generated MSL as C++ against TextureManager: 1.17
  million fetches, reads and writes over every element type, address mode, filter,
  coordinate kind, layered / cube / mip texture and surface type — point sampling exact,
  blends within a quarter of the test's tolerance; 13 deliberate bugs in the MSL (mirror and
  wrap addressing, border colour, sRGB, cubic weights, anisotropic step, mip blend and layer,
  vector channel bound, unsigned surface writes, a cube face, layer clamp, half decoding) all
  fail that check. On the CI's Apple GPU `test_metal_backend` runs the Vulkan tier's texture
  tests: 256 type / mode / filter / coordinate combinations, 48 vector-fetch, 48 layered /
  cubemap / LOD and 16 mipmapped combinations and 8 surface types, all matching the compiled
  tier, and the declined cases.

## 2026-12-22 — Metal tier: device `printf`

- `printf` runs on the Metal tier, in kernels and `__device__` helpers. Each call is a
  generated function that reserves its record's words with an atomic add on the record
  buffer's count and, when the record fits, writes the call's index and the argument words
  (C's variadic promotions: `int`, `unsigned`, 64-bit integers as two words, `float` and
  `__half` as the float's bits; a string literal stays on the host). The host formats the records after the launch,
  in the order the GPU reserved them; one thread's lines keep program order. The buffer is
  1 MiB (CUDA's default `cudaLimitPrintfFifoSize`; `VGRE_METAL_PRINTF_BYTES` changes it), and a
  record that does not fit is dropped whole. Nothing is printed for a launch the GPU fails, so
  a launch that then runs on the CPU tier prints once.
- The Vulkan and Metal tiers share the record format and its formatter
  (`common::DevicePrintfCall`, `emitDevicePrintfRecords`, `devicePrintfBufferBytes` in
  `device_printf.h`). A record's first word is now the call's index + 1, so a record the full
  buffer never received (its words still zero) ends the output; before, such a record could
  print as call 0 with zero arguments when the buffer filled mid-reservation.
- `test_metal_backend` runs the Vulkan tier's printf test on the Apple GPU: every argument
  type, the returned count, a helper and a loop, the lines equal to the compiled tier's, each
  thread's in program order, and a 4 KiB buffer keeping whole records only.

## 2026-12-22 — Metal tier: `__activemask`, `__match_any_sync`, `__match_all_sync`

- The Metal tier runs `__activemask()` (a ballot of the SIMD-group's active lanes),
  `__match_any_sync` and `__match_all_sync` on 32-bit ints, floats (bit patterns: `0.0f` and
  `-0.0f` differ, NaNs with the same bits match) and 64-bit ints (compared as two 32-bit words;
  the loop carries only 32-bit masks, as Apple's Metal compiler needs). `__match_any_sync` takes
  one group of equal values per pass: the lowest lane not yet matched broadcasts its value
  (`simd_shuffle`) and a ballot gives every lane holding it the group's mask. Both work over the
  lanes in the mask that execute the call, so they also run in divergent branches with a
  partial mask. New `test_metal_backend` cases `wmatch` and `wactive` check them against a host
  reference: full, partial and half-warp masks, a divergent branch, a partial last warp.

## 2026-12-22 — Metal tier: 64-bit atomics

- 64-bit integer atomics (`atomicAdd`/`Sub`/`Min`/`Max`/`And`/`Or`/`Xor`/`Exch`/`CAS` on
  `long long` / `unsigned long long`) run on the Metal tier, in device and threadgroup memory
  and on struct members. They work as on the Vulkan tier where 64-bit integers are emulated,
  on the value's two 32-bit words:
  - an add / sub / and / or / xor whose value is unused is two 32-bit atomics, with the carry
    or borrow passed to the high word;
  - every other one runs under a spin lock. A word of a lock buffer (4096 hashed from the
    device address, 1024 per threadgroup) is taken and released in one loop iteration, and
    only the first active lane of a SIMD-group (`simd_is_first`) tries each time, so no lane
    waits on its own SIMD-group. The old value is one snapshot.
  - The loop carries the value as two 32-bit words and computes on them: add and sub with
    carry and borrow, and signed or unsigned compares as word pairs. The first version
    carried a `ulong` and did `ctz` on a 64-bit ballot; Apple's Metal compiler failed every
    such kernel ("Compilation failed" creating the pipeline), and the compiler service then
    failed later kernels too.
  - A device-scope `atomic_thread_fence` (MSL 3.2) follows taking the lock and precedes
    releasing it, so the next holder reads what the last one wrote. With relaxed atomics
    alone, the CI Apple GPU lost one of 6000 locked adds on a word. A new case `i64hot`
    runs 8,192 locked adds and maxes on one word and checks the results exactly.
  - Locked atomics on one address run one at a time. With 262,144 and with 32,768 threads on
    one word, the CI GPU's command-buffer watchdog stopped the launch, which failed (reported,
    not silently wrong). Test-and-test-and-set (reading the lock before trying the
    compare-and-swap) was tried and dropped: a relaxed load of the lock can be served from a
    cache that does not see the release, and on the CI GPU it turned the 6000-thread
    `i64atomic` into a watchdog timeout. Taking the lock takes a compare-and-swap every time.
  - A kernel with both kinds is generated with every one under the lock.
- The runtime binds the lock buffer (zeroed words shared by every launch; zeroed again after a
  GPU error) at the index after the kernel's pointer buffers.
- Checked locally:
  - the generated helpers, compiled as C++ with shims, on 8 threads × 200,000 operations: a
    a split add with carries, locked tickets, a locked add that carries, a signed max and a
    compare-and-swap loop are exact; removing a carry, the lock acquisition or the signed
    compare fails them;
  - translation checks that statements split, that min/max and used old values lock, and that
    a mixed kernel locks everything.
- `test_metal_backend` gains the Vulkan tier's 64-bit atomic cases on the CI Apple GPU:
  - `i64atomic`, `i64split`, `si64split`, `si64atomic` and `i64hot`, compared with the
    compiled tier;
  - `i64lock`, used old values under contention, checked by its invariants.

## 2026-12-22 — LLVM JIT: block-shared `__shared__` memory and `__half` operators

CI's CPU-only LLVM builds run kernels on the LLVM JIT by default (a hardware GPU routes them
elsewhere, so this did not show locally). `CudaHalfUpdate` failed there and exposed:

- `__shared__` declarations the JIT's source rewrite does not lay out became per-thread
  variables, so a thread reading another thread's element after `__syncthreads()` got
  garbage. This covered `__shared__` scalars, multi-dimensional arrays, and arrays of a type
  missing from its size table (`__half`, `bool`, CUDA vector types, user structs).
  - The table now covers `bool`, `__half` and `__half2`, checked by `static_assert` in the
    generated code, and qualified types (`const T`).
  - `llvmJitLaysOutShared` tells the runtime when a kernel has any other `__shared__`
    declaration. Such a kernel runs on the from-scratch tiers.
  - If such a kernel reaches the JIT anyway, it fails to compile with the reason instead of
    running per-thread.
- The JIT's `__half` (`cpu_cuda_fp16.h`) had compound assignment but no `++`/`--` or unary
  `-`/`+`. They are added as cuda_fp16.hpp defines them (`++h` is `h = __hadd(h, 1)`).
- The JIT's disk cache key now includes a fingerprint of the headers kernels compile against
  (the paths and contents of the include tree passed to Clang). Before, editing
  `cpu_cuda_fp16.h` or any other runtime header left cached kernels in use, compiled against
  the old definitions. A mutation of `__half` `++` passed with a warm cache until this
  change.
- New test `LlvmJitShared`: seven shared shapes, with the LLVM JIT selected in LLVM builds,
  plus direct checks of `llvmJitLaysOutShared`. `CudaHalfUpdate_llvm` runs the update test on
  the JIT.
- An out-of-range float converted to `char`/`short` is undefined in C++. The LLVM JIT follows
  the host compiler, so `CudaHalfUpdate` checks saturation only on the from-scratch tiers,
  which define it as saturation.
- Metal test fixes:
  - `halfconv` now compares copied NaN halves as equal. The Apple GPU keeps a copied NaN's
    payload, as CUDA does; the CPU tiers quieten it.
  - `test_metal_no_copy` uses 4400-byte allocations. macOS's allocator rounded 4000-byte
    ones up to whole 4096-byte blocks, so none started inside a page.

## 2026-12-21 — CPU tiers: `__half`, `char` and `short` updates

The Metal tier's `halfconv` case, the first run of these forms outside the CPU tiers, disagreed
with the compiled tier, and the GPU was right. Fixes:

- **PTX interpreter:**
  - `++`/`--` on a `__half` added 1 to its 16 bits; it now adds 1.0 to its float value and
    rounds back.
  - `char` / `short` values were never narrowed in their 32-bit registers (`unsigned char`
    255 + 1 gave 256, `char` 127 + 1 gave 128, `(unsigned char)x` kept every bit). Every
    conversion to them, and `++`/`--`, now wraps to the width (zero- or sign-extended), and a
    float converted to them saturates to their range like the other tiers.
- **Compiled tier:** `++`/`--` did not narrow the variable to its type, so a `__half` or `float`
  kept extra precision and a `char` / `short` did not wrap.
- **SSA tier**, the default on x86-64: `__half` values were treated as 16-bit integers. A float
  expression stored to `__half` memory (`o[i] = s + t`) wrote the float's low bits, usually 0.
  Kernels with `__half` values now run on the compiled tier, which models them.
- **LLVM builds:** the Clang prelude declared `__half` as a bare struct, so a kernel using
  `__half` operators, conversions or intrinsics failed to register. It now declares what
  cuda_fp16.hpp gives.
- New test `CudaHalfUpdate` runs `__half` assignment, compound assignment and `++`/`--`, plus
  narrow-int wrap-around and float saturation, on the default, compiled, interpreter and SSA
  tiers against a host reference built on the CPU codec. Removing any of the seven fixes fails
  it.
- The Metal test kernels now use forms nvcc accepts: no `__half` mixed with an int or float
  operand.

## 2026-12-21 — Metal tier: `__half`

- Kernels with `__half` now run on the Metal tier, as on the CPU tiers:
  - binary16 values in memory, parameters, `__shared__` arrays and struct members;
  - arithmetic and comparisons on their float value;
  - every store, assignment (`+=`, `-=`, `*=`, `/=`, `++`, `--` too), cast, argument and return
    rounded to half;
  - the CPU tiers' `__half` intrinsics, transcendental ones computed with MSL's precise float
    functions and rounded.
- In MSL a `__half` is a struct holding its bits, converted only by `vgre_h2f` / `vgre_f2h`, the
  CPU tiers' codec (`xla/half.h`: round to nearest even, subnormals, overflow to infinity) in
  integer operations. A missed conversion fails the Metal compiler instead of computing another
  value, and the bits do not depend on the GPU's own conversions.
- Checked locally: the MSL codec text, compiled as C++, matches the CPU codec for all 2^32 floats
  and all 65536 halves (a tie or subnormal mutation of it fails).
- `test_metal_backend` gains two GPU-vs-compiled-tier cases:
  - `half`, the Vulkan tier's `__half` kernel;
  - `halfconv`, all 65536 bit patterns through copies, widening and narrowing, plus float
    ties, subnormals, overflow and NaN, compound assignment, a helper's parameter and return,
    `__shared__` halves and a struct member.
- These cases only run on the macOS CI runner (no Apple GPU locally).

## 2026-12-21 — Metal tier: zero copy

- By default the Metal tier hands the GPU each allocation's own pages:
  `newBufferWithBytesNoCopy` over the whole pages that hold it, with pointers into it adding the
  allocation's offset in its first page. Apple GPUs share the host's memory and shared buffers
  are coherent at command-buffer boundaries, so a launch neither uploads nor downloads anything.
  - The runtime's allocations are wrapped once and kept between launches; the residency hooks
    leave them alone, and a free drops the buffer.
  - Other allocations, and every allocation under `VGRE_METAL_RESIDENT=0`, are wrapped per
    launch.
  - Where Metal declines the pages, the copies come back. `VGRE_METAL_NO_COPY=0` turns zero
    copy off.
- A GPU error after a launch wrote memory in place leaves that memory changed, so the launch
  can no longer run again on the CPU tier from its inputs. `MetalKernel::lastFailureWroteInPlace`
  reports it and the engine fails the launch with `ERR_LAUNCH_FAILURE`, as CUDA does. The
  Vulkan tier's host-import path does the same (`VulkanKernel::lastFailureWroteInPlace`: the
  dispatch was submitted and an imported allocation it writes may have changed); a failed
  Vulkan launch that wrote nothing in place still falls back to the next tier. Neither failure
  path has been run: no test can make a GPU fail on demand without resetting it.
- On the CI Apple GPU, mutation branches of the zero-copy code (pointer offset dropped or doubled,
  per-launch wrapping off) failed `MetalNoCopy` / `MetalNoCopyPerLaunch`. A length not rounded
  to whole pages survived: that GPU accepts it.
- `test_metal_no_copy` (macOS CI GPU; run kept in place and, as `MetalNoCopyPerLaunch`, wrapped
  per launch) covers:
  - a three-launch chain with no uploads or downloads;
  - a partial H2D copy and a memset between launches;
  - pointers at an offset;
  - a freed and re-made allocation.
  `test_metal_residency` sets `VGRE_METAL_NO_COPY=0` to keep testing the copying path.
- This change has only been compiled and run on the macOS CI runner (no Apple GPU locally). The
  Apple-only code was syntax-checked here.

## 2026-12-21 — Native JIT lanes: gathers and per-lane shifts on SSE

- On SSE-only hosts (4 lanes; for example x86-64 code under Rosetta 2) gathers and shifts by a
  per-lane count no longer keep a kernel scalar. The lanes go to vector slots and each lane is one
  scalar `mov eax, [base + idx*4]` or `shl` / `sar eax, cl` (the CPU masks the count, as in the
  scalar code), then the result lanes are reloaded. 4-lane code runs no masked bodies, so every
  lane is a thread that performs the load.
- `test_cuda_native` with 4 lanes forced: the int fuzzer's kernels all vectorize (500 of 500, up
  from 440); the lane table expects gathers, transpose and per-lane-shift bodies at 4 lanes; the
  edge-case check compares shift counts of 32 and more at 4 lanes too. Mutations caught: lane 0's
  index or count used for every lane, lanes reversed, `>>` as `<<`.

## 2026-12-21 — Native JIT lanes: libm calls

- A libm call no longer drops a kernel to one thread per pass. This covers `expf`, `logf`,
  `sinf`, `cosf`, `floorf`, `ceilf`, `exp2f`, `log2f`, `tanhf`, `erff` and `powf`.
- The vector loop calls the very function the scalar code calls, once per lane, so results stay
  bit-identical. The rest of the body runs in lanes.
  - The live vector registers and the argument lanes go to vector slots.
  - Each lane is passed as a double in xmm0 (xmm1 for `pow`), in the scalar code's call frame,
    below the slot area. `vzeroupper` comes first.
  - Results are written back over the argument lanes and reloaded.
- `test_cuda_native`:
  - The float vector fuzzer's kernels vectorize 590 of 600 (548 before), bit-identical to the
    scalar loop, in both ABIs.
  - The lane table expects `expf` and a `tanhf` / `powf` / `logf` / `erff` body vectorized.
  - Mutations caught by the trig / pow checks against the compiled tier: lanes swapped, live
    registers not saved, `pow`'s exponent taken from lane 0. Dropping the call frame crashes.
- Measured on the Alder Lake laptop, 8 AVX2 lanes vs the scalar loop, 4M elements:
  - `expf` 2.07×;
  - GELU with `tanhf` 1.75×.
  At 64K elements the gains are 1.34× and 1.55×.

## 2026-12-21 — Native JIT lanes: integer division and modulo

- `/` and `%` on int lanes no longer drop a kernel to one thread per pass (2-D index math such as
  `row = i / W; col = i % W`). `X64::idivLanes` widens each half of the lanes to double, divides,
  truncates (`cvttpd2dq`) and joins the halves, in place, at every width (SSE2, AVX, AVX-512).
  - The quotient is exact for 32-bit operands: the rounding error, under 2^-21/|b|, never reaches
    the 1/|b| that separates a non-integer quotient from an integer.
  - The scalar code's guards hold per lane: a zero divisor gives 0, `INT_MIN / -1` is `INT_MIN`
    and `INT_MIN % -1` is 0. `%` is `a - q*b`, with `a` kept in a vector spill slot.
- An int operation whose operands are the same in every lane (`n / w`) is computed once per pass
  by the scalar code and broadcast, so it costs one vector register however deep it is.
- `+ * & | ^` evaluate the operand needing more registers first (Sethi–Ullman order; they
  commute on wrapping ints), so the six-register budget fits nested index arithmetic.
- `test_cuda_native`:
  - The int fuzzer's kernels now all vectorize (500 of 500, up from 472).
  - The lane table expects division, a transpose index and an index that only fits when its
    operands are reordered.
  - The edge-case check divides `INT_MIN`, `INT_MAX` and other values by 0, -1 and other
    divisors, comparing vector and scalar loops bit for bit.
  - Mutations caught: zero-divisor guard dropped, `%` adding, dividend not saved, low-half
    divide dropped (encoding check), no operand reordering (lane table).
- Measured on the Alder Lake laptop, 8 AVX2 lanes vs the scalar loop, 4M elements:
  - transpose through `i / w`, `i % w` and a gather 1.57× (it stayed scalar before the reordering
    and broadcast changes);
  - `w[i] / 37 + w[i] % 11` 1.78×.

## 2026-12-17 — Native JIT lanes: float→int casts, per-lane shift counts, gathers

- Kernels with these constructs no longer drop to one thread per pass on x86-64. Each form
  is the per-lane twin of the scalar code:
  - **`(int)` of a float:** `cvttps2dq`, then lanes ≥ 2^31 are flipped to `INT_MAX` and NaN
    lanes cleared (the scalar code's saturation). Every width, SSE included.
  - **Shifts by a per-lane count:** `vpsllvd` / `vpsravd` on AVX2 / AVX-512, with the count
    masked to 5 bits as `shl` / `sar cl` masks it.
  - **Loads at any per-lane int index:** `vgatherdps` / `vpgatherdd` on AVX2 / AVX-512,
    reading only the lanes of the enclosing `if` / loop mask. Uniform indices under a mask
    that may be empty also gather now, so they vectorize instead of staying scalar.
- New encodings are checked against llvm-mc in `vectorEncodingSelfTest` (SSE / AVX2 /
  AVX-512, with the AVX-512 forms still not executed locally).
- `test_cuda_native`:
  - The int fuzzer generates the three forms.
  - The lane table expects them vectorized.
  - A new edge-case check compares the vector and scalar loops bit for bit on shift counts
    ≥ 32, casts of NaN / ±inf / values past ±2^31, and masked gathers whose inactive lanes'
    indices are far outside the data.
  - Mutations caught: gather scale wrong, NaN or `INT_MAX` fix dropped (the quant suite's
    saturating reference also fails), count not masked, `>>` logical, gather mask ignored
    (segfault).
- Measured on the Alder Lake laptop, 8 AVX2 lanes vs the scalar loop (best of 7, noisy
  between runs), 4M elements:
  - embedding-style gather 1.40×;
  - float→int quantize 1.42×;
  - 4-bit unpack by per-lane shift 2.08×.
  At 64K elements the gains are 1.55–2.04×.

## 2026-12-17 — Batched calls sync only what their pointer arrays point to

- `VGRE_PTR_ARRAY(array, count)` inside `VGRE_HOST_ARGS` (`vgre/core/device_residency.h`): the
  pointer array itself is synced for reading first (it may be device memory), then the
  allocation each entry points into, written unless the entries point to const; a run of
  identical entries is synced once. 35 more entry points use it: cuBLAS `gemmBatched` (S / D /
  C / Z / H / `Ex`), `cublasGemmGroupedBatchedEx` (the arrays' length is the sum of the group
  sizes), `trsm` / `syrk` / `syr2k` / `trmm` / `symm` / `trsv` / `hemm` / `herk` / `her2k`
  `Batched`, and cuSOLVER `geqrf` / `potrf` / `getrf` / `getrs` `Batched`. 451 entry points now
  sync only their operands.
- `ApiHostAccessHooks` requires every pointer-array parameter to be listed as
  `VGRE_PTR_ARRAY(name, count)` with entries pointing to plain values; a plain pointer to a
  pointer still does not compile.
- `test_vulkan_residency` / `test_metal_residency`: `cublasSgemmBatched` with its three pointer
  arrays in device memory and entries pointing into GPU-written allocations gives the right
  result, brings back only those two allocations and leaves an unrelated one on the GPU.
  Mutations caught: the full hook back, entries not synced, entries marked read-only, `Carray`
  dropped from the list (rejected by the source check).

## 2026-12-17 — cublasLtMatmul syncs only its operands and its descriptor's pointers

- `VGRE_LT_OPERANDS(...)` (`src/api/cublaslt/cublaslt_state.h`): `cublasLtMatmul` lists its
  pointer arguments and its matmul descriptor as `vgre_lt::desc(d)`. The descriptor's bias and
  A / B / C / D scale pointers are synced for reading, its amax and epilogue-aux pointers as
  written; nothing else. Matrix layouts and preferences hold no pointers. A descriptor passed
  bare does not compile. 416 entry points now sync only their operands.
- `ApiHostAccessHooks` takes its operand macros from one table (`VGRE_SPARSE_OPERANDS`,
  `VGRE_LT_OPERANDS`) and requires every named descriptor of the macro's kind to be wrapped.
- `test_cublaslt` installs a recording hook set (the interface the Vulkan and Metal tiers use)
  and checks a matmul with bias, epilogue-aux, amax and A-scale pointers syncs each operand in
  the right direction, never syncs everything, leaves an unrelated buffer alone and still gives
  the right result. (cublasLt is built only into `libvgre_cudart`, so the GPU residency tests
  cannot call it.) Mutations caught: the full hook back, descriptor reads skipped, aux / amax
  marked read-only, `D` or the descriptor dropped from the list (also rejected by the source check).

## 2026-12-17 — cuSPARSE's generic API syncs only its descriptors' arrays

- `VGRE_SPARSE_OPERANDS(...)` (`src/api/cusparse/cusparse_state.h`): a generic-API call lists
  its pointer arguments and its matrix / vector descriptors as `vgre_sp::in(d)` (read) or
  `vgre_sp::out(d)` (may be written); each descriptor's device arrays (the sparse formats'
  offsets, indices and values as the descriptor holds them, dense values, sparse-vector
  indices and values) are synced and
  nothing else. 24 calls use it: SpMV, SpMM (CSR, BSR, batched), SDDMM, SpGEMM and SpGEMMreuse,
  SparseToDense / DenseToSparse, SpVV, Axpby, Gather, Scatter, Rot, SpSV and SpSM solve. A
  descriptor passed bare does not compile.
- A parameter without a name cannot be used by the body, so it cannot reach memory:
  `ApiHostAccessHooks` skips such parameters, and 82 more entry points (buffer-size queries and
  calls with unused pointer parameters) moved from the full hook to `VGRE_HOST_ARGS`. In all,
  415 entry points sync only their operands. cuSPARSE's SpGEMM / SpSV / SpSM algorithm
  descriptors are allowed: VGRE keeps their state in host vectors and flags.
- `test_vulkan_residency` / `test_metal_residency`: `cusparseSpMV` with a diagonal CSR matrix
  whose values are a GPU-written allocation, writing into another GPU-written allocation, gives
  the right result and leaves an unrelated allocation on the GPU. Mutations caught: SpMV back to
  the full hook, matrix arrays not synced, the output marked read-only, `vecX` dropped from the
  list (rejected by the source check).

## 2026-12-16 — Every library's pointer-operand calls sync only their operands

- `VGRE_HOST_ARGS` now covers 309 entry points: the 201 cuBLAS calls and 108 cuDNN (activation,
  convolution, batch normalization, pooling, softmax, LRN, CTC loss, spatial transformer,
  tensor ops), cuSOLVER (factorizations and solvers), cuFFT (`cufftExec*`),
  cuRAND (`curandGenerate*`) and legacy cuSPARSE (`csrmv`, `csrmm`, `axpyi`) calls. Entry
  points with unnamed pointer parameters keep the full hook.
- `ApiHostAccessHooks` enforces the rule for `VGRE_HOST_ARGS`: every pointer parameter named and
  pointing to plain values, no handle that holds device pointers (cuSPARSE generic-API
  descriptors; cuDNN dropout, RNN, attention, multi-head-attention, backend and fused-op
  descriptors; cublasLt; NCCL communicators; cufftXt descriptors), and none in cuDNN's backend,
  graph, RNN, attention and dropout files or cufftXt, whose handles are passed as `void*`.
- `test_vulkan_residency` / `test_metal_residency`: `cudnnScaleTensor` on `y` while `z` holds
  GPU results scales `y` correctly and leaves `z` on the GPU. Mutations caught: the cuDNN call
  back to the full hook; `VGRE_HOST_ARGS` in `cudnnDropoutForward` and in `cusparseSpMV`
  (rejected by the source check).

## 2026-12-16 — Graph launches sync per node

- A graph launch no longer brings every GPU-resident allocation back when it is enqueued (the
  nodes run later, on the stream, so that sync could also come too early). Each node now syncs
  what it touches when it runs: memcpy nodes through `MemoryManager`'s hooked copies, memset
  nodes their fill's extent, kernel nodes on a GPU tier through the engine's launch (CPU tiers
  sync there too), JIT kernel nodes everything. Host and conditional callbacks follow CUDA's
  rule. `cudaGraphLaunch`, `cuGraphLaunch` and `vgre_graphLaunch` are exempt in
  `ApiHostAccessHooks`.
- Fixed: graph fusion's merged pair of H2D copies (a host node, after
  `VGRE_GRAPH_FUSION_THRESHOLD` replays) wrote device memory with a raw `memcpy` and no
  residency hook; it now marks both ranges stale first.
- `test_vulkan_residency` / `test_metal_residency`: a kernel → memset → kernel → D2H graph
  replayed four times gives the right results, its kernel nodes run on the GPU and an allocation
  outside the graph stays on the GPU; two H2D copy nodes into GPU-written allocations, replayed
  past fusion, reach the GPU. Mutations caught: the launch-wide hook restored, the memset
  node's hook dropped, the fused node's hooks dropped.

## 2026-12-16 — cuBLAS calls sync only their operands

- `VGRE_HOST_ARGS(p...)` (`vgre/core/device_residency.h`): an entry point whose operands are
  all pointer arguments names them, and only the allocations they point into are synced with
  the GPU tiers' resident copies (a pointer to const is read; any other is read and written).
  201 cuBLAS entry points use it — level 1/2/3, packed and banded, `geam`/`dgmm`, strided
  batched and the `*Ex` calls, real and complex — so a cuBLAS call between kernel launches no
  longer brings every GPU-written allocation back and re-uploads all of them. The pointer-array
  batched calls (`cublasSgemmBatched`, `cublasGemmBatchedEx`, …) keep `VGRE_HOST_ACCESS()`;
  a pointer to a pointer does not compile in `VGRE_HOST_ARGS`.
- `ApiHostAccessHooks` accepts `VGRE_HOST_ARGS` only when it names every pointer parameter and
  none is an array of pointers. `test_vulkan_residency` and `test_metal_residency`: a
  `cublasSscal` on `y` while `z` holds GPU results brings back only `y` (1 download, then 1
  upload); `z` stays on the GPU. Mutations caught: `cublasSscal` back to the full hook, the
  write flag dropped (stale `y` on the GPU), `C` left out of `cublasSgemm`'s list.

## 2026-12-16 — Metal-resident device memory

- The Metal tier keeps the runtime's `cudaMalloc` allocations in shared-storage Metal buffers
  between launches under CUDA's memcpy rule, like the Vulkan tier's GPU-resident memory: a launch
  copies in only what the host changed since the GPU last held it, and what a kernel writes stays
  in the buffer until `cudaMemcpy`/`cudaMemset`, a CPU-tier kernel, a library call or any other
  API entry needs it. Managed memory is never resident; `VGRE_METAL_RESIDENT=0` turns it off.
  When a buffer cannot be made, the allocations the launch does not use are written back and
  released, and the launch retries; failing that, the allocation is copied in and out as before.
- `vgre/core/device_residency.h` holds one hook set per GPU tier: host accesses reach every
  tier, and a Vulkan or Metal launch first syncs what the other tier holds of its allocations, so
  kernels of both tiers can share memory on a Mac with MoltenVK.
- `test_metal_residency` (ctest `MetalResidency`, printed by the macOS CI job): on the runner's
  Apple GPU a chain of three launches makes 2 uploads and no download; host copies, partial
  H2D copies, memsets, D2D copies, a CPU-tier kernel, a cuBLAS call and Vulkan-tier kernels
  between Metal launches all see the GPU's results; a freed allocation's buffer is released
  without a copy back; managed memory gets no buffer.

## 2026-12-16 — Metal GPU tier (Apple GPUs without MoltenVK)

- `VGRE_EXEC_BACKEND=metal` runs CUDA-C kernels on Apple GPUs through Metal directly.
  `src/compiler/frontend/msl_codegen.cpp` writes the AST out as Metal Shading Language: pointer
  address spaces are inferred from what they point into, `__device__` helpers are instantiated
  per combination of pointer-argument spaces and read the built-in indices from a context
  argument, `__shared__` variables become kernel-scope `threadgroup` variables (`extern
  __shared__` views the launch's threadgroup memory), structs and vector types keep the
  front-end's layout through explicit padding checked by `static_assert`, atomics map to MSL's
  relaxed atomics (float add / exchange, `atomicCAS`, `atomicInc` / `atomicDec` as
  compare-exchange loops), warp intrinsics to 32-wide SIMD-group functions, and math to MSL's
  precise functions with fast math off.
- `src/compiler/frontend/metal_kernel.cpp` compiles the source with the system's Metal compiler
  and runs it through the Objective-C runtime (`objc_msgSend`; Metal.framework, Foundation and
  `libobjc` opened at run time), so the tier builds on every platform and reports "no Metal
  device" off Apple. Each distinct argument allocation is copied into one shared-storage
  buffer (pointers into it bind at their byte offsets), and allocations written through
  non-const pointers are copied back; a launch the tier cannot run faithfully leaves memory
  untouched and runs on the CPU tier. In LLVM builds the mode is routed through the engine like
  `vulkan`.
- `test_metal_backend` (ctest `MetalBackend`): translation and rejection checks on every
  platform; on Apple, 15 kernels — saxpy, integer control flow with `switch`, bit operations,
  integer intrinsics, a shared-memory reduction, dynamic shared memory, global and shared
  atomics, `atomicInc`/`atomicDec`, structs / `float4` / by-value struct / 8-, 16- and 64-bit
  types, two math sets, a 2-D shared-tile transpose with helpers on shared / global / per-thread
  pointers, warp shuffles / votes / reductions on a 2-D block and on a partial warp, and two
  pointers into one allocation — run on the GPU and on the compiled tier (or a host reference)
  and agree, declined launches leave memory untouched, and the engine route runs a kernel on the
  GPU. The macOS CI job prints the test's output.
- Fixed `__shfl_xor_sync` with a lane mask reaching past `width` on every tier (interpreter,
  compiled, SSA native and evaluator, Vulkan, and the LLVM path's `cpu_cuda_warp.h`): the
  source lane was taken inside the caller's segment (`(lane % width) ^ mask`, own value past
  it — the LLVM path wrapped it), where PTX `shfl.bfly` and CUDA read lane `lane ^ (mask & 31)`
  whenever it is at or before the end of the caller's segment (an earlier segment is readable)
  — found by the Metal tier, which follows PTX, disagreeing with the CPU tiers. `xor 5` at width
  4 on lane 4 now reads lane 1. Covered on the interpreter, compiled and SSA tiers by
  `CudaWarpShuffle` (and `CudaWarpShuffleSsaEvaluator`, the SSA evaluator) and on Vulkan by
  `VulkanBackend`'s warp cases.

## 2026-12-16 — GPU-resident device memory on discrete GPUs (CUDA's memcpy rule)

- On a Vulkan device that cannot use host memory in place (no `VK_EXT_external_memory_host`:
  discrete GPUs), every launch copied each argument allocation to the GPU and back. Launches
  through the runtime now keep `cudaMalloc` allocations in device-local memory between
  launches. An allocation is uploaded on first use or after the host changed it, through a
  staging buffer in 64 MB chunks with transfer commands. What a kernel writes stays on the GPU
  until the host needs it.
- The host reaches device memory only through VGRE (CUDA's rule), so every such path tells the
  GPU tier first (`vgre/core/device_residency.h`):
  - `MemoryManager`'s H2D / D2H / D2D copies and the memsets bring back or invalidate just
    their range;
  - allocation and free drop the GPU copy;
  - CPU-tier, cooperative and graph launches bring everything back and mark it for re-upload;
  - so does every other CUDA runtime / driver / library / C API entry point.
- That last point is 892 entry points, each starting with `VGRE_HOST_ACCESS()`. The
  `ApiHostAccessHooks` test scans the sources and fails on any exported definition without
  it, apart from a stated list of entry points that never touch device contents or handle
  them precisely.
- Managed memory is never resident. `VGRE_VULKAN_RESIDENT=0` turns residency off, for
  programs that dereference device pointers on the host.
- `test_vulkan_residency` runs with host import off, so the Intel Iris Xe and lavapipe here
  (and lavapipe / MoltenVK in CI) take the discrete-GPU path. It covers a three-launch
  chain (2 uploads, no downloads until the D2H copy), partial H2D, memset, D2D, a CPU-tier
  kernel, `cublasSscal`, free and reallocation, and managed memory. 13 mutations (each hook
  and state transition) fail it.
- Two fixes found on the way, both from the LLVM build's run of the test:
  - JIT builds launch C-API kernels registered with `VGRE_EXEC_BACKEND` through a separate
    dispatch (`kernel_backend_dispatch.cpp`), which now syncs resident memory too.
  - The engine's synchronous tiers (the GPU tier, and the CPU tiers without LLVM) now wait
    for work already queued on the launch's stream, such as asynchronous LLVM-JIT launches
    and copies, before they read device memory. Scheduler workers (graph and stream tasks)
    don't wait, since they already run in order.
- `test_vulkan_backend`'s engine sections now reach `vgre_malloc` memory through
  `vgre_memcpy` / `vgre_memset`, as a CUDA program must. They had dereferenced it directly,
  which failed once the device was treated as discrete (`VulkanBackendInt64Emulated`).
  `test_stream_concurrency` did the same and now uses `cudaMemcpy`. With host import off for
  the whole run (every test as on a discrete GPU), all 449 tests of the LLVM-free build and
  all 467 tests of the LLVM build pass.
- Not measured on a discrete GPU: there is none on the local machine or the CI runners.

## 2026-12-16 — MXFP4 decode on Arm: no register spills in the NEON strip

- The NEON MXFP4 decode GEMV kept 16 accumulators for a 64-column strip. With their
  decoded weights that needed more than the 32 vector registers, so clang spilled,
  reloaded and rotated registers inside the k loop (seen in the generated code; CI builds
  with the same clang 18).
- The strip now runs as two 32-column halves of 8 accumulators each, and reads its code
  bytes as two 64-bit words per half with the table indices extracted from them: 18 loads
  per 32 columns instead of about 35, and no spills. Every column's operations and their
  order are unchanged, so results stay bit-identical. `test_mxfp4` checks this, and all six
  index and offset mutations make it fail.
- `bench_roofline` on the arm64 CI runner: 43.4 → 52.6 GFLOP/s (34% → 41.5% of the bound;
  same runner class, two samples, ternary unchanged at 79).

## 2026-12-16 — Exact-math GPU kernels keep the sign of zero on Mesa

- Mesa's shader compiler (Intel ANV and lavapipe here) rewrites a float select between
  −1.0 and ±0.0 (or 1.0 and −0.0) into ±(float)c, by value. As a result,
  `x < 0.0f ? -1.0f : 0.0f` returned −0 where the CPU tiers return +0. That broke the
  bit-identity that default-on GPU selection (§3.3) relies on, on Linux machines with
  Intel or AMD GPUs.
- The rewrite ignores the signed-zero-preserving execution mode, and constants reach the
  select through `?:`, `if`/`else` and variables. So exact-math kernels now read zero float
  literals, and integer zeros used as floats, from a launch-header push-constant word that
  is always 0 (`kSpirvPcZeroOffset`; user parameters start at byte 28).
- `test_vulkan_backend` checks eight forms over 262,144 inputs bitwise on Iris Xe and
  lavapipe. Removing either half of the change fails it.

## 2026-12-16 — Fused HLO regions on the Vulkan tier

- A fused region whose elementwise nodes share the root's indices now also runs as a
  Vulkan kernel (`src/xla/fusion_gpu.cpp`). Its inputs can be materialized values read at
  those indices, scalars, or values read through a Broadcast / Transpose / Slice /
  Reverse / DynamicSlice map; the map's index arithmetic is generated into the kernel, and
  the dynamic start is passed at run time. That covers a GEMM's bias + activation epilogue
  written in place into the GEMM output.
- The region is written as CUDA-C: one thread per element, a grid-stride loop past 65,535
  blocks, and the evaluator's scalar operations in the same order. VGRE's own exp / tanh /
  log / logistic / erf are spelled out from + − × ÷, compares and bit casts. It is lowered
  in exact-math mode, so results are the CPU's bits except that a NaN may carry another
  payload (the same rule as the native JIT).
- pow, fmod, erfc, erfinv, sin and cos are not exact on Vulkan; a region using one stays
  on the CPU, as does a map over a map.
- The tier follows `VGRE_EXEC_BACKEND` as CUDA kernels do:
  - `vulkan` runs every eligible region on the GPU;
  - `auto` (any Vulkan device), or the variable unset on a hardware GPU, chooses per region
    and size by measured time (`TierChooser`; regions of 65,536 elements or more);
  - any other value keeps regions on the CPU.
- The lean `libvgre_nn` has no front-end and keeps every region on the CPU. The Vulkan
  implementation registers itself from libvgre.
- `XlaFusionGpu` covers, on the Intel Iris Xe GPU and on lavapipe:
  - 32 operations over 262,144 inputs spread over all floats plus special values, bitwise;
  - seven graphs: the in-place GEMM + bias + erf-GELU epilogue, transpose / strided slice /
    reverse / dynamic slice / column-broadcast inputs, shared-value DAGs at sizes off the
    block multiple, and a 16.8 M-element grid-stride region;
  - the CPU fallbacks;
  - the measured choice (first evaluation on the CPU, second on the GPU).

  In CI, the Linux jobs run it on lavapipe. On macOS (MoltenVK on the Apple GPU) and
  Windows (lavapipe from mesa-dist-win) the device flushes float subnormals: exact-math
  kernels are declined there, the test reports it (a CI step prints its output), and
  regions stay on the CPU.

  Mutations: 18 of 21 were killed; the other three are equivalent (exp's `>> 1` vs `/ 2`
  split, erf's clamp to [2, 4], one block fewer in the grid-stride grid). The mutations
  also found a lock taken twice when a region fails to lower to SPIR-V; it was fixed
  before commit.
- Measured on the local laptop (12 CPU threads with the AVX region JIT vs the integrated
  Iris Xe, host memory imported, no copies):
  - A compute-heavy 4 M-element region (erf, tanh, exp, log): 21 ms on the GPU vs 23 ms on
    the CPU.
  - The memory-bound `bench_hlo_fusion` graphs are faster on the CPU:
    - silu: 2.4 vs 0.73 ms;
    - 13-op chain: 6.5 vs 4.0 ms;
    - GELU epilogue: 6.2 vs 4.5 ms.
  - The measured choice keeps the memory-bound graphs on the CPU here.
- Two findings on the way:
  - The CUDA-C front-end rounded `f`-suffixed literals twice (strtod, then a cast to
    float), which can change the last bit; it now rounds once (`strtof`; `CudaParser` has
    the 1 + 2⁻²⁴ + ε case).
  - Mesa's shader compiler (ANV, lavapipe) matches a float select between −1.0 and ±0.0
    (or 1.0 and −0.0) by value and rewrites it to ±(float)c, which gives −0 where +0 is
    due, signed-zero-preserving execution mode or not. The region kernels never select
    between such constants: sign is built from integer masks. (CUDA kernels were fixed
    next: see the entry above.)

## 2026-12-16 — MXFP4 NEON register decode: measured, reverted

- The NEON MXFP4 decode GEMV was changed to decode each 16 codes in registers (two
  16-entry `tbl` lookups give the high bytes of the weights' float bits, widened with
  `shll`) instead of loading per-pair products from a table. It was bit-identical and
  passed under qemu, but on the linux-aarch64 CI runner it ran at 30.5 GFLOP/s against
  42.4 before (ternary in the same run: 67.2 vs 69.3), so it was reverted.

## 2026-12-16 — Per-panel GEMM epilogues: measured, not adopted

- A Dot whose only consumer is a fused region taking its output in place was run with
  the region as a per-panel epilogue inside the threaded in-tree GEMM (each row block ×
  column panel processed right after its last K block, while in cache). Results were
  bit-identical, but on the local Alder Lake host the end-to-end times did not change
  beyond noise (with vs without, best of 7–15, alternating runs): dot + bias 3.11 vs
  3.14 ms and dot + bias + erf-GELU 3.99 vs 3.96 ms at 1024 × 512 × 1024; erf-GELU
  47.9 vs 47.2 ms at 4096 × 128 × 4096.
  The epilogue is compute-bound (erf) or too small (bias) for the saved cache traffic to
  show, so the change was not committed; `missingFeatures.md` keeps it as a measurement
  to repeat on a smaller-cache CPU.

## 2026-12-16 — Fused regions as NEON code on AArch64

- `src/xla/fusion_jit.cpp` gained an AArch64 code generator: the same expression compiler
  (register stack of six, Sethi–Ullman order, shared values in frame slots, libm-backed
  ops through the evaluator's scalar callback) emitting 4-lane NEON from its own A64
  encoders, for Linux (mmap RW → mprotect RX, `__builtin___clear_cache`) and macOS
  (`MAP_JIT`, `pthread_jit_write_protect_np`, `sys_icache_invalidate`). Values live in
  v16..v31; exp / tanh / log / logistic / erf keep their intermediates in v0..v7. C's
  `a > b ? a : b` is a compare and a bit select (not `fmax`, whose NaN rule differs);
  floor / ceil / round-half-even / round-half-away are `frintm` / `frintp` / `frintn` /
  `frinta`. Every lane is bit-identical to the evaluator's scalar code, so the
  evaluator's fused regions now run native on AArch64 hosts too (`hostTarget()` reports
  4 NEON lanes).
- `encodingSelfTest` checks all 64 A64 instruction words against llvm-mc's encodings on
  every host. Locally the AArch64 build ran under qemu with an arm64 sysroot:
  `XlaFusionJit` (every op at special and random values, 299 random DAGs, the evaluator
  graphs and tiled regions), `XlaHloElementwiseFuzz`, `XlaHloReduce` and
  `XlaHloParamTakeover` pass; CI runs them on native Arm64 (Linux and macOS), where the
  minimal job now also prints `bench_hlo_fusion`. Mutations, run under qemu: 15 of 16
  caught; the survivor (a logical instead of arithmetic shift splitting exp's exponent) is
  equivalent — the differing top bit never reaches the 9 bits shifted into the exponent.

## 2026-12-16 — erf: in-tree, vectorized, the same on every host

- `Erf` no longer calls libm's `erff`: `detail::verf` (`hlo_evaluator.cpp`) computes three
  pieces and selects one, branch-free — |x| < 0.75: x + x·s(x²) (the leading 1 kept out of the
  polynomial); 0.75 ≤ |x| < 2: a least-squares polynomial in |x| − 1.375 (erfc's
  e^(−x²)/x·P form lost 1.5 ulp just above 1); |x| ≥ 2: Cephes' 1 − e^(−x²)/x·R(1/x²) with
  VGRE's own exp, |x| clamped to [2, 4]. Max error over all 2^32 floats: 1.148 ulp against
  a double-precision reference (glibc erff: 0.90); the same bits on every host. A Cephes
  erff with the usual threshold at 1 measured 2.58 ulp and was not used.
- The fused-region JIT emits it as packed SSE / AVX code (`emitErf`, mirroring `verf` line
  for line; one more scratch slot, so a region keeps 19 shared values instead of 20).
  GELU (erf form) as a GEMM epilogue, parameters taken over: 5.6 → 4.3 ms.
- `XlaFusionJit`'s accuracy sweep covers erf (≤ 1.15 ulp) and its special values; the op
  sweep gained the branch points (0.75, 2, 4) as inputs. Mutations: 11 of 15 caught; the 4
  survivors are equivalent (the 0.75 comparison's equality case — both pieces give the same
  bits there —, a min operand order that differs only for NaN, copysign vs OR of the sign,
  the NaN return that the arithmetic already propagates).

## 2026-12-16 — 2-D tiles for regions that transpose their innermost dimension

- A fused region containing a Transpose that moves the innermost dimension is evaluated in
  tiles of 8 rows × 32 columns of its output (viewed as [rows, last dimension]), column
  stripe by column stripe, instead of in runs of 256 contiguous output elements. A run read
  one element per cache line of each transposed input and left the line before the next
  output row came back for its neighbour; in a tile, the lines read by one tile are reused by
  the tile below while still in L1. The root's native group runs row by row straight into the
  output; other groups and the block program run over the tile's index list. Parallel work is
  split into bands of tile rows. The per-element operations are unchanged, so results are the
  same bits (`XlaHloElementwiseFuzz`'s 2-D and DAG graphs and seven new `XlaFusionJit` graphs
  — edge tiles off the tile and lane multiples, rank 3 with bands across batches, a root
  that is the transpose itself, a donated GEMM output — compare fused against materialized).
- Affine index maps over an index list now advance an odometer through runs of consecutive
  indices and decompose only the first index of each run (each row of a tile).
- transpose(tanh(a·b+c))·d at 1024², parameters taken over: 4.2 → 1.4 ms (8×32, 16×16 and
  4×64 tiles measured within noise of each other). Mutations: 8 of 8 caught.

## 2026-12-16 — Native code under layout maps: every elementwise group of a region

- A fused region's elementwise nodes are partitioned into groups that share one index set:
  a node joins its consumer's group when the edge keeps the index (an elementwise consumer
  or a Reshape). Besides the root's group, each elementwise subtree under a Broadcast /
  Transpose / Slice / Reverse / DynamicSlice (and the operands of Pad / Concatenate /
  Gather) is now its own native loop, run over that subtree's index set: materialized
  inputs are read contiguously or gathered through the block program's index list, other
  slots' block values are read directly. Previously only the root-aligned part was native.
- transpose(tanh(a·b+c))·d at 1024², parameters taken over: 4.8 → 3.6 ms (the transposed
  reads, not the arithmetic, now dominate).
- `XlaHloElementwiseFuzz` adds 2,048+-element shapes ([64, 96], [8, 24, 33], 64×64 DAGs) so
  its layout and DAG graphs run the native groups; `XlaFusionJit` adds a graph with tanh
  under a transpose, exp under a broadcast of a computed row, log under a strided slice and
  logistic under a reverse. Mutations: 4 of 7 caught, the 3 survivors equivalent (an Affine
  user can never be in a group; a shared value's users are always in one group; the root
  group computed twice gives the same values).

## 2026-12-16 — exp / tanh / log / logistic: in-tree, vectorized, the same on every host

- The HLO evaluator's `Exp`, `Tanh`, `Log` and `Logistic` no longer call libm: VGRE's own
  implementations (`detail::vexp` / `vtanh` / `vlog` in `hlo_evaluator.cpp`; Cephes-style
  range reduction and minimax polynomials, branch-free) give the same bits on Linux, macOS,
  Windows and AArch64, where the platform libms differ in the last bit. Checked over every
  one of the 2^32 floats against a double-precision reference: exp ≤ 0.99 ulp (including
  gradual underflow to subnormals and overflow to inf), tanh ≤ 1.33 ulp, log ≤ 0.83 ulp
  (subnormal inputs included); NaN, ±0, ±inf and negative-log cases follow C.
- The fused-region JIT emits each of them as packed SSE / AVX code, line for line the
  scalar sequence (`emitExp` / `emitTanh` / `emitLog`), instead of a per-lane callback.
  1024², best of 20, Alder Lake laptop, fused (parameters taken over): exp(x·broadcast(s·s))
  1.19 → 0.75 ms (0.58); silu(x + bias) 1.19 → 0.72 ms (0.56); the 1-D six-op graph with
  tanh and logistic 3.5 → 1.8 ms. Elementwise nodes under a layout op (transpose(tanh(…)))
  still run in the block program; erf still calls libm.
- The HLO evaluator and the JIT are built without floating-point contraction
  (`-ffp-contract=off`, `/fp:precise`): a compiler fusing `a * b + c` into an FMA (AArch64,
  `-march=native`) would otherwise give bits the JIT and other hosts do not.
- `XlaFusionJit` adds the accuracy sweep (8.4 M floats: every 509th bit pattern plus the
  neighbourhoods of the branch points) and the special values; unary ops now also run over
  uniformly random bit patterns. Mutations caught: 21 of 22 (the survivor, an arithmetic
  instead of logical shift for the exponent split, is equivalent: only the low nine bits
  reach the result).

## 2026-12-15 — Parameters taken over instead of copied

- `HloModule::evaluate` / `evaluateMulti` gain `std::vector<Literal>&&` overloads that take
  the parameters over: an f32 parameter's buffer becomes its Parameter value instead of
  being copied (`toF32()` copied every f32 input on every call). An index read by more than
  one Parameter instruction, and bf16 / f16 / quantized / exact-integer inputs, are
  converted exactly as before. The C API's execute entry points (the JAX / PJRT path) and
  each `While` iteration's body (its carried state) use them, so inputs are copied once
  (from the caller's memory) instead of twice, and a loop's carried tensors not at all. A
  single-use input can now be the in-place output of the region that reads it — the result
  is the caller's own buffer.
- `bench_hlo_fusion` also times the taken-over form (1024², best of 15): the 13-op
  arithmetic chain 4.3 → 1.6 ms; transpose(tanh(a·b+c))·d 8.8 → 5.0 ms; silu 1.2 → 1.0 ms.
- `XlaHloParamTakeover` (new): bitwise equality with the copying form for a parameter
  root, a lone in-place op (both returning the caller's buffer — checked by address), a
  parameter read twice plus a second Parameter on the same index, a bf16 parameter, exact
  I32 parameters and a While loop. Mutations caught: 3 of 3.

## 2026-12-15 — Native code for fused regions (x86-64 JIT)

- The aligned elementwise part of every fused region — the nodes evaluated at the root's
  own indices (elementwise ops, Reshapes of them, and the materialized values or broadcast
  scalars they read there) — is compiled by a new LLVM-free x86-64 JIT
  (`src/xla/fusion_jit.cpp`) into one vectorized loop: 8 lanes (AVX) on AVX2 hosts, 4 lanes
  (SSE) otherwise, System V and Win64 calling conventions. Values stay in vector registers
  (operand needing more registers first; a shared value is kept in a frame slot after its
  first evaluation). Add / subtract / multiply / divide, max / min, compares, select, logic,
  negate, abs, sign, is-finite, sqrt, rsqrt and floor / ceil / round-to-even are packed
  instructions, each the lane-wise twin of the scalar code (bit-identical); ops whose scalar
  form is a libm call (exp, log, tanh, logistic, erf, pow, ...) call the evaluator's own
  scalar function once per vector (`detail::applyUnary` / `applyBinary`, shared by both).
  A region made only of such nodes runs as one native loop per parallel chunk; otherwise
  the block program computes the rest (layout maps, Pad, Concatenate, Gather and what lies
  under them) and the native loop reads it. Compiled code is cached by expression
  structure. Non-x86-64 hosts (AArch64) keep the block program.
- The x86-64 byte emitter and W^X executable memory (with Win64 unwind registration) moved
  from `native_kernel_x64.cpp` into the shared header `vgre/compiler/frontend/x64_emitter.h`,
  used by both JITs; the new encoders (roundps, lea, movabs, 32/64-bit frame moves) are
  checked byte for byte against the assembler (`fusion_jit::encodingSelfTest`).
- Measured (1024², 12-thread Alder Lake laptop): a 13-op arithmetic region runs in 0.35 ms
  instead of 1.1 ms with the block program (3×; `bench_hlo_fusion`'s new arithmetic-chain
  graph, 4.3 ms fused vs 39 ms materialized end to end, most of the remaining time being
  the copies `evaluate()` makes of its f32 parameters). Regions dominated by libm calls
  (tanh, exp, erf graphs) are unchanged: those functions still run scalar.
- `XlaFusionJit` (new): every op over special values (NaN, ±inf, ±0, subnormals, ties,
  ±FLT_MAX) and all special pairs, at every code shape the host can execute — 4 lanes with
  and without SSE4.1, 8 lanes, System V and Win64 (run on Linux through `ms_abi`) — against
  the materialized evaluator; 300 random expression DAGs; an output aliasing an input; a
  register-pressure decline that leaves the region exact; evaluator regions that report
  running natively. Mutations caught: 26 of 29 (the rest: two equivalent — round imm 8 vs
  12 under the default MXCSR, a benign buffer size — and scalar-input advancing, reachable
  only past 2^30 elements).

## 2026-12-15 — Graph-level fusion: compiled block programs, DAG regions, in-place epilogues

- Every fused region is compiled (per evaluation) into a block program: each node is
  evaluated over the index set its consumer needs — a contiguous run, or an explicit index
  list produced by the precomputed affine coordinate map of a Broadcast / Transpose / Slice /
  Reverse / DynamicSlice (Reshape keeps the index) — then values are computed child-first,
  256 elements at a time, with the same per-element operations. Regions with layout ops over
  computed values no longer fall back to the per-element interpreter, which is removed
  (`evalFusedElement`); a Reduce consuming any region is fused with it.
- Regions are DAGs: a value with several uses joins its consumers' region when all of them
  are elementwise nodes of its shape evaluated at the root's indices; it is computed once
  per block and shared (`h * sigmoid(h)`, `gelu(h)`, `h * h`). Regions are assigned
  consumers-first, which also covers the single-use tree rules.
- In-place outputs: a region writes into the buffer of a single-use, same-size input it
  reads at its own indices (each block reads its range before writing it) — a GEMM's
  bias / activation epilogue runs in the GEMM's output, with no second buffer, zero fill or
  page faults. A lone large elementwise op (≥ 65,536 elements) takes the same parallel,
  in-place block path instead of a serial pass into a fresh buffer.
- `bench_hlo_fusion` adds four graphs, each checked bitwise against materialized execution
  (1024², best of 15, 12-thread Alder Lake laptop, before → after, fused):
  transpose(tanh(a·b+c))·d 28.5 → 8.7 ms (it was slower than materialized, 24 ms);
  exp(x·broadcast(s·s)) 10.5 → 1.2 ms; silu(x + bias) 2.0 → 1.1 ms; GEMM 1024×512×1024 +
  bias + GELU 6.6 → 6.0 ms (the GEMM dominates). Timings on this laptop vary up to ~8×
  with background load; the bitwise checks do not.
- `XlaHloElementwiseFuzz` adds 240 graphs with layout ops over computed values (nested
  maps, strided slices, degenerate broadcasts, clamped float DynamicSlice starts, Pad and
  Concatenate inside regions, with and without a consuming Reduce) and 200 DAG graphs on
  square shapes where a reused value is also read through a Transpose / Reverse. Mutations
  caught: 17 of 17 (two needed the generator to produce degenerate broadcasts and float
  DynamicSlice starts).

## 2026-12-15 — Exact 8 / 16-bit integers; BitcastConvert between same-width integers

- New exact integer types `I8`, `U8`, `I16`, `U16` (appended to `DType`, so older blobs keep
  their meaning), held as values in the int64 payload with a range check
  (`Literal::makeInteger`, `integerTypeBits`, `integerPayloadRange`). The integer evaluator
  is now width-generic: wrap / sign-extend via one `canon`, shifts masked to the width,
  signed minimum per width, saturating float → 8 / 16-bit conversion.
- `BitcastConvert` also reinterprets between integer types of one width (I8 ↔ U8,
  I16 ↔ U16, I32 ↔ U32, I64 ↔ U64); mismatched widths fail validation. (There is no F64
  type, so I64 ↔ U64 is the whole 64-bit case.)
- C ABI: `VGRE_XLA_I8` / `_U8` / `_I16` / `_U16` for typed parameters, inputs (buffers of the
  C type), outputs, Convert and BitcastConvert; `vgre_xla_b_constant_int` builds a constant
  of any integer type; the dtype mapping is one helper instead of five if-chains.
  Deserialization range-checks narrow integer constants.
- JAX: `i8` / `ui8` / `i16` / `ui16` are translated as exact types (they used to run as
  float32, so int8 arithmetic did not wrap); unsupported widths such as `i4` still fall back.
- Tests: `XlaHloIntArith` runs the full op matrix over all eight integer types (12,696
  exact results each) plus conversions, bitcasts, serialization (including a patched
  out-of-range payload) and range rejection; `JaxStableHloBackend` grows to 91 cases.
  Mutations caught: 9 of 9 (one needed the new patched-blob test).

## 2026-12-15 — Cluster all-reduce failures are reported, not hidden

- The autograd all-reduce hook, `all_reduce_gradients` and the LM trainer's gradient sync
  ignored `vgre_cluster_all_reduce`'s return code: a rank whose TCP setup failed (a worker
  that gave up connecting after its fixed 10 s, or a master that could not bind) carried
  on with its local partial as if it were the cluster sum. That is what the macOS-arm64 CI
  run of a7e37d16 caught in `PythonNnExpertParallel` (the two ranks' "reduced" outputs
  differed). A failed collective now raises (`cluster all-reduce failed …`); the void C
  entry points clear and set the error so Python raises too.
- `libvgre_nn`'s TCP collective retries its bind (rank 0) and connect (workers) until a
  deadline, `VGRE_NN_CONNECT_TIMEOUT_S` (default 120 s), instead of 200 × 50 ms.
- The full `libvgre`'s `vgre_cluster_all_reduce` returned an error when no cluster was
  started (its comment promised a single-node no-op); it now returns success with the
  data unchanged when the cluster is not enabled, and reports failures when it is.
- `PythonNnExpertParallel` adds a lone worker with a 1 s deadline that must fail loudly;
  restoring the old hook makes it fail.

## 2026-12-15 — Exact integers through Sort and variadic Reduce (argmax, argsort, top_k)

- `Sort` passes exact integer operands to its comparator as exact scalars and permutes their
  integer payloads with the float values; `ReduceGeneral` (variadic reduce) keeps an exact
  accumulator per integer input, seeded from its exact init. Validation requires each
  comparator / reducer parameter, init and reducer result to carry its operand's type, and
  `GetTupleElement` of a Sort / ReduceGeneral is typed as that operand.
- A `U32` / `U64` parameter given non-integer values is now rejected at the parameter (the
  check covered only I32 / I64).
- The JAX translator types the comparator / reducer parameters and `top_k`'s index iota, so
  `jnp.sort` / `argsort` / `argmax` / `argmin` / `lax.top_k` on int32 / uint32 values past
  2^24 and float argmax's int32 index match JAX exactly (`JaxStableHloBackend`: 85 cases).
- `XlaHloIntArith` adds Sort with an exact key and payload, an argmax variadic Reduce whose
  init takes part, a rejected float-declared comparator key, and the unsigned-parameter
  rejection; all 7 mutations (comparator scalars, payload permutation, accumulator, init,
  GetTupleElement typing, comparator type check, parameter check) are caught.

## 2026-12-15 — Unsigned integers, shifts, BitcastConvert, ErfInv: `jax.random` runs exactly

- Exact integer tensors gain `U32` (value in the payload) and `U64` (bit pattern) types
  (`Literal::makeU32` / `makeU64`, C ABI dtypes `VGRE_XLA_U32` / `VGRE_XLA_U64`,
  `vgre_xla_b_constant_u32` / `_u64`). Every integer op is width- and signedness-aware:
  unsigned divide / remainder / max / min / compare / Reduce, `Sign` 0 / 1, Convert between
  all four types (wrap, sign extension) and saturating float → U32 / U64.
- New ops `ShiftLeft`, `ShiftRightArithmetic`, `ShiftRightLogical` (amount read unsigned;
  ≥ the width gives 0, or the sign for an arithmetic shift), `BitcastConvert` (32-bit
  F32 ↔ I32 / U32; recorded in the `CVT1` serialization extension; 64-bit operands are
  rejected by validation) and `ErfInv` (Giles' float polynomial; ±1 → ±inf).
- The JAX translator maps `ui32` / `ui64`, `stablehlo.shift_*`, `stablehlo.bitcast_convert`
  and `chlo.erf_inv`. `jax.random.bits`, `randint`, `uniform` and `split` now match JAX
  bit for bit (threefry on exact uint32); `jax.random.normal` is within 2.4e-7.
- Tests: `XlaHloIntArith` runs the exhaustive op matrix (12,696 exact results per type) over
  I32, I64, U32 and U64, plus cross-type Convert, BitcastConvert (serialization
  round-tripped), unsigned Reduce and ErfInv (worst 5.8e-7 relative to erf's inverse);
  `JaxStableHloBackend` grows to 79 cases (shifts, unsigned ops, bitcast, five `jax.random`
  cases). Mutations caught: 11 of 12; the survivor (dropping the 32-bit mask on a left
  shift) is equivalent because the result is truncated to the type anyway. An ErfInv
  coefficient mutant survived a 4e-6 bound at first; the bound is now 1e-6 and catches it.

## 2026-12-15 — Bitwise And / Or / Xor / Not on exact integers

- And, Or, Xor and Not on exact I32 / I64 tensors are bitwise (StableHLO's meaning for
  integers); on 0 / 1 float predicates (JAX's `i1`) they stay boolean. `XlaHloIntArith`
  covers them over the value pairs (4,116 exact results per type); `JaxStableHloBackend`
  (71 cases) adds `(i & j) ^ (i | 255)` and `~i` on int32 values past 2^24; a mutation of
  Xor is caught.

## 2026-12-15 — Exact integers through While; Remainder

- A `While` may carry exact integer elements: each carried element's type must agree
  between the initial value, the condition's and the body's parameter, and the body's
  result (validation rejects a loop that turns an integer into float or back), and
  `GetTupleElement` of the loop has that element's type. A typed parameter accepts a
  computed integer value (stored as F32 with its exact payload). The JAX translator types
  the loop regions' parameters, so `fori_loop` / `while_loop` integer counters and
  accumulators stay exact (`HloModule::exactTypes` exposes the inferred types).
- New `Remainder` op (`stablehlo.remainder`, which JAX emits for `%` and `//`): `fmod`
  for floats (the dividend's sign), truncating `%` for integers with x % 0 = x and
  MIN % −1 = 0 (XLA's CPU results); fused and block-evaluated like the other binary ops.
- `JaxStableHloBackend` (70 cases): a `fori_loop` with an int32 counter and wrapping
  accumulator, three Collatz `while_loop`s, int32 `%` / `//` with negative operands and
  float `fmod` — exact int32 results. `XlaHloIntArith`: an I32 While past 2^31 (wraps),
  the inconsistent-type rejection, integer Remainder; `XlaHloElementwiseFuzz` includes
  Remainder. Mutations of the loop type check and of the typed-parameter acceptance are
  caught.

## 2026-12-15 — Exact integers from JAX: Convert, integer Reduce, typed translation

- HLO `Convert` (target F32 / I32 / I64; builder `convert`, C ABI `vgre_xla_b_convert`,
  serialized in a `CVT1` trailing extension — older blobs still load): integer → float is
  the value, integer → integer wraps / sign-extends, float → integer truncates toward zero
  and saturates with NaN → 0 (XLA's saturating conversion). `Reduce` (sum / prod / max /
  min) on exact integers wraps and compares exactly, with float inits clamped to the type
  (an INT32_MAX init rounds up in float). `Tuple` and `GetTupleElement` of a tuple carry
  exact integer elements, so multi-output roots return them.
- `vgre_xla_execute_multi_exact`: typed inputs, and every output's exact integer values
  with its type (VGRE_XLA_F32 / _I32 / _I64).
- The JAX translator (`frameworks/jax/vgre_jax`) now translates i32 / i64 parameters,
  constants and `iota` as exact integer tensors and `stablehlo.convert` as `Convert` (to
  bool as `x != 0`); `vgre_jax.run_exact` returns integer outputs as int32 / int64 arrays.
  A module the engine cannot run with exact integers (an integer value reaching `While`,
  `Sort` or another op without integer semantics, or unsigned types) is translated again
  with integers carried as float32, as before — every existing JAX case still passes.
- `JaxStableHloBackend`: six integer programs on int32 values past 2^24 (arithmetic with
  wrap, max / min / abs / where, sum / max reductions, `arange` position ids, float ↔ int
  casts with truncation and saturation, a bool count) equal JAX's results exactly and come
  back as int32; with the old float translation all six fail. `XlaHloIntArith`: Convert
  (saturating, wrapping, round-tripped through serialization) and integer Reduce;
  mutations of the CVT1 extension and the saturation are caught.

## 2026-12-15 — HLO integer arithmetic with explicit integer semantics

- Add, Subtract, Multiply, Divide, Maximum, Minimum, Negate, Abs, Sign and Compare on exact
  I32 / I64 tensors (both operands one integer type and shape) are computed from the
  integer payload: + − × wrap in two's complement at the type's width, / truncates toward
  zero with x / 0 = −1 and MIN / −1 = MIN (XLA's CPU results), Compare compares the exact
  values (a 0 / 1 predicate). Results keep an exact payload, so they feed integer
  consumers (DynamicSlice / Gather / Scatter starts, Select branches, further arithmetic)
  exactly — above 2^24 too. Validation used to reject all of these; integer-with-float
  arithmetic is still rejected, and nodes reading an exact integer stay out of fused
  float regions.
- `XlaHloIntArith`: 6,272 exact results over I32 and I64 (limits, ±2^24 + 1, 0, −1, every
  pair), a chain with a select, a DynamicSlice at an integer sum, the int + float
  rejection; `XlaHloInterpreter` checks int + int validates. Mutations (x / 0, a compare
  direction, float multiplication, skipping the integer path) are caught.

## 2026-12-15 — Reduce fused with its input region; parallel Reduce

- A fused elementwise region whose only consumer is a `Reduce` is reduced as it is
  evaluated: the input is walked row-major as before, each row filled block by block from
  the region, and the region is never materialized. When the outermost dimension is kept,
  outer index ranges run on the thread pool (they write disjoint outputs, each still
  accumulated in row-major order) — for the fused reduce and for a plain `Reduce` of a
  materialized value alike. The softmax denominator sum(exp(x − max(x))) over
  [1024, 4096]: 17 → 5.5 ms (47 ms unfused), the same bits.
- `XlaHloElementwiseFuzz`: 92 Reduce-of-fused-region graphs (2-D and 3-D, every subset of
  reduced dimensions, every kind, NaN / inf inputs) against reducing the materialized
  region; `XlaHloReduce`: large shapes on the parallel path. Mutations of the fused
  reduce's init, its row blocks, and both parallel splits are caught.

## 2026-12-15 — Block evaluation for fused regions with broadcast / transposed / sliced inputs

- A fused region containing a layout node (Broadcast, Reshape, Transpose, Slice, Reverse)
  ran on the per-element path, which recomputes the layout map's strides for every
  element: a bias add + tanh + multiply over [1024, 4096] with the bias row broadcast took
  227 ms fused against ~70 ms materialized. Layout nodes that read a materialized value
  now take the block path too (every node then sits at the output element, and the layout
  node reads its input at fusedOperandIndex(element), as before), and Broadcast's map has
  its strides precomputed per block: the same region 227 → ~14 ms (best of 5, a noisy
  laptop), the same bits as materialized evaluation.
- `XlaHloElementwiseFuzz`: 100 more 2-D graphs over a row-broadcast bias, a column
  broadcast, a transposed, a sliced and a plain parameter (sizes 1×1 to 129×257); a
  mutation of the layout index is caught.

## 2026-12-15 — Fused elementwise regions in blocks; W8A8 strips; MXFP4 NEON table kernel reverted

- Fused elementwise regions whose nodes are plain elementwise ops on the root's shape
  (binary ops, Compare, Select, the unary functions) and whose materialized inputs are
  that shape or a scalar are evaluated 256 elements at a time: each node runs as one loop
  over contiguous memory (`+ - * /`, Negate inline; the rest through the same
  `applyBinary` / `applyUnary` / `cmp` as before) instead of interpreting the region once
  per element. A five-op chain (exp, multiply, add, tanh, max) over 4M elements: 51 →
  15 ms, the same bits as materialized evaluation. Regions with layout ops keep the
  per-element path.
- `XlaHloElementwiseFuzz`: 175 random elementwise DAGs (chains that fuse, reused nodes
  that stay materialized, broadcast scalars, NaN / ±inf / -0 / subnormal inputs, sizes 1
  to 100,003 across block and chunk edges) — fused == materialized; mutations of the
  block loops (operand order, select arms, compare order, block length, negate) caught.
- W8A8 kernels walk 64-column strips with k outermost and 8 (AVX2 / AVX-VNNI) or 16
  (NEON, NEON-sdot) independent accumulators: on the arm64 CI runner the 4-column NEON
  loops were slower than the compiler-vectorized scalar loop (35.5 / 39.0 vs 42.7 GOP/s),
  their single accumulator per group serialising the dot products. On the laptop AVX2
  41 → 54 and AVX-VNNI 51 → 71 GOP/s; on the arm64 CI runner NEON 35.5 → 79.2 and
  NEON-sdot 39.0 → 123.6 GOP/s (61.8 GB/s of int8 weights, 2.9× the compiler-vectorized
  scalar loop); still bit-identical (exact integer sums).
- The MXFP4 NEON product-table kernel (cb9f0c96) is reverted: on the arm64 CI runner it
  measured 29 GFLOP/s, below the 38–43 GFLOP/s the previous kernel had measured there
  (the four-register `tbl` lookups cost more than the loads they replace); with the
  previous kernel back the next CI run measured 40.2 GFLOP/s. Its special-activation
  test stays.

## 2026-12-15 — HLO Reduce without per-element allocation; Windows W8A8 build fix

- HLO `Reduce` walked its input with two `std::vector` allocations and a coordinate
  decode/encode per element. It now walks the input row-major with the output offset kept
  incrementally (reduced dimensions add 0) and the innermost dimension as a tight loop — in
  a register when it is reduced. Same operations in the same order, so the same results:
  sum of a [1024, 4096] tensor over either axis 120 → 20 ms end to end on the laptop (the
  reduction itself ≈ 3–4 ms; the rest is copying the 16 MB parameter in and out).
- The evaluator no longer zero-fills an output buffer for `Parameter` / `Constant` (which
  replace it) and moves the result out instead of copying it (`return {vals[root]}` copied
  through an initializer list): a module returning a 16 MB parameter 26 → 18 ms.
- `XlaHloReduce`: every rank 1–4 shape, every subset of reduced dimensions and all four
  kinds (1,248 cases) against an independent row-major loop, bitwise with NaN / ±inf / -0
  inputs (a NaN result may carry either sign).
- Fixed: the W8A8 kernel did not build with clang-cl (Windows CI) — clang-cl's
  `immintrin.h` declares the AVX-VNNI intrinsics only for an AVX-VNNI baseline; they are
  now included directly, and the x86 kernels need `__AVX2__` there, as the ternary GEMM.

## 2026-12-15 — MXFP4 NEON decode from a per-activation product table

- The NEON MXFP4 decode GEMV (compute-bound on the arm64 CI runner, 24% of its memory
  bound) now forms the 16 products x·decode(c) once per activation and keeps them as four
  byte planes; 16 columns then take one 8-byte code load, a nibble split, four `tbl`
  lookups and two rounds of `zip` (≈1.3 instructions per column instead of two pair-table
  loads, a combine, a multiply and an add per 4 columns). Each product is the same single
  x·w multiply, so the result stays bit-identical; executed under qemu, timed on the arm64
  CI runner.
- `XlaMxfp4`: a pass with ±inf, NaN, -0, subnormal and huge activations. It showed that a
  NaN result of the decode GEMV can carry the other sign than the batched path's (inf·0
  and inf − inf give the CPU's default NaN through different operations — on x86 too,
  before this change); the comparison allows that, everything else is bitwise. Mutations
  of the nibble order, the byte-plane indices and the zip lanes are caught.
- The arm64 CI timing step also prints the W8A8 GEMV kernels (NEON, NEON-sdot).

## 2026-12-15 — W8A8: int8 activations on AVX-VNNI / AVX2 / NEON

- `GPT::set_int8_activations` (C API `vgre_lm_set_int8_activations`, Python
  `LanguageModel.set_int8_activations`): on top of weight-only int8 inference, each
  activation row is quantized to int8 with its own scale (max|x| / 127) and the model's
  matmuls (generate_cached and the batch decoder, decode and batched prefill) become exact
  int32 dot products — `vgre/xla/w8a8_gemm.h`. Opt-in; the weight-only path stays the
  default.
- Kernels: AVX-VNNI `vpdpbusd` (activations as q + 128, corrected by 128·Σw per column),
  AVX2 `vpmaddwd` on widened int16, NEON `smull` + pairwise adds, NEON `sdot` (compiled
  with a target attribute and chosen at run time from `HWCAP_ASIMDDP` / the
  `FEAT_DotProd` sysctl), scalar. Integer sums are exact, so every kernel gives the same
  bits; `cpu::supports("avxvnni")` added.
- Accuracy contract: |y_w8a8 − y_weight-only| ≤ ws[n]·(xs/2)·Σ_k|w8[k][n]| (+ float
  rounding), `w8a8::errorBound`. A row with a NaN / inf activation is computed with fp32
  activations (they propagate).
- `XlaW8A8Gemm`: 17,304 outputs over 42 shapes (zero rows, outliers): every kernel on the
  CPU bit-identical to scalar, each output equal to the exact integer formula, within the
  bound; batch rows equal single rows; non-finite rows. AVX-VNNI, AVX2 and scalar run
  here, NEON and NEON-sdot under qemu. `XlaModel`: the trained toy model reproduces its
  sequence with W8A8, deterministically. Mutations of the VNNI correction, the unsigned
  offset, the AVX2 column order, the quantization scale, the NaN fallback, the NEON pair
  order and the sdot operand are caught.
- Decode GEMV 1×4096×4096 on the Alder Lake laptop: scalar 22.7, AVX2 41.2, AVX-VNNI
  51.4 GOP/s (25.7 GB/s of int8 weights — the memory bandwidth).

## 2026-12-14 — Vulkan: every divergent warp construct on narrow-subgroup devices; XLA index-type helper

- On devices whose subgroups are not 32 wide (lavapipe's are 8), predicated kernels now also
  run warp intrinsics (and `__syncthreads`) that only some lanes evaluate:
  - on the right of `&&` / `||` — the right side's calls are made by every thread with only
    the lanes the left side does not decide taking part (the left side's value is recorded,
    so it is not evaluated twice);
  - in the branches of `?:` — each branch's calls with the lanes taking it;
  - in `switch` sections — each lane runs from the label its selector matches (or
    `default`) until a `break`, with fall-through; `break` leaves the switch, `continue`
    the enclosing loop;
  - in `__device__` helpers called where lanes have diverged — the helper is inlined as
    predicated statements run by the calling lanes: arguments evaluated by those lanes, its
    own `alive` flag and loop stack, a `return` storing the lane's result and ending the
    helper for that lane only.
  These were the last divergent constructs left on the CPU tiers (3.1); a helper taking a
  pointer still is.
- Fixed (predicated kernels): a top-level `break`, `continue` or `return` in a predicated
  statement list set its flag for every lane, not only the active ones — in
  `for (…) { if (x) continue; …warp call…; break; }` the lanes that continued left the loop.
- `VulkanBackend`: a second divergent-warp kernel (&& / || / ?: / switch with fall-through,
  default and continue / continue-then-break / a return in a branch / a helper with an
  early per-lane return, called from a branch with a `cnt++` argument and from the right of
  &&), run with warp emulation forced and on the device's own subgroups — passing on the
  Intel Iris Xe and on lavapipe (8-wide subgroups). Mutations of every new piece are caught.
- XLA: completed the rename of the index-integer predicate to `isIndexIntegerType`
  (`include/vgre/xla/hlo.h`, the evaluator and the C API's typed-parameter serialization);
  the half-done rename had left `xla_c_api.cpp` calling an undefined function.

## 2026-12-14 — Ternary and MXFP4 decode near the memory roofline

- Ternary decode GEMV: each weight's 2-bit code now picks its term from a per-activation
  table {-a, +0, +a, +0} — on AVX2 a 16-bit weight word broadcast, one `vpsrlvd` and a
  `vpermps` per 8 columns (the table repeats, so the neighbouring code's bit needs no
  mask); on NEON one `tbl` per 4 columns through a 256-entry byte-index table — instead
  of two 16-byte mask loads per 4 columns. The terms are the same (+a, a ^ sign, +0), so
  results stay bit-identical to the int8-code path. One thread: 25 → 37 GFLOP/s.
- Ternary and MXFP4 GEMVs hand the thread pool one 64-column strip per task instead of
  four: on this laptop's 2 performance + 8 efficiency cores, 4096 columns in 256-column
  chunks left 16 unequal tasks for 12 threads. `bench_roofline` (best of 4): ternary 95 →
  149 GFLOP/s, MXFP4 63 → 73 GFLOP/s — about 90% of their memory-bandwidth bounds (were
  56% and 77%). The 1.4 row's earlier "34 and 24 GFLOP/s" figures were stale.
- `XlaTernaryGemm`: a pass with ±inf, NaN, -0, subnormal and huge activations (bitwise,
  NaN sign free); mutations of the shift order, the table entries, the sign flip and the
  NEON byte indices are caught (NEON executed under qemu).
- The arm64 CI job also prints the ternary/MXFP4 decode rates against its bandwidth.

## 2026-12-14 — SSA backend: NEON lanes for kernels with loops

- The AArch64 four-lane variant now covers loops (`for`, `while`, `break`, nested loops,
  trip counts that differ between lanes). Each loop runs while any lane takes its back edge;
  the masks of edges inside the loop start empty every iteration, the masks of edges leaving
  it accumulate, and values written in a loop keep, for a lane that has left, the value of
  its last iteration (masked lane stores; per-lane operations skip inactive lanes).
  Irreducible control flow still runs one thread per call.
- Lane-uniform values through loops: a phi whose operands are itself and one other value
  (a variable the loop does not change — the SSA lowering gives every variable in scope a
  header phi) is that value, and stays scalar when the value is the same for every lane; a
  loop counter whose start and step are lane-uniform is equal in every active lane, so
  `x[i + j]` loads four consecutive elements and `A[row * K + k]` is loaded once and
  broadcast.
- `SsaVector`: the random kernels now include loops (lane-varying bounds, `break`, nested
  loops, `while`); loops reading next to an inaccessible page; kernels whose lanes leave a
  loop at different iterations while their own stores feed the next iteration; matmul
  shapes. Mutations of the back-edge reset, the per-iteration edge reset, the loop-entry
  reset, the phi keep-value, the full-mask check of broadcast loads and the broadcast
  itself are caught. Three safeguards are kept although no race-free program can observe
  them — masked stores of loop values, per-lane operations skipping lanes that left, and
  loop values used after the loop treated as varying: for a lane that has left, every
  input (phis, per-lane results, loads, loop-invariant uniforms) is frozen, so recomputing
  its values gives what it already had; they only matter under a data race.
- On the arm64 CI runner (real hardware; the job now prints these): saxpy 272 → 565 M
  threads/s, the naive matmul at 256³ 0.53 → 0.86 GFLOP/s, one thread per call vs four
  NEON lanes (under qemu the matmul looked slower — an emulator artefact).
- Fixed in the test generator: a kernel could read `k` in its own initializer (undefined
  behaviour), which made the compiled tier and the SSA backend legitimately disagree on CI.

## 2026-12-14 — SSA backend: four NEON lanes per call on AArch64; two SSA fixes

- On AArch64 the SSA backend also builds, for kernels without `__shared__`, barriers, warp
  intrinsics, per-thread arrays or loops, a variant that runs four consecutive x-threads per
  call (`SsaProgram::lanes()` = 4; `VGRE_SSA_VECTOR=0` turns it off). Values the same for
  the four threads (parameters, constants, block indices, `threadIdx.y/z`) are computed once
  by the scalar code; the rest have four lanes. Branches are if-converted: blocks run in a
  topological order under a lane mask, a block no lane reaches is skipped, edges carry
  masks, phis select by edge mask, and loads and stores touch only active lanes. Float
  `+ - * /`, `sqrtf`, `fabsf`, compares, selects, int→float casts, 32-bit integer
  arithmetic, constant shifts, `min`/`max` and loads/stores at consecutive indices run four
  lanes per NEON instruction; other operations run the scalar code once per lane, so the
  results are those of four scalar calls.
- AArch64 code is now executed on this x86-64 host: the lean build cross-compiled with clang
  against an arm64 Ubuntu sysroot and run under `qemu-aarch64-static` (`SsaIr`,
  `SsaBackend` and the new `SsaVector` pass there).
- New `SsaVector` test: 400 random kernels (if/else, early returns, float and int
  arithmetic, ternaries, integer division, libm calls, consecutive / reversed / gathered /
  uniform loads, special floats including signaling NaNs, odd block sizes, n not a multiple
  of four) — every one on four lanes under qemu, bit-identical to one thread per call and
  equal to the compiled tier; loads next to an inaccessible page; signaling NaNs quieted as
  the scalar path does; a store in a branch no lane takes; 2-D blocks. Mutations of the
  lane-mask checks, compares, phi selects, shifts, int→float signedness, uniform branch
  masks, false-edge masks, per-lane memory masking, NaN quieting and the empty-block skip
  are caught.
- Fixed (SSA backend, x86-64): an integer `?:` whose condition was false could produce the
  condition's value instead of the else operand — the select loaded the condition into the
  register the redundant-load peephole assumed held the result
  (`(x[i] < y[i] ? threadIdx.x : i) - i` gave `-i`).
- Fixed (SSA backend, all hosts): `&&`, `||` and `?:` evaluated both sides, so
  `i + 1 < n && x[i + 1] > t` read `x[n]` (a crash when the array ends at a page). A right
  side or arm that reads or writes memory or assigns is now lowered with branches and runs
  only when C would evaluate it.

## 2026-12-14 — Native JIT: loops whose trip count differs between lanes

- `for` loops whose bound differs between lanes (`for (int j = 0; j < i; ++j)`,
  `j < min(n - i, 9)`, `j - (j & 4) * (i & 1) < (i & 2) + 3`) now run in the AVX and
  AVX-512 vector thread loops. The loop variable stays one scalar; the loop keeps a lane
  mask that starts as the enclosing branch's mask, is ANDed with the condition every
  iteration (a lane whose test failed once stays out, as its scalar loop has exited even if
  the test would hold again) and ends the loop when no lane is left (`vtestps`/`kortestw`).
  The body runs under that mask: masked loads and stores, blended locals. Loads at a
  lane-uniform index (`x[j]`) are allowed under a mask known to have a lane set (a taken
  `if`, a loop iteration), since some thread performs them; on the right of `&&`/`||` they
  still fall back. On SSE (no masked store) such loops stay scalar.
- `CudaNative`: the loop differential's bound is now also lane-varying (including the
  non-monotone one above) and the loop sometimes sits inside an `if`; a loop reading
  `x[i + j]` for `j < min(n - i, 9)` with `x` ending at an inaccessible page. Mutations
  (dropping the sticky AND, ignoring the enclosing mask, running the body unmasked,
  rejecting the uniform load) are all caught.
- CI fix: the macOS job's x86-64 build under Rosetta 2 has no AVX, so loop kernels with a
  branch stay scalar there and `CudaNative`'s "at least half the loop kernels vectorize"
  check failed (results were bit-identical). The check is now per kernel — branches and
  lane-varying trip counts must run at 8+ lanes on AVX hosts and scalar on SSE, everything
  else vectorized at every width — and a new `CudaNativeSse` test runs the suite at 4 lanes
  on every x86-64 host, so the SSE-only expectations are no longer tested only on CI.

## 2026-12-14 — Native JIT: sixteen lanes on AVX-512

- On CPUs with AVX-512F and AVX-512DQ (and the OS saving zmm/opmask state) the vector thread
  loop runs sixteen threads per pass in zmm registers, EVEX-encoded. Compares go through an
  opmask register and are expanded back to lane masks (`vpmovm2d`), so the `if`/`&&`/`||`
  logic is unchanged; masked branch loads and stores are `vmovups` under `k1` (zeroing on
  loads, fault-suppressing for inactive lanes); `vpandd`/`vpord`/`vpxord`/`vpandnd` replace
  the float bitwise ops; memory operands in slots use 32-bit displacements (EVEX scales an
  8-bit one by 64). The slot area grew to 1 KB (System V: `sub rsp, 1024`; Win64: a
  1192-byte frame) for 64-byte locals and masks. `VGRE_NATIVE_VECTOR=8` keeps to AVX, `=4`
  to SSE; a new `CudaNativeAvx2` test runs the whole differential suite at 8 lanes, so an
  AVX-512 host tests every width.
- `cpu::supports("avx512dq")`.
- `NativeKernel::vectorEncodingSelfTest()`: every packed encoder, at 4, 8 and 16 lanes (117
  instructions), is compared byte for byte with llvm-mc's encoding of the intended
  instruction; `CudaNative` runs it first on every x86-64 host. All matched on the first
  run; mutations of the EVEX length, the slot displacement, the `vpmovm2d` prefix and the
  zeroing bit are caught. This laptop has no AVX-512, so the 16-lane code has not been
  executed here (running Intel SDE locally was not permitted); it runs wherever CI or users
  have AVX-512 hardware.

## 2026-12-14 — Native JIT: vector `for` loops; negative indices sign-extended

- `for` loops inside a kernel body now run in the vector thread loop when their trip count
  is the same for every lane: init, bound and step built from call-invariant values, the row
  index and enclosing loop variables. The loop variable stays a scalar in its slot; an
  access `p[col + <uniform>]` loads/stores the lanes' consecutive elements (the offset
  computed each iteration), `p[<uniform>]` loads one element broadcast to every lane
  (`vbroadcastss`), and `(float)j` broadcasts the loop variable. Loop-carried locals are
  ordinary lane vectors, and branches inside loops keep their lane masks. The naive CUDA
  matmul kernel (`acc += A[row * K + k] * B[k * N + col]`) at 512³ on the local Alder Lake:
  2.5 GFLOP/s scalar, 8.3 on four SSE lanes, 17.4 on eight AVX lanes, bit-identical.
- Fixed: the native JIT zero-extended a computed `int` index into the 64-bit address, so a
  negative index (`x[i - 3]` with `x` pointing into the middle of a buffer, legal C/CUDA)
  addressed 16 GB past the base and crashed. Every computed index is now sign-extended
  (`movsxd`), scalar and vector, loads and stores.
- `CudaNative`: 300 random stencil/dot-product loop kernels (negative starts, `<`/`<=`,
  `j += 2`, a parameter bound that may skip the loop, branches inside) — all vectorized,
  identical at default width, forced SSE and scalar and equal to the compiled tier; the
  matmul kernel over 18 shapes; negative indices scalar and vector. Mutations caught: no
  sign extension (a crash), a contiguous load instead of a broadcast, a doubled step, `<=`
  compiled as `<`, the per-iteration offset dropped.

## 2026-12-14 — Native JIT: `if`/`else` in kernel bodies, scalar and under lane masks

- The native JIT compiled only straight-line bodies (plus `for` loops); a kernel with an `if`
  inside its guard went to the slower tiers. It now compiles `if`/`else`, nested, with
  conditions built from int values, int and float comparisons (`cmpss`, NaN-correct), `!`,
  and `&&`/`||` that short-circuit as in C (the right side's loads are not performed when the
  left side decides). Locals declared inside branches get their own slots; a name declared
  again after its scope has ended (sequential loops' `int j`, then/else) reuses its slot;
  shadowing a name still in scope is left to the other tiers.
- On AVX2 hosts these bodies also run eight threads per pass: each `if` computes a lane mask
  (the enclosing mask AND the condition; `else` gets the enclosing mask AND NOT it), loads and
  stores inside run as `vmaskmovps` — a lane whose thread does not take the branch neither
  reads nor writes, so it cannot fault — and local updates are blended into the inactive
  lanes' old values. `&&`/`||` evaluate their right side under the lanes the left side left
  open. A branch no lane takes is skipped (`vtestps`). SSE has no masked store, so with SSE
  these kernels run on the scalar loop.
- The vector loop's slots moved out of the 128-byte System V red zone: the loop reserves
  512 bytes with `sub rsp` (Win64: the fixed frame grew from 168 to 680 bytes), so locals and
  masks no longer compete with the scalar code's slots.
- `CudaNative`: 500 random kernels with nested `if`/`else`, `&&`/`||`/`!`, float and int
  conditions, local updates and stores in branches, compared bit for bit at default width,
  forced SSE and scalar, and against the compiled tier — all compile natively, 462 run on
  eight lanes, 0 mismatches. Kernels whose branch-guarded and `&&`-guarded loads would read
  past an array that ends at an inaccessible page run without faulting. Eight mutations
  caught (unmasked branch loads — a fault — or stores, no blend of local updates, `else`
  without negation, `&&` right side unmasked — a fault — the empty-branch skip inverted,
  `||` combined as `&&`, the enclosing mask ignored).

## 2026-12-14 — Native JIT: integer lanes

- The native JIT's vector thread loop now takes int data as well as float: `int*` loads and
  stores at `col` (+ an offset fixed for the call), int params, int locals with `+= -= *=`
  and `++`/`--`, the thread index as a value (`col` + the lane number), literals, wrapping
  `+ - *` (`paddd`/`psubd`/`pmulld`), `& | ^ ~`, unary `-`, shifts by a literal (count
  masked to 5 bits as the scalar `shl`/`sar` masks `cl`), signed comparisons giving 0/1
  (`pcmpgtd`/`pcmpeqd`), int `min`/`max` (`pminsd`/`pmaxsd`), and `(float)` of an int
  expression (`cvtdq2ps`, the same rounding as `cvtsi2ss`). Eight lanes with AVX2; four
  with SSE (`pmulld`, `pminsd`, `pmaxsd` need SSE4.1 there, checked at compile time).
  Integer `/` and `%` (the scalar code's divide-by-zero and `INT_MIN / -1` guards),
  float→int casts (saturating) and shifts by a variable count keep the kernel on the
  scalar loop.
- `CudaNative`: 500 random int kernels (locals, compound updates, `++`/`--`, offsets, the
  thread index, `INT_MIN`/`INT_MAX` inputs, an int→float store) run at default width, forced
  SSE and scalar, compared bit for bit — 466 vectorized, 0 mismatches, in the System V and
  Win64 shapes. Ten mutations caught (wrong lane numbers, logical instead of arithmetic
  right shift, `<` and `<=` swapped, `!=` not negated, `min`/`max` swapped, the int→float
  conversion dropped, reversed compound operands, `--` as `++`, negation reversed, a VEX
  length bit cleared).

## 2026-12-14 — Native JIT: eight CUDA threads per AVX instruction

- On CPUs with AVX2 (checked when the kernel is compiled: CPUID plus the OS's saved ymm
  state), the native x86-64 JIT's vector thread loop now runs eight threads per pass in ymm
  registers. Every packed instruction is VEX-encoded (`vmovups`, `vaddps`…`vdivps`,
  `vsqrtps`, `vcmpps`, `vandps`/`vandnps`/`vorps`, `vbroadcastss`), so the loop never mixes
  SSE and AVX, and a `vzeroupper` follows it before the scalar loop. Results stay bit-identical
  to the scalar loop. A kernel whose float locals do not fit the spill area as 32-byte slots
  falls back to four SSE lanes; CPUs without AVX2 keep four SSE lanes.
  `VGRE_NATIVE_VECTOR=4` keeps to SSE, so both widths are tested on one machine.
- Fixed: the vector loop's spill layout put the first float local's 16 bytes over the fourth
  `col + offset` slot, and with two or more scalar locals the lane-limit slot fell on the
  first offset slot. A body with enough offset accesses and locals read a corrupted offset
  (the new offset differential crashed on the old code). Slots are now laid out upward from
  the x-end slot — lane limit, offsets, then locals — and a body that does not fit stays
  scalar.
- `CudaNative` runs every random kernel three ways — default width, forced SSE, scalar — and
  compares bit for bit; half of the random kernels now load and store at `i + c` and `n + i`.
  On this host 462 of 600 kernels ran on eight lanes and 465 on four. Mutations caught: a
  wrong VEX source register, a 128-bit-only broadcast, the lane limit checked for 4 instead
  of 8, 16-byte local slots under AVX.
- A compute-bound float body (local Alder Lake, 2^20 threads per launch): 0.13 G threads/s scalar, 0.58 on
  four SSE lanes, 1.05 on eight AVX lanes.

## 2026-12-14 — Native JIT: four CUDA threads per SSE instruction

- The native x86-64 JIT ran one CUDA thread per pass of its thread loop. Kernels whose body
  is float locals, float loads and stores at `col` or at `col` plus an offset fixed for the
  call (`row * W + col`, `i + 2`), literals, `+ - * /`, unary `-`, `sqrtf`, `fabsf`,
  `fminf`/`fmaxf` (and float `min`/`max`), float comparisons and `?:` on them now run four
  consecutive threads per pass, one per SSE lane — `movups` loads and stores, `addps`…
  `divps`, `sqrtps`, `cmpps`, the scalar code's ±0/NaN blend for min/max done with packed
  masks. Each packed instruction is the per-lane twin of the scalar one in the same order,
  so every result is bit-identical; the scalar loop runs the threads that do not fill four
  lanes and every kernel outside that set. SSE2 is part of every x86-64 CPU, so this needs
  no CPU dispatch and runs the same on Linux, macOS and Windows (System V and Win64 shapes).
  `NativeKernel::lanes()` reports 4 or 1; `VGRE_NATIVE_VECTOR=0` keeps every kernel scalar.
- `bench_roofline` (local Alder Lake, Release): the saxpy kernel went from 11.8 GB/s (57% of
  the measured memory bandwidth) to 21.2 GB/s (the bandwidth itself).
- `CudaNative` (and `CudaNativeWin64Abi`) now compare each random kernel's vector code with
  the same kernel compiled scalar, bit for bit including NaN payloads — lengths leaving 1–3
  leftover threads, guards below the launch size, inputs with NaN/±0/±inf/subnormals,
  compound updates `+= -= *= /=`, 2-D kernels indexed `row * W + col` whose rows outside the
  guard must not be written, a million-element launch split across the thread pool — and
  check which kernels take four lanes. The existing differential fuzzers against the
  compiled tier now run through the vector code too. Mutations caught: the guard limit
  ignored, an off-by-one lane count, swapped comparison operands, min/max without the NaN
  arm, a wrong broadcast lane, an inverted row check, a reversed compound update, a
  dropped load or store offset, negation as subtraction, `fabsf` dropped.

## 2026-12-14 — XLA BF16 GEMM dispatches to AMX

- `gemm_bf16_rows` now dispatches eligible untransposed row slices to the existing
  `VectorEngine::matMulBF16` AMX kernel when runtime capability detection confirms OS-enabled
  AMX and the row count, output width, and contraction dimension fit complete AMX tiles.
  Transposed shapes, tails, and hosts without AMX retain the existing in-tree fallback.
- `XlaGemmBf16` now checks an aligned interior row slice, including that rows outside the
  requested output range remain untouched. Its aligned full-matrix cases exercise the AMX
  route on capable hardware. The local Alder Lake host has no AMX, so local tests verify the
  portable path; the instruction path still needs an AMX hardware run.

## 2026-12-14 — Exact integer index values through HLO and the C ABI

- HLO literals now carry I32 and I64 payloads without converting index values
  through float32. Exact values survive Broadcast, Reshape, Transpose, Slice,
  Reverse, DynamicSlice, DynamicUpdateSlice, Concatenate, Pad, Select, and
  Gather from an integer table. Gather and Scatter indices plus DynamicSlice
  and DynamicUpdateSlice starts consume exact values; range clamping is applied
  at the operation boundary. Non-finite legacy float32 indices fail explicitly.
- Integer payloads remain materialized across fusion boundaries, and
  DynamicUpdateSlice refreshes its exact sidecar after applying updates.
  Validation rejects unsupported integer arithmetic/control-flow uses rather
  than rounding them through the evaluator's float32 compute view.
- Added typed C builder parameters/constants and typed single/multi-output
  execution for F32, I32, and I64 buffers. Existing float32 entry points remain
  available and reject modules that require integer parameter buffers.
- The optional VXLA1 `ITP1` trailer records integer parameter types and integer
  constants while leaving existing VXLA1 base records readable. Exact integer
  arithmetic, tuple/loop-carried integer values, and StableHLO source-type
  translation remain open.
- `XlaHloInterpreter` and `XlaExecutableCApi` pass in the LLVM-free Release
  build, including transformed I64 Gather inputs, exact I64 payload preservation,
  typed Scatter and slice starts, I32 constant round-trip, extreme-value
  clamping, and fused/materialized/serialized agreement. All 48 local XLA tests
  passed after rerunning the two local TCP tests with socket access. The full
  437-test local Release suite also passed after rerunning its 23 sandbox-blocked
  socket/service/cache tests with required local access and a `/tmp` PyTorch
  extension cache. Windows and macOS CI have not verified this worktree.

## 2026-12-14 — HLO elementwise region fusion

- `HloModule::evaluateMulti` now fuses single-use unary, binary, compare, select, explicit
  broadcast, linear reshape, transpose, validated slice/reverse, runtime-start dynamic-slice,
  edge/interior pad, concatenate, and the evaluator's current Gather index-vector/offset maps
  with paired operand/index batch dimensions into one output pass when their element maps are
  valid, including shape-preserving axis
  permutations, axis reversals, strided slices, negative-stride slices, and clamped
  DynamicSlice/Gather starts. Dynamic starts, Pad fill values, and Gather table/index inputs remain materialized;
  concatenate inputs also remain materialized. Shared array intermediates remain materialized.
  Other non-elementwise operators remain explicit boundaries.
- Large fused outputs run as disjoint thread-pool chunks with per-chunk scratch. Small
  outputs stay serial without starting the pool. `evaluateUnfused` provides a materialized
  reference path for debugging and exact differential checks.
- `XlaHloInterpreter` verifies bit-for-bit equality for arithmetic chains, shared values,
  compare/select branches, broadcast bias epilogues, reshape paths, rectangular and
  shape-preserving transpose/broadcast maps, positive- and negative-stride slices, selected
  reverse axes, clamped DynamicSlice and Gather starts, edge and interior padding,
  interior-axis concatenation, paired operand/index batch Gather maps, rejected mismatched
  batch extents, C-ABI builder execution, and a parallel
  32,768-element fused region.
- `bench_hlo_fusion` compares the same six-op graph and verifies bitwise output equality. A
  Release LLVM-free run on the local Alder Lake host measured 1.69× at 1,048,576 elements
  (10.145 ms fused vs 17.135 ms materialized, best of ten). This is a single-host result,
  not a cross-platform performance claim. `BenchHloFusionSmoke` checks correctness in CTest
  without timing thresholds.

## 2026-12-09 — Lane-divergent warp intrinsics: on every GPU, and mask-correct on every CPU tier

- **GPU tier, devices without 32-wide subgroups** (lavapipe's are 8 wide): warp intrinsics
  were emulated through shared memory only when every call was in block-uniform control flow;
  lane-divergent warp code was declined. Such kernels are now emitted *predicated*: each thread
  carries `active` and `alive` flags (and every loop holding a warp call or barrier a
  `break` and a `continue` flag); a warp call is evaluated by the whole block, with its
  operands (mask included) read as 0 for inactive lanes so they take no part; statements
  without warp calls run under the active flag; `if`/`else` narrow and restore it; loops run
  while any thread of the block still iterates (a shared flag between workgroup barriers);
  `return`/`break`/`continue` clear flags instead of branching. Still declined there, in
  divergent code: a warp call on the right of `&&`/`||` or in a branch of `?:`, a `switch`
  containing one, and a `__device__` helper that calls one.
- **CPU tiers (interpreter, compiled fibers, SSA native and evaluator)**: a warp rendezvous
  released when *every* live lane of the warp was parked at *any* warp operation, so lanes
  waiting in different branches (legal CUDA when each call's mask names exactly its lanes)
  were combined and read each other's values. Each tier now groups parked lanes by member
  mask: a group goes once every live lane its mask names is parked under that mask; if no
  group is complete and every live lane is parked, they go together (ill-formed masks).
  The interpreter also re-checks a warp when a lane exits (lanes waiting on a mask that
  names an exiting lane were left parked: a deadlock). The SSA tier now carries the shuffle
  mask (a fifth argument to the native warp helper: `r8` / `x4`), lowers `__syncwarp(mask)`
  to a masked rendezvous instead of a block barrier (which deadlocks when the warp has
  diverged), and its evaluator now holds a thread at `__syncthreads` until the whole block
  arrives (it let a warp that reached the barrier first run past it while another warp was
  still looping over shuffles).
- Tests: new `CudaWarpDivergent` runs a divergent kernel on the interpreter, compiled, SSA
  native and SSA evaluator tiers against an independent lockstep model of CUDA's mask
  semantics (full, partial and 2-D blocks; per-lane branches, loops with per-lane trip
  counts, `break`/`continue` inside a branch holding a ballot, do-while, a full mask naming
  exited lanes), plus a kernel whose warps loop different numbers of times before a block
  barrier and then split with `__syncwarp(mask)`. `VulkanBackend` runs the divergent kernel
  with warp emulation forced and on the device's own subgroups (Intel Iris Xe: 32 wide;
  lavapipe: predicated either way), against the compiled tier. Mutations caught: the old
  all-lanes release on each CPU tier, the SSA shuffle mask dropped, the evaluator barrier
  not held, no re-check at lane exit, the predication guard always taken, `blockAny` always
  false, break/continue ignored after a branch. Not caught, because they are equivalent: the
  extra `active` AND in ballots and reductions (inactive lanes already pass mask 0).

## 2026-12-09 — Every 64-bit atomic on every GPU (spin locks where the device has none)

- 64-bit `atomicMin`/`Max`/`Exch`/`CAS`, 64-bit atomics whose old value is used, and
  `double` `atomicAdd`/`atomicExch` were declined where 64-bit integers are emulated
  (Apple GPUs, devices without `shaderInt64`), and every 64-bit atomic was declined on
  devices with 64-bit integers but without `shaderBufferInt64Atomics` /
  `shaderSharedInt64Atomics` for that memory (the Intel Iris Xe GPU has no 64-bit
  `__shared__` atomics). They now run under spin locks: a lock word in a buffer the launch
  supplies (4096 for global memory, hashed from the 64-bit word's index — every pointer to
  a word finds the same lock — and 1024 for `__shared__` memory, hashed from the
  workgroup), taken by a compare-and-swap with acquire semantics and released with release
  semantics in the same loop iteration the thread won it, so lanes of a subgroup that lose
  retry and none waits on a lane that cannot run; inside, the value is read and written as
  two 32-bit atomic words (natively in `__shared__` memory, as the whole element), so the
  old value is one snapshot. `atomicAdd`/`Sub`/`And`/`Or`/`Xor` statements on emulated
  integers stay two 32-bit atomics, unless the kernel also has a locked atomic — then it is
  generated again with all of them locked (a split update is not atomic against a locked
  read-modify-write). `VulkanKernel::int64Emulated()` reports the device's mode. Tests:
  the 64-bit atomic cases (`i64atomic`, `i64split`, `si64split`, `si64atomic`,
  `structatom`, `datomic`, `dstruct`) may no longer be declined on any device; new
  `i64lock` under contention with used old values — tickets from `atomicAdd` (both words
  count arrivals, so every ticket is a distinct slot), a user CAS loop adding across the
  word boundary, an `atomicExch` chain (every value but the last returned once),
  `atomicMax`/`atomicMin` old values, and `__shared__` tickets per block; module checks
  (split statement: no lock; max / used value: locked; mixed: all locked; native without
  64-bit atomics: locked, no `Int64Atomics` capability). Run on lavapipe and the Intel GPU,
  native and emulated. Mutations caught: no regeneration for a mixed kernel, CAS writing
  the wrong operand, max computed as min, the high word not written, a native device's
  shared atomics not locked, the lock's test inverted, a used old value split.
- Follow-up: on the macOS runner's Apple GPU (MoltenVK) the first locked kernel never
  finished — lanes of one SIMD group spinning on the same lock hang there, even with the
  lock taken and released in one loop iteration. Each attempt is now made by one lane of
  the subgroup at a time (`OpGroupNonUniformElect`, core in Vulkan 1.1; the other lanes
  loop), so a lane never spins against a lane of its own subgroup. Module check: one elect
  per lock attempt (mutation without the elect caught).

## 2026-12-08 — Zero-copy GPU buffers (host memory imported in place)

- Each Vulkan launch copied every argument allocation to host-visible GPU memory and back.
  Where the device has `VK_EXT_external_memory_host` (Intel and other integrated GPUs,
  lavapipe; MoltenVK where it offers it), the host pages holding the allocations are now
  imported as device memory — page ranges of allocations that share a page merged into
  one import — and each buffer is bound inside its import at the alignment boundary at or
  below its allocation; the slack bytes are skipped through every pointer's push-constant
  element offset (and a new first-byte word in a surface's descriptor), so the kernel reads
  and writes the allocation where it lies and nothing is copied. The `printf` record
  buffer is page-aligned so it is used in place too. A buffer whose slack is not whole
  elements of every pointer into it (an 8-byte `long long*` 4 bytes past the boundary)
  and texture snapshots are copied as before, as is everything on other devices or with
  `VGRE_VULKAN_HOST_IMPORT=0`. On the Intel Iris Xe GPU and lavapipe every pointer and
  surface buffer of `VulkanBackend` is now used in place (0 copied but the 5 cases built
  to need a copy). New `VulkanBackend` case: float, struct, `unsigned long long` and
  surface buffers at 8 host offsets past a page boundary (4…4092 bytes), with pointers into
  an allocation's middle — results equal the CPU tier's, each buffer imported or copied
  (never both), 64-bit data copied exactly when the slack is not whole elements;
  `VulkanBackendInt64Emulated` now also runs with host import off, so CI covers both
  paths. `VulkanAbiLayout` checks the four new structures. Mutations caught: element
  offsets not shifted by the slack, the whole-element check dropped, a surface's first
  byte ignored in the shader, a surface buffer without its offset reference.

## 2026-12-08 — Automatic GPU selection follows drifting timings

- A launch size's tier was chosen once from one CPU and one GPU measurement. Now
  (`vgre::core::TierChooser`) every launch updates its tier's moving average (weight ¼),
  so a tier that slows down — a GPU busy with other work, thermal throttling, a loaded
  host — loses the size as soon as its average passes the other's; the tier not chosen is
  re-measured at intervals doubling from 16 to 1024 launches (back to 16 when the choice
  flips), so a tier that has become faster is found; a GPU launch the device declines
  counts as never faster until the next re-measurement. Test `TierChooser`: steady
  timings (re-measured after 16 then 32 launches, 6 of 1998 launches spent probing), a
  GPU that slows 10× (left within 4 launches) and recovers (found at the next probe), a
  CPU that slows, a declined GPU launch. Mutations caught: no moving average, no probes, no
  doubling, a probe averaged instead of taken fresh, a decline ignored.

## 2026-12-08 — Integer literal types as C on every tier; split 64-bit atomics

- Fixed: integer literals beyond `long long` (`0x8000000000000000ull`,
  `18446744073709551615ull`) were read with `strtoll`, which saturates — every tier got
  `0x7fffffffffffffff`. Literals now get C's type by value, base and suffix (int, unsigned
  int, long long, unsigned long long), and every tier uses it: the compiled tier, the PTX
  interpreter and the SSA tier typed `5u` / `0xffffffff` as signed (so `x < 5u`, `x / 3u`,
  `x % 7u` with a negative `x` differed from C), and the PTX codegen's constant folder
  folded unsigned comparisons with signed semantics (`-1 < 0u` gave 1). Also fixed on the
  SSA tier: `%`, `&`, `|`, `^` did not convert a signed operand to the unsigned common type.
  The native x86-64 JIT (signed 32-bit only) now leaves kernels with unsigned or 64-bit
  literals to the other tiers. New test `IntLiteralTypes`: 22 expressions × 311 inputs on
  the compiled, interpreter and SSA tiers against the host C++ compiler (each of the four
  fixes reverted alone fails it); Vulkan case `i64lit`, native and emulated.
- Where 64-bit integers are emulated, `atomicAdd` / `atomicSub` / `atomicAnd` / `atomicOr` /
  `atomicXor` used as statements now run on the GPU as two 32-bit atomics: add (sub) passes
  the carry (borrow) of its own low-word update to the high word, so the words end exact in
  any order; the old value is not one atomic snapshot, so kernels that use it (and 64-bit
  min/max/exchange/CAS) stay on the CPU tiers. New cases `i64split` (global memory and a
  64-bit struct member) and `si64split` (`__shared__`) — the latter now runs on the Iris Xe,
  which has no native shared 64-bit atomics. Mutations caught: no carry, no borrow, carry
  as ≤ (after adding a low-word-zero addend — which exposed the literal bug above), high
  word ignored.

## 2026-12-08 — 64-bit integers on every GPU (emulated as 32-bit pairs)

- `long long` / `unsigned long long` now run on the Vulkan tier on every device. Where the
  device has no `shaderInt64`, and on Apple GPUs (Metal's compiler failed 64-bit integer
  arithmetic inside loops, so such kernels used to stay on the CPU), a 64-bit integer is a
  `uvec2` of its low and high words — the same bytes in buffers, push constants and shared
  memory — and every operation is lowered to 32-bit arithmetic: add/subtract with carry,
  multiply from 16-bit partial products, shifts (amount modulo 64, never a 32-bit shift by 32),
  signed/unsigned comparisons, min/max/abs, conversions to and from float/double, and division
  and remainder as a 64-step shift-and-subtract loop with C's truncation and remainder sign.
  The SPIR-V then declares no 64-bit integer type or `Int64` capability. 64-bit atomics need
  native 64-bit integers and are declined there (to the CPU tiers).
  `VGRE_VULKAN_INT64_EMULATION=1` forces the emulation on any device: the new
  `VulkanBackendInt64Emulated` test runs the whole Vulkan suite that way on every CI lane. New
  case `i64div` (divisors up to 2^64 − 1, negative divisors, remainders) and `abs` on 64-bit.
  Bit for bit against the CPU tiers on lavapipe and the Iris Xe; mutations caught (18): no
  carry, no borrow, no partial-product carry, a missing cross product, wrong shifts by ≥ 32 or
  without the spilled bits, logical instead of arithmetic fill, unsigned high-word compare,
  low-word-only equality, remainder sign, no subtraction / 63 steps in division, float→int
  below 1 and sign, sign- vs zero-extension, min/max swapped, `abs` without negation.

## 2026-12-08 — Exact division and square root on every GPU

- Exact-math float division and `sqrtf` no longer need `shaderFloat64`: they are computed on
  the bit patterns in 32-bit integer arithmetic — operands unpacked (subnormals normalised),
  a 25-bit restoring long division / 25-digit square root, round to nearest even with a sticky
  bit, gradual underflow, overflow to ∞, IEEE special operands. They are the same on every
  device (Intel Iris Xe and Apple GPUs, which have no fp64, now run them), need no subnormal
  support from the device, and replace the fp64 residual correction and its
  `VGRE_VULKAN_TEST_PERTURB_DIV` testing hook. Test: 262 144 operand pairs (categories now
  drawn independently for both operands, so every special/subnormal/overflow pairing occurs),
  bit for bit on lavapipe and the Iris Xe. Mutations caught (12): no ties-to-even, no remainder
  sticky bit, subnormal shift off by one, no overflow to ∞, 24 quotient bits, 24 root digits,
  exponent parity swapped, x/∞ ≠ 0, x/0 ≠ ∞, 0/0 ≠ NaN, √−x ≠ NaN, subnormal input exponent.

## 2026-12-08 — Subnormal probe; stale GPU kernels after re-initialisation

- A device that does not report `shaderDenormPreserveFloat32` is now *measured*: once per
  process a probe kernel multiplies, adds and subtracts subnormal and near-normal operands in
  exact mode and compares every result with the host's, bit for bit; exact float arithmetic
  runs there only if all match. Linux lavapipe (keeps subnormals, does not report it) passes;
  Windows lavapipe (flushes them) is declined — replacing an environment hook that assumed it.
- Fixed: GPU (backend) kernels survived `vgre_shutdown`, and kernel ids restart at 1, so a new
  session's kernel could run the previous session's GPU code under the same id (macOS CI:
  TensorFlowIntegration's dense layer, max error 39, with automatic GPU selection on
  MoltenVK). Shutdown now clears them and a JIT registration never keeps a stale one; the
  Vulkan test re-initialises and checks a second session's kernel. The earlier Apple-only
  `NoContraction` gating, a wrong guess at this failure, is reverted.

## 2026-12-08 — Exact-math mode: kept subnormals, correctly rounded division and sqrt

- Exact-math GPU kernels now ask the device to keep float subnormals and IEEE ±0/Inf/NaN
  (`VK_KHR_shader_float_controls`: `DenormPreserve` / `SignedZeroInfNanPreserve` execution
  modes); a device that does not report `shaderDenormPreserveFloat32` runs no exact float
  arithmetic (integer kernels still qualify). Found by a new bit-for-bit test of +, −, × over
  262 144 operand pairs (subnormals, the normal/subnormal boundary, overflow, specials): the
  Intel Iris Xe flushed subnormals in 75 445 of them; with the execution mode, 0.
- Float division and `sqrtf` are exact in exact-math mode on a device with `shaderFloat64`
  (and subnormal preservation): an approximate double quotient / root is rounded to float and
  corrected among its neighbours with residuals computed exactly in double (c·y, (c ± ½ulp)²),
  ties to even, overflow at exactly 2^128 − 2^103, IEEE special operands. Such kernels now
  qualify for automatic GPU selection there. In exact mode every float conversion, comparison
  and arithmetic result is marked `NoContraction` (NIR's "exact"): lavapipe's compiler had
  folded `f64(f32(q))` back to `q`, which silently skipped the rounding. Test: the same 262 144
  pairs divided and square-rooted, bit for bit, on lavapipe — with the approximate results
  deliberately perturbed by 2^−30 (`VGRE_VULKAN_TEST_PERTURB_DIV`, a testing hook) so the
  correction is exercised although lavapipe's double division is already correctly rounded.
  Mutations caught: no ties-to-even, no overflow rule, no
  correction, no square-root nudge, unmarked conversions, no `DenormPreserve`. (Division by
  zero is natively correct on lavapipe, so its special case is not distinguishable there.)

## 2026-12-08 — Automatic GPU selection (default on a hardware GPU)

- Kernels are now placed on the GPU automatically when that cannot change their results: with
  `VGRE_EXEC_BACKEND` unset and a hardware Vulkan GPU present (or `VGRE_EXEC_BACKEND=auto` on
  any Vulkan device), each from-source kernel is also compiled for the GPU in **exact-math
  mode**, which accepts only code whose GPU results are bit-identical to the CPU tiers' — IEEE
  +, −, × marked `NoContraction` (never fused into a multiply-add), exact conversions, integer,
  warp and shared-memory code, point texture fetches — and declines float division, square
  roots, transcendental and fused functions, float atomics, atomics whose returned value is
  used (their values depend on thread order), `printf` (line order) and filtered or sRGB
  textures. Per launch size (log2 of the thread count) the first launch runs on the CPU tiers
  and the second on the GPU, both timed; later launches use the faster. Any explicit
  `VGRE_EXEC_BACKEND` (`vulkan` forces the GPU tier as before; `native`, `ssa`, `compiled`,
  `interp`, `cpu`) turns it off. Test: through the engine, an exact kernel's four launches are
  bit-identical to the IEEE result (launch 1 on the CPU, launch 2 on the GPU), while a division,
  `sqrtf`, and an atomic whose value indexes memory each keep their kernel on the CPU tiers.
  Mutations caught: division accepted, atomics' returned values accepted, no CPU measurement
  first. (`NoContraction` cannot be checked on the local GPUs, which do not fuse unmarked
  multiply-adds either.)
- In an LLVM build the engine pairs such a kernel with its from-scratch CPU tier (bit-identical
  to the LLVM JIT) instead of the JIT; other kernels keep the JIT. `VGRE_EXEC_BACKEND=auto` is
  routed to the engine, not the C API's CPU-only dispatcher.
- `libvgre_cudart` now hides its statically linked LLVM like `libvgre` (`--exclude-libs`): with
  the GPU tier opened by default, a Mesa Vulkan driver (linked to the system libLLVM) loaded into
  a process using the CUDA-runtime shim bound its static constructors to our LLVM 18 and crashed
  at load (MetricsServer, CuptiHwCounters and HIPRuntimeLayer on this machine).

## 2026-12-08 — Mipmapped LOD fetches on the GPU tier

- Vulkan tier: `tex2DLod` on a mipmapped texture and `tex2DLayeredLod` on a mipmapped layered
  array run on the GPU: the launch uploads the whole mip chain (`TextureManager::
  snapshotMipChain`, new) followed by the level offsets and the layer stride, and the shader
  blends the clamped LOD's two levels as `TextureManager` does (per-level size and addressing,
  texel coordinates scaled by 2^−level, `tex2DLod` blending in double with its early-out below a
  1e−5 blend, the layered form in float through its filter). Texture descriptors moved from
  push constants into the uploaded buffer (13 words per texture overflowed the 128 guaranteed
  push-constant bytes with four textures). Test: 16 mode/filter/coordinate combinations of LODs
  below, between, at and past the levels agree with the compiled tier on the Intel Iris Xe and
  lavapipe. Mutations caught: no early-out, the layer stride ignored, texel coordinates not
  scaled by level, level offsets ignored, the mip path never taken.

## 2026-12-08 — Cubic, anisotropic, sRGB and double textures on the GPU tier

- Vulkan tier: textures with cubic (Catmull-Rom) or anisotropic filtering, sRGB decoding and
  `double` texels (where the device has `shaderFloat64`) run on the GPU as `TextureManager`
  samples them: cubic sums 4 (1D) / 16 (2D) taps with the same weights evaluated in the same
  order (a different order made a weight exactly 0 instead of tiny, turning an infinite texel's
  contribution into NaN on lavapipe), anisotropic averages `maxAnisotropy` bilinear samples along
  each axis (tex1D treats it as cubic and tex3D as trilinear, as `TextureManager` does), sRGB
  decodes 8/16-bit unsigned texels with a float `pow`. Test: 288 combinations of element type
  (now with `double`), address mode, filter, anisotropy 1–7, sRGB and coordinate kind agree with
  the compiled tier on lavapipe and (256, without `double`) on the Intel Iris Xe; without
  `shaderFloat64` a `double` texture is declined. Mutations caught: a wrong cubic weight, the
  anisotropy clamped to 2, no sRGB decoding, `double` texels misread, anisotropic tex1D not cubic.
- The cubic and anisotropic paths run in structured branches for their filter only (the
  anisotropic samples in a loop): computing every path in every thread made `VulkanBackend`
  time out (600 s) on the Windows and macOS runners. The test also compiles each kernel once
  across its texture combinations (lavapipe: 50 s → 13 s), and keeps infinite halves out of
  cubic/anisotropic textures — whether an infinite texel times a weight that rounds to 0 gives
  NaN or infinity depends on whether the host compiler fuses the CPU tier's multiply-adds
  (aarch64 GCC does).

## 2026-12-08 — 64-bit integer loops on Apple GPUs stay on the CPU

- VGRE asks MoltenVK for precise Metal math (`MVK_CONFIG_FAST_MATH_ENABLED=0`, unless the
  variable is set): MoltenVK compiles with fast math by default, under which Metal fused the
  surface test's `i * 0.3333f - 50.0f` into a multiply-add, 1 ulp from the CPU tier. (The test
  now also writes exactly computed values.) The CI's surface failure confirmed the 64-bit loop
  declines: those four cases are declined on the Apple GPU and every other case passes there.

- On the macOS runner's Apple GPU (MoltenVK → Metal), every kernel with 64-bit integer
  arithmetic inside a loop fails pipeline creation ("Compilation failed", no diagnostic; the
  generated Metal source is valid) — a 64-bit counter, a 64-bit accumulator with a 32-bit
  counter, a 64-bit `while` — and after a few such failures the Metal compiler fails every later
  pipeline of the process. Storing 64-bit per-thread values as 32-bit word pairs did not help
  (tried and reverted). The Vulkan tier now declines such kernels on Apple GPUs (vendor 0x106B)
  at compile time, before any pipeline is attempted, so they run on the CPU tiers and the rest
  of the process keeps the GPU. Found by splitting the 64-bit test into per-construct kernels
  (`i64loop`, `i64ctr`, `i64acc`, `i64while`, which stay) and logging MoltenVK's Metal source on
  CI.

## 2026-12-08 — Layered, cubemap and LOD texture fetches on the GPU tier

- Vulkan tier: `tex1DLayered`, `tex2DLayered`, `texCubemap`, `texCubemapLayered`, and
  `tex2DLod` / `tex2DLayeredLod` on textures without mip levels run on the GPU as
  `TextureManager` samples them (all layers uploaded — `snapshotTexture` now copies every
  layer —, the layer clamped, the cube face and face coordinates from the direction, the border
  colour for a zero direction). Their float divisions are rounded to nearest as on the host:
  Vulkan's `OpFDiv` is only accurate to 2.5 ulp, which moved coordinates across texel
  boundaries on the Intel GPU; the quotient is now computed in double where the device has it,
  else corrected by comparing exactly evaluated residuals of neighbouring quotients
  (Veltkamp/two-product). A mipmapped texture sampled at a LOD is declined to the CPU tiers.
  Test: 48 combinations of element type, address mode, filter and coordinate kind over all six
  fetches (layers −1 … L, cube directions including zero) agree with the compiled tier on the
  Intel Iris Xe and lavapipe; the mipmapped decline leaves memory untouched. Mutations caught:
  a wrong cube face orientation, no layer clamp, the plain Vulkan division, no border for a zero
  direction, the 1D layer ignored.

## 2026-12-08 — Surfaces on the GPU tier

- Vulkan tier: `surf2Dread<float>` and `surf2Dwrite` on a `cudaSurfaceObject_t` kernel
  parameter run on the GPU for every element type but `double`: the surface's memory is bound
  directly (copied back when the kernel writes it), elements convert as `TextureManager` (half
  rounds to nearest even, integers truncate toward zero, unsigned 32-bit values ≥ 2^31
  convert unsigned), sub-word elements written by neighbouring threads use the atomic and/or
  pair, reads outside the surface give 0 and writes there do nothing. Test: every element type,
  reads and writes inside and in a 2-element margin around a 13×7 surface, byte-identical to
  the compiled tier on the Intel Iris Xe and lavapipe. Mutations caught: the field not cleared
  before it is set, reads and writes outside not ignored, half truncated, large unsigned values
  converted signed.

## 2026-12-08 — FP16 textures and surfaces decode zeros, subnormals and infinities

- `TextureManager` decoded FP16 texels and surface elements with a local converter that treated
  exponent fields 0 and 31 as normal numbers: `+0` read back as 2^-15, subnormals as values near
  2^-15, infinity as 131008. Its surface encoder truncated instead of rounding to nearest even
  and wrote 70000 as a NaN (`0x7fff`). Both now use the shared IEEE binary16 codec
  (`xla/half.h`). `test_cuda_texture` checks FP16 surface writes and reads and zero/subnormal/
  infinite texels against the codec; the Vulkan texture test's FP16 textures now include zeros,
  subnormals, the smallest normal and infinities (the old decoder fails both).

## 2026-12-08 — Vector texture fetches on the GPU tier

- Vulkan tier: `float4 v = tex2D<float4>(t, x, y)` and the `tex1D` / `tex3D` forms, into any
  float or int vector type, read each member from a texel channel exactly as
  `TextureManager::tex*Chan` (float channels of a multi-channel float texture, the value as
  channel 0 of other textures, 0 past the channels; 1D and 3D the nearest texel, 2D also a
  float bilinear blend). Test: 48 combinations of 4/2/1-channel textures, address mode, filter
  and coordinate kind agree with the compiled tier on the Intel Iris Xe and lavapipe — point sampling exactly, the float bilinear blend within float's error (the CPU tier's multiply-adds are fused by aarch64 GCC and clang-cl, which CI showed as 1-ulp differences).
  Mutations caught: every channel read at channel 0, channels past the texel's not zero, the
  2D blend ignored.

## 2026-12-08 — Textures on the GPU tier

- Vulkan tier: `tex1Dfetch`, `tex1D`, `tex2D` (`tex2D<float>`) and `tex3D` on a
  `cudaTextureObject_t` kernel parameter run on the GPU. At each launch the texture's texels
  (`TextureManager::snapshotTexture`, new) are uploaded as a storage buffer and its descriptor —
  size, element size and type, address mode, filter, normalized coordinates, border colour —
  goes in push constants; the shader repeats `TextureManager`'s sampling: clamp / wrap / mirror
  / border addressing per axis, the border colour outside a border texture, float, half and
  8/16/32-bit signed and unsigned texels (a `float4` texture's first channel), point sampling,
  and the linear blend at `coordinate − 0.5` (bilinear, trilinear) in double where the device
  has `shaderFloat64` — as `TextureManager` — else in float. Cubic or anisotropic filtering,
  `double` and sRGB textures decline the launch to the CPU tiers. Test: 128 combinations of
  element type, address mode, filter and coordinate kind, each sampled at 700 coordinates in
  and well outside 1D/2D/3D textures by all four fetches, agree with the compiled tier on the
  Intel Iris Xe and lavapipe (point sampling exactly, linear within float's error relative to
  the largest texel); a cubic texture is declined with memory untouched. Mutations caught:
  mirror reflection off by one, no border colour, negative wrap, normalized coordinates not
  scaled, `int8` texels zero-extended, the half-texel offset dropped.

## 2026-12-07 — Device `printf` on the GPU tier

- Vulkan tier: `printf` runs on the GPU. Each call reserves its words in a record buffer with
  an atomic add (word 0 counts them) and writes its call index and argument words — 32-bit
  integers, 64-bit integers and doubles as two words, floats as their bits (widened to double
  on the host, exactly), string literals for `%s` known statically; the host formats the
  records after the launch with the CPU tiers' formatter (`device_printf.h`), in the order the
  device reserved them, so one thread's lines keep program order. The buffer is 1 MiB
  (`VGRE_VULKAN_PRINTF_BYTES`); a record that does not fit is dropped whole. `printf` returns
  the argument count, as in CUDA; a pointer argument is rejected (on the GPU it is an offset
  into a buffer). Test: a kernel printing every argument type from the kernel, a helper and a
  loop gives exactly the compiled tier's 643 lines and return values on the Intel Iris Xe and
  lavapipe; with a 4 KiB buffer only whole lines appear. Mutations caught: the two words of a
  64-bit argument swapped, every record decoded as the first call.

## 2026-12-07 — Structs of any size on the GPU tier

- Vulkan tier: structs whose size is not a multiple of 4 bytes — `char2`, `uchar3`, `short3`,
  `char3`, user structs of 8/16-bit and `__half` members such as `{char a; short b; char c;}` —
  run. In a buffer they are byte-addressed (element i at byte i·sizeof; each member a field of
  the word holding it, stored with the atomic and/or pair, so neighbouring threads' elements in
  one word stay intact; the pointer must be aligned to the struct's alignment); in per-thread
  and `__shared__` storage each is padded to whole words; by-value parameters copy exactly
  sizeof bytes. Pointer stepping counts bytes on such buffers. New case `packed` (`uchar3`
  image with neighbour stores, `char2`, `short3`, a 6-byte user struct, `__shared__` and
  per-thread `uchar3` arrays, `make_uchar3`/`make_short3`, a stepped `uchar3*`, `uchar3` and
  struct by-value parameters) agrees with the compiled tier on the Intel Iris Xe and lavapipe.
  Mutations caught: elements a word apart instead of sizeof bytes, members at the wrong byte,
  a wrong bit position for 16-bit members.

## 2026-12-07 — 64-bit `switch` on Apple GPUs

- Vulkan tier: a `switch` on a 64-bit selector now switches on the 32-bit index of its
  matching label (compared at full width; one past the last label for none). Metal, through
  MoltenVK on the macOS runner's Apple GPU, rejected the pipeline with a 64-bit `OpSwitch`
  ("Compute pipeline compile failed") — found by the per-group 64-bit kernels and MoltenVK's
  error log added in the previous change. Mutation caught: indices assigned to the wrong
  labels. The 64-bit struct-member atomics moved from `mixstruct` to their own case
  `structatom`, so `mixstruct` still runs on devices without `shaderBufferInt64Atomics` (the
  Apple GPU) and only the atomics are declined there.

## 2026-12-07 — 8/16-bit integers, `__half` and mixed-member structs on the GPU tier; struct arrays and 64-bit fixes on the CPU tiers

- Vulkan tier: `char`/`signed char`/`unsigned char`/`short`/`unsigned short` and `__half`
  run on every device, without the `Int8`/`Int16`/`Float16` capabilities. Buffers of them are
  packed 4 or 2 to a 32-bit word; a load shifts its field out and sign/zero-extends (or decodes
  the half), and a store clears and sets its field with an atomic and/or pair, so threads
  writing neighbouring elements of one word never lose each other's bytes. In registers the
  values are 32-bit integers or floats wrapped (or rounded to half: round to nearest even,
  subnormals, overflow to infinity, quiet NaN) on every store, cast, parameter and return,
  including 1- and 2-byte scalar parameters, `__shared__` and per-thread arrays and `__device__`
  helpers. The `__half` intrinsics (`__float2half`, `__half2float`, `__hadd`…`__hfma`, `__hneg`,
  `__habs`, `__hmax`/`__hmin`, the six comparisons, `hsqrt`, `hrsqrt`, `hrcp`, `hceil`,
  `hfloor`, `htrunc`, `hrint`, `hexp`/`hexp2`/`hexp10`, `hlog`/`hlog2`/`hlog10`, `hsin`,
  `hcos`) compute in float and round to half, as the CPU tiers do. Atomics on 8/16-bit or
  `__half` data are declined (the CPU tiers have none either).
- `test_vulkan_backend` cases `narrow` (packed stores from neighbouring threads, wrap on
  store/cast/compound assignment, 1- and 2-byte parameters, a `short` helper, `__shared__` and
  per-thread narrow arrays), `half` (the intrinsics: exactly rounded ones bit for bit, the float
  functions within one half ulp; a negative `__half` parameter) and `halfcodec` (all 65536
  halves to float and 131072 floats of every relevant exponent — ties, subnormal results,
  overflow, NaN, ±0 — to half, bit for bit) pass on the Intel Iris Xe and on lavapipe.
  Mutations caught: no sign extension, a store without the clearing atomic, ties not rounded
  to even, no NaN quieting, a wrong subnormal scale, overflow one exponent late, a wrong
  `hexp` constant, `__hne` as `==`, `__hmax` as min, the parameter's sign bit dropped, casts
  without wrapping. (The halfcodec case also caught the GPU decode keeping signalling-NaN
  payloads that the CPU tiers quiet.)
- Fixed in the CPU tiers' fp16 codec (`xla/half.h` `f32_to_f16`): a float just below the
  smallest normal half that rounds up to it (e.g. `0x387ff000`) came out as `+0` instead of
  `0x0400`, because the rounding carry out of the subnormal mantissa was masked off.
  `test_cuda_half` now checks the codec against the CUDA runtime's own conversion over about
  40 million floats, plus every half's round trip.
- Vulkan tier: structs may mix 32-bit, 64-bit (`long long`, `double`), 8/16-bit and `__half`
  members and have padding (size a multiple of 4 bytes; `uchar4` included). A 64-bit member is
  two words (loads and stores split), a narrow member a field of its word (per-thread stores
  read-modify-write, `__shared__` and global ones atomic and/or); by-value struct parameters are
  copied as raw words; `atomicAdd`/`Max`/… on a 64-bit member of a struct in a buffer (also a
  `double` one, as compare-and-swap) go through the buffer's 64-bit view, and a struct pointer
  with 64-bit members must be 8-byte aligned (else the launch runs on the CPU). Cases
  `mixstruct` (buffer, by-value, `__shared__` and per-thread structs of three layouts with
  random padding bytes that must survive, 64-bit member atomics, `uchar4`) and `dstruct` (a
  `double` member and a `double` atomic on it) agree with the compiled tier on the Intel Iris Xe
  and lavapipe. Mutations caught: the high word of a 64-bit member at the wrong offset, narrow
  fields at byte 0, the per-thread field store clearing the whole word, 64-bit atomics on the
  word instead of the 64-bit index.
- Vulkan tier: `long long`/`unsigned long long` → `float`/`double` conversions round to nearest
  even in integer arithmetic (keep the top 24/53 bits, round on the rest, scale by a power of
  two). Mesa (Intel and lavapipe) lowers the plain conversion by converting the two 32-bit
  halves and adding, which rounds twice — `(float)x` was off by one ulp for thousands of the
  test's values. The 64-bit Vulkan test is split into one kernel per group of operations
  (arithmetic, min/max, switch, float conversions, `double` conversions, push constants), so a
  device whose shader compiler rejects one construct names it, and `test_vulkan_backend` turns
  on MoltenVK's error log: the macOS lane (MoltenVK on the runner's paravirtual Apple GPU)
  failed to create the pipeline of the combined kernel.
- CPU tiers: arrays of structs in per-thread and `__shared__` memory now run on the compiled
  tier (they were rejected: "a pointer to an array of structs is not supported") — held as
  bytes in real per-thread and block memory, so members, whole-struct copies, `&arr[i]`,
  pointers and atomics use the ordinary memory paths. The PTX code generator declared every
  `__shared__` struct array with **0 bytes** (`elemBytes()` of a struct), so the interpreter
  read and wrote nothing; it is sized from the struct table now, per-thread struct arrays
  support member access (they were rejected), and `&p->f` / `&arr[i].f` work, also as atomic
  targets. Scalar `__shared__` structs and `__half` — which no CPU tier ran — are lowered to
  one-element arrays. New test `CudaStructArrays` checks both tiers against the host. Mutations
  caught: the 0-byte declaration, per-thread struct arrays in the global space, one array
  shared by all threads, the lowering switched off.
- CPU tiers: `max`/`min` of `unsigned long long` compared signed on the compiled tier and the
  SSA tier (evaluator, x86-64 and AArch64 code), so `max(q, 5ull)` with q ≥ 2^63 returned 5.
  The compiled tier now compares in the arguments' common type; SSA uses unsigned compares
  (`cmovb`/`cmova`, `hs`/`ls`) for unsigned types. `VGRE_SSA_NATIVE=0` keeps SSA programs on the
  portable evaluator, and `CudaInt64` runs SSA both ways.
- `CudaInt64`: the host reference is built with wrapping signed arithmetic; Release builds
  had folded `|INT64_MIN|` to a positive value, failing the test against tiers that wrap
  correctly.

## 2026-12-07 — Warp intrinsics without 32-wide subgroups on the GPU tier; unsigned warp masks

- Vulkan tier: on a device without 32-wide subgroups (lavapipe's are 8 wide), when the lane
  probe finds subgroup lanes are not CUDA warps for a block shape, or with
  `VGRE_VULKAN_WARP_EMULATION=1`, every warp intrinsic (shuffles with widths, ballots, votes,
  `__activemask`, `__syncwarp`, reductions, matches; 64-bit values as two words) exchanges
  values through a `__shared__` word per thread between two workgroup barriers, with lanes the
  32 consecutive linear thread ids and a partial last warp's missing lanes inactive. Barriers
  need block-uniform control flow, so a new analysis accepts a kernel only when every warp
  call — including inside `__device__` helpers — is reached by the whole block together:
  conditions, loops and switches on uniform values only (literals, `blockIdx`, `blockDim`,
  `gridDim`, kernel parameters, locals only ever assigned those), and no earlier per-thread
  `return`, `break` or `continue`. Otherwise the kernel is declined, naming the first such
  call and its line.
- `test_vulkan_backend` case `warpemu` (the warp test's operations, a helper reduction, a
  branch on `blockIdx`, 64-bit shuffles and matches, four block shapes including a partial
  warp) is exact against the compiled tier on lavapipe and, forced, on the Intel Iris Xe;
  `i64warp` now also runs on lavapipe. Mutations caught: all lanes treated as present,
  lanes indexed without the warp base, reductions without the identity for missing lanes,
  the analysis accepting divergent calls or calls after a per-thread `return`.
- Fixed on the CPU tiers: `__ballot_sync`, `__activemask`, `__match_*_sync` and
  `__reduce_{and,or,xor}_sync` returned a signed `int`, so widening a mask with bit 31 set
  (`(long long)__ballot_sync(...)`) gave a negative value on the compiled tier and in the PTX
  path; they are `unsigned` as in CUDA (the SSA tier's types follow the same rules).
  `test_cuda_int64` checks it.

## 2026-12-07 — 64-bit integers on the GPU tier; 64-bit fixes on the CPU tiers

- Vulkan tier: `long long`, `unsigned long long` and `long` (scalars, `T*` buffers,
  push-constant parameters, locals, `__shared__`) on devices with `shaderInt64`, enabled at
  device creation. Widening converts by the source's signedness, narrowing keeps the low
  bits, unsigned 64-bit division, remainder, shifts, compares, `min`/`max` use the unsigned
  opcodes, and a 64-bit `switch` selector gets 64-bit case literals. `__double_as_longlong` /
  `__longlong_as_double` are bitcasts. 64-bit shuffles run as two 32-bit shuffles (no
  `shaderSubgroupExtendedTypes` needed) and `__match_*_sync` compares a 64-bit value (and a
  `double`, by its bits) at full width.
- Vulkan tier: 64-bit integer atomics (`atomicAdd/Min/Max/And/Or/Xor/Exch/CAS`) through
  `VK_KHR_shader_atomic_int64` where the device reports `shaderBufferInt64Atomics` (global)
  or `shaderSharedInt64Atomics` (`__shared__`), and with them `atomicAdd` / `atomicExch` on
  `double` as a 64-bit compare-and-swap on the bits (`__shared__` doubles are stored as their
  bits). A kernel outside the device's features is declined with the missing feature named.
- `test_vulkan_backend` cases `int64`, `i64atomic`, `si64atomic`, `datomic` and `i64warp`
  match the compiled tier exactly on the Intel Iris Xe (which has `shaderInt64` and buffer
  64-bit atomics but no fp64 or shared 64-bit atomics, so `si64atomic` and `datomic` are
  declined for exactly that) and on lavapipe (all but `i64warp`, whose subgroups are 8
  wide). Mutations caught: widening always zero-extending (11843 mismatches), unsigned
  compares as signed (9864), dropping the high half of a 64-bit shuffle (6040), narrowing a
  64-bit switch selector (rejected as duplicate labels).
- Fixed on the CPU tiers (silent wrong results found by the GPU comparison):
  `unsigned long long` compares, division, remainder and right shifts ran signed on the
  compiled tier, and compares on the SSA tier (`q > 0xFFFFFFFFull` was false for q ≥ 2^63);
  a `switch` on a 64-bit selector compared only the low 32 bits on the compiled tier and in
  the PTX code generator (`case 0x100000001:` matched 1); `__match_any_sync` /
  `__match_all_sync` compared 64-bit values by their low 32 bits and floats converted to
  integers (1.25 matched 1.75) on the compiled tier, the PTX path and SSA (which now
  declines a float match instead); `(double)` of an `unsigned long long` ≥ 2^63 converted as
  signed on the compiled tier and SSA; and a shift took the common type of both operands
  instead of the left one's on all three CPU tiers (`int >> unsigned long long` shifted a
  negative int logically, as a 64-bit value).
- Added: unary `~` in the PTX code generator (`not.b32/.b64`; kernels using it were
  rejected by the interpreter tier), `match.{any,all}.sync.b64` in the interpreter, and
  `__double_as_longlong` / `__longlong_as_double` on the compiled tier.
- New `test_cuda_int64` runs 64-bit arithmetic, switches, conversions, shuffles, matches and
  bit reinterpretation on the compiled, SSA and interpreter tiers against the same code
  compiled for the host; reverting each fix above fails it.

## 2026-12-07 — Structs and vector types on the GPU tier; whole-struct copy fixes on the CPU tiers

- Vulkan tier: structs and CUDA vector types whose members are all 32-bit `int` /
  `unsigned` / `float` (`float4`, `int2`, `uint3`, user structs without padding). A struct
  is a run of 32-bit words in the buffer or array that holds it — member i is word i, and a
  float member of integer storage is bitcast — so `T*` parameters, per-thread and
  `__shared__` struct arrays and scalars, `.` / `->` / `p[i].f` / `*p`, whole-struct copies,
  `make_*`, `&p[i].f` (also as an atomic target), struct pointer locals stepped by whole
  structs, and casts between `float*` and `float4*` (any view of the same words) all work.
  By-value struct and vector parameters travel as push-constant words and are copied into a
  local. `test_vulkan_backend` cases `structs` (against the compiled tier), `sparam`, and
  `sstruct` (`__shared__` structs with atomics on their members, against host values) are
  exact on the Intel Iris Xe and lavapipe; dropping the per-struct offset scaling fails
  `structs` on 10968 of 15132 values.
- Fixed in the compiled tier (silent wrong results): a whole-struct store whose source is
  memory — `out[i] = in[i]`, `o[i] = *g` with struct pointers — stored only member 0 and
  left the rest untouched; and `p[i] = make_float2(p[i].y, p[i].x)` read members it had
  already overwritten. Whole-struct assignment to an existing struct variable (`b = a`,
  `a = p[i]`, `a = make_T(a.y, …)`) was rejected; it now works, reading the whole source
  first.
- Fixed in the PTX path (interpreter tier): `a = make_float4(a.y, a.x, …)` read members it
  had already overwritten; `a = *p`, `p[i] = q[j]` and `*p = …` whole-struct copies were
  rejected or fell through to a scalar store. All read the source completely before storing.
- Parser: `(float4*)p`, `(MyStruct*)p` and `sizeof(MyStruct)` parse (a struct or vector
  type in parentheses was not recognised as a type), and `sizeof` of a struct is its table
  size instead of 0.
- `test_cuda_vectypes` case `struct-copies` checks every copy form, including in-place
  swaps through memory, on the compiled tier and the interpreter against host values.

## 2026-12-07 — Warp intrinsics on the GPU tier (subgroup operations)

- Vulkan tier: `__shfl_sync` / `__shfl_up_sync` / `__shfl_down_sync` / `__shfl_xor_sync`
  (sub-warp `width`, and the legacy `__shfl*` forms), `__ballot_sync`, `__any_sync`,
  `__all_sync`, `__activemask`, `__syncwarp`, `__reduce_{add,min,max,and,or,xor}_sync` and
  `__match_any_sync` / `__match_all_sync` lower to `OpGroupNonUniform*` operations, with the
  CPU tiers' rules for inactive or out-of-segment source lanes and for masks.
- Device side: the subgroup properties are read through `vkGetPhysicalDeviceProperties2`,
  and the subgroup size is requested as 32 with `VK_EXT_subgroup_size_control` when the
  device can. That request matters: the Intel Iris Xe reports a subgroup size of 32 but ran
  compute shaders 16 wide without it. Vulkan does not say which invocations form a
  subgroup, so a probe kernel checks once per block shape that lane l of subgroup w is
  thread 32·w + l (CUDA's warp layout) before a warp kernel runs; otherwise the launch
  declines and the kernel runs on the CPU. Devices without 32-wide subgroups (lavapipe is 8
  wide) decline warp kernels with that reason.
- C literal typing on this tier: `0xffffffffu` (and any u-suffixed or hex/octal literal that
  fits 32 bits) is `unsigned int`, not a rejected 64-bit literal. The parser records this
  (`Expr::u32`).
- `test_vulkan_backend` case `warp`: 24 results per thread covering every intrinsic,
  divergent branches with partial masks, out-of-range lanes, a float warp sum and a
  warp-then-shared block reduction, on 128×1, 16×8, 48×1 (partial warp) and 32×3 blocks —
  exact against the compiled tier on the Intel GPU; on lavapipe it checks the decline reason.
  Mutations (no own-value fallback, unmasked reductions, unmasked ballots) each fail all four
  shapes. The in-tree Vulkan ABI gains the five structures involved, checked against the
  Khronos headers by `VulkanAbiLayout`.

## 2026-12-07 — Float atomics on `__shared__` memory on the GPU tier

- Vulkan tier: `atomicAdd` / `atomicExch` on `__shared__` floats (array elements, scalars,
  and through a pointer into a shared array). Workgroup variables cannot be aliased like
  storage buffers, so a `__shared__` float is now stored as its 32-bit pattern: ordinary
  loads and stores bitcast, and the atomics run on the bits (exchange, and add as a
  workgroup-scope compare-and-swap loop). `test_vulkan_backend` case `sfatomic` — a
  contended per-block histogram with old values, a shared scalar, an offset pointer and an
  exchange — is exact against the compiled tier on the Intel Iris Xe GPU and lavapipe; a
  non-atomic read-modify-write mutation fails it. Float atomics on `double` or per-thread
  variables are still rejected (the kernel runs on the CPU tiers).

## 2026-12-07 — Float atomics on the GPU tier; indexed-store, mixed-type, early-return and pointer-arithmetic fixes

- Vulkan tier: `atomicAdd` and `atomicExch` on `float` in global memory. The buffer gets
  a second, 32-bit-integer view (another Aliased variable on the same binding); exchange
  swaps the bits, add runs an `OpAtomicCompareExchange` loop on them, and both return the
  old value as CUDA does. Works on every Vulkan device (no `VK_EXT_shader_atomic_float`).
  `test_vulkan_backend` case `fatomic`: a contended float histogram, old values, an offset
  pointer into the same allocation and an exchange — exact against the compiled tier on
  the Intel Iris Xe GPU and lavapipe.
- Fixed in the compiled tier: an indexed store `a[i] = expr` evaluated `expr` twice (once
  to store, once as the expression's value), so side effects ran twice —
  `out[i] = atomicAdd(&ctr[0], 1)` advanced the counter by 2 per thread and stored the
  second ticket, `a[0] = j++` incremented `j` twice, `xs[0] = atomicExch(&xs[1], v)`
  stored `v`. The value is now computed once into a scratch slot. New
  `CompiledStoreOnce` checks these on the compiled tier and the interpreter (it fails on
  the old code).
- Fixed in the SSA tier (Tier 2, which runs native x86-64/AArch64 code by default): mixed-type
  operands were not converted — `int * float` multiplied the int's register bits as a float
  on native code (`t * v` gave 0), and `unsigned > int` compared as signed. The lowering now
  inserts the usual arithmetic conversions as explicit casts, so every backend sees
  same-typed operands. A kernel-level `return` followed by more code (the common
  `if (i >= n) return;` guard, or a `return` inside a loop) failed the IR verifier, so such
  kernels never ran on this tier; code after a `return` now goes to an unreachable block,
  as `break`/`continue` already did. `test_ssa_ir` cases `earlyret` and `mixtype` (both
  fail on the old code).
- Fixed in the SSA tier: pointer arithmetic. Pointer values are byte addresses, but
  `p + n` added `n` unscaled, and native code wrapped every pointer-typed result to the
  pointee's width (`float*` to 32 bits), so `const float* row = A + i * 16; row[3]`
  crashed. Accepting early-return kernels exposed it (`CudaPointerLocals` segfaulted). Now
  `p ± n`, `p++`, `p += n` step whole elements, `p - q` is an element count, compound
  assignments get the same conversions as `a op b`, and pointer values keep 64 bits.
  `test_ssa_ir` case `ptr-arith` (fails on the old code with a crash; an unscaled-add
  mutation fails 64/64).
- CI: Go modules for the Kubernetes operator are prefetched with retries before the
  build (a proxy.golang.org stream reset failed the linux-x86_64 lane of run 47832345021).

## 2026-12-07 — Vectorized bf16 GEMM panel widening

- The in-tree XLA bf16 GEMM now widens contiguous 8-element B panels and 4-element
  transposed-A panels with AVX2 integer conversion/shifts. The bit mapping is exactly
  bf16-to-f32; non-contiguous layouts, tails, and platforms without AVX2 keep the scalar
  path. Accumulation and output remain fp32.
- `test_gemm_bf16` checks both layouts against double-precision references and checks exact
  output bits for representable values. The GEMM/model/prefill/recurrent/MoE tests pass on
  this AVX2 host. The open-work entry now records that native AMX/VNNI/NEON dot-product
  dispatch is still missing from XLA GEMM.

## 2026-12-07 — SIMD GGUF quantized GEMM decode and output update

- `gemm_q` widens Q4_0, Q4_1, Q5_0, Q8_0, Q4_K and Q6_K blocks with runtime-gated AVX2 or Arm64 NEON; machines
  without the relevant SIMD path keep using `dequantBlock`. It updates output columns 8-wide
  with AVX2 or 4-wide with NEON, using separate fp32 multiply and add operations in the
  original k order; the scalar path has matching non-contracted arithmetic.
- `XlaGgufQuant` checks exact output equality with the scalar decoder for all six formats;
  `XlaQuantGemm` also passes.
- Added `bench_quant_gemm`, which compares `gemm_q` with a scalar decoder using the same
  thread-pool column partition and rejects any bitwise output mismatch. On the local Alder
  Lake Release build at 32×2048×512, 10 best-of samples measured 1.07–1.62× speedup with
  12 threads and 1.28–1.80× with one thread. Other CPU families and shapes remain to measure.
- `BenchQuantGemmSmoke` runs the exactness check at quick size in CTest; performance numbers
  are reported by the tool and are not a timing threshold.

## 2026-12-06 — Vulkan MoE fallback validation

- The MoE Vulkan test now forces an unavailable-device response and checks that
  backend selection fails with the reason, leaves CPU execution selected and
  preserves CPU output even on machines that do have Vulkan.
- Vulkan host-buffer resolution compares integer address ranges instead of
  relationally comparing pointers from unrelated allocations.

## 2026-12-06 — Isolated token storage test

- Renamed the misleading `TPMAuth` test to `TokenStorage`. The test selects the
  encrypted-file backend, uses a unique service and temporary file, verifies
  store/read/delete behavior, and removes its temporary file without accessing
  the machine's keyring.
- Full Linux x86-64 CTest passed: 446 / 446 tests (724.51 seconds). This run used
  llvmpipe for Vulkan MoE checks; cross-platform CI for the current uncommitted
  worktree has not yet run.

## 2026-12-05 — Mixture-of-experts on the Vulkan GPU tier

- `GPT::set_expert_backend(ExpertBackend::Vulkan)` runs the routed experts of every
  inference path (cached decode, batched prefill, `BatchDecoder`) on the Vulkan compute
  tier: two in-tree CUDA-C kernels (gate/up + activation, down projection) lowered to
  SPIR-V, one thread per (routed row, unit), over all routed rows of a layer at once.
  Works in every weight format — fp32, bf16 (bf16 activations and hidden units, as the
  CPU GEMM), int8 and ternary (integer codes with the per-channel scale applied after the
  sum) — and every MoE layout: softmax/sigmoid/grouped routing, input-gated experts
  (Llama 4), GeGLU experts beside the dense MLP (Gemma 4), ReLU² experts in a latent space
  (Nemotron 3). Routing, shared experts and the gated sum stay on the CPU in the same
  order. Large expert sets are split into batches (`set_expert_gpu_batch_floats`); a
  batch the GPU declines runs on the CPU and is counted (`expert_gpu_stats`).
- `GPT::ffn_block(layer, x)` returns a layer's FFN/MoE output the way the inference paths
  compute it.
- The GPU expert tier lives in libvgre (`src/xla/model/moe_vulkan.cpp`, registered through
  `vgre/xla/moe_gpu.h`); libvgre_nn and machines without a Vulkan device refuse the switch
  with a reason and keep the CPU experts.
- SPIR-V and compiled tiers gained `__float_as_int/uint` and `__int/uint_as_float`.
- C API `vgre_lm_set_expert_backend`, `vgre_lm_expert_gpu_stats`; Python
  `LanguageModel.set_expert_backend("vulkan"|"cpu")`, `expert_gpu_stats()`.
- `test_moe_vulkan` (`XlaMoeVulkan`): six MoE layouts × four weight formats, GPU vs CPU
  within 2e-5 relative (measured ≤ 3e-7), split batches bit-identical to one batch, CPU
  fallback for declined batches, identical greedy tokens through `generate_cached` and
  `BatchDecoder`; the refusal path without a device. Verified on an Intel Iris Xe GPU and
  lavapipe; CI runs it on lavapipe (Linux, Windows) and MoltenVK (macOS).

## 2026-12-05 — Shared-weight recurrent depth and test-time depth

- `Config::recur_start / recur_layers / recur_steps`: a block of trunk layers runs
  `recur_steps` times with the same weights. Training unrolls the passes (the shared
  weights get the sum of every pass's gradient); `GPT::set_recur_steps` changes the
  pass count, e.g. sampled per batch for depth-robust training.
- Decoding chooses the depth per token: `SampleConfig::recur_steps` (more or fewer
  passes than in training) and `recur_exit_tol` (stop once a pass moves the hidden
  state by less than this relative L2 amount). Each pass has its own KV cache (fp32,
  int8, int4, latent); a position that stopped early copies its last pass's K/V into
  its later passes' slots, so later positions running deeper attend to it. Runs in
  `BatchDecoder` (and `generate_cached` through it), with MTP draft-and-verify.
- C API `vgre_lm_set_recur_depth`, `vgre_lm_set_train_recur_steps`,
  `vgre_lm_depth_stats` and spec keys `recur_start/recur_layers/recur_steps`; Python
  `LanguageModel(recur_*=...)`, `set_recur_depth`, `set_train_recur_steps`,
  `depth_stats`.
- `test_recurrent_depth`: training forward and decoding equal the unrolled model (plain,
  GQA with biases and QK-norm, latent attention); gradient vs finite differences;
  early exit with mixed per-token depths gives the same tokens across token-by-token
  prefill, concurrent batching, MTP verification, int8/int4 KV and bf16 weights, and
  spends fewer passes than the fixed depth. Item 2.8 is closed.

## 2026-12-05 — Native MTP training and verified decoding

- `Config::mtp_layers` creates trainable MTP blocks; `lm_loss` adds their weighted
  auxiliary next-token losses. The C and Python training APIs use that objective,
  and Python `LanguageModel` accepts `mtp_layers` / `mtp_loss_weight`.
- Greedy `GPT::generate_cached`, `BatchDecoder`, the C API and Python
  `LanguageModel.generate(mtp_draft=...)` can draft with MTP blocks and verify
  candidates against the trunk. Regression tests compare output with full-forward
  greedy decoding and check that MTP parameters receive training gradients.
- DeepSeek MLA checkpoints with appended MTP blocks now load from safetensors and
  `deepseek2` GGUF: auxiliary norms/projection, the appended MLA/MoE decoder,
  and the MTP output norm are mapped; explicit embedding/head copies must match
  the shared trunk tensors. Safetensors E4M3 matrices with 128×128
  `weight_scale_inv` grids are dequantized during load. `deepseek2` GGUF metadata
  configures the trunk and MTP block counts. Tests cover both loaders, FP8 scaling,
  and greedy MTP draft-and-verify equivalence.
- Qwen3-Next full-attention/MoE MTP blocks now load from Hugging Face safetensors
  (including count inference when config omits it) and Qwen3-Next GGUF
  (`nextn_predict_layers`). Loader fixtures exercise both formats and verify
  greedy output equivalence. Hybrid MTP verification now restores recurrent
  SSM state through the committed sampled token when a draft is rejected.
- Hugging Face's indexed sharded safetensors checkpoints now load through the
  same `SafeTensors` API as a single file. The reader validates the complete
  `weight_map`, keeps each shard memory-mapped, and routes tensor reads without
  merging large checkpoint files; `LanguageModel.from_pretrained` uses this path.

## 2026-12 (continued) — Kimi Linear: Kimi Delta Attention + NoPE latent attention

- New `Config::ssm_kda` turns the Gated DeltaNet ('g') layers into Kimi Delta Attention:
  one key head per value head, a decay per key channel (α = exp(−e^{A_log}·softplus(f_a·f_b
  + dt_bias)) with a per-channel bias), low-rank decay and output-gate projections, and a
  per-head RMSNorm gated by σ(g_a·g_b). The autograd `gated_delta_scan` takes the decay per
  head or per key channel (checkpointed backward for both); every decode path, speculative
  rollback, `BatchDecoder` and the bf16/int8/ternary weight modes run it.
- Multi-head latent attention now combines with layer schedules, and runs without RoPE on
  NoPE layers (`nope_interval`), in training and in the absorbed decode paths.
- Loaders: `load_kimi_linear_safetensors`, `load_gguf_kimi_linear` and
  `kimi_linear_config_from_gguf` (llama.cpp arch `kimi-linear`; the separate q/k/v
  convolutions are stacked into one depthwise conv, GGUF's −exp(A_log) and split k_b/v_b
  are undone). The generic loaders, `hybrid_config_from_gguf`, `vgre_lm_open_hybrid_gguf`
  and Python `from_pretrained` / `from_gguf` dispatch to them; Python maps model type
  `kimi_linear` (dense first layers, `moe_layer_freq`, grouped sigmoid or softmax routing,
  selection bias, renormalization, routed scale, shared experts) and refuses RoPE latent
  attention, multi-token-prediction layers and grouped softmax routing.
- New fixtures `tests/data/kimi_linear_tiny/{kimi_linear,kimi_linear_softmax}` generated
  from Moonshot's own modeling code (fla kernels replaced by fla's PyTorch references;
  the expert gate weights exclude the selection bias, as in vLLM and llama.cpp): logits
  within 4e-5 of the reference from both formats, every decode path agrees with the forward
  pass, the per-channel scan and a whole model match finite differences, and a Kimi Linear
  model trains (`XlaKimiLinearLoader`, `PythonHybridModels`). This closes open item 2.7.

## 2026-12 (continued) — Nemotron 3 latent mixture of experts

- New `Config::moe_latent`: the routed experts of an MoE layer run in a
  `moe_latent`-wide space — the input is projected down (`moe_lat_in`), every selected
  expert reads and writes the latent width, the gated sum is projected back up
  (`moe_lat_out`). The router and the shared expert still read the full-width input.
  Training forward, cached decode, batched prefill, `BatchDecoder`, the bf16/int8/ternary
  weight modes and `drop_fp32_weights` cover both projections.
- Loaders map Nemotron-H `mixer.fc1_latent_proj` / `fc2_latent_proj` (safetensors) and
  `ffn_latent_down` / `ffn_latent_up` + `nemotron_h_moe.moe_latent_size` (GGUF); Python
  maps `moe_latent_size` instead of refusing it.
- New fixture `tests/data/hybrid_tiny/nemotron_h_latent`: logits within 1.8e-6 of
  transformers from both formats; gradients with `moe_latent` checked against finite
  differences (`XlaHybridLoader`, `PythonHybridModels`).

## 2026-12 (continued) — Falcon-H1: parallel attention + Mamba-2 layers

- New mixer kind 'h' in `Config::layer_mixers`: attention and a Mamba-2 mixer run
  side by side on the same normalized input and both outputs join the residual
  (Falcon-H1). The layer keeps a KV cache and a recurrent state, so cached decode,
  batched prefill, speculative rollback, `BatchDecoder`, the bf16/int8/ternary weight
  modes and `drop_fp32_weights` all apply; 'h', 'm' and 'a' layers can be mixed.
- New `Config::ssm_norm_mode` for the Mamba-2 gated norm: 0 norm(y·SiLU z) (as
  before), 1 none (y·SiLU z), 2 norm(y)·SiLU z — Falcon-H1's `mamba_rms_norm` /
  `mamba_norm_before_gate`. Gradients of all three checked against finite differences.
- Loaders: `load_falcon_h1_safetensors` reads the µP multipliers (attention in/out,
  key, SSM in/out, the five z/x/B/C/dt multipliers, MLP gate/down) from the
  config.json beside the weights — through a new in-tree JSON reader — and folds them
  into the weights as llama.cpp's converter does; embedding and lm_head multipliers
  are `embed_mult` / `logits_scaling` and must match config.json.
  `load_gguf_falcon_h1` / `falcon_h1_config_from_gguf` read llama.cpp GGUF arch
  `falcon-h1` (multipliers already folded). The generic loaders, `hybrid_config_from_gguf`,
  `vgre_lm_open_hybrid_gguf` and Python `from_pretrained` / `from_gguf` dispatch to
  them; Python maps model type `falcon_h1` and refuses biases, non-SiLU activations and
  `time_step_limit` clamps.
- New fixtures `tests/data/falcon_h1_tiny/{falcon_h1,falcon_h1_norm}`: logits within
  1e-6 of transformers from both formats; every decode path agrees with the forward
  pass and a Falcon-H1 model trains (`XlaFalconH1Loader`, `PythonHybridModels`).

## 2026-12 (continued) — Granite family: µP scalars, Granite-4 hybrids, Bamba

- New `Config` scalars for IBM Granite's µP parametrization: `embed_mult` (embeddings),
  `residual_mult` (each mixer and FFN output before its residual add), `logits_scaling`
  (divides the logits), with `attn_scale` as the attention multiplier. Applied in the
  training forward and every decode path (cached, batched prefill, speculative,
  `BatchDecoder`); gradients checked against finite differences.
- Loaders (`load_granite_safetensors`, `load_gguf_granite`, `granite_config_from_gguf`):
  Granite 3.x dense, GraniteMoe / GraniteMoeShared (fused `input_linear` experts, softmax
  over the top-k logits, shared MLP), GraniteMoeHybrid / Granite-4 (Mamba-2 and NoPE or
  RoPE attention layers from `layer_types`, MoE with a shared MLP or the shared MLP as the
  dense FFN) and Bamba (Mamba-2 and RoPE attention from `attn_layer_indices`) safetensors;
  llama.cpp GGUF archs `granite`, `granitemoe` and `granitehybrid` (µP keys,
  `rope.scaling.finetuned`, per-layer `head_count_kv`). Mamba-2 layers in the generic
  hybrid loader now also accept conv biases and D. `load_llama_safetensors`,
  `load_gguf_llama`, `load_gguf_hybrid`, `hybrid_config_from_gguf` and Python
  `from_pretrained` / `from_gguf` dispatch to them; Python maps model types `granite`,
  `granitemoe`, `granitemoeshared`, `granitemoehybrid` and `bamba` (Bamba's
  `attn_rotary_emb` → partial RoPE, as llama.cpp reads it) and refuses biases,
  non-SiLU activations and `time_step_limit` clamps.
- New fixtures `tests/data/granite_tiny/{granite,granite_moe,granite_hybrid,
  granite_hybrid_dense,bamba}`: logits within 2e-6 of transformers from both formats;
  every decode path agrees with the forward pass, and a Granite-4-style model trains
  (`XlaGraniteLoader`, `PythonHybridModels`).

## 2026-12 (continued) — Jamba, Mamba and FalconMamba: Mamba-1 layers inside `GPT`

- New mixer kind 's' in `Config::layer_mixers`: the Mamba-1 selective SSM, in llama.cpp's
  geometry (`ssm_heads` = inner width, `ssm_head_dim` = 1, `ssm_state`, new
  `ssm_dt_rank`). in_proj → [x | z], a depthwise causal conv + SiLU on x, x_proj →
  [dt | B | C], Δ = softplus(dt·W_dt + b), per-channel A = −exp(A_log) [I, N], the D skip,
  × SiLU(z), out_proj. `ssm_bcdt_norm` RMS-normalizes dt, B and C with learned gains
  (Jamba) or without (FalconMamba, eps `ssm_bcdt_eps`). The layers use the same
  recurrent-state plumbing as Mamba-2 and Gated DeltaNet, so cached decode, batched
  prefill (x_proj / dt_proj run as matrix products over the prompt rows), `BatchDecoder`,
  speculative rollback, the bf16/int8/ternary weight modes and `drop_fp32_weights` all
  apply. Before this, Mamba-1 ran only in the separate `core/mamba.h` model.
- New autograd op `mamba_scan` (per-channel state, B/C shared by every channel; backward
  recomputes from checkpoints every 64 steps, parallel over channel blocks), checked
  against finite differences, as is the whole model with each dt/B/C norm mode.
- Loaders (`load_mamba1_safetensors`, `load_gguf_mamba1`, `mamba1_config_from_gguf`):
  JambaForCausalLM (Mamba-1 and RoPE-free GQA attention layers from
  `attn_layer_period/offset`, softmax MoE FFNs from `expert_layer_period/offset` with the
  top-k gates not renormalized, dense SwiGLU FFNs, also stored as expert 0),
  MambaForCausalLM and FalconMambaForCausalLM safetensors, and llama.cpp GGUF arch `jamba`
  (per-layer `head_count_kv`, stacked experts) and `mamba` (`ssm.dt_b_c_rms`).
  `load_llama_safetensors`, `load_hybrid_safetensors`, `load_gguf_llama`,
  `load_gguf_hybrid`, `hybrid_config_from_gguf` / `vgre_lm_open_hybrid_gguf` and Python
  `from_pretrained` / `from_gguf` dispatch to them; Python maps model types `jamba`,
  `mamba` and `falcon_mamba` (`dt_rank` "auto", single-expert Jamba) and refuses
  projection biases.
- New fixtures `tests/data/mamba1_tiny/{jamba,mamba,falcon_mamba}`: logits within 5e-6 of
  transformers from both formats; every decode path agrees with the forward pass
  (`XlaMamba1Loader`, `PythonHybridModels`).

## 2026-12 (continued) — Qwen3-Next and Qwen3.5: Gated DeltaNet and gated attention

- New mixer kind 'g' in `Config::layer_mixers`: the Gated DeltaNet linear-attention
  layer. in_proj → [q k v | z | b | a], a depthwise causal conv + SiLU on q/k/v, the gated
  delta rule per value head (q and k L2-normalized, α = exp(−e^{A_log}·softplus(a + dt_bias)),
  β = σ(b): S ← αS, S ← S + k ⊗ β(v − Sᵀk), y = Sᵀq/√d_k; value heads share key heads in
  groups), a per-head RMSNorm with one shared gain × SiLU(z), out_proj. It reuses the
  `ssm_*` sizes (value heads, value head size, key head size, key heads) and the
  recurrent-state plumbing of the Mamba-2 layers, so cached decode, batched prefill,
  `BatchDecoder`, speculative rollback and the bf16/int8/ternary weight modes all apply.
- New autograd op `gated_delta_scan` (backward recomputes states from checkpoints every
  64 steps, including through the L2 normalizations); `rms_norm_grouped` accepts a gain
  shared by every group. Both checked against finite differences.
- `Config::attn_out_gate`: attention output × sigmoid(x·W_gate) per channel before
  o_proj, in training forward and every decode path.
- Loaders: Qwen3NextForCausalLM, Qwen3_5ForCausalLM / Qwen3_5MoeForCausalLM (also the
  `model.language_model.` prefix of the multimodal checkpoints) safetensors, and llama.cpp
  GGUF arch `qwen3next`, `qwen35`, `qwen35moe`, configured from the metadata
  (`attention.recurrent_layers` or `full_attention_interval`; MTP blocks skipped). The
  loader splits the per-head [query | gate] rows, regroups Qwen3-Next's per-key-head
  qkvz/ba projections, undoes llama.cpp's Qwen3.5 value-head reordering, reads the merged
  `attn_qkv_gate` / `ssm_beta_alpha` tensors, and converts the (1 + g) norms and
  A = −exp(A_log). Python maps model types `qwen3_next`, `qwen3_5_text` and
  `qwen3_5_moe_text` (`decoder_sparse_step` / `mlp_only_layers` become the FFN schedule).
- New fixtures `tests/data/qwen3next_tiny/{qwen3_next,qwen3_5,qwen3_5_moe}`: logits within
  8e-6 of transformers from both formats; every decode path agrees with the forward pass
  (`XlaQwen3NextLoader`, `PythonHybridModels`).

## 2026-12 (continued) — Mamba-2 and Nemotron-H hybrid models

- `GPT` layers now follow a per-layer schedule: `Config::layer_mixers` ('a' attention,
  'm' Mamba-2, '-' none) and `Config::layer_ffns` ('f' dense, 'e' MoE, '-' none).
  Layers without attention keep no KV cache.
- Mamba-2 mixer (`ssm_heads`, `ssm_head_dim`, `ssm_state`, `ssm_groups`, `ssm_conv`,
  `ssm_norm_groups`): in_proj → [z | xBC | dt], depthwise causal conv + SiLU, the SSD
  scan (Δ = softplus(dt + bias), A = −exp(A_log), grouped B/C, D skip), y·SiLU(z) with a
  grouped RMSNorm, out_proj. New autograd ops `slice_cols`, `causal_conv1d`,
  `rms_norm_grouped` and `ssd_scan` (backward recomputes the states from checkpoints
  every 64 steps), all checked against finite differences.
- The recurrent state (conv window + scan state) is carried by cached decode, batched
  prefill, `BatchDecoder` (per sequence) and speculative decoding, which snapshots it and
  rolls back to the last accepted draft (prompt-lookup and early-exit drafts). The
  projections join the bf16/int8/ternary weight caches and `drop_fp32_weights`.
- `Config::ffn_relu2`: ungated relu² FFNs for dense layers, routed experts and the
  shared expert (Nemotron-H).
- Loaders: Mamba2ForCausalLM and NemotronHForCausalLM safetensors (`backbone.` or
  `model.` names; `load_llama_safetensors` dispatches) and llama.cpp GGUF arch `mamba2`,
  `nemotron_h`, `nemotron_h_moe` (`hybrid_config_from_gguf`, `vgre_lm_open_hybrid_gguf`,
  `LanguageModel.open_hybrid_gguf`, `from_gguf`). Python maps both config.json forms,
  including `hybrid_override_pattern`, and refuses latent MoE projections, Δ clamps and
  biases.
- New fixtures `tests/data/hybrid_tiny/{nemotron_h,mamba2}`: logits within 3e-6 of
  transformers from both formats; every decode path agrees with the forward pass.

## 2026-12 (continued) — Gemma 4 mixture-of-experts block (26B-A4B)

- `Config::moe_parallel_dense` adds Gemma 4's MoE block: on every layer the dense
  MLP (pre-FFN norm, `shared_ff` wide) and the routed GeGLU experts (their own
  pre-norm) run side by side, each RMS-normalized, then summed before the usual
  post-FFN norm. The router reads RMSNorm(x)·router_scale/√d_model; softmax top-k
  gates are renormalized and multiplied by a learned per-expert scale. Training
  forward (gradient-checked through router gain, per-expert scales and both
  branches) and every decode path, all weight modes.
- Loaded from safetensors (`router.proj`, `router.scale`, `router.per_expert_scale`,
  fused `experts.gate_up_proj` [E, 2F, D] / `experts.down_proj`, the
  `*_feedforward_layernorm_{1,2}` norms) and llama.cpp `gemma4` GGUF
  (`ffn_gate_inp(.scale)`, `ffn_gate_up_exps` or split, `ffn_down_exps(.scale)`,
  `pre_ffw_norm_2`, `post_ffw_norm_{1,2}`, expert metadata). Python maps
  `enable_moe_block` / `num_experts` / `top_k_experts` / `moe_intermediate_size`.
- New fixture `tests/data/moe_tiny/gemma4_moe`: logits within 4e-7 of transformers
  from both formats. missingFeatures 2.5 now lists only experts on the Vulkan tier.

## 2026-12 (continued) — Gemma 4 per-layer embeddings (E2B/E4B)

- `Config::ple_dim` adds Gemma 4's per-layer embeddings: a `[vocab, n_layer·ple_dim]`
  table (× √ple_dim) plus a projection of the scaled token embedding (× 1/√d_model,
  RMS-normalized per layer), summed and × 1/√2, gives every layer its own input;
  after the FFN residual each layer adds RMSNorm(W_out·(GELU(x·W_gate) ⊙ input)).
  In training forward (trainable, gradient-checked) and every decode path; the table
  gets per-row int8 / bf16 copies (fp32 freed by `drop_fp32_weights`) and the
  projections join the bf16/int8/ternary weight caches.
- Loaded from safetensors (`embed_tokens_per_layer`, `per_layer_model_projection`,
  `per_layer_input_gate`, ...) and llama.cpp `gemma4` GGUF (`per_layer_token_embd`,
  `per_layer_model_proj`, `inp_gate`, `proj`, `post_norm`,
  `embedding_length_per_layer_input`); Python maps `hidden_size_per_layer_input`.
- New fixture `tests/data/moe_tiny/gemma4_ple` (global layers with their own V,
  plain-width shared layers): logits within 5e-7 of transformers from both formats.
  missingFeatures 2.8 now covers only native MTP and recursive depth.

## 2026-12 (continued) — Gemma 4 dense models

- `GPT` gains the Gemma 4 block options in training forward and every decode path
  (sequential and batched prefill, speculative verify, `BatchDecoder`, bf16/int8/ternary
  weights, int8/int4 KV cache): global (full-attention) layers with their own head size
  (`global_head_dim`) and KV-head count (`global_kv_heads`), keys reused as values on
  global layers (`global_k_eq_v`, no V weight), an unweighted value-head norm
  (`v_norm`), "proportional" partial RoPE over the full global head
  (`global_rope_dim`), unscaled attention, a per-layer output scalar (`layer_scalar`),
  and the last `kv_shared_layers` layers reusing the K/V cache of the last earlier
  layer of the same kind (no K/V weights; `shared_double_ff` doubles their MLP).
  Caches and scratch are sized per layer.
- Loaders: Gemma 4 safetensors (plain RMSNorm gains, detected by `layer_scalar`;
  text-only or multimodal prefixes) and llama.cpp `gemma4` GGUF configured from its
  per-layer metadata arrays (sliding pattern, `head_count_kv`, `feed_forward_length`,
  `key_length`/`key_length_swa`, `shared_kv_layers`, `rope_freqs` for proportional
  RoPE, absent `attn_v` for K = V, `layer_output_scale`). The GGUF reader now keeps
  small numeric metadata arrays (`GGUF::metadataNumberArray`). Python
  `hf_config_options` maps `gemma4_text` / `gemma4` configs and refuses per-layer
  input embeddings (2.8) and the MoE block (2.5).
- Verified on a tiny transformers fixture (`tests/data/moe_tiny/gemma4`, 6 layers,
  16/32-wide heads, 2 KV-sharing layers): logits within 6e-7 of transformers from
  both formats, every decode path agrees, gradient checks pass (`XlaMoeLoader`,
  `PythonMoeModels`). Closes missingFeatures 2.4.

## 2026-12 (continued) — quantized latent KV cache (DeepSeek MLA)

- The int8 / int4 KV cache now applies to multi-head latent attention: each
  cached row (normalized latent | rotated shared key) is stored as int8 or packed
  int4 codes with separate absmax scales for the latent and the rotary key (the
  shared `core/kv_quant.h` codec). Absorbed attention reads the codes directly.
  Covered in sequential and batched prefill, speculative verify and
  `BatchDecoder`; on the DeepSeek-V2/V3 fixtures the int8 latent cache keeps the fp32
  greedy tokens (`XlaMoeLoader`). Closes missingFeatures 2.6.

## 2026-12 (continued) — Llama 4 text models

- `GPT` gains the Llama 4 block options, in training forward and every decode
  path (sequential and batched prefill, speculative verify, `BatchDecoder`, the
  bf16/int8/ternary weight modes):
  - interleaved dense and MoE layers (`moe_layer_step`; dense layers keep `d_ff`,
    MoE layers have experts plus a shared expert);
  - experts whose sigmoid gate scales the expert's input (`moe_gate_input`);
  - NoPE layers every `nope_interval` layers, with attention temperature tuning
    (`attn_temp_scale`, `attn_temp_floor`) on their queries;
  - chunked attention on the RoPE layers (`attn_chunk`; new `chunk` argument of
    the autograd `attention` / `flash_attention`);
  - unweighted L2 QK-norm after RoPE (`qk_l2_norm`).
- Loaders: Hugging Face `Llama4ForCausalLM` and the language model of the
  multimodal checkpoint (`language_model.` prefix), with fused `gate_up_proj` /
  `down_proj` experts; llama.cpp GGUF arch `llama4`, configured from the metadata
  as llama.cpp reads it (`llama4_config_from_gguf`, `vgre_lm_open_llama4_gguf`:
  8192-token chunks and temperature floor, every 4th layer NoPE, no QK-norm for
  the 128-expert model). A checkpoint whose MoE layout or expert gating disagrees
  with the configuration is refused.
- Python: `hf_config_options` maps `llama4_text` and multimodal `llama4`
  configs; `LanguageModel.open_llama4_gguf`, and `from_gguf` dispatches `llama4`.
- Verified against transformers 5.12.1 on a tiny fixture
  (`tests/data/moe_tiny/llama4`, 4-token chunks and temperature floor so 16 tokens
  exercise both): logits within 7e-7 from safetensors and from GGUF (the latter
  against a second reference run with llama.cpp's settings); gradients through the
  input-gated experts, chunked attention, NoPE temperature and QK-norm match
  finite differences (`XlaMoeLoader`, `PythonMoeModels`).

## 2026-12 (continued) — DeepSeek-V2/V3: multi-head latent attention and DeepSeek routing

- Multi-head latent attention (MLA) in `GPT`: `Config::q_lora_rank`, `kv_lora_rank`,
  `qk_nope_dim`, `qk_rope_dim`, `v_head_dim`. Queries go through an optional
  low-rank bottleneck with RMSNorm; keys and values come from one RMS-normalized
  latent plus a decoupled rotary key shared by all heads. Training forward builds
  full K/V (new `concat_heads` autograd op; `attention` / `flash_attention` accept
  a value width different from the key width). Cached decode, batched prefill,
  speculative verify and `BatchDecoder` store only the latent and the rotated key
  per token and use absorbed attention (the key up-projection folded into the
  query, the value up-projection applied after the weighted sum). An int8/int4 KV
  cache is refused for MLA models.
- DeepSeek routing in `GPT`: sigmoid gates (`moe_sigmoid`), a selection-only bias
  (`moe_selection_bias`, loaded from `e_score_correction_bias` / `exp_probs_b`), a
  gate scale (`moe_route_scale`), group-limited top-k (`moe_n_group`,
  `moe_topk_group`; groups ranked by their top score for softmax, by the sum of
  their top two for sigmoid, in `core/moe.h`), and leading dense layers
  (`moe_layer_start`). Gradients flow through the sigmoid gates.
- Loaders: DeepSeek-V2/V3 safetensors (`kv_a_proj_with_mqa`, `kv_b_proj`,
  `q_a_proj`/`q_b_proj`, `mlp.shared_experts`), llama.cpp `deepseek2` GGUF (joint
  `attn_kv_b` or split `attn_k_b`/`attn_v_b`); `deepseek_config_from_gguf` /
  `vgre_lm_open_deepseek_gguf` configure the model from the metadata, including the
  YaRN `mscale_all_dim` attention scale.
- Python: `hf_config_options` maps `deepseek_v2` / `deepseek_v3` `config.json`
  (`greedy`, `group_limited_greedy` and `noaux_tc` routing, YaRN mscale);
  `LanguageModel.open_deepseek_gguf`, and `from_gguf` dispatches `deepseek2`.
- Verified against transformers 5.12.1 on tiny fixtures
  (`tests/data/moe_tiny/deepseek_v2`, `deepseek_v3`, covering no query bottleneck
  plus softmax groups plus two shared experts, and query bottleneck plus YaRN plus
  sigmoid gates with bias): logits within 6e-7 from safetensors and GGUF, every
  decode path equal to forward greedy, and MLA plus sigmoid-routing gradients match
  finite differences (`XlaMoeLoader`, `PythonMoeModels`).

## 2026-12 (continued) — Mixtral, Qwen2-MoE and Qwen3-MoE models

- `GPT` layers can be sparse mixtures of experts: `Config::n_expert`,
  `n_expert_used` (top-k), `expert_ff`, an optional shared expert (`shared_ff`)
  with a sigmoid gate (`shared_expert_gate`), and `moe_norm_topk` (renormalized
  top-k softmax gates, or plain softmax gates). The router stays fp32 in every
  weight format so the expert choice does not depend on it.
- Training forward routes each token to its experts (gather / scatter through
  `index_select` / `index_add`) with differentiable gates, so the router learns;
  cached decode, batched prefill, speculative verification and `BatchDecoder`
  share one grouped expert implementation (`GPT::moeRows`). bf16, int8 and
  ternary inference and `drop_fp32_weights` cover the experts.
- Loaders: Mixtral (`block_sparse_moe.*`) and Qwen2/3-MoE (`mlp.experts.*`,
  `mlp.shared_expert*`) safetensors; llama.cpp GGUF with stacked `ffn_*_exps`,
  `ffn_*_shexp` and `ffn_gate_inp_shexp` (arch `llama`, `qwen2moe`, `qwen3moe`).
  A checkpoint whose experts, shared expert or `expert_used_count` disagree with
  the model configuration is refused.
- Python: `hf_config_options` / `LanguageModel.from_pretrained` map Mixtral,
  Qwen2-MoE and Qwen3-MoE `config.json`; `from_gguf` reads the expert metadata
  (new `vgre_gguf_metadata_get_expert_*` getters). `nn.MoELayer` gained an
  optional (sigmoid-gated) shared expert, replicated under expert parallelism.
- Verified against transformers on committed tiny fixtures
  (`tests/data/moe_tiny/{mixtral,qwen2moe,qwen3moe}`): logits within 6e-7 from both
  safetensors and GGUF; every decode path equals forward-pass greedy; gradients
  through router gates, experts and the shared-expert gate match finite
  differences (`XlaMoeLoader`, `PythonMoeModels`).

## 2026-12 (continued) — configurable MoE routing primitive

- Extended the in-tree CPU MoE router with numerically stable sigmoid gates,
  selection-only expert bias, optional selected-gate renormalization and route
  scaling. The original softmax/renormalized route and `moe_forward` API remain
  unchanged; `moe_forward_routed` exposes the new options.
- Added grouped SwiGLU expert FFNs and an optional always-active shared expert,
  exposed through `moe_swiglu_forward`.
- Reject invalid dimensions, null buffers, non-finite router values, invalid
  expert IDs and non-finite scaled gates instead of returning corrupted routes
  or indexing outside the supplied buffers.
- Verified grouped-vs-reference routing and SwiGLU math, sigmoid/bias selection,
  extreme negative logits, incomplete shared-expert rejection and the public API.

## 2026-12 (continued) — Qwen3 dense decoder

- Added dense Qwen3 loading from Hugging Face safetensors and llama.cpp GGUF. The
  per-head `q_norm`/`k_norm` weights use ordinary RMSNorm gains; unlike Gemma, the
  loader does not add one. The existing norm execution runs before RoPE in training
  forward, cached decode, batched prefill and `BatchDecoder`.
- Hugging Face config dispatch preserves Qwen3's explicit `head_dim`, RoPE base,
  GQA dimensions and disabled attention bias. GGUF metadata now exposes Qwen3's
  dimensions and key length to auto-configuration.
- Verified against transformers on a committed tiny Qwen3 (`tests/data/rope_tiny/qwen3`:
  24-wide heads on a 64-wide model, GQA, tied embeddings) from both safetensors and a
  llama.cpp-layout GGUF, every logit within 5e-7 (`XlaRopeScaling`, `PythonRopeScaling`),
  plus a synthetic HF-layout reference in `XlaHfLoader` and a typed Qwen3 GGUF
  auto-config/load/generation test.

## 2026-12 (continued) — RoPE context extension; Llama 3.1 and Qwen2 GGUF fixes

- **Llama 3.1+ GGUFs ran with the wrong RoPE.** llama.cpp stores Llama-3.1's
  frequency scaling as a `rope_freqs` tensor, which the loader ignored, and
  `<arch>.rope.scaling.*` metadata (linear, YaRN) was ignored too — such models loaded
  without an error and produced subtly wrong logits. The loader now applies all of it.
- **Qwen2 GGUFs had their q/k rotation pairs scrambled.** llama.cpp permutes q/k to the
  interleaved order only for arch `llama`; Qwen2 keeps Hugging Face's rotate-half order
  (NEOX RoPE), so it needs the same permute as safetensors. GGUF architectures the loader
  does not know are now refused instead of being treated as Llama.
- **RoPE extensions, everywhere RoPE runs** (training forward with gradients, cached
  decode, batched prefill, `BatchDecoder`): per-layer inverse-frequency tables
  (`Config::rope_inv_freq`) carrying linear scaling, Llama-3 `llama3` smoothing, YaRN
  (ramp + attention factor), LongRoPE (long/short factors + attention factor, chosen by
  `max_seq` against the original context as llama.cpp does) and partial rotary embeddings
  (`rope_dim`, Phi-4-mini) — `apply_rope_scaling`, `GPT::set_rope_scaling`, autograd
  `rope_freqs`. The Phi-3 loader no longer refuses LongRoPE or partial-rotary checkpoints.
- C API `vgre_lm_create_spec` takes the RoPE keys; Python `LanguageModel.from_pretrained`
  maps `rope_parameters` / `rope_scaling` / `partial_rotary_factor` from config.json.
- Verified against transformers on committed tiny fixtures (`tests/data/rope_tiny`:
  llama3 on Llama, YaRN on Qwen2 with biases and GQA, LongRoPE + half-rotary on Phi-3),
  both formats within 6e-7 (`XlaRopeScaling`, `PythonRopeScaling`).

## 2026-12 (continued) — Gemma models

- **Gemma 1, 2 and 3 (text)** from Hugging Face safetensors and llama.cpp GGUF. The engine
  gained the options the family needs, applied identically by the training forward (with
  gradients, both attention kernels), the KV-cached decode, the batched prefill, speculative
  verification and `BatchDecoder`, with fp32, bf16 and int8 weights: a head size decoupled
  from d_model/n_head (`head_dim_override`), GeGLU with tanh-approximated GELU, the
  √d_model embedding scale, sandwich norms on the attention and FFN outputs, a
  configurable attention scale (`query_pre_attn_scalar`), attention and final logit
  soft-capping, per-layer sliding-window/global patterns, separate RoPE bases for local and
  global layers with linear RoPE scaling on the global ones, and per-head QK-norm.
- The loaders add the 1 of Gemma's `x̂·(1+g)` RMSNorm gains for safetensors (llama.cpp's
  conversion already folds it in), permute q/k (and the QK-norm gains) from rotate-half,
  and find the language model inside multimodal Gemma 3 checkpoints. A model whose options
  do not match the checkpoint (no sandwich norms, no QK-norm) is refused.
- `gemma_config_from_gguf` builds the Config from GGUF metadata as llama.cpp interprets it;
  C API `vgre_lm_open_gemma_gguf` and `vgre_lm_create_spec` (any Config field as
  `key=value`); Python `LanguageModel.from_gguf` accepts arch gemma/gemma2/gemma3,
  `LanguageModel(..., head_dim=…, gelu_ffn=…)` takes the options, and
  `LanguageModel.from_pretrained(dir)` builds Llama, Mistral, Qwen2/3, Phi-3 and Gemma
  models straight from a Hugging Face `config.json` + `model.safetensors`.
- Verified against transformers on committed tiny fixtures (`tests/data/gemma_tiny`,
  regenerated by `make_fixture.py`) that switch every option on — MQA with a 32-wide head
  on a 64-wide model, soft caps that bind, windows shorter than the prompt, 1e6/1e4 RoPE
  bases with ×8 linear scaling: every logit within 3e-5 for both formats, every inference
  path equal to the forward pass, gradients equal to finite differences
  (`XlaGemmaLoader`, `PythonGemma`).

## 2026-12 (continued) — Phi-3 models

- **Phi-3 / Phi-4 (arch `phi3`)** from Hugging Face safetensors and llama.cpp GGUF: the
  fused `qkv_proj` / `gate_up_proj` (GGUF `attn_qkv` / `ffn_up`) are split on load, q/k get
  the rotate-half RoPE permute (llama.cpp's phi3 conversion keeps Hugging Face's row
  order), and LongRoPE (128k-context) or partial-rotary variants are refused rather than
  loaded wrong. `load_llama_safetensors` and `load_gguf_llama` dispatch to it, and
  `LanguageModel.from_gguf` accepts arch `phi3`. Verified against transformers on a
  committed tiny fixture (`tests/data/phi3_tiny`, regenerated by `make_fixture.py`): every
  logit within 4e-8 for both formats (`XlaPhi3Loader`, `PythonPhi3Gguf`).

## 2026-12 (continued) — pointer fixes, Vulkan pointer variables, CI fixes

- **Pointer variables were wrong on the CPU tiers.** The compiled tier returned the
  element's *value* for `&p[i]` (a later `*p` then dereferenced garbage and crashed) and
  stepped `p += n` / `++p` / `p--` by bytes instead of elements; the PTX code generator
  emitted invalid PTX for `p += n`. All fixed, and `CudaPointerLocals` checks `&p[i]`,
  pointer stepping, row pointers, pointer differences and output pointers against a C++
  reference on every tier that accepts them. Pointers into `__shared__`/per-thread arrays
  (`xs + i`, `&xs[i]`), previously an internal codegen error (and silently wrong on the
  compiled tier), now work on every tier: the code generator takes their generic
  address (`cvta.shared`/`cvta.local`, which the interpreter maps to its host buffers)
  and the compiled tier uses tagged cell-space addresses that its loads, stores and
  atomics resolve against the running thread.
- **Vulkan tier: pointer variables** as (buffer or array, element offset) pairs.
- **Sliding-window attention (Mistral).** `Config::sliding_window` / `set_sliding_window`
  / `vgre_lm_set_sliding_window` / `LanguageModel.set_sliding_window`, read automatically
  from a GGUF's `<arch>.attention.sliding_window`. Applied identically by the training
  forward (`attention` and `flash_attention`, with gradients), the KV-cached decode, the
  batched prefill and `BatchDecoder` (`XlaSlidingWindow`).
- **No more skipped tests in CI.** `DebugGdbClient`, `XlaTokenizerHf`, `VulkanAbiLayout`
  and `VulkanBackend` used to skip on some or all lanes. Now: `scripts/ci/fetch_test_fixtures.py`
  downloads the Hugging Face tokenizers and Khronos Vulkan headers (SHA-256 pinned) on every
  lane; the debugger test drives gdb-multiarch (Linux, Windows via MSYS2) or Xcode's lldb
  (macOS — the RSP stub now answers `qThreadStopInfo` and names lanes with `hexname` so
  lldb shows them); the Vulkan tier can drive a driver (ICD) library directly without a
  Vulkan loader (`VGRE_VULKAN_ICD`), which is how Windows runs Mesa's lavapipe and macOS
  runs MoltenVK on the runner's GPU.
- **Scheduler lost wakeups (intermittent `Scheduler` CI timeout).** Shutdown and resize set
  `shutdown_` without holding the workers' wait mutex, and work pushed to the lock-free
  per-worker deques was not part of the workers' wait predicate — either could leave a
  worker asleep forever (a hung join or a stranded task). Shutdown now sets the flag under
  the mutex, and idle workers re-check every 10 ms.
- **Debugger memory packets could crash the process.** The PTX interpreter's host-memory
  probe existed only on Linux/macOS (Windows dereferenced any address a debugger sent),
  did not guard ranges that wrap the address space, and the RSP stub accepted unbounded
  `m` lengths. Probing now covers Windows (`VirtualQuery`, with write-permission checks),
  rejects wrapping ranges, checks write permission (Linux `/proc/self/maps`), uses the
  Mach VM regions on macOS (whose `mincore` treats unmapped pages as merely
  non-resident), and memory packets are bounded (`DebugHostMemoryProbe`).
- **Small GEMMs and model construction were slow (test suite 2.5–7× slower).** Every GEMM
  call allocated and zeroed a full KC×NC pack panel (~6 MB) regardless of the problem size,
  so the many tiny products of small-model training cost milliseconds each; pack buffers
  are now per-thread, reused, and sized to the problem (XlaTrain 6.3 → 0.4 s). Parameter
  initialization drew every weight serially from `std::normal_distribution` (~25 s for a
  134M-parameter model, paid even before a checkpoint overwrites it); it is now a
  counter-based Box–Muller fill in parallel chunks, independent of the thread count
  (1.5 s). `PythonNn` dropped from 179 s to 9 s on Linux; the 4096³ throughput check in
  `XlaBlasGemm` is now 2048³ with the same ≥10× criterion.
- **Managed-memory dirty tracking race (Windows CI flake).** The pending-fault drainer
  advanced its tail before marking the page dirty, and `clearDirtyPages` waited at most
  50 ms for it — on a loaded host a write fault from before the clear could re-dirty a
  page after it. The drainer now publishes the slot only after processing, and the
  clear waits for the queue to drain (5 s safety bound).
- **CI:** the Rosetta 2 step builds with Apple's clang (Homebrew's libc++ is arm64-only),
  and the build adds Homebrew's libc++ only when compiling with Homebrew's clang.

## 2026-12 (continued) — continuous batching in `vgre serve`

- **SSA native code on Windows.** The x86-64 emitter now runs on Windows (clang-cl /
  MinGW clang): its code stays System V internally, the entry point and every runtime
  helper are declared `sysv_abi` so the compiler saves the Win64 callee-saved registers at
  the boundary, executable memory comes from `VirtualAlloc` (W^X), and cooperative
  kernels run on Win32 fibers. Loops, shared memory, barriers and warp intrinsics now get
  native code on Windows instead of the compiled tier (`SsaIr`/`NativeBackend` assert it).
- **SSA native code on Intel macOS.** The SSA backend's x86-64 emitter (System V, like
  Linux) is enabled on macOS x86-64, with the native JIT's MAP_JIT fallback for
  hardened hosts. With no Intel macOS runners left, the macOS CI lane now builds an
  x86-64 lean configuration and runs the native-code differential suites (SSA, native
  JIT, fibers, fuzzers) under Rosetta 2.

- **`BatchDecoder` (C++), `vgre_lm_batch_*` (C), `LanguageModel.batch()` (Python).** Each
  step runs one forward over the next token of every active request plus pending prompt
  tokens of new ones (chunked prefill, `max_prefill_rows` per step), so the weights are
  read once per step for the whole batch. Every request keeps its own KV cache (fp32,
  int8 or int4) and sampling state, and its tokens are identical to running it alone —
  `XlaBatchDecoder` checks that for fp32/bf16/int8/ternary weights, all KV modes, tied
  heads, GQA + biases, SubLN, greedy/top-k/top-p/repetition sampling, mid-flight joins,
  chunked prefill, stop tokens, `max_seq` and cancellation.
- **`vgre serve` batches concurrent requests.** One engine thread drives the batch; HTTP
  handlers submit requests and stream their tokens from per-request queues; a client
  that disconnects is cancelled. On an 8-layer, d=768 model, 8 concurrent requests
  decode at 2.4× the aggregate throughput of serving them one after another.

## 2026-12 (continued) — Vulkan GPU tier, compiled-tier control flow

- **Vulkan compute tier.** `VGRE_EXEC_BACKEND=vulkan` runs CUDA-C kernels on a real GPU:
  an in-tree SPIR-V 1.3 emitter (`spirv_codegen.cpp`, no glslang/SPIRV-Tools) lowers the
  front-end's AST — scalars, pointer parameters as storage buffers, push-constant
  parameters, structured `if`/loops/`switch`/`break`/`continue`/`?:`/short-circuit,
  `__shared__` + `__syncthreads`, integer atomics, `__device__` helpers, GLSL.std.450 math,
  `double` where supported — and `vulkan_kernel.cpp` drives the Vulkan loader opened at run
  time (no SDK, no link dependency; the ABI subset is declared in-tree and pinned to the
  Khronos headers by `VulkanAbiLayout`). Pointers into one allocation share a GPU buffer at
  their element offsets, grids beyond `maxComputeWorkGroupCount` are split into several
  dispatches, and any launch the GPU cannot run faithfully falls back to the CPU tier
  without touching memory. `VulkanBackend` compares it with the compiled tier on an Intel
  Iris Xe GPU and on lavapipe (which CI now installs on the Linux lanes).
- **The compiled tier gained `do`-`while`, `break`, `continue` and `switch`.** Kernels using
  them previously fell through to the PTX interpreter (~30–200× slower), contrary to what the
  docs said; they now run on the compiled tier, bit-exact with the interpreter
  (`CompiledControlFlow`: nested loops, fall-through, default in the middle, `continue`
  through a switch, control flow inside helpers and cooperative kernels). A misplaced
  `break`/`continue` is a compile error.
- `MemoryManager::findAllocationRange` (the allocation containing a pointer).
- **GEMM blocking from the machine's caches, and a parallel prefill.** KC/MC/NC are derived
  from the detected L1d/L2/L3 (`vgre::os::get_data_cache_size`, the analytical BLIS model)
  instead of fixed constants; `VGRE_GEMM_BLOCKING=kc,mc,nc` overrides. The threaded driver
  now packs the shared B panel in parallel and splits rows so every worker gets a block —
  a 256-row prefill previously ran on two of eight threads. On the 8-thread Alder Lake
  laptop: prefill GEMM (256×4096×4096) 53.6 → 96 GFLOP/s, peak GEMM 141 → ~152 GFLOP/s.
  All paths stay bit-identical to each other under any blocking (`XlaGemmSmallM`, plus
  `XlaGemmSmallMOddBlocking` with deliberately odd blocks).
- **The in-tree thread pool uses every CPU it may, NUMA-aware.** It was capped at 8
  threads regardless of the machine; it now defaults to the CPUs in the process's affinity
  mask / cgroup cpuset (`VGRE_XLA_THREADS` still overrides). On multi-node machines
  (Linux sysfs topology, Windows NUMA API) workers are spread over the nodes in proportion
  to their CPUs and pinned to them, so first-touched pages stay local (`VGRE_XLA_NUMA=0`
  disables; `XlaThreadPoolNuma`). Prefill GEMM on the 12-thread laptop: 96 → 139 GFLOP/s
  (2.6× the start of this round).
- **Ternary decode GEMV 9 → 34 GFLOP/s.** At M = 1 the packed 2-bit kernel keeps a
  64-column strip's accumulators in registers across all of K and turns each packed byte
  into its four ±a/0 terms with two 16-byte lookup masks (AVX2 and NEON), instead of
  loading and storing an accumulator array every k. Still bit-identical to the int8-code
  GEMM and to the batched panels (`XlaTernaryGemm` now checks this, with column tails);
  the NEON version was checked bit-for-bit under QEMU.
- **MXFP4 decode GEMV 8 → 24 GFLOP/s** (AVX2; a NEON version checked bit-for-bit under
  QEMU): the same register-strip structure, with
  code bytes decoded through a pair table and each block's E8M0 scales rebuilt as exponent
  bits (exactly `ldexp(1, e−127)`, including the subnormal `e = 0`). Bit-identical to the
  batched path (`XlaMxfp4` checks M = 1 against row 0 of M = 2, with strip tails); the
  file is compiled with `-ffp-contract=off` so no compiler fuses one path's multiply-add.
- **Linux LLVM builds keep their LLVM private.** `libvgre` no longer exports its statically
  linked LLVM/Clang symbols (`--exclude-libs`); exported, they interposed on Mesa's own
  `libLLVM` when a Vulkan/OpenGL driver was loaded and crashed the process (caught by the
  new Vulkan test in CI). `VGRE_EXEC_BACKEND=vulkan` also works in LLVM builds now (the
  engine pairs the GPU tier with a from-scratch CPU tier, the JIT as last resort).

## 2026-12 (continued) — roofline-driven performance, sparse solver, `__half`

- **`bench_roofline`.** Measures this machine's memory bandwidth (STREAM triad) and fp32
  compute ceiling, then reports each hot kernel's GFLOP/s, GB/s, arithmetic intensity and
  percentage of its roofline bound (`--json` for tracking; `BenchRooflineSmoke` runs it).
  Its first run exposed the fixes below (numbers on an 8-thread Alder Lake laptop):
  - **fp32 decode GEMV 1.5 → 8.1 GFLOP/s (≈78% of the bandwidth bound).** `M ≤ 4` products
    no longer pack the whole weight on one thread; a streaming multi-threaded path keeps
    results bit-identical to the blocked GEMM (`XlaGemmSmallM`).
  - **MXFP4 GEMV 0.1 → 7.9 GFLOP/s** — row-streaming, table-decoded, multi-threaded.
  - **Ternary 2-bit GEMV 3.5 → 9.1 GFLOP/s** — row panels × column tiles in parallel
    (bit-identical).
  - **CUDA kernels on the native JIT 0.67 → 1.9 GFLOP/s on saxpy** — each generated
    function now runs a contiguous range of threads instead of being called per thread
    (System V and Win64 shapes, differential suites unchanged).
- **NEON int8 weight GEMV** (bit-identical to the scalar block; verified under QEMU).
- **Sparse direct solver.** `cusolverSp*csrlsvlu` / `csrlsvchol` use an in-tree
  left-looking (Gilbert–Peierls) sparse LU with partial pivoting and optional reverse
  Cuthill–McKee ordering instead of densifying the matrix; one-based CSR and singularity
  reporting follow cuSOLVER. Added `cusparseGetMatType/IndexBase/FillMode/DiagType`.
- **`__half` on the compiled tier.** Half loads/stores, parameters, locals, implicit
  conversions and the arithmetic, comparison and math intrinsics run on the compiled tier,
  bit-identical to the interpreter (`CudaHalfCompiled`).

## 2026-12 (continued) — PTX execution, serving, in-tree crypto

- **Raw PTX modules now execute.** `cuModuleLoadData` + `cuModuleGetFunction` on nvcc
  PTX (as in fat binaries) used to turn the kernel into a parameter-only C++ wrapper in
  LLVM builds — the launch reported success and did nothing — and failed outright in
  LLVM-free builds. Raw PTX now runs on the PTX interpreter in every build
  (`PTXModuleExec`), and the kernel IR keeps the PTX text instead of a wrapper.
- **nvcc `printf`.** The PTX interpreter supports module-scope initialized `.global`
  data, call-frame `.param` storage, `cvta.local`, multi-line call sequences and the
  device `vprintf` ABI, so nvcc-compiled kernels that print work.
- **Faster interpreter memory access.** The per-access `mincore` probe is now done
  once per page range per thread.
- **`vgre serve`.** An OpenAI-compatible HTTP API (`/v1/completions`,
  `/v1/chat/completions`, `/v1/models`, `/health`) with token streaming over SSE, built
  on the standard library. `LanguageModel.stream()` and the C API
  `vgre_lm_generate_stream` deliver tokens as they are decoded, with stop tokens and
  early cancellation.
- **JWT verification without OpenSSL.** In-tree SHA-384/512, RSASSA-PKCS1-v1_5 and
  ECDSA P-256/P-384 (`vgre/identity/pk_verify.h`) verify RS256/384/512 and ES256/384 in
  every build, including the dependency-free wheels; checked against OpenSSL-signed
  tokens and fixed vectors (`IdentityPkVerify`).
- **SIMD MXFP4.** The MXFP4 block dot product uses AVX2+FMA (runtime-selected) and NEON.

## 2026-12 — Lean, fast-everywhere release profile

- **CI restored on macOS.** GitHub retired the `macos-14` runner image (every macOS job
  since 2026-11-06 was refused); CI and the release-wheel workflow now use `macos-15`.
- **Lean wheel profile.** `VGRE_MINIMAL` now disables every optional third-party
  integration (gRPC/Protobuf, RDMA, TPM2, libsecret, OpenCL, FFTW, LAPACK, system CBLAS,
  zlib, OpenSSL) while keeping tests buildable. The resulting `libvgre` links only the
  C/C++ runtime (plus `libkeyutils` on Linux). Release wheels use this profile.
- **SQLite is no longer a link dependency.** The Nsight `.nsys-rep` exporter resolves the
  operating system's SQLite at runtime (`libsqlite3` / `winsqlite3.dll`), so trace export
  works in every build, including the lean and LLVM-free ones.
- **Linux Arm64.** New `ubuntu-22.04-arm` wheel (Raspberry Pi 4/5, Graviton, Ampere) and
  a required CI lane that builds and tests the wheel profile on x86-64 and Arm64 and
  asserts the lean link set.
- **Native x86-64 JIT on every x86-64 OS.** The machine-code JIT now emits both System V
  (Linux, macOS) and Win64 (Windows) code: a Win64 prologue/epilogue with a fixed frame
  instead of the red zone, shadow space for libm calls, and `RtlAddFunctionTable` unwind
  data. A `CudaNativeWin64Abi` test runs the full differential suite in the Win64 shape on
  every x86-64 lane via `ms_abi` calls.
- **Native SSA code by default.** When the SSA backend produces machine code (x86-64 Linux,
  AArch64) the runtime selects it automatically after the elementwise JIT, so Apple
  Silicon and Arm Linux run native code by default and x86-64 kernels with loops, shared
  memory, barriers and warp intrinsics no longer drop to the closure tier. SSA launches run
  blocks in parallel on the in-tree thread pool.
- **Tests now really assert.** 72 of 77 test files relied on `assert()`, which Release
  builds compiled out (`-DNDEBUG`); test targets now always keep assertions. That exposed,
  and this release fixes:
  - **Device `printf`** was unsupported on the from-scratch tiers (and in the LLVM-free
    build a kernel using it could not run at all). New shared formatter
    (`common/device_printf`) with C/CUDA semantics, used by the compiled tier and by an
    in-house `vgreprintf` PTX op; output is per-call atomic and redirectable.
  - The front-end now parses `extern "C" { … }` blocks, variadic prototypes, multi-word type
    specifiers (`long long`, `unsigned long long`, `short int`, `long double`, …) and
    `<stdint.h>`/`<stddef.h>` typedefs (`uint8_t` … `uint64_t`, `size_t`, `intptr_t`, …).
  - The compiled tier loaded and stored 1- and 2-byte elements (`char`, `uint8_t`, `short`)
    as 4 bytes — wrong values on load and neighbouring elements clobbered on store — and
    sign-extended `unsigned int` loads. Element access is now width- and sign-exact.
  - The regex kernel parser reported pointer parameters without their `*`.
- **Atomics on any pointer.** `atomicAdd(counter, 1)`, `atomicAdd(p + i, v)` and
  `atomicAdd(&sharedScalar, v)` now compile on both from-scratch tiers (previously only
  `&array[index]` was accepted, so common histogram/counter kernels were rejected).
- **Compiled tier: scalar and dynamic `__shared__`.** `__shared__ int x;` and launch-sized
  `extern __shared__ T s[];` run on the compiled fiber tier instead of the interpreter.
- **`VGRE_EXEC_BACKEND=interp|cp`** is now honoured by the LLVM-free engine (it was
  documented but only `ssa` was read).
- **NEON GEMM micro-kernel** for Arm64 (6×16 fp32 tile; verified against the scalar
  reference under QEMU).
- **Fused transformer-block kernel** computed the Q projection from the wrong input element
  and could overflow its local arrays for `d_model > 256`; it is now correct (verified
  against a CPU reference) and reports NaN for unsupported sizes. The Clang prelude used for
  JIT kernel analysis lacked `tanhf`/`fmaxf` and other math declarations, so generated GELU
  fusions never registered.
- **IPC shared state.** Every process generated its own random HMAC key, so any second VGRE
  process rejected the shared state ("possible hijacking") and cross-process telemetry
  never worked. Processes of one user now share a per-user secret (`~/.vgre/ipc_secret`,
  mode 0600, or `VGRE_IPC_SECRET`); stale segments from exited processes are re-initialized;
  an interrupted client→master upgrade can no longer leave other threads spinning.
- **Test-environment fix.** The global CTest `ENVIRONMENT` setter replaced per-test
  variables; it now appends.
- **Repository hygiene.** Removed a committed 54 MB Go build artifact, moved demo and
  Windows helper scripts under `examples/` and `scripts/windows/`, moved business
  documents to `docs/business/`, and folded the CLI integration report into this log.

## 2026-10 — Correctness hardening

Every item below, including the ones whose original notes said "hosted CI pending", is in
commit `a8e317aa`, which passed all four hosted lanes (Linux x86-64, Linux LLVM-free,
macOS ARM64, Windows x86-64) in
[run 41997239157](https://github.com/etienne0114/vgre/actions/runs/41997239157) on 2026-11-05.

**KV cache and scheduler (2026-10-14):** KV-cache allocation validates dimensions and checked capacities, prevents duplicate or premature block release, and bounds-checks reads. The scheduler requires a model token executor, rejects missing or incomplete K/V output instead of appending fabricated zeros, and reserves each request's full configured cache capacity before prefill. Execution failures are reported as `-1` plus `SchedulerError` and a message; failed prefill is rolled back and left queued for retry. The waiting index groups requests by required cache blocks and uses a prefix-min segment tree to select the oldest eligible waiter. Capacity-index operations are O(log B) for B cache blocks; the balanced request-ID index adds O(log W) bookkeeping for W waiters, making complete enqueue/admission/removal O(log B + log W). Index and queue storage are O(B+W), and active decode/retirement remains O(R) for R running requests. `cancelRequest` removes waiting requests and repairs both indexes at scheduler safe points, or releases all reserved KV blocks for a running request; scheduler calls must be serialized. The scheduler and cancellation change passed all four hosted jobs on commit `1d709841` in run `38574242213`. The speculative-decoding API test uses its documented `(K+1)×V` target and `K×V` draft distributions and checks the emitted-token range. A broader local CTest run stopped after 45/410 cases: socket-dependent tests could not create listeners in the restricted workspace, and PyTorch could not write its extension cache.

- **Linux**: ✅ Full `ctest` suite passed in the latest hosted Linux x86-64 job.
- **Linux, LLVM-free**: ✅ The dedicated `linux-x86_64-llvm-free` job passed with `VGRE_ENABLE_JIT=OFF` and `VGRE_ENABLE_OPENMP=OFF`.
- **macOS**: ✅ Apple Silicon build, CTest, Python integration, and SSA native-execution checks passed in the latest hosted job.
- **Windows**: ✅ Windows x86-64 build, CTest, pretrained GGUF CLI smoke, and Python integration passed in the latest hosted job.
- **PyPI**: Latest published package is [0.1.4](https://pypi.org/project/vgre/0.1.4/), with Linux, macOS universal2, and Windows wheels.

**2026-10-07 math verification:** Commit `2857b114` contains the expanded full-fragment
FP16/BF16/TF32 `mma.sync` references, TF32 conversion tests, FP16/TF32 WGMMA references,
all mapped tcgen05 BF16/FP16/TF32/FP8 shape/type dispatch checks, and the FP16 WGMMA
`m64n128k16` output-bound guard. The latest reported Linux, Linux LLVM-free, macOS, and
Windows CI jobs are green.

**Local FP8 follow-on (2026-10-07):** E4M3/E5M2 conversion now implements round-to-nearest-even,
round-toward-zero, ReLU, separate `.satfinite` behavior, and PTX packed-source ordering.
Exhaustive byte and midpoint checks pass, along with `PTXTranslate` (31/31),
`PTXFp8Translation` (14/14), `TensorMemoryTcgen05` (23/23), `TensorCoreMMA` (14/14),
and `WgmmaWarpGroup` (7/7). The follow-on subsequently passed hosted CI across the
Linux x86-64, Linux LLVM-free, macOS ARM64, and Windows x86-64 lanes.
Linux `MatMulAMX` and the portable scalar `MatMulAMX` checks passed in the prior local
verification. The full local 410-test CTest run was
stopped at test 78 after `IdentityMetricsJwt` could not start its loopback HTTP server;
tests after that point were not run. `VGRE_CACHE_DIR` now overrides
the kernel AST cache directory on all platforms, and stale-cache eviction handles
read-only directories without throwing; the CUDA Graph integration test passes against
the default read-only cache path.

**2026-10-07 PTX integer-conversion follow-on (CI-green):** The inline PTX
translator now emits explicit nearest-even, toward-zero, downward, and upward
float-to-integer conversions for signed and unsigned 32-bit and 64-bit destinations
from both f32 and f64 sources. Conversion clamps to the destination range and follows
PTX NaN results without relying on undefined out-of-range C++ casts. The user reports
this follow-on passed CI across the platform matrix.

**2026-10-07 PTX conversion baseline (CI-green):** The shared `__half` codec handles
ties-to-even and subnormal rounding; f32-to-f16 `.rn`/`.rz` and f64-to-f32 rounding
use explicit modes. Floating `.sat` maps NaN to positive zero. Commit `ba960d5e`
passed the hosted four-lane CI matrix.

**PTX integer conversions:** Float-to-integer
conversion entries now cover signed/unsigned 8-, 16-, 32-, and 64-bit destinations
from f16, bf16, f32, and f64, with explicit rounding and defined range clamping.
The `cvt.rzi.sat.u8.f32` path no longer adds 0.5 or casts NaN out of range. Integer-to-
f32/f64 conversions now cover all four integer widths and signednesses, with
software significand rounding for the explicit `.rn`, `.rna`, `.rz`, `.rm`, and
`.rp` PTX forms. Integer-to-integer conversions now cover all signed and
unsigned 8-, 16-, 32-, and 64-bit source/destination pairs, with explicit
source-width interpretation and destination truncation/extension. The generated
JIT translation unit now includes the shared conversion helpers it emits calls
to. FP32-to-FP16 narrowing supports all five explicit floating-point rounding
modes, and exact FP16-to-FP32 / FP32-to-FP64 widening uses PTX spellings without
rounding modifiers. Clang C++17 syntax checks and focused local `PTXTranslate`,
`CudaHalf`, `CudaFuzzCast`, and `CudaFuzzToInt` tests pass. Those tests do not
exhaustively execute every new source/destination-width pair; hosted CI remains
pending.

**cuDNN backend audit:** The backend `SIGNAL` descriptor used
to return success without applying its operation. It now performs release/acquire
atomic flag SET/WAIT, validates the scalar int64 flag descriptor, and copies an
optional contiguous pass-through tensor before signaling (or after waiting).
Unknown pointwise modes now return `CUDNN_STATUS_NOT_SUPPORTED` instead of silently
acting as identity. Pointwise GELU uses the exact erf form for `GELU_FWD`, retaining
the tanh approximation only under the explicit approximate mode; invalid-domain
division, log, sqrt, reciprocal, and remainder now follow IEEE floating-point results.
The targeted `CudnnBackendV8` regression passes locally, including asynchronous
WAIT/SET, pass-through, and exact GELU checks; hosted platform CI remains pending.

**cuDNN activation:** direct activation forward and
backward now use exact erf-based GELU and its analytical derivative. Activation
descriptors must be initialized with valid mode and NaN-propagation enums; invalid
modes no longer fall through to identity or a unit gradient. NaNs honor the
descriptor setting, ReLU honors its configured upper bound, and unsupported tensor dtypes return `CUDNN_STATUS_NOT_SUPPORTED`
instead of being read as `float`. Identity is kept for fused operations and rejected
by the direct activation entry points. The plain INT8 activation path is limited to
ReLU and clipped ReLU and applies the documented alpha/beta blend with saturating
rounding; other INT8 activation modes return `NOT_SUPPORTED`. Fused normalization now applies an optional
residual before activation, and fused batch-normalization forward uses the common
activation implementation. Batch-normalization backward explicitly rejects modes
whose derivative cannot be recovered from the API's saved output. Local
`ExactGELUActivation`, `CUDNNActivationBackward`, `CudnnBackendV8`, and
`CudnnNormalization` tests pass; hosted CI remains pending.

**PTX translator follow-on (verified):** Inline assembly constraints bind numbered
and named operands into translated C++, balanced nested constraint expressions are
parsed, and predicated or malformed operands fail explicitly. A deterministic
scanner replaced `std::regex`, which exhausted MSVC regex resources on large WGMMA
inputs. The initial cross-runtime exception assertion failure in run
[37678191879](https://github.com/etienne0114/vgre/actions/runs/37678191879) and the
subsequent Windows regex resource failure were resolved; run
[37819051104](https://github.com/etienne0114/vgre/actions/runs/37819051104) passed
the full Windows suite and all other platform jobs.

**CUDA device attributes:** Device attribute IDs now
match the CUDA Runtime 11.0 enum through the implemented attributes, including the
previously shifted texture, memory, and cooperative-launch ranges. Reserved enum
gaps and unknown IDs return `cudaErrorInvalidValue`. Memory clock, dedicated memory-bus width,
GPU L2 size, and measured FP32/FP64 throughput ratio return
`cudaErrorNotSupported`; the CPU-backed virtual device does not collect or model
those physical GPU metrics. `CUDAAPIAttributesIntegration` passes locally across
the corrected mappings and invalid IDs; hosted CI remains pending.

**CUPTI virtual profiling:** The VGRE-owned,
non-NVIDIA-ABI interface now collects launch count, measured duration in
nanoseconds, and virtual thread counts from individual `RuntimeProfiler`
records. Event groups validate handles, states, event IDs, and output capacities;
successful reads reset the collected interval. Non-kernel timeline events such
as NVTX markers are excluded from counters, activity, and launch callbacks.
Virtual metrics calculate from caller-provided event values. Runtime/driver
launch callbacks receive completed, API-tagged kernel launches, and activity
flush preserves individual dimensions and measured duration. `CuptiHwCounters`
now runs real driver and runtime-interceptor launches, checks their output, and
verifies counters, callbacks, and activity records. The full local CTest suites
pass in both configurations: 410/410 normal and 390/390 LLVM-free. Physical GPU
PMU metrics, registers, utilization, and GPU context/device identifiers remain
unavailable and are not inferred from CPU estimates. Hosted verification is
pending.

## 2026-09 — the from-scratch, LLVM-free execution stack
- ✅ **Own CUDA-C front-end** — a hand-written lexer/parser (no Clang) lowers CUDA-C kernels to an AST, then to PTX or directly to the compiled/native tiers. Covers the practical compute subset with **located errors** (source line + caret) for anything outside it.
- ✅ **Four CPU execution tiers, bit-exact, fastest-first** — **Tier 0** PTX interpreter (guaranteed fallback); **Tier 1** compiled-closure backend with a **portable cooperative fiber executor** (POSIX ucontext + Win32 Fibers) that runs the whole cooperative surface (`__shared__`, `__syncthreads`, `__syncwarp`, warp shuffle/vote/reduce/match, `__syncthreads_{count,and,or}`, `__activemask`); **Tier 1b** native **x86-64 machine-code JIT** (hand-emitted, ~18–118× the compiled tier, differential-fuzzed bit-exact); **Tier 2** an **own SSA optimizing backend** (`VGRE_EXEC_BACKEND=ssa`).
- ✅ **Tier-2 SSA backend (VGRE-IR)** — from-scratch SSA: AST→SSA (Braun et al. phi insertion) → const-fold / dominator-scoped GVN / LICM / DCE → **linear-scan register allocation** (GPR + XMM, loop-carried phis) → **native x86-64** emitter (+ **AArch64**, on by default — `VGRE_SSA_ARM_NATIVE=0` to opt out — encodings llvm-mc-verified and execution validated on Apple-Silicon CI). Feature-complete for the scalar + shared-memory + warp subset: full control flow (incl. `switch`), `__device__` inlining, local arrays, and — on x86-64/Linux as **native machine code** via ucontext fibers (`vgre_ssa_barrier`/`vgre_ssa_warp` + a block + per-warp selective-release scheduler), portable evaluator elsewhere — `__shared__`/`__syncthreads` **and the full sm_70+ warp-intrinsic surface** (`__shfl_*`, vote, `__reduce_*_sync`, `__match_{any,all}_sync`, `__syncwarp`, `__activemask`). Held bit-exact vs the interpreter/compiled tiers.
- ✅ **Front-end feature growth on both from-scratch tiers** — the full **atomic set** (Add/Sub/Min/Max/Exch/And/Or/Xor/CAS), CUDA **built-in vector types** (`float4`/`int2`/`double3`/… + generalized struct load/store/ctor), **scalar texture/surface** fetches (`tex1D/2D/3D`, `tex1Dfetch`, `surf2D` read/write) via a shared `TextureManager`, and **function templates** (monomorphization: deduced/explicit/non-type/chained/pointer). Compiled tier == interpreter, bit-exact.
- ✅ **LLVM made optional** — kernel execution no longer requires LLVM; the `VGRE_ENABLE_JIT=OFF` build passes its dedicated hosted CI lane using only the from-scratch stack.

## 2026-07-03
- ✅ **macOS bring-up** — Dynamic Homebrew toolchain detection (`cmake/VGREPlatform.cmake`): auto-selects `llvm@18`, `libomp`, SDK, and libc++ rpath; no hardcoded `/opt/homebrew` paths. OpenMP uses `OpenMP::OpenMP_CXX` (fixes Apple Clang `-fopenmp`). Runtime JIT finds Clang via `VGRE_CLANG_PATH` → `llvm-config-18` → `brew --prefix llvm@18`.
- ✅ **macOS platform fixes** — `dispatch_semaphore` replaces deprecated `sem_init` for external semaphores; Linux DRM sysfs gated to `__linux__`; Keychain migrated to modern `SecItem*` API; `DYLD_LIBRARY_PATH` in CTest; `test_cuda_on_cpu.py` loads `libvgre.dylib`.
- ✅ **install_local.sh** — One-command Linux/macOS deploy: deps, build, `~/.vgre/env`, token, CLI symlinks.

## 2026-06-07
- ✅ **Zero compiler warnings** — All `-Wall -Wextra` warnings resolved: strict-aliasing `reinterpret_cast` replaced with `std::memcpy`, `warn_unused_result` captures, `static thread_local` in headers converted to `extern thread_local` (real semantic bug: each TU had its own independent `g_current_ctx` copy), `volatile` for optimization-unreachable test code, `snprintf` replacing truncating `strncpy`. Warnings-as-errors (`-Werror`) enabled globally.
- ✅ **Auto-detected features** — CMake now auto-probes libibverbs, libtss2-esys, libsecret-1, and `/proc/cpuinfo`/`sysctl` for native SIMD. All four features default ON when their libraries are installed; build never fails due to missing optional deps.
- ✅ **K8s deployment hardening** — New `--is-master` flag in `vgre worker` for headless master mode in containers. Device plugin rewritten: proper `context.Context` in all gRPC methods, `grpc.NewClient` + `insecure.NewCredentials`, `VGRE_DEVICE_PLUGIN_PATH` env var overrides kubelet socket path, `<-stream.Context().Done()` replaces infinite sleep in `ListAndWatch`. Dockerfiles switched to distroless base image; C++ runtime libs added.
- ✅ **Cross-platform FFI error messages** — `vgre_ffi.dart` now emits OS-specific library load hints (Linux: `LD_LIBRARY_PATH`, macOS: `DYLD_LIBRARY_PATH`, Windows: `%LOCALAPPDATA%\VGRE\lib`) instead of Windows-only error text.
- ✅ **`g_current_ctx` cross-TU bug fixed** — `static thread_local` in a shared header gave every translation unit its own independent per-thread context pointer; `cuCtxSetCurrent` in one TU was invisible to `cuCtxGetCurrent` in another. Fixed with `extern thread_local` + single canonical definition.

## 2026-05-30
- ✅ **Heuristic Elimination (Track 9/10)** — Dynamic bandwidth calibration (Z-score, DDR/HBM detection), CPUID-based FLOPS/IPC detection, powers-of-2 thread search, and problem-size-based algorithm selection replace all prior hardcoded magic numbers. the full Linux test suite passing.
- ✅ **Advanced Math Hardening (Track 8)** — Zero-copy sparse matrix views (CSR↔CSC, CSR→BSR), cache-oblivious matmul/transpose/conv2D, mixed-precision (FP16/BF16/FP8/INT8), block-sparse SIMD (AVX-512/AVX2), and Intel AMX tensor core emulation, all fully integrated.
- ✅ **TLB & SPSC Hardening (Track 7)** — 3-level TLB cache (L1 thread-local 256×8-way AVX2, L2 thread-local 1024×16-way, shared sharded 16×256×4-way), SPSC ring per-stream fast path, and NUMA-aware thread affinity registry.
- ✅ **OpenMP Parallelization** — All major O(n²) and O(n³) CPU compute paths use conditional `#pragma omp parallel for`. Shared `include/vgre/common/openmp_helper.h` header.

## 2026-05-13 – 2026-05-14
- ✅ **CUDA Runtime Gaps Closed** — `cudaStreamWaitEvent`, `cudaEventQuery`, `cudaStreamAddCallback`, `cudaLaunchHostFunc`, `cudaGetErrorName`/`GetErrorString`, `cudaMemcpyToSymbol`/`FromSymbol` (sync+async), `cudaMallocArray`/`cudaMalloc3DArray`/`cudaMalloc3D`, `cudaPointerGetAttributes`, `cudaMemset2D`/`3D`/`2DAsync`/`3DAsync`, all graph node types (kernel, memset, host, child, empty, event-record/wait, mem-alloc/free), graph introspection & exec mutation, stream capture introspection, texture/surface object APIs, device/function attributes, dependencies & user objects, external memory/semaphore.
- ✅ **cuBLAS Backfill** — Level-2 (trsv, ger, symv, gbmv, syr, syr2, trmv, tbsv, tpsv, spmv, sbmv, spr, spr2, tbmv, tpmv), Level-3 (trsm, syrk, syr2k, trmm, symm, batched variants), Hermitian (Cherk, Zherk, Cher2k, Zher2k, Chemm, Zhemm), `GemmEx`, logger.
- ✅ **cuDNN Backward + Training** — Backward data/filter/bias for conv, BN training, activation/softmax/pooling backward, dropout, RNN, multi-head attention, CTC loss, LRN, divisive normalization, tensor ops, INT8x4/x32 packed layouts.
- ✅ **Library Shim Completion** — cuFFT (O(n log n) FFT + FP16), cuRAND, cuSOLVER, cuSPARSE, and cuBLASLt all now have functional implementations.
- ✅ **CUDA Driver Expansion** — `cuMemAllocManaged`, `cuMemHostAlloc`/`Register`/`Unregister`, `cuMemAllocPitch`, all 2D/3D memcpy variants, all async memcpy variants, peer copy, all memset variants, stream callback/query/flags/priority/id/ctx/capture, context management, device queries, texture reference APIs, module fat-binary + linker, cooperative launch, occupancy heuristics, graph APIs, external memory/semaphore.
- ✅ **PTX Expansion** — Texture (`tex`/`tld4`/`txq`/`suld`/`sust`), shared atomics, all `cvt.*` rounding modes, FP16 vector loads/stores, wide integer MAD/MUL/DIV/REM, warp primitives (`match.sync`, `elect.sync`), `grid.sync`, `griddepcontrol`, TMA 3D/4D/5D, `cp.reduce.async`, `tcgen05.mma` (Blackwell), `prmt.b32`, `sad.u32`, MMA INT4/binary.
- ✅ **NCCL P2P** — `ncclSend`/`Recv`, `ncclAllToAll`, `ncclGather`/`Scatter`.
- ✅ **Cooperative Groups + CUB** — Full cooperative groups API + CUB fallback headers.
- ✅ **Deployment** — K8s Device Plugin (Go gRPC) + SLURM GRES plugin (C).
- ✅ **CDP** — `cudaDeviceSynchronize`, `cudaGetParameterBufferV2`, `cudaLaunchDeviceV2`.

## 2026-05-06
- ✅ **Eliminated Heuristic Fallbacks** — Kernel parser now requires Clang for accurate instruction analysis
- ✅ **Real Hardware Queries** — All system metrics use actual hardware interfaces
- ✅ **Stability Fixes** — Static destruction deadlock eliminated; occupancy uses real PTX register parsing
- ✅ **All Tests Passing** — All 65 tests passing with real implementations

## 2026-04-30
- ✅ **AES-NI hardware acceleration** — 4-block parallel AES-256-CTR pipeline
- ✅ **JIT kernel compilation upgraded** — `-O3 -march=native -fno-math-errno -fno-trapping-math`
- ✅ **GPU memory bandwidth model** — `recordMemoryBandwidth()` + `getMemoryBandwidthStats()`
- ✅ **JIT cache flag versioning**
- ✅ **NUMA-aware allocation**
- ✅ **Bandwidth calibration cached**
- ✅ **SharedMemory pooled in serial path**
- ✅ **OpenMP schedule `guided`**
- ✅ **UVM migration interval configurable**
- ✅ **CTest LD_LIBRARY_PATH fix**
- ✅ **UDP discovery authentication**
- ✅ **Mesh topology**
- ✅ **Code consolidation**


## 2026-06-07 — Session fixes (detail)

- **Zero compiler warnings** — strict-aliasing type-punning replaced with `std::memcpy`, all `warn_unused_result` captures added, `static thread_local` cross-TU semantic bug resolved via `extern thread_local`. Warnings-as-errors (`-Werror`) enabled globally.
- **`g_current_ctx` cross-TU bug** — `static thread_local` in a shared header gave each TU its own independent per-thread CUDA context pointer. `cuCtxSetCurrent` in one TU was invisible to `cuCtxGetCurrent` in another. Fixed: `extern thread_local` + single definition in `cuda_driver_device_context.cpp`.
- **K8s deployment** — `--is-master` flag added to `vgre-worker` for headless container master mode. K8s device plugin rewired: `context.Context` in all gRPC handlers, `grpc.NewClient` + `insecure.NewCredentials`, `VGRE_DEVICE_PLUGIN_PATH` env var, proper `<-stream.Context().Done()`. Distroless base image; C++ runtime libraries added to Dockerfiles.
- **Auto-detected build features** — CMake probes libibverbs, libtss2-esys, libsecret-1, and CPU SIMD at configure time; all four default ON when installed; build never aborts on missing optional deps.
- **Cross-platform FFI errors** — `vgre_ffi.dart` emits OS-specific hints on library load failure (Linux/macOS/Windows).
