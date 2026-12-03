# VGRE — Virtual GPU Runtime Engine

**Run CUDA programs and language models on the computer you already own — no GPU, no CUDA
SDK, no heavyweight toolchain.** VGRE executes CUDA kernels and the CUDA library APIs on
ordinary CPUs (Linux, macOS, Windows; x86-64 and Arm64), and ships its own from-scratch
compiler, GEMM, autograd and model stack so the installed package depends on nothing but the
C/C++ runtime.

📖 **Documentation → [vgre.vercel.app](https://vgre.vercel.app/)** (also on
[GitHub Pages](https://etienne0114.github.io/vgre/)) · Status: [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md)
· Open work: [`docs/missingFeatures.md`](docs/missingFeatures.md) · Changes: [`docs/CHANGELOG.md`](docs/CHANGELOG.md)

## What VGRE does

- **Runs CUDA on CPU.** CUDA Runtime and Driver APIs, cuBLAS/cuBLASLt, cuDNN, cuFFT, cuRAND,
  cuSOLVER, cuSPARSE, NCCL, PTX (including tensor-core `mma`/WGMMA/`tcgen05`), CUDA graphs,
  unified memory, textures, cooperative launch, device `printf`.
- **Compiles kernels itself.** A from-scratch CUDA-C front-end feeds four execution tiers held
  bit-exact against each other: a native x86-64 machine-code JIT (System V and Win64), an SSA
  optimizing backend with x86-64 and AArch64 code generation, a compiled-closure tier with
  cooperative fibers, and a PTX interpreter. LLVM is an optional extra, never required.
- **Runs and trains language models on CPU.** In-tree SIMD GEMM (AVX2/AVX-512/NEON, ternary,
  MXFP4), autograd, Llama-style transformers, BitNet b1.58, Mamba, MoE, speculative decoding,
  quantized KV cache, safetensors/GGUF loaders and a Hugging Face–compatible tokenizer.
- **Scales out.** Authenticated, encrypted TCP clusters with collectives and data/tensor/expert
  parallelism across machines.

## Status

| | Linux x86-64 | Linux Arm64 | macOS (Apple Silicon / Intel) | Windows x86-64 |
|---|---|---|---|---|
| CI (full test suite) | ✅ full, LLVM-free and lean lanes | ✅ lean lane | ✅ Apple Silicon | ✅ |
| `pip install vgre` | ✅ | next release | ✅ universal2 | ✅ |
| Native kernel code | x86-64 JIT + SSA | SSA (AArch64) | SSA / x86-64 JIT | x86-64 JIT |

Latest all-lane hosted run: [47065314428](https://github.com/etienne0114/vgre/actions/runs/47065314428) (six lanes green).
CPUs are slower than GPUs for compute-bound work; the remaining performance roadmap (warp
execution as SIMD vectors, reduced-precision matmul by default) is in
[`docs/missingFeatures.md`](docs/missingFeatures.md). VGRE does not use physical GPUs today
and never fabricates GPU hardware counters.

## Quick Start

**Fastest — `pip install vgre`:** [on PyPI](https://pypi.org/project/vgre/) as a
self-contained, **LLVM-free** wheel per platform (Linux / macOS / Windows) that
bundles the native engine and pulls NumPy automatically — no compiler, no CUDA,
no GPU. Install into a **virtual environment** — modern Debian/Ubuntu block `pip`
into the system Python (PEP 668 "externally-managed"):

```bash
python3 -m venv ~/.venvs/vgre && source ~/.venvs/vgre/bin/activate   # avoids PEP 668
pip install vgre
vgre --version                 # the wheel installs a `vgre` command on PATH
vgre generate --prompt "the "  # trains a tiny demo model and generates text
```

To upgrade, use `python -m pip install --upgrade vgre`. Version tags publish new wheels
through the release workflow; the latest published version is 0.1.4.

Run a real pretrained model with `vgre chat` (downloads SmolLM2-135M on first use) or
`vgre chat path/to/model.gguf`, or serve it to any OpenAI-compatible client with
`vgre serve` (`http://127.0.0.1:8000/v1`, token streaming included).

The wheels use the lean `VGRE_MINIMAL` profile: no third-party runtime dependency. They are
compiled at the universal ISA baseline, so they load on any x86-64 or Arm64 CPU, and the hot
kernels pick AVX2 / AVX-512 / NEON at run time — portable to a low-end laptop and fast on a
server.

**Build from source:**

```bash
# Automated (Linux / macOS) — recommended
bash install_local.sh

# Manual build — optional features (RDMA, TPM2, libsecret, SIMD) auto-detected
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc 2>/dev/null || sysctl -n hw.ncpu)

# Lean build (no LLVM, no OpenMP, no optional libraries — any C++17 compiler):
#   cmake .. -DCMAKE_BUILD_TYPE=Release -DVGRE_MINIMAL=ON -DVGRE_ENABLE_JIT=OFF -DVGRE_ENABLE_OPENMP=OFF

# Build the wheel yourself: bash bindings/python/build_wheel.sh build

# Run tests
ctest --output-on-failure -j4

# Basic usage
./examples/vector_addition
```

## VGRE-LM — train and run your own language model on CPU 🧠

Beyond running CUDA, VGRE includes a **from-scratch, in-tree machine-learning stack** so you can
**train and serve your own transformer language model entirely on CPU** — with **no GPU, no external
BLAS, no PyTorch/JAX, and no downloaded checkpoint**. Everything runs on VGRE's own components:

- **SIMD GEMM** (BLIS-style AVX2/FMA micro-kernel, multi-threaded; fp32 + bf16) — fast matmul with
  zero external BLAS dependency.
- **Reverse-mode autograd** over a full differentiable transformer (RMSNorm, RoPE, causal attention,
  SwiGLU, embedding, cross-entropy, dropout, weight tying) — every gradient finite-difference verified.
- **Training**: AdamW / SGD, gradient clipping, **cosine LR schedule**, **mini-batch / gradient
  accumulation**, a from-scratch **BPE tokenizer**, and standard-**safetensors** checkpoints.
- **VGRE-LM**: a configurable **Llama-style decoder** with **KV-cached** generation and
  **top-k / top-p / repetition-penalty** sampling, served in **fp32 / bf16 (½×) / int8 (¼×)** weights.
- **Python wheel**: `pip install vgre` (into a venv) → `import vgre`, plus a `vgre` CLI to
  train/generate offline. On [PyPI](https://pypi.org/project/vgre/) and [GitHub Releases](https://github.com/etienne0114/vgre/releases).

```bash
# Train a tiny model on the bundled public-domain sample (CPU, fully offline):
PYTHONPATH=bindings/python LD_LIBRARY_PATH=build \
  python examples/train_lm.py --steps 600 --serve-dtype int8
```

```python
import vgre
tok = vgre.Tokenizer().train(open("corpus.txt").read(), num_merges=1024)
ids = tok.encode("Once upon a time")

lm = vgre.LanguageModel(vocab=tok.vocab_size, n_layer=6, d_model=256, n_head=8,
                        dropout=0.1, tie_embeddings=True)
for step in range(2000):
    lm.train_batch(batch, lr=vgre.cosine_lr(step, 100, 2000, 3e-3))   # mini-batch
lm.set_int8_inference(True); lm.drop_fp32_weights()                  # ¼× resident
print(tok.decode(lm.generate(ids, n_new=64, temperature=0.8, top_k=40, top_p=0.95)))
lm.save("model.safetensors")
```

The same code scales unchanged from a few-thousand-parameter test model to a ~100M Llama config.
See [`bindings/python/README.md`](bindings/python/README.md).

## Documentation

- **[Documentation site](https://vgre.vercel.app/)** — installation, running CUDA applications,
  clusters, CLI, environment variables, troubleshooting (source in [`docs/site/`](docs/site/)).
- [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) — what works today and how it is verified.
- [`docs/missingFeatures.md`](docs/missingFeatures.md) — open work in priority order.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — how the engine is built.
- [`docs/supportedCudaSubset.md`](docs/supportedCudaSubset.md) — the CUDA-C language the
  from-scratch compiler accepts.
- [`docs/api_reference.md`](docs/api_reference.md) — C and Python APIs.
- [`docs/zeroBurdenRoadmap.md`](docs/zeroBurdenRoadmap.md) — the LLVM-free stack and the CPU
  performance roadmap.
- [`docs/CHANGELOG.md`](docs/CHANGELOG.md) — history of notable changes.

## License

MIT License — see `LICENSE` file for details.
