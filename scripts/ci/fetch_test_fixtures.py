#!/usr/bin/env python3
"""Download the third-party test fixtures some tests compare against.

    python scripts/ci/fetch_test_fixtures.py <dir>

Fetches, into <dir> (idempotent — files already present with the right
checksum are kept):

* hf_gpt2/{tokenizer.json,vocab.json,merges.txt} and hf_qwen2/tokenizer.json —
  the Hugging Face tokenizers `XlaTokenizerHf` checks token-for-token parity
  against (tests/data holds the reference ids);
* vulkan-headers/include — the Khronos Vulkan 1.3.275 headers `VulkanAbiLayout`
  pins VGRE's in-tree Vulkan ABI declarations to.

Every file is verified against a pinned SHA-256, so a changed upstream file is
an error, not a silently different test. Standard library only; runs on Linux,
macOS and Windows. Configure CMake with -DVGRE_TEST_FIXTURES_DIR=<dir>.
"""
import hashlib
import io
import os
import sys
import tarfile
import urllib.request

HF = "https://huggingface.co/"
FILES = [
    ("hf_gpt2/tokenizer.json", HF + "openai-community/gpt2/resolve/main/tokenizer.json",
     "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"),
    ("hf_gpt2/vocab.json", HF + "openai-community/gpt2/resolve/main/vocab.json",
     "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"),
    ("hf_gpt2/merges.txt", HF + "openai-community/gpt2/resolve/main/merges.txt",
     "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"),
    ("hf_qwen2/tokenizer.json", HF + "Qwen/Qwen2.5-0.5B/resolve/main/tokenizer.json",
     "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
]
VULKAN_TARBALL = "https://codeload.github.com/KhronosGroup/Vulkan-Headers/tar.gz/refs/tags/v1.3.275"
VULKAN_CORE_SHA = "3dba3ef8adaff8f24e9080e74d365fc64b5fe53ec8bda607c29c103e15888fcf"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "vgre-ci-fixtures"})
    last = None
    for _ in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except OSError as exc:  # transient network error → retry
            last = exc
    raise SystemExit(f"download failed: {url}: {last}")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    root = os.path.abspath(sys.argv[1])
    for rel, url, digest in FILES:
        path = os.path.join(root, rel)
        if os.path.exists(path) and sha256(open(path, "rb").read()) == digest:
            continue
        data = fetch(url)
        if sha256(data) != digest:
            raise SystemExit(f"checksum mismatch for {url}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        print(f"fetched {rel}")

    core = os.path.join(root, "vulkan-headers", "include", "vulkan", "vulkan_core.h")
    if not (os.path.exists(core) and sha256(open(core, "rb").read()) == VULKAN_CORE_SHA):
        with tarfile.open(fileobj=io.BytesIO(fetch(VULKAN_TARBALL)), mode="r:gz") as tar:
            for m in tar.getmembers():
                parts = m.name.split("/", 1)
                if len(parts) != 2 or not parts[1].startswith("include/") or not m.isfile():
                    continue
                dest = os.path.join(root, "vulkan-headers", *parts[1].split("/"))
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with open(dest, "wb") as f:
                    f.write(tar.extractfile(m).read())
        if sha256(open(core, "rb").read()) != VULKAN_CORE_SHA:
            raise SystemExit("checksum mismatch for vulkan_core.h")
        print("fetched vulkan-headers/include")
    return 0


if __name__ == "__main__":
    sys.exit(main())
