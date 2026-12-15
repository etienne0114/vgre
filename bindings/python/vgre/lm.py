"""
VGRE-LM — Python bindings for VGRE's in-tree language model + BPE tokenizer.

Trains and runs a Llama-style decoder entirely on CPU through VGRE's own SIMD
GEMM + autograd + AdamW stack — no external BLAS, no ML framework, no gated
checkpoint download. Thin ctypes wrappers over the C ABI in
include/vgre/xla/model_c_api.h.

Example
-------
    import vgre
    tok = vgre.Tokenizer()
    tok.train(open("corpus.txt").read(), num_merges=512)
    ids = tok.encode("Shall I compare")

    lm = vgre.LanguageModel(vocab=tok.vocab_size, n_layer=4, d_model=256, n_head=8)
    # ... training loop calling lm.train_step(window, targets, lr) ...
    out = lm.generate(ids, n_new=40, temperature=0.8)
    print(tok.decode(out))
"""

import ctypes
import math
import os
from typing import List, Optional, Tuple

from ._native import _lib, NATIVE_AVAILABLE

_bound = False


# int (*)(int token, void* user) — the streaming token callback.
_TOKEN_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_void_p)


def _bind() -> None:
    """Declare argtypes/restypes once (idempotent)."""
    global _bound
    if _bound or _lib is None:
        return
    c, P = ctypes, ctypes.POINTER

    _lib.vgre_lm_create.argtypes = [c.c_int] * 6 + [c.c_float, c.c_int, c.c_uint]
    _lib.vgre_lm_create.restype = c.c_void_p
    _lib.vgre_lm_create_gqa.argtypes = [c.c_int] * 7 + [c.c_float, c.c_int, c.c_uint, c.c_int]
    _lib.vgre_lm_create_gqa.restype = c.c_void_p
    _lib.vgre_lm_set_rope_norm.argtypes = [c.c_void_p, c.c_float, c.c_float]
    _lib.vgre_lm_set_rope_norm.restype = c.c_int
    if hasattr(_lib, "vgre_lm_set_sliding_window"):
        _lib.vgre_lm_set_sliding_window.argtypes = [c.c_void_p, c.c_int]
        _lib.vgre_lm_set_sliding_window.restype = c.c_int
    if hasattr(_lib, "vgre_lm_create_spec"):
        _lib.vgre_lm_create_spec.argtypes = [c.c_char_p, c.c_uint]
        _lib.vgre_lm_create_spec.restype = c.c_void_p
        _lib.vgre_lm_open_gemma_gguf.argtypes = [c.c_char_p, c.c_int, c.c_uint]
        _lib.vgre_lm_open_gemma_gguf.restype = c.c_void_p
        if hasattr(_lib, "vgre_lm_open_llama4_gguf"):
            _lib.vgre_lm_open_llama4_gguf.argtypes = [c.c_char_p, c.c_int, c.c_uint]
            _lib.vgre_lm_open_llama4_gguf.restype = c.c_void_p
        if hasattr(_lib, "vgre_lm_open_hybrid_gguf"):
            _lib.vgre_lm_open_hybrid_gguf.argtypes = [c.c_char_p, c.c_int, c.c_uint]
            _lib.vgre_lm_open_hybrid_gguf.restype = c.c_void_p
        if hasattr(_lib, "vgre_lm_open_deepseek_gguf"):
            _lib.vgre_lm_open_deepseek_gguf.argtypes = [c.c_char_p, c.c_int, c.c_uint]
            _lib.vgre_lm_open_deepseek_gguf.restype = c.c_void_p
        _lib.vgre_lm_vocab.argtypes = [c.c_void_p]
        _lib.vgre_lm_vocab.restype = c.c_int
        _lib.vgre_lm_get_rope_norm.argtypes = [c.c_void_p, P(c.c_float), P(c.c_float)]
        _lib.vgre_lm_get_rope_norm.restype = c.c_int
    if hasattr(_lib, "vgre_ag_last_error"):
        _lib.vgre_ag_last_error.argtypes = []
        _lib.vgre_ag_last_error.restype = c.c_char_p
    _lib.vgre_lm_create.restype = c.c_void_p
    _lib.vgre_lm_free.argtypes = [c.c_void_p]
    _lib.vgre_lm_num_params.argtypes = [c.c_void_p]
    _lib.vgre_lm_num_params.restype = c.c_longlong
    _lib.vgre_lm_set_bf16_inference.argtypes = [c.c_void_p, c.c_int]
    _lib.vgre_lm_set_ternary_inference.argtypes = [c.c_void_p, c.c_int]
    _lib.vgre_lm_set_int8_inference.argtypes = [c.c_void_p, c.c_int]
    if hasattr(_lib, "vgre_lm_set_int8_activations"):
        _lib.vgre_lm_set_int8_activations.argtypes = [c.c_void_p, c.c_int]
    _lib.vgre_lm_set_int8_kv_cache.argtypes = [c.c_void_p, c.c_int]
    _lib.vgre_lm_set_int4_kv_cache.argtypes = [c.c_void_p, c.c_int]
    _lib.vgre_lm_set_batched_prefill.argtypes = [c.c_void_p, c.c_int]
    _lib.vgre_lm_drop_fp32_weights.argtypes = [c.c_void_p]
    _lib.vgre_lm_train_step.argtypes = [c.c_void_p, P(c.c_int), P(c.c_int), c.c_int, c.c_float]
    _lib.vgre_lm_train_step.restype = c.c_float
    _lib.vgre_lm_loss.argtypes = [c.c_void_p, P(c.c_int), P(c.c_int), c.c_int]
    _lib.vgre_lm_loss.restype = c.c_float
    _lib.vgre_lm_accumulate.argtypes = [c.c_void_p, P(c.c_int), P(c.c_int), c.c_int, c.c_float]
    _lib.vgre_lm_accumulate.restype = c.c_float
    _lib.vgre_lm_optim_step.argtypes = [c.c_void_p, c.c_float, c.c_float]
    _lib.vgre_lm_generate.argtypes = [c.c_void_p, P(c.c_int), c.c_int, c.c_int,
                                      c.c_float, c.c_int, c.c_float, c.c_float,
                                      c.c_uint, P(c.c_int), c.c_int]
    _lib.vgre_lm_generate.restype = c.c_int
    if hasattr(_lib, "vgre_lm_set_recur_depth"):
        _lib.vgre_lm_set_recur_depth.argtypes = [c.c_void_p, c.c_int, c.c_float]
        _lib.vgre_lm_set_recur_depth.restype = c.c_int
        _lib.vgre_lm_set_train_recur_steps.argtypes = [c.c_void_p, c.c_int]
        _lib.vgre_lm_set_train_recur_steps.restype = c.c_int
        _lib.vgre_lm_depth_stats.argtypes = [c.c_void_p, P(c.c_longlong), P(c.c_longlong)]
        _lib.vgre_lm_depth_stats.restype = c.c_int
    if hasattr(_lib, "vgre_lm_set_expert_backend"):
        _lib.vgre_lm_set_expert_backend.argtypes = [c.c_void_p, c.c_int, c.c_char_p, c.c_int]
        _lib.vgre_lm_set_expert_backend.restype = c.c_int
        _lib.vgre_lm_expert_gpu_stats.argtypes = [c.c_void_p, P(c.c_longlong), P(c.c_longlong),
                                                  P(c.c_longlong)]
        _lib.vgre_lm_expert_gpu_stats.restype = c.c_int
    if hasattr(_lib, "vgre_lm_generate_mtp"):
        _lib.vgre_lm_generate_mtp.argtypes = [c.c_void_p, P(c.c_int), c.c_int, c.c_int,
                                              c.c_int, c.c_uint, P(c.c_int), c.c_int]
        _lib.vgre_lm_generate_mtp.restype = c.c_int
    _lib.vgre_lm_generate_speculative.argtypes = [c.c_void_p, P(c.c_int), c.c_int, c.c_int,
                                                  c.c_int, c.c_uint, P(c.c_int), c.c_int]
    _lib.vgre_lm_generate_speculative.restype = c.c_int
    # Streaming generation is newer than some installed native libraries; bind
    # it when present so LanguageModel.stream() can report a clear error if not.
    if hasattr(_lib, "vgre_lm_generate_stream"):
        _lib.vgre_lm_generate_stream.argtypes = [
            c.c_void_p, P(c.c_int), c.c_int, c.c_int, c.c_float, c.c_int, c.c_float,
            c.c_float, c.c_uint, c.c_int, _TOKEN_CB, c.c_void_p, P(c.c_int), c.c_int]
        _lib.vgre_lm_generate_stream.restype = c.c_int
    if hasattr(_lib, "vgre_lm_batch_create"):   # continuous batching (newer libraries)
        _lib.vgre_lm_batch_create.argtypes = [c.c_void_p, c.c_int]
        _lib.vgre_lm_batch_create.restype = c.c_void_p
        _lib.vgre_lm_batch_free.argtypes = [c.c_void_p]
        _lib.vgre_lm_batch_free.restype = None
        _lib.vgre_lm_batch_add.argtypes = [c.c_void_p, P(c.c_int), c.c_int, c.c_int, c.c_float,
                                           c.c_int, c.c_float, c.c_float, c.c_uint,
                                           P(c.c_int), c.c_int]
        _lib.vgre_lm_batch_add.restype = c.c_int
        _lib.vgre_lm_batch_step.argtypes = [c.c_void_p, P(c.c_int), P(c.c_int), P(c.c_int), c.c_int]
        _lib.vgre_lm_batch_step.restype = c.c_int
        _lib.vgre_lm_batch_cancel.argtypes = [c.c_void_p, c.c_int]
        _lib.vgre_lm_batch_cancel.restype = None
        _lib.vgre_lm_batch_active.argtypes = [c.c_void_p]
        _lib.vgre_lm_batch_active.restype = c.c_int
    _lib.vgre_lm_save.argtypes = [c.c_void_p, c.c_char_p]
    _lib.vgre_lm_save.restype = c.c_int
    _lib.vgre_lm_load.argtypes = [c.c_void_p, c.c_char_p]
    _lib.vgre_lm_load.restype = c.c_int
    _lib.vgre_lm_load_llama.argtypes = [c.c_void_p, c.c_char_p]
    _lib.vgre_lm_load_llama.restype = c.c_int
    _lib.vgre_lm_load_gguf.argtypes = [c.c_void_p, c.c_char_p]
    _lib.vgre_lm_load_gguf.restype = c.c_int

    # GGUF Metadata C API bindings
    _lib.vgre_gguf_metadata_open.argtypes = [c.c_char_p]
    _lib.vgre_gguf_metadata_open.restype = c.c_void_p
    _lib.vgre_gguf_metadata_free.argtypes = [c.c_void_p]
    _lib.vgre_gguf_metadata_get_block_count.argtypes = [c.c_void_p, P(c.c_int32)]
    _lib.vgre_gguf_metadata_get_block_count.restype = c.c_int
    _lib.vgre_gguf_metadata_get_embedding_length.argtypes = [c.c_void_p, P(c.c_int32)]
    _lib.vgre_gguf_metadata_get_embedding_length.restype = c.c_int
    _lib.vgre_gguf_metadata_get_head_count.argtypes = [c.c_void_p, P(c.c_int32)]
    _lib.vgre_gguf_metadata_get_head_count.restype = c.c_int
    _lib.vgre_gguf_metadata_get_head_count_kv.argtypes = [c.c_void_p, P(c.c_int32)]
    _lib.vgre_gguf_metadata_get_head_count_kv.restype = c.c_int
    if hasattr(_lib, "vgre_gguf_metadata_get_head_dimension"):
        _lib.vgre_gguf_metadata_get_head_dimension.argtypes = [c.c_void_p, P(c.c_int32)]
        _lib.vgre_gguf_metadata_get_head_dimension.restype = c.c_int
    for _moe_getter in ("expert_count", "expert_used_count", "expert_feed_forward_length",
                        "expert_shared_feed_forward_length"):
        _fn = getattr(_lib, "vgre_gguf_metadata_get_" + _moe_getter, None)
        if _fn is not None:
            _fn.argtypes = [c.c_void_p, P(c.c_int32)]
            _fn.restype = c.c_int
    _lib.vgre_gguf_metadata_get_feed_forward_length.argtypes = [c.c_void_p, P(c.c_int32)]
    _lib.vgre_gguf_metadata_get_feed_forward_length.restype = c.c_int
    _lib.vgre_gguf_metadata_get_vocabulary_size.argtypes = [c.c_void_p, P(c.c_int32)]
    _lib.vgre_gguf_metadata_get_vocabulary_size.restype = c.c_int
    _lib.vgre_gguf_metadata_get_context_length.argtypes = [c.c_void_p, P(c.c_int32)]
    _lib.vgre_gguf_metadata_get_context_length.restype = c.c_int
    if hasattr(_lib, "vgre_gguf_metadata_get_sliding_window"):
        _lib.vgre_gguf_metadata_get_sliding_window.argtypes = [c.c_void_p, P(c.c_int32)]
        _lib.vgre_gguf_metadata_get_sliding_window.restype = c.c_int
    _lib.vgre_gguf_metadata_get_rope_freq_base.argtypes = [c.c_void_p, P(c.c_float)]
    _lib.vgre_gguf_metadata_get_rope_freq_base.restype = c.c_int
    _lib.vgre_gguf_metadata_get_norm_eps.argtypes = [c.c_void_p, P(c.c_float)]
    _lib.vgre_gguf_metadata_get_norm_eps.restype = c.c_int
    _lib.vgre_gguf_metadata_has_attention_bias.argtypes = [c.c_void_p]
    _lib.vgre_gguf_metadata_has_attention_bias.restype = c.c_int
    _lib.vgre_gguf_metadata_has_output_weight.argtypes = [c.c_void_p]
    _lib.vgre_gguf_metadata_has_output_weight.restype = c.c_int
    _lib.vgre_gguf_metadata_get_architecture.argtypes = [c.c_void_p]
    _lib.vgre_gguf_metadata_get_architecture.restype = c.c_char_p
    _lib.vgre_gguf_metadata_get_chat_template.argtypes = [c.c_void_p]
    _lib.vgre_gguf_metadata_get_chat_template.restype = c.c_char_p
    _lib.vgre_gguf_metadata_is_valid.argtypes = [c.c_void_p]
    _lib.vgre_gguf_metadata_is_valid.restype = c.c_int
    _lib.vgre_gguf_metadata_get_last_error.argtypes = [c.c_void_p]
    _lib.vgre_gguf_metadata_get_last_error.restype = c.c_char_p

    _lib.vgre_cosine_lr.argtypes = [c.c_longlong, c.c_longlong, c.c_longlong, c.c_float, c.c_float]
    _lib.vgre_cosine_lr.restype = c.c_float

    _lib.vgre_bpe_create.restype = c.c_void_p
    _lib.vgre_bpe_free.argtypes = [c.c_void_p]
    _lib.vgre_bpe_train.argtypes = [c.c_void_p, c.c_char_p, c.c_int]
    _lib.vgre_bpe_vocab_size.argtypes = [c.c_void_p]
    _lib.vgre_bpe_vocab_size.restype = c.c_int
    _lib.vgre_bpe_encode.argtypes = [c.c_void_p, c.c_char_p, P(c.c_int), c.c_int]
    _lib.vgre_bpe_encode.restype = c.c_int
    _lib.vgre_bpe_decode.argtypes = [c.c_void_p, P(c.c_int), c.c_int, c.c_char_p, c.c_int]
    _lib.vgre_bpe_decode.restype = c.c_int
    _lib.vgre_bpe_load_hf.argtypes = [c.c_void_p, c.c_char_p]
    _lib.vgre_bpe_load_hf.restype = c.c_int
    _lib.vgre_bpe_load_gpt2.argtypes = [c.c_void_p, c.c_char_p, c.c_char_p]
    _lib.vgre_bpe_load_gpt2.restype = c.c_int
    _lib.vgre_bpe_special_id.argtypes = [c.c_void_p, c.c_char_p]
    _lib.vgre_bpe_special_id.restype = c.c_int
    # Premium surface: reset, structured errors, checked APIs, introspection.
    _lib.vgre_bpe_reset.argtypes = [c.c_void_p]
    _lib.vgre_bpe_last_error.argtypes = [c.c_void_p]
    _lib.vgre_bpe_last_error.restype = c.c_int
    _lib.vgre_bpe_last_error_message.argtypes = [c.c_void_p]
    _lib.vgre_bpe_last_error_message.restype = c.c_char_p
    _lib.vgre_bpe_error_string.argtypes = [c.c_int]
    _lib.vgre_bpe_error_string.restype = c.c_char_p
    _lib.vgre_bpe_validate.argtypes = [c.c_void_p]
    _lib.vgre_bpe_validate.restype = c.c_int
    _lib.vgre_bpe_is_valid_utf8.argtypes = [c.c_char_p, c.c_int, P(c.c_int), P(c.c_int)]
    _lib.vgre_bpe_is_valid_utf8.restype = c.c_int
    _lib.vgre_bpe_encode_checked.argtypes = [c.c_void_p, c.c_char_p, P(c.c_int), c.c_int]
    _lib.vgre_bpe_encode_checked.restype = c.c_int
    _lib.vgre_bpe_decode_checked.argtypes = [c.c_void_p, P(c.c_int), c.c_int, c.c_char_p, c.c_int]
    _lib.vgre_bpe_decode_checked.restype = c.c_int
    _lib.vgre_bpe_added_token_count.argtypes = [c.c_void_p]
    _lib.vgre_bpe_added_token_count.restype = c.c_int
    _lib.vgre_bpe_added_token.argtypes = [c.c_void_p, c.c_int, c.c_char_p, c.c_int,
                                          P(c.c_int), P(c.c_int), P(c.c_int), P(c.c_int),
                                          P(c.c_int), P(c.c_int)]
    _lib.vgre_bpe_added_token.restype = c.c_int
    _bound = True


def _last_error() -> str:
    """The native library's last recorded error message (may be empty)."""
    if _lib is None or not hasattr(_lib, "vgre_ag_last_error"):
        return ""
    msg = _lib.vgre_ag_last_error()
    return msg.decode("utf-8", "replace") if msg else ""


def _require():
    if not NATIVE_AVAILABLE or _lib is None:
        raise RuntimeError("libvgre not found — build it and set LD_LIBRARY_PATH/VGRE_LIB_PATH")
    _bind()


def cosine_lr(step: int, warmup: int, total: int, base_lr: float, min_lr: float = 0.0) -> float:
    """Cosine learning-rate schedule with linear warmup (matches the C++ trainer)."""
    _require()
    return float(_lib.vgre_cosine_lr(int(step), int(warmup), int(total), float(base_lr), float(min_lr)))


class GGUFMetadataReader:
    """Python interface for GGUF metadata extraction.

    This class provides a Pythonic wrapper around the C API for extracting
    model configuration parameters from GGUF files. It handles automatic
    memory management and converts C errors to Python exceptions.

    Example:
        reader = GGUFMetadataReader("model.gguf")
        params = reader.get_model_parameters()
        print(f"Model has {params.get('n_layer', 'unknown')} layers")
    """

    def __init__(self, path: str):
        """Open a GGUF file for metadata reading.

        Args:
            path: Path to the GGUF file

        Raises:
            RuntimeError: If the file cannot be opened or is invalid
        """
        _require()
        path = os.fspath(path)
        if not os.path.isfile(path):
            if os.path.isdir(path):
                raise IsADirectoryError(f"GGUF model path is a directory: {path}")
            raise FileNotFoundError(f"GGUF model file does not exist: {path}")
        with open(path, 'rb') as gguf_file:
            if gguf_file.read(4) != b'GGUF':
                raise ValueError(f"File is not a GGUF model: {path}")

        self._h = _lib.vgre_gguf_metadata_open(path.encode('utf-8'))
        if not self._h:
            raise ValueError(f"Invalid or truncated GGUF file: {path}")

        if not _lib.vgre_gguf_metadata_is_valid(self._h):
            error_msg = self._get_last_error()
            self.close()
            raise ValueError(f"Invalid GGUF file: {error_msg}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def get_model_parameters(self) -> dict:
        """Extract all available model parameters from GGUF metadata.

        Returns:
            Dictionary containing extracted parameters with keys:
            - n_layer: Number of transformer layers
            - d_model: Embedding/hidden dimension size
            - n_head: Number of attention heads
            - n_kv_head: Number of key-value heads (for GQA)
            - d_ff: Feed-forward dimension
            - rope_theta: RoPE frequency base
            - norm_eps: Layer normalization epsilon
        """
        params = {}

        for param_name, getter_func in self._PARAMETER_GETTERS.items():
            value = getter_func()
            if value is not None:
                params[param_name] = value
            else:
                error = self._get_last_error()
                if error.startswith("Invalid numeric value"):
                    raise ValueError(error)

        params["attn_bias"] = self.has_attention_bias
        params["tie_embeddings"] = not self.has_output_weight
        if self.architecture:
            params["architecture"] = self.architecture
        if self.chat_template:
            params["chat_template"] = self.chat_template

        return params

    def get_block_count(self) -> Optional[int]:
        """Extract n_layer parameter from GGUF metadata.

        Returns:
            Number of transformer layers, or None if not found
        """
        value = ctypes.c_int32()
        result = _lib.vgre_gguf_metadata_get_block_count(self._h, ctypes.byref(value))
        return value.value if result == 1 else None

    def get_embedding_length(self) -> Optional[int]:
        """Extract d_model parameter from GGUF metadata.

        Returns:
            Embedding dimension size, or None if not found
        """
        value = ctypes.c_int32()
        result = _lib.vgre_gguf_metadata_get_embedding_length(self._h, ctypes.byref(value))
        return value.value if result == 1 else None

    def get_head_count(self) -> Optional[int]:
        """Extract n_head parameter from GGUF metadata.

        Returns:
            Number of attention heads, or None if not found
        """
        value = ctypes.c_int32()
        result = _lib.vgre_gguf_metadata_get_head_count(self._h, ctypes.byref(value))
        return value.value if result == 1 else None

    def get_head_count_kv(self) -> Optional[int]:
        """Extract n_kv_head parameter from GGUF metadata.

        Returns:
            Number of key-value heads, or None if not found
        """
        value = ctypes.c_int32()
        result = _lib.vgre_gguf_metadata_get_head_count_kv(self._h, ctypes.byref(value))
        return value.value if result == 1 else None

    def get_head_dimension(self) -> Optional[int]:
        """Extract the architecture's explicit per-head attention width, if present."""
        if not hasattr(_lib, "vgre_gguf_metadata_get_head_dimension"):
            return None
        value = ctypes.c_int32()
        result = _lib.vgre_gguf_metadata_get_head_dimension(self._h, ctypes.byref(value))
        return value.value if result == 1 else None

    def _optional_int(self, name: str) -> Optional[int]:
        fn = getattr(_lib, "vgre_gguf_metadata_get_" + name, None)
        if fn is None:
            return None
        value = ctypes.c_int32()
        return value.value if fn(self._h, ctypes.byref(value)) == 1 else None

    def get_expert_count(self) -> Optional[int]:
        """Routed experts per MoE layer (Mixtral, Qwen2-MoE, Qwen3-MoE), if declared."""
        return self._optional_int("expert_count")

    def get_expert_used_count(self) -> Optional[int]:
        """Experts each token is routed to (top-k), if declared."""
        return self._optional_int("expert_used_count")

    def get_expert_feed_forward_length(self) -> Optional[int]:
        """Routed expert intermediate width (Qwen MoE), if declared."""
        return self._optional_int("expert_feed_forward_length")

    def get_expert_shared_feed_forward_length(self) -> Optional[int]:
        """Shared expert intermediate width (Qwen2-MoE), if declared."""
        return self._optional_int("expert_shared_feed_forward_length")

    def get_feed_forward_length(self) -> Optional[int]:
        """Extract d_ff parameter from GGUF metadata.

        Returns:
            Feed-forward dimension, or None if not found
        """
        value = ctypes.c_int32()
        result = _lib.vgre_gguf_metadata_get_feed_forward_length(self._h, ctypes.byref(value))
        return value.value if result == 1 else None

    def get_vocabulary_size(self) -> Optional[int]:
        value = ctypes.c_int32()
        result = _lib.vgre_gguf_metadata_get_vocabulary_size(self._h, ctypes.byref(value))
        return value.value if result == 1 else None

    def get_context_length(self) -> Optional[int]:
        value = ctypes.c_int32()
        result = _lib.vgre_gguf_metadata_get_context_length(self._h, ctypes.byref(value))
        return value.value if result == 1 else None

    def get_sliding_window(self) -> Optional[int]:
        """Sliding-window attention width declared by the file, or None."""
        if not hasattr(_lib, "vgre_gguf_metadata_get_sliding_window"):
            return None
        value = ctypes.c_int32()
        result = _lib.vgre_gguf_metadata_get_sliding_window(self._h, ctypes.byref(value))
        return value.value if result == 1 else None

    def get_rope_freq_base(self) -> Optional[float]:
        """Extract rope_theta parameter from GGUF metadata.

        Returns:
            RoPE frequency base, or None if not found
        """
        value = ctypes.c_float()
        result = _lib.vgre_gguf_metadata_get_rope_freq_base(self._h, ctypes.byref(value))
        return value.value if result == 1 else None

    def get_norm_eps(self) -> Optional[float]:
        """Extract norm_eps parameter from GGUF metadata.

        Returns:
            Layer normalization epsilon, or None if not found
        """
        value = ctypes.c_float()
        result = _lib.vgre_gguf_metadata_get_norm_eps(self._h, ctypes.byref(value))
        return value.value if result == 1 else None

    @property
    def has_attention_bias(self) -> bool:
        return _lib.vgre_gguf_metadata_has_attention_bias(self._h) == 1

    @property
    def has_output_weight(self) -> bool:
        return _lib.vgre_gguf_metadata_has_output_weight(self._h) == 1

    @property
    def architecture(self) -> Optional[str]:
        value = _lib.vgre_gguf_metadata_get_architecture(self._h)
        return value.decode("utf-8") if value else None

    @property
    def chat_template(self) -> Optional[str]:
        value = _lib.vgre_gguf_metadata_get_chat_template(self._h)
        return value.decode("utf-8") if value else None

    def _get_last_error(self) -> str:
        """Get the last error message from the C API.

        Returns:
            Error message string, or empty string if no error
        """
        error_ptr = _lib.vgre_gguf_metadata_get_last_error(self._h)
        return error_ptr.decode('utf-8') if error_ptr else ""

    def close(self):
        """Release resources associated with this metadata reader."""
        if getattr(self, '_h', None):
            _lib.vgre_gguf_metadata_free(self._h)
            self._h = None

    def __del__(self):
        self.close()

    # Parameter getter mapping for convenience
    @property
    def _PARAMETER_GETTERS(self):
        return {
            'n_layer': self.get_block_count,
            'd_model': self.get_embedding_length,
            'n_head': self.get_head_count,
            'n_kv_head': self.get_head_count_kv,
            'head_dim': self.get_head_dimension,
            'd_ff': self.get_feed_forward_length,
            'vocab': self.get_vocabulary_size,
            'context_length': self.get_context_length,
            'rope_theta': self.get_rope_freq_base,
            'norm_eps': self.get_norm_eps,
            'sliding_window': self.get_sliding_window,
            'n_expert': self.get_expert_count,
            'n_expert_used': self.get_expert_used_count,
            'expert_ff': self.get_expert_feed_forward_length,
            'shared_ff': self.get_expert_shared_feed_forward_length,
        }


class Tokenizer:
    """A from-scratch byte-level BPE tokenizer (trainable on any text)."""

    def __init__(self) -> None:
        _require()
        self._h = _lib.vgre_bpe_create()
        if not self._h:
            raise RuntimeError("vgre_bpe_create failed")

    def train(self, corpus: str, num_merges: int = 512) -> "Tokenizer":
        _lib.vgre_bpe_train(self._h, corpus.encode("utf-8"), int(num_merges))
        return self

    def load_hf(self, tokenizer_json_path: str) -> "Tokenizer":
        """Load a Hugging Face `tokenizer.json` (byte-level BPE family: GPT-2/
        Whisper, Llama-3, Qwen, Phi, DeepSeek, …) incl. special tokens; encode/
        decode then emit/consume that model's exact ids."""
        if not _lib.vgre_bpe_load_hf(self._h, tokenizer_json_path.encode("utf-8")):
            raise RuntimeError(f"could not load tokenizer.json from {tokenizer_json_path}")
        return self

    def load_gpt2(self, vocab_json_path: str, merges_txt_path: str) -> "Tokenizer":
        """Load the two-file GPT-2 tokenizer form (vocab.json + merges.txt)."""
        if not _lib.vgre_bpe_load_gpt2(self._h, vocab_json_path.encode("utf-8"),
                                       merges_txt_path.encode("utf-8")):
            raise RuntimeError("could not load GPT-2 vocab.json/merges.txt")
        return self

    def special_id(self, content: str) -> int:
        """Id of an added/special token (e.g. '<|im_end|>'); -1 if absent."""
        return int(_lib.vgre_bpe_special_id(self._h, content.encode("utf-8")))

    @property
    def vocab_size(self) -> int:
        return int(_lib.vgre_bpe_vocab_size(self._h))

    def encode(self, text: str, max_tokens: int = 1 << 20) -> List[int]:
        buf = (ctypes.c_int * max_tokens)()
        n = _lib.vgre_bpe_encode(self._h, text.encode("utf-8"), buf, max_tokens)
        if n < 0:
            raise RuntimeError("encode failed")
        return list(buf[:n])

    def decode(self, ids: List[int], max_bytes: int = 1 << 20) -> str:
        arr = (ctypes.c_int * len(ids))(*ids)
        out = ctypes.create_string_buffer(max_bytes)
        n = _lib.vgre_bpe_decode(self._h, arr, len(ids), out, max_bytes)
        if n < 0:
            raise RuntimeError("decode failed")
        return out.value.decode("utf-8", errors="replace")

    # ── Premium surface ─────────────────────────────────────────────────────
    def reset(self) -> "Tokenizer":
        """Return to the pristine 256-byte base state (no merges/model/specials),
        so this instance can load a different model with zero carryover."""
        _lib.vgre_bpe_reset(self._h)
        return self

    @property
    def last_error(self) -> int:
        """Integer code of the most recent operation (0 == ok)."""
        return int(_lib.vgre_bpe_last_error(self._h))

    @property
    def last_error_message(self) -> str:
        msg = _lib.vgre_bpe_last_error_message(self._h)
        return msg.decode("utf-8", errors="replace") if msg else ""

    @staticmethod
    def error_string(code: int) -> str:
        """Stable, human-readable name for an error code."""
        _require()
        s = _lib.vgre_bpe_error_string(int(code))
        return s.decode("utf-8", errors="replace") if s else "unknown error"

    def validate(self) -> bool:
        """Check the loaded state is self-consistent (see last_error on failure)."""
        return bool(_lib.vgre_bpe_validate(self._h))

    @staticmethod
    def is_valid_utf8(data) -> bool:
        """Strict RFC 3629 UTF-8 validation (rejects overlong forms, surrogate
        codepoints and values above U+10FFFF). Accepts str or bytes."""
        _require()
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        return bool(_lib.vgre_bpe_is_valid_utf8(raw, len(raw), None, None))

    def encode_checked(self, text: str, max_tokens: int = 1 << 20) -> List[int]:
        """Like encode(), but validates UTF-8 and guarantees no byte is lost to
        the model vocabulary; raises ValueError(last_error_message) on failure."""
        buf = (ctypes.c_int * max_tokens)()
        n = _lib.vgre_bpe_encode_checked(self._h, text.encode("utf-8"), buf, max_tokens)
        if n < 0:
            raise ValueError(self.last_error_message or "encode_checked failed")
        return list(buf[:n])

    def decode_checked(self, ids: List[int], max_bytes: int = 1 << 20) -> str:
        """Like decode(), but every id must be resolvable; raises ValueError on
        an invalid id instead of silently skipping it."""
        arr = (ctypes.c_int * len(ids))(*ids)
        out = ctypes.create_string_buffer(max_bytes)
        n = _lib.vgre_bpe_decode_checked(self._h, arr, len(ids), out, max_bytes)
        if n < 0:
            raise ValueError(self.last_error_message or "decode_checked failed")
        return out.value.decode("utf-8", errors="replace")

    def added_tokens(self) -> List[dict]:
        """Rich metadata for every HF added/special token (after load_hf)."""
        count = int(_lib.vgre_bpe_added_token_count(self._h))
        result: List[dict] = []
        for i in range(count):
            content = ctypes.create_string_buffer(256)
            tid = ctypes.c_int(0)
            special = ctypes.c_int(0)
            lstrip = ctypes.c_int(0)
            rstrip = ctypes.c_int(0)
            single_word = ctypes.c_int(0)
            normalized = ctypes.c_int(0)
            if _lib.vgre_bpe_added_token(self._h, i, content, 256,
                                         ctypes.byref(tid), ctypes.byref(special),
                                         ctypes.byref(lstrip), ctypes.byref(rstrip),
                                         ctypes.byref(single_word), ctypes.byref(normalized)):
                result.append({
                    "content": content.value.decode("utf-8", errors="replace"),
                    "id": tid.value,
                    "special": bool(special.value),
                    "lstrip": bool(lstrip.value),
                    "rstrip": bool(rstrip.value),
                    "single_word": bool(single_word.value),
                    "normalized": bool(normalized.value),
                })
        return result

    def close(self) -> None:
        if getattr(self, "_h", None):
            _lib.vgre_bpe_free(self._h)
            self._h = None

    def __del__(self):
        self.close()


GEMMA_ARCHS = ("gemma", "gemma2", "gemma3", "gemma4")

# Architecture options beyond the base Llama block, forwarded to
# vgre_lm_create_spec. Values are the C Config fields of the same name.
_ARCH_OPTIONS = ("head_dim", "gelu_ffn", "embed_scale", "sandwich_norm", "qk_norm", "attn_scale",
                 "attn_softcap", "final_softcap", "sliding_window", "sliding_pattern",
                 "rope_local_base", "rope_linear_factor",
                 # RoPE layout and context extension (see RopeScaling in model.h)
                 "rope_dim", "rope_type", "rope_factor", "rope_low_freq_factor", "rope_high_freq_factor",
                 "rope_beta_fast", "rope_beta_slow", "rope_truncate", "rope_attn_factor", "rope_original_ctx",
                 "rope_long_factors", "rope_short_factors", "rope_freq_factors",
                 # mixture of experts (Mixtral, Qwen2-MoE, Qwen3-MoE)
                 "n_expert", "n_expert_used", "expert_ff", "shared_ff", "shared_expert_gate", "moe_norm_topk",
                 # DeepSeek routing: sigmoid gates, gate scale, expert groups,
                 # selection bias, leading dense layers
                 "moe_sigmoid", "moe_route_scale", "moe_n_group", "moe_topk_group", "moe_selection_bias",
                 "moe_layer_start",
                 # Nemotron 3 latent MoE: experts in a moe_latent-wide space
                 "moe_latent",
                 # Llama 4: interleaved MoE layers, input-gated experts, NoPE layers with
                 # attention temperature, chunked attention, L2 QK-norm
                 "moe_layer_step", "moe_gate_input", "moe_parallel_dense", "nope_interval", "attn_chunk", "qk_l2_norm",
                 "attn_temp_scale", "attn_temp_floor",
                 # Gemma 4: per-kind head geometry, K = V global layers, value norm,
                 # proportional partial RoPE, layer scalars, KV-sharing layers
                 "global_head_dim", "global_kv_heads", "global_k_eq_v", "global_rope_dim", "v_norm",
                 "layer_scalar", "kv_shared_layers", "shared_double_ff",
                 # per-layer embeddings (Gemma 4 E2B/E4B)
                 "ple_dim",
                 # hybrid layer schedules and the Mamba-2 mixer (Nemotron-H, Mamba-2)
                 "layer_mixers", "layer_ffns", "ffn_relu2", "ssm_heads", "ssm_head_dim", "ssm_state",
                 "ssm_groups", "ssm_conv", "ssm_norm_groups", "ssm_conv_bias", "attn_out_gate",
                 # the Mamba-1 mixer (Jamba, Mamba, FalconMamba)
                 "ssm_dt_rank", "ssm_bcdt_norm", "ssm_bcdt_eps",
                 # Mamba-2 gated-norm placement (Falcon-H1: none, or before the gate)
                 "ssm_norm_mode",
                 # Kimi Delta Attention in the 'g' layers (Kimi Linear)
                 "ssm_kda",
                 # Granite µP scalars: embedding / residual multipliers, logit divisor
                 "embed_mult", "residual_mult", "logits_scaling",
                 # multi-head latent attention (DeepSeek-V2/V3)
                 "q_lora_rank", "kv_lora_rank", "qk_nope_dim", "qk_rope_dim", "v_head_dim",
                 # native MTP modules for from-scratch training and greedy verified decoding
                 "mtp_layers", "mtp_loss_weight",
                 # shared-weight recurrent block: layers [recur_start, +recur_layers) × recur_steps
                 "recur_start", "recur_layers", "recur_steps")


def _yarn_mscale(factor: float, mscale: float) -> float:
    """DeepSeek's YaRN magnitude correction (transformers' get_mscale)."""
    return 1.0 if factor <= 1.0 or not mscale else 0.1 * mscale * math.log(factor) + 1.0


def _periodic(flags, n_layer: int, what: str) -> int:
    """The period k with flags[l] == ((l+1) % k == 0) for every layer (0 = none set)."""
    marked = [i for i in range(n_layer) if flags[i]]
    if not marked:
        return 0
    k = marked[0] + 1
    if marked != [i for i in range(n_layer) if (i + 1) % k == 0]:
        raise ValueError(f"this {what} layout is not supported (needs every k-th layer)")
    return k


def _llama4_options(cfg: dict, opts: dict) -> None:
    """Llama 4 text model: interleaved dense / MoE layers with input-gated sigmoid
    experts and a shared expert, NoPE layers with attention temperature, chunked
    attention on the RoPE layers, unweighted QK-norm."""
    n_layer = opts["n_layer"]
    opts["d_ff"] = int(cfg.get("intermediate_size_mlp") or cfg["intermediate_size"])
    step = int(cfg.get("interleave_moe_layer_step") or 1)
    moe_layers = cfg.get("moe_layers")
    if moe_layers is None:
        moe_layers = list(range(step - 1, n_layer, step))
    n_expert = int(cfg.get("num_local_experts") or 0)
    if moe_layers and n_expert:
        ff = int(cfg["intermediate_size"])
        opts.update(n_expert=n_expert, n_expert_used=int(cfg["num_experts_per_tok"]), expert_ff=ff, shared_ff=ff,
                    moe_sigmoid=True, moe_norm_topk=False, moe_gate_input=True,
                    moe_layer_step=_periodic([i in moe_layers for i in range(n_layer)], n_layer, "MoE layer"))
    interval = int(cfg.get("no_rope_layer_interval") or 4)
    rope_flags = cfg.get("no_rope_layers") or [int((i + 1) % interval != 0) for i in range(n_layer)]
    nope = _periodic([not f for f in rope_flags], n_layer, "NoPE layer")
    if nope:
        opts["nope_interval"] = nope
    types = cfg.get("layer_types") or ["chunked_attention" if f else "full_attention" for f in rope_flags]
    chunk = int(cfg.get("attention_chunk_size") or 0)
    if [t == "chunked_attention" for t in types] != [bool(f) for f in rope_flags] and chunk:
        raise ValueError("Llama 4 layouts whose chunked layers differ from the RoPE layers are not supported")
    if chunk:
        opts["attn_chunk"] = chunk
    if cfg.get("use_qk_norm", True):
        opts["qk_l2_norm"] = True
    if nope and cfg.get("attn_temperature_tuning", True):
        opts.update(attn_temp_scale=float(cfg.get("attn_scale", 0.1)),
                    attn_temp_floor=float(cfg.get("floor_scale", 8192)))


def _deepseek_options(cfg: dict, opts: dict) -> None:
    """DeepSeek-V2/V3: multi-head latent attention plus routed/shared experts."""
    mtp_layers = int(cfg.get("num_nextn_predict_layers") or 0)
    if mtp_layers < 0:
        raise ValueError("DeepSeek num_nextn_predict_layers must be non-negative")
    opts["mtp_layers"] = mtp_layers
    if cfg.get("rope_interleave") is False:
        raise ValueError("DeepSeek checkpoints with rope_interleave = false are not supported")
    if int(cfg.get("moe_layer_freq", 1)) != 1:
        raise ValueError("DeepSeek checkpoints with moe_layer_freq != 1 are not supported")
    if cfg.get("attention_bias"):
        raise ValueError("DeepSeek latent attention with projection biases is not supported")
    nope, rope_d = int(cfg["qk_nope_head_dim"]), int(cfg["qk_rope_head_dim"])
    opts.update(n_kv_head=opts["n_head"], attn_bias=False,
                q_lora_rank=int(cfg.get("q_lora_rank") or 0), kv_lora_rank=int(cfg["kv_lora_rank"]),
                qk_nope_dim=nope, qk_rope_dim=rope_d, v_head_dim=int(cfg["v_head_dim"]))
    n_expert = int(cfg.get("n_routed_experts") or 0)
    if n_expert:
        moe_ff = int(cfg["moe_intermediate_size"])
        opts.update(n_expert=n_expert, n_expert_used=int(cfg["num_experts_per_tok"]), expert_ff=moe_ff,
                    shared_ff=int(cfg.get("n_shared_experts") or 0) * moe_ff,
                    moe_layer_start=int(cfg.get("first_k_dense_replace") or 0),
                    moe_route_scale=float(cfg.get("routed_scaling_factor") or 1.0))
        method = cfg.get("topk_method") or ("noaux_tc" if cfg["model_type"] == "deepseek_v3" else "greedy")
        if method == "noaux_tc":                   # V3: sigmoid scores, bias-corrected selection
            if (cfg.get("scoring_func") or "sigmoid") != "sigmoid":
                raise ValueError("noaux_tc routing requires sigmoid scoring")
            opts.update(moe_sigmoid=True, moe_selection_bias=True,
                        moe_norm_topk=bool(cfg.get("norm_topk_prob", True)))
        elif method in ("greedy", "group_limited_greedy"):
            if (cfg.get("scoring_func") or "softmax") != "softmax":
                raise ValueError(f"{method} routing requires softmax scoring")
            # transformers' DeepSeek-V2 never renormalizes the selected gates.
            opts["moe_norm_topk"] = False
        else:
            raise ValueError(f"DeepSeek topk_method '{method}' is not supported")
        if method != "greedy":
            opts.update(moe_n_group=int(cfg.get("n_group") or 1), moe_topk_group=int(cfg.get("topk_group") or 1))
    # Attention scale: qk_head_dim^-0.5, times mscale(factor, mscale_all_dim)^2 under YaRN.
    scale = float(nope + rope_d) ** -0.5
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    if (rope.get("rope_type") or rope.get("type")) == "yarn":
        factor = float(rope["factor"])
        scale *= _yarn_mscale(factor, float(rope.get("mscale_all_dim") or 0.0)) ** 2
    opts["attn_scale"] = scale


def hf_config_options(cfg: dict) -> dict:
    """Map a Hugging Face ``config.json`` (Llama, Mistral, Mixtral, Qwen2/3,
    Qwen2-MoE/Qwen3-MoE, Qwen3-Next, Qwen3.5, DeepSeek-V2/V3, Llama 4, Phi-3, Gemma 1/2/3/4,
    Mamba, FalconMamba, Mamba-2, Jamba, Nemotron-H, Granite 3.x dense/MoE, Granite-4
    hybrid, Bamba, Falcon-H1, Kimi Linear) to :class:`LanguageModel` keyword
    arguments. Raises ValueError for variants the engine does not implement
    (rather than building a wrong model)."""
    if "text_config" in cfg:                          # multimodal Gemma 3/4: the language model
        text_default = "gemma4_text" if cfg.get("model_type") == "gemma4" else "gemma3_text"
        cfg = dict(cfg["text_config"], model_type=cfg["text_config"].get("model_type", text_default))
    mt = cfg.get("model_type", "llama")
    if mt in ("nemotron_h", "mamba2"):
        return _hybrid_options(cfg, mt)
    if mt in ("jamba", "mamba", "falcon_mamba"):
        return _mamba1_options(cfg, mt)
    if mt in _GRANITE_TYPES:
        return _granite_options(cfg, mt)
    if mt == "falcon_h1":
        return _falcon_h1_options(cfg)
    if mt == "kimi_linear":
        return _kimi_linear_options(cfg)
    family = {"gemma": "gemma", "gemma2": "gemma2", "gemma3": "gemma3", "gemma3_text": "gemma3",
              "gemma4_text": "gemma4",
              "llama": "llama", "mistral": "llama", "qwen2": "qwen2", "qwen3": "qwen3",
              "phi3": "phi3", "mixtral": "mixtral", "qwen2_moe": "qwen2moe", "qwen3_moe": "qwen3moe",
              "deepseek_v2": "deepseek", "deepseek_v3": "deepseek", "llama4_text": "llama4",
              "qwen3_next": "qwen3next", "qwen3_5_text": "qwen3next", "qwen3_5_moe_text": "qwen3next"}.get(mt)
    if family is None:
        raise ValueError(f"model_type '{mt}' is not supported")
    n_head = int(cfg["num_attention_heads"])
    opts = dict(vocab=int(cfg["vocab_size"]), n_layer=int(cfg["num_hidden_layers"]),
                d_model=int(cfg["hidden_size"]), n_head=n_head,
                n_kv_head=int(cfg.get("num_key_value_heads") or n_head),
                d_ff=int(cfg.get("intermediate_size") or 0),
                max_seq=int(min(cfg.get("max_position_embeddings") or 2048, 8192)),
                tie_embeddings=bool(cfg.get("tie_word_embeddings", family.startswith("gemma"))),
                attn_bias=bool(cfg.get("attention_bias", cfg.get("qkv_bias", family in ("qwen2", "qwen2moe")))),
                norm_eps=float(cfg.get("rms_norm_eps", 1e-6)))
    if family in ("qwen3", "qwen3moe"):
        opts["qk_norm"] = True
    if family == "deepseek":
        _deepseek_options(cfg, opts)
    if family == "llama4":
        _llama4_options(cfg, opts)
    if family == "qwen3next":
        _qwen3next_options(cfg, opts, mt)
    # Hub configs name the expert count num_local_experts (Mixtral) or num_experts
    # (Qwen); newer transformers write num_local_experts for both.
    n_expert = cfg.get("num_local_experts") or cfg.get("num_experts")
    if family == "mixtral":
        opts.update(n_expert=int(n_expert), n_expert_used=int(cfg["num_experts_per_tok"]))
    elif family in ("qwen2moe", "qwen3moe"):
        if int(cfg.get("decoder_sparse_step", 1)) != 1 or cfg.get("mlp_only_layers"):
            raise ValueError("MoE checkpoints with dense layers (decoder_sparse_step / mlp_only_layers) are not supported")
        opts.update(n_expert=int(n_expert), n_expert_used=int(cfg["num_experts_per_tok"]),
                    expert_ff=int(cfg["moe_intermediate_size"]),
                    moe_norm_topk=bool(cfg.get("norm_topk_prob", family == "qwen3moe")))
        shared = int(cfg.get("shared_expert_intermediate_size") or 0)
        if shared:
            opts.update(shared_ff=shared, shared_expert_gate=True)
    rope = cfg.get("rope_parameters") or {}
    if not rope and cfg.get("rope_scaling"):          # transformers 4.x form
        rope = dict(cfg["rope_scaling"], rope_theta=cfg.get("rope_theta", 10000.0))
    def theta(params, default):
        return float(params.get("rope_theta", cfg.get("rope_theta", default)))
    def linear(params):
        kind = params.get("rope_type", params.get("type", "default"))
        if kind == "linear":
            return float(params["factor"])
        if kind not in ("default", None):
            raise ValueError(f"RoPE scaling '{kind}' is not supported for this model family")
        return 0.0
    if not family.startswith("gemma"):
        opts["rope_theta"] = theta(rope, 10000.0)
        if family != "deepseek":           # latent attention sizes its heads itself
            head_dim = int(cfg.get("head_dim") or opts["d_model"] // n_head)
            if head_dim * n_head != opts["d_model"]:
                opts["head_dim"] = head_dim
            partial = float(rope.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0)))
            if partial != 1.0:
                opts["rope_dim"] = int(head_dim * partial)
        kind = rope.get("rope_type", rope.get("type", "default")) or "default"
        orig = rope.get("original_max_position_embeddings", cfg.get("original_max_position_embeddings"))
        if kind in ("su", "longrope"):
            kind = "longrope"
            factor = rope.get("factor") or (cfg.get("max_position_embeddings", 0) / orig)
            opts.update(rope_long_factors=[float(x) for x in rope["long_factor"]],
                        rope_short_factors=[float(x) for x in rope["short_factor"]], rope_factor=float(factor))
        elif kind == "yarn":
            factor = rope.get("factor") or (cfg.get("max_position_embeddings", 0) / orig)
            if family == "deepseek":
                # The rotation's magnitude is mscale/mscale_all_dim; the mscale_all_dim
                # part sits in attn_scale (see _deepseek_options).
                opts["rope_attn_factor"] = _yarn_mscale(float(factor), float(rope.get("mscale") or 0.0)) / \
                    _yarn_mscale(float(factor), float(rope.get("mscale_all_dim") or 0.0))
            elif rope.get("mscale") and rope.get("mscale_all_dim") and rope.get("attention_factor") is None:
                raise ValueError("YaRN with mscale/mscale_all_dim is not supported")
            opts.update(rope_factor=float(factor), rope_beta_fast=float(rope.get("beta_fast") or 32),
                        rope_beta_slow=float(rope.get("beta_slow") or 1),
                        rope_truncate=bool(rope.get("truncate", True)))
            if rope.get("attention_factor") is not None:
                opts["rope_attn_factor"] = float(rope["attention_factor"])
        elif kind == "llama3":
            opts.update(rope_factor=float(rope["factor"]), rope_low_freq_factor=float(rope["low_freq_factor"]),
                        rope_high_freq_factor=float(rope["high_freq_factor"]))
        elif kind == "linear":
            opts["rope_factor"] = float(rope["factor"])
        elif kind != "default":
            raise ValueError(f"RoPE scaling '{kind}' is not supported")
        if kind != "default":
            opts["rope_type"] = kind
            if orig:
                opts["rope_original_ctx"] = int(orig)
        if cfg.get("sliding_window") and cfg.get("use_sliding_window", True):
            opts["sliding_window"] = int(cfg["sliding_window"])
        return opts
    act = cfg.get("hidden_activation") or cfg.get("hidden_act") or "gelu_pytorch_tanh"
    if not act.startswith("gelu"):
        raise ValueError(f"Gemma activation '{act}' is not supported")
    opts.update(head_dim=int(cfg.get("head_dim") or opts["d_model"] // n_head), gelu_ffn=True, embed_scale=True)
    if cfg.get("query_pre_attn_scalar"):
        opts["attn_scale"] = float(cfg["query_pre_attn_scalar"]) ** -0.5
    if cfg.get("attn_logit_softcapping"):
        opts["attn_softcap"] = float(cfg["attn_logit_softcapping"])
    if cfg.get("final_logit_softcapping"):
        opts["final_softcap"] = float(cfg["final_logit_softcapping"])
    if family == "gemma":
        opts["rope_theta"] = theta(rope, 10000.0)
        return opts
    opts["sandwich_norm"] = True
    opts["qk_norm"] = family in ("gemma3", "gemma4")
    if family == "gemma4":
        _gemma4_options(cfg, opts)
    # Sliding/global layer layout: the engine's form is "layer l is global when
    # (l+1) % pattern == 0", which every released Gemma 2/3 uses.
    n_layer = opts["n_layer"]
    types = cfg.get("layer_types")
    pattern = cfg.get("sliding_window_pattern") or (2 if family == "gemma2" else 6)
    if types:
        globals_ = [i for i, t in enumerate(types) if t == "full_attention"]
        pattern = globals_[0] + 1 if globals_ else n_layer + 1
        if [i for i in range(n_layer) if (i + 1) % pattern == 0] != globals_:
            raise ValueError("this sliding/global layer layout is not supported")
    window = int(cfg.get("sliding_window") or 0)
    if window and pattern != 1:
        opts.update(sliding_window=window, sliding_pattern=int(pattern))
    if family == "gemma2":
        opts["rope_theta"] = theta(rope, 10000.0)
        return opts
    if family == "gemma4":
        full, local = rope.get("full_attention", {}), rope.get("sliding_attention", {})
        opts["rope_theta"] = theta(full, 1000000.0)
        opts["rope_local_base"] = theta(local, 10000.0)
        if local.get("rope_type", "default") != "default":
            raise ValueError(f"Gemma 4 sliding-layer RoPE '{local.get('rope_type')}' is not supported")
        kind = full.get("rope_type", "default")
        if kind not in ("default", "proportional"):
            raise ValueError(f"Gemma 4 global-layer RoPE '{kind}' is not supported")
        ghd = opts.get("global_head_dim", opts["head_dim"])
        if kind == "proportional":
            # Frequencies of a full-head rotation; only the first partial·head_dim/2 pairs turn.
            opts["global_rope_dim"] = 2 * int(float(full.get("partial_rotary_factor", 1.0)) * ghd // 2)
        elif float(full.get("partial_rotary_factor", 1.0)) != 1.0:
            raise ValueError("Gemma 4 partial rotary needs proportional RoPE")
        if float(full.get("factor", 1.0)) != 1.0:
            opts["rope_linear_factor"] = float(full["factor"])
        return opts
    full = rope.get("full_attention", rope) if rope else {"rope_type": (cfg.get("rope_scaling") or {}).get(
        "rope_type", "default"), "factor": (cfg.get("rope_scaling") or {}).get("factor", 1.0)}
    local = rope.get("sliding_attention", {}) if rope else {}
    opts["rope_theta"] = theta(full, 1000000.0)
    opts["rope_local_base"] = float(local.get("rope_theta", cfg.get("rope_local_base_freq", 10000.0)))
    if linear(full):
        opts["rope_linear_factor"] = linear(full)
    return opts


def _qwen3next_options(cfg: dict, opts: dict, mt: str) -> None:
    """Qwen3-Next and Qwen3.5 (text): Gated DeltaNet layers between gated
    attention layers (QK-norm, partial rotary), dense or MoE FFNs with a gated
    shared expert."""
    def need(cond, what):
        if not cond:
            raise ValueError(f"{mt}: {what} is not supported")
    n_layer = opts["n_layer"]
    types = cfg.get("layer_types")
    if not types:
        interval = int(cfg.get("full_attention_interval", 4))
        types = ["full_attention" if (l + 1) % interval == 0 else "linear_attention" for l in range(n_layer)]
    need(len(types) == n_layer and set(types) <= {"full_attention", "linear_attention"}, f"layer types {sorted(set(types))}")
    need(cfg.get("hidden_act", "silu") == "silu", f"activation '{cfg.get('hidden_act')}'")
    mtp_count = cfg.get("num_nextn_predict_layers", cfg.get("mtp_num_hidden_layers", 0)) or 0
    try:
        mtp_count = int(mtp_count)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{mt}: num_nextn_predict_layers must be a non-negative integer") from exc
    if mtp_count < 0:
        raise ValueError(f"{mt}: num_nextn_predict_layers must be a non-negative integer")
    opts["mtp_layers"] = mtp_count
    opts.update(qk_norm=True, attn_out_gate=True,
                layer_mixers="".join("a" if t == "full_attention" else "g" for t in types),
                ssm_heads=int(cfg["linear_num_value_heads"]), ssm_head_dim=int(cfg["linear_value_head_dim"]),
                ssm_state=int(cfg["linear_key_head_dim"]), ssm_groups=int(cfg["linear_num_key_heads"]),
                ssm_conv=int(cfg.get("linear_conv_kernel_dim", 4)), ssm_conv_bias=False)
    n_expert = int(cfg.get("num_experts") or 0)
    if n_expert:
        step = int(cfg.get("decoder_sparse_step", 1))
        dense = set(cfg.get("mlp_only_layers") or [])
        opts["layer_ffns"] = "".join("e" if l not in dense and (l + 1) % step == 0 else "f" for l in range(n_layer))
        opts.update(n_expert=n_expert, n_expert_used=int(cfg["num_experts_per_tok"]),
                    expert_ff=int(cfg["moe_intermediate_size"]), moe_norm_topk=bool(cfg.get("norm_topk_prob", True)))
        need("f" not in opts["layer_ffns"] or opts["d_ff"] > 0, "dense layers without intermediate_size")
        shared = int(cfg.get("shared_expert_intermediate_size") or 0)
        if shared:
            opts.update(shared_ff=shared, shared_expert_gate=True)
    else:
        opts["layer_ffns"] = "f" * n_layer


def _safetensors_mtp_layers(model_dir: str) -> int:
    """Count indexed MTP decoder blocks from safetensors tensor names."""
    import json
    import struct

    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as f:
            index = json.load(f)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError("safetensors index has no object-valued weight_map")
        names = weight_map.keys()
    else:
        tensor_path = os.path.join(model_dir, "model.safetensors")
        with open(tensor_path, "rb") as f:
            raw_length = f.read(8)
            if len(raw_length) != 8:
                raise ValueError("truncated model.safetensors header")
            header_length = struct.unpack("<Q", raw_length)[0]
            if header_length <= 0 or header_length > 256 * 1024 * 1024:
                raise ValueError("invalid model.safetensors header length")
            header = json.loads(f.read(header_length))
        names = header.keys()

    indices = set()
    for name in names:
        parts = name.split(".")
        for i in range(len(parts) - 2):
            if parts[i] == "mtp" and parts[i + 1] == "layers" and parts[i + 2].isdigit():
                indices.add(int(parts[i + 2]))
                break
    if not indices:
        return 0
    count = max(indices) + 1
    if indices != set(range(count)):
        raise ValueError("safetensors MTP layer indices are not contiguous from zero")
    return count


_NEMOTRON_PATTERN = {"M": "mamba", "*": "attention", "-": "mlp", "E": "moe"}


def _falcon_h1_options(cfg: dict) -> dict:
    """Falcon-H1: every layer runs attention and a Mamba-2 mixer side by side on the
    same normalized input ('h' layers), then a dense SwiGLU FFN. The per-layer µP
    multipliers are folded into the weights by the loader (from config.json); the
    embedding and lm_head multipliers map to embed_mult / logits_scaling."""
    def need(cond, what):
        if not cond:
            raise ValueError(f"falcon_h1: {what} is not supported")
    def num(v):                                       # transformers v5 writes inf as {"__float__": "Infinity"}
        return float(v["__float__"]) if isinstance(v, dict) else float(v)
    need(cfg.get("hidden_act", "silu") == "silu", f"activation '{cfg.get('hidden_act')}'")
    for b in ("attention_bias", "mlp_bias", "projectors_bias", "mamba_proj_bias"):
        need(not cfg.get(b, False), f"{b}")
    limit = cfg.get("time_step_limit") or [0.0, float("inf")]
    need(num(limit[0]) <= 0.0 and num(limit[1]) == float("inf"), "a time_step_limit clamp")
    d_model, n_layer, n_head = int(cfg["hidden_size"]), int(cfg["num_hidden_layers"]), int(cfg["num_attention_heads"])
    head_dim = int(cfg.get("head_dim") or d_model // n_head)
    inner = int(cfg.get("mamba_d_ssm") or int(cfg.get("mamba_expand", 2)) * d_model)
    heads = int(cfg.get("mamba_n_heads", 128))
    hd = cfg.get("mamba_d_head", "auto")
    hd = inner // heads if hd in (None, "auto") else int(hd)
    need(heads * hd == inner, "mamba_n_heads·mamba_d_head != mamba_d_ssm")
    groups = int(cfg.get("mamba_n_groups", 1))
    need(heads % groups == 0, "mamba_n_heads not divisible by mamba_n_groups")
    lm_head = float(cfg.get("lm_head_multiplier", 1.0))
    need(lm_head > 0.0, "a non-positive lm_head_multiplier")
    rope = cfg.get("rope_parameters") or {}
    if not rope and cfg.get("rope_scaling"):
        rope = dict(cfg["rope_scaling"])
    kind = rope.get("rope_type", rope.get("type", "default")) or "default"
    need(kind == "default", f"RoPE scaling '{kind}'")
    opts = dict(vocab=int(cfg["vocab_size"]), n_layer=n_layer, d_model=d_model, n_head=n_head,
                n_kv_head=int(cfg.get("num_key_value_heads") or n_head), d_ff=int(cfg["intermediate_size"]),
                max_seq=int(min(cfg.get("max_position_embeddings") or 2048, 8192)),
                tie_embeddings=bool(cfg.get("tie_word_embeddings", False)),
                norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
                rope_theta=float(rope.get("rope_theta", cfg.get("rope_theta", 10000.0))),
                layer_mixers="h" * n_layer, layer_ffns="f" * n_layer,
                ssm_heads=heads, ssm_head_dim=hd, ssm_state=int(cfg.get("mamba_d_state", 256)), ssm_groups=groups,
                ssm_norm_groups=groups, ssm_conv=int(cfg.get("mamba_d_conv", 4)),
                ssm_conv_bias=bool(cfg.get("mamba_conv_bias", True)),
                ssm_norm_mode=(2 if cfg.get("mamba_norm_before_gate", True) else 0) if cfg.get("mamba_rms_norm") else 1,
                embed_mult=float(cfg.get("embedding_multiplier", 1.0)), logits_scaling=1.0 / lm_head)
    if head_dim * n_head != d_model:
        opts["head_dim"] = head_dim
    return opts


def _kimi_linear_options(cfg: dict) -> dict:
    """Kimi Linear: Kimi Delta Attention layers ('g' with ssm_kda — per-channel
    decay, low-rank gates) between latent attention layers without RoPE, a dense
    first block and DeepSeek-V3-style grouped sigmoid/softmax routing with a shared
    expert. Expert selection adds e_score_correction_bias; the gate weights are the
    unbiased scores (vLLM / llama.cpp)."""
    def need(cond, what):
        if not cond:
            raise ValueError(f"kimi_linear: {what} is not supported")
    n_layer, d_model = int(cfg["num_hidden_layers"]), int(cfg["hidden_size"])
    n_head = int(cfg["num_attention_heads"])
    lin = cfg.get("linear_attn_config") or {}
    kda = set(int(i) for i in lin.get("kda_layers") or [])
    full = set(int(i) for i in lin.get("full_attn_layers") or [])
    need(kda and kda | full == set(range(1, n_layer + 1)) and not kda & full,
         "a layer list that does not split the layers into kda_layers and full_attn_layers")
    need(cfg.get("hidden_act", "silu") == "silu", f"activation '{cfg.get('hidden_act')}'")
    need(int(cfg.get("num_nextn_predict_layers") or 0) == 0, "multi-token-prediction layers")
    need(int(cfg.get("num_key_value_heads") or n_head) == n_head, "grouped-query latent attention")
    if full:
        need(cfg.get("mla_use_nope") is True, "latent attention with RoPE (mla_use_nope = false)")
        need(cfg.get("kv_lora_rank"), "full attention without kv_lora_rank")
    hd = int(lin["head_dim"])
    heads = int(lin["num_heads"])
    opts = dict(vocab=int(cfg["vocab_size"]), n_layer=n_layer, d_model=d_model, n_head=n_head, n_kv_head=n_head,
                d_ff=int(cfg["intermediate_size"]), max_seq=int(min(cfg.get("model_max_length") or
                                                                    cfg.get("max_position_embeddings") or 2048, 8192)),
                tie_embeddings=bool(cfg.get("tie_word_embeddings", False)),
                norm_eps=float(cfg.get("rms_norm_eps", 1e-6)), rope_theta=float(cfg.get("rope_theta", 10000.0)),
                layer_mixers="".join("g" if l + 1 in kda else "a" for l in range(n_layer)),
                ssm_kda=True, ssm_heads=heads, ssm_head_dim=hd, ssm_state=hd, ssm_groups=heads,
                ssm_conv=int(lin.get("short_conv_kernel_size", 4)), ssm_conv_bias=False)
    if full:
        opts.update(q_lora_rank=int(cfg.get("q_lora_rank") or 0), kv_lora_rank=int(cfg["kv_lora_rank"]),
                    qk_nope_dim=int(cfg["qk_nope_head_dim"]), qk_rope_dim=int(cfg["qk_rope_head_dim"]),
                    v_head_dim=int(cfg["v_head_dim"]), nope_interval=1)
    else:                                             # no attention layer: placeholder head geometry
        opts.update(n_head=1, n_kv_head=1)
        if d_model % 2:
            opts["head_dim"] = 2
    n_expert = int(cfg.get("num_experts") or 0)
    if n_expert:
        first = int(cfg.get("first_k_dense_replace") or 0)
        freq = int(cfg.get("moe_layer_freq") or 1)
        moe_ff = int(cfg["moe_intermediate_size"])
        shared = int(cfg.get("num_shared_experts") or 0)
        need(shared > 0, "a zero-width shared expert (num_shared_experts = 0)")
        act = cfg.get("moe_router_activation_func", "sigmoid")
        need(act in ("sigmoid", "softmax"), f"router activation '{act}'")
        groups = int(cfg.get("num_expert_group") or 1) if cfg.get("use_grouped_topk", True) else 1
        # Kimi ranks expert groups by their top-2 score sum; the engine does that for
        # sigmoid routing and ranks softmax groups by their best expert.
        need(groups == 1 or act == "sigmoid", "grouped softmax routing")
        opts.update(layer_ffns="".join("e" if l >= first and l % freq == 0 else "f" for l in range(n_layer)),
                    n_expert=n_expert, n_expert_used=int(cfg["num_experts_per_token"]), expert_ff=moe_ff,
                    shared_ff=shared * moe_ff, moe_sigmoid=act == "sigmoid", moe_selection_bias=True,
                    moe_norm_topk=bool(cfg.get("moe_renormalize", True)),
                    moe_route_scale=float(cfg.get("routed_scaling_factor") or 1.0))
        if groups > 1:
            opts.update(moe_n_group=groups, moe_topk_group=int(cfg.get("topk_group") or 1))
    else:
        opts["layer_ffns"] = "f" * n_layer
    return opts


_GRANITE_TYPES = ("granite", "granitemoe", "granitemoeshared", "granitemoehybrid", "bamba")


def _granite_options(cfg: dict, mt: str) -> dict:
    """IBM Granite family: Granite 3.x dense and MoE (softmax over the top-k logits,
    optional shared MLP), Granite-4 hybrids (Mamba-2 and attention layers, NoPE or
    RoPE, MoE or a dense shared MLP) and Bamba (Mamba-2 and RoPE attention, dense
    MLP). Granite models scale the embeddings, the residual branches, the attention
    logits and the output logits (the µP multipliers)."""
    def need(cond, what):
        if not cond:
            raise ValueError(f"{mt}: {what} is not supported")
    def num(v):                                       # transformers v5 writes inf as {"__float__": "Infinity"}
        return float(v["__float__"]) if isinstance(v, dict) else float(v)
    d_model, n_layer = int(cfg["hidden_size"]), int(cfg["num_hidden_layers"])
    n_head = int(cfg["num_attention_heads"])
    need(cfg.get("hidden_act", "silu") == "silu", f"activation '{cfg.get('hidden_act')}'")
    need(not cfg.get("attention_bias", False), "attention bias")
    need(not cfg.get("mlp_bias", False), "MLP bias")
    need(d_model % n_head == 0, "hidden_size not divisible by num_attention_heads")
    opts = dict(vocab=int(cfg["vocab_size"]), n_layer=n_layer, d_model=d_model, n_head=n_head,
                n_kv_head=int(cfg.get("num_key_value_heads") or n_head),
                max_seq=int(min(cfg.get("max_position_embeddings") or 2048, 8192)),
                tie_embeddings=bool(cfg.get("tie_word_embeddings", mt != "bamba")),
                norm_eps=float(cfg.get("rms_norm_eps", 1e-6)))
    if mt != "bamba":
        opts.update(embed_mult=float(cfg.get("embedding_multiplier", 1.0)),
                    residual_mult=float(cfg.get("residual_multiplier", 1.0)),
                    attn_scale=float(cfg.get("attention_multiplier", 1.0)),
                    logits_scaling=float(cfg.get("logits_scaling", 1.0)))
    rope = cfg.get("rope_parameters") or {}
    if not rope and cfg.get("rope_scaling"):          # transformers 4.x form
        rope = dict(cfg["rope_scaling"])
    kind = rope.get("rope_type", rope.get("type", "default")) or "default"
    need(kind == "default", f"RoPE scaling '{kind}'")
    opts["rope_theta"] = float(rope.get("rope_theta", cfg.get("rope_theta", 10000.0)))
    if mt == "bamba" and cfg.get("attn_rotary_emb"):
        # The released Bamba checkpoints rotate attn_rotary_emb dims of each head
        # (llama.cpp follows this field; transformers 5 rotates the whole head).
        rd = int(cfg["attn_rotary_emb"])
        if rd != d_model // n_head:
            opts["rope_dim"] = rd
    if cfg.get("position_embedding_type", "rope") == "nope":
        opts["nope_interval"] = 1
    else:
        need(cfg.get("position_embedding_type", "rope") == "rope",
             f"position_embedding_type '{cfg.get('position_embedding_type')}'")
    n_expert = int(cfg.get("num_local_experts") or 0)
    shared = int(cfg.get("shared_intermediate_size") or 0) if mt != "granitemoe" else 0
    if mt in ("granite", "bamba"):
        opts["d_ff"] = int(cfg["intermediate_size"])
    elif n_expert > 0:
        opts.update(n_expert=n_expert, n_expert_used=int(cfg["num_experts_per_tok"]),
                    expert_ff=int(cfg["intermediate_size"]), moe_norm_topk=True)
        if shared:
            opts["shared_ff"] = shared
    else:                                             # Granite-4 without experts: the shared MLP is the FFN
        need(mt == "granitemoehybrid" and shared > 0, "a MoE config without experts")
        opts["d_ff"] = shared
    if mt in ("granitemoehybrid", "bamba"):
        if mt == "bamba":
            attn = set(int(i) for i in (cfg.get("attn_layer_indices") or []))
            types = ["attention" if l in attn else "mamba" for l in range(n_layer)]
        else:
            types = cfg.get("layer_types") or cfg.get("layers_block_type") or ["attention"] * n_layer
        need(len(types) == n_layer and all(t in ("mamba", "attention") for t in types),
             f"layer types {sorted(set(types))}")
        need(not cfg.get("mamba_proj_bias", False), "Mamba projection bias (mamba_proj_bias)")
        limit = cfg.get("time_step_limit") or [0.0, float("inf")]
        need(num(limit[0]) <= 0.0 and num(limit[1]) == float("inf"), "a time_step_limit clamp")
        if "mamba" in types:
            inner = int(cfg.get("mamba_expand", 2)) * d_model
            heads = int(cfg.get("mamba_n_heads", 128))
            hd = cfg.get("mamba_d_head", "auto")
            hd = inner // heads if hd in (None, "auto") else int(hd)
            need(heads * hd == inner, "mamba_n_heads·mamba_d_head != mamba_expand·hidden_size")
            groups = int(cfg.get("mamba_n_groups", 1))
            opts.update(layer_mixers="".join("m" if t == "mamba" else "a" for t in types),
                        layer_ffns=("e" if n_expert > 0 else "f") * n_layer,
                        ssm_heads=heads, ssm_head_dim=hd, ssm_state=int(cfg.get("mamba_d_state", 256)),
                        ssm_groups=groups, ssm_norm_groups=groups, ssm_conv=int(cfg.get("mamba_d_conv", 4)),
                        ssm_conv_bias=bool(cfg.get("mamba_conv_bias", True)))
    return opts


def _mamba1_options(cfg: dict, mt: str) -> dict:
    """Mamba-1 models: Jamba (Mamba-1 and RoPE-free attention layers, each with a
    dense SwiGLU or a softmax MoE FFN), Mamba and FalconMamba (every layer a
    Mamba-1 mixer, no FFN; FalconMamba RMS-normalizes dt, B and C)."""
    def need(cond, what):
        if not cond:
            raise ValueError(f"{mt}: {what} is not supported")
    d_model = int(cfg["hidden_size"])
    def rank(v):
        return math.ceil(d_model / 16) if v in (None, "auto") else int(v)
    if mt == "jamba":
        n_layer, n_head = int(cfg["num_hidden_layers"]), int(cfg["num_attention_heads"])
        need(cfg.get("hidden_act", "silu") == "silu", f"activation '{cfg.get('hidden_act')}'")
        need(not cfg.get("mamba_proj_bias", False), "Mamba projection bias (mamba_proj_bias)")
        need(d_model % n_head == 0, "hidden_size not divisible by num_attention_heads")
        ap, ao = int(cfg.get("attn_layer_period", 8)), int(cfg.get("attn_layer_offset", 4))
        ep, eo = int(cfg.get("expert_layer_period", 2)), int(cfg.get("expert_layer_offset", 1))
        n_expert = int(cfg.get("num_experts") or 1)
        moe = [n_expert > 1 and l % ep == eo for l in range(n_layer)]
        inner = int(cfg.get("mamba_expand", 2)) * d_model
        opts = dict(vocab=int(cfg["vocab_size"]), n_layer=n_layer, d_model=d_model, n_head=n_head,
                    n_kv_head=int(cfg.get("num_key_value_heads") or n_head), d_ff=int(cfg["intermediate_size"]),
                    max_seq=int(min(cfg.get("max_position_embeddings") or 2048, 8192)),
                    tie_embeddings=bool(cfg.get("tie_word_embeddings", False)),
                    norm_eps=float(cfg.get("rms_norm_eps", 1e-6)), nope_interval=1,
                    layer_mixers="".join("a" if l % ap == ao else "s" for l in range(n_layer)),
                    layer_ffns="".join("e" if m else "f" for m in moe),
                    ssm_heads=inner, ssm_head_dim=1, ssm_state=int(cfg.get("mamba_d_state", 16)),
                    ssm_conv=int(cfg.get("mamba_d_conv", 4)), ssm_conv_bias=bool(cfg.get("mamba_conv_bias", True)),
                    ssm_dt_rank=rank(cfg.get("mamba_dt_rank")), ssm_bcdt_norm=1)
        if any(moe):
            opts.update(n_expert=n_expert, n_expert_used=int(cfg["num_experts_per_tok"]),
                        expert_ff=int(cfg["intermediate_size"]), moe_norm_topk=False)
        return opts
    n_layer = int(cfg["num_hidden_layers"])
    need(cfg.get("hidden_act", "silu") == "silu", f"activation '{cfg.get('hidden_act')}'")
    need(not cfg.get("use_bias", False), "projection bias (use_bias)")
    eps = float(cfg.get("layer_norm_epsilon", 1e-5))
    opts = dict(vocab=int(cfg["vocab_size"]), n_layer=n_layer, d_model=d_model, n_head=1,
                max_seq=int(min(cfg.get("max_position_embeddings") or 2048, 8192)),
                tie_embeddings=bool(cfg.get("tie_word_embeddings", True)), norm_eps=eps,
                layer_mixers="s" * n_layer, layer_ffns="-" * n_layer,
                ssm_heads=int(cfg.get("intermediate_size") or int(cfg.get("expand", 2)) * d_model), ssm_head_dim=1,
                ssm_state=int(cfg.get("state_size", 16)), ssm_conv=int(cfg.get("conv_kernel", 4)),
                ssm_conv_bias=bool(cfg.get("use_conv_bias", True)), ssm_dt_rank=rank(cfg.get("time_step_rank")))
    if mt == "falcon_mamba":
        opts.update(ssm_bcdt_norm=2, ssm_bcdt_eps=float(cfg.get("mixer_rms_eps", 1e-6)))
    if d_model % 2:
        opts["head_dim"] = 2
    return opts


def _hybrid_options(cfg: dict, mt: str) -> dict:
    """Nemotron-H (Mamba-2, attention without RoPE, relu² MLP and MoE blocks) and
    pure Mamba-2: each block becomes one engine layer with a mixer or an FFN."""
    def need(cond, what):
        if not cond:
            raise ValueError(f"{mt}: {what} is not supported")
    def num(v):                                       # transformers v5 writes inf as {"__float__": "Infinity"}
        return float(v["__float__"]) if isinstance(v, dict) else float(v)
    limit = cfg.get("time_step_limit") or [0.0, float("inf")]
    need(num(limit[0]) <= 0.0 and num(limit[1]) == float("inf"), "a time_step_limit clamp")
    need(not cfg.get("use_bias", False), "projection bias (use_bias)")
    d_model = int(cfg["hidden_size"])
    if mt == "mamba2":
        n_layer = int(cfg["num_hidden_layers"])
        heads, head_dim = int(cfg["num_heads"]), int(cfg.get("head_dim", 64))
        need(heads * head_dim == int(cfg.get("expand", 2)) * d_model, "num_heads·head_dim != expand·hidden_size")
        need(cfg.get("hidden_act", "silu") == "silu", f"activation '{cfg.get('hidden_act')}'")
        need(cfg.get("rms_norm", True), "a non-RMS gated norm")
        groups = int(cfg.get("n_groups", 1))
        opts = dict(vocab=int(cfg["vocab_size"]), n_layer=n_layer, d_model=d_model, n_head=1,
                    max_seq=int(min(cfg.get("max_position_embeddings") or 2048, 8192)),
                    tie_embeddings=bool(cfg.get("tie_word_embeddings", True)),
                    norm_eps=float(cfg.get("layer_norm_epsilon", 1e-5)),
                    layer_mixers="m" * n_layer, layer_ffns="-" * n_layer, ssm_heads=heads, ssm_head_dim=head_dim,
                    ssm_state=int(cfg.get("state_size", 128)), ssm_groups=groups, ssm_norm_groups=groups,
                    ssm_conv=int(cfg.get("conv_kernel", 4)), ssm_conv_bias=bool(cfg.get("use_conv_bias", True)))
        if d_model % 2:
            opts["head_dim"] = 2
        return opts
    types = cfg.get("layers_block_type") or cfg.get("layer_types")
    if not types and cfg.get("hybrid_override_pattern"):
        need(all(ch in _NEMOTRON_PATTERN for ch in cfg["hybrid_override_pattern"]), "this hybrid_override_pattern")
        types = [_NEMOTRON_PATTERN[ch] for ch in cfg["hybrid_override_pattern"]]
    need(bool(types), "a config without layers_block_type / hybrid_override_pattern")
    need(all(t in ("mamba", "attention", "mlp", "moe") for t in types), f"layer types {sorted(set(types))}")
    need(cfg.get("mlp_hidden_act", "relu2") == "relu2", f"MLP activation '{cfg.get('mlp_hidden_act')}'")
    need(cfg.get("mamba_hidden_act", "silu") == "silu", f"Mamba activation '{cfg.get('mamba_hidden_act')}'")
    need(not cfg.get("mlp_bias") and not cfg.get("attention_bias") and not cfg.get("mamba_proj_bias"), "biases")
    n_head = int(cfg["num_attention_heads"])
    groups = int(cfg.get("n_groups", cfg.get("mamba_n_groups", 8)))
    opts = dict(vocab=int(cfg["vocab_size"]), n_layer=len(types), d_model=d_model, n_head=n_head,
                n_kv_head=int(cfg.get("num_key_value_heads") or n_head), d_ff=int(cfg.get("intermediate_size", 0)),
                max_seq=int(min(cfg.get("max_position_embeddings") or 2048, 8192)),
                tie_embeddings=bool(cfg.get("tie_word_embeddings", False)),
                norm_eps=float(cfg.get("layer_norm_epsilon", 1e-5)),
                layer_mixers="".join({"mamba": "m", "attention": "a"}.get(t, "-") for t in types),
                layer_ffns="".join({"mlp": "f", "moe": "e"}.get(t, "-") for t in types),
                ffn_relu2=True, nope_interval=1,
                ssm_heads=int(cfg.get("mamba_num_heads", 128)), ssm_head_dim=int(cfg.get("mamba_head_dim", 64)),
                ssm_state=int(cfg.get("ssm_state_size", 128)), ssm_groups=groups, ssm_norm_groups=groups,
                ssm_conv=int(cfg.get("conv_kernel", cfg.get("mamba_d_conv", 4))),
                ssm_conv_bias=bool(cfg.get("use_conv_bias", cfg.get("mamba_conv_bias", True))))
    head_dim = int(cfg.get("head_dim") or d_model // n_head)
    if head_dim * n_head != d_model:
        opts["head_dim"] = head_dim
    if "moe" in types:
        opts.update(n_expert=int(cfg["n_routed_experts"]), n_expert_used=int(cfg["num_experts_per_tok"]),
                    expert_ff=int(cfg["moe_intermediate_size"]),
                    shared_ff=int(cfg.get("moe_shared_expert_intermediate_size") or 0)
                    * int(cfg.get("n_shared_experts", 1)),
                    moe_sigmoid=True, moe_selection_bias=True, moe_norm_topk=bool(cfg.get("norm_topk_prob", True)),
                    moe_route_scale=float(cfg.get("routed_scaling_factor", 1.0)))
        if cfg.get("moe_latent_size") is not None:
            opts["moe_latent"] = int(cfg["moe_latent_size"])
        if int(cfg.get("n_group", 1)) > 1:
            opts.update(moe_n_group=int(cfg["n_group"]), moe_topk_group=int(cfg.get("topk_group", 1)))
    return opts


def _gemma4_options(cfg: dict, opts: dict) -> None:
    """Gemma 4 (dense): global layers with their own head size (and, with
    attention_k_eq_v, their own KV-head count and keys reused as values), an
    unweighted value norm, unscaled attention, per-layer output scalars and the
    last num_kv_shared_layers layers reusing earlier layers' K/V; per-layer
    input embeddings (E2B/E4B) when hidden_size_per_layer_input is set."""
    ple = int(cfg.get("hidden_size_per_layer_input") or 0)
    if ple:
        # The per-layer table is indexed by the same token ids as the embedding.
        if int(cfg.get("vocab_size_per_layer_input") or opts["vocab"]) != opts["vocab"]:
            raise ValueError("Gemma 4 per-layer input vocabulary (vocab_size_per_layer_input) must equal vocab_size")
        opts["ple_dim"] = ple
    if cfg.get("enable_moe_block"):
        # 26B-A4B: the dense MLP (intermediate_size) and the routed experts side by side.
        if opts.get("shared_double_ff") or cfg.get("use_double_wide_mlp") and int(cfg.get("num_kv_shared_layers") or 0):
            raise ValueError("the Gemma 4 MoE block with double-wide MLPs is not supported")
        opts.update(n_expert=int(cfg["num_experts"]), n_expert_used=int(cfg["top_k_experts"]),
                    expert_ff=int(cfg.get("moe_intermediate_size") or cfg["expert_intermediate_size"]),
                    shared_ff=opts["d_ff"], moe_parallel_dense=True, moe_norm_topk=True)
    if cfg.get("use_bidirectional_attention"):
        raise ValueError("bidirectional attention is not supported")
    hd = opts["head_dim"]
    ghd = int(cfg.get("global_head_dim") or hd)
    if ghd != hd:
        opts["global_head_dim"] = ghd
    if cfg.get("attention_k_eq_v"):
        opts["global_k_eq_v"] = True
        gkv = int(cfg.get("num_global_key_value_heads") or opts["n_kv_head"])
        if gkv != opts["n_kv_head"]:
            opts["global_kv_heads"] = gkv
    opts.update(v_norm=True, layer_scalar=True, attn_scale=1.0)
    shared = int(cfg.get("num_kv_shared_layers") or 0)
    if shared:
        opts["kv_shared_layers"] = shared
        if cfg.get("use_double_wide_mlp"):
            opts["shared_double_ff"] = True


class LanguageModel:
    """An in-tree decoder LM: the Llama block (RMSNorm, RoPE, causal attention,
    SwiGLU), Qwen3 per-head QK-norm, and Gemma 1/2/3/4 options (``head_dim``, ``gelu_ffn``,
    ``embed_scale``, ``sandwich_norm``, ``qk_norm``, ``attn_scale``,
    ``attn_softcap``, ``final_softcap``, ``sliding_window``, ``sliding_pattern``,
    ``rope_local_base``, ``rope_linear_factor``), and native MTP options
    (``mtp_layers``, ``mtp_loss_weight``) as keyword arguments."""

    def __init__(self, vocab: int, n_layer: int = 4, d_model: int = 256,
                 n_head: int = 8, d_ff: int = 0, max_seq: int = 256,
                 dropout: float = 0.0, tie_embeddings: bool = False,
                 seed: int = 1234, n_kv_head: int = 0, attn_bias: bool = False,
                 # New parameters for enhanced model support
                 rope_theta: float = 10000.0, norm_eps: float = 1e-5, **arch) -> None:
        _require()
        self.vocab = int(vocab)
        self._gguf_chat_template = None
        self._rope_theta = rope_theta
        self._norm_eps = norm_eps
        unknown = set(arch) - set(_ARCH_OPTIONS)
        if unknown:
            raise TypeError(f"unknown model options: {sorted(unknown)}")
        if arch:
            if not hasattr(_lib, "vgre_lm_create_spec"):
                raise RuntimeError("the loaded native library predates Gemma model options; reinstall vgre")
            fields = dict(vocab=vocab, n_layer=n_layer, d_model=d_model, n_head=n_head, n_kv_head=n_kv_head,
                          d_ff=d_ff, max_seq=max_seq, dropout=dropout, tie_embeddings=tie_embeddings,
                          attn_bias=attn_bias, rope_base=rope_theta, norm_eps=norm_eps, **arch)
            def fmt(v):
                if isinstance(v, bool):
                    return str(int(v))
                if isinstance(v, (list, tuple)):
                    return ":".join(repr(float(x)) for x in v)
                return str(v) if isinstance(v, str) else repr(v)
            spec = " ".join(f"{k}={fmt(v)}" for k, v in fields.items())
            self._h = _lib.vgre_lm_create_spec(spec.encode("utf-8"), int(seed) & 0xFFFFFFFF)
            if not self._h:
                raise ValueError("invalid model options: " + _last_error())
            return

        # n_kv_head < n_head → grouped-query attention (smaller K/V + KV cache);
        # 0 or == n_head → plain multi-head attention. attn_bias → Qwen2-style
        # Q/K/V projection biases.
        self._h = _lib.vgre_lm_create_gqa(int(vocab), int(n_layer), int(d_model),
                                          int(n_head), int(n_kv_head), int(d_ff), int(max_seq),
                                          float(dropout), 1 if tie_embeddings else 0,
                                          int(seed) & 0xFFFFFFFF, 1 if attn_bias else 0)
        if not self._h:
            raise RuntimeError("vgre_lm_create failed (check d_model % n_head == 0 and head_dim even)")
        if not _lib.vgre_lm_set_rope_norm(self._h, float(rope_theta), float(norm_eps)):
            _lib.vgre_lm_free(self._h)
            self._h = None
            raise ValueError("rope_theta and norm_eps must be finite and positive")

    @property
    def num_parameters(self) -> int:
        return int(_lib.vgre_lm_num_params(self._h))

    @property
    def rope_theta(self) -> float:
        """Rotational Position Embedding frequency base."""
        return self._rope_theta

    @property
    def norm_eps(self) -> float:
        """Layer normalization epsilon parameter."""
        return self._norm_eps

    def set_bf16_inference(self, on: bool = True) -> None:
        """Run generation on bf16-cached weights (half the matmul-weight
        footprint/bandwidth, fp32 accumulation). Training stays fp32."""
        _lib.vgre_lm_set_bf16_inference(self._h, 1 if on else 0)

    def set_int8_inference(self, on: bool = True) -> None:
        """Run generation on weight-only int8 weights (~4× smaller, per-channel
        scale, fp32 accumulation). Mutually exclusive with bf16; training stays
        fp32."""
        _lib.vgre_lm_set_int8_inference(self._h, 1 if on else 0)

    def set_int8_activations(self, on: bool = True) -> None:
        """Also quantize activations to int8 per row (W8A8): the matmuls become exact
        integer dot products (AVX-VNNI / AVX2 / NEON). Turns int8 inference on. Lossy
        beyond weight-only int8 by at most ws*(xs/2)*sum|w8| per output; opt-in."""
        _lib.vgre_lm_set_int8_activations(self._h, 1 if on else 0)

    def set_ternary_inference(self, on: bool = True) -> None:
        """Use packed 2-bit ternary weights for faster inference at reduced quality."""
        _lib.vgre_lm_set_ternary_inference(self._h, 1 if on else 0)

    def set_int8_kv_cache(self, on: bool = True) -> None:
        """Store the generation KV cache as int8 with a per-(position, head)
        absmax scale instead of fp32 (~3.8x less KV memory at Dh=64). At long
        context the KV cache, not the weights, dominates footprint. Affects
        generation only; weights and activations are untouched."""
        _lib.vgre_lm_set_int8_kv_cache(self._h, 1 if on else 0)

    def set_int4_kv_cache(self, on: bool = True) -> None:
        """Store the generation KV cache as 4-bit packed (2 codes/byte) with a
        per-(position, head) absmax scale — ~7x less KV memory than fp32, a
        further ~2x over int8. Coarser than int8: a memory/quality tradeoff
        (takes precedence over int8 when both are enabled)."""
        _lib.vgre_lm_set_int4_kv_cache(self._h, 1 if on else 0)

    def set_sliding_window(self, window: int) -> None:
        """Sliding-window attention (Mistral-style): each position attends to the
        last ``window`` positions; 0 restores full causal attention."""
        if not hasattr(_lib, "vgre_lm_set_sliding_window"):
            raise RuntimeError("the loaded native library predates sliding-window attention; reinstall vgre")
        if not _lib.vgre_lm_set_sliding_window(self._h, int(window)):
            raise ValueError("invalid sliding window")

    def set_batched_prefill(self, on: bool = True) -> None:
        """Batched prompt prefill (one GEMM per projection over the whole prompt
        instead of a per-token GEMV) — on by default; bit-identical to sequential
        prefill. Turn off for strict per-token determinism/debugging."""
        _lib.vgre_lm_set_batched_prefill(self._h, 1 if on else 0)

    def drop_fp32_weights(self) -> None:
        """Free the fp32 master weights after enabling bf16/int8 inference, so the
        resident footprint truly drops to ½×/¼×. SERVE-ONLY afterwards (no more
        training)."""
        _lib.vgre_lm_drop_fp32_weights(self._h)

    def train_step(self, ids: List[int], targets: List[int], lr: float = 3e-3) -> float:
        if len(ids) != len(targets):
            raise ValueError("ids and targets must be the same length")
        T = len(ids)
        a = (ctypes.c_int * T)(*ids)
        b = (ctypes.c_int * T)(*targets)
        loss = _lib.vgre_lm_train_step(self._h, a, b, T, float(lr))
        if loss < 0:
            raise RuntimeError("train_step failed")
        return float(loss)

    def train_batch(self, batch, lr: float, clip: float = 1.0) -> float:
        """Mini-batch AdamW step: accumulate gradients over a batch of
        (ids, targets) sequences (each loss averaged by 1/len(batch)), then one
        clipped optimizer update. Returns the mean batch loss. More stable than
        the single-sequence train_step."""
        if not batch:
            return 0.0
        inv = 1.0 / len(batch)
        total = 0.0
        for ids, tgt in batch:
            if len(ids) != len(tgt):
                raise ValueError("ids and targets must be the same length")
            T = len(ids)
            a = (ctypes.c_int * T)(*ids)
            b = (ctypes.c_int * T)(*tgt)
            l = _lib.vgre_lm_accumulate(self._h, a, b, T, ctypes.c_float(inv))
            if l < 0:
                raise RuntimeError("accumulate failed")
            total += l
        _lib.vgre_lm_optim_step(self._h, ctypes.c_float(lr), ctypes.c_float(clip))
        if hasattr(_lib, "vgre_ag_last_error"):
            err = _lib.vgre_ag_last_error()
            if err:
                raise RuntimeError(f"optimizer step failed: {err.decode()}")
        return total * inv

    def loss(self, ids: List[int], targets: List[int]) -> float:
        """Forward-only language-model objective, including configured MTP
        auxiliary losses (no gradient step) — for validation."""
        if len(ids) != len(targets):
            raise ValueError("ids and targets must be the same length")
        T = len(ids)
        a = (ctypes.c_int * T)(*ids)
        b = (ctypes.c_int * T)(*targets)
        v = _lib.vgre_lm_loss(self._h, a, b, T)
        if v < 0:
            raise RuntimeError("loss failed")
        return float(v)

    def generate(self, prompt: List[int], n_new: int = 32, temperature: float = 0.0,
                 top_k: int = 0, top_p: float = 1.0, repetition_penalty: float = 1.0,
                 seed: int = 0, mtp_draft: int = 0) -> List[int]:
        """KV-cached autoregressive generation.

        temperature<=0 → greedy; top_k>0 keeps the top-k logits; top_p<1 applies
        nucleus (cumulative-probability) sampling; repetition_penalty>1 discourages
        repeating already-emitted tokens. ``mtp_draft`` enables greedy native MTP
        drafting and trunk verification; it requires a model with ``mtp_layers``.
        """
        if mtp_draft < 0:
            raise ValueError("mtp_draft cannot be negative")
        if mtp_draft and (
            not math.isfinite(temperature) or temperature > 0.0 or top_k != 0 or
            top_p != 1.0 or repetition_penalty != 1.0
        ):
            raise ValueError("native MTP drafting requires greedy sampling with default filters")
        cap = len(prompt) + n_new + 8
        p = (ctypes.c_int * len(prompt))(*prompt)
        out = (ctypes.c_int * cap)()
        if mtp_draft:
            if not hasattr(_lib, "vgre_lm_generate_mtp"):
                raise RuntimeError("the loaded native library predates native MTP generation; reinstall vgre")
            n = _lib.vgre_lm_generate_mtp(self._h, p, len(prompt), int(n_new), int(mtp_draft),
                                          int(seed) & 0xFFFFFFFF, out, cap)
        else:
            n = _lib.vgre_lm_generate(self._h, p, len(prompt), int(n_new),
                                      float(temperature), int(top_k), float(top_p),
                                      float(repetition_penalty), int(seed) & 0xFFFFFFFF, out, cap)
        if n < 0:
            raise RuntimeError("generate failed")
        return list(out[:n])

    def set_recur_depth(self, steps: int = 0, exit_tol: float = 0.0) -> None:
        """Decode-time depth of a recurrent-block model (``recur_layers``): run the
        shared block ``steps`` times per token (0 = the model's ``recur_steps``) and,
        with ``exit_tol > 0``, stop a token's passes once one changes its hidden state
        by less than that relative L2 amount. Applies to ``generate`` and batches."""
        if not hasattr(_lib, "vgre_lm_set_recur_depth"):
            raise RuntimeError("the loaded native library predates recurrent depth; reinstall vgre")
        if not _lib.vgre_lm_set_recur_depth(self._h, int(steps), float(exit_tol)):
            raise ValueError("invalid recurrent depth (needs a model with recur_layers, steps >= 0, exit_tol >= 0)")

    def set_train_recur_steps(self, steps: int) -> None:
        """Passes of the recurrent block used by training (e.g. sampled per batch)."""
        if not _lib.vgre_lm_set_train_recur_steps(self._h, int(steps)):
            raise ValueError("set_train_recur_steps needs a model with recur_layers and steps >= 1")

    def depth_stats(self) -> tuple:
        """(rows, passes) of the last ``generate``: positions run through the
        recurrent block and the block passes spent on them."""
        rows, passes = ctypes.c_longlong(), ctypes.c_longlong()
        _lib.vgre_lm_depth_stats(self._h, ctypes.byref(rows), ctypes.byref(passes))
        return rows.value, passes.value

    def set_expert_backend(self, backend: str = "vulkan") -> str:
        """Run the routed MoE experts of generation on ``"vulkan"`` (the Vulkan
        compute tier: any Vulkan GPU, MoltenVK or Mesa's lavapipe) or ``"cpu"``.
        Returns the device name (Vulkan) or ""; raises RuntimeError with the reason
        when the GPU tier or a device is not available."""
        b = {"cpu": 0, "vulkan": 1}.get(str(backend).lower())
        if b is None:
            raise ValueError("backend must be 'cpu' or 'vulkan'")
        if not hasattr(_lib, "vgre_lm_set_expert_backend"):
            raise RuntimeError("the loaded native library has no GPU expert tier; reinstall vgre")
        why = ctypes.create_string_buffer(512)
        ok = _lib.vgre_lm_set_expert_backend(self._h, b, why, len(why))
        msg = why.value.decode("utf-8", "replace")
        if not ok:
            raise RuntimeError(f"cannot run the experts on {backend}: {msg}")
        return msg

    def expert_gpu_stats(self) -> dict:
        """Expert batches run on the GPU, the routed rows they carried, and the
        batches the GPU declined (run on the CPU instead)."""
        if not hasattr(_lib, "vgre_lm_expert_gpu_stats"):
            return {"gpu_batches": 0, "gpu_rows": 0, "cpu_fallbacks": 0}
        b, r, f = ctypes.c_longlong(), ctypes.c_longlong(), ctypes.c_longlong()
        _lib.vgre_lm_expert_gpu_stats(self._h, ctypes.byref(b), ctypes.byref(r), ctypes.byref(f))
        return {"gpu_batches": b.value, "gpu_rows": r.value, "cpu_fallbacks": f.value}

    def generate_speculative(self, prompt: List[int], n_new: int = 32,
                             draft_k: int = 8, seed: int = 0) -> List[int]:
        """Lossless greedy speculative decoding: a prompt-lookup drafter proposes
        up to ``draft_k`` tokens and one batched forward verifies them, so a run
        of correct guesses costs a single forward pass. The output is identical to
        ``generate(...)`` with greedy sampling — only faster on repetitive output.
        """
        cap = len(prompt) + n_new + 8
        p = (ctypes.c_int * len(prompt))(*prompt)
        out = (ctypes.c_int * cap)()
        n = _lib.vgre_lm_generate_speculative(self._h, p, len(prompt), int(n_new),
                                              int(draft_k), int(seed) & 0xFFFFFFFF, out, cap)
        if n < 0:
            raise RuntimeError("generate_speculative failed")
        return list(out[:n])

    def stream(self, prompt: List[int], n_new: int = 32, temperature: float = 0.0,
               top_k: int = 0, top_p: float = 1.0, repetition_penalty: float = 1.0,
               seed: int = 0, stop_ids: Optional[List[int]] = None, draft_k: int = 0):
        """Generate like :meth:`generate`, yielding each new token id as soon as
        it is decoded (token streaming). Generation ends after ``n_new`` tokens or
        right after a token in ``stop_ids``. ``draft_k > 0`` with greedy decoding
        (``temperature <= 0``) uses lossless speculative decoding.

        The native call runs on a worker thread; tokens arrive through a queue,
        so the caller can forward them (e.g. to an HTTP client) while decoding
        continues.
        """
        import queue
        import threading

        if not hasattr(_lib, "vgre_lm_generate_stream"):
            raise RuntimeError("the loaded native library predates streaming generation; "
                               "reinstall vgre")
        stops = set(int(t) for t in (stop_ids or []))
        q: "queue.Queue" = queue.Queue()
        done = object()
        cancelled = threading.Event()

        def on_token(tok, _user):
            q.put(int(tok))
            return 1 if (int(tok) in stops or cancelled.is_set()) else 0

        cb = _TOKEN_CB(on_token)          # keep a reference for the call's duration
        cap = len(prompt) + n_new + 8
        p = (ctypes.c_int * len(prompt))(*prompt)
        out = (ctypes.c_int * cap)()
        status = {}

        def run():
            try:
                status["n"] = _lib.vgre_lm_generate_stream(
                    self._h, p, len(prompt), int(n_new), float(temperature), int(top_k),
                    float(top_p), float(repetition_penalty), int(seed) & 0xFFFFFFFF,
                    int(draft_k), cb, None, out, cap)
            finally:
                q.put(done)

        worker = threading.Thread(target=run, name="vgre-lm-stream", daemon=True)
        worker.start()
        try:
            while True:
                item = q.get()
                if item is done:
                    break
                yield item
        finally:
            cancelled.set()               # consumer stopped early → stop decoding
            worker.join()
        if status.get("n", -1) < 0:
            raise RuntimeError("streaming generation failed")

    def batch(self, max_prefill_rows: int = 512) -> "Batch":
        """A continuous-batching decoder over this model (see :class:`Batch`)."""
        return Batch(self, max_prefill_rows)

    def save(self, path: str) -> None:
        if not _lib.vgre_lm_save(self._h, str(path).encode("utf-8")):
            raise RuntimeError("save failed")

    def load(self, path: str) -> None:
        if not _lib.vgre_lm_load(self._h, str(path).encode("utf-8")):
            raise RuntimeError("load failed (config must match the checkpoint)")

    def load_llama(self, path: str) -> None:
        """Load a Hugging Face Llama-family safetensors checkpoint. Create this
        model with the checkpoint's dims first (vocab, n_layer, d_model, n_head,
        d_ff, tie_embeddings — from its config.json). Handles the HF weight
        transpose, RoPE convention, and grouped-query attention."""
        if not _lib.vgre_lm_load_llama(self._h, str(path).encode("utf-8")):
            raise RuntimeError("load_llama failed (config mismatch or missing tensor)")

    def load_gguf(self, path: str) -> None:
        """Load a llama.cpp GGUF checkpoint (quantized tensors are dequantized to
        f32). Create this model with the checkpoint's dims first. Handles the GGUF
        transpose and grouped-query attention (GGUF already bakes in the RoPE
        permute)."""
        if not _lib.vgre_lm_load_gguf(self._h, str(path).encode("utf-8")):
            raise RuntimeError("load_gguf failed (config mismatch or missing tensor)")

    @classmethod
    def _from_handle(cls, handle, rope_theta: float = 0.0, norm_eps: float = 0.0) -> "LanguageModel":
        self = cls.__new__(cls)
        self._h = handle
        self.vocab = int(_lib.vgre_lm_vocab(handle))
        self._gguf_chat_template = None
        base, eps = ctypes.c_float(), ctypes.c_float()
        _lib.vgre_lm_get_rope_norm(handle, ctypes.byref(base), ctypes.byref(eps))
        self._rope_theta = rope_theta or base.value
        self._norm_eps = norm_eps or eps.value
        return self

    @classmethod
    def open_gemma_gguf(cls, gguf_path: str, max_seq: int = 0, seed: int = 1234) -> "LanguageModel":
        """Load a Gemma 1/2/3/4 GGUF (arch gemma/gemma2/gemma3/gemma4): the configuration
        is read from the file's metadata, as llama.cpp interprets it."""
        _require()
        if not hasattr(_lib, "vgre_lm_open_gemma_gguf"):
            raise RuntimeError("the loaded native library predates Gemma support; reinstall vgre")
        h = _lib.vgre_lm_open_gemma_gguf(os.fspath(gguf_path).encode("utf-8"), int(max_seq),
                                         int(seed) & 0xFFFFFFFF)
        if not h:
            raise RuntimeError(f"cannot open Gemma GGUF {gguf_path}: {_last_error()}")
        return cls._from_handle(h)

    @classmethod
    def open_llama4_gguf(cls, gguf_path: str, max_seq: int = 0, seed: int = 1234) -> "LanguageModel":
        """Load a Llama 4 GGUF (arch llama4) configured from its metadata as llama.cpp
        reads it (8192-token attention chunks, every 4th layer NoPE)."""
        _require()
        if not hasattr(_lib, "vgre_lm_open_llama4_gguf"):
            raise RuntimeError("the loaded native library predates Llama 4 support; reinstall vgre")
        h = _lib.vgre_lm_open_llama4_gguf(os.fspath(gguf_path).encode("utf-8"), int(max_seq),
                                          int(seed) & 0xFFFFFFFF)
        if not h:
            raise RuntimeError(f"cannot open Llama 4 GGUF {gguf_path}: {_last_error()}")
        return cls._from_handle(h)

    @classmethod
    def open_hybrid_gguf(cls, gguf_path: str, max_seq: int = 0, seed: int = 1234) -> "LanguageModel":
        """Load a Mamba, Mamba-2, Jamba, Nemotron-H, Granite, Falcon-H1, Qwen3-Next,
        Qwen3.5 or Kimi Linear GGUF (arch mamba, mamba2, jamba, nemotron_h, nemotron_h_moe,
        granite, granitemoe, granitehybrid, falcon-h1, qwen3next, qwen35, qwen35moe,
        kimi-linear): the layer schedule, SSM / Gated DeltaNet / KDA geometry, attention,
        experts and µP scalars
        come from the metadata."""
        _require()
        if not hasattr(_lib, "vgre_lm_open_hybrid_gguf"):
            raise RuntimeError("the loaded native library predates Mamba-2 support; reinstall vgre")
        h = _lib.vgre_lm_open_hybrid_gguf(os.fspath(gguf_path).encode("utf-8"), int(max_seq),
                                          int(seed) & 0xFFFFFFFF)
        if not h:
            raise RuntimeError(f"cannot open hybrid / SSM GGUF {gguf_path}: {_last_error()}")
        return cls._from_handle(h)

    @classmethod
    def open_deepseek_gguf(cls, gguf_path: str, max_seq: int = 0, seed: int = 1234) -> "LanguageModel":
        """Load a DeepSeek-V2/V3 GGUF (arch deepseek2): latent attention, expert
        routing and YaRN are read from the file's metadata, as llama.cpp reads them."""
        _require()
        if not hasattr(_lib, "vgre_lm_open_deepseek_gguf"):
            raise RuntimeError("the loaded native library predates DeepSeek support; reinstall vgre")
        h = _lib.vgre_lm_open_deepseek_gguf(os.fspath(gguf_path).encode("utf-8"), int(max_seq),
                                            int(seed) & 0xFFFFFFFF)
        if not h:
            raise RuntimeError(f"cannot open DeepSeek GGUF {gguf_path}: {_last_error()}")
        return cls._from_handle(h)

    @classmethod
    def from_pretrained(cls, model_dir: str, max_seq: Optional[int] = None) -> "LanguageModel":
        """Build and load a Hugging Face checkpoint directory (``config.json`` +
        ``model.safetensors`` or an indexed ``model-xxxxx-of-xxxxx.safetensors``
        shard set) of a supported family: Llama, Mistral, Mixtral,
        Qwen2/3, Qwen2-MoE/Qwen3-MoE, Qwen3-Next, Qwen3.5, DeepSeek-V2/V3, Llama 4, Phi-3,
        Gemma 1/2/3/4, Mamba, FalconMamba, Mamba-2, Jamba or Nemotron-H."""
        import json
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            model_config = json.load(f)
        opts = hf_config_options(model_config)
        text_config = model_config.get("text_config", model_config)
        model_type = text_config.get("model_type")
        if model_type in ("qwen3_next", "qwen3_5_text", "qwen3_5_moe_text"):
            detected_mtp = _safetensors_mtp_layers(model_dir)
            declared_mtp = text_config.get("num_nextn_predict_layers", text_config.get("mtp_num_hidden_layers"))
            if declared_mtp is None:
                opts["mtp_layers"] = detected_mtp
            else:
                try:
                    declared_mtp = int(declared_mtp)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError("Qwen MTP layer count in config.json must be a non-negative integer") from exc
                if declared_mtp != detected_mtp:
                    raise ValueError(f"Qwen config declares {declared_mtp} MTP layers but safetensors contains {detected_mtp}")
        if max_seq:
            opts["max_seq"] = int(max_seq)
        lm = cls(**opts)
        lm.load_llama(os.path.join(model_dir, "model.safetensors"))
        return lm

    @classmethod
    def from_gguf(cls, gguf_path: str,
                  json_sidecar_path: Optional[str] = None) -> 'LanguageModel':
        """Factory method for auto-configuration from GGUF files.

        Creates a LanguageModel instance automatically configured from GGUF metadata,
        eliminating the need for manual parameter specification or JSON sidecars.

        Args:
            gguf_path: Path to the GGUF file
            json_sidecar_path: Optional path to JSON sidecar (overrides GGUF metadata)

        Returns:
            Configured LanguageModel with weights loaded from GGUF

        Example:
            # Simple auto-configuration
            model = LanguageModel.from_gguf("llama-3-8b.gguf")

            # With JSON sidecar override
            model = LanguageModel.from_gguf("model.gguf", "config.json")
        """
        from .auto_config import ModelAutoConfigurator
        return ModelAutoConfigurator.from_gguf(gguf_path, json_sidecar_path)

    def close(self) -> None:
        if getattr(self, "_h", None):
            _lib.vgre_lm_free(self._h)
            self._h = None

    def __del__(self):
        self.close()


class Batch:
    """Continuous batching: decode many requests with one forward pass per step.

    Each :meth:`step` advances every active request by one token (and prefills
    newly added prompts, at most ``max_prefill_rows`` prompt tokens per step), so
    the model's weights are read once per step for the whole batch. Every
    request's tokens are identical to :meth:`LanguageModel.generate` with the same
    arguments. Not thread-safe: drive a batch from one thread.
    """

    def __init__(self, lm: "LanguageModel", max_prefill_rows: int = 512):
        if not hasattr(_lib, "vgre_lm_batch_create"):
            raise RuntimeError("the loaded native library predates continuous batching; reinstall vgre")
        self._lm = lm                     # the native batch points into the model
        self._h = _lib.vgre_lm_batch_create(lm._h, int(max_prefill_rows))
        if not self._h:
            raise RuntimeError("could not create a batch")

    def add(self, prompt: List[int], n_new: int = 32, temperature: float = 0.0,
            top_k: int = 0, top_p: float = 1.0, repetition_penalty: float = 1.0,
            seed: int = 0, stop_ids: Optional[List[int]] = None) -> int:
        """Queue a request; returns its id. Ends after ``n_new`` tokens, at the
        model's maximum length, or right after a token in ``stop_ids``."""
        if not prompt:
            raise ValueError("prompt must not be empty")
        stops = [int(t) for t in (stop_ids or [])]
        p = (ctypes.c_int * len(prompt))(*prompt)
        sp = (ctypes.c_int * max(1, len(stops)))(*stops)
        rid = _lib.vgre_lm_batch_add(self._h, p, len(prompt), int(n_new), float(temperature),
                                     int(top_k), float(top_p), float(repetition_penalty),
                                     int(seed) & 0xFFFFFFFF, sp, len(stops))
        if rid < 0:
            raise ValueError("invalid generation request")
        return rid

    def step(self) -> List[Tuple[int, int, bool]]:
        """Advance every active request; returns ``(id, token, finished)`` events
        (``token`` is -1 for a request that ended without generating)."""
        cap = max(1, self.active)
        ids = (ctypes.c_int * cap)()
        toks = (ctypes.c_int * cap)()
        fin = (ctypes.c_int * cap)()
        n = _lib.vgre_lm_batch_step(self._h, ids, toks, fin, cap)
        if n < 0:
            raise RuntimeError("batch step failed")
        return [(ids[i], toks[i], bool(fin[i])) for i in range(n)]

    def cancel(self, rid: int) -> None:
        _lib.vgre_lm_batch_cancel(self._h, int(rid))

    @property
    def active(self) -> int:
        return _lib.vgre_lm_batch_active(self._h)

    def close(self) -> None:
        if getattr(self, "_h", None):
            _lib.vgre_lm_batch_free(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
