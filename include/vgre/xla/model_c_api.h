// C ABI for VGRE-LM + the BPE tokenizer — the surface the Python wheel binds to
// via ctypes. Lets a caller train and run VGRE's own in-tree language model with
// no C++ at the boundary. All functions are extern "C" and exported from libvgre.
#ifndef VGRE_XLA_MODEL_C_API_H
#define VGRE_XLA_MODEL_C_API_H

#include "vgre/common/platform.h"   // VGRE_PUBLIC_API

#ifdef __cplusplus
extern "C" {
#endif

// ── Language model ───────────────────────────────────────────────────────────
typedef struct vgre_lm vgre_lm;

// Create a GPT. d_ff<=0 → 4*d_model. dropout is the training residual-dropout
// rate (0 = off); tie_embeddings!=0 shares the token embedding as the output
// projection. Returns NULL on invalid config.
VGRE_PUBLIC_API vgre_lm* vgre_lm_create(int vocab, int n_layer, int d_model,
                                        int n_head, int d_ff, int max_seq,
                                        float dropout, int tie_embeddings,
                                        unsigned seed);
// Grouped-query-attention variant: n_kv_head < n_head shrinks the K/V projections
// and the KV cache (n_head/n_kv× less). n_kv_head=0 or ==n_head is plain MHA.
// attn_bias != 0 adds a learned bias to Q/K/V projections (Qwen2-style).
VGRE_PUBLIC_API vgre_lm* vgre_lm_create_gqa(int vocab, int n_layer, int d_model,
                                            int n_head, int n_kv_head, int d_ff,
                                            int max_seq, float dropout,
                                            int tie_embeddings, unsigned seed,
                                            int attn_bias);
VGRE_PUBLIC_API int       vgre_lm_set_rope_norm(vgre_lm* m, float rope_base,
                                                float norm_eps);
// Sliding-window attention: each position attends to the last `window`
// positions (0 = full causal attention). Returns 1 on success, 0 on error.
VGRE_PUBLIC_API int       vgre_lm_set_sliding_window(vgre_lm* m, int window);
// Create a GPT from a whitespace- or comma-separated `key=value` list naming any
// model Config field: vocab n_layer d_model n_head n_kv_head d_ff max_seq
// rope_base norm_eps dropout tie_embeddings attn_bias sliding_window sub_norm
// and the Gemma options head_dim gelu_ffn embed_scale sandwich_norm qk_norm
// attn_scale attn_softcap final_softcap sliding_pattern rope_local_base
// rope_linear_factor, plus the RoPE layout/context extension: rope_dim,
// rope_type (linear|llama3|yarn|longrope|factors), rope_factor,
// rope_low_freq_factor, rope_high_freq_factor, rope_beta_fast, rope_beta_slow,
// rope_truncate, rope_attn_factor, rope_original_ctx and the colon-separated
// lists rope_long_factors, rope_short_factors, rope_freq_factors (see
// RopeScaling in model.h). Unknown keys or bad values → NULL (see vgre_ag_last_error).
VGRE_PUBLIC_API vgre_lm* vgre_lm_create_spec(const char* spec, unsigned seed);
// Create a Gemma 1/2/3 model from a GGUF file (arch gemma/gemma2/gemma3): the
// Config comes from the file's metadata and the weights are loaded. max_seq<=0 →
// the file's context length (at most 8192). NULL on error.
VGRE_PUBLIC_API vgre_lm* vgre_lm_open_gemma_gguf(const char* path, int max_seq, unsigned seed);
// Create a DeepSeek-V2/V3 model (latent attention, mixture of experts) from a
// llama.cpp GGUF (arch deepseek2), configured from its metadata.
VGRE_PUBLIC_API vgre_lm* vgre_lm_open_deepseek_gguf(const char* path, int max_seq, unsigned seed);
// llama.cpp GGUF (arch llama4), configured from its metadata.
VGRE_PUBLIC_API vgre_lm* vgre_lm_open_llama4_gguf(const char* path, int max_seq, unsigned seed);
// Mamba / Mamba-2 / Jamba / Nemotron-H / Granite / Falcon-H1 / Qwen3-Next /
// Qwen3.5 / Kimi Linear GGUF (arch mamba, mamba2, jamba, nemotron_h, nemotron_h_moe,
// granite, granitemoe, granitehybrid, falcon-h1, qwen3next, qwen35, qwen35moe,
// kimi-linear): the layer schedule, SSM / Gated DeltaNet / KDA geometry, attention,
// experts and µP scalars are read from the metadata.
VGRE_PUBLIC_API vgre_lm* vgre_lm_open_hybrid_gguf(const char* path, int max_seq, unsigned seed);
VGRE_PUBLIC_API void      vgre_lm_free(vgre_lm* m);
// Configuration read-back: vocabulary size, and RoPE base / RMSNorm epsilon.
VGRE_PUBLIC_API int       vgre_lm_vocab(const vgre_lm* m);
VGRE_PUBLIC_API int       vgre_lm_get_rope_norm(const vgre_lm* m, float* rope_base, float* norm_eps);
VGRE_PUBLIC_API long long vgre_lm_num_params(const vgre_lm* m);

// Enable bf16-weight inference (half the matmul-weight footprint/bandwidth,
// fp32 accumulation). Affects generate only; training stays fp32. on=0 disables.
VGRE_PUBLIC_API void      vgre_lm_set_bf16_inference(vgre_lm* m, int on);
VGRE_PUBLIC_API void      vgre_lm_set_ternary_inference(vgre_lm* m, int on);

// Enable weight-only int8 inference (~4× smaller matmul weights, per-channel
// scale, fp32 accumulation). Mutually exclusive with bf16. on=0 disables.
VGRE_PUBLIC_API void      vgre_lm_set_int8_inference(vgre_lm* m, int on);
// Also quantize activations to int8 per row (W8A8: exact int32 dot products on
// AVX-VNNI / AVX2 / NEON); turns int8 inference on. Lossy beyond weight-only int8 by at
// most ws·(xs/2)·Σ|w8| per output (vgre/xla/w8a8_gemm.h). on=0 returns to weight-only.
VGRE_PUBLIC_API void      vgre_lm_set_int8_activations(vgre_lm* m, int on);
VGRE_PUBLIC_API void      vgre_lm_set_int8_kv_cache(vgre_lm* m, int on);  // int8 KV cache
VGRE_PUBLIC_API void      vgre_lm_set_int4_kv_cache(vgre_lm* m, int on);  // int4 packed KV cache
VGRE_PUBLIC_API void      vgre_lm_set_batched_prefill(vgre_lm* m, int on); // batched prompt prefill (default on)

// Free the fp32 master weights after quantizing so the resident footprint truly
// drops to ½× (bf16) / ¼× (int8). Serve-only afterwards (training will fail).
VGRE_PUBLIC_API void      vgre_lm_drop_fp32_weights(vgre_lm* m);

// One AdamW training step on a single sequence (ids/tgt length T, tgt = next
// tokens). Includes configured MTP auxiliary losses, applies grad-norm clipping
// at 1.0 and returns the scalar objective (or -1).
VGRE_PUBLIC_API float vgre_lm_train_step(vgre_lm* m, const int* ids,
                                         const int* tgt, int T, float lr);

// Forward-only language-model objective for a sequence — next-token cross entropy
// plus configured MTP auxiliary losses; no backward or optimizer update.
// Returns the scalar loss (or -1).
VGRE_PUBLIC_API float vgre_lm_loss(vgre_lm* m, const int* ids, const int* tgt, int T);

// Gradient accumulation: forward + backward for one sequence, scaling its
// contribution by loss_scale (pass 1/batch_size to average a mini-batch), with
// NO optimizer step and NO grad reset — call repeatedly to sum gradients, then
// vgre_lm_optim_step once. Returns the (unscaled) loss for reporting (or -1).
VGRE_PUBLIC_API float vgre_lm_accumulate(vgre_lm* m, const int* ids, const int* tgt,
                                         int T, float loss_scale);
// Apply one optimizer update from the accumulated gradients: clip the global
// grad-norm to `clip` (<=0 disables), AdamW step at `lr`, then zero the grads.
VGRE_PUBLIC_API void vgre_lm_optim_step(vgre_lm* m, float lr, float clip);

// Cosine learning-rate schedule with linear warmup (stateless helper): for
// `step` in [0,total), warms up linearly over `warmup` steps then decays from
// base_lr to min_lr along a cosine. Lets a trainer pass a real LR schedule to
// vgre_lm_train_step instead of a fixed rate.
VGRE_PUBLIC_API float vgre_cosine_lr(long long step, long long warmup,
                                     long long total, float base_lr, float min_lr);

// Autoregressive generation (KV-cached). Sampling controls: temperature<=0 →
// greedy; top_k>0 keeps the top-k logits; top_p<1 applies nucleus cutoff;
// repetition_penalty>1 penalizes already-seen tokens. Writes up to max_out ids
// (prompt + generated) into out; returns the count written (or -1 on error).
VGRE_PUBLIC_API int vgre_lm_generate(vgre_lm* m, const int* prompt, int prompt_len,
                                     int n_new, float temperature, int top_k,
                                     float top_p, float repetition_penalty,
                                     unsigned seed, int* out, int max_out);

// Greedy generation using configured native MTP modules as a draft source and
// trunk logits to verify every candidate. Requires mtp_layers > 0.
VGRE_PUBLIC_API int vgre_lm_generate_mtp(vgre_lm* m, const int* prompt, int prompt_len,
                                         int n_new, int mtp_draft, unsigned seed,
                                         int* out, int max_out);

// Recurrent-depth models (spec keys recur_start / recur_layers / recur_steps):
// decode-time passes per token (0 = the model's recur_steps) and early-exit
// tolerance (relative L2 change of a pass; 0 = off), used by every generate call
// and by batches created from this model. Returns 1, or 0 on invalid input.
VGRE_PUBLIC_API int vgre_lm_set_recur_depth(vgre_lm* m, int steps, float exit_tol);
// Passes of the recurrent block during training (and the model's default depth).
VGRE_PUBLIC_API int vgre_lm_set_train_recur_steps(vgre_lm* m, int steps);
// Rows decoded and block passes spent in the last generate call. Returns 1 / 0.
VGRE_PUBLIC_API int vgre_lm_depth_stats(const vgre_lm* m, long long* rows, long long* passes);

// Where the routed MoE experts of generation run: 0 = CPU, 1 = the Vulkan compute
// tier (see GPT::set_expert_backend). Returns 1 when set; 0 when refused (no GPU
// tier in this library, no Vulkan device, bad backend) with the reason in `why`
// (truncated to why_len, may be NULL). With a device, `why` receives its name.
VGRE_PUBLIC_API int vgre_lm_set_expert_backend(vgre_lm* m, int backend, char* why, int why_len);
// Expert batches run on the GPU, the routed rows they carried and the batches the
// GPU declined (run on the CPU instead), since the model was created. Returns 1 / 0.
VGRE_PUBLIC_API int vgre_lm_expert_gpu_stats(const vgre_lm* m, long long* gpu_batches, long long* gpu_rows,
                                             long long* cpu_fallbacks);

// Lossless greedy speculative decoding: a prompt-lookup drafter proposes up to
// `spec_draft_k` tokens and one batched forward verifies them, so a run of
// correct guesses costs a single forward pass. The output is identical to
// vgre_lm_generate with greedy sampling — only faster on repetitive output.
// Writes up to max_out ids (prompt + generated); returns the count (or -1).
VGRE_PUBLIC_API int vgre_lm_generate_speculative(vgre_lm* m, const int* prompt,
                                                 int prompt_len, int n_new, int spec_draft_k,
                                                 unsigned seed, int* out, int max_out);

// Streaming generation: like vgre_lm_generate (sampling) or, when
// spec_draft_k > 0 and temperature <= 0, vgre_lm_generate_speculative — but
// `on_token(token, user)` is called with every generated token as soon as it is
// final. A non-zero return from the callback stops generation after that token
// (e.g. at an end-of-turn token). Writes up to max_out ids (prompt + generated)
// into out and returns the count, or -1 on error.
typedef int (*vgre_lm_token_cb)(int token, void* user);
VGRE_PUBLIC_API int vgre_lm_generate_stream(vgre_lm* m, const int* prompt, int prompt_len,
                                            int n_new, float temperature, int top_k,
                                            float top_p, float repetition_penalty,
                                            unsigned seed, int spec_draft_k,
                                            vgre_lm_token_cb on_token, void* user,
                                            int* out, int max_out);

// ── Continuous batching ──────────────────────────────────────────────────────
// Serve many requests with one batched forward per step (see
// vgre::xla::model::BatchDecoder): each request's tokens are identical to
// vgre_lm_generate with the same arguments. The batch keeps a pointer to the
// model, which must outlive it; the model's weight/KV-cache modes are captured
// at creation. Not thread-safe: drive one batch from one thread.
typedef struct vgre_lm_batch vgre_lm_batch;
VGRE_PUBLIC_API vgre_lm_batch* vgre_lm_batch_create(vgre_lm* m, int max_prefill_rows);
VGRE_PUBLIC_API void vgre_lm_batch_free(vgre_lm_batch* b);
// Queue a request; generation stops after n_new tokens, at the model's maximum
// sequence length, or after emitting any of the `n_stop` ids in `stop_ids`.
// Returns the request id (>= 0) or -1 on invalid input.
VGRE_PUBLIC_API int vgre_lm_batch_add(vgre_lm_batch* b, const int* prompt, int prompt_len,
                                      int n_new, float temperature, int top_k, float top_p,
                                      float repetition_penalty, unsigned seed,
                                      const int* stop_ids, int n_stop);
// One step. Writes up to `cap` events as parallel arrays (request id, token or
// -1, finished flag) and returns how many were written, or -1 on error. A step
// produces at most one event per active request, so cap >= active is enough.
VGRE_PUBLIC_API int vgre_lm_batch_step(vgre_lm_batch* b, int* ids, int* tokens, int* finished,
                                       int cap);
VGRE_PUBLIC_API void vgre_lm_batch_cancel(vgre_lm_batch* b, int id);
VGRE_PUBLIC_API int vgre_lm_batch_active(const vgre_lm_batch* b);

// Checkpoint I/O (standard safetensors). Return 1 on success, 0 on failure.
VGRE_PUBLIC_API int vgre_lm_save(vgre_lm* m, const char* path);
VGRE_PUBLIC_API int vgre_lm_load(vgre_lm* m, const char* path);

// Load a Hugging Face Llama-family safetensors checkpoint into a model whose
// dims already match it (create with the checkpoint's vocab/n_layer/d_model/
// n_head/d_ff and tie_embeddings). Handles the HF transpose, RoPE convention, and
// grouped-query attention. Returns 1 on success, 0 on failure.
VGRE_PUBLIC_API int vgre_lm_load_llama(vgre_lm* m, const char* path);

// Load a llama.cpp GGUF checkpoint (quantized tensors dequantized to f32) into a
// model whose dims already match it. Returns 1 on success, 0 on failure.
VGRE_PUBLIC_API int vgre_lm_load_gguf(vgre_lm* m, const char* path);

// ── BPE tokenizer ────────────────────────────────────────────────────────────
typedef struct vgre_bpe vgre_bpe;

VGRE_PUBLIC_API vgre_bpe* vgre_bpe_create(void);
VGRE_PUBLIC_API void      vgre_bpe_free(vgre_bpe* t);
VGRE_PUBLIC_API void      vgre_bpe_train(vgre_bpe* t, const char* corpus, int num_merges);
VGRE_PUBLIC_API int       vgre_bpe_vocab_size(const vgre_bpe* t);
// Load a Hugging Face `tokenizer.json` (byte-level BPE family: GPT-2/Whisper,
// Llama-3, Qwen, Phi, DeepSeek, …) including special tokens. After a successful
// load, vgre_bpe_encode/decode emit/consume that model's exact ids. Returns 1
// on success, 0 on failure (unsupported model type is a failure, not a guess).
VGRE_PUBLIC_API int       vgre_bpe_load_hf(vgre_bpe* t, const char* tokenizer_json_path);
// Load the two-file GPT-2 form (vocab.json + merges.txt). Returns 1/0.
VGRE_PUBLIC_API int       vgre_bpe_load_gpt2(vgre_bpe* t, const char* vocab_json_path,
                                             const char* merges_txt_path);
// Id of an added/special token (e.g. "<|im_end|>") after load_hf; -1 if absent.
VGRE_PUBLIC_API int       vgre_bpe_special_id(const vgre_bpe* t, const char* content);
// Encode `text` to token ids; writes up to max_out ids; returns count (or -1).
VGRE_PUBLIC_API int       vgre_bpe_encode(const vgre_bpe* t, const char* text,
                                          int* out, int max_out);
// Decode ids to UTF-8 into out (NUL-terminated, truncated to max_out); returns
// the number of bytes written (excluding NUL), or -1.
VGRE_PUBLIC_API int       vgre_bpe_decode(const vgre_bpe* t, const int* ids, int n,
                                          char* out, int max_out);

// ── Premium tokenizer surface: structured errors, checked APIs, introspection ─
// All error codes below are the integer values of vgre::xla::TokenizerError
// (0 == ok). vgre_bpe_error_string maps any code to a stable name.

// Reset to the pristine base state: 256 single-byte tokens, no merges, no
// GPT-2/HF mapping, no special tokens, no error. Lets one instance be reused to
// load a different model with zero carryover.
VGRE_PUBLIC_API void        vgre_bpe_reset(vgre_bpe* t);
// Code / message of the most recent operation on `t` (message never NULL).
VGRE_PUBLIC_API int         vgre_bpe_last_error(const vgre_bpe* t);
VGRE_PUBLIC_API const char* vgre_bpe_last_error_message(const vgre_bpe* t);
// Stable, human-readable name for an error code (never NULL).
VGRE_PUBLIC_API const char* vgre_bpe_error_string(int code);
// Validate the loaded tokenizer state (byte<->id inverse maps, no duplicate ids,
// invertible byte-level table). 1 if consistent, else 0 with last_error set.
VGRE_PUBLIC_API int         vgre_bpe_validate(const vgre_bpe* t);
// Strict RFC 3629 UTF-8 validation of `len` bytes: rejects overlong forms,
// surrogate codepoints and values above U+10FFFF. Returns 1 if valid, else 0
// with *why (nullable) = the TokenizerError code and *at_byte (nullable) = the
// byte offset of the first offending sequence. Independent of any loaded model.
VGRE_PUBLIC_API int         vgre_bpe_is_valid_utf8(const char* data, int len,
                                                   int* why, int* at_byte);
// Checked encode/decode: same tokenization as vgre_bpe_encode/decode, but the
// input is validated (encode: valid UTF-8 + no byte lost to the model vocab;
// decode: every id resolvable) and failures return -1 with last_error set,
// instead of best-effort. On encode success returns the id count (writing up to
// max_out); on decode success the byte count (NUL-terminated, up to max_out).
VGRE_PUBLIC_API int         vgre_bpe_encode_checked(vgre_bpe* t, const char* text,
                                                    int* out, int max_out);
VGRE_PUBLIC_API int         vgre_bpe_decode_checked(vgre_bpe* t, const int* ids, int n,
                                                    char* out, int max_out);
// Number of HF added/special tokens (after a successful load_hf).
VGRE_PUBLIC_API int         vgre_bpe_added_token_count(const vgre_bpe* t);
// Metadata for added token `index` in [0, count). Copies `content` (NUL-
// terminated, truncated to content_cap); every out pointer is nullable and
// flag outputs receive 0/1. Returns 1 on success, 0 if index is out of range.
VGRE_PUBLIC_API int         vgre_bpe_added_token(const vgre_bpe* t, int index,
                                                 char* content, int content_cap, int* id,
                                                 int* special, int* lstrip, int* rstrip,
                                                 int* single_word, int* normalized);

#ifdef __cplusplus
}
#endif

#endif  // VGRE_XLA_MODEL_C_API_H
