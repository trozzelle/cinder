# Cinder Stage 2b.3a Design Spec: OpenAI Streaming Server (`cinder-serve`), MLX Affine Safetensors Loader, & Hybrid Prefix Cache

**Date:** 2026-11-30  
**Status:** Approved (Approach A — Unified `ModelStore` + Interleaved-Block MLX Affine + Zero-Dependency `cinder-serve`)  
**Branch:** `feat/stage2b3a-serve-mlx-prefix` (stacked on `feat/stage2b2-moe-qwen4exp-spec`)

---

## 1. Goals & Scope

Promote `cinder-infer` from a single-request GGUF CLI into a daily-driver dual-GPU inference runtime and OpenAI-compatible HTTP server (`build/cinder-serve`) supporting both **GGUF** and native **MLX Affine safetensors** checkpoints across Apple Silicon Metal 4 and AMD Radeon AI PRO R9700 (`gfx1201`) with **SIP enabled** and **`0`-byte DART leaks**:

1. **Unified `ModelStore` & Native MLX Affine Safetensors Loader (`engine/model_store.h`, `engine/mlx_safetensors.{h,cpp}`, `engine/json.{h,cpp}`):**
   - Load single-file and multi-shard (`model.safetensors.index.json`) MLX Affine checkpoints directly from a model directory (or `.safetensors` file) alongside existing single/multi-shard GGUF files.
   - Support **4-bit and 8-bit MLX Affine quantization** at **`group_size` 32, 64, and 128**, including **per-tensor mixed-bit overrides** (e.g., `BF16` or `8-bit` `embed_tokens`/`lm_head` with `4-bit` trunk) across all existing Cinder architectures (`llama`, `qwen2`, `qwen3`, `qwen35`, `qwen35moe`, `qwen4exp`).
   - Support HuggingFace `tokenizer.json` + `tokenizer_config.json` (BPE and Unigram) directly inside `engine/tokenizer.{h,cpp}`.
2. **Hybrid Turn & System-Prompt Prefix Cache (`engine/prefix_cache.{h,cpp}`):**
   - Bounded LRU host-RAM snapshot cache storing both FullAttention KV slices (`0..pos`, plus QSA indexer keys for `qwen4exp`) and recurrent states (`conv1d` + DeltaNet `S` + `qwen4exp` PLE conv1d + MTP KV) at exact token boundaries.
   - Automatic checkpointing at **system-prompt boundaries** and **end-of-turn boundaries** so multi-turn chat and shared system prompts reuse cached state across `single-*`, `layer-split`, `expert-split`, and `speculative` (external + native MTP) modes with bit-exact parity and `0` DART slab pressure.
3. **OpenAI HTTP/SSE Server (`build/cinder-serve`) & Ecosystem Integration (`engine/server.{h,cpp}`, `engine/reasoning_parser.h`, `engine/serve_main.cpp`, `tools/cinder_dock_agent.py`):**
   - Zero-dependency C++20 POSIX HTTP/1.1 server exposing `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/status`, and Prometheus `/metrics`.
   - SSE token streaming (`stream: true`, `stream_options.include_usage`), incremental `<think>...</think>` → `reasoning_content` splitting, stop-sequence holdback, per-request sampling overrides, immediate cancellation on client socket disconnect, clean `SIGTERM`/`SIGINT` drain for `llama-swap`, and Negent Dockr telemetry support in `tools/cinder_dock_agent.py`.

**Explicitly Deferred to Stage 2b.3b:** Multi-request continuous batching (simultaneous multi-sequence GPU batch slots and paged/radix KV memory). Stage 2b.3a serves concurrent HTTP clients cleanly via a bounded FIFO queue with a single persistent engine worker thread and fast prefix-cache reuse.

---

## 2. Architecture & Module Decomposition

```
  build/cinder-serve (engine/serve_main.cpp)      build/cinder-infer (engine/main.cpp)
         │                                                │
         ├── engine/server.{h,cpp}                        │
         │     • POSIX HTTP/1.1 + SSE + poll()            │
         │     • /health, /v1/models, /v1/status, /metrics│
         │     • /v1/chat/completions, /v1/completions    │
         │     • Bounded FIFO queue + disconnect cancel   │
         │     • engine/reasoning_parser.h (<think>)      │
         │                                                │
         ├── engine/json.{h,cpp} ◄────────────────────────┼── shared zero-dep JSON parser/writer
         │                                                │
         └──────────────────────────┬─────────────────────┘
                                    ▼
                         engine/scheduler.{h,cpp}  (DualGpuEngine)
                           ├── engine/prefix_cache.{h,cpp} (LRU host state snapshots)
                           ├── engine/tokenizer.{h,cpp}    (GGUF + HF tokenizer.json)
                           ├── engine/model_store.h        (read-only weight seam)
                           │     ├── engine/gguf.{h,cpp}            (Adapter 1: GGUF v2/v3)
                           │     └── engine/mlx_safetensors.{h,cpp} (Adapter 2: MLX Affine)
                           └── engine/backend.h            (CpuRef, Metal 4, R9700 HIP 7)
                                 ├── engine/quant.h + kernels/metal_ops.metal
                                 └── engine/kernels/r9700_ops.hip
```

### Key Decoupling Rules
- `engine/json.{h,cpp}`, `engine/reasoning_parser.h`, `engine/prefix_cache.{h,cpp}`, and `engine/mlx_safetensors.{h,cpp}` have **zero Metal or HIP dependencies** and are unit-tested offline under ASan/UBSan.
- `ComputeBackend::load_model()` takes `const ModelStore &store` instead of `const GgufFile &`, keeping GGUF and MLX loading 100% unified across `CpuRefBackend`, `MetalBackend`, and `HipBackend`.
- `build/cinder-serve` links the exact same engine object files as `build/cinder-infer` plus `server.o` and `serve_main.o` (no external HTTP/JSON libraries).

---

## 3. Section 1: Unified `ModelStore` & MLX Affine Safetensors Loader

### 3.1 `ModelStore` Interface (`engine/model_store.h`)

```cpp
class ModelStore {
public:
	virtual ~ModelStore() = default;

	virtual bool   is_open() const = 0;
	virtual size_t file_size() const = 0;
	virtual size_t shard_count() const = 0;

	virtual const TensorView *find_tensor(const std::string &name) const = 0;
	virtual int parse_model_config(ModelConfig &out, std::string *err = nullptr) const = 0;
	virtual int load_tokenizer(Tokenizer &tok, std::string *err = nullptr) const = 0;

	/*
	 * Obtain contiguous raw bytes matching tv.type and tv.dims for upload or CPU read.
	 * For direct mmap tensors (all GGUF tensors, unquantized contiguous MLX tensors),
	 * returns *out_ptr = tv.data with zero copies.
	 * For transformed MLX tensors (interleaved affine blocks, +1.0 RMSNorm, -exp(A_log),
	 * transposed conv1d, or stacked per-expert MoE slices), populates scratch and sets
	 * *out_ptr = scratch.data().
	 */
	virtual int materialize_tensor(const TensorView &tv,
				       std::vector<uint8_t> &scratch,
				       const uint8_t **out_ptr,
				       size_t *out_nbytes) const = 0;
};

/* Auto-detects GGUF file vs MLX safetensors directory/file. */
int open_model_store(const std::string &path,
		     std::unique_ptr<ModelStore> &out,
		     std::string *err = nullptr);
```

- **`GgufFile`** inherits `ModelStore`; `load_tokenizer()` delegates to `Tokenizer::load_from_gguf(*this, err)` and `materialize_tensor()` returns `tv.data`/`tv.nbytes` directly.
- **`MlxSafetensorsStore`** opens a model directory containing `config.json` + either `model.safetensors` or `model.safetensors.index.json` + sharded `*.safetensors` (or a direct path to a `.safetensors` file inside that directory). Each shard is validated (8-byte little-endian JSON header length bounded to `64 MiB`, every tensor's `[begin, end)` data offset verified within shard file bounds) and `mmap`'d read-only.

### 3.2 Interleaved-Block MLX Affine Quant Formats (`engine/model_config.h`, `engine/quant.h`)

Add 6 contiguous block types to `GgmlType` (IDs `100..105`, outside GGML's wire namespace):

| `GgmlType` | ID | Block Elements (`G`) | Layout per Block | Block Bytes |
|---|---:|---:|---|---:|
| `MLX_Q4_G32` | 100 | 32 | `float scale; float bias; uint32_t qs[4];` | `24 B` |
| `MLX_Q4_G64` | 101 | 64 | `float scale; float bias; uint32_t qs[8];` | `40 B` |
| `MLX_Q4_G128` | 102 | 128 | `float scale; float bias; uint32_t qs[16];` | `72 B` |
| `MLX_Q8_G32` | 103 | 32 | `float scale; float bias; uint32_t qs[8];` | `40 B` |
| `MLX_Q8_G64` | 104 | 64 | `float scale; float bias; uint32_t qs[16];` | `72 B` |
| `MLX_Q8_G128` | 105 | 128 | `float scale; float bias; uint32_t qs[32];` | `136 B` |

- Storing `(float scale, float bias)` at the head of each block guarantees:
  1. **Zero precision loss** when converting either `BF16` or `F16` MLX `scales`/`biases` tensors.
  2. **4-byte/8-byte natural alignment** for all `uint32_t qs[]` loads on ARM64, Metal 4, and R9700 `gfx1201`.
  3. **Single-stream memory locality** in decode GEMV and MoE kernels without expanding `GpuWeight` or kernel buffer bindings.
- **Exact MLX Affine dequantization:**
  - 4-bit: for element `i in [0, G)`, `uint32_t q = (qs[i >> 3] >> ((i & 7u) * 4u)) & 0xFu; float w = fmaf((float)q, scale, bias);`
  - 8-bit: for element `i in [0, G)`, `uint32_t q = (qs[i >> 2] >> ((i & 3u) * 8u)) & 0xFFu; float w = fmaf((float)q, scale, bias);`
- **Per-tensor mixed-bit auto-detection:** Whenever a safetensors weight key `<prefix>.weight` (dtype `U32`) has sibling `<prefix>.scales` and `<prefix>.biases`, compute:
  - `scale_cols = scales.shape.back()`
  - `weight_cols = weight.shape.back()`
  - Infer `(bits, group_size)` directly from `in_dim` (using per-layer `quantization` override if present, else `weight_cols` and `scale_cols` ratio: `pack = in_dim / weight_cols` → `bits = 32 / pack`, `group_size = in_dim / scale_cols`), rejecting unsupported `(bits, group_size)` cleanly with `-EINVAL`.
  - Unquantized tensors (`F32`, `F16`, `BF16`) map directly to `GgmlType::F32`/`F16`/`BF16` without repacking.
- **Streaming upload:** `Backend::load_model()` reuses one temporary `std::vector<uint8_t> scratch` across all tensors and calls `store.materialize_tensor(tv, scratch, &ptr, &nbytes)` immediately before uploading into GPU memory (or storing in `CpuRefBackend`), bounding temporary host overhead to the single largest tensor.

### 3.3 HF/MLX Config, Tensor Mapping & Numerical Normalizations

- **Config parsing (`config.json`):** Reads top-level or nested `text_config` (used by VLM-wrapped checkpoints such as `Qwen3_5ForConditionalGeneration`). Maps `model_type` (`llama`, `qwen2`, `qwen3`, `qwen3_5`/`qwen3_5_text`, `qwen3_5_moe`/`qwen3_5_moe_text`, `qwen4_exp`/`qwen3_8_next` / `qwen4exp`) to `ArchKind`, reads `rope_parameters` / `rope_theta` / `partial_rotary_factor`, `layer_types` / `full_attention_interval`, `linear_*` DeltaNet parameters, MoE fields (`num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `shared_expert_intermediate_size`), and `tie_word_embeddings`.
- **Canonical name mapping:** Strips optional `language_model.` and `model.` prefixes, ignores vision-tower tensors (`vision_tower.*`, `visual.*`, `mm_projector.*`), and maps HF/MLX names to Cinder's canonical GGUF names:
  - `embed_tokens` → `token_embd.weight`; `norm` → `output_norm.weight`; `lm_head` → `output.weight`
  - `layers.{l}.input_layernorm` → `blk.{l}.attn_norm.weight`; `post_attention_layernorm` → `blk.{l}.post_attention_norm.weight`
  - Full attention: `self_attn.{q,k,v,o}_proj` → `blk.{l}.attn_{q,k,v,output}.weight` (+ `.bias` if present); `self_attn.{q,k}_norm` → `blk.{l}.attn_{q,k}_norm.weight`
  - Linear attention (`qwen35`/`qwen35moe`/`qwen4exp`): `linear_attn.in_proj_qkv` → `blk.{l}.attn_qkv.weight`; `in_proj_z` → `blk.{l}.attn_gate.weight`; `in_proj_a` → `blk.{l}.ssm_alpha.weight`; `in_proj_b` → `blk.{l}.ssm_beta.weight`; `out_proj` → `blk.{l}.ssm_out.weight`; `conv1d.weight` → `blk.{l}.ssm_conv1d.weight`; `A_log` → `blk.{l}.ssm_a`; `dt_bias` → `blk.{l}.ssm_dt.bias`; `norm.weight` → `blk.{l}.ssm_norm.weight`
  - Dense MLP: `mlp.{gate,up,down}_proj` → `blk.{l}.ffn_{gate,up,down}.weight`
  - MoE: `mlp.gate` → `blk.{l}.ffn_gate_inp.weight`; `mlp.switch_mlp.{gate,up,down}_proj` (3D `[E, out, in]`) OR per-expert `mlp.experts.{e}.{gate,up,down}_proj` → `blk.{l}.ffn_{gate,up,down}_exps.weight`; `mlp.shared_expert_gate` → `blk.{l}.ffn_gate_inp_shexp.weight`; `mlp.shared_expert.{gate,up,down}_proj` → `blk.{l}.ffn_{gate,up,down}_shexp.weight`
  - MTP (`mtp.*` / `language_model.mtp.*`): mapped to `blk.{n_layers}.nextn.*` so embedded MLX MTP blocks work with `--draft-mode mtp`.
- **Exact numerical transforms in `materialize_tensor()`:**
  1. **Zero-centered RMSNorm (`qwen35`/`qwen35moe`/`qwen4exp`):** Convert `input_layernorm`, `post_attention_layernorm`, `attn_q_norm`, `attn_k_norm`, and `output_norm` to `F32` with `+1.0f` added per element. Leave `ssm_norm.weight` (`Qwen3_5RMSNormGated`) raw (no `+1.0f`).
  2. **`A_log` → `ssm_a`:** Convert `linear_attn.A_log` to `F32` as `-expf(val)` so `gated_delta_net` executes the exact same `decay = expf(ssm_a * softplus(alpha + dt_bias))` path as GGUF.
  3. **`conv1d.weight` layout:** Transpose HF `[C, K, 1]` (or `[C, 1, K]`) to Cinder's `[K, C]` `F32` layout (`dims = {K, C}`).
  4. **GGML `dims[]` reversal:** Reverse safetensors row-major `[out, in]` (or `[E, out, in]`) to GGML innermost-first `{in, out}` (or `{in, out, E}`) so all backend shape checks remain identical.

### 3.4 HuggingFace Tokenizer Loader (`engine/tokenizer.{h,cpp}`)
Add `Tokenizer::load_from_hf_json(const std::string &dir_path, const ModelConfig &cfg, std::string *err)`:
- Reads `tokenizer.json` (`model.type` = `BPE` or `Unigram`, `model.vocab`, `model.merges` supporting both `"a b"` string entries and `["a", "b"]` pair arrays, and `added_tokens[]` special tokens) plus `tokenizer_config.json` (`bos_token`, `eos_token`, `eos_token_id` scalar or array, `chat_template` detection for ChatML vs Llama-3).
- Populates the exact same internal vocab, merge-rank, byte-level BPE, and special-token tables as `load_from_gguf()`, so `encode()`, `decode()`, `format_chat()`, and `is_eos()` behave identically for GGUF and MLX.

### 3.5 GPU & CPU Kernel Extensions
- **`engine/quant.h`:** Add `dequant_row_mlx_q4_g{32,64,128}`, `dequant_row_mlx_q8_g{32,64,128}`, and `vec_dot_mlx_q{4,8}_g{32,64,128}` shared by `CpuRefBackend`.
- **`engine/kernels/metal_ops.metal` & `engine/backend_metal.mm`:** Add vectorized `MLX_Q4_G{32,64,128}` and `MLX_Q8_G{32,64,128}` branches to `embed_lookup`, `linear_proj` (decode GEMV + batched prefill GEMM), `moe_gate_up_swiglu`, and `moe_down_weighted_reduce`.
- **`engine/kernels/r9700_ops.hip` & `engine/backend_hip.cpp`:** Add matching wave32 vectorized `MLX_Q4_G{32,64,128}` and `MLX_Q8_G{32,64,128}` branches to `embed_lookup`, `linear_proj`, `moe_gate_up_swiglu`, and `moe_down_weighted_reduce` (compiled into `build/engine/r9700_ops.hsaco` via `scripts/cinder-hipcc.sh`).

---

## 4. Section 2: Hybrid Turn & System-Prompt Prefix Cache (`engine/prefix_cache.{h,cpp}`)

### 4.1 Backend Snapshot Seam (`engine/backend.h`)

```cpp
struct StateSnapshot {
	uint32_t             seq_len = 0u;
	std::vector<uint8_t> payload;
	std::vector<int32_t> ple_tail_tokens;
	bool empty() const { return seq_len == 0u && payload.empty(); }
};
```

Add two virtual methods to `ComputeBackend`:
- `virtual int capture_state_snapshot(uint32_t seq_len, StateSnapshot &out)`
- `virtual int restore_state_snapshot(const StateSnapshot &snap)`

Implementation across `CpuRefBackend`, `MetalBackend`, and `HipBackend`:
- Serializes a validated binary header (`magic`, `version`, `layer_start`, `layer_end`, `seq_len`, `has_mtp`, `mtp_seq_len`) followed by every owned layer's state:
  - `FullAttention`: `K[0..seq_len)` + `V[0..seq_len)` (`FP16`) + `QSA` indexer keys `0..seq_len` (when `qsa_compress_ratio(l) > 0`).
  - `LinearAttention`: `conv_state` (`FP32`) + DeltaNet `S` (`FP32`) + `PLE` rolling conv1d state (when `is_ple_layer(l)`).
  - Embedded/standalone MTP block (when loaded on this backend): MTP `K[0..mtp_seq_len)` + `V[0..mtp_seq_len)`.
- `HipBackend` transfers snapshots via `hipMemcpyAsync` over its non-blocking stream and a reusable host buffer (zero new DART slab allocations). `MetalBackend` reads/writes its `StorageModeShared` buffers directly after `sync()`.

### 4.2 `PrefixCache` Policy (`engine/prefix_cache.{h,cpp}`)

Configured via `EngineOptions::prefix_cache_slots` (default `4`, `0` = disabled) and `EngineOptions::prefix_cache_mb` (default `4096` MiB):

- **Exact-prefix lookup (`find_best_match`):**
  - Given `prompt_ids` of length `L` (`L >= 2`) and `is_hybrid` (`cfg.arch == Qwen35 || Qwen35Moe || Qwen4Exp`):
  - For **hybrid models**, an entry matches iff `entry.tokens.size() < L` and `entry.tokens` equals `prompt_ids[0..entry.tokens.size())` verbatim. Returns the entry with maximum `entry.tokens.size()`.
  - For **pure full-attention models** (`Llama`/`Qwen2`/`Qwen3`), also allows partial prefix matches `M = common_prefix_len(entry.tokens, prompt_ids)` capped at `L - 1`, restoring KV `[0..M)`.
- **Automatic checkpoint capture in `DualGpuEngine::generate()`:**
  1. **System-prompt checkpoint:** When `GenerateRequest::prefix_checkpoint_pos` lies strictly inside `(cached_prefix_len, prompt_ids.size())`, prefill splits at `prefix_checkpoint_pos`: prefill `[cached_prefix_len .. prefix_checkpoint_pos)`, capture `(primary_, secondary_)` snapshots into `PrefixCache` under `prompt_ids[0..prefix_checkpoint_pos)`, then continue prefilling `[prefix_checkpoint_pos .. prompt_ids.size())`.
  2. **End-of-turn checkpoint:** When generation finishes normally (not cancelled, and total sequence length `<= context_len`), capture `(primary_, secondary_)` snapshots under `prompt_ids + generated_ids` (if `generated_ids` is non-empty, else `prompt_ids`).
- **Mode coverage:**
  - Enabled across `single-cpu`, `single-metal`, `single-hip`, `layer-split`, `expert-split`, and `speculative` (both external drafter and native MTP — capturing both `primary_` and `secondary_` states in lockstep, with `mtp_seq_len = seq_len - 1` matching MTP's shifted KV cache).
  - Automatically bypassed in `prefill-decode` mode (returns `prefix_cache_hit = false`).
- **LRU eviction:** After every insert, evict least-recently-used entries until `entries.size() <= max_slots` and `total_bytes <= max_bytes`. If a single snapshot exceeds `max_bytes`, skip caching it cleanly without error.
- **Stats:** `RunStats` records `bool prefix_cache_hit`, `uint32_t cached_prompt_tokens`, and `uint32_t prefill_tokens_computed`.

---

## 5. Section 3: OpenAI HTTP/SSE Server (`build/cinder-serve`) & Ecosystem Integration

### 5.1 CLI & Process Lifecycle (`engine/serve_main.cpp`)
`build/cinder-serve` accepts all `cinder-infer` model/dual-GPU/speculative/prefix-cache flags plus server flags:
- `--host <addr>` (default `127.0.0.1`)
- `--port <port>` (default `18080`)
- `--model-alias <name>` (default basename of `--model`, advertised in `/v1/models` and `/v1/status`)
- `--max-queue <N>` (default `16`)
- `--reasoning-format {auto|deepseek|none}` (default `auto`: enables `<think>...</think>` splitting for Qwen3/3.5/3.6/3.8)
- `--default-enable-thinking {true|false}` (default `true` for Qwen3/3.5/3.6/3.8)

**Startup & `llama-swap` `SIGTERM` Hygiene:**
1. Bind and listen on `host:port` immediately with `SO_REUSEADDR` and `FD_CLOEXEC`, setting server phase to `loading` (`/health` returns `503 {"status":"loading"}` while weights load).
2. Spawn the dedicated **Engine Worker Thread**, which runs `DualGpuEngine::init()` (ensuring `hipSetDevice(0)` stays bound on the worker thread) and transitions phase to `ready` (`/health` returns `200`).
3. Install a non-blocking `FD_CLOEXEC` self-pipe for `SIGINT`/`SIGTERM`. On signal: wake the `poll()` accept loop, reject new requests with `503`, set the active request's `cancel_flag = true`, join the worker thread (which executes `DualGpuEngine::shutdown()` releasing `MTLBuffer`s before `hipHostFree`), close listening/client sockets, and exit `0` with `0` leaked DART allocations.

### 5.2 HTTP/1.1 Transport, Queue & Request Handling (`engine/server.{h,cpp}`)
- Zero-dependency POSIX sockets (`SO_NOSIGPIPE`, `TCP_NODELAY`, `16 MiB` max body cap, `30 s` header/body read timeout, `HTTP/1.1` with `Connection: close` and `Transfer-Encoding: chunked` for SSE).
- Per-connection handler parses HTTP request line/headers/body, serves lightweight metadata routes (`/health`, `/v1/models`, `/v1/status`, `/metrics`, `OPTIONS` CORS preflight) immediately without blocking on inference, and enqueues generation requests onto the bounded FIFO `InferenceQueue`.
- **Client-disconnect cancellation:** While waiting for or streaming tokens, the connection handler monitors the client socket (`poll()` for `POLLHUP`/`POLLERR` + `send()` `EPIPE`/`ECONNRESET`). On disconnect, sets `req->cancel_flag.store(true)` so `DualGpuEngine::generate()` halts on the very next token without corrupting GPU state.

### 5.3 OpenAI Endpoints & Streaming Reasoning Parser (`engine/reasoning_parser.h`)
- **`POST /v1/chat/completions`:**
  - Parses `model`, `messages` (`role` = `system`/`user`/`assistant`, string or array of `{type:"text", text:"..."}` parts), `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop` (string or array up to 8 entries), `stream`, `stream_options.include_usage`, and `chat_template_kwargs.enable_thinking`.
  - Renders ChatML (Qwen2/3/3.5/3.6/3.8) or Llama-3 chat prompt via `Tokenizer::format_messages()`, recording exact `prefix_checkpoint_pos` at the end of leading `system` messages for Section 2's prefix cache.
  - **Incremental `<think>...</think>` parser (`ReasoningStreamParser`):** State machine (`Init` / `InThink` / `InContent`) with a small pending tag-prefix buffer so partial tag splits across tokens (`"<"`, `"thi"`, `"nk>"`, `"</"`, `"think>"`) never leak into `content` or `reasoning_content`. Routes thinking deltas to `delta.reasoning_content` and normal deltas to `delta.content` (and `message.reasoning_content` / `message.content` for `stream: false`).
  - **Stop-sequence holdback:** Holds at most `max_stop_len - 1` trailing bytes before emitting each delta; if a stop sequence matches, trims it cleanly, sets `finish_reason: "stop"`, and halts generation.
  - **SSE framing:** Emits `data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...}\n\n`, optional final usage chunk when `stream_options.include_usage == true`, and terminal `data: [DONE]\n\n`.
- **`POST /v1/completions`:** Raw prompt completion supporting `prompt` (string), `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `echo`, and `stream`.
- **`GET /v1/models`:** Returns OpenAI `list` payload containing the loaded `--model-alias`.
- **`GET /health`:** Returns `503 {"status":"loading"}` during init, `500 {"status":"error","error":"..."}` on fatal load failure, or `200 {"status":"ok","model":"...","mode":"...","zero_copy":...}`.

### 5.4 Telemetry (`/v1/status`, `/metrics`) & Negent Dockr Agent (`tools/cinder_dock_agent.py`)
- **`GET /v1/status`:**
  ```json
  {
    "object": "list",
    "data": [{
      "id": "<model_alias>",
      "cinder": {
        "registration": "ready",
        "mode": "speculative",
        "zero_copy": true,
        "status": {
          "phase": "idle",
          "active_requests": 0,
          "queued_requests": 0
        },
        "prefix_cache": {
          "entries": 2,
          "bytes": 134217728,
          "hits": 5,
          "misses": 2
        }
      }
    }]
  }
  ```
- **`GET /metrics` (Prometheus text exposition format):**
  - `cinder_serve_requests_total`
  - `cinder_serve_active_requests`
  - `cinder_serve_queued_requests`
  - `cinder_serve_prompt_tokens_total`
  - `cinder_serve_output_tokens_total`
  - `cinder_serve_request_duration_seconds_sum`
  - `cinder_serve_prefix_cache_hits_total`
  - `cinder_serve_prefix_cache_tokens_total`
  - `cinder_serve_spec_drafted_total`
  - `cinder_serve_spec_accepted_total`
- **`tools/cinder_dock_agent.py` update:** Extend `LoomMetricsTracker::update()` to recognize both `loom` and `cinder` status blocks in `/v1/status` AND both `loom_serve_*` and `cinder_serve_*` Prometheus metric names (`cinder_serve_output_tokens_total`, `cinder_serve_request_duration_seconds_sum`, `cinder_serve_active_requests`), preserving 100% backward compatibility with `loom-serve`.

---

## 6. Verification Gates

### 6.1 Offline Gate (Any Apple Silicon Mac, Zero eGPU Required, ASan/UBSan Clean)
1. **`tests/test_engine_mlx.cpp` (`make test-engine-mlx` + `make test-asan`):**
   - Synthetic MLX safetensors generator writing `config.json`, `tokenizer.json`, `tokenizer_config.json`, and both single-shard and 2-shard (`model.safetensors.index.json`) safetensors files.
   - Tests all 6 MLX quant types (`MLX_Q4_G32/64/128`, `MLX_Q8_G32/64/128`), `F16`/`BF16` scales & biases, mixed-bit head+trunk overrides, and corrupt/truncated safetensors header rejection.
   - Verifies exact numeric match against direct MLX affine math (`q * scale + bias`) and `CpuRef` vs `Metal 4` parity (`< 1e-3` max logit error, 100% greedy token match) on synthetic `qwen3`, `qwen35` (including `+1.0` RMSNorm, `-exp(A_log)`, `[C, K, 1]` conv1d), `qwen35moe` (`switch_mlp` + `expert-split`), and `qwen4exp`.
   - Verifies HF `tokenizer.json` BPE round-trip, special tokens, and ChatML formatting.
2. **`tests/test_engine_serve.cpp` (`make test-engine-serve` + `make test-asan`):**
   - JSON parser/serializer edge cases (escapes, UTF-8, nested objects/arrays, malformed input rejection).
   - `ReasoningStreamParser` unit tests splitting `<think>...</think>` across 1-byte and arbitrary token boundaries, plus unclosed/absent tags.
   - Stop-sequence holdback unit tests.
   - Hybrid `PrefixCache` parity tests (`qwen35` and `qwen35moe`): system-prompt checkpoint hit and multi-turn hit produce **bit-exact** greedy tokens and `< 1e-5` logit parity vs uncached full prefill, plus LRU slot & byte-cap eviction tests.
   - Live loopback HTTP/SSE tests against `cinder-serve` (`CpuRef` / `Metal`): `/health`, `/v1/models`, `/v1/chat/completions` (streaming SSE + `reasoning_content` + `include_usage`, and non-streaming), `/v1/completions`, `/v1/status`, `/metrics`, mid-stream disconnect cancellation, queue full `503`, and clean `SIGTERM` exit.
3. **`tests/test_cinder_dock_agent.py`:** Add unit tests verifying `cinder_serve_*` Prometheus & `/v1/status` tracking alongside existing `loom-serve` tests.
4. **Full Regression Suite:** All existing C, C++, ASan/UBSan, and Python suites remain 100% passing.

### 6.2 Live M5 Ultra + AMD R9700 Hardware Gate (SIP ON, `0` Leaked DART Allocations)
1. **Real MLX Affine Checkpoint (`mlx-community/Qwen3.5-0.8B-4bit`):**
   - Run `build/cinder-infer` directly on the MLX directory across `single-metal`, `single-hip`, `layer-split` (`R9700 → M5 Ultra`), `prefill-decode`, and `speculative` modes.
   - Confirm coherent English output, 100% identical greedy tokens across `Metal 4` and `R9700 gfx1201` (`< 2e-3` top-1 logit delta), and `0` leaked DART allocations.
2. **Live Dual-GPU `build/cinder-serve` (`Qwen3.6-35B-A3B` native MTP `R9700 → M5 Ultra` AND `Qwen3.8-Flash-Next` 177B standalone MTP):**
   - Verify `/health` (`503` loading → `200` ready), `/v1/models`, streaming & non-streaming `/v1/chat/completions` with `<think>` → `reasoning_content`, multi-turn **prefix-cache hit** (verifying TTFT drop and identical output), mid-stream client disconnect cancellation, `/v1/status` + `/metrics` parsed cleanly by `tools/cinder_dock_agent.py`, and `SIGTERM` shutdown with exact `0` leaked DART allocations on `cinder-stat`.

---

## 7. Build & Documentation Integration
- **`Makefile`:** Add `build/cinder-serve` target (`make serve` + included in `make engine`), `test-engine-mlx`, `test-engine-serve`, and wire both new offline test suites into `make test-asan`.
- **Docs:** Update `README.md`, `CONTEXT.md`, and `docs/DESIGN.md` with Stage 2b.3a `cinder-serve`, MLX Affine safetensors, prefix caching, `llama-swap` example snippet, and live verified M5 Ultra + R9700 numbers.
