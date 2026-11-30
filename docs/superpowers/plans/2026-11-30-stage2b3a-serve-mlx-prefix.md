# Cinder Stage 2b.3a Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver Stage 2b.3a of `cinder-infer` — unified `ModelStore` with native MLX Affine safetensors (`4-bit`/`8-bit`, `group_size` `32`/`64`/`128`, mixed-bit overrides, HF `tokenizer.json`), bounded LRU hybrid turn & system-prompt `PrefixCache`, and zero-dependency OpenAI HTTP/SSE server (`build/cinder-serve`) with `<think>` reasoning parsing, client-disconnect cancellation, `llama-swap` `SIGTERM` hygiene, and Negent Dockr `/v1/status` + `/metrics` telemetry.

**Architecture:** Introduce a read-only `ModelStore` seam implemented by both `GgufFile` and `MlxSafetensorsStore` so `CpuRefBackend`, `MetalBackend`, and `HipBackend` load GGUF and MLX identically while streaming MLX `(weight, scales, biases)` triplets into cache-friendly contiguous interleaved blocks (`MLX_Q4_G{32,64,128}`, `MLX_Q8_G{32,64,128}`) and applying exact Qwen3.5+ normalizations (`+1.0` zero-centered RMSNorm, `-exp(A_log)`, `[C,K,1] -> [K,C]` conv1d). Layer a bounded host-RAM `PrefixCache` onto `DualGpuEngine` via `ComputeBackend::{capture,restore}_state_snapshot`, and expose it over a zero-dependency POSIX HTTP/1.1 + SSE server (`build/cinder-serve`) sharing a compact `engine/json.{h,cpp}` module with the MLX loader.

**Tech Stack:** C++20 (`-Wall -Wextra -Werror`), Objective-C++ (`Metal.framework` / `Foundation.framework`), AMD HIP 7 (`scripts/cinder-hipcc.sh --genco --offload-arch=gfx1201 -O3`), POSIX sockets + `poll()`, Python 3 (`unittest` for `tools/cinder_dock_agent.py`).

## Global Constraints

- Never modify, re-sign, or fork stock Apple-signed `TinyGPU.app`; keep SIP enabled.
- Keep `third_party/mac_linuxgpu` unmodified.
- Never commit personal paths or machine hostnames in code, tests, docs, or PR bodies.
- Zero external C/C++ HTTP or JSON libraries; `engine/` links only `-lcinder_metal -framework Metal -framework Foundation -lpthread -ldl`.
- Every `HipBackend` worker thread must call `hipSetDevice(0)` on entry (`bind_thread()`), use only `hipMemcpyAsync` on its non-blocking stream, and leak exact `0` DART allocations across requests and `SIGTERM` shutdown.
- All new C++ code must compile cleanly with `-std=c++20 -Wall -Wextra -Werror` and pass ASan/UBSan (`make test-asan`).

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `engine/json.h`, `engine/json.cpp` | Create | Zero-dependency recursive-descent JSON parser & serializer (`JsonValue`) shared by MLX loader, HF tokenizer, and HTTP server |
| `engine/model_store.h` | Create | Read-only `ModelStore` seam + `open_model_store()` auto-detector |
| `engine/model_config.h` | Modify | Add `GgmlType::MLX_Q4_G{32,64,128}` (`100..102`) & `MLX_Q8_G{32,64,128}` (`103..105`) with block sizes/byte sizes |
| `engine/backend.h` | Modify | Switch `load_model()` to `const ModelStore &`; add `StateSnapshot`, `capture_state_snapshot()`, `restore_state_snapshot()` |
| `engine/scheduler.h` | Modify | Add `GenerateRequest`, `PrefixCache` options (`prefix_cache_slots`, `prefix_cache_mb`), `RunStats` prefix-cache metrics, `PrefixCache` member |
| `engine/reasoning_parser.h` | Create | Header-only incremental `<think>...</think>` streaming parser & stop-sequence holdback buffer |
| `engine/gguf.h`, `engine/gguf.cpp` | Modify | Inherit `ModelStore`, implement `load_tokenizer()` and zero-copy `materialize_tensor()` |
| `engine/mlx_safetensors.h`, `engine/mlx_safetensors.cpp` | Create | Single/multi-shard safetensors mmap reader, `config.json` parser, HF->canonical tensor map, interleaved MLX affine repacker, numerical transforms (`+1.0` norm, `-exp(A_log)`, conv1d transpose, per-expert stacking) |
| `engine/tokenizer.h`, `engine/tokenizer.cpp` | Modify | Add `load_from_hf_json()` (`tokenizer.json` + `tokenizer_config.json`) and `format_messages()` returning exact `prefix_checkpoint_pos` |
| `engine/backend_cpu.cpp` | Modify | `ModelStore` upload + MLX affine CPU dequant/dot/embed/MoE + `capture/restore_state_snapshot` |
| `engine/kernels/metal_ops.metal`, `engine/backend_metal.mm` | Modify | `ModelStore` upload + vectorized `MLX_Q4/Q8_G{32,64,128}` MSL kernels + `capture/restore_state_snapshot` |
| `engine/kernels/r9700_ops.hip`, `engine/backend_hip.cpp` | Modify | `ModelStore` upload + wave32 `MLX_Q4/Q8_G{32,64,128}` HIP kernels + `capture/restore_state_snapshot` |
| `engine/prefix_cache.h`, `engine/prefix_cache.cpp` | Create | Bounded LRU host-RAM snapshot cache with hybrid exact-boundary & full-attn partial-prefix matching |
| `engine/scheduler.cpp`, `engine/main.cpp` | Modify | `open_model_store()`, `GenerateRequest` per-request sampling/cancel/stop, system+turn `PrefixCache` hook, CLI flags |
| `engine/server.h`, `engine/server.cpp`, `engine/serve_main.cpp` | Create | Zero-dependency POSIX HTTP/1.1 + SSE server (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/status`, `/metrics`), FIFO queue, disconnect cancel, `SIGTERM` self-pipe drain |
| `tools/cinder_dock_agent.py`, `tests/test_cinder_dock_agent.py` | Modify | Recognize `cinder_serve_*` Prometheus metrics & `/v1/status` `cinder` block alongside `loom-serve` |
| `tests/test_engine_mlx.cpp`, `tests/test_engine_serve.cpp` | Create | Comprehensive offline unit, parity, prefix-cache, and live loopback HTTP/SSE tests |
| `Makefile` | Modify | Add new engine objects, `build/cinder-serve` (`serve`), `test-engine-mlx`, `test-engine-serve`, ASan targets |
| `README.md`, `CONTEXT.md`, `docs/DESIGN.md` | Modify | Document Stage 2b.3a `cinder-serve`, MLX Affine, prefix cache, `llama-swap` snippet, and live M5 Ultra + R9700 results |

---

### Task 1 (Wave 0): Shared Contracts, JSON Module, & Reasoning/Stop Parser

**Files:**
- Create: `engine/json.h`, `engine/json.cpp`, `engine/model_store.h`, `engine/reasoning_parser.h`
- Modify: `engine/model_config.h`, `engine/backend.h`, `engine/scheduler.h`

**Interfaces:**
- Produces:
  - `cinder::JsonValue` (`Null`, `Bool`, `Int`, `Number`, `String`, `Array`, `Object`), `json_parse(std::string_view, JsonValue &, std::string *err)`, `json_stringify(const JsonValue &)`
  - `cinder::ModelStore`, `open_model_store(const std::string &path, std::unique_ptr<ModelStore> &out, std::string *err)`
  - `GgmlType::MLX_Q4_G32/64/128` (`100..102`) and `MLX_Q8_G32/64/128` (`103..105`) with `ggml_block_size()` (`32`/`64`/`128`), `ggml_type_size()` (`24`/`40`/`72` and `40`/`72`/`136`), `ggml_type_supported()`
  - `cinder::StateSnapshot`, `ComputeBackend::load_model(const ModelStore &, ...)`, `capture_state_snapshot()`, `restore_state_snapshot()`
  - `cinder::GenerateRequest`, `cinder::PrefixCacheStats`, `RunStats::{prefix_cache_hit, cached_prompt_tokens, prefill_tokens_computed}`
  - `cinder::ReasoningStreamParser`, `cinder::StopSequenceFilter`

- [ ] **Step 1: Implement `engine/json.h` and `engine/json.cpp`**
  Write a strict RFC 8259 recursive-descent parser (nesting depth limit `128`, full `\uXXXX` + UTF-16 surrogate pair decoding, exact int64 vs double distinction, clear error messages) and clean serializer (`json_stringify` / `json_escape`).
- [ ] **Step 2: Create `engine/model_store.h` and `engine/reasoning_parser.h`**
  Define `ModelStore` virtual seam (`is_open`, `file_size`, `shard_count`, `find_tensor`, `parse_model_config`, `load_tokenizer`, `materialize_tensor`) and `open_model_store()`. Define `ReasoningStreamParser` (incremental `<think>...</think>` state machine splitting `reasoning` vs `content` across arbitrary chunk boundaries) and `StopSequenceFilter` (holds back `max_stop_len - 1` trailing bytes, detects and trims stop matches).
- [ ] **Step 3: Update `engine/model_config.h`, `engine/backend.h`, and `engine/scheduler.h`**
  Add the 6 `MLX_Q{4,8}_G{32,64,128}` enum entries + block/byte helpers (`24/40/72` and `40/72/136` bytes), `StateSnapshot` + `capture/restore_state_snapshot()` + `const ModelStore &` in `backend.h`, and `GenerateRequest` (per-request `temperature`, `top_p`, `top_k`, `seed`, `prefix_checkpoint_pos`, `std::atomic<bool> *cancel_flag`, `stop_strings`) + `prefix_cache_slots`/`prefix_cache_mb` in `scheduler.h`.
- [ ] **Step 4: Syntax-check headers**
  Run: `c++ -std=c++20 -Wall -Wextra -Werror -Isrc -Iengine -c engine/json.cpp -o /tmp/json.o`
  Expected: exits `0` with zero warnings.
- [ ] **Step 5: Commit Wave 0**
  Commit shared headers + `engine/json.{h,cpp}` on `feat/stage2b3a-serve-mlx-prefix`.

---

### Task 2 (Wave 1): `GgufFile` Adapter, `MlxSafetensorsStore`, & HF `tokenizer.json`

**Files:**
- Modify: `engine/gguf.h`, `engine/gguf.cpp`, `engine/tokenizer.h`, `engine/tokenizer.cpp`
- Create: `engine/mlx_safetensors.h`, `engine/mlx_safetensors.cpp`, `tests/test_engine_mlx.cpp`

**Interfaces:**
- Consumes: `engine/model_store.h`, `engine/json.h`, `engine/model_config.h`
- Produces:
  - `GgufFile : public ModelStore`
  - `MlxSafetensorsStore : public ModelStore`
  - `open_model_store()` implementation
  - `Tokenizer::load_from_hf_json()`, `Tokenizer::format_messages(const std::vector<ChatMessage> &msgs, bool add_generation_prompt, bool enable_thinking, std::vector<int32_t> &out_ids, uint32_t *out_system_prefix_len)`

- [ ] **Step 1: Update `engine/gguf.{h,cpp}` to implement `ModelStore`**
  Add `load_tokenizer()` (forwarding to `tok.load_from_gguf(*this, err)`) and zero-copy `materialize_tensor()` (`*out_ptr = tv.data; *out_nbytes = tv.nbytes;`).
- [ ] **Step 2: Extend `engine/tokenizer.{h,cpp}` with `load_from_hf_json()` and `format_messages()`**
  Parse `tokenizer.json` (`model.type` = `BPE`/`Unigram`, `model.vocab`, `model.merges` supporting both string `"a b"` and 2-element array `["a","b"]`, `added_tokens`) and `tokenizer_config.json` (`bos_token`, `eos_token`, `eos_token_id` scalar/array, `chat_template` detection). Implement `ChatMessage { std::string role; std::string content; }` + `format_messages()` computing exact `out_system_prefix_len` at the end of leading `system` messages and respecting `enable_thinking` for Qwen3/3.5/3.6/3.8.
- [ ] **Step 3: Implement `engine/mlx_safetensors.{h,cpp}` and `open_model_store()`**
  - Validate safetensors headers (`header_len <= 64 MiB`, every tensor's `[start, end)` within file data section) across single `model.safetensors` or `model.safetensors.index.json` shards.
  - Parse `config.json` (both top-level and VLM-nested `text_config`), mapping `model_type` to `ArchKind` and populating all `ModelConfig` fields (`rope_theta`, `rotary_dim`, `layer_kinds`, DeltaNet `ssm_*`, MoE `n_experts*`, `mHC`/`QSA`/`PLE` when present).
  - Map HF/MLX tensor names (stripping `language_model.` and `model.`, skipping vision keys) to Cinder's canonical names; detect `(bits, group_size)` per tensor from `(.weight, .scales, .biases)` shapes so mixed-bit checkpoints work automatically.
  - Implement `materialize_tensor()` for:
    1. Zero-copy unquantized contiguous tensors (`F32`/`F16`/`BF16`).
    2. Interleaved `MLX_Q4_G{32,64,128}` and `MLX_Q8_G{32,64,128}` block packing (`float scale, float bias, uint32_t qs[]`), supporting both `BF16` and `F16` scales/biases and 2D `[out, in]` + 3D `[E, out, in]` (`switch_mlp`) + per-expert `experts.{e}.*` stacking.
    3. Exact Qwen3.5/3.6/3.8 transforms: `+1.0f` zero-centered RMSNorm (excluding `ssm_norm.weight`), `A_log -> -expf(A_log)`, and `conv1d [C, K, 1] -> [K, C]` transpose.
- [ ] **Step 4: Write `tests/test_engine_mlx.cpp` (loader & tokenizer unit tests first)**
  Build a synthetic MLX safetensors generator testing single-shard & 2-shard checkpoints, all 6 MLX quant types, `F16` + `BF16` scales/biases, mixed-bit head+trunk, corrupt header/offset rejection, HF `tokenizer.json` BPE round-trip, and `format_messages()` system-prefix boundary calculation.
- [ ] **Step 5: Build & run loader tests + existing `test_engine_gguf` (including ASan/UBSan)**
  Run: `make test-engine-gguf` and compile+run `test_engine_mlx` loader tests under ASan/UBSan.
  Expected: 100% PASS, 0 warnings, 0 sanitizer errors.
- [ ] **Step 6: Commit Wave 1**

---

### Task 3 (Wave 2): MLX Affine Kernels & `StateSnapshot` Across `CpuRef`, `Metal 4`, and `R9700 HIP 7`

**Files:**
- Modify: `engine/backend_cpu.cpp`, `engine/kernels/metal_ops.metal`, `engine/backend_metal.mm`, `engine/kernels/r9700_ops.hip`, `engine/backend_hip.cpp`
- Modify: `tests/test_engine_mlx.cpp` (add `CpuRef` vs `Metal 4` parity tests across all 6 MLX quants and `qwen3`/`qwen35`/`qwen35moe`/`qwen4exp`)

**Interfaces:**
- Consumes: `ModelStore::materialize_tensor()`, `GgmlType::MLX_Q{4,8}_G{32,64,128}`, `StateSnapshot`
- Produces: Complete MLX Affine execution & `capture/restore_state_snapshot()` across CPU, Metal 4, and R9700 HIP 7 (`build/engine/r9700_ops.hsaco`).

- [ ] **Step 1: Update `engine/backend_cpu.cpp`**
  - Switch `load_model()` to `const ModelStore &`, storing materialized buffers when `ptr != tv.data`.
  - Add `MLX_Q4_G{32,64,128}` and `MLX_Q8_G{32,64,128}` support to `dequant_row()` and `vec_dot()` (covering `embed_lookup`, `linear_proj`, `lm_head`, and MoE routed/shared experts).
  - Implement `capture_state_snapshot(seq_len, out)` and `restore_state_snapshot(snap)` with binary header validation covering FullAttn KV, QSA indexer keys, DeltaNet `conv_state` + `S`, PLE conv1d + `ple_tail_tokens`, and MTP KV.
- [ ] **Step 2: Update `engine/kernels/metal_ops.metal` and `engine/backend_metal.mm`**
  - Switch `load_model()` to `const ModelStore &` with a single reusable `std::vector<uint8_t> scratch` for streaming `materialize_tensor()` uploads.
  - Add vectorized `MLX_Q4_G{32,64,128}` (types `100..102`) and `MLX_Q8_G{32,64,128}` (types `103..105`) dequant/dot paths to `embed_lookup`, `linear_proj` (decode GEMV + prefill GEMM), `moe_gate_up_swiglu`, and `moe_down_weighted_reduce`.
  - Implement `capture_state_snapshot()` and `restore_state_snapshot()` reading/writing `StorageModeShared` KV/DeltaNet/QSA/PLE/MTP buffers after `sync()`.
- [ ] **Step 3: Update `engine/kernels/r9700_ops.hip` and `engine/backend_hip.cpp`**
  - Switch `load_model()` to `const ModelStore &` with streaming `materialize_tensor()` upload to R9700 VRAM.
  - Add matching wave32 vectorized `MLX_Q4_G{32,64,128}` and `MLX_Q8_G{32,64,128}` paths to `embed_lookup`, `linear_proj`, `moe_gate_up_swiglu`, and `moe_down_weighted_reduce`.
  - Implement `capture_state_snapshot()` and `restore_state_snapshot()` using `hipMemcpyAsync` on `stream_` (zero new DART slab allocations; verify `0`-byte DART delta).
- [ ] **Step 4: Expand `tests/test_engine_mlx.cpp` with `CpuRef` vs `Metal 4` parity & snapshot tests**
  Test all 6 MLX quants on `qwen3`, `qwen35` (including `+1.0` norm, `-exp(A_log)`, `[C,K,1]` conv1d), `qwen35moe` (`switch_mlp` + `expert-split`), and `qwen4exp`, verifying `< 1e-3` max logit error and 100% greedy token match, plus `capture/restore_state_snapshot` round-trip parity on both `CpuRef` and `Metal`.
- [ ] **Step 5: Run offline parity suites + compile `build/engine/r9700_ops.hsaco` on `studio`**
  Run: `make test-engine-gguf test-engine-mlx test-engine-parity` locally, and verify `r9700_ops.hip` compiles cleanly via `cinder-hipcc.sh` on `studio`.
  Expected: 100% PASS with zero warnings.
- [ ] **Step 6: Commit Wave 2**

---

### Task 4 (Wave 3): Hybrid `PrefixCache` + `DualGpuEngine` Integration & `cinder-infer` CLI

**Files:**
- Create: `engine/prefix_cache.h`, `engine/prefix_cache.cpp`
- Modify: `engine/scheduler.cpp`, `engine/main.cpp`

**Interfaces:**
- Consumes: `open_model_store()`, `ComputeBackend::{capture,restore}_state_snapshot()`, `GenerateRequest`, `StopSequenceFilter`
- Produces:
  - `cinder::PrefixCache` (bounded LRU lookup/insert/evict/stats)
  - `DualGpuEngine::generate(const GenerateRequest &req, RunStats &stats, const TokenCallback &on_token, std::string *err)` (plus backwards-compatible overload)
  - `cinder-infer` supporting MLX model directories and `--prefix-cache-slots` / `--prefix-cache-mb`

- [ ] **Step 1: Implement `engine/prefix_cache.{h,cpp}`**
  Implement bounded LRU (`max_slots`, `max_bytes`), `find_best_match(prompt_ids, is_hybrid, &out_match_len)`, `insert(tokens, primary_snap, secondary_snap)`, `clear()`, and `PrefixCacheStats { entries, bytes, hits, misses, saved_tokens }`. Enforce exact checkpoint boundary match for hybrid models (`qwen35`, `qwen35moe`, `qwen4exp`) and allow partial prefix match `M < L` for pure full-attention models (`llama`, `qwen2`, `qwen3`).
- [ ] **Step 2: Integrate `open_model_store()`, `GenerateRequest`, cancellation, stop strings, and `PrefixCache` in `engine/scheduler.cpp`**
  - Replace `GgufFile` members with `std::unique_ptr<ModelStore>` opened via `open_model_store()`.
  - Apply per-request sampling (`temperature`, `top_p`, `top_k`, `seed`), `cancel_flag` polling every decode/prefill step, and `StopSequenceFilter`.
  - Before prefill (all modes except `PrefillDecode`): query `PrefixCache`. On hit at length `M`, call `restore_state_snapshot()` on `primary_` (and `secondary_` if active), skip prefilling `[0..M)`, and set `stats.prefix_cache_hit = true; stats.cached_prompt_tokens = M`.
  - If `req.prefix_checkpoint_pos > M && req.prefix_checkpoint_pos < prompt_ids.size()`, split prefill at `req.prefix_checkpoint_pos` and snapshot both backends into `PrefixCache`.
  - After normal (non-cancelled) completion, snapshot `(prompt_ids + generated_ids)` at end-of-turn into `PrefixCache` (for MTP mode, pass `mtp_seq_len = seq_len - 1`).
- [ ] **Step 3: Update `engine/main.cpp`**
  Add `--prefix-cache-slots <N>` and `--prefix-cache-mb <M>`, print prefix-cache metrics in telemetry summary, and verify `cinder-infer` opens MLX directories cleanly.
- [ ] **Step 4: Run `make test-engine-gguf test-engine-mlx test-engine-parity`**
  Expected: 100% PASS.
- [ ] **Step 5: Commit Wave 3**

---

### Task 5 (Wave 4): `build/cinder-serve` OpenAI HTTP/SSE Server, Dock Agent Telemetry, & Offline Server Tests

**Files:**
- Create: `engine/server.h`, `engine/server.cpp`, `engine/serve_main.cpp`, `tests/test_engine_serve.cpp`
- Modify: `tools/cinder_dock_agent.py`, `tests/test_cinder_dock_agent.py`, `Makefile`

**Interfaces:**
- Consumes: `DualGpuEngine`, `JsonValue`/`json_parse`/`json_stringify`, `ReasoningStreamParser`, `StopSequenceFilter`, `Tokenizer::format_messages()`
- Produces:
  - `build/cinder-serve` binary (`make serve`, included in `make engine`)
  - OpenAI endpoints (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`), `/v1/status`, Prometheus `/metrics`
  - `cinder_dock_agent.py` supporting `cinder_serve_*` metrics + `/v1/status` `cinder` block
  - `make test-engine-mlx`, `make test-engine-serve`, wired into `make test-asan`

- [ ] **Step 1: Implement `engine/server.{h,cpp}`**
  - POSIX TCP listener (`SO_REUSEADDR`, `FD_CLOEXEC`, `SO_NOSIGPIPE`, `TCP_NODELAY`) + non-blocking `FD_CLOEXEC` self-pipe for `stop()` / `SIGINT` / `SIGTERM`.
  - Dedicated Engine Worker Thread owning `DualGpuEngine::init()`, request execution, and `DualGpuEngine::shutdown()`.
  - Bounded FIFO `InferenceQueue` (`max_queue`, returning HTTP `503` when full or while loading/shutting down).
  - Complete HTTP/1.1 request parser (case-insensitive headers, `Content-Length`, `16 MiB` body cap, `30 s` socket timeout, CORS `OPTIONS` support).
  - Route handlers:
    - `GET /health` (`503` loading / `500` error / `200` ok)
    - `GET /v1/models`
    - `GET /v1/status`
    - `GET /metrics` (Prometheus text exposition format for all 10 `cinder_serve_*` counters/gauges)
    - `POST /v1/chat/completions` (streaming SSE with chunked transfer encoding, `ReasoningStreamParser`, `StopSequenceFilter`, `stream_options.include_usage`, `chat_template_kwargs.enable_thinking`, disconnect `POLLHUP`/`EPIPE` cancellation, and non-streaming JSON response)
    - `POST /v1/completions` (streaming SSE + non-streaming JSON, `echo`, `stop`)
- [ ] **Step 2: Implement `engine/serve_main.cpp`**
  Parse all `EngineOptions` + server flags (`--host`, `--port`, `--model-alias`, `--max-queue`, `--reasoning-format`, `--default-enable-thinking`), wire `SIGINT`/`SIGTERM` self-pipe handler, start `CinderServer`, and exit `0` cleanly on signal.
- [ ] **Step 3: Update `tools/cinder_dock_agent.py` and `tests/test_cinder_dock_agent.py`**
  Extend `LoomMetricsTracker::update()` to accept both `loom` and `cinder` blocks in `/v1/status` and both `loom_serve_*` and `cinder_serve_*` Prometheus counters (`cinder_serve_output_tokens_total`, `cinder_serve_request_duration_seconds_sum`, `cinder_serve_active_requests`), preserving 100% compatibility with `loom-serve`. Add unit tests in `tests/test_cinder_dock_agent.py`.
- [ ] **Step 4: Update `Makefile` and write `tests/test_engine_serve.cpp`**
  - Add `json.o`, `mlx_safetensors.o`, `prefix_cache.o` to `ENGINE_CORE_OBJS`; add `build/cinder-serve` (`serve`), `test-engine-mlx`, `test-engine-serve`, and wire `test_engine_mlx` + `test_engine_serve` into `make test-asan`.
  - Write `tests/test_engine_serve.cpp` covering:
    1. `JsonValue` parser/serializer edge cases & malformed inputs.
    2. `ReasoningStreamParser` 1-byte and multi-byte `<think>...</think>` boundary splits & `StopSequenceFilter`.
    3. Hybrid `PrefixCache` bit-exact parity (`qwen35` & `qwen35moe` system-prompt hit + multi-turn hit matching uncached run `< 1e-5` logit delta) + LRU slot/byte eviction.
    4. Live loopback HTTP/SSE tests against `CinderServer` on ephemeral port (`port = 0`): `/health`, `/v1/models`, streaming & non-streaming `/v1/chat/completions` (including `<think>` -> `reasoning_content` + `include_usage`), `/v1/completions`, `/v1/status`, `/metrics`, mid-stream disconnect cancellation, and graceful `stop()`.
- [ ] **Step 5: Run complete local regression suite**
  Run:
  ```sh
  make test-wire test-bar-trap test-slab-pool test-kfd-sysfs test-metal-ring \
       test-metal-offline test-metal-adapters test-engine-gguf test-engine-mlx \
       test-engine-parity test-engine-serve test-asan && \
  python3 -m unittest discover -s tests -v
  ```
  Expected: 100% PASS, zero warnings, zero sanitizer errors.
- [ ] **Step 6: Commit Wave 4**

---

### Task 6 (Wave 5): Live M5 Ultra + R9700 Hardware Verification, Docs, Push & PR #7

**Files:**
- Modify: `README.md`, `CONTEXT.md`, `docs/DESIGN.md`

- [ ] **Step 1: Sync & build on the M5 Ultra + R9700 host (`build/engine/r9700_ops.hsaco`, `build/cinder-infer`, `build/cinder-serve`)**
  Compile `r9700_ops.hsaco`, `build/cinder-infer`, and `build/cinder-serve` cleanly with zero warnings (pausing `com.cinder.loom-serve` only during R9700 runs via `trap` restore so services always come back healthy).
- [ ] **Step 2: Live MLX Affine Verification (`mlx-community/Qwen3.5-0.8B-4bit`)**
  Run `build/cinder-infer` directly on the cached MLX safetensors directory across `single-metal`, `single-hip`, `layer-split` (`R9700 -> M5 Ultra`), `prefill-decode`, and `speculative` modes. Verify coherent output, 100% greedy parity between Metal 4 and R9700 `gfx1201`, cross-check against `mlx-lm` / exact math, and confirm `0` leaked DART allocations on `cinder-stat`.
- [ ] **Step 3: Live Dual-GPU `build/cinder-serve` Verification (`Qwen3.6-35B-A3B` Native MTP + `Qwen3.8-Flash-Next` 177B Standalone MTP)**
  Launch `build/cinder-serve` on ephemeral local port; verify `/health` (`503` loading -> `200` ok), `/v1/models`, streaming & non-streaming `/v1/chat/completions` with `<think>` -> `reasoning_content`, multi-turn **prefix-cache hit** (measure TTFT drop + confirm identical output), client-disconnect mid-stream cancellation, `/v1/status` + `/metrics` parsed by `tools/cinder_dock_agent.py`, and `SIGTERM` graceful exit with `0` leaked DART allocations on `cinder-stat`.
- [ ] **Step 4: Update `README.md`, `CONTEXT.md`, and `docs/DESIGN.md`**
  Document Stage 2b.3a (`cinder-serve`, MLX Affine safetensors, `PrefixCache`, `llama-swap` config snippet, and verified live M5 Ultra + R9700 results) with zero personal paths or machine hostnames.
- [ ] **Step 5: Run final local regression suite + hygiene grep, commit Wave 5, push `feat/stage2b3a-serve-mlx-prefix`, and offer PR #7**
