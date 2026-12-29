# ADR 0005: Shared HTTP/1.1 Transport, Serving Intake & Zero-GPU Option Schema

Status: accepted

## Context

Cinder's serving stack (`cinder-serve`, `ScopeServer`, `Multi-Model Router`) and native CLI (`cinder`, `cinder mcp`) are intentionally zero-dependency C++20 modules. Over rapid feature delivery, however, three families of serving and CLI plumbing duplicated across the server/engine layers and `src/cli/`:

1. **HTTP/1.1 & security primitives:** Nine hand-rolled POSIX HTTP stacks (three servers: `src/server/server.cpp`, `src/scope/scope_server.cpp` + `scope_live.cpp`, `src/cli/cinder_router.cpp`; and six CLI clients/probes: `cinder_http_client.cpp`, `cinder_speak.cpp`, `cinder_transcribe.cpp`, `cinder_chat.cpp`, `cinder_scope.cpp`, and `cinder_device_pool.cpp`'s `http_get_status` readiness probe) independently implement request/header parsing, chunked transfer decoding, SSE framing, constant-time bearer-key auth, CORS/loopback/DNS-rebinding guards, and media body limits. `CinderServer` enforces strict RFC 9112 parsing while `CinderRouterServer` skips colon-less header lines, substring-matches `chunked`, and prefers `Transfer-Encoding` when combined with `Content-Length` (an RFC 9112 §6.3 / §11.2 hardening discrepancy). Both `server.cpp` and `scope_server.cpp` also rely on `thread_local` CORS reply globals.
2. **Server intake & model bootstrap:** `apps/cinder-infer/main.cpp` and `src/server/server.cpp` duplicate a 6-modality checkpoint bootstrap (`Whisper`, `Parakeet`, `Orpheus+SNAC`, `Kokoro`, `Qwen3-TTS`, `DualGpuEngine`) with differing override validation order vs. `apps/cinder-serve/serve_main.cpp`. Inside `src/server/server.cpp`, OpenAI `/v1/chat/completions`, `/v1/completions`, and audio routes inline validation, streaming, and `rc`-to-HTTP mapping that `prepare_adapter_job()` already centralizes for Anthropic, Responses, and Ollama.
3. **Engine options & forward-identity hashing:** Because `EngineOptions` resides in `src/runtime/scheduler/scheduler.h` behind GPU headers, CLI, router, launch, bench, calibrate, and MCP modules re-declare mode/KV-type/policy enums, flag parsers, `kReservedFlags`, and child `argv` serializers in 9+ places — causing live drift (`cinder_launch.cpp` and `cinder_bench.cpp` reject `bf16`/`fp8`/`f8_e4m3`/`tq4`/`tq3` in `--kv-type`; `cinder_mcp.cpp` omits `prefill-first`, `tq4`, `tq3`, `f8_e4m3`) and 5 fragile `static_cast<ExecMode>(plan.chosen_mode)` conversions. Separately, `PrefixCache` hashes `ModelConfig` via a 353-line hand-kept field list in `src/runtime/scheduler/scheduler.cpp` rather than beside `struct ModelConfig`, omitting `mrope` and vision token IDs.

This ADR locks the serving transport, request-intake, option-schema, and config-identity seams across `src/` and `apps/`.

---

## Contract Invariants (Non-Negotiable)

### 1. One Strict RFC 9112 `HttpTransport` (`src/base/http_transport.{h,cpp}`)
- Deepen `src/base/net_socket.{h,cpp}` with zero-GPU `src/base/http_transport.{h,cpp}` owning:
  - Strict RFC 9112 HTTP/1.1 request/response header parsing (rejecting bare CR/LF, colon-less header lines, non-`chunked` `Transfer-Encoding`, and `Transfer-Encoding` combined with `Content-Length` per RFC 9112 §6.3).
  - One incremental chunked transfer decoder (`IncrementalChunkDecoder`) and one WHATWG SSE / NDJSON framer (`SseFrameParser`).
  - Constant-time bearer-key verification (`verify_request_api_key`), CORS origin allowlist evaluation, loopback `Host`/`Origin` checks, cross-site fetch guards, and unified media body-limit calculation.
- `CinderServer`, `ScopeServer`, `CinderRouterServer`, `src/cli/cinder_http_client.{h,cpp}` (`http_get`, `http_post_json`, `http_post_raw`, `http_post_sse`, `http_post_stream`, and RAII `ManagedServeProcess`), and all CLI subcommands MUST use `HttpTransport` (no new hand-rolled HTTP parsers, chunked decoders, or duplicated CORS/auth helpers).

### 2. Zero `thread_local` HTTP Reply State
- Per-request CORS origin, `Vary` headers, and response framing state MUST be passed explicitly via a value/struct (`HttpReplyContext`) on every response write. `thread_local` reply-policy globals (`g_cors_reply_policy`, `g_scope_reply_origin`) are forbidden.

### 3. Uniform Protocol Translation, Output Routing, Queue Lifecycle & Polymorphic Bootstrap
- **Protocol, Output & Queue Seams:** All wire protocols (OpenAI chat/completions/embeddings/rerank/audio, Anthropic `/v1/messages`, OpenAI `/v1/responses`, Ollama `/api/*`, Scope `/scope/api/*`) MUST separate wire translation from execution scheduling via pure-translation modules, shared `GenerationIntake`, shared `MediaIngest` (`src/server/media_ingest.{h,cpp}`), shared per-choice token output routing (`ServerOutputRouter` in `src/server/server_output_router.{h,cpp}` for UTF-8 assembly, `<think>` split, incremental tool calls, `X-Scope-Edit` priming, and ordered logprobs), shared bounded queue lifecycle (`ServeJobQueue` in `src/server/server_work_queue.h` for admission, cancel-sweep, fail-drain, and 25 ms peer-disconnect completion waits), and one centralized errno-to-HTTP error mapper. Scope `/scope/api/...` REST dispatch lives in zero-socket `src/scope/scope_router.{h,cpp}` (`route_scope_request()`, `ScopeRouterDeps`, and shared `format_scope_concepts_json()`), leaving socket I/O and `/scope/api/live` SSE in `src/scope/scope_server.{h,cpp}`.
- **Polymorphic Model Bootstrap (`src/runtime/session/model_session_bootstrap.{h,cpp}`):** `cinder-infer` (`apps/cinder-infer/main.cpp`), `cinder-serve` (`apps/cinder-serve/serve_main.cpp`, `src/server/server.cpp`), and `--estimate-only` MUST share one checkpoint-probe, override-validation, auto-fit (`evaluate_model_fit_plan()`), and modality-backend factory module (`SessionRuntimeHandles` / `SessionRuntimeOwner`) so validation ordering, speech runtime reuse across `Phase::Dormant` cycles, and backend selection cannot diverge between CLI inference and HTTP serving.

### 4. One Zero-GPU `EngineOptionSchema` (`src/core/engine_options.{h,cpp}`)
- `src/core/engine_options.{h,cpp}` MUST remain strictly zero-GPU (no Metal, HIP, CUDA, or `macrdna` runtime headers) and own:
  - Canonical `BackendKind`, `ExecMode`, `DraftMode`, `AutoPolicy`, `MatmulPath`, and `HeadScreenMode` enums alongside zero-GPU `KvCacheType`, `RecurrentStateFormat`, `VisionGpuChoice`, and `MoeColdTier` contracts (eliminating duplicate `FitExecMode` enums, removed `FitGpuChoice` types, and `static_cast<ExecMode>` / `static_cast<GpuChoice>` bridges).
  - The actionable declarative option table (`kEngineOptionSpecs[]` / `canonical_engine_option_specs()`) with bound CLI parsing (`parse_bound_engine_flag()`, `parse_bound_engine_args_with_arity()`), bound router-to-child `cinder-serve` `argv` serialization (`append_bound_engine_argv()`, `append_bound_engine_argv_filtered()`, `append_bound_engine_flag()`), bound CLI/server usage rendering (`format_engine_options_usage()`), flag value arity inspection (`engine_serve_flag_value_arity()`, `next_engine_serve_arg_index()`), string parsers/formatters (`is_canonical_exec_mode`, `is_canonical_kv_type`, `join_canonical_names`), router-reserved flag enforcement for `router.toml` (`find_engine_option_spec()`), and canonical enum value lists for `cinder mcp` tool schemas and CLI usage/validation messages.
- Adding a new engine option or enum value MUST require editing `src/core/engine_options.{h,cpp}` rather than maintaining parallel allowlists or ad-hoc flag branches in `src/fit/cli_options.h`, `apps/cinder-infer/main.cpp`, `apps/cinder-serve/serve_main.cpp`, `cinder_launch.cpp`, `cinder_bench.cpp`, `cinder_calibrate.cpp`, `cinder_models.cpp`, `cinder_router_config.cpp`, `cinder_device_pool.cpp`, and `cinder_mcp.cpp`.

### 5. `ModelConfig` Owns Its Forward-Identity Hash
- `ModelConfig::append_forward_identity()` MUST live directly alongside `struct ModelConfig` in `src/core/model_config.h` (never as an external field list in `src/runtime/scheduler/scheduler.cpp`) and MUST cover every field that affects forward-pass outputs (including `mrope` and multimodal token IDs) so `.cpx` SSD prefix-cache namespaces cannot collide across config changes.

---

## Considered Options & Rejected Alternatives

1. **Adopt an external HTTP server/client library (`cpp-httplib`, `libcurl`, `nghttp2`):** Rejected. Violates Cinder's zero-dependency native C++20 single-binary and relocatable install-prefix architecture, and complicates uniform `AF_UNIX` + TCP socket control and SSE disconnect polling.
2. **Allow a more permissive parser in `CinderRouterServer` than `CinderServer`:** Rejected. Parser differentials between a reverse proxy and its upstream server are the textbook RFC 9112 §11.2 request-smuggling precondition; sharing one strict parser eliminates the entire class of drift.
3. **Keep `FitExecMode` separate from `ExecMode`:** Rejected. Forces numeric-value lockstep across headers via unchecked `static_cast<ExecMode>` conversions; moving `ExecMode` into zero-GPU `src/core/engine_options.h` removes the duplication with zero GPU dependency leakage.

---

## Owning-Module Seam Map

| Responsibility | Owning Module | Non-Owning Modules (Must Delegate) |
|---|---|---|
| POSIX TCP / `AF_UNIX` sockets | `src/base/net_socket.{h,cpp}` | `http_transport`, `server`, `cinder_router`, `cinder_http_client` |
| HTTP/1.1 parser, `IncrementalChunkDecoder`, `SseFrameParser`, auth, CORS, loopback/DNS-rebind | `src/base/http_transport.{h,cpp}` | `server.cpp`, `scope_server.cpp`, `scope_live.cpp`, `cinder_router.cpp`, `cinder_{http_client,speak,transcribe,chat,scope,device_pool}.cpp` |
| Unified CLI HTTP/SSE client & ephemeral child server | `src/cli/cinder_http_client.{h,cpp}` (`http_get`, `http_post_*`, `ManagedServeProcess`) | `cinder_{bench,chat,launch,mcp,speak,transcribe}.cpp` |
| Multimodal request media decoding | `src/server/media_ingest.{h,cpp}` | `server.cpp`, protocol adapters |
| Polymorphic LLM / STT / TTS startup, `SessionRuntimeHandles` & validation | `src/runtime/session/model_session_bootstrap.{h,cpp}` (`SessionRuntimeOwner`) | `main.cpp`, `serve_main.cpp`, `server.cpp` |
| Per-choice output routing & bounded job queue | `src/server/server_output_router.{h,cpp}` (`ServerOutputRouter`), `src/server/server_work_queue.h` (`ServeJobQueue`) | `server.cpp`, `server_{openai,anthropic,responses,ollama}.{h,cpp}` |
| Zero-socket Scope REST dispatch & concepts JSON projection | `src/scope/scope_router.{h,cpp}` (`route_scope_request()`, `format_scope_concepts_json()`) | `src/scope/scope_server.{h,cpp}`, `src/cli/cinder_scope.cpp` |
| Pure protocol wire translation | `src/server/routes/server_{openai,anthropic,responses,ollama,audio}.{h,cpp}` | `server.cpp` (queueing, dormancy, watchdog only) |
| Canonical engine enums & bound option schema (`parse_bound_engine_flag`, `append_bound_engine_argv`, `format_engine_options_usage`, `engine_serve_flag_value_arity`) | `src/core/engine_options.{h,cpp}` | `scheduler.h`, `model_fit.h`, `cli_options.h`, `main.cpp`, `serve_main.cpp`, `cinder_{router_config,device_pool,launch,bench,calibrate,models,service,mcp}.cpp` |
| `ModelConfig` prefix-cache forward identity | `src/core/model_config.h` (`append_forward_identity()`) | `scheduler.cpp`, `prefix_cache.cpp` |

---

## Automated Enforcement

`scripts/check-serving-seams.sh` (`make check-serving-seams`, invoked automatically by `make test-asan`) mechanically verifies with empty transitional allowlists (`THREAD_LOCAL_REPLY_ALLOWLIST`, `HTTP_DUP_ALLOWLIST`, `OPTION_SCHEMA_DUP_ALLOWLIST`, `ROUTER_DRAFTER_ALLOWLIST`):
1. **No `thread_local` CORS/reply globals:** Zero `thread_local` CORS or reply-origin state in `src/server/server.cpp` or `src/scope/scope_server.cpp`.
2. **Single HTTP/auth/CORS owner:** Zero duplicate `constant_time_equals`, `verify_request_api_key`, `is_loopback_origin`, `parse_cors_origin_config`, `read_http_request`, or `IncrementalChunkDecoder` definitions outside `src/base/http_transport.{h,cpp}` (with `scope_server.{h,cpp}` permitted only as thin forwarding wrappers to `cinder::http::is_loopback_origin`).
3. **Transitive zero-GPU isolation & option schema deduplication:** Walk transitive local `"..."` includes from `src/core/engine_options.{h,cpp}`, `src/fit/cli_options.h`, and `src/base/http_transport.{h,cpp}` to verify zero direct or transitive Metal, HIP, CUDA, `<macrdna/...>`, `scheduler.h`, or `backend.h` includes; zero duplicate `is_valid_kv_type`, `is_valid_mode`, `FitExecMode` enum definitions, `FitGpuChoice` type references, or `static_cast<ExecMode>` / `static_cast<GpuChoice>` bridges anywhere in `src/`, `apps/`, or `tests/`.
4. **No mirrored router drafter sizing, duplicate auto-ISQ ladders, or duplicate placement solvers:** Zero `estimate_router_dflash2_bytes` / `estimate_router_eagle3_bytes` duplicates in `src/cli/cinder_device_pool.cpp`, zero duplicate `IsqScheme` auto-ISQ ladders outside `src/fit/quant_isq.cpp`, and zero `resolve_split_layer` / `resolve_prefill_accel_split_layer` / `resolve_hip_experts` solvers in `src/runtime/scheduler/scheduler.{h,cpp}` (cross-enforcing ADR 0004).
5. **Centralized bound engine options (`check_centralized_bound_engine_options`):** Extracts `kEngineOptionSpecs[]` from `src/core/engine_options.cpp`, requires `src/fit/cli_options.h::try_parse_engine_flag()` to delegate to `parse_bound_engine_flag()`, `apps/cinder-infer/main.cpp::print_usage()` and `apps/cinder-serve/serve_main.cpp::print_usage()` to delegate to `format_engine_options_usage()`, and `src/cli/cinder_device_pool.cpp::build_child_serve_args()` / `parse_extra_args_via_schema()` to delegate to `append_bound_engine_argv` / `append_bound_engine_argv_filtered` / `append_bound_engine_flag` / `parse_bound_engine_flag` / `parse_bound_engine_args_with_arity`, and rejects ad-hoc bound-flag parser chains across `src/` and `apps/`.
6. **Round-trip & wire test coverage (`make test-asan`):** In-memory RFC 9112 smuggling/framing tests in `tests/test_http_transport.cpp`, table-driven router-to-child `argv` & bound schema round-trip tests in `tests/test_engine_options_roundtrip.cpp`, and `ModelConfig::append_forward_identity()` coverage in `src/core/model_config.h` / `src/runtime/scheduler/scheduler.cpp`.

Any intentional change to these seams MUST update this ADR and `scripts/check-serving-seams.sh` in the same PR.
