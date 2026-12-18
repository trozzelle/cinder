# ADR 0005: Shared HTTP/1.1 Transport, Serving Intake & Zero-GPU Option Schema

Status: accepted

## Context

Cinder's serving stack (`cinder-serve`, `ScopeServer`, `Multi-Model Router`) and native CLI (`cinder`, `cinder mcp`) are intentionally zero-dependency C++20 modules. Over rapid feature delivery, however, three families of serving and CLI plumbing duplicated across `engine/` and `src/cli/`:

1. **HTTP/1.1 & security primitives:** Nine hand-rolled POSIX HTTP stacks (three servers: `engine/server.cpp`, `engine/scope_server.cpp` + `scope_live.cpp`, `src/cli/cinder_router.cpp`; and six CLI clients/probes: `cinder_http_client.cpp`, `cinder_speak.cpp`, `cinder_transcribe.cpp`, `cinder_chat.cpp`, `cinder_scope.cpp`, and `cinder_device_pool.cpp`'s `http_get_status` readiness probe) independently implement request/header parsing, chunked transfer decoding, SSE framing, constant-time bearer-key auth, CORS/loopback/DNS-rebinding guards, and media body limits. `CinderServer` enforces strict RFC 9112 parsing while `CinderRouterServer` skips colon-less header lines, substring-matches `chunked`, and prefers `Transfer-Encoding` when combined with `Content-Length` (an RFC 9112 §6.3 / §11.2 hardening discrepancy). Both `server.cpp` and `scope_server.cpp` also rely on `thread_local` CORS reply globals.
2. **Server intake & model bootstrap:** `engine/main.cpp` and `engine/server.cpp` duplicate a 6-modality checkpoint bootstrap (`Whisper`, `Parakeet`, `Orpheus+SNAC`, `Kokoro`, `Qwen3-TTS`, `DualGpuEngine`) with differing override validation order vs. `engine/serve_main.cpp`. Inside `engine/server.cpp`, OpenAI `/v1/chat/completions`, `/v1/completions`, and audio routes inline validation, streaming, and `rc`-to-HTTP mapping that `prepare_adapter_job()` already centralizes for Anthropic, Responses, and Ollama.
3. **Engine options & forward-identity hashing:** Because `EngineOptions` resides in `engine/scheduler.h` behind GPU headers, CLI, router, launch, bench, calibrate, and MCP modules re-declare mode/KV-type/policy enums, flag parsers, `kReservedFlags`, and child `argv` serializers in 9+ places — causing live drift (`cinder_launch.cpp` and `cinder_bench.cpp` reject `bf16`/`fp8`/`f8_e4m3`/`tq4`/`tq3` in `--kv-type`; `cinder_mcp.cpp` omits `prefill-first`, `tq4`, `tq3`, `f8_e4m3`) and 5 fragile `static_cast<ExecMode>(plan.chosen_mode)` conversions. Separately, `PrefixCache` hashes `ModelConfig` via a 353-line hand-kept field list in `engine/scheduler.cpp` rather than beside `struct ModelConfig`, omitting `mrope` and vision token IDs.

This ADR locks the serving transport, request-intake, option-schema, and config-identity seams across `engine/` and `src/cli/`.

---

## Contract Invariants (Non-Negotiable)

### 1. One Strict RFC 9112 `HttpTransport` (`engine/http_transport.{h,cpp}`)
- Deepen `engine/net_socket.{h,cpp}` with zero-GPU `engine/http_transport.{h,cpp}` owning:
  - Strict RFC 9112 HTTP/1.1 request/response header parsing (rejecting bare CR/LF, colon-less header lines, non-`chunked` `Transfer-Encoding`, and `Transfer-Encoding` combined with `Content-Length` per RFC 9112 §6.3).
  - One incremental chunked transfer decoder and one SSE / NDJSON framer.
  - Constant-time bearer-key verification (`verify_request_api_key`), CORS origin allowlist evaluation, loopback `Host`/`Origin` checks, cross-site fetch guards, and unified media body-limit calculation.
- `CinderServer`, `ScopeServer`, `CinderRouterServer`, `cinder_http_client`, and all CLI subcommands MUST use `HttpTransport` (no new hand-rolled HTTP parsers, chunked decoders, or duplicated CORS/auth helpers).

### 2. Zero `thread_local` HTTP Reply State
- Per-request CORS origin, `Vary` headers, and response framing state MUST be passed explicitly via a value/struct (`HttpReplyContext`) on every response write. `thread_local` reply-policy globals (`g_cors_reply_policy`, `g_scope_reply_origin`) are forbidden.

### 3. Uniform Protocol Translation & Polymorphic Model Bootstrap
- **Protocol Seam:** All wire protocols (OpenAI chat/completions/embeddings/rerank/audio, Anthropic `/v1/messages`, OpenAI `/v1/responses`, Ollama `/api/*`, Scope `/scope/api/*`) MUST separate wire translation from execution scheduling via pure-translation modules + shared `GenerationIntake` and `MediaIngest` (`engine/media_ingest.{h,cpp}`), with one centralized errno-to-HTTP error mapper.
- **Polymorphic Model Bootstrap (`engine/model_session_bootstrap.{h,cpp}`):** `cinder-infer` (`engine/main.cpp`), `cinder-serve` (`engine/serve_main.cpp`, `engine/server.cpp`), and `--estimate-only` MUST share one checkpoint-probe, override-validation, auto-fit, and modality-backend factory module so validation ordering and backend selection cannot diverge between CLI inference and HTTP serving.

### 4. One Zero-GPU `EngineOptionSchema` (`engine/engine_options.{h,cpp}`)
- `engine/engine_options.{h,cpp}` MUST remain strictly zero-GPU (no Metal, HIP, CUDA, or `macrdna` runtime headers) and own:
  - Canonical `ExecMode`, `KvCacheType`, `AutoPolicy`, `RecurrentStateFormat`, and `VisionGpuChoice` enums (eliminating duplicate `FitExecMode` enums and `static_cast<ExecMode>` bridges).
  - Declarative flag metadata (`EngineOptionSpec` / `canonical_engine_option_specs()`), string parsers/formatters (`is_canonical_exec_mode`, `is_canonical_kv_type`, `join_canonical_names`), router-reserved flag enforcement for `router.toml` (`find_engine_option_spec()`), router-to-child `cinder-serve` `argv` coverage, and canonical enum value lists for `cinder mcp` tool schemas and CLI usage/validation messages.
- Adding a new engine option or enum value MUST require editing `engine/engine_options.{h,cpp}` rather than maintaining parallel allowlists in `cinder_launch.cpp`, `cinder_bench.cpp`, `cinder_calibrate.cpp`, `cinder_models.cpp`, `cinder_router_config.cpp`, `cinder_device_pool.cpp`, and `cinder_mcp.cpp`.

### 5. `ModelConfig` Owns Its Forward-Identity Hash
- `ModelConfig::hash_forward_identity()` MUST live directly alongside `struct ModelConfig` in `engine/model_config.{h,cpp}` (never as an external field list in `engine/scheduler.cpp`) and MUST cover every field that affects forward-pass outputs (including `mrope` and multimodal token IDs) so `.cpx` SSD prefix-cache namespaces cannot collide across config changes.

---

## Considered Options & Rejected Alternatives

1. **Adopt an external HTTP server/client library (`cpp-httplib`, `libcurl`, `nghttp2`):** Rejected. Violates Cinder's zero-dependency native C++20 single-binary and relocatable install-prefix architecture, and complicates uniform `AF_UNIX` + TCP socket control and SSE disconnect polling.
2. **Allow a more permissive parser in `CinderRouterServer` than `CinderServer`:** Rejected. Parser differentials between a reverse proxy and its upstream server are the textbook RFC 9112 §11.2 request-smuggling precondition; sharing one strict parser eliminates the entire class of drift.
3. **Keep `FitExecMode` separate from `ExecMode`:** Rejected. Forces numeric-value lockstep across headers via unchecked `static_cast<ExecMode>` conversions; moving `ExecMode` into zero-GPU `engine/engine_options.h` removes the duplication with zero GPU dependency leakage.

---

## Owning-Module Seam Map

| Responsibility | Owning Module | Non-Owning Modules (Must Delegate) |
|---|---|---|
| POSIX TCP / `AF_UNIX` sockets | `engine/net_socket.{h,cpp}` | `http_transport`, `server`, `cinder_router`, `cinder_http_client` |
| HTTP/1.1 parser, chunked/SSE codec, auth, CORS, loopback/DNS-rebind | `engine/http_transport.{h,cpp}` | `server.cpp`, `scope_server.cpp`, `scope_live.cpp`, `cinder_router.cpp`, `cinder_{http_client,speak,transcribe,chat,scope,device_pool}.cpp` |
| Multimodal request media decoding | `engine/media_ingest.{h,cpp}` | `server.cpp`, protocol adapters |
| Polymorphic LLM / STT / TTS startup & validation | `engine/model_session_bootstrap.{h,cpp}` | `main.cpp`, `serve_main.cpp`, `server.cpp` |
| Pure protocol wire translation | `engine/server_{openai,anthropic,responses,ollama,audio}.{h,cpp}` | `server.cpp` (queueing, dormancy, watchdog only) |
| Canonical engine enums, flags, TOML reserved set, child `argv`, MCP enums | `engine/engine_options.{h,cpp}` | `scheduler.h`, `model_fit.h`, `cli_options.h`, `cinder_{router_config,device_pool,launch,bench,calibrate,models,service,mcp}.cpp` |
| `ModelConfig` prefix-cache forward identity | `engine/model_config.{h,cpp}` | `scheduler.cpp`, `prefix_cache.cpp` |

---

## Automated Enforcement

`scripts/check-serving-seams.sh` (`make check-serving-seams`, invoked automatically by `make test-asan`) mechanically verifies with empty transitional allowlists (`THREAD_LOCAL_REPLY_ALLOWLIST`, `HTTP_DUP_ALLOWLIST`, `OPTION_SCHEMA_DUP_ALLOWLIST`, `ROUTER_DRAFTER_ALLOWLIST`):
1. **No `thread_local` CORS/reply globals:** Zero `thread_local` CORS or reply-origin state in `engine/server.cpp` or `engine/scope_server.cpp`.
2. **Single HTTP/auth/CORS owner:** Zero duplicate `constant_time_equals`, `verify_request_api_key`, `is_loopback_origin`, `parse_cors_origin_config`, `read_http_request`, or `IncrementalChunkDecoder` definitions outside `engine/http_transport.{h,cpp}` (with `scope_server.{h,cpp}` permitted only as thin forwarding wrappers to `cinder::http::is_loopback_origin`).
3. **Transitive zero-GPU isolation & option schema deduplication:** Walk transitive local `"..."` includes from `engine/engine_options.{h,cpp}` and `engine/http_transport.{h,cpp}` to verify zero direct or transitive Metal, HIP, CUDA, `<macrdna/...>`, `scheduler.h`, or `backend.h` includes; zero duplicate `is_valid_kv_type`, `is_valid_mode`, `FitExecMode`, or `static_cast<ExecMode>` bridges anywhere in `engine/` or `src/cli/`.
4. **No mirrored router drafter sizing:** Zero `estimate_router_dflash2_bytes` / `estimate_router_eagle3_bytes` duplicates in `src/cli/cinder_device_pool.cpp` (cross-enforcing ADR 0004).
5. **Round-trip & wire test coverage (`make test-asan`):** In-memory RFC 9112 smuggling/framing tests in `tests/test_http_transport.cpp`, table-driven router-to-child `argv` & schema round-trip tests in `tests/test_engine_options_roundtrip.cpp`, and `ModelConfig::append_forward_identity()` coverage in `engine/model_config.h` / `engine/scheduler.cpp`.

Any intentional change to these seams MUST update this ADR and `scripts/check-serving-seams.sh` in the same PR.
