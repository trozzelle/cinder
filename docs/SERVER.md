# HTTP & SSE Server Reference (`cinder serve`)

`cinder serve` (running `cinder-serve`) exposes an OpenAI-, Anthropic-, and Ollama-compatible HTTP/SSE/NDJSON server with continuous batching, paged KV caching, grammar-constrained tool calling and structured outputs, extended samplers, enforced thinking token budgets, and optional API key authentication.

## Starting the Server

```sh
cinder serve /path/to/model.gguf \
  --model-alias my-model \
  --mode speculative --draft-mode mtp --draft-gpu hip --target-gpu metal --draft-tokens 2 \
  --max-batch-size 4 --context-len 8192 \
  --kv-type q8_0 --kv-pool-tokens 16384 \
  --prefix-cache-slots 4 --prefix-cache-mb 4096 \
  --host 127.0.0.1 --port 18080
```

`cinder serve` accepts a local model path or a Hugging Face repo spec (`owner/repo[@rev][:quant]`), automatically pulling uncached models into `~/.cache/cinder/models` unless `--no-pull` or `CINDER_NO_AUTO_PULL=1` is set.

Common server flags:

| Flag | Default | Description |
| --- | --- | --- |
| `--host <addr>` | `127.0.0.1` | Listen address, or `unix:/path/to/cinder.sock` for an owner-only Unix-domain socket (see [Unix-Domain Socket Transport](#unix-domain-socket-transport)). Logs a startup warning if a TCP address is non-loopback without an API key. |
| `--port <port>` | `18080` | Listen port (ignored with a `unix:` `--host`). |
| `--mode <mode>` | `single-metal` | Execution mode (`auto`, `single-hip`, `single-metal`, `single-cuda`, `layer-split`, `expert-split`, `speculative`, `prefill-decode`, `prefill-accel`, `single-cpu`). |
| `--auto-policy <policy>` | `hip-first` | Placement policy for `--mode auto` (`hip-first`, `metal-first`, `unified-first`, `metal-only`, `prefill-first`). |
| `--auto-disagg` | off | Allow `hip-first`, `metal-first`, and `unified-first` auto-fit to upgrade to calibration-gated `prefill-decode` / `prefill-accel` (`$CINDER_AUTO_DISAGG=1`). |
| `--no-layer-split-pipeline` | off (pipeline on) | Disable 2-micro-batch and solo speculative lookahead decode pipelining in `--mode layer-split` (`$CINDER_NO_LAYER_SPLIT_PIPELINE=1`). |
| `--estimate-only` | off | Print the zero-GPU fit plan and estimated Metal/R9700 memory footprint, then exit without loading weights. |
| `--idle-release <dur>` | `off` | Unload weights into `dormant` state after inactivity (`off`, seconds, `90s`, `10m`, `1.5h`); transparently reloads on next request. |
| `--keep-awake` / `--no-keep-awake` | on | On macOS, hold a power assertion that prevents idle system sleep while requests, jobs, or model reloads are active (plus a 5-second grace window). Idle and `dormant` servers hold nothing. See [Active-Request Keep-Awake](#active-request-keep-awake-macos). |
| `--gpu-watchdog-sec <N>` | `120` | Trip the hung-GPU watchdog when an active inference dispatch makes no progress for `N` seconds (`0` disables). A tripped server turns `degraded`. See [Hung-GPU Watchdog](#hung-gpu-watchdog). |
| `--gpu-watchdog-exit` / `--no-gpu-watchdog-exit` | off | On a watchdog trip, exit with status `75` (`EX_TEMPFAIL`) so a supervisor restarts the server; by default the server stays up in the `degraded` state. The router and `cinder service install` enable it automatically. |
| `--port-file <path>` | unset | Atomically write the bound TCP port after `listen()` and unlink it on shutdown (useful with `--port 0`). Rejected with a `unix:` `--host`. |
| `--slot-save-path <dir>` | unset | Opt-in `0700` directory enabling `POST /slots/{id}?action=save\|restore` (`.cpx` v2 files with CRC32C and `0600` permissions; save/restore returns `501` when unset). |
| `--responses-store-max <N>` | `1000` | Maximum in-memory `/v1/responses` records (`0` disables stateful response storage). |
| `--responses-store-mb <M>` | `64` | Memory cap in MiB for the in-memory `/v1/responses` LRU store. |
| `--responses-store-ttl <dur>` | `24h` | TTL for stored `/v1/responses` records (`off`/`0`, seconds, `10m`, `24h`). |
| `--api-key <secret>` | `$CINDER_API_KEY` | Require `Authorization: Bearer <key>` or `X-Api-Key: <key>` (prefer `$CINDER_API_KEY` so secrets stay out of `ps`). |
| `--cors-origin <origins>` | `$CINDER_CORS_ORIGIN` or loopback only | Allowed CORS origin(s) for `/v1/*`: `*` or comma-separated `http(s)` origins. Never applies to `/scope/*`. |
| `--log-level <lvl>` | `info` (`$CINDER_LOG_LEVEL`) | Minimum severity (`error`, `warn`, `info`, `debug`). |
| `--log-format <fmt>` | `text` (`$CINDER_LOG_FORMAT`) | Console log format (`text` or `json`). |
| `--log-file <path>` | unset (`$CINDER_LOG_FILE`) | Optional size-rotated `0600` log file (paired with `--log-max-mb`, default `50`, and `--log-backups`, default `3`). |
| `--os-log` / `--no-os-log` | off (`$CINDER_OS_LOG`) | Emit or disable macOS unified `os_log` output. |
| `--log-prompts` | off (`$CINDER_LOG_PROMPTS`) | Include redacted prompt/request payloads in structured request logs (emits a startup/runtime warning). |
| `--full-logging` | off (`$CINDER_FULL_LOGGING`) | Force `debug` severity plus untruncated redacted input and output payloads in logs (emits a warning). |
| `--ui-dir <path>` | `$CINDER_UI_DIR` or executable-relative `share/cinder/ui` | Override the static asset directory served for the embedded Web UI (`GET /`). Overrides ambient `$CINDER_NO_UI`. |
| `--no-ui` | off (`$CINDER_NO_UI=1`) | Disable serving the embedded Web UI static assets on `GET`/`HEAD` non-API routes. |
| `--max-batch-size <N>` | `4` | Concurrent batch slots (`1..16`), including overlapped multi-slot `prefill-decode` and `prefill-accel`. |
| `--pd-min-prompt-tokens <N>` | `256` | Short-prompt / uncached-suffix decode-GPU bypass threshold for `prefill-decode` and `prefill-accel` (`0` = always offload). |
| `--max-queue <N>` | `16` | Maximum queued HTTP requests before returning `503`. |
| `--context-len <N>` | `4096` | KV cache context length per sequence. `auto` (or `0`) sizes it to the free memory and fails to start with the planner's reason if no context fits. |
| `--weights <mode>` | `none` | Load-time in-situ quantization for `F32`/`F16`/`BF16` checkpoints (`none`, `auto`, `q8_0`, `fp8`, `q4_0`, `mlx8`, `mlx4`, `mxfp4`). `auto` selects the highest precision in `[none, q8_0, mlx4, q4_0]` that fits available VRAM; already-quantized checkpoints pass through untouched. |
| `--lora <spec>` | none | Repeatable runtime LoRA adapter (`[<name>=]<path>[:<scale>]`; HF PEFT, MLX-LM, or GGUF LoRA). Unnamed adapters apply by default; named adapters are selectable per request or hot-swapped via `/v1/loras`. |
| `--kv-type <type>` | `f16` | KV cache format for K and V (`f16`, `bf16`, `f8_e4m3` / `fp8`, `q8_0`, `q4_0`, `tq4`, `tq3`); override individually with `--kv-type-k` / `--kv-type-v`. `tq4` and `tq3` apply an orthogonal block-32 Randomized Walsh-Hadamard transform (RHT32) to improve low-bit outlier accuracy. |
| `--state-format <fmt>` | `fp32` | Live recurrent state storage format for GDN, KDA, and Mamba-2 layers (`fp32`, `bf16`). `bf16` halves live recurrent state VRAM while keeping causal conv states and inner chunk math in FP32. ShortConv layers (LFM2) hold only a conv state, which stays FP32. |
| `--cached-state-format <fmt>` | `auto` | Cached snapshot recurrent state format (`auto`, `fp32`, `bf16`, `q8_0`). `auto` matches `--state-format`; `q8_0` compresses cached GDN, KDA, and Mamba-2 recurrent snapshots in host RAM and `.cpx` SSD files by ~3.8x vs FP32 (ShortConv conv state is always cached as FP32). |
| `--kv-pool-tokens <N>` | `0` (auto) | Paged KV pool capacity per backend in tokens (`> 0` disables dynamic growth). |
| `--kv-pool-grow` / `--no-kv-pool-grow` | on | Grow paged KV buffers layer-by-layer on demand from an initial reservation up to the auto-budgeted ceiling before preempting. |
| `--kv-swap-ram-mb <M>` | `2048` | Bounded host-RAM swap cap in MiB for preempted mid-generation slot snapshots when `--kv-swap-disk-mb > 0`. |
| `--kv-swap-disk-mb <M>` | `0` (off) | Opt-in ephemeral NVMe swap cap in MiB for mid-generation preempted slots (`.cswp` CRC32C files with async prefetch). |
| `--kv-swap-dir <path>` | `$CINDER_KV_SWAP_DIR` or `~/.cache/cinder/kv-swap` | Directory for per-process `0700` ephemeral `.cswp` swap files. |
| `--kv-swap-disk-writes-gb <GB>` | `40` | Rolling 24h SSD write-wear cap in GiB for KV swap (`0` = unlimited). |
| `--draft-mode <mode>` | `external` | Speculative drafter (`external`, `mtp`, `dflash2`, `ngram`, `eagle3`). `dflash2` needs `--dflash2-model <dir>` (CPU, Metal, or R9700 HIP) and `eagle3` needs `--eagle3-model <dir>` (CPU, Metal, R9700 HIP, or CUDA), with the same device for `--draft-gpu` and `--target-gpu`. |
| `--draft-hybrid-agree <N>` | `1` | Prompt-copy tokens that must agree with the neural drafts before a copied continuation (up to 16 tokens) is verified instead (`0` = any longer copy). Applies to `mtp`, `dflash2`, and `eagle3`; on by default when draft and target share a GPU, and giving the flag turns it on for cross-GPU speculation. |
| `--no-prompt-copy` | off | Disable hybrid prompt-copy lookup for `mtp`, `dflash2`, and `eagle3` speculation. |
| `--head-screen <mode>` | `auto` | Exact screened LM head on R9700 HIP (`auto`, `on`, `off`); `auto` enables it for vocabularies of at least 65,536 tokens. |
| `--calibration <path>` | `$CINDER_CALIBRATION_PATH` or `~/.config/cinder/calibration.json` | Automatically load a hardware-matched host/model calibration profile at startup (`CLI` flags always override calibrated values). |
| `--no-calibration` | off (`CINDER_NO_CALIBRATION=1`) | Bypass saved host/model calibration profiles at startup. |
| `--fast-prefill` | off | Experimental: lossy 8-bit activations in R9700 HIP EXL3 and FITQ matrix kernels for prompt batches of 64 tokens or more. Replies can differ slightly; currently slower than the default on measured models. |
| `--prefix-cache-slots <N>` | `4` | Host-RAM prefix cache snapshots (`0` disables). |
| `--prefix-cache-mb <M>` | `4096` | Host-RAM prefix cache cap in MiB. |
| `--prefix-cache-disk-mb <M>` | `0` (off) | Opt-in persistent SSD prefix cache cap in MiB (`0` disables). See [Persistent SSD Prefix Cache](#persistent-ssd-prefix-cache). |
| `--prefix-cache-dir <path>` | `$CINDER_PREFIX_CACHE_DIR` or `~/.cache/cinder/prefix-cache` | Directory for `.cpx` snapshot files (`0700` directory, `0600` files). |
| `--prefix-cache-disk-writes-gb <GB>` | `20` | Rolling 24-hour SSD write cap in GiB (`0` = unlimited). |
| `--cache-history-spacing <N>` | `512` | Minimum token spacing for retaining superseded checkpoints of a conversation on SSD (`0` keeps all). |
| `--reasoning-format <fmt>` | `auto` | `<think>` reasoning parser (`auto`, `deepseek`, `none`). |
| `--default-enable-thinking <bool>` | `true` | Default thinking toggle when omitted by client. |
| `--thinking-token-budget <N>` | `-1` (unlimited) | Default cap on tokens inside `<think>…</think>`; forces the closing `</think>` sequence once exhausted. |
| `--strict-thinking` | off | Forbid unsolicited `<think>` blocks when thinking is disabled. |
| `--min-p <float>` | `0.0` (off) | Min-p probability filter relative to the top token (`[0.0, 1.0]`). |
| `--typical-p <float>` | `1.0` (off) | Locally typical sampling threshold (`(0.0, 1.0]`). |
| `--repeat-penalty <float>` | `1.0` (off) | Repetition penalty over the recent `--repeat-last-n` window (`(0.0, 10.0]`; default window `64`, `-1` up to `4096`). |
| `--xtc-probability <float>` | `0.0` (off) | XTC sampler activation probability (`[0.0, 1.0]`), paired with `--xtc-threshold` (default `0.1`, `[0.0, 0.5]`). |
| `--dry-multiplier <float>` | `0.0` (off) | DRY repetition penalty multiplier (`[0.0, 10.0]`), tuned with `--dry-base` (`1.75`), `--dry-allowed-length` (`2`), `--dry-penalty-last-n` (`-1`), and repeatable `--dry-sequence-breaker`. |

Run `cinder serve --help` for the complete flag list.

### Persistent SSD Prefix Cache

With `--prefix-cache-disk-mb <M>` greater than `0`, prefix snapshots survive process restarts and router model eviction. The cache is off by default.

- **Write policy & preconditions:** Normal non-evicting turns perform zero disk I/O. Snapshots are spilled synchronously on the engine thread when evicted from the host-RAM prefix cache, cold SSD hits are read and checksum-verified on admission, and remaining dirty snapshots are flushed when the server goes dormant (`--idle-release` or `POST /v1/memory/release`) or on clean `SIGTERM` shutdown (including router model eviction) with a 5-second flush budget after GPU memory is released (checked between entries; an in-flight snapshot write runs to completion). Requires host-RAM prefix caching (`--prefix-cache-slots > 0` and `--prefix-cache-mb > 0`), and works across single-GPU, split, speculative, `prefill-decode`, and `prefill-accel` modes. Writes stop for the rest of the rolling 24-hour window once `--prefix-cache-disk-writes-gb` is reached, and oldest entries are evicted across namespaces to stay under `--prefix-cache-disk-mb`.
- **History spacing:** For pure-attention models (where a longer snapshot can serve shorter partial prefixes), superseded checkpoints within `--cache-history-spacing` tokens of a longer persisted checkpoint are skipped. Hybrid/recurrent, PLE, QSA/DSA, Inkling 2, and speculative topologies require exact checkpoint boundaries and retain anchor checkpoints regardless of `--cache-history-spacing`.
- **Portability & Namespaces:** Single-backend and disaggregated (`prefill-decode`, `prefill-accel`) pure-attention models (no recurrent, sparse-attention, per-layer-embedding, MTP, or Inkling 2 state) share one cache namespace across Metal, R9700 HIP, and CPU for matching `--kv-type-k` / `--kv-type-v`, so a prompt cached on one backend or mode is reused on another. Hybrid/recurrent models and split or speculative modes only reuse snapshots from the same model, topology, backend, KV cache types, and (for models with GDN/KDA/Mamba-2 recurrent state, including Nemotron-H, Granite 4.0 Hybrid, and Bamba) `--state-format` and resolved `--cached-state-format`.
- **Adaptive MoE Expert Caching:** Oversized MoE checkpoints that exceed GPU VRAM automatically fall back in `--mode auto` (or explicitly via `--moe-cache-gb <GB>`, `--moe-cache-slots <S>`, and `--moe-cold-tier <auto|gpu-stream|cpu>`) to a bounded `S`-slot per-layer GPU expert cache with decaying-frequency LRU eviction, wave-chunked prefill/batch execution, and zero-copy host-mmap streaming (`auto` uses GPU streaming on Metal and CPU-cold bypass for one-off decode misses on discrete HIP/CUDA).
- **Observability:** `GET /v1/status` reports `cinder.kv_pool.{initial_blocks,max_blocks,grow_count,kv_type_k,kv_type_v,state_format,cached_state_format}`, `cinder.kv_swap.{disk_enabled,ram_entries,ram_bytes,disk_entries,disk_bytes,disk_spills,disk_restores,disk_bytes_written,disk_bytes_read,prefetch_hits,wear_budget_skips,disk_full_skips,errors}`, `cinder.moe_cache.{enabled,cold_tier,slots_per_layer,total_experts,n_cached_layers,cache_vram_bytes,hits,misses,hit_rate,evictions,cpu_cold_evals,stream_bytes,waves_total}`, `cinder.layer_split_pipeline.{enabled,microbatch_steps,solo_attempts,solo_hits,solo_misses,solo_rollbacks}` (in `layer-split` mode), alongside `cinder.prefix_cache.disk_*`. `GET /metrics` exposes `cinder_serve_kv_blocks_{initial,max}`, `cinder_serve_kv_pool_grows_total`, `cinder_serve_kv_swap_{ram_bytes,disk_bytes,spills_total,restores_total,prefetch_hits_total,errors_total}`, `cinder_serve_moe_cache_{slots,vram_bytes,hits_total,misses_total,evictions_total,cpu_cold_evals_total,stream_bytes_total,waves_total}`, `cinder_serve_layer_split_pipe_{microbatch_steps_total,solo_attempts_total,solo_hits_total,solo_misses_total,solo_rollbacks_total}`, and `cinder_serve_prefix_cache_disk_*`.
- **Router:** The same settings are available as `router.toml` keys; see [docs/CLI.md](CLI.md#router-prefix-cache-settings-routertoml).
- **Privacy:** `.cpx` files store exact prompt and generated token IDs alongside KV/recurrent state; see [SECURITY.md](../SECURITY.md).

### Unix-Domain Socket Transport

`--host unix:/path/to/cinder.sock` makes `cinder-serve` (and `cinder serve --router`) listen on a Unix-domain socket instead of a TCP port. Every HTTP, SSE, and NDJSON endpoint behaves the same; only the transport changes.

```sh
cinder serve /path/to/model.gguf --host unix:/tmp/cinder.sock
cinder serve --router --router-config ~/.config/cinder/router.toml --host unix:/tmp/cinder.sock
curl --unix-socket /tmp/cinder.sock http://localhost/v1/models
cinder chat --url unix:/tmp/cinder.sock --prompt "Hello"
```

- **Permissions:** The socket is created with mode `0600` (owner only) and `FD_CLOEXEC`, so only processes of the same user can connect. The parent directory must already exist.
- **Stale-socket recovery:** If the path already holds a socket, startup probes it with a non-blocking connect. A refused connection means the socket is stale and it is unlinked; a live listener makes startup fail with `EADDRINUSE` instead of stealing the path. A path that exists but is not a socket (a regular file, directory, or symlink) is never removed.
- **Shutdown:** A clean shutdown closes the listener and unlinks the socket, but only if the path still refers to the socket this process created, so a successor's socket is never removed.
- **Trust model:** A `unix:` listener is treated as loopback. The loopback `Host`, `Origin`, and CORS rules in [Authentication & Browser-Origin Security](#authentication--browser-origin-security) still apply, and the non-loopback-without-API-key startup warning does not fire. Because only the owning user can reach the socket, there is no network or browser exposure; `--api-key` remains available for defense in depth.
- **Limits:** `--port` is ignored, `--port-file` is rejected (the socket path is the address), and the path must be non-empty, contain no whitespace or control characters, not end in `/`, and fit in `sockaddr_un.sun_path`.
- **Clients:** CLI commands — including `cinder mcp --url unix:/path/to/cinder.sock` ([docs/CLI.md](CLI.md#native-mcp-server-cinder-mcp)) — accept `unix:/path/to/cinder.sock` or `http+unix://<percent-encoded-path>` (for example `http+unix://%2Ftmp%2Fcinder.sock`); see [docs/CLI.md](CLI.md#unix-domain-socket-clients). Generic HTTP clients connect to the socket with any `Host` such as `localhost` (for example `curl --unix-socket`).

### Active-Request Keep-Awake (macOS)

On macOS, `cinder-serve` and `cinder serve --router` keep the machine from idle-sleeping while there is work to do, so a long generation or model load is not interrupted by the system going to sleep.

- **Mechanism:** An `IOPMAssertion` of type `kIOPMAssertionTypePreventUserIdleSystemSleep` is taken when the first unit of work starts and released 5 seconds after the last one ends (back-to-back requests share one assertion). Active work covers chat, completions, embeddings, rerank, audio, and Scope jobs, request preprocessing, dormant-model reloads, and (in router mode) request proxying, `POST /v1/models/load`, and model pulls. Idle and `dormant` servers hold nothing, so they never prevent system sleep. If the assertion cannot be taken, the server logs one warning and keeps serving.
- **Opt out:** `--no-keep-awake` on `cinder-serve` or `cinder serve --router`, or `keep_awake = false` in the `[router]` table of `router.toml`. The default is on. Other platforms do nothing.
- **Router children:** The router holds the single assertion and starts every child with `--no-keep-awake`. Changing `[router] keep_awake` takes effect when the router restarts, not on `POST /v1/router/reload`.
- **Observability:** `GET /v1/status` reports `keep_awake_active` (`true` while the assertion is held). `GET /metrics` exports the gauges `cinder_serve_keep_awake_active` (single server) and `cinder_router_keep_awake_active` (router), each `1` while held.

### Hung-GPU Watchdog

A wedged GPU dispatch can otherwise leave a server accepting requests it can never finish. The watchdog detects a stalled dispatch, marks the server `degraded`, and optionally exits so a supervisor can restart it.

- **Configuration:** `--gpu-watchdog-sec <N>` (default `120`; `0` disables). In `router.toml`, set `gpu_watchdog_sec` under `[router]` (default for every child) or per `[[models]]` entry. `--gpu-watchdog-sec`, `--gpu-watchdog-exit`, and `--no-gpu-watchdog-exit` are reserved and rejected inside a model's `extra_args`.
- **What is armed:** The watchdog arms around each active inference dispatch (`step_batch`, `embed`, `rerank`, `audio`, `tts`, and short `exclusive` engine tasks such as LoRA load/unload). Every prefill chunk, generated token, STT text delta, and TTS codec frame/PCM chunk counts as a heartbeat, so long prompts, generations, transcriptions, and syntheses that keep progressing never trip it. Model loading, dormant reloads, idle waiting, Scope counterfactual lookups, and long-running background Scope lease jobs (such as lens learning) are never armed.
- **On a trip:** A dispatch that stays silent longer than the timeout moves the server to the sticky `degraded` phase until the process restarts. `GET /health` returns HTTP `503` with `"status": "degraded"` and an `error` message, inference endpoints return `503` (`service_unavailable`) with `server degraded: gpu watchdog tripped after <ms>ms in <op>`, `POST /v1/memory/release` returns `503`, and the idle release never unloads a degraded engine. The trip is logged to `stderr` as `[cinder-serve] ERROR: gpu watchdog tripped after <ms>ms in <op> (model=<alias>)`.
- **Supervisor restart (`--gpu-watchdog-exit`):** With the flag, a trip logs the error and then terminates the process immediately with status `75` (`EX_TEMPFAIL`), so `launchd` or the router respawns a clean worker. `--no-gpu-watchdog-exit` (the single-server default) keeps the degraded server up for inspection. The router enables `--gpu-watchdog-exit` on every child it spawns, and `cinder service install` adds it to the `com.cinder.serve` LaunchAgent, unless the watchdog is disabled with `--gpu-watchdog-sec 0` (router: `gpu_watchdog_sec = 0`) or the caller passes their own `--gpu-watchdog-exit` / `--no-gpu-watchdog-exit`.
- **Scope of the restart:** The watchdog only ever exits the `cinder-serve` process. It never kills, restarts, or unloads the DriverKit `.dext` or `macrdnad`.
- **Observability:** `GET /v1/status` reports `watchdog_enabled`, `watchdog_timeout_sec`, `watchdog_tripped`, `watchdog_trips_total`, `watchdog_op` (the last armed operation), and `watchdog_stall_ms`; `phase` reads `"degraded"` after a trip. `GET /metrics` exports `cinder_serve_watchdog_trips_total` (counter) and `cinder_serve_watchdog_tripped` (gauge, `1` once tripped).

### Structured Logging, Request Tracing & Live Log API

Both `cinder-serve` and `cinder serve --router` emit structured component logs and one-line request completion records carrying a `request_id`:

- **Configuration precedence:** `CLI flags` > `[router]` keys in `router.toml` > environment variables (`CINDER_LOG_LEVEL`, `CINDER_LOG_FORMAT`, `CINDER_LOG_FILE`, `CINDER_LOG_MAX_MB`, `CINDER_LOG_BACKUPS`, `CINDER_OS_LOG`, `CINDER_LOG_PROMPTS`, `CINDER_FULL_LOGGING`) > defaults (`info`, `text`, stderr only, prompt/output capture off).
- **`X-Request-Id` tracing:** Incoming valid `X-Request-Id` request headers are preserved; otherwise a fresh `req_<16-hex>` ID is generated. Responses echo `X-Request-Id` on both JSON and SSE responses, and the router forwards `X-Request-Id` to upstream model children.
- **Privacy & redaction defaults:** Prompt and output bodies are omitted by default, and common credentials (`Authorization`, `Proxy-Authorization`, `X-Api-Key`, and `Cookie` headers/keys, `Bearer` tokens, `hf_...` tokens, and sensitive structured field keys `authorization`/`proxy-authorization`/`x-api-key`/`cookie`/`api-key`/`api_key`/`x_api_key`) are automatically redacted from logged messages, payloads, fields, and error strings. Enabling `--log-prompts` records redacted `input_payload`; enabling `--full-logging` switches severity to `debug` and captures both redacted `input_payload` and untruncated `output_payload` across streaming and non-streaming responses (emitting an explicit warning).
- **Quiet polling paths:** `/health`, `/v1/health`, `/v1/status`, `/metrics`, `/slots`, `/v1/models`, and `/v1/logs*` log completions at `debug` (or `warn`/`error` when HTTP status is `>= 400`).
- **Live HTTP/SSE & dynamic config (`/v1/logs*`):**
  - `GET /v1/logs` (`after`, `limit` `1..2000` default `200`, `level`, `component`, `model`, `q`) returns `{"records":[...],"next_seq":<n>,"config":{...}}`.
  - `GET /v1/logs/stream` streams `text/event-stream` `event: log` frames with `id: <seq>`, `Last-Event-ID` resume, 15s `: keepalive` comments, and a cap of 8 concurrent streams (`429 too_many_log_streams`).
  - `POST /v1/logs/config` validates JSON `{ "level"?, "log_prompts"?, "full_logging"? }` and applies changes live without restarting (`{"status":"ok","config":{...},"warning":"..."}`).
- **Web UI Monitor Logs console:** **Monitor → Logs** streams `/v1/logs/stream` live with source, severity, component, and `request_id` filtering (jumping directly from Chat's **Raw** view `X-Request-Id` badge), expandable structured fields and payload blocks, a prominent top-bar warning badge and one-click disable banner whenever `log_prompts` or `full_logging` is active, and an explicit confirmation warning dialog before enabling verbose prompt or full payload capture.

## Endpoints

| Endpoint | Description |
| --- | --- |
| `GET /health` | Returns `503` while loading, `200` (`"status":"ok"`) once ready, `200` (`"status":"dormant"`) after idle memory release, or `503` (`"status":"degraded"`) after a [hung-GPU watchdog](#hung-gpu-watchdog) trip (always public). |
| `GET /v1/models` | OpenAI model listing with `context_length`, `max_model_len`, `architecture`, `task` (`generation`, `embedding`, `rerank`, `audio_transcription`, or `audio_speech`), `audio`, `vision`, `video`, and `reasoning` capability metadata (plus router placement, `aliases`, and `profiles` in `--router` mode). |
| `POST /v1/chat/completions` | Streaming SSE and non-streaming chat completions (`n` in `1..16`, `prediction`, raw GBNF `grammar`, `prompt_cache_key`, `id_slot`, `<think>` → `reasoning_content`, `stream_options.include_usage`, `chat_template_kwargs`, `min_p`, `typical_p`, `repeat_penalty`, `repeat_last_n`, `xtc_*`, `dry_*`, `frequency_penalty`, `presence_penalty`, `logit_bias`, `logprobs`/`top_logprobs`, `thinking_token_budget`, `reasoning_effort`, `return_progress`, periodic `: keep-alive` SSE comments during long prefills, tool calling, structured outputs). |
| `POST /v1/completions` | Text completions (`n` in `1..16`, raw GBNF `grammar`, `prompt_cache_key`, `id_slot`, extended samplers, `frequency_penalty`, `presence_penalty`, `logit_bias`, integer `logprobs`, `return_progress`). |
| `POST /v1/embeddings` | Single or batched (up to 64) string or token-ID embeddings across causal LLMs and dedicated bidirectional encoders (`auto`/`mean`/`last`/`cls` pooling, SentenceTransformers `Dense` projection stacks, optional Matryoshka `dimensions`, `float`/`base64` encoding). |
| `POST /v1/rerank`, `/rerank` | Cohere / Jina / TEI-compatible document reranking (up to 1024 documents per request) across cross-encoder rerankers and causal yes/no rerankers (`query`, `documents` as strings or `{"text": ...}`, `top_n`, `return_documents`, `instruction`, `raw_scores`). |
| `POST /v1/audio/transcriptions`, `/v1/audio/translations` | OpenAI-compatible Whisper and Parakeet FastConformer-TDT speech-to-text (`multipart/form-data` with `file`, `model`, `language`, `prompt`, `response_format` = `json\|text\|srt\|vtt\|verbose_json`, `temperature`, `timestamp_granularities[]=segment`, and `stream=true` SSE `transcript.text.delta`/`transcript.text.done`; `/v1/audio/translations` is Whisper-only and returns `400` on Parakeet). |
| `POST /v1/audio/speech` | OpenAI-compatible text-to-speech across Qwen3-TTS, Orpheus-3B (+ SNAC 24 kHz), and Kokoro-82M (JSON or `multipart/form-data`: `model`, `input`, `voice`, `response_format` = `wav\|pcm\|flac\|aac`, `speed`, `instructions`, `language`, `stream`, `stream_format`, `seed`, plus Qwen3-TTS Base voice cloning via `ref_audio`, `ref_text`, `x_vector_only`). |
| `POST /v1/audio/voices` | Register a reusable Qwen3-TTS Base voice profile (`name`, `ref_audio` base64/multipart, optional `ref_text`, `x_vector_only`) usable by `voice: "<name>"` in `/v1/audio/speech`. `ref_audio` over 16 MiB or 30 s returns `413`; more than 256 profiles returns `429`. |
| `GET /v1/audio/voices` | List architecture-specific built-in TTS voices (`voices` array and `data` entries alongside `architecture`, `mode`, `backend`, `model`, and `voice_cloning`) and registered Qwen3-TTS Base voice-cloning profiles. In router mode, select the TTS model with `?model=<id>` (or rely on the sole `tts` model). |
| `DELETE /v1/audio/voices/{name}` | Delete a registered Base voice-cloning profile (router mode: same `?model=<id>` selection). |
| `POST /v1/messages` | Anthropic Messages API adapter (streaming SSE with `event: ping` prefill keep-alives and non-streaming, `thinking.budget_tokens`, `cache_control` validation with `cache_creation_input_tokens` / `cache_read_input_tokens`, `min_p`, `repeat_penalty`, tool definitions and `tool_use`/`tool_result` mapping). |
| `POST /v1/messages/count_tokens` | Anthropic exact prompt token count (`{"input_tokens": N}`) using the same chat template, tool declarations, and thinking mode as `POST /v1/messages` without running inference. |
| `POST /v1/responses` | Stateful OpenAI Responses API adapter (streaming SSE and non-streaming, `store` defaulting to `true`, `previous_response_id` multi-turn chaining, `prompt_cache_key`, raw GBNF `grammar`, `instructions`, multi-item `input` with `reasoning` and `function_call`/`function_call_output`, `reasoning.effort` thinking budgets, extended samplers, function tools, structured outputs). |
| `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}`, `GET /v1/responses/{id}/input_items` | Retrieve, delete, or list paginated input items (`limit` `1..100`, `order` `asc\|desc`, `after`/`before` cursors) for stored in-memory responses without waking a `dormant` engine (`404 response_not_found` when absent/expired). |
| `GET /slots`, `POST /slots/{id}?action=save\|restore\|erase` | Inspect batch slots (`id`, `is_processing`, `n_ctx`, `id_task`, `n_past`, `n_decoded`, `has_snapshot`, `snapshot_tokens`) and save/restore/erase `.cpx` v2 slot snapshots under `--slot-save-path` (`409` if slot is actively processing, `501` if `--slot-save-path` is unset for save/restore). |
| `POST /tokenize` | Encode text (`content` or `prompt`, optional `add_special`, `with_pieces`) into token IDs, count, and optional decoded pieces using the active tokenizer. |
| `POST /detokenize` | Decode an array of `tokens` back into UTF-8 `content`. |
| `POST /api/chat`, `/api/generate` | Native Ollama-compatible chat and completion endpoints with NDJSON streaming (`application/x-ndjson`, `stream: true` by default), `options` sampler mapping, `think` (`bool` or `low`/`medium`/`high`), `format` (`"json"` or JSON Schema), and chat `tools`. |
| `POST /api/embed`, `/api/embeddings` | Native Ollama-compatible single/batch (`input`) and legacy single (`prompt`) embedding endpoints. |
| `GET /api/tags`, `GET /api/ps`, `GET /api/version`, `POST /api/show` | Native Ollama-compatible model catalog, resident VRAM/context status (with `expires_at`), server version, and model template/metadata inspection. |
| `POST /api/pull`, `DELETE /api/delete`, `POST /api/copy`, `POST /api/create` | Ollama model lifecycle routes, available in router mode only (`cinder serve --router`); single-model `cinder-serve` answers them with HTTP `501`. See [Ollama Model Lifecycle](#ollama-model-lifecycle-router-mode). |
| `GET /v1/status` | Runtime status including top-level `hardware` host UMA memory metrics (`uma_total_bytes`, `uma_used_bytes`, `uma_wired_bytes`, `uma_active_bytes`, `uma_free_bytes`, `metal_wired_limit_bytes`), `cinder.placement` (`split_layer`, `n_layers`, `first_gpu`, `second_gpu`), `cinder.batch`, `cinder.kv_pool`, `cinder.kv_swap`, `cinder.moe_cache`, `cinder.chat_template_source`, `cinder.tool_call_parser`, and top-level `logging` state, plus prefix cache hit/miss and SSD write counters, `keep_awake_active`, and the `watchdog_*` fields. |
| `GET /v1/logs`, `GET /v1/logs/stream`, `POST /v1/logs/config` | Query recent structured log records, stream live SSE log events (`Last-Event-ID`, max 8 streams), or adjust `level` / `log_prompts` / `full_logging` live (loopback / `--api-key` gated). |
| `GET /`, `GET /assets/*` | Embedded offline Web UI (`share/cinder/ui/`, built with `make webui`): pre-gzipped static assets with encoding-distinct strong `ETag`/`304`, `immutable` caching on `/assets/*`, `no-cache` + strict offline CSP on HTML, SPA fallback strictly excluding API routes, and unauthenticated static shell delivery before `--api-key` checks (browsers prompt for the key in-app while all API routes remain authenticated). |
| `GET /v1/loras` | List loaded runtime LoRA adapters (`id`, `name`, `path`, `format`, `default_scale`, `default_active`, `rank_max`, `target_count`, `memory_bytes`, `draining`). |
| `POST /v1/loras` | Hot-load a named LoRA adapter (`{"name":"coder","path":"/path/to/adapter","scale":1.0,"default_active":false}`) without restarting (loopback or `--api-key`). |
| `DELETE /v1/loras/<name>` | Drain and unload a named LoRA adapter once in-flight slots finish (loopback or `--api-key`). |
| `POST /v1/memory/release` | Immediately unload weights into `dormant` state when idle (returns `409` if requests are active). |
| `GET /metrics` | Prometheus text exposition metrics (queue depth, batch utilization, KV pool usage, prefix cache RAM/SSD counters, `cinder_serve_keep_awake_active`, and `cinder_serve_watchdog_*`). |
| `GET /scope/*` | Cinder Scope interpretability UI and `/scope/api/*` endpoints (loopback only, never cross-origin). |

## Dedicated Embeddings, Bidirectional Encoders & Reranking (`/v1/rerank`)

Cinder runs dedicated embedding and reranker checkpoints natively across CPU, Apple Silicon Metal 4, and AMD R9700 HIP 7 without allocating unused KV cache blocks for bidirectional encoders:

- **Supported families:** BERT (including WordPiece tokenization and `BertForSequenceClassification`), RoBERTa / XLM-RoBERTa / BGE-M3 / `bge-reranker-v2-m3`, ModernBERT (global + local sliding-window attention, fused `Wqkv`/`Wi`, GeGLU/SiLU, `ModernBertForSequenceClassification`), bidirectional EmbeddingGemma (`gemma3_text` with `use_bidirectional_attention`, pre+post RMSNorm, QK-norm, dual-theta RoPE, and SentenceTransformers `modules.json` `Dense` stacks), headless `Qwen3-Embedding`, and causal `Qwen3-Reranker`.
- **Pooling & framing:** `POST /v1/embeddings` and Ollama `/api/embed` default to `auto` pooling (honoring each checkpoint's convention: `cls` for BERT/XLM-R/BGE-M3, `mean` for EmbeddingGemma/ModernBERT/general LLMs, `last` for `Qwen3-Embedding`); `POST /v1/embeddings` also accepts an explicit `pooling` override (`"auto"`, `"mean"`, `"last"`, or `"cls"`). String inputs are automatically framed with model special tokens and segment IDs; pre-tokenized integer arrays are passed through verbatim. `dimensions` validates against the post-`Dense` output width and re-normalizes Matryoshka prefixes.
- **Reranking (`POST /v1/rerank` / `POST /rerank`):** Cross-encoder checkpoints evaluate bidirectional `(query, document)` pairs with query-preserving truncation; causal rerankers (`Qwen3-Reranker` or general causal LLMs) score `sigmoid(logit("yes") - logit("no"))` (or raw logit when `raw_scores: true`) and reuse a single shared-query KV prefix across all documents on pure full-attention models. Results are sorted by descending `relevance_score`, tie-broken by ascending `index`, and `GET /metrics` exposes `cinder_serve_rerank_requests_total`.
- **Task guards:** Generation routes (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`, `/api/chat`, `/api/generate`) return HTTP `400` when serving an embedding or cross-encoder reranker model, and `/v1/rerank` returns HTTP `400` on dedicated non-reranker embedding models.

## Vision, Images & PDFs

Vision-language models (Qwen-VL Qwen3 / 3.5 / 3.6 / 3.8 / 4, Pixtral / Ministral, Gemma 3, LLaVA-SigLIP, Gemma 4, and Llama 4) accept images (PNG, JPEG, WebP, GIF, HEIC), PDFs, and videos (MP4, MOV, M4V, WebM where supported by macOS media frameworks, and animated GIF). Vision weights are read from Safetensors checkpoints and FITQ files directly, or from a GGUF multimodal projector supplied with `--mmproj <path>`. Sending media to a model without a vision encoder returns `400`. `GET /v1/models` and `GET /v1/status` report `vision`, `video`, `vision_arch`, `vision_device`, and `vision_memory_mb`.

### Flags

| Flag | Description |
| --- | --- |
| `--mmproj <path>` | GGUF multimodal projector paired with a text-only GGUF checkpoint. |
| `--vision-gpu <auto\|metal\|hip\|cpu>` | Where the vision encoder runs. `auto` uses Metal for every GPU mode (CPU for `single-cpu`), so an R9700-pinned text model spends no R9700 VRAM on the encoder. `hip` places it on the R9700. |
| `--no-vision` | Ignore vision weights and serve text only. |
| `--vision-cache-mb <N>` | Encoded-image cache size (default `512`; `0` disables). |
| `--max-pdf-pages <N>`, `--pdf-dpi <N>` | PDF page limit (default `16`) and rasterization resolution (default `150`). |
| `--allow-image-urls` | Allow `http(s)` image and video URLs (default off). |
| `--video-fps <F>` | Default video frame sampling rate in FPS, `0.1..30.0` (default `1.0`). |
| `--max-video-frames <N>` | Maximum frames sampled per video, `1..128` (default `32`). |
| `--max-video-bytes <N>` | Maximum raw video payload size in bytes, `1 MiB..256 MiB` (default `64 MiB`). |

### Request formats

```sh
# OpenAI Chat Completions: image_url parts (data: URIs) and PDF file parts
curl http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Summarize this document."},
    {"type": "file", "file": {"filename": "doc.pdf", "file_data": "data:application/pdf;base64,<BASE64>"}}]}]}'

# OpenAI Chat Completions: video_url parts (data: URIs or http(s) with --allow-image-urls)
curl http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,<BASE64>", "fps": 1.0, "max_frames": 16}},
    {"type": "text", "text": "Summarize what happens in this clip."}]}]}'

# OpenAI Chat Completions: input_audio parts (Gemma 4 E2B/E4B or Qwen2.5-Omni)
curl http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "input_audio", "input_audio": {"data": "<BASE64>", "format": "wav"}},
    {"type": "text", "text": "Summarize what is spoken in this clip."}]}]}'

# OpenAI Responses: input_image / input_video / input_audio / input_file
curl http://127.0.0.1:18080/v1/responses -H 'Content-Type: application/json' -d '{
  "input": [{"role": "user", "content": [
    {"type": "input_text", "text": "What is shown and heard here?"},
    {"type": "input_image", "image_url": "data:image/jpeg;base64,<BASE64>"},
    {"type": "input_audio", "input_audio": {"data": "<BASE64>", "format": "wav"}},
    {"type": "input_video", "video_url": "data:video/mp4;base64,<BASE64>", "fps": 1.0}]}]}'

# Anthropic Messages: image and document blocks (also accepted by /v1/messages/count_tokens)
curl http://127.0.0.1:18080/v1/messages -H 'Content-Type: application/json' -d '{
  "max_tokens": 256,
  "messages": [{"role": "user", "content": [
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "<BASE64>"}},
    {"type": "text", "text": "Describe this image."}]}]}'

# Ollama: base64 images array
curl http://127.0.0.1:18080/api/chat -d '{
  "messages": [{"role": "user", "content": "Describe this image.", "images": ["<BASE64>"]}]}'
```

`/v1/messages/count_tokens` computes the exact prompt token count for images and PDF pages from their dimensions without running the vision encoder. PDFs on `/v1/messages` use `{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", ...}}`; on Ollama, send PDFs through the OpenAI or Anthropic endpoints. Audio-in-VLM checkpoints (Gemma 4 E2B/E4B and Qwen2.5-Omni) accept up to 4 base64-encoded `input_audio` clips per user request (25 MiB / 30 s per clip; WAV, MP3, FLAC, M4A, AIFF, CAF), advertise `"audio"` in Ollama `POST /api/show` `capabilities`, and expose `audio_vlm`, `audio_vlm_arch`, `audio_vlm_device`, and `audio_vlm_memory_mb` in `GET /v1/status`; non-audio models reject `input_audio` with HTTP `400`.

### Security and limits

- **Remote URLs are off by default.** With `--allow-image-urls`, fetches are guarded against SSRF: loopback, private, link-local, and other non-public addresses are rejected. Without it, `http(s)` image URLs return `400` and only `data:` URIs are accepted.
- **Body cap & limits:** `cinder-serve` scales its HTTP body limit dynamically from `--max-video-bytes` (`max(64 MiB, ceil(max_video_bytes * 4/3) + 4 MiB)`); `cinder serve --router` scales its proxy body limit dynamically from the largest configured `max_video_bytes` across models (minimum 128 MiB). Oversized bodies return `413`. Each image/PDF item is limited to 32 MiB (max 32 images/pages per request), each video to `--max-video-bytes` (default 64 MiB, up to 256 MiB; max 4 native videos per request), and total decoded pixels across images and video frames are capped at 64 MP. Videos in non-`user` messages (`system`, `assistant`, `tool`) are rejected with `400`.
- **Per-family video encoding:** Qwen3-VL / Qwen3.5 / Qwen3.6 models pack sampled frames into `temporal_patch_size = 2` tubelets encoded in one batched ViT call and framed with upstream `<{t:.1f} seconds>` interleaved timestamps; Pixtral, SigLIP / Gemma 3, Gemma 4, and Llama 4 models expand sampled video frames into sequential image spans automatically.
- Corrupt files, unsupported types, and exceeded limits return `400` with a descriptive message.
- Images and videos are content-hashed, so repeated turns that reference the same media reuse the RAM and SSD prefix cache.

### Terminal chat

`cinder chat --image <path>` (repeatable, up to 32 MiB) attaches images or PDFs and `--video <path>` (repeatable, up to 256 MiB) attaches videos or animated GIFs to the first message; `/image <path>` and `/video <path>` queue files interactively for the next message.

## Speech-to-Text (`/v1/audio/transcriptions` & `/v1/audio/translations`)

Cinder runs Whisper (`whisper-tiny` through `whisper-large-v3`, `whisper-large-v3-turbo`, and `distil-whisper`) and NVIDIA Parakeet FastConformer-TDT (`parakeet-tdt-0.6b-v2` / `v3`, Hugging Face / NeMo and `mlx-community` safetensors including MLX 4/8-bit quantized checkpoints) speech-to-text checkpoints natively across CPU, Apple Silicon Metal 4, and AMD R9700 HIP 7:

- **Audio decoding:** Decodes WAV, MP3, M4A, AAC, FLAC, AIFF, CAF, MP4, MOV, and M4V directly into 16 kHz mono FP32 PCM using macOS `AudioToolbox` with an `AVFoundation` fallback for container tracks.
- **Flags:** `--max-audio-bytes <N>` (default `25 MiB`, range `1 MiB..256 MiB`) caps raw audio uploads; `--max-audio-seconds <N>` (default `7200`, range `1..28800`) caps decoded duration. `cinder-serve` scales its HTTP body limit dynamically when an STT checkpoint is loaded (`max(64 MiB, max_audio_bytes + 8 MiB)`), while keeping text-only servers at `64 MiB`.
- **Formats & streaming:** Supports `json` (default), `text`, `srt`, `vtt`, and `verbose_json` (segment timestamps, `avg_logprob`, `compression_ratio`, `no_speech_prob`, and `temperature`), plus `stream=true` SSE (`transcript.text.delta` / `transcript.text.done`, supported with `json` and `text`; `srt`, `vtt`, and `verbose_json` return `400`) with client-disconnect cancellation. `timestamp_granularities[]=segment` is supported; `word` returns `400`.
- **Whisper vs. Parakeet behavior:** Whisper processes audio longer than 30 seconds in timestamp-anchored sliding windows with optional `<|startofprev|>` conditioning, temperature fallback (`0.0..1.0`), and `/v1/audio/translations`. Parakeet FastConformer-TDT encodes chunked 128-bin NeMo log-Mel spectrograms with 8x `dw_striding` subsampling, RelPos FastConformer layers, and greedy TDT decoding with carried 2-layer LSTM state across chunks; because Parakeet TDT checkpoints do not support speech translation, `POST /v1/audio/translations` returns HTTP `400`.
- **Lifecycle & guards:** `GET /v1/models` reports `"architecture": "whisper"|"parakeet"`, `"task": "audio_transcription"`, and `"audio": true`; `POST /api/show` exposes `"general.architecture"` and `"audio_transcription"`; `/metrics` exposes `cinder_serve_audio_requests_total`; `--idle-release` and `POST /v1/memory/release` unload and transparently reload the STT engine on the next request. Calling `/v1/audio/*` on a non-STT server or text/embedding routes on an STT server returns `400`.

```sh
curl -s http://127.0.0.1:18080/v1/audio/transcriptions \
  -F file=@clip.m4a \
  -F model=whisper-turbo \
  -F response_format=verbose_json \
  -F 'timestamp_granularities[]=segment'
```

## Text-to-Speech (`/v1/audio/speech` & `/v1/audio/voices`)

Cinder runs dedicated speech synthesis across three architectures natively on CPU, Apple Silicon Metal 4, and AMD R9700 HIP 7:

- **Qwen3-TTS 12 Hz:** `Qwen/Qwen3-TTS-12Hz-{0.6B,1.7B}-{CustomVoice,VoiceDesign,Base}` and `mlx-community/Qwen3-TTS-12Hz-*` (BF16 / 8-bit / 6-bit / 5-bit / 4-bit) on single-device backends (`single-cpu`, `single-metal`, `single-hip`), including Base zero-shot voice cloning.
- **Orpheus-3B + SNAC 24 kHz:** Llama-3.2 3B speech backbone (`canopylabs/orpheus-3b-0.1-ft` and ungated HF/MLX/GGUF variants) across all single-device and dual-GPU backbone modes paired with a companion `snac_24khz` vocoder (`--snac-model <path>` or auto-discovered from `<model_dir>/snac_24khz`, `<model_dir>/snac.safetensors`, or the local model cache). Supports inline emotion tags (`<laugh>`, `<chuckle>`, `<sigh>`, `<cough>`, `<sniffle>`, `<groan>`, `<yawn>`, `<gasp>`) and 8 built-in English voices (`tara`, `leah`, `jess`, `leo`, `dan`, `mia`, `zac`, `zoe`).
- **Kokoro-82M:** `hexgrad/Kokoro-82M` and `mlx-community/Kokoro-82M-{bf16,8bit,4bit}` (~350 MiB FP32 resident single-device footprint) with built-in zero-Python English text normalization / G2P (plus optional runtime `libespeak-ng` probing), 54 voices across 9 languages, and weighted voice blending (`"af_bella:0.6,af_heart:0.4"`).

- **Request JSON fields (`POST /v1/audio/speech`):**
  - `model` — target model ID or alias (used by `cinder serve --router` to route to a TTS child).
  - `input` — non-empty UTF-8 text to synthesize, bounded by `--max-tts-chars` (default `4096`).
  - `voice` — architecture-specific speaker name (case-insensitive), Kokoro weighted blend (`"af_bella:0.6,af_heart:0.4"`), or OpenAI voice alias (`alloy`, `echo`, `fable`, `onyx`, `nova`, `shimmer`, `ash`, `coral`, `sage`, `ballad`, `verse` mapped cleanly to each model's default voices). Unknown voices return `400` (`invalid_request_error`) listing the architecture's supported voices.
  - `response_format` — `wav` (default, 24 kHz mono PCM S16LE with RIFF/WAVE header), `pcm` (raw 24 kHz mono PCM S16LE), `flac` (16-bit lossless FLAC via macOS `AudioToolbox`), or `aac` (MPEG-4 AAC in M4A container via macOS `AudioToolbox`). Unsupported formats such as `mp3` or `opus` return `400`.
  - `speed` — finite float in `[0.25, 4.0]` (default `1.0`), applied via duration scaling (Kokoro) or pitch-preserving stateful WSOLA time-scaling (Qwen3-TTS, Orpheus-3B).
  - `instructions` — optional style/emotion prompt on Qwen3-TTS `CustomVoice` checkpoints and required persona/timbre description on `VoiceDesign` checkpoints.
  - `language` — `"auto"` (default), native language name, or ISO-639-1 / regional tag (`en`, `zh`, `ja`, `ko`, `de`, `fr`, `es`, `it`, `pt`, `ru`, and regional forms; inferred from the Kokoro voice prefix when `"auto"`).
  - `stream` / `stream_format` — setting `stream: true` or `stream_format: "audio"` enables chunked HTTP audio streaming (`Transfer-Encoding: chunked`) for `pcm` and `wav`; requesting streaming with `flac` or `aac` returns `400`.
  - `seed` — optional unsigned 64-bit integer seed for reproducible sampling and deterministic vocoder noise.
- **Voice discovery (`GET /v1/audio/voices`):** Returns `200` JSON containing `"object": "list"`, `"model"`, `"architecture"` (`"qwen3_tts"`, `"orpheus_tts"`, `"kokoro"`), `"mode"`, `"backend"`, `"voices"` (sorted string array), and `"data"` (`[{"id","name","object":"voice"}]`). Returns `400` when the server is not hosting a TTS model.
- **Response headers & streaming semantics:** `Content-Type` is `audio/wav`, `audio/pcm`, `audio/flac`, or `audio/aac`. Streaming `wav` writes a single 44-byte RIFF/WAVE header with `0xFFFFFFFF` RIFF and `data` chunk sizes followed by streamed PCM S16LE chunks. HTTP status and headers are deferred until the first audio chunk is ready, so validation, dormant-wake, or pre-first-chunk runtime failures return HTTP `400`, `503`, or `500` JSON error envelopes instead of a truncated audio stream.
- **Flags:** `--snac-model <path>` sets the SNAC 24 kHz vocoder directory or `.safetensors` file for Orpheus-3B; `--tts-arch <auto|qwen3|orpheus|kokoro>` overrides TTS architecture auto-detection; `--max-tts-chars <N>` (default `4096`, range `64..32768`) caps input text length; `--max-tts-seconds <N>` (default `300`, range `1..1800`) caps synthesized audio duration.
- **Lifecycle & guards:** `GET /v1/models` reports `"task": "audio_speech"`, `"tts": true`, and `"voices"`; `GET /api/tags`, `GET /api/ps`, and `POST /api/show` expose TTS metadata, `"voices"` in `model_info`, and `"audio_speech"`, `"tts"`, and `"voices"` capabilities; `/metrics` exposes `cinder_serve_tts_requests_total`; `--idle-release` and `POST /v1/memory/release` unload into `dormant` state and transparently reload the TTS engine on the next request. Calling `/v1/audio/speech` or `/v1/audio/voices` on a non-TTS server, or calling chat/completions/embeddings/rerank/transcriptions routes on a TTS server, returns `400`.


```sh
# Synthesize WAV audio from CustomVoice
curl -s http://127.0.0.1:18080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","input":"Hello from Cinder.","voice":"alloy","response_format":"wav"}' \
  -o speech.wav

# Stream 24 kHz mono S16LE PCM chunks with style instructions
curl -sN http://127.0.0.1:18080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","input":"Streaming speech synthesis.","voice":"vivian","instructions":"Warm, measured cadence.","language":"en","response_format":"pcm","stream":true}' \
  > speech.pcm
```

## Authentication & Browser-Origin Security

- **API keys:** When `CINDER_API_KEY` or `--api-key` is configured, all `/v1/*` endpoints and `/metrics` require a matching key via `Authorization: Bearer <key>` or `X-Api-Key: <key>` (checked in constant time). `GET /health` and CORS `OPTIONS` preflights remain accessible without a key.
- **Unix-domain sockets:** A `unix:` listener is loopback-equivalent and owner-only (`0600`); see [Unix-Domain Socket Transport](#unix-domain-socket-transport).
- **CORS & DNS rebinding:** Wildcard CORS is off by default. Loopback listeners only allow loopback browser origins unless `--cors-origin` is set, reject non-loopback `Host` headers, block cross-origin/cross-site browser `POST` requests without explicit CORS opt-in, and reject duplicate `Host`, `Origin`, or `Sec-Fetch-Site` headers (`400 Bad Request`). See [SECURITY.md](../SECURITY.md).


## Samplers, Thinking Budgets & Ollama Compatibility

- **Sampler pipeline:** Penalties (`repeat_penalty`, `frequency_penalty`, `presence_penalty`, `DRY`) and `logit_bias` apply first, followed by grammar / thinking-budget token masking (forbidden tokens are never unmasked), logprob capture, and probability filters (`top_k`, `typical_p`, `top_p`, `min_p`, `XTC`, temperature). Per-request fields override CLI defaults; `min_p: 0`, `typical_p: 1`, `repeat_penalty: 1`, `xtc_probability: 0`, and `dry_multiplier: 0` disable each stage.
- **Thinking token budgets & `reasoning_effort`:** Enforce a hard token budget inside `<think>…</think>` via `thinking_token_budget` (OpenAI), `thinking.budget_tokens` (Anthropic), or symbolic `reasoning_effort` / `reasoning.effort` tiers (`none`: off + strict, `minimal`: `256`, `low`: `1024`, `medium`: `4096`, `high`: `16384`). Once the budget is exhausted, decoding forces the tokenizer's `</think>` closing sequence and composes cleanly with JSON Schema / tool-call grammars and speculative rollback.
- **Prefill progress & SSE keep-alives:** Streaming requests emit periodic keep-alive frames every 5 seconds while queued or prefilling (`: keep-alive` comments on OpenAI / Responses; `event: ping` on Anthropic) so reverse proxies and SDKs do not time out on long prompts. Set `return_progress: true` on streamed `/v1/chat/completions` or `/v1/completions` requests to receive `prompt_progress` chunks (`total`, `cache`, `processed`, `time_ms`) as prefill chunks complete.
- **Ollama API (`/api/*`):** Clients such as Open WebUI, Continue, and Ollama SDKs can point directly at `http://127.0.0.1:18080`. All `/api/*` routes enforce the same `--api-key` and CORS / DNS-rebinding policy as `/v1/*`, return `{"error": "..."}` error envelopes, and cancel queued/prefilling generations promptly when a streaming client disconnects.
- **`keep_alive` residency control:** `/api/chat`, `/api/generate`, `/api/embed`, and `/api/embeddings` accept Ollama's `keep_alive` to set how long the model stays loaded after the request. Accepted values are duration strings (`"5m"`, `"1h30m"`, `"500ms"`, `"200us"` / `"200µs"`), numbers (seconds), and `null` (inherit the server default). `0` or `"0"` unloads the model as soon as it is idle, and any negative value (`-1`, `"-1m"`) keeps it loaded indefinitely. A malformed value returns HTTP `400`. The setting applies until the next request that carries a `keep_alive`, overriding `--idle-release`; in router mode it is applied per model slot, and pinned slots ignore unloads and TTL shortening.
- **Empty-request load / unload:** Following Ollama's convention, a request with no work to do only manages residency. On `/api/chat` (empty or absent `messages`) and `/api/generate` (empty or absent `prompt` and no `images`), `keep_alive: 0` unloads the model without waking a dormant or unloaded instance and replies with `"done": true` and `"done_reason": "unload"`, while any other (or omitted) `keep_alive` loads the model, applies the TTL, and replies with `"done_reason": "load"`. On `/api/embed` and `/api/embeddings` with empty input, `keep_alive: 0` likewise unloads without waking and returns an empty embedding response (`"embeddings": []` / `"embedding": []`), while non-zero or omitted `keep_alive` loads the model and applies the TTL.
- **`GET /api/ps` `expires_at`:** Each loaded model reports `expires_at` (an RFC 3339 UTC timestamp for when it will be unloaded if no further request arrives) whenever a finite idle expiration deadline is active. Pinned models, models loaded with an indefinite `keep_alive`, and models with no idle TTL omit `expires_at`.

## Chat Templates (Jinja2)

`cinder-serve` and `cinder-infer` include a native C++20 Jinja2 chat-template engine with strict taint tracking so untrusted client inputs (`messages`, `tools`, `chat_template_kwargs`) are always encoded as ordinary text and can never forge special/control token IDs.

- **Resolution precedence:**
  1. `--chat-template-file <path>` — compiled eagerly at startup; unreadable files or syntax errors fail startup immediately, and runtime `raise_exception(...)` calls return HTTP `400`.
  2. Embedded checkpoint `chat_template` (GGUF `tokenizer.chat_template` or Hugging Face `tokenizer_config.json`) — compiled eagerly when the template references `messages`; if compilation or runtime evaluation fails, Cinder logs a one-time warning and falls back to the built-in architecture renderer. Gemma 1 / 2 / 3 checkpoints render multi-turn chat through this embedded Jinja2 template (with automatic `<end_of_turn>` stop-token and `generation_config.json` EOS registration), as there is no built-in multi-turn Gemma 1 / 2 / 3 renderer.
  3. Built-in per-architecture renderer (`qwen2`/`qwen3`/`qwen35`/`qwen4exp`, `llama`, `phi3`, `gpt-oss` Harmony `<|start|>...<|message|>...<|end|>` with `<|return|>` EOG, `llama4` `<|header_start|>...<|header_end|>\n\n...<|eot|>` with `<|eot|>`/`<|eom|>` EOG, `gemma3n` `<start_of_turn>...<end_of_turn>`, `gemma4` `<|turn>...<turn|>` with `<turn|>` EOG, `cohere` `<|START_OF_TURN_TOKEN|>...<|END_OF_TURN_TOKEN|>`, `deepseek2`, `glm5_next`, `inkling2_loop`).

- **`chat_template_kwargs`:** `POST /v1/chat/completions` accepts a JSON object in `chat_template_kwargs` and forwards every key (such as `enable_thinking` or custom model template flags) directly into the Jinja2 template context. Non-object values and non-boolean (non-null) `enable_thinking` values return HTTP `400`; `enable_thinking: null` inherits the server default.
- **Observability:** `GET /v1/status` reports `cinder.chat_template_source` (`"file"`, `"embedded"`, or `"builtin"`) and `cinder.tool_call_parser`.

## Tool Calling & Structured Outputs

`/v1/chat/completions` accepts OpenAI `tools`, `tool_choice` (`"auto"`, `"none"`, `"required"`, or `{"type": "function", "function": {"name": ...}}`), `parallel_tool_calls`, and `response_format`:

```sh
curl -s http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
  "tools": [{"type": "function", "function": {"name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
  "tool_choice": "required"
}'
```

### Tool-Call Formats & Parsing

- **Native chat templates & auto-detection:** Cinder auto-detects the tool-call format from the active chat template, tokenizer vocabulary, and model architecture (overridable via `--tool-call-parser <auto|none|hermes|qwen_xml|llama3|inkling2|glm_xml|kimi_k2|mistral|deepseek|gemma|minimax>`). Supported formats:
  - `hermes` (`<tool_call>{"name":…,"arguments":{…}}</tool_call>`)
  - `qwen-xml` (`<tool_call><function=…><parameter=…>…</parameter></function></tool_call>`)
  - `llama3-json` (`{"name":…,"parameters":{…}}`)
  - `inkling2-json` (`<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{…}}<|end_message|>`)
  - `glm-xml` (`<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`)
  - `kimi-k2` (`<|tool_calls_section_begin|><|tool_call_begin|>functions.NAME:0<|tool_call_argument_begin|>{…}<|tool_call_end|><|tool_calls_section_end|>`)
  - `mistral` (v3 `[TOOL_CALLS] [{…}]` and v11 `[TOOL_CALLS]NAME[ARGS]{…}` with single-token `[TOOL_CALLS]` / `[ARGS]` framing)
  - `deepseek` (V3 `<｜tool▁calls▁begin｜>…function<｜tool▁sep｜>NAME\n```json\n{…}\n```…` and V3.1 `<｜tool▁call▁begin｜>NAME<｜tool▁sep｜>{…}<｜tool▁call▁end｜>`)
  - `gemma` (`<start_function_call>call:NAME{k:<escape>v<escape>}<end_function_call>`, selected automatically for `gemma` / `gemma2` / `gemma3` / `gemma3n` checkpoints or whenever `<start_function_call>` is present in the chat template or vocabulary)
  - `minimax` (`<minimax:tool_call><invoke name="NAME"><parameter name="K">V</parameter></invoke></minimax:tool_call>`, selected automatically for `minimax-m2` / `minimax_m2` checkpoints)
  Tool definitions, assistant `tool_calls` history, and `tool` role results are rendered by the active Jinja2 template (or the model's built-in renderer). Generated calls are returned as `message.tool_calls` with `finish_reason: "tool_calls"`; when streaming, each call arrives as one complete `delta.tool_calls` entry once it closes.
- **`tool_choice: "auto"`:** Lets the model decide and parses calls incrementally across streaming chunks with malformed-output recovery across all 10 formats (for example: unclosed Qwen/GLM/MiniMax XML tags, Inkling 2 calls missing `<|end_message|>`, and Gemma `<escape>` value unescaping). With `"auto"` plus `response_format`, replies not starting with the active format's opening sentinel return JSON content; Llama 3 replies parse as a call only when matching `{"name": "<tool>", "parameters": {…}}` with a declared tool and no trailing text.
- **`tool_choice: "required"` & named functions:** Constrain decoding via CFG grammar across all 10 formats so every emitted call satisfies the function's `parameters` schema, exempting format-owned special framing tokens (`<|message_model|>`, `<|tool_calls_section_begin|>`, `[TOOL_CALLS]`, `[ARGS]`, `<｜tool▁*｜>`, `<start_function_call>`, `<escape>`, etc.) in the grammar token trie. In XML/tag-delimited formats (`qwen-xml`, `glm-xml`, `minimax`), string parameters are written raw (`minLength`/`maxLength` and `pattern` are enforced; `if`/`then`/`else` on a string parameter returns `400`).
- **`tool_choice: "none"`:** Omits tool definitions from the prompt.
- **Inkling 2 framing:** `<|message_model|>`, `<|content_invoke_tool_json|>`, and `<|end_message|>` are emitted as single chat-marker tokens, parallel calls follow back to back, forced replies open directly with the call, and replies are not split into `reasoning_content`.

### Structured Outputs & Supported JSON Schema Subset

- **`response_format`:** `{"type": "json_object"}` constrains output to a JSON object; `{"type": "json_schema", "json_schema": {"name": ..., "schema": {...}}}` constrains output to the schema. When thinking is enabled, the answer may follow one `<think>…</think>` block and is constrained whether or not the model opens it.
- **Supported JSON Schema subset:** `type` (including type arrays), `properties` / `required` / `additionalProperties`, `items` / `prefixItems` / `minItems` / `maxItems`, `enum` / `const`, `anyOf` / `oneOf` (treated as `anyOf`, up to 256 branches; sibling keywords apply to every branch), `allOf` (merged: types intersected, bounds tightened), local `$ref` (including recursive `#/$defs/...`), `nullable`, string `minLength` / `maxLength` and `pattern` (a bounded ECMA-262 regular subset with unanchored JSON Schema semantics; backreferences, lookarounds, and `\b` / `\B` are rejected), integer and `number` `minimum` / `maximum` / `exclusiveMinimum` / `exclusiveMaximum` (Draft-04 boolean and Draft-07+ numeric forms) as exact fixed-decimal bounds within ±9e15 and up to 12 fractional digits, bounded rational or decimal `multipleOf` (`p / 10^s` with `p <= 1000` and `s <= 6`), object constraints `propertyNames`, `patternProperties` (up to 8 patterns), `minProperties` / `maxProperties` (`0..32`), and `dependentRequired`, array `contains` / `minContains` / `maxContains` (`0..16`), and discriminated `if` / `then` / `else` (the `if` schema must be a discriminable object test on `properties` / `required`).
- **Property ordering & rejection:** Properties are generated in schema order, and objects declaring `properties` allow no extra keys unless `additionalProperties` permits them. `format` and annotations are ignored. Unenforceable or over-ambiguous schemas (`uniqueItems: true`, `not`, `dependentSchemas`, `unevaluatedItems`, non-discriminable `if`/`then`/`else`, or excessive ambiguous `anyOf` branches) are rejected with `400`. Schemas that exceed the decoder's parse-state limit during generation fail with `500` (streaming ends without `[DONE]`).
- **Raw GBNF `grammar`:** `/v1/chat/completions`, `/v1/completions`, and `/v1/responses` accept a `llama.cpp`-compatible raw GBNF `"grammar"` string (literals, escapes, ASCII/UTF-8 character classes and negated classes, quantifiers `?`/`*`/`+`/`{m,n}`, grouping, alternation, `#` comments, multi-line continuations, and optional `<think>…</think>` root wrapping on reasoning models). Cannot be combined with non-text `response_format` / `text.format` or active `tools`.
- **Multi-choice `n > 1`, `prediction`, `prompt_cache_key`, and `id_slot`:** `/v1/chat/completions` and `/v1/completions` support `n` in `1..16` (concurrently batched with shared prefix prefill, deterministic `seed + index` offsets, and interleaved SSE streaming), `prompt_cache_key` (SHA-256 domain-isolated prefix-cache namespacing across RAM, CoW KV blocks, and `.cpx` disk), and soft `id_slot` affinity. `/v1/chat/completions` also supports OpenAI `prediction` (`{"type":"content","content":...}`), accelerating matching regions via batched target verification with localized-edit anchor resync and reporting `usage.completion_tokens_details.{accepted_prediction_tokens,rejected_prediction_tokens}` (falling back transparently to standard decode on ineligible models/options).
- **Speculation & batching:** Constrained requests support both solo speculative decoding (with zero-allocation grammar checkpoint rollback) and concurrent batched decode (auto-switching when concurrency `>= 2`), preserving grammar state through preemption and releasing it on completion or cancellation.

## Multi-Model Router (`cinder serve --router`)

`cinder serve --router` runs a native HTTP/SSE reverse proxy and supervisor managing isolated loopback `cinder-serve` child processes across independent Apple Silicon Metal and AMD R9700 HIP VRAM pools.

```sh
# Zero-config cache-backed router (discovers ~/.cache/cinder/models)
cinder serve --router --port 18080 --auto-policy hip-first

# Config-driven router with pinned models, LRU eviction, and zero-reload <model>:<profile> presets
cinder serve --router --router-config ~/.config/cinder/router.toml --port 18080
```

- **Calibration (`--calibration <path>`, `--no-calibration`):** By default, the router loads `~/.config/cinder/calibration.json` (or `$CINDER_CALIBRATION_PATH`, unless `--no-calibration` or `CINDER_NO_CALIBRATION=1` is set), verifies the live Metal and R9700 hardware fingerprint, uses calibrated `hip_split_ratio` during multi-device auto-fit planning, and forwards `--calibration <path>` or `--no-calibration` to every spawned `cinder-serve` child process. Explicit `router.toml` keys and `extra_args` always take precedence (`CLI / router.toml > model calibration > host calibration > built-in defaults`).

### Example `router.toml`

```toml
[router]
host = "127.0.0.1"
port = 18080
auto_policy = "hip-first"
max_loaded = 4
idle_ttl = "10m"
discover_cache = true
keep_awake = true      # macOS: hold an idle-sleep assertion while requests, loads, or pulls are active; false disables
gpu_watchdog_sec = 120 # hung-GPU watchdog timeout for every child in seconds (0 disables; per-model override allowed)
log_level = "info"     # error | warn | info | debug
log_format = "text"    # text | json
# log_file = "~/.local/state/cinder/router.log"  # optional rotating log file (0600); also log_max_mb, log_backups
# os_log = false
# log_prompts = false
# full_logging = false
# host = "unix:/tmp/cinder.sock"  # listen on an owner-only Unix-domain socket instead of TCP (port is ignored)

[[models]]
id = "coder"
model = "mlx-community/Qwen3-8B-4bit"
aliases = ["qwen-coder"]
mode = "auto"           # auto | single-hip | single-metal | layer-split | expert-split | speculative | prefill-decode | prefill-accel | single-cpu
auto_policy = "hip-first"
pin = true              # preloaded at startup; exempt from LRU eviction & idle TTL
context_len = 8192
weights = "auto"        # none | auto | q8_0 | fp8 | q4_0 | mlx8 | mlx4 | mxfp4 (optional [router] default)
kv_type = "q8_0"

[models.profiles.fast]
enable_thinking = false
temperature = 0.2
min_p = 0.05
max_tokens = 1024

[models.profiles.deep]
enable_thinking = true
reasoning_effort = "high"
thinking_token_budget = 8192
repeat_penalty = 1.05
repeat_last_n = 128
temperature = 0.6

[[models]]
id = "embed"
model = "google/embeddinggemma-300m"
role = "embed"          # auto | chat | embed | rerank (defaults auto placement to Metal UMA)
pin = true              # keep pinned on Metal alongside primary LLMs on R9700
```

When a router runs with global `auto_policy = "hip-first"`, models whose detected task is `embedding` or `rerank`—or that declare `role = "embed"` or `role = "rerank"`—automatically default to `metal-first` placement under `mode = "auto"`, keeping small RAG encoders/rerankers co-resident on Apple Silicon unified memory without evicting large LLMs on the R9700 (falling back to HIP if Metal memory is full). Explicit `mode = "single-hip"` or per-model `auto_policy = "hip-first"` always overrides this default.

Requests targeting `coder:fast` or `qwen-coder:fast` route to the already-loaded `coder` child and overlay omitted fields without reloading weights: `temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`, `max_tokens`, `enable_thinking`, `reasoning_effort`, and `system_prompt` map into each endpoint's dialect (OpenAI, Anthropic, Responses, or Ollama `options`/`think`), and `thinking_token_budget` applies to OpenAI and Anthropic (setting `0` also disables `think` on Ollama).

Vision-capable models take these optional keys, forwarded to the spawned `cinder-serve` child:

```toml
[[models]]
id = "vision"
model = "owner/vision-model-gguf:Q4_K_M"
mmproj = "mmproj.gguf"        # GGUF projector; relative paths resolve against the router.toml directory
vision_gpu = "metal"          # auto | metal | hip | cpu | disabled
allow_image_urls = false      # permit http(s) image and video URLs (SSRF-guarded)
max_pdf_pages = 16            # 1..32
pdf_dpi = 150                 # 72..300
video_fps = 1.0               # 0.1..30.0
max_video_frames = 32         # 1..128
max_video_bytes = 67108864    # 1 MiB..256 MiB
role = "stt"                  # auto | chat | embed | rerank | stt (alias: audio) | tts
max_audio_bytes = 26214400    # 1 MiB..256 MiB (Whisper / Parakeet STT models)
max_audio_seconds = 7200      # 1..28800 (Whisper / Parakeet STT models)
max_tts_chars = 4096          # 64..32768 (Qwen3-TTS models)
max_tts_seconds = 300         # 1..1800 (Qwen3-TTS models)
```

The router budgets the vision encoder on the Metal working set (or R9700 VRAM with `vision_gpu = "hip"`) when placing the model, and scales its proxy body limit dynamically from the largest configured `max_video_bytes` or `max_audio_bytes` across models (minimum 128 MiB) so base64 images, PDFs, videos, and multipart audio uploads pass through. Under `auto_policy = "hip-first"`, `stt` and `tts` models (including auto-detected `ModelTask::SpeechToText` and `ModelTask::TextToSpeech` checkpoints) follow the same Metal-first auxiliary placement default as `embed` and `rerank` unless overridden by `mode` or per-model `auto_policy`. `extra_args` cannot carry `--mmproj`, `--vision-gpu`, `--no-vision`, `--allow-image-urls`, `--max-pdf-pages`, `--pdf-dpi`, `--video-fps`, `--max-video-frames`, `--max-video-bytes`, `--max-audio-bytes`, `--max-audio-seconds`, `--max-tts-chars`, or `--max-tts-seconds`.

Router models accept `draft_mode = "external"`, `"mtp"`, `"dflash2"`, or `"eagle3"`. Set the drafter with the `draft_mode`, `draft_model`, `mtp_model`, `dflash2_model`, and `eagle3_model` keys (`dflash2` requires `dflash2_model` and `eagle3` requires `eagle3_model` pointing to a local checkpoint directory or Hugging Face reference; both forbid `draft_model`, `mtp_model`, and the other sidecar key, and require `mode = "speculative"` with the same device for `--draft-gpu` and `--target-gpu` via `extra_args`). `extra_args` cannot carry `--draft-mode`, `--draft-model`, `--mtp-model`, `--dflash2-model`, or `--eagle3-model`. Speculative placement (`--draft-gpu`, `--target-gpu`) still goes through `extra_args`.

### Router Endpoints & Lifecycle

- **OpenAI / Anthropic / utility proxy:** `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/embeddings`, `POST /v1/rerank`, `POST /rerank`, `POST /v1/audio/transcriptions`, `POST /v1/audio/translations` (transparent `multipart/form-data` binary and SSE forwarding), `POST /v1/audio/speech` (routing by JSON `model` to a `role = "tts"` child with transparent fixed-`Content-Length` and chunked audio streaming), `POST /v1/messages`, `POST /v1/messages/count_tokens`, `POST /v1/responses`, `POST /tokenize`, and `POST /detokenize` (transparent SSE streaming with client-disconnect cancellation, automatic lazy load, and per-device LRU eviction of idle unpinned models). For `/tokenize` and `/detokenize`, `model` may be omitted when exactly one model is currently loaded or configured.
- **Ollama proxy & aggregation:** `POST /api/chat`, `POST /api/generate`, `POST /api/embed`, `POST /api/embeddings`, and `POST /api/show` (accepting `model` or legacy `name`) forward to the target child (including `keep_alive`, which sets the per-slot idle TTL) with incremental NDJSON streaming and `<model>:<profile>` overlays. `GET /api/version`, `GET /api/tags` (all configured and cache-discovered models, profiles, and named `<id>:<adapter>` / `<alias>:<adapter>` LoRA tags without waking dormant children), and `GET /api/ps` (currently loaded children with VRAM usage, device mode, context length, and `expires_at`) are served natively by the router.
- **Ollama model lifecycle:** `POST /api/pull`, `DELETE /api/delete`, `POST /api/copy`, and `POST /api/create` are handled by the router itself; see [Ollama Model Lifecycle](#ollama-model-lifecycle-router-mode).
- **Model catalog & LoRA adapters:** `GET /v1/models` lists configured models, aliases, `<id>:<profile>` / `<alias>:<profile>` virtual entries, and `<id>:<adapter>` / `<alias>:<adapter>` named LoRA entries (from `[[models]]` `loras = ["name=path[:scale]", ...]`, whose FP16 bytes are accounted for in per-device VRAM reservations and forwarded as `--lora` to spawned children). Standalone `cinder-serve` also supports per-request adapter selection on `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`, `/api/chat`, and `/api/generate` via `model: "<alias>:<adapter>"`, `"lora": "<name>"` (`null` for base-only), or `"adapters": [{"name": "<name>", "scale": 0.8}]` with automatic continuous sub-batching and PrefixCache/CoW KV isolation (per-request LoRA selection is rejected with HTTP `400` on `/v1/embeddings`, `/v1/rerank`, `/api/embed`, and `/api/embeddings`).

- **Lifecycle & observability (API-key gated):**
  - `POST /v1/models/load` (`{"model":"coder"}`) — pre-warm a model on its resolved device pool.
  - `POST /v1/models/unload` (`{"model":"coder","force":false}`) — stop and release a model's child process.
  - `POST /v1/memory/release` (`{"device":"all"|"metal"|"hip","include_pinned":false}`) — unload idle models on the requested device scope.
  - `POST /v1/router/reload` (or `SIGHUP`) — atomically reload `router.toml` without dropping in-flight traffic.
  - `GET /v1/status` and `GET /metrics` — live per-device pool usage, loaded/pinned slots, active in-flight counts, and load/eviction counters.
  - `GET /v1/status?model=<id>`, `GET /metrics?model=<id>`, and `GET /slots?model=<id>` — read-only non-waking telemetry proxy forwarding to an already-loaded child (supporting canonical IDs, profile aliases, and percent-encoded model names) without exposing internal child bearer tokens, triggering cold loads, incrementing `active_requests`, or resetting idle-unload TTLs. Returns `400` (`model_required`) when `model` is empty (or omitted on `/slots`), `404` (`model_not_found`) for unknown/removed models, `409` (`model_not_loaded`) when the model is unloaded/loading/unloading, `502` (`model_telemetry_unavailable`, never marking the child crashed) on upstream telemetry error/timeout, and `503` (`shutting_down`) during shutdown.
  - `GET /v1/logs[?model=<id>]`, `GET /v1/logs/stream[?model=<id>]`, and `POST /v1/logs/config` — query/stream router logs or tail a child's JSONL log file directly from disk when `model` is supplied (supporting inactive/unloaded models without waking them), and propagate `POST /v1/logs/config` updates to newly spawned children and currently `Ready` children via observer leases without waking dormant slots.
- **Unix-domain socket:** `host = "unix:/path/to/cinder.sock"` in `[router]` (or `--host unix:/path/to/cinder.sock`) serves the router on an owner-only `0600` socket; see [Unix-Domain Socket Transport](#unix-domain-socket-transport). Router-managed children still listen on loopback TCP, and `[router] host` is not changed by `POST /v1/router/reload`.
- **Keep-awake & watchdog:** The router holds the single macOS keep-awake assertion for the whole pool (`--no-keep-awake`, `keep_awake = false`) and reports it as `keep_awake_active` in `GET /v1/status` and `cinder_router_keep_awake_active` in `GET /metrics`. Children run with `--no-keep-awake` and `--gpu-watchdog-exit`, so a child whose GPU stalls exits with status `75`, is reaped, and is replaced by a fresh child on the next request; see [Active-Request Keep-Awake](#active-request-keep-awake-macos) and [Hung-GPU Watchdog](#hung-gpu-watchdog).
- **Background service:** Install as a persistent LaunchAgent via `cinder service install --router --router-config ~/.config/cinder/router.toml --port 18080`.

### Ollama Model Lifecycle (Router Mode)

Router mode implements Ollama's model management routes so Ollama clients can pull, copy, customize, and delete models. They require the same `--api-key` and CORS / DNS-rebinding policy as every other `/api/*` route, and failures return `{"error": "..."}` envelopes. Single-model `cinder-serve` has no model catalog to manage and answers these routes with HTTP `501` (`requires router mode (cinder serve --router)`).

| Route | Body | Behavior |
| --- | --- | --- |
| `POST /api/pull` | `{"model": "owner/repo[@rev][:quant]", "stream": true}` | Downloads a Hugging Face model into `models_dir` through the same path as `cinder pull`, then adds it to the router's cache-discovered catalog without a restart. With `stream: true` (default) it emits NDJSON progress (`{"status", "digest", "total", "completed"}`) ending in `{"status": "success"}`; with `stream: false` it returns a single `{"status": "success"}`. An ambiguous GGUF repo returns an error naming a quant to choose. |
| `DELETE /api/delete` | `{"model": "<name>"}` | Removes a custom model overlay (base weights untouched) or a cache-discovered model and its files; replies `{}`. |
| `POST /api/copy` | `{"source": "<name>", "destination": "<name>"}` | Creates a custom model overlay named `destination` from a configured, cached, or custom model; replies `{}`. |
| `POST /api/create` | `{"model": "<name>", "from": "<base>", ...}` or `{"model": "<name>", "modelfile": "..."}` | Creates or updates a custom model overlay; replies `{"status": "success"}`. |

**Custom model overlays.** `/api/copy` and `/api/create` never duplicate weights. An overlay records a backing model, an optional system prompt, template, named LoRA adapters, and sampling / thinking defaults, and requests for it run on the backing model's loaded child. Overlays are listed by `GET /api/tags`, `GET /v1/models`, and `POST /api/show`, and persist across restarts in `<models_dir>/.cinder-ollama-models.json` (written atomically with mode `0600`; symlinked manifests are refused). Names are 1-128 characters of `[A-Za-z0-9._:-]`, must not start with `-` or `.`, must not contain `..`, and contain at most one `:` with text on both sides.

`/api/create` accepts either structured JSON or a legacy `modelfile` string:

- **Structured JSON:** `from` (required: a configured model, cached model, or existing custom model), `system`, `template` (stored as metadata and returned by `/api/show`; runtime chat templates remain owned by the backing model), `parameters` (forwarded sampling/generation defaults: `temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`, `num_predict`, and `think`; other accepted Ollama options are validated and ignored), and `adapters` (a string, array, or object naming LoRAs configured on the base model; paths are rejected). Fields you omit are inherited when `from` is itself a custom model.
- **Legacy `modelfile`:** `FROM`, `SYSTEM`, `TEMPLATE`, `ADAPTER`, and `PARAMETER` directives (including triple-quoted values), parsed into the same fields (`LICENSE` and `MESSAGE` are accepted and ignored).

**Status codes.**

| Code | Cause |
| --- | --- |
| `400` | Malformed JSON or fields, invalid model or reference name, unknown adapter, or a pull that cannot proceed (for `stream: false`; streamed pulls report errors in the NDJSON stream) |
| `404` | Source, base, or delete target not found |
| `409` | `/api/create` or `/api/copy` would overwrite a model from `router.toml` `[[models]]` or the cache; `/api/delete` targets a `[[models]]` entry (by id or alias); a cached model that custom overlays still depend on; a pinned or busy slot; or a pull already running for the same model |
| `502` | The download failed upstream (`stream: false`) |

`DELETE /api/delete` for a cached model unloads an idle resident child before removing its files and refreshes the catalog.

## Example `llama-swap` Configuration

`cinder serve` drains cleanly on `SIGTERM`, making it straightforward to manage with model-switching proxies such as `llama-swap`:

```yaml
models:
  "qwen3.6-35b-a3b":
    cmd: >
      cinder serve
      --model /path/to/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
      --model-alias qwen3.6-35b-a3b
      --mode speculative --draft-mode mtp --draft-gpu hip --target-gpu metal --draft-tokens 2
      --context-len 8192 --prefix-cache-slots 4 --prefix-cache-mb 4096
      --host 127.0.0.1 --port ${PORT}
    checkEndpoint: /health
```
