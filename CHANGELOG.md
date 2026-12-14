# Changelog

All notable changes to Cinder will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **OpenAI `gpt-oss` Architecture Support (`ArchKind::GptOss`):**
  - Added `ArchKind::GptOss` across GGUF (`gpt-oss`) and all ADR 0002 Safetensors loaders (`gpt_oss`, including native zero-repack 4D MXFP4 `*_blocks`/`*_scales`, alternating bounded-ring SWA, `experts_per_token`, `swiglu_limit`, and cross-store `hf_reconcile_gptoss_moe_layout()`), with Harmony `<|return|>` EOG registration (keeping `<|end|>` non-EOG when `<|return|>` is present) and built-in Harmony chat fallback.
  - Added per-head virtual attention sinks across prefill, paged/batched decode, Split-K reduction, and FlashAttention (all 7 KV cache dtypes), pre-gate router bias & softmax-after-topK MoE routing, `FfnActivation::GptOssSwiGlu` (asymmetric clamping, `alpha = 1.702`, `up_bias = 1.0`) across split, fused-contiguous, and fused-interleaved gate/up layouts, and `ExpertSplit`-safe per-expert biases symmetrically across CPU, Metal 3.1/4, and R9700 HIP 7 / CUDA.
- **Phi-3 / Phi-4 Architecture Support (`ArchKind::Phi3`) & LongRoPE:**
  - Added `ArchKind::Phi3` across GGUF (`phi3`, including `rope_factors_{short,long}.weight`) and all ADR 0002 Safetensors loaders (`phi3`, `phi4`, including fused `qkv_proj` / `gate_up_proj`, `partial_rotary_factor`, `longrope`/`su` scaling, and sentinel `sliding_window >= max_seq_len` clamping), with `<|end|>` EOG stop registration and built-in `<|system|>`/`<|user|>`/`<|assistant|>` chat fallback.
  - Added `RopeScalingType::LongRope` dynamic short/long factor switching with transactional table refresh and `PrefixCache` regime isolation, plus causal fused QKV (`split_qkv_rows`), fused `2 * d_ff` `gate_up` FFN, and split `ffn_gate_bias` symmetrically across CPU, Metal 3.1/4, and R9700 HIP 7 / CUDA.

## [0.2.0] - 2026-12-13

### Added
- **Generalized Per-Layer Sliding Window Attention (Bounded Ring KV Storage):**
  - Lifted sliding-window attention into first-class per-layer `ModelConfig` metadata (`sliding_window`, `layer_sliding_windows`) with fixed per-slot ring buffers (`swa_ring_blocks_for()`) across CPU, Metal 3.1/4, and R9700 HIP 7 / CUDA for all 7 KV cache formats (`F16`, `BF16`, `F8_E4M3`, `Q8_0`, `Q4_0`, `TQ4`, `TQ3`), including paged decode, batched decode, Split-K FlashDecoding, tiled FlashAttention prefill, and HIP Graph decode capture.
  - Added bounded `StateSnapshot` (`min(seq_len, W)` rows per SWA layer) support for host-RAM `PrefixCache`, `.cpx` `PrefixDiskStore`, `LayerSplit`, and `PrefillDecode`, runtime `-EINVAL` chunk-span guards, and bounded ring VRAM accounting in `model_fit`.
- **Generalized RoPE Scaling (`engine/rope_math.{h,cpp}`):**
  - Added precomputed inverse-frequency tables and attention scaling (`mscale`) supporting `None`, `Linear`, `Llama 3`, and `YaRN` RoPE scaling plus optional SWA-local base frequency (`rope_theta_local`), consumed directly by CPU, Metal, and HIP/CUDA RoPE kernels.
- **Mistral, Ministral, Mixtral & `qwen3moe` GGUF Support:**
  - Added `qwen3moe` GGUF loading (`ArchKind::Qwen3` with NeoX RoPE) and first-class `ArchKind::Mistral` support across GGUF (`mistral3`, `ministral`, `ministral3`) and Hugging Face safetensors (`mistral`, `mistral3`, `ministral`, `ministral3`, `mixtral` including `block_sparse_moe` / `switch_mlp` weight mapping) with built-in `[INST] ... [/INST]` fallback formatting and Mistral tool-call parser auto-detection; legacy `llama`-tagged Mistral/Mixtral GGUFs inherit per-layer SWA and MoE on the `Llama` path.
- **Extended Sampler Pipeline & Enforced Thinking Token Budgets:**
  - Added host-side `min_p`, `typical_p`, `repeat_penalty` / `repeat_last_n`, `XTC` (`xtc_probability`, `xtc_threshold`), and `DRY` (`dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers`) across `cinder infer`, `cinder serve`, OpenAI, Responses, and Ollama APIs (with `min_p` and `repeat_penalty` also accepted on Anthropic `/v1/messages`), preserving grammar/constraint masking invariants.
  - Added composable `ThinkingBudgetConstraint` (`--thinking-token-budget`, `--strict-thinking`, `thinking_token_budget`, `thinking.budget_tokens`, and `reasoning_effort` tiers `none` / `minimal` / `low` / `medium` / `high`) that forces `</think>` on budget exhaustion and composes with JSON Schema / tool-call grammars and speculative rollback.
- **Anthropic & OpenAI Utility Parity:**
  - Added `POST /v1/messages/count_tokens`, `cache_control` breakpoint validation with `cache_creation_input_tokens` reporting, periodic SSE prefill keep-alives (`: keep-alive` and Anthropic `event: ping`), `return_progress` prefill progress events, `POST /tokenize`, `POST /detokenize`, and enriched `GET /v1/models` metadata (`context_length`, `max_model_len`, `architecture`, `reasoning`).
- **Native Ollama Compatibility API (`/api/*`) & Router Integration:**
  - Added `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/tags`, `/api/ps`, `/api/show`, and `/api/version` with NDJSON streaming, `options` sampler mapping, `think` controls, structured `format`, and chat tools.
  - Extended `cinder serve --router` to proxy `/v1/messages/count_tokens`, `/tokenize`, `/detokenize`, and `/api/*` (including incremental NDJSON streaming and Ollama error envelopes), serve aggregated `GET /api/version`, `GET /api/tags`, and `GET /api/ps` without waking dormant children, enrich `GET /v1/models`, and support `min_p`, `typical_p`, `repeat_penalty`, `repeat_last_n`, `thinking_token_budget`, `reasoning_effort`, and Ollama request dialects in `<model>:<profile>` overlays.
- **Disaggregated Prefill-Decode v2 & Partial-Layer Prefill Accelerator (`--mode prefill-accel`):**
  - Added slot-aware state transfer, host-RAM and `.cpx` SSD prefix caching (including prefix-slice restore), and `--pd-min-prompt-tokens` short-prompt / short-suffix decode-GPU bypass for disaggregated serving.
  - Added overlapped multi-slot (`1..16`) batched decode concurrent with async remote prefill over the 4-slot shared ring (`engine/scheduler.{h,cpp}`, `engine/scheduler_exec.cpp`).
  - Added `--mode prefill-accel` partial-layer `[0, K)` prefill acceleration (`--split-layer`) with `model_fit` sizing and `router.toml` support.
- **Multimodal Vision (Images & PDFs):**
  - Added native FP16 ViT encoders across CPU, Apple Silicon Metal 4, and AMD R9700 HIP 7 (`engine/vision_*.{h,cpp,mm}`, `engine/kernels/vision_ops.{metal,hip}`) supporting Qwen-VL (Qwen3 / 3.5 / 3.6 / 3.8 / 4 with 3D MRoPE and DeepStack visual features), Pixtral / Ministral, and SigLIP (Gemma 3 / 4, LLaVA-SigLIP) from Safetensors, FITQ, or GGUF `--mmproj`.
  - Added PNG, JPEG, WebP, GIF, HEIC, and PDF ingestion (`--vision-gpu`, `--no-vision`, `--vision-cache-mb`, `--max-pdf-pages`, `--pdf-dpi`, opt-in SSRF-guarded `--allow-image-urls`, 64 MiB HTTP body limit, 64 MP decoded-pixel cap) across OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), Ollama (`/api/chat`, `/api/generate`), `cinder infer --image`, `cinder chat --image` / `/image`, `cinder serve --router`, and content-hashed RAM/SSD prefix caching.
- **Dedicated Bidirectional Encoders, Headless Embeddings & Reranking (`/v1/rerank`):**
  - Added native bidirectional encoder execution (`engine/encoder_model.{h,cpp}`, `engine/kernels/encoder_ops.{metal,hip}`) across CPU, Metal 4, and R9700 HIP 7 with zero KV-cache allocation for BERT (with WordPiece tokenization), RoBERTa / XLM-RoBERTa / BGE-M3 / `bge-reranker-v2-m3`, ModernBERT, and bidirectional EmbeddingGemma (`gemma3_text` with `use_bidirectional_attention` and SentenceTransformers `Dense` stacks), plus headless `Qwen3-Embedding` and causal `Qwen3-Reranker`.
  - Added Cohere/Jina/TEI-compatible `POST /v1/rerank` and `POST /rerank`, explicit `pooling: "auto"|"mean"|"last"|"cls"` on `/v1/embeddings` (with Ollama `/api/embed` using `auto` pooling), task guards (`task: "generation"|"embedding"|"rerank"`), and `router.toml` `role = "embed"|"rerank"` auto-Metal UMA co-residency.
- **Gemma 1 / Gemma 2 / Gemma 3 Text Support (`ArchKind::Gemma`):**
  - Added `ArchKind::Gemma` across GGUF (`gemma`, `gemma2`, `gemma3`) and Safetensors (`gemma`, `gemma2`, `gemma3`, `gemma3_text`, including sparse Gemma 3 `text_config` defaults, transformers v5 nested `rope_parameters`, `language_model.model.` multimodal stripping, and zero-centered `+1.0` RMSNorm across all ADR 0002 loaders).
  - Added symmetric CPU, Metal 3.1/4, and R9700 HIP 7 / CUDA support for `sqrt(d_model)` embedding scaling, GeGLU tanh, 4-norm pre/post RMSNorm blocks, attention and final logit softcapping (paged, Split-K, FlashAttention, HIP Graph `_ind`, and `head_screen_topk`), 1:1 / 5:1 bounded-ring SWA + local/global RoPE, `<end_of_turn>` stop registration, Gemma tool-call parser auto-detection, `model_fit` bounded ring sizing, and RAM + `.cpx` SSD prefix caching.
- **CI/CD, Fuzzing, Coverage, Build Identity, and macOS `.pkg` Release Pipeline:**
  - Added SHA-pinned GitHub Actions with `persist-credentials: false`, Dependabot for `github-actions`, `.clang-format`, `.editorconfig`, `.gitattributes`, `.pre-commit-config.yaml`, and `.github/ISSUE_TEMPLATE/config.yml`.
  - Added `make lint` (`shellcheck`, `ruff`, `actionlint`, `lychee`), `make format` / `make format-check` (`git-clang-format` + `ruff format`), `make coverage` (`llvm-cov`), and `make fuzz` with four portable libFuzzer + ASan/UBSan harnesses (`tests/fuzz/{fuzz_json,fuzz_toml,fuzz_jinja,fuzz_grammar}.cpp`) plus standalone replay fallback, wired into a new `ubuntu-24.04` `lint` CI job alongside Conventional Commits PR title checks.
  - Added `CINDER_BUILD_ID` (`build_id` in `cinder version` and `cinder version --json`), pure-Make allowlist validation for `CINDER_VERSION` and `CINDER_BUILD_ID`, and `-Wl,-headerpad_max_install_names` on release link targets.
  - Added signed, notarized, and stapled macOS `.pkg` installer builds (`scripts/build-pkg.sh`, `packaging/macos/pkg/`, `make pkg`) targeting `/opt/cinder` and `/etc/paths.d/cinder`, fail-closed Developer ID signing and `TeamIdentifier` pinning on published releases, Homebrew `preserve_rpath` and unique resolved `LC_RPATH` enforcement, and hardened `scripts/install-release.sh` prefix safety (physical-path, case-insensitive, and `-ef` protected-directory refusal, source-checkout/non-Cinder-dir refusal, `zsh` `emulate sh` guard, `curl` timeouts, and signal-safe rollback).
- **Native Jinja2 Chat Template Engine & Expanded Tool-Call Parsers (`--chat-template-file`, `--tool-call-parser`, `chat_template_kwargs`):**
  - Added a zero-dependency C++20 taint-tracking Jinja2 compiler and evaluator (`engine/jinja.{h,cpp}`) wired into `Tokenizer::format_messages()` and `Tokenizer::format_chat_prompt()`, keeping client `messages`, `tools`, and `chat_template_kwargs` strictly non-special so untrusted inputs cannot forge control token IDs.
  - Added `--chat-template-file <path>` (fail-fast compile at startup, HTTP `400` on template `raise_exception`), automatic embedded checkpoint `chat_template` compilation with one-time fallback warning to built-in renderers, and full `chat_template_kwargs` passthrough on `/v1/chat/completions`.
  - Expanded streaming tool-call parsing (`tool_choice: "auto"`) and forced CFG grammars (`tool_choice: "required"` / named function) to 10 formats by adding `glm-xml`, `kimi-k2`, `mistral` (v3 & v11 `[ARGS]`), `deepseek` (V3 & V3.1), `gemma` (`<escape>` syntax), and `minimax`, with automatic template/vocabulary detection, `--tool-call-parser` override, and `chat_template_source` / `tool_call_parser` reporting in `GET /v1/status`.
- **Native FITQ v1.0 (`.fitq`) checkpoints on CPU, Metal 3.1 / Metal 4 and R9700 HIP:**
  - Single-file `mmap` container loader with SHA-256 header, tensor and weights verification; all seven SWAR trellis codes (`t2`–`t6`), `plain8`, `int8row`/`packedrow` embeddings and sharded PLE tables, exposed as native multi-plane weight bundles.
  - Hugging Face `qwen4_moe` config and loader support, PLE gather over sharded tables, and fused QSA.
  - Metal GEMV, MMA/MPP prefill, grouped MoE and QSA Split-K kernels; R9700 `gfx1201` adaptive K-split GEMV, register-only FWHT, WMMA prefill, grouped MoE and HIP Graph decode capture for QSA and PLE layers.
- **DFlash2 speculative drafting (`--draft-mode dflash2`, `--dflash2-model`):** same-GPU block drafter on CPU and R9700 HIP that drafts from target hidden-state taps, with `gfx1201` kernels for tap capture, sliding-window attention and draft selection.
- **Hybrid prompt-copy drafting (`--draft-hybrid-agree`, `--no-prompt-copy`):** prompt and history lookup that promotes a copied continuation of up to 16 tokens into one verify pass when it agrees with the neural drafts, for `mtp` and `dflash2`. On by default when draft and target share a GPU; opt-in for cross-GPU speculation.
- **Exact LM-head screen on R9700 HIP (`--head-screen auto|on|off`):** Cauchy-Schwarz vocabulary screening with a compact 4-bit + 2-bit index and a compact top-k logit handoff; output matches the full LM head. The index only uses VRAM left after weights, KV cache and prefill scratch, and a failing screen falls back to the full LM head.
- **Fast prefill (`--fast-prefill`, R9700 HIP, opt-in, experimental):** lossy 8-bit activations in the EXL3 and FITQ matrix kernels for prompt batches of at least 64 tokens (and always wider than any verify pass or batched-decode step). The default stays on FP16 activations; on measured models the 8-bit path is currently slower.
- **R9700 `gfx1201` kernel work:** LDS-free DPP/`permlane16` 128-point FWHT, MoE prefill auto-chunking (used only while a single request is being served), and an L3-pinned deterministic `int32`/`int64` MoE combine. Builds fail if any R9700 kernel needs scratch memory.
- **Zero-GPU Model Fit Engine & Hardware-Aware Auto Placement (`--mode auto`, `cinder info`, `cinder models --fit`):**
  - Zero-GPU checkpoint metadata inspection (`engine/model_fit.{h,cpp}`) accounting for multi-plane weights (`TensorView::total_nbytes()`), GQA/MLA/Inkling2/QSA/DSA/DeltaNet/KDA KV and recurrent state, Apple Silicon Metal working-set budgets (`sysctlbyname`), and live AMD R9700 VRAM (`macrdna-stat --json` / quiet `probe_hip_device_vram()`).
  - Added `--mode auto`, `--auto-policy <hip-first|metal-first|unified-first|metal-only>`, and `--estimate-only` (`--json`) across `cinder-serve` and `cinder-infer`, plus `cinder info <model>` and `cinder models --fit [--json]`.
- **Standalone Idle Memory Release (`--idle-release`, `Phase::Dormant`, `POST /v1/memory/release`, `--port-file`):**
  - Added `--idle-release <dur>` (`off`, seconds, `s`/`m`/`h`) and API-key-gated `POST /v1/memory/release` (`409 Conflict` when inference or Scope background jobs are active) to `cinder-serve`, transitioning idle models to `Phase::Dormant` (`GET /health` returns `200 {"status":"dormant"}`, `/scope/api/live` stays attachable) and transparently reloading on the next inference request.
  - Added atomic `0600` `--port-file <path>` publishing after `listen()` with ownership-checked (`st_dev`/`st_ino`) cleanup on `stop()`.
- **Device-Aware Multi-Model Router (`cinder serve --router`):**
  - Added a zero-dependency TOML subset parser, strict `router.toml` configuration/profile loader, `DevicePoolManager` (independent Metal and R9700 VRAM pools, atomic pre-spawn reservation, single-flight loading, per-device LRU eviction, pinning, idle TTL reaping, crash recovery), and `CinderRouterServer` HTTP/SSE reverse proxy (`src/cli/cinder_{toml,router_config,device_pool,router}.{h,cpp}`).
  - Supports OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`) and Anthropic (`/v1/messages`) forwarding with client-disconnect SSE cancellation, zero-reload `<model>:<profile>` overlays, lifecycle endpoints (`POST /v1/models/load`, `POST /v1/models/unload`, `POST /v1/memory/release`, `POST /v1/router/reload` + `SIGHUP`), `GET /v1/status`, Prometheus `GET /metrics`, and `cinder service install --router [--router-config PATH]`.

### Changed
- `--context-len auto` now fails to start with the planner's reason when no context fits, instead of falling back to the checkpoint's full context.

### Fixed
- Normalized IEEE-754 `-0.0` in `json_stringify` so compact JSON round-tripping is byte-identical across libFuzzer and serializer tests.

## [0.1.0] - 2026-12-06

Initial public release of Cinder — zero-SIP userspace AMD RDNA 4 (`amdgpu` + `amdkfd`) runtime and heterogeneous Apple Silicon Metal 4 + AMD R9700 (`gfx1201`) LLM inference stack for macOS over Thunderbolt 5.

### Added
- **Zero-SIP `cinderd` Userspace GPU Daemon & Transport:**
  - Persistent host daemon speaking stock, unmodified Apple-signed `TinyGPU.app` (`TeamIdentifier=9YG3G8543N`) over a private Unix socket while keeping macOS SIP enabled.
  - Persistent growable DART Slab Pool (`8 × 64 MiB` up to `16 × 64 MiB = 1 GiB`), ARM64 BAR fault trap, userspace IH-ring poller, Cinder Wire v2 uniform Slab Bundle framing, `cinder-stat` telemetry, and `cinder power` SMU power cap / OverDrive fan & acoustic management.
  - External runtime AMD GPU firmware loading (`share/cinder/firmware/amdgpu/` with `LICENSE.amdgpu` and `WHENCE`) preserving clean GPL-2.0-only vs. proprietary firmware licensing boundaries.
  - `cinderd` listen socket hardening (`umask(0077)` `0600` creation, same-UID `getpeereid()` enforcement, stale-socket UID verification, and `CINDERD_MAX_CONNS = 128` cap).
- **Zero-Copy Metal ↔ R9700 Fabric (`libcinder_metal.dylib`):**
  - Wraps `16 KiB`-aligned Cinder DART `MAP_SHARED` slabs as `MTLBuffer`s (`newBufferWithBytesNoCopy:`) with an N-slot cross-GPU FIFO handoff ring (`cinder_metal_ring`).
- **Heterogeneous Dual-GPU Inference Engine (`cinder-infer` & `cinder-serve`):**
  - Symmetric CPU, Apple Silicon Metal 4 MSL, and AMD `gfx1201` HIP 7 backends supporting `single-metal`, `single-hip`, `single-cpu`, `layer-split`, `expert-split`, `prefill-decode`, and zero-replay `speculative` (external drafter or native MTP, including grammar-constrained speculation).
  - Model architectures: `llama`, `qwen2`, `qwen3`, `qwen35`, `qwen35moe`, `qwen4exp`, `inkling2_loop`, `deepseek2` (DeepSeek-V2/V3/R1, GLM-4.7-Flash, Kimi-K2), and `glm5_next` (GLM-5.3-Flash).
  - Weight formats: 17-type multi-shard GGUF (plus Inkling 2 `NVFP4`), MLX Affine safetensors, HF FP8 E4M3FN safetensors, `compressed-tensors` FP8 & NVFP4, native NVFP4 safetensors, and ExLlamaV3 (`EXL3`) safetensors — governed by ADR 0002 format encapsulation seams (`make check-format-seams`).
  - OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, `/v1/models`, `/v1/status`, `/metrics`, `/health`) and Anthropic Messages (`/v1/messages`) HTTP/SSE server with continuous batching, paged KV pool (`f16` / `q8_0` / `q4_0`), prefix caching, grammar-constrained tool calling & structured outputs, `--api-key` / `$CINDER_API_KEY` authentication, and browser-origin / DNS-rebinding hardening (`--cors-origin`, loopback-only defaults).
- **Cinder Scope Mechanistic Interpretability & Steering:**
  - Built-in `/scope/api/*` loopback-only HTTP/SSE server, SQLite3 WAL trace & expert store (`~/.cache/cinder/scope`, UID-scoped `/tmp/cinder-scope-<uid>` fallback with symlink/ownership hardening), `X-Scope-Trace` / `X-Scope-Steer` / `X-Scope-Edit`, native Accelerate FP64 J-lens & concept learning jobs, and `cinder scope` CLI.
- **Unified `cinder` CLI, Compatibility Runtimes & Packaging:**
  - Native C++20 `cinder` CLI (`serve`, `chat`, `infer`, `scope`, `pull`, `models`, `daemon`, `gpu`, `status`, `power`, `doctor`, `service`, `logs`, `runtime`, `exec`, `hipcc`, `version`), with automatic Hugging Face model pulling (`owner/repo[@rev][:quant]`, opt-out via `--no-pull` or `CINDER_NO_AUTO_PULL=1`) on `chat`, `serve`, and `infer`.
  - Multi-device FIFO GPU scheduler (`cinder gpu`) with automatic managed R9700 service yield/restore.
  - Optional runtimes via `cinder runtime`: pinned Apple-signed `TinyGPU.app` installer (`cinder runtime install tinygpu`, SHA-256 + `TeamIdentifier=9YG3G8543N`), native macOS HIP 7 (`libamdhip64.dylib` + `cinder hipcc`), `ROCm/hrx-system` (`libamdf` + `loom-serve`), Mesa RADV Vulkan (`libvulkan_radeon.dylib` + `llama.cpp` Vulkan), and native HSA (`libhsa-runtime64.dylib`).
  - One-line binary release installer (`scripts/install-release.sh` / release `install.sh` asset with `SHA256SUMS` verification), Developer ID codesigning and Apple notarization (`scripts/sign-release.sh`), relocatable source installer (`./install.sh`), `make dist` release archives with `SHA256SUMS`, Homebrew formula generation, pinned SHA-256 checksums / tool versions, and top-level `LICENSE` + `THIRD_PARTY_LICENSES.md` + `LICENSES/`.
