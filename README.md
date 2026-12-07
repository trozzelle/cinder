# Cinder

Zero-SIP userspace AMD RDNA 4 (`amdgpu` + `amdkfd`) runtime and heterogeneous Apple Silicon + AMD LLM inference stack for macOS over Thunderbolt 5.

## Overview

Apple Silicon Macs support Thunderbolt 5 (`80 Gb/s`) but do not include a native AMD GPU driver. Cinder keeps the unmodified, Apple-signed, notarized **`TinyGPU.app`** PCIDriverKit extension as a minimal PCIe/BAR/DMA transport — so **System Integrity Protection (SIP) stays enabled** — and runs upstream Linux `amdgpu`, `amdkfd`, and DRM/TTM inside a persistent macOS userspace daemon (`cinderd`).

On top of `cinderd`, Cinder provides:

- **Unified Native CLI & Relocatable Packaging (`cinder`, `./install.sh`):** Zero-dependency C++20 entrypoint (`serve`, `chat`, `infer`, `scope`, `pull`, `models`, `daemon`, `gpu`, `status`, `power`, `doctor`, `service`, `logs`, `runtime`, `exec`, `hipcc`, `version`) with executable-relative prefix resolution (`~/.local/cinder`), automatic prerequisite installation, and relocatable release archives (`make dist`).
- **Persistent GPU Daemon & Telemetry (`cinderd`, `cinder-stat`):** Single-GPU ownership with per-client crash isolation, zero-copy `MAP_SHARED` DART slab transport, zero-leak client teardown, live GPU sensors/memory/DART telemetry, `launchd` background services, and optional telemetry publishing for [Negent Dockr](tools/cinder_dock_agent.py) (an optional third-party hardware desk dock).
- **Zero-Copy Metal ↔ R9700 Fabric (`libcinder_metal.dylib`):** Wraps `16 KiB`-aligned Cinder DART `MAP_SHARED` slabs as `MTLBuffer`s (`newBufferWithBytesNoCopy:`) alongside an N-slot cross-GPU FIFO handoff ring (`cinder_metal_ring`) with ARM64 coherence barriers for low-latency Apple Silicon Metal 4 ↔ AMD R9700 data exchange.
- **Heterogeneous Dual-GPU Inference Engine (`cinder-infer` & `cinder-serve`):** Self-contained C++20/ObjC++ LLM runtime with symmetric CPU, Metal 4 MSL, and AMD `gfx1201` HIP 7 backends:
  - **Architectures:** `llama`, `qwen2`, `qwen3`, `qwen35` (hybrid Gated DeltaNet + Full Attention), `qwen35moe` (MoE + embedded MTP), `qwen4exp` (mHC + QSA + PLE + MoE + standalone/embedded MTP), `inkling2_loop` (Inkling 2 Mini looped transformer with depth attention residuals, cross-pass message controllers, short convolutions, relative-bias + sink attention, and softcapped SiTU MoE), `deepseek2` (DeepSeek-family Multi-head Latent Attention: DeepSeek-V2/V3/R1, GLM-4.7-Flash, and Kimi-K2 with a compressed K-only latent KV cache, absorbed decode, `noaux_tc` / group-limited MoE, YaRN RoPE, and embedded or standalone native MTP), and `glm5_next` (GLM-5.3-Flash: generalized 4-stream mHC, `3:1` Kimi Delta Attention with chunked WY prefill + DeepSeek Sparse Attention over absorbed NoPE/RoPE MLA, 288-expert clamped-SwiGLU `noaux_tc` MoE, and embedded or standalone native MTP).
  - **Weight formats:** Multi-shard GGUF (17 types: `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, plus upstream GGML `NVFP4` on `inkling2_loop`), native zero-copy 3-plane MLX 4-bit/8-bit Affine safetensors (`MLX_Q4_G{32,64,128}`, `MLX_Q8_G{32,64,128}`), native zero-copy 2-plane Hugging Face FP8 E4M3FN safetensors (`quant_method: "fp8"`, 2D block-scaled `weight_scale_inv`, per-channel/per-tensor `weight_scale`, dynamic FP32 activations), native zero-copy `compressed-tensors` safetensors (`quant_method: "compressed-tensors"` FP8 and NVFP4), native zero-copy 3-plane ExLlamaV3 (`EXL3`) safetensors (`3inst`, `mcg`, and `mul1` procedural codebooks; integer `1..8` bpw and half-bit `1.5`/`2.5`/`3.5` bpw `mul1`; `suh`/`svh` and legacy bit-packed `su`/`sv` sign vectors; coalesced 32-lane `dq8` + Split-K decode and fused 128-point Hadamard on CPU, Metal 3.1/4, and R9700 HIP 7), and native zero-copy 2–4-plane FP4 E2M1 safetensors (`WeightFormat::Fp4`: ModelOpt / Hugging Face NVFP4 with block-16 `F8E4M3` scales plus an `F32` `weight_scale_2` global scale, and OCP MXFP4 with block-32 `E8M0` scales; detected from `quant_method` / `quantization_config.json` and executed on CPU, Metal 3.1 / Metal 4 MPP, and R9700 HIP 7 Wave32 WMMA).
  - **Execution modes:** `single-metal`, `single-hip` (with R9700 HIP Graph decode capture via `HipGraphDecodeCache`, toggleable with `--no-hip-graph` / `CINDER_NO_HIP_GRAPH=1`), `single-cpu`, VRAM-aware `layer-split`, heterogeneous `expert-split`, `prefill-decode`, and zero-replay `speculative` (external drafter or native MTP, including grammar-constrained speculation via zero-allocation checkpoint rollback). `deepseek2` and `glm5_next` run in every one of them, including native MTP from the embedded block or a standalone `--mtp-model` (with `4×` mHC residual handoffs in `layer-split`, zero-replay KDA history rings in `speculative`, and hybrid VRAM placement over K-only compressed latent KV rows, per-slot DSA indexer state, KDA recurrent state, and dense absorbed `kv_b`). `inkling2_loop` runs in `single-cpu`, `single-metal`, `single-hip`, heterogeneous `expert-split`, and visit-aware `layer-split` (automatic split prefers the `loop_start` / `loop_end` boundaries and also supports arbitrary mid-core cuts); only `speculative` and `prefill-decode` return `-ENOTSUP`.
  - **Serving features (`cinder-serve`):** OpenAI-compatible HTTP/SSE server (`/health`, `/v1/models`, `/v1/chat/completions` with `<think>` reasoning extraction, `stream_options.include_usage`, per-request `frequency_penalty`/`presence_penalty`/`logit_bias`/`logprobs`/`top_logprobs`, tool calling (`tools` / `tool_choice` / `parallel_tool_calls`) and structured outputs (`response_format` `json_object` / `json_schema`) via grammar-constrained decoding, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, `/v1/status`, Prometheus `/metrics`) plus Anthropic Messages (`POST /v1/messages`), `1..16`-slot iteration-level continuous batching with chunked prefill, hybrid speculative auto-switch (including grammar-constrained requests), paged KV cache (`block_size = 16`) with independent `F16`/`Q8_0`/`Q4_0` K/V quantization (including `inkling2_loop`), adaptive 2-pass Split-K FlashDecoding, tiled paged FlashAttention prefill, 2-stage Chunked WY Gated DeltaNet prefill, in-VRAM Copy-on-Write (CoW) prefix sharing, host-RAM hybrid `PrefixCache`, graceful preemption under memory pressure, and clean `SIGTERM` drain for `llama-swap`.
- **Cinder Scope Mechanistic Interpretability (`cinder scope`, `/scope/api/*`):** Loopback-only HTTP/SSE telemetry (`X-Scope-Trace`, `X-Scope-Trace-Client`), logit-lens and macOS `Accelerate` FP64 Cholesky Jacobian-lens (J-lens) decoding with resumable checkpoints (`resume.gram.bin`), MoE expert lift & spectral 2D grids, counterfactual PLE/Engram n-gram lookup, multi-clause activation steering (`X-Scope-Steer`) and causal token edits (`X-Scope-Edit`) with prefix/KV cache isolation, SQLite WAL persistence (`ScopeStore`), and native concept learning/calibration (`cinder scope`, [docs/SCOPE.md](docs/SCOPE.md)).
- **Compatibility GPU Runtimes over `cinderd`:**
  - **Native macOS HIP 7 (`libamdhip64.dylib` + `cinder-hipcc.sh`):** Built from `ROCm/hrx-system` `libhrx` over `libamdf`, capable of compiling `gfx1201` HSACO kernels and running unmodified HIP 7 applications.
  - **`ROCm/hrx-system` (`libamdf` + `loom-serve`):** Native macOS arm64 build for Loom JIT serving (e.g. Inkling 2 Mini via Loom JIT).
  - **Mesa RADV Vulkan (`libvulkan_radeon.dylib`):** Runs `vulkaninfo` and `llama.cpp` Vulkan over `cinderd`.
  - **Native HSA (`libhsa-runtime64.dylib`):** Runs ROCm/HSA compute clients over `cinderd`.

## Requirements

- **Apple Silicon Metal-only mode (no eGPU required):** Any Apple Silicon Mac running **macOS 15.0+** with **SIP enabled** can run `cinder infer`, `cinder serve`, `cinder chat`, and `cinder scope` in `--mode single-metal` or `--mode single-cpu` without an AMD eGPU or `TinyGPU.app` (install with `./install.sh --no-hip --no-deps`, a prebuilt release tarball, or Homebrew).
- **Host (source builds):** Xcode Command Line Tools (`clang`, `make`) and Homebrew (`${HOMEBREW_PREFIX:-/opt/homebrew}/bin`).
- **Metal toolchain (optional):** Command Line Tools alone cannot compile Metal shaders, so Cinder falls back to compiling its compiled-in MSL source at runtime. A full Xcode install plus its MetalToolchain component (`xcodebuild -downloadComponent MetalToolchain`) lets `make` precompile `metal_ops.metallib`; `metal4_ops.metallib` (Metal 4 MPP matmul) additionally needs a toolchain that supports `-std=metal4.0`, an `Apple10`-class GPU, and macOS 26+ at runtime.
- **AMD eGPU (optional, for R9700 HIP 7 / Vulkan / HSA / dual-GPU modes):** AMD Radeon AI PRO R9700 (`1002:7551` / `gfx1201`, 32 GB GDDR6) in a Thunderbolt 5 eGPU enclosure.
- **PCIe Transport (optional, required for eGPU modes):** Unmodified Apple-signed `TinyGPU.app` (`org.tinygrad.tinygpu.driver2`) installed in `/Applications/TinyGPU.app` (override with `CINDER_TINYGPU_APP`) and approved in System Settings.
- **Optional toolchains (source builds):** Homebrew `llvm@22`, `lld@22`, `cmake`, and `ninja` (for HIP 7 / `loom-serve` builds); `meson`, `pkg-config`, `glslang`, `shaderc`, `vulkan-headers`, and `vulkan-loader` (for Mesa RADV / `llama.cpp` Vulkan builds).

See [docs/HARDWARE.md](docs/HARDWARE.md) for Thunderbolt 5 constraints, dock notes, OverDrive safety, and troubleshooting.

## Installation

### Option A — Prebuilt GitHub Release Archive (macOS `arm64`, macOS 15.0+)

Download the release tarball and `SHA256SUMS` from [GitHub Releases](https://github.com/trozzelle/cinder/releases) with `curl`, verify the checksum, and extract into a relocatable prefix:

```sh
VERSION="0.1.0"
curl -fSLO "https://github.com/trozzelle/cinder/releases/download/v${VERSION}/cinder-${VERSION}-macos-arm64.tar.gz"
curl -fSLO "https://github.com/trozzelle/cinder/releases/download/v${VERSION}/SHA256SUMS"
shasum -a 256 -c SHA256SUMS --ignore-missing

mkdir -p ~/.local/cinder ~/.local/bin
tar -xzf "cinder-${VERSION}-macos-arm64.tar.gz" --strip-components=1 -C ~/.local/cinder
ln -sf ~/.local/cinder/bin/cinder ~/.local/bin/cinder
```

> **macOS Gatekeeper / Quarantine note:** Release archives are ad-hoc signed rather than notarized with a Developer ID certificate. Downloading via `curl` or Homebrew does not attach a `com.apple.quarantine` attribute. If you download the tarball in a web browser, macOS Gatekeeper may block the extracted binaries until you clear the quarantine attribute on the extracted directory:
>
> ```sh
> xattr -dr com.apple.quarantine ~/.local/cinder
> ```
>
> For R9700 eGPU modes, install the unmodified Apple-signed `TinyGPU.app` (verified via SHA-256 + Apple codesign by `./install.sh`) and run `cinder runtime install hip` from a source checkout if you also want the HIP 7 runtime.

### Option B — Homebrew

Each GitHub Release attaches a rendered `cinder.rb` Homebrew formula (and stable releases can also be published to a tap when configured):

```sh
curl -fSLO "https://github.com/trozzelle/cinder/releases/download/v0.1.0/cinder.rb"
brew install --formula ./cinder.rb
```

### Option C — Build & Install from Source (`./install.sh`)

Install Cinder into a relocatable prefix (`~/.local/cinder` by default, symlinked at `~/.local/bin/cinder`) with one command:

```sh
./install.sh
```

`./install.sh` automatically checks and installs missing prerequisites (Xcode Command Line Tools, Homebrew, required build formulas, and unmodified Apple-signed `TinyGPU.app` verified via pinned SHA-256 + `codesign --verify --deep --strict` + `TeamIdentifier=9YG3G8543N`), builds Cinder Core + Metal 4 + HIP 7 (`gfx1201` HSACO), stages a relocatable prefix, and validates Mach-O load paths with `otool -L`.

Common installer options:

```sh
./install.sh --dry-run                       # Preview prerequisites and planned build/staging steps
./install.sh --no-hip                        # Core + Metal 4 / CPU only (skip ROCm HIP 7 runtime)
./install.sh --no-hip --no-deps              # Metal-only build without installing TinyGPU.app or extra formulas
./install.sh --extra radv,llama-vulkan,hsa   # Also build and stage optional compatibility runtimes
./install.sh --prefix /opt/cinder            # Custom relocatable installation prefix (or set CINDER_HOME)
```

Optional GPU runtimes (`hip`, `hsa`, `radv`, `llama-vulkan`, `loom-serve`, `dock-agent`) can also be listed, installed, or removed after installation with `cinder runtime list|install|remove`.
## Quick Start

### 1. Check Environment & Start `cinderd`

```sh
cinder doctor                  # Verify SIP, TinyGPU.app, R9700 PCIe/TB5, cinderd, and prefix (--json supported)
cinder daemon                  # Start cinderd in the foreground (or use `cinder service install` for login startup)
cinder status                  # Live temp, power, active power cap, fan RPM/PWM, clocks, VRAM/GTT, DART pool, active clients (--watch / --json)
```

> **Safety note:** Never kill the `TinyGPU.app` DriverKit `.dext` process directly (`IOPCIFamily` panic risk). Restarting `cinderd` is safe; `TinyGPU.app` cleans up client DMA handles automatically on disconnect.

### 2. Pull Models & Chat

```sh
# Pull an MLX/FP8/FP4/compressed-tensors/EXL3 safetensors repo or a GGUF quant from Hugging Face into ~/.cache/cinder/models
cinder pull owner/model-mlx
cinder pull owner/model-gguf --file Q4_K_M
cinder models                  # List locally cached models (`cinder models path <id>`, `cinder models rm <id>`)

# Interactive streaming chat (auto-spawns managed cinder-serve on an ephemeral loopback port)
cinder chat owner/model-gguf:Q4_K_M -- --mode layer-split --kv-type q8_0

# Attach to an already running OpenAI-compatible server, enforce JSON schema/tools, or print per-turn stats
cinder chat --url http://127.0.0.1:18080 --prompt "Explain Thunderbolt 5." --stats
cinder chat --url http://127.0.0.1:18080 --json-schema schema.json --tools tools.json --tool-choice auto
```

### 3. Run Single-Shot Inference (`cinder infer`)

```sh
# Single-GPU inference (Metal 4 or AMD R9700 HIP 7 — accepts local path or cached model ID)
cinder infer /path/to/model.gguf --mode single-hip --prompt "Explain Thunderbolt 5." --max-tokens 128

# Native zero-copy safetensors directory (MLX Affine, Hugging Face FP8 E4M3FN, ExLlamaV3 EXL3, or NVFP4/MXFP4)
cinder infer /path/to/safetensors-model-dir --mode single-hip --prompt "Hello" --max-tokens 64

# Heterogeneous MoE expert-split (Apple Silicon trunk + R9700 routed experts)
cinder infer /path/to/moe-model.gguf --mode expert-split --first-gpu metal --second-gpu hip \
  --prompt "Explain Thunderbolt 5." --max-tokens 128

# Cross-GPU speculative decoding with embedded or standalone native MTP drafter
cinder infer /path/to/model-with-mtp.gguf --mode speculative --draft-mode mtp \
  --draft-gpu hip --target-gpu metal --draft-tokens 2 --prompt "Explain Thunderbolt 5." --max-tokens 128
```

`cinder infer` and `cinder serve` support paged KV cache configuration via `--kv-type <f16|q8_0|q4_0>`, `--kv-type-k <type>`, `--kv-type-v <type>`, and `--kv-pool-tokens <N>` (`0` = automatic sizing), R9700 HIP Graph decode capture with dynamic `DecodeStepArgs` (enabled by default on `single-hip`; disable with `--no-hip-graph` or `CINDER_NO_HIP_GRAPH=1`), and matrix-core GEMM path selection via `--matmul-path <auto|scalar|wmma|mpp>` (shape-aware `auto` routing across Scalar, Metal 3.1 `simdgroup_matrix`, Metal 4 `mpp::tensor_ops::matmul2d` Neural Accelerators, and R9700 `gfx1201` Wave32 WMMA including native FP8×FP8 with hardware `v_cvt_pk_fp8_f32` single-pass staging, coalesced `dq8`/Split-K EXL3 decode, zero-sync token-grouped MoE prefill, tiled paged FlashAttention for single-sequence prefill of `>= 16` tokens, and 2-stage Chunked WY Gated DeltaNet prefill for single-sequence prefill of `>= 32` tokens). `--matmul-path scalar` keeps the scalar attention kernels and step-by-step DeltaNet recurrence and skips the Chunked DeltaNet scratch allocation. Single-device `single-metal` and `single-cpu` modes run without `cinderd`; HIP/hybrid modes fail fast with remediation if `cinderd` is stopped.

### 4. Serve OpenAI-Compatible Requests (`cinder serve`)

```sh
cinder serve /path/to/model.gguf \
  --model-alias my-model \
  --mode speculative --draft-mode mtp --draft-gpu hip --target-gpu metal --draft-tokens 2 \
  --max-batch-size 4 --context-len 8192 \
  --kv-type q8_0 --kv-pool-tokens 16384 \
  --prefix-cache-slots 4 --prefix-cache-mb 4096 \
  --host 127.0.0.1 --port 18080
```

Endpoints exposed by `cinder-serve`:
- `GET /health` — returns `503` while loading and `200` once ready
- `GET /v1/models` — OpenAI model listing
- `POST /v1/chat/completions` — streaming SSE & non-streaming chat completions (`<think>` → `reasoning_content`, `stream_options.include_usage`, `frequency_penalty`/`presence_penalty`/`logit_bias`, `logprobs`/`top_logprobs`, tool calling, structured outputs)
- `POST /v1/completions` — text completions (including `frequency_penalty`/`presence_penalty`/`logit_bias` and integer `logprobs`)
- `POST /v1/embeddings` — single or batched (up to 64) string or token-ID embeddings via `extract_last_hidden()` across all backends and execution modes (`mean`/`last` pooling, optional Matryoshka `dimensions`, `float`/`base64` encoding)
- `POST /v1/messages` — Anthropic Messages API adapter (streaming SSE & non-streaming, thinking blocks, tool definitions and `tool_use` / `tool_result` mapping)
- `POST /v1/responses` — stateless OpenAI Responses API adapter (streaming SSE & non-streaming, `instructions`, multi-item `input` with `reasoning` and `function_call` / `function_call_output` items, function tools, structured outputs; `previous_response_id` is not stored)
- `GET /v1/status` — runtime status including `cinder.batch` and `cinder.kv_pool`
- `GET /metrics` — Prometheus metrics (`cinder_serve_batch_size`, `cinder_serve_kv_blocks_*`, `cinder_serve_kv_shared_hits_total`, `cinder_serve_kv_preemptions_total`, `cinder_serve_constrained_requests_total`, `cinder_serve_tool_calls_total`, etc.)

#### Tool Calling & Structured Outputs

`/v1/chat/completions` accepts the OpenAI `tools`, `tool_choice` (`"auto"`, `"none"`, `"required"`, or `{"type": "function", "function": {"name": ...}}`), `parallel_tool_calls`, and `response_format` fields:

```sh
curl -s http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
  "tools": [{"type": "function", "function": {"name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
  "tool_choice": "required"
}'
```

- **Tool-call formats** follow each model's native chat template: Hermes JSON `<tool_call>` blocks for `qwen2` / `qwen3`, Qwen XML `<tool_call><function=…><parameter=…>` blocks for `qwen35` / `qwen35moe` / `qwen4exp`, Llama 3.x JSON calls for Llama 3 vocabularies, and `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{…}}<|end_message|>` messages for `inkling2_loop`. Tool definitions, assistant `tool_calls` history and `tool` role results are rendered into the prompt exactly as the model's template does (for Inkling 2: one `tool_declare` system message with compact, key-sorted specs ahead of the system messages, sorted top-level call arguments, and tool results named after the call they answer or by their own `name`). Generated calls are returned as `message.tool_calls` with `finish_reason: "tool_calls"`. When streaming, each call arrives as one complete `delta.tool_calls` entry once it closes.
- **`tool_choice: "auto"`** lets the model decide; calls are parsed from its output. Without a grammar the output may be malformed, so the parser recovers: a Qwen XML parameter value that is never closed ends at the next line starting with `<parameter=`, `<function=` or `<tool_call>` (for parameters typed as JSON, only outside a JSON string), and the rest of the reply is still parsed; an Inkling 2 call whose `<|end_message|>` is missing is still a call, while one whose JSON is invalid, whose header and payload name different functions, or that never closes stays in `content` as written. **`"required"`** and **named functions** constrain decoding so the output is always a well-formed call whose arguments satisfy the function's `parameters` schema, and such output is parsed exactly. With `"auto"` plus `response_format`, the reply is either calls or the JSON answer: for the Hermes and Qwen XML formats, a reply that does not start with `<tool_call>` is returned as JSON content, even if its strings quote tool-call markup; for Llama 3 vocabularies, the reply is a call only in the call's exact form, `{"name": "<tool>", "parameters": {…}}` with one of the request's tools and nothing after the parameters object (such a reply is returned as a call even if its parameters do not satisfy the tool's schema); for Inkling 2, a reply that does not start with `<|message_model|>` is returned as JSON content. In the Qwen XML format, string parameters are written raw: `minLength` / `maxLength` are enforced (such bounded values cannot contain `<`), and a `pattern` is enforced as a raw UTF-8 / ASCII regular expression over the value's bytes, which can never contain the closing `</parameter>` tag (`if` / `then` / `else` on a string parameter is rejected with `400`). **`"none"`** omits the tool definitions from the prompt.
- **Inkling 2 calls** are decoded in exactly the template's framing: `<|message_model|>`, `<|content_invoke_tool_json|>` and `<|end_message|>` are the only chat markers a grammar may emit (as single tokens), parallel calls follow each other back to back, and a forced reply opens with the call, so no thinking message precedes it. The arguments object follows the function's `parameters` schema. Inkling 2 replies are not split into `reasoning_content`: the thinking and text messages that accompany `"auto"` calls stay in `content` with their `<|message_model|>…<|end_message|>` framing.
- **`response_format`:** `{"type": "json_object"}` constrains the answer to a JSON object; `{"type": "json_schema", "json_schema": {"name": ..., "schema": {...}}}` constrains it to the schema. When thinking is enabled, the answer may follow one `<think>…</think>` block and is constrained whether or not the model opens it. With `tool_choice: "auto"`, the model can answer with either tool calls or the requested JSON.
- **Supported JSON Schema subset:** `type` (including type arrays), `properties` / `required` / `additionalProperties`, `items` / `prefixItems` / `minItems` / `maxItems`, `enum` / `const`, `anyOf` / `oneOf` (treated as `anyOf`, at most 256 branches; sibling keywords apply to every branch), `allOf` (merged: types intersected, bounds tightened), local `$ref` (including recursive `#/$defs/...`), `nullable`, string `minLength` / `maxLength` and `pattern` (a bounded ECMA-262 regular subset with unanchored JSON Schema semantics; backreferences, lookarounds, and `\b` / `\B` are rejected), integer and `number` `minimum` / `maximum` / `exclusiveMinimum` / `exclusiveMaximum` (Draft-04 boolean and Draft-07+ numeric forms) as exact fixed-decimal bounds within ±9e15 and up to 12 fractional digits, bounded rational or decimal `multipleOf` (`p / 10^s` with `p <= 1000` and `s <= 6`), object constraints `propertyNames`, `patternProperties` (up to 8 patterns), `minProperties` / `maxProperties` (`0..32`), and `dependentRequired`, array `contains` / `minContains` / `maxContains` (`0..16`), and discriminated `if` / `then` / `else` (the `if` schema must be a discriminable object test on `properties` / `required`). Properties are generated in schema order, and objects that declare `properties` allow no extra keys unless `additionalProperties` permits them (extra keys never repeat a declared name). `format` and annotations are ignored. Schemas that use assertions the decoder cannot enforce (`uniqueItems: true`, `not`, `dependentSchemas`, `unevaluatedItems`, non-discriminable `if` / `then` / `else`, ...), that can never be completed, or that are too ambiguous to match exactly (for example dozens of `anyOf` object branches with many optional properties) are rejected with `400`. A schema that passes this check but still exceeds the decoder's parse-state limit while generating (for example `anyOf` branches that share a long prefix) fails with `500`, and a streaming request ends without `[DONE]`.
- Constrained requests support both solo speculative decoding (masking draft and verify logits with zero-allocation grammar checkpoint rollback) and concurrent batched decode (auto-switching when concurrency `≥ 2`), keep their grammar state through preemption, and release it on completion or cancellation.

#### Example `llama-swap` Configuration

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

### 5. Multi-Device GPU Scheduling (`cinder gpu`)

Coordinate Apple Silicon Metal and AMD R9700 workloads across terminals, scripts, and parallel development worktrees without a background scheduler daemon (state lives under `~/.cache/cinder/gpu`, overridable via `$CINDER_GPU_STATE_DIR`):

```sh
# Inspect Metal & R9700 leases, FIFO reservations, queue, history, and live cinderd telemetry
cinder gpu status               # add --json for machine-readable output

# Run synchronously in strict FIFO order (Metal and R9700 jobs overlap concurrently)
cinder gpu run --device metal -- make exact-gate
cinder gpu run --device r9700 -- cinder infer /path/to/model.gguf --mode single-hip --prompt "Hello"
cinder gpu run --device both  -- cinder infer /path/to/model.gguf --mode layer-split --prompt "Hello"

# Submit detached async jobs, follow logs, wait for exit code, or cancel cleanly
JOB_ID=$(cinder gpu submit --device r9700 --label hip-check -- cinder infer /path/to/model.gguf --mode single-hip --prompt "Hello")
cinder gpu logs "$JOB_ID" -f
cinder gpu wait "$JOB_ID"
cinder gpu cancel "$JOB_ID"     # terminates the full process group (--force sends SIGKILL)

# Pause/resume scheduling on one GPU without blocking the other
cinder gpu pause r9700 --reason "manual testing" --stop-services
cinder gpu resume r9700
```

- **Strict FIFO dual-GPU reservation:** Queued `--device both` (or `all`) jobs reserve whichever GPU frees first so bursts of single-GPU jobs cannot starve heterogeneous dual-GPU runs.
- **Automatic R9700 service yield & drain-restore:** Jobs targeting `r9700` automatically yield managed `launchd` model servers (`com.cinder.loom-serve`, `com.cinder.serve`) before running and restore them once the R9700 queue drains (pass `--no-yield` to opt out).

### 6. Background Services (`launchd`) & Dock Telemetry

Install persistent user LaunchAgents (`com.cinder.cinderd`, optional `com.cinder.serve` or `com.cinder.loom-serve`, and optional `com.cinder.dock-agent` for Negent Console v1):

```sh
# Daemon + cinder-serve (auto-starts at login)
cinder service install --model /path/to/model.gguf --mode layer-split --port 18080

# Daemon + loom-serve + Negent Dockr telemetry
cinder service install --server loom-serve --model /path/to/loom-model \
  --preset chat-r9700 --listen 127.0.0.1:18080 \
  --dock-host http://<dock-host>.local --dock-fallback-host http://<dock-ip>

# Daemon only (when driving inference interactively or via llama-swap)
cinder service install --no-server

cinder service status
cinder logs -f
cinder service restart
cinder service uninstall
```

Keep models used by `launchd` agents on internal storage rather than `/Volumes/*` to avoid headless macOS TCC prompts (`cinder service install` warns if a `/Volumes/*` path is configured).

### R9700 Power Limit & Acoustic Management (`cinder power`)

Inspect and tune the R9700 power cap and OverDrive fan/acoustic settings through `cinderd`:

```sh
cinder power [--json]                      # Show cap, limits, fan and acoustic state
cinder power set 250                       # Cap in watts
cinder power set quiet|balanced|full       # Named presets
cinder power set balanced --acoustic-limit <RPM> --acoustic-target <RPM> \
  --fan-target-temp <C> --fan-min-pwm <PCT> --zero-rpm on|off --fan-curve <SPEC>
cinder power set 300 --allow-over-default  # Permit a cap above the VBIOS default
cinder power set quiet --no-save           # Apply without persisting
cinder power reset [target]                # Restore VBIOS defaults (optionally one target)
```

Settings are saved automatically to `~/.config/cinder/power.json` (override with `$CINDER_POWER_CONFIG`) and reapplied when `cinderd` starts. Startup precedence is `--power-limit` > `power.json` > VBIOS defaults. `cinder daemon`, `cinderd`, and `cinder service install` accept `--power-limit <WATTS>` and `--no-overdrive` (skip OverDrive fan/acoustic control).

> **Hardware & OverDrive Safety Disclaimer:** Cinder drives an AMD eGPU directly from macOS userspace via `amdgpu` and enables SMU OverDrive fan/acoustic control by default (disable with `--no-overdrive`). Adjusting power caps (especially raising limits with `--allow-over-default`), disabling zero-RPM, or applying aggressive custom fan curves can increase heat, noise, power draw across your eGPU PSU/enclosure, or cause thermal throttling and instability. Monitor GPU temperatures and power via `cinder status` when changing limits, verify your enclosure's power supply rating before exceeding VBIOS defaults, and never kill the `TinyGPU.app` DriverKit `.dext` process directly (`IOPCIFamily` panic risk). You use userspace GPU control and OverDrive features at your own risk.
### 7. Optional Compatibility Runtimes & `cinder exec`

```sh
# Inspect or install optional runtimes into your prefix
cinder runtime list
cinder runtime install radv llama-vulkan hsa

# Run external commands with Cinder's GPU runtime environment auto-configured
cinder exec vulkan -- vulkaninfo --summary
cinder exec hip -- hrx-info
cinder exec hsa -- ./build/test_cinder_hsa
cinder exec loom -- amdf-info --activate --details

# Compile gfx1201 HSACO kernels via bundled ROCm sysroot + Homebrew LLVM/LLD
cinder hipcc --genco --offload-arch=gfx1201 -o kernel.hsaco kernel.hip
```

#### Running External HIP 7 Applications

With the HIP runtime installed (the `./install.sh` default, `cinder runtime install hip`, or `make hip` in a source checkout) and an AMDGPU-capable LLVM/LLD toolchain available, compile device code objects with `cinder hipcc --genco` and run host code against Cinder's `libamdhip64.dylib`. `cinder hipcc` only builds device code (HSACO); host programs load it at runtime via `dlopen` of `libamdhip64.dylib` and `hipModuleLoadData`:

```sh
cinder hipcc --genco --offload-arch=gfx1201 -o kernel.hsaco kernel.hip
cinder exec hip -- ./your-hip-app [args...]
```

`cinder exec hip` locates the HIP runtime in the installed prefix (or `build/hip/` in a source checkout) and exports `CINDER_SOCKET`, `CINDER_HIP_LIB`, `CINDER_ROCM_PATH`, and `CINDER_HSACO` to the child. Values you already exported are preserved, so `CINDER_HIP_LIB=/path/to/libamdhip64.dylib cinder exec hip -- ./your-hip-app` runs against a custom build. `cinder hipcc` finds Homebrew `llvm@22`/`lld@22` or the unversioned `llvm`/`lld` formulae (under `HOMEBREW_PREFIX` when set); set `CINDER_CLANG` to use another AMDGPU-capable `clang++` (its directory is also searched for `ld.lld` unless `CINDER_LLD_BIN` is set).

> **Note:** Wrap R9700 commands with `cinder gpu run --device r9700 -- ...` (or run `cinder gpu pause r9700 --stop-services`) so managed resident VRAM consumers (`com.cinder.loom-serve`, `com.cinder.serve`) are yielded cleanly before launching another large HIP/Vulkan/engine client.

## Building from Source & Release Packaging

Contributors building directly in the repository can use the `Makefile` targets:

```sh
make lib-cinder     # One-time: build upstream host-mode amdgpu/amdkfd archive
make all            # Build cinder CLI, cinderd, cinder-stat, engine, serve, and offline tests
make hip            # Build native macOS HIP 7 runtime (libamdhip64.dylib) + ROCm sysroot
make engine-hsaco   # Compile R9700 gfx1201 inference kernels (build/engine/r9700_ops.hsaco)
make test-engine-prefill-math  # Offline FlashAttention / Chunked DeltaNet eligibility, scratch sizing, and WY-vs-recurrence checks
make exact-gate     # Layer 2 kernel exactness gate across scalar / WMMA / Metal 4 MPP paths (GEMM, MoE, FlashAttention, Chunked DeltaNet)
make perf-gate      # Layer 2 dense, grouped-MoE, FlashAttention & Chunked DeltaNet microbenchmark (TFLOP/s, tok/s & speedups)
make test-asan-cpu  # Format seam checks + headless ASan/UBSan offline suite (CPU, mock-HIP, grammar, server, CLI; no eGPU required)
make test-asan      # test-asan-cpu plus the Metal ASan suites (quant, FP8, FP4, EXL3, Inkling 2, MLA, Glm5Next)
make test-cinder-install  # Offline staging, otool -L relocatability, and dist archive checks
make install        # Stage into relocatable prefix (PREFIX=..., EXTRA=..., NO_HIP=1)
make dist           # Produce relocatable macOS arm64 release tarball + SHA256SUMS in dist/
```

### Continuous Integration & Releases

- **CI (`.github/workflows/ci.yml`):** Every push and pull request to `main` runs on a GitHub-hosted macOS `arm64` runner: `make check-format-seams`, `make cli`, the headless `make test-asan-cpu` suite (no eGPU, `cinderd`, or `TinyGPU.app` required), and `make test-cinder-install` (staging, relocatability, `dist` archive, and Homebrew formula rendering).
- **Release (`.github/workflows/release.yml`):** Pushing a `vX.Y.Z` tag (or dispatching the workflow manually, where `dry_run` defaults to on and skips publishing) builds the macOS `arm64` release archive targeting macOS `15.0` (`MACOS_MIN_VERSION=15.0`, `cinder-<ver>-macos-arm64.tar.gz` with `SHA256SUMS`), verifies checksums, `otool -L` relocatability, and `minos 15.0` across staged artifacts, runs `make test-cinder-install`, renders the Homebrew formula with `scripts/render-homebrew-formula.sh` from `packaging/homebrew/cinder.rb.in`, and publishes the GitHub Release with the rendered `cinder.rb` attached; for stable (non-prerelease) versions it also opens a Homebrew tap formula pull request when a tap repository and token are configured. The R9700 HIP 7 runtime and `r9700_ops.hsaco` are included on all tagged releases and by default on manual dispatches (pass `include_hip: false` to omit).

## Documentation & Contributor Guides

- [docs/HARDWARE.md](docs/HARDWARE.md) — Apple Silicon Thunderbolt 5 constraints, R9700 profile, OverDrive safety, dock troubleshooting, and `TinyGPU.app` transport ABI.
- [docs/DESIGN.md](docs/DESIGN.md) — System architecture (`cinderd`, Cinder Wire v2, Metal ↔ R9700 fabric, and the dual-GPU inference engine).
- [docs/DESIGN_AMDF.md](docs/DESIGN_AMDF.md) — Native macOS `libamdf`, `loom-serve`, and `libhrx` HIP 7 integration reference.
- [docs/SCOPE.md](docs/SCOPE.md) — Cinder Scope mechanistic interpretability, `/scope/api/*` HTTP/SSE reference, `cinder scope` CLI, offline fitting/calibration jobs, and storage/security invariants.
- [docs/adr/0001-uniform-slab-bundle-wire-v2.md](docs/adr/0001-uniform-slab-bundle-wire-v2.md) — Cinder Wire v2 uniform Slab Bundle framing contract.
- [docs/adr/0002-weight-format-encapsulation-contract.md](docs/adr/0002-weight-format-encapsulation-contract.md) — Binding weight-format encapsulation contract and contributor checklist (`make check-format-seams`).
- [SECURITY.md](SECURITY.md) — Vulnerability reporting policy and security hardening boundaries (`cinderd`, `cinder-serve`, Cinder Scope, `TinyGPU.app`).
- [CONTRIBUTING.md](CONTRIBUTING.md) — Contributor setup, verification gates, and pull request workflow.
- [CHANGELOG.md](CHANGELOG.md) — Release history.
- [CONTEXT.md](CONTEXT.md) — Canonical project terminology, component boundaries, and non-negotiable invariants.
- [AGENTS.md](AGENTS.md) — Contributor engineering standards, verification discipline, and PR review workflow.

## Repository Layout

- `install.sh` — One-command source installer checking/installing prerequisites (Xcode CLT, Homebrew, formulas, unmodified Apple-signed `TinyGPU.app`) and staging a relocatable prefix.
- `src/` — `tinygpu_bridge`, `cinderd`, `cinder-stat`, `cinder_probe`, `cinder_compute_smoke`, `libmlg_drm` Cinder transport, `libhsa-runtime64` transport, `libcinder_metal`, `cinder_metal_ring`, and the unified native C++20 CLI (`src/cli/`).
- `engine/` — Dual-GPU inference engine (`model_store`, `safetensors_hf`, `gguf`, `ggml_dequant`, `quant_format`, `quant_exl3`, `quant_fp4`, `mlx_safetensors`, `fp8_safetensors`, `fp4_safetensors`, `exl3_safetensors`, `compressed_tensors_safetensors`, `model_weight_manifest`, `kv_block_pool`, `backend_state_coordinator`, `prefix_cache`, `grammar`, `tool_call`, `token_constraint`, `sampling`, `hip_graph_cache`, `backend_cpu`, `backend_metal` + `metal_quant_ops` + `metal_quant_exl3` + `metal_quant_fp4`, `backend_hip` + `hip_quant_ops` + `hip_quant_exl3` + `hip_quant_fp4`, `inkling2_model` + `inkling2_{cpu,metal,hip}`, `mla_model`, `glm5_model`, `kernels/`, `scheduler` + `scheduler_exec`, `server` + `server_anthropic` + `server_responses`, `cinder-infer`, `cinder-serve`).
- `scripts/` — Relocatable prefix & release archive stager (`install-prefix.sh`), runtime build helpers (`build-radv.sh`, `build-llama-vulkan.sh`, `build-loom-serve.sh`, `build-hip.sh`, `fetch-rocm-sysroot.sh`), macOS HIP compiler driver (`cinder-hipcc.sh`), `launchd` service helper (`cinder-service.sh`), format-seam validator (`check-format-seams.sh`), and Homebrew formula renderer (`render-homebrew-formula.sh`).
- `packaging/` — Release distribution templates (`packaging/homebrew/cinder.rb.in`).
- `.github/workflows/` — macOS `arm64` CI (`ci.yml`) and tagged release / Homebrew formula workflow (`release.yml`).
- `patches/` — Pinned macOS arm64 patchset for `ROCm/hrx-system`.
- `tools/` — `cinder_dock_agent.py` optional telemetry publisher for Negent Console v1 (third-party desk dock companion).
- `tests/` — Offline C/C++/ObjC++ unit, CLI, GPU scheduler, installer/relocation, grammar/tool-calling, Inkling 2, DeepSeek MLA, GLM-5.3-Flash, parity, KV-pool, batching, server, mock-HIP, and Python tests.

## License

Cinder's original source code is licensed under the [MIT License](LICENSE).

Prebuilt release distributions and certain built components (`cinderd`, AMD GPU firmware, `ROCm/hrx-system`, ROCm Device Libs, and optional Mesa/llama.cpp runtimes) incorporate upstream open-source and redistributable components governed by their respective licenses (`GPL-2.0-only`, `Apache-2.0 WITH LLVM-exception`, `NCSA`, `MIT`, and `LICENSE.amdgpu`). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and the verbatim notices under [`LICENSES/`](LICENSES/) for full details.

## Acknowledgments

Cinder builds on and integrates with several open-source projects:

- [lemonade-sdk/mac_linuxgpu](https://github.com/lemonade-sdk/mac_linuxgpu) — userspace Linux `amdgpu`/`amdkfd` + DRM/TTM + HSA host runtime for macOS.
- [tinygrad/TinyGPU.app](https://github.com/tinygrad/tinygpu_releases) — unmodified Apple-signed PCIDriverKit PCIe/BAR/DMA transport.
- [ROCm/hrx-system](https://github.com/ROCm/hrx-system) & ROCm Device Libs — `libamdf`, `libhrx` HIP 7 runtime, and AMDGPU device bitcode.
- Upstream Linux kernel `amdgpu`/`amdkfd` drivers, Mesa RADV, and `llama.cpp`.
- Optional companion integrations: **Negent Dockr / Negent Console v1** (external Thunderbolt 5 desk dock telemetry display) and **omp-metalscope** (external mechanistic interpretability UI consuming Cinder Scope's `/scope/api/*` API).
