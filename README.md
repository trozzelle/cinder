# Cinder

[![CI](https://github.com/trozzelle/cinder/actions/workflows/ci.yml/badge.svg)](https://github.com/trozzelle/cinder/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platform: macOS 15+ Apple Silicon](https://img.shields.io/badge/platform-macOS%2015%2B%20%7C%20Apple%20Silicon-black.svg)
![SIP: Enabled](https://img.shields.io/badge/SIP-enabled-brightgreen.svg)

**Local LLM inference for Apple Silicon and Thunderbolt 5 AMD eGPUs on macOS, with SIP enabled.**

Cinder is a native C++20/Metal/HIP inference engine for macOS. It runs models directly on Apple Silicon with Metal 4 (no Python, MLX, or eGPU required), or pairs your Mac with an AMD Radeon AI PRO R9700 over Thunderbolt 5 via [`macrdna`](https://github.com/trozzelle/macrdna) so System Integrity Protection stays enabled. Models can run on either GPU or split across both over zero-copy shared memory, served through OpenAI, Anthropic, and Ollama APIs with built-in mechanistic interpretability.

[Quick start](#quick-start) · [Use the API](#use-the-api) · [Dual-GPU and eGPU](#dual-gpu-and-amd-r9700-egpu) · [Models and formats](#models-and-formats) · [Settings](#settings) · [Documentation](#documentation)

---

## Quick start

Requires an Apple Silicon Mac running **macOS 15.0+** with **SIP enabled**.

### Install

**Install prebuilt release** (macOS `arm64`, [GitHub Releases](https://github.com/trozzelle/cinder/releases)):

```sh
curl -fsSL https://github.com/trozzelle/cinder/releases/latest/download/install.sh | sh
```

Downloads the latest `arm64` archive, verifies `SHA256SUMS`, ensures [`macrdna`](https://github.com/trozzelle/macrdna) is installed, stages Cinder into `~/.local/cinder`, and symlinks `~/.local/bin/cinder` (add `~/.local/bin` to `PATH` if needed; pass `sh -s -- --prefix /path --version 0.2.0` to customize or `sh -s -- --dry-run` to preview).

**Homebrew:**

```sh
brew tap trozzelle/tap
brew install trozzelle/tap/cinder
```

Homebrew automatically installs `trozzelle/tap/macrdna` as a dependency.

**macOS Installer (`.pkg`):**

Download `cinder-0.2.0-macos-arm64.pkg` from [GitHub Releases](https://github.com/trozzelle/cinder/releases) to install into `/opt/cinder` and register `/opt/cinder/bin` via `/etc/paths.d/cinder` (ensure `macrdna` is installed for `libmacrdna_metal.dylib`).

<details>
<summary>Manual tarball install &amp; checksum verification</summary>

```sh
# Install macrdna first (via Homebrew or https://github.com/trozzelle/macrdna/releases)
brew install trozzelle/tap/macrdna

VERSION="0.2.0"
curl -fSLO "https://github.com/trozzelle/cinder/releases/download/v${VERSION}/cinder-${VERSION}-macos-arm64.tar.gz"
curl -fSLO "https://github.com/trozzelle/cinder/releases/download/v${VERSION}/SHA256SUMS"
shasum -a 256 -c SHA256SUMS --ignore-missing

mkdir -p ~/.local/cinder ~/.local/bin
tar -xzf "cinder-${VERSION}-macos-arm64.tar.gz" --strip-components=1 -C ~/.local/cinder
ln -sf ~/.local/cinder/bin/cinder ~/.local/bin/cinder
```

</details>
<details>
<summary>Build from source (<code>./install.sh</code>)</summary>

```sh
./install.sh                  # Auto-installs macrdna if missing, builds CLI + Metal 4 + R9700 HSACO
./install.sh --no-hip         # Skip compiling r9700_ops.hsaco (Metal-only build; still links libmacrdna_metal)
./install.sh --dry-run        # Preview detected macrdna SDK and planned steps
```

`./install.sh` resolves the installed `macrdna` SDK (`$MACRDNA_HOME`, `pkg-config`, Homebrew, or `~/.local/macrdna`), builds Cinder, stages a relocatable prefix in `~/.local/cinder`, and validates Mach-O load paths with `otool -L`.

</details>

> Official release binaries are Developer ID signed (Hardened Runtime) and Apple notarized. Metal-only inference works immediately. For Thunderbolt 5 AMD R9700 eGPU modes, set up `macrdna` (including unmodified Apple-signed `TinyGPU.app` and `macrdnad`) via `macrdna setup` and verify with `cinder doctor`.

### Chat or serve

```sh
# Chat in the terminal (auto-pulls the model on first run and manages a local server)
cinder chat mlx-community/Qwen3-8B-4bit

# Or run a specific GGUF quant on demand:
# cinder chat owner/model-gguf:Q4_K_M

# Start a persistent HTTP server on http://127.0.0.1:18080 (with hardware-aware auto placement)
cinder serve mlx-community/Qwen3-8B-4bit --mode auto

# Or run the device-aware multi-model router across Metal and R9700 VRAM pools
cinder serve --router --port 18080
```

`cinder chat`, `cinder serve`, and `cinder infer` automatically download uncached Hugging Face checkpoints (`owner/repo[@rev][:quant]`) into `~/.cache/cinder/models` across MLX, GGUF, FP8 (`fp8` / `fbgemm_fp8`), FP4, `compressed-tensors`, AWQ, GPTQ, and EXL3 formats. Use `cinder pull`, `cinder models --fit`, and `cinder info <model>` to manage the cache and inspect hardware placement without loading weights, or opt out of auto-pull with `--no-pull` or `CINDER_NO_AUTO_PULL=1`.

## Use the API

`cinder serve` exposes OpenAI Chat Completions (`/v1/chat/completions`), Completions (`/v1/completions`), Embeddings (`/v1/embeddings`), Reranking (`/v1/rerank`, `/rerank`), Responses (`/v1/responses`), Models (`/v1/models`), Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`), Ollama (`/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/tags`, `/api/ps`, `/api/show`, `/api/version`), tokenizer utilities (`/tokenize`, `/detokenize`), plus `/health`, `/v1/status`, and Prometheus `/metrics`.

```sh
curl http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Explain Thunderbolt 5 in one sentence."}]
  }'
```

Point any OpenAI-, Anthropic-, Cohere/Jina rerank-, or Ollama-compatible client or coding agent at `http://127.0.0.1:18080`. The server supports dedicated embedding and reranker families (BERT, XLM-RoBERTa/BGE-M3, ModernBERT, EmbeddingGemma, Qwen3-Embedding, and Qwen3-Reranker with auto-Metal router co-residency), SSE and NDJSON streaming with prefill keep-alives, `<think>` reasoning extraction with enforced token budgets, extended samplers (`min_p`, `typical_p`, `repeat_penalty`, `XTC`, `DRY`), continuous batching (up to 16 slots), paged quantized KV cache with Copy-on-Write prefix sharing, and grammar-constrained tool calling and JSON Schema structured outputs.

The server listens on localhost without authentication by default. For LAN access, set `CINDER_API_KEY` (or `--api-key`) and configure `--cors-origin` as needed. See [docs/SERVER.md](docs/SERVER.md) for endpoints, auth/CORS, schema limits, and `llama-swap` configuration.

## Images and PDFs

Vision-language models accept images (PNG, JPEG, WebP, GIF, HEIC) and PDFs through the OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), and Ollama (`/api/chat`, `/api/generate`) endpoints. Text-only models and text-only requests are unaffected.

```sh
# Serve a vision model (GGUF checkpoints take a separate projector via --mmproj)
cinder serve owner/vision-model-gguf:Q4_K_M --mmproj mmproj.gguf

# OpenAI-style image request
curl http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe this image."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}}]}]}'

# Attach files in the terminal chat
cinder chat owner/vision-model --image photo.png --prompt "What is in this picture?"
```

In interactive `cinder chat`, `/image <path>` attaches an image or PDF to your next message. The vision encoder runs on Metal by default, so an R9700 can hold only the text decoder; pin it explicitly with `--vision-gpu <auto|metal|hip|cpu>` or turn it off with `--no-vision`. Remote image URLs are disabled unless you pass `--allow-image-urls`, and request bodies are capped at 64 MiB. See [docs/SERVER.md](docs/SERVER.md#vision-images--pdfs) for per-API examples and limits.

## Dual-GPU and AMD R9700 eGPU

```text
  cinder serve / infer / chat / scope
        │                          │
        ▼ Metal 4 MSL              ▼ HIP 7 (gfx1201 HSACO via macrdna libamdhip64)
  Apple Silicon GPU  ◀── zero-copy libmacrdna_metal ──▶  macrdnad (external macrdna daemon)
                                                                │ Unix socket (SCM_RIGHTS)
                                                        TinyGPU.app (stock Apple-signed .dext, SIP on)
                                                                │ PCIe over Thunderbolt 5
                                                        AMD Radeon AI PRO R9700 (32 GB GDDR6)
```

In Metal-only mode (`--mode single-metal`), Cinder talks directly to Metal and does not need `macrdnad` or an eGPU. With an AMD R9700 attached over Thunderbolt 5, [`macrdna`](https://github.com/trozzelle/macrdna) runs upstream Linux `amdgpu` and `amdkfd` in userspace (`macrdnad`) and shares `16 KiB`-aligned `MAP_SHARED` DART slabs directly with Metal (`MTLBuffer`) via `libmacrdna_metal.dylib` without host staging copies.

> **Current eGPU compatibility:** Metal-only inference works on any Apple Silicon Mac. Today, eGPU and heterogeneous dual-GPU inference (both split execution across combined memory and disaggregated prefill/decode or speculative decoding) is supported with an **AMD Radeon AI PRO R9700 (`gfx1201`)** paired with an Apple Silicon Mac via [`macrdna`](https://github.com/trozzelle/macrdna). Single-GPU NVIDIA CUDA inference (`--mode single-cuda`) is also supported on an **NVIDIA GeForce RTX 3090 (`sm_86`)** over Thunderbolt 5 via [`macnv`](https://github.com/trozzelle/macnv) (see [docs/HARDWARE.md](docs/HARDWARE.md)). Broader AMD RDNA and NVIDIA GPU support is planned.

```sh
macrdna setup    # Set up unmodified Apple-signed TinyGPU.app and macrdnad
macrdna daemon   # Run macrdnad in foreground (or `macrdna service install` for login startup)
macrdna status   # Live temps, power cap, fan RPM, clocks, VRAM/GTT, and active clients
cinder doctor    # Verify host, install prefix, macrdna SDK, and macrdnad reachability
```

Choose single-GPU or dual-GPU execution with `--mode`:

| Mode | Devices | When to use |
| --- | --- | --- |
| `single-metal` | Apple Silicon | Default on any Mac; no eGPU required |
| `single-hip` | AMD R9700 | Models fitting in 32 GB GDDR6 with HIP Graph decode |
| `single-cuda` | NVIDIA RTX 3090 | Models fitting in 24 GB GDDR6X with Ampere Tensor Cores & CUDA Graph decode |
| `layer-split` | Metal + R9700 | Models larger than one GPU's memory (auto VRAM-aware split) |
| `expert-split` | Metal + R9700 | MoE models with shared trunk on Metal and routed experts on R9700 |
| `prefill-decode` | Metal + R9700 | Disaggregated prompt prefill and token decode across both GPUs |
| `prefill-accel` | Metal + R9700 | Partial-layer `[0, K)` prefill acceleration on R9700 with full-model decode on Apple Silicon UMA |
| `speculative` | Metal + R9700 / single-GPU | Zero-replay drafting with an external drafter, native MTP head, DFlash2, EAGLE-3, or standalone n-gram |
| `single-cpu` | CPU | Reference parity checks and headless testing |

```sh
# MoE expert-split: Apple Silicon trunk + R9700 routed experts
cinder serve owner/moe-model --mode expert-split --first-gpu metal --second-gpu hip

# Native MTP speculative decoding across both GPUs
cinder serve owner/model-with-mtp --mode speculative --draft-mode mtp \
  --draft-gpu hip --target-gpu metal --draft-tokens 2
```

Driver management, power/fan tuning, multi-device GPU scheduling (`macrdna gpu`), and optional compatibility runtimes (`hipcc`, Vulkan/RADV, HSA) are provided by [`macrdna`](https://github.com/trozzelle/macrdna).

> **Hardware & OverDrive safety:** Never kill the `TinyGPU.app` DriverKit `.dext` process directly (`IOPCIFamily` panic risk); restarting `macrdnad` is safe. Manage R9700 power caps and fan curves through `macrdna power` and monitor temperatures with `macrdna status`. See [docs/HARDWARE.md](docs/HARDWARE.md).

## Models and formats

### Supported model families

| Family | Examples & features |
| --- | --- |
| **Llama** | Llama 2 / 3 / 3.x dense models |
| **Phi-3 / Phi-4** | Dense Phi-3, Phi-3.5, Phi-4, and Phi-4-mini (fused `qkv_proj` / `gate_up_proj`, partial RoPE, LongRoPE short/long switching, `<|end|>` stop token) |
| **gpt-oss** | OpenAI `gpt-oss-20b` / `gpt-oss-120b` MoE (per-head attention sinks, alternating bounded-ring SWA, pre-gate router bias & softmax-after-topK, `GptOssSwiGlu` & per-expert biases, native 4D MXFP4 safetensors & GGUF, Harmony `<|return|>` stop token) |
| **Llama 4 (text)** | Meta Llama 4 Scout 17B-16E & Maverick 17B-128E text decoders (iRoPE, chunked local attention, post-RoPE weightless QK-norm, NoPE Q temperature tuning, interleaved dense/MoE with pre-expert sigmoid scaling + shared expert, text-only loading of multimodal checkpoints, `<\|eot\|>` / `<\|eom\|>` stop tokens) |
| **Mistral / Ministral / Mixtral** | Dense, pure & hybrid bounded-ring SWA, Mistral 3 `llama_4_scaling_beta` all-layer Q temperature scaling, Mixtral MoE, `[INST]` & Mistral tool calling |
| **Gemma 1 / 2 / 3** | Gemma 1, Gemma 2, and Gemma 3 text decoder (4-norm, GeGLU, softcapping, 1:1 / 5:1 bounded-ring SWA, local/global RoPE, QK-norm; multimodal Gemma 3 checkpoints also load their SigLIP vision encoder) |
| **Gemma 4 (text)** | Google Gemma 4 E2B, E4B, 26B-A4B MoE, and 31B Dense text decoders (5:1 SWA/global with heterogeneous head dims & KV head counts, Proportional global RoPE, `attention_k_eq_v`, weightless `v_norm`, cross-layer KV sharing, double-wide MLP, parallel dense + routed GeGLU MoE, lazy host-mmap stateless token PLE, `layer_scalar`, text-only loading of multimodal checkpoints, `<turn\|>` stop token & `<\|turn>` chat fallback) |
| **Gemma 3n (text)** | Google Gemma 3n E2B, E4B, and arbitrary MatFormer sub-models (per-layer `intermediate_size`) text decoders (AltUp `p = 4` multi-stream residuals, Laurel low-rank residual augmentation, 4:1 SWA/full attention with weightless `v_norm` and cross-layer KV sharing, Gaussian Top-K activation sparsity, lazy host-mmap stateless token PLE injected into the inactive streams, text-only loading of multimodal `Gemma3nForConditionalGeneration` checkpoints with the vision and audio encoders out of scope, `<end_of_turn>` stop token & `<start_of_turn>` chat fallback) |
| **MiniMax-M2** | MiniMax-M2, M2.5, and M2.7 sparse MoE decoders (full-dim QK-norm, partial NeoX RoPE, sigmoid + `e_score_correction_bias` `noaux_tc` MoE routing, automatic `minimax` XML tool-call parser) |
| **Cohere Command-R / Command-A** | Cohere Command-R, Command-R+, Command-R7B, and Command-A (`cohere2`) decoders (no-bias LayerNorm, optional 2D per-head LayerNorm QK-norm, interleaved RoPE, parallel attention + SwiGLU MLP, post-`lm_head` `logit_scale`, hybrid SWA+RoPE / full-attention+NoPE in `cohere2`, `<\|START_OF_TURN_TOKEN\|>` chat fallback) |
| **Qwen 2 / 2.5 / 3** | Dense Qwen2, Qwen2.5, and Qwen3 models |
| **Qwen 3.5 / 3.6** | Hybrid Gated DeltaNet + Full Attention, MoE, embedded MTP |
| **Qwen 4** | mHC, QSA, PLE, MoE, standalone or embedded MTP |
| **Nemotron-H / Nemotron-3** | NVIDIA hybrid Mamba-2 + NoPE attention + ReLU² MLP / latent MoE (`M` / `*` / `-` / `E` single-sublayer blocks, `noaux_tc` routing with a shared ReLU² expert, trailing `mtp.*` blocks ignored) |
| **LFM2 / LFM2.5 / LFM2-MoE** | Liquid hybrid gated short convolution (conv-only state) + QK-norm GQA, dense or sigmoid MoE with `expert_bias` |
| **Granite 4.0 Hybrid** | IBM Mamba-2 + NoPE / RoPE attention, dense or MoE with `shared_mlp`, embedding / attention / residual / logit multipliers |
| **Bamba** | IBM Mamba-2 + partial-RoPE GQA + SwiGLU |
| **DeepSeek / GLM-4.7 / Kimi-K2** | DeepSeek-V2/V3/R1, GLM-4.7-Flash, Kimi-K2 (MLA latent KV, absorbed decode, MTP) |
| **GLM-5.3-Flash** | 4-stream mHC, KDA + DeepSeek Sparse Attention, MoE, MTP |
| **Inkling 2 Mini** | Looped transformer (depth residuals, SiTU MoE) |
| **Qwen-VL (Qwen3 / 3.5 / 3.6 / 3.8 / 4)** | Vision-language models with 3D MRoPE and DeepStack visual features (images and PDFs) |
| **Pixtral / Ministral** | Vision-language models with a Pixtral ViT encoder |
| **Gemma 3 and LLaVA-SigLIP** | Vision-language models with a SigLIP encoder |
| **Embeddings & Rerankers** | BERT, RoBERTa / XLM-RoBERTa / BGE-M3, ModernBERT, EmbeddingGemma, Qwen3-Embedding, Qwen3-Reranker |

Vision weights load from Safetensors checkpoints, FITQ files, or a separate GGUF multimodal projector passed with `--mmproj`.

### Weight formats

All formats load natively across CPU, Metal 4, R9700 HIP 7, and RTX 3090 CUDA with no boot-time repacking:

| Format | Details |
| --- | --- |
| **GGUF** | Single- and multi-shard across 26 codecs (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`), including general `NVFP4` and companion `.scale` / `.input_scale` tensors |
| **MLX Safetensors** | Native 3-plane 2-, 3-, 4-, 5-, 6-, and 8-bit `affine` (`group_size` 32 / 64 / 128) plus 2-plane `mxfp4`, `nvfp4`, and `mxfp8` with mixed-mode / per-module overrides (including quantized embeddings and unquantized `F16`/`BF16`/`F32` modules) |
| **FP8 Safetensors** | Hugging Face `fp8` and `fbgemm_fp8` E4M3FN (2D block-scaled `weight_scale_inv`, per-channel `OutputVec` `weight_scale`, per-tensor) |
| **Compressed-Tensors** | `compressed-tensors` FP8 and NVFP4 safetensors |
| **FP4 Safetensors** | Native 4-bit floating-point safetensors (ModelOpt/HF NVFP4 and OCP MXFP4) |
| **AWQ / GPTQ Safetensors** | Native zero-copy AutoAWQ (`gemm` and `gemv`, 4-bit) and AutoGPTQ / GPTQModel (`gptq` and `gptq_v2`, 4-bit and 8-bit, symmetric and asymmetric, `group_size` including `-1`, `desc_act` per-channel `g_idx`, `config.json` and `quantize_config.json`) |
| **EXL3 Safetensors** | ExLlamaV3 (`3inst`, `mcg`, `mul1` codebooks; integer `1..8` bpw and half-bit rates) |
| **FITQ v1.0 (`.fitq`)** | Single-file SHA-256 verified binary containers (`t2`–`t6` trellis codes, `plain8`, `int8row`/`packedrow` embeddings and sharded PLE tables, Sylvester FWHT rotations, homogeneous and mixed-expert MoE with grouped matrix-core prefill) |
| **Load-Time ISQ (`--weights`)** | On-the-fly streaming quantization of unquantized `F32`/`F16`/`BF16` safetensors or GGUF checkpoints into `q8_0`, `fp8`, `q4_0`, `mlx8`, `mlx4`, or `mxfp4` at load time (`--weights auto` picks the highest precision in `[none, q8_0, mlx4, q4_0]` that fits available VRAM) |
| **Runtime LoRA & `cinder merge`** | Format-agnostic runtime LoRA adapters (HF PEFT safetensors, MLX-LM `adapters.safetensors`, GGUF LoRA) over any quantized or unquantized base via `--lora`, `/v1/loras` hot-swap, per-request selection with continuous sub-batching, plus zero-Python streaming `cinder merge` (with optional `--dequantize`) |

## Settings

Common `cinder serve` options (run `cinder serve --help` or see [docs/SERVER.md](docs/SERVER.md) for the full set):

| Option | Default | Purpose |
| --- | --- | --- |
| `--mode <mode>` | `single-metal` | Execution mode (`auto`, `single-metal`, `single-hip`, `single-cuda`, `layer-split`, `expert-split`, `prefill-decode`, `prefill-accel`, `speculative`, `single-cpu`) |
| `--auto-policy <policy>` | `hip-first` | Auto placement policy (`hip-first`, `metal-first`, `unified-first`, `metal-only`) |
| `--idle-release <dur>` | `off` | Release model memory into `dormant` state after inactivity (`90s`, `10m`, `1.5h`); transparently reloads on next request |
| `--context-len <N>` | `4096` | KV cache context window per sequence (`auto` / `0` sizes to available budget and fails to start if nothing fits) |
| `--weights <mode>` | `none` | Load-time in-situ quantization for `F32`/`F16`/`BF16` checkpoints (`none`, `auto`, `q8_0`, `fp8`, `q4_0`, `mlx8`, `mlx4`, `mxfp4`) |
| `--lora <spec>` | none | Repeatable runtime LoRA adapter (`[<name>=]<path>[:<scale>]`; HF PEFT, MLX-LM, or GGUF LoRA) |
| `--kv-type <fmt>` | `f16` | Paged KV cache format (`f16`, `bf16`, `f8_e4m3`/`fp8`, `q8_0`, `q4_0`, `tq4`, `tq3`); override K/V individually with `--kv-type-k` / `--kv-type-v` |
| `--state-format <fmt>` | `fp32` | Live GDN/KDA/Mamba-2 recurrent state format (`fp32`, `bf16`; halves live recurrent VRAM; ShortConv conv-only state stays `fp32`) |
| `--cached-state-format <fmt>` | `auto` | Cached snapshot recurrent state format for GDN/KDA/Mamba-2 (`auto`, `fp32`, `bf16`, `q8_0`; ~3.8x smaller `.cpx`/RAM snapshots) |
| `--kv-pool-tokens <N>` | `0` (auto) | Paged KV pool capacity per backend in tokens |
| `--max-batch-size <N>` | `4` | Concurrent batch slots (`1..16`) |
| `--prefix-cache-mb <M>` | `4096` | Host-RAM prefix cache cap in MiB (`--prefix-cache-slots 0` disables) |
| `--prefix-cache-disk-mb <M>` | `0` (off) | Opt-in persistent SSD prefix cache cap in MiB; spills evicted host-RAM snapshots to disk so long prompts survive restarts and router model eviction (`router.toml`: `prefix_cache_disk_mb`) |
| `--api-key <secret>` | `$CINDER_API_KEY` | Require `Authorization: Bearer` or `X-Api-Key` (prefer `$CINDER_API_KEY`) |
| `--cors-origin <origins>` | loopback only | Explicit browser CORS origins for `/v1/*` (never applies to `/scope/*`) |

## Interpretability (Cinder Scope)

Cinder includes native, zero-Python live interpretability and activation steering backed by macOS `Accelerate` FP64 linear algebra:

```sh
cinder scope status                                       # Inspect Scope server & models
cinder scope jlens learn --windows 12 --wait              # Fit a Jacobian lens
cinder scope concept learn concise "Be direct." --wait    # Learn & calibrate a steering vector
```

Supports live token telemetry (`X-Scope-Trace`), logit-lens and J-lens decoding, MoE expert routing analytics, multi-clause residual steering (`X-Scope-Steer`), and single-token causal edits (`X-Scope-Edit`) over a strictly loopback-only `/scope/api/*` API. See [docs/SCOPE.md](docs/SCOPE.md).

## Documentation

- [Server & HTTP API](docs/SERVER.md) — endpoints, multi-model router (`cinder serve --router`), idle memory release, auth/CORS, tool calling, JSON Schema subset, and `llama-swap` configuration.
- [CLI & operations](docs/CLI.md) — `cinder` commands (`pull`, `models`, `info`, `chat`, `infer`, `serve`, `scope`, `doctor`, `service`, `logs`), auto-fit placement, kernel tuning, and `launchd` services.
- [Hardware & transport](docs/HARDWARE.md) — Thunderbolt 5 limits, AMD R9700 and NVIDIA RTX 3090 profiles, dock notes, and `macrdna` / `macnv` transport boundaries.
- [Cinder Scope](docs/SCOPE.md) — `/scope/api/*` reference, CLI, offline fitting/calibration jobs, and security invariants.
- [Architecture](docs/DESIGN.md) · [ADRs](docs/adr/) — internal design of the dual-GPU inference engine, `macrdna` integration, and weight-format encapsulation.
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md) · [AGENTS.md](AGENTS.md) · [CONTEXT.md](CONTEXT.md) — building from source, tests, coding-agent conventions, and disclosure policy.

## License

Cinder's original source code is [MIT-licensed](LICENSE). The FITQ decoders are a modified port of Morrowmake's Apache-2.0 reference decoder, and the FITQ conformance vectors in the tests are CC BY 4.0. Prebuilt distributions also include `r9700_ops.hsaco` compiled against ROCm Device Libs (`NCSA`); see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and [`LICENSES/`](LICENSES/). External GPU driver, runtime, and firmware components are provided separately by [`macrdna`](https://github.com/trozzelle/macrdna). Model weights keep their own licenses.

## Acknowledgments

Cinder uses techniques and formats from these projects:

- **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** by turboderp: the EXL3 trellis quantization format, which Cinder decodes natively.
- **[FITQ](https://github.com/Morrowmake/fitq)** by Morrowmake: the `.fitq` container and its SWAR trellis codes.
- **[TinyGPU](https://github.com/tinygrad/tinygrad)** from tinygrad: the Apple-signed PCIDriverKit bridge that [`macrdna`](https://github.com/trozzelle/macrdna) uses to reach the R9700.
- **[TensorFold](https://github.com/ashhart/TensorFold)** by ashhart, through jayleaton's [Qwen4-35B-A3B R9700 recipe](https://github.com/jayleaton/qwen4-35b-a3b-tensorfold): the exact Cauchy-Schwarz vocabulary screen for the LM head, W4A8 INT8 WMMA for trellis weights, the LDS-free DPP/`permlane16` 128-point Hadamard transform, and the L3-pinned deterministic `int32` MoE combine.
- **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)**: the DFlash2 block drafter for Qwen4-35B-A3B. Cinder implements its architecture and loads its weights.
- **[radiance](https://codeberg.org/StillDeadcode/radiance)** by StillDeadcode, with spizzerp's [R9700 patches](https://github.com/Spizzerp/qwen4-35b-a3b-r9700-radiance): prompt-copy drafting next to a drafter, where a copy is accepted only when it agrees with the drafter (`--draft-hybrid-agree`), and empirical verify-width `hold_costs` modeling for adaptive speculative depth (`src/runtime/spec/spec_adaptive.{h,cpp}`).
