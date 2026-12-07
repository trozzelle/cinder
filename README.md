# Cinder

[![CI](https://github.com/trozzelle/cinder/actions/workflows/ci.yml/badge.svg)](https://github.com/trozzelle/cinder/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platform: macOS 15+ Apple Silicon](https://img.shields.io/badge/platform-macOS%2015%2B%20%7C%20Apple%20Silicon-black.svg)
![SIP: Enabled](https://img.shields.io/badge/SIP-enabled-brightgreen.svg)

**Local LLM inference for Apple Silicon and Thunderbolt 5 AMD eGPUs on macOS, with SIP enabled.**

Cinder is a native C++20/Metal/HIP inference engine and userspace AMD RDNA 4 runtime. It runs models directly on Apple Silicon with Metal 4 (no Python, MLX, or eGPU required), or pairs your Mac with an AMD Radeon AI PRO R9700 over Thunderbolt 5 using stock Apple-signed `TinyGPU.app` so System Integrity Protection stays enabled. Models can run on either GPU or split across both over zero-copy shared memory, served through OpenAI and Anthropic APIs with built-in mechanistic interpretability.

[Quick start](#quick-start) · [Use the API](#use-the-api) · [Dual-GPU and eGPU](#dual-gpu-and-amd-r9700-egpu) · [Models and formats](#models-and-formats) · [Settings](#settings) · [Documentation](#documentation)

---

## Quick start

Requires an Apple Silicon Mac running **macOS 15.0+** with **SIP enabled**.

### Install

**Install prebuilt release** (macOS `arm64`, [GitHub Releases](https://github.com/trozzelle/cinder/releases)):

```sh
curl -fsSL https://github.com/trozzelle/cinder/releases/latest/download/install.sh | sh
```

Downloads the latest `arm64` archive, verifies `SHA256SUMS`, installs into `~/.local/cinder`, and symlinks `~/.local/bin/cinder` (add `~/.local/bin` to `PATH` if needed; pass `sh -s -- --prefix /path --version 0.1.0` to customize or `sh -s -- --dry-run` to preview).

**Homebrew:**

```sh
curl -fSLO "https://github.com/trozzelle/cinder/releases/latest/download/cinder.rb"
brew install --formula ./cinder.rb
```

<details>
<summary>Manual tarball install &amp; checksum verification</summary>

```sh
VERSION="0.1.0"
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
./install.sh                     # Core + Metal 4 + R9700 HIP 7 (auto-installs prerequisites)
./install.sh --no-hip --no-deps  # Metal-only build (no eGPU, HIP toolchain, or TinyGPU.app)
./install.sh --dry-run           # Preview prerequisites and planned steps
```

`./install.sh` verifies unmodified Apple-signed `TinyGPU.app` by pinned SHA-256 and `TeamIdentifier=9YG3G8543N`, stages a relocatable prefix in `~/.local/cinder`, and validates Mach-O load paths with `otool -L`.

</details>

> Installing via `install.sh` (`curl`) or Homebrew avoids macOS browser quarantine; if you download an ad-hoc signed release tarball through a browser, clear quarantine with `xattr -dr com.apple.quarantine ~/.local/cinder`. Metal-only inference works immediately. For Thunderbolt 5 AMD R9700 eGPU modes, install unmodified Apple-signed `TinyGPU.app` with `cinder runtime install tinygpu` and verify with `cinder doctor`.

### Chat or serve

```sh
# Chat in the terminal (auto-pulls the model on first run and manages a local server)
cinder chat mlx-community/Qwen3-8B-4bit

# Or run a specific GGUF quant on demand:
# cinder chat owner/model-gguf:Q4_K_M

# Start a persistent HTTP server on http://127.0.0.1:18080
cinder serve mlx-community/Qwen3-8B-4bit
```

`cinder chat`, `cinder serve`, and `cinder infer` automatically download uncached Hugging Face checkpoints (`owner/repo[@rev][:quant]`) into `~/.cache/cinder/models` across MLX, GGUF, FP8, FP4, `compressed-tensors`, and EXL3 formats. Use `cinder pull` and `cinder models` to manage the cache explicitly, or opt out of auto-pull with `--no-pull` or `CINDER_NO_AUTO_PULL=1`.

## Use the API

`cinder serve` exposes OpenAI Chat Completions (`/v1/chat/completions`), Completions (`/v1/completions`), Embeddings (`/v1/embeddings`), Responses (`/v1/responses`), Models (`/v1/models`), and Anthropic Messages (`/v1/messages`), plus `/health`, `/v1/status`, and Prometheus `/metrics`.

```sh
curl http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Explain Thunderbolt 5 in one sentence."}]
  }'
```

Point any OpenAI- or Anthropic-compatible client or coding agent at `http://127.0.0.1:18080`. The server supports streaming, `<think>` reasoning extraction, continuous batching (up to 16 slots), paged quantized KV cache with Copy-on-Write prefix sharing, and grammar-constrained tool calling and JSON Schema structured outputs.

The server listens on localhost without authentication by default. For LAN access, set `CINDER_API_KEY` (or `--api-key`) and configure `--cors-origin` as needed. See [docs/SERVER.md](docs/SERVER.md) for endpoints, auth/CORS, schema limits, and `llama-swap` configuration.

## Dual-GPU and AMD R9700 eGPU

```text
  cinder serve / infer / chat / scope
        │                          │
        ▼ Metal 4 MSL              ▼ HIP 7 (gfx1201 HSACO)
  Apple Silicon GPU  ◀── zero-copy DART slab ring ──▶  cinderd (userspace amdgpu + amdkfd)
                                                               │ Unix socket (SCM_RIGHTS)
                                                       TinyGPU.app (stock Apple-signed .dext, SIP on)
                                                               │ PCIe over Thunderbolt 5
                                                       AMD Radeon AI PRO R9700 (32 GB GDDR6)
```

In Metal-only mode (`--mode single-metal`), Cinder talks directly to Metal and does not need `cinderd` or `TinyGPU.app`. With an AMD R9700 attached over Thunderbolt 5, `cinderd` runs upstream Linux `amdgpu` and `amdkfd` in userspace and shares `16 KiB`-aligned `MAP_SHARED` DART slabs directly with Metal (`MTLBuffer`) without host staging copies.

> **Current eGPU compatibility:** Metal-only inference works on any Apple Silicon Mac. Heterogeneous dual-GPU inference (split execution across combined memory, disaggregated prefill/decode, and speculative decoding) is supported with an **AMD Radeon AI PRO R9700 (`gfx1201`)** paired with an Apple Silicon Mac. Single-GPU NVIDIA CUDA inference (`--mode single-cuda`) is also supported on an **NVIDIA GeForce RTX 3090 (`sm_86`)** over Thunderbolt 5 via `cinderd --backend cuda` (`libtinynv`, see [docs/HARDWARE.md](docs/HARDWARE.md)). Broader AMD RDNA and NVIDIA GPU support is planned.

```sh
cinder runtime install tinygpu  # Download & verify Apple-signed TinyGPU.app (SHA-256 + TeamIdentifier)
cinder doctor                   # Verify SIP, TinyGPU.app, R9700 PCIe/TB5, cinderd, and install prefix
cinder daemon                   # Run cinderd in foreground (or `cinder service install` for login startup)
cinder status                   # Live temps, power cap, fan RPM, clocks, VRAM/GTT, and active clients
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
| `speculative` | Metal + R9700 | Zero-replay drafting with an external drafter or native MTP head |
| `single-cpu` | CPU | Reference parity checks and headless testing |

```sh
# MoE expert-split: Apple Silicon trunk + R9700 routed experts
cinder serve owner/moe-model --mode expert-split --first-gpu metal --second-gpu hip

# Native MTP speculative decoding across both GPUs
cinder serve owner/model-with-mtp --mode speculative --draft-mode mtp \
  --draft-gpu hip --target-gpu metal --draft-tokens 2
```

Cinder also runs optional compatibility runtimes over `cinderd` — native macOS **HIP 7** (`cinder hipcc` + `libamdhip64.dylib`), **Mesa RADV Vulkan** (`llama.cpp` Vulkan), **HSA**, and **ROCm `loom-serve`** — managed via `cinder runtime` and `cinder exec` ([docs/CLI.md](docs/CLI.md)).

> **Hardware & OverDrive safety:** Never kill the `TinyGPU.app` DriverKit `.dext` process directly (`IOPCIFamily` panic risk); restarting `cinderd` is safe. `cinderd` enables SMU OverDrive fan/acoustic control by default (pass `--no-overdrive` to disable). Raising power caps with `cinder power set <W> --allow-over-default` or lowering fan curves increases heat and PSU draw — check your enclosure's PSU rating and monitor temps with `cinder status`. See [docs/HARDWARE.md](docs/HARDWARE.md).

## Models and formats

### Supported model families

| Family | Examples & features |
| --- | --- |
| **Llama** | Llama 2 / 3 / 3.x dense models |
| **Qwen 2 / 2.5 / 3** | Dense Qwen2, Qwen2.5, and Qwen3 models |
| **Qwen 3.5 / 3.6** | Hybrid Gated DeltaNet + Full Attention, MoE, embedded MTP |
| **Qwen 4** | mHC, QSA, PLE, MoE, standalone or embedded MTP |
| **DeepSeek / GLM-4.7 / Kimi-K2** | DeepSeek-V2/V3/R1, GLM-4.7-Flash, Kimi-K2 (MLA latent KV, absorbed decode, MTP) |
| **GLM-5.3-Flash** | 4-stream mHC, KDA + DeepSeek Sparse Attention, MoE, MTP |
| **Inkling 2 Mini** | Looped transformer (depth residuals, SiTU MoE) |

### Weight formats

All formats load natively across CPU, Metal 4, R9700 HIP 7, and RTX 3090 CUDA with no boot-time repacking:

| Format | Details |
| --- | --- |
| **GGUF** | Single- and multi-shard (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`–`Q6_K`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, plus Inkling 2 `NVFP4`) |
| **MLX Safetensors** | Native 3-plane 4-bit and 8-bit affine (`group_size` 32 / 64 / 128) |
| **FP8 Safetensors** | Hugging Face `fp8` E4M3FN (2D block-scaled `weight_scale_inv`, per-channel, per-tensor) |
| **Compressed-Tensors** | `compressed-tensors` FP8 and NVFP4 safetensors |
| **FP4 Safetensors** | Native 4-bit floating-point safetensors (ModelOpt/HF NVFP4 and OCP MXFP4) |
| **EXL3 Safetensors** | ExLlamaV3 (`3inst`, `mcg`, `mul1` codebooks; integer `1..8` bpw and half-bit rates) |

## Settings

Common `cinder serve` options (run `cinder serve --help` or see [docs/SERVER.md](docs/SERVER.md) for the full set):

| Option | Default | Purpose |
| --- | --- | --- |
| `--mode <mode>` | `single-metal` | Execution mode (`single-metal`, `single-hip`, `single-cuda`, `layer-split`, `expert-split`, `prefill-decode`, `speculative`, `single-cpu`) |
| `--context-len <N>` | `4096` | KV cache context window per sequence |
| `--kv-type <fmt>` | `f16` | Paged KV cache format (`f16`, `q8_0`, `q4_0`); override K/V individually with `--kv-type-k` / `--kv-type-v` |
| `--kv-pool-tokens <N>` | `0` (auto) | Paged KV pool capacity per backend in tokens |
| `--max-batch-size <N>` | `4` | Concurrent batch slots (`1..16`; `1` for `prefill-decode`) |
| `--prefix-cache-mb <M>` | `4096` | Host-RAM prefix cache cap in MiB (`--prefix-cache-slots 0` disables) |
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

- [Server & HTTP API](docs/SERVER.md) — endpoints, auth/CORS, tool calling, JSON Schema subset, and `llama-swap` configuration.
- [CLI, multi-GPU & runtimes](docs/CLI.md) — `cinder` commands, kernel tuning, `cinder gpu` scheduling, `cinder power`, `launchd` services, and optional runtimes (`hip`, `radv`, `hsa`, `loom-serve`).
- [Hardware & transport](docs/HARDWARE.md) — Thunderbolt 5 limits, AMD R9700 and NVIDIA RTX 3090 profiles, OverDrive safety, dock notes, and `TinyGPU.app` transport.
- [Cinder Scope](docs/SCOPE.md) — `/scope/api/*` reference, CLI, offline fitting/calibration jobs, and security invariants.
- [Architecture](docs/DESIGN.md) · [AMDF / HIP 7](docs/DESIGN_AMDF.md) · [ADRs](docs/adr/) — internal design of `cinderd`, Cinder Wire v2, Metal ↔ R9700 fabric, dual-GPU engine, and weight-format encapsulation.
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md) · [AGENTS.md](AGENTS.md) · [CONTEXT.md](CONTEXT.md) — building from source, tests, coding-agent conventions, and disclosure policy.

## License

Cinder's original source code is [MIT-licensed](LICENSE). Prebuilt distributions and built components incorporate upstream open-source and redistributable components (`GPL-2.0-only`, `Apache-2.0 WITH LLVM-exception`, `NCSA`, `MIT`, and `LICENSE.amdgpu`); see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and [`LICENSES/`](LICENSES/). Model weights keep their own licenses.

Built on [mac_linuxgpu](https://github.com/lemonade-sdk/mac_linuxgpu), [macuda](https://github.com/Davinchy/macuda) (`libtinynv`), stock Apple-signed [TinyGPU.app](https://github.com/tinygrad/tinygpu_releases), [ROCm/hrx-system](https://github.com/ROCm/hrx-system), ROCm Device Libs, upstream Linux `amdgpu`/`amdkfd`, Mesa RADV, and `llama.cpp`.
