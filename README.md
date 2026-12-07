# Cinder

**Local LLM inference for Apple Silicon and Thunderbolt 5 AMD eGPUs on macOS — with SIP enabled.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/trozzelle/cinder/actions/workflows/ci.yml/badge.svg)](https://github.com/trozzelle/cinder/actions/workflows/ci.yml)
![Platform: macOS 15+ Apple Silicon](https://img.shields.io/badge/platform-macOS%2015%2B%20%7C%20Apple%20Silicon-black.svg)
![SIP: Enabled](https://img.shields.io/badge/SIP-enabled-brightgreen.svg)

[Quick Start](#quick-start) · [Installation](#installation) · [Dual-GPU & eGPU](#dual-gpu-and-amd-r9700-egpu) · [Models & Formats](#supported-models-and-formats) · [HTTP API](#http-api) · [Documentation](#documentation)

---

Cinder is a native C++20/Metal/HIP inference engine and zero-SIP userspace AMD RDNA 4 runtime for macOS.

- **Apple Silicon out of the box:** Run models locally on any Apple Silicon Mac via Metal 4 with no eGPU, Python runtime, or extra drivers.
- **AMD R9700 over Thunderbolt 5 with SIP enabled:** Host upstream Linux `amdgpu` and `amdkfd` in a persistent userspace daemon (`cinderd`) over stock Apple-signed `TinyGPU.app`.
- **Heterogeneous dual-GPU execution:** Split models across Apple Silicon and an AMD R9700 over zero-copy shared memory (`layer-split`, `expert-split`, `prefill-decode`, or cross-GPU speculative decoding).
- **Drop-in HTTP APIs & interpretability:** OpenAI and Anthropic endpoints with continuous batching, paged quantized KV cache, grammar-constrained tool calling and JSON Schema outputs, plus built-in mechanistic interpretability ([Cinder Scope](docs/SCOPE.md)).

## Quick Start

Install Cinder (see [Installation](#installation)), then pull a model and chat or serve:

```sh
# Pull an MLX, GGUF, FP8, NVFP4, or EXL3 model from Hugging Face
cinder pull mlx-community/Qwen3-8B-4bit

# Interactive streaming chat
cinder chat mlx-community/Qwen3-8B-4bit

# Start an OpenAI- and Anthropic-compatible API server on http://127.0.0.1:18080
cinder serve mlx-community/Qwen3-8B-4bit
```

Query the server with any OpenAI or Anthropic client, or with `curl`:

```sh
curl http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Explain Thunderbolt 5 in two sentences."}]
  }'
```

To pull a specific GGUF quantization from a repository instead of safetensors:

```sh
cinder pull owner/model-gguf --file Q4_K_M
```

## Installation

Requires an Apple Silicon Mac running **macOS 15.0+** with **SIP enabled**.

### Prebuilt Release

Download a release archive and `SHA256SUMS` from [GitHub Releases](https://github.com/trozzelle/cinder/releases):

```sh
VERSION="0.1.0"
curl -fSLO "https://github.com/trozzelle/cinder/releases/download/v${VERSION}/cinder-${VERSION}-macos-arm64.tar.gz"
curl -fSLO "https://github.com/trozzelle/cinder/releases/download/v${VERSION}/SHA256SUMS"
shasum -a 256 -c SHA256SUMS --ignore-missing

mkdir -p ~/.local/cinder ~/.local/bin
tar -xzf "cinder-${VERSION}-macos-arm64.tar.gz" --strip-components=1 -C ~/.local/cinder
ln -sf ~/.local/cinder/bin/cinder ~/.local/bin/cinder
```

> Release archives are ad-hoc signed rather than notarized with a Developer ID certificate. Downloading via `curl` or Homebrew does not attach a quarantine attribute; if you download via a web browser, clear quarantine with `xattr -dr com.apple.quarantine ~/.local/cinder`. Metal-only inference works immediately; R9700 eGPU modes require unmodified Apple-signed `TinyGPU.app` in `/Applications/TinyGPU.app` (verified by `cinder doctor`).

### Homebrew

```sh
curl -fSLO "https://github.com/trozzelle/cinder/releases/download/v0.1.0/cinder.rb"
brew install --formula ./cinder.rb
```

### Build from Source

```sh
./install.sh                     # Core + Metal 4 + R9700 HIP 7 (auto-installs prerequisites)
./install.sh --no-hip --no-deps  # Metal-only build (no eGPU, HIP toolchain, or TinyGPU.app)
./install.sh --dry-run           # Preview prerequisites and planned steps
```

`./install.sh` installs missing prerequisites (Xcode Command Line Tools, Homebrew formulas, and unmodified Apple-signed `TinyGPU.app` verified by pinned SHA-256 and `TeamIdentifier=9YG3G8543N`), stages a relocatable prefix under `~/.local/cinder`, and checks Mach-O load paths with `otool -L`.

## How It Works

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

In Metal-only mode (`--mode single-metal`), Cinder talks directly to Metal and does not require `cinderd` or `TinyGPU.app`. When an AMD R9700 is attached over Thunderbolt 5, `cinderd` manages the GPU in userspace and exposes `16 KiB`-aligned `MAP_SHARED` DART slabs that both Metal (`MTLBuffer`) and the R9700 access without host staging copies.

## Dual-GPU and AMD R9700 eGPU

Start `cinderd` and check hardware status:

```sh
cinder doctor     # Verify SIP, TinyGPU.app, R9700 PCIe/TB5, cinderd, and install prefix
cinder daemon     # Run cinderd in foreground (or `cinder service install` for login startup)
cinder status     # Live temps, power cap, fan RPM, clocks, VRAM/GTT, and active clients
```

Select single-GPU or dual-GPU execution with `--mode`:

| Mode | Devices | Use case |
| --- | --- | --- |
| `single-metal` | Apple Silicon | Default on any Mac; no eGPU required |
| `single-hip` | AMD R9700 | Models fitting in 32 GB GDDR6 with HIP Graph decode |
| `layer-split` | Metal + R9700 | Models larger than one GPU's memory (auto VRAM-aware split) |
| `expert-split` | Metal + R9700 | MoE models with shared trunk on Metal and routed experts on R9700 |
| `prefill-decode` | Metal + R9700 | Disaggregated prompt prefill and token decode across both GPUs |
| `speculative` | Metal + R9700 | Zero-replay drafting with an external drafter or native MTP head |
| `single-cpu` | CPU | Reference parity checks and headless testing |

```sh
# Split an MoE model across Apple Silicon and R9700
cinder serve owner/moe-model --mode expert-split --first-gpu metal --second-gpu hip

# Native MTP speculative decoding across both GPUs
cinder serve owner/model-with-mtp --mode speculative --draft-mode mtp \
  --draft-gpu hip --target-gpu metal --draft-tokens 2
```

Cinder also runs optional compatibility runtimes over `cinderd` — native macOS **HIP 7** (`cinder hipcc` + `libamdhip64.dylib`), **Mesa RADV Vulkan** (`llama.cpp` Vulkan), **HSA**, and **ROCm `loom-serve`** — managed with `cinder runtime` and `cinder exec`. See [docs/CLI.md](docs/CLI.md).

> **Hardware & OverDrive safety:** Never kill the `TinyGPU.app` DriverKit `.dext` process directly (`IOPCIFamily` panic risk); restarting `cinderd` is safe. `cinderd` enables SMU OverDrive fan/acoustic control by default (pass `--no-overdrive` to disable). Raising power caps with `cinder power set <W> --allow-over-default` or lowering fan curves increases heat and PSU draw — check your enclosure's PSU rating and watch temps with `cinder status`. See [docs/HARDWARE.md](docs/HARDWARE.md).

## Supported Models and Formats

### Model Architectures

| Family | Models & capabilities |
| --- | --- |
| `llama` | Llama 2 / 3 / 3.x dense models |
| `qwen2`, `qwen3` | Qwen2, Qwen2.5, Qwen3 dense models |
| `qwen35`, `qwen35moe` | Hybrid Gated DeltaNet + Full Attention, MoE, embedded MTP |
| `qwen4exp` | mHC, QSA, PLE, MoE, standalone or embedded MTP |
| `deepseek2` | DeepSeek-V2/V3/R1, GLM-4.7-Flash, Kimi-K2 (MLA latent KV, absorbed decode, MTP) |
| `glm5_next` | GLM-5.3-Flash (4-stream mHC, KDA + DeepSeek Sparse Attention, MoE, MTP) |
| `inkling2_loop` | Inkling 2 Mini looped transformer (depth residuals, SiTU MoE) |

### Weight Formats

All formats load natively across CPU, Metal 4, and R9700 HIP 7 with no boot-time repacking:

| Format | Details |
| --- | --- |
| **GGUF** | Single- and multi-shard (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`–`Q6_K`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, plus Inkling 2 `NVFP4`) |
| **MLX Safetensors** | Native 3-plane 4-bit and 8-bit affine (`group_size` 32 / 64 / 128) |
| **FP8 Safetensors** | Hugging Face `fp8` E4M3FN (2D block-scaled `weight_scale_inv`, per-channel, per-tensor) |
| **Compressed-Tensors** | `compressed-tensors` FP8 and NVFP4 safetensors |
| **FP4 Safetensors** | Native 4-bit floating-point safetensors (ModelOpt/HF NVFP4 and OCP MXFP4) |
| **EXL3 Safetensors** | ExLlamaV3 (`3inst`, `mcg`, `mul1` codebooks; integer `1..8` bpw and half-bit rates) |

## HTTP API

`cinder serve` listens on `127.0.0.1:18080` by default and exposes:

- **OpenAI:** `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, `/v1/models`
- **Anthropic:** `/v1/messages`
- **Operations:** `/health`, `/v1/status`, Prometheus `/metrics`

Server features include continuous batching (up to 16 slots) with chunked prefill, paged KV cache (`f16` / `q8_0` / `q4_0`) with Copy-on-Write prefix sharing and host-RAM prefix cache, grammar-constrained tool calling and JSON Schema structured outputs, `<think>` reasoning extraction, constant-time API key authentication (`$CINDER_API_KEY` / `--api-key`), and loopback-only CORS defaults (`--cors-origin`). See [docs/SERVER.md](docs/SERVER.md) for endpoint details, schema limits, and `llama-swap` configuration.

## Mechanistic Interpretability (Cinder Scope)

Cinder ships with native, zero-Python live interpretability and activation steering:

```sh
cinder scope status                                       # Inspect Scope server & models
cinder scope jlens learn --windows 12 --wait              # Fit a Jacobian lens (Accelerate FP64)
cinder scope concept learn concise "Be direct." --wait    # Learn & calibrate a steering vector
```

Supports live token telemetry (`X-Scope-Trace`), logit-lens and J-lens decoding, MoE expert routing analytics, multi-clause residual steering (`X-Scope-Steer`), and single-token causal edits (`X-Scope-Edit`) over a strictly loopback-only `/scope/api/*` API. See [docs/SCOPE.md](docs/SCOPE.md).

## CLI Overview

| Command | Purpose |
| --- | --- |
| `cinder pull` / `models` | Download models from Hugging Face and manage the local cache |
| `cinder chat` / `infer` / `serve` | Interactive chat, single-shot CLI inference, and HTTP/SSE server |
| `cinder scope` | Interpretability traces, expert grids, J-lens, concept learning, and jobs |
| `cinder daemon` / `status` / `doctor` | Run `cinderd`, monitor live GPU sensors, and check environment health |
| `cinder power` / `gpu` | Tune R9700 power/fan limits and schedule concurrent Metal & R9700 jobs |
| `cinder service` / `logs` | Manage `launchd` background agents and inspect logs |
| `cinder runtime` / `exec` / `hipcc` | Manage optional GPU runtimes, run external GPU apps, and compile `gfx1201` HSACO |

Run `cinder <command> --help` or see [docs/CLI.md](docs/CLI.md) for full usage.

## Documentation

- [docs/SERVER.md](docs/SERVER.md) — HTTP/SSE API reference, auth/CORS, tool calling, structured outputs, and `llama-swap` configuration.
- [docs/CLI.md](docs/CLI.md) — Multi-GPU tuning, `cinder gpu` scheduler, `cinder power`, `launchd` services, and compatibility runtimes (`hip`, `radv`, `hsa`, `loom-serve`).
- [docs/HARDWARE.md](docs/HARDWARE.md) — Apple Silicon Thunderbolt 5 limits, R9700 profile, OverDrive safety, dock notes, and `TinyGPU.app` transport.
- [docs/SCOPE.md](docs/SCOPE.md) — Cinder Scope API, CLI, offline fitting/calibration jobs, and security invariants.
- [docs/DESIGN.md](docs/DESIGN.md), [docs/DESIGN_AMDF.md](docs/DESIGN_AMDF.md) & [docs/adr/](docs/adr/) — Architecture of `cinderd`, Cinder Wire v2, Metal ↔ R9700 fabric, dual-GPU engine, `libamdf`/`libhrx`, and ADRs.
- [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md) · [AGENTS.md](AGENTS.md) · [CONTEXT.md](CONTEXT.md)

## Building from Source (Development)

```sh
make cli engine serve            # Core CLI, inference engine, and server (no eGPU required)
make lib-cinder && make cinderd  # Userspace AMD GPU daemon
make test-asan-cpu               # Format seam checks + headless ASan/UBSan suite (matches CI)
make test-cinder-install         # Relocatable prefix staging, otool -L, and dist archive checks
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full build/test matrix and contributor guidelines.

## License

Cinder's original source code is licensed under the [MIT License](LICENSE). Prebuilt distributions and built components incorporate upstream open-source and redistributable components (`GPL-2.0-only`, `Apache-2.0 WITH LLVM-exception`, `NCSA`, `MIT`, and `LICENSE.amdgpu`); see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and [`LICENSES/`](LICENSES/).

## Acknowledgments

Built on [mac_linuxgpu](https://github.com/lemonade-sdk/mac_linuxgpu), stock Apple-signed [TinyGPU.app](https://github.com/tinygrad/tinygpu_releases), [ROCm/hrx-system](https://github.com/ROCm/hrx-system), ROCm Device Libs, upstream Linux `amdgpu`/`amdkfd`, Mesa RADV, and `llama.cpp`.
