# ADR 0006: Layered Domain Library Layout, CMake Build Architecture & Complexity Ratchet

Status: accepted

## Context

Cinder has grown past 650k LOC across a heterogeneous Apple Silicon Metal 4, AMD Radeon AI PRO R9700 (`1002:7551`, `gfx1201`) HIP 7, NVIDIA CUDA, multimodal (Vision, Audio-VLM, STT, TTS, Inkling2), mechanistic interpretability (`Scope`), HTTP/SSE server, CLI, and Rust TUI stack.

While ADRs 0002–0005 established logical seams for weight formats, shared GPU runtimes, zero-GPU memory geometry, and HTTP/option schemas, the physical source tree remained flat (`301` files directly under `engine/`, `66` kernels directly under `engine/kernels/`, `199` tests directly under `tests/`), individual translation units grew to `7k–21k` LOC, and the build system accumulated a `3,400+` line GNU Make 3.81 `Makefile` with duplicated Release/ASan object lists and manual framework propagation.

This ADR defines the binding target repository layout, acyclic static-library dependency graph, header visibility rules, CMake + Ninja build architecture, and mechanical complexity ratchet.

---

## Contract Invariants (Non-Negotiable)

### 1. Layered Acyclic Static-Library DAG (`src/` + `kernels/` + `apps/` + `tui/`)
Every top-level directory under `src/` maps to a CMake `STATIC` library (or sibling backend/modality family) arranged in a strictly acyclic layer hierarchy:
- **L0 `src/base/` (`cinder_base`):** Zero-GPU utilities, JSON, logging, sockets, HTTP transport/multipart, artifact paths, pure PCM/WAV codec (`audio_encode_pcm`), Ollama protocol helpers, power/watchdog helpers (`if(APPLE)`-guarded IOKit).
- **L1 `src/core/` (`cinder_core`):** Pure model/engine/modality/KV/spec/ISQ/LoRA/calibration/scope configuration types, option schema, RoPE math, snapshot disk codec, model-family metadata descriptors.
- **L2 `src/quant/` (`cinder_quant`), `src/formats/` (`cinder_formats`), `src/text/` (`cinder_text`):** Zero-GPU CPU dequantization/encoders (ADR 0002), GGUF/Safetensors/HF config/FITQ/LoRA/encoder-model/ModelStore loaders (ADR 0002), tokenizer/encoder-tokenizer/Jinja/grammar/tool-call/sampling. Dependency order: `core -> quant -> formats -> text`.
- **L3 `src/fit/` (`cinder_fit`):** Zero-GPU memory geometry, placement planner, calibration math, HeadScreen index, load-time ISQ decorator/resolver, CLI option binding (ADR 0004/0005).
- **L4 `src/backend/{common,cpu,metal,hip}/`:** Shared backend interface/state/KV pool/MoE cache and backend implementations (`cinder_backend_{common,cpu,metal,hip}`, ADR 0003).
- **L5 `src/modalities/{vision,audio,stt,tts,inkling2}/`:** Vertical multimodal libraries.
- **L6 `src/runtime/` (`cinder_runtime`):** Scheduler, prefix/KV caches, speculative drafting, calibration probes, session bootstrap.
- **L3S `src/scope/store/` (`cinder_scope_store`):** Zero-GPU Scope SQLite persistence, safetensors lens/vector artifact I/O, and steering vector math shared by `cinder_cli`, `cinder_runtime`, and `cinder_scope` (allowed deps: `L0`–`L3` only; never GPU headers or non-`store` `src/scope/`).
- **L7 `src/scope/` (`cinder_scope`), `src/server/` (`cinder_server`), `src/cli/` (`cinder_cli`):** Mechanistic interpretability engine/server, OpenAI/Anthropic/Ollama/Responses/Audio HTTP server, and zero-GPU CLI/router/MCP library (`src/cli/` and `src/runtime/` may include `scope/store/*` only, never non-`store` `src/scope/*`).
- **L8 `apps/{cinder,cinder-infer,cinder-serve}/` + `tui/`:** Thin executable entrypoints and the Rust TUI workspace.
- **GPU Shaders (`kernels/{shared,metal,metal4,hip}/`):** Organized by target backend and functional category (`core/`, `attn/`, `quant/`, `models/`, `modalities/`) with thin umbrella TUs (`metal_ops.metal`, `metal4_ops.metal`, `r9700_ops.hip`) preserving single-TU `.metallib` / `.hsaco` / `.cubin` compilation.
- **Narrow Public ABI (`include/cinder/`):** Reserved strictly for stable external consumer headers; internal engine headers never reside under `include/`.
- **Mirrored Test Tree (`tests/`):** Organized into `tests/{harness,unit,backend,runtime,modalities,server,scope,cli,fuzz}/` mirroring the `src/` layer taxonomy (`#include "harness/<file>.h"` for shared test fixtures and mock GPU drivers).

### 2. Zero-GPU Compile-Time Isolation
Libraries `L0`–`L3` (`base`, `core`, `quant`, `formats`, `text`, `fit`), `scope/store`, and `cli` MUST NOT receive Metal, HIP, CUDA, Objective-C++, or `<macrdna/...>` include paths or link dependencies. Zero-GPU fuzz targets compile on Linux without macOS stubs.

### 3. Subsystem-Qualified `#include`s & Private `internal/` Headers
- Internal C++ headers are included relative to `src/` (e.g., `#include "formats/model_store.h"`, `#include "backend/common/backend.h"`). Subdirectory `-I` search paths are forbidden.
- Kernel shaders compile with `-I<repo>/kernels` and use matching relative includes (`#include "shared/metal_params.h"`).
- Private headers shared across split compilation units of a subsystem live under `<subsys>/internal/` and MUST NOT be included by any other subsystem.

### 4. Whole-Trunk Monolith Decomposition (ADR 0003 Lockstep)
Splitting `backend_{hip,metal,cpu}`, `scheduler_exec`, and `server` MUST use private `internal/*_impl.h` class headers and out-of-line compilation units rather than per-op virtual dispatch.

### 5. Per-File LOC Ceiling & Monotonic Legacy Ratchet
- Every new source, header, kernel, or test file under `include/`, `src/`, `kernels/`, `apps/`, and `tests/` MUST remain `<= 800` LOC.
- Legacy files exceeding `800` LOC are tracked in `tools/loc_budget.json`. Recorded ceilings may only decrease; increasing a budgeted file above its ceiling fails CI.
- **Ongoing improvement discipline:** With the initial layered migration and major monolith decomposition complete, remaining entries in `tools/loc_budget.json` are burned down opportunistically as an ongoing improvement rather than blocking feature work. When modifying a budgeted file, tighten its ceiling (or remove the entry once split `<= 800` LOC) so `python3 tools/check_architecture.py --check-budget-tight` stays clean.
- Re-introducing a legacy top-level `engine/` directory fails CI.

### 6. CMake + Ninja Build System with Thin `Makefile` Shim
CMake + Ninja (`CMakeLists.txt`, `CMakePresets.json`, `cmake/*.cmake`) is the canonical build graph providing per-subsystem static libraries, `compile_commands.json`, and labeled CTest execution (`cpu`, `metal`, `hip`, `dual`, `contract`). A thin top-level `Makefile` shim preserves standard developer and CI commands (`make`, `make test-asan`, `make check-*-seams`, `make check-architecture`, `make install`, `make dist`).

---

## Automated Enforcement

`tools/check_architecture.py` (`make check-architecture`, invoked automatically by `make test-asan` and lint CI) mechanically verifies:
1. Per-file `<= 800` LOC ceiling on unbudgeted files and non-increasing compliance with `tools/loc_budget.json`.
2. Acyclic layer DAG, absence of a legacy top-level `engine/` directory, and zero external includes of `*/internal/*` across `src/`.
3. Zero-GPU include isolation across `src/{base,core,quant,formats,text,fit,cli}/` and `src/scope/store/`.
4. Root `AGENTS.md` size `<= 16 KiB`, `CLAUDE.md` `@AGENTS.md` import, and valid relative repo links in `AGENTS.md` and `docs/adr/*.md`.

Any intentional change to these invariants MUST update this ADR and `tools/check_architecture.py` in the same PR.
