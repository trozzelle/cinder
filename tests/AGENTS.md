# AGENTS.md — Test Suites & Verification (`tests/`)

All C++20/Objective-C++ unit, integration, mock-driver, Metal 4, fuzz, and architecture-guard tests are organized in a mirrored tree under `tests/`, registered in `tests/CMakeLists.txt`, and executed via CTest presets (`CMakePresets.json`).

## Directory Layout (ADR 0006)

- `tests/harness/` — Shared synthetic model builders (`mini_gguf.h`, `test_fixtures.h`, `inkling2_synth.h`, `scripted_qwen3_synth.h`, `fitq_test_helpers.h`) and mock HIP/CUDA driver libraries (`mock_hip.{h,c}`, `mock_cuda.h`, `test_mock_cuda.cpp`); included as `#include "harness/<file>.h"`.
- `tests/unit/{base,quant,formats,text,fit,tools}/` — Zero-GPU unit tests mirroring `src/` L0–L3 plus Python tool tests.
- `tests/backend/{cpu,metal,hip,contracts}/` — Backend suites and byte-exact kernel contract gates.
- `tests/runtime/`, `tests/modalities/{vision,audio,stt,tts,inkling2}/`, `tests/server/`, `tests/scope/`, `tests/cli/` — Subsystem integration suites.
- `tests/fuzz/` — Zero-GPU libFuzzer harnesses (L0–L3/CLI only).

## CTest Labels & Hardware Routing

| CTest Label / Preset | Hardware Required | Command |
|---|---|---|
| `cpu` (`ctest --preset asan-cpu`) | None (offline CI) | `ctest --preset asan-cpu -j"$(sysctl -n hw.ncpu)" --output-on-failure` |
| `guard` | None (fast `<20s`) | `ctest --test-dir build/cmake-asan -L guard --output-on-failure` |
| `metal` (`ctest --preset asan-metal`) | Apple Silicon Metal 4 | `macrdna gpu run --device metal -- ctest --preset asan-metal --output-on-failure` |
| `metal_extra` (`test_engine_{mlx,batch}_metal`) | Apple Silicon Metal 4 | `macrdna gpu run --device metal -- ctest --test-dir build/cmake-release -L metal_extra --output-on-failure` |
| `hip` (`test_engine_*_hip`) | Attached R9700 (`gfx1201`) | `macrdna gpu run --device r9700 -- ctest --test-dir build/cmake-release -L hip --output-on-failure` |
| `fuzz` (`ctest --preset fuzz`) | None (Linux/macOS zero-GPU) | `make fuzz FUZZ_SECONDS=10` |
| `kernel_gate` / `contract` | Apple Silicon Metal 4 | `macrdna gpu run --device metal -- make exact-gate` |

## Discipline & Constraints

1. **Active `assert(...)` in All Configurations:**
   - Cinder strips `-DNDEBUG` in `Release`/`RelWithDebInfo` (`cmake/CinderOptions.cmake`); tests may rely on `assert(...)` remaining active under `-Wall -Wextra -Werror`.
2. **Evidence Over Claims:**
   - Offline mock HIP/CUDA suites (`test_engine_hip_mock`, `test_engine_cuda_mock`, `test_device_runtimes`) verify host dispatch logic only; never report mock runs as live R9700 hardware verification.
   - Always route live Metal/R9700 runs through `macrdna gpu run --device <metal|r9700|both>`.
3. **Zero-GPU Fuzz Targets (`tests/fuzz/`):**
   - Fuzz targets link only zero-GPU L0–L3/CLI sources (`-Isrc` only, zero `kernels/`, zero Apple frameworks) so Ubuntu 24.04 libFuzzer CI builds cleanly.
4. **LOC Ceiling:**
   - New test files MUST stay `<= 800` LOC (`tools/check_architecture.py`); legacy large tests in `tools/loc_budget.json` may only shrink.
