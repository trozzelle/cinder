# Cinder Stage 2b.2 Implementation Plan

**Spec:** `docs/superpowers/specs/2026-11-30-stage2b2-moe-qwen4exp-spec-design.md`  
**Branch:** `feat/stage2b2-moe-qwen4exp-spec`

## Execution Waves & Strict File Ownership

### Wave 0 — Shared Public Headers (Coordinator)
- Update `engine/model_config.h`: add `ArchKind::Qwen35Moe`, `ArchKind::Qwen4Exp`, `GgmlType::Q5_0`, `GgmlType::FP8_E4M3` (plus `Q4_0` enabled), `ExpertSlice`, `MoeRouteHeader`, MoE / `mHC` / `QSA` / `PLE` / `MTP` fields in `ModelConfig`.
- Update `engine/gguf.h`: multi-shard `ShardMapping` vector inside `GgufFile`, `is_multi_shard()`, `shard_count()`.
- Update `engine/backend.h`: backwards-compatible `ExpertSlice` on `load_model`, `set_ple_tokens`, `set_recurrent_history_mode`, `commit_recurrent_slot`, `run_moe_experts_from_shared`, `run_layer_split_moe_begin/finish`, `export_mtp_hidden`, `run_mtp_step`.
- Update `engine/scheduler.h`: `ExecMode::ExpertSplit`, `DraftMode { External, Mtp }`, `expert_ratio`, `hip_vram_budget_gb`, `draft_mode` in `EngineOptions`, `expert_split_skip_layers` / `expert_split_active_layers` in `RunStats`.
- Gate: `c++ -std=c++20 -Wall -Wextra -Werror -Isrc -Iengine -x c++ -fsyntax-only` on all 5 headers → commit Wave 0.

### Wave 1 — Core Engine & Metal 4 (3 Parallel Subagents, Disjoint Ownership)
- **Workstream 1A (`GGUF & Multi-Shard Engineer`):**
  - Owns: `engine/gguf.cpp`, `tests/test_engine_gguf.cpp`
  - Multi-shard GGUF (`split.count` / `-00001-of-0000N.gguf`), `Q4_0` / `Q5_0` / `FP8_E4M3` (+ `Q3_K` / `IQ4_XS` if needed) support, `qwen35moe` & `qwen4exp` (`mHC`, `QSA`, `PLE`, `MTP`) config parsing & validation, expanded unit + ASan/UBSan tests.
- **Workstream 1B (`CPU Reference & Scheduler Engineer`):**
  - Owns: `engine/backend_cpu.cpp`, `engine/scheduler.cpp`, `engine/main.cpp`
  - Exact FP32 reference for `Q4_0`/`Q5_0`/`FP8_E4M3`, `MoE` (routed top-K + gated shared expert + `ExpertSlice`), `mHC` (`hc_mix`/`hc_combine`/`hc_head`), `QSA` (key-pool + top-K sparse attention), `PLE` (n-gram hash + dilated causal conv1d), `MTP`, and `K + 1` per-token recurrent history ring.
  - `DualGpuEngine`: `ExecMode::ExpertSplit` (overlapped dual-GPU execution + zero-skip fast path), VRAM-aware asymmetric `layer-split` (with `hc_mult` hidden width), **zero-replay `Speculative`** (`commit_recurrent_slot` eliminating target/drafter replay), and `--draft-mode mtp`.
  - CLI flags in `engine/main.cpp` (`--mode expert-split`, `--expert-ratio`, `--hip-vram-budget-gb`, `--draft-mode external|mtp`).
- **Workstream 1C (`Metal 4 Kernel & Backend Engineer`):**
  - Owns: `engine/kernels/metal_ops.metal`, `engine/backend_metal.mm`
  - Vectorized `uint32_t` / `float4` quantized matmul kernels (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `Q5_0`), fused MoE kernels (`moe_router_topk`, `moe_gate_up_swiglu`, `moe_down_weighted_reduce`), register-stationary multi-token DeltaNet + per-token history ring, `mHC` + `QSA` + `PLE` + `MTP` kernels, and `backend_metal.mm` wiring.

### Wave 1 Gate (Coordinator)
- Batch-review Wave 1A/1B/1C, extend `tests/test_engine_parity.cpp` with synthetic `qwen35moe`, `qwen4exp`, `Q4_0`/`Q5_0`/`FP8_E4M3`, `ExpertSplit`, and zero-replay `Speculative` tests.
- Run `make -j8 engine test-engine-gguf test-engine-parity test-asan` until 100% PASS → commit Wave 1.

### Wave 2 — R9700 `gfx1201` HIP 7 Backend & Live Hardware Gate
- **Workstream 2D (`R9700 HIP 7 Kernel & Backend Engineer`):**
  - Owns: `engine/kernels/r9700_ops.hip`, `engine/backend_hip.cpp`
  - Mirror all Wave 1C kernels & `ComputeBackend` methods in wave32 `gfx1201` HIP 7 (strictly async `hipStreamNonBlocking` + `hipEventDisableTiming`, zero PCIe atomics, direct `r9700_gpuva` `expert-split` & `h_nextn` I/O), compile `build/engine/r9700_ops.hsaco` cleanly on `studio`.
- **Live Hardware Verification on `studio` (SIP ON, `loom-serve` paused & restored in `trap`):**
  - Stage `Qwen3.6-35B-A3B-MTP` (`~22 GB`) and `Qwen3.8-Flash-Next` (`~100 GB` multi-shard) into `~/Development/ml/models/gguf/`.
  - Inspect exact real GGUF tensor types/names on both checkpoints; fix any schema edge cases.
  - Benchmark & verify parity on:
    1. `Qwen3.5-9B-Q4_K_M` + `0.8B-Q8_0` (vectorized kernels + zero-replay speculative speedup vs M5 Ultra solo).
    2. `Qwen3.6-35B-A3B-MTP` (`single-metal`, `single-hip`, `layer-split`, `expert-split`, `prefill-decode`, `--draft-mode mtp`).
    3. `Qwen3.8-Flash-Next` (`qwen4exp`, multi-shard `layer-split`, `expert-split`, `--draft-mode mtp`).
  - Confirm `cinder-stat` **`delta = 0.0 MiB` DART leak** across every run → commit Wave 2.

### Wave 3 — Documentation & Final Regression Gate
- Update `README.md`, `CONTEXT.md`, `docs/DESIGN.md` with Stage 2b.2 capabilities and verified live M5 Ultra + R9700 numbers (zero personal paths/hostnames).
- Run full offline C + Metal + Engine + ASan/UBSan + Python test suite, verify `studio` `launchd` services, commit Wave 3, push & open PR #6.
