# AGENTS.md — Cinder Contributor & Engineering Guide

Cinder is a heterogeneous Apple Silicon Metal 4 + AMD Radeon AI PRO R9700 (`1002:7551`, `gfx1201`) LLM inference engine and serving stack for macOS over Thunderbolt 5, built on top of the external [`macrdna`](https://github.com/trozzelle/macrdna) userspace AMD RDNA runtime and Metal ↔ RDNA shared-memory SDK.

## Platform & External `macrdna` SDK Invariants

1. **Host & SIP Invariant:**
   - Target platform: Apple Silicon Macs (`arm64`, `16 KiB` VM/DART pages) over Thunderbolt 5 (`80 Gb/s`) with **System Integrity Protection (SIP) enabled**.
   - Homebrew tools live in `/opt/homebrew/bin` (export `PATH="/opt/homebrew/bin:$PATH"` in non-interactive scripts).
2. **External `macrdna` Dependency (`trozzelle/macrdna`):**
   - All userspace AMD RDNA driver, `TinyGPU.app` bridge, `macrdnad` daemon, Wire protocol, `libmacrdna_metal.dylib`, `libamdhip64.dylib`, `macrdna-hipcc`, `macrdna-stat`, power management, and multi-device GPU scheduler code lives in `macrdna`, not in Cinder.
   - Cinder discovers the `macrdna` SDK via `MACRDNA_HOME` → `pkg-config --variable=prefix macrdna-metal` → `macrdna sdk prefix` → `~/.local/macrdna` → `/opt/macrdna` → `/opt/homebrew/opt/macrdna/libexec` → `/usr/local/opt/macrdna/libexec`.
   - Cinder's engine links against `<macrdna/metal.h>` / `libmacrdna_metal.dylib`, compiles `engine/kernels/r9700_ops.hip` with `macrdna-hipcc`, loads `libamdhip64.dylib` dynamically at runtime, and probes `macrdnad` health via `macrdna-stat --socket <sock> --json` (zero wire-protocol code in Cinder).
   - Default daemon socket resolution is `$MACRDNA_SOCKET` → `$CINDER_SOCKET` (legacy alias) → `/tmp/macrdnad.sock`.
3. **Thunderbolt 5 & R9700 Execution Constraints:**
   - GPU: AMD Radeon AI PRO R9700 (`1002:7551`, `gfx1201` / Navi 48, 64 CUs, 32 GB GDDR6, 64 MB Infinity Cache).
   - **PCIe / TB5 limits:** No PCIe atomics over TB5 (device kernels must stay atomic-free across PCIe); `256 MiB` BAR0 aperture; `~2,047 MiB` Apple DART IOVA window (`16 KiB` alignment).
   - See `docs/HARDWARE.md` for hardware constraints and Negent Dockr telemetry notes, and `trozzelle/macrdna` for `macrdnad`, `TinyGPU.app`, and OverDrive driver invariants.

## Evidence & Verification Discipline

- Never claim hardware bring-up or hardware-accelerated parity without live output from an attached R9700.
- In every code PR description and verification comment, explicitly state each affected backend/platform as **`verified`** (with commands/models run) or **`unrun`** (e.g., `CPU: verified | Metal 4: verified | R9700 HIP: unrun (mock-only)`). **Unrun is never implied passed.**
- Never kill a DriverKit `.dext` process directly (`IOPCIFamily` panic risk); restarting `macrdnad` via `macrdna` is safe.

## Multi-Device GPU Scheduling for Development (`macrdna gpu`)

Use `macrdna gpu` (from your installed `macrdna` SDK) to coordinate live GPU tests, parity checks, and benchmarks across concurrent sessions or `git worktree`s:

- **Device targeting & parallelism:**
  - `--device metal` (Metal 4-only tests/gates such as `make exact-gate`, `make perf-gate`, `make test-engine-fp8-metal`, `make test-engine-exl3-metal`) runs in parallel with R9700 workloads without disturbing resident R9700 services.
  - `--device r9700` (R9700 HIP 7 runs) automatically yields managed LaunchAgents (`com.cinder.serve`) before execution and restores them once the R9700 queue drains (pass `--no-yield` to opt out).
  - `--device both` / `all` (heterogeneous dual-GPU `layer-split`, `expert-split`, `speculative`, `prefill-decode` runs) uses strict FIFO head-of-line reservation so single-GPU bursts cannot starve dual-GPU jobs.
- **Sync & async workflows:**
  - Synchronous: `macrdna gpu run --device <metal|r9700|both> [--timeout SECS] [--no-wait] [--label NAME] -- <cmd...>`
  - Detached async: `macrdna gpu submit --device <metal|r9700|both> -- <cmd...>`, monitored via `macrdna gpu status [--json]`, `macrdna gpu logs <job_id> [-n N] [-f]`, `macrdna gpu wait <job_id>`, and stopped cleanly via `macrdna gpu cancel <job_id> [--force]`.
  - Maintenance / manual exclusivity: `macrdna gpu pause <metal|r9700|both> [--reason TEXT] [--stop-services]` and `macrdna gpu resume <metal|r9700|both>`.
- **Service & process hygiene:** Never kill unmanaged GPU processes or `macrdnad`; `macrdna gpu` handles managed `launchd` model server yielding cleanly via `launchctl`.

## Inference Engine Format Encapsulation Contract (`docs/adr/0002-weight-format-encapsulation-contract.md`)

When implementing a new weight format (e.g., EXL3, FP8, AWQ, GPTQ, ParoQuant) or modifying an existing one (GGUF, MLX Affine), you MUST preserve these non-negotiable architectural seams:

1. **Keep `GgmlType` pure GGUF:** Never add non-GGUF enum values (`>= 100` or private format IDs) to `enum class GgmlType` in `engine/model_config.h`. Non-GGUF formats use `WeightFormat::<Fmt>` + `GgmlType::Unknown` and carry layout/metadata in `WeightBundle` (`PlaneLayout`, `tile_r`/`tile_k`, `bits`, `group_size`, `format_flags`, `format_meta[2]`).
2. **Keep core engine files format-agnostic (allowlist rule):** Only format-owning modules (`model_config.h`, `gguf.*`, `ggml_dequant.*`, `*_safetensors.*`, `quant_format.*`/`quant_*.*`, `metal_quant_*.*`, `hip_quant_*.*`) may reference `WeightFormat::*`. Route all format validation, slicing, dequantization, and dispatch through `QuantCpuOps`, `MetalQuantOps`/`MetalQuantRegistry`, `HipQuantOps`/`HipQuantRegistry`, and the shared `weight_plane_*_span()` helpers in `engine/quant_format.{h,cpp}`.
3. **Native multi-plane & 2D layouts — no boot-time 1D repacking:** Expose multi-tensor or 2D tiled formats natively via `ModelStore::materialize_bundle()` using `PlaneLayout` (`RowMajor`, `Tiled2D`, `InputVec`, `OutputVec`, `OpaqueBlob`). Fail fast with `-ENOTSUP` before reserving scratch in `materialize_tensor()` for non-1-plane formats.
4. **Multi-plane VRAM accounting:** Always use `TensorView::total_nbytes()` or `weight_plane_*_span()` (never raw `tv.nbytes`) across `engine/scheduler.cpp`, `engine/scheduler_exec.cpp`, `engine/backend_metal.mm`, `engine/backend_hip.cpp`, `engine/model_fit.cpp`, and `engine/model_memory_geometry.cpp`.
5. **Compose shared container plumbing & keep loaders isolated:** Reuse `SafetensorsHfArchive` (`engine/safetensors_hf.{h,cpp}`) for new safetensors-backed formats and wire detection strictly in `open_model_store()` (`engine/model_store.cpp`); never couple `gguf.*`, `safetensors_hf.*`, or `*_safetensors.*` to other format loaders.
6. **Modular per-format GPU kernels, shared primitives & device tables:** Put format kernels in dedicated `engine/kernels/quant_<fmt>.{metal,hip}` files (`#include`d in `metal_ops.metal`/`r9700_ops.hip` and listed in `ENGINE_METAL_KERNEL_SRCS` in `Makefile`), never cross-include `quant_*` kernel files or duplicate helpers owned by `metal_common.metal`/`hip_common.hip` (or inline raw `__shfl_down`/`__shfl_xor` in `quant_*.hip`), and keep format-owned shared LUTs/codebooks inside each handler's opaque `state` (`MTLDevice` in `MetalQuantOps::init_pipelines`, `HipQuantDeviceOps` in `HipQuantOps::load_functions`/`reset`).
7. **Mechanical guard:** Run `make check-format-seams` (also enforced automatically inside `make test-asan-cpu` and `make test-asan`). Read `docs/adr/0002-weight-format-encapsulation-contract.md` (including its Owning-Module Seam Map) before editing format or backend upload code.

## Runtime, Memory Geometry & Serving Seam Contracts (ADRs 0003–0005)

Changes touching GPU runtimes, backend interfaces, memory budgeting, HTTP serving, or engine options MUST preserve these accepted architectural contracts (read each ADR's Owning-Module Seam Map before editing):

1. **Shared Device Runtimes & Backend Seams (`docs/adr/0003-device-runtime-and-backend-seams.md`):**
   - Route all Metal bring-up (`macrdna_metal_ctx_create`, `MTLCreateSystemDefaultDevice`, `MTLLibrary` loading, residency tracking, command-buffer batching) through `engine/metal_runtime.{h,mm}`, and all HIP/CUDA bring-up (`dlopen`, module loading, streams/events, BAR0-safe chunked H2D) through `engine/hip_runtime.{h,cpp}`. Zero private GPU bring-up elsewhere in `engine/`.
   - Keep whole-trunk transformer forward loops backend-native in `engine/backend_metal.mm` and `engine/backend_hip.cpp` (never introduce a per-operator virtual kernel-launch seam).
   - Expose optional backend capabilities via `engine/backend_capabilities.h` (`ScopeCapability`, `LoraCapability`, `MoeCacheCapability`) rather than `-ENOTSUP` virtual stubs on `ComputeBackend`, keep `dflash2`/`eagle3` declarations out of `engine/backend.h`, share canonical `ggml_type_index` from `engine/quant_format.h`, and keep modality backends on shared runtimes with `memory_bytes()` / `unload()` hooks.
   - **Mechanical guard:** Run `make check-runtime-seams` (also enforced automatically inside `make test-asan-cpu` and `make test-asan`).
2. **Single-Source State & Memory Geometry (`docs/adr/0004-single-source-state-and-memory-geometry.md`):**
   - Keep `engine/model_memory_geometry.{h,cpp}` and `engine/model_fit.{h,cpp}` strictly zero-GPU (no direct or transitive Metal, HIP, CUDA, `<macrdna/...>`, `scheduler.h`, or `backend.h` includes).
   - Derive `BackendStateGeometry`, per-layer KV/SWA/indexer/PLE/recurrent byte budgets, shared activation/scratch constants, drafter footprints, and modality GPU placement (`resolve_vision_gpu()` / `resolve_audio_vlm_gpu()`) solely from `engine/model_memory_geometry.{h,cpp}` — no linear `split / n_layers` apportionment and no mirrored drafter sizing in `src/cli/cinder_device_pool.cpp`.
   - **Mechanical guards:** Enforced across `make check-format-seams` (raw-`.nbytes` lockstep), `make check-runtime-seams` (zero-GPU transitive include isolation), and `make check-serving-seams` (no mirrored router drafter sizing).
3. **Shared HTTP/1.1 Transport, Serving Intake & Option Schema (`docs/adr/0005-shared-http-transport-and-option-schema.md`):**
   - Route strict RFC 9112 HTTP/1.1 parsing, chunked/SSE framing, constant-time bearer-key auth, CORS, and loopback/DNS-rebinding guards through zero-GPU `engine/http_transport.{h,cpp}`, passing per-request reply/CORS state explicitly via `HttpReplyContext` (zero `thread_local` CORS/reply globals in `engine/server.cpp` or `engine/scope_server.cpp`).
   - Separate wire translation (`engine/server_*.{h,cpp}`), `MediaIngest` (`engine/media_ingest.{h,cpp}`), and polymorphic `ModelSessionBootstrap` (`engine/model_session_bootstrap.{h,cpp}`) from core server queueing, dormancy, and watchdog orchestration.
   - Define canonical engine enums (`ExecMode`, KV types, policies), flags, TOML reserved keys, child `argv` serialization, and MCP enum schemas solely in zero-GPU `engine/engine_options.{h,cpp}` (zero duplicate validators, `FitExecMode`, or `static_cast<ExecMode>` bridges), and keep `ModelConfig::append_forward_identity()` alongside `struct ModelConfig` in `engine/model_config.h`.
   - **Mechanical guard:** Run `make check-serving-seams` (also enforced automatically inside `make test-asan-cpu` and `make test-asan`).

## Git, Parallel Development & PR Review Strategy

### Branching & Commit Hygiene

- Base branch is `main`. Never commit directly to `main`; develop all changes on typed branches (e.g., `feat/<topic>`, `fix/<topic>`, `refactor/<topic>`, `test/<topic>`, `docs/<topic>`, `spike/<topic>`).
- Use **Conventional Commits** for both commit messages and PR titles: `<type>(<scope>): <summary>` (or `<type>: <summary>` when repo-wide), e.g., `feat(engine): ...`, `fix(ops): ...`, `docs: ...`, `refactor(metal): ...`, `test(engine): ...`.
- Write PR descriptions, review comments, committed documentation, and commit messages in **product terms only**: never include machine-local or scratch paths (documented runtime paths like `/tmp/macrdnad.sock` are fine), personal hostnames, local-only workflow links, or AI/agent references.
- Never commit local-only notes, plans, research scratchpads, or review logs; keep them under `.superpowers/` (excluded via `.git/info/exclude`).

### Feature Splitting (Shallow 2-Level Fan-Out + Integration)

- Split non-trivial features along **contract seams** into small, self-contained PRs (`~300–800 LOC` each) touching **disjoint files**, rather than monolithic PRs or deep linear chains (`≤ 3` open stack levels):
  1. **PR 1 (`feat/<topic>-1-<contracts>` → `main`):** Shared contracts/headers, pure zero-GPU helpers, CPU reference oracle, and standalone unit tests.
  2. **PR 2a / 2b / ... (parallel off PR 1 in isolated `git worktree`s):** Independent backend or subsystem slices (e.g., Metal 4 kernels vs. R9700 HIP 7 kernels) touching disjoint files so they can be implemented, tested, and reviewed concurrently.
  3. **PR 3 (integration):** Scheduler/server wiring, documentation, and live hardware verification gates. Because GitHub PRs have a single base branch, either open PR 3 directly against `main` after PR 2a/2b merge (developing locally in a worktree in the meantime), or if opened concurrently on a local integration merge of `2a + 2b`, scope Round 1 review to `git diff <integration-base>...<pr3-head>` and rebase/re-verify PR 3 onto `main` (`git rebase --onto main <integration-base>`) after PR 2a/2b finish Phase 2 and merge.
- Every **code or build-affecting PR** (standalone or stacked) must compile cleanly (`-Wall -Wextra -Werror`) and pass offline unit tests + `make test-asan` standalone. Docs-only PRs verify technical accuracy, internal consistency, and diff cleanliness.
- Propagate updates from PR 1 upward in a single restack: run `git rebase <pr-1-branch>` independently in each parallel worktree (reserve `git rebase --update-refs` for linear stacks without per-branch worktrees), then push with `--force-with-lease`.
- When retargeting stacked PRs after a base PR merges, use `gh api -X PATCH repos/{owner}/{repo}/pulls/<N> -f base=main` (`gh pr edit --base` fails on GitHub's deprecated `projectCards` GraphQL field) **before** deleting the merged base branch. Remove temporary `git worktree`s and prune merged branches once merged.

### Mandatory 3-Phase PR Review, Remediation & Merge Gate

Every PR — standalone or stacked — MUST complete this workflow before merging:

1. **Phase 1 — Formal Round 1 Review (Parallel, Read-Only):**
   - Open PR(s) without merging.
   - Perform a formal code review on each PR (in parallel across a stack, strictly scoped to `git diff <pr-base>...<pr-head>` — or `git diff <integration-base>...<pr3-head>` for a concurrent diamond integration PR — so parent commits are not re-reviewed).
   - **Post the formal review on GitHub** (`gh pr review <N> --comment`) with concrete findings or explicit clean approval.
2. **Phase 2 — Partitioned Remediation & Change Summary Comment:**
   - Evaluate every finding with technical rigor (fix valid issues; justify any declined suggestion with evidence).
   - For stacked PRs, batch shared contract/header fixes on **PR 1** first, verify, and push; restack dependent PRs once; then remediate **PR 2a / 2b in parallel** in their isolated worktrees (re-integrating/rebasing **PR 3** once PR 2a/2b fixes land so PR 3 never carries stale sibling SHAs).
   - Re-verify all modified or restacked PRs (offline tests + `make test-asan` + live hardware gates where applicable for code PRs; accuracy and diff check for docs-only PRs) and push (`--force-with-lease`).
   - **Post a PR comment** (`gh pr comment <N>`) on each remediated PR outlining all changes made and verification results.
   - If Round 1 gave clean approval with zero findings and no subsequent commits or restacks occurred, Phase 2 and the Round 2 re-review are satisfied as no-ops; proceed directly to explicit merge approval in Phase 3.
3. **Phase 3 — Formal Round 2 Re-Review & Explicit User Merge Approval:**
   - Run parallel Round 2 re-reviews on remediated or restacked PRs confirming clean resolution of all findings and post the Round 2 sign-off on GitHub (`gh pr review <N> --comment`). If Round 2 uncovers unresolved issues or regressions, loop back to Phase 2 until Round 2 signs off cleanly.
   - **NEVER merge any PR into `main` without explicit user go-ahead.**
   - Once approved by the user, merge bottom-up using `gh pr merge <N> --merge` (do not squash/rebase base PRs with open child PRs so parent SHAs remain ancestors of `main`), retargeting stacked child PRs to `main` via `gh api -X PATCH` before deleting merged base branches.
