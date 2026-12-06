# AGENTS.md — Cinder Contributor & Engineering Guide

Cinder is a zero-SIP userspace AMD RDNA 4 (`amdgpu` + `amdkfd`) runtime and heterogeneous Apple Silicon Metal 4 + AMD R9700 (`1002:7551`, `gfx1201`) LLM inference stack for macOS over Thunderbolt 5.

## Hardware, Driver & Transport Invariants

1. **Host & SIP Invariant:**
   - Target platform: Apple Silicon Macs (`arm64`, `16 KiB` VM/DART pages) over Thunderbolt 5 (`80 Gb/s`) with **System Integrity Protection (SIP) enabled**.
   - Homebrew tools live in `/opt/homebrew/bin` (export `PATH="/opt/homebrew/bin:$PATH"` in non-interactive scripts).
   - Never modify, re-sign, or fork `TinyGPU.app`.
2. **Thunderbolt 5 & R9700 Hardware Constraints:**
   - GPU: AMD Radeon AI PRO R9700 (`1002:7551`, `gfx1201` / Navi 48, 64 CUs, 32 GB GDDR6, 64 MB Infinity Cache).
   - **PCIe / TB5 limits:** No PCIe atomics over TB5 (use upstream non-atomic firmware path); `256 MiB` BAR0 aperture (no ReBAR API); `~2,047 MiB` Apple DART IOVA window (`16 KiB` alignment).
   - **SMU PCIe DPM (`PP_PCIE_DPM_MASK = 0x4`) MUST stay cleared** (`--no-pcie-dpm`, default in `cinder_probe` and `cinderd`) so SMU `EnableAllSmuFeatures` does not trigger a PCIe link-speed retrain across `JHL9480` TB5 tunnels.
   - See `docs/HARDWARE.md` for dock troubleshooting (including the `ANX7415` USB-PD boot-latch quirk).
3. **Stock Apple-Signed `TinyGPU.app` Invariants (`org.tinygrad.tinygpu.driver2`):**
   - Treated as an **immutable, unmodified Apple-signed binary** (`TeamIdentifier=9YG3G8543N`).
   - Direct `IOServiceOpen("tinygpu")` from other processes returns `0xe00002e2` (`kIOReturnNotPermitted`). `src/tinygpu_bridge.c` spawns `/Applications/TinyGPU.app/Contents/MacOS/TinyGPU server <sock>` and speaks its Unix socket protocol (`CMD_MAP_BAR`, `CMD_MAP_SYSMEM_FD` via `SCM_RIGHTS` `MAP_SHARED`, `CMD_CFG_READ`/`WRITE`, `CMD_RESET`, `CMD_MMIO_READ`/`WRITE`).
   - Stock `TinyGPU.app` has **no `UnprepareDMA`/`FreeDMA`** and **no MSI-X interrupt source**. All `linuxu` coherent/GTT allocations suballocate from the persistent DART Slab Pool (`8 × 64 MiB = 512 MiB` initial in `cinderd`, growable to `16 × 64 MiB = 1 GiB`; `4 × 64 MiB` in `cinder_probe`), and all `amdgpu` interrupts are driven by the userspace IH-ring poller (`50 µs` default in `cinderd`, `200 µs` in `cinder_probe`) calling `linuxu_rt_inject_irq(0)`.
   - `cinderd` enforces single-GPU ownership via an exclusive `flock` on a hardware-reset lockfile resolved as `$CINDER_LOCK_PATH` -> `~/.cache/cinder/cinderd.lock` (private `0700` directory) -> `/tmp/cinderd-<uid>.lock`, opened `O_CLOEXEC | O_NOFOLLOW` and accepted only when it is a regular file with `st_nlink == 1` owned by `geteuid()` (independent of `--socket`; never unlinked on close), acquired before `cinder_bridge_open()`. It serves clients on `/tmp/cinderd.sock` (`0600`) and rejects accepted connections whose `getpeereid()` UID differs from its own. The internal `TinyGPU` bridge socket lives inside a private `0700` `mkdtemp()` directory under `$TMPDIR` (or `/tmp`). It wakes `poll()` cleanly on `SIGTERM`/`SIGINT` via a non-blocking self-pipe.
   - Bulk BAR0 accesses route through `linuxu_aperture_ops`; direct scalar, atomic, and NEON accesses on `PROT_NONE` BAR mappings are trapped and forwarded by the shared ARM64 BAR Fault Trap (`src/cinder_bar_trap.{h,c}`).
4. **Upstream Submodule Hygiene (`mac_linuxgpu`):**
   - Keep `third_party/mac_linuxgpu` unmodified. Build host-mode archive `build-cinder/libmacamgdu-cinder.a` via `mk/cinder_lib.mk` (`-DLINUXU_DEXT_DK=1`, excluding the 6 DriverKit-libc stubs `linuxu/src/shims/dext_*.c`) and link Cinder against it.

## Evidence & Verification Discipline

- Never claim hardware bring-up or hardware-accelerated parity without live output from an attached R9700.
- In every code PR description and verification comment, explicitly state each affected backend/platform as **`verified`** (with commands/models run) or **`unrun`** (e.g., `CPU: verified | Metal 4: verified | R9700 HIP: unrun (mock-only)`). **Unrun is never implied passed.**
- Never kill a DriverKit `.dext` process directly (`IOPCIFamily` panic risk); restarting `cinderd` or `cinder_probe` is safe because unmodified `TinyGPU.app` stays alive and `Stop_Impl` cleans up client DMA handles.

## Multi-Device GPU Scheduling for Development (`cinder gpu`)

Use `cinder gpu` (`./build/cinder gpu` in-tree or installed `cinder gpu`, state under `~/.cache/cinder/gpu` or `$CINDER_GPU_STATE_DIR`) to coordinate live GPU tests, parity checks, and benchmarks across concurrent sessions or `git worktree`s (superseding single-lock `scripts/cinder-gpu-lock.sh` for multi-device workflows):

- **Device targeting & parallelism:**
  - `--device metal` (Metal 4-only tests/gates such as `make exact-gate`, `make perf-gate`, `make test-engine-fp8-metal`, `make test-engine-exl3-metal`) runs in parallel with R9700 workloads without disturbing resident R9700 services.
  - `--device r9700` (R9700 HIP 7 / Vulkan / HSA runs) automatically yields managed LaunchAgents (`com.cinder.loom-serve`, `com.cinder.serve`) before execution and restores them once the R9700 queue drains (pass `--no-yield` to opt out).
  - `--device both` / `all` (heterogeneous dual-GPU `layer-split`, `expert-split`, `speculative`, `prefill-decode`, or `test-metal-dual` runs) uses strict FIFO head-of-line reservation so single-GPU bursts cannot starve dual-GPU jobs.
- **Sync & async workflows:**
  - Synchronous: `cinder gpu run --device <metal|r9700|both> [--timeout SECS] [--no-wait] [--label NAME] -- <cmd...>`
  - Detached async: `cinder gpu submit --device <metal|r9700|both> -- <cmd...>`, monitored via `cinder gpu status [--json]`, `cinder gpu logs <job_id> [-n N] [-f]`, `cinder gpu wait <job_id>`, and stopped cleanly via `cinder gpu cancel <job_id> [--force]`.
  - Maintenance / manual exclusivity: `cinder gpu pause <metal|r9700|both> [--reason TEXT] [--stop-services]` and `cinder gpu resume <metal|r9700|both>` (pausing one GPU does not block scheduling on the other).
- **Service & process hygiene:** Never kill unmanaged GPU processes or `cinderd`; `cinder gpu` only auto-yields managed `launchd` model servers (`com.cinder.loom-serve`, `com.cinder.serve`) via `launchctl`.

## Inference Engine Format Encapsulation Contract (`docs/adr/0002-weight-format-encapsulation-contract.md`)

When implementing a new weight format (e.g., EXL3, FP8, AWQ, GPTQ, ParoQuant) or modifying an existing one (GGUF, MLX Affine), you MUST preserve these non-negotiable architectural seams:

1. **Keep `GgmlType` pure GGUF:** Never add non-GGUF enum values (`>= 100` or private format IDs) to `enum class GgmlType` in `engine/model_config.h`. Non-GGUF formats use `WeightFormat::<Fmt>` + `GgmlType::Unknown` and carry layout/metadata in `WeightBundle` (`PlaneLayout`, `tile_r`/`tile_k`, `bits`, `group_size`, `format_flags`, `format_meta[2]`).
2. **Keep core engine files format-agnostic (allowlist rule):** Only format-owning modules (`model_config.h`, `gguf.*`, `ggml_dequant.*`, `*_safetensors.*`, `quant_format.*`/`quant_*.*`, `metal_quant_*.*`, `hip_quant_*.*`) may reference `WeightFormat::*`. Route all format validation, slicing, dequantization, and dispatch through `QuantCpuOps`, `MetalQuantOps`/`MetalQuantRegistry`, `HipQuantOps`/`HipQuantRegistry`, and the shared `weight_plane_*_span()` helpers in `engine/quant_format.{h,cpp}`.
3. **Native multi-plane & 2D layouts — no boot-time 1D repacking:** Expose multi-tensor or 2D tiled formats natively via `ModelStore::materialize_bundle()` using `PlaneLayout` (`RowMajor`, `Tiled2D`, `InputVec`, `OutputVec`, `OpaqueBlob`). Fail fast with `-ENOTSUP` before reserving scratch in `materialize_tensor()` for non-1-plane formats.
4. **Multi-plane VRAM accounting:** Always use `TensorView::total_nbytes()` or `weight_plane_*_span()` (never raw `tv.nbytes`) across `engine/scheduler.cpp`, `engine/scheduler_exec.cpp`, `engine/backend_metal.mm`, and `engine/backend_hip.cpp`.
5. **Compose shared container plumbing & keep loaders isolated:** Reuse `SafetensorsHfArchive` (`engine/safetensors_hf.{h,cpp}`) for new safetensors-backed formats and wire detection strictly in `open_model_store()` (`engine/model_store.cpp`); never couple `gguf.*`, `safetensors_hf.*`, or `*_safetensors.*` to other format loaders.
6. **Modular per-format GPU kernels, shared primitives & device tables:** Put format kernels in dedicated `engine/kernels/quant_<fmt>.{metal,hip}` files (`#include`d in `metal_ops.metal`/`r9700_ops.hip` and listed in `ENGINE_METAL_KERNEL_SRCS` in `Makefile`), never cross-include `quant_*` kernel files or duplicate helpers owned by `metal_common.metal`/`hip_common.hip` (or inline raw `__shfl_down`/`__shfl_xor` in `quant_*.hip`), and keep format-owned shared LUTs/codebooks inside each handler's opaque `state` (`MTLDevice` in `MetalQuantOps::init_pipelines`, `HipQuantDeviceOps` in `HipQuantOps::load_functions`/`reset`).
7. **Mechanical guard:** Run `make check-format-seams` (also enforced automatically inside `make test-asan`). Read `docs/adr/0002-weight-format-encapsulation-contract.md` (including its Owning-Module Seam Map) before editing format or backend upload code.

## Git, Parallel Development & PR Review Strategy

### Branching & Commit Hygiene

- Base branch is `main`. Never commit directly to `main`; develop all changes on typed branches (e.g., `feat/<topic>`, `fix/<topic>`, `refactor/<topic>`, `test/<topic>`, `docs/<topic>`, `spike/<topic>`).
- Use **Conventional Commits** for both commit messages and PR titles: `<type>(<scope>): <summary>` (or `<type>: <summary>` when repo-wide), e.g., `feat(engine): ...`, `fix(ops): ...`, `docs: ...`, `refactor(metal): ...`, `test(engine): ...`.
- Write PR descriptions, review comments, committed documentation, and commit messages in **product terms only**: never include machine-local or scratch paths (documented runtime paths like `/tmp/cinderd.sock` are fine), personal hostnames, local-only workflow links, or AI/agent references.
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
