# CLI, Multi-GPU Operations & Compatibility Runtimes

Operational reference for `cinder` CLI commands: single-shot inference, interactive chat, multi-GPU tuning, GPU workload scheduling, R9700 power management, `launchd` services, and optional GPU compatibility runtimes.

## Model Cache & Interactive Chat (`pull`, `models`, `chat`)

`cinder chat`, `cinder serve`, and `cinder infer` accept either a local model path or a Hugging Face repo spec (`owner/repo[@rev][:quant]`) and automatically pull uncached models into `~/.cache/cinder/models` (override via `$CINDER_MODELS_DIR`; opt out with `--no-pull` or `CINDER_NO_AUTO_PULL=1`).

```sh
# Interactive streaming chat (auto-pulls if uncached and manages a loopback cinder-serve)
cinder chat mlx-community/Qwen3-8B-4bit
cinder chat owner/model-gguf:Q4_K_M -- --mode layer-split --kv-type q8_0

# Explicitly pull safetensors (MLX/FP8/NVFP4/MXFP4/compressed-tensors/EXL3) or a specific GGUF quant
cinder pull owner/model-mlx
cinder pull owner/model-gguf --file Q4_K_M

# Inspect or remove cached models
cinder models
cinder models path owner/model-mlx
cinder models rm owner/model-mlx

# Attach to an existing OpenAI-compatible server with schema/tool options or stats
cinder chat --url http://127.0.0.1:18080 --prompt "Explain Thunderbolt 5." --stats
cinder chat --url http://127.0.0.1:18080 --json-schema schema.json --tools tools.json --tool-choice auto
```

## Single-Shot Inference & Kernel Tuning (`infer`)

```sh
# Single-GPU inference (Metal 4 or AMD R9700 HIP 7; accepts a local path or HF repo spec)
cinder infer /path/to/model.gguf --mode single-hip --prompt "Explain Thunderbolt 5." --max-tokens 128

# Native zero-copy safetensors directory (MLX, FP8, NVFP4, MXFP4, compressed-tensors, or EXL3)
cinder infer /path/to/safetensors-model-dir --mode single-metal --prompt "Hello" --max-tokens 64

# Heterogeneous MoE expert-split (Apple Silicon trunk + R9700 routed experts)
cinder infer /path/to/moe-model.gguf --mode expert-split --first-gpu metal --second-gpu hip \
  --prompt "Explain Thunderbolt 5." --max-tokens 128

# Cross-GPU speculative decoding with embedded or standalone native MTP drafter
cinder infer /path/to/model-with-mtp.gguf --mode speculative --draft-mode mtp \
  --draft-gpu hip --target-gpu metal --draft-tokens 2 --prompt "Explain Thunderbolt 5." --max-tokens 128
```

### Tuning Options (`infer` and `serve`)

- **Paged KV cache:** `--kv-type <f16|q8_0|q4_0>`, `--kv-type-k <type>`, `--kv-type-v <type>`, and `--kv-pool-tokens <N>` (`0` = automatic sizing).
- **HIP Graph decode capture:** Enabled by default on `single-hip` for low-overhead R9700 decode; disable with `--no-hip-graph` or `CINDER_NO_HIP_GRAPH=1`.
- **Matrix-core & prefill kernel paths (`--matmul-path <auto|scalar|wmma|mpp>`):** `auto` routes by shape across Scalar, Metal 3.1 `simdgroup_matrix`, Metal 4 `mpp::tensor_ops::matmul2d`, and R9700 `gfx1201` Wave32 WMMA, with tiled paged FlashAttention (single-sequence prefill `>= 16` tokens) and 2-stage Chunked WY Gated DeltaNet prefill (`>= 32` tokens). `--matmul-path scalar` forces scalar attention and step-by-step DeltaNet recurrence without allocating Chunked DeltaNet scratch.
- **Daemon fail-fast:** `single-metal` and `single-cpu` run without `cinderd`. Any HIP or hybrid dual-GPU mode checks `cinderd` first and fails fast with remediation instructions if the daemon is not running.


### Profiling, Tracing & Benchmarking (`infer`)

All profiling and capture options are strictly opt-in (zero hot-path overhead when off) and do not change generated token outputs:

```sh
# Print stage breakdown (embed / layers / lm_head / D2H / sample / handoff) and backend GPU counters
cinder infer /path/to/model.gguf --mode single-metal --prompt "Explain Thunderbolt 5." --profile

# Include 6-bucket inside-layer GPU op timing (Metal stage-boundary counters; HIP eager events)
cinder infer /path/to/model.gguf --mode single-metal --prompt "Explain Thunderbolt 5." --profile-ops

# Export machine-readable schema_version 1 JSON and Chrome/Perfetto Trace Event JSON (open in ui.perfetto.dev)
cinder infer /path/to/model.gguf --mode layer-split --prompt "Hello" \
  --profile-json before.json --trace timeline.json

# Benchmark continuous batching (add --bench-batch-cold to salt per-slot prompts for cold prefill)
cinder infer /path/to/model.gguf --mode single-metal --raw --prompt "Hello" --bench-batch 4 --bench-batch-cold --profile-json batch4.json

# Capture a single Metal prefill or decode step into an Xcode .gputrace bundle
MTL_CAPTURE_ENABLED=1 cinder infer /path/to/model.gguf --mode single-metal --prompt "Hello" \
  --metal-capture /tmp/step0.gputrace --metal-capture-step 0

# Compare two profile JSONs or benchmark suites with per-stage deltas and regression gating
python3 scripts/diff-perf-report.py before.json after.json --fail-regression-pct 5.0
```

- `--metal-capture <path.gputrace>` and `--metal-capture-step <prefill|N>` are CLI-only (`cinder-infer`) and rejected by `cinder-serve`.
- Synthetic zero-download matrix: `make build/bench_engine_e2e && ./build/bench_engine_e2e --backend metal|hip|both --out baseline.json`.
- Real-checkpoint matrix: `python3 scripts/bench-cinder-models.py --model /path/to/model.gguf --mode single-metal,layer-split --out baseline.json`.

## Multi-Device GPU Scheduling (`cinder gpu`)

Coordinate Apple Silicon Metal and AMD R9700 workloads across terminals, scripts, and parallel worktrees without a separate scheduler daemon (state lives under `~/.cache/cinder/gpu`, overridable via `$CINDER_GPU_STATE_DIR`):

```sh
# Inspect leases, FIFO reservations, queue, history, and live cinderd telemetry
cinder gpu status               # add --json for machine-readable output

# Run synchronously in strict FIFO order (Metal and R9700 jobs run concurrently)
cinder gpu run --device metal -- make exact-gate
cinder gpu run --device r9700 -- cinder infer /path/to/model.gguf --mode single-hip --prompt "Hello"
cinder gpu run --device both  -- cinder infer /path/to/model.gguf --mode layer-split --prompt "Hello"

# Submit detached async jobs, follow logs, wait, or cancel cleanly
JOB_ID=$(cinder gpu submit --device r9700 --label hip-check -- cinder infer /path/to/model.gguf --mode single-hip --prompt "Hello")
cinder gpu logs "$JOB_ID" -f
cinder gpu wait "$JOB_ID"
cinder gpu cancel "$JOB_ID"     # terminates the full process group (--force sends SIGKILL)

# Pause/resume one GPU without blocking scheduling on the other
cinder gpu pause r9700 --reason "manual testing" --stop-services
cinder gpu resume r9700
```

- **Strict FIFO dual-GPU reservation:** Queued `--device both` (or `all`) jobs reserve whichever GPU frees first so bursts of single-GPU jobs cannot starve dual-GPU runs.
- **Automatic R9700 service yield:** Jobs targeting `r9700` automatically yield managed `launchd` model servers (`com.cinder.loom-serve`, `com.cinder.serve`) before running and restore them when the R9700 queue drains (pass `--no-yield` to opt out).

## R9700 Power Limit & Acoustic Management (`cinder power`)

Inspect and tune the R9700 power cap and SMU OverDrive fan/acoustic limits through `cinderd`:

```sh
cinder power [--json]                      # Show cap, limits, fan, and acoustic state
cinder power set 250                       # Cap in watts
cinder power set quiet|balanced|full       # Named presets
cinder power set balanced --acoustic-limit 1800 --acoustic-target 1500 --fan-target-temp 80 --zero-rpm on
cinder power set --fan-min-pwm 25 --zero-rpm on
cinder power set --fan-curve 50:30,65:45,80:70 --zero-rpm off
cinder power set 300 --allow-over-default  # Permit a cap above the VBIOS default
cinder power set quiet --no-save           # Apply without persisting
cinder power reset [target]                # Restore VBIOS defaults (optionally one target)
```

The three SMU fan modes (auto acoustic/temp target, `--fan-min-pwm`, and `--fan-curve`) are mutually exclusive per request; `--zero-rpm on|off` can be combined with any of them. Settings save automatically to `~/.config/cinder/power.json` (override with `$CINDER_POWER_CONFIG`) and reapply when `cinderd` starts. Startup precedence is `--power-limit` > `power.json` > VBIOS defaults. `cinder daemon`, `cinderd`, and `cinder service install` accept `--power-limit <WATTS>` and `--no-overdrive` (skip OverDrive fan/acoustic control). See [docs/HARDWARE.md](HARDWARE.md) for thermal and PSU safety notes.

## Background Services (`launchd`)

Install persistent user LaunchAgents (`com.cinder.cinderd`, optional `com.cinder.serve` or `com.cinder.loom-serve`, and optional `com.cinder.dock-agent` for Negent Console v1):

```sh
# Daemon + cinder-serve (auto-starts at login)
cinder service install --model /path/to/model.gguf --mode layer-split --port 18080

# Daemon only (when driving inference interactively or via llama-swap)
cinder service install --no-server

# Daemon + loom-serve + optional Negent Dockr telemetry
cinder service install --server loom-serve --model /path/to/loom-model \
  --preset chat-r9700 --listen 127.0.0.1:18080 \
  --dock-host http://<dock-host>.local --dock-fallback-host http://<dock-ip>

cinder service status
cinder logs -f
cinder service restart
cinder service uninstall
```

Store models used by `launchd` agents on internal storage rather than `/Volumes/*` to avoid headless macOS TCC external-volume prompts (`cinder service install` warns if a `/Volumes/*` path is configured).

## Optional Compatibility Runtimes (`runtime`, `exec`, `hipcc`)

Cinder can install, stage, and run optional GPU runtimes:

- **`TinyGPU.app` (`tinygpu`):** Stock Apple-signed `TinyGPU.app` PCIDriverKit host for R9700 eGPU access with SIP enabled. Downloads a pinned binary release, verifies SHA-256 and `codesign` (`TeamIdentifier=9YG3G8543N`), and installs to `/Applications/TinyGPU.app` (or `$CINDER_TINYGPU_APP`). Works directly from prebuilt or Homebrew installs without a source checkout; not removed automatically by `cinder runtime remove` because it is a system DriverKit extension.
- **HIP 7 (`hip`):** Native macOS `libamdhip64.dylib` + `cinder hipcc` + ROCm 7.0 header/bitcode sysroot.
- **ROCm `loom-serve` (`loom-serve`):** Native macOS `arm64` build of `ROCm/hrx-system` (`libamdf` + `loom-serve`).
- **Mesa RADV Vulkan (`radv`) & `llama.cpp` Vulkan (`llama-vulkan`):** `libvulkan_radeon.dylib` ICD over `cinderd`.
- **Native HSA (`hsa`):** `libhsa-runtime64.dylib` for ROCm/HSA clients.
- **Dock telemetry (`dock-agent`):** Optional telemetry publisher (`tools/cinder_dock_agent.py`) for Negent Console v1.

```sh
# Install Apple-signed TinyGPU.app (no source checkout required)
cinder runtime install tinygpu

# Inspect, install, or remove source-built optional runtimes in your prefix
# (pass --source /path/to/cinder when building from a prebuilt or Homebrew prefix)
cinder runtime list
cinder runtime install radv llama-vulkan hsa
# Run external commands with Cinder's GPU runtime environment auto-configured
cinder exec vulkan -- vulkaninfo --summary
cinder exec hip -- hrx-info
cinder exec hsa -- ./build/test_cinder_hsa
cinder exec loom -- amdf-info --activate --details
```

### Compiling & Running External HIP 7 Applications

With the `hip` runtime installed (`./install.sh` default, `cinder runtime install hip`, or `make hip`) and an AMDGPU-capable LLVM/LLD toolchain available (`llvm@22`/`lld@22` or `llvm`/`lld`, overridable via `CINDER_CLANG` / `CINDER_LLD_BIN`), compile `gfx1201` HSACO device code objects with `cinder hipcc --genco` and run host programs via `dlopen` of `libamdhip64.dylib` and `hipModuleLoadData`:

```sh
cinder hipcc --genco --offload-arch=gfx1201 -o kernel.hsaco kernel.hip
cinder exec hip -- ./your-hip-app [args...]
```

`cinder exec hip` locates the HIP runtime in the installed prefix (or `build/hip/` in a source checkout) and exports `CINDER_SOCKET`, `CINDER_HIP_LIB`, `CINDER_ROCM_PATH`, and `CINDER_HSACO` to the child without overwriting values already exported in your environment. Wrap large R9700 runs with `cinder gpu run --device r9700 -- ...` so managed `launchd` model servers yield cleanly before execution.
