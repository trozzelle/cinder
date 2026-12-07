# Hardware & Transport Reference

Platform constraints, supported GPU hardware, Thunderbolt 5 enclosure notes, and the `TinyGPU.app` DriverKit transport interface used by Cinder.

## 1. Host Platform (Apple Silicon + Thunderbolt 5)

| Property | Platform Requirement / Constraint |
|---|---|
| Host Architecture | Apple Silicon (`arm64`, 16 KiB VM and DART page granularity) |
| Interconnect | Thunderbolt 5 (`80 Gb/s`, ~6–7 GB/s PCIe Gen4×4 effective bandwidth) |
| System Integrity Protection | **Enabled** (no kext loading or custom-signed DriverKit extension required) |
| PCIe Atomics | Not supported over Thunderbolt 5 (upstream non-atomic firmware path is used) |
| BAR0 Aperture | `256 MiB` visible VRAM aperture (macOS exposes no Resizable BAR API) |
| Apple DART IOVA Window | `~2,047 MiB` total active DMA address space per client (`16 KiB` alignment) |

> **macOS `launchd` note:** When running Cinder as a background `launchd` LaunchAgent, store model files on internal storage rather than `/Volumes/*` to avoid headless macOS TCC external-volume permission prompts.

## 2. Supported eGPUs

### AMD Radeon AI PRO R9700 (RDNA 4, `gfx1201`)

| Property | Specification |
|---|---|
| PCI ID | `1002:7551` (Navi 48 / RDNA 4 / **`gfx1201`**), companion HDMI audio `1002:ab40` |
| Compute | 64 CUs (4,096 SPs), 128 RDNA 4 AI Accelerators (WMMA FP16/BF16/FP8/INT8) |
| Memory | 32 GB GDDR6 (256-bit, 640 GB/s) + 64 MB Infinity Cache |
| PCIe BAR Roles | BAR0: `256 MiB` VRAM aperture; BAR2: queue doorbells; BAR5: MMIO / HDP registers |

#### SMU PCIe DPM Constraint Over Thunderbolt 5

`cinderd` and `cinder_probe` clear `PP_PCIE_DPM_MASK` (`0x4`) on `amdgpu_pp_feature_mask` by default (`--no-pcie-dpm`). Leaving PCIe DPM enabled allows SMU `EnableAllSmuFeatures` to initiate a PCIe link-speed retrain across Intel `JHL9480` Thunderbolt 5 tunnels, which can drop the tunneled link. Keep `--no-pcie-dpm` enabled over Thunderbolt 5.

### NVIDIA GeForce RTX 3090 (Ampere, `sm_86`)

| Property | Specification |
|---|---|
| PCI ID | `10de:2204` (GA102 / Ampere / **`sm_86`**) |
| Compute | 82 SMs (10,496 CUDA cores), 328 3rd-gen Tensor Cores (`mma.sync.aligned.m16n8k16` FP16/BF16) |
| Memory | 24 GB GDDR6X (384-bit, 936 GB/s; ~24,270 MiB usable after GSP firmware carveout) |
| Userspace Driver | `cinderd --backend cuda` (or `--backend auto`) over unmodified `TinyGPU.app` via `libtinynv` (`third_party/macuda`) |
| Client Runtime & Kernels | `libcinder_cuda.dylib` over Cinder Wire v2 Path 3 + `build/engine/cuda_sm86_ops.cubin` |

#### NVIDIA GSP Firmware & Kernel Compilation

- Fetch the pinned `macuda` (`libtinynv`) runtime and SHA-256 verified external NVIDIA GSP firmware with `scripts/fetch-macuda.sh` (firmware is resolved externally via `--firmware-dir` / `CINDER_NVIDIA_FIRMWARE_DIR` / `CINDER_FIRMWARE_DIR`; no firmware blobs are committed to this repository).
- Compile Cinder's dual-target kernel tree to a `sm_86` cubin with `scripts/cinder-nvcc.sh -arch=sm_86 -o build/engine/cuda_sm86_ops.cubin` (or `make cubin`, using a local container runtime or optional `CINDER_NVCC_SSH=user@host`).
- Run single-GPU CUDA inference with `cinder-infer --mode single-cuda` or `cinder-serve --mode single-cuda` (CUDA Graph decode capture is enabled by default; pass `--no-cuda-graph` or `CINDER_NO_CUDA_GRAPH=1` to disable). Coordinate live RTX 3090 jobs with `cinder gpu --device cuda`.

## 3. Thunderbolt 5 Dock Notes (`Negent Dockr`)

The notes below apply to the optional **Negent Dockr** Thunderbolt 5 desk dock (an external hardware enclosure/dock; Cinder also works with other Thunderbolt 5 eGPU enclosures and ships an optional telemetry publisher in `tools/cinder_dock_agent.py` for its Negent Console v1 display):

- **Controller stack:** Intel `JHL9480` Thunderbolt 5 controller + Analogix `ANX7415`/`ANX7406` USB-PD controller.
- **Upstream host port:** Bottom rear USB-C port (closest to USB-A).
- **Troubleshooting — `ANX7415` boot-latch quirk:** Powering the dock on with a Thunderbolt 5 cable attached while no host completes USB-PD negotiation can wedge `ANX7415` (enumerating as Billboard device `1f29:7406` without PCIe tunneling). Always power the dock on with the dock-side TB5 port empty, or unplug and replug the dock end of the TB5 cable.
## 4. Stock Apple-Signed `TinyGPU.app` Transport (`org.tinygrad.tinygpu.driver2`)

Cinder uses the unmodified, Apple-signed, notarized `TinyGPU.app` PCIDriverKit extension (`TeamIdentifier=9YG3G8543N`), which matches PCI class `0x03000000` (`IOPCITunnelCompatible = true`) and registers IOService `"tinygpu"`. Install and activate it directly via `cinder runtime install tinygpu` (pinned download verified by SHA-256 and `codesign`, installed to `/Applications/TinyGPU.app` or `$CINDER_TINYGPU_APP`; approve in System Settings → General → Login Items & Extensions → Driver Extensions if prompted) and confirm with `cinder doctor`.

Direct `IOServiceOpen("tinygpu")` calls from other processes fail with `kIOReturnNotPermitted` (`0xe00002e2`) because `TinyGPU.app` holds `com.apple.developer.driverkit.userclient-access` for its own bundle. Instead, `src/tinygpu_bridge.c` spawns `/Applications/TinyGPU.app/Contents/MacOS/TinyGPU server <sock>` (overridable via `CINDER_TINYGPU_APP`) and communicates over its local Unix socket protocol (`CMD_MAP_BAR`, `CMD_MAP_SYSMEM_FD` via `SCM_RIGHTS` `MAP_SHARED`, `CMD_CFG_READ`/`WRITE`, `CMD_RESET`, `CMD_MMIO_READ`/`WRITE`).

### Underlying `IOUserClient` Capabilities

- **`CopyClientMemoryForType(type)`:**
  - `type < 6`: maps PCI BAR `type` (`0`, `2`, `5`) into `TinyGPU server`.
  - `type >= 6`: `CreateDMA(size=type)` — allocates a `16 KiB` DART-aligned `IOBufferMemoryDescriptor`, runs `IODMACommand::PrepareForDMA` (up to 32 scatter-gather segments), writes `[iova0, len0, ..., 0, 0]` at byte offset `IOVMPageSize` (`16384`), and returns the mapping.
- **`ExternalMethod` selectors (`TinyGPURPC`):** `ReadCfg`, `WriteCfg`, `Reset` (FLR with HotReset fallback), and `PrepareDMA`.

### Missing Hardware Primitives Bridged in Userspace

1. **No `UnprepareDMA` / `FreeDMA`:** DMA mappings stay alive in `TinyGPU.app` until the user client disconnects (`Stop_Impl`). Cinder prevents Apple DART IOVA exhaustion by suballocating all coherent/GTT buffers from a persistent, growable **DART Slab Pool** (`src/cinder_slab_pool.c`, `8 × 64 MiB` initial, growable up to `16 × 64 MiB = 1 GiB`).
2. **No MSI-X / `IOInterruptDispatchSource`:** `tinygpu_bridge` polls the GPU's GTT Interrupt Handler (IH) ring (`50 µs` default in `cinderd`) and invokes `amdgpu`'s IRQ handler directly via `linuxu_rt_inject_irq(0)`.

### Operational Safety, Power Limits & Multi-User Hosts

- **Never kill `TinyGPU.app` `.dext` directly:** Terminating a DriverKit `.dext` owning a live PCIe device can trigger an `IOPCIFamily` kernel panic. Stopping or restarting `cinderd` is safe because `TinyGPU.app` remains intact and releases client DMA records cleanly on socket disconnect.
- **SMU OverDrive & Power Cap Warning:** `cinderd` enables SMU OverDrive (`PP_OVERDRIVE_MASK`) by default so `cinder power` can adjust power caps, fan curves, and acoustic limits (pass `--no-overdrive` to disable OverDrive control). Raising power caps above the VBIOS default (`cinder power set <W> --allow-over-default`) or applying low fan curves increases thermal and PSU load on your eGPU enclosure. Verify enclosure PSU headroom and monitor junction/memory temperatures with `cinder status` after any change; persistent settings live in `~/.config/cinder/power.json` (`$CINDER_POWER_CONFIG`).
- **Multi-user `$CINDER_SOCKET` guidance:** By default, `cinderd` binds `/tmp/cinderd.sock` with mode `0600` (under a serialized `umask(0077)`), refuses to unlink non-sockets or sockets owned by another UID, and enforces same-UID access on every accepted client via `getpeereid()`. On shared multi-user Macs, set `CINDER_SOCKET` to a path inside a private `0700` directory (for example `$HOME/.cache/cinder/cinderd.sock`) so another local user cannot pre-create `/tmp/cinderd.sock`.
