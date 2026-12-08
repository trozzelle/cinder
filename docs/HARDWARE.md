# Hardware & Transport Reference

Platform constraints, supported GPU hardware, Thunderbolt 5 enclosure notes, and the boundary between Cinder and [`macrdna`](https://github.com/trozzelle/macrdna).

## 1. Host Platform (Apple Silicon + Thunderbolt 5)

| Property | Platform Requirement / Constraint |
|---|---|
| Host Architecture | Apple Silicon (`arm64`, 16 KiB VM and DART page granularity) |
| Interconnect | Thunderbolt 5 (`80 Gb/s`, ~6–7 GB/s PCIe Gen4×4 effective bandwidth) |
| System Integrity Protection | **Enabled** (no kext loading or custom-signed DriverKit extension required) |
| PCIe Atomics | Not supported over Thunderbolt 5 (device kernels avoid cross-PCIe atomics) |
| BAR0 Aperture | `256 MiB` visible VRAM aperture (macOS exposes no Resizable BAR API) |
| Apple DART IOVA Window | `~2,047 MiB` total active DMA address space per client (`16 KiB` alignment) |

> **macOS `launchd` note:** When running Cinder as a background `launchd` LaunchAgent, store model files on internal storage rather than `/Volumes/*` to avoid headless macOS TCC external-volume permission prompts.

## 2. Supported eGPU: AMD Radeon AI PRO R9700

| Property | Specification |
|---|---|
| PCI ID | `1002:7551` (Navi 48 / RDNA 4 / **`gfx1201`**), companion HDMI audio `1002:ab40` |
| Compute | 64 CUs (4,096 SPs), 128 RDNA 4 AI Accelerators (WMMA FP16/BF16/FP8/INT8) |
| Memory | 32 GB GDDR6 (256-bit, 640 GB/s) + 64 MB Infinity Cache |
| PCIe BAR Roles | BAR0: `256 MiB` VRAM aperture; BAR2: queue doorbells; BAR5: MMIO / HDP registers |

## 3. Thunderbolt 5 Dock Notes (`Negent Dockr`)

The notes below apply to the optional **Negent Dockr** Thunderbolt 5 desk dock (an external hardware enclosure/dock; Cinder also works with other Thunderbolt 5 eGPU enclosures and ships an optional telemetry publisher in `tools/cinder_dock_agent.py` for its Negent Console v1 display):

- **Controller stack:** Intel `JHL9480` Thunderbolt 5 controller + Analogix `ANX7415`/`ANX7406` USB-PD controller.
- **Upstream host port:** Bottom rear USB-C port (closest to USB-A).
- **Troubleshooting — `ANX7415` boot-latch quirk:** Powering the dock on with a Thunderbolt 5 cable attached while no host completes USB-PD negotiation can wedge `ANX7415` (enumerating as Billboard device `1f29:7406` without PCIe tunneling). Always power the dock on with the dock-side TB5 port empty, or unplug and replug the dock end of the TB5 cable.
- **Telemetry collector:** `tools/cinder_dock_agent.py` combines macOS host stats, `macrdna-stat --json` GPU telemetry (default socket `$MACRDNA_SOCKET` or `/tmp/macrdnad.sock`), and `cinder-serve` `/v1/status` + `/metrics`.

## 4. `macrdna` Driver & Shared-Memory Transport Boundary

All low-level AMD RDNA 4 driver, `TinyGPU.app` (`org.tinygrad.tinygpu.driver2`) PCIDriverKit bridging, DART slab pool suballocation, SMU PCIe DPM (`PP_PCIE_DPM_MASK`) handling, OverDrive power/fan management, and HIP 7 runtime plumbing live in [`trozzelle/macrdna`](https://github.com/trozzelle/macrdna).

Cinder interacts with `macrdna` through three narrow seams:

1. **Zero-copy Metal ↔ R9700 fabric (`<macrdna/metal.h>`, `libmacrdna_metal.dylib`):** Wraps `16 KiB`-aligned `MAP_SHARED` DART GTT slabs into zero-copy `MTLBuffer`s and provides the cross-GPU handoff ring used by dual-GPU topologies.
2. **HIP 7 runtime (`libamdhip64.dylib` + `macrdna-hipcc`):** Dynamically loaded by `engine/backend_hip.cpp` at runtime for R9700 `gfx1201` execution (`r9700_ops.hsaco`).
3. **Daemon telemetry (`macrdna-stat --json`):** Queried by `cinder` CLI commands (`doctor`, `serve`, `infer`, `chat`, `scope --standalone`, `service`) and `tools/cinder_dock_agent.py` over `$MACRDNA_SOCKET` (default `/tmp/macrdnad.sock`).

### Operational Safety Notes

- **Never kill `TinyGPU.app` `.dext` directly:** Terminating a DriverKit `.dext` owning a live PCIe device can trigger an `IOPCIFamily` kernel panic. Stopping or restarting `macrdnad` via `macrdna` is safe because `TinyGPU.app` remains intact and releases client DMA records cleanly on socket disconnect.
- **OverDrive & power limits:** Raising R9700 power caps above VBIOS defaults (`macrdna power set <W> --allow-over-default`) or applying low fan curves increases thermal and PSU load on your eGPU enclosure. Verify enclosure PSU headroom and monitor temperatures with `macrdna status`.
- **Multi-user socket isolation:** On shared multi-user Macs, configure `MACRDNA_SOCKET` inside a user-private `0700` directory (for example `$HOME/.cache/macrdna/macrdnad.sock`). See `trozzelle/macrdna` documentation for full `macrdnad` hardening details.
