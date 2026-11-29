# AGENTS.md — Cinder Workspace Guide

Cinder builds a zero-SIP userspace AMD RDNA 4 (`amdgpu` + `amdkfd`) runtime and LLM inference stack on Apple Silicon Macs over Thunderbolt 5, starting with an **AMD Radeon AI PRO R9700 (`1002:7551`, `gfx1201`)** attached to an **Apple M5 Ultra Mac Studio** (`ssh studio`).

## Hardware & Host Invariants (Do Not Re-Derive)

1. **Target Machine (`ssh studio`, `adas-Mac-Studio.local`):**
   - Apple **M5 Ultra** (`Mac17,15`), 36 CPU cores, **80-core Metal 4 GPU**, **256 GB unified memory (~1.2 TB/s)**, macOS `27.2.1` (`26B131`), Xcode `27.2` (`27B52`).
   - Homebrew tools live in `/opt/homebrew/bin` (not always on non-login SSH `PATH`; export `PATH="/opt/homebrew/bin:$PATH"` in scripts).
   - **SIP stays ENABLED** for Stage 0. Never ask to modify or re-sign `TinyGPU.app` unless Stage 0 formally fails its fallback gate.
2. **eGPU & Dock Hardware (`Negent Dockr` + `R9700`):**
   - GPU: **AMD Radeon AI PRO R9700** (`pci1002,7551`, rev `0xc0`, `gfx1201` / Navi 48, 64 CUs, 32 GB GDDR6 @ 640 GB/s, 64 MB Infinity Cache) + HDMI audio `pci1002,ab40@0,1`.
   - Dock: `NEGENT DOCKR 0007 ver1.0` + `2623_0005` + `JH-9001` (`JHL9480` TB5 + `ANX7415` PD), negotiated at **80 Gb/s** (`TBGAA`).
   - **Bottom rear USB-C (closest to USB-A)** = TB5 Upstream Host port.
   - **`ANX7415` Boot-Latch Quirk:** Powering the dock on with a TB5 cable attached while no host completes PD negotiation wedges `ANX7415` (`1f29:7406`). Always power on with the dock-side TB5 port empty, or unplug/replug the dock end.
   - **PCIe / TB5 Constraints:** No PCIe atomics over TB5 (use upstream non-atomic firmware path); **256 MiB BAR0 aperture** (no ReBAR API); **~2,047 MiB Apple DART IOVA window** (`16 KB` DART page granularity).
3. **Stock Apple-Signed `TinyGPU.app` Invariants (`org.tinygrad.tinygpu.driver2`):**
   - Treated as an **immutable, unmodified Apple-signed binary** (`TeamIdentifier=9YG3G8543N`).
   - Supported `IOUserClient` primitives: `CopyClientMemoryForType(0..5)` (BAR map), `CopyClientMemoryForType(size >= 6)` (`CreateDMA`), `ReadCfg`, `WriteCfg`, `Reset` (FLR → HotReset), `PrepareDMA` (`>= 4097` bytes, up to 32 DART segments).
   - **Critical gotcha:** Stock `TinyGPU.app` has **NO `UnprepareDMA`/`FreeDMA`** selector (DMA handles release only on `IOUserClient` close) and **NO MSI-X interrupt source**. All `linuxu` DART allocations MUST suballocate from a fixed recycled slab pool; all `amdgpu` interrupts MUST be driven by userspace IH-ring polling.
4. **Upstream Submodule Hygiene (`mac_linuxgpu`):**
   - Keep `third_party/mac_linuxgpu` unmodified (or track minimal patches explicitly). Build host-mode `libmacamgdu.a` via `make lib` and link Cinder's `tinygpu_bridge` against it.

## Evidence & Verification Discipline

- Never claim hardware bring-up without live output from the R9700 on `studio`.
- Never kill a DriverKit `.dext` process directly (`IOPCIFamily` panic risk); restarting Cinder's userspace probe/daemon is safe because unmodified `TinyGPU.app` stays alive and `Stop_Impl` cleans up client DMA handles.

## Git Workflow

- Base branch is `main`. Develop non-trivial changes on feature branches (`feat/<topic>`, `spike/<topic>`).
- Never commit local-only notes, plans, or session logs; keep them under `.superpowers/` (excluded via `.git/info/exclude`).
