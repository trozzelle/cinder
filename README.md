# Cinder

Zero-SIP userspace AMD RDNA 4 (`amdgpu` + `amdkfd`) runtime and LLM inference stack for Apple Silicon Macs over Thunderbolt 5.

## Thesis

Apple Silicon Macs have Thunderbolt 5 (`80 Gb/s`) but no native AMD GPU driver. Existing full-driver bring-ups (`mac_linuxgpu`) require either an Apple-gated `com.apple.developer.driverkit.transport.pci` entitlement or disabling System Integrity Protection (SIP), and suffer from `IOPCIFamily` kernel panics if the `.dext` crashes while owning a PCIe device.

**Cinder** keeps **stock, Apple-signed, notarized `TinyGPU.app`** unmodified as a thin PCIe/BAR/DART transport (so **SIP stays enabled**) and runs upstream Linux `amdgpu` + `amdkfd` + DRM/TTM (`mac_linuxgpu`'s host-built `linuxu`) in a normal macOS userspace process (`cinderd`), targeting:

1. **Stage 0 (active spike):** Prove unmodified upstream `amdgpu_pci_probe` + firmware load + IP discovery + KFD/SDMA/GFX12 bring-up on a live **AMD Radeon AI PRO R9700 (`1002:7551` / `gfx1201`)** over stock `TinyGPU.app` on an **M5 Ultra Mac Studio** with SIP enabled.
2. **Stage 1 (inference frontier):** Serve **Inkling 2 Mini** (26.4B looped MoE) at SOTA speed on the R9700 over macOS (`libamdf` / Loom, Mesa RADV Vulkan, or TensorFold), and explore **zero-copy `IOSurface` / `MTLBuffer` ↔ R9700 DART DMA** for heterogeneous M5 Ultra + R9700 serving.

## Layout

- `AGENTS.md` — concise hardware, host, and engineering invariants.
- `CONTEXT.md` — canonical project terminology and architectural boundaries.
- `docs/HARDWARE.md` — verified Negent Dockr TB5, R9700 (`gfx1201`), Mac Studio (`M5 Ultra`), and stock `TinyGPU.app` ABI facts.
- `docs/research/2026-11-radeon-r9700-macos-landscape-and-directions.md` — November 2026 ecosystem survey and research roadmap.
- `src/` — `tinygpu_bridge` and Stage 0 probe / daemon sources.
- `scripts/` — build, sync, and live hardware validation helpers.
