# Cinder

Zero-SIP userspace AMD RDNA 4 (`amdgpu` + `amdkfd`) runtime and LLM inference stack for Apple Silicon Macs over Thunderbolt 5.

## Thesis

Apple Silicon Macs have Thunderbolt 5 (`80 Gb/s`) but no native AMD GPU driver. Existing full-driver bring-ups (`mac_linuxgpu`) require either an Apple-gated `com.apple.developer.driverkit.transport.pci` entitlement or disabling System Integrity Protection (SIP), and suffer from `IOPCIFamily` kernel panics if the `.dext` crashes while owning a PCIe device.

**Cinder** keeps **stock, Apple-signed, notarized `TinyGPU.app`** unmodified as a thin PCIe/BAR/DART transport (so **SIP stays enabled**) and runs upstream Linux `amdgpu` + `amdkfd` + DRM/TTM (`mac_linuxgpu`'s host-built `linuxu`) in a normal macOS userspace process (`cinderd`), targeting:

1. **Stage 0 (PASSED 2026-11-28):** Verified unmodified upstream `amdgpu 3.64.0` + `amdkfd` full hardware bring-up (IP discovery, ATOM VBIOS, 32,624 MiB VRAM / 512 MiB GART, PSP v14.0.3, SMU v14.0.3, MES v12, KFD node `1002:7551`, 64 active CUs, GFX/Compute/SDMA0/SDMA1/VCN/JPEG rings, peak `9.65 MiB` DART usage, `2,200+` polled IH interrupts) on a live **AMD Radeon AI PRO R9700 (`1002:7551` / `gfx1201`)** over stock `TinyGPU.app` on an **M5 Ultra Mac Studio** with SIP enabled.
2. **Stage 1 (next):** Real GPU compute (`cinderd` daemon exposing `libhsa-runtime64.dylib` + `libmlg_drm` / Mesa RADV Vulkan + `libamdf` / Loom) targeting SOTA **Inkling 2 Mini** serving on R9700 and zero-copy `IOSurface` / `MTLBuffer` ↔ R9700 DART DMA for heterogeneous M5 Ultra + R9700 serving.

## Quick Run (on `studio`)

```sh
make lib-cinder   # one-time: builds third_party/mac_linuxgpu/build-cinder/libmacamgdu-cinder.a
make probe        # builds build/cinder_probe
./build/cinder_probe --reset --no-pcie-dpm
```

## Layout

- `AGENTS.md` — concise hardware, host, and engineering invariants.
- `CONTEXT.md` — canonical project terminology and architectural boundaries.
- `docs/HARDWARE.md` — verified Negent Dockr TB5, R9700 (`gfx1201`), Mac Studio (`M5 Ultra`), and stock `TinyGPU.app` ABI facts.
- `docs/research/2026-11-radeon-r9700-macos-landscape-and-directions.md` — November 2026 ecosystem survey and research roadmap.
- `src/` — `tinygpu_bridge` and Stage 0 probe / daemon sources.
- `scripts/` — build, sync, and live hardware validation helpers.
