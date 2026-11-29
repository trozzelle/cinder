# Hardware & Transport Reference

Verified facts for the Cinder development rig (captured 2026-11-28).

## 1. Host: Mac Studio (`ssh studio`, `adas-Mac-Studio.local`)

| Property | Observed Value |
|---|---|
| Model | Mac Studio (`Mac17,15`, `Z1U500038LL/A`) |
| SoC | Apple **M5 Ultra** — 36 CPU cores (12 Super, 24 Performance), **80-core Metal 4 GPU** |
| Unified Memory | **256 GB** (~1.2 TB/s) |
| OS / SDK | macOS `27.2.1` (`26B131`), Xcode `27.2` (`27B52`) |
| Thunderbolt 5 | Active `80 Gb/s` link on Receptacle 4 (`TBGAA`) |
| SIP | **Enabled** (preserved by Stage 0) |

## 2. eGPU: AMD Radeon AI PRO R9700

| Property | Value |
|---|---|
| PCI ID | `1002:7551` (rev `0xc0`, subsystem `1043:0626`), HDMI audio `1002:ab40@0,1` |
| Architecture | RDNA 4 / Navi 48 / **`gfx1201`** |
| Compute | 64 CUs (4,096 SPs), 128 RDNA 4 AI Accelerators (WMMA FP16/BF16/FP8/INT8) |
| Memory | **32 GB GDDR6** (256-bit, **640 GB/s**) + **64 MB Infinity Cache** |
| BAR Layout (macOS TB5) | BAR0: `256 MiB` VRAM aperture (no ReBAR API); BAR2: doorbells; BAR5: MMIO registers |
| Platform Limits | No PCIe atomics over TB5; ~2,047 MiB Apple DART IOVA window; 16 KB DART page size |

## 3. Thunderbolt 5 Dock (`Negent Dockr`)

- **Boards:** Backplane `NEGENT DOCKR 0007 ver1.0`, TB5 Carrier `2623_0005`, Controller Daughterboard `JH-9001` (Intel `JHL9480` NVM `67.81` + Analogix `ANX7415`/`ANX7406` USB-PD).
- **Upstream Host Port:** Bottom rear USB-C port (closest to USB-A).
- **`ANX7415` Boot-Latch Quirk:** Powering the dock on with a TB5 cable connected while no host completes PD negotiation wedges `ANX7415` (Billboard `1f29:7406`). Power on with the dock-side TB5 port empty, or unplug/replug the dock end.

## 4. Stock Apple-Signed `TinyGPU.app` ABI (`org.tinygrad.tinygpu.driver2`)

Signed by `Developer ID Application: tinygrad, Corp. (9YG3G8543N)` (notarized Mar 31, 2026). Matches PCI class `0x03000000` (`IOPCITunnelCompatible = true`), registering IOService name `"tinygpu"`.

### Exposed `IOUserClient` Operations
- **`CopyClientMemoryForType(type)`:**
  - `type < 6`: maps PCI BAR `type` (`0`, `2`, `5`) into the calling process.
  - `type >= 6`: `CreateDMA(size=type)` — allocates an `IOBufferMemoryDescriptor` (16 KB DART-aligned), runs `IODMACommand::PrepareForDMA` (up to 32 segments), writes `[iova0, len0, ..., 0, 0]` at byte offset `IOVMPageSize` (`16384`) of the buffer, and returns the buffer mapping.
- **`ExternalMethod` selectors (`TinyGPURPC`):**
  - `ReadCfg` (scalar in: `[off, size]` → scalar out: `[val]`)
  - `WriteCfg` (scalar in: `[off, size, val]`)
  - `Reset` (`kIOPCIDeviceResetTypeFunctionReset` → fallback `kIOPCIDeviceResetTypeHotReset`)
  - `PrepareDMA` (struct in descriptor: buffer `>= 4097` bytes; struct out descriptor: `>= 4097` bytes receiving `[iova0, len0, ..., 0, 0]`)

### Missing Primitives Handled in Userspace by `tinygpu_bridge`
1. **No `UnprepareDMA` / `FreeDMA`:** All `CreateDMA` / `PrepareDMA` records stay in `ivars->dmas[]` until the `IOUserClient` closes (`Stop_Impl`). `tinygpu_bridge` avoids DART exhaustion via a pre-allocated slab pool.
2. **No MSI-X / `IOInterruptDispatchSource`:** `tinygpu_bridge` polls the GPU's in-memory IH ring (`ih->wptr != ih->rptr`) and invokes `amdgpu`'s registered IRQ handler directly.
