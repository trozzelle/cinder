# AGENTS.md — Weight Formats (`src/formats/`)

`src/formats/` is a **zero-GPU L2 library** (`cinder_formats`) implementing ADR 0002 weight container loaders, Hugging Face config reconciliation, LoRA loading, and `ModelStore` materialization.

## Non-Negotiable Invariants

1. **Zero-GPU Compile Isolation (ADR 0006):**
   - Never include Metal, HIP, CUDA, Objective-C++, `<macrdna/...>`, or anything from `src/{backend,modalities,runtime,scope,server}/`.
   - Allowed sibling layers: `src/base/`, `src/core/`, `src/quant/`.
2. **Pure `GgmlType` & Format Encapsulation (ADR 0002):**
   - Never add non-GGUF enum IDs (`>= 100`) to `enum class GgmlType` (`src/core/model_config.h`).
   - Only format-owning modules (`gguf.*`, `fitq_store.*`, `*_safetensors.*`) may reference `WeightFormat::*`; `safetensors_hf.*`, `hf_config.*`, `model_store.*`, and `model_weight_manifest.*` MUST remain format-agnostic.
3. **Loader Isolation & Reuse:**
   - Reuse `SafetensorsHfArchive` (`src/formats/safetensors_hf.{h,cpp}`) for new safetensors-backed formats and register detection only in `open_model_store()` (`src/formats/model_store.cpp`).
   - Never cross-include between `gguf.*`, `hf_config.*`, `safetensors_hf.*`, `fitq_store.*`, and sibling `*_safetensors.*` loaders.
4. **Native Multi-Plane Materialization:**
   - Expose multi-plane / 2D tiled formats via `ModelStore::materialize_bundle()` using `PlaneLayout` (`RowMajor`, `Tiled2D`, `InputVec`, `OutputVec`, `OpaqueBlob`); fail fast with `-ENOTSUP` in `materialize_tensor()` for non-1-plane formats without boot-time 1D repacking.
5. **LOC Ceiling & Mechanical Guards:**
   - New files MUST stay `<= 800` LOC; legacy files in `tools/loc_budget.json` may only shrink.
   - Verify with `make check-format-seams check-architecture`.
