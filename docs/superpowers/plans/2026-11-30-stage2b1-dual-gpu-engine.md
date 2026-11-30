# Stage 2b.1 Dual-GPU Inference Engine (`cinder-infer`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify `build/cinder-infer`, a lean C++20/ObjC++ dual-GPU GGUF inference engine supporting modern **Qwen3.5 / Qwen3.6 hybrid Gated DeltaNet + Full Attention** (`qwen35`) and classic `llama`/`qwen2`/`qwen3` models on Apple Silicon Metal 4 + AMD Radeon AI PRO R9700 (`gfx1201`) HIP 7 over Stage 2a's `libcinder_metal` + `cinder_metal_ring` zero-copy fabric across all 5 modes (`single-metal`, `single-hip`, `layer-split`, `speculative`, `prefill-decode`).

**Architecture:** One symmetric `ComputeBackend` virtual interface (`engine/backend.h`) is implemented identically by `CpuRefBackend` (FP32 offline parity oracle), `MetalBackend` (Metal 4 MSL over `libcinder_metal.dylib`), and `HipBackend` (`dlopen` `libamdhip64.dylib` + `gfx1201` `.hsaco` via `scripts/cinder-hipcc.sh`). All 5 execution modes live in `DualGpuEngine` (`engine/scheduler.cpp`) over one `mmap` GGUF v2/v3 loader (`engine/gguf.cpp`) and self-contained BPE/SPM tokenizer (`engine/tokenizer.cpp`).

**Tech Stack:** C++20 (`clang++ -std=c++20 -Wall -Wextra -Werror`), Objective-C++ (`-ObjC++ -fno-objc-arc`), Metal Shading Language (`.metal`), AMDGPU HIP (`gfx1201` `.hip` → `.hsaco` via `scripts/cinder-hipcc.sh`), Stage 2a `libcinder_metal.dylib` + `cinder_metal_ring`, `libamdhip64.dylib` via `dlopen`, ASan/UBSan.

## Global Constraints

- **SIP stays enabled**; never modify `TinyGPU.app`, `third_party/mac_linuxgpu`, or `cinder_wire` v2.
- **Zero compile/link dependency on ROCm/HIP:** `build/cinder-infer` links `libcinder_metal.dylib` (`Metal` + `Foundation`) and loads `libamdhip64.dylib` via `dlopen` so CPU + Metal builds and tests run on any Apple Silicon Mac without an eGPU.
- **HIP async & threading discipline:** `HipBackend` MUST use `hipStreamNonBlocking` (`flags = 1`) + `hipEventDisableTiming` (`flags = 2`), NEVER synchronous `hipMemcpy`, and call `hipSetDevice(0)` on every worker thread.
- **Metal batching discipline:** `MetalBackend` encodes an entire `run_layer_range()` into ONE `MTLCommandBuffer` (no per-layer host sync) and uses explicit `@autoreleasepool` + `-fno-objc-arc`.
- **GGUF quantization coverage:** `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q6_K` must match between CPU, Metal, and HIP (`< 1e-3` max abs logit error on synthetic parity; `< 2e-3` and identical greedy tokens on real GGUFs).
- **Zero DART leak:** Every live mode must finish with `delta = 0.0 MiB` DART usage in `cinder-stat`.
- **Compiler hygiene:** `-Wall -Wextra -Werror`, zero personal paths or hostnames in source, docs, or commits.

---

## Parallel Wave Map

| Wave | Workstreams / Files | Parallelizable? |
| --- | --- | --- |
| **Wave 0** | Lock shared headers: `engine/model_config.h`, `engine/gguf.h`, `engine/tokenizer.h`, `engine/backend.h`, `engine/scheduler.h` | Sequential (2 min, coordinator) |
| **Wave 1** | **A:** `engine/gguf.cpp` + `engine/tokenizer.cpp` + `tests/test_engine_gguf.cpp`<br>**B:** `engine/backend_cpu.cpp` + `engine/scheduler.cpp` + `engine/main.cpp`<br>**C:** `engine/kernels/metal_ops.metal` + `engine/backend_metal.mm` | **3 parallel subagents** (strictly disjoint files) |
| **Wave 1 Gate** | `Makefile` wiring + `tests/test_engine_parity.cpp` (`CpuRef` vs `Metal` on `qwen3` + 4-layer `qwen35` hybrid, all 5 modes) + ASan/UBSan | Batch review & verify (coordinator) |
| **Wave 2** | **D:** `engine/kernels/r9700_ops.hip` + `engine/backend_hip.cpp`<br>**Live Gate:** Compile `r9700_ops.hsaco`, test real `Qwen3.5-0.8B` + `Qwen3.5-9B` GGUFs on M5 Ultra + R9700 across all 5 modes + `cinder-stat` leak check | Subagent D → live run (coordinator) |
| **Wave 3** | Update `README.md`, `CONTEXT.md`, `docs/DESIGN.md` + full regression suite | Coordinator |

---

### Task 1 (Wave 0): Lock Shared Engine Headers

**Files:**
- Create: `engine/model_config.h`
- Create: `engine/gguf.h`
- Create: `engine/tokenizer.h`
- Create: `engine/backend.h`
- Create: `engine/scheduler.h`

**Interfaces:**
- Produces all shared structs, enums, and class interfaces consumed in parallel by Wave 1A/1B/1C and Wave 2D:
  - `enum class ArchKind { Llama, Qwen2, Qwen3, Qwen35 }`
  - `enum class LayerKind { FullAttention, LinearAttention }`
  - `enum class GgmlType : uint32_t { F32 = 0, F16 = 1, Q8_0 = 8, Q4_K = 12, Q6_K = 14, BF16 = 30 }`
  - `struct ModelConfig` (dimensions, RoPE params, `full_attention_interval`, `std::vector<LayerKind> layer_kinds`, Qwen3.5 linear-attention dims `ssm_conv_kernel`, `ssm_state_size`, `ssm_group_count`, `ssm_inner_size`, `ssm_time_step_rank`, `has_attn_output_gate`, `tied_embeddings`)
  - `struct TensorView { std::string name; GgmlType type; uint32_t ndims; uint64_t dims[4]; const uint8_t *data; size_t nbytes; }`
  - `class GgufFile` (`open`, `close`, metadata getters, `find_tensor`, `parse_model_config`)
  - `class Tokenizer` (`load_from_gguf`, `encode`, `decode_token`, `decode`, `format_chat_prompt`, `bos_id`, `eos_id`, `is_eos`)
  - `class ComputeBackend` (exact 13-method virtual contract from Spec Section 4.1) + factory declarations (`create_cpu_backend`, `create_metal_backend`, `create_hip_backend`)
  - `enum class ExecMode { SingleCpu, SingleMetal, SingleHip, LayerSplit, Speculative, PrefillDecode }`
  - `struct EngineOptions` & `struct RunStats` & `class DualGpuEngine`

- [ ] **Step 1: Write all 5 headers cleanly and syntax-check under C++20 (`-Wall -Wextra -Werror`)**

Run:
```bash
c++ -std=c++20 -Wall -Wextra -Werror -Isrc -Iengine -x c++ -fsyntax-only - <<'EOF'
#include "model_config.h"
#include "gguf.h"
#include "tokenizer.h"
#include "backend.h"
#include "scheduler.h"
EOF
```
Expected: exit 0, zero warnings.

- [ ] **Step 2: Commit Wave 0 headers**

```bash
git add engine/model_config.h engine/gguf.h engine/tokenizer.h engine/backend.h engine/scheduler.h
git commit -m "Add Stage 2b.1 shared engine headers (GGUF, tokenizer, ComputeBackend, scheduler)"
```

---

### Task 2 (Wave 1A — Parallel): GGUF v2/v3 Reader, Block Quant Helpers & BPE/SPM Tokenizer

**Files:**
- Create: `engine/gguf.cpp`
- Create: `engine/tokenizer.cpp`
- Create: `tests/test_engine_gguf.cpp`

**Interfaces:**
- Consumes: `engine/model_config.h`, `engine/gguf.h`, `engine/tokenizer.h`.
- Produces: Complete `GgufFile` and `Tokenizer` implementations + offline ASan/UBSan test suite (`tests/test_engine_gguf.cpp`).

- [ ] **Step 1: Implement `engine/gguf.cpp`**
  - `mmap`-backed zero-copy GGUF v2/v3 reader verifying magic `"GGUF"`, version `2..3`, bounds-checked KV metadata parsing (all 13 GGUF value types including nested arrays), alignment (`general.alignment`, default `32`), overflow-safe tensor offset/size validation against file size.
  - `parse_model_config()`: maps `general.architecture` (`"llama"`, `"qwen2"`, `"qwen3"`, `"qwen35"`), extracts `<arch>.block_count`, `embedding_length`, `feed_forward_length`, `attention.head_count`, `attention.head_count_kv`, `attention.key_length`, `attention.value_length`, `attention.layer_norm_rms_epsilon`, `rope.freq_base`, `rope.dimension_count`, `full_attention_interval`, and `qwen35` SSM keys (`ssm.conv_kernel`, `ssm.state_size`, `ssm.group_count`, `ssm.inner_size`, `ssm.time_step_rank`), with robust fallback inferring dimensions directly from tensor shapes (`blk.0.ssm_conv1d.weight`, `blk.3.attn_q.weight`, etc.) when optional metadata keys are omitted.
  - Detects `layer_kinds[l]` by checking `find_tensor("blk." + l + ".ssm_conv1d.weight")` vs `full_attention_interval`, detects `has_attn_output_gate` when `attn_q.weight` output dim equals `2 * n_head * head_dim`, and detects `tied_embeddings` when `output.weight` is absent.

- [ ] **Step 2: Implement `engine/tokenizer.cpp`**
  - Loads vocab tokens, optional scores, optional merges, token types, and special IDs (`bos`, `eos`, `eot`, `<|im_end|>`, `<|endoftext|>`) from `GgufFile`.
  - Implements GPT-2 byte-level BPE (`gpt2`, with exact 256-byte unicode-to-byte table + merge priority map for Qwen2.5/Qwen3/Qwen3.5) and SentencePiece Unigram/BPE (`llama`, with `▁` space prefix).
  - Implements `format_chat_prompt()` supporting ChatML (`qwen2`/`qwen3`/`qwen35`) and Llama-3 templates.

- [ ] **Step 3: Write and run `tests/test_engine_gguf.cpp` (plain + ASan/UBSan)**
  - Synthesizes valid in-memory/temp GGUF v3 files for both `qwen3` (all 6 quant types `F32`/`F16`/`BF16`/`Q8_0`/`Q4_K`/`Q6_K`) and 4-layer `qwen35` hybrid (3 `LinearAttention` + 1 `FullAttention`), verifies metadata/tensor views/layer kinds/GPT-2 BPE + SPM encode/decode round-trip, and tests truncated/corrupt GGUF rejection without UB or leaks.

---

### Task 3 (Wave 1B — Parallel): CPU Reference Backend, 5-Mode Dual-GPU Scheduler & CLI

**Files:**
- Create: `engine/backend_cpu.cpp`
- Create: `engine/scheduler.cpp`
- Create: `engine/main.cpp`

**Interfaces:**
- Consumes: `engine/model_config.h`, `engine/gguf.h`, `engine/tokenizer.h`, `engine/backend.h`, `engine/scheduler.h`, `src/cinder_metal.h`, `src/cinder_metal_ring.h`, `src/cinder_metal_hip.h`.
- Produces:
  - `create_cpu_backend()`: exact FP32 reference implementation of all 10 ops (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_K`/`Q6_K` exact `ggml` super-block dequantization, RMSNorm, QK-norm, NeoX/interleaved partial RoPE, GQA + output gate, causal `k=4` conv1d + SiLU, Gated DeltaNet `S = exp(-exp(A_log)*softplus(alpha+dt_bias))*S + beta*k*(v - S^T k)`, SwiGLU, residual, snapshot/rollback, zero-copy `cinder_metal_buf_t` `cpu_ptr` read/write).
  - `DualGpuEngine` (`engine/scheduler.cpp`): implements all 5 modes (`SingleCpu`/`SingleMetal`/`SingleHip`, `LayerSplit` with 4-slot pipelined prefill + single-hop decode, `Speculative` with exact greedy & Leviathan rejection sampling + recurrent DeltaNet snapshot/rollback, `PrefillDecode` with 4-slot overlapped per-layer KV + DeltaNet state streaming), greedy + top-k/top-p/temperature sampler, and structured timing telemetry.
  - `engine/main.cpp`: CLI parser (`--model`, `--draft-model`, `--mode`, `--split-layer`, `--first-gpu`, `--prefill-gpu`, `--decode-gpu`, `--draft-tokens`, `--prompt`, `--chat`, `--raw`, `--max-tokens`, `--context`, `--temp`, `--top-p`, `--top-k`, `--seed`, `--wire-f32`, `--hip-lib`, `--hsaco`, `--dump-logits`).

- [ ] **Step 1: Implement `engine/backend_cpu.cpp`** with exact `ggml` `Q4_K` / `Q6_K` / `Q8_0` / `F16` / `BF16` dequantization formulas and exact `qwen35` Gated DeltaNet recurrence.
- [ ] **Step 2: Implement `engine/scheduler.cpp` and `engine/main.cpp`** supporting all modes cleanly (allocating the shared zero-copy arena via `cinder_metal_hip_alloc` when HIP is active, or `shm_open` + `cinder_metal_buf_wrap` when running CPU↔Metal or Metal↔Metal offline!).
- [ ] **Step 3: Compile-check `backend_cpu.cpp`, `scheduler.cpp`, `main.cpp` cleanly under `-std=c++20 -Wall -Wextra -Werror`.**

---

### Task 4 (Wave 1C — Parallel): Apple Silicon Metal 4 Backend & MSL Kernels

**Files:**
- Create: `engine/kernels/metal_ops.metal`
- Create: `engine/backend_metal.mm`

**Interfaces:**
- Consumes: `engine/model_config.h`, `engine/gguf.h`, `engine/backend.h`, `src/cinder_metal.h`.
- Produces: `create_metal_backend(cinder_metal_ctx_t *mctx)` implementing all 13 `ComputeBackend` methods over Metal 4 (`-fno-objc-arc`, explicit `@autoreleasepool`).

- [ ] **Step 1: Implement `engine/kernels/metal_ops.metal`** containing all 10 symmetric kernels:
  - `embed_lookup_{f32,f16,bf16,q8_0,q4_k,q6_k}`
  - `rmsnorm_f32` (32-lane SIMDgroup reduction)
  - `linear_proj_{f32,f16,bf16,q8_0,q4_k,q6_k}` (1 SIMDgroup per output row for decode/batched GEMV+GEMM, optional fused bias, FP32 accumulation matching `backend_cpu.cpp` bit-for-bit on block dequant)
  - `qk_norm_rope_kv_write` (fused optional per-head QK-RMSNorm + partial NeoX/interleaved RoPE + FP16 KV append)
  - `gqa_attention_f32` (causal multi-head GQA over FP16 KV cache + online FP32 softmax + optional `sigmoid(gate)` output gating)
  - `conv1d_silu_f32` (causal depthwise `k=4` conv + rolling 3-token state update + SiLU, supporting `n_tokens >= 1`)
  - `gated_delta_net_f32` (per-head L2-normalized Q/K, softplus + `ssm_a` exponential decay, sigmoid `beta`, rank-1 `S` update, `S^T q` readout, gated RMSNorm `ssm_norm * silu(gate)`)
  - `swiglu_mul_f32`, `residual_add_f32`, `cast_f32_to_f16`, `cast_f16_to_f32`
- [ ] **Step 2: Implement `engine/backend_metal.mm`**
  - Embeds or loads `engine/kernels/metal_ops.metal` cleanly at `load_model()` time (compiled once via `[device newLibraryWithSource:...]`).
  - Uploads layer weights `[layer_start, layer_end)` into `MTLResourceStorageModeShared`/`Private` `MTLBuffer`s; allocates FP16 KV cache + recurrent `(conv_state, delta_S)` + snapshot buffers.
  - Encodes all layers in `run_layer_range()` into **one `MTLCommandBuffer`** (zero per-layer CPU round-trips).
  - `write_hidden_to_shared` / `read_hidden_from_shared` and `export_layer_state` / `import_layer_state` operate directly on `(id<MTLBuffer>)info.mtl_buffer` at `byte_offset` with zero CPU copies!
- [ ] **Step 3: Compile-check `engine/backend_metal.mm` cleanly (`clang++ -ObjC++ -fno-objc-arc -std=c++20 -Wall -Wextra -Werror`) and verify MSL compiles cleanly via `xcrun metal` or runtime compile.**

---

### Task 5 (Wave 1 Gate — Coordinator): `Makefile` Wiring, Offline Parity Suite & Wave 1 Commit

**Files:**
- Create: `tests/test_engine_parity.cpp`
- Modify: `Makefile`

- [ ] **Step 1: Write `tests/test_engine_parity.cpp`**
  - Generates two deterministic tiny synthetic GGUF v3 models:
    1. **Synthetic `qwen3`** (2 layers, `d=64`, `n_head=4`, `n_kv=2`, `head_dim=16`, `ffn=128`, `vocab=128`, QK-norm, NeoX RoPE) tested across `F16`, `Q8_0`, `Q4_K`, and `Q6_K` weights!
    2. **Synthetic `qwen35` hybrid** (4 layers: 3 Gated DeltaNet `LinearAttention` + 1 Gated `FullAttention`, `d=64`, `linear_heads=4`, `linear_dim=16`, `conv_k=4`, `attn_output_gate=true`, partial `rotary_dim=8`, `Q4_K` + `Q8_0` + `F16` mixed weights)!
  - Runs 5 offline parity suites:
    1. `cpu_vs_metal_qwen3_all_quants`: `F16`, `Q8_0`, `Q4_K`, `Q6_K` prefill (`n_tokens=8`) + 4 decode steps — asserts max abs logit error `< 1e-3` and identical argmax tokens!
    2. `cpu_vs_metal_qwen35_hybrid`: 4-layer hybrid DeltaNet + Gated Full Attention prefill (`n_tokens=8`) + 6 decode steps — asserts max abs logit error `< 1e-3` and identical argmax tokens!
    3. `layer_split_parity`: splits 4-layer `qwen35` at `K=2` (CPU `[0,2)` → zero-copy `cinder_metal_ring` → Metal `[2,4)` AND Metal `[0,2)` → ring → Metal `[2,4)`) — asserts logits match single-GPU `< 1e-3`!
    4. `speculative_rollback_parity`: runs `speculative` mode on 4-layer `qwen35` hybrid with a perturbed draft model that forces rejections — asserts output tokens AND post-rollback DeltaNet logits match exact autoregressive decode (`< 1e-3`)!
    5. `prefill_decode_state_handoff_parity`: runs prefill on Backend A → 4-slot `cinder_metal_ring` hybrid KV + DeltaNet state export/import → decode on Backend B — asserts logits match single-GPU `< 1e-3`!

- [ ] **Step 2: Wire `Makefile` (`engine`, `test-engine-gguf`, `test-engine-parity`, `test-asan`) and run ALL offline tests + ASan/UBSan**

```bash
make test-engine-gguf test-engine-parity test-asan
```
Expected: ALL GGUF, tokenizer, CPU↔Metal parity (`qwen3` + `qwen35` hybrid + all 3 split modes), and ASan/UBSan suites PASS!

- [ ] **Step 3: Commit Wave 1**

```bash
git add Makefile engine/ tests/test_engine_gguf.cpp tests/test_engine_parity.cpp
git commit -m "Implement Stage 2b.1 GGUF/tokenizer, CPU/Metal backends, 5-mode scheduler, and parity tests"
```

---

### Task 6 (Wave 2 — Parallelizable / Subagent D): R9700 `gfx1201` HIP 7 Backend & Kernels

**Files:**
- Create: `engine/kernels/r9700_ops.hip`
- Create: `engine/backend_hip.cpp`
- Modify: `Makefile`

**Interfaces:**
- Consumes: `engine/model_config.h`, `engine/gguf.h`, `engine/backend.h`, `src/cinder_metal.h`, `scripts/cinder-hipcc.sh`.
- Produces:
  - `build/engine/r9700_ops.hsaco` (compiled via `scripts/cinder-hipcc.sh --genco --offload-arch=gfx1201 -O3 -ffp-contract=off -mno-wavefrontsize64`)
  - `create_hip_backend(const char *hip_lib_path, const char *hsaco_path)` implementing all 13 `ComputeBackend` methods over `dlopen` `libamdhip64.dylib` + `hipStreamNonBlocking` + `hipEventDisableTiming` + thread-local `hipSetDevice(0)`.

- [ ] **Step 1: Implement `engine/kernels/r9700_ops.hip`**
  - Exact matching 10 `gfx1201` wave32 kernels (`__shfl_xor` / warp-size 32 reductions, exact same `Q4_K`/`Q6_K`/`Q8_0`/`F16`/`BF16` block dequant math as `backend_cpu.cpp` & `metal_ops.metal`, `conv1d_silu`, `gated_delta_net`, `gqa_attention` with output gate, `cast_f32_to_f16`/`f16_to_f32` directly targeting `r9700_gpuva + byte_offset`!).
- [ ] **Step 2: Implement `engine/backend_hip.cpp`**
  - `dlopen`s `libamdhip64.dylib`, loads `build/engine/r9700_ops.hsaco` via `hipModuleLoadData`, uploads `[layer_start, layer_end)` weights into R9700 GDDR6 VRAM via `hipMalloc` + `hipMemcpyHtoDAsync` + `hipEventSynchronize` (never synchronous `hipMemcpy`!), uses `hipMemcpyDtoDAsync` / direct kernels on `info.r9700_gpuva + byte_offset` for zero-copy hidden & KV/DeltaNet state transfers, ensures `hipSetDevice(0)` on any worker thread, and frees all VRAM/events/streams/modules cleanly in destructor!
- [ ] **Step 3: Wire `r9700_ops.hsaco` + `backend_hip.o` into `Makefile` and verify clean build locally + on remote R9700 host.**
- [ ] **Step 4: Commit Task 6**

```bash
git add Makefile engine/kernels/r9700_ops.hip engine/backend_hip.cpp
git commit -m "Implement R9700 gfx1201 HIP 7 backend and kernels for cinder-infer"
```

---

### Task 7 (Wave 2 Live Gate — Coordinator): Live M5 Ultra + R9700 Parity & Dual-GPU Benchmarks

**Files:**
- Modify (if any real-GGUF metadata/tensor-name adjustments needed): `engine/gguf.cpp`, `engine/backend_*.cpp/.mm`, `engine/kernels/*`

- [ ] **Step 1: Fetch real `Qwen3.5-0.8B-Q8_0.gguf` and `Qwen3.5-9B-Q4_K_M.gguf` (or `Qwen3.5-4B-Q4_K_M.gguf`) onto the M5 Ultra + R9700 host and inspect exact GGUF metadata/tensor keys.**
- [ ] **Step 2: Run live parity & all 5 modes on M5 Ultra + R9700 over `cinderd` (SIP ON, pausing `com.cinder.loom-serve` cleanly and restoring it in `trap`):**
  1. `cinder-stat` BEFORE
  2. `single-metal` vs `single-hip` vs `layer-split` vs `prefill-decode` on `Qwen3.5-0.8B-Q8_0.gguf` (greedy, 64 tokens): confirm **identical tokens** across all modes!
  3. `single-metal` vs `single-hip` vs `layer-split` vs `prefill-decode` on `Qwen3.5-9B-Q4_K_M.gguf`: record prefill `tok/s`, decode `tok/s`, TB5 handoff `µs`, state-transfer `ms`!
  4. `speculative` (`--draft-model Qwen3.5-0.8B-Q8_0.gguf` on R9700 + `--model Qwen3.5-9B-Q4_K_M.gguf` on M5 Ultra Metal 4): confirm **exact greedy token parity** with `single-metal` 9B, record acceptance rate and net `tok/s` speedup!
  5. `sleep 1 && cinder-stat` AFTER: confirm **`delta = 0.0 MiB`** DART leak and `0` leaked allocations!
- [ ] **Step 3: Commit any real-GGUF fixes cleanly if needed.**

---

### Task 8 (Wave 3): Documentation & Full Regression Suite

**Files:**
- Modify: `README.md`
- Modify: `CONTEXT.md`
- Modify: `docs/DESIGN.md`

- [ ] **Step 1: Update `README.md`, `CONTEXT.md`, and `docs/DESIGN.md`** with Stage 2b.1 `cinder-infer` architecture, CLI usage, and verified live M5 Ultra + R9700 dual-GPU benchmark results.
- [ ] **Step 2: Run full regression verification (all offline C + ASan/UBSan + TSan + Metal + Engine GGUF/Parity + Python + hygiene check + verify `launchd` services).**
- [ ] **Step 3: Commit Task 8.**
