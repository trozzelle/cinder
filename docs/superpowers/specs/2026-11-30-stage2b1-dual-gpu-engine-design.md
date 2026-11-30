# Stage 2b.1 Design Spec: Cinder Dual-GPU Inference Engine (`cinder-infer`)

**Date:** 2026-11-30  
**Branch:** `feat/stage2b1-dual-gpu-engine` (stacked on `feat/stage2a-metal-r9700-fabric`)  
**Scope:** Stage 2b.1 — lean, self-contained C++20/ObjC++ heterogeneous dual-GPU GGUF inference engine (`engine/` → `build/cinder-infer`) running on Apple Silicon Metal 4 + AMD Radeon AI PRO R9700 (`gfx1201`) HIP 7 over Stage 2a's `libcinder_metal` + `cinder_metal_ring` zero-copy fabric, supporting **modern `Qwen3.5` / `Qwen3.6` hybrid Gated DeltaNet + Full Attention** (`qwen35`) and classic `llama`/`qwen2`/`qwen3` models across all 5 execution modes (`single-metal`, `single-hip`, `layer-split`, `speculative`, `prefill-decode`).

**Deferred to Stage 2b.2:** MLX 4-bit affine safetensors loader (`q4g64`/`q8g64`), MoE `expert-split` (`qwen35moe` / `qwen3.6-moe`), `Qwen3.8` / `Qwen-Next-Flash` (mHC + sparse indexed attention + PLE), and OpenAI HTTP streaming server (`cinder-serve`).

---

## 1. Motivation & Hardware Physics

Stage 2a proved true zero-copy shared memory between the Apple M5 Ultra (80-core Metal 4 GPU, 256 GB unified memory @ ~1.2 TB/s) and the external AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB GDDR6 @ 640 GB/s) over Thunderbolt 5 with **SIP enabled**:
- **Zero-copy ping-pong (`16–64 KiB`):** `371 µs` min / `494–500 µs` median round-trip (`~0.25 ms` one-way).
- **Sustained overlapped streaming (4-slot `cinder_metal_ring`):** `2.60 GB/s` bidirectional (`1.06×–1.19×` overlap speedup).
- **DART slab budget:** `512–1024 MiB` recycled pool (`delta = 0.0 MiB` leak); `16–32 MiB` zero-copy shared arenas sit well inside a single `64 MiB` slab.

These measured numbers directly shape `cinder-infer`:
1. **`layer-split`:** A single-token FP16 hidden state (`d = 1024..5120` → `2–10 KiB`) crosses TB5 in `~0.25 ms`, adding minimal decode latency while combining both GPUs' memory/compute and pipelining prefill chunks across a 4-slot `cinder_metal_ring`.
2. **`speculative` (drafter/target):** R9700 drafts `N` tokens on a fast small model (`Qwen3.5-0.8B` / `2B`), hands a `~4 KiB` draft packet over `cinder_metal_ring`, and M5 Ultra verifies all `N+1` positions in one batched pass with exact lossless rejection sampling.
3. **`prefill-decode` (disaggregated):** For hybrid `Qwen3.5` / `Qwen3.6` models, 75% of layers are constant-size Gated DeltaNet recurrent states (`~0.5–1 MiB`/layer independent of prompt length!), making per-layer state streaming over the 4-slot `cinder_metal_ring` fast even at long contexts.

---

## 2. Architecture & Module Boundaries (`engine/`)

```
  engine/main.cpp  (CLI -> build/cinder-infer)
       │
       ├── engine/model_config.h       — ModelConfig, LayerKind, QuantType, TensorView
       ├── engine/gguf.h/.cpp          — mmap GGUF v2/v3 parser (F32/F16/BF16/Q8_0/Q4_K/Q6_K)
       ├── engine/tokenizer.h/.cpp     — self-contained BPE/SPM tokenizer from GGUF metadata
       │
       └── engine/scheduler.h/.cpp     — DualGpuEngine (5 modes, sampler, telemetry)
             │
             ├── engine/backend.h      — symmetric ComputeBackend virtual interface
             │     ├── engine/backend_cpu.cpp   — FP32 reference (offline CI parity)
             │     ├── engine/backend_metal.mm  — Metal 4 + engine/kernels/metal_ops.metal
             │     └── engine/backend_hip.cpp   — dlopen libamdhip64 + engine/kernels/r9700_ops.hip
             │
             └── Stage 2a Fabric: build/metal/libcinder_metal.dylib + cinder_metal_ring + cinder_metal_hip.h
```

### Key Decoupling Rules
- `build/cinder-infer` links `libcinder_metal.dylib` (`-framework Metal -framework Foundation`) and loads `libamdhip64.dylib` dynamically via `dlopen` (`CINDER_HIP_LIB` or `build/hip/libamdhip64.dylib`), so `single-metal`, `cpu`, and all offline parity tests compile and run cleanly on any Apple Silicon Mac without an eGPU or ROCm runtime present.
- `engine/kernels/r9700_ops.hip` compiles offline at build time via `scripts/cinder-hipcc.sh` to `build/engine/r9700_ops.hsaco` (for `--offload-arch=gfx1201`), loaded at runtime by `HipBackend` via `hipModuleLoadData`.
- `engine/kernels/metal_ops.metal` compiles into `MetalBackend` (via `newLibraryWithSource:` or precompiled `.metallib`), requiring zero Xcode project files.

---

## 3. GGUF Loader, Architectures & Quantization (`engine/gguf.*`, `engine/tokenizer.*`)

### 3.1 Supported Architectures (`general.architecture`)
- **`qwen35`** (`Qwen3.5` / `Qwen3.6` dense hybrid Gated DeltaNet + Full Attention):
  - Per-layer kind determined from `<arch>.full_attention_interval` (default `4`: layers where `(l + 1) % interval == 0` are `FULL_ATTENTION`; others are `LINEAR_ATTENTION`) and verified against tensor presence (`blk.<l>.ssm_conv1d.weight` vs `blk.<l>.attn_q.weight`).
  - Linear-attention tensors per layer: `attn_norm.weight`, `attn_qkv.weight`, `attn_gate.weight` (or fused `attn_qkv` + gate per GGUF schema), `ssm_conv1d.weight`, `ssm_dt.bias`, `ssm_a`, `ssm_alpha.weight`, `ssm_beta.weight`, `ssm_norm.weight`, `ssm_out.weight`, plus post-attention norm (`post_attention_norm.weight`) and SwiGLU FFN (`ffn_gate`, `ffn_up`, `ffn_down`).
  - Full-attention tensors per layer: `attn_norm.weight`, `attn_q.weight` (with `2 × n_head × head_dim` interleaved Q + output gate when `attn_output_gate` is present), `attn_k.weight`, `attn_v.weight`, `attn_output.weight`, `attn_q_norm.weight`, `attn_k_norm.weight`, partial `rotary_dim` (`rope.dimension_count`), plus post-attention norm and SwiGLU FFN.
- **`llama`**, **`qwen2`**, **`qwen3`**:
  - Handled as 100% `FULL_ATTENTION` layers without `attn_output_gate`, supporting optional `attn_q/k/v.bias` (`qwen2`), optional `attn_q_norm`/`attn_k_norm` (`qwen3`), interleaved (`llama`) vs NeoX half-split (`qwen2`/`qwen3`/`qwen35`) RoPE, and tied embeddings (`output.weight` falling back to `token_embd.weight`).

### 3.2 Quantization Formats
Full decode + prefill support across CPU, Metal 4, and R9700 HIP for all 6 GGUF block formats encountered in real HuggingFace `Q4_K_M`, `Q8_0`, and `F16`/`BF16` checkpoints:
- `GGML_TYPE_F32` (0)
- `GGML_TYPE_F16` (1)
- `GGML_TYPE_BF16` (30)
- `GGML_TYPE_Q8_0` (8) — 32 elements/block (`fp16 d`, `int8 qs[32]`, 34 B)
- `GGML_TYPE_Q4_K` (12) — 256 elements/super-block (`fp16 d, dmin`, `uint8 scales[12]`, `uint8 qs[128]`, 144 B)
- `GGML_TYPE_Q6_K` (14) — 256 elements/super-block (`uint8 ql[128]`, `uint8 qh[64]`, `int8 scales[16]`, `fp16 d`, 210 B)

### 3.3 Self-Contained Tokenizer (`engine/tokenizer.*`)
Reads `tokenizer.ggml.model`, `tokenizer.ggml.tokens`, `tokenizer.ggml.scores`, `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`, and `bos`/`eos`/`eot` token IDs directly from GGUF metadata:
- Supports GPT-2 byte-level BPE (`gpt2`, used by Qwen2.5/Qwen3/Qwen3.5) and SentencePiece Unigram/BPE (`llama`).
- Supports optional `--chat` formatting wrapping user prompts in the model's standard ChatML (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`) or Llama-3 chat template, plus `--raw` mode for exact prompt-token parity checks.

---

## 4. `ComputeBackend` Interface & Symmetric 10-Kernel Set

### 4.1 `ComputeBackend` Contract (`engine/backend.h`)

```cpp
enum class BackendKind { Cpu, Metal, Hip };

struct LayerStateDesc {
    uint32_t layer_index;
    LayerKind kind;          // FULL_ATTENTION or LINEAR_ATTENTION
    size_t    byte_length;   // exact bytes needed in shared transfer slot
};

class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;
    virtual BackendKind kind() const = 0;
    virtual std::string device_name() const = 0;

    // Upload only layers [layer_start, layer_end), plus optional embed / lm_head.
    virtual int load_model(const GgufFile &gguf, const ModelConfig &cfg,
                           uint32_t layer_start, uint32_t layer_end,
                           bool load_embed, bool load_head) = 0;

    // Allocate FP16 KV cache (full-attn layers) + recurrent conv/DeltaNet states (linear layers).
    virtual int alloc_state(uint32_t max_seq_len) = 0;
    virtual void reset_state() = 0;

    // Snapshot / rollback recurrent DeltaNet + conv states (for speculative decoding).
    // Full-attention layers simply rewind logical `pos`.
    virtual int snapshot_recurrent_state() = 0;
    virtual int rollback_recurrent_state() = 0;

    // Forward primitives (hidden buffer lives in backend-owned device scratch, FP32 [n_tokens, d]).
    virtual int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) = 0;
    virtual int run_layer_range(uint32_t layer_start, uint32_t layer_end,
                                uint32_t pos, uint32_t n_tokens) = 0;
    virtual int final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only,
                                       float *logits_out) = 0;

    // Zero-copy hidden-state transfer against a Stage 2a cinder_metal_buf_t slot.
    // Converts FP32 <-> FP16 (or FP32 when wire_f32 == true) directly into/out of shared memory.
    virtual int write_hidden_to_shared(cinder_metal_buf_t *shared, size_t byte_offset,
                                       uint32_t n_tokens, bool wire_f32) = 0;
    virtual int read_hidden_from_shared(cinder_metal_buf_t *shared, size_t byte_offset,
                                        uint32_t n_tokens, bool wire_f32) = 0;

    // Zero-copy per-layer KV / recurrent state transfer for prefill-decode mode.
    virtual size_t layer_state_bytes(uint32_t layer, uint32_t n_tokens) const = 0;
    virtual int export_layer_state(uint32_t layer, uint32_t pos_start, uint32_t n_tokens,
                                   cinder_metal_buf_t *shared, size_t byte_offset) = 0;
    virtual int import_layer_state(uint32_t layer, uint32_t pos_start, uint32_t n_tokens,
                                   cinder_metal_buf_t *shared, size_t byte_offset) = 0;

    virtual int sync() = 0;
};
```

### 4.2 Symmetric 10-Kernel Set (Metal MSL & R9700 `gfx1201` HIP)
Both `engine/kernels/metal_ops.metal` and `engine/kernels/r9700_ops.hip` implement the exact same 10 numerical ops in FP32 accumulation:
1. `embed_lookup` — quantized/float token embedding row lookup → `FP32` hidden
2. `rmsnorm` — wave32 / 32-lane SIMDgroup tree-reduction RMSNorm (with optional `+1.0f` weight offset where Qwen3.5 uses zero-centered RMSNorm weights — detected from GGUF architecture/metadata!)
3. `linear_proj` — matrix-vector (`n_tokens == 1`) & batched matrix-matrix (`n_tokens > 1`) across `Q4_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32` with optional fused bias add (1 wave32/SIMDgroup per output row for decode GEMV; tiled over rows for prefill/verify)
4. `qk_norm_rope_kv_write` — fused optional QK-RMSNorm + partial/full RoPE (interleaved or NeoX half-split) + FP16 KV cache write at `pos..pos+n_tokens-1`
5. `gqa_attention` — causal multi-head GQA over FP16 KV cache with numerically stable `FP32` online softmax + optional `sigmoid(gate)` output gating (`qwen35`)
6. `conv1d_silu` — causal depthwise `k=4` short conv over `Q||K||V` with rolling 3-token state buffer + SiLU (`qwen35`)
7. `gated_delta_net` — L2-normalized Q/K, `exp(-exp(A_log) * softplus(alpha + dt_bias))` decay `g`, `sigmoid(beta)`, recurrent state update `S = g*S + beta * k ⊗ (v - S^T k)`, readout `y = S^T q`, and gated RMSNorm (`ssm_norm * silu(gate)`) (`qwen35`)
8. `swiglu_mul` — `silu(gate) * up`
9. `residual_add` — `x += delta`
10. `cast_hidden_f32_f16` / `cast_hidden_f16_f32` — compact zero-copy wire conversion directly into/out of `cinder_metal_buf_t` (`MTLBuffer` on Metal, `r9700_gpuva` on HIP)

### 4.3 Launch & Threading Discipline
- **`MetalBackend`:** Encodes an entire `run_layer_range()` (all layers in `[layer_start, layer_end)`) into **one `MTLCommandBuffer`** (zero per-layer host sync), committing once before `write_hidden_to_shared` / `sync()`.
- **`HipBackend`:** Uses a single `hipStreamNonBlocking` (`flags = 1`) stream + `hipEventDisableTiming` (`flags = 2`) event. Never calls synchronous `hipMemcpy` (avoiding `libhrx` full-context stalls). Every worker thread entering `HipBackend` calls `hipSetDevice(0)` on entry (proven mandatory in Stage 2a Proxy B).

---

## 5. Dual-GPU Execution Modes (`engine/scheduler.*`)

All 5 modes are selectable at runtime via `--mode`:

1. **`single-metal` / `single-hip`:** Loads `[0, L)` on one backend. Serves as throughput baseline and exact greedy parity oracle.
2. **`layer-split` (`--split-layer K --first-gpu {hip|metal}`):**
   - GPU A loads `[0, K)` + `token_embd`; GPU B loads `[K, L)` + `output_norm` + `lm_head`.
   - Allocates one `16 MiB` zero-copy arena (`cinder_metal_hip_alloc` → 4-slot `cinder_metal_ring`, `4 × 4 MiB` slots).
   - **Prefill:** Splits prompt into chunks (`chunk_tokens = 64..256` sized to fit `4 MiB` per slot). Producer thread runs GPU A `[0, K)` + `write_hidden_to_shared` + `publish`; consumer thread acquires slot + `read_hidden_from_shared` + runs GPU B `[K, L)` concurrently with GPU A's next chunk.
   - **Decode:** Single-hop `GPU A → zero-copy slot → GPU B → sample` (`~0.25 ms` TB5 wire overhead per token).
3. **`speculative` (`--draft-model draft.gguf --draft-tokens N`, default Draft=R9700 HIP, Target=M5 Ultra Metal):**
   - Draft backend runs `N` autoregressive steps (`N = 4` default), snapshotting recurrent DeltaNet state before drafting and writing a `~4 KiB` `SpecDraftPacket` (`token_ids[N]`, `draft_probs[N]`) into a 1-slot `cinder_metal_ring`.
   - Target backend (M5 Ultra Metal) snapshots its recurrent state, acquires the packet, runs a single batched `N + 1` forward pass (`[last_accepted, draft_0..draft_{N-1}]`), computes `N + 1` logit rows, and executes exact lossless rejection sampling (exact greedy prefix match at `temp = 0`; Leviathan `min(1, p_t/p_d)` + residual resample at `temp > 0`).
   - If `accepted < N`, both backends roll back to their snapshot and replay only the `accepted + 1` accepted/correction tokens cleanly so DeltaNet recurrent state `S` and `conv1d` rolling buffers stay 100% bit-exact with standard autoregressive decode!
4. **`prefill-decode` (`--prefill-gpu {hip|metal} --decode-gpu {metal|hip}`):**
   - Prefill GPU runs `[0, L)` on the full prompt and computes the first output token.
   - Streams each layer `l = 0..L-1`'s state (`FP16 (K, V)` for full-attention layers; fixed-size `(conv_state, delta_S)` for `qwen35` linear-attention layers) through a 4-slot `cinder_metal_ring` (`4 × 4 MiB` or `4 × 8 MiB` zero-copy arena) with overlapped producer/consumer threads into Decode GPU.
   - Decode GPU continues autoregressive generation natively at full local bandwidth with zero further TB5 traffic.

---

## 6. Verification Gates & Benchmarks

### Offline Suites (Run on Any Apple Silicon Mac, No eGPU Required)
- **`tests/test_engine_gguf.cpp`** (`make test-engine-gguf`, ASan/UBSan): synthetic GGUF v3 generator + parser test covering `llama`/`qwen3` AND `qwen35` hybrid metadata, all 6 quant types (`F32`/`F16`/`BF16`/`Q8_0`/`Q4_K`/`Q6_K`), BPE + SPM tokenizer round-trip, and truncated/corrupt file rejection.
- **`tests/test_engine_parity.cpp`** (`make test-engine-parity`, runs `CpuRefBackend` vs `MetalBackend` on both a tiny synthetic `qwen3` GGUF and a tiny synthetic 4-layer `qwen35` hybrid GGUF — 3 Gated DeltaNet + 1 Gated Full Attention):
  - Verifies `< 1e-3` max abs logit error across `F16`, `Q8_0`, `Q4_K`, and `Q6_K` weights for both decode (`n_tokens = 1`) and prefill (`n_tokens = 16`).
  - Verifies `layer-split` (CPU↔Metal & Metal↔Metal over `cinder_metal_ring`), `speculative` (including forced draft rejection + DeltaNet state rollback matching single-token decode verbatim!), and `prefill-decode` (KV + DeltaNet state handoff matching single-GPU logits `< 1e-3`).

### Live M5 Ultra + R9700 Verification (`build/cinder-infer`, SIP Enabled)
Verified on real HuggingFace GGUFs (`Qwen3.5-0.8B` / `Qwen3.5-4B` or `Qwen3.5-9B` `Q4_K_M`/`Q8_0`, plus a classic `Qwen3` GGUF):
1. **Exact Cross-GPU Parity:** `single-metal`, `single-hip`, `layer-split`, `prefill-decode`, and `speculative` (greedy, `temp = 0`) generate identical tokens over 64 steps (`< 2e-3` logit delta between Metal 4 and R9700 `gfx1201`).
2. **Real Throughput & Telemetry Benchmarks:** Report prefill `tok/s`, decode `tok/s`, TB5 handoff `µs/token`, speculative acceptance rate + net speedup, and `prefill-decode` state-transfer `ms` across all 5 modes.
3. **Zero-Leak Gate:** `cinder-stat` before and after every mode confirms `delta = 0.0 MiB` DART usage and `0` leaked allocations.

---

## 7. Build & Documentation Integration

- **`Makefile`:** Add `engine` (`build/cinder-infer` + `build/engine/r9700_ops.hsaco` when `cinder-hipcc.sh` + LLVM are present), `test-engine-gguf`, `test-engine-parity`, and wire `test-engine-gguf` into `make test-asan`.
- **Documentation:** Update `README.md`, `CONTEXT.md`, and `docs/DESIGN.md` with Stage 2b.1 `cinder-infer` usage and verified live M5 Ultra + R9700 dual-GPU benchmark results.
