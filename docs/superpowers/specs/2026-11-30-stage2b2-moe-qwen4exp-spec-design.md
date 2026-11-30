# Cinder Stage 2b.2 Design Spec: MoE (`qwen35moe`), `Qwen3.8-Flash-Next` (`qwen4exp`), Heterogeneous `expert-split`, Zero-Replay Speculative Decode & Kernel Speedups

**Date:** 2026-11-30  
**Status:** Approved (Approach B — All-in-One Stage 2b.2)  
**Branch:** `feat/stage2b2-moe-qwen4exp-spec` (stacked on `feat/stage2b1-dual-gpu-engine`)

## 1. Goals & Scope

Extend `cinder-infer` (`engine/`) from Stage 2b.1's dense hybrid engine into a high-performance heterogeneous Apple Silicon Metal 4 + AMD R9700 (`gfx1201`) MoE & next-gen Qwen engine with zero external ML dependencies:

1. **Multi-Shard GGUF & Expanded Quantization (`engine/gguf.{h,cpp}`):**
   - Transparent multi-shard GGUF (`*-00001-of-0000N.gguf` / `split.count`) loading into one unified `tensor_index_`.
   - Support **`Q4_0`, `Q5_0`, and `FP8_E4M3` (plus optional per-tensor `F32` `.scale`)** alongside existing **`F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`** (and optional `Q3_K` / `IQ4_XS` if encountered in Unsloth `UD-Q4_K_M` exports).
2. **Modern MoE & Next-Gen Qwen Architectures:**
   - **`ArchKind::Qwen35Moe`** (`Qwen3.6-35B-A3B`, `Qwen3.5-35B-A3B`): Stage 2b.1 hybrid Gated DeltaNet + gated Full Attention + partial NeoX RoPE paired with top-K routed MoE (`ffn_gate_inp`, 3D `ffn_{gate,up,down}_exps` or fused `ffn_gate_up_exps`) and sigmoid-gated shared expert (`ffn_{gate_inp,gate,up,down}_shexp`).
   - **`ArchKind::Qwen4Exp`** (`Qwen3.8-Flash-Next`, 177B): builds on `Qwen35Moe` and adds:
     - **Low-Rank Hyper-Connections (`mHC`):** `hc_mult` (`4`) parallel residual streams `[n_tokens, hc_mult, d_model]`, per-stream RMSNorm (`[d_model, hc_mult]`), low-rank down/up sigmoid gating (`hc_*_{norm,down,up,inject}` or fused `hc_*_down_inject`), `2 * sigmoid(inject)` stream scatter, and `hc_head_{norm,down,up}` replacing `output_norm`.
     - **GDN Sigmoid Output Gate:** `ssm_gate_sigmoid = true` (`sigmoid(z)` instead of `silu(z)` in `build_norm_gated`), plus support for fused `attn_qkvz.weight` and `ssm_ba.weight` tensors.
     - **Sparse Indexer Attention (`QSA`):** compressed key pooling (`indexer_kpool = compress_ratios[l]`), pooled-block scoring across `indexer_n_head` heads, top-K block selection (`indexer_top_k / kpool` blocks + incomplete tail), falling back cleanly to dense causal GQA when `seq_len <= indexer_top_k`.
     - **Per-Layer N-Gram Hash Embeddings (`PLE`):** host-computed n-gram XOR hash row indices into `per_layer_tok_embd.weight` (with optional `.scale`), `ple_key`/`ple_value` projections, grouped RMSNorm + signed-sqrt sigmoid gate + dilated causal depthwise conv1d (dilation = `ple_ngram_size`, rolling state saved/restored in recurrent history!).
     - **Native MTP Block (`nextn.*`):** optional 1-layer Multi-Token Prediction draft head (`eh_proj`, `enorm`, `hnorm`, full-attn + MoE, optional `hc_head_*`) usable directly as a fast drafter.
3. **Heterogeneous Dual-GPU Scheduling (`engine/scheduler.{h,cpp}`):**
   - **VRAM-Aware Asymmetric `layer-split`:** auto-sizes R9700 prefix `[0, split)` against `--hip-vram-budget-gb` (default `28.0 GB`) and bandwidth ratio (`~35%`), transferring `[n_tokens, hc_mult, d_model]` in a single zero-copy TB5 hop per token.
   - **Overlapped Heterogeneous `expert-split` (`--mode expert-split --expert-ratio <r>`):** primary GPU (M5 Ultra) owns Attention/DeltaNet/QSA/PLE/mHC + Router + Shared Expert + routed experts `[E_hip, n_experts)`; secondary GPU (R9700) loads only routed experts `[0, E_hip)` across all layers. Dispatches R9700 experts via Stage 2a zero-copy shared slab **before** starting local M5 Ultra experts + shared expert so both GPUs compute concurrently; skips TB5 entirely (`0 µs`) when 0 active experts fall in `[0, E_hip)`.
4. **Zero-Replay Speculative Decode & Kernel Speedups:**
   - **Per-token recurrent state ring (`K + 1` slots):** DeltaNet (`conv_state` + `S`) and `qwen4exp` `PLE` conv1d write post-token snapshots into slot `t` during batched verify; `commit_recurrent_slot(n_accepted)` promotes slot `n_accepted` on GPU in ~0.05 ms with **zero target or drafter layer replay**.
   - **Native MTP drafting (`--draft-mode mtp`)** alongside external GGUF drafters (`--draft-model`), with zero-copy `h_nextn` handoff over Stage 2a shared memory.
   - **Vectorized Metal 4 & R9700 `gfx1201` Kernels:** packed `uint32_t` / `ushort` weight loads + `float4` activation loads + FMA across quantized matmuls, fused MoE top-K routed kernels (`moe_router_topk`, `moe_gate_up_swiglu`, `moe_down_weighted_reduce`), and register/shared-memory stationary multi-token DeltaNet.

## 2. Backend Contract Extensions (`engine/backend.h`)

Minimal, symmetric additions implemented identically by `CpuRefBackend`, `MetalBackend`, and `HipBackend`:

```cpp
struct ExpertSlice {
	uint32_t exp_start    = 0;
	uint32_t exp_end      = 0xFFFFFFFFu;
	bool     experts_only = false; /* R9700 expert-split worker: load only routed experts */
	bool     load_mtp     = false; /* load nextn MTP draft block */
};
```

- `load_model(..., const ExpertSlice &slice = {})` — backwards-compatible default.
- `set_ple_tokens(const int32_t *token_ids, uint32_t pos, uint32_t n_tokens)` — supplies raw token stream for `qwen4exp` PLE n-gram hashing.
- `set_recurrent_history_mode(bool enabled, uint32_t max_slots)` / `commit_recurrent_slot(uint32_t slot_idx)` — zero-replay per-token DeltaNet + PLE state snapshots.
- `run_moe_experts_from_shared(uint32_t layer, uint32_t n_tokens, cinder_metal_buf_t *shared, size_t in_offset, size_t route_offset, size_t out_offset, bool wire_f32)` — executes local `[exp_start, exp_end)` routed experts directly against a zero-copy Stage 2a shared slab.
- `run_layer_split_moe_begin(...)` / `run_layer_split_moe_finish(...)` — splits a layer on `primary_` into pre-FFN + router (exporting `x_norm` + routing table for `secondary_` if any active expert falls in `[0, E_hip)`) → local experts + shared expert → accumulate `secondary_` output + residual/`hc_combine`.
- `export_mtp_hidden(...)` / `run_mtp_step(...)` — native 1-layer MTP drafting over trunk `h_nextn`.

## 3. Shared Memory Routing Wire Layout (`expert-split`)

Inside each Stage 2a zero-copy `cinder_metal_buf_t` slot (16 KiB aligned):
- `in_offset`: `n_tokens * d_model * (wire_f32 ? 4 : 2)` bytes — post-attention normalized hidden state `x_norm`.
- `route_offset` (64-byte aligned): `MoeRouteHeader { uint32_t n_tokens, top_k, n_active_remote, pad; }` followed by `int32_t expert_ids[n_tokens * top_k]` and `float expert_weights[n_tokens * top_k]`.
- `out_offset` (64-byte aligned): `n_tokens * d_model * (wire_f32 ? 4 : 2)` bytes — partial weighted MoE output summed over `expert_id in [exp_start, exp_end)` only (zeroed for tokens with no remote hits).

## 4. Verification Gates

1. **Offline Gate (`make test-engine-gguf test-engine-parity test-asan`):**
   - Multi-shard GGUF (3 shards), corrupt shard rejection, `Q4_0`/`Q5_0`/`FP8_E4M3`, `qwen35moe` & `qwen4exp` metadata parsing.
   - `CpuRef` vs `Metal 4` parity (`< 1e-3` max logit error, 100% greedy match) across all quant types, synthetic `qwen35moe` (`Single`, `LayerSplit`, `ExpertSplit`, `PrefillDecode`, zero-replay `Speculative`), and synthetic `qwen4exp` (`mHC` + `QSA` + `PLE` + `MoE` + `MTP` across `Single`, `LayerSplit`, `ExpertSplit`, zero-replay `Speculative`).
2. **Live Hardware Gate (Apple M5 Ultra + AMD R9700 over TB5, SIP ON, `delta = 0.0 MiB` DART leak):**
   - `Qwen3.5-9B-Q4_K_M` + `0.8B-Q8_0`: verify vectorized kernel speedups and zero-replay speculative decode beating M5 Ultra solo decode `tok/s` with bit-exact greedy parity.
   - `Qwen3.6-35B-A3B-MTP-GGUF` (`qwen35moe`): verify 100% greedy parity and throughput across `single-metal`, `single-hip`, `layer-split`, `expert-split`, `prefill-decode`, and `--draft-mode mtp`.
   - `Qwen3.8-Flash-Next-GGUF` (`qwen4exp`, 177B multi-shard): verify multi-shard load, coherent output, VRAM-aware `layer-split`, `expert-split`, and `--draft-mode mtp` across M5 Ultra + R9700 with `0`-byte DART leak.
