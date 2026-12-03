/*
 * Cinder engine: engine/inkling2_model.h
 *
 * Backend-agnostic Inkling 2 (inkling2_loop) contracts shared by the CPU
 * reference, Metal and HIP backends:
 *   - the per-token visit schedule of the looped core, and
 *   - resolution and shape validation of every checkpoint tensor into
 *     format-tagged TensorViews (matrices) plus small FP32 vectors.
 *
 * Format-agnostic by construction (ADR 0002): matrices stay TensorViews whose
 * WeightBundle is produced by ModelStore::materialize_bundle(); this module
 * never inspects WeightFormat or block layouts.
 */
#ifndef CINDER_ENGINE_INKLING2_MODEL_H
#define CINDER_ENGINE_INKLING2_MODEL_H

#include "model_config.h"
#include "model_store.h"

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace cinder {

/* Cross-pass message controllers, in GGUF / message-query order. */
enum Inkling2Ctrl : uint32_t {
	kInkling2CtrlQ   = 0u,
	kInkling2CtrlK   = 1u,
	kInkling2CtrlV   = 2u,
	kInkling2CtrlFfn = 3u,
	kInkling2CtrlCount = 4u,
};

/* One execution of a physical layer within a token step. */
struct Inkling2Visit {
	uint32_t layer = 0u; /* physical layer index */
	uint32_t pass  = 0u; /* loop pass (0 outside the core) */
	bool     core  = false;
};

/*
 * Visits in execution order: prelude [0, loop_start), loop_passes x core
 * [loop_start, loop_end), coda [loop_end, n_layers). Visit index v owns KV and
 * convolution state slot v.
 */
std::vector<Inkling2Visit> inkling2_visit_schedule(const ModelConfig &cfg);

/*
 * Dual-GPU layer-split boundary state header carried across the zero-copy
 * shared slab via write_hidden_to_shared() / read_hidden_from_shared().
 *
 * Payload layout immediately following this 40-byte header (all tensors
 * [n_tokens, d_model] in wire format: FP32 when wire_f32 != 0, else FP16):
 *   1. x              [1]
 *   2. blk[0..nb)     [nb]
 *   3. prelude_x      [1]          (present iff has_prelude_x != 0)
 *   4. bank[0..n_bank)[n_bank]     (present iff has_bank != 0)
 *   5. bank_out       [1]          (present iff has_bank != 0)
 */
inline constexpr uint32_t kInkling2BoundaryMagic   = 0x494B3242u; /* "IK2B" */
inline constexpr uint32_t kInkling2BoundaryVersion = 1u;

struct Inkling2BoundaryHeader {
	uint32_t magic         = kInkling2BoundaryMagic;
	uint32_t version       = kInkling2BoundaryVersion;
	uint32_t n_tokens      = 0u;
	uint32_t d_model       = 0u;
	uint32_t nb            = 0u;
	uint32_t n_bank        = 0u;
	uint32_t has_prelude_x = 0u;
	uint32_t has_bank      = 0u;
	uint32_t wire_f32      = 0u;
	uint32_t visit_idx     = 0u;
};
static_assert(sizeof(Inkling2BoundaryHeader) == 40u, "Inkling2BoundaryHeader must be 40 bytes");

/* Contiguous slice of the visit schedule owned by one GPU in layer-split mode. */
struct Inkling2VisitSegment {
	uint32_t visit_start = 0u;
	uint32_t visit_end   = 0u;
	uint32_t owner_gpu   = 0u; /* 0 = primary [0, split_layer), 1 = secondary [split_layer, n_layers) */
};

/* AttnRes block counts derived from cfg.inkling2. */
uint32_t inkling2_prelude_blocks(const ModelConfig &cfg);
uint32_t inkling2_core_blocks(const ModelConfig &cfg);
uint32_t inkling2_bank_blocks(const ModelConfig &cfg);
uint32_t inkling2_max_blocks(const ModelConfig &cfg);

/*
 * Exact expected (nb, n_bank, has_prelude_x, has_bank) for a boundary packet
 * written immediately before `visit_idx` (in [0, n_visits]). Returns 0 on
 * success, or -EINVAL when `cfg` or `visit_idx` is invalid.
 */
int inkling2_expected_boundary_shape(const ModelConfig &cfg,
				     uint32_t visit_idx,
				     uint32_t &nb_out,
				     uint32_t &n_bank_out,
				     bool &has_prelude_x_out,
				     bool &has_bank_out);

/* Exact number of [n_tokens, d_model] tensors carried in one boundary packet. */
inline size_t inkling2_boundary_tensor_count(uint32_t nb,
					     uint32_t n_bank,
					     bool has_prelude_x,
					     bool has_bank)
{
	return 1u + static_cast<size_t>(nb) +
	       (has_prelude_x ? 1u : 0u) +
	       (has_bank ? (static_cast<size_t>(n_bank) + 1u) : 0u);
}

/* Exact serialized byte size of one Inkling2BoundaryHeader + tensor payload (0 on invalid/overflow). */
size_t inkling2_boundary_state_bytes(uint32_t n_tokens,
				     uint32_t d_model,
				     uint32_t nb,
				     uint32_t n_bank,
				     bool has_prelude_x,
				     bool has_bank,
				     bool wire_f32);

/* Worst-case boundary packet size across all possible layer-split boundaries for `cfg`. */
size_t inkling2_boundary_state_bytes(const ModelConfig &cfg,
				     uint32_t n_tokens,
				     bool wire_f32);

/*
 * Partition the full visit schedule into contiguous per-GPU visit segments for
 * `split_layer` in (0, cfg.n_layers). Clean splits at <= loop_start or >= loop_end
 * produce 2 segments (1 handoff); mid-core splits produce 2 * loop_passes segments.
 */
int inkling2_plan_layer_split_segments(const ModelConfig &cfg,
				       uint32_t split_layer,
				       std::vector<Inkling2VisitSegment> &out);

/* Per-visit convolution history channels: K, V, attention output, FFN output. */
inline uint32_t inkling2_conv_channels(const ModelConfig &cfg)
{
	return 2u * cfg.n_kv_heads * cfg.head_dim + 2u * cfg.d_model;
}

struct Inkling2LayerWeights {
	bool     swa        = false;
	uint32_t rel_extent = 0u; /* bias table rows (sliding_window or rel_extent) */

	/* Attention projections, TensorView dims = [in, out] */
	TensorView wq;      /* [d, H * hd] */
	TensorView wk;      /* [d, Hkv * hd] */
	TensorView wv;      /* [d, Hkv * hd] */
	TensorView wo;      /* [H * hd, d] */
	TensorView wgate;   /* [d, H * hd]: sigmoid output gate */
	TensorView wrel;    /* [d, H * rel_dim]: relative states */
	TensorView wsink;   /* [d, H]: per-token sink logits */
	TensorView k_conv_proj; /* full layers: [d, kernel * Hkv] dynamic taps */
	TensorView v_conv_proj;

	std::vector<float> attn_norm;  /* sliding layers */
	std::vector<float> q_inp_norm; /* full layers */
	std::vector<float> k_inp_norm;
	std::vector<float> v_inp_norm;
	std::vector<float> q_clip;     /* [H][hd] per-channel scale before the L2 clip */
	std::vector<float> rel_clip;   /* [H][rel_dim] */
	std::vector<float> rel_bias;   /* [rel_extent][rel_dim] */
	std::vector<float> k_conv;     /* [Hkv * hd][kernel], tap kernel-1 = current token */
	std::vector<float> v_conv;
	std::vector<float> attn_post_conv; /* [d][kernel] */
	std::vector<float> ffn_post_conv;

	/* Attention residuals */
	uint32_t           attn_res_nq = 0u;   /* 0 (layer 0), 1 (sliding), 3 (full) */
	std::vector<float> attn_res_query;     /* [attn_res_nq][d] */
	std::vector<float> ffn_res_query;      /* [d] */

	/* MoE */
	std::vector<float> ffn_norm;
	TensorView         router;             /* [d, n_experts] */
	std::vector<float> router_bias;        /* [n_experts] selection bias (zeros if absent) */
	TensorView         gate_up_exps;       /* [d, 2 * d_ff_expert, n_experts]: gate rows then up rows */
	TensorView         down_exps;          /* [d_ff_expert, d, n_experts] */
	std::vector<float> gate_up_scale;      /* [n_experts] per-expert output scale (ones if absent) */
	std::vector<float> down_scale;

	/* Loop core only: cross-pass message queries and controllers */
	bool               has_loop = false;
	std::vector<float> msg_query;                 /* [kInkling2CtrlCount][d] */
	TensorView         ctrl_down[kInkling2CtrlCount];   /* [2d, rank] */
	TensorView         ctrl_gain[kInkling2CtrlCount];   /* [rank, d] */
	TensorView         ctrl_forget[kInkling2CtrlCount]; /* [rank, d] */
};

struct Inkling2Weights {
	TensorView         token_embd;       /* [d, vocab_padded] */
	std::vector<float> token_embd_norm;  /* [d] */
	TensorView         lm_head;          /* [d, vocab_padded] */
	std::vector<float> output_norm;      /* [d] */
	std::vector<float> output_res_query; /* [d] */
	std::vector<Inkling2LayerWeights> layers;

	/* Owns materialized plane bytes of non-zero-copy stores. */
	std::deque<std::vector<std::vector<uint8_t>>> plane_storage;
};

/*
 * Controls which subset of Inkling 2 weights to resolve for single-GPU,
 * layer-split, or expert-split topologies.
 */
struct Inkling2LoadPlan {
	uint32_t layer_start  = 0u;
	uint32_t layer_end    = 0xFFFFFFFFu; /* clamped to cfg.n_layers when 0xFFFFFFFFu */
	bool     load_embed   = true;
	bool     load_head    = true;
	bool     experts_only = false;       /* load only MoE routed experts + per-expert scales */
};

/*
 * Resolve and validate the requested Inkling 2 tensor slice. `out.layers` is
 * always sized to `cfg.n_layers` with only `[layer_start, layer_end)` populated
 * so callers can index directly by physical layer id.
 */
int resolve_inkling2_weights_slice(const ModelStore &store,
				   const ModelConfig &cfg,
				   const Inkling2LoadPlan &plan,
				   Inkling2Weights &out,
				   std::string *err = nullptr);

/*
 * Resolve and validate every Inkling 2 tensor. Matrices are returned as
 * TensorViews with a populated bundle (zero-copy when the store allows it);
 * all small vectors are dequantized to FP32. The store must outlive `out`.
 */
int resolve_inkling2_weights(const ModelStore &store,
			     const ModelConfig &cfg,
			     Inkling2Weights &out,
			     std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_INKLING2_MODEL_H */
