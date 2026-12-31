/*
 * Cinder: backend/hip/internal/hip_backend_types.h
 *
 * Private weight, state, and geometry structs for src/backend/hip/.
 * Never include outside src/backend/hip/.
 */
#ifndef CINDER_BACKEND_HIP_INTERNAL_HIP_BACKEND_TYPES_H
#define CINDER_BACKEND_HIP_INTERNAL_HIP_BACKEND_TYPES_H

#include "backend/common/backend.h"
#include "backend/hip/hip_runtime.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/lora_types.h"
#include "core/mla_model.h"
#include "core/model_config.h"
#include "fit/model_memory_geometry.h"
#include "formats/model_weight_manifest.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cinder::hip_internal
{

constexpr hipError_t kHipSuccess = 0;
constexpr int kHipMemcpyHostToDevice = 1;
constexpr int kHipMemcpyDeviceToHost = 2;
constexpr int kHipMemcpyDeviceToDevice = 3;

struct GpuRuntimeSpec {
	BackendKind kind;
	GpuRuntimeFlavor flavor;
	uint32_t snap_magic;
	const char *tag;
	const char *graph_label;
	bool (*graph_disabled_by_env)();
};

const GpuRuntimeSpec &hip_runtime_spec();
const GpuRuntimeSpec &cuda_runtime_spec();

inline unsigned int align16_u32(size_t n)
{
	return static_cast<unsigned int>((n + 15u) & ~size_t{15u});
}

inline void *ptr_add_bytes(void *base, size_t offset)
{
	return static_cast<uint8_t *>(base) + offset;
}

inline void *slot_ptr(void *base, uint32_t slot_id, size_t stride)
{
	return base ? ptr_add_bytes(base, static_cast<size_t>(slot_id) * stride) : nullptr;
}

/* Mamba-2 SSM kernels: (head, row) waves per 256-thread block (kMamba2RowsPerBlock in mamba2_ops.hip) */
constexpr uint32_t kMamba2RowsPerBlock = 8u;

constexpr uint32_t kMaxSplitK = static_cast<uint32_t>(kGeomMlaMaxSplitK);
constexpr uint32_t kMaxGqaSplitK = static_cast<uint32_t>(kGeomMaxGqaSplitK);
constexpr uint32_t kSplitKMinSeq = 512u;
constexpr uint32_t kHipSplitKTargetWg =
	static_cast<uint32_t>(kGeomMlaSplitKTargetWg); /* 2x 64 R9700 CUs */
constexpr uint32_t kGqaSplitKTargetWg = 384u;          /* ~4.7x 82 Ampere SMs / 6x 64 RDNA4 CUs */
constexpr uint32_t kHipFlashAttnTileQ = 64u; /* query rows per gqa_paged_flash_* workgroup */

/* Token-grouped MoE prefill: tile_m matches the 64x64 WMMA block, and moe_group_tokens (one 256-thread
 * workgroup, LDS counters) handles at most this many local experts. */
constexpr uint32_t kMoeGroupTileM = kGeomGroupedMoeTileRows;
constexpr uint32_t kMoeGroupMaxLocalExperts = kGeomGroupedMoeMaxExperts;

/*
 * DeepSeek-family MLA (mla_ops.hip). The kernels stage one latent row, one head's no-RoPE query slice and the
 * router's per-expert scores in static LDS, so the geometry they serve is bounded; load_model() refuses a
 * wider model before it touches device state. kMlaFlashMaxDim only gates the matrix-core prefill: wider heads
 * prefill through the absorbed kernels instead.
 */
constexpr uint32_t kMlaMaxKvLora = 1024u;        /* MLA_MAX_KVL */
constexpr uint32_t kMlaMaxRope = 128u;           /* MLA_MAX_ROPE */
constexpr uint32_t kMlaMaxNope = 512u;           /* MLA_MAX_NOPE */
constexpr uint32_t kMlaFlashMaxDim = 256u;       /* MLA_FA_MAX_DQ / MLA_FA_MAX_DV */
constexpr uint32_t kMlaRouterMaxExperts = 1024u; /* MLA_ROUTER_MAX_EXPERTS */
constexpr uint32_t kMlaRouterMaxGroups = 128u;   /* MLA_ROUTER_MAX_GROUPS */
constexpr uint32_t kMlaRouterMaxTopK = 64u;      /* MLA_ROUTER_MAX_TOPK */

/* Items one absorbed attention launch covers: a decode batch (kMaxBatchSlots) or a call below the prefill threshold. */
constexpr uint32_t kMlaAbsMaxItems = std::max(kMlaDecompressMinTokens - 1u, kMaxBatchSlots);

/*
 * GLM-5.3-Flash (glm5_ops.hip): the generalized mHC, KDA and DSA kernels stage their working sets in static LDS and registers,
 * so the geometry they serve is bounded; load_model() refuses a wider model before it touches device state.
 */
constexpr uint32_t kGlm5MaxHc = 16u;      /* GLM5_MAX_HC: residual streams */
constexpr uint32_t kKdaMaxHeadDim = 128u; /* KDA_MAX_HD */
constexpr uint32_t kKdaMaxConvHist = 7u;  /* KDA_MAX_CONV_HIST: conv_kernel - 1 */
constexpr uint32_t kDsaMaxHeadDim = 256u; /* DSA_MAX_HD */
constexpr uint32_t kDsaMaxHeads = 64u;    /* DSA_MAX_HEADS */
constexpr uint32_t kDsaMaxQRow = 8192u;   /* DSA_MAX_QROW: heads * head_dim staged in LDS */
constexpr uint32_t kDsaMaxKpool = 16u;    /* DSA_MAX_KPOOL */
constexpr uint32_t kDsaMaxBlocks =
	65536u; /* DSA_MAX_BLOCKS: pooled blocks one sequence's top-k select holds */
constexpr uint32_t kDsaScoreBlocks =
	64u; /* DSA_SCORE_BLOCKS: blocks one dsa_index_score workgroup scores */
constexpr uint32_t kGlm5SparseItems =
	static_cast<uint32_t>(kGeomGlm5SparseItems); /* queries per sparse DSA launch group */
constexpr uint32_t kKdaSubBatch = static_cast<uint32_t>(
	kGeomKdaSubBatch); /* tokens per KDA scratch pass (a multiple of the 32-token WY chunk) */

/* Decompressed prefill keeps at most this many bytes of per-head k_nope | v (and latent rows) resident per key chunk. */
constexpr size_t kMlaPrefillScratchBytes = static_cast<size_t>(kGeomMlaPrefillScratchBytes);

/*
 * 0, or -ENOTSUP when the Mamba-2 / ShortConv / non-gated FFN kernels cannot serve the model: Mamba-2 keeps one SSM
 * state row in kMamba2StateRegs registers per lane (d_state <= 256), and the decoder's non-gated FFN activation is ReLU^2.
 * Checked before any device state changes.
 */

int validate_hybrid_support(const char *log_comp, const ModelConfig &cfg,
                            const ModelWeightManifest &manifest);
int validate_mla_support(const char *log_comp, const ModelConfig &cfg,
                         const ModelWeightManifest &manifest);

inline uint32_t choose_split_k(uint32_t max_seq, uint32_t n_heads, uint32_t n_items,
                               uint32_t target_wg, uint32_t max_splits = kMaxSplitK,
                               uint32_t min_seq_per_split = 256u)
{
	if (max_seq < kSplitKMinSeq || n_heads == 0u || n_items == 0u)
		return 1u;
	const uint64_t active_wg = static_cast<uint64_t>(n_heads) * n_items;
	if (active_wg >= target_wg)
		return 1u;
	const uint32_t want = static_cast<uint32_t>((target_wg + active_wg - 1u) / active_wg);
	const uint32_t by_seq = max_seq / min_seq_per_split;
	return std::clamp(std::min(want, by_seq), 2u, max_splits);
}

/*
 * Marks a decode step that is recorded for, or runs in place of, a HIP Graph: its position-dependent
 * kernels are the indirect variants that read DecodeStepArgs, and attention uses the split count the
 * graph was keyed with.
 */
struct GraphDecodeStep {
	uint32_t n_splits = 1u;
	uint32_t qsa_n_splits = 1u;
};

/* -------------------------------------------------------------------------- */
/* HIP VRAM weight & state structs (HipWeight / HipExpertWeight in header)    */
/* -------------------------------------------------------------------------- */

struct HipMhcWeights {
	void *norm_w = nullptr;
	HipWeight down;
	HipWeight inject;
	HipWeight down_inject;
	HipWeight up;
	uint32_t low_rank = 0u;
	bool is_fused = false;
	bool valid = false;
};

/* GLM-5.3 generalized mHC site: fn [(2 + hc) * hc][hc * d_model], base [(2 + hc) * hc], scale [3] (all FP32). */
struct HipGlm5Hc {
	void *fn = nullptr;
	void *base = nullptr;
	void *scale = nullptr;
	bool valid = false;
};

struct HipLayerWeights {
	LayerKind kind = LayerKind::FullAttention;
	uint32_t layer_index = 0u;

	void *attn_norm_w = nullptr;
	void *ffn_norm_w = nullptr;

	/* Encoder (BERT / ModernBERT / EmbeddingGemma) LayerNorm biases and post-sublayer norms */
	void *attn_norm_b = nullptr;
	void *ffn_norm_b = nullptr;
	void *attn_post_norm_w = nullptr; /* Gemma 2/3 & encoders: post-attention norm weight */
	void *attn_post_norm_b = nullptr;
	void *ffn_post_norm_w = nullptr; /* Gemma 2/3 & encoders: post-FFN norm weight */
	void *ffn_post_norm_b = nullptr;
	HipMhcWeights hc_attn;
	HipMhcWeights hc_ffn;

	/* FullAttention */
	bool has_fused_qkv = false;
	HipWeight attn_q;
	HipWeight attn_k;
	HipWeight attn_v;
	HipWeight attn_qkv_full;
	HipWeight attn_output;
	void *attn_q_bias = nullptr;
	void *attn_k_bias = nullptr;
	void *attn_v_bias = nullptr;
	void *attn_qkv_bias = nullptr;
	void *attn_output_bias = nullptr;
	void *attn_q_norm_w = nullptr;
	void *attn_k_norm_w = nullptr;
	void *attn_sinks = nullptr; /* per-head attention sink logits [n_heads] (gpt-oss) */
	bool has_output_gate = false;

	/* QSA Sparse Indexer (qwen4exp) */
	bool has_qsa = false;
	bool has_fused_idx_qk = false;
	uint32_t qsa_kpool = 0u;
	HipWeight idx_q;
	HipWeight idx_k;
	HipWeight idx_qk; /* fused fallback for non-row-sliceable formats */
	void *idx_q_norm_w = nullptr;
	void *idx_k_norm_w = nullptr;

	/* LinearAttention (Gated DeltaNet) */
	bool has_fused_qkvz = false;
	bool has_fused_ba = false;
	HipWeight attn_qkv;
	HipWeight attn_gate;
	HipWeight attn_qkvz; /* fused fallback for non-row-sliceable formats */
	HipWeight ssm_alpha;
	HipWeight ssm_beta;
	HipWeight ssm_ba; /* fused [beta | alpha] fallback for non-row-sliceable formats */
	HipWeight ssm_out;
	void *ssm_dt_bias = nullptr;
	void *ssm_a = nullptr;
	void *ssm_conv1d_w = nullptr;
	void *ssm_norm_w = nullptr;

	/* Mamba-2 (Nemotron-H, Granite 4.0 Hybrid, Bamba): shares ssm_out / ssm_dt_bias / ssm_a / ssm_conv1d_w / ssm_norm_w above */
	HipWeight ssm_in; /* [d_model -> d_inner + conv_dim + n_heads]: [z | xBC | dt] */
	void *ssm_in_bias = nullptr;
	void *ssm_conv1d_bias = nullptr;
	void *ssm_d = nullptr; /* float [n_heads] */
	void *ssm_out_bias = nullptr;

	/* LFM2 ShortConv */
	HipWeight sc_in; /* [d_model -> 3 * d_model]: [B | C | x] */
	HipWeight sc_out;
	void *sc_in_bias = nullptr;
	void *sc_conv_w = nullptr; /* float [d_model][l_cache] */
	void *sc_conv_bias = nullptr;
	void *sc_out_bias = nullptr;

	/* DeepSeek-family MLA: replaces the GQA projections above (attn_output / attn_output_bias are shared) */
	bool is_mla = false;
	bool mla_q_lora = false;
	HipWeight mla_q;    /* direct Q [d_model -> n_heads * qk_head_dim] */
	HipWeight mla_q_a;  /* [d_model -> q_lora_rank] */
	HipWeight mla_q_b;  /* [q_lora_rank -> n_heads * qk_head_dim] */
	HipWeight mla_kv_a; /* [d_model -> kv_lora_rank + rope] */
	HipWeight
		mla_kv_b; /* dense FP32 [n_heads * (nope + v)][kv_lora_rank]: W_UK then W_UV rows per head */
	void *mla_q_a_norm_w = nullptr;
	void *mla_kv_a_norm_w = nullptr;
	void *mla_q_bias = nullptr;
	void *mla_q_a_bias = nullptr;
	void *mla_kv_a_bias = nullptr;

	/* PLE (qwen4exp) */
	bool has_ple = false;
	uint32_t ple_layer_idx = 0u;
	uint32_t ple_key_streams = 1u;
	uint32_t ple_conv_streams = 1u;
	bool ple_k_norm_per_stream = false;
	bool ple_h_norm_per_stream = false;
	bool ple_c_norm_per_stream = false;
	HipWeight ple_key;
	HipWeight ple_value;
	void *ple_key_norm_w = nullptr;
	void *ple_hidden_norm_w = nullptr;
	void *ple_conv_norm_w = nullptr;
	void *ple_conv1d_w = nullptr;

	/* Dense SwiGLU FFN */
	HipWeight ffn_gate;
	HipWeight ffn_up;
	HipWeight ffn_down;
	HipWeight ffn_gate_up; /* encoder layers: fused [d_model -> 2 * d_ff], gate rows first */
	void *ffn_gate_up_bias = nullptr;
	void *ffn_gate_bias = nullptr;
	void *ffn_up_bias = nullptr;
	void *ffn_down_bias = nullptr;

	/* MoE FFN */
	bool is_moe = false;
	bool moe_fused_gate_up = false;
	bool has_shared_expert = false;
	uint32_t exp_start = 0u;
	uint32_t exp_end = 0u;
	uint32_t moe_d_ff_expert = 0u;
	HipWeight ffn_gate_inp;
	HipExpertWeight ffn_gate_exps;
	HipExpertWeight ffn_up_exps;
	HipExpertWeight ffn_gate_up_exps;
	HipExpertWeight ffn_down_exps;
	bool has_fused_shexp_gu = false;
	HipWeight ffn_gate_shexp;
	HipWeight ffn_up_shexp;
	HipWeight ffn_gate_up_shexp; /* fused fallback for non-row-sliceable formats */
	HipWeight ffn_down_shexp;
	void *ffn_gate_inp_shexp = nullptr;
	void *moe_router_bias =
		nullptr; /* DeepSeek e_score_correction_bias or gpt-oss pre-gate bias [n_experts] */
	void *moe_gate_up_exps_bias = nullptr; /* [n_local * 2 * d_ff_expert] FP32 (optional) */
	void *moe_gate_exps_bias = nullptr;    /* [n_local * d_ff_expert] FP32 (optional) */
	void *moe_up_exps_bias = nullptr;      /* [n_local * d_ff_expert] FP32 (optional) */
	void *moe_down_exps_bias =
		nullptr; /* [n_local * d_in] FP32 (optional); d_in = moe_latent_dim or d_model */
	bool moe_non_gated = false; /* 2-matrix ReLU^2 experts: ffn_up_exps + ffn_down_exps only */
	bool shared_non_gated =
		false; /* 2-matrix ReLU^2 shared expert: ffn_up_shexp + ffn_down_shexp */
	uint32_t moe_latent_dim = 0u; /* Nemotron-H latent MoE width (0 = experts run at d_model) */
	HipWeight moe_latent_down;    /* [d_model -> moe_latent_dim] */
	HipWeight moe_latent_up;      /* [moe_latent_dim -> d_model] */
	void *moe_latent_down_bias = nullptr;
	void *moe_latent_up_bias =
		nullptr; /* primary only: an experts_only worker serves the bare projection */

	/*
	 * Slot-cached routed experts (ExpertSlice::cache_slots). The ffn_*_exps weights and the bias buffers above hold
	 * moe_cache_slots slots instead of every local expert, and [exp_start, exp_end) is rewritten to the slot window
	 * [0, moe_cache_slots) that the registry kernels index; the layer's real expert range lives in moe_cache_. The
	 * expert tensors stay in the model store and stream into slots on demand; tv_moe_* are the metadata copies the
	 * stream and the CPU-cold evaluator read.
	 */
	bool moe_cached = false;
	uint32_t moe_cache_slots = 0u;
	TensorView tv_moe_gate_up;
	TensorView tv_moe_gate;
	TensorView tv_moe_up;
	TensorView tv_moe_down;
	TensorView tv_moe_gate_up_bias;
	TensorView tv_moe_gate_bias;
	TensorView tv_moe_up_bias;
	TensorView tv_moe_down_bias;
	bool has_tv_moe_gate_up_bias = false;
	bool has_tv_moe_gate_bias = false;
	bool has_tv_moe_up_bias = false;
	bool has_tv_moe_down_bias = false;

	/* GLM-5.3 generalized mHC sites (attention / FFN); the layer norms above stay in use */
	HipGlm5Hc glm5_hc_attn;
	HipGlm5Hc glm5_hc_ffn;

	/* GLM-5.3 Kimi Delta Attention (q / k / v / output reuse attn_q / attn_k / attn_v / attn_output) */
	HipWeight kda_f_a;           /* [d_model -> head_dim]: low-rank decay gate */
	HipWeight kda_f_b;           /* [head_dim -> width] */
	HipWeight kda_g_a;           /* [d_model -> head_dim]: low-rank output gate */
	HipWeight kda_g_b;           /* [head_dim -> width] */
	HipWeight kda_b;             /* [d_model -> num_heads]: delta-rule step size */
	void *kda_a_log = nullptr;   /* float [num_heads] */
	void *kda_dt_bias = nullptr; /* float [width] */
	void *kda_o_norm = nullptr;  /* float [head_dim] */
	void *kda_conv = nullptr;    /* float [3 * width][conv_kernel]: q | k | v taps */

	/* GLM-5.3 DeepSeek Sparse Attention indexer (rides on the MLA projections above) */
	bool has_dsa = false;
	HipWeight dsa_wq_b;           /* [q_lora_rank -> indexer heads * head_dim] */
	HipWeight dsa_wk;             /* [d_model -> head_dim] */
	HipWeight dsa_wproj;          /* [d_model -> indexer heads] */
	HipWeight dsa_gate;           /* [d_model -> head_dim]: key-pool gate (index_kpool > 1) */
	void *dsa_k_norm_w = nullptr; /* float [head_dim]: indexer key LayerNorm weight */
	void *dsa_k_norm_b = nullptr; /* float [head_dim]: its bias (absent: none) */
	void *dsa_ape =
		nullptr; /* float [kpool][head_dim]: key-pool position bias (index_kpool > 1) */

	/* Gemma 4 per-layer geometry, KV sharing, parallel dense+MoE, token PLE, and layer_scalar */
	uint32_t n_kv_heads = 0u;
	uint32_t head_dim = 0u;
	int32_t kv_source_layer = -1;
	bool k_eq_v = false;
	void *moe_router_scale = nullptr;     /* [d_model] */
	void *moe_per_expert_scale = nullptr; /* [n_experts] */
	void *ffn_pre_norm_2_w = nullptr;     /* [d_model] */
	void *ffn_post_norm_1_w = nullptr;    /* [d_model] */
	void *ffn_post_norm_2_w = nullptr;    /* [d_model] */
	bool has_gemma4_ple = false;
	HipWeight gemma4_ple_inp_gate;          /* [d_model -> gemma4_ple_dim] */
	HipWeight gemma4_ple_proj;              /* [gemma4_ple_dim -> d_model] */
	void *gemma4_ple_post_norm_w = nullptr; /* [d_model] */
	float layer_output_scale = 1.0f;

	/* Gemma 3n AltUp / Laurel / Gaussian Top-K sparsity. The tiny p x p coefficient tables stay FP32 device buffers. */
	bool has_altup = false;
	void *altup_correct_coef = nullptr;  /* float [p * p] */
	void *altup_predict_coef = nullptr;  /* float [p * p * p] */
	void *altup_correct_scale = nullptr; /* float [d_model] (absent: none) */
	void *altup_router_norm_w = nullptr; /* float [d_model] */
	HipWeight altup_router;              /* [d_model -> p] */
	bool has_laurel = false;
	HipWeight laurel_l;                 /* [d_model -> laurel_rank] */
	HipWeight laurel_r;                 /* [laurel_rank -> d_model] */
	void *laurel_post_norm_w = nullptr; /* float [d_model] */
	float ffn_sparsity_std_mul =
		-std::numeric_limits<float>::infinity(); /* finite: Gaussian Top-K gate cutoff */
};

struct HipMtpWeights {
	bool loaded = false;
	uint32_t enorm_dim = 0u;
	uint32_t hnorm_dim = 0u;
	void *enorm_w = nullptr;
	void *hnorm_w = nullptr;
	void *head_norm_w = nullptr;
	HipWeight eh_proj;
	HipMhcWeights hc_head;
	HipLayerWeights layer;
};

struct HipLayerState {
	/* Contiguous FP16 KV cache (used ONLY by slot-0-only mtp_state_) */
	void *k_cache = nullptr;
	void *v_cache = nullptr;
	size_t kv_bytes = 0u;

	/* Stage 2b.4 Head-major paged KV pools: [num_blocks, n_kv_heads, 16, row_bytes] */
	void *k_pool = nullptr;
	void *v_pool = nullptr;
	size_t k_pool_bytes = 0u;
	size_t v_pool_bytes = 0u;
	uint32_t kv_cap_blocks = 0u;

	/* Per-layer attention geometry: sliding_window > 0 attends only the last W keys; ring_blocks > 0 stores the
	 * layer's K/V in a bounded per-slot ring (slot s owns blocks [s * ring_blocks, (s + 1) * ring_blocks)). */
	uint32_t sliding_window = 0u;
	uint32_t ring_blocks = 0u;
	size_t ring_k_slot_bytes = 0u;
	size_t ring_v_slot_bytes = 0u;
	bool rope_local = false; /* layer uses the unscaled rope_theta_local table */

	/* QSA indexer caches */
	void *idx_k_raw = nullptr;
	void *idx_k_pool = nullptr;
	size_t idx_k_raw_bytes = 0u;
	size_t idx_k_pool_bytes = 0u;

	/* GLM-5.3 DSA indexer: per-token [key | pool gate] rows [slot][max_seq][2 * head_dim] and pooled keys [slot][blocks][head_dim] */
	void *dsa_idx = nullptr;
	void *dsa_pool = nullptr;
	size_t dsa_idx_bytes = 0u;  /* per slot */
	size_t dsa_pool_bytes = 0u; /* per slot */
	std::vector<uint32_t>
		dsa_pooled; /* per slot: pooled blocks already built (host bookkeeping) */

	/* LinearAttention FP32 recurrent states + snapshots + history ring */
	void *conv_state = nullptr;
	void *delta_s = nullptr;
	void *snap_conv_state = nullptr;
	void *snap_delta_s = nullptr;
	void *hist_conv = nullptr;
	void *hist_s = nullptr;
	size_t conv_bytes = 0u;
	size_t s_bytes = 0u;
	uint32_t hist_ssm_cursor = 0u;

	/* PLE conv1d state + snapshot + history ring */
	void *ple_conv_state = nullptr;
	void *snap_ple_conv_state = nullptr;
	void *hist_ple_conv = nullptr;
	size_t ple_conv_bytes = 0u;
	uint32_t hist_ple_cursor = 0u;
};

/* -------------------------------------------------------------------------- */
/* HipBackend implementation                                                  */
/* -------------------------------------------------------------------------- */

struct HipScopeLayerCtx {
	bool want_reads = false;
	bool want_routing = false;
	bool batched = false;
	uint32_t n_tokens = 0u;
	std::vector<float> reads;
	std::vector<int32_t> exp_ids;
	std::vector<float> exp_weights;
};

struct HipSlotBatchSpec {
	uint32_t slot_id = 0u;
	uint32_t pos = 0u;
	uint32_t n_tokens = 0u;
	const uint32_t *batch_slots = nullptr;
	const uint32_t *batch_positions = nullptr;
	uint32_t n_items = 0u;
	bool verify_batched = false;

	bool is_batched() const
	{
		return batch_slots != nullptr;
	}

	static HipSlotBatchSpec single(uint32_t slot_id, uint32_t pos, uint32_t n_tokens)
	{
		return HipSlotBatchSpec{slot_id, pos, n_tokens, nullptr, nullptr, 0u, false};
	}

	static HipSlotBatchSpec batched(const uint32_t *slots, const uint32_t *positions,
	                                uint32_t n_items, bool verify_batched)
	{
		return HipSlotBatchSpec{0u, 0u, n_items, slots, positions, n_items, verify_batched};
	}
};

/* Latent cache geometry: the paged pool in the configured KV type, or the contiguous FP16 cache of the MTP block. */
struct MlaCacheView {
	uint32_t kv_type;
	uint32_t row_bytes;
	uint32_t max_blocks;
};

/* Runtime LoRA adapters, active bindings, and reusable [n_tokens, rank] FP32 scratch */
struct HipLoraTarget {
	LoraSlotKey base_key{};
	uint32_t in_dim = 0u;
	uint32_t out_dim = 0u;
	uint32_t out_offset = 0u;
	uint32_t rank = 0u;
	float base_scale = 1.0f;
	void *a_dev = nullptr;
	void *b_dev = nullptr;
};

struct HipLoraAdapter {
	std::vector<HipLoraTarget> targets;
};

struct ActiveHipLoraEntry {
	const HipLoraTarget *target = nullptr;
	float eff_scale = 1.0f;
};

struct HipDeviceOnlySlab {
	void *ptr = nullptr;
	size_t bytes = 0u;
	bool is_device_local_vram = false;
};

/* Multimodal state: per-slot scalar decode RoPE offset, the 3D MRoPE axis table, and the transient per-chunk
 * coordinates / DeepStack residuals (device-resident, cleared on every exit of run_layer_range_slot). */
struct DeepStackDev {
	void *rows = nullptr; /* uint32 [n_rows] */
	void *emb = nullptr;  /* float [n_rows, d_model] */
	uint32_t n_rows = 0u;
	uint32_t n_tokens = 0u;
};

} /* namespace cinder::hip_internal */

#endif /* CINDER_BACKEND_HIP_INTERNAL_HIP_BACKEND_TYPES_H */
