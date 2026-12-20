/*
 * Cinder: engine/model_memory_geometry.cpp
 *
 * Pure zero-GPU implementation of backend state geometry, per-layer KV / SWA /
 * indexer / recurrent state sizing, scratch estimation, drafter sizing, and
 * modality placement truth (ADR 0004).
 */
#include "model_memory_geometry.h"

#include "glm5_model.h"
#include "mla_model.h"
#include "moe_grouping.h"
#include "prefill_kernels.h"

#include <algorithm>

namespace cinder
{
namespace
{

bool has_linear_layers_geom(const ModelConfig &cfg)
{
	for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
		if (cfg.layer_kind(l) == LayerKind::LinearAttention)
			return true;
	}
	return false;
}

bool has_full_attention_layers_geom(const ModelConfig &cfg)
{
	for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
		if (cfg.layer_kind(l) == LayerKind::FullAttention)
			return true;
	}
	return false;
}

bool has_kda_layers_geom(const ModelConfig &cfg)
{
	for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
		if (cfg.layer_kind(l) == LayerKind::KdaLinearAttention)
			return true;
	}
	return false;
}

bool has_dsa_layers_geom(const ModelConfig &cfg)
{
	for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
		if (cfg.layer_kind(l) == LayerKind::DsaMla)
			return true;
	}
	return false;
}

bool is_qsa_layer_geom(const ModelConfig &cfg, LayerKind kind, uint32_t kpool)
{
	return !cfg.uses_mla() && kind == LayerKind::FullAttention && kpool > 0u &&
	       cfg.indexer_n_heads > 0u && cfg.indexer_head_dim > 0u;
}

uint64_t safe_kv_row_bytes(KvCacheType t, uint32_t head_dim)
{
	if (head_dim == 0u)
		return 0u;
	if (kv_type_valid_for_head_dim(t, head_dim))
		return static_cast<uint64_t>(kv_row_bytes(t, head_dim));
	return static_cast<uint64_t>(head_dim) * sizeof(uint16_t);
}

} /* namespace */

BackendStateGeometry build_backend_state_geometry(const ModelConfig &cfg, uint32_t layer_start,
                                                  uint32_t layer_end,
                                                  const BackendStateGeometryOptions &opts)
{
	BackendStateGeometry geom{};
	geom.magic = opts.magic;
	geom.layer_start = layer_start;
	geom.layer_end = layer_end;
	geom.n_kv_heads = (opts.mla_single_kv_head && cfg.uses_mla()) ? 1u : cfg.n_kv_heads;
	/* An MLA cache row is the compressed [c_kv | k_pe] latent: one "KV head", no V. */
	geom.head_dim = cfg.uses_mla() ? cfg.mla.kv_row_elems() : cfg.head_dim;
	geom.latent_kv = opts.latent_kv || cfg.uses_mla();
	geom.indexer_head_dim = cfg.indexer_head_dim;
	geom.experts_only = opts.experts_only;
	geom.has_mtp = opts.has_mtp;
	geom.mtp_dsa_idx_dim =
		(opts.has_mtp && cfg.is_glm5() && opts.mtp_has_dsa) ? cfg.glm5.dsa.head_dim : 0u;
	geom.has_ple = cfg.has_ple() && opts.has_any_ple;
	geom.require_4b_align = opts.require_4b_align;
	geom.require_mtl_buffer = opts.require_mtl_buffer;
	geom.supports_swa_ring = opts.supports_swa_ring;
	geom.bidirectional = opts.bidirectional || cfg.is_bidirectional();

	if (opts.experts_only || layer_end <= layer_start)
		return geom;

	const size_t conv_hist =
		(cfg.ssm_conv_kernel > 1u) ? static_cast<size_t>(cfg.ssm_conv_kernel - 1u) : 0u;
	const size_t conv_b = static_cast<size_t>(cfg.ssm_qkv_dim) * conv_hist * sizeof(float);
	const size_t s_elems = static_cast<size_t>(cfg.ssm_val_heads) *
	                       static_cast<size_t>(cfg.ssm_key_dim) *
	                       static_cast<size_t>(cfg.ssm_val_dim);
	const size_t dil = std::max<uint32_t>(1u, cfg.ple_ngram_size);
	const size_t ple_h = (cfg.ple_conv_kernel > 1u)
	                             ? static_cast<size_t>(cfg.ple_conv_kernel - 1u) * dil
	                             : 0u;
	const size_t ple_b = static_cast<size_t>(cfg.residual_dim()) * ple_h * sizeof(float);

	const uint32_t count = layer_end - layer_start;
	geom.layers.reserve(count);
	for (uint32_t i = 0u; i < count; ++i) {
		const uint32_t gl = layer_start + i;
		const LayerKind kind = cfg.layer_kind(gl);
		StateLayerDesc ld{};
		ld.kind = kind;
		const uint32_t kpool = cfg.qsa_compress_ratio(gl);
		const bool is_qsa = is_qsa_layer_geom(cfg, kind, kpool);
		ld.has_qsa = is_qsa;
		ld.qsa_kpool = is_qsa ? kpool : 0u;
		if (!opts.guard_swa_by_kv || (!cfg.uses_mla() && layer_kind_has_kv(kind)))
			ld.sliding_window = cfg.layer_sliding_window(gl);
		ld.n_kv_heads = (opts.mla_single_kv_head && cfg.uses_mla())
		                        ? 1u
		                        : cfg.n_kv_heads_for_layer(gl);
		ld.head_dim = cfg.uses_mla() ? cfg.mla.kv_row_elems() : cfg.head_dim_for_layer(gl);
		ld.kv_source_layer = cfg.kv_source_layer(gl);

		if (kind == LayerKind::LinearAttention || kind == LayerKind::Mamba2) {
			ld.conv_bytes = conv_b;
			ld.s_elems = s_elems;
		} else if (kind == LayerKind::ShortConv) {
			const size_t sc_hist =
				(cfg.shortconv_l_cache > 1u)
					? static_cast<size_t>(cfg.shortconv_l_cache - 1u)
					: 0u;
			ld.conv_bytes = static_cast<size_t>(cfg.d_model) * sc_hist * sizeof(float);
			ld.s_elems = 0u;
		} else if (kind == LayerKind::KdaLinearAttention) {
			ld.conv_bytes = cfg.glm5.kda.conv_state_elems() * sizeof(float);
			ld.s_elems = cfg.glm5.kda.delta_state_elems();
		} else if (kind == LayerKind::DsaMla) {
			ld.dsa_idx_dim = cfg.glm5.dsa.head_dim;
		}
		if (geom.has_ple && cfg.is_ple_layer(gl))
			ld.ple_conv_bytes = ple_b;
		geom.layers.push_back(ld);
	}
	return geom;
}

LayerStateBreakdown estimate_layer_state_breakdown(const ModelConfig &cfg, uint32_t layer_idx,
                                                   uint32_t ctx_len, uint32_t prefill_chunk,
                                                   KvCacheType kv_type_k, KvCacheType kv_type_v,
                                                   RecurrentStateFormat live_fmt,
                                                   bool include_paged_kv)
{
	LayerStateBreakdown out{};
	if (layer_idx >= cfg.n_layers || cfg.is_bidirectional() || cfg.is_whisper() ||
	    cfg.is_parakeet() || cfg.arch == ArchKind::Qwen3Tts || cfg.arch == ArchKind::Kokoro)
		return out;

	if (cfg.is_inkling2()) {
		const Inkling2Params &ik = cfg.inkling2;
		const uint64_t visits = inkling2_layer_visits(ik, layer_idx);
		const uint64_t row = static_cast<uint64_t>(cfg.n_kv_heads) *
		                     (safe_kv_row_bytes(kv_type_k, cfg.head_dim) +
		                      safe_kv_row_bytes(kv_type_v, cfg.head_dim));
		if (inkling2_layer_uses_ring(ik, layer_idx)) {
			if (ik.sliding_window > 0u) {
				const uint64_t need =
					(static_cast<uint64_t>(ik.sliding_window) + kKvBlockSize -
				         1ull) / kKvBlockSize +
					1ull;
				const uint64_t ring_blocks =
					(ctx_len > 0u)
						? std::min<uint64_t>(
							  need,
							  KvBlockPool::blocks_for_tokens(ctx_len))
						: need;
				out.swa_ring_bytes_per_slot += visits * ring_blocks *
				                               static_cast<uint64_t>(kKvBlockSize) *
				                               row;
			}
		} else if (include_paged_kv) {
			out.kv_bytes_per_token += visits * row;
		}
		if (ik.shortconv_kernel > 1u) {
			const uint64_t conv_b = static_cast<uint64_t>(inkling2_conv_channels(cfg)) *
			                        static_cast<uint64_t>(ik.shortconv_kernel - 1u) *
			                        sizeof(float);
			out.recurrent_bytes_per_slot += visits * conv_b;
		}
		return out;
	}

	const LayerKind kind = cfg.layer_kind(layer_idx);
	if (layer_kind_has_kv(kind)) {
		if (cfg.uses_mla()) {
			if (cfg.layer_owns_kv(layer_idx) && include_paged_kv) {
				const uint32_t elems =
					static_cast<uint32_t>(cfg.mla.kv_row_elems());
				out.kv_bytes_per_token += safe_kv_row_bytes(kv_type_k, elems);
			}
		} else if (cfg.layer_owns_kv(layer_idx)) {
			const uint32_t l_nkvh = cfg.n_kv_heads_for_layer(layer_idx);
			const uint32_t l_hd = cfg.head_dim_for_layer(layer_idx);
			const uint64_t row = static_cast<uint64_t>(l_nkvh) *
			                     (safe_kv_row_bytes(kv_type_k, l_hd) +
			                      safe_kv_row_bytes(kv_type_v, l_hd));
			const uint32_t sw = cfg.layer_sliding_window(layer_idx);
			if (sw > 0u) {
				const uint32_t eff_chunk =
					(prefill_chunk > 0u) ? prefill_chunk : kDefaultPrefillChunk;
				const uint64_t rblks =
					KvBlockPool::swa_ring_blocks_for(sw, ctx_len, eff_chunk);
				out.swa_ring_bytes_per_slot +=
					rblks * static_cast<uint64_t>(kKvBlockSize) * row;
			} else if (include_paged_kv) {
				out.kv_bytes_per_token += row;
			}
		}

		const uint32_t kpool = cfg.qsa_compress_ratio(layer_idx);
		if (is_qsa_layer_geom(cfg, kind, kpool)) {
			const uint64_t idx_row =
				static_cast<uint64_t>(cfg.indexer_head_dim) * sizeof(float);
			const uint64_t max_blk = static_cast<uint64_t>(ctx_len / kpool) + 1ull;
			out.indexer_bytes_per_slot +=
				(static_cast<uint64_t>(ctx_len) + max_blk) * idx_row;
		}
		if (kind == LayerKind::DsaMla && cfg.glm5.dsa.head_dim > 0u) {
			const DsaIndexerParams &dp = cfg.glm5.dsa;
			const uint64_t idx_row = static_cast<uint64_t>(dp.head_dim) * sizeof(float);
			out.indexer_bytes_per_slot +=
				static_cast<uint64_t>(ctx_len) * 2ull * idx_row;
			if (dp.kpool > 0u) {
				const uint64_t max_blk =
					static_cast<uint64_t>(ctx_len / dp.kpool) + 2ull;
				out.indexer_bytes_per_slot += max_blk * idx_row;
			}
		}
	} else {
		uint64_t rec_unit = 0u;
		if (kind == LayerKind::KdaLinearAttention) {
			const uint64_t conv_b =
				static_cast<uint64_t>(cfg.glm5.kda.conv_state_elems()) *
				sizeof(float);
			const uint64_t s_b = static_cast<uint64_t>(
				recurrent_state_bytes(live_fmt, cfg.glm5.kda.delta_state_elems()));
			rec_unit = conv_b + s_b;
		} else if (kind == LayerKind::ShortConv) {
			const uint64_t sc_hist =
				(cfg.shortconv_l_cache > 1u)
					? static_cast<uint64_t>(cfg.shortconv_l_cache - 1u)
					: 0ull;
			rec_unit = static_cast<uint64_t>(cfg.d_model) * sc_hist * sizeof(float);
		} else if (kind == LayerKind::LinearAttention || kind == LayerKind::Mamba2) {
			const uint64_t conv_hist =
				(cfg.ssm_conv_kernel > 1u)
					? static_cast<uint64_t>(cfg.ssm_conv_kernel - 1u)
					: 0ull;
			const uint64_t conv_b =
				static_cast<uint64_t>(cfg.ssm_qkv_dim) * conv_hist * sizeof(float);
			const size_t s_elems = static_cast<size_t>(cfg.ssm_val_heads) *
			                       static_cast<size_t>(cfg.ssm_key_dim) *
			                       static_cast<size_t>(cfg.ssm_val_dim);
			const uint64_t s_b =
				static_cast<uint64_t>(recurrent_state_bytes(live_fmt, s_elems));
			rec_unit = conv_b + s_b;
		}
		out.recurrent_bytes_per_slot += rec_unit;
	}

	if (cfg.is_ple_layer(layer_idx) && cfg.ple_conv_kernel > 1u) {
		const uint64_t dil = std::max<uint32_t>(1u, cfg.ple_ngram_size);
		const uint64_t hist_len = static_cast<uint64_t>(cfg.ple_conv_kernel - 1u) * dil;
		const uint64_t ple_bytes =
			static_cast<uint64_t>(cfg.residual_dim()) * hist_len * sizeof(float);
		out.recurrent_bytes_per_slot += ple_bytes;
	}

	return out;
}

uint64_t fit_physical_kv_token_rows(uint32_t ctx_len, uint32_t slots, uint32_t kv_pool_tokens)
{
	const uint64_t eff_slots = std::max<uint64_t>(1ull, static_cast<uint64_t>(slots));
	if (kv_pool_tokens > 0u) {
		return static_cast<uint64_t>(
			       KvBlockPool::default_pool_blocks(1u, 0u, kv_pool_tokens)) *
		       static_cast<uint64_t>(kKvBlockSize);
	}
	if (ctx_len == 0u)
		return 0u;
	uint64_t num_blocks = 0u;
	if (eff_slots <= 0xFFFFFFFFull) {
		num_blocks = KvBlockPool::default_pool_blocks(static_cast<uint32_t>(eff_slots),
		                                              ctx_len, 0u);
	}
	if (num_blocks == 0u) {
		num_blocks =
			eff_slots * static_cast<uint64_t>(KvBlockPool::blocks_for_tokens(ctx_len));
	}
	return num_blocks * static_cast<uint64_t>(kKvBlockSize);
}

uint64_t PartitionStateEstimate::total_bytes(uint32_t ctx_len, uint32_t n_slots,
                                             uint32_t kv_pool_tokens) const
{
	uint64_t paged_kv_bytes = 0u;
	if (kv_bytes_per_token > 0u) {
		const uint64_t rows = std::max<uint64_t>(
			static_cast<uint64_t>(kKvBlockSize),
			fit_physical_kv_token_rows(ctx_len, n_slots, kv_pool_tokens));
		paged_kv_bytes = rows * kv_bytes_per_token;
	}
	return paged_kv_bytes + fixed_swa_ring_bytes + indexer_bytes + recurrent_bytes;
}

PartitionStateEstimate estimate_partition_state_bytes(const ModelConfig &cfg, uint32_t layer_start,
                                                      uint32_t layer_end, uint32_t ctx_len,
                                                      uint32_t prefill_chunk, uint32_t n_slots,
                                                      uint32_t recurrent_slots, uint32_t hist_slots,
                                                      KvCacheType kv_type_k, KvCacheType kv_type_v,
                                                      RecurrentStateFormat live_fmt,
                                                      bool include_paged_kv)
{
	PartitionStateEstimate out{};
	if (layer_start >= layer_end || layer_start >= cfg.n_layers)
		return out;
	const uint32_t end = std::min(layer_end, cfg.n_layers);
	const uint64_t rec_mult =
		static_cast<uint64_t>(recurrent_slots) + static_cast<uint64_t>(hist_slots);
	for (uint32_t l = layer_start; l < end; ++l) {
		const LayerStateBreakdown unit =
			estimate_layer_state_breakdown(cfg, l, ctx_len, prefill_chunk, kv_type_k,
		                                       kv_type_v, live_fmt, include_paged_kv);
		out.kv_bytes_per_token += unit.kv_bytes_per_token;
		out.fixed_swa_ring_bytes +=
			static_cast<uint64_t>(n_slots) * unit.swa_ring_bytes_per_slot;
		out.indexer_bytes += static_cast<uint64_t>(n_slots) * unit.indexer_bytes_per_slot;
		out.recurrent_bytes += rec_mult * unit.recurrent_bytes_per_slot;
	}
	return out;
}

uint64_t estimate_mla_attention_scratch_bytes(const ModelConfig &cfg, uint32_t prefill_chunk,
                                              uint32_t max_batch_size, uint32_t max_verify_rows,
                                              uint64_t cap, MatmulPath matmul_path)
{
	const uint64_t eff_chunk = (prefill_chunk > 0u) ? prefill_chunk : kDefaultPrefillChunk;
	const uint64_t eff_cap = std::max<uint64_t>(
		{(cap > 0u) ? cap : 128ull, eff_chunk, static_cast<uint64_t>(max_verify_rows)});
	const uint64_t kAbsMaxItems = std::max<uint64_t>(
		{static_cast<uint64_t>(kMlaDecompressMinTokens - 1u),
	         static_cast<uint64_t>(kMaxBatchSlots),
	         static_cast<uint64_t>(std::clamp(max_batch_size, 1u, kMaxBatchSlots))});

	const MlaParams &mp = cfg.mla;
	const uint64_t H = cfg.n_heads;
	const uint64_t dq = mp.qk_head_dim();
	const uint64_t dv = mp.v_head_dim;
	const uint64_t kvl = mp.kv_lora_rank;
	const uint64_t abs_it =
		cfg.is_glm5() ? std::max(kAbsMaxItems, kGeomGlm5SparseItems) : kAbsMaxItems;
	const uint64_t splits =
		(H == 0u || H >= kGeomMlaSplitKTargetWg)
			? 1ull
			: std::clamp<uint64_t>((kGeomMlaSplitKTargetWg + H - 1ull) / H, 2ull,
	                                       kGeomMlaMaxSplitK);

	uint64_t floats = eff_cap * H * (dq + dv);    /* q, per-head attention output */
	floats += eff_cap * mp.kv_row_elems();        /* raw kv_a projection */
	floats += 2ull * abs_it * H * kvl;            /* absorbed queries, latent outputs */
	floats += abs_it * H * splits * (kvl + 2ull); /* Split-K partials: row + (m, l) */
	if (mp.q_lora_rank > 0u)
		floats += 2ull * eff_cap * mp.q_lora_rank; /* q_a and its RMS-normed copy */
	uint64_t bytes = floats * sizeof(float);
	if (matmul_path != MatmulPath::Scalar)
		bytes += kGeomMlaPrefillScratchBytes + eff_cap * H * 2ull * sizeof(float);
	return bytes;
}

uint64_t estimate_partition_scratch_bytes(const ModelConfig &cfg, const EngineOptions &opts,
                                          bool experts_only, bool has_head, uint32_t ctx_len)
{
	const uint64_t cap = std::max<uint64_t>(
		{128ull, static_cast<uint64_t>(std::max<uint32_t>(1u, opts.prefill_chunk)),
	         static_cast<uint64_t>(spec_max_verify_rows(opts))});
	const uint64_t d = cfg.d_model;
	const uint64_t res_d = cfg.residual_dim();
	uint64_t bytes = 2ull * cap * d * sizeof(float); /* x_norm + proj */

	if (cfg.is_moe()) {
		const uint64_t top_k = std::max<uint32_t>(1u, cfg.n_experts_used);
		bytes += cap * top_k *
		         (sizeof(int32_t) + sizeof(float) +
		          static_cast<uint64_t>(cfg.d_ff_expert) * sizeof(float));
		if (!experts_only) {
			bytes += cap * cfg.n_experts * sizeof(float);
			const uint64_t d_sh =
				(cfg.d_ff_shared > 0u) ? cfg.d_ff_shared : cfg.d_ff_expert;
			bytes += cap * (2ull * d_sh + d) * sizeof(float);
		}
		if (cfg.moe_latent_size > 0u)
			bytes += 2ull * cap * cfg.moe_latent_size * sizeof(float);

		if (cfg.swiglu_limit > 0.0f || cfg.moe_latent_size > 0u ||
		    cfg.moe_ffn_act == FfnActivation::ReLU2) {
			const uint64_t exp_in_d = std::max<uint64_t>(d, cfg.moe_latent_size);
			bytes += cap * (exp_in_d + 3ull * cfg.d_ff_expert) * sizeof(float);
			bytes += cap * top_k * (sizeof(uint32_t) + sizeof(float));
			if (cfg.moe_ffn_act == FfnActivation::ReLU2)
				bytes += cap * top_k * (2ull * cfg.d_ff_expert + 1ull) *
				         sizeof(float);
		} else if (opts.matmul_path != MatmulPath::Scalar) {
			const uint32_t n_local = std::min(cfg.n_experts, kGeomGroupedMoeMaxExperts);
			const uint32_t cap32 =
				static_cast<uint32_t>(std::min<uint64_t>(cap, 0xFFFFFFFFull));
			bytes += cap * top_k * (4ull * d + 8ull);
			bytes += static_cast<uint64_t>(
					 moe_max_group_tiles(cap32, static_cast<uint32_t>(top_k),
			                                     n_local, kGeomGroupedMoeTileRows)) *
			         sizeof(MoeGroupTileDesc);
			bytes += (static_cast<uint64_t>(n_local) + 2ull) * sizeof(uint32_t);
		}
	}

	if (!experts_only) {
		bytes += cap * (sizeof(int32_t) + 2ull * res_d * sizeof(float));
		if (cfg.parallel_attn_ffn)
			bytes += cap * d * sizeof(float); /* par_norm_buf_ */

		if (cfg.has_any_mamba2() || cfg.has_any_shortconv()) {
			const bool m2 = cfg.has_any_mamba2();
			const bool sc = cfg.has_any_shortconv();
			const uint64_t in_w = std::max<uint64_t>(
				m2 ? static_cast<uint64_t>(cfg.ssm_inner_dim) + cfg.ssm_qkv_dim +
						cfg.ssm_val_heads
				   : 0ull,
				sc ? 3ull * d : 0ull);
			const uint64_t conv_w =
				std::max<uint64_t>(m2 ? cfg.ssm_qkv_dim : 0ull, sc ? d : 0ull);
			const uint64_t y_w =
				std::max<uint64_t>(m2 ? cfg.ssm_inner_dim : 0ull, sc ? d : 0ull);
			bytes += cap * (in_w + conv_w + y_w) * sizeof(float);
		}

		if (cfg.uses_mla()) {
			if (has_dsa_layers_geom(cfg) || has_full_attention_layers_geom(cfg) ||
			    cfg.has_mtp()) {
				bytes += estimate_mla_attention_scratch_bytes(
					cfg, opts.prefill_chunk, opts.max_batch_size,
					spec_max_verify_rows(opts), cap, opts.matmul_path);
			}
		} else {
			const uint64_t q_dim = static_cast<uint64_t>(cfg.n_heads) * cfg.head_dim;
			const uint64_t kv_dim =
				static_cast<uint64_t>(cfg.n_kv_heads) * cfg.head_dim;
			bytes += cap * (4ull * q_dim + 2ull * kv_dim) * sizeof(float);

			if (has_full_attention_layers_geom(cfg)) {
				const uint64_t n_slots = std::clamp<uint64_t>(opts.max_batch_size,
				                                              1ull, kMaxBatchSlots);
				bytes += n_slots * static_cast<uint64_t>(cfg.n_heads) *
				         kGeomMaxGqaSplitK *
				         (static_cast<uint64_t>(cfg.head_dim) + 2ull) *
				         sizeof(float);
			}
		}

		if (has_linear_layers_geom(cfg)) {
			bytes += cap *
			         (2ull * cfg.ssm_qkv_dim + 2ull * cfg.ssm_inner_dim +
			          2ull * cfg.ssm_val_heads) *
			         sizeof(float);
			if (opts.matmul_path != MatmulPath::Scalar && cfg.ssm_val_heads > 0u &&
			    deltanet_chunk_dims_eligible(cfg.ssm_key_dim, cfg.ssm_val_dim)) {
				const uint32_t cap32 = static_cast<uint32_t>(
					std::min<uint64_t>(cap, 0xFFFFFFFFull));
				bytes += deltanet_chunk_scratch_bytes(
					cap32, cfg.ssm_val_heads, cfg.ssm_key_dim, cfg.ssm_val_dim);
			}
		}
		if (has_kda_layers_geom(cfg)) {
			const KdaParams &kp = cfg.glm5.kda;
			const uint64_t W = kp.width();
			const uint64_t H = kp.num_heads;
			const uint64_t hd = kp.head_dim;
			const uint64_t rows =
				(std::min<uint64_t>(cap, kGeomKdaSubBatch) / kKdaChunkSize) *
				kKdaChunkSize;
			const uint64_t chunks = rows / kKdaChunkSize;
			const uint64_t kda_floats = 9ull * rows * W + rows * (H + hd) +
			                            4ull * H * rows * hd +
			                            H * rows * kKdaChunkSize + H * chunks * hd;
			bytes += kda_floats * sizeof(float);
		}
		if (has_dsa_layers_geom(cfg) && cfg.glm5.dsa.head_dim > 0u &&
		    cfg.glm5.dsa.kpool > 0u) {
			const DsaIndexerParams &dp = cfg.glm5.dsa;
			const uint64_t id = dp.head_dim;
			const uint64_t ih = dp.n_heads;
			const uint64_t keep = std::max<uint64_t>(1ull, dp.topk / dp.kpool);
			const uint64_t eff_ctx = std::max<uint64_t>(ctx_len, cfg.max_seq_len);
			const uint64_t max_blk =
				std::max<uint64_t>(16ull, eff_ctx / dp.kpool + 2ull);
			bytes += (cap * (2ull * id + ih) +
			          kGeomGlm5SparseItems * (ih * id + max_blk)) *
			         sizeof(float);
			bytes += kGeomGlm5SparseItems * (keep + 1ull) * sizeof(uint32_t);
		}
		if (cfg.has_any_dense_ffn_layer() && cfg.max_d_ff() > 0u)
			bytes += 2ull * cap * cfg.max_d_ff() * sizeof(float);
		if (cfg.has_mhc()) {
			if (cfg.is_glm5()) {
				const uint64_t hc = cfg.hc_mult;
				const uint64_t rows = (2ull + hc) * hc;
				bytes +=
					cap *
					(static_cast<uint64_t>(glm5_mhc_inject_width(cfg.hc_mult)) +
				         rows + 1ull) *
					sizeof(float);
			} else {
				const uint64_t lr = std::max<uint32_t>(1u, cfg.hc_low_rank);
				bytes += cap * (res_d + 2ull * lr + 3ull * cfg.hc_mult) *
				         sizeof(float);
			}
		}
		if (cfg.indexer_n_heads > 0u && cfg.indexer_head_dim > 0u) {
			uint32_t min_kpool = 0u;
			for (uint32_t r : cfg.compress_ratios) {
				if (r > 0u && (min_kpool == 0u || r < min_kpool))
					min_kpool = r;
			}
			if (min_kpool == 0u)
				min_kpool = cfg.indexer_kpool;
			if (min_kpool > 0u) {
				const uint64_t eff_ctx =
					std::max<uint64_t>(ctx_len, cfg.max_seq_len);
				const uint64_t max_blk =
					std::max<uint64_t>(256ull, eff_ctx / min_kpool + 2ull);
				const uint64_t sel_blk =
					std::max<uint64_t>(1ull, cfg.indexer_top_k / min_kpool);
				bytes += cap *
				         (static_cast<uint64_t>(cfg.indexer_n_heads) *
				                  cfg.indexer_head_dim +
				          cfg.indexer_head_dim + max_blk) *
				         sizeof(float);
				bytes += cap * (sel_blk + 1ull) * sizeof(uint32_t);
			}
		}
		if (cfg.has_ple()) {
			const uint64_t emb_dim =
				static_cast<uint64_t>(cfg.ple_n_heads) * cfg.ple_head_dim;
			const uint64_t n_ple = std::max<size_t>(1u, cfg.ple_layers.size());
			bytes += n_ple * cap * emb_dim * sizeof(float);
			bytes += cap * 4ull * res_d * sizeof(float);
		}
		if (cfg.has_gemma4_ple()) {
			bytes += cap *
			         (d + (std::max<uint64_t>(1ull, cfg.n_layers) + 1ull) *
			                      cfg.gemma4_ple_dim) *
			         sizeof(float);
		}
		if (cfg.has_altup()) {
			bytes += cap *
			         (res_d + 4ull * d + cfg.altup_num_inputs +
			          std::max<uint64_t>(1ull, cfg.laurel_rank)) *
			         sizeof(float);
		}
		if (has_head) {
			const uint64_t logit_rows = std::max<uint64_t>(
				{1ull, static_cast<uint64_t>(spec_max_verify_rows(opts)),
			         std::clamp<uint64_t>(opts.max_batch_size, 1ull, kMaxBatchSlots)});
			bytes += logit_rows * cfg.vocab_size * sizeof(float);
		}
	}

	return bytes;
}

MtpStateGeometry estimate_mtp_state_geometry(const ModelConfig &cfg)
{
	MtpStateGeometry out{};
	out.kv_bytes_per_token =
		cfg.uses_mla() ? static_cast<uint64_t>(mla_compressed_kv_row_elems(cfg.mla)) *
					 sizeof(uint16_t)
			       : 2ull * cfg.n_kv_heads * cfg.head_dim * sizeof(uint16_t);
	if (cfg.is_glm5() && cfg.glm5.dsa.head_dim > 0u) {
		const DsaIndexerParams &dp = cfg.glm5.dsa;
		const uint64_t idx_row = static_cast<uint64_t>(dp.head_dim) * sizeof(float);
		out.kv_bytes_per_token += 2ull * idx_row;
		if (dp.kpool > 0u) {
			out.kv_bytes_per_token += (idx_row + dp.kpool - 1ull) / dp.kpool;
			/* HIP allocates (max_seq / kpool + 2) pooled rows (Metal allocates + 1);
			 * charge the 2-row tail upper bound as fixed state. */
			out.fixed_tail_bytes += 2ull * idx_row;
		}
	}
	return out;
}

uint64_t estimate_mtp_mla_dense_kvb_bytes(const ModelConfig &cfg, bool fp32_resident)
{
	if (!cfg.uses_mla())
		return 0u;
	const MlaParams &mp = cfg.mla;
	const uint64_t elem_bytes = fp32_resident ? sizeof(float) : sizeof(uint16_t);
	return static_cast<uint64_t>(cfg.n_heads) *
	       (static_cast<uint64_t>(mp.qk_nope_head_dim) + mp.v_head_dim) * mp.kv_lora_rank *
	       elem_bytes;
}

uint64_t estimate_dflash2_drafter_memory_bytes(const DFlash2Config &d2_cfg,
                                               const ModelConfig &target_cfg,
                                               const std::string &dflash2_dir,
                                               uint32_t prefill_chunk, uint32_t max_verify_rows)
{
	const uint64_t H = d2_cfg.hidden_size;
	const uint64_t I = d2_cfg.intermediate_size;
	const uint64_t L = d2_cfg.num_hidden_layers;
	const uint64_t qd = static_cast<uint64_t>(d2_cfg.num_attn_heads) * d2_cfg.head_dim;
	const uint64_t kvd = static_cast<uint64_t>(d2_cfg.num_kv_heads) * d2_cfg.head_dim;
	const uint64_t th =
		(d2_cfg.target_hidden_size != 0u) ? d2_cfg.target_hidden_size : target_cfg.d_model;
	const uint64_t nt = d2_cfg.target_layer_ids.size();
	const uint64_t B = d2_cfg.block_size;
	const uint64_t sw = d2_cfg.sliding_window;
	const uint64_t V = (d2_cfg.vocab_size != 0u) ? d2_cfg.vocab_size : target_cfg.vocab_size;
	const uint64_t kv_cap = sw + std::max<uint64_t>(B, 32ull);
	const uint64_t chunk = std::max<uint64_t>(prefill_chunk, max_verify_rows);
	/* F16 drafter projections + convs + fc + optional embed/head + selector + F32 KV rings + scratch/staging. */
	uint64_t bytes = 0u;
	bytes += H * (nt * th) * 2ull; /* fc */
	bytes += L * (qd * H + 2ull * kvd * H + qd * H + 3ull * I * H) *
	         2ull; /* layer projections */
	const uint64_t cg = d2_cfg.conv_groups();
	if (d2_cfg.conv_kernel_size > 0u && cg > 0u) {
		const uint64_t conv_per_sublayer = (2ull * d2_cfg.conv_kernel_size * cg * H +
		                                    2ull * d2_cfg.conv_kernel_size * H) *
		                                   2ull;
		bytes += L * 2ull * conv_per_sublayer;
	}
	bool has_embed = false, has_head = false;
	dflash2_probe_own_tables(dflash2_dir, has_embed, has_head);
	if (has_embed)
		bytes += V * H * 2ull;
	if (has_head)
		bytes += V * H * 2ull;
	if (d2_cfg.selector_rank > 0u)
		bytes += (static_cast<uint64_t>(d2_cfg.selector_rank) * H +
		          2ull * V * d2_cfg.selector_rank) *
		         2ull;
	bytes += L * 2ull * kv_cap * kvd * 4ull;        /* ring_k + ring_v (F32) */
	bytes += chunk * nt * th * 4ull;                /* tap staging buffer (F32) */
	bytes += (B > 1u ? (B - 1u) : 1ull) * V * 4ull; /* draft logits scratch (F32) */
	bytes += 128ull * (H + 2ull * kvd) * 4ull;      /* ingest chunk scratch (F32) */
	return bytes;
}

uint64_t estimate_eagle3_kv_bytes_per_token_geom(const Eagle3Config &e3_cfg)
{
	const uint64_t L = std::max<uint64_t>(e3_cfg.num_hidden_layers, 1ull);
	const uint64_t kvd = static_cast<uint64_t>(e3_cfg.num_kv_heads) * e3_cfg.head_dim;
	return L * 2ull * kvd * 4ull;
}

uint64_t estimate_eagle3_drafter_memory_bytes(const Eagle3Config &e3_cfg,
                                              const ModelConfig &target_cfg,
                                              const std::string &eagle3_dir, uint32_t context_len,
                                              uint32_t prefill_chunk, uint32_t draft_tokens,
                                              uint32_t max_verify_rows)
{
	const uint64_t H = e3_cfg.hidden_size;
	const uint64_t I = e3_cfg.intermediate_size;
	const uint64_t L = std::max<uint64_t>(e3_cfg.num_hidden_layers, 1ull);
	const uint64_t qd = static_cast<uint64_t>(e3_cfg.num_attn_heads) * e3_cfg.head_dim;
	const uint64_t kvd = static_cast<uint64_t>(e3_cfg.num_kv_heads) * e3_cfg.head_dim;
	const uint64_t th =
		(e3_cfg.target_hidden_size != 0u) ? e3_cfg.target_hidden_size : target_cfg.d_model;
	const std::vector<uint32_t> taps = resolve_eagle3_tap_layers(e3_cfg, target_cfg.n_layers);
	const uint64_t nt = std::max<uint64_t>(taps.size(), 1ull);
	const uint64_t V = (e3_cfg.vocab_size != 0u) ? e3_cfg.vocab_size : target_cfg.vocab_size;
	const uint64_t DV =
		(e3_cfg.effective_draft_vocab() != 0u) ? e3_cfg.effective_draft_vocab() : V;
	const uint64_t max_pos =
		(e3_cfg.max_position_embeddings != 0u) ? e3_cfg.max_position_embeddings : 32768ull;
	const uint64_t draft_cap = std::max<uint64_t>(draft_tokens, 16ull);
	/* When context_len == 0 (auto), only reserve the in-flight draft tail here; callers add
	 * estimate_eagle3_kv_bytes_per_token_geom() to size_context_for_headroom(). */
	const uint64_t kv_tokens =
		(context_len != 0u)
			? std::min<uint64_t>(static_cast<uint64_t>(context_len) + draft_cap,
	                                     max_pos)
			: std::min<uint64_t>(draft_cap, max_pos);
	const uint64_t chunk = std::max<uint64_t>(prefill_chunk, max_verify_rows);

	uint64_t bytes = 0u;
	bytes += H * (nt * th) * 2ull; /* fc (F16) */
	/* Layer 0 takes concatenated [embed ; hidden] of width 2 * H; subsequent layers take H. */
	bytes += (qd * (2ull * H) + 2ull * kvd * (2ull * H) + qd * H + 3ull * I * H) * 2ull;
	if (L > 1ull)
		bytes += (L - 1ull) * (qd * H + 2ull * kvd * H + qd * H + 3ull * I * H) * 2ull;
	bool has_embed = false, has_head = false;
	eagle3_probe_own_tables(eagle3_dir, has_embed, has_head);
	if (has_embed)
		bytes += V * H * 2ull;
	if (has_head)
		bytes += DV * H * 2ull;
	if (DV < V)
		bytes += DV * 4ull; /* d2t target ID table (int32) */
	bytes += kv_tokens *
	         estimate_eagle3_kv_bytes_per_token_geom(e3_cfg); /* EAGLE-3 KV cache (F32) */
	bytes += chunk * nt * th * 4ull;                          /* tap staging buffer (F32) */
	bytes += (draft_cap + 1ull) * DV * 4ull;                  /* logits_steps + logits_step */
	bytes += 128ull * (8ull * H + 2ull * qd + 2ull * kvd + 2ull * I) * 4ull +
	         2ull * H * 4ull; /* chunk/step scratch + seed_hidden/seed_bak (F32) */
	return bytes;
}

uint32_t kv_pool_max_tokens_for_max_buffer(const ModelConfig &cfg, KvCacheType kv_type_k,
                                           KvCacheType kv_type_v, uint64_t max_buffer_bytes)
{
	if (max_buffer_bytes == 0u)
		return 0u;
	uint64_t k_bytes =
		cfg.uses_mla() ? safe_kv_row_bytes(kv_type_k,
	                                           static_cast<uint32_t>(
							   mla_compressed_kv_row_elems(cfg.mla)))
			       : 0u;
	uint64_t v_bytes = 0u;
	if (!cfg.uses_mla()) {
		for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
			if (!layer_kind_has_kv(cfg.layer_kind(l)) || !cfg.layer_owns_kv(l) ||
			    cfg.is_swa_layer(l))
				continue;
			const uint64_t nkvh = cfg.n_kv_heads_for_layer(l);
			const uint32_t hd = cfg.head_dim_for_layer(l);
			k_bytes = std::max(k_bytes, nkvh * safe_kv_row_bytes(kv_type_k, hd));
			v_bytes = std::max(v_bytes, nkvh * safe_kv_row_bytes(kv_type_v, hd));
		}
		if (k_bytes == 0u && v_bytes == 0u) {
			for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
				if (!layer_kind_has_kv(cfg.layer_kind(l)) || !cfg.layer_owns_kv(l))
					continue;
				const uint64_t nkvh = cfg.n_kv_heads_for_layer(l);
				const uint32_t hd = cfg.head_dim_for_layer(l);
				k_bytes =
					std::max(k_bytes, nkvh * safe_kv_row_bytes(kv_type_k, hd));
				v_bytes =
					std::max(v_bytes, nkvh * safe_kv_row_bytes(kv_type_v, hd));
			}
		}
		if (k_bytes == 0u && v_bytes == 0u) {
			k_bytes = static_cast<uint64_t>(cfg.n_kv_heads) *
			          safe_kv_row_bytes(kv_type_k, cfg.head_dim);
			v_bytes = static_cast<uint64_t>(cfg.n_kv_heads) *
			          safe_kv_row_bytes(kv_type_v, cfg.head_dim);
		}
	}
	const uint64_t per_token = std::max<uint64_t>(1u, std::max(k_bytes, v_bytes));
	const uint64_t blocks =
		std::max<uint64_t>(1u, max_buffer_bytes / (per_token * kKvBlockSize));
	const uint64_t cap = blocks * kKvBlockSize;
	return (cap > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(cap);
}

uint32_t clamp_kv_pool_tokens_for_max_buffer(const ModelConfig &cfg, KvCacheType kv_type_k,
                                             KvCacheType kv_type_v, uint32_t pool_tokens,
                                             uint64_t max_buffer_bytes, bool *out_clamped,
                                             uint64_t *out_cap)
{
	if (out_clamped)
		*out_clamped = false;
	if (out_cap)
		*out_cap = 0u;
	if (max_buffer_bytes == 0u)
		return pool_tokens;
	const uint32_t cap =
		kv_pool_max_tokens_for_max_buffer(cfg, kv_type_k, kv_type_v, max_buffer_bytes);
	if (out_cap)
		*out_cap = cap;
	if (cap == 0u || pool_tokens <= cap)
		return pool_tokens;
	if (out_clamped)
		*out_clamped = true;
	return cap;
}

VisionGpuChoice resolve_vision_gpu(ExecMode mode, VisionGpuChoice requested)
{
	if (requested != VisionGpuChoice::Auto)
		return requested;
	return (mode == ExecMode::SingleCpu) ? VisionGpuChoice::Cpu : VisionGpuChoice::Metal;
}

VisionGpuChoice resolve_audio_vlm_gpu(ExecMode mode, VisionGpuChoice requested)
{
	if (requested != VisionGpuChoice::Auto)
		return requested;
	if (mode == ExecMode::SingleCpu)
		return VisionGpuChoice::Cpu;
	if (mode == ExecMode::SingleHip)
		return VisionGpuChoice::Hip;
	return VisionGpuChoice::Metal;
}

} /* namespace cinder */
