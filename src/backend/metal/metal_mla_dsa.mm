/*
 * Cinder: backend/metal/metal_mla_dsa.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "base/log.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/kv_block_pool.h"
#include "core/model_config.h"

namespace cinder::metal_internal
{

MlaCacheView MetalBackend::mla_cache_view(const MetalLayerState &st,
                                          const SlotBatchSpec &spec) const
{
	MlaCacheView v;
	if (st.k_pool != nil) {
		v.pool = st.k_pool;
		v.bt = block_table_buf_;
		v.kv_type = static_cast<uint32_t>(state_coord_.kv_type_k());
		v.row_bytes = static_cast<uint32_t>(state_coord_.k_row_bytes());
		v.max_blocks = state_coord_.kv_pool().max_blocks_per_slot();
		v.is_paged = 1u;
	} else {
		v.pool = st.k_cache;
		v.bt = dummy_buf_;
		v.pool_off = static_cast<NSUInteger>(spec.slot_id) * st.kv_bytes;
		v.kv_type = 0u; /* KV_TYPE_F16 */
		v.row_bytes = cfg_.mla.kv_row_elems() * static_cast<uint32_t>(sizeof(uint16_t));
	}
	return v;
}

/* In-place RoPE of the slice [col_off, col_off + rope_dim) of every row (interleaved or NeoX pairs, cos / sin scaled by mscale). */
void MetalBackend::encode_mla_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> vec,
                                   uint32_t n_rows, uint32_t row_stride, uint32_t col_off,
                                   const SlotBatchSpec &spec, bool interleave, float mscale) const
{
	const uint32_t rope = cfg_.mla.rope_dim();
	if (rope < 2u)
		return;
	const uint32_t n = spec.n_tokens;
	const bool batched = spec.is_batched();

	MlaRopeParams rp{};
	rp.n_tokens = n;
	rp.n_rows = n_rows;
	rp.row_stride = row_stride;
	rp.col_off = col_off;
	rp.rope_dim = rope;
	rp.pos_base = batched ? 0u : spec.pos;
	rp.is_batched = batched ? 1u : 0u;
	rp.neox = interleave ? 0u : 1u;
	rp.mscale = mscale;

	[enc setComputePipelineState:pso_mla_rope_];
	[enc setBuffer:vec offset:0 atIndex:0];
	if (batched)
		[enc setBytes:spec.batch_positions
			 length:static_cast<NSUInteger>(n) * sizeof(uint32_t)
			atIndex:1];
	else
		[enc setBuffer:dummy_buf_ offset:0 atIndex:1];
	[enc setBuffer:mla_inv_freq_buf_ offset:0 atIndex:2];
	[enc setBytes:&rp length:sizeof(rp) atIndex:3];
	dispatch_1d(enc, pso_mla_rope_, n * n_rows * (rope >> 1));
}

/* Split-K width of an absorbed decode call: fill ~kMetalTargetWg groups, as choose_split_k. */
uint32_t MetalBackend::choose_mla_split_k(uint32_t max_seq, uint32_t n_items) const
{
	if (max_seq < kSplitKMinSeq || n_items == 0u || splitk_o_buf_ == nil ||
	    splitk_ml_buf_ == nil)
		return 1u;
	const uint64_t wg = static_cast<uint64_t>(cfg_.n_heads) * n_items;
	if (wg >= kMetalTargetWg)
		return 1u;
	const uint32_t want = static_cast<uint32_t>((kMetalTargetWg + wg - 1u) / wg);
	const uint32_t by_seq = max_seq / 256u;
	const uint32_t by_cap = static_cast<uint32_t>(mla_splitk_cap_hs_ / wg);
	const uint32_t n = std::min({want, by_seq, by_cap, kMaxSplitK});
	return (n >= 2u) ? n : 1u;
}

/*
 * Absorbed attention over the latent cache (decode, batched decode, and the Scalar path's
 * prefill): q_nope @ W_UK -> split-K softmax over [c_kv | k_pe] -> o_lat @ W_UV. Items run in
 * chunks that bound the q_abs / o_lat scratch; every chunk attends to the cache rows the
 * commit step of this call already wrote.
 */
void MetalBackend::encode_mla_absorbed_attn(id<MTLComputeCommandEncoder> enc,
                                            const MetalLayerWeights &lw, const MetalLayerState &st,
                                            const SlotBatchSpec &spec, bool dsa_sparse) const
{
	const MlaParams &mp = cfg_.mla;
	const uint32_t H = cfg_.n_heads;
	const uint32_t nope = mp.qk_nope_head_dim;
	const uint32_t dq = mp.qk_head_dim();
	const uint32_t dv = mp.v_head_dim;
	const uint32_t kvl = mp.kv_lora_rank;
	const uint32_t n = spec.n_tokens;
	const bool batched = spec.is_batched();
	const MlaCacheView cv = mla_cache_view(st, spec);
	const uint32_t chunk_cap = std::max<uint32_t>(1u, mla_absorb_cap_);

	for (uint32_t c0 = 0u; c0 < n; c0 += chunk_cap) {
		const uint32_t m = std::min(chunk_cap, n - c0);
		uint32_t max_seq = 0u;
		if (batched) {
			for (uint32_t i = 0u; i < m; i++)
				max_seq = std::max(max_seq, spec.batch_positions[c0 + i] + 1u);
		} else {
			max_seq = spec.pos + c0 + m;
		}
		/* A sparse DSA query attends at most index_topk + kpool - 1 keys, however long its prefix. */
		const uint32_t keys_max =
			dsa_sparse ? std::min(max_seq, cfg_.glm5.dsa.topk + cfg_.glm5.dsa.kpool)
				   : max_seq;
		const uint32_t n_splits = choose_mla_split_k(keys_max, m);
		const NSUInteger q_off = static_cast<NSUInteger>(c0) * H * dq * sizeof(float);
		const NSUInteger o_off = static_cast<NSUInteger>(c0) * H * dv * sizeof(float);
		const NSUInteger meta_bytes = static_cast<NSUInteger>(m) * sizeof(uint32_t);

		MlaAbsorbParams ap{};
		ap.n_items = m;
		ap.n_heads = H;
		ap.kv_lora = kvl;
		ap.qk_nope = nope;
		ap.v_head = dv;
		ap.q_stride = dq;

		[enc setComputePipelineState:pso_mla_absorb_q_];
		[enc setBuffer:q_raw_buf_ offset:q_off atIndex:0];
		[enc setBuffer:lw.mla.w_kvb offset:0 atIndex:1];
		[enc setBuffer:mla_qabs_buf_ offset:0 atIndex:2];
		[enc setBytes:&ap length:sizeof(ap) atIndex:3];
		[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(align16(
							static_cast<size_t>(nope) * sizeof(float)))
					atIndex:0];
		[enc dispatchThreadgroups:MTLSizeMake((kvl + 127u) / 128u, H, m)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

		if (dsa_sparse) {
			encode_dsa_select(enc, st, spec, c0, m);

			Glm5DsaSparseDecodeParams sp{};
			sp.n_items = m;
			sp.n_heads = H;
			sp.kv_lora = kvl;
			sp.rope_dim = mp.rope_dim();
			sp.slot_id = batched ? 0u : spec.slot_id;
			sp.pos_base = batched ? 0u : (spec.pos + c0);
			sp.max_blocks_per_slot = cv.max_blocks;
			sp.kv_type = cv.kv_type;
			sp.row_bytes = cv.row_bytes;
			sp.is_batched = batched ? 1u : 0u;
			sp.is_paged = cv.is_paged;
			sp.n_splits = n_splits;
			sp.q_stride = dq;
			sp.q_pe_off = nope;
			sp.kpool = cfg_.glm5.dsa.kpool;
			sp.keep_blocks = cfg_.glm5.dsa.topk / cfg_.glm5.dsa.kpool;
			sp.scale = mp.attn_scale;

			[enc setComputePipelineState:pso_dsa_sparse_p1_];
			[enc setBuffer:mla_qabs_buf_ offset:0 atIndex:0];
			[enc setBuffer:q_raw_buf_ offset:q_off atIndex:1];
			[enc setBuffer:cv.pool offset:cv.pool_off atIndex:2];
			[enc setBuffer:cv.bt offset:0 atIndex:3];
			if (batched) {
				[enc setBytes:spec.batch_slot_ids + c0 length:meta_bytes atIndex:4];
				[enc setBytes:spec.batch_positions + c0
					 length:meta_bytes
					atIndex:5];
			} else {
				[enc setBuffer:dummy_buf_ offset:0 atIndex:4];
				[enc setBuffer:dummy_buf_ offset:0 atIndex:5];
			}
			[enc setBuffer:dsa_sel_buf_ offset:0 atIndex:6];
			[enc setBuffer:dsa_cnt_buf_ offset:0 atIndex:7];
			[enc setBuffer:splitk_o_buf_ offset:0 atIndex:8];
			[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:9];
			[enc setBytes:&sp length:sizeof(sp) atIndex:10];
			[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(align16(
								4u * static_cast<size_t>(kvl) *
								sizeof(float)))
						atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake(H, m, n_splits)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		} else {
			MlaDecodeParams dp{};
			dp.n_items = m;
			dp.n_heads = H;
			dp.kv_lora = kvl;
			dp.rope_dim = mp.rope_dim();
			dp.slot_id = batched ? 0u : spec.slot_id;
			dp.pos_base = batched ? 0u : (spec.pos + c0);
			dp.max_blocks_per_slot = cv.max_blocks;
			dp.kv_type = cv.kv_type;
			dp.row_bytes = cv.row_bytes;
			dp.is_batched = batched ? 1u : 0u;
			dp.is_paged = cv.is_paged;
			dp.n_splits = n_splits;
			dp.q_stride = dq;
			dp.q_pe_off = nope;
			dp.scale = mp.attn_scale;

			[enc setComputePipelineState:pso_mla_decode_p1_];
			[enc setBuffer:mla_qabs_buf_ offset:0 atIndex:0];
			[enc setBuffer:q_raw_buf_ offset:q_off atIndex:1];
			[enc setBuffer:cv.pool offset:cv.pool_off atIndex:2];
			[enc setBuffer:cv.bt offset:0 atIndex:3];
			if (batched) {
				[enc setBytes:spec.batch_slot_ids + c0 length:meta_bytes atIndex:4];
				[enc setBytes:spec.batch_positions + c0
					 length:meta_bytes
					atIndex:5];
			} else {
				[enc setBuffer:dummy_buf_ offset:0 atIndex:4];
				[enc setBuffer:dummy_buf_ offset:0 atIndex:5];
			}
			[enc setBuffer:splitk_o_buf_ offset:0 atIndex:6];
			[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:7];
			[enc setBytes:&dp length:sizeof(dp) atIndex:8];
			[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(align16(
								4u * static_cast<size_t>(kvl) *
								sizeof(float)))
						atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake(H, m, n_splits)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}

		MlaDecodeReduceParams rp{};
		rp.n_items = m;
		rp.n_heads = H;
		rp.kv_lora = kvl;
		rp.n_splits = n_splits;
		rp.kv_type = cv.kv_type;
		[enc setComputePipelineState:pso_mla_decode_p2_];
		[enc setBuffer:splitk_o_buf_ offset:0 atIndex:0];
		[enc setBuffer:splitk_ml_buf_ offset:0 atIndex:1];
		[enc setBuffer:mla_olat_buf_ offset:0 atIndex:2];
		[enc setBytes:&rp length:sizeof(rp) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake(H, m, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

		[enc setComputePipelineState:pso_mla_absorb_o_];
		[enc setBuffer:mla_olat_buf_ offset:0 atIndex:0];
		[enc setBuffer:lw.mla.w_kvb offset:0 atIndex:1];
		[enc setBuffer:attn_out_buf_ offset:o_off atIndex:2];
		[enc setBytes:&ap length:sizeof(ap) atIndex:3];
		[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(align16(
							static_cast<size_t>(kvl) * sizeof(float)))
					atIndex:0];
		[enc dispatchThreadgroups:MTLSizeMake((dv + 3u) / 4u, H, m)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}
}

/*
 * Decompressed attention (multi-token single-sequence calls on the matrix-core paths): the whole
 * prefix [0, pos + n) is expanded to per-head K_nope / V by one GEMM against W_kvb, then a causal
 * FlashAttention over [K_nope | k_pe] / V reads each cache block once per 32 query tokens.
 */
void MetalBackend::encode_mla_decompressed_attn(id<MTLComputeCommandEncoder> enc,
                                                const MetalLayerWeights &lw,
                                                const MetalLayerState &st,
                                                const SlotBatchSpec &spec) const
{
	const MlaParams &mp = cfg_.mla;
	const uint32_t H = cfg_.n_heads;
	const uint32_t nope = mp.qk_nope_head_dim;
	const uint32_t dq = mp.qk_head_dim();
	const uint32_t dv = mp.v_head_dim;
	const uint32_t kvl = mp.kv_lora_rank;
	const uint32_t n = spec.n_tokens;
	const uint32_t total = spec.pos + n;
	const uint32_t ncols = H * (nope + dv);
	const MlaCacheView cv = mla_cache_view(st, spec);

	MlaDecompressParams dp{};
	dp.total = total;
	dp.kv_lora = kvl;
	dp.out_cols = ncols;
	dp.slot_id = spec.slot_id;
	dp.max_blocks_per_slot = cv.max_blocks;
	dp.kv_type = cv.kv_type;
	dp.row_bytes = cv.row_bytes;
	dp.is_paged = cv.is_paged;
	[enc setComputePipelineState:pso_mla_decompress_];
	[enc setBuffer:cv.pool offset:cv.pool_off atIndex:0];
	[enc setBuffer:lw.mla.w_kvb offset:0 atIndex:1];
	[enc setBuffer:mla_kvb_buf_ offset:0 atIndex:2];
	[enc setBuffer:cv.bt offset:0 atIndex:3];
	[enc setBytes:&dp length:sizeof(dp) atIndex:4];
	[enc dispatchThreadgroups:MTLSizeMake((ncols + 63u) / 64u, (total + 31u) / 32u, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

	MlaFlashParams fp{};
	fp.n_tokens = n;
	fp.n_heads = H;
	fp.qk_nope = nope;
	fp.rope_dim = mp.rope_dim();
	fp.v_head = dv;
	fp.kv_lora = kvl;
	fp.pos_base = spec.pos;
	fp.slot_id = spec.slot_id;
	fp.max_blocks_per_slot = cv.max_blocks;
	fp.kv_type = cv.kv_type;
	fp.row_bytes = cv.row_bytes;
	fp.is_paged = cv.is_paged;
	fp.scale = mp.attn_scale;
	[enc setComputePipelineState:pso_mla_flash_];
	[enc setBuffer:q_raw_buf_ offset:0 atIndex:0];
	[enc setBuffer:mla_kvb_buf_ offset:0 atIndex:1];
	[enc setBuffer:cv.pool offset:cv.pool_off atIndex:2];
	[enc setBuffer:cv.bt offset:0 atIndex:3];
	[enc setBuffer:attn_out_buf_ offset:0 atIndex:4];
	[enc setBytes:&fp length:sizeof(fp) atIndex:5];
	[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(mla_flash_tg_bytes(dq, dv))
				atIndex:0];
	[enc dispatchThreadgroups:MTLSizeMake(H, (n + 31u) / 32u, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

/*
 * The front half of an MLA attention sublayer, x_norm_buf_ -> the latent cache: Q (LoRA-factored or direct), the
 * compressed kv_a projection, RoPE of q_pe / k_pe, and the RMSNorm + commit of the latent row of every token. Leaves
 * q_raw_buf_ and, for LoRA-factored Q, mla_q_a_buf_ (the normalized q_a latent) for the attention that follows.
 */
void MetalBackend::encode_mla_front(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
                                    MetalLayerState &st, const SlotBatchSpec &spec) const
{
	const MlaParams &mp = cfg_.mla;
	const MetalMlaWeights &a = lw.mla;
	const uint32_t H = cfg_.n_heads;
	const uint32_t nope = mp.qk_nope_head_dim;
	const uint32_t rope = mp.rope_dim();
	const uint32_t dq = nope + rope;
	const uint32_t kvl = mp.kv_lora_rank;
	const uint32_t row = mp.kv_row_elems();
	const uint32_t n = spec.n_tokens;
	const bool batched = spec.is_batched();
	const MlaCacheView cv = mla_cache_view(st, spec);
	const NSUInteger meta_bytes = static_cast<NSUInteger>(n) * sizeof(uint32_t);

	/* Queries [n][H * dq]: q_a -> RMSNorm -> q_b, or one direct projection */
	if (a.has_q_lora) {
		encode_matmul(enc, x_norm_buf_, n, a.q_a, a.q_a_bias, mla_q_a_buf_);
		encode_rmsnorm(enc, mla_q_a_buf_, 0u, a.q_a_norm_w, mla_q_a_buf_, n, mp.q_lora_rank,
		               cfg_.rms_eps);
		encode_matmul(enc, mla_q_a_buf_, n, a.q_b, nil, q_raw_buf_);
	} else {
		encode_matmul(enc, x_norm_buf_, n, a.q, a.q_bias, q_raw_buf_);
	}
	/* Compressed keys / values [n][kv_lora | rope] */
	encode_matmul(enc, x_norm_buf_, n, a.kv_a, a.kv_a_bias, mla_kv_raw_buf_);

	encode_mla_rope(enc, q_raw_buf_, H, dq, nope, spec, mp.rope_interleave,
	                mp.rope_yarn_mscale);
	encode_mla_rope(enc, mla_kv_raw_buf_, 1u, row, kvl, spec, mp.rope_interleave,
	                mp.rope_yarn_mscale);

	/* RMSNorm(c_kv), k_pe -> the latent row of every token, in the cache's element type */
	MlaCommitParams cp{};
	cp.n_tokens = n;
	cp.kv_lora = kvl;
	cp.rope_dim = rope;
	cp.row_elems = row;
	cp.slot_id = batched ? 0u : spec.slot_id;
	cp.pos_base = batched ? 0u : spec.pos;
	cp.max_blocks_per_slot = cv.max_blocks;
	cp.kv_type = cv.kv_type;
	cp.row_bytes = cv.row_bytes;
	cp.is_batched = batched ? 1u : 0u;
	cp.is_paged = cv.is_paged;
	cp.eps = cfg_.rms_eps;
	[enc setComputePipelineState:pso_mla_commit_];
	[enc setBuffer:mla_kv_raw_buf_ offset:0 atIndex:0];
	[enc setBuffer:a.kv_a_norm_w offset:0 atIndex:1];
	[enc setBuffer:mla_stage_buf_ offset:0 atIndex:2];
	[enc setBuffer:cv.pool offset:cv.pool_off atIndex:3];
	[enc setBuffer:cv.bt offset:0 atIndex:4];
	if (batched) {
		[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:5];
		[enc setBytes:spec.batch_positions length:meta_bytes atIndex:6];
	} else {
		[enc setBuffer:dummy_buf_ offset:0 atIndex:5];
		[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
	}
	[enc setBytes:&cp length:sizeof(cp) atIndex:7];
	[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

/*
 * One MLA attention sublayer, x_norm_buf_ -> proj_buf_: the front half, attention over the latent cache
 * (decompressed or absorbed) and the output projection.
 */
void MetalBackend::encode_mla_attention_impl(id<MTLComputeCommandEncoder> enc,
                                             const MetalLayerWeights &lw, MetalLayerState &st,
                                             const SlotBatchSpec &spec) const
{
	encode_mla_front(enc, lw, st, spec);
	if (mla_use_decompress(spec))
		encode_mla_decompressed_attn(enc, lw, st, spec);
	else
		encode_mla_absorbed_attn(enc, lw, st, spec);
	encode_matmul(enc, attn_out_buf_, spec.n_tokens, lw.attn_output, lw.attn_output_bias,
	              proj_buf_);
}

/* The longest sequence any query of the call attends: a query at position p sees p + 1 keys. */
uint32_t MetalBackend::spec_max_seq(const SlotBatchSpec &spec)
{
	if (!spec.is_batched())
		return spec.pos + spec.n_tokens;
	uint32_t m = 0u;
	for (uint32_t i = 0u; i < spec.n_tokens; i++)
		m = std::max(m, spec.batch_positions[i] + 1u);
	return m;
}

/*
 * True when every query of the call attends all of its keys (index_topk covers the longest sequence): the indexer's
 * selection is the identity then and a DSA layer runs plain MLA attention.
 */
bool MetalBackend::dsa_call_dense(const SlotBatchSpec &spec) const
{
	return spec_max_seq(spec) <= cfg_.glm5.dsa.topk;
}

/*
 * Pooled keys of the blocks completed by the index rows a call with `spec` wrote: a single-slot call completes
 * [pos / kpool, (pos + n) / kpool); a batched item (one token) at most one block.
 */
void MetalBackend::encode_dsa_pool(id<MTLComputeCommandEncoder> enc, const MetalDsaWeights &ix,
                                   const MetalLayerState &st, const SlotBatchSpec &spec) const
{
	const DsaIndexerParams &dp = cfg_.glm5.dsa;
	const bool batched = spec.is_batched();
	const uint32_t n_items = batched ? spec.n_tokens : 1u;
	const uint32_t per = batched ? 1u : spec.n_tokens;
	const uint32_t blocks = batched ? 1u : ((spec.pos + per) / dp.kpool - spec.pos / dp.kpool);
	if (blocks == 0u)
		return;

	Glm5DsaPoolParams pp{};
	pp.n_items = n_items;
	pp.n_per_item = per;
	pp.max_blocks = blocks;
	pp.kpool = dp.kpool;
	pp.head_dim = dp.head_dim;
	pp.slot_id = batched ? 0u : spec.slot_id;
	pp.pos_base = batched ? 0u : spec.pos;
	pp.is_batched = batched ? 1u : 0u;
	pp.idx_slot_stride = static_cast<uint32_t>(st.dsa_idx_bytes / sizeof(float));
	pp.pool_slot_stride = static_cast<uint32_t>(st.dsa_pool_bytes / sizeof(float));
	const NSUInteger meta_bytes = static_cast<NSUInteger>(n_items) * sizeof(uint32_t);
	[enc setComputePipelineState:pso_dsa_pool_];
	[enc setBuffer:st.dsa_idx offset:0 atIndex:0];
	[enc setBuffer:(ix.ape != nil ? ix.ape : dummy_buf_) offset:0 atIndex:1];
	[enc setBuffer:st.dsa_pool offset:0 atIndex:2];
	if (batched) {
		[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:3];
		[enc setBytes:spec.batch_positions length:meta_bytes atIndex:4];
	} else {
		[enc setBuffer:dummy_buf_ offset:0 atIndex:3];
		[enc setBuffer:dummy_buf_ offset:0 atIndex:4];
	}
	[enc setBytes:&pp length:sizeof(pp) atIndex:5];
	[enc dispatchThreadgroups:MTLSizeMake(blocks, n_items, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

/*
 * The indexer's per-token state of a DSA call, kept current on every call (also when the call itself runs dense) so a
 * later sparse call finds the rows and pooled blocks of the whole prefix: the key / gate projections, LayerNorm + RoPE
 * into the [key | gate] rows, and the pooled keys of the blocks the call completed.
 */
void MetalBackend::encode_dsa_index_update(id<MTLComputeCommandEncoder> enc,
                                           const MetalLayerWeights &lw, MetalLayerState &st,
                                           const SlotBatchSpec &spec) const
{
	const DsaIndexerParams &dp = cfg_.glm5.dsa;
	const MetalDsaWeights &ix = lw.dsa;
	const uint32_t n = spec.n_tokens;
	const bool batched = spec.is_batched();
	const bool gated = dp.kpool > 1u; /* a one-key block is its own pooled key: no pool gate */
	const NSUInteger meta_bytes = static_cast<NSUInteger>(n) * sizeof(uint32_t);

	encode_matmul(enc, x_norm_buf_, n, ix.wk, nil, dsa_k_buf_);
	if (gated)
		encode_matmul(enc, x_norm_buf_, n, ix.pool_gate, nil, dsa_g_buf_);

	Glm5DsaIdxParams ip{};
	ip.n_tokens = n;
	ip.head_dim = dp.head_dim;
	ip.rope_dim = cfg_.mla.rope_dim();
	ip.slot_id = batched ? 0u : spec.slot_id;
	ip.pos_base = batched ? 0u : spec.pos;
	ip.is_batched = batched ? 1u : 0u;
	ip.rope_neox = dp.rope_interleave ? 0u : 1u;
	ip.has_bias = (ix.k_norm_b != nil) ? 1u : 0u;
	ip.slot_stride = static_cast<uint32_t>(st.dsa_idx_bytes / sizeof(float));
	ip.eps = 1e-6f;
	ip.has_gate = gated ? 1u : 0u;
	[enc setComputePipelineState:pso_dsa_idx_prep_];
	[enc setBuffer:dsa_k_buf_ offset:0 atIndex:0];
	[enc setBuffer:(gated ? dsa_g_buf_ : dummy_buf_) offset:0 atIndex:1];
	[enc setBuffer:ix.k_norm_w offset:0 atIndex:2];
	[enc setBuffer:(ix.k_norm_b != nil ? ix.k_norm_b : dummy_buf_) offset:0 atIndex:3];
	[enc setBuffer:(mla_inv_freq_buf_ != nil ? mla_inv_freq_buf_ : dummy_buf_)
		 offset:0
		atIndex:4];
	[enc setBuffer:st.dsa_idx offset:0 atIndex:5];
	if (batched) {
		[enc setBytes:spec.batch_slot_ids length:meta_bytes atIndex:6];
		[enc setBytes:spec.batch_positions length:meta_bytes atIndex:7];
	} else {
		[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
		[enc setBuffer:dummy_buf_ offset:0 atIndex:7];
	}
	[enc setBytes:&ip length:sizeof(ip) atIndex:8];
	[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

	encode_dsa_pool(enc, ix, st, spec);
}

/*
 * Indexer queries and head weights of the n queries of a sparse DSA call: dsa_q_buf_ [n][heads][head_dim] from the
 * normalized q_a latent, with the leading rope_dim elements of every head rotated, and dsa_w_buf_ [n][heads].
 */
void MetalBackend::encode_dsa_queries(id<MTLComputeCommandEncoder> enc, const MetalLayerWeights &lw,
                                      const SlotBatchSpec &spec) const
{
	const DsaIndexerParams &dp = cfg_.glm5.dsa;
	const uint32_t n = spec.n_tokens;
	encode_matmul(enc, mla_q_a_buf_, n, lw.dsa.wq_b, nil, dsa_q_buf_);
	encode_matmul(enc, x_norm_buf_, n, lw.dsa.weights_proj, nil, dsa_w_buf_);
	encode_mla_rope(enc, dsa_q_buf_, dp.n_heads, dp.head_dim, 0u, spec, dp.rope_interleave,
	                1.0f);
}

/*
 * Block selection of the m queries [c0, c0 + m) of a sparse DSA call: block scores over the pooled keys and the top
 * index_topk / kpool blocks (or the dense sentinel for a query whose prefix fits), into dsa_sel_buf_ / dsa_cnt_buf_.
 */
void MetalBackend::encode_dsa_select(id<MTLComputeCommandEncoder> enc, const MetalLayerState &st,
                                     const SlotBatchSpec &spec, uint32_t c0, uint32_t m) const
{
	const DsaIndexerParams &dp = cfg_.glm5.dsa;
	const bool batched = spec.is_batched();
	Glm5DsaSelectParams p{};
	p.n_items = m;
	p.kpool = dp.kpool;
	p.keep_blocks = dp.topk / dp.kpool;
	p.n_heads = dp.n_heads;
	p.head_dim = dp.head_dim;
	p.max_blocks = static_cast<uint32_t>(dsa_scores_max_blk_);
	p.slot_id = batched ? 0u : spec.slot_id;
	p.pos_base = batched ? 0u : (spec.pos + c0);
	p.is_batched = batched ? 1u : 0u;
	p.pool_slot_stride = static_cast<uint32_t>(st.dsa_pool_bytes / sizeof(float));
	p.w_scale =
		1.0f / std::sqrt(static_cast<float>(dp.n_heads) * static_cast<float>(dp.head_dim));
	const NSUInteger meta_bytes = static_cast<NSUInteger>(m) * sizeof(uint32_t);
	[enc setComputePipelineState:pso_dsa_select_];
	[enc setBuffer:dsa_q_buf_
		 offset:static_cast<NSUInteger>(c0) * dp.n_heads * dp.head_dim * sizeof(float)
		atIndex:0];
	[enc setBuffer:dsa_w_buf_
		 offset:static_cast<NSUInteger>(c0) * dp.n_heads * sizeof(float)
		atIndex:1];
	[enc setBuffer:st.dsa_pool offset:0 atIndex:2];
	[enc setBuffer:dsa_scores_buf_ offset:0 atIndex:3];
	[enc setBuffer:dsa_sel_buf_ offset:0 atIndex:4];
	[enc setBuffer:dsa_cnt_buf_ offset:0 atIndex:5];
	if (batched) {
		[enc setBytes:spec.batch_slot_ids + c0 length:meta_bytes atIndex:6];
		[enc setBytes:spec.batch_positions + c0 length:meta_bytes atIndex:7];
	} else {
		[enc setBuffer:dummy_buf_ offset:0 atIndex:6];
		[enc setBuffer:dummy_buf_ offset:0 atIndex:7];
	}
	[enc setBytes:&p length:sizeof(p) atIndex:8];
	[enc dispatchThreadgroups:MTLSizeMake(m, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

/*
 * GLM-5.3 DSA sublayer, x_norm_buf_ -> proj_buf_: the MLA front half over the latent cache, the indexer's rows and
 * pooled keys, then absorbed attention over the blocks the indexer selects (plain MLA attention while every query
 * attends all of its keys), and the output projection.
 */
void MetalBackend::encode_dsa_attention_impl(id<MTLComputeCommandEncoder> enc,
                                             const MetalLayerWeights &lw, MetalLayerState &st,
                                             const SlotBatchSpec &spec) const
{
	encode_mla_front(enc, lw, st, spec);
	encode_dsa_index_update(enc, lw, st, spec);
	if (dsa_call_dense(spec)) {
		if (mla_use_decompress(spec))
			encode_mla_decompressed_attn(enc, lw, st, spec);
		else
			encode_mla_absorbed_attn(enc, lw, st, spec);
	} else {
		encode_dsa_queries(enc, lw, spec);
		encode_mla_absorbed_attn(enc, lw, st, spec, true);
	}
	encode_matmul(enc, attn_out_buf_, spec.n_tokens, lw.attn_output, lw.attn_output_bias,
	              proj_buf_);
}

/*
 * Routed experts of a swiglu_limit layer: clamped gate / up from the FP16 expert copies, then the
 * registry's weighted down projection over the experts this backend owns.
 */
void MetalBackend::encode_mla_limit_experts(id<MTLComputeCommandEncoder> enc,
                                            const MetalLayerWeights &lw, uint32_t n_tokens,
                                            id<MTLBuffer> out_buf) const
{
	const uint32_t top_k = cfg_.n_experts_used;
	const uint32_t d_ff_exp = cfg_.d_ff_expert;

	MlaMoeLimitParams p{};
	p.n_tokens = n_tokens;
	p.top_k = top_k;
	p.d_model = cfg_.d_model;
	p.d_ff_exp = d_ff_exp;
	p.exp_start = lw.exp_start;
	p.exp_end = lw.exp_end;
	p.limit = cfg_.swiglu_limit;
	[enc setComputePipelineState:pso_mla_moe_limit_];
	[enc setBuffer:x_norm_buf_ offset:0 atIndex:0];
	[enc setBuffer:lw.moe_gate_f16 offset:0 atIndex:1];
	[enc setBuffer:lw.moe_up_f16 offset:0 atIndex:2];
	[enc setBuffer:moe_exp_ids_buf_ offset:0 atIndex:3];
	[enc setBuffer:moe_act_buf_ offset:0 atIndex:4];
	[enc setBytes:&p length:sizeof(p) atIndex:5];
	[enc dispatchThreadgroups:MTLSizeMake((d_ff_exp + 3u) / 4u, n_tokens * top_k, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

	int rc = quant_reg_.encode_moe_down(enc, moe_act_buf_, lw.ffn_down_exps, moe_exp_ids_buf_,
	                                    moe_exp_weights_buf_, out_buf, n_tokens, top_k,
	                                    d_ff_exp, cfg_.d_model, lw.exp_start, lw.exp_end);
	if (rc != 0) {
		CINDER_LOG_ERROR("metal", "encode_moe_down failed (rc=%d, fmt=%u)", rc,
		                 static_cast<unsigned>(lw.ffn_down_exps.format));
		pending_error_ = true;
	}
}

} /* namespace cinder::metal_internal */
