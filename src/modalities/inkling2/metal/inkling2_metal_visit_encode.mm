/*
 * Cinder: modalities/inkling2/metal/inkling2_metal_visit_encode.mm
 */

#include "modalities/inkling2/metal/internal/inkling2_metal_impl.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace cinder
{
namespace inkling2_metal_detail
{

/* ------------------------------------------------------------------ */
/* Visit-schedule & boundary state machine (mirrors Inkling2CpuBackend)*/
/* ------------------------------------------------------------------ */

bool Inkling2MetalBackend::owns_full_stack() const
{
	return !experts_only_ && layer_start_ == 0u && layer_end_ == cfg_.n_layers;
}

void Inkling2MetalBackend::clear_split_state()
{
	split_visit_ = 0xFFFFFFFFu;
	split_n_tokens_ = 0u;
	split_batched_ = false;
	split_slot_id_ = 0u;
	split_local_ready_ = false;
	split_batch_items_.clear();
	split_pre_hidden_.clear();
	split_pos_ = 0u;
}

int Inkling2MetalBackend::resolve_visit_range(uint32_t arg_start, uint32_t arg_end,
                                              uint32_t &v_start, uint32_t &v_end) const
{
	if (experts_only_ || schedule_.empty())
		return -EINVAL;
	if (arg_start == arg_end) {
		v_start = arg_start;
		v_end = arg_end;
		return 0;
	}
	const uint32_t n_visits = static_cast<uint32_t>(schedule_.size());
	if (owns_full_stack() && arg_start == 0u && arg_end == cfg_.n_layers) {
		v_start = 0u;
		v_end = n_visits;
		return 0;
	}
	if (arg_start > arg_end || arg_end > n_visits)
		return -EINVAL;
	for (uint32_t v = arg_start; v < arg_end; v++) {
		const uint32_t l = schedule_[v].layer;
		if (l < layer_start_ || l >= layer_end_)
			return -EINVAL;
	}
	v_start = arg_start;
	v_end = arg_end;
	return 0;
}

void Inkling2MetalBackend::prune_dead_loop_state(DepthMeta &s, uint32_t next_v) const
{
	const Inkling2Params &ik = cfg_.inkling2;
	const uint32_t n_prelude = ik.loop_start;
	const uint32_t core_len = ik.loop_end - ik.loop_start;
	const uint32_t core_end_v = n_prelude + ik.loop_passes * core_len;
	if (next_v >= core_end_v) {
		s.has_prelude_x = false;
		s.has_bank = false;
		s.n_bank = 0u;
	} else if (next_v > n_prelude && core_len > 0u && schedule_[next_v].core &&
	           schedule_[next_v].layer == ik.loop_start) {
		s.has_bank = false;
		s.n_bank = 0u;
	}
}

int Inkling2MetalBackend::encode_prepare_visit_boundary(id<MTLComputeCommandEncoder> enc,
                                                        uint32_t v, const Pass &ps, DepthMeta &dm,
                                                        bool &has_msgs)
{
	has_msgs = false;
	const Inkling2Params &ik = cfg_.inkling2;
	const uint32_t d = cfg_.d_model;
	const size_t nd = static_cast<size_t>(ps.n) * d;
	const size_t row_off = f32_bytes(static_cast<size_t>(ps.row0) * d);
	const uint32_t n_prelude = ik.loop_start;
	const uint32_t core_len = ik.loop_end - ik.loop_start;
	const uint32_t core_end_v = n_prelude + ik.loop_passes * core_len;
	const uint32_t n_prelude_blks = inkling2_prelude_blocks(cfg_);

	if (v == n_prelude && core_len > 0u) {
		if (ik.loop_passes > 1u) {
			encode_copy(enc, at(scratch_.x[cur_]), at(scratch_.prelude_x, row_off), nd);
			dm.has_prelude_x = true;
		} else {
			dm.has_prelude_x = false;
		}
		dm.has_bank = false;
		dm.n_bank = 0u;
	} else if (schedule_[v].core && schedule_[v].pass > 0u &&
	           schedule_[v].layer == ik.loop_start) {
		if (!dm.has_prelude_x || dm.nb < n_prelude_blks)
			return -EINVAL;
		dm.n_bank = (dm.nb > n_prelude_blks + 1u) ? (dm.nb - n_prelude_blks - 1u) : 0u;
		if (dm.n_bank > 0u) {
			encode_copy_bank(enc,
			                 at(scratch_.blk,
			                    f32_bytes(static_cast<size_t>(n_prelude_blks + 1u) *
			                              block_stride()) +
			                            row_off),
			                 block_stride(), at(scratch_.bank, row_off), block_stride(),
			                 nd, dm.n_bank);
		}
		encode_copy(enc, at(scratch_.x[cur_]), at(scratch_.bank_out, row_off), nd);
		dm.has_bank = true;
		encode_copy(enc, at(scratch_.prelude_x, row_off), at(scratch_.x[cur_]), nd);
		dm.nb = n_prelude_blks;
		if (schedule_[v].pass + 1u >= ik.loop_passes)
			dm.has_prelude_x = false;
	} else if (v == core_end_v) {
		dm.has_prelude_x = false;
		dm.has_bank = false;
		dm.n_bank = 0u;
	}

	if (schedule_[v].core && schedule_[v].pass > 0u) {
		if (!dm.has_bank)
			return -EINVAL;
		const LayerGpu &lw = layers_[schedule_[v].layer];
		encode_mix(enc, at(scratch_.bank, row_off), block_stride(), dm.n_bank,
		           at(scratch_.bank_out, row_off), 0u, ps.n, at(lw.msg_query),
		           kInkling2CtrlCount, nil, at(scratch_.msgs));
		has_msgs = true;
	}
	return 0;
}

/* ------------------------------------------------------------------ */
/* One visit of one layer                                              */
/* ------------------------------------------------------------------ */

/*
 * Runs depth-mix, attention (with fused decode ink2_qkrv_kv_commit for n == 1),
 * post-attn conv, block push / residual add, and pre-MoE depth-mix + controller +
 * ffn_norm into `ffn_in_dst`. Leaves post-attention residual in x[cur_].
 */
void Inkling2MetalBackend::encode_visit_pre_moe(id<MTLComputeCommandEncoder> enc, uint32_t v,
                                                const Pass &ps, bool msgs, DepthMeta &dm,
                                                Ref ffn_in_dst)
{
	const Inkling2Params &ik = cfg_.inkling2;
	const uint32_t l = schedule_[v].layer;
	const LayerGpu &lw = layers_[l];
	VisitGpu &vst = slots_[ps.slot][v];
	const Scratch &s = scratch_;
	const uint32_t n = ps.n;
	const uint32_t d = cfg_.d_model;
	const uint32_t H = cfg_.n_heads;
	const uint32_t Hkv = cfg_.n_kv_heads;
	const uint32_t hd = cfg_.head_dim;
	const uint32_t R = ik.rel_dim;
	const uint32_t K = ik.shortconv_kernel;
	const uint32_t P = K - 1u;
	const uint32_t kvd = Hkv * hd;
	const size_t nd = static_cast<size_t>(n) * d;
	const size_t row_off = f32_bytes(static_cast<size_t>(ps.row0) * d);
	const bool swa = lw.swa;

	const Ref x_in = at(s.x[cur_]);
	const Ref blocks = at(s.blk, row_off);

	/* Attention inputs: one depth mix (sliding) or one each for Q, K, V (full). */
	const Ref in_buf = at(s.in_buf);
	Ref in_j[3];
	if (lw.attn_res_nq > 0u) {
		if (!msgs) {
			encode_mix(enc, blocks, block_stride(), dm.nb, x_in, 0u, n,
			           at(lw.attn_res_query), lw.attn_res_nq, lw.in_norm_w, in_buf);
			for (uint32_t j = 0u; j < 3u; j++)
				in_j[j] = at(s.in_buf, f32_bytes((swa ? 0u : j) * nd));
		} else {
			encode_mix(enc, blocks, block_stride(), dm.nb, x_in, 0u, n,
			           at(lw.attn_res_query), lw.attn_res_nq, nil, at(s.mixed));
			encode_controllers(enc, lw, 0u, 3u, n, at(s.mixed), swa ? 0u : nd,
			                   lw.in_norm_w, in_buf);
			for (uint32_t j = 0u; j < 3u; j++)
				in_j[j] = at(s.in_buf, f32_bytes(j * nd));
		}
	} else if (!msgs) {
		/* The first layer has no attention residual: normalize the stream itself. */
		const uint32_t n_in = swa ? 1u : 3u;
		for (uint32_t j = 0u; j < n_in; j++)
			encode_rmsnorm(enc, x_in, lw.in_norm_w, at(s.in_buf, f32_bytes(j * nd)), n,
			               d, cfg_.rms_eps, f32_bytes(static_cast<size_t>(j) * d));
		for (uint32_t j = 0u; j < 3u; j++)
			in_j[j] = at(s.in_buf, f32_bytes((swa ? 0u : j) * nd));
	} else {
		encode_controllers(enc, lw, 0u, 3u, n, x_in, 0u, lw.in_norm_w, in_buf);
		for (uint32_t j = 0u; j < 3u; j++)
			in_j[j] = at(s.in_buf, f32_bytes(j * nd));
	}

	mm(enc, in_j[0], n, lw.wq, s.q);
	mm(enc, in_j[1], n, lw.wk, s.k);
	mm(enc, in_j[2], n, lw.wv, s.v);
	mm(enc, in_j[0], n, lw.wrel, s.rel);
	mm(enc, in_j[0], n, lw.wsink, s.sink);
	mm(enc, in_j[0], n, lw.wgate, s.gate);
	if (!swa) {
		mm(enc, in_j[1], n, lw.k_conv_proj, s.dyn_k);
		mm(enc, in_j[2], n, lw.v_conv_proj, s.dyn_v);
	}

	/* Causal short convolutions of K / V (history channels [0, kvd) and [kvd, 2 kvd)). */
	encode_conv(enc, at(s.k), kvd, n, lw.k_conv, at(vst.conv), swa ? Ref{} : at(s.dyn_k),
	            swa ? 0u : Hkv);
	encode_conv(enc, at(s.v), kvd, n, lw.v_conv,
	            at(vst.conv, f32_bytes(static_cast<size_t>(kvd) * P)),
	            swa ? Ref{} : at(s.dyn_v), swa ? 0u : Hkv);

	/* Paged K / V of this visit: a sliding visit rings over its slot's private blocks, a full one is table-addressed. */
	const Inkling2VisitKv &vk = kv_.visit(v);
	const uint32_t k_rb = static_cast<uint32_t>(kv_.k_row_bytes());
	const uint32_t v_rb = static_cast<uint32_t>(kv_.v_row_bytes());
	const uint32_t ring_blocks = vk.ring_blocks;
	const uint32_t ring_base = ring_blocks * ps.slot;
	id<MTLBuffer> table_buf = dummy_buf_;
	NSUInteger table_off = 0u;
	if (ring_blocks == 0u) {
		table_buf = block_table_buf_;
		table_off = static_cast<NSUInteger>(ps.slot) * kv_.pool().max_blocks_per_slot() *
		            sizeof(uint32_t);
	}

	Ink2AttnParams ap{};
	ap.n = n;
	ap.pos = ps.pos;
	ap.H = H;
	ap.Hkv = Hkv;
	ap.hd = hd;
	ap.R = R;
	ap.window = swa ? ik.sliding_window : 0u;
	ap.cache_end = (n == 1u) ? ps.pos + 1u : ps.pos;
	ap.rel_extent = lw.rel_extent;
	ap.scale = 1.0f / std::sqrt(static_cast<float>(hd));
	ap.split = attention_split(n * H);
	ap.kv_type_k = static_cast<uint32_t>(kv_.type_k());
	ap.kv_type_v = static_cast<uint32_t>(kv_.type_v());
	ap.k_row_bytes = k_rb;
	ap.v_row_bytes = v_rb;
	ap.ring_blocks = ring_blocks;
	ap.ring_base = ring_base;

	if (n == 1u) {
		/*
		 * Single-token decode: fuse the paged KV commit into Q/K/R/V prep (the token's own
		 * key is then read back from the cache, cache_end = pos + 1), eliminating
		 * ink2_kv_commit and the staged rows.
		 */
		Ink2PrepCommitParams pcp{};
		pcp.pos = ps.pos;
		pcp.H = H;
		pcp.Hkv = Hkv;
		pcp.hd = hd;
		pcp.R = R;
		pcp.log_floor = ik.log_scale_floor;
		pcp.use_tau = swa ? 0u : 1u;
		pcp.alpha = ik.log_scale_alpha;
		pcp.qk_clip = ik.qk_clip;
		pcp.rel_clip = ik.rel_clip;
		pcp.rms_eps = cfg_.rms_eps;
		pcp.kv_type_k = ap.kv_type_k;
		pcp.kv_type_v = ap.kv_type_v;
		pcp.k_row_bytes = k_rb;
		pcp.v_row_bytes = v_rb;
		pcp.ring_blocks = ring_blocks;
		pcp.ring_base = ring_base;
		[enc setComputePipelineState:pso_prep_commit_];
		[enc setBuffer:s.q offset:0 atIndex:0];
		[enc setBuffer:lw.q_clip offset:0 atIndex:1];
		[enc setBuffer:s.rel offset:0 atIndex:2];
		[enc setBuffer:lw.rel_clip offset:0 atIndex:3];
		[enc setBuffer:s.k offset:0 atIndex:4];
		[enc setBuffer:s.v offset:0 atIndex:5];
		[enc setBuffer:kv_k_[v] offset:0 atIndex:6];
		[enc setBuffer:kv_v_[v] offset:0 atIndex:7];
		[enc setBytes:&pcp length:sizeof(pcp) atIndex:8];
		[enc setBuffer:table_buf offset:table_off atIndex:9];
		[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

		[enc setComputePipelineState:pso_attn_];
		[enc setBuffer:s.q offset:0 atIndex:0];
		[enc setBuffer:s.rel offset:0 atIndex:1];
		[enc setBuffer:s.sink offset:0 atIndex:2];
		[enc setBuffer:s.gate offset:0 atIndex:3];
		[enc setBuffer:s.kc offset:0 atIndex:4];
		[enc setBuffer:s.vc offset:0 atIndex:5];
		[enc setBuffer:kv_k_[v] offset:0 atIndex:6];
		[enc setBuffer:kv_v_[v] offset:0 atIndex:7];
		[enc setBuffer:lw.rel_bias offset:0 atIndex:8];
		[enc setBuffer:s.att offset:0 atIndex:9];
		[enc setBytes:&ap length:sizeof(ap) atIndex:10];
		[enc setBuffer:table_buf offset:table_off atIndex:11];
		[enc dispatchThreadgroups:MTLSizeMake(ceil_div(H, kAttnSimdgroups / ap.split), 1u,
		                                      1u)
			threadsPerThreadgroup:MTLSizeMake(32u * kAttnSimdgroups, 1u, 1u)];
	} else {
		Ink2PrepParams pp{};
		pp.n = n;
		pp.pos = ps.pos;
		pp.H = H;
		pp.Hkv = Hkv;
		pp.hd = hd;
		pp.R = R;
		pp.log_floor = ik.log_scale_floor;
		pp.use_tau = swa ? 0u : 1u;
		pp.alpha = ik.log_scale_alpha;
		pp.qk_clip = ik.qk_clip;
		pp.rel_clip = ik.rel_clip;
		pp.rms_eps = cfg_.rms_eps;
		pp.kv_type_k = ap.kv_type_k;
		pp.kv_type_v = ap.kv_type_v;
		pp.k_row_bytes = k_rb;
		pp.v_row_bytes = v_rb;
		[enc setComputePipelineState:pso_prep_];
		[enc setBuffer:s.q offset:0 atIndex:0];
		[enc setBuffer:lw.q_clip offset:0 atIndex:1];
		[enc setBuffer:s.rel offset:0 atIndex:2];
		[enc setBuffer:lw.rel_clip offset:0 atIndex:3];
		[enc setBuffer:s.k offset:0 atIndex:4];
		[enc setBuffer:s.v offset:0 atIndex:5];
		[enc setBuffer:s.kc offset:0 atIndex:6];
		[enc setBuffer:s.vc offset:0 atIndex:7];
		[enc setBytes:&pp length:sizeof(pp) atIndex:8];
		[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

		/* Attention over the staged chunk rows and the cache, then commit the chunk to the cache. */
		[enc setComputePipelineState:pso_attn_];
		[enc setBuffer:s.q offset:0 atIndex:0];
		[enc setBuffer:s.rel offset:0 atIndex:1];
		[enc setBuffer:s.sink offset:0 atIndex:2];
		[enc setBuffer:s.gate offset:0 atIndex:3];
		[enc setBuffer:s.kc offset:0 atIndex:4];
		[enc setBuffer:s.vc offset:0 atIndex:5];
		[enc setBuffer:kv_k_[v] offset:0 atIndex:6];
		[enc setBuffer:kv_v_[v] offset:0 atIndex:7];
		[enc setBuffer:lw.rel_bias offset:0 atIndex:8];
		[enc setBuffer:s.att offset:0 atIndex:9];
		[enc setBytes:&ap length:sizeof(ap) atIndex:10];
		[enc setBuffer:table_buf offset:table_off atIndex:11];
		[enc dispatchThreadgroups:MTLSizeMake(ceil_div(n * H, kAttnSimdgroups / ap.split),
		                                      1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(32u * kAttnSimdgroups, 1u, 1u)];

		/* A sliding visit only keeps its newest 16 * ring_blocks positions, so older chunk tokens are skipped. */
		const uint32_t keep = (ring_blocks != 0u) ? ring_blocks * kKvBlockSize : n;
		Ink2CommitParams cp{};
		cp.pos = ps.pos;
		cp.Hkv = Hkv;
		cp.k_row_bytes = k_rb;
		cp.v_row_bytes = v_rb;
		cp.ring_blocks = ring_blocks;
		cp.ring_base = ring_base;
		cp.t0 = (n > keep) ? n - keep : 0u;
		cp.n_write = n - cp.t0;
		[enc setComputePipelineState:pso_commit_];
		[enc setBuffer:s.kc offset:0 atIndex:0];
		[enc setBuffer:s.vc offset:0 atIndex:1];
		[enc setBuffer:kv_k_[v] offset:0 atIndex:2];
		[enc setBuffer:kv_v_[v] offset:0 atIndex:3];
		[enc setBuffer:table_buf offset:table_off atIndex:4];
		[enc setBytes:&cp length:sizeof(cp) atIndex:5];
		dispatch_1d(enc, pso_commit_, cp.n_write * Hkv * (std::max(k_rb, v_rb) / 2u));
	}

	/* Output projection and post convolution. */
	const uint32_t o_idx = (cur_ + 1u) % 3u;
	mm(enc, at(s.att), n, lw.wo, s.x[o_idx]);
	encode_conv(enc, at(s.x[o_idx]), d, n, lw.attn_post_conv,
	            at(vst.conv, f32_bytes(2u * static_cast<size_t>(kvd) * P)), Ref{}, 0u);

	/* The first layer of each block opens a new residual stream. */
	if (l % ik.attn_res_block == 0u) {
		encode_rmsnorm(
			enc, x_in, ones_,
			at(s.blk, f32_bytes(static_cast<size_t>(dm.nb) * block_stride()) + row_off),
			n, d, kMixNormEps);
		dm.nb++;
	} else {
		encode_add(enc, at(s.x[o_idx]), x_in, nd);
	}
	cur_ = o_idx;

	/* Pre-MoE depth mix, optional cross-pass controller, and RMSNorm. */
	const Ref x_mid = at(s.x[cur_]);
	if (!msgs) {
		encode_mix(enc, blocks, block_stride(), dm.nb, x_mid, 0u, n, at(lw.ffn_res_query),
		           1u, lw.ffn_norm, ffn_in_dst);
	} else {
		encode_mix(enc, blocks, block_stride(), dm.nb, x_mid, 0u, n, at(lw.ffn_res_query),
		           1u, nil, at(s.mixed));
		encode_controllers(enc, lw, kInkling2CtrlFfn, 1u, n, at(s.mixed), 0u, lw.ffn_norm,
		                   ffn_in_dst);
	}
}

void Inkling2MetalBackend::encode_visit_post_moe(id<MTLComputeCommandEncoder> enc, uint32_t v,
                                                 const Pass &ps, uint32_t x_mid_idx)
{
	const uint32_t l = schedule_[v].layer;
	const LayerGpu &lw = layers_[l];
	VisitGpu &vst = slots_[ps.slot][v];
	const Scratch &s = scratch_;
	const uint32_t n = ps.n;
	const uint32_t d = cfg_.d_model;
	const uint32_t kvd = cfg_.n_kv_heads * cfg_.head_dim;
	const uint32_t P = cfg_.inkling2.shortconv_kernel - 1u;
	const size_t nd = static_cast<size_t>(n) * d;

	const uint32_t m_idx = (x_mid_idx + 1u) % 3u;
	encode_moe_experts(enc, lw, s.in_buf, n, s.x[m_idx]);
	encode_conv(enc, at(s.x[m_idx]), d, n, lw.ffn_post_conv,
	            at(vst.conv, f32_bytes((2u * static_cast<size_t>(kvd) + d) * P)), Ref{}, 0u);
	encode_add(enc, at(s.x[m_idx]), at(s.x[x_mid_idx]), nd);
	cur_ = m_idx;
}

void Inkling2MetalBackend::encode_visit(id<MTLComputeCommandEncoder> enc, uint32_t v,
                                        const Pass &ps, bool msgs, DepthMeta &dm)
{
	const uint32_t l = schedule_[v].layer;
	const LayerGpu &lw = layers_[l];
	const Scratch &s = scratch_;
	const uint32_t n = ps.n;

	encode_visit_pre_moe(enc, v, ps, msgs, dm, at(s.in_buf));

	const uint32_t x_mid_idx = cur_;
	mm(enc, at(s.in_buf), n, lw.router, s.router_logits);
	encode_router(enc, lw, n, /*fold_down_scale=*/true);
	encode_visit_post_moe(enc, v, ps, x_mid_idx);
}

} /* namespace inkling2_metal_detail */

} /* namespace cinder */
