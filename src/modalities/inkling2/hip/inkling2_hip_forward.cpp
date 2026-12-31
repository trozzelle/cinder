/*
 * Cinder: modalities/inkling2/hip/inkling2_hip_forward.cpp
 */

#include "modalities/inkling2/hip/internal/inkling2_hip_impl.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder
{
namespace inkling2_hip_detail
{

/* ------------------------------------------------------------------ */
/* Forward                                                            */
/* ------------------------------------------------------------------ */

int Inkling2HipBackend::run_visit_range(uint32_t slot, uint32_t pos, uint32_t n, uint32_t t0,
                                        uint32_t v_start, uint32_t v_end, HipDepthCursor &cur,
                                        bool use_step_args, const scope::ScopePlan *plan,
                                        scope::ScopeStepCapture *cap)
{
	for (uint32_t v = v_start; v < v_end; v++) {
		bool has_msgs = false;
		int rc = prepare_visit_boundary(cur, v, n, t0, has_msgs);
		if (rc != 0)
			return rc;
		rc = run_visit(slot, pos, n, t0, v, cur.nb, has_msgs, use_step_args, plan, cap);
		if (rc != 0)
			return rc;
	}
	prune_dead_loop_state(cur, v_end);
	return 0;
}

/*
 * Cross-pass controller: dst = cur - tanh(forget) * cur + tanh(gain) * msg with the gates read
 * from [rms(cur); rms(msg)]. `dst` may alias `cur`.
 */
int Inkling2HipBackend::control(const float *cur, const float *msg, const HipInkLayer &lw,
                                uint32_t ctrl, uint32_t n, float *dst)
{
	const uint32_t d = cfg_.d_model;
	int rc = k_ctrl_concat(cur, msg, s_.ctrl_g, n, d);
	if (rc == 0)
		rc = mm(s_.ctrl_g, n, lw.ctrl_down[ctrl], s_.ctrl_low);
	if (rc == 0)
		rc = mm(s_.ctrl_low, n, lw.ctrl_gain[ctrl], s_.ctrl_gain);
	if (rc == 0)
		rc = mm(s_.ctrl_low, n, lw.ctrl_forget[ctrl], s_.ctrl_forget);
	if (rc == 0)
		rc = k_ctrl_apply(cur, msg, s_.ctrl_gain, s_.ctrl_forget, dst, n * d);
	return rc;
}

/* Executes attention, residual update, and pre-MoE depth-mix/norm; leaves FFN input in row t0 of s_.f. */
int Inkling2HipBackend::run_visit_pre_moe(uint32_t slot, uint32_t pos, uint32_t n, uint32_t t0,
                                          size_t visit, uint32_t &nb, bool msgs, bool use_step_args,
                                          const scope::ScopePlan *plan,
                                          scope::ScopeStepCapture *scope_cap,
                                          const float *h_before_opt)
{
	const Inkling2Params &ik = cfg_.inkling2;
	const uint32_t layer = schedule_[visit].layer;
	const HipInkLayer &lw = layers_[layer];
	const HipVisitState &vs = vstate_[visit];
	uint8_t *arena = static_cast<uint8_t *>(slots_[slot]);

	const uint32_t d = cfg_.d_model;
	const uint32_t H = cfg_.n_heads;
	const uint32_t Hkv = cfg_.n_kv_heads;
	const uint32_t hd = cfg_.head_dim;
	const uint32_t qd = H * hd;
	const uint32_t kvd = Hkv * hd;
	const uint32_t R = ik.rel_dim;
	const uint32_t K = ik.shortconv_kernel;
	const uint32_t P = K - 1u;
	const size_t cap = s_.cap;
	const size_t dsz = d;

	/* Row t0 of a [comp][cap][width] scratch buffer. */
	auto rowp = [&](float *base, size_t comp, size_t width) {
		return base + (comp * cap + t0) * width;
	};
	float *x = rowp(s_.x, 0u, dsz);
	float *hist = reinterpret_cast<float *>(arena + vs.conv_off);
	uint8_t *kcache = static_cast<uint8_t *>(kv_k_[visit]);
	uint8_t *vcache = static_cast<uint8_t *>(kv_v_[visit]);
	int rc = 0;

	/*
	 * Paged K / V addressing of this visit (engine/kernels/inkling2_ops.hip): a sliding visit rings over its
	 * slot's private blocks (ring / ring_base arguments, no table read), every other visit reads the slot's
	 * row of the device block table. Row sizes follow the configured K / V cache types.
	 */
	const uint32_t ring = kv_.visit(static_cast<uint32_t>(visit)).ring_blocks;
	const uint32_t ring_base = ring * slot;
	const uint32_t *table =
		(ring != 0u) ? static_cast<const uint32_t *>(dummy_buf_)
			     : static_cast<const uint32_t *>(block_table_buf_) +
				       static_cast<size_t>(slot) * kv_.pool().max_blocks_per_slot();
	const uint32_t kt = static_cast<uint32_t>(kv_.type_k());
	const uint32_t vt = static_cast<uint32_t>(kv_.type_v());
	const uint32_t krb = static_cast<uint32_t>(kv_.k_row_bytes());
	const uint32_t vrb = static_cast<uint32_t>(kv_.v_row_bytes());

	const bool want_reads = (plan != nullptr && scope_cap != nullptr &&
	                         (plan->flags & scope::kScopeCaptureWrites) != 0u && n > 0u);
	if (want_reads && lw.attn_res_nq > 0u) {
		std::vector<float> read_w;
		rc = scope_compute_attn_res_reads(nb, t0 + n - 1u, lw.attn_res_query,
		                                  lw.attn_res_nq, h_before_opt, read_w);
		if (rc != 0)
			return rc;
		scope_record_reads(static_cast<uint32_t>(visit), read_w, *plan, *scope_cap);
	}
	/* Attention inputs: one depth mix (sliding) or one each for Q, K, V (full). */
	const uint32_t nq = lw.attn_res_nq;
	float *in[3] = {rowp(s_.in, 0u, dsz), rowp(s_.in, 1u, dsz), rowp(s_.in, 2u, dsz)};
	const float *qin = in[0];
	const float *kin = in[0];
	const float *vin = in[0];
	if (!msgs && nq > 0u) {
		/* Fused depth-mix + input RMSNorm directly into in[0..nq). */
		rc = k_mix(rowp(s_.blocks, 0u, dsz), blk_stride(), nb, x, lw.attn_res_query,
		           lw.in_norm_w, in[0], blk_stride(), n, nq, d, kMixNormEps, cfg_.rms_eps);
		if (rc != 0)
			return rc;
		if (!lw.swa) {
			kin = in[1];
			vin = in[2];
		}
	} else {
		const float *src[3] = {x, x, x};
		if (nq > 0u) {
			float *mixed = rowp(s_.mix, 0u, dsz);
			rc = k_mix(rowp(s_.blocks, 0u, dsz), blk_stride(), nb, x, lw.attn_res_query,
			           nullptr, mixed, blk_stride(), n, nq, d, kMixNormEps, 0.0f);
			if (rc != 0)
				return rc;
			for (uint32_t j = 0u; j < 3u; j++)
				src[j] = mixed + (lw.swa ? 0u : j) * cap * dsz;
		}
		if (msgs) {
			for (uint32_t j = 0u; j < 3u; j++) {
				rc = control(src[j], rowp(s_.msgs, j, dsz), lw, j, n, in[j]);
				if (rc == 0)
					rc = k_rmsnorm(in[j],
					               lw.in_norm_w + static_cast<size_t>(j) * dsz,
					               in[j], n, d, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
			kin = in[1];
			vin = in[2];
		} else if (lw.swa) {
			rc = k_rmsnorm(src[0], lw.in_norm_w, in[0], n, d, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		} else {
			for (uint32_t j = 0u; j < 3u; j++) {
				rc = k_rmsnorm(src[j], lw.in_norm_w + static_cast<size_t>(j) * dsz,
				               in[j], n, d, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
			kin = in[1];
			vin = in[2];
		}
	}

	float *q = rowp(s_.q, 0u, qd);
	float *k = rowp(s_.k, 0u, kvd);
	float *val = rowp(s_.v, 0u, kvd);
	float *rel = rowp(s_.rel, 0u, static_cast<size_t>(H) * R);
	float *sink = rowp(s_.sink, 0u, H);
	float *gate = rowp(s_.gate, 0u, qd);
	float *dyn_k = rowp(s_.dyn_k, 0u, static_cast<size_t>(K) * Hkv);
	float *dyn_v = rowp(s_.dyn_v, 0u, static_cast<size_t>(K) * Hkv);
	rc = mm(qin, n, lw.wq, q);
	if (rc == 0)
		rc = mm(kin, n, lw.wk, k);
	if (rc == 0)
		rc = mm(vin, n, lw.wv, val);
	if (rc == 0)
		rc = mm(qin, n, lw.wrel, rel);
	if (rc == 0)
		rc = mm(qin, n, lw.wsink, sink);
	if (rc == 0)
		rc = mm(qin, n, lw.wgate, gate);
	if (rc == 0 && !lw.swa) {
		rc = mm(kin, n, lw.k_conv_proj, dyn_k);
		if (rc == 0)
			rc = mm(vin, n, lw.v_conv_proj, dyn_v);
	}
	if (rc != 0)
		return rc;

	/* Short convolutions of K and V (dynamic taps on full-attention layers). */
	float *kc = rowp(s_.kc, 0u, kvd);
	float *vc = rowp(s_.vc, 0u, kvd);
	rc = k_conv(k, lw.k_conv, lw.swa ? nullptr : dyn_k, hist, kc, n, kvd, K, lw.swa ? 0u : Hkv);
	if (rc == 0)
		rc = k_conv(val, lw.v_conv, lw.swa ? nullptr : dyn_v,
		            hist + static_cast<size_t>(kvd) * P, vc, n, kvd, K, lw.swa ? 0u : Hkv);
	if (rc != 0)
		return rc;

	/* Q / K / R / V preparation and attention over the paged cache; single-token decode fuses the KV commit. */
	float *att = rowp(s_.att, 0u, qd);
	const uint32_t tau = lw.swa ? 0u : 1u;
	const uint32_t window = lw.swa ? ik.sliding_window : 0u;
	if (n == 1u && use_step_args) {
		/*
		 * HIP Graph step: the position comes from DecodeStepArgs and the block table is read when the graph
		 * replays, so one recording holds at every position, across block boundaries included.
		 */
		rc = launch(fn_qkrv_kv_commit_ind_, grid_for(2u * H + 2u * Hkv, 4u), 1u, kAttnBlock,
		            q, rel, static_cast<const float *>(kc), static_cast<const float *>(vc),
		            static_cast<const float *>(lw.q_clip),
		            static_cast<const float *>(lw.rel_clip), kcache, vcache, table,
		            static_cast<const uint32_t *>(d_step_args_), H, Hkv, hd, R, tau,
		            ik.log_scale_floor, kt, vt, krb, vrb, ring, ring_base,
		            ik.log_scale_alpha, ik.qk_clip, ik.rel_clip, cfg_.rms_eps);
		if (rc != 0)
			return rc;
		rc = launch(fn_attention_ind_, 1u, H, kAttnBlock, static_cast<const float *>(q),
		            static_cast<const float *>(rel), static_cast<const float *>(sink),
		            static_cast<const float *>(gate), static_cast<const uint8_t *>(kcache),
		            static_cast<const uint8_t *>(vcache),
		            static_cast<const float *>(lw.rel_bias), att, table,
		            static_cast<const uint32_t *>(d_step_args_), H, Hkv, hd, R, window, kt,
		            vt, krb, vrb, ring, ring_base, lw.rel_extent);
		if (rc != 0)
			return rc;
	} else if (n == 1u) {
		rc = launch(fn_qkrv_kv_commit_, grid_for(2u * H + 2u * Hkv, 4u), 1u, kAttnBlock, q,
		            rel, static_cast<const float *>(kc), static_cast<const float *>(vc),
		            static_cast<const float *>(lw.q_clip),
		            static_cast<const float *>(lw.rel_clip), kcache, vcache, table, H, Hkv,
		            hd, R, pos, tau, ik.log_scale_floor, kt, vt, krb, vrb, ring, ring_base,
		            ik.log_scale_alpha, ik.qk_clip, ik.rel_clip, cfg_.rms_eps);
		if (rc != 0)
			return rc;
		/* The commit has stored the token's own K / V: the cache holds every key (cache_end = pos + 1). */
		rc = launch(fn_attention_, 1u, H, kAttnBlock, static_cast<const float *>(q),
		            static_cast<const float *>(rel), static_cast<const float *>(sink),
		            static_cast<const float *>(gate), static_cast<const uint8_t *>(kcache),
		            static_cast<const uint8_t *>(vcache),
		            static_cast<const uint8_t *>(kcache),
		            static_cast<const uint8_t *>(vcache),
		            static_cast<const float *>(lw.rel_bias), att, table, H, Hkv, hd, R, pos,
		            window, pos + 1u, kt, vt, krb, vrb, ring, ring_base, lw.rel_extent);
		if (rc != 0)
			return rc;
	} else {
		uint8_t *kstage = s_.kstage + static_cast<size_t>(t0) * Hkv * krb;
		uint8_t *vstage = s_.vstage + static_cast<size_t>(t0) * Hkv * vrb;
		rc = launch(fn_qkrv_prep_, grid_for(2u * H + 2u * Hkv, 4u), n, kAttnBlock, q, rel,
		            static_cast<const float *>(kc), static_cast<const float *>(vc),
		            static_cast<const float *>(lw.q_clip),
		            static_cast<const float *>(lw.rel_clip), kstage, vstage, H, Hkv, hd, R,
		            pos, tau, ik.log_scale_floor, kt, vt, krb, vrb, ik.log_scale_alpha,
		            ik.qk_clip, ik.rel_clip, cfg_.rms_eps);
		if (rc != 0)
			return rc;
		/* The chunk's own keys (j >= pos) are still staged; everything before it is in the cache. */
		rc = launch(fn_attention_, n, H, kAttnBlock, static_cast<const float *>(q),
		            static_cast<const float *>(rel), static_cast<const float *>(sink),
		            static_cast<const float *>(gate), static_cast<const uint8_t *>(kstage),
		            static_cast<const uint8_t *>(vstage),
		            static_cast<const uint8_t *>(kcache),
		            static_cast<const uint8_t *>(vcache),
		            static_cast<const float *>(lw.rel_bias), att, table, H, Hkv, hd, R, pos,
		            window, pos, kt, vt, krb, vrb, ring, ring_base, lw.rel_extent);
		if (rc != 0)
			return rc;
		/* A ring keeps the newest 16 * ring tokens: the older ones of a long chunk would be overwritten. */
		const uint32_t keep = (ring != 0u) ? ring * kKvBlockSize : n;
		const uint32_t first = (n > keep) ? (n - keep) : 0u;
		const uint32_t n_write = n - first;
		const uint32_t units =
			((krb | vrb) & 1u) ? std::max(krb, vrb) : (std::max(krb, vrb) / 2u);
		rc = launch(fn_kv_commit_,
		            grid_for(static_cast<uint64_t>(n_write) * Hkv * units, kEltBlock), 1u,
		            kEltBlock, static_cast<const uint8_t *>(kstage),
		            static_cast<const uint8_t *>(vstage), kcache, vcache, table, Hkv, krb,
		            vrb, ring, ring_base, pos, first, n_write);
		if (rc != 0)
			return rc;
	}

	/* Output projection + post-convolution. */
	float *o = rowp(s_.o, 0u, dsz);
	float *o2 = rowp(s_.o2, 0u, dsz);
	rc = mm(att, n, lw.wo, o);
	if (rc == 0)
		rc = k_conv(o, lw.attn_post_conv, nullptr, hist + 2u * static_cast<size_t>(kvd) * P,
		            o2, n, d, K, 0u);
	if (rc != 0)
		return rc;

	/* The first layer of each block opens a new residual stream. */
	const bool opens = (layer % ik.attn_res_block) == 0u;
	if (opens) {
		if (nb >= max_blocks_)
			return -EINVAL;
		float *slot_row = s_.blocks + (static_cast<size_t>(nb) * cap + t0) * dsz;
		rc = k_rmsnorm(x, nullptr, slot_row, n, d, kMixNormEps);
		if (rc != 0)
			return rc;
		nb++;
	}
	rc = k_residual_merge(x, o2, n * d, opens ? 1u : 0u);
	if (rc != 0)
		return rc;

	if (want_reads && lw.attn_res_nq == 0u) {
		std::vector<float> read_w;
		rc = scope_compute_attn_res_reads(nb, t0 + n - 1u, lw.ffn_res_query, 1u, nullptr,
		                                  read_w);
		if (rc != 0)
			return rc;
		scope_record_reads(static_cast<uint32_t>(visit), read_w, *plan, *scope_cap);
	}

	/* Pre-MoE depth mix, optional cross-pass controller, and RMSNorm (fused when !msgs). */
	float *f = rowp(s_.f, 0u, dsz);
	if (!msgs) {
		rc = k_mix(rowp(s_.blocks, 0u, dsz), blk_stride(), nb, x, lw.ffn_res_query,
		           lw.ffn_norm, f, 0u, n, 1u, d, kMixNormEps, cfg_.rms_eps);
	} else {
		rc = k_mix(rowp(s_.blocks, 0u, dsz), blk_stride(), nb, x, lw.ffn_res_query, nullptr,
		           f, 0u, n, 1u, d, kMixNormEps, 0.0f);
		if (rc == 0)
			rc = control(f, rowp(s_.msgs, kInkling2CtrlFfn, dsz), lw, kInkling2CtrlFfn,
			             n, f);
		if (rc == 0)
			rc = k_rmsnorm(f, lw.ffn_norm, f, n, d, cfg_.rms_eps);
	}
	return rc;
}

int Inkling2HipBackend::run_visit(uint32_t slot, uint32_t pos, uint32_t n, uint32_t t0,
                                  size_t visit, uint32_t &nb, bool msgs, bool use_step_args,
                                  const scope::ScopePlan *plan, scope::ScopeStepCapture *cap)
{
	const Inkling2Params &ik = cfg_.inkling2;
	const uint32_t layer = schedule_[visit].layer;
	const HipInkLayer &lw = layers_[layer];
	const HipVisitState &vs = vstate_[visit];
	uint8_t *arena = static_cast<uint8_t *>(slots_[slot]);

	const uint32_t d = cfg_.d_model;
	const uint32_t kvd = cfg_.n_kv_heads * cfg_.head_dim;
	const uint32_t K = ik.shortconv_kernel;
	const uint32_t P = K - 1u;
	const uint32_t E = cfg_.n_experts;
	const uint32_t topk = cfg_.n_experts_used;
	const uint32_t ff = cfg_.d_ff_expert;
	const size_t cap_s = s_.cap;
	const size_t dsz = d;

	auto rowp = [&](float *base, size_t comp, size_t width) {
		return base + (comp * cap_s + t0) * width;
	};
	float *x = rowp(s_.x, 0u, dsz);
	float *hist = reinterpret_cast<float *>(arena + vs.conv_off);
	float *f = rowp(s_.f, 0u, dsz);
	float *logits = rowp(s_.router_logits, 0u, E);
	int32_t *ids = s_.ids + static_cast<size_t>(t0) * topk;
	float *wts = s_.wts + static_cast<size_t>(t0) * topk;
	float *act = s_.moe_act + static_cast<size_t>(t0) * topk * ff;
	float *moe_out = rowp(s_.moe_out, 0u, dsz);

	const bool want_writes = (plan != nullptr && cap != nullptr &&
	                          (plan->flags & scope::kScopeCaptureWrites) != 0u && n > 0u);
	const bool want_lens = (plan != nullptr && cap != nullptr && n > 0u &&
	                        scope_wants_lens_for_visit(static_cast<uint32_t>(visit), *plan));
	const bool want_routing = (plan != nullptr && cap != nullptr &&
	                           (plan->flags & scope::kScopeCaptureRouting) != 0u && n > 0u &&
	                           cfg_.is_moe() && topk > 0u);

	std::vector<float> h_before;
	int rc = 0;
	if (want_writes) {
		h_before.resize(d);
		rc = memcpy_async(h_before.data(), x + static_cast<size_t>(n - 1u) * d,
		                  static_cast<size_t>(d) * sizeof(float), kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		rc = sync();
		if (rc != 0)
			return rc;
	}

	rc = run_visit_pre_moe(slot, pos, n, t0, visit, nb, msgs, use_step_args, plan, cap,
	                       h_before.empty() ? nullptr : h_before.data());
	if (rc != 0)
		return rc;

	if (moe_wts_pending_) {
		rc = sync();
		if (rc != 0)
			return rc;
	}
	const bool unscaled_router = (want_routing && !lw.down_scale_is_ones);
	rc = mm(f, n, lw.router, logits);
	if (rc == 0)
		rc = launch(fn_router_, n, 1u, kAttnBlock, static_cast<const float *>(logits),
		            static_cast<const float *>(lw.router_bias),
		            unscaled_router ? static_cast<const float *>(nullptr)
		                            : static_cast<const float *>(lw.down_scale),
		            ids, wts, E, topk,
		            static_cast<uint32_t>(cfg_.expert_weights_norm ? 1u : 0u),
		            cfg_.expert_weights_scale);
	if (rc == 0 && want_routing) {
		if (unscaled_router) {
			const size_t total_tk = static_cast<size_t>(n) * topk;
			host_moe_ids_.resize(total_tk);
			host_moe_weights_.resize(total_tk);
			rc = memcpy_async(host_moe_ids_.data(), ids, total_tk * sizeof(int32_t),
			                  kHipMemcpyDeviceToHost);
			if (rc == 0)
				rc = memcpy_async(host_moe_weights_.data(), wts,
				                  total_tk * sizeof(float), kHipMemcpyDeviceToHost);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = sync();
			if (rc != 0)
				return rc;
			scope_record_routing(static_cast<uint32_t>(visit), host_moe_ids_,
			                     host_moe_weights_, n - 1u, *plan, *cap);
			for (size_t i = 0u; i < total_tk; i++) {
				const int32_t eid = host_moe_ids_[i];
				if (eid >= 0 &&
				    static_cast<size_t>(eid) < lw.host_down_scale.size())
					host_moe_weights_[i] *=
						lw.host_down_scale[static_cast<size_t>(eid)];
			}
			rc = memcpy_async(wts, host_moe_weights_.data(), total_tk * sizeof(float),
			                  kHipMemcpyHostToDevice);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			moe_wts_pending_ = true;
		} else {
			std::vector<int32_t> tok_ids(topk);
			std::vector<float> tok_wts(topk);
			const size_t last_off = static_cast<size_t>(n - 1u) * topk;
			rc = memcpy_async(tok_ids.data(), ids + last_off,
			                  static_cast<size_t>(topk) * sizeof(int32_t),
			                  kHipMemcpyDeviceToHost);
			if (rc == 0)
				rc = memcpy_async(tok_wts.data(), wts + last_off,
				                  static_cast<size_t>(topk) * sizeof(float),
				                  kHipMemcpyDeviceToHost);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = sync();
			if (rc != 0)
				return rc;
			scope_record_routing(static_cast<uint32_t>(visit), tok_ids, tok_wts, 0u,
			                     *plan, *cap);
		}
	}
	if (rc == 0)
		rc = run_moe_local_experts(lw, n, f, ids, wts, act, moe_out);
	float *moe_out2 = rowp(s_.moe_out2, 0u, dsz);
	if (rc == 0)
		rc = k_conv(moe_out, lw.ffn_post_conv, nullptr,
		            hist + (2u * static_cast<size_t>(kvd) + d) * P, moe_out2, n, d, K, 0u);
	if (rc == 0)
		rc = k_residual_merge(x, moe_out2, n * d, 0u);
	if (rc != 0)
		return rc;
	if (plan && !plan->steer_ops.empty()) {
		rc = scope_apply_steering_slot(static_cast<uint32_t>(visit), pos, t0, n, *plan);
		if (rc != 0)
			return rc;
	}

	if (want_writes || want_lens) {
		std::vector<float> h_after(d);
		rc = memcpy_async(h_after.data(), x + static_cast<size_t>(n - 1u) * d,
		                  static_cast<size_t>(d) * sizeof(float), kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		rc = sync();
		if (rc != 0)
			return rc;
		scope_record_writes_and_lens(static_cast<uint32_t>(visit),
		                             h_before.empty() ? nullptr : h_before.data(),
		                             h_after.data(), *plan, *cap);
	}
	return 0;
}

} /* namespace inkling2_hip_detail */

} /* namespace cinder */
