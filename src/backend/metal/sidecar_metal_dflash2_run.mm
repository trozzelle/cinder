/*
 * Cinder: backend/metal/sidecar_metal_dflash2_run.mm
 *
 * DFlash2 tap ingest, draft block execution, KV rollback, and state reset for
 * SidecarMetalHost::Impl (-fno-objc-arc, explicit @autoreleasepool).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/sidecar_host.h"
#include "backend/metal/internal/sidecar_metal_internal.h"
#include "backend/metal/metal_runtime.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "backend/metal/sidecar_metal.h"
#include "core/engine_options.h"
#include "formats/dflash2_model.h"
#include "fit/head_screen.h"
#include "shared/metal_params.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cinder
{

void SidecarMetalHost::Impl::encode_d2_head_norm_rope(id<MTLComputeCommandEncoder> enc,
                                                      id<MTLBuffer> x, id<MTLBuffer> norm_w,
                                                      uint32_t n_rows, uint32_t n_heads,
                                                      uint32_t pos0) const
{
	Dflash2HeadNormRopeParams p{};
	p.n_heads = n_heads;
	p.head_dim = d2.head_dim;
	p.eps = d2.cfg.rms_eps;
	p.pos0 = pos0;
	p.rope_theta = d2.cfg.rope_theta;
	p.has_norm = (norm_w != nil) ? 1u : 0u;
	[enc setComputePipelineState:pso_d2_head_norm_rope];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:(norm_w != nil ? norm_w : dummy_buf) offset:0 atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];
	[enc dispatchThreadgroups:MTLSizeMake(n_heads, n_rows, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

void SidecarMetalHost::Impl::encode_d2_ring_store(id<MTLComputeCommandEncoder> enc,
                                                  id<MTLBuffer> k_src, id<MTLBuffer> v_src,
                                                  id<MTLBuffer> ring_k, id<MTLBuffer> ring_v,
                                                  uint32_t n_rows, uint32_t first_pos) const
{
	Dflash2RingStoreParams p{};
	p.n_rows = n_rows;
	p.kv_dim = d2.kv_dim;
	p.first_pos = first_pos;
	p.kv_cap = d2.kv_cap;
	[enc setComputePipelineState:pso_d2_ring_store];
	[enc setBuffer:k_src offset:0 atIndex:0];
	[enc setBuffer:v_src offset:0 atIndex:1];
	[enc setBuffer:ring_k offset:0 atIndex:2];
	[enc setBuffer:ring_v offset:0 atIndex:3];
	[enc setBytes:&p length:sizeof(p) atIndex:4];
	dispatch_1d(enc, pso_d2_ring_store, n_rows * d2.kv_dim);
}

void SidecarMetalHost::Impl::encode_d2_causal_conv(id<MTLComputeCommandEncoder> enc,
                                                   id<MTLBuffer> src, id<MTLBuffer> base,
                                                   uint32_t side, id<MTLBuffer> out) const
{
	Dflash2CausalConvParams p{};
	p.hidden = d2.H;
	p.group_size = d2.group_size;
	p.taps = d2.ks;
	p.side = side;
	[enc setComputePipelineState:pso_d2_causal_conv];
	[enc setBuffer:src offset:0 atIndex:0];
	[enc setBuffer:d2.craw offset:0 atIndex:1];
	[enc setBuffer:base offset:0 atIndex:2];
	[enc setBuffer:out offset:0 atIndex:3];
	[enc setBytes:&p length:sizeof(p) atIndex:4];
	[enc dispatchThreadgroups:MTLSizeMake((d2.H + 255u) / 256u, d2.B, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

int SidecarMetalHost::Impl::d2_ingest(const SidecarTargetBridge &tb, uint32_t row0, uint32_t count,
                                      uint64_t abs_first)
{
	if (!runtime_matches_built()) {
		invalidate_stale_runtime();
		return -ENODEV;
	}
	if (count == 0u)
		return 0;
	const sidecar_metal_internal::MetalDflash2 &m = d2;
	id<MTLBuffer> tap_stage_buf = nil;
	size_t row_floats = 0u;
	int rc = sidecar_metal_internal::validate_tap_stage(tb, m.n_taps, m.cfg.target_hidden_size,
	                                                    row0, count, tap_stage_buf, row_floats);
	if (rc != 0)
		return rc;
	const MatmulPath mp = matmul_path();
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
		if (cb == nil)
			return -ENOMEM;
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		for (uint32_t off = 0u; rc == 0 && off < count;
		     off += sidecar_metal_internal::kDflash2IngestChunk) {
			const uint32_t cnt =
				std::min(sidecar_metal_internal::kDflash2IngestChunk, count - off);
			const uint32_t first = static_cast<uint32_t>(abs_first + off);
			const size_t taps_bytes =
				(static_cast<size_t>(row0) + off) * row_floats * sizeof(float);
			/* Raw target residuals can exceed FP16 range: fc stays on the FP32 scalar kernel. */
			rc = qreg.encode_matmul(enc, tap_stage_buf, taps_bytes, cnt, m.fc, m.fc_b,
			                        dummy_buf, m.ctx_raw, MatmulPath::Scalar);
			if (rc != 0)
				break;
			encode_rmsnorm(enc, m.ctx_raw, 0u, m.hidden_norm_w, m.ctx_proj, cnt, m.H,
			               m.cfg.rms_eps);
			for (size_t l = 0u; l < m.layers.size(); l++) {
				const sidecar_metal_internal::MetalDflash2Layer &dl = m.layers[l];
				rc = qreg.encode_matmul(enc, m.ctx_proj, 0u, cnt, dl.k_proj,
				                        dl.k_bias, dummy_buf, m.ctx_k, mp);
				if (rc == 0) {
					rc = qreg.encode_matmul(enc, m.ctx_proj, 0u, cnt, dl.v_proj,
					                        dl.v_bias, dummy_buf, m.ctx_v, mp);
				}
				if (rc != 0)
					break;
				encode_d2_head_norm_rope(enc, m.ctx_k, dl.k_norm_w, cnt, m.n_kv,
				                         first);
				encode_d2_ring_store(enc, m.ctx_k, m.ctx_v, dl.ring_k, dl.ring_v,
				                     cnt, first);
			}
		}

		[enc endEncoding];
		if (rc != 0) {
			(void)sync_all();
			return rc;
		}
		commit_cb(cb);
	}
	return 0;
}

int SidecarMetalHost::Impl::d2_draft_pass(const SidecarTargetBridge &tb, int32_t anchor_token,
                                          uint32_t pos, std::vector<float> *logits_out)
{
	if (!runtime_matches_built()) {
		invalidate_stale_runtime();
		return -ENODEV;
	}
	sidecar_metal_internal::MetalDflash2 &m = d2;
	const MetalWeight *target_emb = static_cast<const MetalWeight *>(tb.embed_tokens_weight);
	const MetalWeight *target_head = static_cast<const MetalWeight *>(tb.lm_head_weight);
	if (!m.own_embed && !sidecar_metal_internal::valid_borrowed_embed(target_emb, m.H, m.V))
		return -EINVAL;
	if (!m.own_head && !m.head_2b &&
	    !sidecar_metal_internal::valid_borrowed_head(target_head, m.H, m.V))
		return -EINVAL;

	const uint32_t B = m.B;
	const uint32_t H = m.H;
	const uint32_t nd = B - 1u;
	const uint32_t V = m.V;
	const uint32_t sw = m.cfg.sliding_window;
	const float eps = m.cfg.rms_eps;
	const MatmulPath mp = matmul_path();

	const uint64_t win_lo = std::max<uint64_t>(d2_ring_lo, (pos > sw) ? (pos - sw) : 0u);
	const uint32_t win_start = static_cast<uint32_t>(win_lo);
	const uint32_t win_len = pos - win_start;

	m.host_tok_ids.assign(B, m.cfg.mask_token_id);
	m.host_tok_ids[0] = anchor_token;
	std::memcpy([m.tok_ids contents], m.host_tok_ids.data(),
	            static_cast<size_t>(B) * sizeof(int32_t));

	int rc = 0;
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
		if (cb == nil)
			return -ENOMEM;
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		rc = qreg.encode_embed(enc, m.own_embed ? m.embed : *target_emb, nullptr, m.tok_ids,
		                       m.x, B, H);
		const uint32_t is_causal = m.cfg.is_causal ? 1u : 0u;
		for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
			const sidecar_metal_internal::MetalDflash2Layer &dl = m.layers[l];
			encode_rmsnorm(enc, m.x, 0u, dl.input_ln_w, m.xn, B, H, eps);
			id<MTLBuffer> attn_in = m.xn;
			if (dl.attn_conv_proj.valid()) {
				rc = qreg.encode_matmul(enc, m.xn, 0u, B, dl.attn_conv_proj, nil,
				                        dummy_buf, m.craw, mp);
				if (rc == 0)
					encode_d2_causal_conv(enc, m.xn, dl.attn_conv_base, 0u,
					                      m.xc);
				attn_in = m.xc;
			}
			if (rc == 0)
				rc = qreg.encode_matmul(enc, attn_in, 0u, B, dl.q_proj, dl.q_bias,
				                        dummy_buf, m.q, mp);
			if (rc == 0)
				rc = qreg.encode_matmul(enc, attn_in, 0u, B, dl.k_proj, dl.k_bias,
				                        dummy_buf, m.k, mp);
			if (rc == 0)
				rc = qreg.encode_matmul(enc, attn_in, 0u, B, dl.v_proj, dl.v_bias,
				                        dummy_buf, m.v, mp);
			if (rc != 0)
				break;
			encode_d2_head_norm_rope(enc, m.q, dl.q_norm_w, B, m.n_head, pos);
			encode_d2_head_norm_rope(enc, m.k, dl.k_norm_w, B, m.n_kv, pos);

			Dflash2SwGqaAttnParams ap{};
			ap.block_rows = B;
			ap.n_head = m.n_head;
			ap.n_kv = m.n_kv;
			ap.head_dim = m.head_dim;
			ap.win_start = win_start;
			ap.win_len = win_len;
			ap.kv_cap = m.kv_cap;
			ap.sliding_window = sw;
			ap.is_causal = is_causal;
			const NSUInteger tg_bytes =
				static_cast<NSUInteger>(sidecar_metal_internal::align16(
					static_cast<size_t>(win_len + B) * sizeof(float)));
			[enc setComputePipelineState:pso_d2_attn];
			[enc setBuffer:m.q offset:0 atIndex:0];
			[enc setBuffer:m.k offset:0 atIndex:1];
			[enc setBuffer:m.v offset:0 atIndex:2];
			[enc setBuffer:dl.ring_k offset:0 atIndex:3];
			[enc setBuffer:dl.ring_v offset:0 atIndex:4];
			[enc setBuffer:m.attn offset:0 atIndex:5];
			[enc setBytes:&ap length:sizeof(ap) atIndex:6];
			[enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake(m.n_head, B, 1u)
				threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

			rc = qreg.encode_matmul(enc, m.attn, 0u, B, dl.o_proj, dl.o_bias, dummy_buf,
			                        m.proj, mp);
			if (rc != 0)
				break;
			id<MTLBuffer> delta = m.proj;
			if (dl.attn_conv_proj.valid()) {
				encode_d2_causal_conv(enc, m.proj, dl.attn_conv_base, 1u, m.conv);
				delta = m.conv;
			}
			encode_add_residual(enc, m.x, delta, B * H);

			encode_rmsnorm(enc, m.x, 0u, dl.post_ln_w, m.xn, B, H, eps);
			id<MTLBuffer> mlp_in = m.xn;
			if (dl.mlp_conv_proj.valid()) {
				rc = qreg.encode_matmul(enc, m.xn, 0u, B, dl.mlp_conv_proj, nil,
				                        dummy_buf, m.craw, mp);
				if (rc == 0)
					encode_d2_causal_conv(enc, m.xn, dl.mlp_conv_base, 0u,
					                      m.xc);
				mlp_in = m.xc;
			}
			if (rc == 0)
				rc = qreg.encode_matmul(enc, mlp_in, 0u, B, dl.gate_proj, nil,
				                        dummy_buf, m.gate, mp);
			if (rc == 0)
				rc = qreg.encode_matmul(enc, mlp_in, 0u, B, dl.up_proj, nil,
				                        dummy_buf, m.up, mp);
			if (rc != 0)
				break;
			{
				ElemParams ep{B * m.I};
				[enc setComputePipelineState:pso_swiglu];
				[enc setBuffer:m.gate offset:0 atIndex:0];
				[enc setBuffer:m.up offset:0 atIndex:1];
				[enc setBuffer:m.gate offset:0 atIndex:2];
				[enc setBytes:&ep length:sizeof(ep) atIndex:3];
				dispatch_1d(enc, pso_swiglu, B * m.I);
			}
			rc = qreg.encode_matmul(enc, m.gate, 0u, B, dl.down_proj, nil, dummy_buf,
			                        m.proj, mp);
			if (rc != 0)
				break;
			delta = m.proj;
			if (dl.mlp_conv_proj.valid()) {
				encode_d2_causal_conv(enc, m.proj, dl.mlp_conv_base, 1u, m.conv);
				delta = m.conv;
			}
			encode_add_residual(enc, m.x, delta, B * H);
		}

		if (rc == 0) {
			encode_rmsnorm(enc, m.x, 0u, m.norm_w, m.out_h, B, H, eps);
			const size_t draft_off = static_cast<size_t>(H) * sizeof(float);
			if (m.head_2b) {
				HeadScreenDraft2bParams hp{};
				hp.V = V;
				hp.K = H;
				[enc setComputePipelineState:pso_head_screen_draft_2b];
				[enc setBuffer:m.out_h
					 offset:static_cast<NSUInteger>(draft_off)
					atIndex:0];
				[enc setBuffer:m.head_codes2 offset:0 atIndex:1];
				[enc setBuffer:m.head_scales2 offset:0 atIndex:2];
				[enc setBuffer:m.logits offset:0 atIndex:3];
				[enc setBytes:&hp length:sizeof(hp) atIndex:4];
				[enc dispatchThreadgroups:MTLSizeMake((V + kHeadScreenBlockRows -
				                                       1u) / kHeadScreenBlockRows,
				                                      nd, 1u)
					threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			} else {
				rc = qreg.encode_matmul(enc, m.out_h, draft_off, nd,
				                        m.own_head ? m.head : *target_head, nil,
				                        dummy_buf, m.logits, mp);
			}
			if (rc == 0 && m.has_selector) {
				rc = qreg.encode_matmul(enc, m.out_h, draft_off, nd, m.sel_proj,
				                        nil, dummy_buf, m.proj_h, mp);
			}
			if (rc == 0) {
				Dflash2SelectorTopkParams tp{};
				tp.V = V;
				tp.K = m.topk;
				[enc setComputePipelineState:pso_d2_topk];
				[enc setBuffer:m.logits offset:0 atIndex:0];
				[enc setBuffer:m.topk_ids offset:0 atIndex:1];
				[enc setBuffer:m.topk_unary offset:0 atIndex:2];
				[enc setBuffer:m.out_tok offset:0 atIndex:3];
				[enc setBytes:&tp length:sizeof(tp) atIndex:4];
				[enc dispatchThreadgroups:MTLSizeMake(nd, 1u, 1u)
					threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
			}
			if (rc == 0 && m.has_selector) {
				Dflash2SelectorGreedyParams gp{};
				gp.anchor_token = static_cast<uint32_t>(anchor_token);
				gp.n_draft = nd;
				gp.K = m.topk;
				gp.R = m.R;
				[enc setComputePipelineState:pso_d2_greedy];
				[enc setBuffer:m.topk_ids offset:0 atIndex:0];
				[enc setBuffer:m.topk_unary offset:0 atIndex:1];
				[enc setBuffer:m.proj_h offset:0 atIndex:2];
				[enc setBuffer:m.pred_cb offset:0 atIndex:3];
				[enc setBuffer:m.succ_cb offset:0 atIndex:4];
				[enc setBuffer:m.out_tok offset:0 atIndex:5];
				[enc setBytes:&gp length:sizeof(gp) atIndex:6];
				[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
					threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
			}
		}

		[enc endEncoding];
		if (rc != 0) {
			(void)sync_all();
			return rc;
		}
		rc = commit_and_wait(cb);
		if (rc != 0)
			return rc;
	}

	m.host_out_tok.assign(nd, 0);
	std::memcpy(m.host_out_tok.data(), [m.out_tok contents],
	            static_cast<size_t>(nd) * sizeof(int32_t));
	if (logits_out != nullptr) {
		const size_t n_floats = static_cast<size_t>(nd) * V;
		logits_out->assign(n_floats, 0.0f);
		std::memcpy(logits_out->data(), [m.logits contents], n_floats * sizeof(float));
	}
	return 0;
}

int SidecarMetalHost::Impl::commit_dflash2_taps(const SidecarTargetBridge &tb,
                                                uint32_t n_accepted_tokens)
{
	if (n_accepted_tokens > tb.tap_stage_rows)
		return -EINVAL;
	const uint32_t n = n_accepted_tokens;
	if (n == 0u) {
		invalidate_tap_stage();
		return 0;
	}
	if (!d2.loaded)
		return -ENOTSUP;

	const uint64_t first_pos = tb.tap_stage_pos;
	if (first_pos != d2_next_pos)
		d2_restart(first_pos);
	const uint32_t skip = (n > d2.kv_cap) ? (n - d2.kv_cap) : 0u;
	int rc = d2_ingest(tb, skip, n - skip, first_pos + skip);
	if (rc != 0) {
		(void)sync_all();
		d2_restart(first_pos);
		return rc;
	}
	d2_next_pos = first_pos + n;
	d2_ring_lo = std::max<uint64_t>(d2_ring_lo,
	                                (d2_next_pos > d2.kv_cap) ? (d2_next_pos - d2.kv_cap) : 0u);
	invalidate_tap_stage();
	return 0;
}

int SidecarMetalHost::Impl::run_dflash2_draft_block(
	const SidecarTargetBridge &tb, int32_t anchor_token, uint32_t pos, uint32_t max_drafts,
	std::vector<int32_t> &out_tokens, std::vector<float> *out_logits, std::string *err)
{
	out_tokens.clear();
	if (out_logits)
		out_logits->clear();
	auto fail = [&](int rc, const char *msg) {
		if (err)
			*err = msg;
		return rc;
	};
	if (!d2.loaded)
		return fail(-ENOTSUP, "no DFlash2 drafter is loaded");
	if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= d2.V)
		return fail(-EINVAL, "anchor_token out of range for DFlash2 vocab_size");
	if (static_cast<uint64_t>(pos) + d2.B > std::numeric_limits<uint32_t>::max())
		return fail(-EINVAL, "DFlash2 draft position exceeds 32-bit range");
	if (max_drafts == 0u)
		return 0;
	if (pos != d2_next_pos)
		d2_restart(pos);

	const uint32_t n_draft = d2.B - 1u;
	const uint32_t n_out = std::min(max_drafts, n_draft);
	int rc = d2_draft_pass(tb, anchor_token, pos, out_logits);
	if (rc != 0)
		return fail(rc, "DFlash2 draft pass failed on the device");
	for (uint32_t i = 0u; i < n_out; i++) {
		if (d2.host_out_tok[i] < 0 || static_cast<uint32_t>(d2.host_out_tok[i]) >= d2.V) {
			if (out_logits)
				out_logits->clear();
			return fail(-ERANGE, "DFlash2 drafter produced non-finite logits");
		}
	}
	out_tokens.assign(d2.host_out_tok.begin(), d2.host_out_tok.begin() + n_out);
	if (out_logits)
		out_logits->resize(static_cast<size_t>(n_out) * d2.V);
	return 0;
}

int SidecarMetalHost::Impl::rollback_dflash2_kv(size_t new_kv_len, std::string *err)
{
	if (!d2.loaded)
		return 0;
	if (new_kv_len > d2_next_pos) {
		if (err)
			*err = "cannot roll the DFlash2 context forward past its committed "
			       "end";
		return -ERANGE;
	}
	if (new_kv_len <= d2_ring_lo)
		d2_restart(new_kv_len);
	else
		d2_next_pos = new_kv_len;
	invalidate_tap_stage();
	return 0;
}

int SidecarMetalHost::Impl::reset_dflash2_state()
{
	d2_restart(0u);
	invalidate_tap_stage();
	return 0;
}

} /* namespace cinder */
