/*
 * Cinder: backend/metal/sidecar_metal_eagle3_run.mm
 *
 * EAGLE-3 tap ingest, autoregressive draft chain execution, KV rollback, and
 * state reset for SidecarMetalHost::Impl (-fno-objc-arc, explicit
 * @autoreleasepool).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/sidecar_host.h"
#include "backend/metal/internal/sidecar_metal_internal.h"
#include "backend/metal/metal_runtime.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "backend/metal/sidecar_metal.h"
#include "core/engine_options.h"
#include "formats/eagle3_model.h"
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

void SidecarMetalHost::Impl::e3_encode_head_norm_rope(id<MTLComputeCommandEncoder> enc,
                                                      id<MTLBuffer> x, id<MTLBuffer> norm_w,
                                                      uint32_t n_rows, uint32_t n_heads,
                                                      uint32_t pos0) const
{
	Eagle3HeadNormRopeParams p{};
	p.n_heads = n_heads;
	p.head_dim = e3.head_dim;
	p.eps = e3.cfg.rms_eps;
	p.pos0 = pos0;
	p.rope_theta = e3.cfg.rope_theta;
	p.has_norm = (norm_w != nil) ? 1u : 0u;
	p.rope_neox = e3.cfg.rope_neox ? 1u : 0u;
	[enc setComputePipelineState:pso_e3_head_norm_rope];
	[enc setBuffer:x offset:0 atIndex:0];
	[enc setBuffer:(norm_w != nil ? norm_w : dummy_buf) offset:0 atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];
	[enc dispatchThreadgroups:MTLSizeMake(n_heads, n_rows, 1u)
		threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

int SidecarMetalHost::Impl::e3_encode_forward_steps(id<MTLComputeCommandEncoder> enc,
                                                    id<MTLBuffer> emb_buf, id<MTLBuffer> hid_buf,
                                                    uint32_t n_rows, uint32_t pos_base,
                                                    uint32_t kv_start, id<MTLBuffer> out_buf) const
{
	const sidecar_metal_internal::MetalEagle3 &m = e3;
	const uint32_t H = m.H;
	const uint32_t I = m.I;
	const float eps = m.cfg.rms_eps;
	const MatmulPath mp = matmul_path();
	int rc = 0;

	if (hid_buf != m.x)
		encode_copy_f32(enc, hid_buf, m.x, n_rows * H);

	for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
		const sidecar_metal_internal::MetalEagle3Layer &el = m.layers[l];
		id<MTLBuffer> attn_in = nil;
		if (l == 0u && el.attn_in_dim == 2u * H) {
			Eagle3ConcatNormParams cp{};
			cp.n_rows = n_rows;
			cp.H = H;
			cp.eps = eps;
			cp.has_input_ln_w = (el.input_ln_w != nil) ? 1u : 0u;
			cp.has_hidden_norm_w = (el.hidden_norm_w != nil) ? 1u : 0u;
			[enc setComputePipelineState:pso_e3_concat_norm];
			[enc setBuffer:emb_buf offset:0 atIndex:0];
			[enc setBuffer:m.x offset:0 atIndex:1];
			[enc setBuffer:(el.input_ln_w != nil ? el.input_ln_w : dummy_buf)
				 offset:0
				atIndex:2];
			[enc setBuffer:(el.hidden_norm_w != nil ? el.hidden_norm_w : dummy_buf)
				 offset:0
				atIndex:3];
			[enc setBuffer:m.cat_in offset:0 atIndex:4];
			[enc setBytes:&cp length:sizeof(cp) atIndex:5];
			[enc dispatchThreadgroups:MTLSizeMake(n_rows, 2u, 1u)
				threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
			attn_in = m.cat_in;
		} else {
			encode_rmsnorm(enc, m.x, 0u, el.input_ln_w, m.xn, n_rows, H, eps);
			attn_in = m.xn;
		}

		rc = qreg.encode_matmul(enc, attn_in, 0u, n_rows, el.q_proj, el.q_bias, dummy_buf,
		                        m.q, mp);
		if (rc == 0) {
			rc = qreg.encode_matmul(enc, attn_in, 0u, n_rows, el.k_proj, el.k_bias,
			                        dummy_buf, m.k, mp);
		}
		if (rc == 0) {
			rc = qreg.encode_matmul(enc, attn_in, 0u, n_rows, el.v_proj, el.v_bias,
			                        dummy_buf, m.v, mp);
		}
		if (rc != 0)
			break;

		e3_encode_head_norm_rope(enc, m.q, el.q_norm_w, n_rows, m.n_head, pos_base);
		e3_encode_head_norm_rope(enc, m.k, el.k_norm_w, n_rows, m.n_kv, pos_base);

		{
			Eagle3KvAppendParams kp{};
			kp.n_rows = n_rows;
			kp.kv_dim = m.kv_dim;
			kp.kv_start = kv_start;
			[enc setComputePipelineState:pso_e3_kv_append];
			[enc setBuffer:m.k offset:0 atIndex:0];
			[enc setBuffer:m.v offset:0 atIndex:1];
			[enc setBuffer:el.k_cache offset:0 atIndex:2];
			[enc setBuffer:el.v_cache offset:0 atIndex:3];
			[enc setBytes:&kp length:sizeof(kp) atIndex:4];
			dispatch_1d(enc, pso_e3_kv_append, n_rows * m.kv_dim);
		}
		{
			Eagle3CausalGqaParams gp{};
			gp.n_rows = n_rows;
			gp.n_head = m.n_head;
			gp.n_kv = m.n_kv;
			gp.head_dim = m.head_dim;
			gp.kv_start = kv_start;
			[enc setComputePipelineState:pso_e3_causal_gqa];
			[enc setBuffer:m.q offset:0 atIndex:0];
			[enc setBuffer:el.k_cache offset:0 atIndex:1];
			[enc setBuffer:el.v_cache offset:0 atIndex:2];
			[enc setBuffer:m.attn offset:0 atIndex:3];
			[enc setBytes:&gp length:sizeof(gp) atIndex:4];
			[enc dispatchThreadgroups:MTLSizeMake(m.n_head, n_rows, 1u)
				threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
		}

		rc = qreg.encode_matmul(enc, m.attn, 0u, n_rows, el.o_proj, el.o_bias, dummy_buf,
		                        m.proj, mp);
		if (rc != 0)
			break;
		encode_add_residual(enc, m.x, m.proj, n_rows * H);
		encode_rmsnorm(enc, m.x, 0u, el.post_ln_w, m.xn, n_rows, H, eps);

		rc = qreg.encode_matmul(enc, m.xn, 0u, n_rows, el.gate_proj, nil, dummy_buf, m.gate,
		                        mp);
		if (rc == 0) {
			rc = qreg.encode_matmul(enc, m.xn, 0u, n_rows, el.up_proj, nil, dummy_buf,
			                        m.up, mp);
		}
		if (rc != 0)
			break;
		{
			ElemParams ep{n_rows * I};
			[enc setComputePipelineState:pso_swiglu];
			[enc setBuffer:m.gate offset:0 atIndex:0];
			[enc setBuffer:m.up offset:0 atIndex:1];
			[enc setBuffer:m.gate offset:0 atIndex:2];
			[enc setBytes:&ep length:sizeof(ep) atIndex:3];
			dispatch_1d(enc, pso_swiglu, n_rows * I);
		}
		rc = qreg.encode_matmul(enc, m.gate, 0u, n_rows, el.down_proj, nil, dummy_buf,
		                        m.proj, mp);
		if (rc != 0)
			break;
		encode_add_residual(enc, m.x, m.proj, n_rows * H);
	}

	if (rc == 0 && out_buf != nil && out_buf != m.x)
		encode_copy_f32(enc, m.x, out_buf, n_rows * H);
	return rc;
}

int SidecarMetalHost::Impl::e3_draft_pass(const SidecarTargetBridge &tb, int32_t anchor_token,
                                          uint32_t pos, uint32_t n_steps, bool want_logits)
{
	if (!runtime_matches_built()) {
		invalidate_stale_runtime();
		return -ENODEV;
	}
	sidecar_metal_internal::MetalEagle3 &m = e3;
	const MetalWeight *target_emb = static_cast<const MetalWeight *>(tb.embed_tokens_weight);
	const MetalWeight *target_head = static_cast<const MetalWeight *>(tb.lm_head_weight);
	if (!m.own_embed && !sidecar_metal_internal::valid_borrowed_embed(target_emb, m.H, m.V))
		return -EINVAL;
	if (!m.own_head && !sidecar_metal_internal::valid_borrowed_head(target_head, m.H, m.V))
		return -EINVAL;

	const uint32_t H = m.H;
	const uint32_t DV = m.DV;
	const float eps = m.cfg.rms_eps;
	const uint32_t saved_kv = m.kv_len;
	const MatmulPath mp = matmul_path();
	int rc = 0;

	@autoreleasepool {
		id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
		if (cb == nil)
			return -ENOMEM;
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		encode_copy_f32(enc, m.seed_hidden, m.x, H);

		const MetalWeight &emb_w = m.own_embed ? m.embed : *target_emb;
		const MetalWeight &head_w = m.own_head ? m.head : *target_head;

		for (uint32_t s = 0u; rc == 0 && s < n_steps; s++) {
			if (s == 0u) {
				rc = qreg.encode_embed(enc, emb_w, &anchor_token, nil, m.ctx_emb,
				                       1u, H);
			} else {
				rc = qreg.encode_embed(enc, emb_w, nullptr, m.cur_tok, m.ctx_emb,
				                       1u, H);
			}
			if (rc == 0) {
				rc = e3_encode_forward_steps(enc, m.ctx_emb, m.x, 1u,
				                             (pos - 1u) + s, saved_kv + s, nil);
			}
			if (rc == 0)
				encode_rmsnorm(enc, m.x, 0u, m.norm_w, m.xn, 1u, H, eps);
			if (rc == 0) {
				rc = qreg.encode_matmul(enc, m.xn, 0u, 1u, head_w, nil, dummy_buf,
				                        m.logits_step, mp);
			}
			if (rc == 0) {
				Eagle3ArgmaxD2tParams ap{};
				ap.draft_vocab_size = DV;
				ap.vocab_size = m.V;
				ap.has_d2t = (m.d2t_dev != nil) ? 1u : 0u;
				ap.step_idx = s;
				ap.copy_logits = want_logits ? 1u : 0u;
				[enc setComputePipelineState:pso_e3_argmax_d2t];
				[enc setBuffer:m.logits_step offset:0 atIndex:0];
				[enc setBuffer:(m.d2t_dev != nil ? m.d2t_dev : dummy_buf)
					 offset:0
					atIndex:1];
				[enc setBuffer:m.out_tok offset:0 atIndex:2];
				[enc setBuffer:m.cur_tok offset:0 atIndex:3];
				[enc setBuffer:(want_logits ? m.logits_steps : dummy_buf)
					 offset:0
					atIndex:4];
				[enc setBytes:&ap length:sizeof(ap) atIndex:5];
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

	m.host_out_tok.assign(n_steps, 0);
	std::memcpy(m.host_out_tok.data(), [m.out_tok contents],
	            static_cast<size_t>(n_steps) * sizeof(int32_t));
	if (want_logits) {
		m.host_logits_dv.assign(static_cast<size_t>(n_steps) * DV, 0.0f);
		std::memcpy(m.host_logits_dv.data(), [m.logits_steps contents],
		            m.host_logits_dv.size() * sizeof(float));
	}
	return 0;
}

int SidecarMetalHost::Impl::commit_eagle3_taps(const SidecarTargetBridge &tb,
                                               const int32_t *accepted_tokens,
                                               uint32_t n_accepted_tokens)
{
	if (!runtime_matches_built()) {
		invalidate_stale_runtime();
		return -ENODEV;
	}
	if (n_accepted_tokens > tb.tap_stage_rows)
		return -EINVAL;
	if (n_accepted_tokens == 0u) {
		invalidate_tap_stage();
		return 0;
	}
	if (!e3.loaded)
		return -ENOTSUP;
	if (!accepted_tokens)
		return -EINVAL;

	id<MTLBuffer> tap_stage_buf = nil;
	size_t row_floats = 0u;
	int rc = sidecar_metal_internal::validate_tap_stage(
		tb, e3.n_taps, e3.cfg.target_hidden_size, 0u, n_accepted_tokens, tap_stage_buf,
		row_floats);
	if (rc != 0)
		return rc;

	const MetalWeight *target_emb = static_cast<const MetalWeight *>(tb.embed_tokens_weight);
	if (!e3.own_embed && !sidecar_metal_internal::valid_borrowed_embed(target_emb, e3.H, e3.V))
		return -EINVAL;

	for (uint32_t i = 0u; i < n_accepted_tokens; i++) {
		if (accepted_tokens[i] < 0 || static_cast<uint32_t>(accepted_tokens[i]) >= e3.V)
			return -EINVAL;
	}

	const uint32_t pos_base = tb.tap_stage_pos;
	if (static_cast<uint64_t>(pos_base) + n_accepted_tokens >
	    std::numeric_limits<uint32_t>::max())
		return -EINVAL;

	const bool restart = (static_cast<uint64_t>(pos_base) != e3.next_pos);
	const uint32_t base_kv = restart ? 0u : e3.kv_len;
	const bool had_seed = restart ? false : e3.has_seed_hidden;
	const uint64_t next_origin = restart ? static_cast<uint64_t>(pos_base) : e3.origin;
	const bool use_prev = had_seed && pos_base > 0u;
	const uint32_t n_adv = (use_prev ? 1u : 0u) + (n_accepted_tokens - 1u);
	if (static_cast<uint64_t>(base_kv) + n_adv > e3.cfg.max_position_embeddings)
		return -ERANGE;

	if (n_adv > 0u) {
		const int cap_rc = ensure_e3_kv_cap(base_kv + n_adv);
		if (cap_rc != 0)
			return cap_rc;
	}

	sidecar_metal_internal::MetalEagle3 &m = e3;
	const uint32_t H = m.H;
	const bool bak_seed = m.has_seed_hidden;
	uint32_t cur_kv = base_kv;

	@autoreleasepool {
		id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
		if (cb == nil)
			return -ENOMEM;
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		if (bak_seed)
			encode_copy_f32(enc, m.seed_hidden, m.seed_bak, H);

		for (uint32_t off = 0u; rc == 0 && off < n_accepted_tokens;
		     off += sidecar_metal_internal::kEagle3IngestChunk) {
			const uint32_t cnt = std::min(sidecar_metal_internal::kEagle3IngestChunk,
			                              n_accepted_tokens - off);
			const uint32_t chunk_pos = pos_base + off;
			const bool chunk_use_prev = (off == 0u) ? use_prev : true;
			const uint32_t chunk_adv = (chunk_use_prev ? 1u : 0u) + (cnt - 1u);
			const size_t taps_bytes =
				static_cast<size_t>(off) * row_floats * sizeof(float);

			/* Raw target residuals can exceed FP16 range: fc stays on the FP32 scalar kernel. */
			rc = qreg.encode_matmul(enc, tap_stage_buf, taps_bytes, cnt, m.fc, m.fc_b,
			                        dummy_buf, m.ctx_fused, MatmulPath::Scalar);

			if (rc == 0 && chunk_adv > 0u) {
				m.host_tok_ids.clear();
				m.host_tok_ids.reserve(chunk_adv);
				if (chunk_use_prev)
					m.host_tok_ids.push_back(accepted_tokens[off]);
				for (uint32_t i = 0u; i + 1u < cnt; i++)
					m.host_tok_ids.push_back(accepted_tokens[off + i + 1u]);

				rc = qreg.encode_embed(enc, m.own_embed ? m.embed : *target_emb,
				                       m.host_tok_ids.data(), nil, m.ctx_emb,
				                       chunk_adv, H);
				if (rc == 0 && chunk_use_prev) {
					encode_copy_f32(enc, m.seed_hidden, m.ctx_hid, H);
					if (cnt > 1u) {
						encode_copy_f32(enc, m.ctx_fused, m.ctx_hid,
						                (cnt - 1u) * H, 0u,
						                static_cast<NSUInteger>(H) *
						                        sizeof(float));
					}
				}
				if (rc == 0) {
					id<MTLBuffer> hid_src =
						chunk_use_prev ? m.ctx_hid : m.ctx_fused;
					const uint32_t adv_pos =
						chunk_use_prev ? (chunk_pos - 1u) : chunk_pos;
					rc = e3_encode_forward_steps(enc, m.ctx_emb, hid_src,
					                             chunk_adv, adv_pos, cur_kv,
					                             nil);
				}
				if (rc == 0)
					cur_kv += chunk_adv;
			}
			if (rc == 0) {
				encode_copy_f32(
					enc, m.ctx_fused, m.seed_hidden, H,
					static_cast<NSUInteger>(cnt - 1u) * H * sizeof(float), 0u);
			}
		}

		[enc endEncoding];
		if (rc != 0) {
			(void)sync_all();
			return rc;
		}
		const int src = commit_and_wait(cb);
		if (src != 0) {
			if (bak_seed) {
				std::memcpy([m.seed_hidden contents], [m.seed_bak contents],
				            static_cast<size_t>(H) * sizeof(float));
			}
			return src;
		}
	}

	m.kv_len = cur_kv;
	m.has_seed_hidden = true;
	m.origin = next_origin;
	m.next_pos = static_cast<uint64_t>(pos_base) + n_accepted_tokens;
	invalidate_tap_stage();
	return 0;
}

int SidecarMetalHost::Impl::run_eagle3_draft_chain(const SidecarTargetBridge &tb,
                                                   int32_t anchor_token, uint32_t pos,
                                                   uint32_t n_steps,
                                                   std::vector<int32_t> &out_tokens,
                                                   std::vector<float> *out_logits, std::string *err)
{
	out_tokens.clear();
	if (out_logits)
		out_logits->clear();
	auto fail = [&](int rc, const char *msg) {
		if (err)
			*err = msg;
		return rc;
	};
	if (!e3.loaded)
		return fail(-ENOTSUP, "no EAGLE-3 drafter is loaded");
	if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= e3.V)
		return fail(-EINVAL, "anchor_token out of range for EAGLE-3 vocab_size");
	if (n_steps == 0u)
		return 0;
	if (pos == 0u)
		return fail(-EINVAL, "EAGLE-3 draft_chain requires pos >= 1");
	if (!e3.has_seed_hidden)
		return fail(-EINVAL,
		            "EAGLE-3 has no committed target hidden state to seed draft_chain");
	if (static_cast<uint64_t>(pos) != e3.next_pos) {
		e3.kv_len = 0u;
		e3.has_seed_hidden = false;
		e3.origin = pos;
		e3.next_pos = pos;
		return fail(-EINVAL, "EAGLE-3 draft position does not match committed tap context");
	}
	if (static_cast<uint64_t>(pos) + n_steps > std::numeric_limits<uint32_t>::max())
		return fail(-EINVAL, "EAGLE-3 draft position exceeds 32-bit range");
	if (static_cast<uint64_t>(e3.kv_len) + n_steps > e3.cfg.max_position_embeddings)
		return fail(-ERANGE, "EAGLE-3 draft chain exceeds max_position_embeddings");
	if (!runtime_matches_built()) {
		invalidate_stale_runtime();
		return fail(-ENODEV, "Metal backend is not initialized");
	}

	int rc = ensure_e3_kv_cap(e3.kv_len + n_steps);
	if (rc != 0)
		return fail(rc, "EAGLE-3: failed to grow KV cache for draft chain");
	rc = ensure_e3_draft_cap(n_steps);
	if (rc != 0)
		return fail(rc, "EAGLE-3: failed to grow draft step scratch");

	rc = e3_draft_pass(tb, anchor_token, pos, n_steps, out_logits != nullptr);
	if (rc != 0)
		return fail(rc, "EAGLE-3 draft chain failed on the device");

	for (uint32_t i = 0u; i < n_steps; i++) {
		if (e3.host_out_tok[i] < 0 || static_cast<uint32_t>(e3.host_out_tok[i]) >= e3.V) {
			if (out_logits)
				out_logits->clear();
			return fail(-ERANGE, "EAGLE-3 drafter produced non-finite or "
			                     "out-of-range logits");
		}
	}

	out_tokens = e3.host_out_tok;
	if (out_logits) {
		if (e3.host_d2t.empty()) {
			*out_logits = e3.host_logits_dv;
		} else {
			const uint32_t DV = e3.DV;
			const uint32_t V = e3.V;
			out_logits->assign(static_cast<size_t>(n_steps) * V,
			                   -std::numeric_limits<float>::infinity());
			for (uint32_t s = 0u; s < n_steps; s++) {
				const float *src_row =
					e3.host_logits_dv.data() + static_cast<size_t>(s) * DV;
				float *dst_row = out_logits->data() + static_cast<size_t>(s) * V;
				for (uint32_t i = 0u; i < DV; i++)
					dst_row[e3.host_d2t[i]] = src_row[i];
			}
		}
	}
	return 0;
}

int SidecarMetalHost::Impl::rollback_eagle3_kv(size_t new_kv_len, std::string *err)
{
	invalidate_tap_stage();
	if (!e3.loaded)
		return 0;
	if (new_kv_len > e3.kv_len) {
		if (err)
			*err = "cannot roll EAGLE-3 KV cache forward past kv_len";
		return -ERANGE;
	}
	const uint32_t old_kv_len = e3.kv_len;
	if (new_kv_len < old_kv_len)
		e3.has_seed_hidden = false;
	e3.kv_len = static_cast<uint32_t>(new_kv_len);
	if (new_kv_len == 0u) {
		e3.has_seed_hidden = false;
		e3.origin = 0u;
		e3.next_pos = 0u;
	} else if (new_kv_len < old_kv_len) {
		e3.next_pos = e3.origin + new_kv_len;
	}
	return 0;
}

int SidecarMetalHost::Impl::reset_eagle3_state()
{
	invalidate_tap_stage();
	if (e3.loaded) {
		e3.kv_len = 0u;
		e3.has_seed_hidden = false;
		e3.origin = 0u;
		e3.next_pos = 0u;
	}
	return 0;
}

} /* namespace cinder */
