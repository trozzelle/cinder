/*
 * Cinder: backend/hip/sidecar_hip_eagle3_run.cpp
 *
 * EAGLE-3 speculative drafter execution for SidecarHipHost: layer forward
 * steps, target tap commit/fusion, autoregressive draft chain, and KV
 * rollback/reset.
 */

#include "backend/hip/sidecar_hip.h"

#include "backend/hip/hip_runtime.h"
#include "backend/hip/internal/sidecar_hip_internal.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/model_config.h"
#include "fit/head_screen.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cinder
{

using namespace sidecar_hip_detail;

int SidecarHipHost::e3_forward_steps(const TargetView &tv, void *emb_buf, void *hid_buf,
                                     uint32_t n_rows, uint32_t pos_base, uint32_t kv_start,
                                     void *out_buf, bool *kv_written) const
{
	if (kv_written)
		*kv_written = false;
	const HipEagle3 &m = e3_;
	const uint32_t H = m.H;
	const uint32_t I = m.I;
	const float eps = m.cfg.rms_eps;
	int rc = 0;
	if (hid_buf != m.x) {
		rc = memcpy_async(m.x, hid_buf, static_cast<size_t>(n_rows) * H * sizeof(float),
		                  kHipMemcpyDeviceToDevice);
		if (rc != 0)
			return rc;
	}
	for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
		const HipEagle3Layer &el = m.layers[l];
		void *attn_in = nullptr;
		if (l == 0u && el.attn_in_dim == 2u * H) {
			rc = launch(fn_e3_concat_norm_, n_rows, 2u, 256u, 0u, emb_buf, m.x,
			            el.input_ln_w, el.hidden_norm_w, m.cat_in, n_rows, H, eps);
			attn_in = m.cat_in;
		} else {
			rc = launch_rmsnorm(tv, m.x, 0u, el.input_ln_w, m.xn, n_rows, H, eps);
			attn_in = m.xn;
		}
		if (rc == 0)
			rc = launch_matmul(tv, attn_in, n_rows, el.q_proj, el.q_bias, m.q);
		if (rc == 0)
			rc = launch_matmul(tv, attn_in, n_rows, el.k_proj, el.k_bias, m.k);
		if (rc == 0)
			rc = launch_matmul(tv, attn_in, n_rows, el.v_proj, el.v_bias, m.v);
		if (rc == 0) {
			rc = drafter_head_norm_rope(m.q, el.q_norm_w, n_rows, m.n_head, m.head_dim,
			                            eps, pos_base, m.cfg.rope_theta);
		}
		if (rc == 0) {
			rc = drafter_head_norm_rope(m.k, el.k_norm_w, n_rows, m.n_kv, m.head_dim,
			                            eps, pos_base, m.cfg.rope_theta);
		}
		if (rc == 0) {
			const uint32_t kv_total = n_rows * m.kv_dim;
			rc = launch(fn_e3_kv_append_, (kv_total + 255u) / 256u, 1u, 256u, 0u, m.k,
			            m.v, el.k_cache, el.v_cache, n_rows, m.kv_dim, kv_start);
			if (rc == 0 && kv_written)
				*kv_written = true;
		}
		if (rc == 0) {
			rc = launch(fn_e3_causal_gqa_, m.n_head, n_rows, 256u, 0u, m.q, el.k_cache,
			            el.v_cache, m.attn, n_rows, m.n_head, m.n_kv, m.head_dim,
			            kv_start);
		}
		if (rc == 0)
			rc = launch_matmul(tv, m.attn, n_rows, el.o_proj, el.o_bias, m.proj);
		if (rc == 0)
			rc = launch_add_residual(tv, m.x, m.proj, n_rows * H);
		if (rc == 0)
			rc = launch_rmsnorm(tv, m.x, 0u, el.post_ln_w, m.xn, n_rows, H, eps);
		if (rc == 0)
			rc = launch_matmul(tv, m.xn, n_rows, el.gate_proj, nullptr, m.gate);
		if (rc == 0)
			rc = launch_matmul(tv, m.xn, n_rows, el.up_proj, nullptr, m.up);
		if (rc == 0) {
			rc = launch(tv.kernels.swiglu, (n_rows * I + 255u) / 256u, 1u, 256u, 0u,
			            m.gate, m.up, m.gate, n_rows * I);
		}
		if (rc == 0)
			rc = launch_matmul(tv, m.gate, n_rows, el.down_proj, nullptr, m.proj);
		if (rc == 0)
			rc = launch_add_residual(tv, m.x, m.proj, n_rows * H);
	}
	if (rc == 0 && out_buf != nullptr && out_buf != m.x) {
		rc = memcpy_async(out_buf, m.x, static_cast<size_t>(n_rows) * H * sizeof(float),
		                  kHipMemcpyDeviceToDevice);
	}
	return rc;
}

int SidecarHipHost::commit_eagle3_taps(const TargetView &tv, const int32_t *accepted_tokens,
                                       uint32_t n_accepted_tokens)
{
	if (!e3_.loaded)
		return -ENOTSUP;
	if (!accepted_tokens || !tv.bridge.target_cfg || !tv.bridge.tap_stage_view)
		return -EINVAL;
	if (!rt_.ready())
		return -ENODEV;
	if (int brc = rt_.bind_current_thread(); brc != 0)
		return brc;

	for (uint32_t i = 0u; i < n_accepted_tokens; i++) {
		if (accepted_tokens[i] < 0 || static_cast<uint32_t>(accepted_tokens[i]) >= e3_.V)
			return -EINVAL;
	}

	const HipWeight *emb_w =
		e3_.own_embed ? &e3_.embed
			      : static_cast<const HipWeight *>(tv.bridge.embed_tokens_weight);
	if (!emb_w || !emb_w->valid())
		return -EINVAL;

	const uint32_t pos_base = tv.bridge.tap_stage_pos;
	if (static_cast<uint64_t>(pos_base) + n_accepted_tokens >
	    std::numeric_limits<uint32_t>::max()) {
		return -EINVAL;
	}

	const bool restart = (static_cast<uint64_t>(pos_base) != e3_.next_pos);
	const uint32_t base_kv = restart ? 0u : e3_.kv_len;
	const bool had_seed = e3_.has_seed_hidden;
	const bool use_prev = !restart && had_seed && pos_base > 0u;
	const uint64_t next_origin = restart ? static_cast<uint64_t>(pos_base) : e3_.origin;
	const uint32_t n_adv = (use_prev ? 1u : 0u) + (n_accepted_tokens - 1u);
	if (static_cast<uint64_t>(base_kv) + n_adv > e3_.cfg.max_position_embeddings)
		return -ERANGE;

	if (n_adv > 0u) {
		const int cap_rc = ensure_eagle3_kv_cap(base_kv + n_adv);
		if (cap_rc != 0)
			return cap_rc;
	}

	const uint32_t H = e3_.H;
	const size_t row_floats = static_cast<size_t>(e3_.n_taps) * tv.bridge.target_cfg->d_model;
	void *const stage_base = const_cast<void *>(tv.bridge.tap_stage_view);
	bool backed_up_seed = false;
	bool kv_clobbered = false;
	int rc = 0;
	if (had_seed) {
		rc = memcpy_async(e3_.seed_bak, e3_.seed_hidden,
		                  static_cast<size_t>(H) * sizeof(float), kHipMemcpyDeviceToDevice);
		if (rc == 0)
			backed_up_seed = true;
	}

	uint32_t cur_kv = base_kv;
	for (uint32_t off = 0u; rc == 0 && off < n_accepted_tokens; off += kEagle3IngestChunk) {
		const uint32_t cnt = std::min(kEagle3IngestChunk, n_accepted_tokens - off);
		const uint32_t chunk_pos = pos_base + off;
		const bool chunk_use_prev = (off == 0u) ? use_prev : true;
		const uint32_t chunk_adv = (chunk_use_prev ? 1u : 0u) + (cnt - 1u);

		void *taps = ptr_add_bytes(stage_base,
		                           static_cast<size_t>(off) * row_floats * sizeof(float));
		rc = launch_matmul_fp32(tv, taps, cnt, e3_.fc, e3_.fc_b, e3_.ctx_fused);

		if (rc == 0 && chunk_adv > 0u) {
			e3_.host_tok_ids.clear();
			e3_.host_tok_ids.reserve(chunk_adv);
			if (chunk_use_prev)
				e3_.host_tok_ids.push_back(accepted_tokens[off]);
			for (uint32_t i = 0u; i + 1u < cnt; i++)
				e3_.host_tok_ids.push_back(accepted_tokens[off + i + 1u]);

			rc = memcpy_async(e3_.tok_ids, e3_.host_tok_ids.data(),
			                  static_cast<size_t>(chunk_adv) * sizeof(int32_t),
			                  kHipMemcpyHostToDevice);
			if (rc == 0) {
				rc = qreg_.launch_embed(make_quant_launch_ctx(tv, tv.matmul_path),
				                        *emb_w, e3_.tok_ids, e3_.ctx_emb, chunk_adv,
				                        H, -1);
			}
			if (rc == 0 && chunk_use_prev) {
				rc = memcpy_async(e3_.ctx_hid, e3_.seed_hidden,
				                  static_cast<size_t>(H) * sizeof(float),
				                  kHipMemcpyDeviceToDevice);
				if (rc == 0 && cnt > 1u) {
					rc = memcpy_async(
						ptr_add_bytes(e3_.ctx_hid, static_cast<size_t>(H) *
					                                           sizeof(float)),
						e3_.ctx_fused,
						static_cast<size_t>(cnt - 1u) * H * sizeof(float),
						kHipMemcpyDeviceToDevice);
				}
			}
			if (rc == 0) {
				void *hid_src = chunk_use_prev ? e3_.ctx_hid : e3_.ctx_fused;
				const uint32_t adv_pos =
					chunk_use_prev ? (chunk_pos - 1u) : chunk_pos;
				bool kv_written = false;
				rc = e3_forward_steps(tv, e3_.ctx_emb, hid_src, chunk_adv, adv_pos,
				                      cur_kv, nullptr, &kv_written);
				if (restart && e3_.kv_len > 0u && kv_written)
					kv_clobbered = true;
			}
			if (rc == 0)
				cur_kv += chunk_adv;
		}
		if (rc == 0) {
			void *last_fused = ptr_add_bytes(
				e3_.ctx_fused, static_cast<size_t>(cnt - 1u) * H * sizeof(float));
			rc = memcpy_async(e3_.seed_hidden, last_fused,
			                  static_cast<size_t>(H) * sizeof(float),
			                  kHipMemcpyDeviceToDevice);
		}
	}

	const int src = sync();
	if (rc != 0 || src != 0) {
		if (kv_clobbered) {
			e3_.kv_len = 0u;
			e3_.has_seed_hidden = false;
			e3_.origin = 0u;
			e3_.next_pos = 0u;
		} else if (backed_up_seed) {
			(void)memcpy_async(e3_.seed_hidden, e3_.seed_bak,
			                   static_cast<size_t>(H) * sizeof(float),
			                   kHipMemcpyDeviceToDevice);
			(void)sync();
		}
		return (rc != 0) ? rc : src;
	}
	e3_.kv_len = cur_kv;
	e3_.has_seed_hidden = true;
	e3_.origin = next_origin;
	e3_.next_pos = static_cast<uint64_t>(pos_base) + n_accepted_tokens;
	clear_tap_stage_rows();
	return 0;
}

int SidecarHipHost::e3_enqueue_draft_chain(const TargetView &tv, int32_t anchor_token, uint32_t pos,
                                           uint32_t n_steps, std::vector<float> *logits_out)
{
	HipEagle3 &m = e3_;
	const uint32_t H = m.H;
	const uint32_t DV = m.DV;
	const float eps = m.cfg.rms_eps;
	const uint32_t saved_kv = m.kv_len;

	const HipWeight *emb_w =
		m.own_embed ? &m.embed
			    : static_cast<const HipWeight *>(tv.bridge.embed_tokens_weight);
	const HipWeight *head_w =
		m.own_head ? &m.head : static_cast<const HipWeight *>(tv.bridge.lm_head_weight);
	if (!emb_w || !emb_w->valid())
		return -EINVAL;
	if (!m.head_2b && (!head_w || !head_w->valid()))
		return -EINVAL;

	int rc = memcpy_async(m.cur_tok, &anchor_token, sizeof(int32_t), kHipMemcpyHostToDevice);
	if (rc == 0) {
		rc = memcpy_async(m.x, m.seed_hidden, static_cast<size_t>(H) * sizeof(float),
		                  kHipMemcpyDeviceToDevice);
	}
	for (uint32_t s = 0u; rc == 0 && s < n_steps; s++) {
		rc = qreg_.launch_embed(make_quant_launch_ctx(tv, tv.matmul_path), *emb_w,
		                        m.cur_tok, m.ctx_emb, 1u, H, -1);
		if (rc == 0) {
			rc = e3_forward_steps(tv, m.ctx_emb, m.x, 1u, (pos - 1u) + s, saved_kv + s,
			                      nullptr);
		}
		if (rc == 0)
			rc = launch_rmsnorm(tv, m.x, 0u, m.norm_w, m.xn, 1u, H, eps);

		void *step_logits =
			ptr_add_bytes(m.logits_steps, static_cast<size_t>(s) * DV * sizeof(float));
		if (rc == 0 && m.head_2b) {
			rc = launch(tv.kernels.head_screen_draft_2b,
			            (DV + kHeadScreenBlockRows - 1u) / kHeadScreenBlockRows, 1u,
			            128u, 0u, m.xn, m.head_codes2, m.head_scales2, step_logits, DV,
			            H);
		} else if (rc == 0) {
			rc = launch_head_matmul(tv, m.own_head, m.xn, 1u, *head_w, step_logits);
		}
		if (rc == 0) {
			void *out_tok_s =
				ptr_add_bytes(m.out_tok, static_cast<size_t>(s) * sizeof(int32_t));
			rc = launch(fn_e3_argmax_d2t_, 1u, 1u, 256u, 0u, step_logits, m.d2t_dev,
			            out_tok_s, m.cur_tok, DV, m.V);
		}
	}
	if (rc == 0) {
		m.host_out_tok.assign(n_steps, 0);
		rc = memcpy_async(m.host_out_tok.data(), m.out_tok,
		                  static_cast<size_t>(n_steps) * sizeof(int32_t),
		                  kHipMemcpyDeviceToHost);
	}
	if (rc == 0 && logits_out) {
		m.host_logits_dv.assign(static_cast<size_t>(n_steps) * DV, 0.0f);
		rc = memcpy_async(m.host_logits_dv.data(), m.logits_steps,
		                  m.host_logits_dv.size() * sizeof(float), kHipMemcpyDeviceToHost);
	}
	return rc;
}

int SidecarHipHost::run_eagle3_draft_chain(const TargetView &tv, int32_t anchor_token, uint32_t pos,
                                           uint32_t n_steps, std::vector<int32_t> &out_tokens,
                                           std::vector<float> *out_logits, std::string *err)
{
	out_tokens.clear();
	if (out_logits)
		out_logits->clear();
	if (!e3_.loaded)
		return set_err(err, -ENOTSUP, "no EAGLE-3 drafter is loaded");
	if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= e3_.V)
		return set_err(err, -EINVAL, "anchor_token out of range for EAGLE-3 vocab_size");
	if (n_steps == 0u)
		return 0;
	if (pos == 0u)
		return set_err(err, -EINVAL, "EAGLE-3 draft_chain requires pos >= 1");
	if (!e3_.has_seed_hidden) {
		return set_err(err, -EINVAL,
		               "EAGLE-3 has no committed target hidden state to seed draft_chain");
	}
	if (static_cast<uint64_t>(pos) != e3_.next_pos) {
		e3_.kv_len = 0u;
		e3_.has_seed_hidden = false;
		e3_.origin = pos;
		e3_.next_pos = pos;
		return set_err(err, -EINVAL,
		               "EAGLE-3 draft position does not match committed tap context");
	}
	if (static_cast<uint64_t>(pos) + n_steps > std::numeric_limits<uint32_t>::max())
		return set_err(err, -EINVAL, "EAGLE-3 draft position exceeds 32-bit range");
	if (static_cast<uint64_t>(e3_.kv_len) + n_steps > e3_.cfg.max_position_embeddings) {
		return set_err(err, -ERANGE, "EAGLE-3 draft chain exceeds max_position_embeddings");
	}
	if (!rt_.ready())
		return set_err(err, -ENODEV, "SidecarHipHost: runtime is not initialized");
	if (int brc = rt_.bind_current_thread(err); brc != 0)
		return brc;

	int rc = ensure_eagle3_kv_cap(e3_.kv_len + n_steps);
	if (rc != 0)
		return set_err(err, rc, "EAGLE-3: failed to grow KV cache for draft chain");
	rc = ensure_eagle3_draft_cap(n_steps);
	if (rc != 0)
		return set_err(err, rc, "EAGLE-3: failed to grow draft step scratch");

	rc = e3_enqueue_draft_chain(tv, anchor_token, pos, n_steps, out_logits);
	const int src = sync();
	if (rc != 0 || src != 0)
		return set_err(err, (rc != 0) ? rc : src,
		               "EAGLE-3 draft chain failed on the device");

	for (uint32_t i = 0u; i < n_steps; i++) {
		if (e3_.host_out_tok[i] < 0 ||
		    static_cast<uint32_t>(e3_.host_out_tok[i]) >= e3_.V) {
			if (out_logits)
				out_logits->clear();
			return set_err(
				err, -ERANGE,
				"EAGLE-3 drafter produced non-finite or out-of-range logits");
		}
	}

	out_tokens = e3_.host_out_tok;
	if (out_logits) {
		if (e3_.host_d2t.empty()) {
			*out_logits = e3_.host_logits_dv;
		} else {
			const uint32_t DV = e3_.DV;
			const uint32_t V = e3_.V;
			out_logits->assign(static_cast<size_t>(n_steps) * V,
			                   -std::numeric_limits<float>::infinity());
			for (uint32_t s = 0u; s < n_steps; s++) {
				const float *src_row =
					e3_.host_logits_dv.data() + static_cast<size_t>(s) * DV;
				float *dst_row = out_logits->data() + static_cast<size_t>(s) * V;
				for (uint32_t i = 0u; i < DV; i++)
					dst_row[e3_.host_d2t[i]] = src_row[i];
			}
		}
	}
	return 0;
}

int SidecarHipHost::rollback_eagle3_kv(size_t new_kv_len, std::string *err)
{
	if (!e3_.loaded)
		return 0;
	if (new_kv_len > e3_.kv_len)
		return set_err(err, -ERANGE, "cannot roll EAGLE-3 KV cache forward past kv_len");
	if (new_kv_len == 0u) {
		e3_.kv_len = 0u;
		e3_.has_seed_hidden = false;
		e3_.origin = 0u;
		e3_.next_pos = 0u;
	} else if (new_kv_len < e3_.kv_len) {
		e3_.kv_len = static_cast<uint32_t>(new_kv_len);
		e3_.has_seed_hidden = false;
		e3_.next_pos = e3_.origin + new_kv_len;
	}
	return 0;
}

int SidecarHipHost::reset_eagle3_state()
{
	if (e3_.loaded) {
		e3_.kv_len = 0u;
		e3_.has_seed_hidden = false;
		e3_.origin = 0u;
		e3_.next_pos = 0u;
	}
	return 0;
}

} /* namespace cinder */
