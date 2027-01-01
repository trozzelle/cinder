/*
 * Cinder: backend/hip/sidecar_hip_dflash2.cpp
 *
 * DFlash2 parallel block-diffusion speculative drafter implementation
 * for SidecarHipHost: checkpoint validation/upload, tap ingestion,
 * sliding-window GQA/conv drafting, and KV rollback/reset.
 */

#include "backend/hip/sidecar_hip.h"

#include "backend/hip/hip_runtime.h"
#include "backend/hip/internal/sidecar_hip_internal.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/model_config.h"
#include "fit/head_screen.h"
#include "formats/dflash2_model.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{

using namespace sidecar_hip_detail;

void SidecarHipHost::d2_restart(uint64_t at)
{
	d2_ring_lo_ = at;
	d2_next_pos_ = at;
}

void SidecarHipHost::release_dflash2(HipDflash2 &m)
{
	if (!m.allocs.empty() && rt_.ready()) {
		if (sync() != 0)
			(void)rt_.sync_stream();
	}
	for (void *&p : m.allocs)
		free_dev(p);
	m = HipDflash2{};
}

int SidecarHipHost::build_dflash2(const TargetView &tv, const DFlash2ModelStore &store,
                                  HipDflash2 &m, std::string *err) const
{
	if (!tv.bridge.target_cfg)
		return set_err(err, -EINVAL, "DFlash2: target config is unavailable");
	const ModelConfig &tcfg = *tv.bridge.target_cfg;
	const DFlash2Config &c = store.config();
	const DFlash2Weights &w = store.weights();

	const uint32_t V = tcfg.vocab_size;
	const uint32_t H = c.hidden_size;
	const uint32_t n_taps = static_cast<uint32_t>(c.target_layer_ids.size());
	if (V == 0u || H == 0u || c.intermediate_size == 0u || c.num_hidden_layers == 0u ||
	    c.num_attn_heads == 0u || c.num_kv_heads == 0u ||
	    (c.num_attn_heads % c.num_kv_heads) != 0u || c.head_dim == 0u ||
	    (c.head_dim & 1u) != 0u || c.head_dim > kDflash2MaxHeadDim || c.sliding_window == 0u ||
	    c.block_size < 2u || c.block_size > kDflash2MaxBlock || n_taps == 0u ||
	    c.mask_token_id < 0 || static_cast<uint32_t>(c.mask_token_id) >= V ||
	    !std::isfinite(c.rms_eps) || c.rms_eps <= 0.0f || !std::isfinite(c.rope_theta) ||
	    c.rope_theta <= 0.0f) {
		return set_err(err, -EINVAL,
		               "DFlash2 config is invalid or outside the HIP drafter limits");
	}
	if (static_cast<uint64_t>(c.sliding_window) + c.block_size > kDflash2MaxKeys) {
		return set_err(
			err, -ENOTSUP,
			"DFlash2 sliding_window + block_size exceeds the HIP attention limit (" +
				std::to_string(kDflash2MaxKeys) + ")");
	}
	if (w.target_hidden_size != tcfg.d_model) {
		return set_err(err, -EINVAL,
		               "DFlash2 target_hidden_size " +
		                       std::to_string(w.target_hidden_size) +
		                       " != target d_model " + std::to_string(tcfg.d_model));
	}
	for (uint32_t id : c.target_layer_ids) {
		if (id < tv.bridge.layer_start || id >= tv.bridge.layer_end) {
			return set_err(err, -EINVAL,
			               "DFlash2 target layer " + std::to_string(id) +
			                       " is not an owned trunk layer [" +
			                       std::to_string(tv.bridge.layer_start) + ", " +
			                       std::to_string(tv.bridge.layer_end) + ")");
		}
	}
	if (bridge_.validate_tap_layers) {
		std::string why;
		if (bridge_.validate_tap_layers(bridge_.ctx, c.target_layer_ids, &why) != 0)
			return set_err(err, -ENOTSUP, "DFlash2 target_layer_ids: " + why);
	}
	if (c.vocab_size != 0u && c.vocab_size != V) {
		return set_err(err, -EINVAL,
		               "DFlash2 vocab_size " + std::to_string(c.vocab_size) +
		                       " != target vocab_size " + std::to_string(V));
	}
	const uint64_t q_dim64 = static_cast<uint64_t>(c.num_attn_heads) * c.head_dim;
	const uint64_t kv_dim64 = static_cast<uint64_t>(c.num_kv_heads) * c.head_dim;
	const uint64_t fc_in64 = static_cast<uint64_t>(n_taps) * w.target_hidden_size;
	const uint64_t lim = std::numeric_limits<uint32_t>::max();
	if (q_dim64 > lim || kv_dim64 > lim || fc_in64 > lim ||
	    static_cast<uint64_t>(V) * H > lim * 8ull) {
		return set_err(err, -EINVAL, "DFlash2 dimensions overflow 32-bit kernel indexing");
	}
	if (w.layers.size() != c.num_hidden_layers)
		return set_err(err, -EINVAL, "DFlash2 layer count does not match its weights");

	bool any_conv = false;
	for (const DFlash2LayerWeights &lw : w.layers) {
		if (lw.attn_conv_kernel_proj_w.empty() != lw.attn_conv_base_kernel.empty() ||
		    lw.mlp_conv_kernel_proj_w.empty() != lw.mlp_conv_base_kernel.empty()) {
			return set_err(err, -EINVAL,
			               "DFlash2 conv base_kernel and kernel_projection must come "
			               "as a pair");
		}
		any_conv = any_conv || !lw.attn_conv_kernel_proj_w.empty() ||
		           !lw.mlp_conv_kernel_proj_w.empty();
	}
	uint32_t conv_rows = 0u;
	if (any_conv) {
		const uint64_t rows64 = 2ull * c.conv_kernel_size * c.conv_groups();
		if (c.conv_kernel_size == 0u || c.conv_kernel_size > c.block_size ||
		    c.conv_group_size == 0u || rows64 > lim) {
			return set_err(
				err, -EINVAL,
				"DFlash2 conv_kernel_size / conv_group_size is invalid or outside "
				"the HIP drafter limits");
		}
		conv_rows = static_cast<uint32_t>(rows64);
	}

	uint32_t sel_vocab = 0u;
	if (w.has_selector) {
		const size_t cb = w.selector.predecessor_codebook.size();
		if (c.selector_rank == 0u || c.selector_top_k == 0u ||
		    c.selector_top_k > kDflash2MaxTopK || cb == 0u ||
		    cb != w.selector.successor_codebook.size() || (cb % c.selector_rank) != 0u ||
		    w.selector.hidden_projection_w.size() !=
		            static_cast<size_t>(c.selector_rank) * H) {
			return set_err(
				err, -EINVAL,
				"DFlash2 selector is invalid or outside the HIP drafter limits");
		}
		sel_vocab = static_cast<uint32_t>(cb / c.selector_rank);
		if (sel_vocab < V)
			return set_err(err, -EINVAL,
			               "DFlash2 selector codebook is smaller than the vocabulary");
	}

	const HipWeight *target_embed =
		static_cast<const HipWeight *>(tv.bridge.embed_tokens_weight);
	const HipWeight *target_head = static_cast<const HipWeight *>(tv.bridge.lm_head_weight);
	const bool same_width = (H == tcfg.d_model);
	const bool own_embed = !w.embed_tokens_w.empty();
	const bool own_head = !w.lm_head_w.empty();
	if (!own_embed) {
		if (!(same_width && target_embed && target_embed->valid() &&
		      target_embed->K == H)) {
			return set_err(err, -EINVAL,
			               "DFlash2 checkpoint has no embed_tokens and no target "
			               "embedding of its width");
		}
		if (!qreg_.supports_embed(*target_embed)) {
			return set_err(err, -ENOTSUP,
			               "DFlash2: target embed_tokens format does not support HIP "
			               "embedding lookup");
		}
	}
	if (!own_head && !(same_width && target_head && target_head->valid() &&
	                   target_head->K == H && target_head->R == V)) {
		return set_err(
			err, -EINVAL,
			"DFlash2 checkpoint has no lm_head and no target lm_head of its width");
	}
	if ((own_embed && w.embed_tokens_w.size() != static_cast<size_t>(V) * H) ||
	    (own_head && w.lm_head_w.size() != static_cast<size_t>(V) * H)) {
		return set_err(err, -EINVAL, "DFlash2 embed_tokens / lm_head size mismatch");
	}

	m.cfg = c;
	m.cfg.target_hidden_size = w.target_hidden_size;
	m.cfg.vocab_size = V;
	m.H = H;
	m.I = c.intermediate_size;
	m.n_head = c.num_attn_heads;
	m.n_kv = c.num_kv_heads;
	m.head_dim = c.head_dim;
	m.q_dim = static_cast<uint32_t>(q_dim64);
	m.kv_dim = static_cast<uint32_t>(kv_dim64);
	m.B = c.block_size;
	m.V = V;
	m.kv_cap = c.sliding_window + std::max(c.block_size, 32u);
	m.n_taps = n_taps;
	m.R = w.has_selector ? c.selector_rank : 0u;
	m.topk = w.has_selector ? c.selector_top_k : 1u;
	m.ks = any_conv ? c.conv_kernel_size : 0u;
	m.group_size = c.conv_group_size;
	m.has_selector = w.has_selector;
	m.own_embed = own_embed;
	m.own_head = own_head;

	int rc = drafter_upload_f16_matrix(m.allocs, w.fc_w, static_cast<uint32_t>(fc_in64), H,
	                                   m.fc);
	if (rc == 0)
		rc = drafter_upload_f32(m.allocs, w.fc_b, H, m.fc_b);
	if (rc == 0)
		rc = drafter_upload_f32(m.allocs, w.hidden_norm_w, H, m.hidden_norm_w);
	if (rc == 0)
		rc = drafter_upload_f32(m.allocs, w.norm_w, H, m.norm_w);
	if (rc != 0)
		return set_err(err, rc, "DFlash2: uploading fc / norm weights failed");

	const size_t ring_bytes = static_cast<size_t>(m.kv_cap) * m.kv_dim * sizeof(float);
	m.layers.resize(c.num_hidden_layers);
	for (uint32_t l = 0u; l < c.num_hidden_layers && rc == 0; l++) {
		const DFlash2LayerWeights &lw = w.layers[l];
		HipDflash2Layer &dl = m.layers[l];
		rc = drafter_upload_f32(m.allocs, lw.input_layernorm_w, H, dl.input_ln_w);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.post_attention_layernorm_w, H,
			                        dl.post_ln_w);
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.q_proj_w, H, m.q_dim,
			                               dl.q_proj);
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.k_proj_w, H, m.kv_dim,
			                               dl.k_proj);
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.v_proj_w, H, m.kv_dim,
			                               dl.v_proj);
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.o_proj_w, m.q_dim, H,
			                               dl.o_proj);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.q_bias, m.q_dim, dl.q_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.k_bias, m.kv_dim, dl.k_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.v_bias, m.kv_dim, dl.v_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.o_bias, H, dl.o_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.q_norm_w, m.head_dim, dl.q_norm_w);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.k_norm_w, m.head_dim, dl.k_norm_w);
		if (rc == 0 && !lw.attn_conv_kernel_proj_w.empty()) {
			rc = drafter_upload_f16_matrix(m.allocs, lw.attn_conv_kernel_proj_w, H,
			                               conv_rows, dl.attn_conv_proj);
			if (rc == 0) {
				rc = drafter_upload_f32(m.allocs, lw.attn_conv_base_kernel,
				                        static_cast<size_t>(2u) *
				                                c.conv_kernel_size * H,
				                        dl.attn_conv_base);
			}
		}
		if (rc == 0 && !lw.mlp_conv_kernel_proj_w.empty()) {
			rc = drafter_upload_f16_matrix(m.allocs, lw.mlp_conv_kernel_proj_w, H,
			                               conv_rows, dl.mlp_conv_proj);
			if (rc == 0) {
				rc = drafter_upload_f32(m.allocs, lw.mlp_conv_base_kernel,
				                        static_cast<size_t>(2u) *
				                                c.conv_kernel_size * H,
				                        dl.mlp_conv_base);
			}
		}
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.gate_proj_w, H, m.I,
			                               dl.gate_proj);
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.up_proj_w, H, m.I, dl.up_proj);
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.down_proj_w, m.I, H,
			                               dl.down_proj);
		if (rc == 0) {
			dl.ring_k = drafter_alloc(m.allocs, ring_bytes);
			dl.ring_v = drafter_alloc(m.allocs, ring_bytes);
			if (!dl.ring_k || !dl.ring_v)
				rc = -ENOMEM;
		}
	}
	if (rc != 0) {
		return set_err(err, rc,
		               "DFlash2: uploading the layer weights failed (device memory?)");
	}

	if (w.has_selector) {
		rc = drafter_upload_f16_matrix(m.allocs, w.selector.hidden_projection_w, H, m.R,
		                               m.sel_proj);
		if (rc == 0) {
			rc = drafter_upload_f16_buf(m.allocs,
			                            w.selector.predecessor_codebook.data(),
			                            sel_vocab, m.R, m.pred_cb);
		}
		if (rc == 0) {
			rc = drafter_upload_f16_buf(m.allocs, w.selector.successor_codebook.data(),
			                            sel_vocab, m.R, m.succ_cb);
		}
		if (rc != 0)
			return set_err(err, rc, "DFlash2: uploading the selector failed");
	}
	if (own_embed) {
		rc = drafter_upload_f16_matrix(m.allocs, w.embed_tokens_w, H, V, m.embed);
		if (rc != 0)
			return set_err(err, rc, "DFlash2: uploading embed_tokens failed");
		if (!qreg_.supports_embed(m.embed)) {
			return set_err(err, -ENOTSUP,
			               "DFlash2: embed_tokens format does not support HIP "
			               "embedding lookup");
		}
	}
	if (own_head) {
		rc = drafter_build_head(tv, m.allocs, w.lm_head_w, V, H, m.head, m.head_codes2,
		                        m.head_scales2, m.head_2b);
		if (rc != 0)
			return set_err(err, rc, "DFlash2: uploading lm_head failed");
	}

	const size_t B = m.B;
	const size_t nd = static_cast<size_t>(m.B) - 1u;
	struct Scratch {
		void **slot;
		size_t bytes;
	};
	const size_t fsz = sizeof(float);
	const Scratch scratch[] = {
		{&m.x, B * H * fsz},
		{&m.xn, B * H * fsz},
		{&m.xc, B * H * fsz},
		{&m.proj, B * H * fsz},
		{&m.conv, B * H * fsz},
		{&m.out_h, B * H * fsz},
		{&m.q, B * m.q_dim * fsz},
		{&m.attn, B * m.q_dim * fsz},
		{&m.k, B * m.kv_dim * fsz},
		{&m.v, B * m.kv_dim * fsz},
		{&m.craw, B * std::max<size_t>(conv_rows, 1u) * fsz},
		{&m.gate, B * m.I * fsz},
		{&m.up, B * m.I * fsz},
		{&m.logits, nd * V * fsz},
		{&m.proj_h, nd * std::max<size_t>(m.R, 1u) * fsz},
		{&m.topk_ids, nd * m.topk * sizeof(int32_t)},
		{&m.topk_unary, nd * m.topk * fsz},
		{&m.out_tok, B * sizeof(int32_t)},
		{&m.tok_ids, B * sizeof(int32_t)},
		{&m.ctx_raw, static_cast<size_t>(kDflash2IngestChunk) * H * fsz},
		{&m.ctx_proj, static_cast<size_t>(kDflash2IngestChunk) * H * fsz},
		{&m.ctx_k, static_cast<size_t>(kDflash2IngestChunk) * m.kv_dim * fsz},
		{&m.ctx_v, static_cast<size_t>(kDflash2IngestChunk) * m.kv_dim * fsz},
	};
	for (const Scratch &s : scratch) {
		*s.slot = drafter_alloc(m.allocs, s.bytes);
		if (!*s.slot)
			return set_err(err, -ENOMEM,
			               "DFlash2: out of device memory for the drafter scratch");
	}
	m.loaded = true;
	return 0;
}

int SidecarHipHost::load_dflash2_drafter(const std::string &dir, std::string *err)
{
	if (!rt_.ready())
		return set_err(err, -ENODEV, "SidecarHipHost: runtime is not initialized");
	if (int brc = rt_.bind_current_thread(err); brc != 0)
		return brc;

	if (e3_.loaded)
		return set_err(err, -EBUSY,
		               "cannot load DFlash2 while an EAGLE-3 drafter is loaded");

	TargetView tv = snapshot_target();
	if (int krc = resolve_core_kernels(tv.kernels, err); krc != 0)
		return krc;
	if (!d2_kernels_ready_) {
		if (d2_kernels_probed_) {
			return set_err(err, -ENOTSUP,
			               d2_kernels_err_.empty()
			                       ? "the loaded HSACO has no DFlash2 kernels "
			                         "(rebuild r9700_ops.hsaco)"
			                       : d2_kernels_err_);
		}
		if (!resolve_dflash2_kernels(err))
			return -ENOTSUP;
		tv = snapshot_target();
	}
	if (!tv.bridge.has_trunk_layers || !tv.bridge.target_cfg) {
		return set_err(err, -EINVAL,
		               "DFlash2 needs a backend that owns the target trunk layers");
	}
	if (int drc = ensure_dummy_buf(tv.dummy_buf, err); drc != 0)
		return drc;
	tv = snapshot_target();

	DFlash2ModelStore store;
	std::string sub_err;
	int rc = store.open(dir, &sub_err);
	if (rc != 0)
		return set_err(err, rc, "DFlash2 checkpoint '" + dir + "': " + sub_err);

	HipDflash2 fresh;
	rc = build_dflash2(tv, store, fresh, &sub_err);
	if (rc != 0) {
		release_dflash2(fresh);
		return set_err(err, rc, sub_err);
	}
	release_dflash2(d2_);
	d2_ = std::move(fresh);
	if (bridge_.on_drafter_loaded)
		bridge_.on_drafter_loaded(bridge_.ctx, d2_.cfg.target_layer_ids);
	clear_tap_stage_rows();
	d2_restart(0u);
	return 0;
}

int SidecarHipHost::d2_head_norm_rope(void *x, void *norm_w, uint32_t n_rows, uint32_t n_heads,
                                      uint32_t pos0) const
{
	return drafter_head_norm_rope(x, norm_w, n_rows, n_heads, d2_.head_dim, d2_.cfg.rms_eps,
	                              pos0, d2_.cfg.rope_theta);
}

int SidecarHipHost::d2_ingest(const TargetView &tv, uint32_t row0, uint32_t count,
                              uint64_t abs_first) const
{
	if (!tv.bridge.target_cfg || !tv.bridge.tap_stage_view)
		return -EINVAL;
	const HipDflash2 &m = d2_;
	const size_t row_floats = static_cast<size_t>(m.n_taps) * tv.bridge.target_cfg->d_model;
	void *const stage_base = const_cast<void *>(tv.bridge.tap_stage_view);
	for (uint32_t off = 0u; off < count; off += kDflash2IngestChunk) {
		const uint32_t cnt = std::min(kDflash2IngestChunk, count - off);
		const uint32_t first = static_cast<uint32_t>(abs_first + off);
		void *taps = ptr_add_bytes(stage_base, (static_cast<size_t>(row0) + off) *
		                                               row_floats * sizeof(float));
		/* Raw target residuals can exceed the FP16 range: fc uses FP32 scalar kernels. */
		int rc = launch_matmul_fp32(tv, taps, cnt, m.fc, m.fc_b, m.ctx_raw);
		if (rc == 0) {
			rc = launch_rmsnorm(tv, m.ctx_raw, 0u, m.hidden_norm_w, m.ctx_proj, cnt,
			                    m.H, m.cfg.rms_eps);
		}
		for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
			const HipDflash2Layer &dl = m.layers[l];
			rc = launch_matmul(tv, m.ctx_proj, cnt, dl.k_proj, dl.k_bias, m.ctx_k);
			if (rc == 0)
				rc = launch_matmul(tv, m.ctx_proj, cnt, dl.v_proj, dl.v_bias,
				                   m.ctx_v);
			if (rc == 0)
				rc = d2_head_norm_rope(m.ctx_k, dl.k_norm_w, cnt, m.n_kv, first);
			if (rc == 0) {
				const uint32_t total = cnt * m.kv_dim;
				rc = launch(fn_d2_ring_store_, (total + 255u) / 256u, 1u, 256u, 0u,
				            m.ctx_k, m.ctx_v, dl.ring_k, dl.ring_v, cnt, m.kv_dim,
				            first, m.kv_cap);
			}
		}
		if (rc != 0)
			return rc;
	}
	return 0;
}

int SidecarHipHost::commit_dflash2_taps(const TargetView &tv, uint32_t n_accepted_tokens)
{
	if (!d2_.loaded)
		return -ENOTSUP;

	const uint32_t n = n_accepted_tokens;
	const uint64_t first_pos = tv.bridge.tap_stage_pos;
	if (first_pos != d2_next_pos_)
		d2_restart(first_pos);
	const uint32_t skip = (n > d2_.kv_cap) ? (n - d2_.kv_cap) : 0u;
	const int rc = d2_ingest(tv, skip, n - skip, first_pos + skip);
	if (rc != 0) {
		(void)sync();
		d2_restart(first_pos);
		return rc;
	}
	d2_next_pos_ = first_pos + n;
	d2_ring_lo_ = std::max<uint64_t>(
		d2_ring_lo_, (d2_next_pos_ > d2_.kv_cap) ? (d2_next_pos_ - d2_.kv_cap) : 0u);
	clear_tap_stage_rows();
	return 0;
}

int SidecarHipHost::d2_conv_side(void *rows, void *base, uint32_t side, void *out) const
{
	const HipDflash2 &m = d2_;
	return launch(fn_d2_causal_conv_, (m.H + 255u) / 256u, m.B, 256u, 0u, rows, m.craw, base,
	              out, m.H, m.group_size, m.ks, side);
}

int SidecarHipHost::d2_enqueue_draft(const TargetView &tv, int32_t anchor_token, uint32_t pos,
                                     std::vector<float> *logits_out)
{
	HipDflash2 &m = d2_;
	const uint32_t B = m.B;
	const uint32_t H = m.H;
	const uint32_t nd = B - 1u;
	const uint32_t V = m.V;
	const uint32_t sw = m.cfg.sliding_window;
	const float eps = m.cfg.rms_eps;
	const uint64_t win_lo = std::max<uint64_t>(d2_ring_lo_, (pos > sw) ? (pos - sw) : 0u);
	const uint32_t win_start = static_cast<uint32_t>(win_lo);
	const uint32_t win_len = pos - win_start;

	const HipWeight *emb_w =
		m.own_embed ? &m.embed
			    : static_cast<const HipWeight *>(tv.bridge.embed_tokens_weight);
	const HipWeight *head_w =
		m.own_head ? &m.head : static_cast<const HipWeight *>(tv.bridge.lm_head_weight);
	if (!emb_w || !emb_w->valid())
		return -EINVAL;
	if (!m.head_2b && (!head_w || !head_w->valid()))
		return -EINVAL;

	m.host_tok_ids.assign(B, m.cfg.mask_token_id);
	m.host_tok_ids[0] = anchor_token;
	int rc = memcpy_async(m.tok_ids, m.host_tok_ids.data(),
	                      static_cast<size_t>(B) * sizeof(int32_t), kHipMemcpyHostToDevice);
	if (rc != 0)
		return rc;
	rc = qreg_.launch_embed(make_quant_launch_ctx(tv, tv.matmul_path), *emb_w, m.tok_ids, m.x,
	                        B, H, -1);
	const uint32_t is_causal = m.cfg.is_causal ? 1u : 0u;
	for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
		const HipDflash2Layer &dl = m.layers[l];
		rc = launch_rmsnorm(tv, m.x, 0u, dl.input_ln_w, m.xn, B, H, eps);
		void *attn_in = m.xn;
		if (rc == 0 && dl.attn_conv_proj.valid()) {
			rc = launch_matmul(tv, m.xn, B, dl.attn_conv_proj, nullptr, m.craw);
			if (rc == 0)
				rc = d2_conv_side(m.xn, dl.attn_conv_base, 0u, m.xc);
			attn_in = m.xc;
		}
		if (rc == 0)
			rc = launch_matmul(tv, attn_in, B, dl.q_proj, dl.q_bias, m.q);
		if (rc == 0)
			rc = launch_matmul(tv, attn_in, B, dl.k_proj, dl.k_bias, m.k);
		if (rc == 0)
			rc = launch_matmul(tv, attn_in, B, dl.v_proj, dl.v_bias, m.v);
		if (rc == 0)
			rc = d2_head_norm_rope(m.q, dl.q_norm_w, B, m.n_head, pos);
		if (rc == 0)
			rc = d2_head_norm_rope(m.k, dl.k_norm_w, B, m.n_kv, pos);
		if (rc == 0) {
			const uint32_t attn_lds_bytes =
				(win_len + B) * static_cast<uint32_t>(sizeof(float));
			rc = launch(fn_d2_attn_, m.n_head, B, 256u, attn_lds_bytes, m.q, m.k, m.v,
			            dl.ring_k, dl.ring_v, m.attn, B, m.n_head, m.n_kv, m.head_dim,
			            win_start, win_len, m.kv_cap, sw, is_causal);
		}
		if (rc == 0)
			rc = launch_matmul(tv, m.attn, B, dl.o_proj, dl.o_bias, m.proj);
		void *delta = m.proj;
		if (rc == 0 && dl.attn_conv_proj.valid()) {
			rc = d2_conv_side(m.proj, dl.attn_conv_base, 1u, m.conv);
			delta = m.conv;
		}
		if (rc == 0)
			rc = launch_add_residual(tv, m.x, delta, B * H);
		if (rc == 0)
			rc = launch_rmsnorm(tv, m.x, 0u, dl.post_ln_w, m.xn, B, H, eps);

		void *mlp_in = m.xn;
		if (rc == 0 && dl.mlp_conv_proj.valid()) {
			rc = launch_matmul(tv, m.xn, B, dl.mlp_conv_proj, nullptr, m.craw);
			if (rc == 0)
				rc = d2_conv_side(m.xn, dl.mlp_conv_base, 0u, m.xc);
			mlp_in = m.xc;
		}
		if (rc == 0)
			rc = launch_matmul(tv, mlp_in, B, dl.gate_proj, nullptr, m.gate);
		if (rc == 0)
			rc = launch_matmul(tv, mlp_in, B, dl.up_proj, nullptr, m.up);
		if (rc == 0) {
			rc = launch(tv.kernels.swiglu, (B * m.I + 255u) / 256u, 1u, 256u, 0u,
			            m.gate, m.up, m.gate, B * m.I);
		}
		if (rc == 0)
			rc = launch_matmul(tv, m.gate, B, dl.down_proj, nullptr, m.proj);
		delta = m.proj;
		if (rc == 0 && dl.mlp_conv_proj.valid()) {
			rc = d2_conv_side(m.proj, dl.mlp_conv_base, 1u, m.conv);
			delta = m.conv;
		}
		if (rc == 0)
			rc = launch_add_residual(tv, m.x, delta, B * H);
	}
	if (rc == 0)
		rc = launch_rmsnorm(tv, m.x, 0u, m.norm_w, m.out_h, B, H, eps);

	void *draft_rows = ptr_add_bytes(m.out_h, static_cast<size_t>(H) * sizeof(float));
	if (rc == 0 && m.head_2b) {
		rc = launch(tv.kernels.head_screen_draft_2b,
		            (V + kHeadScreenBlockRows - 1u) / kHeadScreenBlockRows, nd, 128u, 0u,
		            draft_rows, m.head_codes2, m.head_scales2, m.logits, V, H);
	} else if (rc == 0) {
		rc = launch_head_matmul(tv, m.own_head, draft_rows, nd, *head_w, m.logits);
	}
	if (rc == 0 && m.has_selector)
		rc = launch_matmul(tv, draft_rows, nd, m.sel_proj, nullptr, m.proj_h);
	if (rc == 0) {
		rc = launch(fn_d2_topk_, nd, 1u, 256u, 0u, m.logits, m.topk_ids, m.topk_unary,
		            m.out_tok, V, m.topk);
	}
	if (rc == 0 && m.has_selector) {
		rc = launch(fn_d2_greedy_, 1u, 1u, 256u, 0u, m.topk_ids, m.topk_unary, m.proj_h,
		            m.pred_cb, m.succ_cb, m.out_tok, anchor_token, nd, m.topk, m.R);
	}

	if (rc == 0) {
		m.host_out_tok.assign(nd, 0);
		rc = memcpy_async(m.host_out_tok.data(), m.out_tok,
		                  static_cast<size_t>(nd) * sizeof(int32_t),
		                  kHipMemcpyDeviceToHost);
	}
	if (rc == 0 && logits_out) {
		logits_out->assign(static_cast<size_t>(nd) * V, 0.0f);
		rc = memcpy_async(logits_out->data(), m.logits, logits_out->size() * sizeof(float),
		                  kHipMemcpyDeviceToHost);
	}
	return rc;
}

int SidecarHipHost::d2_draft_pass(const TargetView &tv, int32_t anchor_token, uint32_t pos,
                                  std::vector<float> *logits_out)
{
	const int rc = d2_enqueue_draft(tv, anchor_token, pos, logits_out);
	const int src = sync();
	return (rc != 0) ? rc : src;
}

int SidecarHipHost::run_dflash2_draft_block(const TargetView &tv, int32_t anchor_token,
                                            uint32_t pos, uint32_t max_drafts,
                                            std::vector<int32_t> &out_tokens,
                                            std::vector<float> *out_logits, std::string *err)
{
	out_tokens.clear();
	if (out_logits)
		out_logits->clear();
	if (!d2_.loaded)
		return set_err(err, -ENOTSUP, "no DFlash2 drafter is loaded");
	if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= d2_.V)
		return set_err(err, -EINVAL, "anchor_token out of range for DFlash2 vocab_size");
	if (static_cast<uint64_t>(pos) + d2_.B > std::numeric_limits<uint32_t>::max())
		return set_err(err, -EINVAL, "DFlash2 draft position exceeds 32-bit range");
	if (max_drafts == 0u)
		return 0;
	if (!rt_.ready())
		return set_err(err, -ENODEV, "SidecarHipHost: runtime is not initialized");
	if (int brc = rt_.bind_current_thread(err); brc != 0)
		return brc;
	if (pos != d2_next_pos_)
		d2_restart(pos);

	const uint32_t n_draft = d2_.B - 1u;
	const uint32_t n_out = std::min(max_drafts, n_draft);
	const int rc = d2_draft_pass(tv, anchor_token, pos, out_logits);
	if (rc != 0)
		return set_err(err, rc, "DFlash2 draft pass failed on the device");
	for (uint32_t i = 0u; i < n_out; i++) {
		if (d2_.host_out_tok[i] < 0 ||
		    static_cast<uint32_t>(d2_.host_out_tok[i]) >= d2_.V) {
			if (out_logits)
				out_logits->clear();
			return set_err(err, -ERANGE, "DFlash2 drafter produced non-finite logits");
		}
	}
	out_tokens.assign(d2_.host_out_tok.begin(), d2_.host_out_tok.begin() + n_out);
	if (out_logits)
		out_logits->resize(static_cast<size_t>(n_out) * d2_.V);
	return 0;
}

int SidecarHipHost::rollback_dflash2_kv(size_t new_kv_len, std::string *err)
{
	if (!d2_.loaded)
		return 0;
	if (new_kv_len > d2_next_pos_)
		return set_err(err, -ERANGE, "cannot roll DFlash2 KV cache forward past kv_len");
	if (new_kv_len <= d2_ring_lo_)
		d2_restart(new_kv_len);
	else
		d2_next_pos_ = new_kv_len;
	return 0;
}

int SidecarHipHost::reset_dflash2_state()
{
	d2_restart(0u);
	return 0;
}

} /* namespace cinder */
