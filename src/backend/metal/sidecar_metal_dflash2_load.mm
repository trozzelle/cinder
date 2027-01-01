/*
 * Cinder: backend/metal/sidecar_metal_dflash2_load.mm
 *
 * DFlash2 weight upload, scratch allocation, and release paths for
 * SidecarMetalHost::Impl (-fno-objc-arc, manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/sidecar_host.h"
#include "backend/metal/internal/sidecar_metal_internal.h"
#include "backend/metal/metal_runtime.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "backend/metal/sidecar_metal.h"
#include "core/engine_options.h"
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

void SidecarMetalHost::Impl::release_dflash2(sidecar_metal_internal::MetalDflash2 &m,
                                             bool sync_target_queue)
{
	(void)sync_own();
	if (sync_target_queue && rt.queue() != nil && bridge.sync_target)
		(void)bridge.sync_target();
	release_weight(m.fc);
	release_buf(m.fc_b);
	release_buf(m.hidden_norm_w);
	release_buf(m.norm_w);
	for (sidecar_metal_internal::MetalDflash2Layer &dl : m.layers) {
		release_buf(dl.input_ln_w);
		release_buf(dl.post_ln_w);
		release_weight(dl.q_proj);
		release_weight(dl.k_proj);
		release_weight(dl.v_proj);
		release_weight(dl.o_proj);
		release_buf(dl.q_bias);
		release_buf(dl.k_bias);
		release_buf(dl.v_bias);
		release_buf(dl.o_bias);
		release_buf(dl.q_norm_w);
		release_buf(dl.k_norm_w);
		release_weight(dl.attn_conv_proj);
		release_buf(dl.attn_conv_base);
		release_weight(dl.mlp_conv_proj);
		release_buf(dl.mlp_conv_base);
		release_weight(dl.gate_proj);
		release_weight(dl.up_proj);
		release_weight(dl.down_proj);
		release_buf(dl.ring_k);
		release_buf(dl.ring_v);
	}
	m.layers.clear();
	release_weight(m.embed);
	release_weight(m.head);
	release_buf(m.head_codes2);
	release_buf(m.head_scales2);
	release_weight(m.sel_proj);
	release_buf(m.pred_cb);
	release_buf(m.succ_cb);
	id<MTLBuffer> *scratch_ptrs[] = {
		&m.x,       &m.xn,      &m.xc,       &m.q,        &m.k,          &m.v,
		&m.attn,    &m.proj,    &m.conv,     &m.craw,     &m.gate,       &m.up,
		&m.out_h,   &m.logits,  &m.proj_h,   &m.topk_ids, &m.topk_unary, &m.out_tok,
		&m.tok_ids, &m.ctx_raw, &m.ctx_proj, &m.ctx_k,    &m.ctx_v,
	};
	for (id<MTLBuffer> *p : scratch_ptrs)
		release_buf(*p);
	m = sidecar_metal_internal::MetalDflash2{};
	rt.flush_residency();
}

int SidecarMetalHost::Impl::build_dflash2_head(const std::vector<float> &lm_head, uint32_t V,
                                               uint32_t H, sidecar_metal_internal::MetalDflash2 &m)
{
	const HeadScreenMode hs_mode = head_screen_mode();
	const bool want_2b =
		hs_mode != HeadScreenMode::Off && pso_head_screen_draft_2b != nil &&
		(H % kHeadScreenGroupSize) == 0u &&
		(hs_mode == HeadScreenMode::On || V >= sidecar_metal_internal::kHeadScreenMinVocab);
	if (want_2b) {
		HeadScreenData hs;
		if (build_head_screen_draft2b_f32(lm_head.data(), lm_head.size(), V, H, hs) == 0 &&
		    hs.valid_draft2b()) {
			m.head_codes2 = upload_raw_buf(hs.codes2.data(),
			                               hs.codes2.size() * sizeof(uint32_t));
			m.head_scales2 = upload_raw_buf(hs.scales2.data(),
			                                hs.scales2.size() * sizeof(uint16_t));
			if (m.head_codes2 == nil || m.head_scales2 == nil) {
				release_buf(m.head_codes2);
				release_buf(m.head_scales2);
				return -ENOMEM;
			}
			m.head_2b = true;
			return 0;
		}
	}
	return upload_f16_matrix(lm_head, H, V, m.head);
}

int SidecarMetalHost::Impl::build_dflash2(const DFlash2ModelStore &store,
                                          const SidecarTargetBridge &tb,
                                          sidecar_metal_internal::MetalDflash2 &m, std::string *err)
{
	const DFlash2Config &c = store.config();
	const DFlash2Weights &w = store.weights();
	auto fail = [&](int rc, const std::string &msg) {
		if (err)
			*err = msg;
		return rc;
	};

	if (!tb.target_cfg)
		return fail(-EINVAL, "DFlash2 target bridge is missing target_cfg");

	const uint32_t V = tb.target_cfg->vocab_size;
	const uint32_t H = c.hidden_size;
	const uint32_t n_taps = static_cast<uint32_t>(c.target_layer_ids.size());
	if (V == 0u || H == 0u || c.intermediate_size == 0u || c.num_hidden_layers == 0u ||
	    c.num_attn_heads == 0u || c.num_kv_heads == 0u ||
	    (c.num_attn_heads % c.num_kv_heads) != 0u || c.head_dim == 0u ||
	    (c.head_dim & 1u) != 0u || c.head_dim > sidecar_metal_internal::kDflash2MaxHeadDim ||
	    c.sliding_window == 0u || c.block_size < 2u ||
	    c.block_size > sidecar_metal_internal::kDflash2MaxBlock || n_taps == 0u ||
	    c.mask_token_id < 0 || static_cast<uint32_t>(c.mask_token_id) >= V ||
	    !std::isfinite(c.rms_eps) || c.rms_eps <= 0.0f || !std::isfinite(c.rope_theta) ||
	    c.rope_theta <= 0.0f) {
		return fail(-EINVAL,
		            "DFlash2 config is invalid or outside the Metal drafter limits");
	}
	if (static_cast<uint64_t>(c.sliding_window) + c.block_size >
	    sidecar_metal_internal::kDflash2MaxKeys) {
		return fail(-ENOTSUP,
		            "DFlash2 sliding_window + block_size exceeds the "
		            "Metal attention limit (" +
		                    std::to_string(sidecar_metal_internal::kDflash2MaxKeys) + ")");
	}
	const size_t attn_tg = sidecar_metal_internal::align16(
		(static_cast<size_t>(c.sliding_window) + c.block_size) * sizeof(float));
	const size_t fixed_tg =
		static_cast<size_t>(sidecar_metal_internal::kDflash2MaxHeadDim + 32u) *
		sizeof(float);
	const size_t dev_max_tg = static_cast<size_t>([rt.device() maxThreadgroupMemoryLength]);
	if (dev_max_tg > 0u && attn_tg + fixed_tg > dev_max_tg) {
		return fail(-ENOTSUP, "DFlash2 sliding_window + block_size exceeds device "
		                      "threadgroup memory");
	}
	if (w.target_hidden_size != tb.target_cfg->d_model) {
		return fail(-EINVAL,
		            "DFlash2 target_hidden_size " + std::to_string(w.target_hidden_size) +
		                    " != target d_model " + std::to_string(tb.target_cfg->d_model));
	}
	for (uint32_t id : c.target_layer_ids) {
		if (id < tb.layer_start || id >= tb.layer_end) {
			return fail(-EINVAL, "DFlash2 target layer " + std::to_string(id) +
			                             " is not an owned trunk layer [" +
			                             std::to_string(tb.layer_start) + ", " +
			                             std::to_string(tb.layer_end) + ")");
		}
	}
	if (bridge.validate_tap_layers) {
		std::string why;
		if (bridge.validate_tap_layers(c.target_layer_ids, &why) != 0)
			return fail(-ENOTSUP, "DFlash2 target_layer_ids: " + why);
	}
	if (c.vocab_size != 0u && c.vocab_size != V) {
		return fail(-EINVAL, "DFlash2 vocab_size " + std::to_string(c.vocab_size) +
		                             " != target vocab_size " + std::to_string(V));
	}
	const uint64_t q_dim64 = static_cast<uint64_t>(c.num_attn_heads) * c.head_dim;
	const uint64_t kv_dim64 = static_cast<uint64_t>(c.num_kv_heads) * c.head_dim;
	const uint64_t fc_in64 = static_cast<uint64_t>(n_taps) * w.target_hidden_size;
	const uint64_t lim = std::numeric_limits<uint32_t>::max();
	if (q_dim64 > lim || kv_dim64 > lim || fc_in64 > lim ||
	    static_cast<uint64_t>(V) * H > lim * 8ull)
		return fail(-EINVAL, "DFlash2 dimensions overflow 32-bit kernel indexing");
	if (w.layers.size() != c.num_hidden_layers)
		return fail(-EINVAL, "DFlash2 layer count does not match its weights");

	bool any_conv = false;
	for (const DFlash2LayerWeights &lw : w.layers) {
		if (lw.attn_conv_kernel_proj_w.empty() != lw.attn_conv_base_kernel.empty() ||
		    lw.mlp_conv_kernel_proj_w.empty() != lw.mlp_conv_base_kernel.empty())
			return fail(-EINVAL, "DFlash2 conv base_kernel and "
			                     "kernel_projection must come as a pair");
		any_conv = any_conv || !lw.attn_conv_kernel_proj_w.empty() ||
		           !lw.mlp_conv_kernel_proj_w.empty();
	}
	uint32_t conv_rows = 0u;
	if (any_conv) {
		const uint64_t rows64 = 2ull * c.conv_kernel_size * c.conv_groups();
		if (c.conv_kernel_size == 0u || c.conv_kernel_size > c.block_size ||
		    c.conv_group_size == 0u || rows64 > lim) {
			return fail(-EINVAL, "DFlash2 conv_kernel_size / conv_group_size "
			                     "is invalid or outside the Metal "
			                     "drafter limits");
		}
		conv_rows = static_cast<uint32_t>(rows64);
	}

	uint32_t sel_vocab = 0u;
	if (w.has_selector) {
		const size_t cb = w.selector.predecessor_codebook.size();
		if (c.selector_rank == 0u || c.selector_top_k == 0u ||
		    c.selector_top_k > sidecar_metal_internal::kDflash2MaxTopK || cb == 0u ||
		    cb != w.selector.successor_codebook.size() || (cb % c.selector_rank) != 0u ||
		    w.selector.hidden_projection_w.size() !=
		            static_cast<size_t>(c.selector_rank) * H)
			return fail(-EINVAL, "DFlash2 selector is invalid or outside the "
			                     "Metal drafter limits");
		sel_vocab = static_cast<uint32_t>(cb / c.selector_rank);
		if (sel_vocab < V)
			return fail(-EINVAL,
			            "DFlash2 selector codebook is smaller than the vocabulary");
	}

	const bool same_width = (H == tb.target_cfg->d_model);
	const MetalWeight *target_emb = static_cast<const MetalWeight *>(tb.embed_tokens_weight);
	const MetalWeight *target_head = static_cast<const MetalWeight *>(tb.lm_head_weight);
	const bool own_embed = !w.embed_tokens_w.empty();
	const bool own_head = !w.lm_head_w.empty();
	if (!own_embed &&
	    !(same_width && sidecar_metal_internal::valid_borrowed_embed(target_emb, H, V)))
		return fail(-EINVAL, "DFlash2 checkpoint has no embed_tokens and no target "
		                     "embedding of its width/vocab");
	if (!own_embed && !qreg.supports_embed(*target_emb))
		return fail(-ENOTSUP, "DFlash2 target embedding format is not supported on Metal");
	if (!own_head &&
	    !(same_width && sidecar_metal_internal::valid_borrowed_head(target_head, H, V)))
		return fail(-EINVAL, "DFlash2 checkpoint has no lm_head and no target "
		                     "lm_head of its width");
	if ((own_embed && w.embed_tokens_w.size() != static_cast<size_t>(V) * H) ||
	    (own_head && w.lm_head_w.size() != static_cast<size_t>(V) * H))
		return fail(-EINVAL, "DFlash2 embed_tokens / lm_head size does not match "
		                     "vocab_size * hidden_size");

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
	m.kv_cap = c.sliding_window + std::max<uint32_t>(c.block_size, 32u);
	m.n_taps = n_taps;
	m.ks = any_conv ? c.conv_kernel_size : 0u;
	m.group_size = c.conv_group_size;
	m.has_selector = w.has_selector;
	m.R = w.has_selector ? c.selector_rank : 0u;
	m.topk = w.has_selector ? std::min<uint32_t>(c.selector_top_k, V) : 1u;
	m.own_embed = own_embed;
	m.own_head = own_head;

	int rc = upload_f16_matrix(w.fc_w, static_cast<uint32_t>(fc_in64), H, m.fc);
	if (rc == 0)
		rc = upload_f32(w.fc_b, H, m.fc_b);
	if (rc == 0)
		rc = upload_f32(w.hidden_norm_w, H, m.hidden_norm_w);
	if (rc == 0)
		rc = upload_f32(w.norm_w, H, m.norm_w);
	if (rc != 0)
		return fail(rc, "DFlash2: uploading the fc / norm weights failed");

	const size_t ring_bytes = static_cast<size_t>(m.kv_cap) * m.kv_dim * sizeof(float);
	m.layers.resize(c.num_hidden_layers);
	for (uint32_t l = 0u; l < c.num_hidden_layers && rc == 0; l++) {
		const DFlash2LayerWeights &lw = w.layers[l];
		sidecar_metal_internal::MetalDflash2Layer &dl = m.layers[l];
		rc = upload_f32(lw.input_layernorm_w, H, dl.input_ln_w);
		if (rc == 0)
			rc = upload_f32(lw.post_attention_layernorm_w, H, dl.post_ln_w);
		if (rc == 0)
			rc = upload_f16_matrix(lw.q_proj_w, H, m.q_dim, dl.q_proj);
		if (rc == 0)
			rc = upload_f16_matrix(lw.k_proj_w, H, m.kv_dim, dl.k_proj);
		if (rc == 0)
			rc = upload_f16_matrix(lw.v_proj_w, H, m.kv_dim, dl.v_proj);
		if (rc == 0)
			rc = upload_f16_matrix(lw.o_proj_w, m.q_dim, H, dl.o_proj);
		if (rc == 0)
			rc = upload_f32(lw.q_bias, m.q_dim, dl.q_bias);
		if (rc == 0)
			rc = upload_f32(lw.k_bias, m.kv_dim, dl.k_bias);
		if (rc == 0)
			rc = upload_f32(lw.v_bias, m.kv_dim, dl.v_bias);
		if (rc == 0)
			rc = upload_f32(lw.o_bias, H, dl.o_bias);
		if (rc == 0)
			rc = upload_f32(lw.q_norm_w, m.head_dim, dl.q_norm_w);
		if (rc == 0)
			rc = upload_f32(lw.k_norm_w, m.head_dim, dl.k_norm_w);
		if (rc == 0 && !lw.attn_conv_kernel_proj_w.empty()) {
			rc = upload_f16_matrix(lw.attn_conv_kernel_proj_w, H, conv_rows,
			                       dl.attn_conv_proj);
			if (rc == 0)
				rc = upload_f32(lw.attn_conv_base_kernel,
				                static_cast<size_t>(2u) * c.conv_kernel_size * H,
				                dl.attn_conv_base);
		}
		if (rc == 0 && !lw.mlp_conv_kernel_proj_w.empty()) {
			rc = upload_f16_matrix(lw.mlp_conv_kernel_proj_w, H, conv_rows,
			                       dl.mlp_conv_proj);
			if (rc == 0)
				rc = upload_f32(lw.mlp_conv_base_kernel,
				                static_cast<size_t>(2u) * c.conv_kernel_size * H,
				                dl.mlp_conv_base);
		}
		if (rc == 0)
			rc = upload_f16_matrix(lw.gate_proj_w, H, m.I, dl.gate_proj);
		if (rc == 0)
			rc = upload_f16_matrix(lw.up_proj_w, H, m.I, dl.up_proj);
		if (rc == 0)
			rc = upload_f16_matrix(lw.down_proj_w, m.I, H, dl.down_proj);
		if (rc == 0) {
			dl.ring_k = alloc_shared_buf(ring_bytes);
			dl.ring_v = alloc_shared_buf(ring_bytes);
			if (dl.ring_k == nil || dl.ring_v == nil)
				rc = -ENOMEM;
		}
	}
	if (rc != 0)
		return fail(rc, "DFlash2: uploading the layer weights failed");

	if (w.has_selector) {
		rc = upload_f16_matrix(w.selector.hidden_projection_w, H, m.R, m.sel_proj);
		if (rc == 0)
			rc = upload_f16_buf(w.selector.predecessor_codebook.data(), sel_vocab, m.R,
			                    m.pred_cb);
		if (rc == 0)
			rc = upload_f16_buf(w.selector.successor_codebook.data(), sel_vocab, m.R,
			                    m.succ_cb);
		if (rc != 0)
			return fail(rc, "DFlash2: uploading the selector failed");
	}
	if (own_embed) {
		rc = upload_f16_matrix(w.embed_tokens_w, H, V, m.embed);
		if (rc != 0)
			return fail(rc, "DFlash2: uploading embed_tokens failed");
		if (!qreg.supports_embed(m.embed))
			return fail(-ENOTSUP,
			            "DFlash2 embed_tokens format is not supported on Metal");
	}
	if (own_head) {
		rc = build_dflash2_head(w.lm_head_w, V, H, m);
		if (rc != 0)
			return fail(rc, "DFlash2: uploading lm_head failed");
	}

	const size_t B = m.B;
	const size_t nd = static_cast<size_t>(m.B) - 1u;
	const size_t fsz = sizeof(float);
	struct Scratch {
		id<MTLBuffer> *slot;
		size_t bytes;
	};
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
		{&m.ctx_raw,
	         static_cast<size_t>(sidecar_metal_internal::kDflash2IngestChunk) * H * fsz},
		{&m.ctx_proj,
	         static_cast<size_t>(sidecar_metal_internal::kDflash2IngestChunk) * H * fsz},
		{&m.ctx_k,
	         static_cast<size_t>(sidecar_metal_internal::kDflash2IngestChunk) * m.kv_dim * fsz},
		{&m.ctx_v,
	         static_cast<size_t>(sidecar_metal_internal::kDflash2IngestChunk) * m.kv_dim * fsz},
	};
	for (const Scratch &s : scratch) {
		*s.slot = alloc_shared_buf(s.bytes);
		if (*s.slot == nil)
			return fail(-ENOMEM,
			            "DFlash2: out of device memory for the drafter scratch");
	}
	m.loaded = true;
	return 0;
}

int SidecarMetalHost::Impl::load_dflash2_drafter(const std::string &dir, std::string *err)
{
	auto fail = [&](int rc, const std::string &msg) {
		if (err)
			*err = msg;
		return rc;
	};
	int rc = ensure_pipelines(err);
	if (rc != 0)
		return rc;
	if (e3.loaded)
		return fail(-EBUSY, "cannot load DFlash2 while an EAGLE-3 drafter is loaded");

	const SidecarTargetBridge tb =
		bridge.target_view ? bridge.target_view() : SidecarTargetBridge{};
	if (!tb.has_trunk_layers || !tb.target_cfg)
		return fail(-EINVAL, "DFlash2 needs a backend that owns the target trunk layers");

	DFlash2ModelStore store;
	std::string sub_err;
	rc = store.open(dir, &sub_err);
	if (rc != 0)
		return fail(rc, "DFlash2 checkpoint '" + dir + "': " + sub_err);

	sidecar_metal_internal::MetalDflash2 fresh;
	rc = build_dflash2(store, tb, fresh, &sub_err);
	if (rc != 0) {
		release_dflash2(fresh);
		return fail(rc, sub_err);
	}
	release_dflash2(d2);
	d2 = std::move(fresh);
	if (bridge.on_drafter_loaded)
		bridge.on_drafter_loaded(d2.cfg.target_layer_ids);
	else
		invalidate_tap_stage();
	d2_restart(0u);
	rt.flush_residency();
	return 0;
}

} /* namespace cinder */
