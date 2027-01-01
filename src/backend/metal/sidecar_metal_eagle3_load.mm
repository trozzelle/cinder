/*
 * Cinder: backend/metal/sidecar_metal_eagle3_load.mm
 *
 * EAGLE-3 weight upload, dynamic KV/draft-step buffer growth, and release
 * paths for SidecarMetalHost::Impl (-fno-objc-arc, manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/sidecar_host.h"
#include "backend/metal/internal/sidecar_metal_internal.h"
#include "backend/metal/metal_runtime.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "backend/metal/sidecar_metal.h"
#include "core/model_config.h"
#include "formats/eagle3_model.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{

void SidecarMetalHost::Impl::release_eagle3(sidecar_metal_internal::MetalEagle3 &m,
                                            bool sync_target_queue)
{
	(void)sync_own();
	if (sync_target_queue && rt.queue() != nil && bridge.sync_target)
		(void)bridge.sync_target();
	release_weight(m.fc);
	release_buf(m.fc_b);
	release_buf(m.norm_w);
	release_buf(m.d2t_dev);
	for (sidecar_metal_internal::MetalEagle3Layer &el : m.layers) {
		release_buf(el.input_ln_w);
		release_buf(el.hidden_norm_w);
		release_buf(el.post_ln_w);
		release_weight(el.q_proj);
		release_weight(el.k_proj);
		release_weight(el.v_proj);
		release_weight(el.o_proj);
		release_buf(el.q_bias);
		release_buf(el.k_bias);
		release_buf(el.v_bias);
		release_buf(el.o_bias);
		release_buf(el.q_norm_w);
		release_buf(el.k_norm_w);
		release_weight(el.gate_proj);
		release_weight(el.up_proj);
		release_weight(el.down_proj);
		release_buf(el.k_cache);
		release_buf(el.v_cache);
	}
	m.layers.clear();
	release_weight(m.embed);
	release_weight(m.head);
	id<MTLBuffer> *scratch_ptrs[] = {
		&m.x,       &m.xn,          &m.cat_in,       &m.q,
		&m.k,       &m.v,           &m.attn,         &m.proj,
		&m.gate,    &m.up,          &m.ctx_fused,    &m.ctx_emb,
		&m.ctx_hid, &m.seed_hidden, &m.seed_bak,     &m.cur_tok,
		&m.out_tok, &m.logits_step, &m.logits_steps,
	};
	for (id<MTLBuffer> *p : scratch_ptrs)
		release_buf(*p);
	m = sidecar_metal_internal::MetalEagle3{};
	rt.flush_residency();
}

int SidecarMetalHost::Impl::ensure_e3_kv_cap(uint32_t need_len)
{
	if (need_len <= e3.kv_cap)
		return 0;
	if (need_len > e3.cfg.max_position_embeddings)
		return -ERANGE;
	uint32_t new_cap = std::max<uint32_t>(256u, e3.kv_cap);
	while (new_cap < need_len) {
		if (new_cap > e3.cfg.max_position_embeddings / 2u) {
			new_cap = e3.cfg.max_position_embeddings;
			break;
		}
		new_cap *= 2u;
	}
	new_cap = std::min(new_cap, e3.cfg.max_position_embeddings);
	if (new_cap < need_len)
		return -ERANGE;

	size_t new_bytes = 0u;
	if (!sidecar_metal_internal::checked_mul_bytes(static_cast<size_t>(new_cap),
	                                               static_cast<size_t>(e3.kv_dim),
	                                               sizeof(float), new_bytes)) {
		return -EINVAL;
	}
	const uint64_t max_buf = rt.max_buffer_length();
	if (max_buf > 0u && new_bytes > max_buf)
		return -ENOMEM;
	const size_t L = e3.layers.size();
	std::vector<id<MTLBuffer>> new_k(L, nil);
	std::vector<id<MTLBuffer>> new_v(L, nil);
	auto free_tmp = [&]() {
		for (size_t l = 0u; l < L; l++) {
			release_buf(new_k[l]);
			release_buf(new_v[l]);
		}
	};
	for (size_t l = 0u; l < L; l++) {
		new_k[l] = alloc_shared_buf(new_bytes);
		new_v[l] = alloc_shared_buf(new_bytes);
		if (new_k[l] == nil || new_v[l] == nil) {
			free_tmp();
			return -ENOMEM;
		}
	}
	if (e3.kv_len > 0u) {
		const int src = sync_all();
		if (src != 0) {
			free_tmp();
			return src;
		}
		size_t copy_bytes = 0u;
		if (!sidecar_metal_internal::checked_mul_bytes(static_cast<size_t>(e3.kv_len),
		                                               static_cast<size_t>(e3.kv_dim),
		                                               sizeof(float), copy_bytes)) {
			free_tmp();
			return -EINVAL;
		}
		for (size_t l = 0u; l < L; l++) {
			std::memcpy([new_k[l] contents], [e3.layers[l].k_cache contents],
			            copy_bytes);
			std::memcpy([new_v[l] contents], [e3.layers[l].v_cache contents],
			            copy_bytes);
		}
	}
	for (size_t l = 0u; l < L; l++) {
		release_buf(e3.layers[l].k_cache);
		release_buf(e3.layers[l].v_cache);
		e3.layers[l].k_cache = new_k[l];
		e3.layers[l].v_cache = new_v[l];
	}
	e3.kv_cap = new_cap;
	return 0;
}

int SidecarMetalHost::Impl::ensure_e3_draft_cap(uint32_t need_steps)
{
	if (need_steps <= e3.draft_cap)
		return 0;
	uint32_t new_cap =
		std::max<uint32_t>(sidecar_metal_internal::kEagle3DefaultDraftSteps, e3.draft_cap);
	while (new_cap < need_steps) {
		if (new_cap > std::numeric_limits<uint32_t>::max() / 2u) {
			new_cap = need_steps;
			break;
		}
		new_cap *= 2u;
	}
	size_t tok_bytes = 0u;
	size_t lg_bytes = 0u;
	if (!sidecar_metal_internal::checked_mul_bytes(static_cast<size_t>(new_cap), 1u,
	                                               sizeof(int32_t), tok_bytes) ||
	    !sidecar_metal_internal::checked_mul_bytes(static_cast<size_t>(new_cap),
	                                               static_cast<size_t>(e3.DV), sizeof(float),
	                                               lg_bytes)) {
		return -EINVAL;
	}
	const uint64_t max_buf = rt.max_buffer_length();
	if (max_buf > 0u && (tok_bytes > max_buf || lg_bytes > max_buf))
		return -ENOMEM;
	id<MTLBuffer> new_out_tok = alloc_shared_buf(tok_bytes);
	id<MTLBuffer> new_logits = alloc_shared_buf(lg_bytes);
	if (new_out_tok == nil || new_logits == nil) {
		release_buf(new_out_tok);
		release_buf(new_logits);
		return -ENOMEM;
	}
	(void)sync_all();
	release_buf(e3.out_tok);
	release_buf(e3.logits_steps);
	e3.out_tok = new_out_tok;
	e3.logits_steps = new_logits;
	e3.draft_cap = new_cap;
	return 0;
}

int SidecarMetalHost::Impl::build_eagle3(const Eagle3ModelStore &store,
                                         const SidecarTargetBridge &tb,
                                         sidecar_metal_internal::MetalEagle3 &m, std::string *err)
{
	const Eagle3Config &c = store.config();
	const Eagle3Weights &w = store.weights();
	auto fail = [&](int rc, const std::string &msg) {
		if (err)
			*err = msg;
		return rc;
	};

	if (!tb.target_cfg)
		return fail(-EINVAL, "EAGLE-3 target bridge is missing target_cfg");

	const uint32_t V = tb.target_cfg->vocab_size;
	const uint32_t H = c.hidden_size;
	const uint32_t DV = (c.draft_vocab_size > 0u) ? c.draft_vocab_size : V;
	const uint32_t n_taps = static_cast<uint32_t>(c.target_layer_ids.size());
	if (V == 0u || H == 0u || c.intermediate_size == 0u || c.num_hidden_layers == 0u ||
	    c.num_attn_heads == 0u || c.num_kv_heads == 0u ||
	    (c.num_attn_heads % c.num_kv_heads) != 0u || c.head_dim == 0u ||
	    (c.head_dim & 1u) != 0u || c.head_dim > sidecar_metal_internal::kEagle3MaxHeadDim ||
	    n_taps == 0u || c.max_position_embeddings == 0u || !std::isfinite(c.rms_eps) ||
	    c.rms_eps <= 0.0f || !std::isfinite(c.rope_theta) || c.rope_theta <= 0.0f) {
		return fail(-EINVAL,
		            "EAGLE-3 config is invalid or outside the Metal drafter limits");
	}
	if ([pso_e3_causal_gqa maxTotalThreadsPerThreadgroup] < 256u ||
	    [pso_e3_concat_norm maxTotalThreadsPerThreadgroup] < 256u ||
	    [pso_e3_argmax_d2t maxTotalThreadsPerThreadgroup] < 256u ||
	    [pso_e3_head_norm_rope maxTotalThreadsPerThreadgroup] < 128u) {
		return fail(-ENOTSUP,
		            "Metal GPU threadgroup capacity insufficient for EAGLE-3 kernels");
	}
	if (c.vocab_size != 0u && c.vocab_size != V) {
		return fail(-EINVAL, "EAGLE-3 vocab_size " + std::to_string(c.vocab_size) +
		                             " != target vocab_size " + std::to_string(V));
	}
	if (DV == 0u || DV > V)
		return fail(-EINVAL, "EAGLE-3 draft_vocab_size out of range");
	if (w.target_hidden_size != tb.target_cfg->d_model) {
		return fail(-EINVAL,
		            "EAGLE-3 target_hidden_size " + std::to_string(w.target_hidden_size) +
		                    " != target d_model " + std::to_string(tb.target_cfg->d_model));
	}
	if (c.target_layer_ids.size() != w.n_taps)
		return fail(-EINVAL, "EAGLE-3 target_layer_ids count does not match "
		                     "fc.weight tap count");
	for (uint32_t id : c.target_layer_ids) {
		if (id < tb.layer_start || id >= tb.layer_end) {
			return fail(-EINVAL, "EAGLE-3 target layer " + std::to_string(id) +
			                             " is not an owned trunk layer [" +
			                             std::to_string(tb.layer_start) + ", " +
			                             std::to_string(tb.layer_end) + ")");
		}
	}
	if (bridge.validate_tap_layers) {
		std::string why;
		if (bridge.validate_tap_layers(c.target_layer_ids, &why) != 0)
			return fail(-ENOTSUP, "EAGLE-3 target_layer_ids: " + why);
	}

	const uint64_t q_dim64 = static_cast<uint64_t>(c.num_attn_heads) * c.head_dim;
	const uint64_t kv_dim64 = static_cast<uint64_t>(c.num_kv_heads) * c.head_dim;
	const uint64_t fc_in64 = static_cast<uint64_t>(n_taps) * w.target_hidden_size;
	const uint64_t lim = std::numeric_limits<uint32_t>::max();
	if (q_dim64 > lim || kv_dim64 > lim || fc_in64 > lim ||
	    static_cast<uint64_t>(V) * H > lim * 8ull ||
	    static_cast<uint64_t>(DV) * H > lim * 8ull) {
		return fail(-EINVAL, "EAGLE-3 dimensions overflow 32-bit kernel indexing");
	}
	if (w.layers.size() != c.num_hidden_layers || w.fc_w.empty() || w.norm_w.empty())
		return fail(-EINVAL, "incomplete EAGLE-3 weights");

	if (DV < V && w.d2t_target_ids.size() != DV)
		return fail(-EINVAL,
		            "compressed EAGLE-3 draft_vocab_size requires d2t mapping table");
	if (!w.d2t_target_ids.empty()) {
		if (w.d2t_target_ids.size() != DV)
			return fail(-EINVAL, "EAGLE-3 d2t table length != draft_vocab_size");
		for (int32_t tid : w.d2t_target_ids) {
			if (tid < 0 || static_cast<uint32_t>(tid) >= V)
				return fail(-EINVAL,
				            "EAGLE-3 d2t target token ID out of vocab bounds");
		}
	}
	if (!w.t2d_mask.empty() && w.t2d_mask.size() != V)
		return fail(-EINVAL, "EAGLE-3 t2d_mask length != vocab_size");

	const bool same_width = (H == tb.target_cfg->d_model);
	const MetalWeight *target_emb = static_cast<const MetalWeight *>(tb.embed_tokens_weight);
	const MetalWeight *target_head = static_cast<const MetalWeight *>(tb.lm_head_weight);
	const bool own_embed = !w.embed_tokens_w.empty();
	const bool own_head = !w.lm_head_w.empty();
	if (!own_embed &&
	    !(same_width && sidecar_metal_internal::valid_borrowed_embed(target_emb, H, V)))
		return fail(-EINVAL, "EAGLE-3 checkpoint has no embed_tokens and no target "
		                     "embedding of its width/vocab");
	if (!own_embed && !qreg.supports_embed(*target_emb))
		return fail(-ENOTSUP, "EAGLE-3 target embedding format is not supported on Metal");
	if (!own_head) {
		if (DV != V)
			return fail(-EINVAL, "EAGLE-3 compressed draft_vocab_size requires "
			                     "its own lm_head.weight");
		if (!(same_width && sidecar_metal_internal::valid_borrowed_head(target_head, H, V)))
			return fail(-EINVAL, "EAGLE-3 checkpoint has no lm_head and no "
			                     "target lm_head of its width");
	}
	if ((own_embed && w.embed_tokens_w.size() != static_cast<size_t>(V) * H) ||
	    (own_head && w.lm_head_w.size() != static_cast<size_t>(DV) * H)) {
		return fail(-EINVAL, "EAGLE-3 embed_tokens / lm_head size mismatch");
	}

	for (uint32_t l = 0u; l < c.num_hidden_layers; l++) {
		const Eagle3LayerWeights &lw = w.layers[l];
		const bool valid_in = (l == 0u) ? (lw.attn_in_dim == 2u * H || lw.attn_in_dim == H)
		                                : (lw.attn_in_dim == H);
		if (!valid_in)
			return fail(-EINVAL, "EAGLE-3 invalid self_attn input width on layer " +
			                             std::to_string(l));
	}

	m.cfg = c;
	m.cfg.target_hidden_size = w.target_hidden_size;
	m.cfg.vocab_size = V;
	m.cfg.draft_vocab_size = DV;
	m.H = H;
	m.I = c.intermediate_size;
	m.n_head = c.num_attn_heads;
	m.n_kv = c.num_kv_heads;
	m.head_dim = c.head_dim;
	m.q_dim = static_cast<uint32_t>(q_dim64);
	m.kv_dim = static_cast<uint32_t>(kv_dim64);
	m.V = V;
	m.DV = DV;
	m.n_taps = n_taps;
	m.kv_cap = std::min<uint32_t>(c.max_position_embeddings,
	                              std::max<uint32_t>(tb.max_seq_len, 256u));
	m.kv_len = 0u;
	m.origin = 0u;
	m.next_pos = 0u;
	m.draft_cap = sidecar_metal_internal::kEagle3DefaultDraftSteps;
	m.has_seed_hidden = false;
	m.own_embed = own_embed;
	m.own_head = own_head;
	m.host_d2t = w.d2t_target_ids;

	int rc = upload_f16_matrix(w.fc_w, static_cast<uint32_t>(fc_in64), H, m.fc);
	if (rc == 0)
		rc = upload_f32(w.fc_b, H, m.fc_b);
	if (rc == 0)
		rc = upload_f32(w.norm_w, H, m.norm_w);
	if (rc == 0 && !w.d2t_target_ids.empty()) {
		const size_t d2t_bytes = w.d2t_target_ids.size() * sizeof(int32_t);
		const uint64_t max_buf = rt.max_buffer_length();
		if (max_buf > 0u && d2t_bytes > max_buf) {
			rc = -ENOMEM;
		} else {
			m.d2t_dev = upload_raw_buf(w.d2t_target_ids.data(), d2t_bytes);
			if (m.d2t_dev == nil)
				rc = -ENOMEM;
		}
	}
	if (rc != 0)
		return fail(rc, "EAGLE-3: uploading fc / norm / d2t weights failed");

	size_t kv_bytes = 0u;
	if (!sidecar_metal_internal::checked_mul_bytes(static_cast<size_t>(m.kv_cap),
	                                               static_cast<size_t>(m.kv_dim), sizeof(float),
	                                               kv_bytes)) {
		return fail(-EINVAL, "EAGLE-3 KV cache byte size overflows");
	}
	const uint64_t max_buf = rt.max_buffer_length();
	if (max_buf > 0u && kv_bytes > max_buf)
		return fail(-ENOMEM, "EAGLE-3 KV cache exceeds max_buffer_length");

	m.layers.resize(c.num_hidden_layers);
	for (uint32_t l = 0u; l < c.num_hidden_layers && rc == 0; l++) {
		const Eagle3LayerWeights &lw = w.layers[l];
		sidecar_metal_internal::MetalEagle3Layer &el = m.layers[l];
		el.attn_in_dim = lw.attn_in_dim;
		rc = upload_f32(lw.input_layernorm_w, H, el.input_ln_w);
		if (rc == 0)
			rc = upload_f32(lw.hidden_norm_w, H, el.hidden_norm_w);
		if (rc == 0)
			rc = upload_f32(lw.post_attention_layernorm_w, H, el.post_ln_w);
		if (rc == 0)
			rc = upload_f16_matrix(lw.q_proj_w, lw.attn_in_dim, m.q_dim, el.q_proj);
		if (rc == 0)
			rc = upload_f16_matrix(lw.k_proj_w, lw.attn_in_dim, m.kv_dim, el.k_proj);
		if (rc == 0)
			rc = upload_f16_matrix(lw.v_proj_w, lw.attn_in_dim, m.kv_dim, el.v_proj);
		if (rc == 0)
			rc = upload_f16_matrix(lw.o_proj_w, m.q_dim, H, el.o_proj);
		if (rc == 0)
			rc = upload_f32(lw.q_bias, m.q_dim, el.q_bias);
		if (rc == 0)
			rc = upload_f32(lw.k_bias, m.kv_dim, el.k_bias);
		if (rc == 0)
			rc = upload_f32(lw.v_bias, m.kv_dim, el.v_bias);
		if (rc == 0)
			rc = upload_f32(lw.o_bias, H, el.o_bias);
		if (rc == 0)
			rc = upload_f32(lw.q_norm_w, m.head_dim, el.q_norm_w);
		if (rc == 0)
			rc = upload_f32(lw.k_norm_w, m.head_dim, el.k_norm_w);
		if (rc == 0)
			rc = upload_f16_matrix(lw.gate_proj_w, H, m.I, el.gate_proj);
		if (rc == 0)
			rc = upload_f16_matrix(lw.up_proj_w, H, m.I, el.up_proj);
		if (rc == 0)
			rc = upload_f16_matrix(lw.down_proj_w, m.I, H, el.down_proj);
		if (rc == 0) {
			el.k_cache = alloc_shared_buf(kv_bytes);
			el.v_cache = alloc_shared_buf(kv_bytes);
			if (el.k_cache == nil || el.v_cache == nil)
				rc = -ENOMEM;
		}
	}
	if (rc != 0)
		return fail(rc, "EAGLE-3: uploading layer weights failed (device memory?)");

	if (own_embed) {
		rc = upload_f16_matrix(w.embed_tokens_w, H, V, m.embed);
		if (rc != 0)
			return fail(rc, "EAGLE-3: uploading embed_tokens failed");
		if (!qreg.supports_embed(m.embed))
			return fail(-ENOTSUP,
			            "EAGLE-3 embed_tokens format is not supported on Metal");
	}
	if (own_head) {
		rc = upload_f16_matrix(w.lm_head_w, H, DV, m.head);
		if (rc != 0)
			return fail(rc, "EAGLE-3: uploading lm_head failed");
	}

	const size_t C = sidecar_metal_internal::kEagle3IngestChunk;
	const size_t fsz = sizeof(float);
	struct Scratch {
		id<MTLBuffer> *slot;
		size_t bytes;
	};
	const Scratch scratch[] = {
		{&m.x, C * H * fsz},
		{&m.xn, C * H * fsz},
		{&m.cat_in, C * 2u * H * fsz},
		{&m.q, C * m.q_dim * fsz},
		{&m.k, C * m.kv_dim * fsz},
		{&m.v, C * m.kv_dim * fsz},
		{&m.attn, C * m.q_dim * fsz},
		{&m.proj, C * H * fsz},
		{&m.gate, C * m.I * fsz},
		{&m.up, C * m.I * fsz},
		{&m.ctx_fused, C * H * fsz},
		{&m.ctx_emb, C * H * fsz},
		{&m.ctx_hid, C * H * fsz},
		{&m.seed_hidden, H * fsz},
		{&m.seed_bak, H * fsz},
		{&m.cur_tok, sizeof(int32_t)},
		{&m.out_tok, static_cast<size_t>(m.draft_cap) * sizeof(int32_t)},
		{&m.logits_step, static_cast<size_t>(DV) * fsz},
		{&m.logits_steps, static_cast<size_t>(m.draft_cap) * DV * fsz},
	};
	for (const Scratch &s : scratch) {
		if (max_buf > 0u && s.bytes > max_buf)
			return fail(-ENOMEM, "EAGLE-3 scratch exceeds max_buffer_length");
		*s.slot = alloc_shared_buf(s.bytes);
		if (*s.slot == nil)
			return fail(-ENOMEM, "EAGLE-3: out of device memory for drafter scratch");
	}
	m.loaded = true;
	return 0;
}

int SidecarMetalHost::Impl::load_eagle3_drafter(const std::string &dir, std::string *err)
{
	auto fail = [&](int rc, const std::string &msg) {
		if (err)
			*err = msg;
		return rc;
	};
	int rc = ensure_pipelines(err);
	if (rc != 0)
		return rc;
	if (d2.loaded)
		return fail(-EBUSY, "cannot load EAGLE-3 while a DFlash2 drafter is loaded");

	const SidecarTargetBridge tb =
		bridge.target_view ? bridge.target_view() : SidecarTargetBridge{};
	if (!tb.has_trunk_layers || !tb.target_cfg)
		return fail(-EINVAL, "EAGLE-3 needs a backend that owns the target trunk layers");

	Eagle3ModelStore store;
	std::string sub_err;
	rc = store.open(dir, tb.target_cfg->n_layers, &sub_err);
	if (rc != 0)
		return fail(rc, "EAGLE-3 checkpoint '" + dir + "': " + sub_err);

	sidecar_metal_internal::MetalEagle3 fresh;
	rc = build_eagle3(store, tb, fresh, &sub_err);
	if (rc != 0) {
		release_eagle3(fresh);
		return fail(rc, sub_err);
	}
	release_eagle3(e3);
	e3 = std::move(fresh);
	fresh = sidecar_metal_internal::MetalEagle3{};
	if (bridge.on_drafter_loaded)
		bridge.on_drafter_loaded(e3.cfg.target_layer_ids);
	else
		invalidate_tap_stage();
	rt.flush_residency();
	return 0;
}

} /* namespace cinder */
