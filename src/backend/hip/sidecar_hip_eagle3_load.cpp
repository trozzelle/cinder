/*
 * Cinder: backend/hip/sidecar_hip_eagle3_load.cpp
 *
 * EAGLE-3 speculative drafter lifecycle for SidecarHipHost: kernel resolution,
 * KV/draft scratch growth, checkpoint validation, weight upload, and loading.
 */

#include "backend/hip/sidecar_hip.h"

#include "backend/hip/hip_runtime.h"
#include "backend/hip/internal/sidecar_hip_internal.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/model_config.h"
#include "formats/eagle3_model.h"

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

int SidecarHipHost::resolve_eagle3_kernels(bool tap_capture_ready, std::string *err)
{
	if (fn_e3_concat_norm_ && fn_e3_kv_append_ && fn_e3_causal_gqa_ && fn_e3_argmax_d2t_ &&
	    (tap_capture_ready || tap_capture_resolved_) && fn_d2_head_norm_rope_) {
		return 0;
	}
	if (!rt_.ready() || !rt_.module())
		return set_err(err, -ENOTSUP, "SidecarHipHost: HIP module is not loaded");
	if (int trc = resolve_tap_capture_kernel(tap_capture_ready, err); trc != 0)
		return trc;
	if (int rrc = resolve_head_norm_rope_kernel(err); rrc != 0)
		return rrc;
	hipFunction_t fn_cat = nullptr, fn_kv = nullptr, fn_gqa = nullptr, fn_arg = nullptr;
	const struct {
		const char *name;
		hipFunction_t *out;
	} kE3Specs[] = {
		{"eagle3_concat_norm", &fn_cat},
		{"eagle3_kv_append", &fn_kv},
		{"eagle3_causal_gqa", &fn_gqa},
		{"eagle3_argmax_d2t", &fn_arg},
	};
	for (const auto &s : kE3Specs) {
		if (rt_.get_function(s.name, s.out) != 0 || !*s.out) {
			return set_err(err, -ENOTSUP,
			               std::string("SidecarHipHost: code object lacks '") + s.name +
			                       "' (rebuild r9700_ops.hsaco)");
		}
	}
	fn_e3_concat_norm_ = fn_cat;
	fn_e3_kv_append_ = fn_kv;
	fn_e3_causal_gqa_ = fn_gqa;
	fn_e3_argmax_d2t_ = fn_arg;
	return 0;
}

void SidecarHipHost::release_eagle3(HipEagle3 &m)
{
	if (!m.allocs.empty() && rt_.ready()) {
		if (sync() != 0)
			(void)rt_.sync_stream();
	}
	for (void *&p : m.allocs)
		free_dev(p);
	m = HipEagle3{};
}

void SidecarHipHost::e3_replace_alloc(HipEagle3 &m, void *old_ptr, void *new_ptr) const
{
	for (void *&p : m.allocs) {
		if (p == old_ptr) {
			p = new_ptr;
			free_dev(old_ptr);
			return;
		}
	}
	m.allocs.push_back(new_ptr);
	free_dev(old_ptr);
}

int SidecarHipHost::ensure_eagle3_kv_cap(uint32_t need_len)
{
	if (need_len <= e3_.kv_cap)
		return 0;
	if (need_len > e3_.cfg.max_position_embeddings)
		return -ERANGE;
	uint32_t new_cap = std::max<uint32_t>(256u, e3_.kv_cap);
	while (new_cap < need_len) {
		if (new_cap > e3_.cfg.max_position_embeddings / 2u) {
			new_cap = e3_.cfg.max_position_embeddings;
			break;
		}
		new_cap *= 2u;
	}
	new_cap = std::min(new_cap, e3_.cfg.max_position_embeddings);

	const size_t new_bytes = static_cast<size_t>(new_cap) * e3_.kv_dim * sizeof(float);
	const size_t L = e3_.layers.size();
	std::vector<void *> new_k(L, nullptr);
	std::vector<void *> new_v(L, nullptr);
	auto free_tmp = [&]() {
		for (void *&p : new_k)
			free_dev(p);
		for (void *&p : new_v)
			free_dev(p);
	};
	for (size_t l = 0u; l < L; l++) {
		new_k[l] = alloc_dev(new_bytes);
		new_v[l] = alloc_dev(new_bytes);
		if (!new_k[l] || !new_v[l]) {
			free_tmp();
			return -ENOMEM;
		}
	}
	int rc = 0;
	if (e3_.kv_len > 0u) {
		const size_t copy_bytes =
			static_cast<size_t>(e3_.kv_len) * e3_.kv_dim * sizeof(float);
		for (size_t l = 0u; l < L && rc == 0; l++) {
			rc = memcpy_async(new_k[l], e3_.layers[l].k_cache, copy_bytes,
			                  kHipMemcpyDeviceToDevice);
			if (rc == 0) {
				rc = memcpy_async(new_v[l], e3_.layers[l].v_cache, copy_bytes,
				                  kHipMemcpyDeviceToDevice);
			}
		}
	}
	if (rc == 0)
		rc = sync();
	if (rc != 0) {
		(void)sync();
		free_tmp();
		return rc;
	}
	for (size_t l = 0u; l < L; l++) {
		e3_replace_alloc(e3_, e3_.layers[l].k_cache, new_k[l]);
		e3_replace_alloc(e3_, e3_.layers[l].v_cache, new_v[l]);
		e3_.layers[l].k_cache = new_k[l];
		e3_.layers[l].v_cache = new_v[l];
	}
	e3_.kv_cap = new_cap;
	return 0;
}

int SidecarHipHost::ensure_eagle3_draft_cap(uint32_t need_steps)
{
	if (need_steps <= e3_.draft_cap)
		return 0;
	uint32_t new_cap = std::max<uint32_t>(kEagle3DefaultDraftSteps, e3_.draft_cap);
	while (new_cap < need_steps) {
		if (new_cap > std::numeric_limits<uint32_t>::max() / 2u) {
			new_cap = need_steps;
			break;
		}
		new_cap *= 2u;
	}
	void *new_out_tok = alloc_dev(static_cast<size_t>(new_cap) * sizeof(int32_t));
	void *new_logits = alloc_dev(static_cast<size_t>(new_cap) * e3_.DV * sizeof(float));
	if (!new_out_tok || !new_logits) {
		free_dev(new_out_tok);
		free_dev(new_logits);
		return -ENOMEM;
	}
	const int rc = sync();
	if (rc != 0) {
		free_dev(new_out_tok);
		free_dev(new_logits);
		return rc;
	}
	e3_replace_alloc(e3_, e3_.out_tok, new_out_tok);
	e3_replace_alloc(e3_, e3_.logits_steps, new_logits);
	e3_.out_tok = new_out_tok;
	e3_.logits_steps = new_logits;
	e3_.draft_cap = new_cap;
	return 0;
}

int SidecarHipHost::build_eagle3(const TargetView &tv, const Eagle3ModelStore &store, HipEagle3 &m,
                                 std::string *err) const
{
	if (!tv.bridge.target_cfg)
		return set_err(err, -EINVAL, "EAGLE-3: target config is unavailable");
	const ModelConfig &tcfg = *tv.bridge.target_cfg;
	const Eagle3Config &c = store.config();
	const Eagle3Weights &w = store.weights();

	const uint32_t V = tcfg.vocab_size;
	const uint32_t H = c.hidden_size;
	const uint32_t DV = (c.draft_vocab_size > 0u) ? c.draft_vocab_size : V;
	const uint32_t n_taps = static_cast<uint32_t>(c.target_layer_ids.size());
	if (V == 0u || H == 0u || c.intermediate_size == 0u || c.num_hidden_layers == 0u ||
	    c.num_attn_heads == 0u || c.num_kv_heads == 0u ||
	    (c.num_attn_heads % c.num_kv_heads) != 0u || c.head_dim == 0u ||
	    (c.head_dim & 1u) != 0u || c.head_dim > kEagle3MaxHeadDim || n_taps == 0u ||
	    c.max_position_embeddings == 0u || !std::isfinite(c.rms_eps) || c.rms_eps <= 0.0f ||
	    !std::isfinite(c.rope_theta) || c.rope_theta <= 0.0f) {
		return set_err(err, -EINVAL,
		               "EAGLE-3 config is invalid or outside the HIP drafter limits");
	}
	if (!c.rope_neox)
		return set_err(err, -ENOTSUP, "EAGLE-3 HIP drafter requires NeoX RoPE");
	if (c.vocab_size != 0u && c.vocab_size != V) {
		return set_err(err, -EINVAL,
		               "EAGLE-3 vocab_size " + std::to_string(c.vocab_size) +
		                       " != target vocab_size " + std::to_string(V));
	}
	if (DV == 0u || DV > V)
		return set_err(err, -EINVAL, "EAGLE-3 draft_vocab_size out of range");
	if (w.target_hidden_size != tcfg.d_model) {
		return set_err(err, -EINVAL,
		               "EAGLE-3 target_hidden_size " +
		                       std::to_string(w.target_hidden_size) +
		                       " != target d_model " + std::to_string(tcfg.d_model));
	}
	if (c.target_layer_ids.size() != w.n_taps) {
		return set_err(err, -EINVAL,
		               "EAGLE-3 target_layer_ids count does not match fc.weight tap count");
	}
	for (uint32_t id : c.target_layer_ids) {
		if (id < tv.bridge.layer_start || id >= tv.bridge.layer_end) {
			return set_err(err, -EINVAL,
			               "EAGLE-3 target layer " + std::to_string(id) +
			                       " is not an owned trunk layer [" +
			                       std::to_string(tv.bridge.layer_start) + ", " +
			                       std::to_string(tv.bridge.layer_end) + ")");
		}
	}
	if (bridge_.validate_tap_layers) {
		std::string why;
		if (bridge_.validate_tap_layers(bridge_.ctx, c.target_layer_ids, &why) != 0)
			return set_err(err, -ENOTSUP, "EAGLE-3 target_layer_ids: " + why);
	}

	const uint64_t q_dim64 = static_cast<uint64_t>(c.num_attn_heads) * c.head_dim;
	const uint64_t kv_dim64 = static_cast<uint64_t>(c.num_kv_heads) * c.head_dim;
	const uint64_t fc_in64 = static_cast<uint64_t>(n_taps) * w.target_hidden_size;
	const uint64_t lim = std::numeric_limits<uint32_t>::max();
	if (q_dim64 > lim || kv_dim64 > lim || fc_in64 > lim ||
	    static_cast<uint64_t>(V) * H > lim * 8ull ||
	    static_cast<uint64_t>(DV) * H > lim * 8ull) {
		return set_err(err, -EINVAL, "EAGLE-3 dimensions overflow 32-bit kernel indexing");
	}
	if (w.layers.size() != c.num_hidden_layers || w.fc_w.empty() || w.norm_w.empty())
		return set_err(err, -EINVAL, "incomplete EAGLE-3 weights");

	if (DV < V && w.d2t_target_ids.size() != DV) {
		return set_err(err, -EINVAL,
		               "compressed EAGLE-3 draft_vocab_size requires d2t mapping table");
	}
	if (!w.d2t_target_ids.empty()) {
		if (w.d2t_target_ids.size() != DV) {
			return set_err(err, -EINVAL,
			               "EAGLE-3 d2t table length != draft_vocab_size");
		}
		for (int32_t tid : w.d2t_target_ids) {
			if (tid < 0 || static_cast<uint32_t>(tid) >= V) {
				return set_err(err, -EINVAL,
				               "EAGLE-3 d2t target token ID out of vocab bounds");
			}
		}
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
			               "EAGLE-3 checkpoint has no embed_tokens and no target "
			               "embedding of its width");
		}
		if (!qreg_.supports_embed(*target_embed)) {
			return set_err(err, -ENOTSUP,
			               "EAGLE-3: target embed_tokens format does not support HIP "
			               "embedding lookup");
		}
	}
	if (!own_head) {
		if (DV != V) {
			return set_err(err, -EINVAL,
			               "EAGLE-3 compressed draft_vocab_size requires its own "
			               "lm_head.weight");
		}
		if (!(same_width && target_head && target_head->valid() && target_head->K == H &&
		      target_head->R == V)) {
			return set_err(err, -EINVAL,
			               "EAGLE-3 checkpoint has no lm_head and no target lm_head of "
			               "its width");
		}
	}
	if ((own_embed && w.embed_tokens_w.size() != static_cast<size_t>(V) * H) ||
	    (own_head && w.lm_head_w.size() != static_cast<size_t>(DV) * H)) {
		return set_err(err, -EINVAL, "EAGLE-3 embed_tokens / lm_head size mismatch");
	}

	for (uint32_t l = 0u; l < c.num_hidden_layers; l++) {
		const Eagle3LayerWeights &lw = w.layers[l];
		const bool valid_in = (l == 0u) ? (lw.attn_in_dim == 2u * H || lw.attn_in_dim == H)
		                                : (lw.attn_in_dim == H);
		if (!valid_in) {
			return set_err(err, -EINVAL,
			               "EAGLE-3 invalid self_attn input width on layer " +
			                       std::to_string(l));
		}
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
	                              std::max<uint32_t>(tv.bridge.max_seq_len, 256u));
	m.kv_len = 0u;
	m.draft_cap = kEagle3DefaultDraftSteps;
	m.has_seed_hidden = false;
	m.own_embed = own_embed;
	m.own_head = own_head;
	m.host_d2t = w.d2t_target_ids;

	int rc = drafter_upload_f16_matrix(m.allocs, w.fc_w, static_cast<uint32_t>(fc_in64), H,
	                                   m.fc);
	if (rc == 0)
		rc = drafter_upload_f32(m.allocs, w.fc_b, H, m.fc_b);
	if (rc == 0)
		rc = drafter_upload_f32(m.allocs, w.norm_w, H, m.norm_w);
	if (rc == 0 && !w.d2t_target_ids.empty()) {
		rc = upload_raw_dev_rc(w.d2t_target_ids.data(),
		                       w.d2t_target_ids.size() * sizeof(int32_t), m.d2t_dev);
		if (rc == 0)
			m.allocs.push_back(m.d2t_dev);
	}
	if (rc != 0)
		return set_err(err, rc, "EAGLE-3: uploading fc / norm / d2t weights failed");

	const size_t kv_bytes = static_cast<size_t>(m.kv_cap) * m.kv_dim * sizeof(float);
	m.layers.resize(c.num_hidden_layers);
	for (uint32_t l = 0u; l < c.num_hidden_layers && rc == 0; l++) {
		const Eagle3LayerWeights &lw = w.layers[l];
		HipEagle3Layer &el = m.layers[l];
		el.attn_in_dim = lw.attn_in_dim;
		rc = drafter_upload_f32(m.allocs, lw.input_layernorm_w, H, el.input_ln_w);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.hidden_norm_w, H, el.hidden_norm_w);
		if (rc == 0) {
			rc = drafter_upload_f32(m.allocs, lw.post_attention_layernorm_w, H,
			                        el.post_ln_w);
		}
		if (rc == 0) {
			rc = drafter_upload_f16_matrix(m.allocs, lw.q_proj_w, lw.attn_in_dim,
			                               m.q_dim, el.q_proj);
		}
		if (rc == 0) {
			rc = drafter_upload_f16_matrix(m.allocs, lw.k_proj_w, lw.attn_in_dim,
			                               m.kv_dim, el.k_proj);
		}
		if (rc == 0) {
			rc = drafter_upload_f16_matrix(m.allocs, lw.v_proj_w, lw.attn_in_dim,
			                               m.kv_dim, el.v_proj);
		}
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.o_proj_w, m.q_dim, H,
			                               el.o_proj);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.q_bias, m.q_dim, el.q_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.k_bias, m.kv_dim, el.k_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.v_bias, m.kv_dim, el.v_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.o_bias, H, el.o_bias);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.q_norm_w, m.head_dim, el.q_norm_w);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, lw.k_norm_w, m.head_dim, el.k_norm_w);
		if (rc == 0) {
			rc = drafter_upload_f16_matrix(m.allocs, lw.gate_proj_w, H, m.I,
			                               el.gate_proj);
		}
		if (rc == 0)
			rc = drafter_upload_f16_matrix(m.allocs, lw.up_proj_w, H, m.I, el.up_proj);
		if (rc == 0) {
			rc = drafter_upload_f16_matrix(m.allocs, lw.down_proj_w, m.I, H,
			                               el.down_proj);
		}
		if (rc == 0) {
			el.k_cache = drafter_alloc(m.allocs, kv_bytes);
			el.v_cache = drafter_alloc(m.allocs, kv_bytes);
			if (!el.k_cache || !el.v_cache)
				rc = -ENOMEM;
		}
	}
	if (rc != 0)
		return set_err(err, rc, "EAGLE-3: uploading layer weights failed (device memory?)");

	if (own_embed) {
		rc = drafter_upload_f16_matrix(m.allocs, w.embed_tokens_w, H, V, m.embed);
		if (rc != 0)
			return set_err(err, rc, "EAGLE-3: uploading embed_tokens failed");
		if (!qreg_.supports_embed(m.embed)) {
			return set_err(err, -ENOTSUP,
			               "EAGLE-3: embed_tokens format does not support HIP "
			               "embedding lookup");
		}
	}
	if (own_head) {
		rc = drafter_build_head(tv, m.allocs, w.lm_head_w, DV, H, m.head, m.head_codes2,
		                        m.head_scales2, m.head_2b);
		if (rc != 0)
			return set_err(err, rc, "EAGLE-3: uploading lm_head failed");
	}

	const size_t C = kEagle3IngestChunk;
	const size_t fsz = sizeof(float);
	struct Scratch {
		void **slot;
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
		{&m.tok_ids, C * sizeof(int32_t)},
		{&m.out_tok, static_cast<size_t>(m.draft_cap) * sizeof(int32_t)},
		{&m.logits_steps, static_cast<size_t>(m.draft_cap) * DV * fsz},
	};
	for (const Scratch &s : scratch) {
		*s.slot = drafter_alloc(m.allocs, s.bytes);
		if (!*s.slot)
			return set_err(err, -ENOMEM,
			               "EAGLE-3: out of device memory for drafter scratch");
	}
	m.loaded = true;
	return 0;
}

int SidecarHipHost::load_eagle3_drafter(const std::string &dir, std::string *err)
{
	if (!rt_.ready())
		return set_err(err, -ENODEV, "SidecarHipHost: runtime is not initialized");
	if (int brc = rt_.bind_current_thread(err); brc != 0)
		return brc;

	TargetView tv = snapshot_target();
	if (!tv.bridge.has_trunk_layers || !tv.bridge.target_cfg) {
		return set_err(err, -EINVAL,
		               "EAGLE-3 needs a backend that owns the target trunk layers");
	}
	if (d2_.loaded)
		return set_err(err, -EBUSY,
		               "cannot load EAGLE-3 while a DFlash2 drafter is loaded");

	if (int krc = resolve_core_kernels(tv.kernels, err); krc != 0)
		return krc;
	int rc = resolve_eagle3_kernels(tv.tap_capture_ready, err);
	if (rc != 0)
		return rc;
	if (int drc = ensure_dummy_buf(tv.dummy_buf, err); drc != 0)
		return drc;
	tv = snapshot_target();

	Eagle3ModelStore store;
	std::string sub_err;
	rc = store.open(dir, tv.bridge.target_cfg->n_layers, &sub_err);
	if (rc != 0)
		return set_err(err, rc, "EAGLE-3 checkpoint '" + dir + "': " + sub_err);

	HipEagle3 fresh;
	rc = build_eagle3(tv, store, fresh, &sub_err);
	if (rc != 0) {
		release_eagle3(fresh);
		return set_err(err, rc, sub_err);
	}
	release_eagle3(e3_);
	e3_ = std::move(fresh);
	if (bridge_.on_drafter_loaded)
		bridge_.on_drafter_loaded(bridge_.ctx, e3_.cfg.target_layer_ids);
	clear_tap_stage_rows();
	return 0;
}

} /* namespace cinder */
