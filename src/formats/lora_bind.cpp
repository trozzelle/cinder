/*
 * Cinder: formats/lora_bind.cpp
 *
 * Unified 4-quadrant LoRA projection binding resolver across split and fused
 * base weights and adapters (AttnQkv, FfnGateUp, AttnQkvz, SsmBa) with exact
 * per-layer geometry validation.
 */

#include "formats/lora_bind.h"

#include <cerrno>
#include <cmath>
#include <limits>
#include <string>

namespace cinder
{
namespace
{

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool checked_mul_u32(uint32_t a, uint32_t b, uint32_t &out)
{
	const uint64_t p = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
	if (p > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return false;
	out = static_cast<uint32_t>(p);
	return true;
}

bool checked_add_u32(uint32_t a, uint32_t b, uint32_t &out)
{
	const uint64_t s = static_cast<uint64_t>(a) + static_cast<uint64_t>(b);
	if (s > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return false;
	out = static_cast<uint32_t>(s);
	return true;
}

int validate_tensor_payload(const LoraTensor &t, std::string *err)
{
	if (!t.key.valid()) {
		set_err(err, "invalid LoRA tensor key");
		return -EINVAL;
	}
	if (t.rank == 0u || t.in_dim == 0u || t.out_dim == 0u) {
		set_err(err,
		        "LoRA tensor '" + t.canonical_name + "' has zero rank or zero dimension");
		return -EINVAL;
	}
	if (!std::isfinite(t.base_scale)) {
		set_err(err, "LoRA tensor '" + t.canonical_name + "' has non-finite base_scale");
		return -EINVAL;
	}
	uint64_t a_need = 0u, b_need = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(t.rank), static_cast<uint64_t>(t.in_dim),
	                           &a_need) ||
	    __builtin_mul_overflow(static_cast<uint64_t>(t.out_dim), static_cast<uint64_t>(t.rank),
	                           &b_need) ||
	    t.a_f16.size() != a_need || t.b_f16.size() != b_need) {
		set_err(err, "LoRA tensor '" + t.canonical_name +
		                     "' payload length does not match dimensions");
		return -EINVAL;
	}
	return 0;
}

int emit_single_slice(const LoraTensor &t, LoraSlotKey base_key, uint32_t out_offset,
                      uint32_t expected_out_dim, std::vector<BoundLoraSlice> &out,
                      const char *mismatch_msg, std::string *err)
{
	if (expected_out_dim == 0u || t.out_dim != expected_out_dim) {
		set_err(err, mismatch_msg);
		return -EINVAL;
	}
	BoundLoraSlice s{};
	s.base_key = base_key;
	s.in_dim = t.in_dim;
	s.out_dim = expected_out_dim;
	s.out_offset = out_offset;
	s.b_row_offset = 0u;
	out.push_back(s);
	return 0;
}

} /* namespace */

LayerProjectionLayout make_layer_projection_layout(const ModelConfig &cfg, int32_t layer_idx,
                                                   bool qkv_fused, bool gate_up_fused,
                                                   bool qkvz_fused, bool ba_fused)
{
	LayerProjectionLayout layout{};
	layout.d_model = cfg.d_model;
	layout.qkv_fused = qkv_fused;
	layout.gate_up_fused = gate_up_fused;
	layout.qkvz_fused = qkvz_fused;
	layout.ba_fused = ba_fused;
	if (layer_idx < 0 || static_cast<uint32_t>(layer_idx) >= cfg.n_layers)
		return layout;

	layout.layer_idx = layer_idx;
	const uint32_t l = static_cast<uint32_t>(layer_idx);
	const LayerKind kind = cfg.layer_kind(l);
	layout.is_linear_attn = (kind == LayerKind::LinearAttention);
	layout.d_ff = cfg.d_ff_for_layer(l);
	layout.ssm_qkv_dim = cfg.ssm_qkv_dim;
	layout.ssm_inner_dim = cfg.ssm_inner_dim;
	layout.ssm_val_heads = cfg.ssm_val_heads;

	uint32_t q_dim = 0u;
	uint32_t kv_dim = 0u;
	if (kind == LayerKind::KdaLinearAttention) {
		uint32_t kda_w = 0u;
		if (checked_mul_u32(cfg.glm5.kda.num_heads, cfg.glm5.kda.head_dim, kda_w)) {
			q_dim = kda_w;
			kv_dim = kda_w;
		}
	} else {
		const uint32_t hd = cfg.head_dim_for_layer(l);
		const uint32_t n_kv = cfg.n_kv_heads_for_layer(l);
		if ((kind == LayerKind::DsaMla || cfg.mla.kv_lora_rank > 0u) &&
		    cfg.mla.q_lora_rank == 0u && cfg.mla.qk_head_dim() > 0u) {
			(void)checked_mul_u32(cfg.n_heads, cfg.mla.qk_head_dim(), q_dim);
		} else {
			const uint32_t q_mult = cfg.has_attn_output_gate ? 2u : 1u;
			uint32_t base_q = 0u;
			if (checked_mul_u32(cfg.n_heads, hd, base_q))
				(void)checked_mul_u32(base_q, q_mult, q_dim);
		}
		(void)checked_mul_u32(n_kv, hd, kv_dim);
	}
	layout.q_dim = q_dim;
	layout.kv_dim = kv_dim;
	return layout;
}

int resolve_lora_bindings_for_tensor(const LoraTensor &t, const LayerProjectionLayout &layout,
                                     std::vector<BoundLoraSlice> &out, std::string *err)
{
	out.clear();
	int rc = validate_tensor_payload(t, err);
	if (rc != 0)
		return rc;

	if (t.key.target == LoraTarget::AttnKvB) {
		set_err(err, "LoRA target 'attn_kv_b' (MLA split k_b/v_b projection) is not "
		             "supported at runtime");
		return -ENOTSUP;
	}

	if (t.key.target == LoraTarget::LmHead) {
		BoundLoraSlice s{};
		s.base_key = t.key;
		s.in_dim = t.in_dim;
		s.out_dim = t.out_dim;
		out.push_back(s);
		return 0;
	}

	if (layout.layer_idx < 0 || t.key.layer_idx != layout.layer_idx) {
		set_err(err, "LoRA tensor layer index does not match LayerProjectionLayout");
		return -EINVAL;
	}
	const int32_t lid = t.key.layer_idx;

	/* 1. Linear-attention QKVZ group: [attn_qkv (ssm_qkv_dim) | attn_gate (ssm_inner_dim)]. */
	if (layout.is_linear_attn &&
	    (t.key.target == LoraTarget::AttnQkv || t.key.target == LoraTarget::AttnGate ||
	     t.key.target == LoraTarget::AttnQkvz)) {
		uint32_t total_qkvz = 0u;
		if (layout.ssm_qkv_dim == 0u || layout.ssm_inner_dim == 0u ||
		    !checked_add_u32(layout.ssm_qkv_dim, layout.ssm_inner_dim, total_qkvz)) {
			set_err(err, "invalid linear-attention QKVZ dimensions in layout");
			return -EINVAL;
		}
		if (t.key.target == LoraTarget::AttnQkvz) {
			if (t.out_dim != total_qkvz) {
				set_err(err, "LoRA attn_qkvz out_dim must equal ssm_qkv_dim + "
				             "ssm_inner_dim");
				return -EINVAL;
			}
			if (layout.qkvz_fused) {
				return emit_single_slice(t, LoraSlotKey{lid, LoraTarget::AttnQkvz},
				                         0u, total_qkvz, out,
				                         "LoRA attn_qkvz out_dim mismatch", err);
			}
			out.push_back(BoundLoraSlice{LoraSlotKey{lid, LoraTarget::AttnQkv},
			                             t.in_dim, layout.ssm_qkv_dim, 0u, 0u});
			out.push_back(BoundLoraSlice{LoraSlotKey{lid, LoraTarget::AttnGate},
			                             t.in_dim, layout.ssm_inner_dim, 0u,
			                             layout.ssm_qkv_dim});
			return 0;
		}
		if (t.key.target == LoraTarget::AttnQkv) {
			const LoraSlotKey dst = layout.qkvz_fused
			                                ? LoraSlotKey{lid, LoraTarget::AttnQkvz}
			                                : LoraSlotKey{lid, LoraTarget::AttnQkv};
			return emit_single_slice(t, dst, 0u, layout.ssm_qkv_dim, out,
			                         "LoRA attn_qkv out_dim mismatch against "
			                         "linear-attention ssm_qkv_dim",
			                         err);
		}
		const LoraSlotKey dst = layout.qkvz_fused ? LoraSlotKey{lid, LoraTarget::AttnQkvz}
		                                          : LoraSlotKey{lid, LoraTarget::AttnGate};
		const uint32_t off = layout.qkvz_fused ? layout.ssm_qkv_dim : 0u;
		return emit_single_slice(t, dst, off, layout.ssm_inner_dim, out,
		                         "LoRA attn_gate out_dim mismatch against "
		                         "linear-attention ssm_inner_dim",
		                         err);
	}

	/* Non-linear-attention layer cannot accept AttnQkvz. */
	if (t.key.target == LoraTarget::AttnQkvz) {
		set_err(err, "LoRA target 'attn_qkvz' requires a linear-attention layer");
		return -EINVAL;
	}

	/* 2. Full-attention QKV group: [attn_q (q_dim) | attn_k (kv_dim) | attn_v (kv_dim)]. */
	if (!layout.is_linear_attn &&
	    (t.key.target == LoraTarget::AttnQ || t.key.target == LoraTarget::AttnK ||
	     t.key.target == LoraTarget::AttnV || t.key.target == LoraTarget::AttnQkv)) {
		if (t.key.target == LoraTarget::AttnQkv) {
			uint32_t two_kv = 0u, total_qkv = 0u;
			if (layout.q_dim == 0u || layout.kv_dim == 0u ||
			    !checked_add_u32(layout.kv_dim, layout.kv_dim, two_kv) ||
			    !checked_add_u32(layout.q_dim, two_kv, total_qkv)) {
				set_err(err, "invalid attention QKV dimensions in layout");
				return -EINVAL;
			}
			if (t.out_dim != total_qkv) {
				set_err(err, "LoRA attn_qkv out_dim must equal q_dim + 2 * kv_dim");
				return -EINVAL;
			}
			if (layout.qkv_fused) {
				return emit_single_slice(t, LoraSlotKey{lid, LoraTarget::AttnQkv},
				                         0u, total_qkv, out,
				                         "LoRA attn_qkv out_dim mismatch", err);
			}
			out.push_back(BoundLoraSlice{LoraSlotKey{lid, LoraTarget::AttnQ}, t.in_dim,
			                             layout.q_dim, 0u, 0u});
			out.push_back(BoundLoraSlice{LoraSlotKey{lid, LoraTarget::AttnK}, t.in_dim,
			                             layout.kv_dim, 0u, layout.q_dim});
			out.push_back(BoundLoraSlice{LoraSlotKey{lid, LoraTarget::AttnV}, t.in_dim,
			                             layout.kv_dim, 0u,
			                             layout.q_dim + layout.kv_dim});
			return 0;
		}
		if (layout.qkv_fused) {
			uint32_t q_plus_kv = 0u;
			if (layout.q_dim == 0u || layout.kv_dim == 0u ||
			    !checked_add_u32(layout.q_dim, layout.kv_dim, q_plus_kv)) {
				set_err(err, "invalid fused attention QKV dimensions in layout");
				return -EINVAL;
			}
			const LoraSlotKey dst{lid, LoraTarget::AttnQkv};
			if (t.key.target == LoraTarget::AttnQ) {
				return emit_single_slice(
					t, dst, 0u, layout.q_dim, out,
					"LoRA attn_q out_dim mismatch against fused attn_qkv", err);
			}
			if (t.key.target == LoraTarget::AttnK) {
				return emit_single_slice(
					t, dst, layout.q_dim, layout.kv_dim, out,
					"LoRA attn_k out_dim mismatch against fused attn_qkv", err);
			}
			return emit_single_slice(
				t, dst, q_plus_kv, layout.kv_dim, out,
				"LoRA attn_v out_dim mismatch against fused attn_qkv", err);
		}
		const uint32_t exp_dim =
			(t.key.target == LoraTarget::AttnQ) ? layout.q_dim : layout.kv_dim;
		return emit_single_slice(t, t.key, 0u, exp_dim, out,
		                         "LoRA attention Q/K/V out_dim mismatch against layer",
		                         err);
	}

	/* 3. FFN Gate/Up group: [ffn_gate (d_ff) | ffn_up (d_ff)]. */
	if (t.key.target == LoraTarget::FfnGate || t.key.target == LoraTarget::FfnUp ||
	    t.key.target == LoraTarget::FfnGateUp) {
		uint32_t two_ff = 0u;
		if (layout.d_ff == 0u || !checked_add_u32(layout.d_ff, layout.d_ff, two_ff)) {
			set_err(err, "invalid FFN d_ff dimension in layout");
			return -EINVAL;
		}
		if (t.key.target == LoraTarget::FfnGateUp) {
			if (t.out_dim != two_ff) {
				set_err(err, "LoRA ffn_gate_up out_dim must equal 2 * d_ff");
				return -EINVAL;
			}
			if (layout.gate_up_fused) {
				return emit_single_slice(t, LoraSlotKey{lid, LoraTarget::FfnGateUp},
				                         0u, two_ff, out,
				                         "LoRA ffn_gate_up out_dim mismatch", err);
			}
			out.push_back(BoundLoraSlice{LoraSlotKey{lid, LoraTarget::FfnGate},
			                             t.in_dim, layout.d_ff, 0u, 0u});
			out.push_back(BoundLoraSlice{LoraSlotKey{lid, LoraTarget::FfnUp}, t.in_dim,
			                             layout.d_ff, 0u, layout.d_ff});
			return 0;
		}
		const LoraSlotKey dst =
			layout.gate_up_fused ? LoraSlotKey{lid, LoraTarget::FfnGateUp} : t.key;
		const uint32_t off = (layout.gate_up_fused && t.key.target == LoraTarget::FfnUp)
		                             ? layout.d_ff
		                             : 0u;
		return emit_single_slice(t, dst, off, layout.d_ff, out,
		                         "LoRA ffn_gate/ffn_up out_dim mismatch against layer d_ff",
		                         err);
	}

	/* 4. GDN Beta/Alpha group: [ssm_beta (ssm_val_heads) | ssm_alpha (ssm_val_heads)]. */
	if (t.key.target == LoraTarget::SsmBeta || t.key.target == LoraTarget::SsmAlpha ||
	    t.key.target == LoraTarget::SsmBa) {
		uint32_t two_vh = 0u;
		if (layout.ssm_val_heads == 0u ||
		    !checked_add_u32(layout.ssm_val_heads, layout.ssm_val_heads, two_vh)) {
			set_err(err, "invalid ssm_val_heads dimension in layout");
			return -EINVAL;
		}
		if (t.key.target == LoraTarget::SsmBa) {
			if (t.out_dim != two_vh) {
				set_err(err, "LoRA ssm_ba out_dim must equal 2 * ssm_val_heads");
				return -EINVAL;
			}
			if (layout.ba_fused) {
				return emit_single_slice(t, LoraSlotKey{lid, LoraTarget::SsmBa}, 0u,
				                         two_vh, out,
				                         "LoRA ssm_ba out_dim mismatch", err);
			}
			out.push_back(BoundLoraSlice{LoraSlotKey{lid, LoraTarget::SsmBeta},
			                             t.in_dim, layout.ssm_val_heads, 0u, 0u});
			out.push_back(BoundLoraSlice{LoraSlotKey{lid, LoraTarget::SsmAlpha},
			                             t.in_dim, layout.ssm_val_heads, 0u,
			                             layout.ssm_val_heads});
			return 0;
		}
		const LoraSlotKey dst =
			layout.ba_fused ? LoraSlotKey{lid, LoraTarget::SsmBa} : t.key;
		const uint32_t off = (layout.ba_fused && t.key.target == LoraTarget::SsmAlpha)
		                             ? layout.ssm_val_heads
		                             : 0u;
		return emit_single_slice(
			t, dst, off, layout.ssm_val_heads, out,
			"LoRA ssm_beta/ssm_alpha out_dim mismatch against ssm_val_heads", err);
	}

	/* 5. All other direct targets (AttnO, AttnQA, AttnQB, AttnKvAMqa, FfnDown, SsmOut, etc.). */
	BoundLoraSlice s{};
	s.base_key = t.key;
	s.in_dim = t.in_dim;
	s.out_dim = t.out_dim;
	out.push_back(s);
	return 0;
}

bool resolve_lora_target_for_model(const LoraTensor &t, const ModelConfig &cfg,
                                   bool layer_has_fused_qkv, bool layer_has_fused_gate_up,
                                   ResolvedLoraTarget &out, std::string *err,
                                   bool layer_has_fused_qkvz)
{
	out = ResolvedLoraTarget{};
	if (!t.key.valid()) {
		set_err(err, "invalid LoRA tensor key");
		return false;
	}
	if (t.key.layer_idx >= 0 && static_cast<uint32_t>(t.key.layer_idx) >= cfg.n_layers) {
		set_err(err, "LoRA layer index out of bounds");
		return false;
	}

	const uint32_t l = (t.key.layer_idx >= 0) ? static_cast<uint32_t>(t.key.layer_idx) : 0u;
	if (layer_has_fused_qkv &&
	    (t.key.target == LoraTarget::AttnQ || t.key.target == LoraTarget::AttnK ||
	     t.key.target == LoraTarget::AttnV)) {
		const uint32_t hd = cfg.head_dim_for_layer(l);
		const uint32_t q_mult = cfg.has_attn_output_gate ? 2u : 1u;
		const uint32_t q_dim = cfg.n_heads * hd * q_mult;
		const uint32_t kv_dim = cfg.n_kv_heads_for_layer(l) * hd;
		out.base_key = LoraSlotKey{t.key.layer_idx, LoraTarget::AttnQkv};
		if (t.key.target == LoraTarget::AttnQ) {
			if (t.out_dim != q_dim) {
				set_err(err, "LoRA attn_q out_dim mismatch against fused attn_qkv");
				return false;
			}
			out.out_offset = 0u;
		} else if (t.key.target == LoraTarget::AttnK) {
			if (t.out_dim != kv_dim) {
				set_err(err, "LoRA attn_k out_dim mismatch against fused attn_qkv");
				return false;
			}
			out.out_offset = q_dim;
		} else {
			if (t.out_dim != kv_dim) {
				set_err(err, "LoRA attn_v out_dim mismatch against fused attn_qkv");
				return false;
			}
			out.out_offset = q_dim + kv_dim;
		}
		out.out_dim = t.out_dim;
		return true;
	}

	if (layer_has_fused_qkvz &&
	    (t.key.target == LoraTarget::AttnQkv || t.key.target == LoraTarget::AttnGate)) {
		const uint32_t qkv_dim = cfg.ssm_qkv_dim;
		const uint32_t inner_dim = cfg.ssm_inner_dim;
		out.base_key = LoraSlotKey{t.key.layer_idx, LoraTarget::AttnQkv};
		if (t.key.target == LoraTarget::AttnQkv) {
			if (t.out_dim != qkv_dim) {
				set_err(err,
				        "LoRA attn_qkv out_dim mismatch against fused attn_qkvz");
				return false;
			}
			out.out_offset = 0u;
		} else {
			if (t.out_dim != inner_dim) {
				set_err(err,
				        "LoRA attn_gate out_dim mismatch against fused attn_qkvz");
				return false;
			}
			out.out_offset = qkv_dim;
		}
		out.out_dim = t.out_dim;
		return true;
	}

	if (layer_has_fused_gate_up &&
	    (t.key.target == LoraTarget::FfnGate || t.key.target == LoraTarget::FfnUp)) {
		const uint32_t d_ff = cfg.d_ff_for_layer(l);
		if (t.out_dim != d_ff) {
			set_err(err,
			        "LoRA ffn_gate/ffn_up out_dim mismatch against fused ffn_gate_up");
			return false;
		}
		out.base_key = LoraSlotKey{t.key.layer_idx, LoraTarget::FfnGateUp};
		out.out_offset = (t.key.target == LoraTarget::FfnGate) ? 0u : d_ff;
		out.out_dim = d_ff;
		return true;
	}

	out.base_key = t.key;
	out.out_offset = 0u;
	out.out_dim = t.out_dim;
	return true;
}

} /* namespace cinder */
