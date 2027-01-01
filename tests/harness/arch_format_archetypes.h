/*
 * Cinder: tests/harness/arch_format_archetypes.h
 *
 * Shared composite hostile-dimension micro-archetype builders for the
 * cross-architecture x format x backend differential matrix tests:
 *   1. Archetype 1 (Hybrid Linear+Full+QSA+mHC+MoE): Qwen4Exp, d_model=128,
 *      n_layers=2, seq=5, vocab=137, output-gated Q, idx_qk (128+64),
 *      fused/split qkvz + ba (ssm_val_heads=32 or 24), non-interleaved MoE
 *      gate_up_exps + shared_gate_up (d_ff_shared=40), mHC hc_mult=4 with
 *      inferred hc_low_rank=0 (low_rank=16), and 4-quadrant LoRA adapters.
 *   2. Archetype 2 (Gemma 4 PLE + AltUp + Laurel): 3D stacked altup_proj /
 *      altup_unembd_proj, 2D & 3D per_layer_model_proj (gemma4_ple_dim=32),
 *      Laurel low-rank residual, vocab=137.
 *   3. Archetype 3 (ModernBERT + Inkling 2): 3-way fused Wqkv ModernBERT
 *      (d_model=128, n_layers=2) and Inkling 2 padded lm_head
 *      (vocab_size=131, vocab_padded=256, n_tokens=3).
 */

#pragma once

#include "core/lora_types.h"
#include "core/model_config.h"
#include "harness/inkling2_synth.h"
#include "harness/synthetic_quant_store.h"
#include "quant/ggml_dequant.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace cinder::test_matrix
{

inline bool all_finite(const std::vector<float> &v)
{
	for (float x : v) {
		if (!std::isfinite(x))
			return false;
	}
	return true;
}

inline float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 1e9f;
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

inline double cosine_sim(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return 0.0;
	double dot = 0.0, na = 0.0, nb = 0.0;
	for (size_t i = 0u; i < a.size(); i++) {
		dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
		na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
		nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
	}
	if (na <= 0.0 || nb <= 0.0)
		return 0.0;
	return dot / std::sqrt(na * nb);
}

inline bool variant_fits_shape(SynthQuantVariant v, uint32_t K, uint32_t R)
{
	switch (v) {
	case SynthQuantVariant::GgmlF32:
	case SynthQuantVariant::GgmlF32Scaled:
	case SynthQuantVariant::Fp8Tiled128:
	case SynthQuantVariant::Fp8OutputVec:
	case SynthQuantVariant::FitqInt8Row:
		return K > 0u && R > 0u;
	case SynthQuantVariant::GgmlQ8_0:
	case SynthQuantVariant::Fp4Mxfp4:
		return (K % 32u) == 0u && R > 0u;
	case SynthQuantVariant::Fp4Nvfp4:
		return (K % 16u) == 0u && R > 0u;
	case SynthQuantVariant::MlxAffine4:
		return (K % 64u) == 0u && R > 0u;
	case SynthQuantVariant::Exl3Mcg:
		return (K % 128u) == 0u && R > 0u;
	case SynthQuantVariant::AwqGemm:
	case SynthQuantVariant::GptqGidx:
		return (K % 32u) == 0u && (R % 8u) == 0u;
	case SynthQuantVariant::AwqGemv:
		return (K % 32u) == 0u && R > 0u;
	case SynthQuantVariant::FitqPacked:
	case SynthQuantVariant::FitqMixedExperts:
		return (K % 16u) == 0u && (R % 16u) == 0u;
	case SynthQuantVariant::FitqPackedRotOut64:
		return (K % 16u) == 0u && (R % 64u) == 0u;
	}
	return false;
}

inline void add_best_fit_2d(SyntheticQuantStore &st, const std::string &name, uint32_t K,
                            uint32_t R, SynthQuantVariant v, uint32_t seed, float scale = 0.08f)
{
	SynthQuantVariant chosen = v;
	if (!variant_fits_shape(chosen, K, R)) {
		if (chosen == SynthQuantVariant::FitqPackedRotOut64 &&
		    variant_fits_shape(SynthQuantVariant::FitqPacked, K, R))
			chosen = SynthQuantVariant::FitqPacked;
		else
			chosen = SynthQuantVariant::GgmlF32;
	}
	st.add_quant_2d(name, K, R, chosen, seed, scale);
}

inline std::vector<uint16_t> det_f16_vec(size_t n, uint32_t seed, float scale = 0.08f)
{
	const std::vector<float> vf = det_f32_vec(n, seed, scale);
	std::vector<uint16_t> out(n);
	for (size_t i = 0u; i < n; i++)
		out[i] = f32_to_f16(vf[i]);
	return out;
}

struct Archetype1Opts {
	SynthQuantVariant variant = SynthQuantVariant::GgmlQ8_0;
	SynthQuantVariant moe_variant = SynthQuantVariant::GgmlQ8_0;
	SynthQuantVariant embed_variant = SynthQuantVariant::GgmlF32;
	uint32_t ssm_val_heads = 24u; /* 32 for FITQ rot_out=64 valid parent; 24 for non-FITQ */
	bool fused_qkv = false;       /* false: output-gated split Q + K + V; true: fused Wqkv */
	bool fused_gdn = true;        /* true: fused qkvz + ba; false: split qkv/gate + a/b */
	bool with_mhc = true; /* true: Qwen4Exp mHC; false: Qwen35Moe (supports MoE cache) */
	bool lazy_poison_mode = true;
	uint32_t seed = 1001u;
};

inline std::unique_ptr<SyntheticQuantStore> build_archetype1_hybrid_moe(const Archetype1Opts &o)
{
	const uint32_t D = 128u;
	const uint32_t NH = 4u, NKV = 2u, HD = 32u;
	const uint32_t V = 137u;
	const uint32_t NE = 4u, TOPK = 2u;
	const uint32_t D_FF_EXP = 128u;
	const uint32_t D_FF_SH = 40u;
	const uint32_t HC_M = o.with_mhc ? 4u : 1u, HC_LR = 16u;
	const uint32_t RES_D = D * HC_M;
	const uint32_t K_HEADS = 4u, K_DIM = 16u;
	const uint32_t V_HEADS = o.ssm_val_heads, V_DIM = 16u;
	const uint32_t INNER = V_HEADS * V_DIM;
	const uint32_t QKV_D = 2u * K_HEADS * K_DIM + INNER;

	ModelConfig cfg{};
	cfg.arch = o.with_mhc ? ArchKind::Qwen4Exp : ArchKind::Qwen35Moe;
	cfg.d_model = D;
	cfg.n_layers = 2u;
	cfg.n_heads = NH;
	cfg.n_kv_heads = NKV;
	cfg.head_dim = HD;
	cfg.vocab_size = V;
	cfg.max_seq_len = 32u;
	cfg.rope_theta = 10000.0f;
	cfg.rms_eps = 1e-6f;
	cfg.has_attn_output_gate = !o.fused_qkv;
	cfg.has_qk_norm = true;
	cfg.layer_kinds = {LayerKind::LinearAttention, LayerKind::FullAttention};
	cfg.ssm_key_heads = K_HEADS;
	cfg.ssm_val_heads = V_HEADS;
	cfg.ssm_key_dim = K_DIM;
	cfg.ssm_val_dim = V_DIM;
	cfg.ssm_inner_dim = INNER;
	cfg.ssm_qkv_dim = QKV_D;
	cfg.ssm_conv_kernel = 4u;
	cfg.compress_ratios = {0u, 2u};
	cfg.indexer_n_heads = 2u;
	cfg.indexer_head_dim = 64u;
	cfg.hc_mult = HC_M;
	cfg.hc_low_rank = 0u; /* Inferred low_rank = 16 from down_inject [512, 20]! */
	cfg.mhc_variant = MhcVariant::Qwen4Exp;
	cfg.n_experts = NE;
	cfg.n_experts_used = TOPK;
	cfg.d_ff_expert = D_FF_EXP;
	cfg.d_ff_shared = D_FF_SH;
	cfg.moe_gate_up_interleaved = false;
	cfg.has_shared_expert = true;

	auto st = std::make_unique<SyntheticQuantStore>(cfg, o.lazy_poison_mode);
	uint32_t s = o.seed;

	st->add_quant_2d("token_embd.weight", D, V, o.embed_variant, s++, 0.06f);
	add_best_fit_2d(*st, "output.weight", D, V, o.variant, s++, 0.05f);
	st->add_f32("output_norm.weight", {D}, det_pos_f32_vec(D, s++));
	if (o.with_mhc) {
		st->add_f32("output_hc_norm.weight", {RES_D}, det_pos_f32_vec(RES_D, s++));
		add_best_fit_2d(*st, "output_hc_down.weight", RES_D, HC_LR, o.variant, s++, 0.04f);
		st->add_f32("output_hc_up.weight", {HC_LR, RES_D},
		            det_f32_vec(static_cast<size_t>(HC_LR) * RES_D, s++, 0.04f));
	}

	for (uint32_t l = 0u; l < 2u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		if (o.with_mhc) {
			/* mHC blocks (fused down_inject [512, 20], inferred low_rank = 16) */
			for (const char *hcp : {"hc_attn_", "hc_ffn_"}) {
				st->add_f32(p + hcp + "norm.weight", {RES_D},
				            det_pos_f32_vec(RES_D, s++));
				add_best_fit_2d(*st, p + hcp + "down_inject.weight", RES_D,
				                HC_LR + HC_M, o.variant, s++, 0.04f);
				st->add_f32(p + hcp + "up.weight", {HC_LR, RES_D},
				            det_f32_vec(static_cast<size_t>(HC_LR) * RES_D, s++,
				                        0.04f));
			}
		} else {
			st->add_f32(p + "attn_norm.weight", {D}, det_pos_f32_vec(D, s++));
			st->add_f32(p + "ffn_norm.weight", {D}, det_pos_f32_vec(D, s++));
		}

		if (l == 0u) {
			/* GDN LinearAttention */
			if (o.fused_gdn) {
				add_best_fit_2d(*st, p + "attn_qkvz.weight", D, QKV_D + INNER,
				                o.variant, s++, 0.05f);
				add_best_fit_2d(*st, p + "ssm_ba.weight", D, 2u * V_HEADS,
				                o.variant, s++, 0.05f);
			} else {
				add_best_fit_2d(*st, p + "attn_qkv.weight", D, QKV_D, o.variant,
				                s++, 0.05f);
				add_best_fit_2d(*st, p + "attn_gate.weight", D, INNER, o.variant,
				                s++, 0.05f);
				add_best_fit_2d(*st, p + "ssm_alpha.weight", D, V_HEADS, o.variant,
				                s++, 0.05f);
				add_best_fit_2d(*st, p + "ssm_beta.weight", D, V_HEADS, o.variant,
				                s++, 0.05f);
			}
			st->add_f32(p + "ssm_conv1d.weight", {4u, QKV_D},
			            det_f32_vec(static_cast<size_t>(4u) * QKV_D, s++, 0.1f));
			st->add_f32(p + "ssm_dt.bias", {V_HEADS}, det_f32_vec(V_HEADS, s++, 0.1f));
			st->add_f32(p + "ssm_a", {V_HEADS},
			            det_pos_f32_vec(V_HEADS, s++, -1.5f, -0.3f));
			st->add_f32(p + "ssm_norm.weight", {V_DIM}, det_pos_f32_vec(V_DIM, s++));
			add_best_fit_2d(*st, p + "ssm_out.weight", INNER, D, o.variant, s++, 0.05f);
		} else {
			/* FullAttention + QSA indexer */
			if (o.fused_qkv) {
				add_best_fit_2d(*st, p + "attn_qkv.weight", D,
				                NH * HD + 2u * NKV * HD, o.variant, s++, 0.05f);
			} else {
				add_best_fit_2d(*st, p + "attn_q.weight", D, 2u * NH * HD,
				                o.variant, s++, 0.05f);
				add_best_fit_2d(*st, p + "attn_k.weight", D, NKV * HD, o.variant,
				                s++, 0.05f);
				add_best_fit_2d(*st, p + "attn_v.weight", D, NKV * HD, o.variant,
				                s++, 0.05f);
			}
			add_best_fit_2d(*st, p + "attn_output.weight", NH * HD, D, o.variant, s++,
			                0.05f);
			st->add_f32(p + "attn_q_norm.weight", {HD}, det_pos_f32_vec(HD, s++));
			st->add_f32(p + "attn_k_norm.weight", {HD}, det_pos_f32_vec(HD, s++));
			/* QSA idx_qk (128 + 64 = 192 rows) */
			add_best_fit_2d(*st, p + "indexer.qk_proj.weight", D, 128u + 64u, o.variant,
			                s++, 0.05f);
			st->add_f32(p + "indexer.q_norm.weight", {64u}, det_pos_f32_vec(64u, s++));
			st->add_f32(p + "indexer.k_norm.weight", {64u}, det_pos_f32_vec(64u, s++));
		}

		/* MoE (non-interleaved gate_up_exps + fused shared_gate_up d_ff_shared=40) */
		st->add_f32(p + "ffn_gate_inp.weight", {D, NE},
		            det_f32_vec(static_cast<size_t>(NE) * D, s++, 0.08f));
		st->add_quant_3d(p + "ffn_gate_up_exps.weight", D, 2u * D_FF_EXP, NE, o.moe_variant,
		                 s++, 0.05f);
		st->add_quant_3d(p + "ffn_down_exps.weight", D_FF_EXP, D, NE, o.moe_variant, s++,
		                 0.05f);
		st->add_f32(p + "ffn_gate_inp_shexp.weight", {D}, det_f32_vec(D, s++, 0.08f));
		add_best_fit_2d(*st, p + "ffn_gate_up_shexp.weight", D, 2u * D_FF_SH, o.variant,
		                s++, 0.05f);
		st->add_f32(p + "ffn_down_shexp.weight", {D_FF_SH, D},
		            det_f32_vec(static_cast<size_t>(D_FF_SH) * D, s++, 0.05f));
	}
	return st;
}

inline LoraAdapter make_archetype1_lora_adapter(const ModelConfig &cfg, bool fused_adapter,
                                                uint32_t seed)
{
	LoraAdapter ad{};
	ad.name = fused_adapter ? "fused_quad" : "split_quad";
	const uint32_t R = 4u;
	uint32_t s = seed;
	auto push_t = [&](int32_t layer, LoraTarget tgt, uint32_t in_d, uint32_t out_d) {
		LoraTensor lt{};
		lt.key.layer_idx = layer;
		lt.key.target = tgt;
		lt.rank = R;
		lt.in_dim = in_d;
		lt.out_dim = out_d;
		lt.base_scale = 0.5f;
		lt.a_f16 = det_f16_vec(static_cast<size_t>(R) * in_d, s++, 0.12f);
		lt.b_f16 = det_f16_vec(static_cast<size_t>(out_d) * R, s++, 0.12f);
		ad.tensors.push_back(std::move(lt));
	};

	const uint32_t q_dim = cfg.n_heads * cfg.head_dim;
	const uint32_t kv_dim = cfg.n_kv_heads * cfg.head_dim;
	if (fused_adapter) {
		/* Layer 0 (GDN): fused AttnQkvz + fused SsmBa */
		push_t(0, LoraTarget::AttnQkvz, cfg.d_model, cfg.ssm_qkv_dim + cfg.ssm_inner_dim);
		push_t(0, LoraTarget::SsmBa, cfg.d_model, 2u * cfg.ssm_val_heads);
		/* Layer 1 (FullAttention): fused AttnQkv (ungated q_dim + 2*kv_dim) */
		if (!cfg.has_attn_output_gate)
			push_t(1, LoraTarget::AttnQkv, cfg.d_model, q_dim + 2u * kv_dim);
		else
			push_t(1, LoraTarget::AttnO, q_dim, cfg.d_model);
	} else {
		/* Layer 0 (GDN): split SsmBeta + SsmAlpha */
		push_t(0, LoraTarget::SsmBeta, cfg.d_model, cfg.ssm_val_heads);
		push_t(0, LoraTarget::SsmAlpha, cfg.d_model, cfg.ssm_val_heads);
		/* Layer 1 (FullAttention): split AttnQ/K/V (respecting output gate width) */
		const uint32_t q_out = cfg.has_attn_output_gate ? (2u * q_dim) : q_dim;
		push_t(1, LoraTarget::AttnQ, cfg.d_model, q_out);
		push_t(1, LoraTarget::AttnK, cfg.d_model, kv_dim);
		push_t(1, LoraTarget::AttnV, cfg.d_model, kv_dim);
	}
	return ad;
}

struct Archetype2Opts {
	SynthQuantVariant variant = SynthQuantVariant::GgmlQ8_0;
	SynthQuantVariant embed_variant = SynthQuantVariant::GgmlF32;
	bool ple_3d = false;           /* false: 2D per_layer_model_proj [128,64]; true: 3D */
	bool with_altup_laurel = true; /* true: Gemma3n AltUp 3D + Laurel + PLE */
	bool lazy_poison_mode = true;
	uint32_t seed = 2001u;
};

inline std::unique_ptr<SyntheticQuantStore>
build_archetype2_gemma4_ple_altup(const Archetype2Opts &o)
{
	const uint32_t D = 128u;
	const uint32_t NH = 4u, NKV = 2u, HD = 32u;
	const uint32_t D_FF = 128u;
	const uint32_t V = 137u;
	const uint32_t PLE_D = 32u;
	const uint32_t ALTUP_P = 4u;
	const uint32_t LAUREL_R = 16u;

	ModelConfig cfg{};
	cfg.arch = o.with_altup_laurel ? ArchKind::Gemma3n : ArchKind::Gemma4;
	cfg.d_model = D;
	cfg.n_layers = 2u;
	cfg.n_heads = NH;
	cfg.n_kv_heads = NKV;
	cfg.head_dim = HD;
	cfg.d_ff = D_FF;
	cfg.vocab_size = V;
	cfg.max_seq_len = 32u;
	cfg.rope_theta = 10000.0f;
	cfg.rms_eps = 1e-6f;
	cfg.ffn_act = FfnActivation::GeGluTanh;
	cfg.has_post_norms = true;
	cfg.has_qk_norm = true;
	cfg.embed_scale = std::sqrt(static_cast<float>(D));
	cfg.final_logit_softcap = 30.0f;
	cfg.gemma4_ple_dim = PLE_D;
	cfg.gemma4_ple_vocab_size = V;
	if (o.with_altup_laurel) {
		cfg.altup_num_inputs = ALTUP_P;
		cfg.altup_active_idx = 0u;
		cfg.altup_correct_scale = true;
		cfg.laurel_rank = LAUREL_R;
	}

	auto st = std::make_unique<SyntheticQuantStore>(cfg, o.lazy_poison_mode);
	uint32_t s = o.seed;

	st->add_quant_2d("token_embd.weight", D, V, o.embed_variant, s++, 0.06f);
	add_best_fit_2d(*st, "output.weight", D, V, o.variant, s++, 0.05f);
	st->add_f32("output_norm.weight", {D}, det_pos_f32_vec(D, s++));

	/* Gemma 4 / 3n stateless token PLE tables */
	st->add_f32("per_layer_token_embd.weight", {2u * PLE_D, V},
	            det_f32_vec(static_cast<size_t>(V) * 2u * PLE_D, s++, 0.06f));
	if (o.ple_3d) {
		/* 3D [D, PLE_D, n_layers] — note PLE_D=32 so FitqPackedRotOut64 downgrades to FitqPacked */
		const SynthQuantVariant pv = variant_fits_shape(o.variant, D, PLE_D)
		                                     ? o.variant
		                                     : SynthQuantVariant::FitqPacked;
		st->add_quant_3d("per_layer_model_proj.weight", D, PLE_D, 2u,
		                 variant_fits_shape(pv, D, PLE_D) ? pv : SynthQuantVariant::GgmlF32,
		                 s++, 0.05f);
	} else {
		/* 2D [D, 2*PLE_D=64] — valid for EVERY format including FitqPackedRotOut64! */
		add_best_fit_2d(*st, "per_layer_model_proj.weight", D, 2u * PLE_D, o.variant, s++,
		                0.05f);
	}
	st->add_f32("per_layer_proj_norm.weight", {PLE_D}, det_pos_f32_vec(PLE_D, s++));

	if (o.with_altup_laurel) {
		st->add_quant_3d("altup_proj.weight", D, D, ALTUP_P - 1u, o.variant, s++, 0.05f);
		st->add_quant_3d("altup_unembd_proj.weight", D, D, ALTUP_P - 1u, o.variant, s++,
		                 0.05f);
	}

	for (uint32_t l = 0u; l < 2u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		st->add_f32(p + "attn_norm.weight", {D}, det_pos_f32_vec(D, s++));
		st->add_f32(p + "attn_post_norm.weight", {D}, det_pos_f32_vec(D, s++));
		st->add_f32(p + "ffn_norm.weight", {D}, det_pos_f32_vec(D, s++));
		st->add_f32(p + "ffn_post_norm.weight", {D}, det_pos_f32_vec(D, s++));
		st->add_f32(p + "attn_q_norm.weight", {HD}, det_pos_f32_vec(HD, s++));
		st->add_f32(p + "attn_k_norm.weight", {HD}, det_pos_f32_vec(HD, s++));

		add_best_fit_2d(*st, p + "attn_q.weight", D, NH * HD, o.variant, s++, 0.05f);
		add_best_fit_2d(*st, p + "attn_k.weight", D, NKV * HD, o.variant, s++, 0.05f);
		add_best_fit_2d(*st, p + "attn_v.weight", D, NKV * HD, o.variant, s++, 0.05f);
		add_best_fit_2d(*st, p + "attn_output.weight", NH * HD, D, o.variant, s++, 0.05f);

		add_best_fit_2d(*st, p + "ffn_gate.weight", D, D_FF, o.variant, s++, 0.05f);
		add_best_fit_2d(*st, p + "ffn_up.weight", D, D_FF, o.variant, s++, 0.05f);
		add_best_fit_2d(*st, p + "ffn_down.weight", D_FF, D, o.variant, s++, 0.05f);

		/* Per-layer PLE gate & proj */
		add_best_fit_2d(*st, p + "inp_gate.weight", D, PLE_D, o.variant, s++, 0.05f);
		st->add_f32(p + "proj.weight", {PLE_D, D},
		            det_f32_vec(static_cast<size_t>(PLE_D) * D, s++, 0.05f));
		st->add_f32(p + "post_norm.weight", {D}, det_pos_f32_vec(D, s++));

		if (o.with_altup_laurel) {
			st->add_f32(p + "altup_correct_coef.weight", {ALTUP_P, ALTUP_P},
			            det_f32_vec(ALTUP_P * ALTUP_P, s++, 0.08f));
			st->add_f32(p + "altup_predict_coef.weight", {ALTUP_P, ALTUP_P * ALTUP_P},
			            det_f32_vec(ALTUP_P * ALTUP_P * ALTUP_P, s++, 0.08f));
			st->add_f32(p + "altup_router.weight", {D, ALTUP_P},
			            det_f32_vec(static_cast<size_t>(D) * ALTUP_P, s++, 0.08f));
			st->add_f32(p + "altup_router_norm.weight", {D}, det_pos_f32_vec(D, s++));
			st->add_f32(p + "altup_correct_scale.weight", {D}, det_pos_f32_vec(D, s++));

			add_best_fit_2d(*st, p + "laurel_l.weight", D, LAUREL_R, o.variant, s++,
			                0.05f);
			st->add_f32(p + "laurel_r.weight", {LAUREL_R, D},
			            det_f32_vec(static_cast<size_t>(LAUREL_R) * D, s++, 0.05f));
			st->add_f32(p + "laurel_post_norm.weight", {D}, det_pos_f32_vec(D, s++));
		}
	}
	return st;
}

struct Archetype3ModernBertOpts {
	SynthQuantVariant variant = SynthQuantVariant::GgmlQ8_0;
	SynthQuantVariant embed_variant = SynthQuantVariant::GgmlF32;
	bool lazy_poison_mode = true;
	uint32_t seed = 3001u;
};

inline std::unique_ptr<SyntheticQuantStore>
build_archetype3_modernbert(const Archetype3ModernBertOpts &o)
{
	const uint32_t D = 128u, NH = 4u, HD = 32u, D_FF = 128u, V = 137u;
	ModelConfig cfg{};
	cfg.arch = ArchKind::ModernBert;
	cfg.d_model = D;
	cfg.n_layers = 2u;
	cfg.n_heads = NH;
	cfg.n_kv_heads = NH;
	cfg.head_dim = HD;
	cfg.d_ff = D_FF;
	cfg.vocab_size = V;
	cfg.max_seq_len = 32u;
	cfg.rope_theta = 10000.0f;
	cfg.rms_eps = 1e-5f;
	cfg.encoder.task = ModelTask::Embedding;
	cfg.encoder.bidirectional = true;
	cfg.encoder.use_layer_norm = true;
	cfg.encoder.has_embd_norm = true;
	cfg.encoder.skip_layer0_attn_norm = true;
	cfg.encoder.ffn_act = FfnActivation::GeGluExact;

	auto st = std::make_unique<SyntheticQuantStore>(cfg, o.lazy_poison_mode);
	uint32_t s = o.seed;

	st->add_quant_2d("token_embd.weight", D, V, o.embed_variant, s++, 0.06f);
	st->add_f32("token_embd_norm.weight", {D}, det_pos_f32_vec(D, s++));
	st->add_f32("output_norm.weight", {D}, det_pos_f32_vec(D, s++));

	for (uint32_t l = 0u; l < 2u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		if (l > 0u)
			st->add_f32(p + "attn_norm.weight", {D}, det_pos_f32_vec(D, s++));
		st->add_f32(p + "ffn_norm.weight", {D}, det_pos_f32_vec(D, s++));
		/* 3-way fused Wqkv [128, 384] */
		add_best_fit_2d(*st, p + "attn_qkv.weight", D, 3u * D, o.variant, s++, 0.05f);
		add_best_fit_2d(*st, p + "attn_output.weight", D, D, o.variant, s++, 0.05f);
		/* ModernBERT fused gate+up in ffn_up.weight [128, 256] */
		add_best_fit_2d(*st, p + "ffn_up.weight", D, 2u * D_FF, o.variant, s++, 0.05f);
		add_best_fit_2d(*st, p + "ffn_down.weight", D_FF, D, o.variant, s++, 0.05f);
	}
	return st;
}

inline bool write_archetype3_inkling2_padded_gguf(const std::string &path, uint32_t vocab_size,
                                                  uint32_t vocab_pad, uint32_t seed)
{
	using namespace ink2_synth;
	Synth s(seed);
	GgufWriter w;
	const std::string a = "inkling2_loop.";
	w.str("general.architecture", "inkling2_loop");
	w.u32(a + "block_count", kLayers);
	w.u32(a + "context_length", 64u);
	w.u32(a + "embedding_length", kD);
	w.u32(a + "feed_forward_length", kFf);
	w.u32_arr(a + "attention.head_count", std::vector<uint32_t>(kLayers, kH));
	w.u32_arr(a + "attention.head_count_kv", std::vector<uint32_t>(kLayers, kHkv));
	w.f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
	w.u32(a + "expert_count", kExperts);
	w.u32(a + "expert_used_count", kTopK);
	w.u32(a + "attention.key_length", kHd);
	w.u32(a + "attention.value_length", kHd);
	w.u32(a + "attention.key_length_swa", kHd);
	w.u32(a + "attention.value_length_swa", kHd);
	w.u32(a + "loop.count", kPasses);
	w.u32(a + "loop.start", kLoopStart);
	w.u32(a + "loop.end", kLoopEnd);
	w.u32(a + "loop.gate_rank", kRank);
	w.boolean(a + "loop.varying", false);
	w.u32(a + "vocab_size", vocab_pad);
	w.u32(a + "vocab_size_unpadded", vocab_size);
	w.u32(a + "expert_feed_forward_length", kFf);
	w.u32(a + "rope.dimension_count", 0u);
	w.u32(a + "attention.sliding_window", kWindow);
	std::vector<bool> pattern;
	for (uint32_t l = 0u; l < kLayers; l++)
		pattern.push_back(is_swa_layer(l));
	w.bool_arr(a + "attention.sliding_window_pattern", pattern);
	w.u32(a + "shortconv.l_cache", kConv);
	w.f32(a + "expert_weights_scale", 8.0f);
	w.f32(a + "activation.situ_beta", 4.0f);
	w.f32(a + "activation.situ_linear_beta", 25.0f);
	w.u32(a + "attn_res.block_size", kBlock);
	w.f32(a + "final_logit_softcapping", 30.0f);
	w.u32(a + "attention.relative_length", kRel);
	w.u32(a + "attention.relative_extent", kExtent);
	w.f32(a + "attention.qk_clip", kQkClip);
	w.f32(a + "attention.relative_clip", kRelClip);
	w.u32(a + "attention.log_scale_floor", kLogFloor);
	w.f32(a + "attention.log_scale_alpha", kAlpha);
	w.str("tokenizer.ggml.model", "gpt2");
	w.str("tokenizer.ggml.pre", "inkling2");
	std::vector<std::string> vocab(vocab_size);
	for (uint32_t i = 0u; i < vocab_size; i++)
		vocab[i] = "t" + std::to_string(i);
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32("tokenizer.ggml.eos_token_id", vocab_size - 1u);

	const uint32_t qd = kH * kHd, kvd = kHkv * kHd;
	w.tensor("token_embd.weight", {kD, vocab_pad}, kTypeQ8_0, s.q8_0(kD * vocab_pad, 0.01f));
	w.tensor("token_embd_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output.weight", {kD, vocab_pad}, kTypeQ8_0, s.q8_0(kD * vocab_pad, 0.004f));
	w.tensor("output_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
	for (uint32_t l = 0u; l < kLayers; l++) {
		const std::string b = "blk." + std::to_string(l) + ".";
		const bool swa = is_swa_layer(l);
		const uint32_t ext = swa ? kWindow : kExtent;
		w.tensor(b + "attn_q.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_k.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_v.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_output.weight", {qd, kD}, kTypeQ8_0, s.q8_0(qd * kD, 0.003f));
		w.tensor(b + "attn_gate.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_rel.weight", {kD, kH * kRel}, kTypeQ8_0,
		         s.q8_0(kD * kH * kRel, 0.003f));
		w.tensor(b + "attn_sink_proj.weight", {kD, kH}, kTypeBf16, s.bf16(kD * kH, 0.2f));
		w.tensor(b + "attn_q_clip.weight", {kHd, kH}, kTypeF32,
		         s.f32(kHd * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_clip.weight", {kRel, kH}, kTypeF32,
		         s.f32(kRel * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_bias.weight", {kRel, ext}, kTypeF32,
		         s.f32(kRel * ext, 0.8f));
		w.tensor(b + "attn_k_conv.weight", {kConv, kvd}, kTypeF32,
		         s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_v_conv.weight", {kConv, kvd}, kTypeF32,
		         s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_post_conv.weight", {kConv, kD}, kTypeF32,
		         s.f32(kConv * kD, 0.5f));
		w.tensor(b + "ffn_post_conv.weight", {kConv, kD}, kTypeF32,
		         s.f32(kConv * kD, 0.5f));
		if (swa) {
			w.tensor(b + "attn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		} else {
			w.tensor(b + "attn_q_inp_norm.weight", {kD}, kTypeF32,
			         s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_inp_norm.weight", {kD}, kTypeF32,
			         s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_v_inp_norm.weight", {kD}, kTypeF32,
			         s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16,
			         s.bf16(kD * kConv * kHkv, 0.1f));
			w.tensor(b + "attn_v_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16,
			         s.bf16(kD * kConv * kHkv, 0.1f));
		}
		if (l > 0u) {
			const uint32_t nq = swa ? 1u : 3u;
			w.tensor(b + "attn_res_query.weight", {kD, nq}, kTypeF32,
			         s.f32(kD * nq, 0.5f));
		}
		w.tensor(b + "ffn_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
		w.tensor(b + "ffn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		w.tensor(b + "ffn_gate_inp.weight", {kD, kExperts}, kTypeF32,
		         s.f32(kD * kExperts, 0.3f));
		w.tensor(b + "exp_probs_b.bias", {kExperts}, kTypeF32, s.f32(kExperts, 0.2f));
		w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts}, kTypeQ8_0,
		         s.q8_0(static_cast<size_t>(kD) * 2u * kFf * kExperts, 0.002f));
		w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeQ8_0,
		         s.q8_0(static_cast<size_t>(kFf) * kD * kExperts, 0.002f));
		if (l >= kLoopStart && l < kLoopEnd) {
			w.tensor(b + "loop_msg_query.weight", {kD, 4u}, kTypeF32,
			         s.f32(kD * 4u, 0.5f));
			for (const char *c : {"q", "k", "v", "ffn"}) {
				const std::string cb = b + "loop_" + c + "_ctrl_";
				w.tensor(cb + "down.weight", {2u * kD, kRank}, kTypeF32,
				         s.f32(2u * kD * kRank, 0.2f));
				w.tensor(cb + "gain.weight", {kRank, kD}, kTypeF32,
				         s.f32(kRank * kD, 0.3f));
				w.tensor(cb + "forget.weight", {kRank, kD}, kTypeF32,
				         s.f32(kRank * kD, 0.3f));
			}
		}
	}
	return w.write(path);
}

} /* namespace cinder::test_matrix */
