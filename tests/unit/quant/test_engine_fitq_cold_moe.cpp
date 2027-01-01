/*
 * Cinder: tests/unit/quant/test_engine_fitq_cold_moe.cpp
 *
 * Regression tests for Wave 0 PR 0a Task 0a.1:
 *   - unwrap_expert_compute_bundle() on mixed FITQ (Packed + Plain8, shared &
 *     per-expert sign_in, optional out_signs), uniform FITQ, GgmlBlock, and
 *     malformed/corrupt bundles.
 *   - eval_moe_cold_cpu() parity on mixed-FITQ 4-expert fixtures (fused
 *     gate_up interleaved & non-interleaved, plus separate gate/up/down) for
 *     multi-token batches against an independent decoded-F32 reference.
 */

#include "backend/common/moe_cold_cpu.h"
#include "core/model_config.h"
#include "formats/fitq_store.h"
#include "formats/model_store.h"
#include "harness/fitq_test_helpers.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_fitq.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace cinder;
using namespace cinder::fitq_test;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

inline float silu_f32(float x)
{
	return x / (1.0f + std::expf(-x));
}

void build_mixed_fitq_moe_store(const TempDir &td, const char *file_name, uint32_t d,
                                uint32_t d_ff_exp, bool fused_gate_up, bool interleaved,
                                bool per_expert_down_sign_in, uint32_t seed,
                                std::unique_ptr<ModelStore> &out_store, ModelConfig &out_cfg)
{
	std::mt19937 rng(seed);
	const uint32_t V = 64u, NH = 4u, NKV = 2u, HD = d / NH, NE = 4u;

	const std::string cfg_str =
		std::string(
			R"({"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text","vocab_size":64,"num_hidden_layers":1,"hidden_size":)") +
		std::to_string(d) + R"(,"num_attention_heads":)" + std::to_string(NH) +
		R"(,"num_key_value_heads":)" + std::to_string(NKV) + R"(,"head_dim":)" +
		std::to_string(HD) +
		R"(,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":false,"full_attention_interval":1,"num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":)" +
		std::to_string(d_ff_exp) +
		R"(,"shared_expert_intermediate_size":64,"layer_types":["full_attention"]}})";

	FitqBuilder fb;
	fb.layers_pfx = "model.language_model.layers.";
	fb.experts_pfx = "mlp.experts";
	fb.embed_name = "model.language_model.embed_tokens.weight";
	fb.head_name = "lm_head.weight";
	fb.config_json_str = cfg_str;
	fb.sidecar_files["config.json"] = cfg_str;

	fb.add_signs("L0.in.attn", d, 64u, rng);
	fb.add_signs("L0.in.o_proj", NH * HD, 64u, rng);
	fb.add_signs("L0.in.moe_in", d, 64u, rng);
	fb.add_signs("L0.in.shared_down", 64u, 64u, rng);
	fb.add_signs("HEAD.in.lm_head", d, 64u, rng);

	fb.add_int8row(fb.embed_name, "embedding", V, d, rng, 0.008f);
	fb.add_plain8(fb.head_name, "head", V, d, 64u, 1u, "HEAD.in.lm_head", rng, 0.004f);

	const std::string lp = fb.layers_pfx + "0.";
	fb.add_exact_f32(lp + "input_layernorm.weight", "norms", {d}, std::vector<float>(d, 1.0f));
	fb.add_exact_f32(lp + "post_attention_layernorm.weight", "norms", {d},
	                 std::vector<float>(d, 1.0f));
	fb.add_exact_f32(lp + "self_attn.q_norm.weight", "norms", {HD},
	                 std::vector<float>(HD, 1.0f));
	fb.add_exact_f32(lp + "self_attn.k_norm.weight", "norms", {HD},
	                 std::vector<float>(HD, 1.0f));
	fb.add_exact_f32("model.language_model.norm.weight", "norms", {d},
	                 std::vector<float>(d, 1.0f));

	fb.add_packed(lp + "self_attn.q_proj.weight", "attn", "t4", 2u * NH * HD, d, 64u, 64u,
	              "L0.in.attn", rng, 0.02f);
	fb.add_packed(lp + "self_attn.k_proj.weight", "attn", "t4", NKV * HD, d, 64u, 32u,
	              "L0.in.attn", rng, 0.02f);
	fb.add_packed(lp + "self_attn.v_proj.weight", "attn", "t4", NKV * HD, d, 64u, 32u,
	              "L0.in.attn", rng, 0.02f);
	fb.add_packed(lp + "self_attn.o_proj.weight", "attn", "t4", d, NH * HD, 64u, 64u,
	              "L0.in.o_proj", rng, 0.02f);

	std::vector<float> router_w(NE * d, 0.01f);
	fb.add_exact_f32(lp + "mlp.gate.weight", "router", {NE, d}, router_w);
	fb.add_exact_f32(lp + "mlp.shared_expert_gate.weight", "router", {1u, d},
	                 std::vector<float>(d, 0.01f));
	fb.add_packed(lp + "mlp.shared_expert.gate_proj.weight", "shared", "t4", 64u, d, 64u, 64u,
	              "L0.in.moe_in", rng, 0.02f);
	fb.add_packed(lp + "mlp.shared_expert.up_proj.weight", "shared", "t4", 64u, d, 64u, 64u,
	              "L0.in.moe_in", rng, 0.02f);
	fb.add_packed(lp + "mlp.shared_expert.down_proj.weight", "shared", "t4", d, 64u, 64u, 64u,
	              "L0.in.shared_down", rng, 0.02f);

	const char *gu_codes[4] = {"t2p5", "t3p5", "t4", nullptr};
	const char *dn_codes[4] = {"t3", "t4", "t5", nullptr};
	const uint32_t ro_gu[4] = {64u, 32u, 64u, 64u};
	const uint32_t ro_dn[4] = {64u, 32u, 1u, 64u};
	const uint32_t ri_dn[4] = {64u, 64u, 1u, 64u};

	if (!per_expert_down_sign_in)
		fb.add_signs("L0.in.down_shared", d_ff_exp, 64u, rng);

	for (uint32_t e = 0u; e < NE; e++) {
		const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
		std::string ds = "L0.in.down_shared";
		if (per_expert_down_sign_in) {
			ds = "L0.in.experts." + std::to_string(e) + ".down";
			fb.add_signs(ds, d_ff_exp, 64u, rng);
		}
		if (fused_gate_up) {
			if (gu_codes[e]) {
				fb.add_packed(ep + "gate_up", "experts", gu_codes[e], 2u * d_ff_exp,
				              d, 64u, ro_gu[e], "L0.in.moe_in", rng, 0.03f);
			} else {
				fb.add_plain8(ep + "gate_up", "experts", 2u * d_ff_exp, d, 64u,
				              ro_gu[e], "L0.in.moe_in", rng, 0.008f);
			}
		} else {
			if (gu_codes[e]) {
				fb.add_packed(ep + "gate_proj.weight", "experts", gu_codes[e],
				              d_ff_exp, d, 64u, ro_gu[e], "L0.in.moe_in", rng,
				              0.03f);
				fb.add_packed(ep + "up_proj.weight", "experts",
				              e == 0u ? "t4" : gu_codes[e], d_ff_exp, d, 64u,
				              ro_gu[e], "L0.in.moe_in", rng, 0.03f);
			} else {
				fb.add_plain8(ep + "gate_proj.weight", "experts", d_ff_exp, d, 64u,
				              ro_gu[e], "L0.in.moe_in", rng, 0.008f);
				fb.add_plain8(ep + "up_proj.weight", "experts", d_ff_exp, d, 64u,
				              ro_gu[e], "L0.in.moe_in", rng, 0.008f);
			}
		}
		const uint32_t eff_ri = per_expert_down_sign_in ? ri_dn[e] : 64u;
		if (dn_codes[e]) {
			fb.add_packed(ep + "down", "experts", dn_codes[e], d, d_ff_exp, eff_ri,
			              ro_dn[e], ds, rng, 0.03f);
		} else {
			fb.add_plain8(ep + "down", "experts", d, d_ff_exp, eff_ri, ro_dn[e], ds,
			              rng, 0.008f);
		}
	}

	const auto bytes = fb.build_bytes(&td.path);
	write_bytes(td.path / file_name, bytes.data(), bytes.size());

	std::string err;
	CHECK(open_model_store(td.path.string(), out_store, &err) == 0, err.c_str());
	CHECK(out_store->parse_model_config(out_cfg, &err) == 0, err.c_str());
	out_cfg.moe_gate_up_interleaved = interleaved;
}

void test_unwrap_expert_compute_bundle_variants()
{
	TempDir td("unwrap");
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg{};
	build_mixed_fitq_moe_store(td, "mixed.fitq", 64u, 64u, /*fused_gate_up=*/true,
	                           /*interleaved=*/false, /*per_expert_down_sign_in=*/true, 10101u,
	                           store, cfg);
	if (g_fails > 0)
		return;

	const TensorView *gu = store->find_tensor("blk.0.ffn_gate_up_exps.weight");
	const TensorView *dn = store->find_tensor("blk.0.ffn_down_exps.weight");
	CHECK(gu && dn, "missing mixed FITQ expert views");
	CHECK(fitq_is_mixed_expert(gu->bundle.format_flags), "gate_up must be mixed FITQ");
	CHECK(fitq_is_mixed_expert(dn->bundle.format_flags), "down must be mixed FITQ");

	/* Reference decoded F32 across all 4 experts via load_weight_f32() */
	std::vector<std::vector<uint8_t>> full_psc;
	WeightBundle full_dn{};
	CHECK(store->materialize_bundle(*dn, full_psc, full_dn) == 0, "materialize full down");
	TensorView dn_mat = *dn;
	dn_mat.bundle = full_dn;
	std::vector<float> ref_dn;
	CHECK(load_weight_f32(&dn_mat, ref_dn) == 0, "load_weight_f32 mixed down");

	std::vector<float> x(64u);
	for (uint32_t i = 0u; i < 64u; i++)
		x[i] = std::sin(static_cast<float>(i + 1u) * 0.17f);

	/* Test unwrapping all 4 mixed experts (including e=2 with rot_in=1, rot_out=1!) */
	for (uint32_t e = 0u; e < 4u; e++) {
		std::vector<std::vector<uint8_t>> psc;
		WeightBundle raw{}, unwrapped{};
		CHECK(store->materialize_expert_slice(*dn, e, psc, raw) == 0,
		      "materialize_expert_slice mixed down");
		CHECK(fitq_is_mixed_expert(raw.format_flags), "storage slice retains mixed flag");
		CHECK(unwrap_expert_compute_bundle(raw, 64u, 64u, unwrapped) == 0,
		      "unwrap_expert_compute_bundle mixed down");
		CHECK(!fitq_is_mixed_expert(unwrapped.format_flags),
		      "unwrapped bundle clears mixed flag");
		for (uint32_t p = 0u; p < unwrapped.n_planes; p++)
			CHECK(unwrapped.planes[p].expert_stride == 0u,
			      "unwrapped bundle clears expert_stride");
		CHECK(fitq_validate_bundle(unwrapped, 64u, 64u, false) == 0,
		      "unwrapped bundle passes 2D fitq_validate_bundle");

		for (uint32_t r = 0u; r < 64u; r++) {
			const float got = dot_weight_row(unwrapped, r, x.data(), 64u);
			double ref = 0.0;
			const float *row_ref =
				ref_dn.data() + (static_cast<size_t>(e) * 64u + r) * 64u;
			for (uint32_t c = 0u; c < 64u; c++)
				ref += static_cast<double>(row_ref[c]) * static_cast<double>(x[c]);
			CHECK(std::fabs(got - static_cast<float>(ref)) < 1e-4f,
			      "unwrapped mixed dot_weight_row parity");
		}
	}

	/* Uniform 2D/1-expert FITQ bundle unwrap clears expert_stride */
	{
		const TensorView *qo = store->find_tensor("blk.0.attn_output.weight");
		CHECK(qo != nullptr, "missing attn_output");
		std::vector<std::vector<uint8_t>> psc;
		WeightBundle raw{}, unwrapped{};
		CHECK(store->materialize_bundle(*qo, psc, raw) == 0, "materialize uniform fitq");
		raw.planes[0].expert_stride = raw.planes[0].nbytes;
		raw.planes[1].expert_stride = raw.planes[1].nbytes;
		CHECK(unwrap_expert_compute_bundle(raw, 64u, 64u, unwrapped) == 0,
		      "unwrap uniform FITQ");
		CHECK(unwrapped.planes[0].expert_stride == 0u &&
		              unwrapped.planes[1].expert_stride == 0u,
		      "uniform FITQ clears expert_stride");
	}

	/* Non-FITQ (GgmlBlock F32) 1-expert bundle unwrap */
	{
		std::vector<float> f32_w(64u * 32u, 0.25f);
		WeightBundle gb{};
		gb.format = WeightFormat::GgmlBlock;
		gb.ggml_type = GgmlType::F32;
		gb.n_planes = 1u;
		gb.materialized = true;
		gb.planes[0] = {reinterpret_cast<const uint8_t *>(f32_w.data()),
		                f32_w.size() * sizeof(float),
		                64u * 4u,
		                f32_w.size() * sizeof(float),
		                PlaneDtype::RawBlock,
		                PlaneLayout::RowMajor,
		                1u,
		                1u,
		                0u};
		WeightBundle out_g{};
		CHECK(unwrap_expert_compute_bundle(gb, 64u, 32u, out_g) == 0,
		      "unwrap GgmlBlock F32 1-expert bundle");
		CHECK(out_g.planes[0].expert_stride == 0u, "GgmlBlock clears expert_stride");
	}

	/* Negative / corrupt checks */
	{
		std::vector<std::vector<uint8_t>> psc;
		WeightBundle raw{}, out_bad{};
		CHECK(store->materialize_expert_slice(*dn, 0u, psc, raw) == 0, "mat slice 0");

		WeightBundle unk{};
		unk.format = WeightFormat::Unknown;
		CHECK(unwrap_expert_compute_bundle(unk, 64u, 64u, out_bad) == -ENOTSUP,
		      "unknown format returns -ENOTSUP");

		WeightBundle unmat = raw;
		unmat.materialized = false;
		CHECK(unwrap_expert_compute_bundle(unmat, 64u, 64u, out_bad) == -EINVAL,
		      "unmaterialized returns -EINVAL");

		CHECK(unwrap_expert_compute_bundle(raw, 128u, 64u, out_bad) == -EINVAL,
		      "wrong K returns -EINVAL");
		CHECK(unwrap_expert_compute_bundle(raw, 64u, 128u, out_bad) == -EINVAL,
		      "wrong R returns -EINVAL");

		/* Multi-expert un-sliced FITQ bundle (plane 0 and aux plane 1) must fail */
		CHECK(unwrap_expert_compute_bundle(full_dn, 64u, 64u, out_bad) == -EINVAL,
		      "multi-expert unsliced FITQ bundle must fail");
		WeightBundle unsliced_aux = raw;
		unsliced_aux.planes[1].nbytes = raw.planes[1].expert_stride * 2u;
		CHECK(unwrap_expert_compute_bundle(unsliced_aux, 64u, 64u, out_bad) == -EINVAL,
		      "FITQ bundle with unsliced aux plane must fail");

		/* Multi-expert un-sliced GgmlBlock bundle must also fail */
		std::vector<float> f32_2exp(2u * 64u * 32u, 0.25f);
		WeightBundle gb2{};
		gb2.format = WeightFormat::GgmlBlock;
		gb2.ggml_type = GgmlType::F32;
		gb2.n_planes = 1u;
		gb2.materialized = true;
		gb2.planes[0] = {reinterpret_cast<const uint8_t *>(f32_2exp.data()),
		                 f32_2exp.size() * sizeof(float),
		                 64u * 4u,
		                 64u * 32u * sizeof(float),
		                 PlaneDtype::RawBlock,
		                 PlaneLayout::RowMajor,
		                 1u,
		                 1u,
		                 0u};
		CHECK(unwrap_expert_compute_bundle(gb2, 64u, 32u, out_bad) == -EINVAL,
		      "multi-expert unsliced GgmlBlock bundle must fail");

		/* Truncated plane 1 */
		WeightBundle trunc_p1 = raw;
		trunc_p1.planes[1].nbytes = 4u;
		CHECK(unwrap_expert_compute_bundle(trunc_p1, 64u, 64u, out_bad) == -EINVAL,
		      "truncated plane 1 must fail");

		/* Corrupt FitqExpertMeta (unit_f32_bits = 0) */
		std::vector<uint8_t> bad_p0(raw.planes[0].data,
		                            raw.planes[0].data + raw.planes[0].nbytes);
		FitqExpertMeta em{};
		std::memcpy(&em, bad_p0.data(), sizeof(em));
		em.unit_f32_bits = 0u;
		std::memcpy(bad_p0.data(), &em, sizeof(em));
		WeightBundle corrupt_meta = raw;
		corrupt_meta.planes[0].data = bad_p0.data();
		CHECK(unwrap_expert_compute_bundle(corrupt_meta, 64u, 64u, out_bad) == -EINVAL,
		      "corrupt FitqExpertMeta must fail");
	}
	std::printf("[PASS] test_unwrap_expert_compute_bundle_variants\n");
}

void run_cold_moe_parity_case(bool fused_gate_up, bool interleaved, bool moe_scale_input,
                              uint32_t seed, const char *label)
{
	const uint32_t d = 64u, d_ff_exp = 64u, n_tokens = 3u;
	TempDir td(label);
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg{};
	build_mixed_fitq_moe_store(td, "cold_mixed.fitq", d, d_ff_exp, fused_gate_up, interleaved,
	                           /*per_expert_down_sign_in=*/!fused_gate_up, seed, store, cfg);
	if (g_fails > 0)
		return;
	cfg.moe_scale_input = moe_scale_input;

	MoeColdLayerViews views{};
	views.d_ff_expert = d_ff_exp;
	views.fused_gate_up = fused_gate_up;
	if (fused_gate_up) {
		views.gate_up = store->find_tensor("blk.0.ffn_gate_up_exps.weight");
	} else {
		views.gate = store->find_tensor("blk.0.ffn_gate_exps.weight");
		views.up = store->find_tensor("blk.0.ffn_up_exps.weight");
	}
	views.down = store->find_tensor("blk.0.ffn_down_exps.weight");
	CHECK(views.down != nullptr &&
	              (fused_gate_up ? views.gate_up != nullptr
	                             : (views.gate != nullptr && views.up != nullptr)),
	      "missing MoE cold views");

	/* Nonzero inputs and unequal routing weights hitting all 4 experts across 3 tokens */
	std::vector<float> x_in(static_cast<size_t>(n_tokens) * d);
	for (size_t i = 0u; i < x_in.size(); i++)
		x_in[i] = 0.35f * std::cos(static_cast<float>(i + 1u) * 0.13f);

	const std::vector<MoeColdEntry> entries = {
		{0u, 0u, 0u, 0.71f}, {0u, 1u, 1u, 0.29f}, {1u, 0u, 2u, 0.63f},
		{1u, 1u, 3u, 0.37f}, {2u, 0u, 1u, 0.24f}, {2u, 1u, 3u, 0.76f},
	};

	std::vector<float> out_cold(static_cast<size_t>(n_tokens) * d, 0.0f);
	std::vector<std::vector<uint8_t>> psc;
	std::vector<float> act_sc;
	const int rc = eval_moe_cold_cpu(*store, cfg, views, x_in.data(), n_tokens, entries.data(),
	                                 entries.size(), out_cold.data(), psc, act_sc);
	CHECK(rc == 0, "eval_moe_cold_cpu must succeed on mixed-FITQ");

	/* Independent decoded-F32 reference using load_weight_f32 on materialized bundles */
	auto decode_3d = [&](const TensorView *tv, std::vector<float> &out_f32) {
		std::vector<std::vector<uint8_t>> mpsc;
		WeightBundle mwb{};
		CHECK(store->materialize_bundle(*tv, mpsc, mwb) == 0, "materialize 3D bundle");
		TensorView mv = *tv;
		mv.bundle = mwb;
		CHECK(load_weight_f32(&mv, out_f32) == 0, "load_weight_f32 3D mixed");
	};
	std::vector<float> gu_f32, g_f32, u_f32, d_f32;
	if (fused_gate_up) {
		decode_3d(views.gate_up, gu_f32);
	} else {
		decode_3d(views.gate, g_f32);
		decode_3d(views.up, u_f32);
	}
	decode_3d(views.down, d_f32);

	std::vector<float> out_ref(static_cast<size_t>(n_tokens) * d, 0.0f);
	for (const MoeColdEntry &ent : entries) {
		const float *xt = x_in.data() + static_cast<size_t>(ent.token_idx) * d;
		float *yt = out_ref.data() + static_cast<size_t>(ent.token_idx) * d;
		const uint32_t eid = ent.global_expert;
		std::vector<float> act(d_ff_exp);
		for (uint32_t i = 0u; i < d_ff_exp; i++) {
			const float *gr = nullptr;
			const float *ur = nullptr;
			if (fused_gate_up) {
				const float *base = gu_f32.data() +
				                    static_cast<size_t>(eid) * 2u * d_ff_exp * d;
				gr = base + static_cast<size_t>(interleaved ? (2u * i) : i) * d;
				ur = base + static_cast<size_t>(interleaved ? (2u * i + 1u)
				                                            : (d_ff_exp + i)) *
				                    d;
			} else {
				gr = g_f32.data() + (static_cast<size_t>(eid) * d_ff_exp + i) * d;
				ur = u_f32.data() + (static_cast<size_t>(eid) * d_ff_exp + i) * d;
			}
			double dg = 0.0, du = 0.0;
			for (uint32_t c = 0u; c < d; c++) {
				dg += static_cast<double>(gr[c]) * static_cast<double>(xt[c]);
				du += static_cast<double>(ur[c]) * static_cast<double>(xt[c]);
			}
			float gv = static_cast<float>(dg);
			float uv = static_cast<float>(du);
			if (moe_scale_input) {
				gv *= ent.weight;
				uv *= ent.weight;
			}
			act[i] = silu_f32(gv) * uv;
		}
		const float out_w = moe_scale_input ? 1.0f : ent.weight;
		const float *dbase = d_f32.data() + static_cast<size_t>(eid) * d * d_ff_exp;
		for (uint32_t r = 0u; r < d; r++) {
			const float *dr = dbase + static_cast<size_t>(r) * d_ff_exp;
			double dd = 0.0;
			for (uint32_t c = 0u; c < d_ff_exp; c++)
				dd += static_cast<double>(dr[c]) * static_cast<double>(act[c]);
			yt[r] += out_w * static_cast<float>(dd);
		}
	}

	double norm2 = 0.0;
	float max_abs = 0.0f;
	for (size_t i = 0u; i < out_ref.size(); i++) {
		norm2 += static_cast<double>(out_ref[i]) * static_cast<double>(out_ref[i]);
		max_abs = std::max(max_abs, std::fabs(out_cold[i] - out_ref[i]));
	}
	const double ref_norm = std::sqrt(norm2);
	CHECK(ref_norm > 1e-2, "reference output norm must be > 1e-2");
	CHECK(max_abs < 1e-4f, "eval_moe_cold_cpu parity exceeded 1e-4");
	std::printf("[PASS] %s (ref_norm=%.4f, max_abs=%.3e)\n", label, ref_norm, max_abs);
}

} /* namespace */

int main()
{
	test_unwrap_expert_compute_bundle_variants();
	run_cold_moe_parity_case(/*fused=*/true, /*interleaved=*/false, /*scale_in=*/false, 20202u,
	                         "mixed_fitq_cold_fused_noninterleaved");
	run_cold_moe_parity_case(/*fused=*/true, /*interleaved=*/true, /*scale_in=*/true, 30303u,
	                         "mixed_fitq_cold_fused_interleaved_scale_in");
	run_cold_moe_parity_case(/*fused=*/false, /*interleaved=*/false, /*scale_in=*/false, 40404u,
	                         "mixed_fitq_cold_separate_gate_up");
	return (g_fails == 0) ? 0 : 1;
}
