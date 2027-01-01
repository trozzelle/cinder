/*
 * Cinder Unit Tests: tests/unit/formats/test_lora_bind.cpp
 *
 * Offline zero-GPU tests for:
 *  - 4-quadrant (Split/Fused Base) x (Split/Fused Adapter) LoRA binding
 *    across AttnQkv, FfnGateUp, AttnQkvz, and SsmBa
 *  - Per-layer heterogeneous geometry (head_dim_for_layer, n_kv_heads_for_layer,
 *    d_ff_for_layer, has_attn_output_gate, MLA qk_head_dim)
 *  - Exact logical target coverage & explicit rejection of LoraTarget::AttnKvB
 *  - load_expert_vec_f32() over F32/F16/BF16 expert vectors via materialize_bundle()
 */

#include "formats/lora_bind.h"
#include "formats/weight_materializer.h"
#include "harness/test_fixtures.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace
{

using namespace cinder;

int g_fails = 0;

inline LoraSlotKey sk(int32_t l, LoraTarget t)
{
	return LoraSlotKey{l, t};
}

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

LoraTensor make_lora_tensor(int32_t layer, LoraTarget target, uint32_t in_dim, uint32_t out_dim,
                            uint32_t rank = 4u, float scale = 1.0f)
{
	LoraTensor t{};
	t.key = LoraSlotKey{layer, target};
	t.canonical_name = (layer < 0) ? "output.weight"
	                               : ("blk." + std::to_string(layer) + "." +
	                                  lora_target_name(target) + ".weight");
	t.in_dim = in_dim;
	t.out_dim = out_dim;
	t.rank = rank;
	t.base_scale = scale;
	t.a_f16.assign(static_cast<size_t>(rank) * in_dim, f32_to_f16(0.25f));
	t.b_f16.assign(static_cast<size_t>(out_dim) * rank, f32_to_f16(0.5f));
	return t;
}

void test_target_names_and_canonical_roundtrip()
{
	const std::pair<LoraTarget, const char *> cases[] = {
		{LoraTarget::AttnQkvz, "blk.2.attn_qkvz.weight"},
		{LoraTarget::SsmBa, "blk.2.ssm_ba.weight"},
		{LoraTarget::SsmBeta, "blk.2.ssm_beta.weight"},
		{LoraTarget::SsmAlpha, "blk.2.ssm_alpha.weight"},
	};
	for (const auto &[target, canon] : cases) {
		const LoraSlotKey k = lora_slot_key_from_canonical(canon);
		CHECK(k.valid() && k.layer_idx == 2 && k.target == target,
		      "canonical name must round-trip to LoraSlotKey");
		const std::string rebuilt =
			"blk.2." + std::string(lora_target_name(target)) + ".weight";
		CHECK(rebuilt == canon, "lora_target_name must match canonical stem");
	}
}

void test_qkv_four_quadrants()
{
	ModelConfig cfg{};
	cfg.n_layers = 2u;
	cfg.d_model = 64u;
	cfg.n_heads = 4u;
	cfg.n_kv_heads = 2u;
	cfg.head_dim = 16u;
	cfg.d_ff = 96u;

	const LayerProjectionLayout split_l = make_layer_projection_layout(cfg, 0, false, false);
	const LayerProjectionLayout fused_l = make_layer_projection_layout(cfg, 0, true, false);
	CHECK(split_l.q_dim == 64u && split_l.kv_dim == 32u, "Q/KV dims");

	std::vector<BoundLoraSlice> out;
	std::string err;

	/* Q1: Split adapter + Split base */
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::AttnQ, 64u, 64u),
	                                       split_l, out, &err) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(0, LoraTarget::AttnQ) &&
	              out[0].out_offset == 0u && out[0].b_row_offset == 0u && out[0].out_dim == 64u,
	      "Q1 split AttnQ -> split AttnQ");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::AttnK, 64u, 32u),
	                                       split_l, out, &err) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(0, LoraTarget::AttnK) &&
	              out[0].out_dim == 32u,
	      "Q1 split AttnK -> split AttnK");

	/* Q2: Split adapter + Fused base */
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::AttnQ, 64u, 64u),
	                                       fused_l, out, &err) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(0, LoraTarget::AttnQkv) &&
	              out[0].out_offset == 0u && out[0].b_row_offset == 0u,
	      "Q2 split AttnQ -> fused AttnQkv[0..64)");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::AttnK, 64u, 32u),
	                                       fused_l, out, &err) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(0, LoraTarget::AttnQkv) &&
	              out[0].out_offset == 64u && out[0].b_row_offset == 0u,
	      "Q2 split AttnK -> fused AttnQkv[64..96)");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::AttnV, 64u, 32u),
	                                       fused_l, out, &err) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(0, LoraTarget::AttnQkv) &&
	              out[0].out_offset == 96u && out[0].b_row_offset == 0u,
	      "Q2 split AttnV -> fused AttnQkv[96..128)");

	/* Q3: Fused adapter + Fused base */
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::AttnQkv, 64u, 128u),
	                                       fused_l, out, &err) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(0, LoraTarget::AttnQkv) &&
	              out[0].out_offset == 0u && out[0].b_row_offset == 0u &&
	              out[0].out_dim == 128u,
	      "Q3 fused AttnQkv -> fused AttnQkv");

	/* Q4: Fused adapter + Split base */
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::AttnQkv, 64u, 128u),
	                                       split_l, out, &err) == 0 &&
	              out.size() == 3u && out[0].base_key == sk(0, LoraTarget::AttnQ) &&
	              out[0].b_row_offset == 0u && out[0].out_dim == 64u &&
	              out[1].base_key == sk(0, LoraTarget::AttnK) && out[1].b_row_offset == 64u &&
	              out[1].out_dim == 32u && out[2].base_key == sk(0, LoraTarget::AttnV) &&
	              out[2].b_row_offset == 96u && out[2].out_dim == 32u,
	      "Q4 fused AttnQkv -> 3 split slices (Q, K, V)");
}

void test_gate_up_qkvz_ba_quadrants()
{
	ModelConfig cfg{};
	cfg.n_layers = 2u;
	cfg.d_model = 64u;
	cfg.n_heads = 4u;
	cfg.n_kv_heads = 2u;
	cfg.head_dim = 16u;
	cfg.d_ff = 80u;
	cfg.ssm_qkv_dim = 96u;
	cfg.ssm_inner_dim = 48u;
	cfg.ssm_val_heads = 8u;
	cfg.layer_kinds = {LayerKind::FullAttention, LayerKind::LinearAttention};

	std::vector<BoundLoraSlice> out;
	std::string err;

	/* FfnGateUp: all 4 quadrants */
	const LayerProjectionLayout gu_split = make_layer_projection_layout(cfg, 0, false, false);
	const LayerProjectionLayout gu_fused = make_layer_projection_layout(cfg, 0, false, true);
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::FfnGate, 64u, 80u),
	                                       gu_split, out) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(0, LoraTarget::FfnGate),
	      "FfnGate split->split");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::FfnUp, 64u, 80u),
	                                       gu_fused, out) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(0, LoraTarget::FfnGateUp) &&
	              out[0].out_offset == 80u,
	      "FfnUp split->fused");
	CHECK(resolve_lora_bindings_for_tensor(
		      make_lora_tensor(0, LoraTarget::FfnGateUp, 64u, 160u), gu_fused, out) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(0, LoraTarget::FfnGateUp) &&
	              out[0].out_dim == 160u,
	      "FfnGateUp fused->fused");
	CHECK(resolve_lora_bindings_for_tensor(
		      make_lora_tensor(0, LoraTarget::FfnGateUp, 64u, 160u), gu_split, out) == 0 &&
	              out.size() == 2u && out[0].base_key == sk(0, LoraTarget::FfnGate) &&
	              out[0].b_row_offset == 0u && out[1].base_key == sk(0, LoraTarget::FfnUp) &&
	              out[1].b_row_offset == 80u,
	      "FfnGateUp fused->split");

	/* LinearAttention QKVZ & BA: all 4 quadrants each */
	const LayerProjectionLayout lin_split =
		make_layer_projection_layout(cfg, 1, false, false, false, false);
	const LayerProjectionLayout lin_fused =
		make_layer_projection_layout(cfg, 1, false, false, true, true);
	CHECK(lin_split.is_linear_attn && lin_fused.is_linear_attn, "layer 1 is linear attn");

	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(1, LoraTarget::AttnQkv, 64u, 96u),
	                                       lin_split, out) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(1, LoraTarget::AttnQkv) &&
	              out[0].out_dim == 96u,
	      "QKVZ Q1 split AttnQkv -> split AttnQkv");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(1, LoraTarget::AttnGate, 64u, 48u),
	                                       lin_fused, out) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(1, LoraTarget::AttnQkvz) &&
	              out[0].out_offset == 96u && out[0].out_dim == 48u,
	      "QKVZ Q2 split AttnGate -> fused AttnQkvz[96..144)");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(1, LoraTarget::AttnQkvz, 64u, 144u),
	                                       lin_fused, out) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(1, LoraTarget::AttnQkvz) &&
	              out[0].out_dim == 144u,
	      "QKVZ Q3 fused AttnQkvz -> fused AttnQkvz");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(1, LoraTarget::AttnQkvz, 64u, 144u),
	                                       lin_split, out) == 0 &&
	              out.size() == 2u && out[0].base_key == sk(1, LoraTarget::AttnQkv) &&
	              out[0].b_row_offset == 0u && out[0].out_dim == 96u &&
	              out[1].base_key == sk(1, LoraTarget::AttnGate) &&
	              out[1].b_row_offset == 96u && out[1].out_dim == 48u,
	      "QKVZ Q4 fused AttnQkvz -> split AttnQkv + AttnGate");

	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(1, LoraTarget::SsmBeta, 64u, 8u),
	                                       lin_split, out) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(1, LoraTarget::SsmBeta),
	      "BA Q1 split SsmBeta -> split SsmBeta");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(1, LoraTarget::SsmAlpha, 64u, 8u),
	                                       lin_fused, out) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(1, LoraTarget::SsmBa) &&
	              out[0].out_offset == 8u && out[0].out_dim == 8u,
	      "BA Q2 split SsmAlpha -> fused SsmBa[8..16)");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(1, LoraTarget::SsmBa, 64u, 16u),
	                                       lin_fused, out) == 0 &&
	              out.size() == 1u && out[0].base_key == sk(1, LoraTarget::SsmBa) &&
	              out[0].out_dim == 16u,
	      "BA Q3 fused SsmBa -> fused SsmBa");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(1, LoraTarget::SsmBa, 64u, 16u),
	                                       lin_split, out) == 0 &&
	              out.size() == 2u && out[0].base_key == sk(1, LoraTarget::SsmBeta) &&
	              out[0].b_row_offset == 0u && out[0].out_dim == 8u &&
	              out[1].base_key == sk(1, LoraTarget::SsmAlpha) && out[1].b_row_offset == 8u &&
	              out[1].out_dim == 8u,
	      "BA Q4 fused SsmBa -> split SsmBeta + SsmAlpha");
}

void test_heterogeneous_per_layer_and_negatives()
{
	/* Heterogeneous per-layer head_dim / n_kv_heads / d_ff + output-gated Q */
	ModelConfig cfg{};
	cfg.n_layers = 2u;
	cfg.d_model = 64u;
	cfg.n_heads = 4u;
	cfg.n_kv_heads = 2u;
	cfg.head_dim = 16u;
	cfg.d_ff = 64u;
	cfg.has_attn_output_gate = true;
	cfg.layer_head_dims = {16u, 32u};
	cfg.layer_n_kv_heads = {2u, 1u};
	cfg.layer_d_ff = {64u, 128u};

	const LayerProjectionLayout l0 = make_layer_projection_layout(cfg, 0, true, true);
	const LayerProjectionLayout l1 = make_layer_projection_layout(cfg, 1, false, false);
	/* Layer 0: q_dim = 2 * 4 * 16 = 128, kv_dim = 2 * 16 = 32, d_ff = 64 */
	CHECK(l0.q_dim == 128u && l0.kv_dim == 32u && l0.d_ff == 64u, "layer 0 hetero dims");
	/* Layer 1: q_dim = 2 * 4 * 32 = 256, kv_dim = 1 * 32 = 32, d_ff = 128 */
	CHECK(l1.q_dim == 256u && l1.kv_dim == 32u && l1.d_ff == 128u, "layer 1 hetero dims");

	std::vector<BoundLoraSlice> out;
	std::string err;
	/* Gated Q adapter must match 2 * n_heads * head_dim_for_layer(0) == 128, NOT 64! */
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::AttnQ, 64u, 64u), l0,
	                                       out, &err) == -EINVAL,
	      "undersized non-gated Q on gated-Q layer must fail -EINVAL");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::AttnQ, 64u, 128u),
	                                       l0, out, &err) == 0 &&
	              out.size() == 1u && out[0].out_offset == 0u && out[0].out_dim == 128u,
	      "exact gated Q adapter on fused QKV layer 0");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::AttnK, 64u, 32u), l0,
	                                       out, &err) == 0 &&
	              out[0].out_offset == 128u,
	      "K offset after gated Q must be 128");
	CHECK(resolve_lora_bindings_for_tensor(
		      make_lora_tensor(1, LoraTarget::FfnGateUp, 64u, 256u), l1, out, &err) == 0 &&
	              out.size() == 2u && out[1].b_row_offset == 128u,
	      "layer 1 FfnGateUp uses per-layer d_ff=128");

	/* Exact coverage: undersized direct FfnGateUp must fail -EINVAL */
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::FfnGateUp, 64u, 64u),
	                                       l0, out, &err) == -EINVAL,
	      "undersized FfnGateUp must be rejected");

	/* Explicit rejection of AttnKvB with -ENOTSUP and diagnostic */
	err.clear();
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::AttnKvB, 64u, 64u),
	                                       l0, out, &err) == -ENOTSUP &&
	              err.find("attn_kv_b") != std::string::npos,
	      "AttnKvB must fail with -ENOTSUP and explicit diagnostic");

	/* AttnQkvz on full-attention layer must fail -EINVAL */
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::AttnQkvz, 64u, 128u),
	                                       l0, out, &err) == -EINVAL,
	      "AttnQkvz on full-attention layer must fail -EINVAL");

	/* Layer index mismatch, zero-dim, non-finite scale, payload length mismatch */
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(1, LoraTarget::AttnQ, 64u, 256u),
	                                       l0, out, &err) == -EINVAL,
	      "layer mismatch must fail -EINVAL");
	LoraTensor bad = make_lora_tensor(0, LoraTarget::AttnO, 64u, 64u);
	bad.base_scale = std::numeric_limits<float>::quiet_NaN();
	CHECK(resolve_lora_bindings_for_tensor(bad, l0, out, &err) == -EINVAL,
	      "NaN scale must fail -EINVAL");
	LoraTensor zero_out = make_lora_tensor(0, LoraTarget::AttnO, 64u, 0u);
	CHECK(resolve_lora_bindings_for_tensor(zero_out, l0, out, &err) == -EINVAL,
	      "zero out_dim must fail -EINVAL");

	/* Out-of-bounds layer_idx >= cfg.n_layers must leave layout.layer_idx == -1 and fail -EINVAL. */
	const LayerProjectionLayout oob_l = make_layer_projection_layout(cfg, 2, false, false);
	CHECK(oob_l.layer_idx == -1, "out-of-bounds layer_idx must remain -1");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(2, LoraTarget::AttnO, 64u, 64u),
	                                       oob_l, out, &err) == -EINVAL,
	      "out-of-bounds layer direct target must fail -EINVAL");

	/* MLA direct-Q (q_lora_rank == 0) + GLM-5.3 KdaLinearAttention width layout */
	ModelConfig glm{};
	glm.n_layers = 2u;
	glm.d_model = 64u;
	glm.n_heads = 4u;
	glm.n_kv_heads = 1u;
	glm.head_dim = 24u;
	glm.d_ff = 96u;
	glm.mla.kv_lora_rank = 32u;
	glm.mla.q_lora_rank = 0u;
	glm.mla.qk_nope_head_dim = 16u;
	glm.mla.qk_rope_head_dim = 8u;
	glm.glm5.kda.num_heads = 4u;
	glm.glm5.kda.head_dim = 12u; /* kda_w = 48 (differs from MLA q_dim=96 and kv_dim=24) */
	glm.layer_kinds = {LayerKind::DsaMla, LayerKind::KdaLinearAttention};

	const LayerProjectionLayout mla_l = make_layer_projection_layout(glm, 0, false, false);
	CHECK(mla_l.q_dim == 4u * 24u, "MLA direct-Q uses n_heads * qk_head_dim()");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(0, LoraTarget::AttnQ, 64u, 96u),
	                                       mla_l, out, &err) == 0 &&
	              out.size() == 1u && out[0].out_dim == 96u,
	      "MLA direct-Q AttnQ binds cleanly");

	const LayerProjectionLayout kda_l = make_layer_projection_layout(glm, 1, false, false);
	CHECK(kda_l.q_dim == 48u && kda_l.kv_dim == 48u,
	      "KdaLinearAttention uses kda.num_heads * kda.head_dim for Q/K/V");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(1, LoraTarget::AttnQ, 64u, 48u),
	                                       kda_l, out, &err) == 0 &&
	              out.size() == 1u && out[0].out_dim == 48u,
	      "KDA AttnQ binds cleanly");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(1, LoraTarget::AttnK, 64u, 48u),
	                                       kda_l, out, &err) == 0 &&
	              out.size() == 1u && out[0].out_dim == 48u,
	      "KDA AttnK binds cleanly");
	CHECK(resolve_lora_bindings_for_tensor(make_lora_tensor(1, LoraTarget::AttnQkv, 64u, 144u),
	                                       kda_l, out, &err) == 0 &&
	              out.size() == 3u && out[2].b_row_offset == 96u,
	      "KDA fused AttnQkv splits into 3x48 slices");
}

void test_load_expert_vec_f32()
{
	cinder::test_fixtures::TempDir td("expert_vec_f32");
	const std::string cfg_json = R"({
		"model_type": "llama",
		"hidden_size": 8,
		"num_hidden_layers": 1,
		"num_attention_heads": 2,
		"num_key_value_heads": 2,
		"head_dim": 4,
		"intermediate_size": 8,
		"vocab_size": 16
	})";
	CHECK(cinder::test_fixtures::write_text_file(td.path / "config.json", cfg_json),
	      "write config.json");

	const std::vector<float> f32_vals = {1.0f, -2.0f, 3.5f, 0.25f, 4.0f, 5.0f, -6.0f, 7.5f};
	const std::vector<float> f16_vals = {0.5f, -1.5f, 2.0f, 3.0f, -4.0f, 1.25f, 0.75f, -0.25f};
	const std::vector<float> bf16_vals = {2.0f, 4.0f, -8.0f, 1.0f, 0.5f, -0.5f, 3.0f, -3.0f};
	const std::vector<float> nan_vals = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f,
	                                     3.0f};

	std::vector<cinder::test_fixtures::SfTensor> tensors;
	cinder::test_fixtures::add_f32_st(tensors, "model.embed_tokens.weight", {16u, 8u},
	                                  std::vector<float>(128u, 0.1f));
	cinder::test_fixtures::add_f32_st(tensors, "model.layers.0.mlp.experts.gate_up_proj_bias",
	                                  {2u, 4u}, f32_vals);
	tensors.push_back(
		cinder::test_fixtures::SfTensor{"model.layers.0.mlp.experts.down_proj_bias",
	                                        "F16",
	                                        {2u, 4u},
	                                        cinder::test_fixtures::encode_f16(f16_vals)});
	cinder::test_fixtures::add_bf16_st(tensors, "model.layers.0.mlp.experts.up_proj_bias",
	                                   {2u, 4u}, bf16_vals);
	cinder::test_fixtures::add_f32_st(tensors, "model.layers.0.mlp.experts.gate_proj_bias",
	                                  {1u, 4u}, nan_vals);

	bool ok = false;
	cinder::test_fixtures::write_safetensors_file(td.path / "model.safetensors", tensors, &ok);
	CHECK(ok, "write safetensors");

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0 && store != nullptr,
	      err.c_str());
	if (!store)
		return;

	auto check_vec = [&](const char *name, uint32_t eid, const std::vector<float> &expected) {
		const TensorView *tv = store->find_tensor(name);
		CHECK(tv != nullptr, name);
		if (!tv)
			return;
		std::vector<float> got;
		std::string lerr;
		CHECK(load_expert_vec_f32(*store, *tv, eid, 4u, got, &lerr) == 0, lerr.c_str());
		CHECK(got.size() == 4u, name);
		for (size_t i = 0u; i < 4u && i < got.size(); i++)
			CHECK(std::fabs(got[i] - expected[eid * 4u + i]) < 1e-3f, name);
	};

	check_vec("blk.0.ffn_gate_up_exps.bias", 0u, f32_vals);
	check_vec("blk.0.ffn_gate_up_exps.bias", 1u, f32_vals);
	check_vec("blk.0.ffn_down_exps.bias", 1u, f16_vals);
	check_vec("blk.0.ffn_up_exps.bias", 1u, bf16_vals);

	/* OOB expert_id, intra-row width mismatch, NaN payload, and 2-plane scaled GgmlBlock checks */
	const TensorView *tv_f32 = store->find_tensor("blk.0.ffn_gate_up_exps.bias");
	CHECK(tv_f32 != nullptr, "find blk.0.ffn_gate_up_exps.bias");
	std::vector<float> out;
	if (tv_f32) {
		CHECK(load_expert_vec_f32(*store, *tv_f32, 2u, 4u, out, &err) == -EINVAL,
		      "OOB expert_id must fail -EINVAL");
		CHECK(load_expert_vec_f32(*store, *tv_f32, 1u, 2u, out, &err) == -EINVAL,
		      "n_elems < dims[0] intra-row aliasing must fail -EINVAL");
	}
	const TensorView *tv_nan = store->find_tensor("blk.0.ffn_gate_exps.bias");
	CHECK(tv_nan != nullptr, "find blk.0.ffn_gate_exps.bias for NaN check");
	if (tv_nan)
		CHECK(load_expert_vec_f32(*store, *tv_nan, 0u, 4u, out, &err) == -EINVAL,
		      "non-finite expert vec must fail -EINVAL");

	/* Multi-plane GgmlBlock (companion .scale plane) must fail with -ENOTSUP. */
	struct ScaledVecStore final : ModelStore {
		std::vector<float> data{1.0f, 2.0f, 3.0f, 4.0f};
		float gscale = 0.5f;
		bool is_open() const override
		{
			return true;
		}
		size_t file_size() const override
		{
			return 0u;
		}
		size_t shard_count() const override
		{
			return 1u;
		}
		int parse_model_config(ModelConfig &, std::string *) const override
		{
			return 0;
		}
		const TensorView *find_tensor(const std::string &) const override
		{
			return nullptr;
		}
		void for_each_tensor(const std::function<void(const std::string &,
		                                              const TensorView &)> &) const override
		{
		}
		int materialize_bundle(const TensorView &, std::vector<std::vector<uint8_t>> &,
		                       WeightBundle &wb, std::string *) const override
		{
			wb = WeightBundle{};
			wb.format = WeightFormat::GgmlBlock;
			wb.ggml_type = GgmlType::F32;
			wb.format_flags = kGgmlFlagHasGlobalScale;
			wb.n_planes = 2u;
			wb.materialized = true;
			wb.planes[0] = {reinterpret_cast<const uint8_t *>(data.data()),
			                data.size() * sizeof(float),
			                16u,
			                0u,
			                PlaneDtype::RawBlock,
			                PlaneLayout::RowMajor,
			                1u,
			                1u,
			                0u};
			wb.planes[1] = {reinterpret_cast<const uint8_t *>(&gscale),
			                sizeof(float),
			                0u,
			                0u,
			                PlaneDtype::F32,
			                PlaneLayout::InputVec,
			                1u,
			                1u,
			                0u};
			return 0;
		}
		int materialize_tensor(const TensorView &, std::vector<uint8_t> &, const uint8_t **,
		                       size_t *, std::string *) const override
		{
			return -ENOTSUP;
		}
	};
	ScaledVecStore scaled_store;
	TensorView scaled_tv{};
	scaled_tv.name = "scaled_bias";
	scaled_tv.ndims = 2u;
	scaled_tv.dims[0] = 4u;
	scaled_tv.dims[1] = 1u;
	CHECK(load_expert_vec_f32(scaled_store, scaled_tv, 0u, 4u, out, &err) == -ENOTSUP,
	      "2-plane scaled GgmlBlock expert vec must fail -ENOTSUP");

	/* 1D per-expert scalar scale tensor [n_experts] queried with n_elems == 1. */
	struct ScalarScaleStore final : ModelStore {
		std::vector<float> scales{0.25f, 1.5f, 2.75f};
		bool is_open() const override
		{
			return true;
		}
		size_t file_size() const override
		{
			return 0u;
		}
		size_t shard_count() const override
		{
			return 1u;
		}
		int parse_model_config(ModelConfig &, std::string *) const override
		{
			return 0;
		}
		const TensorView *find_tensor(const std::string &) const override
		{
			return nullptr;
		}
		void for_each_tensor(const std::function<void(const std::string &,
		                                              const TensorView &)> &) const override
		{
		}
		int materialize_bundle(const TensorView &, std::vector<std::vector<uint8_t>> &,
		                       WeightBundle &wb, std::string *) const override
		{
			wb = WeightBundle{};
			wb.format = WeightFormat::GgmlBlock;
			wb.ggml_type = GgmlType::F32;
			wb.n_planes = 1u;
			wb.materialized = true;
			wb.planes[0] = {reinterpret_cast<const uint8_t *>(scales.data()),
			                scales.size() * sizeof(float),
			                4u,
			                0u,
			                PlaneDtype::RawBlock,
			                PlaneLayout::RowMajor,
			                1u,
			                1u,
			                0u};
			return 0;
		}
		int materialize_tensor(const TensorView &, std::vector<uint8_t> &, const uint8_t **,
		                       size_t *, std::string *) const override
		{
			return -ENOTSUP;
		}
	};
	ScalarScaleStore scalar_store;
	TensorView scalar_tv{};
	scalar_tv.name = "blk.0.ffn_gate_up_exps.scale";
	scalar_tv.ndims = 1u;
	scalar_tv.dims[0] = 3u;
	CHECK(load_expert_vec_f32(scalar_store, scalar_tv, 0u, 1u, out, &err) == 0 &&
	              out.size() == 1u && std::fabs(out[0] - 0.25f) < 1e-6f,
	      "1D [n_experts] scalar scale expert 0");
	CHECK(load_expert_vec_f32(scalar_store, scalar_tv, 2u, 1u, out, &err) == 0 &&
	              out.size() == 1u && std::fabs(out[0] - 2.75f) < 1e-6f,
	      "1D [n_experts] scalar scale expert 2");
	CHECK(load_expert_vec_f32(scalar_store, scalar_tv, 3u, 1u, out, &err) == -EINVAL,
	      "1D [n_experts] scalar scale OOB expert 3 must fail -EINVAL");
	CHECK(load_expert_vec_f32(scalar_store, scalar_tv, 1u, 2u, out, &err) == -EINVAL,
	      "1D [n_experts] non-scalar n_elems=2 expert_id=1 must fail -EINVAL");
}

} /* namespace */

int main()
{
	test_target_names_and_canonical_roundtrip();
	test_qkv_four_quadrants();
	test_gate_up_qkvz_ba_quadrants();
	test_heterogeneous_per_layer_and_negatives();
	test_load_expert_vec_f32();
	if (g_fails != 0) {
		std::fprintf(stderr, "test_lora_bind: %d failures\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_lora_bind\n");
	return 0;
}
