/*
 * Cinder Unit Tests: tests/unit/formats/test_container_zoo.cpp
 *
 * Layer 3 programmatic TempDir Container Zoo verifying real on-disk container
 * discovery, schema parsing, shared post-recipe config reconciliation, and
 * bounds rejection across safetensors loaders (zero committed binary blobs):
 *  - Shared SafetensorsRecipeStore::open() hf_reconcile_model_config() sentinel
 *    across all 6 safetensors loaders (fp8, fp4, mlx, awq/gptq, exl3, compressed-tensors)
 *  - Qwen4 PLE I64 metadata constants preserved across safetensors loaders
 *  - NVFP4 .weight_scale_2 + .input_scale and GPTQ .g_idx bundle materialization
 *  - Real HF PEFT linear_attn.in_proj_qkvz + linear_attn.in_proj_ba A/B safetensors
 *    canonicalization and 4-quadrant binding
 *  - Malformed / truncated / OOB safetensors shard rejection
 */

#include "formats/lora.h"
#include "formats/lora_bind.h"
#include "formats/model_store.h"
#include "formats/safetensors_hf.h"
#include "harness/test_fixtures.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace
{

using namespace cinder;
using cinder::test_fixtures::add_bf16_st;
using cinder::test_fixtures::add_f32_st;
using cinder::test_fixtures::encode_f16;
using cinder::test_fixtures::encode_f32;
using cinder::test_fixtures::SfTensor;
using cinder::test_fixtures::TempDir;
using cinder::test_fixtures::write_safetensors_file;
using cinder::test_fixtures::write_text_file;

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

std::vector<uint8_t> encode_i64(const std::vector<int64_t> &vals)
{
	std::vector<uint8_t> out(vals.size() * sizeof(int64_t));
	if (!out.empty())
		std::memcpy(out.data(), vals.data(), out.size());
	return out;
}

std::vector<uint8_t> encode_i32(const std::vector<int32_t> &vals)
{
	std::vector<uint8_t> out(vals.size() * sizeof(int32_t));
	if (!out.empty())
		std::memcpy(out.data(), vals.data(), out.size());
	return out;
}

std::vector<uint8_t> encode_i16(const std::vector<int16_t> &vals)
{
	std::vector<uint8_t> out(vals.size() * sizeof(int16_t));
	if (!out.empty())
		std::memcpy(out.data(), vals.data(), out.size());
	return out;
}

std::vector<uint8_t> encode_u32(const std::vector<uint32_t> &vals)
{
	std::vector<uint8_t> out(vals.size() * sizeof(uint32_t));
	if (!out.empty())
		std::memcpy(out.data(), vals.data(), out.size());
	return out;
}

/* Append common Qwen4-like sentinel tensors: q_norm (triggers has_qk_norm reconcile),
 * omitted lm_head (triggers tied_embeddings reconcile), and PLE I64 metadata + ple_key. */
void append_reconcile_and_ple_sentinels(std::vector<SfTensor> &tensors, uint32_t d, uint32_t hd)
{
	add_bf16_st(tensors, "model.embed_tokens.weight", {32u, d},
	            std::vector<float>(32u * d, 0.05f));
	add_f32_st(tensors, "model.norm.weight", {d}, std::vector<float>(d, 1.0f));
	add_f32_st(tensors, "model.layers.0.input_layernorm.weight", {d},
	           std::vector<float>(d, 1.0f));
	add_f32_st(tensors, "model.layers.0.self_attn.q_norm.weight", {hd},
	           std::vector<float>(hd, 1.0f));
	add_f32_st(tensors, "model.layers.0.self_attn.k_norm.weight", {hd},
	           std::vector<float>(hd, 1.0f));
	/* PLE key triggers cfg.ple_layers = {0}, which triggers sf_extract_ple_metadata(). */
	add_bf16_st(tensors, "model.layers.0.ple.key_proj.weight", {16u, d},
	            std::vector<float>(16u * d, 0.02f));
	tensors.push_back(SfTensor{"model.layers.0.ple.ple_embedding.layer_multipliers",
	                           "I64",
	                           {2u},
	                           encode_i64({1315423911ll, 2654435761ll})});
	tensors.push_back(SfTensor{"model.layers.0.ple.ple_embedding.ngram_heads_offsets",
	                           "I64",
	                           {2u},
	                           encode_i64({0ll, 64ll})});
	tensors.push_back(SfTensor{"model.layers.0.ple.ple_embedding.ngram_heads_vocab_sizes",
	                           "I64",
	                           {2u},
	                           encode_i64({64ll, 64ll})});
}

void verify_reconcile_and_ple(const std::filesystem::path &dir, const char *label)
{
	std::unique_ptr<ModelStore> store;
	std::string err;
	const int rc = open_model_store(dir.string(), store, &err);
	CHECK(rc == 0 && store != nullptr, (std::string(label) + " open failed: " + err).c_str());
	if (!store)
		return;
	ModelConfig cfg{};
	CHECK(store->parse_model_config(cfg, &err) == 0, label);
	CHECK(cfg.has_qk_norm, (std::string(label) + ": reconciled has_qk_norm").c_str());
	CHECK(cfg.tied_embeddings, (std::string(label) + ": reconciled tied_embeddings").c_str());
	CHECK(cfg.ple_layers.size() == 1u && cfg.ple_layers[0] == 0u,
	      (std::string(label) + ": reconciled ple_layers").c_str());
	CHECK(cfg.ple_layer_multipliers.size() == 2u &&
	              cfg.ple_layer_multipliers[0] == 1315423911ull,
	      (std::string(label) + ": extracted I64 ple_layer_multipliers").c_str());
	CHECK(cfg.ple_head_offsets.size() == 2u && cfg.ple_head_offsets[1] == 64u,
	      (std::string(label) + ": extracted I64 ple_head_offsets").c_str());
	CHECK(cfg.ple_head_vocab_sizes.size() == 2u && cfg.ple_head_vocab_sizes[0] == 64u,
	      (std::string(label) + ": extracted I64 ple_head_vocab_sizes").c_str());
}

void test_six_safetensors_loaders_reconcile_and_ple()
{
	const uint32_t d = 128u, hd = 64u;

	/* 1. FP8 (block-128 F8E4M3) */
	{
		TempDir td("zoo_fp8");
		const std::string cfg = R"({
			"model_type": "llama", "hidden_size": 128, "num_hidden_layers": 1,
			"num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 64,
			"intermediate_size": 128, "vocab_size": 32, "tie_word_embeddings": false,
			"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}
		})";
		CHECK(write_text_file(td.path / "config.json", cfg), "fp8 config");
		std::vector<SfTensor> t;
		append_reconcile_and_ple_sentinels(t, d, hd);
		t.push_back(SfTensor{"model.layers.0.self_attn.q_proj.weight",
		                     "F8_E4M3",
		                     {d, d},
		                     std::vector<uint8_t>(d * d, 0x38u)});
		add_f32_st(t, "model.layers.0.self_attn.q_proj.weight_scale_inv", {1u, 1u}, {0.5f});
		bool ok = false;
		write_safetensors_file(td.path / "model.safetensors", t, &ok);
		CHECK(ok, "fp8 st");
		verify_reconcile_and_ple(td.path, "fp8");
	}

	/* 2. NVFP4 (with .weight_scale_2 + .input_scale) */
	{
		TempDir td("zoo_nvfp4");
		const std::string cfg = R"({
			"model_type": "llama", "hidden_size": 128, "num_hidden_layers": 1,
			"num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 64,
			"intermediate_size": 128, "vocab_size": 32, "tie_word_embeddings": false,
			"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
		})";
		CHECK(write_text_file(td.path / "config.json", cfg), "nvfp4 config");
		std::vector<SfTensor> t;
		append_reconcile_and_ple_sentinels(t, d, hd);
		t.push_back(SfTensor{"model.layers.0.self_attn.q_proj.weight",
		                     "U8",
		                     {d, d / 2u},
		                     std::vector<uint8_t>(d * (d / 2u), 0x22u)});
		t.push_back(SfTensor{"model.layers.0.self_attn.q_proj.weight_scale",
		                     "F8_E4M3",
		                     {d, d / 16u},
		                     std::vector<uint8_t>(d * (d / 16u), 0x38u)});
		add_f32_st(t, "model.layers.0.self_attn.q_proj.weight_scale_2", {1u}, {0.75f});
		add_f32_st(t, "model.layers.0.self_attn.q_proj.input_scale", {1u}, {1.25f});
		bool ok = false;
		write_safetensors_file(td.path / "model.safetensors", t, &ok);
		CHECK(ok, "nvfp4 st");
		verify_reconcile_and_ple(td.path, "nvfp4");

		std::unique_ptr<ModelStore> store;
		CHECK(open_model_store(td.path.string(), store) == 0 && store != nullptr,
		      "nvfp4 reopen");
		if (store) {
			const TensorView *q = store->find_tensor("blk.0.attn_q.weight");
			CHECK(q != nullptr && q->format == WeightFormat::Fp4, "nvfp4 q_proj");
			if (q) {
				std::vector<std::vector<uint8_t>> psc;
				WeightBundle wb{};
				CHECK(store->materialize_bundle(*q, psc, wb) == 0,
				      "nvfp4 materialize");
				CHECK(fp4_has_global_scale(wb.format_flags) &&
				              fp4_has_input_scale(wb.format_flags) &&
				              wb.n_planes == 4u,
				      "nvfp4 weight_scale_2 + input_scale planes");
				CHECK(validate_materialized_weight_bundle(wb, d, d) == 0,
				      "nvfp4 bundle valid");
			}
		}
	}

	/* 3. MLX Affine (4-bit, group_size=64) */
	{
		TempDir td("zoo_mlx");
		const std::string cfg = R"({
			"model_type": "llama", "hidden_size": 128, "num_hidden_layers": 1,
			"num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 64,
			"intermediate_size": 128, "vocab_size": 32, "tie_word_embeddings": false,
			"quantization": {"bits": 4, "group_size": 64}
		})";
		CHECK(write_text_file(td.path / "config.json", cfg), "mlx config");
		std::vector<SfTensor> t;
		append_reconcile_and_ple_sentinels(t, d, hd);
		t.push_back(SfTensor{"model.layers.0.self_attn.q_proj.weight",
		                     "U32",
		                     {d, d / 8u},
		                     encode_u32(std::vector<uint32_t>(d * (d / 8u), 0x12345678u))});
		t.push_back(SfTensor{"model.layers.0.self_attn.q_proj.scales",
		                     "F16",
		                     {d, d / 64u},
		                     encode_f16(std::vector<float>(d * (d / 64u), 0.1f))});
		t.push_back(SfTensor{"model.layers.0.self_attn.q_proj.biases",
		                     "F16",
		                     {d, d / 64u},
		                     encode_f16(std::vector<float>(d * (d / 64u), 0.0f))});
		bool ok = false;
		write_safetensors_file(td.path / "model.safetensors", t, &ok);
		CHECK(ok, "mlx st");
		verify_reconcile_and_ple(td.path, "mlx");
	}

	/* 4. GPTQ (4-bit with .g_idx permutation plane) */
	{
		TempDir td("zoo_gptq");
		const std::string cfg = R"({
			"model_type": "llama", "hidden_size": 128, "num_hidden_layers": 1,
			"num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 64,
			"intermediate_size": 128, "vocab_size": 32, "tie_word_embeddings": false,
			"quantization_config": {
				"quant_method": "gptq", "bits": 4, "group_size": 64, "desc_act": true
			}
		})";
		CHECK(write_text_file(td.path / "config.json", cfg), "gptq config");
		std::vector<SfTensor> t;
		append_reconcile_and_ple_sentinels(t, d, hd);
		t.push_back(SfTensor{"model.layers.0.self_attn.q_proj.qweight",
		                     "I32",
		                     {d / 8u, d},
		                     encode_i32(std::vector<int32_t>((d / 8u) * d, 0x11111111))});
		t.push_back(SfTensor{"model.layers.0.self_attn.q_proj.scales",
		                     "F16",
		                     {d / 64u, d},
		                     encode_f16(std::vector<float>((d / 64u) * d, 0.1f))});
		t.push_back(SfTensor{
			"model.layers.0.self_attn.q_proj.qzeros",
			"I32",
			{d / 64u, d / 8u},
			encode_i32(std::vector<int32_t>((d / 64u) * (d / 8u), 0x77777777))});
		std::vector<int32_t> gidx(d);
		for (uint32_t k = 0u; k < d; k++)
			gidx[k] = static_cast<int32_t>((d - 1u - k) / 64u);
		t.push_back(SfTensor{
			"model.layers.0.self_attn.q_proj.g_idx", "I32", {d}, encode_i32(gidx)});
		bool ok = false;
		write_safetensors_file(td.path / "model.safetensors", t, &ok);
		CHECK(ok, "gptq st");
		verify_reconcile_and_ple(td.path, "gptq");

		std::unique_ptr<ModelStore> store;
		CHECK(open_model_store(td.path.string(), store) == 0 && store != nullptr,
		      "gptq reopen");
		if (store) {
			const TensorView *q = store->find_tensor("blk.0.attn_q.weight");
			CHECK(q != nullptr && q->format == WeightFormat::AwqGptq, "gptq q_proj");
			if (q) {
				std::vector<std::vector<uint8_t>> psc;
				WeightBundle wb{};
				CHECK(store->materialize_bundle(*q, psc, wb) == 0,
				      "gptq materialize");
				CHECK(awq_gptq_has_g_idx(wb.format_flags) && wb.n_planes == 4u,
				      "gptq g_idx plane preserved");
				CHECK(validate_materialized_weight_bundle(wb, d, d) == 0,
				      "gptq bundle valid");
			}
		}
	}

	/* 5. EXL3 (trellis + suh + svh) */
	{
		TempDir td("zoo_exl3");
		const std::string cfg = R"({
			"model_type": "llama", "hidden_size": 128, "num_hidden_layers": 1,
			"num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 64,
			"intermediate_size": 128, "vocab_size": 32, "tie_word_embeddings": false,
			"quantization_config": {"quant_method": "exl3", "bits": 4}
		})";
		CHECK(write_text_file(td.path / "config.json", cfg), "exl3 config");
		std::vector<SfTensor> t;
		append_reconcile_and_ple_sentinels(t, d, hd);
		/* K=128, R=128 => [K/16, R/16, 16*4] = [8, 8, 64] I16 */
		t.push_back(SfTensor{"model.layers.0.self_attn.q_proj.trellis",
		                     "I16",
		                     {8u, 8u, 64u},
		                     encode_i16(std::vector<int16_t>(8u * 8u * 64u, 7))});
		t.push_back(SfTensor{"model.layers.0.self_attn.q_proj.suh",
		                     "F16",
		                     {d},
		                     encode_f16(std::vector<float>(d, 1.0f))});
		t.push_back(SfTensor{"model.layers.0.self_attn.q_proj.svh",
		                     "F16",
		                     {d},
		                     encode_f16(std::vector<float>(d, 1.0f))});
		bool ok = false;
		write_safetensors_file(td.path / "model.safetensors", t, &ok);
		CHECK(ok, "exl3 st");
		verify_reconcile_and_ple(td.path, "exl3");
	}

	/* 6. Compressed-Tensors (FP8 block) */
	{
		TempDir td("zoo_ct");
		const std::string cfg = R"({
			"model_type": "llama", "hidden_size": 128, "num_hidden_layers": 1,
			"num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 64,
			"intermediate_size": 128, "vocab_size": 32, "tie_word_embeddings": false,
			"quantization_config": {
				"quant_method": "compressed-tensors",
				"format": "float-quantized",
				"config_groups": {
					"group_0": {
						"targets": ["Linear"],
						"weights": {
							"num_bits": 8, "type": "float",
							"strategy": "channel", "symmetric": true
						}
					}
				}
			}
		})";
		CHECK(write_text_file(td.path / "config.json", cfg), "ct config");
		std::vector<SfTensor> t;
		append_reconcile_and_ple_sentinels(t, d, hd);
		t.push_back(SfTensor{"model.layers.0.self_attn.q_proj.weight",
		                     "F8_E4M3",
		                     {d, d},
		                     std::vector<uint8_t>(d * d, 0x38u)});
		add_f32_st(t, "model.layers.0.self_attn.q_proj.weight_scale", {d, 1u},
		           std::vector<float>(d, 0.25f));
		bool ok = false;
		write_safetensors_file(td.path / "model.safetensors", t, &ok);
		CHECK(ok, "ct st");
		verify_reconcile_and_ple(td.path, "compressed-tensors");
	}
}

void test_hf_peft_linear_attn_lora_loading()
{
	TempDir td("zoo_peft_linear_attn");
	const std::string ad_cfg = R"({
		"peft_type": "LORA",
		"r": 4,
		"lora_alpha": 8,
		"target_modules": ["in_proj_qkvz", "in_proj_ba"]
	})";
	CHECK(write_text_file(td.path / "adapter_config.json", ad_cfg), "write adapter_config");

	const uint32_t d = 64u, r = 4u, qkvz_out = 144u, ba_out = 16u;
	std::vector<SfTensor> t;
	add_f32_st(t, "base_model.model.model.layers.0.linear_attn.in_proj_qkvz.lora_A.weight",
	           {r, d}, std::vector<float>(r * d, 0.1f));
	add_f32_st(t, "base_model.model.model.layers.0.linear_attn.in_proj_qkvz.lora_B.weight",
	           {qkvz_out, r}, std::vector<float>(qkvz_out * r, 0.2f));
	add_f32_st(t, "base_model.model.model.layers.0.linear_attn.in_proj_ba.lora_A.weight",
	           {r, d}, std::vector<float>(r * d, 0.15f));
	add_f32_st(t, "base_model.model.model.layers.0.linear_attn.in_proj_ba.lora_B.weight",
	           {ba_out, r}, std::vector<float>(ba_out * r, 0.25f));
	bool ok = false;
	write_safetensors_file(td.path / "adapter_model.safetensors", t, &ok);
	CHECK(ok, "write adapter_model.safetensors");

	ModelConfig cfg{};
	cfg.n_layers = 1u;
	cfg.d_model = d;
	cfg.ssm_qkv_dim = 96u;
	cfg.ssm_inner_dim = 48u;
	cfg.ssm_val_heads = 8u;
	cfg.layer_kinds = {LayerKind::LinearAttention};

	LoraAdapter adapter{};
	std::string err;
	CHECK(load_lora_adapter(td.path.string(), &cfg, adapter, &err) == 0, err.c_str());
	CHECK(adapter.format == LoraFormat::HfPeft && adapter.tensors.size() == 2u,
	      "loaded 2 PEFT linear_attn tensors");

	const LoraTensor *tqkvz = adapter.find_tensor(LoraSlotKey{0, LoraTarget::AttnQkvz});
	const LoraTensor *tba = adapter.find_tensor(LoraSlotKey{0, LoraTarget::SsmBa});
	CHECK(tqkvz != nullptr && tqkvz->in_dim == d && tqkvz->out_dim == qkvz_out,
	      "in_proj_qkvz canonicalized to AttnQkvz");
	CHECK(tba != nullptr && tba->in_dim == d && tba->out_dim == ba_out,
	      "in_proj_ba canonicalized to SsmBa");

	if (tqkvz && tba) {
		const LayerProjectionLayout split_l =
			make_layer_projection_layout(cfg, 0, false, false, false, false);
		std::vector<BoundLoraSlice> slices;
		const LoraSlotKey k_qkv{0, LoraTarget::AttnQkv};
		const LoraSlotKey k_gate{0, LoraTarget::AttnGate};
		const LoraSlotKey k_beta{0, LoraTarget::SsmBeta};
		const LoraSlotKey k_alpha{0, LoraTarget::SsmAlpha};
		CHECK(resolve_lora_bindings_for_tensor(*tqkvz, split_l, slices, &err) == 0 &&
		              slices.size() == 2u && slices[0].base_key == k_qkv &&
		              slices[1].base_key == k_gate,
		      "PEFT AttnQkvz binds across split AttnQkv + AttnGate");
		CHECK(resolve_lora_bindings_for_tensor(*tba, split_l, slices, &err) == 0 &&
		              slices.size() == 2u && slices[0].base_key == k_beta &&
		              slices[1].base_key == k_alpha,
		      "PEFT SsmBa binds across split SsmBeta + SsmAlpha");
	}
}

void test_gemma4_ple_container()
{
	TempDir td("zoo_gemma4_ple");
	const std::string cfg = R"({
		"model_type": "gemma4_text",
		"hidden_size": 128,
		"num_hidden_layers": 2,
		"num_attention_heads": 2,
		"num_key_value_heads": 2,
		"head_dim": 64,
		"intermediate_size": 128,
		"vocab_size": 32,
		"vocab_size_per_layer_input": 32,
		"hidden_size_per_layer_input": 16,
		"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}
	})";
	CHECK(write_text_file(td.path / "config.json", cfg), "gemma4 config");
	std::vector<SfTensor> t;
	add_bf16_st(t, "model.embed_tokens.weight", {32u, 128u},
	            std::vector<float>(32u * 128u, 0.05f));
	add_bf16_st(t, "model.embed_tokens_per_layer.weight", {32u, 32u},
	            std::vector<float>(32u * 32u, 0.02f));
	/* 2 layers * 16 = 32 output rows, 128 input cols, FP8 block-128 scale */
	t.push_back(SfTensor{"model.per_layer_model_projection.weight",
	                     "F8_E4M3",
	                     {32u, 128u},
	                     std::vector<uint8_t>(32u * 128u, 0x38u)});
	add_f32_st(t, "model.per_layer_model_projection.weight_scale_inv", {1u, 1u}, {0.5f});
	add_f32_st(t, "model.per_layer_projection_norm.weight", {16u},
	           std::vector<float>(16u, 0.25f));
	bool ok = false;
	write_safetensors_file(td.path / "model.safetensors", t, &ok);
	CHECK(ok, "gemma4 st");

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0 && store != nullptr,
	      err.c_str());
	if (!store)
		return;
	const TensorView *mp = store->find_tensor("per_layer_model_proj.weight");
	const TensorView *pn = store->find_tensor("per_layer_proj_norm.weight");
	const TensorView *te = store->find_tensor("per_layer_token_embd.weight");
	CHECK(mp != nullptr && mp->format == WeightFormat::Fp8Block2D,
	      "gemma4 per_layer_model_proj FP8");
	CHECK(pn != nullptr && te != nullptr, "gemma4 ple norm & token embd present");
	if (mp) {
		std::vector<std::vector<uint8_t>> psc;
		WeightBundle wb{};
		CHECK(store->materialize_bundle(*mp, psc, wb) == 0 &&
		              validate_materialized_weight_bundle(wb, 128u, 32u) == 0,
		      "gemma4 FP8 per_layer_model_proj bundle valid");
	}
}

void test_malformed_safetensors_bounds_rejected()
{
	/* 1. Truncated payload (data_offsets exceed file length) */
	{
		TempDir td("zoo_bad_trunc");
		CHECK(write_text_file(
			      td.path / "config.json",
			      R"({"model_type":"llama","hidden_size":8,"num_hidden_layers":1,
		                          "num_attention_heads":1,"num_key_value_heads":1,"head_dim":8,
		                          "intermediate_size":8,"vocab_size":8})"),
		      "bad config");
		const std::string hdr =
			R"({"model.embed_tokens.weight":{"dtype":"F32","shape":[8,8],"data_offsets":[0,256]}})";
		const uint64_t hlen = hdr.size();
		std::ofstream f(td.path / "model.safetensors", std::ios::binary);
		f.write(reinterpret_cast<const char *>(&hlen), 8);
		f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
		/* Write only 16 bytes instead of 256! */
		const std::vector<uint8_t> short_data(16u, 0u);
		f.write(reinterpret_cast<const char *>(short_data.data()), 16);
		f.close();

		SafetensorsHfArchive ar;
		std::string err;
		CHECK(ar.open(td.path.string(), &err) != 0,
		      "truncated safetensors shard must be rejected");
	}

	/* 2. Inverted data_offsets [128, 64] */
	{
		TempDir td("zoo_bad_invert");
		CHECK(write_text_file(
			      td.path / "config.json",
			      R"({"model_type":"llama","hidden_size":8,"num_hidden_layers":1,
		                          "num_attention_heads":1,"num_key_value_heads":1,"head_dim":8,
		                          "intermediate_size":8,"vocab_size":8})"),
		      "bad invert config");
		const std::string hdr =
			R"({"model.embed_tokens.weight":{"dtype":"F32","shape":[8,8],"data_offsets":[128,64]}})";
		const uint64_t hlen = hdr.size();
		std::ofstream f(td.path / "model.safetensors", std::ios::binary);
		f.write(reinterpret_cast<const char *>(&hlen), 8);
		f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
		const std::vector<uint8_t> pad(256u, 0u);
		f.write(reinterpret_cast<const char *>(pad.data()), 256);
		f.close();

		SafetensorsHfArchive ar;
		std::string err;
		CHECK(ar.open(td.path.string(), &err) != 0,
		      "inverted safetensors offsets must be rejected");
	}
}

} /* namespace */

int main()
{
	test_six_safetensors_loaders_reconcile_and_ple();
	test_hf_peft_linear_attn_lora_loading();
	test_gemma4_ple_container();
	test_malformed_safetensors_bounds_rejected();
	if (g_fails != 0) {
		std::fprintf(stderr, "test_container_zoo: %d failures\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_container_zoo\n");
	return 0;
}
