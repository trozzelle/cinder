#include "backend/hip_mock/hip_mock_suites.h"
#include "backend/hip_mock/hip_mock_synth_gguf.h"
#include "backend/hip_mock/hip_mock_wmma_helpers.h"
#include "backend/hip_mock/hip_mock_graph_helpers.h"
#include "base/artifact_paths.h"
#include "base/json.h"
#include "core/rope_math.h"
#include "core/scope_types.h"
#include "fit/cli_options.h"
#include "fit/head_screen.h"
#include "formats/lora.h"
#include "harness/mini_gguf.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_exl3.h"
#include "quant/quant_fitq.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/spec/spec_drafter.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder::hip_mock_test
{

/* End-to-end HipBackend + MlxSafetensorsStore + mock HIP tests (zero-copy 3-plane + rollback) */
void test_hip_mlx_end_to_end(const std::string &mock_lib_path, const std::string &hsaco_path,
                             mock_hip_state *(*get_state)(), void (*reset_state)())
{
	/* 13a. 2D MLX Affine + split-row fused (in_proj_qkvz + in_proj_ba) Qwen3.5 checkpoint */
	{
		const uint32_t V = 64u, D = 128u, FF = 128u, NH = 4u, NKV = 2u, HD = 32u;
		const uint32_t SKH = 2u, SVH = 2u, SKD = 32u, SVD = 32u;
		const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 192 */
		const uint32_t SINN = SVH * SVD;                  /* 64 */

		TempDir td("q35_fused");
		CHECK(!td.path.empty());
		std::mt19937 rng(4321u);

		JsonValue qcfg = JsonValue::make_object();
		qcfg["bits"] = 4;
		qcfg["group_size"] = 64;
		qcfg["mode"] = "affine";
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = "qwen3_5";
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["num_hidden_layers"] = 1;
		cfg["hidden_size"] = static_cast<int64_t>(D);
		cfg["intermediate_size"] = static_cast<int64_t>(FF);
		cfg["num_attention_heads"] = static_cast<int64_t>(NH);
		cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
		cfg["head_dim"] = static_cast<int64_t>(HD);
		cfg["rms_norm_eps"] = 1e-6;
		cfg["tie_word_embeddings"] = true;
		cfg["full_attention_interval"] = 4;
		cfg["linear_conv_kernel_dim"] = 4;
		cfg["linear_num_key_heads"] = static_cast<int64_t>(SKH);
		cfg["linear_num_value_heads"] = static_cast<int64_t>(SVH);
		cfg["linear_key_head_dim"] = static_cast<int64_t>(SKD);
		cfg["linear_value_head_dim"] = static_cast<int64_t>(SVD);
		cfg["quantization"] = std::move(qcfg);
		write_mlx_text(td.path / "config.json", json_stringify(cfg));
		write_mlx_tiny_tokenizer(td.path, V);

		std::vector<MlxSfTensor> ts;
		/* Independent F16 scales + BF16 biases across MLX 2D & fused split-row weights */
		add_mlx_affine_tensor(ts, "model.embed_tokens", {V, D}, 4u, 64u, "F16", "BF16",
		                      rng);
		add_mlx_float_tensor(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f),
		                     "BF16");
		const std::string p0 = "model.layers.0.";
		add_mlx_float_tensor(ts, p0 + "input_layernorm.weight", {D},
		                     std::vector<float>(D, 1.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D},
		                     std::vector<float>(D, 1.0f), "BF16");
		add_mlx_affine_tensor(ts, p0 + "linear_attn.in_proj_qkvz", {SQKV + SINN, D}, 4u,
		                      64u, "F16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "linear_attn.in_proj_ba", {2u * SVH, D}, 4u, 64u,
		                      "BF16", "F32", rng);
		add_mlx_affine_tensor(ts, p0 + "linear_attn.out_proj", {D, SINN}, 4u, 64u, "F16",
		                      "BF16", rng);
		add_mlx_float_tensor(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u},
		                     std::vector<float>(SQKV * 4u, 0.1f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.A_log", {SVH},
		                     std::vector<float>(SVH, -1.0f), "F32");
		add_mlx_float_tensor(ts, p0 + "linear_attn.dt_bias", {SVH},
		                     std::vector<float>(SVH, 0.05f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.norm.weight", {SVD},
		                     std::vector<float>(SVD, 1.0f), "BF16");
		add_mlx_affine_tensor(ts, p0 + "mlp.gate_proj", {FF, D}, 4u, 64u, "F16", "BF16",
		                      rng);
		add_mlx_affine_tensor(ts, p0 + "mlp.up_proj", {FF, D}, 4u, 64u, "F16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "mlp.down_proj", {D, FF}, 4u, 64u, "F16", "BF16",
		                      rng);
		write_mlx_safetensors(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig mcfg;
		CHECK(store->parse_model_config(mcfg, &err) == 0);

		/* Exact expected 3-plane H2D byte total vs naive F32-repacked bytes */
		auto mlx_bytes = [](uint32_t rows, uint32_t K, uint32_t bits, uint32_t gs,
		                    size_t s_elem, size_t b_elem) -> size_t {
			const size_t w_rb = static_cast<size_t>((K >> 5) * bits) * 4u;
			const size_t s_rb = static_cast<size_t>(K / gs) * s_elem;
			const size_t b_rb = static_cast<size_t>(K / gs) * b_elem;
			return static_cast<size_t>(rows) * (w_rb + s_rb + b_rb);
		};
		const size_t expected_mlx_bytes =
			mlx_bytes(V, D, 4u, 64u, 2u, 2u) + /* embed_tokens */
			mlx_bytes(SQKV + SINN, D, 4u, 64u, 2u,
		                  2u) + /* in_proj_qkvz (split into 2x3 planes) */
			mlx_bytes(2u * SVH, D, 4u, 64u, 2u,
		                  4u) + /* in_proj_ba (split into 2x3 planes, BF16+F32) */
			mlx_bytes(D, SINN, 4u, 64u, 2u, 2u) + /* out_proj */
			mlx_bytes(FF, D, 4u, 64u, 2u, 2u) +   /* gate_proj */
			mlx_bytes(FF, D, 4u, 64u, 2u, 2u) +   /* up_proj */
			mlx_bytes(D, FF, 4u, 64u, 2u, 2u);    /* down_proj */
		const size_t expected_f32_norms_bytes =
			(static_cast<size_t>(D) * 3u + static_cast<size_t>(SQKV) * 4u +
		         static_cast<size_t>(SVH) * 2u + static_cast<size_t>(SVD)) *
			sizeof(float);
		const size_t expected_total_h2d = expected_mlx_bytes + expected_f32_norms_bytes;
		const size_t naive_f32_mlx_bytes =
			(static_cast<size_t>(V) * D + static_cast<size_t>(SQKV + SINN) * D +
		         static_cast<size_t>(2u * SVH) * D + static_cast<size_t>(D) * SINN +
		         static_cast<size_t>(FF) * D * 2u + static_cast<size_t>(D) * FF) *
			sizeof(float);
		CHECK(expected_mlx_bytes < naive_f32_mlx_bytes / 4u);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			mock_hip_state *st = get_state();
			const int base_allocs = st->active_allocs;
			const int base_mallocs = st->malloc_count;
			const int base_h2d_cnt = st->h2d_memcpy_count;
			const size_t base_h2d_bytes = st->h2d_memcpy_bytes;

			CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == 0);
			const int load_mallocs = st->malloc_count - base_mallocs;
			const int load_h2d_cnt = st->h2d_memcpy_count - base_h2d_cnt;
			const size_t load_h2d_bytes = st->h2d_memcpy_bytes - base_h2d_bytes;

			/* 5 normal 2D MLX weights (15 planes) + 2 split-row MLX weights (12 planes) + 7 F32 1D weights = 34 allocs */
			CHECK(load_mallocs == 34);
			CHECK(load_h2d_cnt == 34);
			CHECK(load_h2d_bytes == expected_total_h2d);

			/* Exhaustively inject mid-plane hipMalloc & hipMemcpyAsync failures across every plane */
			for (int k = 0; k < load_mallocs; k++) {
				st->free_while_async_pending = 0;
				st->fail_malloc_after = k;
				CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == -ENOMEM);
				st->fail_malloc_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}
			for (int k = 0; k < load_h2d_cnt; k++) {
				st->free_while_async_pending = 0;
				st->fail_memcpy_after = k;
				CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == -EIO);
				st->fail_memcpy_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}

			/* Reload cleanly and run single-token + multi-token embed & forward */
			CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == 0);
			CHECK(hip->alloc_state(32u) == 0);
			const int launches_before = st->launch_count;
			const int32_t single_tok = 3;
			CHECK(hip->embed_tokens(&single_tok, 1u) == 0);
			const int32_t toks[2] = {1, 5};
			CHECK(hip->embed_tokens(toks, 2u) == 0);
			CHECK(hip->run_layer_range(0u, 1u, 0u, 2u) == 0);
			std::vector<float> logits(V, 0.0f);
			CHECK(hip->final_norm_and_lm_head(2u, true, logits.data()) == 0);
			CHECK(st->launch_count > launches_before);
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 13b. 3D switch_mlp (layer 0, Q4_G64) + StackedExperts (layer 1, Q8_G32) Qwen3.5-MoE MLX checkpoint */
	{
		const uint32_t V = 64u, D = 128u, NH = 4u, NKV = 2u, HD = 32u;
		const uint32_t SKH = 2u, SVH = 2u, SKD = 32u, SVD = 32u;
		const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 192 */
		const uint32_t SINN = SVH * SVD;                  /* 64 */
		const uint32_t NE = 4u, NK = 2u, DFF_E = 64u, DFF_S = 64u;

		TempDir td("q35_moe");
		CHECK(!td.path.empty());
		std::mt19937 rng(9876u);

		JsonValue tc = JsonValue::make_object();
		tc["model_type"] = "qwen3_5_moe_text";
		tc["vocab_size"] = static_cast<int64_t>(V);
		tc["num_hidden_layers"] = 2;
		tc["hidden_size"] = static_cast<int64_t>(D);
		tc["num_attention_heads"] = static_cast<int64_t>(NH);
		tc["num_key_value_heads"] = static_cast<int64_t>(NKV);
		tc["head_dim"] = static_cast<int64_t>(HD);
		tc["rms_norm_eps"] = 1e-6;
		tc["tie_word_embeddings"] = true;
		tc["attn_output_gate"] = true;
		tc["full_attention_interval"] = 2;
		tc["linear_conv_kernel_dim"] = 4;
		tc["linear_num_key_heads"] = static_cast<int64_t>(SKH);
		tc["linear_num_value_heads"] = static_cast<int64_t>(SVH);
		tc["linear_key_head_dim"] = static_cast<int64_t>(SKD);
		tc["linear_value_head_dim"] = static_cast<int64_t>(SVD);
		tc["num_experts"] = static_cast<int64_t>(NE);
		tc["num_experts_per_tok"] = static_cast<int64_t>(NK);
		tc["moe_intermediate_size"] = static_cast<int64_t>(DFF_E);
		tc["shared_expert_intermediate_size"] = static_cast<int64_t>(DFF_S);
		JsonValue lt = JsonValue::make_array();
		lt.push_back("linear_attention");
		lt.push_back("full_attention");
		tc["layer_types"] = std::move(lt);
		JsonValue rp = JsonValue::make_object();
		rp["rope_theta"] = 10000000.0;
		rp["partial_rotary_factor"] = 0.25;
		tc["rope_parameters"] = std::move(rp);

		JsonValue qcfg = JsonValue::make_object();
		qcfg["bits"] = 4;
		qcfg["group_size"] = 64;
		qcfg["mode"] = "affine";

		JsonValue root = JsonValue::make_object();
		root["model_type"] = "qwen3_5_moe";
		root["quantization"] = std::move(qcfg);
		root["text_config"] = std::move(tc);
		write_mlx_text(td.path / "config.json", json_stringify(root));
		write_mlx_tiny_tokenizer(td.path, V);

		std::vector<MlxSfTensor> ts;
		add_mlx_affine_tensor(ts, "language_model.model.embed_tokens", {V, D}, 4u, 64u,
		                      "BF16", "BF16", rng);
		add_mlx_float_tensor(ts, "language_model.model.norm.weight", {D},
		                     std::vector<float>(D, 1.0f), "BF16");

		/* Layer 0: LinearAttention + 3D switch_mlp (Q4_G64, F16 scales + BF16 biases) */
		const std::string p0 = "language_model.model.layers.0.";
		add_mlx_float_tensor(ts, p0 + "input_layernorm.weight", {D},
		                     std::vector<float>(D, 1.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D},
		                     std::vector<float>(D, 1.0f), "BF16");
		add_mlx_affine_tensor(ts, p0 + "linear_attn.in_proj_qkv", {SQKV, D}, 4u, 64u,
		                      "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "linear_attn.in_proj_z", {SINN, D}, 4u, 64u, "BF16",
		                      "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "linear_attn.in_proj_a", {SVH, D}, 4u, 64u, "BF16",
		                      "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "linear_attn.in_proj_b", {SVH, D}, 4u, 64u, "BF16",
		                      "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "linear_attn.out_proj", {D, SINN}, 4u, 64u, "BF16",
		                      "BF16", rng);
		add_mlx_float_tensor(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u},
		                     std::vector<float>(SQKV * 4u, 0.1f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.A_log", {SVH},
		                     std::vector<float>(SVH, -1.0f), "F32");
		add_mlx_float_tensor(ts, p0 + "linear_attn.dt_bias", {SVH},
		                     std::vector<float>(SVH, 0.05f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.norm.weight", {SVD},
		                     std::vector<float>(SVD, 1.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "mlp.gate.weight", {NE, D},
		                     std::vector<float>(NE * D, 0.02f), "BF16");
		add_mlx_affine_tensor(ts, p0 + "mlp.switch_mlp.gate_proj", {NE, DFF_E, D}, 4u, 64u,
		                      "F16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "mlp.switch_mlp.up_proj", {NE, DFF_E, D}, 4u, 64u,
		                      "F16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "mlp.switch_mlp.down_proj", {NE, D, DFF_E}, 4u, 64u,
		                      "F16", "BF16", rng);
		add_mlx_float_tensor(ts, p0 + "mlp.shared_expert_gate.weight", {1u, D},
		                     std::vector<float>(D, 0.01f), "BF16");
		add_mlx_affine_tensor(ts, p0 + "mlp.shared_expert.gate_proj", {DFF_S, D}, 4u, 64u,
		                      "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "mlp.shared_expert.up_proj", {DFF_S, D}, 4u, 64u,
		                      "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "mlp.shared_expert.down_proj", {D, DFF_S}, 4u, 64u,
		                      "BF16", "BF16", rng);

		/* Layer 1: FullAttention + per-expert experts.{e}.* StackedExperts (Q8_G32, BF16 scales + F32 biases) */
		const std::string p1 = "language_model.model.layers.1.";
		add_mlx_float_tensor(ts, p1 + "input_layernorm.weight", {D},
		                     std::vector<float>(D, 1.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "post_attention_layernorm.weight", {D},
		                     std::vector<float>(D, 1.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "self_attn.q_norm.weight", {HD},
		                     std::vector<float>(HD, 1.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "self_attn.k_norm.weight", {HD},
		                     std::vector<float>(HD, 1.0f), "BF16");
		add_mlx_affine_tensor(ts, p1 + "self_attn.q_proj", {2u * NH * HD, D}, 4u, 64u,
		                      "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p1 + "self_attn.k_proj", {NKV * HD, D}, 4u, 64u, "BF16",
		                      "BF16", rng);
		add_mlx_affine_tensor(ts, p1 + "self_attn.v_proj", {NKV * HD, D}, 4u, 64u, "BF16",
		                      "BF16", rng);
		add_mlx_affine_tensor(ts, p1 + "self_attn.o_proj", {D, NH * HD}, 4u, 64u, "BF16",
		                      "BF16", rng);
		add_mlx_float_tensor(ts, p1 + "mlp.gate.weight", {NE, D},
		                     std::vector<float>(NE * D, 0.03f), "BF16");
		for (uint32_t e = 0; e < NE; e++) {
			const std::string ep = p1 + "mlp.experts." + std::to_string(e) + ".";
			add_mlx_affine_tensor(ts, ep + "gate_proj", {DFF_E, D}, 8u, 32u, "BF16",
			                      "F32", rng);
			add_mlx_affine_tensor(ts, ep + "up_proj", {DFF_E, D}, 8u, 32u, "BF16",
			                      "F32", rng);
			add_mlx_affine_tensor(ts, ep + "down_proj", {D, DFF_E}, 8u, 32u, "BF16",
			                      "F32", rng);
		}
		add_mlx_float_tensor(ts, p1 + "mlp.shared_expert_gate.weight", {1u, D},
		                     std::vector<float>(D, 0.01f), "BF16");
		add_mlx_affine_tensor(ts, p1 + "mlp.shared_expert.gate_proj", {DFF_S, D}, 4u, 64u,
		                      "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p1 + "mlp.shared_expert.up_proj", {DFF_S, D}, 4u, 64u,
		                      "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p1 + "mlp.shared_expert.down_proj", {D, DFF_S}, 4u, 64u,
		                      "BF16", "BF16", rng);

		write_mlx_safetensors(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig mcfg;
		CHECK(store->parse_model_config(mcfg, &err) == 0);
		CHECK(mcfg.arch == ArchKind::Qwen35Moe);

		/* Full model load + forward across both switch_mlp & StackedExperts */
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(*store, mcfg, 0u, 2u, true, true) == 0);
			/* MLX has no fixed grouped-MoE scratch to run out of: the chunk cap stays unbounded. */
			CHECK(hip->moe_cache_capability() != nullptr &&
			      hip->moe_cache_capability()->max_grouped_moe_prefill_tokens() == 0u);
			CHECK(hip->alloc_state(32u) == 0);
			const int32_t toks[4] = {2, 4, 6, 8};
			std::vector<float> logits(V, 0.0f);
			mock_hip_state *st = get_state();
			const int launches_before = st->launch_count;
			st->launch_log_count = 0;
			CHECK(hip->embed_tokens(toks, 4u) == 0);
			CHECK(hip->run_layer_range(0u, 2u, 0u, 4u) == 0);
			auto count_k = [&](const char *name) -> int {
				int n = 0;
				for (int i = 0; i < st->launch_log_count; i++) {
					if (std::strcmp(st->launch_log[i].name, name) == 0)
						n++;
				}
				return n;
			};
			/* 2-layer Qwen3.5 MoE with shared expert fuses pre-FFN residual+norm, inter-layer shexp+res+norm,
			 * and final-layer shexp+res (leaving layer 0 pre-attn rmsnorm + 2 full-attn QK-norm launches). */
			CHECK_EQ(count_k("rmsnorm"), 3);
			CHECK_EQ(count_k("add_residual_rmsnorm"), 2);
			CHECK_EQ(count_k("shared_expert_gate_add_residual_rmsnorm"), 1);
			CHECK_EQ(count_k("shared_expert_gate_add_residual"), 1);
			CHECK_EQ(count_k("shared_expert_gate_add"), 0);
			CHECK_EQ(count_k("add_residual"), 0);
			CHECK(hip->final_norm_and_lm_head(4u, true, logits.data()) == 0);
			CHECK(st->launch_count > launches_before);
		}
		CHECK(get_state()->active_allocs == 0);

		/* Sliced experts_only worker [1, 3): exact 3-plane slice bytes + exhaustive rollback + shared MoE run */
		auto exp_slice_bytes = [](uint32_t n_local, uint32_t R, uint32_t K, uint32_t bits,
		                          uint32_t gs, size_t s_elem, size_t b_elem) -> size_t {
			const size_t w_rb = static_cast<size_t>(K / (32u / bits)) * 4u;
			const size_t s_rb = static_cast<size_t>(K / gs) * s_elem;
			const size_t b_rb = static_cast<size_t>(K / gs) * b_elem;
			return static_cast<size_t>(n_local) * static_cast<size_t>(R) *
			       (w_rb + s_rb + b_rb);
		};
		const size_t expected_worker_bytes =
			/* Layer 0 switch_mlp (2 experts, Q4_G64, F16 + BF16) */
			exp_slice_bytes(2u, DFF_E, D, 4u, 64u, 2u, 2u) * 2u +
			exp_slice_bytes(2u, D, DFF_E, 4u, 64u, 2u, 2u) +
			/* Layer 1 StackedExperts (2 experts, Q8_G32, BF16 + F32) */
			exp_slice_bytes(2u, DFF_E, D, 8u, 32u, 2u, 4u) * 2u +
			exp_slice_bytes(2u, D, DFF_E, 8u, 32u, 2u, 4u);

		reset_state();
		{
			auto worker = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(worker != nullptr);
			mock_hip_state *st = get_state();
			const int base_allocs = st->active_allocs;
			const int base_mallocs = st->malloc_count;
			const int base_h2d_cnt = st->h2d_memcpy_count;
			const size_t base_h2d_bytes = st->h2d_memcpy_bytes;

			ExpertSlice es{};
			es.exp_start = 1u;
			es.exp_end = 3u;
			es.experts_only = true;
			CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) == 0);
			/* 2 layers * 3 expert weights * 3 planes = 18 allocs / 18 H2D copies */
			CHECK((st->malloc_count - base_mallocs) == 18);
			CHECK((st->h2d_memcpy_count - base_h2d_cnt) == 18);
			CHECK((st->h2d_memcpy_bytes - base_h2d_bytes) == expected_worker_bytes);

			/* Exhaustive mid-plane failure rollback for both switch_mlp and StackedExperts */
			for (int k = 0; k < 18; k++) {
				st->free_while_async_pending = 0;
				st->fail_malloc_after = k;
				CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) ==
				      -ENOMEM);
				st->fail_malloc_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}
			for (int k = 0; k < 18; k++) {
				st->free_while_async_pending = 0;
				st->fail_memcpy_after = k;
				CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) ==
				      -EIO);
				st->fail_memcpy_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}

			/* Reload cleanly and execute both layer 0 (switch_mlp) & layer 1 (StackedExperts) */
			CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) == 0);
			CHECK(worker->alloc_state(32u) == 0);

			macrdna_metal_ctx_t *mctx = nullptr;
			macrdna_metal_buf_t *shared = nullptr;
			CHECK(macrdna_metal_ctx_create(&mctx) == 0);
			CHECK(macrdna_metal_hip_alloc(mctx, worker->hip_alloc_fns(), 65536u,
			                              MACRDNA_METAL_FLAG_ALLOW_STAGED,
			                              &shared) == 0);
			struct macrdna_metal_buf_info bi{};
			CHECK(macrdna_metal_buf_get_info(shared, &bi) == 0);
			MoeRouteHeader hdr{};
			hdr.n_tokens = 2u;
			hdr.top_k = mcfg.n_experts_used;
			std::memcpy(static_cast<uint8_t *>(bi.cpu_ptr) + 4096u, &hdr, sizeof(hdr));

			const int launches_before = st->launch_count;
			CHECK(worker->run_moe_experts_from_shared(0u, 2u, shared, 0u, 4096u, 8192u,
			                                          true) == 0);
			CHECK(worker->run_moe_experts_from_shared(1u, 2u, shared, 0u, 4096u, 8192u,
			                                          true) == 0);
			CHECK(st->launch_count > launches_before);

			/* Token-grouped matrix-core MoE: n_tokens = 16 >= kMoeGroupMinTokens on the 2-expert [1, 3) slice
			 * -> max_tiles = min(32, 2) = 2. Layer 0 is switch_mlp Q4_G64, layer 1 StackedExperts Q8_G32. */
			write_moe_route(bi.cpu_ptr, 16384u, 16u, mcfg.n_experts_used,
			                mcfg.n_experts);
			st->launch_log_count = 0;
			CHECK(worker->run_moe_experts_from_shared(0u, 16u, shared, 0u, 16384u,
			                                          32768u, true) == 0);
			CHECK(wmma_grouped_sequence_ok(st, "moe_grouped_gate_up_swiglu_mlx_q4_wmma",
			                               "moe_grouped_down_mlx_q4_wmma",
			                               (DFF_E + 63u) / 64u, (D + 63u) / 64u, 2u,
			                               16u, mcfg.n_experts_used, D));
			st->launch_log_count = 0;
			CHECK(worker->run_moe_experts_from_shared(1u, 16u, shared, 0u, 16384u,
			                                          32768u, true) == 0);
			CHECK(wmma_grouped_sequence_ok(st, "moe_grouped_gate_up_swiglu_mlx_q8_wmma",
			                               "moe_grouped_down_mlx_q8_wmma",
			                               (DFF_E + 63u) / 64u, (D + 63u) / 64u, 2u,
			                               16u, mcfg.n_experts_used, D));

			CHECK(macrdna_metal_buf_destroy(shared) == 0);
			macrdna_metal_ctx_destroy(mctx);
		}
		CHECK(get_state()->active_allocs == 0);

		/* Empty-slice check (exp_start == exp_end == 4, experts_only=true) on 3-plane MLX experts:
		 * must perform zero weight allocations and execute cleanly with zero leaks */
		reset_state();
		{
			auto empty_worker = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(empty_worker != nullptr);
			mock_hip_state *st = get_state();
			const int base_allocs = st->active_allocs;
			const int base_mallocs = st->malloc_count;
			const int base_h2d_cnt = st->h2d_memcpy_count;
			const size_t base_h2d_bytes = st->h2d_memcpy_bytes;

			ExpertSlice empty_es{};
			empty_es.exp_start = 4u;
			empty_es.exp_end = 4u;
			empty_es.experts_only = true;
			CHECK(empty_worker->load_model(*store, mcfg, 0u, 2u, false, false,
			                               empty_es) == 0);
			CHECK(st->active_allocs == base_allocs);
			CHECK(st->malloc_count == base_mallocs);
			CHECK(st->h2d_memcpy_count == base_h2d_cnt);
			CHECK(st->h2d_memcpy_bytes == base_h2d_bytes);

			CHECK(empty_worker->alloc_state(32u) == 0);
			macrdna_metal_ctx_t *mctx = nullptr;
			macrdna_metal_buf_t *shared = nullptr;
			CHECK(macrdna_metal_ctx_create(&mctx) == 0);
			CHECK(macrdna_metal_hip_alloc(mctx, empty_worker->hip_alloc_fns(), 65536u,
			                              MACRDNA_METAL_FLAG_ALLOW_STAGED,
			                              &shared) == 0);
			struct macrdna_metal_buf_info bi{};
			CHECK(macrdna_metal_buf_get_info(shared, &bi) == 0);
			MoeRouteHeader hdr{};
			hdr.n_tokens = 2u;
			hdr.top_k = mcfg.n_experts_used;
			std::memcpy(static_cast<uint8_t *>(bi.cpu_ptr) + 4096u, &hdr, sizeof(hdr));
			CHECK(empty_worker->run_moe_experts_from_shared(0u, 2u, shared, 0u, 4096u,
			                                                8192u, true) == 0);
			CHECK(empty_worker->run_moe_experts_from_shared(1u, 2u, shared, 0u, 4096u,
			                                                8192u, true) == 0);
			CHECK(macrdna_metal_buf_destroy(shared) == 0);
			macrdna_metal_ctx_destroy(mctx);
		}
		CHECK(get_state()->active_allocs == 0);
	}
}

} /* namespace cinder::hip_mock_test */
