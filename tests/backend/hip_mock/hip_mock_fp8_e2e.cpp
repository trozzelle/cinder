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

/* End-to-end HipBackend + Fp8SafetensorsStore + mock HIP tests (dense unaligned split + MoE) */
void test_hip_fp8_end_to_end(const std::string &mock_lib_path, const std::string &hsaco_path,
                             mock_hip_state *(*get_state)(), void (*reset_state)())
{
	/* 14a. Dense Qwen3.5 FP8 checkpoint with UNALIGNED split-row fused projections
	 *      (in_proj_qkvz split at 144 + 48 with tile_r=64 -> phase_b=16;
	 *       in_proj_ba split at 2 + 2 with tile_r=64 -> phase_b=2) + mixed scale layouts */
	{
		const uint32_t V = 64u, D = 128u, FF = 130u, NH = 2u, NKV = 2u, HD = 32u;
		const uint32_t SKH = 2u, SVH = 2u, SKD = 24u, SVD = 24u;
		const uint32_t SQKV =
			2u * SKH * SKD + SVH * SVD; /* 144 (unaligned to tile_r=64!) */
		const uint32_t SINN = SVH * SVD;    /* 48 */
		const uint32_t TR = 64u, TK = 64u;

		TempDir td("fp8_q35_split");
		CHECK(!td.path.empty());
		std::mt19937 rng(2026u);

		JsonValue qcfg = JsonValue::make_object();
		qcfg["quant_method"] = "fp8";
		qcfg["fmt"] = "e4m3";
		qcfg["activation_scheme"] = "dynamic";
		JsonValue wbs = JsonValue::make_array();
		wbs.push_back(static_cast<int64_t>(TR));
		wbs.push_back(static_cast<int64_t>(TK));
		qcfg["weight_block_size"] = std::move(wbs);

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
		cfg["quantization_config"] = std::move(qcfg);
		write_mlx_text(td.path / "config.json", json_stringify(cfg));
		write_mlx_tiny_tokenizer(td.path, V);

		std::vector<MlxSfTensor> ts;
		add_fp8_tensor_2d(ts, "model.embed_tokens", V, D, Fp8TestScaleMode::Tiled2D, TR, TK,
		                  "F32", rng);
		add_mlx_float_tensor(ts, "model.norm.weight", {D}, std::vector<float>(D, 0.0f),
		                     "BF16");
		const std::string p0 = "model.layers.0.";
		add_mlx_float_tensor(ts, p0 + "input_layernorm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");
		/* Unaligned split-row Tiled2D fused projections */
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_qkvz", SQKV + SINN, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_ba", 2u * SVH, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "BF16", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.out_proj", D, SINN,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F16", rng);
		add_mlx_float_tensor(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u},
		                     std::vector<float>(SQKV * 4u, 0.1f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.A_log", {SVH},
		                     std::vector<float>(SVH, -1.0f), "F32");
		add_mlx_float_tensor(ts, p0 + "linear_attn.dt_bias", {SVH},
		                     std::vector<float>(SVH, 0.05f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.norm.weight", {SVD},
		                     std::vector<float>(SVD, 0.0f), "BF16");
		add_fp8_tensor_2d(ts, p0 + "mlp.gate_proj", FF, D, Fp8TestScaleMode::Tiled2D, TR,
		                  TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "mlp.up_proj", FF, D, Fp8TestScaleMode::Tiled2D, TR, TK,
		                  "BF16", rng);
		add_fp8_tensor_2d(ts, p0 + "mlp.down_proj", D, FF,
		                  Fp8TestScaleMode::InputVecPerExpert, TR, TK, "F32", rng);
		write_mlx_safetensors(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig mcfg;
		CHECK(store->parse_model_config(mcfg, &err) == 0);

		/* Verify TensorView::total_nbytes() accounts for both FP8 planes */
		const TensorView *gate_tv = store->find_tensor("blk.0.ffn_gate.weight");
		CHECK(gate_tv != nullptr);
		CHECK(gate_tv->format == WeightFormat::Fp8Block2D);
		CHECK(gate_tv->total_nbytes() ==
		      static_cast<uint64_t>(FF) * D + 3u * 2u * sizeof(float));

		auto fp8_t2d_bytes = [&](uint32_t R, uint32_t K, size_t se) -> size_t {
			const size_t sr = (R + TR - 1u) / TR;
			const size_t sk = (K + TK - 1u) / TK;
			return static_cast<size_t>(R) * K + sr * sk * se;
		};
		/* Split-row Tiled2D byte accounting:
		 * in_proj_qkvz [192,128] -> a=[144,128] (3 tile rows) + b=[48,128] phase=16 (1 tile row) = 4 tile rows
		 * in_proj_ba   [4,128]   -> a=[2,128]   (1 tile row)  + b=[2,128]  phase=2  (1 tile row) = 2 tile rows */
		const size_t expected_fp8_h2d =
			fp8_t2d_bytes(V, D, 4u) + /* embed_tokens */
			static_cast<size_t>(SQKV + SINN) * D +
			(3u + 1u) * 2u * 4u + /* in_proj_qkvz split */
			static_cast<size_t>(2u * SVH) * D +
			(1u + 1u) * 2u * 2u +             /* in_proj_ba split */
			fp8_t2d_bytes(D, SINN, 2u) +      /* out_proj Tiled2D F16 */
			fp8_t2d_bytes(FF, D, 4u) +        /* gate_proj Tiled2D F32 */
			fp8_t2d_bytes(FF, D, 2u) +        /* up_proj Tiled2D BF16 */
			static_cast<size_t>(D) * FF + 4u; /* down_proj InputVec F32 */
		const size_t expected_f32_norms =
			(static_cast<size_t>(D) * 3u + static_cast<size_t>(SQKV) * 4u +
		         static_cast<size_t>(SVH) * 2u + static_cast<size_t>(SVD)) *
			sizeof(float);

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
			/* 5 unsplit 2D FP8 weights (10 planes) + 2 split-row FP8 weights (8 planes) + 7 F32 1D = 25 allocs */
			const int load_mallocs = st->malloc_count - base_mallocs;
			const int load_h2d_cnt = st->h2d_memcpy_count - base_h2d_cnt;
			CHECK(load_mallocs == 25);
			CHECK(load_h2d_cnt == 25);
			CHECK((st->h2d_memcpy_bytes - base_h2d_bytes) ==
			      expected_fp8_h2d + expected_f32_norms);

			/* Exhaustive mid-plane OOM & H2D failure rollback */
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

			/* Reload cleanly and run both decode (n_tokens=1) and prefill (n_tokens=5) */
			CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == 0);
			CHECK(hip->alloc_state(32u) == 0);
			const int32_t t1 = 2;
			const int32_t t5[5] = {1, 2, 3, 4, 5};
			std::vector<float> logits(V, 0.0f);
			const int launches_before = st->launch_count;
			CHECK(hip->embed_tokens(&t1, 1u) == 0);
			CHECK(hip->run_layer_range(0u, 1u, 0u, 1u) == 0);
			CHECK(hip->final_norm_and_lm_head(1u, true, logits.data()) == 0);
			CHECK(hip->embed_tokens(t5, 5u) == 0);
			CHECK(hip->run_layer_range(0u, 1u, 1u, 5u) == 0);
			CHECK(hip->final_norm_and_lm_head(5u, true, logits.data()) == 0);
			CHECK(st->launch_count > launches_before);
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 14b. Qwen3.5-MoE FP8 checkpoint: native 3D switch_mlp (Tiled2D + shared InputVec)
	 *      + StackedExperts (Tiled2D + per-expert InputVec) + experts_only slice [1, 3)
	 *      + empty expert slice [4, 4) */
	{
		const uint32_t V = 64u, D = 128u, NH = 4u, NKV = 2u, HD = 32u;
		const uint32_t SKH = 2u, SVH = 2u, SKD = 32u, SVD = 32u;
		const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 192 */
		const uint32_t SINN = SVH * SVD;                  /* 64 */
		const uint32_t NE = 4u, NK = 2u, DFF_E = 70u, DFF_S = 64u;
		const uint32_t TR = 64u, TK = 64u;

		TempDir td("fp8_q35_moe");
		CHECK(!td.path.empty());
		std::mt19937 rng(7777u);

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
		qcfg["quant_method"] = "fp8";
		qcfg["fmt"] = "e4m3";
		JsonValue wbs = JsonValue::make_array();
		wbs.push_back(static_cast<int64_t>(TR));
		wbs.push_back(static_cast<int64_t>(TK));
		qcfg["weight_block_size"] = std::move(wbs);

		JsonValue root = JsonValue::make_object();
		root["model_type"] = "qwen3_5_moe";
		root["quantization_config"] = std::move(qcfg);
		root["text_config"] = std::move(tc);
		write_mlx_text(td.path / "config.json", json_stringify(root));
		write_mlx_tiny_tokenizer(td.path, V);

		std::vector<MlxSfTensor> ts;
		add_mlx_float_tensor(ts, "language_model.model.embed_tokens.weight", {V, D},
		                     std::vector<float>(V * D, 0.05f), "BF16");
		add_mlx_float_tensor(ts, "language_model.model.norm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");

		/* Layer 0: LinearAttention + native 3D switch_mlp (Tiled2D F32 gate/up + shared InputVec BF16 down) */
		const std::string p0 = "language_model.model.layers.0.";
		add_mlx_float_tensor(ts, p0 + "input_layernorm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_qkv", SQKV, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_z", SINN, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_a", SVH, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_b", SVH, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.out_proj", D, SINN,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_mlx_float_tensor(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u},
		                     std::vector<float>(SQKV * 4u, 0.1f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.A_log", {SVH},
		                     std::vector<float>(SVH, -1.0f), "F32");
		add_mlx_float_tensor(ts, p0 + "linear_attn.dt_bias", {SVH},
		                     std::vector<float>(SVH, 0.05f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.norm.weight", {SVD},
		                     std::vector<float>(SVD, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "mlp.gate.weight", {NE, D},
		                     std::vector<float>(NE * D, 0.02f), "BF16");
		add_fp8_tensor_3d(ts, p0 + "mlp.switch_mlp.gate_proj", NE, DFF_E, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_3d(ts, p0 + "mlp.switch_mlp.up_proj", NE, DFF_E, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "BF16", rng);
		add_fp8_tensor_3d(ts, p0 + "mlp.switch_mlp.down_proj", NE, D, DFF_E,
		                  Fp8TestScaleMode::InputVecShared, TR, TK, "BF16", rng);
		add_mlx_float_tensor(ts, p0 + "mlp.shared_expert_gate.weight", {1u, D},
		                     std::vector<float>(D, 0.01f), "BF16");
		add_fp8_tensor_2d(ts, p0 + "mlp.shared_expert.gate_proj", DFF_S, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "mlp.shared_expert.up_proj", DFF_S, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "mlp.shared_expert.down_proj", D, DFF_S,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);

		/* Layer 1: FullAttention + per-expert experts.{e}.* StackedExperts (Tiled2D BF16 gate/up + per-expert InputVec F16 down) */
		const std::string p1 = "language_model.model.layers.1.";
		add_mlx_float_tensor(ts, p1 + "input_layernorm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "post_attention_layernorm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "self_attn.q_norm.weight", {HD},
		                     std::vector<float>(HD, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "self_attn.k_norm.weight", {HD},
		                     std::vector<float>(HD, 0.0f), "BF16");
		add_fp8_tensor_2d(ts, p1 + "self_attn.q_proj", 2u * NH * HD, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p1 + "self_attn.k_proj", NKV * HD, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p1 + "self_attn.v_proj", NKV * HD, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p1 + "self_attn.o_proj", D, NH * HD,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_mlx_float_tensor(ts, p1 + "mlp.gate.weight", {NE, D},
		                     std::vector<float>(NE * D, 0.03f), "BF16");
		for (uint32_t e = 0; e < NE; e++) {
			const std::string ep = p1 + "mlp.experts." + std::to_string(e) + ".";
			add_fp8_tensor_2d(ts, ep + "gate_proj", DFF_E, D, Fp8TestScaleMode::Tiled2D,
			                  TR, TK, "BF16", rng);
			add_fp8_tensor_2d(ts, ep + "up_proj", DFF_E, D, Fp8TestScaleMode::Tiled2D,
			                  TR, TK, "BF16", rng);
			add_fp8_tensor_2d(ts, ep + "down_proj", D, DFF_E,
			                  Fp8TestScaleMode::InputVecPerExpert, TR, TK, "F16", rng);
		}
		add_mlx_float_tensor(ts, p1 + "mlp.shared_expert_gate.weight", {1u, D},
		                     std::vector<float>(D, 0.01f), "BF16");
		add_fp8_tensor_2d(ts, p1 + "mlp.shared_expert.gate_proj", DFF_S, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p1 + "mlp.shared_expert.up_proj", DFF_S, D,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p1 + "mlp.shared_expert.down_proj", D, DFF_S,
		                  Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);

		write_mlx_safetensors(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig mcfg;
		CHECK(store->parse_model_config(mcfg, &err) == 0);
		CHECK(mcfg.arch == ArchKind::Qwen35Moe);

		/* Full MoE load + forward */
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(*store, mcfg, 0u, 2u, true, true) == 0);
			CHECK(hip->alloc_state(32u) == 0);
			const int32_t toks[4] = {2, 4, 6, 8};
			std::vector<float> logits(V, 0.0f);
			const int launches_before = get_state()->launch_count;
			CHECK(hip->embed_tokens(toks, 4u) == 0);
			CHECK(hip->run_layer_range(0u, 2u, 0u, 4u) == 0);
			CHECK(hip->final_norm_and_lm_head(4u, true, logits.data()) == 0);
			CHECK(get_state()->launch_count > launches_before);
		}
		CHECK(get_state()->active_allocs == 0);

		/* Sliced experts_only worker [1, 3): verify exact 2-plane bytes (including shared InputVec = 2B!) */
		const size_t expected_worker_bytes =
			/* Layer 0 gate (2 exp, Tiled2D F32: sr=2, sk=2) */
			2u * (static_cast<size_t>(DFF_E) * D + 2u * 2u * 4u) +
			/* Layer 0 up   (2 exp, Tiled2D BF16: sr=2, sk=2) */
			2u * (static_cast<size_t>(DFF_E) * D + 2u * 2u * 2u) +
			/* Layer 0 down (2 exp, shared InputVec BF16: 1 scalar = 2B total!) */
			(2u * static_cast<size_t>(D) * DFF_E + 2u) +
			/* Layer 1 gate + up (2 exp each, Tiled2D BF16: sr=2, sk=2) */
			2u * 2u * (static_cast<size_t>(DFF_E) * D + 2u * 2u * 2u) +
			/* Layer 1 down (2 exp, per-expert InputVec F16: 2B per expert) */
			2u * (static_cast<size_t>(D) * DFF_E + 2u);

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
			/* 2 layers * 3 expert weights * 2 planes = 12 allocs / 12 H2D copies */
			CHECK((st->malloc_count - base_mallocs) == 12);
			CHECK((st->h2d_memcpy_count - base_h2d_cnt) == 12);
			CHECK((st->h2d_memcpy_bytes - base_h2d_bytes) == expected_worker_bytes);

			for (int k = 0; k < 12; k++) {
				st->free_while_async_pending = 0;
				st->fail_malloc_after = k;
				CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) ==
				      -ENOMEM);
				st->fail_malloc_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}
			for (int k = 0; k < 12; k++) {
				st->free_while_async_pending = 0;
				st->fail_memcpy_after = k;
				CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) ==
				      -EIO);
				st->fail_memcpy_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}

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

			/* Token-grouped matrix-core MoE (n_tokens = 16, 2-expert [1, 3) slice -> max_tiles = 2). Every
			 * expert plane here is 64x64 Tiled2D / InputVec scaled, so the native FP8 x FP8 kernels apply. */
			write_moe_route(bi.cpu_ptr, 16384u, 16u, mcfg.n_experts_used,
			                mcfg.n_experts);
			for (uint32_t layer = 0u; layer < 2u; layer++) {
				st->launch_log_count = 0;
				CHECK(worker->run_moe_experts_from_shared(
					      layer, 16u, shared, 0u, 16384u, 32768u, true) == 0);
				CHECK(wmma_grouped_sequence_ok(
					st, "moe_grouped_gate_up_swiglu_fp8_wmma_fp8",
					"moe_grouped_down_fp8_wmma_fp8", (DFF_E + 63u) / 64u,
					(D + 63u) / 64u, 2u, 16u, mcfg.n_experts_used, D));
			}

			CHECK(macrdna_metal_buf_destroy(shared) == 0);
			macrdna_metal_ctx_destroy(mctx);
		}
		CHECK(get_state()->active_allocs == 0);

		/* Empty-slice check (exp_start == exp_end == 4, experts_only=true) on 2-plane FP8 experts:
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
			empty_es.exp_start = NE;
			empty_es.exp_end = NE;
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

	/* 14c. Channelwise OutputVec FP8 Qwen3.5-MoE checkpoint (no weight_block_size):
	 *      exercises OutputVec on 2D weights, 2D split-row weights, and StackedExperts
	 *      (plus experts_only slice [1, 3) with exact 2-plane byte accounting) */
	{
		const uint32_t V = 32u, D = 64u, NH = 2u, NKV = 2u, HD = 32u;
		const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
		const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 96 */
		const uint32_t SINN = SVH * SVD;                  /* 32 */
		const uint32_t NE = 4u, NK = 2u, DFF_E = 48u, DFF_S = 32u;

		TempDir td("fp8_q35_outputvec");
		CHECK(!td.path.empty());
		std::mt19937 rng(8888u);

		JsonValue tc = JsonValue::make_object();
		tc["model_type"] = "qwen3_5_moe_text";
		tc["vocab_size"] = static_cast<int64_t>(V);
		tc["num_hidden_layers"] = 1;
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
		tc["layer_types"] = std::move(lt);
		JsonValue rp = JsonValue::make_object();
		rp["rope_theta"] = 10000000.0;
		rp["partial_rotary_factor"] = 0.25;
		tc["rope_parameters"] = std::move(rp);

		JsonValue qcfg = JsonValue::make_object();
		qcfg["quant_method"] = "fp8";
		qcfg["fmt"] = "e4m3";
		/* Omit weight_block_size so channelwise OutputVec scales are allowed */

		JsonValue root = JsonValue::make_object();
		root["model_type"] = "qwen3_5_moe";
		root["quantization_config"] = std::move(qcfg);
		root["text_config"] = std::move(tc);
		write_mlx_text(td.path / "config.json", json_stringify(root));
		write_mlx_tiny_tokenizer(td.path, V);

		std::vector<MlxSfTensor> ts;
		add_fp8_tensor_2d(ts, "language_model.model.embed_tokens", V, D,
		                  Fp8TestScaleMode::OutputVec, 1u, D, "F32", rng);
		add_mlx_float_tensor(ts, "language_model.model.norm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");

		const std::string p0 = "language_model.model.layers.0.";
		add_mlx_float_tensor(ts, p0 + "input_layernorm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_qkvz", SQKV + SINN, D,
		                  Fp8TestScaleMode::OutputVec, 1u, D, "F16", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_ba", 2u * SVH, D,
		                  Fp8TestScaleMode::OutputVec, 1u, D, "BF16", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.out_proj", D, SINN,
		                  Fp8TestScaleMode::OutputVec, 1u, SINN, "F16", rng);
		add_mlx_float_tensor(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u},
		                     std::vector<float>(SQKV * 4u, 0.1f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.A_log", {SVH},
		                     std::vector<float>(SVH, -1.0f), "F32");
		add_mlx_float_tensor(ts, p0 + "linear_attn.dt_bias", {SVH},
		                     std::vector<float>(SVH, 0.05f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.norm.weight", {SVD},
		                     std::vector<float>(SVD, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "mlp.gate.weight", {NE, D},
		                     std::vector<float>(NE * D, 0.02f), "BF16");
		for (uint32_t e = 0; e < NE; e++) {
			const std::string ep = p0 + "mlp.experts." + std::to_string(e) + ".";
			add_fp8_tensor_2d(ts, ep + "gate_proj", DFF_E, D,
			                  Fp8TestScaleMode::OutputVec, 1u, D, "F32", rng);
			add_fp8_tensor_2d(ts, ep + "up_proj", DFF_E, D, Fp8TestScaleMode::OutputVec,
			                  1u, D, "BF16", rng);
			add_fp8_tensor_2d(ts, ep + "down_proj", D, DFF_E,
			                  Fp8TestScaleMode::OutputVec, 1u, DFF_E, "F16", rng);
		}
		add_mlx_float_tensor(ts, p0 + "mlp.shared_expert_gate.weight", {1u, D},
		                     std::vector<float>(D, 0.01f), "BF16");
		add_fp8_tensor_2d(ts, p0 + "mlp.shared_expert.gate_proj", DFF_S, D,
		                  Fp8TestScaleMode::OutputVec, 1u, D, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "mlp.shared_expert.up_proj", DFF_S, D,
		                  Fp8TestScaleMode::OutputVec, 1u, D, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "mlp.shared_expert.down_proj", D, DFF_S,
		                  Fp8TestScaleMode::OutputVec, 1u, DFF_S, "F32", rng);
		write_mlx_safetensors(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig mcfg;
		CHECK(store->parse_model_config(mcfg, &err) == 0);
		CHECK(mcfg.arch == ArchKind::Qwen35Moe);

		/* Full load + forward */
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == 0);
			CHECK(hip->alloc_state(16u) == 0);
			const int32_t toks[2] = {1, 3};
			std::vector<float> logits(V, 0.0f);
			CHECK(hip->embed_tokens(toks, 2u) == 0);
			CHECK(hip->run_layer_range(0u, 1u, 0u, 2u) == 0);
			CHECK(hip->final_norm_and_lm_head(2u, true, logits.data()) == 0);
		}
		CHECK(get_state()->active_allocs == 0);

		/* Sliced experts_only worker [1, 3) on OutputVec StackedExperts */
		const size_t expected_ov_worker_bytes =
			2u * (static_cast<size_t>(DFF_E) * D +
		              static_cast<size_t>(DFF_E) * 4u) + /* gate F32 */
			2u * (static_cast<size_t>(DFF_E) * D +
		              static_cast<size_t>(DFF_E) * 2u) + /* up BF16 */
			2u * (static_cast<size_t>(D) * DFF_E +
		              static_cast<size_t>(D) * 2u); /* down F16 */
		reset_state();
		{
			auto worker = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(worker != nullptr);
			mock_hip_state *st = get_state();
			const int base_mallocs = st->malloc_count;
			const size_t base_h2d_bytes = st->h2d_memcpy_bytes;
			ExpertSlice es{};
			es.exp_start = 1u;
			es.exp_end = 3u;
			es.experts_only = true;
			CHECK(worker->load_model(*store, mcfg, 0u, 1u, false, false, es) == 0);
			CHECK((st->malloc_count - base_mallocs) == 6);
			CHECK((st->h2d_memcpy_bytes - base_h2d_bytes) == expected_ov_worker_bytes);
		}
		CHECK(get_state()->active_allocs == 0);
	}
}

} /* namespace cinder::hip_mock_test */
