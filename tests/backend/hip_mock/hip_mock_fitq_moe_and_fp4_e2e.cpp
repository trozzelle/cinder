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

/*
 * HipBackend::max_grouped_moe_prefill_tokens() over a real load_model: the mini qwen4exp MoE (d_model 32, 4 routed
 * experts, top_k 2, d_ff_expert 32) with FITQ Packed(T4) experts and input rotation. Gate and up are separate device
 * tensors, so each sorted row rotates two copies plus a raw up row through the 16 MiB grouped scratch; the down
 * input rotates one copy.
 */
void test_hip_fitq_moe_chunk_cap(const std::string &mock_lib_path, const std::string &hsaco_path,
                                 mock_hip_state *(*get_state)(), void (*reset_state)())
{
	std::printf("[test_hip_fitq_moe_chunk_cap]\n");

	TempFile base_tf;
	write_minimal_qwen4exp_ple_qsa_gguf(base_tf);
	GgufFile base_gguf;
	ModelConfig cfg{};
	CHECK(base_gguf.open(base_tf.path) == 0);
	CHECK(base_gguf.parse_model_config(cfg) == 0);
	CHECK(cfg.d_model == 32u && cfg.n_experts == 4u && cfg.n_experts_used == 2u &&
	      cfg.d_ff_expert == 32u);

	constexpr uint32_t kDim = 32u;
	constexpr uint32_t kExperts = 4u;
	const FitqCodeSpec *spec = fitq_code_spec(FitqCode::T4);
	CHECK(spec != nullptr);
	uint32_t unit_bits = 0u;
	const float unit = 0.5f;
	std::memcpy(&unit_bits, &unit, sizeof(unit_bits));
	const uint32_t flags =
		fitq_pack_flags(FitqKind::Packed, FitqCode::T4, /*rot_in_log2=*/5u,
	                        /*rot_out_log2=*/0u, /*has_si=*/true, /*has_so=*/false,
	                        /*mixed=*/false);
	const uint32_t si_plane = fitq_sign_in_plane(flags);
	CHECK(si_plane < kMaxWeightPlanes);

	/* One [kDim x kDim x kExperts] FITQ expert tensor: tiled weights, F16 row scales, input sign vector. */
	auto make_view = [&](const std::string &name) {
		TensorView tv;
		tv.name = name;
		tv.format = WeightFormat::Fitq;
		tv.type = GgmlType::Unknown;
		tv.ndims = 3u;
		tv.dims[0] = kDim;
		tv.dims[1] = kDim;
		tv.dims[2] = kExperts;
		WeightBundle &b = tv.bundle;
		b.format = WeightFormat::Fitq;
		b.ggml_type = GgmlType::Unknown;
		b.bits = spec->bits_half / 2u;
		b.format_flags = flags;
		b.format_meta[0] = fitq_pack_meta0(unit_bits, spec->W);
		b.n_planes = fitq_expected_n_planes(flags);
		b.materialized = false;
		WeightPlane &w = b.planes[0];
		w.dtype = PlaneDtype::U32;
		w.layout = PlaneLayout::Tiled2D;
		w.tile_r = 16u;
		w.tile_k = 16u;
		w.row_bytes = (kDim / 16u) * spec->W * 4u;
		w.expert_stride = static_cast<uint64_t>(kDim / 16u) * w.row_bytes;
		w.nbytes = static_cast<size_t>(w.expert_stride) * kExperts;
		WeightPlane &s = b.planes[1];
		s.dtype = PlaneDtype::F16;
		s.layout = PlaneLayout::OutputVec;
		s.tile_r = 1u;
		s.tile_k = 1u;
		s.row_bytes = 2u;
		s.expert_stride = static_cast<uint64_t>(kDim) * 2u;
		s.nbytes = static_cast<size_t>(s.expert_stride) * kExperts;
		WeightPlane &si = b.planes[si_plane];
		si.dtype = PlaneDtype::U32;
		si.layout = PlaneLayout::InputVec;
		si.tile_r = 1u;
		si.tile_k = 1u;
		si.expert_stride = ((static_cast<uint64_t>(kDim) + 31u) / 32u) * 4u;
		si.nbytes = static_cast<size_t>(si.expert_stride) * kExperts;
		return tv;
	};

	class FitqExpertOverlayStore final : public ModelStore
	{
	public:
		FitqExpertOverlayStore(const GgufFile &base, std::vector<TensorView> views)
		    : base_(base), views_(std::move(views))
		{
		}

		bool is_open() const override
		{
			return base_.is_open();
		}
		size_t file_size() const override
		{
			return base_.file_size();
		}
		size_t shard_count() const override
		{
			return base_.shard_count();
		}

		const TensorView *find_tensor(const std::string &name) const override
		{
			if (const TensorView *tv = overlay(name))
				return tv;
			return base_.find_tensor(name);
		}
		void for_each_tensor(
			const std::function<void(const std::string &, const TensorView &)> &fn)
			const override
		{
			base_.for_each_tensor([&](const std::string &name, const TensorView &tv) {
				const TensorView *o = overlay(name);
				fn(name, o ? *o : tv);
			});
		}
		int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override
		{
			return base_.parse_model_config(out, err);
		}
		int resolve_tokenizer_source(TokenizerSource &tok,
		                             std::string *err = nullptr) const override
		{
			return base_.resolve_tokenizer_source(tok, err);
		}
		int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
		                       const uint8_t **out_ptr, size_t *out_nbytes,
		                       std::string *err = nullptr) const override
		{
			if (overlay(tv.name))
				return -ENOTSUP;
			return base_.materialize_tensor(tv, scratch, out_ptr, out_nbytes, err);
		}
		int materialize_bundle(const TensorView &tv,
		                       std::vector<std::vector<uint8_t>> &plane_scratch,
		                       WeightBundle &out, std::string *err = nullptr) const override
		{
			const TensorView *o = overlay(tv.name);
			if (!o)
				return base_.materialize_bundle(tv, plane_scratch, out, err);
			plane_scratch.assign(o->bundle.n_planes, std::vector<uint8_t>());
			out = o->bundle;
			out.materialized = true;
			for (uint32_t p = 0u; p < o->bundle.n_planes; p++) {
				plane_scratch[p].assign(o->bundle.planes[p].nbytes, 0u);
				out.planes[p].data = plane_scratch[p].data();
			}
			return 0;
		}

	private:
		const TensorView *overlay(const std::string &name) const
		{
			for (const TensorView &v : views_) {
				if (v.name == name)
					return &v;
			}
			return nullptr;
		}

		const GgufFile &base_;
		std::vector<TensorView> views_;
	};

	std::vector<TensorView> views;
	views.push_back(make_view("blk.0.ffn_gate_exps.weight"));
	views.push_back(make_view("blk.0.ffn_up_exps.weight"));
	views.push_back(make_view("blk.0.ffn_down_exps.weight"));

	reset_state();
	{
		FitqExpertOverlayStore store(base_gguf, std::move(views));
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		const auto *hip_mc = hip->moe_cache_capability();
		CHECK(hip_mc != nullptr);
		CHECK(hip_mc->max_grouped_moe_prefill_tokens() ==
		      0u); /* nothing loaded: no grouped MoE layer to bound */
		CHECK(hip->load_model(store, cfg, 0u, 1u, true, true) == 0);

		constexpr uint32_t kUsableScratch = 16u * 1024u * 1024u - 255u;
		const uint32_t gate_up_row =
			2u * kDim * 4u + kDim * 4u; /* two rotated copies + raw up row */
		const uint32_t down_row = kDim * 4u;
		const uint32_t rows =
			std::min(kUsableScratch / gate_up_row, kUsableScratch / down_row);
		CHECK(rows == 43690u);
		CHECK(hip_mc->max_grouped_moe_prefill_tokens() ==
		      rows / cfg.n_experts_used); /* 21845 */

		CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
		CHECK(hip_mc->max_grouped_moe_prefill_tokens() ==
		      0u); /* the scalar path never groups: nothing to bound */
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->host_malloc_count == get_state()->host_free_count);
}

void test_hip_fp4_end_to_end(const std::string &mock_lib_path, const std::string &hsaco_path,
                             mock_hip_state *(*get_state)(), void (*reset_state)())
{
	/* 16a. ModelOpt NVFP4 (block-16) Qwen3.5-MoE checkpoint:
	 *      - dense 2/3/4-plane projections, split-row linear projections, native 3D switch_mlp
	 *        (per-expert weight_scale_2 + input_scale and shared scalar weight_scale_2),
	 *      - stacked per-expert experts.{e}.*, multi-plane total_nbytes() H2D upload accounting,
	 *        exhaustive OOM / H2D rollback, decode GEMV + MoE decode + prefill WMMA + grouped MoE WMMA. */
	{
		const uint32_t V = 64u, D = 64u, NH = 2u, NKV = 2u, HD = 32u;
		const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
		const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 96 */
		const uint32_t SINN = SVH * SVD;                  /* 32 */
		const uint32_t NE = 4u, NK = 2u, DFF_E = 64u, DFF_S = 64u;

		TempDir td("fp4_nvfp4_moe");
		CHECK(!td.path.empty());
		std::mt19937 rng(4242u);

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
		qcfg["quant_method"] = "modelopt";
		qcfg["quant_algo"] = "NVFP4";
		qcfg["group_size"] = 16;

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

		/* Layer 0: LinearAttention + native 3D switch_mlp (4-plane per-expert gate/up, 3-plane shared down) */
		const std::string p0 = "language_model.model.layers.0.";
		add_mlx_float_tensor(ts, p0 + "input_layernorm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");
		add_hip_test_nvfp4_2d(ts, p0 + "linear_attn.in_proj_qkvz", SQKV + SINN, D, true,
		                      true, rng);
		add_hip_test_nvfp4_2d(ts, p0 + "linear_attn.in_proj_ba", 2u * SVH, D, true, false,
		                      rng);
		add_hip_test_nvfp4_2d(ts, p0 + "linear_attn.out_proj", D, SINN, true, true, rng);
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
		add_hip_test_nvfp4_3d(ts, p0 + "mlp.switch_mlp.gate_proj", NE, DFF_E, D, true, true,
		                      rng);
		add_hip_test_nvfp4_3d(ts, p0 + "mlp.switch_mlp.up_proj", NE, DFF_E, D, true, false,
		                      rng);
		add_hip_test_nvfp4_3d(ts, p0 + "mlp.switch_mlp.down_proj", NE, D, DFF_E, false,
		                      false, rng);
		add_mlx_float_tensor(ts, p0 + "mlp.shared_expert_gate.weight", {1u, D},
		                     std::vector<float>(D, 0.01f), "BF16");
		add_hip_test_nvfp4_2d(ts, p0 + "mlp.shared_expert.gate_proj", DFF_S, D, true, true,
		                      rng);
		add_hip_test_nvfp4_2d(ts, p0 + "mlp.shared_expert.up_proj", DFF_S, D, true, false,
		                      rng);
		add_hip_test_nvfp4_2d(ts, p0 + "mlp.shared_expert.down_proj", D, DFF_S, false,
		                      false, rng);

		/* Layer 1: FullAttention + per-expert experts.{e}.* */
		const std::string p1 = "language_model.model.layers.1.";
		add_mlx_float_tensor(ts, p1 + "input_layernorm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "post_attention_layernorm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "self_attn.q_norm.weight", {HD},
		                     std::vector<float>(HD, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "self_attn.k_norm.weight", {HD},
		                     std::vector<float>(HD, 0.0f), "BF16");
		add_hip_test_nvfp4_2d(ts, p1 + "self_attn.q_proj", 2u * NH * HD, D, true, true,
		                      rng);
		add_hip_test_nvfp4_2d(ts, p1 + "self_attn.k_proj", NKV * HD, D, true, false, rng);
		add_hip_test_nvfp4_2d(ts, p1 + "self_attn.v_proj", NKV * HD, D, false, false, rng);
		add_hip_test_nvfp4_2d(ts, p1 + "self_attn.o_proj", D, NH * HD, true, true, rng);
		add_mlx_float_tensor(ts, p1 + "mlp.gate.weight", {NE, D},
		                     std::vector<float>(NE * D, 0.03f), "BF16");
		for (uint32_t e = 0u; e < NE; e++) {
			const std::string ep = p1 + "mlp.experts." + std::to_string(e) + ".";
			add_hip_test_nvfp4_2d(ts, ep + "gate_proj", DFF_E, D, true, true, rng);
			add_hip_test_nvfp4_2d(ts, ep + "up_proj", DFF_E, D, true, false, rng);
			add_hip_test_nvfp4_2d(ts, ep + "down_proj", D, DFF_E, true, false, rng);
		}
		add_mlx_float_tensor(ts, p1 + "mlp.shared_expert_gate.weight", {1u, D},
		                     std::vector<float>(D, 0.01f), "BF16");
		add_hip_test_nvfp4_2d(ts, p1 + "mlp.shared_expert.gate_proj", DFF_S, D, true, true,
		                      rng);
		add_hip_test_nvfp4_2d(ts, p1 + "mlp.shared_expert.up_proj", DFF_S, D, true, false,
		                      rng);
		add_hip_test_nvfp4_2d(ts, p1 + "mlp.shared_expert.down_proj", D, DFF_S, true, false,
		                      rng);
		write_mlx_safetensors(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig mcfg;
		CHECK(store->parse_model_config(mcfg, &err) == 0);
		CHECK(mcfg.arch == ArchKind::Qwen35Moe);

		/* Verify TensorView::total_nbytes() accounts for all 4 NVFP4 planes */
		const TensorView *q1_tv = store->find_tensor("blk.1.attn_q.weight");
		CHECK(q1_tv != nullptr && q1_tv->format == WeightFormat::Fp4 &&
		      q1_tv->bundle.n_planes == 4u);
		const uint64_t q1_expected_bytes = static_cast<uint64_t>(2u * NH * HD) * (D / 2u) +
		                                   static_cast<uint64_t>(2u * NH * HD) * (D / 16u) +
		                                   sizeof(float) + sizeof(float);
		CHECK(q1_tv->total_nbytes() == q1_expected_bytes);

		/* Verify full model load + decode (GEMV + MoE decode) + prefill (WMMA + grouped MoE WMMA) */
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(*store, mcfg, 0u, 2u, true, true) == 0);
			CHECK(hip->alloc_state(32u) == 0);

			mock_hip_state *st = get_state();
			std::vector<float> logits(V, 0.0f);

			/* Decode (n_tokens = 1): matmul_fp4_gemv + moe_gate_up_swiglu_fp4 + moe_down_weighted_reduce_fp4 */
			const int32_t tok1 = 3;
			st->launch_log_count = 0;
			CHECK(hip->embed_tokens(&tok1, 1u) == 0);
			CHECK(hip->run_layer_range(0u, 2u, 0u, 1u) == 0);
			CHECK(hip->final_norm_and_lm_head(1u, true, logits.data()) == 0);
			CHECK(mock_log_has_kernel(st, "matmul_fp4_gemv"));
			CHECK(mock_log_has_kernel(st, "moe_gate_up_swiglu_fp4"));
			CHECK(mock_log_has_kernel(st, "moe_down_weighted_reduce_fp4"));

			/* Prefill (n_tokens = 8): matmul_fp4_wmma + token-grouped moe_grouped_*_fp4_wmma */
			const int32_t tok8[8] = {1, 2, 3, 4, 5, 6, 7, 8};
			st->launch_log_count = 0;
			CHECK(hip->embed_tokens(tok8, 8u) == 0);
			CHECK(hip->run_layer_range(0u, 2u, 1u, 8u) == 0);
			CHECK(hip->final_norm_and_lm_head(8u, true, logits.data()) == 0);
			CHECK(mock_log_has_kernel(st, "matmul_fp4_wmma"));
			CHECK(mock_log_has_kernel(st, "moe_grouped_gate_up_swiglu_fp4_wmma"));
			CHECK(mock_log_has_kernel(st, "moe_grouped_down_fp4_wmma"));
		}
		CHECK(get_state()->active_allocs == 0);

		/* Sliced experts_only worker [1, 3): verify exact multi-plane byte accounting + OOM/H2D rollback */
		const size_t exp_nv_per_exp = static_cast<size_t>(DFF_E) * (D / 2u) +
		                              static_cast<size_t>(DFF_E) * (D / 16u);
		const size_t exp_dn_per_exp = static_cast<size_t>(D) * (DFF_E / 2u) +
		                              static_cast<size_t>(D) * (DFF_E / 16u);
		const size_t expected_worker_bytes =
			/* Layer 0 gate: 2 exp * (w+s) + 2*4B gscale + 2*4B iscale (4 planes) */
			2u * exp_nv_per_exp + 2u * 4u + 2u * 4u +
			/* Layer 0 up:   2 exp * (w+s) + 2*4B gscale (3 planes) */
			2u * exp_nv_per_exp + 2u * 4u +
			/* Layer 0 down: 2 exp * (w+s) + 1*4B shared gscale (3 planes!) */
			2u * exp_dn_per_exp + 4u +
			/* Layer 1 gate: 2 exp * (w+s) + 2*4B gscale + 2*4B iscale (4 planes) */
			2u * exp_nv_per_exp + 2u * 4u + 2u * 4u +
			/* Layer 1 up:   2 exp * (w+s) + 2*4B gscale (3 planes) */
			2u * exp_nv_per_exp + 2u * 4u +
			/* Layer 1 down: 2 exp * (w+s) + 2*4B gscale (3 planes) */
			2u * exp_dn_per_exp + 2u * 4u;
		const int expected_worker_planes = 4 + 3 + 3 + 4 + 3 + 3; /* 20 planes total */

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
			CHECK((st->malloc_count - base_mallocs) == expected_worker_planes);
			CHECK((st->h2d_memcpy_count - base_h2d_cnt) == expected_worker_planes);
			CHECK((st->h2d_memcpy_bytes - base_h2d_bytes) == expected_worker_bytes);

			for (int k = 0; k < expected_worker_planes; k++) {
				st->free_while_async_pending = 0;
				st->fail_malloc_after = k;
				CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) ==
				      -ENOMEM);
				st->fail_malloc_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}
			for (int k = 0; k < expected_worker_planes; k++) {
				st->free_while_async_pending = 0;
				st->fail_memcpy_after = k;
				CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) ==
				      -EIO);
				st->fail_memcpy_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 16b. OCP MXFP4 (block-32 U8 E8M0) Qwen3.5-MoE checkpoint with fused 4D gate_up_proj.blocks/.scales:
	 *      verify multi-plane total_nbytes() upload accounting + decode + prefill WMMA + grouped MoE WMMA. */
	{
		const uint32_t V = 64u, D = 64u, NH = 2u, NKV = 2u, HD = 32u;
		const uint32_t NE = 4u, NK = 2u, DFF_E = 64u, DFF_S = 64u;

		TempDir td("fp4_mxfp4_moe");
		CHECK(!td.path.empty());
		std::mt19937 rng(9191u);

		JsonValue qcfg = JsonValue::make_object();
		qcfg["quant_method"] = "mxfp4";
		qcfg["group_size"] = 32;

		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = "qwen3_5_moe";
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["num_hidden_layers"] = 1;
		cfg["hidden_size"] = static_cast<int64_t>(D);
		cfg["num_attention_heads"] = static_cast<int64_t>(NH);
		cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
		cfg["head_dim"] = static_cast<int64_t>(HD);
		cfg["rms_norm_eps"] = 1e-6;
		cfg["tie_word_embeddings"] = true;
		cfg["attn_output_gate"] = true;
		cfg["full_attention_interval"] = 1;
		cfg["num_experts"] = static_cast<int64_t>(NE);
		cfg["num_experts_per_tok"] = static_cast<int64_t>(NK);
		cfg["moe_intermediate_size"] = static_cast<int64_t>(DFF_E);
		cfg["shared_expert_intermediate_size"] = static_cast<int64_t>(DFF_S);
		cfg["quantization_config"] = std::move(qcfg);
		write_mlx_text(td.path / "config.json", json_stringify(cfg));
		write_mlx_tiny_tokenizer(td.path, V);

		std::vector<MlxSfTensor> ts;
		add_mlx_float_tensor(ts, "model.embed_tokens.weight", {V, D},
		                     std::vector<float>(V * D, 0.05f), "BF16");
		add_mlx_float_tensor(ts, "model.norm.weight", {D}, std::vector<float>(D, 0.0f),
		                     "BF16");
		const std::string p0 = "model.layers.0.";
		add_mlx_float_tensor(ts, p0 + "input_layernorm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D},
		                     std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "self_attn.q_norm.weight", {HD},
		                     std::vector<float>(HD, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "self_attn.k_norm.weight", {HD},
		                     std::vector<float>(HD, 0.0f), "BF16");
		add_hip_test_mxfp4_2d(ts, p0 + "self_attn.q_proj", 2u * NH * HD, D, true, rng);
		add_hip_test_mxfp4_2d(ts, p0 + "self_attn.k_proj", NKV * HD, D, false, rng);
		add_hip_test_mxfp4_2d(ts, p0 + "self_attn.v_proj", NKV * HD, D, true, rng);
		add_hip_test_mxfp4_2d(ts, p0 + "self_attn.o_proj", D, NH * HD, false, rng);
		add_mlx_float_tensor(ts, p0 + "mlp.gate.weight", {NE, D},
		                     std::vector<float>(NE * D, 0.02f), "BF16");
		add_hip_test_mxfp4_3d(ts, p0 + "mlp.experts.gate_up_proj", NE, 2u * DFF_E, D, true,
		                      rng);
		add_hip_test_mxfp4_3d(ts, p0 + "mlp.switch_mlp.down_proj", NE, D, DFF_E, false,
		                      rng);
		add_mlx_float_tensor(ts, p0 + "mlp.shared_expert_gate.weight", {1u, D},
		                     std::vector<float>(D, 0.01f), "BF16");
		add_hip_test_mxfp4_2d(ts, p0 + "mlp.shared_expert.gate_proj", DFF_S, D, true, rng);
		add_hip_test_mxfp4_2d(ts, p0 + "mlp.shared_expert.up_proj", DFF_S, D, false, rng);
		add_hip_test_mxfp4_2d(ts, p0 + "mlp.shared_expert.down_proj", D, DFF_S, true, rng);
		write_mlx_safetensors(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig mcfg;
		CHECK(store->parse_model_config(mcfg, &err) == 0);

		const TensorView *gu_tv = store->find_tensor("blk.0.ffn_gate_up_exps.weight");
		CHECK(gu_tv != nullptr && gu_tv->format == WeightFormat::Fp4 &&
		      fp4_is_mxfp4(gu_tv->bundle.format_flags) && gu_tv->bundle.n_planes == 2u);
		const uint64_t expected_gu_total =
			static_cast<uint64_t>(NE) * (2u * DFF_E) * (D / 2u + D / 32u);
		CHECK(gu_tv->total_nbytes() == expected_gu_total);

		/* Verify experts_only upload matches exact 2-plane MXFP4 bytes */
		reset_state();
		{
			auto worker = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(worker != nullptr);
			mock_hip_state *st = get_state();
			const int base_mallocs = st->malloc_count;
			const size_t base_h2d_bytes = st->h2d_memcpy_bytes;
			ExpertSlice es{};
			es.exp_start = 0u;
			es.exp_end = 2u;
			es.experts_only = true;
			CHECK(worker->load_model(*store, mcfg, 0u, 1u, false, false, es) == 0);
			/* fused gate_up (2 planes) + down (2 planes) = 4 planes */
			CHECK((st->malloc_count - base_mallocs) == 4);
			const size_t exp_bytes =
				2u * static_cast<size_t>(2u * DFF_E) * (D / 2u + D / 32u) +
				2u * static_cast<size_t>(D) * (DFF_E / 2u + DFF_E / 32u);
			CHECK((st->h2d_memcpy_bytes - base_h2d_bytes) == exp_bytes);
		}
		CHECK(get_state()->active_allocs == 0);

		/* Full MXFP4 load + decode + prefill WMMA + grouped MoE WMMA */
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == 0);
			CHECK(hip->alloc_state(32u) == 0);

			mock_hip_state *st = get_state();
			std::vector<float> logits(V, 0.0f);
			const int32_t tok1 = 2;
			st->launch_log_count = 0;
			CHECK(hip->embed_tokens(&tok1, 1u) == 0);
			CHECK(hip->run_layer_range(0u, 1u, 0u, 1u) == 0);
			CHECK(hip->final_norm_and_lm_head(1u, true, logits.data()) == 0);
			CHECK(mock_log_has_kernel(st, "matmul_fp4_gemv"));
			CHECK(mock_log_has_kernel(st, "moe_gate_up_swiglu_fp4"));
			CHECK(mock_log_has_kernel(st, "moe_down_weighted_reduce_fp4"));

			const int32_t tok8[8] = {1, 2, 3, 4, 5, 6, 7, 8};
			st->launch_log_count = 0;
			CHECK(hip->embed_tokens(tok8, 8u) == 0);
			CHECK(hip->run_layer_range(0u, 1u, 1u, 8u) == 0);
			CHECK(hip->final_norm_and_lm_head(8u, true, logits.data()) == 0);
			CHECK(mock_log_has_kernel(st, "matmul_fp4_wmma"));
			CHECK(mock_log_has_kernel(st, "moe_grouped_gate_up_swiglu_fp4_wmma"));
			CHECK(mock_log_has_kernel(st, "moe_grouped_down_fp4_wmma"));
		}
		CHECK(get_state()->active_allocs == 0);
	}
}

} /* namespace cinder::hip_mock_test */
