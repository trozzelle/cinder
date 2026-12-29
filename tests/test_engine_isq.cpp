/*
 * Unit & CPU end-to-end tests for load-time in-situ quantization (ISQ:
 * engine/quant_isq.{h,cpp}) across q8_0, fp8, q4_0, mlx8, mlx4, mxfp4,
 * Metadata mode, prefix-cache fingerprinting, auto-fit resolution, and
 * dense + MoE CPU forward-pass accuracy.
 */

#include "backend.h"
#include "ggml_dequant.h"
#include "json.h"
#include "model_fit.h"
#include "model_store.h"
#include "quant_format.h"
#include "quant_fp4.h"
#include "quant_isq.h"
#include "test_fixtures.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;
using namespace cinder::test_fixtures;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

void test_option_parsing_and_eligibility()
{
	IsqOptions opt{};
	CHECK(parse_isq_option("none", opt) && !opt.is_auto && opt.scheme == IsqScheme::None,
	      "none");
	CHECK(parse_isq_option("auto", opt) && opt.is_auto && opt.scheme == IsqScheme::None,
	      "auto");
	CHECK(parse_isq_option("Q8_0", opt) && !opt.is_auto && opt.scheme == IsqScheme::Q8_0,
	      "Q8_0");
	CHECK(parse_isq_option("fp8", opt) && opt.scheme == IsqScheme::Fp8, "fp8");
	CHECK(parse_isq_option("f8_e4m3", opt) && opt.scheme == IsqScheme::Fp8, "f8_e4m3");
	CHECK(parse_isq_option("q4_0", opt) && opt.scheme == IsqScheme::Q4_0, "q4_0");
	CHECK(parse_isq_option("mlx8", opt) && opt.scheme == IsqScheme::Mlx8, "mlx8");
	CHECK(parse_isq_option("mlx4", opt) && opt.scheme == IsqScheme::Mlx4, "mlx4");
	CHECK(parse_isq_option("mxfp4", opt) && opt.scheme == IsqScheme::Mxfp4, "mxfp4");
	CHECK(!parse_isq_option("int3", opt), "invalid scheme rejected");
	CHECK(!parse_isq_option("", opt), "empty scheme rejected");

	/* Eligibility policy */
	IsqOptions q8{};
	q8.scheme = IsqScheme::Q8_0;
	IsqOptions mlx4{};
	mlx4.scheme = IsqScheme::Mlx4;
	IsqOptions fp8{};
	fp8.scheme = IsqScheme::Fp8;

	auto mk_tv = [](const std::string &name, GgmlType dt, uint64_t K, uint64_t R,
	                uint64_t E = 1u) {
		TensorView tv{};
		tv.name = name;
		tv.format = WeightFormat::GgmlBlock;
		tv.type = dt;
		tv.ndims = (E > 1u) ? 3u : 2u;
		tv.dims[0] = K;
		tv.dims[1] = R;
		tv.dims[2] = E;
		return tv;
	};

	CHECK(isq_tensor_eligible("blk.0.attn_q.weight",
	                          mk_tv("blk.0.attn_q.weight", GgmlType::BF16, 128u, 64u), q8),
	      "blk.0.attn_q.weight BF16 eligible");
	CHECK(isq_tensor_eligible("blk.2.ffn_gate_exps.weight",
	                          mk_tv("blk.2.ffn_gate_exps.weight", GgmlType::F16, 128u, 64u, 4u),
	                          mlx4),
	      "3D MoE expert eligible");
	CHECK(!isq_tensor_eligible("blk.0.ffn_gate_inp.weight",
	                           mk_tv("blk.0.ffn_gate_inp.weight", GgmlType::F32, 128u, 8u), q8),
	      "MoE router excluded");
	CHECK(!isq_tensor_eligible("blk.0.attn_norm.weight",
	                           mk_tv("blk.0.attn_norm.weight", GgmlType::F32, 128u, 1u), q8),
	      "norm excluded");
	CHECK(!isq_tensor_eligible("blk.0.ssm_conv1d.weight",
	                           mk_tv("blk.0.ssm_conv1d.weight", GgmlType::F32, 4u, 128u), q8),
	      "ssm_conv1d excluded");
	CHECK(!isq_tensor_eligible(
		      "vision.blocks.0.attn.qkv.weight",
		      mk_tv("vision.blocks.0.attn.qkv.weight", GgmlType::F16, 128u, 128u), q8),
	      "vision weight excluded");
	CHECK(!isq_tensor_eligible("blk.0.attn_q.weight",
	                           mk_tv("blk.0.attn_q.weight", GgmlType::Q4_K, 128u, 64u), q8),
	      "already-quantized GGUF tensor excluded");
	CHECK(!isq_tensor_eligible("blk.0.attn_q.weight",
	                           mk_tv("blk.0.attn_q.weight", GgmlType::BF16, 96u, 64u), mlx4),
	      "K=96 not divisible by mlx4 group_size=64 excluded");
	CHECK(isq_tensor_eligible("blk.0.attn_q.weight",
	                          mk_tv("blk.0.attn_q.weight", GgmlType::BF16, 96u, 64u), q8),
	      "K=96 divisible by q8_0 block_size=32 eligible");
	CHECK(!isq_tensor_eligible("token_embd.weight",
	                           mk_tv("token_embd.weight", GgmlType::BF16, 128u, 64u), q8),
	      "token_embd excluded by default");
	IsqOptions q8_emb = q8;
	q8_emb.quantize_embed = true;
	CHECK(isq_tensor_eligible("token_embd.weight",
	                          mk_tv("token_embd.weight", GgmlType::BF16, 128u, 64u), q8_emb),
	      "token_embd eligible when quantize_embed=true");
	IsqOptions fp8_emb = fp8;
	fp8_emb.quantize_embed = true;
	CHECK(!isq_tensor_eligible("token_embd.weight",
	                           mk_tv("token_embd.weight", GgmlType::BF16, 128u, 64u), fp8_emb),
	      "token_embd stays unquantized for fp8 (no embed_lookup_fp8)");

	std::printf("[PASS] isq_option_parsing_and_eligibility\n");
}

void test_row_quantizers_accuracy_and_edge_cases()
{
	std::mt19937 rng(20261215u);
	std::normal_distribution<float> ndist(0.0f, 0.25f);
	const uint32_t K = 256u;
	const uint32_t R = 8u;
	std::vector<float> mat(R * K);
	for (uint32_t r = 0u; r < R; r++) {
		for (uint32_t k = 0u; k < K; k++) {
			if (r == 0u)
				mat[r * K + k] = 0.0f; /* all-zero row */
			else if (r == 1u)
				mat[r * K + k] = (k == 7u) ? 1e-32f : 0.0f; /* tiny subnormal row */
			else if (r == 2u)
				mat[r * K + k] = (k & 1u) ? 50.0f : -50.0f; /* large magnitude */
			else
				mat[r * K + k] = ndist(rng);
		}
	}

	struct SchemeCheck {
		IsqScheme scheme;
		float min_cos;
	};
	const SchemeCheck checks[] = {
		{IsqScheme::Q8_0, 0.9995f}, {IsqScheme::Fp8, 0.9950f},  {IsqScheme::Mlx8, 0.9995f},
		{IsqScheme::Mlx4, 0.9850f}, {IsqScheme::Q4_0, 0.9800f}, {IsqScheme::Mxfp4, 0.9750f},
	};

	for (const SchemeCheck &sc : checks) {
		TensorView src{};
		src.name = "blk.0.attn_q.weight";
		src.format = WeightFormat::GgmlBlock;
		src.type = GgmlType::F32;
		src.ndims = 2u;
		src.dims[0] = K;
		src.dims[1] = R;
		src.data = reinterpret_cast<const uint8_t *>(mat.data());
		src.nbytes = mat.size() * sizeof(float);

		IsqOptions opts{};
		opts.scheme = sc.scheme;
		TensorView qtv{};
		bool is_q = false;
		CHECK(isq_transform_tensor_view(src.name, src, opts, qtv, is_q) == 0 && is_q,
		      "isq_transform_tensor_view succeeds");

		const uint32_t np = qtv.bundle.n_planes;
		std::vector<std::vector<uint8_t>> planes(np);
		for (uint32_t p = 0u; p < np; p++)
			planes[p].resize(qtv.bundle.planes[p].nbytes);

		for (uint32_t r = 0u; r < R; r++) {
			const float *row = mat.data() + static_cast<size_t>(r) * K;
			switch (sc.scheme) {
			case IsqScheme::Q8_0:
				isq_quantize_row_q8_0(row, K,
				                      planes[0].data() +
				                              r * qtv.bundle.planes[0].row_bytes);
				break;
			case IsqScheme::Q4_0:
				isq_quantize_row_q4_0(row, K,
				                      planes[0].data() +
				                              r * qtv.bundle.planes[0].row_bytes);
				break;
			case IsqScheme::Fp8: {
				float s = 1.0f;
				isq_quantize_row_fp8(row, K, planes[0].data() + r * K, &s);
				std::memcpy(planes[1].data() + r * 4u, &s, 4u);
				break;
			}
			case IsqScheme::Mlx8:
				isq_quantize_row_mlx8(
					row, K,
					planes[0].data() + r * qtv.bundle.planes[0].row_bytes,
					planes[1].data() + r * qtv.bundle.planes[1].row_bytes,
					planes[2].data() + r * qtv.bundle.planes[2].row_bytes);
				break;
			case IsqScheme::Mlx4:
				isq_quantize_row_mlx4(
					row, K,
					planes[0].data() + r * qtv.bundle.planes[0].row_bytes,
					planes[1].data() + r * qtv.bundle.planes[1].row_bytes,
					planes[2].data() + r * qtv.bundle.planes[2].row_bytes);
				break;
			case IsqScheme::Mxfp4:
				isq_quantize_row_mxfp4(
					row, K,
					planes[0].data() + r * qtv.bundle.planes[0].row_bytes,
					planes[1].data() + r * qtv.bundle.planes[1].row_bytes);
				break;
			case IsqScheme::None:
				break;
			}
		}

		qtv.bundle.materialized = true;
		for (uint32_t p = 0u; p < np; p++)
			qtv.bundle.planes[p].data = planes[p].data();
		qtv.data = planes[0].data();

		CHECK(validate_weight_matrix(&qtv, K, R) == 0,
		      "quantized bundle passes validate_weight_matrix");

		std::vector<float> dq;
		CHECK(load_weight_f32(&qtv, dq) == 0 && dq.size() == mat.size(),
		      "load_weight_f32 succeeds on ISQ output");
		for (float v : dq)
			CHECK(std::isfinite(v), "dequantized ISQ value must be finite");
		/* Row 0 (all-zero) must reconstruct to exact 0.0f */
		for (uint32_t k = 0u; k < K; k++)
			CHECK(dq[k] == 0.0f, "all-zero row reconstructs to 0.0f");

		const float cos = cosine_similarity(mat, dq);
		if (cos < sc.min_cos) {
			std::fprintf(stderr, "FAIL [%s]: cos=%.5f < %.5f\n",
			             isq_scheme_name(sc.scheme), cos, sc.min_cos);
			g_fails++;
		}
	}

	std::printf("[PASS] isq_row_quantizers_accuracy_and_edge_cases\n");
}

void write_dense_bf16_qwen3(const fs::path &dir, uint32_t V, uint32_t D, uint32_t FF, uint32_t NH,
                            uint32_t NKV, uint32_t HD, uint32_t L, std::mt19937 &rng)
{
	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3";
	cfg["vocab_size"] = static_cast<int64_t>(V);
	cfg["num_hidden_layers"] = static_cast<int64_t>(L);
	cfg["hidden_size"] = static_cast<int64_t>(D);
	cfg["intermediate_size"] = static_cast<int64_t>(FF);
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"] = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["tie_word_embeddings"] = false;
	write_text_file(dir / "config.json", json_stringify(cfg));

	std::normal_distribution<float> wdist(0.0f, 0.08f);
	auto rand_vec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = wdist(rng);
		return v;
	};

	std::vector<SfTensor> ts;
	add_bf16_st(ts, "model.embed_tokens.weight", {V, D}, rand_vec(V * D));
	add_bf16_st(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	add_bf16_st(ts, "lm_head.weight", {V, D}, rand_vec(V * D));
	for (uint32_t l = 0u; l < L; l++) {
		std::string p = "model.layers." + std::to_string(l) + ".";
		add_bf16_st(ts, p + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16_st(ts, p + "post_attention_layernorm.weight", {D},
		            std::vector<float>(D, 1.0f));
		add_bf16_st(ts, p + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_bf16_st(ts, p + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_bf16_st(ts, p + "self_attn.q_proj.weight", {NH * HD, D}, rand_vec(NH * HD * D));
		add_bf16_st(ts, p + "self_attn.k_proj.weight", {NKV * HD, D},
		            rand_vec(NKV * HD * D));
		add_bf16_st(ts, p + "self_attn.v_proj.weight", {NKV * HD, D},
		            rand_vec(NKV * HD * D));
		add_bf16_st(ts, p + "self_attn.o_proj.weight", {D, NH * HD}, rand_vec(D * NH * HD));
		add_bf16_st(ts, p + "mlp.gate_proj.weight", {FF, D}, rand_vec(FF * D));
		add_bf16_st(ts, p + "mlp.up_proj.weight", {FF, D}, rand_vec(FF * D));
		add_bf16_st(ts, p + "mlp.down_proj.weight", {D, FF}, rand_vec(D * FF));
	}
	write_safetensors_file(dir / "model.safetensors", ts);
}

void test_store_metadata_fingerprints_and_cpu_e2e()
{
	const uint32_t V = 64u, D = 128u, FF = 128u, NH = 4u, NKV = 2u, HD = 32u, L = 2u;
	TempDir td("dense_bf16");
	std::mt19937 rng(771199u);
	write_dense_bf16_qwen3(td.path, V, D, FF, NH, NKV, HD, L, rng);

	/* 1. Metadata mode wrapping: zero weight reads, exact footprint reduction, -EPERM on materialize */
	{
		std::unique_ptr<ModelStore> meta_raw;
		std::string err;
		CHECK(open_model_store(td.path.string(), meta_raw, &err,
		                       ModelStoreOpenMode::Metadata) == 0,
		      err.c_str());
		ModelConfig cfg{};
		CHECK(meta_raw->parse_model_config(cfg, &err) == 0, err.c_str());

		ModelFootprint fp_bf16{};
		CHECK(inspect_model_footprint_store(*meta_raw, cfg, KvCacheType::F16,
		                                    KvCacheType::F16, fp_bf16) == 0,
		      "inspect BF16 footprint");

		IsqOptions q4_opt{};
		q4_opt.scheme = IsqScheme::Mlx4;
		auto meta_q4 = std::make_unique<IsqModelStore>(std::move(meta_raw), q4_opt);
		CHECK(meta_q4->quantized_tensor_count() == L * 7u,
		      "all 7 projections per layer quantized");
		CHECK(meta_q4->saved_bytes() > 0u, "saved_bytes > 0");

		ModelFootprint fp_q4{};
		CHECK(inspect_model_footprint_store(*meta_q4, cfg, KvCacheType::F16,
		                                    KvCacheType::F16, fp_q4) == 0,
		      "inspect ISQ mlx4 footprint");
		CHECK(fp_q4.total_weight_bytes < fp_bf16.total_weight_bytes / 2u,
		      "ISQ mlx4 reduces total weight footprint by >2x");

		const TensorView *tv_q = meta_q4->find_tensor("blk.0.attn_q.weight");
		CHECK(tv_q != nullptr && tv_q->format == WeightFormat::MlxAffine,
		      "metadata tv has WeightFormat::MlxAffine");
		std::vector<std::vector<uint8_t>> psc;
		WeightBundle wb{};
		CHECK(meta_q4->materialize_bundle(*tv_q, psc, wb, &err) == -EPERM,
		      "metadata-wrapped IsqModelStore must propagate -EPERM");
	}

	/* 2. Reference BF16 CPU forward pass + fingerprint comparison */
	std::unique_ptr<ModelStore> ref_store;
	std::string err;
	CHECK(open_model_store(td.path.string(), ref_store, &err) == 0, err.c_str());
	ModelConfig cfg{};
	CHECK(ref_store->parse_model_config(cfg, &err) == 0, err.c_str());

	auto collect_fp = [](const ModelStore &st) {
		std::string acc;
		st.for_each_fingerprint_source(
			[&](const std::string &name, const uint8_t *p, size_t n) {
				acc += name;
				acc.push_back(':');
				acc += std::to_string(n);
				if (name == "__cinder_isq__" && p && n > 0u) {
					acc.push_back('=');
					for (size_t i = 0u; i < n; i++)
						acc += std::to_string(p[i]) + ",";
				}
				acc.push_back(';');
			});
		return acc;
	};
	const std::string fp_native = collect_fp(*ref_store);

	auto cpu_ref = create_cpu_backend();
	CHECK(cpu_ref->load_model(*ref_store, cfg, 0u, L, true, true) == 0, "cpu_ref load");
	CHECK(cpu_ref->alloc_state(32u) == 0, "cpu_ref alloc");
	const int32_t prefill[4] = {1, 9, 21, 45};
	const int32_t dec_tok = 13;
	std::vector<float> ref_p(V, 0.0f), ref_d(V, 0.0f);
	CHECK(cpu_ref->embed_tokens(prefill, 4u) == 0 &&
	              cpu_ref->run_layer_range(0u, L, 0u, 4u) == 0 &&
	              cpu_ref->final_norm_and_lm_head(4u, true, ref_p.data()) == 0,
	      "cpu_ref prefill");
	CHECK(cpu_ref->embed_tokens(&dec_tok, 1u) == 0 &&
	              cpu_ref->run_layer_range(0u, L, 4u, 1u) == 0 &&
	              cpu_ref->final_norm_and_lm_head(1u, true, ref_d.data()) == 0,
	      "cpu_ref decode");

	/* 3. Test all 6 ISQ schemes end-to-end on CpuRefBackend */
	struct E2eCase {
		IsqScheme scheme;
		bool multi_plane;
		float min_cos;
	};
	const E2eCase e2e_cases[] = {
		{IsqScheme::Q8_0, false, 0.9990f}, {IsqScheme::Fp8, true, 0.9900f},
		{IsqScheme::Mlx8, true, 0.9990f},  {IsqScheme::Mlx4, true, 0.9600f},
		{IsqScheme::Q4_0, false, 0.9500f}, {IsqScheme::Mxfp4, true, 0.9400f},
	};
	std::string prev_fp = fp_native;
	for (const E2eCase &ec : e2e_cases) {
		std::unique_ptr<ModelStore> raw;
		CHECK(open_model_store(td.path.string(), raw, &err) == 0, err.c_str());
		IsqOptions opts{};
		opts.scheme = ec.scheme;
		auto isq = wrap_model_store_isq(std::move(raw), opts);

		/* Verify prefix-cache fingerprint differs from native and prior scheme */
		const std::string cur_fp = collect_fp(*isq);
		CHECK(cur_fp != fp_native && cur_fp != prev_fp,
		      "ISQ fingerprint must separate each scheme in .cpx cache");
		prev_fp = cur_fp;

		/* Verify fail-fast -ENOTSUP before reserving scratch on multi-plane materialize_tensor */
		const TensorView *tv_q = isq->find_tensor("blk.0.attn_q.weight");
		CHECK(tv_q != nullptr, "find blk.0.attn_q.weight");
		if (ec.multi_plane) {
			std::vector<uint8_t> sc;
			const uint8_t *ptr = nullptr;
			size_t nb = 0u;
			CHECK(isq->materialize_tensor(*tv_q, sc, &ptr, &nb, &err) == -ENOTSUP,
			      "multi-plane ISQ materialize_tensor must return -ENOTSUP");
			CHECK(sc.capacity() == 0u,
			      "multi-plane ISQ materialize_tensor must not reserve scratch");
		}

		auto cpu = create_cpu_backend();
		CHECK(cpu->load_model(*isq, cfg, 0u, L, true, true) == 0, "cpu ISQ load");
		CHECK(cpu->alloc_state(32u) == 0, "cpu ISQ alloc");
		std::vector<float> got_p(V, 0.0f), got_d(V, 0.0f);
		CHECK(cpu->embed_tokens(prefill, 4u) == 0 &&
		              cpu->run_layer_range(0u, L, 0u, 4u) == 0 &&
		              cpu->final_norm_and_lm_head(4u, true, got_p.data()) == 0,
		      "cpu ISQ prefill");
		CHECK(cpu->embed_tokens(&dec_tok, 1u) == 0 &&
		              cpu->run_layer_range(0u, L, 4u, 1u) == 0 &&
		              cpu->final_norm_and_lm_head(1u, true, got_d.data()) == 0,
		      "cpu ISQ decode");

		const float cos_p = cosine_similarity(ref_p, got_p);
		const float cos_d = cosine_similarity(ref_d, got_d);
		if (cos_p < ec.min_cos || cos_d < ec.min_cos) {
			std::fprintf(stderr, "FAIL [e2e %s]: cos_p=%.5f cos_d=%.5f < %.5f\n",
			             isq_scheme_name(ec.scheme), cos_p, cos_d, ec.min_cos);
			g_fails++;
		}
	}

	std::printf("[PASS] isq_store_metadata_fingerprints_and_cpu_e2e\n");
}

void test_moe_3d_isq_and_auto_fit_ladder()
{
	/* 1. 3D MoE experts quantized with Q8_0, Fp8, Mlx4, Mxfp4 + router kept F32/BF16 */
	const uint32_t V = 32u, D = 128u, FF = 64u, E = 3u, NH = 4u, NKV = 2u, HD = 32u;
	TempDir td("moe_bf16");
	std::mt19937 rng(554433u);

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3_moe";
	cfg["vocab_size"] = static_cast<int64_t>(V);
	cfg["num_hidden_layers"] = 1;
	cfg["hidden_size"] = static_cast<int64_t>(D);
	cfg["intermediate_size"] = static_cast<int64_t>(FF);
	cfg["moe_intermediate_size"] = static_cast<int64_t>(FF);
	cfg["num_experts"] = static_cast<int64_t>(E);
	cfg["num_experts_per_tok"] = 2;
	cfg["num_attention_heads"] = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"] = static_cast<int64_t>(NKV);
	cfg["head_dim"] = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"] = 1e-6;
	cfg["rope_theta"] = 10000.0;
	cfg["tie_word_embeddings"] = false;
	write_text_file(td.path / "config.json", json_stringify(cfg));

	std::normal_distribution<float> wdist(0.0f, 0.08f);
	auto rand_vec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = wdist(rng);
		return v;
	};

	std::vector<SfTensor> ts;
	add_bf16_st(ts, "model.embed_tokens.weight", {V, D}, rand_vec(V * D));
	add_bf16_st(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	add_bf16_st(ts, "lm_head.weight", {V, D}, rand_vec(V * D));
	add_bf16_st(ts, "model.layers.0.input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
	add_bf16_st(ts, "model.layers.0.post_attention_layernorm.weight", {D},
	            std::vector<float>(D, 1.0f));
	add_bf16_st(ts, "model.layers.0.self_attn.q_norm.weight", {HD},
	            std::vector<float>(HD, 1.0f));
	add_bf16_st(ts, "model.layers.0.self_attn.k_norm.weight", {HD},
	            std::vector<float>(HD, 1.0f));
	add_bf16_st(ts, "model.layers.0.self_attn.q_proj.weight", {NH * HD, D},
	            rand_vec(NH * HD * D));
	add_bf16_st(ts, "model.layers.0.self_attn.k_proj.weight", {NKV * HD, D},
	            rand_vec(NKV * HD * D));
	add_bf16_st(ts, "model.layers.0.self_attn.v_proj.weight", {NKV * HD, D},
	            rand_vec(NKV * HD * D));
	add_bf16_st(ts, "model.layers.0.self_attn.o_proj.weight", {D, NH * HD},
	            rand_vec(D * NH * HD));
	add_bf16_st(ts, "model.layers.0.mlp.gate.weight", {E, D}, rand_vec(E * D));
	for (uint32_t e = 0u; e < E; e++) {
		std::string ep = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
		add_bf16_st(ts, ep + "gate_proj.weight", {FF, D}, rand_vec(FF * D));
		add_bf16_st(ts, ep + "up_proj.weight", {FF, D}, rand_vec(FF * D));
		add_bf16_st(ts, ep + "down_proj.weight", {D, FF}, rand_vec(D * FF));
	}
	write_safetensors_file(td.path / "model.safetensors", ts);

	std::unique_ptr<ModelStore> ref_st;
	std::string err;
	CHECK(open_model_store(td.path.string(), ref_st, &err) == 0, err.c_str());
	ModelConfig mcfg{};
	CHECK(ref_st->parse_model_config(mcfg, &err) == 0, err.c_str());

	auto cpu_ref = create_cpu_backend();
	CHECK(cpu_ref->load_model(*ref_st, mcfg, 0u, 1u, true, true) == 0, "moe ref load");
	CHECK(cpu_ref->alloc_state(16u) == 0, "moe ref alloc");
	const int32_t toks[3] = {1, 7, 14};
	std::vector<float> ref_out(V, 0.0f);
	CHECK(cpu_ref->embed_tokens(toks, 3u) == 0 &&
	              cpu_ref->run_layer_range(0u, 1u, 0u, 3u) == 0 &&
	              cpu_ref->final_norm_and_lm_head(3u, true, ref_out.data()) == 0,
	      "moe ref run");

	for (IsqScheme sch : {IsqScheme::Q8_0, IsqScheme::Fp8, IsqScheme::Mlx4, IsqScheme::Mxfp4}) {
		std::unique_ptr<ModelStore> raw;
		CHECK(open_model_store(td.path.string(), raw, &err) == 0, err.c_str());
		IsqOptions opts{};
		opts.scheme = sch;
		auto isq = wrap_model_store_isq(std::move(raw), opts);

		const TensorView *tv_router = isq->find_tensor("blk.0.ffn_gate_inp.weight");
		CHECK(tv_router != nullptr && tv_router->format == WeightFormat::GgmlBlock &&
		              tv_router->type == GgmlType::BF16,
		      "MoE router must stay unquantized BF16");

		auto cpu = create_cpu_backend();
		CHECK(cpu->load_model(*isq, mcfg, 0u, 1u, true, true) == 0, "moe ISQ load");
		CHECK(cpu->alloc_state(16u) == 0, "moe ISQ alloc");
		std::vector<float> got(V, 0.0f);
		CHECK(cpu->embed_tokens(toks, 3u) == 0 &&
		              cpu->run_layer_range(0u, 1u, 0u, 3u) == 0 &&
		              cpu->final_norm_and_lm_head(3u, true, got.data()) == 0,
		      "moe ISQ run");
		CHECK(cosine_similarity(ref_out, got) > 0.92f,
		      "MoE ISQ forward cosine similarity > 0.92");
	}

	/* 2. resolve_auto_isq_scheme() precision ladder using a synthetic large-layer FakeModelStore */
	class FakeLargeBf16Store final : public ModelStore
	{
	public:
		FakeLargeBf16Store()
		{
			cfg_.arch = ArchKind::Llama;
			cfg_.n_layers = 16u;
			cfg_.d_model = 2048u;
			cfg_.d_ff = 4096u;
			cfg_.n_heads = 16u;
			cfg_.n_kv_heads = 4u;
			cfg_.head_dim = 128u;
			cfg_.vocab_size = 32000u;
			cfg_.max_seq_len = 4096u;

			auto add = [&](const std::string &name, uint64_t K, uint64_t R) {
				TensorView tv{};
				tv.name = name;
				tv.format = WeightFormat::GgmlBlock;
				tv.type = GgmlType::BF16;
				tv.ndims = 2u;
				tv.dims[0] = K;
				tv.dims[1] = R;
				tv.nbytes = static_cast<size_t>(K * R * 2u);
				tvs_.push_back(tv);
			};
			add("token_embd.weight", cfg_.d_model, cfg_.vocab_size);
			add("output.weight", cfg_.d_model, cfg_.vocab_size);
			for (uint32_t l = 0u; l < cfg_.n_layers; l++) {
				std::string p = "blk." + std::to_string(l) + ".";
				add(p + "attn_q.weight", cfg_.d_model, cfg_.d_model);
				add(p + "attn_k.weight", cfg_.d_model,
				    cfg_.n_kv_heads * cfg_.head_dim);
				add(p + "attn_v.weight", cfg_.d_model,
				    cfg_.n_kv_heads * cfg_.head_dim);
				add(p + "attn_output.weight", cfg_.d_model, cfg_.d_model);
				add(p + "ffn_gate.weight", cfg_.d_model, cfg_.d_ff);
				add(p + "ffn_up.weight", cfg_.d_model, cfg_.d_ff);
				add(p + "ffn_down.weight", cfg_.d_ff, cfg_.d_model);
			}
		}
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
		const TensorView *find_tensor(const std::string &name) const override
		{
			for (const TensorView &tv : tvs_) {
				if (tv.name == name)
					return &tv;
			}
			return nullptr;
		}
		void for_each_tensor(
			const std::function<void(const std::string &, const TensorView &)> &fn)
			const override
		{
			for (const TensorView &tv : tvs_)
				fn(tv.name, tv);
		}
		int parse_model_config(ModelConfig &out, std::string *) const override
		{
			out = cfg_;
			return 0;
		}
		int resolve_tokenizer_source(TokenizerSource &, std::string *) const override
		{
			return -ENOTSUP;
		}
		int materialize_tensor(const TensorView &, std::vector<uint8_t> &, const uint8_t **,
		                       size_t *, std::string *) const override
		{
			return -EPERM;
		}
		ModelConfig cfg_;
		std::vector<TensorView> tvs_;
	};

	FakeLargeBf16Store fake;
	FitRequest req{};
	req.mode_explicit = true;
	req.explicit_mode = FitExecMode::SingleMetal;
	req.requested_context_len = 2048u;
	req.max_batch_size = 1u;

	IsqOptions auto_opts{};
	auto_opts.is_auto = true;

	/* Measure exact footprint at None, Q8_0, and Mlx4 to pick exact budget brackets */
	ModelFootprint fp_none{}, fp_q8{}, fp_m4{};
	CHECK(inspect_model_footprint_store(fake, fake.cfg_, KvCacheType::F16, KvCacheType::F16,
	                                    fp_none) == 0,
	      "fp_none");
	auto eval_need = [&](IsqScheme s) -> uint64_t {
		HardwareProfile hw{};
		hw.metal_working_set_bytes = 64ull << 30;
		ModelFootprint fp{};
		if (s == IsqScheme::None) {
			inspect_model_footprint_store(fake, fake.cfg_, KvCacheType::F16,
			                              KvCacheType::F16, fp);
		} else {
			IsqOptions o{};
			o.scheme = s;
			auto tmp = std::make_unique<IsqModelStore>(
				std::make_unique<FakeLargeBf16Store>(), o);
			inspect_model_footprint_store(*tmp, fake.cfg_, KvCacheType::F16,
			                              KvCacheType::F16, fp);
		}
		return plan_model_fit(fp, hw, req).metal_bytes;
	};
	const uint64_t need_none = eval_need(IsqScheme::None);
	const uint64_t need_q8 = eval_need(IsqScheme::Q8_0);
	const uint64_t need_m4 = eval_need(IsqScheme::Mlx4);
	CHECK(need_none > need_q8 && need_q8 > need_m4,
	      "footprints strictly decrease: None > Q8_0 > Mlx4");

	/* Ample budget -> selects None */
	{
		HardwareProfile hw{};
		hw.metal_working_set_bytes = need_none + (512ull << 20);
		IsqScheme chosen = IsqScheme::Q4_0;
		FitPlan plan{};
		CHECK(resolve_auto_isq_scheme(fake, fake.cfg_, hw, req, auto_opts, chosen, &plan) ==
		              0,
		      "auto ample");
		CHECK(chosen == IsqScheme::None && plan.fits, "ample VRAM keeps None");
	}
	/* Mid budget (fits Q8_0, not BF16) -> selects Q8_0 */
	{
		HardwareProfile hw{};
		/* Budget factor for Metal auto working set is ~0.90 of metal_working_set_bytes */
		const uint64_t mid_usable = (need_none + need_q8) / 2u;
		hw.metal_working_set_bytes = (mid_usable * 100u) / 85u;
		/* Ensure mid budget actually rejects None and accepts Q8_0 */
		req.metal_vram_budget_gb = static_cast<float>(mid_usable) / 1e9f;
		IsqScheme chosen = IsqScheme::None;
		FitPlan plan{};
		CHECK(resolve_auto_isq_scheme(fake, fake.cfg_, hw, req, auto_opts, chosen, &plan) ==
		              0,
		      "auto mid");
		CHECK(chosen == IsqScheme::Q8_0 && plan.fits, "mid VRAM selects Q8_0");
	}
	/* Tight budget (fits Mlx4, not Q8_0) -> selects Mlx4 */
	{
		HardwareProfile hw{};
		const uint64_t tight_usable = (need_q8 + need_m4) / 2u;
		hw.metal_working_set_bytes = (tight_usable * 100u) / 85u;
		req.metal_vram_budget_gb = static_cast<float>(tight_usable) / 1e9f;
		IsqScheme chosen = IsqScheme::None;
		FitPlan plan{};
		CHECK(resolve_auto_isq_scheme(fake, fake.cfg_, hw, req, auto_opts, chosen, &plan) ==
		              0,
		      "auto tight");
		CHECK(chosen == IsqScheme::Mlx4 && plan.fits, "tight VRAM selects Mlx4");
	}

	std::printf("[PASS] isq_moe_3d_and_auto_fit_ladder\n");
}

void test_round1_regressions()
{
	/* 1. Eligibility: blk.0.attn_gate.weight included; multi-plane companion-scaled float excluded. */
	{
		IsqOptions q8{};
		q8.scheme = IsqScheme::Q8_0;
		TensorView gate{};
		gate.name = "blk.0.attn_gate.weight";
		gate.format = WeightFormat::GgmlBlock;
		gate.type = GgmlType::BF16;
		gate.ndims = 2u;
		gate.dims[0] = 64u;
		gate.dims[1] = 32u;
		CHECK(isq_tensor_eligible(gate.name, gate, q8),
		      "blk.0.attn_gate.weight must be eligible for ISQ");

		TensorView scaled = gate;
		scaled.name = "blk.0.attn_q.weight";
		scaled.bundle.n_planes = 2u;
		scaled.bundle.format_flags = kGgmlFlagHasGlobalScale;
		CHECK(!isq_tensor_eligible(scaled.name, scaled, q8),
		      "companion-scaled multi-plane GgmlBlock float tensor must be excluded");
	}

	/* 2. Extreme FP32/BF16 magnitudes (> 65504), NaN/Inf, and FLT_TRUE_MIN subnormals across all 6 quantizers. */
	{
		const uint32_t K = 64u;
		std::vector<float> extreme(K, 0.0f);
		extreme[0] = 1.0e10f;
		extreme[1] = -1.0e10f;
		extreme[2] = std::numeric_limits<float>::quiet_NaN();
		extreme[3] = std::numeric_limits<float>::infinity();
		extreme[4] = -std::numeric_limits<float>::infinity();
		extreme[32] = 2.0f * std::numeric_limits<float>::denorm_min();
		extreme[33] = -std::numeric_limits<float>::denorm_min();

		std::vector<float> out(K, 0.0f);
		auto check_all_finite = [&](const char *tag) {
			for (float v : out) {
				if (!std::isfinite(v)) {
					std::fprintf(stderr,
					             "FAIL [%s]: non-finite dequantized output\n",
					             tag);
					g_fails++;
					return;
				}
			}
		};

		/* Q8_0 */
		std::vector<uint8_t> q8_buf((K / 32u) * 34u);
		isq_quantize_row_q8_0(extreme.data(), K, q8_buf.data());
		dequantize_row(GgmlType::Q8_0, q8_buf.data(), K, out.data());
		check_all_finite("q8_0 extreme");

		/* Q4_0 */
		std::vector<uint8_t> q4_buf((K / 32u) * 18u);
		isq_quantize_row_q4_0(extreme.data(), K, q4_buf.data());
		dequantize_row(GgmlType::Q4_0, q4_buf.data(), K, out.data());
		check_all_finite("q4_0 extreme");

		/* FP8 */
		std::vector<uint8_t> fp8_w(K);
		float fp8_s = 0.0f;
		isq_quantize_row_fp8(extreme.data(), K, fp8_w.data(), &fp8_s);
		CHECK(std::isfinite(fp8_s) && fp8_s > 0.0f, "fp8 extreme scale finite");
		for (uint32_t k = 0u; k < K; k++)
			out[k] = fp8_e4m3fn_to_f32(fp8_w[k]) * fp8_s;
		check_all_finite("fp8 extreme");

		/* MLX8 */
		std::vector<uint8_t> m8_w(K), m8_s(2u), m8_b(2u);
		isq_quantize_row_mlx8(extreme.data(), K, m8_w.data(), m8_s.data(), m8_b.data());
		const float s8 = f16_to_f32(static_cast<uint16_t>(m8_s[0] | (m8_s[1] << 8)));
		const float b8 = f16_to_f32(static_cast<uint16_t>(m8_b[0] | (m8_b[1] << 8)));
		CHECK(std::isfinite(s8) && std::isfinite(b8), "mlx8 extreme scale/bias finite");
		for (uint32_t k = 0u; k < K; k++)
			out[k] = static_cast<float>(m8_w[k]) * s8 + b8;
		check_all_finite("mlx8 extreme");

		/* MLX4 */
		std::vector<uint8_t> m4_w(K / 2u), m4_s(2u), m4_b(2u);
		isq_quantize_row_mlx4(extreme.data(), K, m4_w.data(), m4_s.data(), m4_b.data());
		const float s4 = f16_to_f32(static_cast<uint16_t>(m4_s[0] | (m4_s[1] << 8)));
		const float b4 = f16_to_f32(static_cast<uint16_t>(m4_b[0] | (m4_b[1] << 8)));
		CHECK(std::isfinite(s4) && std::isfinite(b4), "mlx4 extreme scale/bias finite");
		for (uint32_t k = 0u; k < K; k++) {
			const uint8_t nib = (k & 1u) ? (m4_w[k >> 1] >> 4) : (m4_w[k >> 1] & 0x0Fu);
			out[k] = static_cast<float>(nib) * s4 + b4;
		}
		check_all_finite("mlx4 extreme");

		/* MXFP4 (exercises 2 * FLT_TRUE_MIN subnormal in block 1 -> zero UB under UBSan) */
		std::vector<uint8_t> mx_w(K / 2u), mx_s(K / 32u);
		isq_quantize_row_mxfp4(extreme.data(), K, mx_w.data(), mx_s.data());
		CHECK(mx_s[0] <= 254u && mx_s[1] <= 254u, "mxfp4 extreme/subnormal e8m0 finite");
	}

	/* 3. Metadata empty-fingerprint semantics, pointer-stable __cinder_isq__ tag, and alias forwarding. */
	{
		class FakeAliasedStore final : public ModelStore
		{
		public:
			FakeAliasedStore(bool metadata_mode) : metadata_(metadata_mode)
			{
				q_tv_.name = "blk.0.attn_q.weight";
				q_tv_.format = WeightFormat::GgmlBlock;
				q_tv_.type = GgmlType::F32;
				q_tv_.ndims = 2u;
				q_tv_.dims[0] = 64u;
				q_tv_.dims[1] = 4u;
				q_tv_.nbytes = 64u * 4u * 4u;
				q_tv_.bundle.format = WeightFormat::GgmlBlock;
				q_tv_.bundle.n_planes = 1u;
				q_tv_.bundle.planes[0].nbytes = q_tv_.nbytes;

				vis_raw_.name = "v.patch_embd.weight";
				vis_raw_.format = WeightFormat::GgmlBlock;
				vis_raw_.type = GgmlType::F32;
				vis_raw_.ndims = 2u;
				vis_raw_.dims[0] = 8u;
				vis_raw_.dims[1] = 4u;
				vis_raw_.nbytes = 8u * 4u * 4u;
				vis_raw_.bundle.format = WeightFormat::GgmlBlock;
				vis_raw_.bundle.n_planes = 1u;
				vis_raw_.bundle.planes[0].nbytes = vis_raw_.nbytes;

				vis_bytes_.assign(vis_raw_.nbytes, 0x3Fu);
			}
			bool is_open() const override
			{
				return true;
			}
			size_t file_size() const override
			{
				return q_tv_.nbytes + vis_raw_.nbytes;
			}
			size_t shard_count() const override
			{
				return 1u;
			}
			const TensorView *find_tensor(const std::string &name) const override
			{
				if (name == q_tv_.name)
					return &q_tv_;
				if (name == vis_raw_.name || name == "vision.patch_embed.weight")
					return &vis_raw_;
				return nullptr;
			}
			void for_each_tensor(
				const std::function<void(const std::string &, const TensorView &)>
					&fn) const override
			{
				fn(q_tv_.name, q_tv_);
				fn(vis_raw_.name, vis_raw_);
			}
			void for_each_fingerprint_source(
				const std::function<void(const std::string &, const uint8_t *,
			                                 size_t)> &fn) const override
			{
				if (!metadata_)
					fn(vis_raw_.name, vis_bytes_.data(), vis_bytes_.size());
			}
			int parse_model_config(ModelConfig &, std::string *) const override
			{
				return 0;
			}
			bool has_vision_weights() const override
			{
				return true;
			}
			int resolve_tokenizer_source(TokenizerSource &, std::string *) const override
			{
				return -ENOTSUP;
			}
			int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &,
			                       const uint8_t **out_ptr, size_t *out_nbytes,
			                       std::string *) const override
			{
				if (tv.name == vis_raw_.name) {
					*out_ptr = vis_bytes_.data();
					*out_nbytes = vis_bytes_.size();
					return 0;
				}
				return -ENOENT;
			}

		private:
			bool metadata_ = false;
			TensorView q_tv_{};
			TensorView vis_raw_{};
			std::vector<uint8_t> vis_bytes_;
		};

		IsqOptions q8{};
		q8.scheme = IsqScheme::Q8_0;

		/* Metadata mode must emit ZERO fingerprint sources even when quantized_count > 0. */
		auto meta_isq = wrap_model_store_isq(std::make_unique<FakeAliasedStore>(true), q8);
		size_t meta_fp_count = 0u;
		meta_isq->for_each_fingerprint_source(
			[&](const std::string &, const uint8_t *, size_t) { meta_fp_count++; });
		CHECK(meta_fp_count == 0u,
		      "IsqModelStore over Metadata store must emit zero fingerprint sources");

		/* Normal mode must emit pointer-stable __cinder_isq__ AND resolve vision aliases. */
		auto live_isq = wrap_model_store_isq(std::make_unique<FakeAliasedStore>(false), q8);
		const uint8_t *tag_ptr_1 = nullptr;
		const uint8_t *tag_ptr_2 = nullptr;
		size_t tag_len = 0u;
		live_isq->for_each_fingerprint_source(
			[&](const std::string &name, const uint8_t *p, size_t n) {
				if (name == "__cinder_isq__") {
					tag_ptr_1 = p;
					tag_len = n;
				}
			});
		live_isq->for_each_fingerprint_source(
			[&](const std::string &name, const uint8_t *p, size_t) {
				if (name == "__cinder_isq__")
					tag_ptr_2 = p;
			});
		CHECK(tag_ptr_1 != nullptr && tag_ptr_1 == tag_ptr_2 && tag_len == 4u &&
		              tag_ptr_1[0] == static_cast<uint8_t>(IsqScheme::Q8_0),
		      "__cinder_isq__ fingerprint tag must be pointer-stable and persistent");

		const TensorView *vis = live_isq->find_tensor("vision.patch_embed.weight");
		CHECK(vis != nullptr && vis->name == "v.patch_embd.weight",
		      "IsqModelStore::find_tensor must forward vision aliases through inner_");
		std::vector<uint8_t> sc;
		const uint8_t *vp = nullptr;
		size_t vn = 0u;
		CHECK(live_isq->materialize_tensor(*vis, sc, &vp, &vn) == 0 && vn == vis->nbytes,
		      "aliased vision tensor must materialize cleanly");
	}

	std::printf("[PASS] isq_round1_regressions\n");
}

void test_auto_isq_replaces_embedded_vision_with_external_mmproj()
{
	class SyntheticVlmStore final : public ModelStore
	{
	public:
		SyntheticVlmStore()
		{
			cfg_.arch = ArchKind::Qwen3;
			cfg_.n_layers = 4u;
			cfg_.d_model = 2048u;
			cfg_.d_ff = 4096u;
			cfg_.n_heads = 16u;
			cfg_.n_kv_heads = 4u;
			cfg_.head_dim = 128u;
			cfg_.vocab_size = 32000u;
			cfg_.max_seq_len = 4096u;

			auto add_w = [&](const std::string &name, uint64_t K, uint64_t R) {
				TensorView tv{};
				tv.name = name;
				tv.format = WeightFormat::GgmlBlock;
				tv.type = GgmlType::BF16;
				tv.ndims = 2u;
				tv.dims[0] = K;
				tv.dims[1] = R;
				tv.nbytes = static_cast<size_t>(K * R * 2u);
				tvs_.push_back(tv);
			};
			add_w("token_embd.weight", cfg_.d_model, cfg_.vocab_size);
			add_w("output.weight", cfg_.d_model, cfg_.vocab_size);
			for (uint32_t l = 0u; l < cfg_.n_layers; ++l) {
				const std::string p = "blk." + std::to_string(l) + ".";
				add_w(p + "attn_q.weight", cfg_.d_model, cfg_.d_model);
				add_w(p + "attn_k.weight", cfg_.d_model,
				      cfg_.n_kv_heads * cfg_.head_dim);
				add_w(p + "attn_v.weight", cfg_.d_model,
				      cfg_.n_kv_heads * cfg_.head_dim);
				add_w(p + "attn_output.weight", cfg_.d_model, cfg_.d_model);
				add_w(p + "ffn_gate.weight", cfg_.d_model, cfg_.d_ff);
				add_w(p + "ffn_up.weight", cfg_.d_model, cfg_.d_ff);
				add_w(p + "ffn_down.weight", cfg_.d_ff, cfg_.d_model);
			}
			/* Embedded 500 MiB vision tower (FP16 2D). */
			add_w("vision.patch_embed.weight", 16384u, 16000u);
		}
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
		bool has_vision_weights() const override
		{
			return true;
		}
		const TensorView *find_tensor(const std::string &name) const override
		{
			for (const TensorView &tv : tvs_) {
				if (tv.name == name)
					return &tv;
			}
			return nullptr;
		}
		void for_each_tensor(
			const std::function<void(const std::string &, const TensorView &)> &fn)
			const override
		{
			for (const TensorView &tv : tvs_)
				fn(tv.name, tv);
		}
		int parse_model_config(ModelConfig &out, std::string *) const override
		{
			out = cfg_;
			return 0;
		}
		int resolve_tokenizer_source(TokenizerSource &, std::string *) const override
		{
			return -ENOTSUP;
		}
		int materialize_tensor(const TensorView &, std::vector<uint8_t> &, const uint8_t **,
		                       size_t *, std::string *) const override
		{
			return -EPERM;
		}
		ModelConfig cfg_;
		std::vector<TensorView> tvs_;
	};

	SyntheticVlmStore store;
	ModelFootprint raw_fp{};
	CHECK(inspect_model_footprint_store(store, store.cfg_, KvCacheType::F16, KvCacheType::F16,
	                                    raw_fp) == 0,
	      "inspect synthetic VLM store");
	CHECK(raw_fp.has_vision && raw_fp.vision_bytes > (500ull << 20),
	      "synthetic VLM store has > 500 MiB embedded vision");

	FitRequest req{};
	req.mode_explicit = true;
	req.explicit_mode = FitExecMode::SingleMetal;
	req.requested_context_len = 512u;
	req.max_batch_size = 1u;

	const uint64_t ext_mmproj_bytes = 400ull << 20;
	ModelFootprint expected_fp = raw_fp;
	expected_fp.vision_bytes = ext_mmproj_bytes;
	HardwareProfile tight_hw{};
	tight_hw.metal_working_set_bytes = 64ull << 30;
	const uint64_t need_replaced = plan_model_fit(expected_fp, tight_hw, req).metal_bytes;
	/* Budget fits replaced vision (400 MiB) + unquantized trunk, but would overflow if
	 * embedded vision (500 + 128 MiB) + external (400 MiB) were summed! */
	const uint64_t budget_bytes = need_replaced + (64ull << 20);
	req.metal_vram_budget_gb = static_cast<float>(budget_bytes) / 1e9f;

	IsqOptions opts{};
	opts.is_auto = true;
	IsqScheme chosen = IsqScheme::Q4_0;
	AutoIsqExtraFootprint extras{};
	extras.external_mmproj_bytes = ext_mmproj_bytes;
	ModelFootprint out_fp{};
	CHECK(resolve_auto_isq_scheme(store, store.cfg_, tight_hw, req, opts, chosen, nullptr,
	                              RecurrentStateFormat::Fp32, 0u, &extras, &out_fp) == 0,
	      "resolve_auto_isq_scheme succeeds with external mmproj replacement");
	CHECK(chosen == IsqScheme::None,
	      "external mmproj replaces embedded vision rather than double-counting");
	CHECK(out_fp.total_weight_bytes == raw_fp.total_weight_bytes,
	      "out_fp returns base footprint at chosen scheme");

	/* Also verify build_request + lora_delta callback path populates out_fp cleanly. */
	ModelFootprint lora_delta{};
	lora_delta.total_weight_bytes = 256ull << 20;
	lora_delta.shared_trunk_bytes = 256ull << 20;
	lora_delta.per_layer_bytes.assign(store.cfg_.n_layers, 64ull << 20);
	bool builder_called = false;
	extras.lora_delta = &lora_delta;
	extras.build_request = [&](const ModelFootprint &fp) {
		builder_called = true;
		CHECK(fp.vision_bytes == ext_mmproj_bytes,
		      "build_request receives replaced external mmproj bytes");
		return req;
	};
	CHECK(resolve_auto_isq_scheme(store, store.cfg_, tight_hw, FitRequest{}, opts, chosen,
	                              nullptr, RecurrentStateFormat::Fp32, 0u, &extras,
	                              &out_fp) == 0,
	      "resolve_auto_isq_scheme succeeds with lora_delta + build_request");
	CHECK(builder_called, "build_request callback invoked");
	CHECK(chosen != IsqScheme::None,
	      "256 MiB LoRA delta pushes unquantized footprint over budget -> selects ISQ");
	CHECK(out_fp.total_weight_bytes < raw_fp.total_weight_bytes,
	      "out_fp reflects quantized base footprint without adding lora_delta");

	std::printf("[PASS] auto_isq_replaces_embedded_vision_with_external_mmproj\n");
}

} /* namespace */

int main()
{
	test_option_parsing_and_eligibility();
	test_row_quantizers_accuracy_and_edge_cases();
	test_store_metadata_fingerprints_and_cpu_e2e();
	test_moe_3d_isq_and_auto_fit_ladder();
	test_round1_regressions();
	test_auto_isq_replaces_embedded_vision_with_external_mmproj();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_isq: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_isq: ALL TESTS PASSED\n");
	return 0;
}
