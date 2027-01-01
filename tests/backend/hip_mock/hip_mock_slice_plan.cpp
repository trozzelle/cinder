#include "backend/hip_mock/hip_mock_suites.h"
#include "backend/hip_mock/hip_mock_fitq_helpers.h"
#include "backend/hip_mock/hip_mock_slice_plan_helpers.h"
#include "backend/hip_mock/hip_mock_synth_gguf.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/model_config.h"
#include "formats/gguf.h"
#include "formats/model_store.h"
#include "harness/inkling2_synth.h"
#include "harness/mini_gguf.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace cinder::hip_mock_test
{
namespace
{

void write_gemma4_2d_ple_gguf(const TempFile &tf)
{
	const uint32_t d = 128u, nh = 4u, hd = 256u, ple_dim = 16u, vocab = 32u, n_layers = 4u;
	std::mt19937 rng(4242u);
	test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "gemma4");
	w.add_u32("gemma4.block_count", n_layers);
	w.add_u32("gemma4.context_length", 64u);
	w.add_u32("gemma4.embedding_length", d);
	w.add_u32("gemma4.attention.head_count", nh);
	w.add_u32_arr("gemma4.attention.head_count_kv", {2u, 1u, 2u, 1u});
	w.add_u32("gemma4.attention.key_length", hd);
	w.add_u32("gemma4.attention.key_length_swa", hd);
	w.add_u32("gemma4.attention.sliding_window", 4u);
	w.add_u32_arr("gemma4.attention.sliding_window_pattern", {1u, 0u, 1u, 0u});
	w.add_u32_arr("gemma4.feed_forward_length", {128u, 128u, 128u, 128u});
	w.add_u32("gemma4.embedding_length_per_layer_input", ple_dim);
	w.add_u32("gemma4.rope.dimension_count", hd);
	w.add_f32("gemma4.rope.freq_base", 1000000.0f);
	w.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
	w.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);

	w.add_f32_tensor("token_embd.weight", {d, vocab}, test_synth::rvec(rng, d * vocab, 0.1f));
	w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
	w.add_f32_tensor("output.weight", {d, vocab}, test_synth::rvec(rng, d * vocab, 0.1f));
	w.add_f32_tensor("per_layer_token_embd.weight", {n_layers * ple_dim, vocab},
	                 test_synth::rvec(rng, n_layers * ple_dim * vocab, 0.1f));
	w.add_f32_tensor("per_layer_model_proj.weight", {d, n_layers * ple_dim},
	                 test_synth::rvec(rng, d * n_layers * ple_dim, 0.1f));
	w.add_f32_tensor("per_layer_proj_norm.weight", {ple_dim},
	                 std::vector<float>(ple_dim, 1.0f));

	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		const uint32_t kvh = ((l % 2u) == 0u) ? 2u : 1u;
		w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "attn_post_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_post_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "attn_q.weight", {d, nh * hd},
		                 test_synth::rvec(rng, d * nh * hd, 0.05f));
		w.add_f32_tensor(p + "attn_q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		w.add_f32_tensor(p + "attn_k.weight", {d, kvh * hd},
		                 test_synth::rvec(rng, d * kvh * hd, 0.05f));
		w.add_f32_tensor(p + "attn_k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		w.add_f32_tensor(p + "attn_v.weight", {d, kvh * hd},
		                 test_synth::rvec(rng, d * kvh * hd, 0.05f));
		w.add_f32_tensor(p + "attn_output.weight", {nh * hd, d},
		                 test_synth::rvec(rng, nh * hd * d, 0.05f));
		w.add_f32_tensor(p + "ffn_gate.weight", {d, 128u},
		                 test_synth::rvec(rng, d * 128u, 0.05f));
		w.add_f32_tensor(p + "ffn_up.weight", {d, 128u},
		                 test_synth::rvec(rng, d * 128u, 0.05f));
		w.add_f32_tensor(p + "ffn_down.weight", {128u, d},
		                 test_synth::rvec(rng, 128u * d, 0.05f));
		w.add_f32_tensor(p + "inp_gate.weight", {d, ple_dim},
		                 test_synth::rvec(rng, d * ple_dim, 0.05f));
		w.add_f32_tensor(p + "proj.weight", {ple_dim, d},
		                 test_synth::rvec(rng, ple_dim * d, 0.05f));
		w.add_f32_tensor(p + "post_norm.weight", {d}, std::vector<float>(d, 1.0f));
	}
	CHECK(w.write(tf.path));
}

void test_embed_admission(const std::string &mock_lib, const std::string &hsaco,
                          mock_hip_state *(*get_state)(), void (*reset_state)())
{
	/* 1. HipQuantRegistry::supports_embed() & nullable launch_embed */
	{
		HipQuantRegistry reg;
		HipWeight w{};
		w.n_planes = 1u;
		w.bufs[0] = fitq_fptr(0x1000u);
		w.format = WeightFormat::GgmlBlock;
		CHECK(reg.supports_embed(w));
		w.format = WeightFormat::MlxAffine;
		CHECK(reg.supports_embed(w));
		w.format = WeightFormat::Fp8Block2D;
		CHECK(reg.supports_embed(w));
		w.format = WeightFormat::Fp4;
		CHECK(reg.supports_embed(w));
		w.format = WeightFormat::Exl3;
		CHECK(!reg.supports_embed(w));
		w.format = WeightFormat::AwqGptq;
		CHECK(!reg.supports_embed(w));

		const HipWeight fitq_packed =
			make_fitq_packed(64u, 64u, FitqCode::T4, 0u, 0u, false, false);
		CHECK(!reg.supports_embed(fitq_packed));

		HipWeight fitq_i8{};
		fitq_i8.format = WeightFormat::Fitq;
		fitq_i8.type = GgmlType::Unknown;
		fitq_i8.n_planes = 2u;
		fitq_i8.K = 64u;
		fitq_i8.R = 32u;
		fitq_i8.bits = 8u;
		fitq_i8.format_flags = fitq_pack_flags(FitqKind::Int8Row, FitqCode::None, 0u, 0u,
		                                       false, false, false);
		fitq_i8.format_meta[0] = fitq_pack_meta0(sp_f32_to_bits(1.0f), 0u);
		fitq_i8.plane_layouts[0] = PlaneLayout::RowMajor;
		fitq_i8.plane_dtypes[0] = PlaneDtype::U8;
		fitq_i8.tile_r[0] = 1u;
		fitq_i8.tile_k[0] = 1u;
		fitq_i8.row_bytes[0] = 64u;
		fitq_i8.plane_bytes[0] = 64u * 32u;
		fitq_i8.bufs[0] = fitq_fptr(0x1000u);
		fitq_i8.plane_layouts[1] = PlaneLayout::OutputVec;
		fitq_i8.plane_dtypes[1] = PlaneDtype::F16;
		fitq_i8.tile_r[1] = 1u;
		fitq_i8.tile_k[1] = 1u;
		fitq_i8.row_bytes[1] = 2u;
		fitq_i8.plane_bytes[1] = 32u * 2u;
		fitq_i8.bufs[1] = fitq_fptr(0x2000u);
		CHECK(reg.supports_embed(fitq_i8));

		HipQuantOps custom{};
		custom.format = static_cast<WeightFormat>(97u);
		custom.name = "no_embed_custom";
		custom.load_functions = [](void *, void *, HipQuantGetFn,
		                           const HipQuantDeviceOps *) { return 0; };
		custom.reset = [](void *, const HipQuantDeviceOps *) {};
		custom.validate_bundle = [](const WeightBundle &, uint32_t, uint32_t, bool) {
			return 0;
		};
		custom.launch_embed = nullptr;
		custom.launch_matmul = [](const void *, const HipQuantLaunchCtx &, void *, uint32_t,
		                          const HipWeight &, void *, void *) { return 0; };
		custom.launch_moe_gate_up = [](const void *, const HipQuantLaunchCtx &, void *,
		                               const HipExpertWeight &, const HipExpertWeight &,
		                               bool, void *, void *, uint32_t, uint32_t, uint32_t,
		                               uint32_t, uint32_t, uint32_t) { return 0; };
		custom.launch_moe_down = [](const void *, const HipQuantLaunchCtx &, void *,
		                            const HipExpertWeight &, void *, void *, void *,
		                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
		                            uint32_t) { return 0; };
		int dummy = 0;
		CHECK(reg.register_ops(custom, &dummy) == 0);
		HipWeight cw{};
		cw.format = custom.format;
		CHECK(!reg.supports_embed(cw));
		HipQuantLaunchCtx lc{};
		lc.launch_kernel = [](void *, hipFunction_t, unsigned int, unsigned int,
		                      unsigned int, unsigned int, unsigned int, unsigned int,
		                      unsigned int, void **) { return 0; };
		CHECK(reg.launch_embed(lc, cw, nullptr, fitq_fptr(0x3000u), 1u, 64u, 0) ==
		      -ENOTSUP);
	}

	/* 2. HipBackend::load_model upfront -ENOTSUP for Exl3, AwqGptq, Fitq(Packed) embeds */
	TempFile q3_tf;
	write_minimal_qwen3_gguf(q3_tf, 16u, GgmlType::F32, 128u, 128u, GgmlType::F32, 64u, 4u, 4u);
	GgufFile q3_gguf;
	ModelConfig q3_cfg;
	CHECK(q3_gguf.open(q3_tf.path) == 0);
	CHECK(q3_gguf.parse_model_config(q3_cfg) == 0);

	for (int kind = 0; kind < 3; kind++) {
		reset_state();
		OverlayStore ov(q3_gguf);
		if (kind == 0)
			ov.put(make_exl3_overlay("token_embd.weight", 128u, 64u));
		else if (kind == 1)
			ov.put(make_awq_overlay("token_embd.weight", 128u, 64u));
		else
			ov.put(make_fitq_packed_overlay("token_embd.weight", 128u, 64u, 0u));

		{
			auto hip = create_hip_backend(mock_lib, hsaco);
			CHECK(hip != nullptr);
			const int base_allocs = get_state()->active_allocs;
			CHECK(hip->load_model(ov, q3_cfg, 0u, q3_cfg.n_layers, true, false) ==
			      -ENOTSUP);
			CHECK(get_state()->active_allocs == base_allocs);
		}
		CHECK(get_state()->active_allocs == 0);
	}
}

void test_bug5_and_fallbacks(const std::string &mock_lib, const std::string &hsaco,
                             mock_hip_state *(*get_state)(), void (*reset_state)())
{
	/* 1. Bug #5: FITQ valid 32+32 rot_out=64 fused fallback vs invalid 24+24 HardError */
	{
		TempFile tf_ok;
		write_qwen35_fused_capable_gguf(tf_ok, 64u, 32u, 4u, 2u, 8u, false);
		GgufFile g_ok;
		ModelConfig cfg_ok;
		CHECK(g_ok.open(tf_ok.path) == 0);
		CHECK(g_ok.parse_model_config(cfg_ok) == 0);

		OverlayStore ov_ok(g_ok);
		ov_ok.put(make_fitq_packed_overlay("blk.0.ssm_ba.weight", 64u, 64u, 6u));
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib, hsaco);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(ov_ok, cfg_ok, 0u, cfg_ok.n_layers, true, true) == 0);
			CHECK(hip->alloc_state_paged(KvPoolConfig{16u, 1u, 16u}) == 0);
			const int32_t tok = 1;
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range(0u, cfg_ok.n_layers, 0u, 1u) == 0);
		}
		CHECK(get_state()->active_allocs == 0);
	}
	{
		TempFile tf_bad;
		write_qwen35_fused_capable_gguf(tf_bad, 64u, 24u, 4u, 2u, 8u, false);
		GgufFile g_bad;
		ModelConfig cfg_bad;
		CHECK(g_bad.open(tf_bad.path) == 0);
		CHECK(g_bad.parse_model_config(cfg_bad) == 0);

		OverlayStore ov_bad(g_bad);
		ov_bad.put(make_fitq_packed_overlay("blk.0.ssm_ba.weight", 64u, 48u, 6u));
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib, hsaco);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(ov_bad, cfg_bad, 0u, cfg_bad.n_layers, true, true) ==
			      -EINVAL);
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 2. ModernBERT 3-way Wqkv fused fallback (rot_out=64 on qd=64, kvd=32, total=128) */
	{
		const std::string dir = "/tmp/cinder_hip_mb_fused_" + std::to_string(std::rand());
		std::filesystem::create_directories(dir);
		const std::string cfg_json = R"({
			"model_type": "modernbert",
			"architectures": ["ModernBertModel"],
			"hidden_size": 64,
			"num_hidden_layers": 1,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"intermediate_size": 64,
			"vocab_size": 64,
			"max_position_embeddings": 64,
			"norm_eps": 1e-5,
			"global_rope_theta": 160000.0,
			"local_rope_theta": 10000.0,
			"global_attn_every_n_layers": 1,
			"local_attention": 4
		})";
		{
			std::ofstream cf(dir + "/config.json", std::ios::binary | std::ios::trunc);
			cf << cfg_json;
		}
		struct StE {
			std::string name;
			std::vector<uint64_t> shape;
			std::vector<float> vals;
		};
		std::vector<StE> es;
		auto add = [&](const std::string &nm, std::vector<uint64_t> sh) {
			uint64_t n = 1u;
			for (uint64_t d : sh)
				n *= d;
			es.push_back({nm, std::move(sh), std::vector<float>(n, 0.01f)});
		};
		add("model.embeddings.tok_embeddings.weight", {64u, 64u});
		add("model.embeddings.norm.weight", {64u});
		add("model.layers.0.attn.Wqkv.weight", {128u, 64u});
		add("model.layers.0.attn.Wqkv.bias", {128u});
		add("model.layers.0.attn.Wo.weight", {64u, 64u});
		add("model.layers.0.mlp_norm.weight", {64u});
		add("model.layers.0.mlp.Wi.weight", {128u, 64u});
		add("model.layers.0.mlp.Wo.weight", {64u, 64u});
		add("model.final_norm.weight", {64u});
		std::string hdr = "{";
		uint64_t off = 0u;
		for (size_t i = 0u; i < es.size(); i++) {
			const uint64_t nb = es[i].vals.size() * sizeof(float);
			if (i > 0u)
				hdr += ",";
			hdr += "\"" + es[i].name + "\":{\"dtype\":\"F32\",\"shape\":[";
			for (size_t j = 0u; j < es[i].shape.size(); j++) {
				if (j > 0u)
					hdr += ",";
				hdr += std::to_string(es[i].shape[j]);
			}
			hdr += "],\"data_offsets\":[" + std::to_string(off) + "," +
			       std::to_string(off + nb) + "]}";
			off += nb;
		}
		hdr += "}";
		const uint64_t hlen = hdr.size();
		{
			std::ofstream sf(dir + "/model.safetensors",
			                 std::ios::binary | std::ios::trunc);
			sf.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
			sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
			for (const StE &e : es) {
				sf.write(reinterpret_cast<const char *>(e.vals.data()),
				         static_cast<std::streamsize>(e.vals.size() *
				                                      sizeof(float)));
			}
		}

		std::unique_ptr<ModelStore> base_st;
		ModelConfig mb_cfg;
		std::string err;
		CHECK(open_model_store(dir, base_st, &err) == 0);
		CHECK(base_st->parse_model_config(mb_cfg, &err) == 0);

		OverlayStore ov_mb(*base_st);
		ov_mb.put(make_fitq_packed_overlay("blk.0.attn_qkv.weight", 64u, 128u, 6u));
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib, hsaco);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(ov_mb, mb_cfg, 0u, mb_cfg.n_layers, true, false) ==
			      0);
			CHECK(hip->alloc_state_paged(KvPoolConfig{16u, 1u, 16u}) == 0);
			const int32_t toks[2] = {1, 2};
			CHECK(hip->embed_tokens(toks, 2u) == 0);
			get_state()->launch_split_qkv = 0;
			CHECK(hip->run_layer_range(0u, mb_cfg.n_layers, 0u, 2u) == 0);
			CHECK(get_state()->launch_split_qkv == 1);
		}
		CHECK(get_state()->active_allocs == 0);
		std::error_code ec;
		std::filesystem::remove_all(dir, ec);
	}

	/* 3. Gemma 4 2D per_layer_model_proj Unsliceable fused fallback */
	{
		void *dl = dlopen(mock_lib.c_str(), RTLD_NOW | RTLD_LOCAL);
		CHECK(dl != nullptr);
		CHECK(gptoss_mock::register_signatures(dl));
		auto set_sig = reinterpret_cast<int (*)(const char *, const char *)>(
			dlsym(dl, "mock_hip_set_signature"));
		CHECK(set_sig != nullptr);
		CHECK(set_sig("rmsnorm_unit_scale", "pppuuff") == 0);
		CHECK(set_sig("gelu_tanh_mul", "ppuuuu") == 0);
		CHECK(set_sig("geglu_mul", "pppu") == 0);
		CHECK(set_sig("vec_scale", "pQf") == 0);

		TempFile g4_tf;
		write_gemma4_2d_ple_gguf(g4_tf);
		GgufFile g4_gguf;
		ModelConfig g4_cfg;
		CHECK(g4_gguf.open(g4_tf.path) == 0);
		CHECK(g4_gguf.parse_model_config(g4_cfg) == 0);

		OverlayStore ov_g4(g4_gguf);
		ov_g4.put(make_fitq_packed_overlay("per_layer_model_proj.weight", 128u, 64u, 6u));
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib, hsaco);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(ov_g4, g4_cfg, 0u, g4_cfg.n_layers, true, true) == 0);
			CHECK(hip->alloc_state_paged(KvPoolConfig{16u, 1u, 16u}) == 0);
			const int32_t tok = 2;
			CHECK(hip->set_ple_tokens_slot(0u, &tok, 0u, 1u) == 0);
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_slot(0u, g4_cfg.n_layers, 0u, 0u, 1u) == 0);
		}
		CHECK(get_state()->active_allocs == 0);
		dlclose(dl);
	}
}

} /* namespace */

void test_hip_slice_plan_regressions(const std::string &mock_lib_path,
                                     const std::string &hsaco_path, mock_hip_state *(*get_state)(),
                                     void (*reset_state)())
{
	std::printf("[test_hip_slice_plan_regressions]\n");
	test_embed_admission(mock_lib_path, hsaco_path, get_state, reset_state);
	test_bug5_and_fallbacks(mock_lib_path, hsaco_path, get_state, reset_state);
	test_hip_lora_4quadrant_regressions(mock_lib_path, hsaco_path, get_state, reset_state);
	std::printf("  [PASS] mock-HIP slice plan, embed admission, Bug #5, 4-quadrant LoRA\n");
}

} /* namespace cinder::hip_mock_test */
