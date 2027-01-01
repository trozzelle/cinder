/*
 * Cinder: tests/backend/cpu/test_arch_format_matrix_cpu.cpp
 *
 * Layer 2 hostile-dimension cross-architecture x format differential matrix
 * for CpuRefBackend and Inkling2CpuBackend against DecodedF32OracleStore:
 *   1. Archetype 1 (Hybrid Linear+Full+QSA+mHC+MoE) across all 7 WeightFormats
 *      and sub-variants (including FitqMixedExperts cold MoE cache_slots=2,
 *      FitqPackedRotOut64 valid 32+32 fallback, lazy scratch poisoning, and
 *      all 4 (Split/Fused Base) x (Split/Fused LoRA) quadrants).
 *   2. Archetype 2 (Gemma 4 PLE + AltUp + Laurel) across all 7 formats for
 *      both 2D and 3D per_layer_model_proj + 3D stacked altup_proj.
 *   3. Archetype 3 (ModernBERT 3-way Wqkv + Inkling 2 padded lm_head
 *      vocab=131/pad=256, n_tokens=3 across both head entry points).
 *   4. Negative admission: invalid 24+24 FitqPackedRotOut64 parent -> -EINVAL.
 */

#include "backend/common/backend.h"
#include "formats/gguf.h"
#include "harness/arch_format_archetypes.h"
#include "modalities/inkling2/inkling2_model.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;
using namespace cinder::test_matrix;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,             \
			             std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

struct TempFile {
	std::string path;
	TempFile()
	{
		char tmpl[] = "/tmp/cinder_arch_matrix_cpu_XXXXXX";
		const int fd = ::mkstemp(tmpl);
		if (fd >= 0) {
			::close(fd);
			path = tmpl;
		}
	}
	~TempFile()
	{
		if (!path.empty())
			::unlink(path.c_str());
	}
};

constexpr int32_t kSeq5[5] = {3, 17, 41, 89, 136};

bool run_cpu_causal_logits(const ModelStore &store, const ModelConfig &cfg,
                           uint32_t moe_cache_slots, const LoraAdapter *lora,
                           std::vector<float> &out_logits, std::string &err)
{
	auto cpu = create_cpu_backend();
	if (!cpu) {
		err = "create_cpu_backend failed";
		return false;
	}
	ExpertSlice slice{};
	slice.cache_slots = moe_cache_slots;
	const int lrc = cpu->load_model(store, cfg, 0u, cfg.n_layers, true, true, slice);
	if (lrc != 0) {
		err = "load_model rc=" + std::to_string(lrc);
		return false;
	}
	if (lora) {
		LoraCapability *lc = cpu->lora_capability();
		if (!lc) {
			err = "missing lora_capability";
			return false;
		}
		const int arc = lc->load_lora_adapter(1u, *lora, &err);
		if (arc != 0) {
			err = "load_lora_adapter rc=" + std::to_string(arc) + " " + err;
			return false;
		}
		const ActiveLoraBinding b{1u, 1.0f};
		if (lc->set_active_loras(&b, 1u) != 0) {
			err = "set_active_loras failed";
			return false;
		}
	}
	if (cpu->alloc_state_paged(KvPoolConfig{32u, 1u, 16u}) != 0) {
		err = "alloc_state_paged failed";
		return false;
	}
	if (cpu->embed_tokens(kSeq5, 5u) != 0) {
		err = "embed_tokens failed";
		return false;
	}
	if (cfg.has_gemma4_ple() && cpu->set_ple_tokens(kSeq5, 0u, 5u) != 0) {
		err = "set_ple_tokens failed";
		return false;
	}
	if (cpu->run_layer_range(0u, cfg.n_layers, 0u, 5u) != 0) {
		err = "run_layer_range failed";
		return false;
	}
	out_logits.assign(cfg.vocab_size, 0.0f);
	if (cpu->final_norm_and_lm_head(5u, true, out_logits.data()) != 0) {
		err = "final_norm_and_lm_head failed";
		return false;
	}
	return true;
}

bool run_cpu_encoder_hidden(const ModelStore &store, const ModelConfig &cfg,
                            std::vector<float> &out_hidden, std::string &err)
{
	auto cpu = create_cpu_backend();
	if (!cpu) {
		err = "create_cpu_backend failed";
		return false;
	}
	const int lrc = cpu->load_model(store, cfg, 0u, cfg.n_layers, true, true);
	if (lrc != 0) {
		err = "load_model rc=" + std::to_string(lrc);
		return false;
	}
	if (cpu->alloc_state_paged(KvPoolConfig{32u, 1u, 16u}) != 0) {
		err = "alloc_state_paged failed";
		return false;
	}
	if (cpu->embed_tokens(kSeq5, 5u) != 0) {
		err = "embed_tokens failed";
		return false;
	}
	if (cpu->run_layer_range(0u, cfg.n_layers, 0u, 5u) != 0) {
		err = "run_layer_range failed";
		return false;
	}
	out_hidden.assign(static_cast<size_t>(5u) * cfg.d_model, 0.0f);
	if (cpu->extract_last_hidden(5u, out_hidden.data()) != 0) {
		err = "extract_last_hidden failed";
		return false;
	}
	return true;
}

void test_archetype1_all_formats()
{
	std::printf("[cpu-matrix] Archetype 1 (Hybrid GDN+Full+QSA+mHC+MoE) x 7 formats\n");
	struct Case {
		SynthQuantVariant var;
		SynthQuantVariant moe_var;
		SynthQuantVariant emb_var;
		uint32_t ssm_val_heads;
		uint32_t cache_slots;
	};
	const Case cases[] = {
		{SynthQuantVariant::GgmlQ8_0, SynthQuantVariant::GgmlQ8_0,
	         SynthQuantVariant::GgmlQ8_0, 24u, 0u},
		{SynthQuantVariant::GgmlF32Scaled, SynthQuantVariant::GgmlF32Scaled,
	         SynthQuantVariant::GgmlF32Scaled, 24u, 0u},
		{SynthQuantVariant::MlxAffine4, SynthQuantVariant::MlxAffine4,
	         SynthQuantVariant::MlxAffine4, 24u, 0u},
		{SynthQuantVariant::Fp8Tiled128, SynthQuantVariant::Fp8Tiled128,
	         SynthQuantVariant::Fp8OutputVec, 24u, 0u},
		{SynthQuantVariant::Fp8OutputVec, SynthQuantVariant::Fp8OutputVec,
	         SynthQuantVariant::Fp8OutputVec, 24u, 0u},
		{SynthQuantVariant::Exl3Mcg, SynthQuantVariant::Exl3Mcg, SynthQuantVariant::GgmlF32,
	         24u, 0u},
		{SynthQuantVariant::Fp4Mxfp4, SynthQuantVariant::Fp4Mxfp4,
	         SynthQuantVariant::Fp4Mxfp4, 24u, 0u},
		{SynthQuantVariant::Fp4Nvfp4, SynthQuantVariant::Fp4Nvfp4,
	         SynthQuantVariant::Fp4Nvfp4, 24u, 0u},
		{SynthQuantVariant::AwqGemm, SynthQuantVariant::AwqGemm, SynthQuantVariant::GgmlF32,
	         24u, 0u},
		{SynthQuantVariant::AwqGemv, SynthQuantVariant::AwqGemv, SynthQuantVariant::GgmlF32,
	         24u, 0u},
		{SynthQuantVariant::GptqGidx, SynthQuantVariant::GptqGidx,
	         SynthQuantVariant::GgmlF32, 24u, 0u},
		{SynthQuantVariant::FitqInt8Row, SynthQuantVariant::FitqPacked,
	         SynthQuantVariant::FitqInt8Row, 24u, 0u},
		{SynthQuantVariant::FitqPacked, SynthQuantVariant::FitqPacked,
	         SynthQuantVariant::FitqInt8Row, 32u, 0u},
		{SynthQuantVariant::FitqPackedRotOut64, SynthQuantVariant::FitqMixedExperts,
	         SynthQuantVariant::FitqInt8Row, 32u, 2u},
	};

	std::set<WeightFormat> covered;
	for (const Case &c : cases) {
		covered.insert(synth_variant_format(c.var));
		Archetype1Opts opts{};
		opts.variant = c.var;
		opts.moe_variant = c.moe_var;
		opts.embed_variant = c.emb_var;
		opts.ssm_val_heads = c.ssm_val_heads;
		opts.lazy_poison_mode = true;
		auto store = build_archetype1_hybrid_moe(opts);
		auto oracle = store->make_decoded_f32_oracle();

		std::vector<float> q_logits, f_logits;
		std::string err;
		const std::string tag = std::string("arch1/") + synth_variant_name(c.var) + "/" +
		                        synth_variant_name(c.moe_var);
		CHECK(run_cpu_causal_logits(*store, store->config(), c.cache_slots, nullptr,
		                            q_logits, err),
		      tag + " quant run: " + err);
		CHECK(run_cpu_causal_logits(*oracle, oracle->config(), 0u, nullptr, f_logits, err),
		      tag + " oracle run: " + err);
		CHECK(all_finite(q_logits) && all_finite(f_logits), tag + " finite");
		const float mad = max_abs_diff(q_logits, f_logits);
		const double cos = cosine_sim(q_logits, f_logits);
		CHECK(mad < 5e-3f && cos > 0.9999,
		      tag + " parity mad=" + std::to_string(mad) + " cos=" + std::to_string(cos));
	}
	CHECK(covered.size() == kKnownWeightFormatCount,
	      "Archetype 1 must cover all 7 WeightFormats");

	/* Negative admission: invalid 24+24 FitqPackedRotOut64 parent must fail with -EINVAL */
	{
		Archetype1Opts bad_opts{};
		bad_opts.variant = SynthQuantVariant::FitqPacked;
		bad_opts.moe_variant = SynthQuantVariant::FitqPacked;
		bad_opts.embed_variant = SynthQuantVariant::FitqInt8Row;
		bad_opts.ssm_val_heads = 24u;
		bad_opts.lazy_poison_mode = true;
		auto bad_st = build_archetype1_hybrid_moe(bad_opts);
		/* 2*24 = 48 rows is NOT divisible by rot_out=64 => must fail with -EINVAL */
		bad_st->add_raw_fitq_packed_2d("blk.0.ssm_ba.weight", 128u, 48u, 6u, 9901u);
		auto cpu = create_cpu_backend();
		CHECK(cpu != nullptr, "cpu create");
		const int rc = cpu->load_model(*bad_st, bad_st->config(), 0u,
		                               bad_st->config().n_layers, true, true);
		CHECK(rc == -EINVAL,
		      "invalid 24+24 FitqPackedRotOut64 parent must return -EINVAL, got " +
		              std::to_string(rc));
	}
}

void test_archetype1_lora_4_quadrants()
{
	std::printf("[cpu-matrix] Archetype 1 LoRA 4 quadrants (sliceable + unsliceable)\n");
	for (SynthQuantVariant v : {SynthQuantVariant::GgmlQ8_0, SynthQuantVariant::Exl3Mcg}) {
		for (bool fused_base : {false, true}) {
			Archetype1Opts opts{};
			opts.variant = v;
			opts.moe_variant = v;
			opts.embed_variant = SynthQuantVariant::GgmlF32;
			opts.ssm_val_heads = 24u;
			opts.fused_qkv = fused_base;
			opts.fused_gdn = fused_base;
			opts.lazy_poison_mode = true;
			auto store = build_archetype1_hybrid_moe(opts);
			auto oracle = store->make_decoded_f32_oracle();

			std::vector<float> base_logits;
			std::string err;
			CHECK(run_cpu_causal_logits(*store, store->config(), 0u, nullptr,
			                            base_logits, err),
			      "base run: " + err);

			for (bool fused_lora : {false, true}) {
				LoraAdapter ad = make_archetype1_lora_adapter(
					store->config(), fused_lora,
					4200u + (fused_base ? 10u : 0u) + (fused_lora ? 1u : 0u));
				std::vector<float> q_logits, f_logits;
				const std::string tag = std::string("lora/") +
				                        synth_variant_name(v) + "/base_" +
				                        (fused_base ? "fused" : "split") +
				                        "/lora_" + (fused_lora ? "fused" : "split");
				CHECK(run_cpu_causal_logits(*store, store->config(), 0u, &ad,
				                            q_logits, err),
				      tag + " quant: " + err);
				CHECK(run_cpu_causal_logits(*oracle, oracle->config(), 0u, &ad,
				                            f_logits, err),
				      tag + " oracle: " + err);
				CHECK(all_finite(q_logits) && all_finite(f_logits),
				      tag + " finite");
				CHECK(max_abs_diff(q_logits, base_logits) > 1e-4f,
				      tag + " LoRA must measurably change logits");
				CHECK(max_abs_diff(q_logits, f_logits) < 5e-3f &&
				              cosine_sim(q_logits, f_logits) > 0.9999,
				      tag + " parity vs decoded-F32 oracle");
			}
		}
	}
}

void test_archetype2_gemma4_ple_altup()
{
	std::printf("[cpu-matrix] Archetype 2 (Gemma 4 PLE 2D/3D + AltUp + Laurel) x 7 formats\n");
	const SynthQuantVariant variants[] = {
		SynthQuantVariant::GgmlQ8_0,           SynthQuantVariant::MlxAffine4,
		SynthQuantVariant::Fp8Tiled128,        SynthQuantVariant::Exl3Mcg,
		SynthQuantVariant::Fp4Nvfp4,           SynthQuantVariant::AwqGemm,
		SynthQuantVariant::FitqPackedRotOut64,
	};
	for (SynthQuantVariant v : variants) {
		for (bool ple_3d : {false, true}) {
			Archetype2Opts opts{};
			opts.variant = v;
			opts.embed_variant = SynthQuantVariant::GgmlF32;
			opts.ple_3d = ple_3d;
			opts.with_altup_laurel = true;
			opts.lazy_poison_mode = true;
			auto store = build_archetype2_gemma4_ple_altup(opts);
			auto oracle = store->make_decoded_f32_oracle();

			std::vector<float> q_logits, f_logits;
			std::string err;
			const std::string tag = std::string("arch2/") + synth_variant_name(v) +
			                        (ple_3d ? "/ple3d" : "/ple2d");
			CHECK(run_cpu_causal_logits(*store, store->config(), 0u, nullptr, q_logits,
			                            err),
			      tag + " quant: " + err);
			CHECK(run_cpu_causal_logits(*oracle, oracle->config(), 0u, nullptr,
			                            f_logits, err),
			      tag + " oracle: " + err);
			CHECK(all_finite(q_logits) && all_finite(f_logits), tag + " finite");
			CHECK(max_abs_diff(q_logits, f_logits) < 5e-3f &&
			              cosine_sim(q_logits, f_logits) > 0.9999,
			      tag + " parity");
		}
	}
}

void test_archetype3_modernbert_and_inkling2()
{
	std::printf("[cpu-matrix] Archetype 3 (ModernBERT 3-way Wqkv + Inkling 2 padded head)\n");
	const SynthQuantVariant mb_variants[] = {
		SynthQuantVariant::GgmlQ8_0,
		SynthQuantVariant::MlxAffine4,
		SynthQuantVariant::Fp8Tiled128,
		SynthQuantVariant::Exl3Mcg,
		SynthQuantVariant::Fp4Nvfp4,
		SynthQuantVariant::AwqGemm,
		SynthQuantVariant::AwqGemv,
		SynthQuantVariant::GptqGidx,
		SynthQuantVariant::FitqPackedRotOut64,
	};
	for (SynthQuantVariant v : mb_variants) {
		Archetype3ModernBertOpts opts{};
		opts.variant = v;
		opts.embed_variant = SynthQuantVariant::GgmlF32;
		opts.lazy_poison_mode = true;
		auto store = build_archetype3_modernbert(opts);
		auto oracle = store->make_decoded_f32_oracle();

		std::vector<float> q_hid, f_hid;
		std::string err;
		const std::string tag = std::string("arch3/modernbert/") + synth_variant_name(v);
		CHECK(run_cpu_encoder_hidden(*store, store->config(), q_hid, err),
		      tag + " quant: " + err);
		CHECK(run_cpu_encoder_hidden(*oracle, oracle->config(), f_hid, err),
		      tag + " oracle: " + err);
		CHECK(all_finite(q_hid) && all_finite(f_hid), tag + " finite");
		CHECK(max_abs_diff(q_hid, f_hid) < 5e-3f && cosine_sim(q_hid, f_hid) > 0.9999,
		      tag + " parity");
	}

	/* Inkling 2 padded lm_head: vocab_size=131, vocab_padded=256, n_tokens=3 */
	{
		TempFile tf;
		CHECK(!tf.path.empty() &&
		              write_archetype3_inkling2_padded_gguf(tf.path, 131u, 256u, 7777u),
		      "write Inkling2 padded GGUF");
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tf.path, &err) == 0, "open Inkling2 GGUF: " + err);
		ModelConfig cfg{};
		CHECK(gguf.parse_model_config(cfg, &err) == 0, "parse Inkling2 config: " + err);
		CHECK(cfg.vocab_size == 131u && cfg.inkling2.vocab_padded == 256u,
		      "Inkling2 vocab_size=131, vocab_padded=256");

		auto cpu = create_inkling2_cpu_backend();
		CHECK(cpu != nullptr, "create Inkling2 CPU backend");
		CHECK(cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "Inkling2 CPU load_model");
		CHECK(cpu->alloc_state_paged(KvPoolConfig{32u, 1u, 16u}) == 0,
		      "Inkling2 CPU alloc_state_paged");
		const int32_t toks[3] = {5, 67, 130};
		CHECK(cpu->embed_tokens(toks, 3u) == 0, "Inkling2 CPU embed_tokens");
		CHECK(cpu->run_layer_range(0u, cfg.n_layers, 0u, 3u) == 0,
		      "Inkling2 CPU run_layer_range");

		std::vector<float> logits_a(static_cast<size_t>(3u) * cfg.vocab_size, 0.0f);
		CHECK(cpu->final_norm_and_lm_head(3u, false, logits_a.data()) == 0,
		      "Inkling2 CPU final_norm_and_lm_head(3 tokens)");
		CHECK(all_finite(logits_a), "Inkling2 CPU logits_a finite");
		std::vector<float> logits_last(cfg.vocab_size, 0.0f);
		CHECK(cpu->final_norm_and_lm_head(3u, true, logits_last.data()) == 0,
		      "Inkling2 CPU final_norm_and_lm_head(last_token_only)");
		const std::vector<float> row2_a(logits_a.begin() + 2 * cfg.vocab_size,
		                                logits_a.end());
		CHECK(max_abs_diff(row2_a, logits_last) < 1e-5f,
		      "Inkling2 CPU padded head row2 matches last_token_only");

		const std::vector<float> hidden = det_f32_vec(3u * cfg.d_model, 7801u, 0.5f);
		std::vector<float> logits_b(static_cast<size_t>(3u) * cfg.vocab_size, 0.0f);
		ScopeCapability *sc = cpu->scope_capability();
		CHECK(sc != nullptr &&
		              sc->project_hidden_to_logits(hidden.data(), 3u, logits_b.data()) == 0,
		      "Inkling2 CPU project_hidden_to_logits(3 tokens)");
		std::vector<float> row1_single(cfg.vocab_size, 0.0f);
		CHECK(sc->project_hidden_to_logits(hidden.data() + cfg.d_model, 1u,
		                                   row1_single.data()) == 0,
		      "Inkling2 CPU project_hidden_to_logits(1 token)");
		const std::vector<float> row1_b(logits_b.begin() + cfg.vocab_size,
		                                logits_b.begin() + 2 * cfg.vocab_size);
		CHECK(all_finite(logits_b) && max_abs_diff(row1_b, row1_single) < 1e-5f,
		      "Inkling2 CPU project_hidden_to_logits multi-token stride crop matches "
		      "1-token");
	}
}

} /* namespace */

int main()
{
	test_archetype1_all_formats();
	test_archetype1_lora_4_quadrants();
	test_archetype2_gemma4_ple_altup();
	test_archetype3_modernbert_and_inkling2();

	if (g_fails == 0) {
		std::printf("PASS: test_arch_format_matrix_cpu\n");
		return 0;
	}
	std::fprintf(stderr, "FAIL: test_arch_format_matrix_cpu (%d failures)\n", g_fails);
	return 1;
}
