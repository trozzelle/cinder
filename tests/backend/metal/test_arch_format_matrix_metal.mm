/*
 * Cinder: tests/backend/metal/test_arch_format_matrix_metal.mm
 *
 * Layer 2 hostile-dimension cross-architecture x format differential matrix
 * for live MetalBackend and Inkling2MetalBackend against CpuRefBackend:
 *   1. Archetype 1 (Hybrid Linear+Full+QSA+mHC+MoE) across all 7 WeightFormats
 *      + FitqMixedExperts cold MoE (cache_slots=2) + FitqPackedRotOut64 valid
 *      32+32 fallback + all 4 (Split/Fused Base) x (Split/Fused LoRA) quadrants.
 *   2. Archetype 2 (Gemma 4 PLE 2D/3D + AltUp 3D + Laurel) across all 7 formats
 *      + explicit negative admission tests (Exl3 / AwqGemm / FitqPacked embeds
 *      return -ENOTSUP upfront; invalid 24+24 FitqPackedRotOut64 returns -EINVAL).
 *   3. Archetype 3 (ModernBERT 3-way Wqkv across sliceable & unsliceable formats
 *      + Inkling 2 padded lm_head vocab=131/pad=256, n_tokens=3 across both
 *      head entry points vs Inkling2CpuBackend).
 */
#import <Foundation/Foundation.h>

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
		char tmpl[] = "/tmp/cinder_arch_matrix_metal_XXXXXX";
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

bool run_causal_logits(std::unique_ptr<ComputeBackend> be, const ModelStore &store,
                       const ModelConfig &cfg, uint32_t moe_cache_slots, MoeColdTier cold_tier,
                       const LoraAdapter *lora, std::vector<float> &out_logits, std::string &err,
                       MoeCacheStats *out_cache_stats = nullptr)
{
	if (!be) {
		err = "null backend";
		return false;
	}
	ExpertSlice slice{};
	slice.cache_slots = moe_cache_slots;
	slice.cold_tier = cold_tier;
	const int lrc = be->load_model(store, cfg, 0u, cfg.n_layers, true, true, slice);
	if (lrc != 0) {
		err = "load_model rc=" + std::to_string(lrc);
		return false;
	}
	if (lora) {
		LoraCapability *lc = be->lora_capability();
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
	if (be->alloc_state_paged(KvPoolConfig{32u, 1u, 16u}) != 0) {
		err = "alloc_state_paged failed";
		return false;
	}
	if (be->embed_tokens(kSeq5, 5u) != 0) {
		err = "embed_tokens failed";
		return false;
	}
	if (cfg.has_gemma4_ple() && be->set_ple_tokens(kSeq5, 0u, 5u) != 0) {
		err = "set_ple_tokens failed";
		return false;
	}
	if (be->run_layer_range(0u, cfg.n_layers, 0u, 5u) != 0) {
		err = "run_layer_range failed";
		return false;
	}
	out_logits.assign(cfg.vocab_size, 0.0f);
	if (be->final_norm_and_lm_head(5u, true, out_logits.data()) != 0) {
		err = "final_norm_and_lm_head failed";
		return false;
	}
	if (out_cache_stats) {
		const MoeCacheCapability *mc = be->moe_cache_capability();
		*out_cache_stats = mc ? mc->moe_cache_stats() : MoeCacheStats{};
	}
	return true;
}

bool run_encoder_hidden(std::unique_ptr<ComputeBackend> be, const ModelStore &store,
                        const ModelConfig &cfg, std::vector<float> &out_hidden, std::string &err)
{
	if (!be) {
		err = "null backend";
		return false;
	}
	const int lrc = be->load_model(store, cfg, 0u, cfg.n_layers, true, true);
	if (lrc != 0) {
		err = "load_model rc=" + std::to_string(lrc);
		return false;
	}
	if (be->alloc_state_paged(KvPoolConfig{32u, 1u, 16u}) != 0) {
		err = "alloc_state_paged failed";
		return false;
	}
	if (be->embed_tokens(kSeq5, 5u) != 0) {
		err = "embed_tokens failed";
		return false;
	}
	if (be->run_layer_range(0u, cfg.n_layers, 0u, 5u) != 0) {
		err = "run_layer_range failed";
		return false;
	}
	out_hidden.assign(static_cast<size_t>(5u) * cfg.d_model, 0.0f);
	if (be->extract_last_hidden(5u, out_hidden.data()) != 0) {
		err = "extract_last_hidden failed";
		return false;
	}
	return true;
}

void test_archetype1_all_formats()
{
	std::printf("[metal-matrix] Archetype 1 (Hybrid GDN+Full+QSA+mHC+MoE) x 7 formats\n");
	struct Case {
		SynthQuantVariant var;
		SynthQuantVariant moe_var;
		SynthQuantVariant emb_var;
		uint32_t ssm_val_heads;
		bool with_mhc;
		uint32_t cache_slots;
		MoeColdTier cold_tier;
	};
	const Case cases[] = {
		{SynthQuantVariant::GgmlQ8_0, SynthQuantVariant::GgmlQ8_0,
	         SynthQuantVariant::GgmlQ8_0, 24u, true, 0u, MoeColdTier::Auto},
		{SynthQuantVariant::MlxAffine4, SynthQuantVariant::MlxAffine4,
	         SynthQuantVariant::MlxAffine4, 24u, true, 0u, MoeColdTier::Auto},
		{SynthQuantVariant::Fp8Tiled128, SynthQuantVariant::Fp8Tiled128,
	         SynthQuantVariant::Fp8OutputVec, 24u, true, 0u, MoeColdTier::Auto},
		{SynthQuantVariant::Exl3Mcg, SynthQuantVariant::Exl3Mcg, SynthQuantVariant::GgmlF32,
	         24u, true, 0u, MoeColdTier::Auto},
		{SynthQuantVariant::Fp4Nvfp4, SynthQuantVariant::Fp4Nvfp4,
	         SynthQuantVariant::Fp4Nvfp4, 24u, true, 0u, MoeColdTier::Auto},
		{SynthQuantVariant::AwqGemm, SynthQuantVariant::AwqGemm, SynthQuantVariant::GgmlF32,
	         24u, true, 0u, MoeColdTier::Auto},
		{SynthQuantVariant::GptqGidx, SynthQuantVariant::GptqGidx,
	         SynthQuantVariant::GgmlF32, 24u, true, 0u, MoeColdTier::Auto},
		{SynthQuantVariant::FitqInt8Row, SynthQuantVariant::FitqPacked,
	         SynthQuantVariant::FitqInt8Row, 24u, true, 0u, MoeColdTier::Auto},
		{SynthQuantVariant::FitqPackedRotOut64, SynthQuantVariant::FitqMixedExperts,
	         SynthQuantVariant::FitqInt8Row, 32u, true, 0u, MoeColdTier::Auto},
		/* Cold-CPU MoE cache (cache_slots=2, MoeColdTier::Cpu) on Qwen35Moe FitqMixedExperts */
		{SynthQuantVariant::FitqPackedRotOut64, SynthQuantVariant::FitqMixedExperts,
	         SynthQuantVariant::FitqInt8Row, 32u, false, 2u, MoeColdTier::Cpu},
		/* GPU-stream MoE cache (cache_slots=2, MoeColdTier::GpuStream) on Qwen35Moe */
		{SynthQuantVariant::FitqPackedRotOut64, SynthQuantVariant::FitqMixedExperts,
	         SynthQuantVariant::FitqInt8Row, 32u, false, 2u, MoeColdTier::GpuStream},
	};

	std::set<WeightFormat> covered;
	for (const Case &c : cases) {
		@autoreleasepool {
			covered.insert(synth_variant_format(c.var));
			Archetype1Opts opts{};
			opts.variant = c.var;
			opts.moe_variant = c.moe_var;
			opts.embed_variant = c.emb_var;
			opts.ssm_val_heads = c.ssm_val_heads;
			opts.with_mhc = c.with_mhc;
			opts.lazy_poison_mode = true;
			auto store = build_archetype1_hybrid_moe(opts);

			std::vector<float> mtl_logits, cpu_logits;
			MoeCacheStats mtl_cache_stats{};
			std::string err;
			const std::string tag = std::string("metal/arch1/") +
			                        synth_variant_name(c.var) + "/" +
			                        synth_variant_name(c.moe_var);
			CHECK(run_causal_logits(create_metal_backend(nullptr), *store,
			                        store->config(), c.cache_slots, c.cold_tier,
			                        nullptr, mtl_logits, err, &mtl_cache_stats),
			      tag + " metal: " + err);
			if (c.cache_slots > 0u && c.cold_tier == MoeColdTier::Cpu) {
				CHECK(mtl_cache_stats.enabled &&
				              mtl_cache_stats.cpu_cold_evals > 0u,
				      tag + " expected cpu_cold_evals > 0");
			} else if (c.cache_slots > 0u && c.cold_tier == MoeColdTier::GpuStream) {
				CHECK(mtl_cache_stats.enabled && mtl_cache_stats.stream_bytes > 0u,
				      tag + " expected stream_bytes > 0");
			}
			CHECK(run_causal_logits(create_cpu_backend(), *store, store->config(), 0u,
			                        MoeColdTier::Auto, nullptr, cpu_logits, err),
			      tag + " cpu: " + err);
			CHECK(all_finite(mtl_logits) && all_finite(cpu_logits), tag + " finite");
			const float mad = max_abs_diff(mtl_logits, cpu_logits);
			const double cos = cosine_sim(mtl_logits, cpu_logits);
			CHECK(mad < 5e-2f && cos > 0.995,
			      tag + " parity mad=" + std::to_string(mad) +
			              " cos=" + std::to_string(cos));
		}
	}
	CHECK(covered.size() == kKnownWeightFormatCount,
	      "Metal Archetype 1 must cover all 7 WeightFormats");
}

void test_archetype1_lora_4_quadrants()
{
	std::printf("[metal-matrix] Archetype 1 LoRA 4 quadrants (sliceable + unsliceable)\n");
	for (SynthQuantVariant v : {SynthQuantVariant::GgmlQ8_0, SynthQuantVariant::Exl3Mcg}) {
		for (bool fused_base : {false, true}) {
			@autoreleasepool {
				Archetype1Opts opts{};
				opts.variant = v;
				opts.moe_variant = v;
				opts.embed_variant = SynthQuantVariant::GgmlF32;
				opts.ssm_val_heads = 24u;
				opts.fused_qkv = fused_base;
				opts.fused_gdn = fused_base;
				opts.lazy_poison_mode = true;
				auto store = build_archetype1_hybrid_moe(opts);

				std::vector<float> base_logits;
				std::string err;
				CHECK(run_causal_logits(create_metal_backend(nullptr), *store,
				                        store->config(), 0u, MoeColdTier::Auto,
				                        nullptr, base_logits, err),
				      "metal base: " + err);

				for (bool fused_lora : {false, true}) {
					LoraAdapter ad = make_archetype1_lora_adapter(
						store->config(), fused_lora,
						5200u + (fused_base ? 10u : 0u) +
							(fused_lora ? 1u : 0u));
					std::vector<float> mtl_logits, cpu_logits;
					const std::string tag =
						std::string("metal/lora/") + synth_variant_name(v) +
						"/base_" + (fused_base ? "fused" : "split") +
						"/lora_" + (fused_lora ? "fused" : "split");
					CHECK(run_causal_logits(create_metal_backend(nullptr),
					                        *store, store->config(), 0u,
					                        MoeColdTier::Auto, &ad, mtl_logits,
					                        err),
					      tag + " metal: " + err);
					CHECK(run_causal_logits(
						      create_cpu_backend(), *store, store->config(),
						      0u, MoeColdTier::Auto, &ad, cpu_logits, err),
					      tag + " cpu: " + err);
					CHECK(all_finite(mtl_logits) && all_finite(cpu_logits),
					      tag + " finite");
					CHECK(max_abs_diff(mtl_logits, base_logits) > 1e-4f,
					      tag + " LoRA must mutate logits");
					CHECK(max_abs_diff(mtl_logits, cpu_logits) < 5e-2f &&
					              cosine_sim(mtl_logits, cpu_logits) > 0.995,
					      tag + " parity");
				}
			}
		}
	}
}

void test_archetype2_and_negative_admission()
{
	std::printf(
		"[metal-matrix] Archetype 2 (Gemma 4 PLE 2D/3D + AltUp + Laurel) + admission\n");
	const SynthQuantVariant variants[] = {
		SynthQuantVariant::GgmlQ8_0,           SynthQuantVariant::MlxAffine4,
		SynthQuantVariant::Fp8Tiled128,        SynthQuantVariant::Exl3Mcg,
		SynthQuantVariant::Fp4Nvfp4,           SynthQuantVariant::AwqGemm,
		SynthQuantVariant::FitqPackedRotOut64,
	};
	for (SynthQuantVariant v : variants) {
		for (bool ple_3d : {false, true}) {
			@autoreleasepool {
				Archetype2Opts opts{};
				opts.variant = v;
				opts.embed_variant = SynthQuantVariant::GgmlF32;
				opts.ple_3d = ple_3d;
				opts.with_altup_laurel = true;
				opts.lazy_poison_mode = true;
				auto store = build_archetype2_gemma4_ple_altup(opts);

				std::vector<float> mtl_logits, cpu_logits;
				std::string err;
				const std::string tag = std::string("metal/arch2/") +
				                        synth_variant_name(v) +
				                        (ple_3d ? "/ple3d" : "/ple2d");
				CHECK(run_causal_logits(create_metal_backend(nullptr), *store,
				                        store->config(), 0u, MoeColdTier::Auto,
				                        nullptr, mtl_logits, err),
				      tag + " metal: " + err);
				CHECK(run_causal_logits(create_cpu_backend(), *store,
				                        store->config(), 0u, MoeColdTier::Auto,
				                        nullptr, cpu_logits, err),
				      tag + " cpu: " + err);
				CHECK(all_finite(mtl_logits) && all_finite(cpu_logits),
				      tag + " finite");
				CHECK(max_abs_diff(mtl_logits, cpu_logits) < 5e-2f &&
				              cosine_sim(mtl_logits, cpu_logits) > 0.995,
				      tag + " parity");
			}
		}
	}

	/* Explicit negative admission: non-GPU-embeddable formats fail upfront with -ENOTSUP */
	const SynthQuantVariant bad_embeds[] = {
		SynthQuantVariant::Exl3Mcg,
		SynthQuantVariant::AwqGemm,
		SynthQuantVariant::FitqPacked,
	};
	for (SynthQuantVariant ev : bad_embeds) {
		@autoreleasepool {
			Archetype2Opts opts{};
			opts.variant = SynthQuantVariant::GgmlF32;
			opts.embed_variant = ev;
			opts.with_altup_laurel = false;
			opts.lazy_poison_mode = true;
			auto st = build_archetype2_gemma4_ple_altup(opts);
			/* Ensure vocab_size satisfies AwqGemm/FitqPacked row divisibility (128) so
			 * format validation passes and upfront embed admission triggers -ENOTSUP. */
			st->mutable_config().vocab_size = 128u;
			st->mutable_config().gemma4_ple_vocab_size = 128u;
			st->add_quant_2d("token_embd.weight", 128u, 128u, ev, 8801u, 0.05f);
			st->add_f32("output.weight", {128u, 128u},
			            det_f32_vec(128u * 128u, 8802u, 0.05f));
			st->add_f32("per_layer_token_embd.weight", {64u, 128u},
			            det_f32_vec(64u * 128u, 8803u, 0.05f));
			auto mtl = create_metal_backend(nullptr);
			CHECK(mtl != nullptr, "create metal");
			const int rc = mtl->load_model(*st, st->config(), 0u, st->config().n_layers,
			                               true, true);
			CHECK(rc == -ENOTSUP,
			      std::string("metal negative embed ") + synth_variant_name(ev) +
			              " expected -ENOTSUP, got " + std::to_string(rc));
		}
	}

	/* Explicit negative admission: invalid 24+24 FitqPackedRotOut64 parent -> -EINVAL */
	@autoreleasepool {
		Archetype1Opts bad_opts{};
		bad_opts.variant = SynthQuantVariant::FitqPacked;
		bad_opts.moe_variant = SynthQuantVariant::FitqPacked;
		bad_opts.embed_variant = SynthQuantVariant::FitqInt8Row;
		bad_opts.ssm_val_heads = 24u;
		bad_opts.lazy_poison_mode = true;
		auto bad_st = build_archetype1_hybrid_moe(bad_opts);
		bad_st->add_raw_fitq_packed_2d("blk.0.ssm_ba.weight", 128u, 48u, 6u, 8901u);
		auto mtl = create_metal_backend(nullptr);
		CHECK(mtl != nullptr, "create metal");
		const int rc = mtl->load_model(*bad_st, bad_st->config(), 0u,
		                               bad_st->config().n_layers, true, true);
		CHECK(rc == -EINVAL,
		      "metal invalid 24+24 FitqPackedRotOut64 expected -EINVAL, got " +
		              std::to_string(rc));
	}
}

void test_archetype3_modernbert_and_inkling2()
{
	std::printf("[metal-matrix] Archetype 3 (ModernBERT 3-way Wqkv + Inkling 2 padded head)\n");
	const SynthQuantVariant mb_variants[] = {
		SynthQuantVariant::GgmlQ8_0,    SynthQuantVariant::MlxAffine4,
		SynthQuantVariant::Fp8Tiled128, SynthQuantVariant::Exl3Mcg,
		SynthQuantVariant::AwqGemm,     SynthQuantVariant::FitqPackedRotOut64,
	};
	for (SynthQuantVariant v : mb_variants) {
		@autoreleasepool {
			Archetype3ModernBertOpts opts{};
			opts.variant = v;
			opts.embed_variant = SynthQuantVariant::GgmlF32;
			opts.lazy_poison_mode = true;
			auto store = build_archetype3_modernbert(opts);

			std::vector<float> mtl_hid, cpu_hid;
			std::string err;
			const std::string tag =
				std::string("metal/arch3/modernbert/") + synth_variant_name(v);
			CHECK(run_encoder_hidden(create_metal_backend(nullptr), *store,
			                         store->config(), mtl_hid, err),
			      tag + " metal: " + err);
			CHECK(run_encoder_hidden(create_cpu_backend(), *store, store->config(),
			                         cpu_hid, err),
			      tag + " cpu: " + err);
			CHECK(all_finite(mtl_hid) && all_finite(cpu_hid), tag + " finite");
			CHECK(max_abs_diff(mtl_hid, cpu_hid) < 5e-2f &&
			              cosine_sim(mtl_hid, cpu_hid) > 0.995,
			      tag + " parity");
		}
	}

	/* Inkling 2 padded lm_head: vocab=131, pad=256, n_tokens=3 across both head paths */
	@autoreleasepool {
		TempFile tf;
		CHECK(!tf.path.empty() &&
		              write_archetype3_inkling2_padded_gguf(tf.path, 131u, 256u, 7777u),
		      "write Inkling2 padded GGUF");
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tf.path, &err) == 0, "open Inkling2 GGUF: " + err);
		ModelConfig cfg{};
		CHECK(gguf.parse_model_config(cfg, &err) == 0, "parse Inkling2 config: " + err);

		auto cpu = create_inkling2_cpu_backend();
		auto mtl = create_inkling2_metal_backend(nullptr);
		CHECK(cpu != nullptr && mtl != nullptr, "create Inkling2 backends");
		CHECK(cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "Inkling2 CPU load");
		CHECK(mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "Inkling2 Metal load");
		CHECK(cpu->alloc_state_paged(KvPoolConfig{32u, 1u, 16u}) == 0 &&
		              mtl->alloc_state_paged(KvPoolConfig{32u, 1u, 16u}) == 0,
		      "Inkling2 alloc_state_paged");
		const int32_t toks[3] = {5, 67, 130};
		CHECK(cpu->embed_tokens(toks, 3u) == 0 && mtl->embed_tokens(toks, 3u) == 0,
		      "Inkling2 embed_tokens");
		CHECK(cpu->run_layer_range(0u, cfg.n_layers, 0u, 3u) == 0 &&
		              mtl->run_layer_range(0u, cfg.n_layers, 0u, 3u) == 0,
		      "Inkling2 run_layer_range");

		std::vector<float> cpu_la(static_cast<size_t>(3u) * cfg.vocab_size, 0.0f);
		std::vector<float> mtl_la(static_cast<size_t>(3u) * cfg.vocab_size, 0.0f);
		CHECK(cpu->final_norm_and_lm_head(3u, false, cpu_la.data()) == 0 &&
		              mtl->final_norm_and_lm_head(3u, false, mtl_la.data()) == 0,
		      "Inkling2 final_norm_and_lm_head(3 tokens)");
		CHECK(all_finite(mtl_la) && max_abs_diff(mtl_la, cpu_la) < 5e-2f &&
		              cosine_sim(mtl_la, cpu_la) > 0.995,
		      "Inkling2 Metal vs CPU final_norm_and_lm_head parity");

		std::vector<float> hidden(static_cast<size_t>(3u) * cfg.d_model, 0.0f);
		CHECK(cpu->extract_last_hidden(3u, hidden.data()) == 0,
		      "Inkling2 extract_last_hidden");
		std::vector<float> cpu_lb(static_cast<size_t>(3u) * cfg.vocab_size, 0.0f);
		std::vector<float> mtl_lb(static_cast<size_t>(3u) * cfg.vocab_size, 0.0f);
		ScopeCapability *csc = cpu->scope_capability();
		ScopeCapability *msc = mtl->scope_capability();
		CHECK(csc != nullptr && msc != nullptr &&
		              csc->project_hidden_to_logits(hidden.data(), 3u, cpu_lb.data()) ==
		                      0 &&
		              msc->project_hidden_to_logits(hidden.data(), 3u, mtl_lb.data()) == 0,
		      "Inkling2 project_hidden_to_logits(3 tokens)");
		CHECK(all_finite(mtl_lb) && max_abs_diff(mtl_lb, cpu_lb) < 5e-2f &&
		              cosine_sim(mtl_lb, cpu_lb) > 0.995,
		      "Inkling2 Metal vs CPU project_hidden_to_logits parity");
	}
}

} /* namespace */

int main()
{
	@autoreleasepool {
		test_archetype1_all_formats();
		test_archetype1_lora_4_quadrants();
		test_archetype2_and_negative_admission();
		test_archetype3_modernbert_and_inkling2();
	}
	if (g_fails == 0) {
		std::printf("PASS: test_arch_format_matrix_metal\n");
		return 0;
	}
	std::fprintf(stderr, "FAIL: test_arch_format_matrix_metal (%d failures)\n", g_fails);
	return 1;
}
