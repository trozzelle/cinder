/*
 * Cinder: tests/backend/hip_mock/test_arch_format_matrix_hip_mock.cpp
 *
 * Layer 2 hostile-dimension cross-architecture x format integration matrix
 * for HipBackend and Inkling2HipBackend via test_mock_hip.dylib:
 *   1. Archetype 1 (Hybrid Linear+Full+QSA+mHC+MoE) across all 7 WeightFormats
 *      + FitqMixedExperts cold MoE (cache_slots=2) + FitqPackedRotOut64 valid
 *      32+32 fallback + all 4 (Split/Fused Base) x (Split/Fused LoRA) quadrants,
 *      with zero leaked device allocations (active_allocs == 0) per cell.
 *   2. Archetype 2 (Gemma 4 PLE 2D/3D + AltUp 3D + Laurel) across all 7 formats
 *      + explicit negative admission tests (Exl3 / AwqGemm / FitqPacked embeds
 *      return -ENOTSUP upfront with zero leaked device allocations; invalid
 *      24+24 FitqPackedRotOut64 parent returns -EINVAL with zero leaked allocs).
 *   3. Archetype 3 (ModernBERT 3-way Wqkv fused fallback asserting
 *      launch_split_qkv > 0 + Inkling 2 padded lm_head vocab=131/pad=256,
 *      n_tokens=3 across both head entry points).
 */

#include "backend/common/backend.h"
#include "formats/gguf.h"
#include "harness/arch_format_archetypes.h"
#include "harness/mock_hip.h"
#include "modalities/inkling2/inkling2_model.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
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
	explicit TempFile(const char *pfx = "/tmp/cinder_arch_matrix_hip_XXXXXX")
	{
		std::string tmpl(pfx);
		const int fd = ::mkstemp(tmpl.data());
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

struct MockHipApi {
	void *dl = nullptr;
	mock_hip_state *(*get_state)() = nullptr;
	void (*reset_state)() = nullptr;

	bool open(const std::string &path)
	{
		dl = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
		if (!dl)
			return false;
		get_state =
			reinterpret_cast<mock_hip_state *(*)()>(::dlsym(dl, "mock_hip_get_state"));
		reset_state = reinterpret_cast<void (*)()>(::dlsym(dl, "mock_hip_reset_state"));
		return get_state != nullptr && reset_state != nullptr;
	}
	~MockHipApi()
	{
		if (dl)
			::dlclose(dl);
	}
};

MockHipApi g_mock;
std::string g_mock_lib;
std::string g_dummy_hsaco;
constexpr int32_t kSeq5[5] = {3, 17, 41, 89, 136};

bool run_hip_causal_cell(const ModelStore &store, const ModelConfig &cfg, uint32_t cache_slots,
                         MoeColdTier cold_tier, const LoraAdapter *lora, std::string &err,
                         MoeCacheStats *out_cache_stats = nullptr)
{
	g_mock.reset_state();
	{
		auto hip = create_hip_backend(g_mock_lib, g_dummy_hsaco);
		if (!hip) {
			err = "create_hip_backend failed";
			return false;
		}
		ExpertSlice slice{};
		slice.cache_slots = cache_slots;
		slice.cold_tier = cold_tier;
		const int lrc = hip->load_model(store, cfg, 0u, cfg.n_layers, true, true, slice);
		if (lrc != 0) {
			err = "load_model rc=" + std::to_string(lrc);
			return false;
		}
		if (lora) {
			LoraCapability *lc = hip->lora_capability();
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
		if (hip->alloc_state_paged(KvPoolConfig{32u, 1u, 16u}) != 0) {
			err = "alloc_state_paged failed";
			return false;
		}
		if (hip->embed_tokens(kSeq5, 5u) != 0) {
			err = "embed_tokens failed";
			return false;
		}
		if (cfg.has_gemma4_ple() && hip->set_ple_tokens(kSeq5, 0u, 5u) != 0) {
			err = "set_ple_tokens failed";
			return false;
		}
		if (hip->run_layer_range(0u, cfg.n_layers, 0u, 5u) != 0) {
			err = "run_layer_range failed";
			return false;
		}
		std::vector<float> logits(cfg.vocab_size, 0.0f);
		if (hip->final_norm_and_lm_head(5u, true, logits.data()) != 0) {
			err = "final_norm_and_lm_head failed";
			return false;
		}
		if (out_cache_stats) {
			const MoeCacheCapability *mc = hip->moe_cache_capability();
			*out_cache_stats = mc ? mc->moe_cache_stats() : MoeCacheStats{};
		}
	}
	if (g_mock.get_state()->active_allocs != 0) {
		err = "leaked device allocs=" + std::to_string(g_mock.get_state()->active_allocs);
		return false;
	}
	return true;
}

void test_archetype1_all_formats()
{
	std::printf("[hip-mock-matrix] Archetype 1 (Hybrid GDN+Full+QSA+mHC+MoE) x 7 formats\n");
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
		covered.insert(synth_variant_format(c.var));
		Archetype1Opts opts{};
		opts.variant = c.var;
		opts.moe_variant = c.moe_var;
		opts.embed_variant = c.emb_var;
		opts.ssm_val_heads = c.ssm_val_heads;
		opts.with_mhc = c.with_mhc;
		opts.lazy_poison_mode = true;
		auto store = build_archetype1_hybrid_moe(opts);
		MoeCacheStats hip_cache_stats{};
		std::string err;
		const std::string tag = std::string("hip/arch1/") + synth_variant_name(c.var) +
		                        "/" + synth_variant_name(c.moe_var);
		CHECK(run_hip_causal_cell(*store, store->config(), c.cache_slots, c.cold_tier,
		                          nullptr, err, &hip_cache_stats),
		      tag + ": " + err);
		if (c.cache_slots > 0u && c.cold_tier == MoeColdTier::Cpu) {
			CHECK(hip_cache_stats.enabled && hip_cache_stats.cpu_cold_evals > 0u,
			      tag + " expected cpu_cold_evals > 0");
		} else if (c.cache_slots > 0u && c.cold_tier == MoeColdTier::GpuStream) {
			CHECK(hip_cache_stats.enabled && hip_cache_stats.stream_bytes > 0u,
			      tag + " expected stream_bytes > 0");
		}
	}
	CHECK(covered.size() == kKnownWeightFormatCount,
	      "HIP Archetype 1 must cover all 7 WeightFormats");
}

void test_archetype1_lora_4_quadrants()
{
	std::printf("[hip-mock-matrix] Archetype 1 LoRA 4 quadrants (sliceable + unsliceable)\n");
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
			for (bool fused_lora : {false, true}) {
				LoraAdapter ad = make_archetype1_lora_adapter(
					store->config(), fused_lora,
					6200u + (fused_base ? 10u : 0u) + (fused_lora ? 1u : 0u));
				std::string err;
				const std::string tag = std::string("hip/lora/") +
				                        synth_variant_name(v) + "/base_" +
				                        (fused_base ? "fused" : "split") +
				                        "/lora_" + (fused_lora ? "fused" : "split");
				CHECK(run_hip_causal_cell(*store, store->config(), 0u,
				                          MoeColdTier::Auto, &ad, err),
				      tag + ": " + err);
			}
		}
	}
}

void test_archetype2_and_negative_admission()
{
	std::printf(
		"[hip-mock-matrix] Archetype 2 (Gemma 4 PLE 2D/3D + AltUp + Laurel) + admission\n");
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
			std::string err;
			const std::string tag = std::string("hip/arch2/") + synth_variant_name(v) +
			                        (ple_3d ? "/ple3d" : "/ple2d");
			CHECK(run_hip_causal_cell(*store, store->config(), 0u, MoeColdTier::Auto,
			                          nullptr, err),
			      tag + ": " + err);
		}
	}

	/* Negative admission: non-GPU-embeddable formats fail upfront with -ENOTSUP & 0 new allocs */
	const SynthQuantVariant bad_embeds[] = {
		SynthQuantVariant::Exl3Mcg,
		SynthQuantVariant::AwqGemm,
		SynthQuantVariant::FitqPacked,
	};
	for (SynthQuantVariant ev : bad_embeds) {
		Archetype2Opts opts{};
		opts.variant = SynthQuantVariant::GgmlF32;
		opts.embed_variant = ev;
		opts.with_altup_laurel = false;
		opts.lazy_poison_mode = true;
		auto st = build_archetype2_gemma4_ple_altup(opts);
		st->mutable_config().vocab_size = 128u;
		st->mutable_config().gemma4_ple_vocab_size = 128u;
		st->add_quant_2d("token_embd.weight", 128u, 128u, ev, 9101u, 0.05f);
		st->add_f32("output.weight", {128u, 128u}, det_f32_vec(128u * 128u, 9102u, 0.05f));
		st->add_f32("per_layer_token_embd.weight", {64u, 128u},
		            det_f32_vec(64u * 128u, 9103u, 0.05f));

		g_mock.reset_state();
		{
			auto hip = create_hip_backend(g_mock_lib, g_dummy_hsaco);
			CHECK(hip != nullptr, "create hip");
			const int base_allocs = g_mock.get_state()->active_allocs;
			const int rc = hip->load_model(*st, st->config(), 0u, st->config().n_layers,
			                               true, true);
			CHECK(rc == -ENOTSUP,
			      std::string("hip negative embed ") + synth_variant_name(ev) +
			              " expected -ENOTSUP, got " + std::to_string(rc));
			CHECK(g_mock.get_state()->active_allocs == base_allocs,
			      std::string("hip negative embed ") + synth_variant_name(ev) +
			              " must leave zero pinned device allocs");
		}
		CHECK(g_mock.get_state()->active_allocs == 0, "hip cleanup zero allocs");
	}

	/* Negative admission: invalid 24+24 FitqPackedRotOut64 parent -> -EINVAL & 0 leaks */
	{
		Archetype1Opts bad_opts{};
		bad_opts.variant = SynthQuantVariant::FitqPacked;
		bad_opts.moe_variant = SynthQuantVariant::FitqPacked;
		bad_opts.embed_variant = SynthQuantVariant::FitqInt8Row;
		bad_opts.ssm_val_heads = 24u;
		bad_opts.lazy_poison_mode = true;
		auto bad_st = build_archetype1_hybrid_moe(bad_opts);
		bad_st->add_raw_fitq_packed_2d("blk.0.ssm_ba.weight", 128u, 48u, 6u, 9201u);

		g_mock.reset_state();
		{
			auto hip = create_hip_backend(g_mock_lib, g_dummy_hsaco);
			CHECK(hip != nullptr, "create hip");
			const int rc = hip->load_model(*bad_st, bad_st->config(), 0u,
			                               bad_st->config().n_layers, true, true);
			CHECK(rc == -EINVAL,
			      "hip invalid 24+24 FitqPackedRotOut64 expected -EINVAL, got " +
			              std::to_string(rc));
		}
		CHECK(g_mock.get_state()->active_allocs == 0, "hip invalid parent zero leaks");
	}
}

void test_archetype3_modernbert_and_inkling2()
{
	std::printf("[hip-mock-matrix] Archetype 3 (ModernBERT 3-way Wqkv + Inkling 2 padded)\n");
	struct MbCase {
		SynthQuantVariant var;
		bool expect_fused_qkv_split_kernel;
	};
	const MbCase mb_cases[] = {
		{SynthQuantVariant::GgmlQ8_0, false},
		{SynthQuantVariant::MlxAffine4, false},
		{SynthQuantVariant::Fp8Tiled128, false},
		{SynthQuantVariant::Exl3Mcg, true},
		{SynthQuantVariant::AwqGemm, true},
		{SynthQuantVariant::FitqPackedRotOut64,
	         false}, /* 384 = 128+128+128 is 64-aligned! */
	};
	for (const MbCase &c : mb_cases) {
		Archetype3ModernBertOpts opts{};
		opts.variant = c.var;
		opts.embed_variant = SynthQuantVariant::GgmlF32;
		opts.lazy_poison_mode = true;
		auto store = build_archetype3_modernbert(opts);

		g_mock.reset_state();
		{
			auto hip = create_hip_backend(g_mock_lib, g_dummy_hsaco);
			CHECK(hip != nullptr, "create hip");
			const std::string tag =
				std::string("hip/arch3/modernbert/") + synth_variant_name(c.var);
			CHECK(hip->load_model(*store, store->config(), 0u, store->config().n_layers,
			                      true, true) == 0,
			      tag + " load_model");
			CHECK(hip->alloc_state_paged(KvPoolConfig{32u, 1u, 16u}) == 0,
			      tag + " alloc_state_paged");
			CHECK(hip->embed_tokens(kSeq5, 5u) == 0, tag + " embed_tokens");
			g_mock.get_state()->launch_split_qkv = 0;
			CHECK(hip->run_layer_range(0u, store->config().n_layers, 0u, 5u) == 0,
			      tag + " run_layer_range");
			if (c.expect_fused_qkv_split_kernel) {
				CHECK(g_mock.get_state()->launch_split_qkv == 2,
				      tag + " expected fused split_qkv across both layers");
			}
			std::vector<float> hid(static_cast<size_t>(5u) * store->config().d_model,
			                       0.0f);
			CHECK(hip->extract_last_hidden(5u, hid.data()) == 0,
			      tag + " extract_last_hidden");
		}
		CHECK(g_mock.get_state()->active_allocs == 0, "modernbert zero leaks");
	}

	/* Inkling 2 padded lm_head: vocab=131, pad=256, n_tokens=3 across both head paths */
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

		g_mock.reset_state();
		{
			auto hip = create_inkling2_hip_backend(g_mock_lib, g_dummy_hsaco);
			CHECK(hip != nullptr, "create Inkling2 HIP backend");
			CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0,
			      "Inkling2 HIP load_model");
			CHECK(hip->alloc_state_paged(KvPoolConfig{32u, 1u, 16u}) == 0,
			      "Inkling2 HIP alloc_state_paged");
			const int32_t toks[3] = {5, 67, 130};
			CHECK(hip->embed_tokens(toks, 3u) == 0, "Inkling2 HIP embed_tokens");
			CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 3u) == 0,
			      "Inkling2 HIP run_layer_range");

			std::vector<float> la(static_cast<size_t>(3u) * cfg.vocab_size, 0.0f);
			CHECK(hip->final_norm_and_lm_head(3u, false, la.data()) == 0,
			      "Inkling2 HIP final_norm_and_lm_head(3 tokens)");

			std::vector<float> hid(static_cast<size_t>(3u) * cfg.d_model, 0.1f);
			std::vector<float> lb(static_cast<size_t>(3u) * cfg.vocab_size, 0.0f);
			ScopeCapability *sc = hip->scope_capability();
			CHECK(sc != nullptr &&
			              sc->project_hidden_to_logits(hid.data(), 3u, lb.data()) == 0,
			      "Inkling2 HIP project_hidden_to_logits(3 tokens)");
		}
		CHECK(g_mock.get_state()->active_allocs == 0, "Inkling2 HIP zero leaks");
	}
}

} /* namespace */

int main(int argc, char **argv)
{
	if (argc < 2) {
		std::fprintf(stderr, "Usage: %s <path/to/test_mock_hip.dylib>\n", argv[0]);
		return 2;
	}
	g_mock_lib = argv[1];
	if (!g_mock.open(g_mock_lib)) {
		std::fprintf(stderr, "Failed to open mock HIP library: %s\n", g_mock_lib.c_str());
		return 2;
	}

	TempFile hsaco("/tmp/cinder_arch_matrix_hsaco_XXXXXX");
	{
		std::ofstream f(hsaco.path, std::ios::binary | std::ios::trunc);
		const uint8_t elf[128] = {0x7Fu, 'E', 'L', 'F', 2u, 1u, 1u};
		f.write(reinterpret_cast<const char *>(elf), sizeof(elf));
	}
	g_dummy_hsaco = hsaco.path;

	test_archetype1_all_formats();
	test_archetype1_lora_4_quadrants();
	test_archetype2_and_negative_admission();
	test_archetype3_modernbert_and_inkling2();

	if (g_fails == 0) {
		std::printf("PASS: test_arch_format_matrix_hip_mock\n");
		return 0;
	}
	std::fprintf(stderr, "FAIL: test_arch_format_matrix_hip_mock (%d failures)\n", g_fails);
	return 1;
}
