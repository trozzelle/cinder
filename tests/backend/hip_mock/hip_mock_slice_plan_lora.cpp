#include "backend/hip_mock/hip_mock_suites.h"
#include "backend/hip_mock/hip_mock_slice_plan_helpers.h"
#include "core/model_config.h"
#include "formats/gguf.h"
#include "formats/lora.h"

#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace cinder::hip_mock_test
{
namespace
{

LoraTensor make_lora(const std::string &canon, uint32_t in_d, uint32_t out_d, uint32_t rank,
                     float scale)
{
	LoraTensor t;
	t.key = lora_slot_key_from_canonical(canon);
	t.canonical_name = canon;
	t.in_dim = in_d;
	t.out_dim = out_d;
	t.rank = rank;
	t.base_scale = scale;
	t.a_f16.assign(static_cast<size_t>(rank) * in_d, 0x3C00u);
	t.b_f16.assign(static_cast<size_t>(out_d) * rank, 0x3800u);
	return t;
}

void register_lora_and_split_sigs(void *dl)
{
	auto set_sig = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(dl, "mock_hip_set_signature"));
	CHECK(set_sig != nullptr);
	CHECK(set_sig("lora_project_a_f16", "pppuiu") == 0);
	CHECK(set_sig("lora_project_b_add_f16", "pppuuuuuf") == 0);
	CHECK(set_sig("split_pair_rows", "pppuuu") == 0);
	CHECK(set_sig("split_qkv_rows", "ppppuuu") == 0);
}

} /* namespace */

void test_hip_lora_4quadrant_regressions(const std::string &mock_lib, const std::string &hsaco,
                                         mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *dl = dlopen(mock_lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(dl != nullptr);
	register_lora_and_split_sigs(dl);

	/* A. Split LinearAttention base + Fused adapters (AttnQkvz, SsmBa, FfnGateUp) */
	{
		TempFile tf;
		write_qwen35_fused_capable_gguf(tf, 32u, 4u, 8u, 2u, 8u, true);
		GgufFile gguf;
		ModelConfig cfg;
		CHECK(gguf.open(tf.path) == 0);
		CHECK(gguf.parse_model_config(cfg) == 0);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib, hsaco);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
			CHECK(hip->alloc_state_paged(KvPoolConfig{16u, 1u, 16u}) == 0);

			LoraAdapter ad;
			ad.tensors.push_back(
				make_lora("blk.0.attn_qkvz.weight", 32u, 96u, 4u, 1.0f));
			ad.tensors.push_back(make_lora("blk.0.ssm_ba.weight", 32u, 8u, 4u, 1.0f));
			ad.tensors.push_back(
				make_lora("blk.0.ffn_gate_up.weight", 32u, 128u, 4u, 1.0f));
			std::string err;
			CHECK(hip->lora_capability()->load_lora_adapter(1u, ad, &err) == 0);
			const ActiveLoraBinding b{1u, 1.0f};
			CHECK(hip->lora_capability()->set_active_loras(&b, 1u) == 0);

			const int32_t tok = 1;
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			get_state()->launch_log_count = 0;
			CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 1u) == 0);

			int lora_a = 0, lora_b = 0;
			for (int i = 0; i < get_state()->launch_log_count; i++) {
				if (std::strcmp(get_state()->launch_log[i].name,
				                "lora_project_a_f16") == 0)
					lora_a++;
				if (std::strcmp(get_state()->launch_log[i].name,
				                "lora_project_b_add_f16") == 0)
					lora_b++;
			}
			CHECK(lora_a == 6);
			CHECK(lora_b == 6);
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* B. Fused LinearAttention base (FITQ rot_out=64 fallback) + both fused & split adapters */
	{
		TempFile tf;
		write_qwen35_fused_capable_gguf(tf, 64u, 32u, 1u, 2u, 16u, false);
		GgufFile gguf;
		ModelConfig cfg;
		CHECK(gguf.open(tf.path) == 0);
		CHECK(gguf.parse_model_config(cfg) == 0);

		OverlayStore ov(gguf);
		ov.put(make_fitq_packed_overlay("blk.0.attn_qkvz.weight", 64u, 128u, 6u));
		ov.put(make_fitq_packed_overlay("blk.0.ssm_ba.weight", 64u, 64u, 6u));

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib, hsaco);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(ov, cfg, 0u, cfg.n_layers, true, true) == 0);
			CHECK(hip->alloc_state_paged(KvPoolConfig{16u, 1u, 16u}) == 0);

			LoraAdapter split_ad;
			split_ad.tensors.push_back(
				make_lora("blk.0.attn_qkv.weight", 64u, 96u, 4u, 1.0f));
			split_ad.tensors.push_back(
				make_lora("blk.0.attn_gate.weight", 64u, 32u, 4u, 1.0f));
			split_ad.tensors.push_back(
				make_lora("blk.0.ssm_beta.weight", 64u, 32u, 4u, 1.0f));
			split_ad.tensors.push_back(
				make_lora("blk.0.ssm_alpha.weight", 64u, 32u, 4u, 1.0f));

			LoraAdapter fused_ad;
			fused_ad.tensors.push_back(
				make_lora("blk.0.attn_qkvz.weight", 64u, 128u, 4u, 0.5f));
			fused_ad.tensors.push_back(
				make_lora("blk.0.ssm_ba.weight", 64u, 64u, 4u, 0.5f));

			std::string err;
			CHECK(hip->lora_capability()->load_lora_adapter(1u, split_ad, &err) == 0);
			CHECK(hip->lora_capability()->load_lora_adapter(2u, fused_ad, &err) == 0);
			const ActiveLoraBinding bindings[2] = {{1u, 1.0f}, {2u, 1.0f}};
			CHECK(hip->lora_capability()->set_active_loras(bindings, 2u) == 0);

			const int32_t tok = 1;
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			get_state()->launch_log_count = 0;
			CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 1u) == 0);

			std::vector<uint64_t> offsets;
			for (int i = 0; i < get_state()->launch_log_count; i++) {
				if (std::strcmp(get_state()->launch_log[i].name,
				                "lora_project_b_add_f16") == 0) {
					offsets.push_back(get_state()->launch_log[i].args[6]);
				}
			}
			CHECK(offsets.size() == 6u);
			CHECK(offsets[0] == 0u && offsets[1] == 96u && offsets[2] == 0u);
			CHECK(offsets[3] == 0u && offsets[4] == 32u && offsets[5] == 0u);
		}
		CHECK(get_state()->active_allocs == 0);
	}
	dlclose(dl);
}

} /* namespace cinder::hip_mock_test */
