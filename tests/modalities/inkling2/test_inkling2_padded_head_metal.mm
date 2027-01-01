/*
 * Cinder: tests/modalities/inkling2/test_inkling2_padded_head_metal.mm
 *
 * Metal vs CPU parity tests for Inkling 2 padded lm_head (vocab_size = 131,
 * vocab_padded = 256, n_tokens = 3, last_token_only = false,
 * final_logit_softcap = 30.0f) across both final_norm_and_lm_head and
 * project_hidden_to_logits, covering GgmlBlock (Q8_0) and AwqGptq (AwqGemm).
 */
#import <Foundation/Foundation.h>

#include "backend/common/backend.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "harness/inkling2_synth.h"
#include "modalities/inkling2/inkling2_model.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

constexpr uint32_t kPaddedVocab = 131u;
constexpr uint32_t kPaddedVocabPad = 256u;
constexpr float kPaddedSoftcap = 30.0f;

struct TempFile {
	std::string path;
	TempFile()
	{
		char tmpl[] = "/tmp/cinder_ink2_padded_head_mtl_XXXXXX";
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

bool write_padded_gguf(const std::string &path, uint32_t seed)
{
	using namespace ink2_synth;
	Synth s(seed);
	GgufWriter w;
	const std::string a = "inkling2_loop.";
	w.str("general.architecture", "inkling2_loop");
	w.u32(a + "block_count", kLayers);
	w.u32(a + "context_length", 4096u);
	w.u32(a + "embedding_length", kD);
	w.u32(a + "feed_forward_length", kFf);
	w.u32_arr(a + "attention.head_count", std::vector<uint32_t>(kLayers, kH));
	w.u32_arr(a + "attention.head_count_kv", std::vector<uint32_t>(kLayers, kHkv));
	w.f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
	w.u32(a + "expert_count", kExperts);
	w.u32(a + "expert_used_count", kTopK);
	w.u32(a + "attention.key_length", kHd);
	w.u32(a + "attention.value_length", kHd);
	w.u32(a + "attention.key_length_swa", kHd);
	w.u32(a + "attention.value_length_swa", kHd);
	w.u32(a + "loop.count", kPasses);
	w.u32(a + "loop.start", kLoopStart);
	w.u32(a + "loop.end", kLoopEnd);
	w.u32(a + "loop.gate_rank", kRank);
	w.boolean(a + "loop.varying", false);
	w.u32(a + "vocab_size", kPaddedVocabPad);
	w.u32(a + "vocab_size_unpadded", kPaddedVocab);
	w.u32(a + "expert_feed_forward_length", kFf);
	w.u32(a + "rope.dimension_count", 0u);
	w.u32(a + "attention.sliding_window", kWindow);
	std::vector<bool> pattern;
	for (uint32_t l = 0u; l < kLayers; l++)
		pattern.push_back(is_swa_layer(l));
	w.bool_arr(a + "attention.sliding_window_pattern", pattern);
	w.u32(a + "shortconv.l_cache", kConv);
	w.f32(a + "expert_weights_scale", 8.0f);
	w.f32(a + "activation.situ_beta", 4.0f);
	w.f32(a + "activation.situ_linear_beta", 25.0f);
	w.u32(a + "attn_res.block_size", kBlock);
	w.f32(a + "final_logit_softcapping", kPaddedSoftcap);
	w.u32(a + "attention.relative_length", kRel);
	w.u32(a + "attention.relative_extent", kExtent);
	w.f32(a + "attention.qk_clip", kQkClip);
	w.f32(a + "attention.relative_clip", kRelClip);
	w.u32(a + "attention.log_scale_floor", kLogFloor);
	w.f32(a + "attention.log_scale_alpha", kAlpha);
	w.str("tokenizer.ggml.model", "gpt2");
	w.str("tokenizer.ggml.pre", "inkling2");
	std::vector<std::string> vocab;
	for (uint32_t i = 0u; i < kPaddedVocab; i++)
		vocab.push_back("t" + std::to_string(i));
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32("tokenizer.ggml.eos_token_id", kPaddedVocab - 1u);

	const uint32_t qd = kH * kHd, kvd = kHkv * kHd;
	w.tensor("token_embd.weight", {kD, kPaddedVocabPad}, kTypeQ8_0,
	         s.q8_0(kD * kPaddedVocabPad, 0.01f));
	w.tensor("token_embd_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output.weight", {kD, kPaddedVocabPad}, kTypeQ8_0,
	         s.q8_0(kD * kPaddedVocabPad, 0.02f));
	w.tensor("output_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
	for (uint32_t l = 0u; l < kLayers; l++) {
		const std::string b = "blk." + std::to_string(l) + ".";
		const bool swa = is_swa_layer(l);
		const uint32_t ext = swa ? kWindow : kExtent;
		w.tensor(b + "attn_q.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_k.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_v.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_output.weight", {qd, kD}, kTypeQ8_0, s.q8_0(qd * kD, 0.003f));
		w.tensor(b + "attn_gate.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_rel.weight", {kD, kH * kRel}, kTypeQ8_0,
		         s.q8_0(kD * kH * kRel, 0.003f));
		w.tensor(b + "attn_sink_proj.weight", {kD, kH}, kTypeBf16, s.bf16(kD * kH, 0.2f));
		w.tensor(b + "attn_q_clip.weight", {kHd, kH}, kTypeF32,
		         s.f32(kHd * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_clip.weight", {kRel, kH}, kTypeF32,
		         s.f32(kRel * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_bias.weight", {kRel, ext}, kTypeF32,
		         s.f32(kRel * ext, 0.8f));
		w.tensor(b + "attn_k_conv.weight", {kConv, kvd}, kTypeF32,
		         s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_v_conv.weight", {kConv, kvd}, kTypeF32,
		         s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_post_conv.weight", {kConv, kD}, kTypeF32,
		         s.f32(kConv * kD, 0.5f));
		w.tensor(b + "ffn_post_conv.weight", {kConv, kD}, kTypeF32,
		         s.f32(kConv * kD, 0.5f));
		if (swa) {
			w.tensor(b + "attn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		} else {
			w.tensor(b + "attn_q_inp_norm.weight", {kD}, kTypeF32,
			         s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_inp_norm.weight", {kD}, kTypeF32,
			         s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_v_inp_norm.weight", {kD}, kTypeF32,
			         s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16,
			         s.bf16(kD * kConv * kHkv, 0.1f));
			w.tensor(b + "attn_v_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16,
			         s.bf16(kD * kConv * kHkv, 0.1f));
		}
		if (l > 0u) {
			const uint32_t nq = swa ? 1u : 3u;
			w.tensor(b + "attn_res_query.weight", {kD, nq}, kTypeF32,
			         s.f32(kD * nq, 0.5f));
		}
		w.tensor(b + "ffn_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
		w.tensor(b + "ffn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		w.tensor(b + "ffn_gate_inp.weight", {kD, kExperts}, kTypeF32,
		         s.f32(kD * kExperts, 0.3f));
		w.tensor(b + "exp_probs_b.bias", {kExperts}, kTypeF32, s.f32(kExperts, 0.2f));
		w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts}, kTypeQ8_0,
		         s.q8_0(static_cast<size_t>(kD) * 2u * kFf * kExperts, 0.002f));
		w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeQ8_0,
		         s.q8_0(static_cast<size_t>(kFf) * kD * kExperts, 0.002f));
		w.tensor(b + "ffn_gate_up_exps.scale", {kExperts}, kTypeF32,
		         s.f32(kExperts, 0.3f, 1.0f));
		w.tensor(b + "ffn_down_exps.scale", {kExperts}, kTypeF32,
		         s.f32(kExperts, 0.3f, 1.0f));
		if (l >= kLoopStart && l < kLoopEnd) {
			w.tensor(b + "loop_msg_query.weight", {kD, 4u}, kTypeF32,
			         s.f32(kD * 4u, 0.5f));
			for (const char *c : {"q", "k", "v", "ffn"}) {
				const std::string cb = b + "loop_" + c + "_ctrl_";
				w.tensor(cb + "down.weight", {2u * kD, kRank}, kTypeF32,
				         s.f32(2u * kD * kRank, 0.2f));
				w.tensor(cb + "gain.weight", {kRank, kD}, kTypeF32,
				         s.f32(kRank * kD, 0.3f));
				w.tensor(cb + "forget.weight", {kRank, kD}, kTypeF32,
				         s.f32(kRank * kD, 0.3f));
			}
		}
	}
	return w.write(path);
}

class AwqLmHeadStore final : public ModelStore
{
public:
	AwqLmHeadStore(std::unique_ptr<ModelStore> inner, uint32_t seed) : inner_(std::move(inner))
	{
		const uint32_t K = ink2_synth::kD;
		const uint32_t R = kPaddedVocabPad;
		const uint32_t gs = 64u;
		const uint32_t r_pack = R / 8u;
		const uint32_t ng = K / gs;

		std::mt19937 rng(seed);
		std::uniform_int_distribution<uint32_t> u32d(0u, 0xFFFFFFFFu);
		std::uniform_real_distribution<float> f32d(0.01f, 0.08f);

		qweight_.resize(static_cast<size_t>(K) * r_pack * 4u);
		for (size_t i = 0u; i < qweight_.size(); i += 4u) {
			const uint32_t v = u32d(rng);
			std::memcpy(qweight_.data() + i, &v, 4u);
		}
		scales_.resize(static_cast<size_t>(ng) * R * 2u);
		for (size_t i = 0u; i < static_cast<size_t>(ng) * R; i++) {
			const uint16_t h = f32_to_f16(f32d(rng));
			std::memcpy(scales_.data() + i * 2u, &h, 2u);
		}

		lm_tv_.name = "output.weight";
		lm_tv_.format = WeightFormat::AwqGptq;
		lm_tv_.type = GgmlType::Unknown;
		lm_tv_.ndims = 2u;
		lm_tv_.dims[0] = K;
		lm_tv_.dims[1] = R;
		lm_tv_.dims[2] = 1u;
		lm_tv_.dims[3] = 1u;
		lm_tv_.data = qweight_.data();
		lm_tv_.nbytes = qweight_.size();

		WeightBundle &wb = lm_tv_.bundle;
		wb.format = WeightFormat::AwqGptq;
		wb.ggml_type = GgmlType::Unknown;
		wb.n_planes = 2u;
		wb.bits = 4u;
		wb.group_size = gs;
		wb.materialized = true;
		wb.format_flags = kAwqGptqKindAwqGemm;
		wb.format_meta[0] = R;
		wb.format_meta[1] = 0u;
		wb.planes[0].data = qweight_.data();
		wb.planes[0].nbytes = qweight_.size();
		wb.planes[0].dtype = PlaneDtype::I32;
		wb.planes[0].layout = PlaneLayout::OpaqueBlob;
		wb.planes[0].tile_r = 1u;
		wb.planes[0].tile_k = 1u;
		wb.planes[1].data = scales_.data();
		wb.planes[1].nbytes = scales_.size();
		wb.planes[1].dtype = PlaneDtype::F16;
		wb.planes[1].layout = PlaneLayout::OpaqueBlob;
		wb.planes[1].tile_r = 1u;
		wb.planes[1].tile_k = 1u;
	}

	bool is_open() const override
	{
		return inner_->is_open();
	}
	size_t file_size() const override
	{
		return inner_->file_size();
	}
	size_t shard_count() const override
	{
		return inner_->shard_count();
	}
	const TensorView *find_tensor(const std::string &name) const override
	{
		if (name == lm_tv_.name)
			return &lm_tv_;
		return inner_->find_tensor(name);
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override
	{
		inner_->for_each_tensor([&](const std::string &n, const TensorView &tv) {
			fn(n, n == lm_tv_.name ? lm_tv_ : tv);
		});
	}
	int parse_model_config(ModelConfig &out, std::string *err) const override
	{
		return inner_->parse_model_config(out, err);
	}
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
	                       const uint8_t **out_ptr, size_t *out_nbytes,
	                       std::string *err) const override
	{
		if (tv.name == lm_tv_.name)
			return -ENOTSUP;
		return inner_->materialize_tensor(tv, scratch, out_ptr, out_nbytes, err);
	}
	int materialize_bundle(const TensorView &tv,
	                       std::vector<std::vector<uint8_t>> &plane_scratch, WeightBundle &out,
	                       std::string *err) const override
	{
		if (tv.name == lm_tv_.name) {
			plane_scratch.clear();
			out = lm_tv_.bundle;
			return 0;
		}
		return inner_->materialize_bundle(tv, plane_scratch, out, err);
	}

private:
	std::unique_ptr<ModelStore> inner_;
	std::vector<uint8_t> qweight_;
	std::vector<uint8_t> scales_;
	TensorView lm_tv_{};
};

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b, size_t n)
{
	float m = 0.0f;
	for (size_t i = 0u; i < n; i++) {
		const float e = std::fabs(a[i] - b[i]);
		m = std::isfinite(e) ? std::max(m, e) : INFINITY;
	}
	return m;
}

void verify_padded_head_parity(const ModelStore &store, const ModelConfig &cfg, MatmulPath gpu_path,
                               const char *label)
{
	auto cpu = create_inkling2_cpu_backend();
	auto gpu = create_inkling2_metal_backend(nullptr);
	CHECK(cpu != nullptr && gpu != nullptr, "create CPU and Metal Inkling2 backends");
	CHECK(gpu->set_matmul_path(gpu_path) == 0, "set_matmul_path");

	CHECK(cpu->load_model(store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load_model");
	CHECK(gpu->load_model(store, cfg, 0u, cfg.n_layers, true, true) == 0, "gpu load_model");

	KvPoolConfig kv{};
	kv.max_seq_len = 16u;
	kv.max_slots = 1u;
	CHECK(cpu->alloc_state_paged(kv) == 0, "cpu alloc_state_paged");
	CHECK(gpu->alloc_state_paged(kv) == 0, "gpu alloc_state_paged");

	const uint32_t n_tokens = 3u;
	const int32_t toks[3] = {2, 41, 130};
	CHECK(cpu->embed_tokens(toks, n_tokens) == 0, "cpu embed_tokens");
	CHECK(gpu->embed_tokens(toks, n_tokens) == 0, "gpu embed_tokens");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, n_tokens) == 0,
	      "cpu run_layer_range_slot");
	CHECK(gpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, n_tokens) == 0,
	      "gpu run_layer_range_slot");

	const size_t n_logits = static_cast<size_t>(n_tokens) * kPaddedVocab;
	std::vector<float> cpu_logits(n_logits, 0.0f);
	std::vector<float> gpu_logits(static_cast<size_t>(n_tokens) * kPaddedVocabPad, -123.0f);
	CHECK(cpu->final_norm_and_lm_head(n_tokens, false, cpu_logits.data()) == 0,
	      "cpu final_norm_and_lm_head");
	CHECK(gpu->final_norm_and_lm_head(n_tokens, false, gpu_logits.data()) == 0,
	      "gpu final_norm_and_lm_head");

	for (size_t i = n_logits; i < gpu_logits.size(); i++)
		CHECK(gpu_logits[i] == -123.0f, "final_norm_and_lm_head must not overrun output");
	const float diff_head = max_abs_diff(cpu_logits, gpu_logits, n_logits);
	if (diff_head > 1e-2f) {
		std::fprintf(stderr, "[FAIL] %s final_norm_and_lm_head diff=%.6f\n", label,
		             diff_head);
		g_fails++;
		return;
	}

	/* Verify project_hidden_to_logits() across all 3 tokens with identical hidden inputs. */
	ScopeCapability *cpu_sc = cpu->scope_capability();
	ScopeCapability *gpu_sc = gpu->scope_capability();
	CHECK(cpu_sc != nullptr && gpu_sc != nullptr, "scope_capability");
	std::vector<float> hidden(static_cast<size_t>(n_tokens) * ink2_synth::kD, 0.0f);
	CHECK(cpu->extract_last_hidden(n_tokens, hidden.data()) == 0, "cpu extract_last_hidden");
	std::vector<float> cpu_proj(n_logits, 0.0f);
	std::vector<float> gpu_proj(static_cast<size_t>(n_tokens) * kPaddedVocabPad, -456.0f);
	CHECK(cpu_sc->project_hidden_to_logits(hidden.data(), n_tokens, cpu_proj.data()) == 0,
	      "cpu project_hidden_to_logits");
	CHECK(gpu_sc->project_hidden_to_logits(hidden.data(), n_tokens, gpu_proj.data()) == 0,
	      "gpu project_hidden_to_logits");

	for (size_t i = n_logits; i < gpu_proj.size(); i++)
		CHECK(gpu_proj[i] == -456.0f, "project_hidden_to_logits must not overrun output");
	const float diff_proj = max_abs_diff(cpu_proj, gpu_proj, n_logits);
	if (diff_proj > 1e-2f) {
		std::fprintf(stderr, "[FAIL] %s project_hidden_to_logits diff=%.6f\n", label,
		             diff_proj);
		g_fails++;
		return;
	}
	std::printf("  [PASS] %s: head diff=%.6f proj diff=%.6f\n", label, diff_head, diff_proj);
}

} /* namespace */

int main()
{
	@autoreleasepool {
		TempFile gguf;
		if (gguf.path.empty() || !write_padded_gguf(gguf.path, 77u)) {
			std::fprintf(stderr, "failed to write padded gguf\n");
			return 2;
		}
		std::unique_ptr<ModelStore> base;
		std::string err;
		if (open_model_store(gguf.path, base, &err) != 0) {
			std::fprintf(stderr, "open_model_store failed: %s\n", err.c_str());
			return 2;
		}
		ModelConfig cfg{};
		if (base->parse_model_config(cfg, &err) != 0) {
			std::fprintf(stderr, "parse_model_config failed: %s\n", err.c_str());
			return 2;
		}

		verify_padded_head_parity(*base, cfg, MatmulPath::Scalar,
		                          "Q8_0 padded lm_head (Scalar)");
		verify_padded_head_parity(*base, cfg, MatmulPath::Auto,
		                          "Q8_0 padded lm_head (Auto)");

		AwqLmHeadStore awq_store(std::move(base), 99u);
		verify_padded_head_parity(awq_store, cfg, MatmulPath::Scalar,
		                          "AwqGptq padded lm_head (Scalar)");
	}
	if (g_fails > 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
		return 1;
	}
	std::printf("ALL PASS\n");
	return 0;
}
