/*
 * Cinder: tests/modalities/inkling2/test_inkling2_padded_head.cpp
 *
 * Regression tests for:
 *   1. Inkling 2 CPU expert-slice error propagation (no silent expert skipping).
 *   2. Inkling 2 HIP padded lm_head (vocab_size = 131, vocab_padded = 256,
 *      n_tokens = 3, last_token_only = false, final_logit_softcap = 30.0f) across
 *      both final_norm_and_lm_head and project_hidden_to_logits.
 *   3. Inkling 2 HIP load-time SiTU kernel admission (-ENOTSUP at load_model()
 *      for formats lacking launch_moe_gate_up_situ).
 */

#include "backend/common/backend.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "harness/inkling2_synth.h"
#include "harness/mock_hip.h"
#include "modalities/inkling2/inkling2_model.h"
#include "quant/quant_fitq.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace
{

int g_failures = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

#define CHECK_EQ(actual, expected)                                                                 \
	do {                                                                                       \
		const long long a_ = static_cast<long long>(actual);                               \
		const long long e_ = static_cast<long long>(expected);                             \
		if (a_ != e_) {                                                                    \
			std::fprintf(stderr,                                                       \
			             "FAIL %s:%d: %s == %s (actual %lld, expected %lld)\n",        \
			             __FILE__, __LINE__, #actual, #expected, a_, e_);              \
			g_failures++;                                                              \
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
		char tmpl[] = "/tmp/cinder_ink2_padded_head_XXXXXX";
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

struct MockHip {
	void *dl = nullptr;
	mock_hip_state *(*get_state)() = nullptr;
	void (*reset_state)() = nullptr;
	int (*set_signature)(const char *, const char *) = nullptr;
};

MockHip g_mock;

mock_hip_state *st()
{
	return g_mock.get_state();
}

struct KernelSig {
	const char *name;
	const char *sig;
};

const KernelSig kSigs[] = {
	{"ink2_rmsnorm", "pppuuf"},
	{"ink2_mix", "pQuppppQuuuff"},
	{"ink2_copy_bank", "ppQuu"},
	{"ink2_ctrl_concat", "pppuuf"},
	{"ink2_ctrl_apply", "pppppu"},
	{"ink2_conv", "pppppuuuu"},
	{"ink2_qkrv_prep", "ppppppppuuuuuuuuuuuffff"},
	{"ink2_qkrv_kv_commit", "pppppppppuuuuuuuuuuuuuffff"},
	{"ink2_attention", "pppppppppppuuuuuuuuuuuuuu"},
	{"ink2_kv_commit", "pppppuuuuuuuu"},
	{"ink2_residual_merge", "ppuu"},
	{"ink2_router", "pppppuuuf"},
	{"ink2_softcap", "pQf"},
	{"ink2_qkrv_kv_commit_ind", "ppppppppppuuuuuuuuuuuuffff"},
	{"ink2_attention_ind", "ppppppppppuuuuuuuuuuuu"},
	{"moe_group_tokens", "ppppppuuuu"},
	{"moe_gather_sorted_x", "ppppuu"},
	{"moe_ungroup_weighted_reduce", "ppppuuu"},
	{"pack_fp32_to_fp16", "ppQu"},
	{"unpack_fp16_to_fp32", "ppQu"},
	{"add_fp16_to_fp32", "ppQu"},
	{"add_residual", "ppu"},
	{"embed_lookup", "pppuuuui"},
};

void register_signatures()
{
	for (const auto &s : kSigs)
		g_mock.set_signature(s.name, s.sig);
	const char *tags[] = {"f32", "f16", "bf16", "q8_0", "nvfp4"};
	for (const char *tag : tags) {
		g_mock.set_signature((std::string("matmul_") + tag).c_str(), "ppppuuuuu");
		g_mock.set_signature((std::string("matmul_") + tag + "_wmma").c_str(), "ppppuuuuu");
		g_mock.set_signature((std::string("moe_gate_up_situ_") + tag).c_str(),
		                     "pppppuuuuuuuQQff");
		g_mock.set_signature((std::string("moe_down_weighted_reduce_") + tag).c_str(),
		                     "pppppuuuuuuuQ");
	}
}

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
	         s.q8_0(kD * kPaddedVocabPad, 0.004f));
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
		         s.f32(kExperts, 0.0f, 1.0f));
		w.tensor(b + "ffn_down_exps.scale", {kExperts}, kTypeF32,
		         s.f32(kExperts, 0.0f, 1.0f));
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

class UnmaterializedExpertStore final : public ModelStore
{
public:
	explicit UnmaterializedExpertStore(std::unique_ptr<ModelStore> inner)
	    : inner_(std::move(inner))
	{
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
		return inner_->find_tensor(name);
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override
	{
		inner_->for_each_tensor(fn);
	}
	int parse_model_config(ModelConfig &out, std::string *err) const override
	{
		return inner_->parse_model_config(out, err);
	}
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
	                       const uint8_t **out_ptr, size_t *out_nbytes,
	                       std::string *err) const override
	{
		return inner_->materialize_tensor(tv, scratch, out_ptr, out_nbytes, err);
	}
	int materialize_bundle(const TensorView &tv,
	                       std::vector<std::vector<uint8_t>> &plane_scratch, WeightBundle &out,
	                       std::string *err) const override
	{
		const int rc = inner_->materialize_bundle(tv, plane_scratch, out, err);
		if (rc == 0 && tv.name == "blk.0.ffn_gate_up_exps.weight") {
			/* Passes ggml_validate_expert() at load_model(), fails ggml_slice_expert(). */
			out.materialized = false;
		}
		return rc;
	}

private:
	std::unique_ptr<ModelStore> inner_;
};

class FitqExpertStore final : public ModelStore
{
public:
	explicit FitqExpertStore(std::unique_ptr<ModelStore> inner) : inner_(std::move(inner))
	{
		const FitqCodeSpec *t4 = fitq_code_spec(FitqCode::T4);
		const uint32_t K = ink2_synth::kD;
		const uint32_t R = 2u * ink2_synth::kFf;
		const uint32_t E = ink2_synth::kExperts;
		const uint32_t k_tiles = K / kFitqTileDim;
		const uint32_t r_tiles = R / kFitqTileDim;
		const uint32_t row_bytes = k_tiles * t4->W * 4u;
		const size_t p0_exp = static_cast<size_t>(r_tiles) * row_bytes;
		const size_t p1_exp = static_cast<size_t>(R) * 2u;

		p0_.assign(E * p0_exp, 0u);
		p1_.assign(E * p1_exp, 0u);

		gu_tv_.name = "blk.0.ffn_gate_up_exps.weight";
		gu_tv_.format = WeightFormat::Fitq;
		gu_tv_.type = GgmlType::Unknown;
		gu_tv_.ndims = 3u;
		gu_tv_.dims[0] = K;
		gu_tv_.dims[1] = R;
		gu_tv_.dims[2] = E;
		gu_tv_.dims[3] = 1u;
		gu_tv_.data = p0_.data();
		gu_tv_.nbytes = p0_.size();

		WeightBundle &wb = gu_tv_.bundle;
		wb.format = WeightFormat::Fitq;
		wb.ggml_type = GgmlType::Unknown;
		wb.n_planes = 2u;
		wb.bits = 4u;
		wb.materialized = true;
		wb.format_flags =
			fitq_pack_flags(FitqKind::Packed, FitqCode::T4, 0u, 0u, false, false);
		wb.format_meta[0] = fitq_pack_meta0(0x3D800000u, t4->W);
		wb.planes[0].data = p0_.data();
		wb.planes[0].dtype = PlaneDtype::U32;
		wb.planes[0].layout = PlaneLayout::Tiled2D;
		wb.planes[0].tile_r = kFitqTileDim;
		wb.planes[0].tile_k = kFitqTileDim;
		wb.planes[0].row_bytes = row_bytes;
		wb.planes[0].nbytes = p0_.size();
		wb.planes[0].expert_stride = p0_exp;
		wb.planes[1].data = p1_.data();
		wb.planes[1].dtype = PlaneDtype::F16;
		wb.planes[1].layout = PlaneLayout::OutputVec;
		wb.planes[1].row_bytes = 2u;
		wb.planes[1].nbytes = p1_.size();
		wb.planes[1].expert_stride = p1_exp;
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
		if (name == gu_tv_.name)
			return &gu_tv_;
		return inner_->find_tensor(name);
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override
	{
		inner_->for_each_tensor([&](const std::string &n, const TensorView &tv) {
			fn(n, n == gu_tv_.name ? gu_tv_ : tv);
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
		if (tv.name == gu_tv_.name)
			return -ENOTSUP;
		return inner_->materialize_tensor(tv, scratch, out_ptr, out_nbytes, err);
	}
	int materialize_bundle(const TensorView &tv,
	                       std::vector<std::vector<uint8_t>> &plane_scratch, WeightBundle &out,
	                       std::string *err) const override
	{
		if (tv.name == gu_tv_.name) {
			plane_scratch.clear();
			out = gu_tv_.bundle;
			return 0;
		}
		return inner_->materialize_bundle(tv, plane_scratch, out, err);
	}

private:
	std::unique_ptr<ModelStore> inner_;
	std::vector<uint8_t> p0_;
	std::vector<uint8_t> p1_;
	TensorView gu_tv_{};
};

void test_cpu_expert_slice_error_propagates(const std::string &gguf_path)
{
	std::unique_ptr<ModelStore> base;
	std::string err;
	CHECK_EQ(open_model_store(gguf_path, base, &err), 0);
	ModelConfig cfg{};
	CHECK_EQ(base->parse_model_config(cfg, &err), 0);

	UnmaterializedExpertStore store(std::move(base));
	auto cpu = create_inkling2_cpu_backend();
	CHECK(cpu != nullptr);
	CHECK_EQ(cpu->load_model(store, cfg, 0u, cfg.n_layers, true, true), 0);

	KvPoolConfig kv{};
	kv.max_seq_len = 16u;
	kv.max_slots = 1u;
	CHECK_EQ(cpu->alloc_state_paged(kv), 0);

	const int32_t tok = 5;
	CHECK_EQ(cpu->embed_tokens(&tok, 1u), 0);
	CHECK_EQ(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u), -EINVAL);
	std::printf("  [PASS] CPU expert slice failure propagates -EINVAL instead of continuing\n");
}

void test_hip_padded_head_multi_token(const std::string &gguf_path, const std::string &mock_lib,
                                      const std::string &hsaco_path)
{
	g_mock.reset_state();
	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK_EQ(open_model_store(gguf_path, store, &err), 0);
	ModelConfig cfg{};
	CHECK_EQ(store->parse_model_config(cfg, &err), 0);
	CHECK_EQ(cfg.vocab_size, kPaddedVocab);
	CHECK_EQ(cfg.inkling2.vocab_padded, kPaddedVocabPad);
	CHECK_EQ(cfg.inkling2.final_logit_softcap, kPaddedSoftcap);

	auto be = create_inkling2_hip_backend(mock_lib, hsaco_path);
	CHECK(be != nullptr);
	CHECK_EQ(be->load_model(*store, cfg, 0u, cfg.n_layers, true, true), 0);
	KvPoolConfig kv{};
	kv.max_seq_len = 16u;
	kv.max_slots = 1u;
	CHECK_EQ(be->alloc_state_paged(kv), 0);
	CHECK_EQ(be->set_matmul_path(MatmulPath::Scalar), 0);

	const uint32_t n_tokens = 3u;
	const int32_t toks[3] = {1u, 17u, 130u};
	CHECK_EQ(be->embed_tokens(toks, n_tokens), 0);
	CHECK_EQ(be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, n_tokens), 0);

	st()->launch_log_count = 0;
	st()->copy_log_count = 0;
	std::vector<float> logits_buf(static_cast<size_t>(n_tokens) * kPaddedVocabPad, -123.0f);
	CHECK_EQ(be->final_norm_and_lm_head(n_tokens, false, logits_buf.data()), 0);

	/* Verify lm_head matmul uses physical R = vocab_padded (256), not 131. */
	const mock_hip_launch_record *last_mm = nullptr;
	const mock_hip_launch_record *last_sc = nullptr;
	for (int i = 0; i < st()->launch_log_count; i++) {
		const auto &r = st()->launch_log[i];
		if (std::strcmp(r.name, "matmul_q8_0") == 0)
			last_mm = &r;
		if (std::strcmp(r.name, "ink2_softcap") == 0)
			last_sc = &r;
	}
	CHECK(last_mm != nullptr);
	CHECK_EQ(last_mm->args[5], ink2_synth::kD);
	CHECK_EQ(last_mm->args[6], kPaddedVocabPad);
	CHECK_EQ(last_mm->gx, (kPaddedVocabPad + 3u) / 4u);
	CHECK(last_sc != nullptr);
	CHECK_EQ(last_sc->args[1], static_cast<unsigned long long>(n_tokens) * kPaddedVocabPad);

	/* Verify single staged D2H copy of n_tokens * vocab_padded floats + no overrun past n_tokens * 131. */
	CHECK(st()->copy_log_count >= 1);
	const mock_hip_copy_record &d2h = st()->copy_log[st()->copy_log_count - 1];
	CHECK_EQ(d2h.kind, MOCK_HIP_COPY_D2H);
	CHECK_EQ(d2h.bytes, static_cast<size_t>(n_tokens) * kPaddedVocabPad * sizeof(float));
	CHECK(d2h.dst != logits_buf.data());
	for (size_t i = static_cast<size_t>(n_tokens) * kPaddedVocab; i < logits_buf.size(); i++)
		CHECK(logits_buf[i] == -123.0f);

	/* Also verify project_hidden_to_logits() with padded lm_head across 3 rows. */
	st()->launch_log_count = 0;
	st()->copy_log_count = 0;
	std::vector<float> hidden(static_cast<size_t>(n_tokens) * ink2_synth::kD, 0.25f);
	std::vector<float> proj_buf(static_cast<size_t>(n_tokens) * kPaddedVocabPad, -456.0f);
	ScopeCapability *sc = be->scope_capability();
	CHECK(sc != nullptr);
	CHECK_EQ(sc->project_hidden_to_logits(hidden.data(), n_tokens, proj_buf.data()), 0);

	last_mm = nullptr;
	last_sc = nullptr;
	for (int i = 0; i < st()->launch_log_count; i++) {
		const auto &r = st()->launch_log[i];
		if (std::strcmp(r.name, "matmul_q8_0") == 0)
			last_mm = &r;
		if (std::strcmp(r.name, "ink2_softcap") == 0)
			last_sc = &r;
	}
	CHECK(last_mm != nullptr);
	CHECK_EQ(last_mm->args[6], kPaddedVocabPad);
	CHECK(last_sc != nullptr);
	CHECK_EQ(last_sc->args[1], static_cast<unsigned long long>(n_tokens) * kPaddedVocabPad);
	CHECK(st()->copy_log_count >= 1);
	const mock_hip_copy_record &proj_d2h = st()->copy_log[st()->copy_log_count - 1];
	CHECK_EQ(proj_d2h.kind, MOCK_HIP_COPY_D2H);
	CHECK_EQ(proj_d2h.bytes, static_cast<size_t>(n_tokens) * kPaddedVocabPad * sizeof(float));
	CHECK(proj_d2h.dst != proj_buf.data());
	for (size_t i = static_cast<size_t>(n_tokens) * kPaddedVocab; i < proj_buf.size(); i++)
		CHECK(proj_buf[i] == -456.0f);

	be.reset();
	CHECK_EQ(st()->active_allocs, 0);
	std::printf("  [PASS] HIP padded lm_head (131 -> 256) on both head entry points\n");
}

class FitqEmbedStore final : public ModelStore
{
public:
	FitqEmbedStore(std::unique_ptr<ModelStore> inner, bool use_int8row)
	    : inner_(std::move(inner))
	{
		const TensorView *orig = inner_->find_tensor("token_embd.weight");
		const uint32_t K = orig ? static_cast<uint32_t>(orig->dims[0]) : ink2_synth::kD;
		const uint32_t R = orig ? static_cast<uint32_t>(orig->dims[1]) : kPaddedVocabPad;
		emb_tv_.name = "token_embd.weight";
		emb_tv_.format = WeightFormat::Fitq;
		emb_tv_.type = GgmlType::Unknown;
		emb_tv_.ndims = 2u;
		emb_tv_.dims[0] = K;
		emb_tv_.dims[1] = R;
		emb_tv_.dims[2] = 1u;
		emb_tv_.dims[3] = 1u;

		WeightBundle &wb = emb_tv_.bundle;
		wb.format = WeightFormat::Fitq;
		wb.ggml_type = GgmlType::Unknown;
		wb.n_planes = 2u;
		wb.materialized = true;
		p1_.assign(static_cast<size_t>(R) * 2u, 0u);
		const uint16_t one_f16 = 0x3C00u;
		for (uint32_t r = 0u; r < R; r++)
			std::memcpy(p1_.data() + static_cast<size_t>(r) * 2u, &one_f16, 2u);
		if (use_int8row) {
			p0_.assign(static_cast<size_t>(R) * K, 128u);
			wb.bits = 8u;
			wb.format_flags = fitq_pack_flags(FitqKind::Int8Row, FitqCode::None, 0u, 0u,
			                                  false, false);
			wb.format_meta[0] = fitq_pack_meta0(0x3F800000u, 0u);
			wb.planes[0] = {p0_.data(),
			                p0_.size(),
			                K,
			                0u,
			                PlaneDtype::U8,
			                PlaneLayout::RowMajor,
			                1u,
			                1u,
			                0u};
		} else {
			const FitqCodeSpec *t4 = fitq_code_spec(FitqCode::T4);
			const uint32_t row_bytes = (K / kFitqTileDim) * t4->W * 4u;
			p0_.assign(static_cast<size_t>(R / kFitqTileDim) * row_bytes, 0u);
			wb.bits = 4u;
			wb.format_flags = fitq_pack_flags(FitqKind::Packed, FitqCode::T4, 0u, 0u,
			                                  false, false);
			wb.format_meta[0] = fitq_pack_meta0(0x3D800000u, t4->W);
			wb.planes[0] = {p0_.data(),   p0_.size(),      row_bytes,
			                0u,           PlaneDtype::U32, PlaneLayout::Tiled2D,
			                kFitqTileDim, kFitqTileDim,    0u};
		}
		wb.planes[1] = {
			p1_.data(), p1_.size(), 2u, 0u, PlaneDtype::F16, PlaneLayout::OutputVec,
			1u,         1u,         0u};
		emb_tv_.data = p0_.data();
		emb_tv_.nbytes = p0_.size();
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
		return (name == "token_embd.weight") ? &emb_tv_ : inner_->find_tensor(name);
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override
	{
		inner_->for_each_tensor([&](const std::string &n, const TensorView &tv) {
			fn(n, n == "token_embd.weight" ? emb_tv_ : tv);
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
		if (tv.name == "token_embd.weight")
			return -ENOTSUP;
		return inner_->materialize_tensor(tv, scratch, out_ptr, out_nbytes, err);
	}
	int materialize_bundle(const TensorView &tv,
	                       std::vector<std::vector<uint8_t>> &plane_scratch, WeightBundle &out,
	                       std::string *err) const override
	{
		if (tv.name == "token_embd.weight") {
			plane_scratch.clear();
			out = emb_tv_.bundle;
			return 0;
		}
		return inner_->materialize_bundle(tv, plane_scratch, out, err);
	}

private:
	std::unique_ptr<ModelStore> inner_;
	std::vector<uint8_t> p0_;
	std::vector<uint8_t> p1_;
	TensorView emb_tv_{};
};

void test_hip_fitq_embed_admission(const std::string &gguf_path, const std::string &mock_lib,
                                   const std::string &hsaco_path)
{
	/* 1. Supported FitqKind::Int8Row token_embd must load cleanly (return 0). */
	{
		g_mock.reset_state();
		std::unique_ptr<ModelStore> base;
		std::string err;
		CHECK_EQ(open_model_store(gguf_path, base, &err), 0);
		ModelConfig cfg{};
		CHECK_EQ(base->parse_model_config(cfg, &err), 0);
		FitqEmbedStore store(std::move(base), /*use_int8row=*/true);
		auto be = create_inkling2_hip_backend(mock_lib, hsaco_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(store, cfg, 0u, cfg.n_layers, true, true), 0);
		be.reset();
		CHECK_EQ(st()->active_allocs, 0);
	}
	/* 2. Unsupported FitqKind::Packed token_embd must fail -ENOTSUP before prepare_format(). */
	{
		g_mock.reset_state();
		std::unique_ptr<ModelStore> base;
		std::string err;
		CHECK_EQ(open_model_store(gguf_path, base, &err), 0);
		ModelConfig cfg{};
		CHECK_EQ(base->parse_model_config(cfg, &err), 0);
		FitqEmbedStore store(std::move(base), /*use_int8row=*/false);
		auto be = create_inkling2_hip_backend(mock_lib, hsaco_path);
		CHECK(be != nullptr);
		const int baseline_allocs = st()->active_allocs;
		CHECK_EQ(be->load_model(store, cfg, 0u, cfg.n_layers, true, true), -ENOTSUP);
		CHECK_EQ(st()->active_allocs, baseline_allocs);
		be.reset();
		CHECK_EQ(st()->active_allocs, 0);
	}
	std::printf("  [PASS] HIP Inkling2 Fitq embed admission (Int8Row OK, Packed -ENOTSUP "
	            "zero-alloc)\n");
}

void test_hip_situ_admission_at_load(const std::string &gguf_path, const std::string &mock_lib,
                                     const std::string &hsaco_path)
{
	g_mock.reset_state();
	std::unique_ptr<ModelStore> base;
	std::string err;
	CHECK_EQ(open_model_store(gguf_path, base, &err), 0);
	ModelConfig cfg{};
	CHECK_EQ(base->parse_model_config(cfg, &err), 0);

	FitqExpertStore store(std::move(base));
	auto be = create_inkling2_hip_backend(mock_lib, hsaco_path);
	CHECK(be != nullptr);
	const int baseline_allocs = st()->active_allocs;
	CHECK_EQ(be->load_model(store, cfg, 0u, cfg.n_layers, true, true), -ENOTSUP);
	CHECK_EQ(st()->active_allocs, baseline_allocs);
	be.reset();
	CHECK_EQ(st()->active_allocs, 0);
	std::printf("  [PASS] HIP load_model rejects experts lacking launch_moe_gate_up_situ with "
	            "-ENOTSUP\n");
}

} /* namespace */

int main(int argc, char **argv)
{
	if (argc < 2) {
		std::fprintf(stderr, "usage: %s <path/to/libtest_mock_hip.dylib>\n", argv[0]);
		return 2;
	}
	void *dl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
	if (!dl) {
		std::fprintf(stderr, "dlopen(%s) failed: %s\n", argv[1], dlerror());
		return 2;
	}
	g_mock.dl = dl;
	g_mock.get_state = reinterpret_cast<mock_hip_state *(*)()>(dlsym(dl, "mock_hip_get_state"));
	g_mock.reset_state = reinterpret_cast<void (*)()>(dlsym(dl, "mock_hip_reset_state"));
	g_mock.set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(dl, "mock_hip_set_signature"));
	if (!g_mock.get_state || !g_mock.reset_state || !g_mock.set_signature) {
		std::fprintf(stderr, "missing mock_hip_* symbols\n");
		return 2;
	}
	register_signatures();

	TempFile gguf_file;
	TempFile hsaco_file;
	if (gguf_file.path.empty() || hsaco_file.path.empty() ||
	    !write_padded_gguf(gguf_file.path, 42u)) {
		std::fprintf(stderr, "failed to create temp test fixtures\n");
		return 2;
	}
	{
		std::ofstream hf(hsaco_file.path, std::ios::binary | std::ios::trunc);
		std::vector<char> elf(128, 0);
		elf[0] = 0x7F;
		elf[1] = 'E';
		elf[2] = 'L';
		elf[3] = 'F';
		hf.write(elf.data(), static_cast<std::streamsize>(elf.size()));
	}

	test_cpu_expert_slice_error_propagates(gguf_file.path);
	test_hip_padded_head_multi_token(gguf_file.path, argv[1], hsaco_file.path);
	test_hip_situ_admission_at_load(gguf_file.path, argv[1], hsaco_file.path);
	test_hip_fitq_embed_admission(gguf_file.path, argv[1], hsaco_file.path);

	if (g_failures > 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
		return 1;
	}
	std::printf("ALL PASS\n");
	return 0;
}
