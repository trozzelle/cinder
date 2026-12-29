/*
 * Cinder: tests/test_engine_parakeet_hip.cpp
 *
 * Mock-HIP (offline ASan/UBSan) and optional live-R9700 parity tests for
 * HipParakeetBackend (gated by CINDER_TEST_LIVE_HIP=1 when run without --mock):
 *   - Synthetic multi-layer FastConformer-TDT checkpoints (xscaling + blank_as_pad
 *     and use_bias + non-blank_as_pad variants)
 *   - Full init -> encode_mel -> debug_copy_encoder_hidden -> predict_step (SOS,
 *     tokens, blank_as_pad, ping-pong state) -> joint_step -> reset_decoder_state
 *     -> replay -> teardown lifecycle
 *   - Verification of all 10 parakeet_* kernel resolutions & launches, H2D/D2H
 *     transfers, scratch reuse, and zero device buffer / module leaks
 *   - Error rollback on injected hipMalloc / hipModuleGetFunction / hipMemcpyAsync /
 *     hipMemsetAsync / hipModuleLaunchKernel / hipEventSynchronize failures
 *   - Invalid argument rejections (-EINVAL)
 *   - Live R9700 HIP-vs-CPU parity (max_abs < 5e-3 + exact argmax) when
 *     CINDER_TEST_LIVE_HIP=1 and an R9700 is attached
 */

#include "mock_hip.h"
#include "model_store.h"
#include "parakeet_backend.h"
#include "parakeet_config.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace cinder;

static int g_failures = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

#define REQUIRE(cond)                                                                              \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

#define CHECK_EQ(a, b)                                                                             \
	do {                                                                                       \
		const long long a_ = static_cast<long long>(a);                                    \
		const long long b_ = static_cast<long long>(b);                                    \
		if (a_ != b_) {                                                                    \
			std::fprintf(stderr, "FAIL %s:%d: %s == %s (%lld vs %lld)\n", __FILE__,    \
			             __LINE__, #a, #b, a_, b_);                                    \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

namespace
{

class SyntheticParakeetStore final : public ModelStore
{
public:
	ModelConfig model_cfg{};

	void add_f32(const std::string &name, const std::vector<uint64_t> &dims,
	             std::vector<float> vals)
	{
		Entry e;
		e.bytes.resize(vals.size() * sizeof(float));
		if (!vals.empty())
			std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
		e.tv.name = name;
		e.tv.type = GgmlType::F32;
		e.tv.ndims = static_cast<uint32_t>(dims.size());
		for (size_t i = 0u; i < dims.size() && i < 4u; ++i)
			e.tv.dims[i] = dims[i];
		e.tv.nbytes = e.bytes.size();
		entries_[name] = std::move(e);
		entries_[name].tv.data = entries_[name].bytes.data();
	}

	bool is_open() const override
	{
		return true;
	}
	size_t file_size() const override
	{
		return 1024u;
	}
	size_t shard_count() const override
	{
		return 1u;
	}

	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = entries_.find(name);
		return (it != entries_.end()) ? &it->second.tv : nullptr;
	}

	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override
	{
		for (const auto &kv : entries_)
			fn(kv.first, kv.second.tv);
	}

	int parse_model_config(ModelConfig &out, std::string * /*err*/) const override
	{
		out = model_cfg;
		return 0;
	}

	bool has_vision_weights() const override
	{
		return false;
	}
	int parse_vision_config(VisionConfig & /*out*/, std::string *err) const override
	{
		if (err)
			*err = "no vision";
		return -ENOTSUP;
	}
	int resolve_tokenizer_source(TokenizerSource & /*tok*/, std::string * /*err*/) const override
	{
		return -ENOTSUP;
	}

	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> & /*scratch*/,
	                       const uint8_t **out_ptr, size_t *out_nbytes,
	                       std::string * /*err*/) const override
	{
		*out_ptr = tv.data;
		*out_nbytes = tv.nbytes;
		return 0;
	}

private:
	struct Entry {
		TensorView tv{};
		std::vector<uint8_t> bytes;
	};
	std::unordered_map<std::string, Entry> entries_;
};

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.08f)
{
	std::vector<float> v(n);
	uint32_t x = seed + 1u;
	for (size_t i = 0u; i < n; ++i) {
		x = x * 1664525u + 1013904223u;
		const float u =
			static_cast<float>(static_cast<int32_t>(x >> 8) % 2048 - 1024) / 1024.0f;
		v[i] = u * scale;
	}
	return v;
}

std::vector<float> det_pos_vec(size_t n, uint32_t seed, float lo = 0.7f, float hi = 1.2f)
{
	std::vector<float> v(n);
	uint32_t x = seed + 17u;
	for (size_t i = 0u; i < n; ++i) {
		x = x * 1664525u + 1013904223u;
		const float u = static_cast<float>(x & 0xFFFFu) / 65535.0f;
		v[i] = lo + (hi - lo) * u;
	}
	return v;
}

struct ParakeetCase {
	std::string name;
	ParakeetConfig cfg;
	SyntheticParakeetStore store;
	uint32_t mel_frames = 0u;
	uint32_t enc_frames = 0u;
	std::vector<float> mel;
};

std::unique_ptr<ParakeetCase>
make_parakeet_case(const char *name, uint32_t feat_in, uint32_t n_layers, uint32_t d_model,
                   uint32_t n_heads, uint32_t ff_exp, uint32_t sub_ch, uint32_t conv_k,
                   uint32_t pos_max, uint32_t vocab_size, uint32_t pred_hidden,
                   uint32_t pred_layers, uint32_t joint_hidden, bool use_bias, bool xscaling,
                   bool blank_as_pad, uint32_t mel_frames, uint32_t seed_base)
{
	auto c = std::make_unique<ParakeetCase>();
	c->name = name;
	auto &cfg = c->cfg;
	cfg.mel.features = feat_in;
	cfg.feat_in = feat_in;
	cfg.n_layers = n_layers;
	cfg.d_model = d_model;
	cfg.n_heads = n_heads;
	cfg.ff_expansion_factor = ff_exp;
	cfg.subsampling_factor = 8u;
	cfg.subsampling_conv_channels = sub_ch;
	cfg.conv_kernel_size = conv_k;
	cfg.pos_emb_max_len = pos_max;
	cfg.batch_norm_eps = 1e-5f;
	cfg.layer_norm_eps = 1e-5f;
	cfg.use_bias = use_bias;
	cfg.xscaling = xscaling;

	cfg.vocab_size = vocab_size;
	cfg.num_classes = vocab_size;
	cfg.blank_id = static_cast<int32_t>(vocab_size);
	cfg.blank_as_pad = blank_as_pad;
	cfg.pred_hidden = pred_hidden;
	cfg.pred_rnn_layers = pred_layers;

	cfg.joint_hidden = joint_hidden;
	cfg.joint_encoder_hidden = d_model;
	cfg.joint_pred_hidden = pred_hidden;
	cfg.durations = {0u, 1u, 2u, 3u, 4u};
	cfg.num_extra_outputs = static_cast<uint32_t>(cfg.durations.size());

	c->store.model_cfg.arch = ArchKind::Parakeet;
	c->store.model_cfg.parakeet = cfg;

	uint32_t seed = seed_base;
	auto add_lin = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d,
	                   bool omit_bias) {
		c->store.add_f32(prefix + ".weight", {in_d, out_d},
		                 det_weights(static_cast<size_t>(out_d) * in_d, seed++));
		if (!omit_bias) {
			c->store.add_f32(prefix + ".bias", {out_d},
			                 det_weights(out_d, seed++, 0.02f));
		}
	};
	auto add_ln = [&](const std::string &prefix) {
		c->store.add_f32(prefix + ".weight", {d_model},
		                 det_pos_vec(d_model, seed++, 0.8f, 1.2f));
		c->store.add_f32(prefix + ".bias", {d_model}, det_weights(d_model, seed++, 0.02f));
	};
	auto add_conv2d = [&](const std::string &prefix, uint32_t out_ch, uint32_t in_ch,
	                      uint32_t kh, uint32_t kw) {
		c->store.add_f32(
			prefix + ".weight", {kw, kh, in_ch, out_ch},
			det_weights(static_cast<size_t>(out_ch) * in_ch * kh * kw, seed++));
		c->store.add_f32(prefix + ".bias", {out_ch}, det_weights(out_ch, seed++, 0.02f));
	};

	add_conv2d("encoder.pre_encode.conv.0", sub_ch, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.2", sub_ch, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.3", sub_ch, sub_ch, 1u, 1u);
	add_conv2d("encoder.pre_encode.conv.5", sub_ch, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.6", sub_ch, sub_ch, 1u, 1u);
	add_lin("encoder.pre_encode.out", d_model, cfg.pre_encode_out_in_dim(), false);

	const uint32_t d_ff = cfg.d_ff();
	const bool bias_opt = !use_bias;
	for (uint32_t l = 0u; l < n_layers; ++l) {
		const std::string p = "encoder.layers." + std::to_string(l) + ".";
		add_ln(p + "norm_feed_forward1");
		add_lin(p + "feed_forward1.linear1", d_ff, d_model, bias_opt);
		add_lin(p + "feed_forward1.linear2", d_model, d_ff, bias_opt);

		add_ln(p + "norm_self_att");
		add_lin(p + "self_attn.linear_q", d_model, d_model, bias_opt);
		add_lin(p + "self_attn.linear_k", d_model, d_model, bias_opt);
		add_lin(p + "self_attn.linear_v", d_model, d_model, bias_opt);
		add_lin(p + "self_attn.linear_pos", d_model, d_model, bias_opt);
		add_lin(p + "self_attn.linear_out", d_model, d_model, bias_opt);
		c->store.add_f32(p + "self_attn.pos_bias_u", {cfg.head_dim(), n_heads},
		                 det_weights(d_model, seed++, 0.03f));
		c->store.add_f32(p + "self_attn.pos_bias_v", {cfg.head_dim(), n_heads},
		                 det_weights(d_model, seed++, 0.03f));

		add_ln(p + "norm_conv");
		c->store.add_f32(p + "conv.pointwise_conv1.weight", {1u, d_model, 2u * d_model},
		                 det_weights(static_cast<size_t>(2u * d_model) * d_model, seed++));
		if (!bias_opt) {
			c->store.add_f32(p + "conv.pointwise_conv1.bias", {2u * d_model},
			                 det_weights(2u * d_model, seed++, 0.02f));
		}
		c->store.add_f32(p + "conv.depthwise_conv.weight", {conv_k, 1u, d_model},
		                 det_weights(static_cast<size_t>(d_model) * conv_k, seed++));
		if (!bias_opt) {
			c->store.add_f32(p + "conv.depthwise_conv.bias", {d_model},
			                 det_weights(d_model, seed++, 0.02f));
		}
		c->store.add_f32(p + "conv.batch_norm.weight", {d_model},
		                 det_pos_vec(d_model, seed++, 0.8f, 1.2f));
		c->store.add_f32(p + "conv.batch_norm.bias", {d_model},
		                 det_weights(d_model, seed++, 0.02f));
		c->store.add_f32(p + "conv.batch_norm.running_mean", {d_model},
		                 det_weights(d_model, seed++, 0.05f));
		c->store.add_f32(p + "conv.batch_norm.running_var", {d_model},
		                 det_pos_vec(d_model, seed++, 0.5f, 1.5f));
		c->store.add_f32(p + "conv.pointwise_conv2.weight", {1u, d_model, d_model},
		                 det_weights(static_cast<size_t>(d_model) * d_model, seed++));
		if (!bias_opt) {
			c->store.add_f32(p + "conv.pointwise_conv2.bias", {d_model},
			                 det_weights(d_model, seed++, 0.02f));
		}

		add_ln(p + "norm_feed_forward2");
		add_lin(p + "feed_forward2.linear1", d_ff, d_model, bias_opt);
		add_lin(p + "feed_forward2.linear2", d_model, d_ff, bias_opt);
		add_ln(p + "norm_out");
	}

	c->store.add_f32(
		"decoder.prediction.embed.weight", {pred_hidden, vocab_size + 1u},
		det_weights(static_cast<size_t>(vocab_size + 1u) * pred_hidden, seed++, 0.1f));
	for (uint32_t l = 0u; l < pred_layers; ++l) {
		const std::string p = "decoder.prediction.dec_rnn.lstm." + std::to_string(l) + ".";
		c->store.add_f32(
			p + "Wx", {pred_hidden, 4u * pred_hidden},
			det_weights(static_cast<size_t>(4u * pred_hidden) * pred_hidden, seed++));
		c->store.add_f32(
			p + "Wh", {pred_hidden, 4u * pred_hidden},
			det_weights(static_cast<size_t>(4u * pred_hidden) * pred_hidden, seed++));
		c->store.add_f32(p + "bias", {4u * pred_hidden},
		                 det_weights(4u * pred_hidden, seed++, 0.02f));
	}

	add_lin("joint.enc", joint_hidden, d_model, false);
	add_lin("joint.pred", joint_hidden, pred_hidden, false);
	add_lin("joint.joint_net.2", cfg.joint_out_dim(), joint_hidden, false);

	c->mel_frames = mel_frames;
	c->enc_frames = cfg.subsampled_frames(mel_frames);
	c->mel = det_weights(static_cast<size_t>(feat_in) * mel_frames, seed++, 0.5f);
	return c;
}

struct MockCtx {
	void *dl = nullptr;
	mock_hip_state *(*get_state)() = nullptr;
	void (*reset_state)() = nullptr;
	const char *(*function_name)(int) = nullptr;
	int (*set_signature)(const char *, const char *) = nullptr;
	std::string path;

	~MockCtx()
	{
		if (dl)
			dlclose(dl);
	}
};

struct TempFile {
	std::string path;
	~TempFile()
	{
		if (!path.empty()) {
			std::error_code ec;
			std::filesystem::remove(path, ec);
		}
	}
};

std::string create_temp_hsaco()
{
	char tmpl[] = "/tmp/cinder_parakeet_mock_XXXXXX.hsaco";
	int fd = mkstemps(tmpl, 6);
	if (fd < 0)
		return {};
	uint8_t hdr[128] = {};
	hdr[0] = 0x7Fu;
	hdr[1] = 'E';
	hdr[2] = 'L';
	hdr[3] = 'F';
	const ssize_t w = write(fd, hdr, sizeof(hdr));
	close(fd);
	if (w != static_cast<ssize_t>(sizeof(hdr))) {
		std::filesystem::remove(tmpl);
		return {};
	}
	return std::string(tmpl);
}

std::vector<const mock_hip_launch_record *> find_launches(const mock_hip_state *s, const char *name)
{
	std::vector<const mock_hip_launch_record *> out;
	for (int i = 0; i < s->launch_log_count; ++i) {
		if (std::strcmp(s->launch_log[i].name, name) == 0)
			out.push_back(&s->launch_log[i]);
	}
	return out;
}

size_t lookup_alloc_size(const mock_hip_state *s, unsigned long long ptr)
{
	for (int i = s->alloc_log_count - 1; i >= 0; --i) {
		if (reinterpret_cast<unsigned long long>(s->alloc_log[i].ptr) == ptr)
			return s->alloc_log[i].bytes;
	}
	return 0u;
}

uint32_t f32_bits(float v)
{
	uint32_t u = 0u;
	std::memcpy(&u, &v, sizeof(u));
	return u;
}

int count_copies_kind(const mock_hip_state *s, int kind)
{
	int n = 0;
	for (int i = 0; i < s->copy_log_count; ++i) {
		if (s->copy_log[i].kind == kind)
			++n;
	}
	return n;
}

bool function_resolved(const MockCtx &mc, const char *name)
{
	const mock_hip_state *s = mc.get_state();
	for (int i = 0; i < s->get_fn_calls; ++i) {
		if (std::strcmp(mc.function_name(i), name) == 0)
			return true;
	}
	return false;
}

void run_mock_case(const MockCtx &mc, ParakeetCase &c)
{
	std::printf("[mock] HipParakeetBackend: %s (feat_in=%u, xscaling=%d, blank_as_pad=%d)\n",
	            c.name.c_str(), c.cfg.feat_in, c.cfg.xscaling ? 1 : 0,
	            c.cfg.blank_as_pad ? 1 : 0);

	mc.reset_state();
	mock_hip_state *s = mc.get_state();
	std::string err;

	auto be = create_hip_parakeet_backend();
	REQUIRE(be != nullptr);
	CHECK(std::strcmp(be->name(), "hip") == 0);

	/* Pre-init calls reject with -EINVAL. */
	{
		uint32_t enc_frames = 99u;
		std::vector<float> tmp(c.cfg.pred_hidden, 0.0f);
		std::vector<float> logits;
		CHECK_EQ(
			be->encode_mel(c.mel.data(), c.cfg.feat_in, c.mel_frames, enc_frames, &err),
			-EINVAL);
		CHECK_EQ(enc_frames, 0u);
		CHECK_EQ(be->predict_step(-1, logits, &err), -EINVAL);
		CHECK_EQ(be->joint_step(0u, tmp.data(), c.cfg.pred_hidden, logits, &err), -EINVAL);
		CHECK_EQ(be->debug_copy_encoder_hidden(logits, &err), -EINVAL);
	}

	REQUIRE(be->init(c.store, c.cfg, &err) == 0);
	CHECK_EQ(s->module_load_count, 1);
	CHECK(s->active_allocs > 0);
	CHECK(s->h2d_memcpy_count > 0);
	CHECK(s->h2d_memcpy_bytes > 0u);
	CHECK_EQ(s->pending_async_ops, 0);
	CHECK_EQ(s->memset_count, 3); /* lstm_h_, lstm_h_next_, lstm_c_ */

	static const char *const kExpectedKernels[] = {
		"parakeet_transpose_ctw_f32",  "parakeet_conv2d_f32",
		"parakeet_layernorm_f32",      "parakeet_gemm_f16_f32",
		"parakeet_rel_pos_attn_f32",   "parakeet_glu_f32",
		"parakeet_dw_conv1d_silu_f32", "parakeet_scaled_res_add_f32",
		"parakeet_lstm_step_f32",      "parakeet_joint_relu_f32",
	};
	for (const char *kname : kExpectedKernels)
		CHECK(function_resolved(mc, kname));

	/* joint_step / debug_copy_encoder_hidden before encode_mel fail with -EINVAL. */
	{
		std::vector<float> tmp(c.cfg.pred_hidden, 0.0f);
		std::vector<float> logits;
		CHECK_EQ(be->joint_step(0u, tmp.data(), c.cfg.pred_hidden, logits, &err), -EINVAL);
		CHECK_EQ(be->debug_copy_encoder_hidden(logits, &err), -EINVAL);
	}

	/* Invalid encode_mel arguments fail with -EINVAL. */
	{
		uint32_t ef = 0u;
		CHECK_EQ(be->encode_mel(nullptr, c.cfg.feat_in, c.mel_frames, ef, &err), -EINVAL);
		CHECK_EQ(be->encode_mel(c.mel.data(), c.cfg.feat_in - 1u, c.mel_frames, ef, &err),
		         -EINVAL);
		CHECK_EQ(be->encode_mel(c.mel.data(), c.cfg.feat_in, 0u, ef, &err), -EINVAL);
		CHECK_EQ(be->encode_mel(c.mel.data(), c.cfg.feat_in,
		                        c.cfg.pos_emb_max_len * 8u + 16u, ef, &err),
		         -EINVAL);
	}

	/* 1. encode_mel */
	s->launch_log_count = 0;
	s->copy_log_count = 0;
	uint32_t enc_frames = 0u;
	REQUIRE(be->encode_mel(c.mel.data(), c.cfg.feat_in, c.mel_frames, enc_frames, &err) == 0);
	CHECK_EQ(enc_frames, c.enc_frames);
	CHECK_EQ(s->pending_async_ops, 0);
	CHECK_EQ(s->free_while_async_pending, 0);
	CHECK_EQ(count_copies_kind(s, MOCK_HIP_COPY_H2D), 1);

	const auto tr_launches = find_launches(s, "parakeet_transpose_ctw_f32");
	const auto conv2d_launches = find_launches(s, "parakeet_conv2d_f32");
	const auto ln_launches = find_launches(s, "parakeet_layernorm_f32");
	const auto gemm_launches = find_launches(s, "parakeet_gemm_f16_f32");
	const auto attn_launches = find_launches(s, "parakeet_rel_pos_attn_f32");
	const auto glu_launches = find_launches(s, "parakeet_glu_f32");
	const auto dw_launches = find_launches(s, "parakeet_dw_conv1d_silu_f32");
	const auto res_launches = find_launches(s, "parakeet_scaled_res_add_f32");

	REQUIRE(tr_launches.size() == 2u);
	REQUIRE(conv2d_launches.size() == 5u);
	REQUIRE(ln_launches.size() == static_cast<size_t>(c.cfg.n_layers * 5u));
	REQUIRE(gemm_launches.size() == static_cast<size_t>(2u + c.cfg.n_layers * 11u));
	REQUIRE(attn_launches.size() == static_cast<size_t>(c.cfg.n_layers));
	REQUIRE(glu_launches.size() == static_cast<size_t>(c.cfg.n_layers));
	REQUIRE(dw_launches.size() == static_cast<size_t>(c.cfg.n_layers));
	REQUIRE(res_launches.size() ==
	        static_cast<size_t>((c.cfg.xscaling ? 1u : 0u) + c.cfg.n_layers * 4u));

	/* Verify Conv2d ReLU flags [1, 0, 1, 0, 1] */
	const uint64_t exp_relu[5] = {1u, 0u, 1u, 0u, 1u};
	for (size_t i = 0u; i < 5u; ++i) {
		CHECK_EQ(conv2d_launches[i]->n_args, 16);
		CHECK_EQ(conv2d_launches[i]->args[15], exp_relu[i]);
	}
	/* Verify RelPos attention arguments */
	const float exp_attn_scale = 1.0f / std::sqrt(static_cast<float>(c.cfg.head_dim()));
	for (uint32_t l = 0u; l < c.cfg.n_layers; ++l) {
		CHECK_EQ(attn_launches[l]->n_args, 11);
		CHECK_EQ(attn_launches[l]->gx, c.enc_frames);
		CHECK_EQ(attn_launches[l]->gy, c.cfg.n_heads);
		CHECK_EQ(attn_launches[l]->bx, 128u);
		CHECK_EQ(attn_launches[l]->args[7], c.enc_frames);
		CHECK_EQ(attn_launches[l]->args[8], c.cfg.n_heads);
		CHECK_EQ(attn_launches[l]->args[9], c.cfg.head_dim());
		CHECK_EQ(attn_launches[l]->args[10], f32_bits(exp_attn_scale));
	}
	/* Verify xscaling + Macaron residual scales */
	size_t res_idx = 0u;
	if (c.cfg.xscaling) {
		const float xs = std::sqrt(static_cast<float>(c.cfg.d_model));
		CHECK_EQ(res_launches[0]->args[1], 0ull);
		CHECK_EQ(res_launches[0]->args[3], f32_bits(xs));
		res_idx = 1u;
	}
	for (uint32_t l = 0u; l < c.cfg.n_layers; ++l) {
		const size_t b = res_idx + static_cast<size_t>(l) * 4u;
		CHECK_EQ(res_launches[b + 0u]->args[3], f32_bits(0.5f));
		CHECK_EQ(res_launches[b + 1u]->args[3], f32_bits(1.0f));
		CHECK_EQ(res_launches[b + 2u]->args[3], f32_bits(1.0f));
		CHECK_EQ(res_launches[b + 3u]->args[3], f32_bits(0.5f));
	}
	/* Verify joint_enc projection output pointer used later by joint_step */
	const unsigned long long joint_enc_proj_ptr = gemm_launches.back()->args[3];
	CHECK(joint_enc_proj_ptr != 0ull);
	CHECK(lookup_alloc_size(s, joint_enc_proj_ptr) >=
	      static_cast<size_t>(c.enc_frames) * c.cfg.joint_hidden * sizeof(float));

	/* 2. debug_copy_encoder_hidden */
	s->copy_log_count = 0;
	std::vector<float> enc_hidden;
	REQUIRE(be->debug_copy_encoder_hidden(enc_hidden, &err) == 0);
	CHECK_EQ(enc_hidden.size(), static_cast<size_t>(c.enc_frames) * c.cfg.d_model);
	CHECK_EQ(count_copies_kind(s, MOCK_HIP_COPY_D2H), 1);

	/* 3. predict_step (SOS, regular token, blank_id, ping-pong verification) */
	const int allocs_before_dec = s->malloc_count;
	std::vector<float> pred;

	s->launch_log_count = 0;
	s->copy_log_count = 0;
	REQUIRE(be->predict_step(-1, pred, &err) == 0);
	CHECK_EQ(pred.size(), c.cfg.pred_hidden);
	CHECK_EQ(s->malloc_count, allocs_before_dec);
	CHECK_EQ(s->pending_async_ops, 0);
	const auto sos_lstm = find_launches(s, "parakeet_lstm_step_f32");
	REQUIRE(sos_lstm.size() == static_cast<size_t>(c.cfg.pred_rnn_layers));
	CHECK_EQ(sos_lstm[0]->n_args, 9);
	CHECK_EQ(sos_lstm[0]->args[0], 0ull); /* SOS -> zero vector */
	CHECK_EQ(sos_lstm[0]->gx, c.cfg.pred_hidden);
	CHECK_EQ(sos_lstm[0]->bx, 128u);
	const unsigned long long h_buf_a = sos_lstm[0]->args[1];
	const unsigned long long h_buf_b = sos_lstm[0]->args[6];
	CHECK(h_buf_a != h_buf_b);
	CHECK_EQ(sos_lstm[1]->args[0], h_buf_b);

	/* Step 2: token_id = 5 -> non-null embedding pointer and swapped h_prev / h_next */
	s->launch_log_count = 0;
	REQUIRE(be->predict_step(5, pred, &err) == 0);
	const auto tok_lstm = find_launches(s, "parakeet_lstm_step_f32");
	REQUIRE(tok_lstm.size() == static_cast<size_t>(c.cfg.pred_rnn_layers));
	CHECK(tok_lstm[0]->args[0] != 0ull);
	CHECK_EQ(tok_lstm[0]->args[1], h_buf_b);
	CHECK_EQ(tok_lstm[0]->args[6], h_buf_a);

	/* Step 3: blank_id -> zero when blank_as_pad=true, embedding lookup when false */
	s->launch_log_count = 0;
	REQUIRE(be->predict_step(c.cfg.blank_id, pred, &err) == 0);
	const auto blk_lstm = find_launches(s, "parakeet_lstm_step_f32");
	REQUIRE(blk_lstm.size() == static_cast<size_t>(c.cfg.pred_rnn_layers));
	if (c.cfg.blank_as_pad)
		CHECK_EQ(blk_lstm[0]->args[0], 0ull);
	else
		CHECK(blk_lstm[0]->args[0] != 0ull);
	CHECK_EQ(blk_lstm[0]->args[1], h_buf_a);
	CHECK_EQ(blk_lstm[0]->args[6], h_buf_b);

	/* Invalid predict_step token_id (leaves pred untouched for joint_step below) */
	{
		std::vector<float> bad_pred;
		CHECK_EQ(be->predict_step(static_cast<int32_t>(c.cfg.vocab_size) + 1, bad_pred,
		                          &err),
		         -EINVAL);
		CHECK(bad_pred.empty());
	}

	/* 4. joint_step */
	std::vector<float> logits;
	for (uint32_t f : {0u, c.enc_frames - 1u}) {
		s->launch_log_count = 0;
		s->copy_log_count = 0;
		REQUIRE(be->joint_step(f, pred.data(), c.cfg.pred_hidden, logits, &err) == 0);
		CHECK_EQ(logits.size(), c.cfg.joint_out_dim());
		CHECK_EQ(s->malloc_count, allocs_before_dec);
		CHECK_EQ(s->pending_async_ops, 0);
		CHECK_EQ(count_copies_kind(s, MOCK_HIP_COPY_H2D), 1);
		CHECK_EQ(count_copies_kind(s, MOCK_HIP_COPY_D2H), 1);

		const auto j_gemm = find_launches(s, "parakeet_gemm_f16_f32");
		const auto j_relu = find_launches(s, "parakeet_joint_relu_f32");
		REQUIRE(j_gemm.size() == 2u);
		REQUIRE(j_relu.size() == 1u);
		CHECK_EQ(j_gemm[0]->args[4], 1u);
		CHECK_EQ(j_gemm[0]->args[5], c.cfg.joint_hidden);
		CHECK_EQ(j_gemm[0]->args[6], c.cfg.pred_hidden);
		CHECK_EQ(j_gemm[1]->args[4], 1u);
		CHECK_EQ(j_gemm[1]->args[5], c.cfg.joint_out_dim());
		CHECK_EQ(j_gemm[1]->args[6], c.cfg.joint_hidden);
		const size_t enc_off = static_cast<size_t>(f) * c.cfg.joint_hidden * sizeof(float);
		CHECK_EQ(j_relu[0]->args[0], joint_enc_proj_ptr + enc_off);
		CHECK_EQ(j_relu[0]->args[3], c.cfg.joint_hidden);
	}

	/* Invalid joint_step args */
	CHECK_EQ(be->joint_step(c.enc_frames, pred.data(), c.cfg.pred_hidden, logits, &err),
	         -EINVAL);
	CHECK_EQ(be->joint_step(0u, nullptr, c.cfg.pred_hidden, logits, &err), -EINVAL);
	CHECK_EQ(be->joint_step(0u, pred.data(), c.cfg.pred_hidden - 1u, logits, &err), -EINVAL);

	/* 5. reset_decoder_state + replay */
	const int memset_before_reset = s->memset_count;
	be->reset_decoder_state();
	CHECK_EQ(s->memset_count - memset_before_reset, 3);
	CHECK_EQ(s->pending_async_ops, 0);
	REQUIRE(be->predict_step(-1, pred, &err) == 0);
	CHECK_EQ(s->malloc_count, allocs_before_dec);

	/* 6. Scratch buffer growth & reuse */
	{
		const uint32_t big_frames = c.mel_frames + 24u;
		const std::vector<float> big_mel =
			det_weights(static_cast<size_t>(c.cfg.feat_in) * big_frames, 9101u, 0.5f);
		const int m0 = s->malloc_count;
		const int f0 = s->free_count;
		const int a0 = s->active_allocs;
		uint32_t big_enc_frames = 0u;
		REQUIRE(be->encode_mel(big_mel.data(), c.cfg.feat_in, big_frames, big_enc_frames,
		                       &err) == 0);
		CHECK_EQ(big_enc_frames, c.cfg.subsampled_frames(big_frames));
		CHECK(s->malloc_count > m0);
		CHECK(s->free_count > f0);
		CHECK_EQ(s->active_allocs, a0);
		CHECK_EQ(s->free_while_async_pending, 0);
		CHECK_EQ(s->pending_async_ops, 0);

		const int m_grown = s->malloc_count;
		const int f_grown = s->free_count;
		uint32_t small_enc_frames = 0u;
		REQUIRE(be->encode_mel(c.mel.data(), c.cfg.feat_in, c.mel_frames, small_enc_frames,
		                       &err) == 0);
		CHECK_EQ(small_enc_frames, c.enc_frames);
		CHECK_EQ(s->malloc_count, m_grown);
		CHECK_EQ(s->free_count, f_grown);
	}

	/* 7. Teardown */
	be.reset();
	CHECK_EQ(s->active_allocs, 0);
	CHECK_EQ(s->module_unload_count, s->module_load_count);
	CHECK_EQ(s->free_while_async_pending, 0);
}

void run_mock_error_rollback(const MockCtx &mc, ParakeetCase &c)
{
	std::printf("[mock] HipParakeetBackend: error rollback & fault injection\n");
	mock_hip_state *s = mc.get_state();
	std::string err;

	/* Invalid ParakeetConfig & head_dim > 256 */
	{
		mc.reset_state();
		auto be = create_hip_parakeet_backend();
		ParakeetConfig bad = c.cfg;
		bad.d_model = 0u;
		CHECK_EQ(be->init(c.store, bad, &err), -EINVAL);
		CHECK_EQ(s->active_allocs, 0);

		ParakeetConfig big_hd = c.cfg;
		big_hd.d_model = 512u;
		big_hd.joint_encoder_hidden = 512u;
		big_hd.n_heads = 1u;
		CHECK_EQ(be->init(c.store, big_hd, &err), -EINVAL);
		CHECK_EQ(s->active_allocs, 0);
	}

	/* Injected hipMalloc failures mid-init roll back cleanly */
	for (int fail_at : {0, 1, 5, 25}) {
		mc.reset_state();
		auto be = create_hip_parakeet_backend();
		s->fail_malloc_after = fail_at;
		CHECK(be->init(c.store, c.cfg, &err) != 0);
		s->fail_malloc_after = -1;
		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
	}

	/* Injected hipModuleGetFunction failure */
	{
		mc.reset_state();
		auto be = create_hip_parakeet_backend();
		s->fail_get_fn_index = 4;
		CHECK(be->init(c.store, c.cfg, &err) != 0);
		s->fail_get_fn_index = -1;
		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
	}

	/* Injected hipMemsetAsync failure during init */
	for (int fail_at : {0, 1}) {
		mc.reset_state();
		auto be = create_hip_parakeet_backend();
		s->fail_memset_after = fail_at;
		CHECK(be->init(c.store, c.cfg, &err) != 0);
		s->fail_memset_after = -1;
		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
		CHECK_EQ(s->pending_async_ops, 0);
	}

	/* Injected faults during encode_mel / predict_step / joint_step / reset_decoder_state */
	{
		mc.reset_state();
		auto be = create_hip_parakeet_backend();
		REQUIRE(be->init(c.store, c.cfg, &err) == 0);

		uint32_t ef = 0u;
		s->fail_malloc_after = 2;
		CHECK(be->encode_mel(c.mel.data(), c.cfg.feat_in, c.mel_frames, ef, &err) != 0);
		s->fail_malloc_after = -1;
		CHECK_EQ(ef, 0u);
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_launch_after = 5;
		CHECK(be->encode_mel(c.mel.data(), c.cfg.feat_in, c.mel_frames, ef, &err) != 0);
		s->fail_launch_after = -1;
		CHECK_EQ(ef, 0u);
		CHECK_EQ(s->pending_async_ops, 0);

		/* Failed encode_mel left enc_frames_ == 0 -> joint_step must fail -EINVAL */
		std::vector<float> dummy_pred(c.cfg.pred_hidden, 0.0f);
		std::vector<float> out_vec;
		CHECK_EQ(be->joint_step(0u, dummy_pred.data(), c.cfg.pred_hidden, out_vec, &err),
		         -EINVAL);

		/* Re-run valid encode_mel, then inject faults into predict_step and joint_step */
		REQUIRE(be->encode_mel(c.mel.data(), c.cfg.feat_in, c.mel_frames, ef, &err) == 0);

		s->fail_launch_after = 1;
		CHECK(be->predict_step(1, out_vec, &err) != 0);
		s->fail_launch_after = -1;
		CHECK(out_vec.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_memcpy_after = 0;
		CHECK(be->joint_step(0u, dummy_pred.data(), c.cfg.pred_hidden, out_vec, &err) != 0);
		s->fail_memcpy_after = -1;
		CHECK(out_vec.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_launch_after = 1;
		CHECK(be->joint_step(0u, dummy_pred.data(), c.cfg.pred_hidden, out_vec, &err) != 0);
		s->fail_launch_after = -1;
		CHECK(out_vec.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_event_sync_after = 0;
		CHECK(be->joint_step(0u, dummy_pred.data(), c.cfg.pred_hidden, out_vec, &err) != 0);
		s->fail_event_sync_after = -1;
		CHECK(out_vec.empty());

		s->fail_memset_after = 1;
		be->reset_decoder_state();
		s->fail_memset_after = -1;
		CHECK_EQ(s->pending_async_ops, 0);

		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->pending_async_ops, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
		CHECK_EQ(s->free_while_async_pending, 0);
	}
}

void test_mock(const std::string &mock_path)
{
	MockCtx mc;
	mc.path = mock_path;
	mc.dl = dlopen(mock_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	REQUIRE(mc.dl != nullptr);
	mc.get_state = reinterpret_cast<mock_hip_state *(*)()>(dlsym(mc.dl, "mock_hip_get_state"));
	mc.reset_state = reinterpret_cast<void (*)()>(dlsym(mc.dl, "mock_hip_reset_state"));
	mc.function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mc.dl, "mock_hip_function_name"));
	mc.set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mc.dl, "mock_hip_set_signature"));
	REQUIRE(mc.get_state && mc.reset_state && mc.function_name && mc.set_signature);

	TempFile hsaco;
	hsaco.path = create_temp_hsaco();
	REQUIRE(!hsaco.path.empty());
	::setenv("CINDER_HIP_LIB", mc.path.c_str(), 1);
	::setenv("CINDER_HSACO", hsaco.path.c_str(), 1);

	mc.set_signature("parakeet_transpose_ctw_f32", "ppuuu");
	mc.set_signature("parakeet_conv2d_f32", "ppppuuuuuuuuuuuu");
	mc.set_signature("parakeet_layernorm_f32", "ppppuuf");
	mc.set_signature("parakeet_gemm_f16_f32", "ppppuuuuu");
	mc.set_signature("parakeet_rel_pos_attn_f32", "pppppppuuuf");
	mc.set_signature("parakeet_glu_f32", "ppuu");
	mc.set_signature("parakeet_dw_conv1d_silu_f32", "ppppuuu");
	mc.set_signature("parakeet_scaled_res_add_f32", "pppfu");
	mc.set_signature("parakeet_lstm_step_f32", "ppppppppu");
	mc.set_signature("parakeet_joint_relu_f32", "pppu");

	auto c_v2 = make_parakeet_case("v2_xscaling", 16u, 2u, 64u, 4u, 2u, 8u, 5u, 64u, 32u, 32u,
	                               2u, 32u, false, true, true, 35u, 100u);
	auto c_v3 = make_parakeet_case("v3_bias", 24u, 2u, 64u, 2u, 4u, 8u, 9u, 64u, 48u, 48u, 2u,
	                               48u, true, false, false, 50u, 5000u);
	run_mock_case(mc, *c_v2);
	run_mock_case(mc, *c_v3);
	run_mock_error_rollback(mc, *c_v2);

	CHECK_EQ(mc.get_state()->active_allocs, 0);
	CHECK_EQ(mc.get_state()->host_malloc_count, mc.get_state()->host_free_count);
}

void check_parity(const char *label, const std::vector<float> &got, const std::vector<float> &ref,
                  bool check_argmax)
{
	REQUIRE(got.size() == ref.size());
	REQUIRE(!got.empty());
	float max_abs = 0.0f;
	uint32_t arg_got = 0u;
	uint32_t arg_ref = 0u;
	for (size_t i = 0u; i < got.size(); ++i) {
		CHECK(std::isfinite(got[i]));
		CHECK(std::isfinite(ref[i]));
		const float d = std::fabs(got[i] - ref[i]);
		if (d > max_abs)
			max_abs = d;
		if (got[i] > got[arg_got])
			arg_got = static_cast<uint32_t>(i);
		if (ref[i] > ref[arg_ref])
			arg_ref = static_cast<uint32_t>(i);
	}
	if (max_abs >= 5e-3f) {
		std::fprintf(stderr, "FAIL parity [%s]: max_abs=%.6f >= 5e-3\n", label, max_abs);
		g_failures++;
	} else {
		std::printf("[parity] %-32s max_abs=%.6f (< 5e-3)\n", label, max_abs);
	}
	if (check_argmax)
		CHECK_EQ(arg_got, arg_ref);
}

bool run_live_case(ParakeetCase &c)
{
	std::string err;
	auto cpu = create_cpu_parakeet_backend();
	auto hip = create_hip_parakeet_backend();
	if (!cpu || !hip) {
		g_failures++;
		return false;
	}

	const int hip_rc = hip->init(c.store, c.cfg, &err);
	if (hip_rc == -ENODEV) {
		std::printf("[SKIP] test_engine_parakeet_hip live parity: %s\n", err.c_str());
		return false;
	}
	if (hip_rc != 0) {
		std::fprintf(stderr, "FAIL live hip->init(%s): %s\n", c.name.c_str(), err.c_str());
		g_failures++;
		return true;
	}
	auto check_ok = [&](int rc, const char *what) -> bool {
		if (rc != 0) {
			std::fprintf(stderr, "FAIL live %s(%s): %s\n", what, c.name.c_str(),
			             err.c_str());
			g_failures++;
			return false;
		}
		return true;
	};
	if (!check_ok(cpu->init(c.store, c.cfg, &err), "cpu->init"))
		return true;

	uint32_t ef_cpu = 0u;
	uint32_t ef_hip = 0u;
	if (!check_ok(cpu->encode_mel(c.mel.data(), c.cfg.feat_in, c.mel_frames, ef_cpu, &err),
	              "cpu->encode_mel") ||
	    !check_ok(hip->encode_mel(c.mel.data(), c.cfg.feat_in, c.mel_frames, ef_hip, &err),
	              "hip->encode_mel")) {
		return true;
	}
	CHECK_EQ(ef_cpu, ef_hip);

	std::vector<float> enc_cpu, enc_hip;
	if (!check_ok(cpu->debug_copy_encoder_hidden(enc_cpu, &err), "cpu->debug_copy") ||
	    !check_ok(hip->debug_copy_encoder_hidden(enc_hip, &err), "hip->debug_copy")) {
		return true;
	}
	check_parity((c.name + " enc_hidden").c_str(), enc_hip, enc_cpu, false);

	const int32_t steps[] = {-1, 3, c.cfg.blank_id, 7};
	std::vector<float> pred_cpu, pred_hip, log_cpu, log_hip;
	for (size_t si = 0u; si < sizeof(steps) / sizeof(steps[0]); ++si) {
		const int32_t tok = steps[si];
		if (!check_ok(cpu->predict_step(tok, pred_cpu, &err), "cpu->predict_step") ||
		    !check_ok(hip->predict_step(tok, pred_hip, &err), "hip->predict_step")) {
			return true;
		}
		check_parity((c.name + " pred_step_" + std::to_string(si)).c_str(), pred_hip,
		             pred_cpu, false);

		const uint32_t f = static_cast<uint32_t>(si % ef_cpu);
		if (!check_ok(cpu->joint_step(f, pred_cpu.data(), c.cfg.pred_hidden, log_cpu, &err),
		              "cpu->joint_step") ||
		    !check_ok(hip->joint_step(f, pred_hip.data(), c.cfg.pred_hidden, log_hip, &err),
		              "hip->joint_step")) {
			return true;
		}
		check_parity((c.name + " joint_step_" + std::to_string(si)).c_str(), log_hip,
		             log_cpu, true);
	}

	cpu->reset_decoder_state();
	hip->reset_decoder_state();
	if (!check_ok(cpu->predict_step(-1, pred_cpu, &err), "cpu->predict_step(replay)") ||
	    !check_ok(hip->predict_step(-1, pred_hip, &err), "hip->predict_step(replay)")) {
		return true;
	}
	check_parity((c.name + " pred_replay").c_str(), pred_hip, pred_cpu, false);
	return true;
}

} /* namespace */

int main(int argc, char **argv)
{
	std::string mock_path;
	for (int i = 1; i < argc; ++i) {
		if (std::strcmp(argv[i], "--mock") == 0 && i + 1 < argc) {
			mock_path = argv[++i];
		} else {
			std::fprintf(stderr, "usage: %s [--mock <test_mock_hip.dylib>]\n", argv[0]);
			return 2;
		}
	}

	if (!mock_path.empty()) {
		test_mock(mock_path);
		if (g_failures > 0) {
			std::fprintf(stderr, "FAIL test_engine_parakeet_hip --mock (%d failures)\n",
			             g_failures);
			return 1;
		}
		std::printf("[PASS] test_engine_parakeet_hip --mock: lifecycle, kernels, rollback, "
		            "zero leaks\n");
		return 0;
	}

	const char *live_env = std::getenv("CINDER_TEST_LIVE_HIP");
	if (!live_env || std::strcmp(live_env, "1") != 0) {
		std::printf("[SKIP] test_engine_parakeet_hip live R9700 parity (set "
		            "CINDER_TEST_LIVE_HIP=1 to run)\n");
		return 0;
	}

	auto c_v2 = make_parakeet_case("v2_xscaling", 16u, 2u, 64u, 4u, 2u, 8u, 5u, 64u, 32u, 32u,
	                               2u, 32u, false, true, true, 35u, 200u);
	if (!run_live_case(*c_v2))
		return 0;
	auto c_v3 = make_parakeet_case("v3_bias", 24u, 2u, 64u, 2u, 4u, 8u, 9u, 64u, 48u, 48u, 2u,
	                               48u, true, false, false, 50u, 7000u);
	run_live_case(*c_v3);

	if (g_failures > 0) {
		std::fprintf(stderr, "FAIL test_engine_parakeet_hip (%d failures)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_parakeet_hip: live R9700 HIP-vs-CPU parity passed\n");
	return 0;
}
