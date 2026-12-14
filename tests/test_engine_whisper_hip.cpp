/*
 * Cinder: tests/test_engine_whisper_hip.cpp
 *
 * Mock-HIP (offline ASan/UBSan) and live-R9700 parity tests for HipWhisperBackend:
 *   - Synthetic multi-layer Whisper checkpoints (80-mel tied & 128-mel untied proj_out)
 *   - Full init -> encode_mel -> decode_tokens (prefill + single-token steps) ->
 *     reset_decoder_kv -> replay -> debug_copy_encoder_hidden -> teardown lifecycle
 *   - Verification of all 10 whisper_* kernel resolutions & launches, H2D/D2H transfers,
 *     scratch reuse, and zero device buffer / module leaks
 *   - Error rollback on injected hipMalloc / hipModuleLaunchKernel / hipModuleGetFunction failures
 *   - Invalid argument rejections (-EINVAL)
 *   - Live R9700 HIP-vs-CPU parity (max_abs < 5e-3 + exact argmax) when an R9700 is attached
 */

#include "artifact_paths.h"
#include "audio_config.h"
#include "mock_hip.h"
#include "model_store.h"
#include "whisper_backend.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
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

class SyntheticWhisperStore final : public ModelStore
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
	int load_tokenizer(Tokenizer & /*tok*/, std::string * /*err*/) const override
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
		std::vector<uint8_t> bytes;
		TensorView tv;
	};
	std::unordered_map<std::string, Entry> entries_;
};

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.03f)
{
	std::vector<float> v(n);
	uint32_t s = seed ^ 0x9E3779B9u;
	for (size_t i = 0u; i < n; ++i) {
		s = s * 1664525u + 1013904223u;
		float f = static_cast<float>(static_cast<int32_t>(s >> 8) - (1 << 23)) /
		          static_cast<float>(1 << 23);
		v[i] = f * scale;
	}
	return v;
}

std::vector<float> det_ln_weight(size_t n, uint32_t seed)
{
	std::vector<float> v = det_weights(n, seed, 0.1f);
	for (float &x : v)
		x += 1.0f;
	return v;
}

struct WhisperCase {
	std::string name;
	WhisperConfig cfg;
	SyntheticWhisperStore store;
	uint32_t mel_frames = 0u;
	uint32_t enc_frames = 0u;
	std::vector<float> mel;
	std::vector<int32_t> prompt;
	std::vector<int32_t> step_tokens;
};

std::unique_ptr<WhisperCase>
make_whisper_case(const char *name, uint32_t n_mels, bool tied, uint32_t d_model, uint32_t heads,
                  uint32_t ffn, uint32_t enc_layers, uint32_t dec_layers, uint32_t max_src,
                  uint32_t max_tgt, uint32_t vocab_size, uint32_t mel_frames, uint32_t seed_base)
{
	auto c = std::make_unique<WhisperCase>();
	c->name = name;
	auto &cfg = c->cfg;
	cfg.num_mel_bins = n_mels;
	cfg.max_source_positions = max_src;
	cfg.max_target_positions = max_tgt;
	cfg.d_model = d_model;
	cfg.encoder_layers = enc_layers;
	cfg.decoder_layers = dec_layers;
	cfg.encoder_attention_heads = heads;
	cfg.decoder_attention_heads = heads;
	cfg.encoder_ffn_dim = ffn;
	cfg.decoder_ffn_dim = ffn;
	cfg.vocab_size = vocab_size;
	cfg.tied_embeddings = tied;
	cfg.layer_norm_eps = 1e-5f;

	c->store.model_cfg.arch = ArchKind::Whisper;
	c->store.model_cfg.whisper = cfg;

	uint32_t seed = seed_base;
	auto add_lin = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d,
	                   bool omit_bias) {
		c->store.add_f32(prefix + ".weight", {in_d, out_d},
		                 det_weights(static_cast<size_t>(out_d) * in_d, seed++));
		if (!omit_bias) {
			c->store.add_f32(prefix + ".bias", {out_d},
			                 det_weights(out_d, seed++, 0.01f));
		}
	};
	auto add_ln = [&](const std::string &prefix) {
		c->store.add_f32(prefix + ".weight", {d_model}, det_ln_weight(d_model, seed++));
		c->store.add_f32(prefix + ".bias", {d_model}, det_weights(d_model, seed++, 0.01f));
	};

	c->store.add_f32("whisper.encoder.conv1.weight", {3u, n_mels, d_model},
	                 det_weights(static_cast<size_t>(d_model) * n_mels * 3u, seed++));
	c->store.add_f32("whisper.encoder.conv1.bias", {d_model},
	                 det_weights(d_model, seed++, 0.01f));
	c->store.add_f32("whisper.encoder.conv2.weight", {3u, d_model, d_model},
	                 det_weights(static_cast<size_t>(d_model) * d_model * 3u, seed++));
	c->store.add_f32("whisper.encoder.conv2.bias", {d_model},
	                 det_weights(d_model, seed++, 0.01f));
	c->store.add_f32("whisper.encoder.embed_positions.weight", {d_model, max_src},
	                 det_weights(static_cast<size_t>(max_src) * d_model, seed++, 0.02f));

	for (uint32_t l = 0u; l < enc_layers; ++l) {
		const std::string p = "whisper.encoder.layers." + std::to_string(l) + ".";
		add_ln(p + "self_attn_layer_norm");
		add_lin(p + "self_attn.q_proj", d_model, d_model, false);
		add_lin(p + "self_attn.k_proj", d_model, d_model, /*omit_bias=*/true);
		add_lin(p + "self_attn.v_proj", d_model, d_model, false);
		add_lin(p + "self_attn.out_proj", d_model, d_model, false);
		add_ln(p + "final_layer_norm");
		add_lin(p + "fc1", ffn, d_model, false);
		add_lin(p + "fc2", d_model, ffn, false);
	}
	add_ln("whisper.encoder.layer_norm");

	c->store.add_f32("whisper.decoder.embed_tokens.weight", {d_model, vocab_size},
	                 det_weights(static_cast<size_t>(vocab_size) * d_model, seed++, 0.05f));
	c->store.add_f32("whisper.decoder.embed_positions.weight", {d_model, max_tgt},
	                 det_weights(static_cast<size_t>(max_tgt) * d_model, seed++, 0.02f));
	for (uint32_t l = 0u; l < dec_layers; ++l) {
		const std::string p = "whisper.decoder.layers." + std::to_string(l) + ".";
		add_ln(p + "self_attn_layer_norm");
		add_lin(p + "self_attn.q_proj", d_model, d_model, false);
		add_lin(p + "self_attn.k_proj", d_model, d_model, /*omit_bias=*/true);
		add_lin(p + "self_attn.v_proj", d_model, d_model, false);
		add_lin(p + "self_attn.out_proj", d_model, d_model, false);
		add_ln(p + "encoder_attn_layer_norm");
		add_lin(p + "encoder_attn.q_proj", d_model, d_model, false);
		add_lin(p + "encoder_attn.k_proj", d_model, d_model, /*omit_bias=*/true);
		add_lin(p + "encoder_attn.v_proj", d_model, d_model, false);
		add_lin(p + "encoder_attn.out_proj", d_model, d_model, false);
		add_ln(p + "final_layer_norm");
		add_lin(p + "fc1", ffn, d_model, false);
		add_lin(p + "fc2", d_model, ffn, false);
	}
	add_ln("whisper.decoder.layer_norm");
	if (!tied) {
		c->store.add_f32(
			"whisper.proj_out.weight", {d_model, vocab_size},
			det_weights(static_cast<size_t>(vocab_size) * d_model, seed++, 0.05f));
	}

	c->mel_frames = mel_frames;
	c->enc_frames = (mel_frames + 2u - 3u) / 2u + 1u;
	c->mel = det_weights(static_cast<size_t>(n_mels) * mel_frames, seed++, 0.5f);
	c->prompt = {1, 5, 11, 23};
	c->step_tokens = {7, 13, 19};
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
	char tmpl[] = "/tmp/cinder_whisper_mock_XXXXXX.hsaco";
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

int count_launches(const mock_hip_state *s, const char *name)
{
	int n = 0;
	for (int i = 0; i < s->launch_log_count; ++i) {
		if (std::strcmp(s->launch_log[i].name, name) == 0)
			++n;
	}
	return n;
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

void run_mock_case(const MockCtx &mc, WhisperCase &c)
{
	std::printf("[mock] HipWhisperBackend: %s (n_mels=%u, tied=%d)\n", c.name.c_str(),
	            c.cfg.num_mel_bins, c.cfg.tied_embeddings ? 1 : 0);

	mc.reset_state();
	mock_hip_state *s = mc.get_state();
	std::string err;

	auto be = create_hip_whisper_backend();
	REQUIRE(be != nullptr);
	CHECK(std::strcmp(be->name(), "hip") == 0);

	/* Calling encode_mel / decode_tokens / debug_copy before init fails with -EINVAL. */
	{
		std::vector<float> tmp;
		CHECK_EQ(be->encode_mel(c.mel.data(), c.cfg.num_mel_bins, c.mel_frames, &err),
		         -EINVAL);
		CHECK_EQ(be->decode_tokens(c.prompt.data(), 1u, 0u, tmp, &err), -EINVAL);
		CHECK_EQ(be->debug_copy_encoder_hidden(tmp, &err), -EINVAL);
	}

	REQUIRE(be->init(c.store, c.cfg, &err) == 0);
	CHECK_EQ(s->module_load_count, 1);
	CHECK(s->active_allocs > 0);
	CHECK(s->h2d_memcpy_count > 0);
	CHECK(s->h2d_memcpy_bytes > 0u);
	CHECK_EQ(s->pending_async_ops, 0);

	static const char *const kExpectedKernels[] = {
		"whisper_conv1d_gelu_f16",  "whisper_add_pos_f16",
		"whisper_embed_tokens_f16", "whisper_layernorm_f16",
		"whisper_gemm_bias_f16",    "whisper_gemv_bias_f16",
		"whisper_mha_encoder_f16",  "whisper_mha_self_causal_f16",
		"whisper_mha_cross_f16",    "whisper_lm_head_f16",
	};
	for (const char *kname : kExpectedKernels)
		CHECK(function_resolved(mc, kname));

	/* decode_tokens / debug_copy before encode_mel fail with -EINVAL. */
	{
		std::vector<float> tmp;
		CHECK_EQ(be->decode_tokens(c.prompt.data(), 1u, 0u, tmp, &err), -EINVAL);
		CHECK_EQ(be->debug_copy_encoder_hidden(tmp, &err), -EINVAL);
	}

	/* Invalid encode_mel arguments fail with -EINVAL. */
	CHECK_EQ(be->encode_mel(nullptr, c.cfg.num_mel_bins, c.mel_frames, &err), -EINVAL);
	CHECK_EQ(be->encode_mel(c.mel.data(), c.cfg.num_mel_bins - 1u, c.mel_frames, &err),
	         -EINVAL);
	CHECK_EQ(be->encode_mel(c.mel.data(), c.cfg.num_mel_bins, 0u, &err), -EINVAL);
	CHECK_EQ(be->encode_mel(c.mel.data(), c.cfg.num_mel_bins,
	                        c.cfg.max_source_positions * 2u + 5u, &err),
	         -EINVAL);

	/* 1. encode_mel */
	s->launch_log_count = 0;
	s->copy_log_count = 0;
	const int memset_before_enc = s->memset_count;
	REQUIRE(be->encode_mel(c.mel.data(), c.cfg.num_mel_bins, c.mel_frames, &err) == 0);
	CHECK_EQ(s->pending_async_ops, 0);
	CHECK_EQ(s->free_while_async_pending, 0);
	CHECK_EQ(count_launches(s, "whisper_conv1d_gelu_f16"), 2);
	CHECK_EQ(count_launches(s, "whisper_add_pos_f16"), 1);
	CHECK_EQ(count_launches(s, "whisper_layernorm_f16"),
	         static_cast<int>(c.cfg.encoder_layers * 2u + 1u));
	CHECK_EQ(count_launches(s, "whisper_mha_encoder_f16"),
	         static_cast<int>(c.cfg.encoder_layers));
	CHECK_EQ(count_launches(s, "whisper_gemm_bias_f16"),
	         static_cast<int>(c.cfg.encoder_layers * 6u + c.cfg.decoder_layers * 2u));
	CHECK(count_copies_kind(s, MOCK_HIP_COPY_H2D) >= 1);
	CHECK_EQ(s->memset_count - memset_before_enc, static_cast<int>(c.cfg.decoder_layers * 2u));

	/* Second encode_mel of the same frame count reuses all encoder scratch (zero new mallocs). */
	const int allocs_after_first_enc = s->malloc_count;
	REQUIRE(be->encode_mel(c.mel.data(), c.cfg.num_mel_bins, c.mel_frames, &err) == 0);
	CHECK_EQ(s->malloc_count, allocs_after_first_enc);

	/* 2. debug_copy_encoder_hidden */
	s->copy_log_count = 0;
	std::vector<float> enc_hidden;
	REQUIRE(be->debug_copy_encoder_hidden(enc_hidden, &err) == 0);
	CHECK_EQ(enc_hidden.size(), static_cast<size_t>(c.enc_frames) * c.cfg.d_model);
	CHECK_EQ(count_copies_kind(s, MOCK_HIP_COPY_D2H), 1);
	CHECK_EQ(s->pending_async_ops, 0);

	/* 3. Multi-token prefill decode_tokens (n_tokens = 4 -> uses GEMM) */
	s->launch_log_count = 0;
	s->copy_log_count = 0;
	std::vector<float> logits;
	REQUIRE(be->decode_tokens(c.prompt.data(), static_cast<uint32_t>(c.prompt.size()), 0u,
	                          logits, &err) == 0);
	CHECK_EQ(logits.size(), c.cfg.vocab_size);
	CHECK_EQ(s->pending_async_ops, 0);
	CHECK_EQ(count_launches(s, "whisper_embed_tokens_f16"), 1);
	CHECK_EQ(count_launches(s, "whisper_gemm_bias_f16"),
	         static_cast<int>(c.cfg.decoder_layers * 8u));
	CHECK_EQ(count_launches(s, "whisper_gemv_bias_f16"), 0);
	CHECK_EQ(count_launches(s, "whisper_mha_self_causal_f16"),
	         static_cast<int>(c.cfg.decoder_layers));
	CHECK_EQ(count_launches(s, "whisper_mha_cross_f16"),
	         static_cast<int>(c.cfg.decoder_layers));
	CHECK_EQ(count_launches(s, "whisper_layernorm_f16"),
	         static_cast<int>(c.cfg.decoder_layers * 3u + 1u));
	CHECK_EQ(count_launches(s, "whisper_lm_head_f16"), 1);
	CHECK_EQ(count_copies_kind(s, MOCK_HIP_COPY_H2D), 1);
	CHECK_EQ(count_copies_kind(s, MOCK_HIP_COPY_D2H), 1);

	/* 4. Single-token step decode_tokens (n_tokens = 1 -> uses GEMV, zero new mallocs) */
	const int allocs_after_prefill = s->malloc_count;
	for (uint32_t i = 0u; i < c.step_tokens.size(); ++i) {
		s->launch_log_count = 0;
		const uint32_t pos = static_cast<uint32_t>(c.prompt.size()) + i;
		REQUIRE(be->decode_tokens(&c.step_tokens[i], 1u, pos, logits, &err) == 0);
		CHECK_EQ(s->malloc_count, allocs_after_prefill);
		CHECK_EQ(count_launches(s, "whisper_gemv_bias_f16"),
		         static_cast<int>(c.cfg.decoder_layers * 8u));
		CHECK_EQ(count_launches(s, "whisper_gemm_bias_f16"), 0);
		CHECK_EQ(count_launches(s, "whisper_lm_head_f16"), 1);
	}

	/* 5. Invalid decode_tokens args */
	CHECK_EQ(be->decode_tokens(nullptr, 1u, 0u, logits, &err), -EINVAL);
	CHECK_EQ(be->decode_tokens(c.prompt.data(), 0u, 0u, logits, &err), -EINVAL);
	CHECK_EQ(be->decode_tokens(c.prompt.data(), 1u, c.cfg.max_target_positions, logits, &err),
	         -EINVAL);
	const int32_t neg_tok = -1;
	const int32_t oob_tok = static_cast<int32_t>(c.cfg.vocab_size);
	CHECK_EQ(be->decode_tokens(&neg_tok, 1u, 0u, logits, &err), -EINVAL);
	CHECK_EQ(be->decode_tokens(&oob_tok, 1u, 0u, logits, &err), -EINVAL);

	/* 6. reset_decoder_kv + replay without re-encoding mel */
	const int memset_before_reset = s->memset_count;
	const int allocs_before_reset = s->malloc_count;
	be->reset_decoder_kv();
	CHECK_EQ(s->memset_count - memset_before_reset,
	         static_cast<int>(c.cfg.decoder_layers * 2u));
	CHECK_EQ(s->pending_async_ops, 0);
	s->launch_log_count = 0;
	REQUIRE(be->decode_tokens(c.prompt.data(), static_cast<uint32_t>(c.prompt.size()), 0u,
	                          logits, &err) == 0);
	CHECK_EQ(s->malloc_count, allocs_before_reset);
	CHECK_EQ(count_launches(s, "whisper_mha_cross_f16"),
	         static_cast<int>(c.cfg.decoder_layers));

	/* 7. Teardown releases all device buffers and module handle cleanly */
	be.reset();
	CHECK_EQ(s->active_allocs, 0);
	CHECK_EQ(s->module_unload_count, s->module_load_count);
	CHECK_EQ(s->free_while_async_pending, 0);
}

void run_mock_error_rollback(const MockCtx &mc, WhisperCase &c)
{
	std::printf("[mock] HipWhisperBackend: error rollback & invalid init\n");
	mock_hip_state *s = mc.get_state();
	std::string err;

	/* Invalid WhisperConfig & head_dim > 256 */
	{
		mc.reset_state();
		auto be = create_hip_whisper_backend();
		WhisperConfig bad = c.cfg;
		bad.d_model = 0u;
		CHECK_EQ(be->init(c.store, bad, &err), -EINVAL);
		CHECK_EQ(s->active_allocs, 0);

		WhisperConfig big_hd = c.cfg;
		big_hd.d_model = 512u;
		big_hd.encoder_attention_heads = 1u;
		big_hd.decoder_attention_heads = 1u;
		CHECK_EQ(be->init(c.store, big_hd, &err), -EINVAL);
		CHECK_EQ(s->active_allocs, 0);
	}

	/* Injected hipMalloc failures mid-init roll back all allocations and unload module */
	for (int fail_at : {0, 1, 5, 25}) {
		mc.reset_state();
		auto be = create_hip_whisper_backend();
		s->fail_malloc_after = fail_at;
		CHECK(be->init(c.store, c.cfg, &err) != 0);
		s->fail_malloc_after = -1;
		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
	}

	/* Injected hipModuleGetFunction failure rolls back cleanly */
	{
		mc.reset_state();
		auto be = create_hip_whisper_backend();
		s->fail_get_fn_index = 4;
		CHECK(be->init(c.store, c.cfg, &err) != 0);
		s->fail_get_fn_index = -1;
		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
	}

	/* Injected hipMalloc failure during encode_mel leaves zero leaks */
	{
		mc.reset_state();
		auto be = create_hip_whisper_backend();
		REQUIRE(be->init(c.store, c.cfg, &err) == 0);
		s->fail_malloc_after = 2;
		CHECK(be->encode_mel(c.mel.data(), c.cfg.num_mel_bins, c.mel_frames, &err) != 0);
		s->fail_malloc_after = -1;
		std::vector<float> tmp;
		CHECK_EQ(be->decode_tokens(c.prompt.data(), 1u, 0u, tmp, &err), -EINVAL);
		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
		CHECK_EQ(s->free_while_async_pending, 0);
	}

	/* Injected hipModuleLaunchKernel failure during encode_mel & decode_tokens */
	{
		mc.reset_state();
		auto be = create_hip_whisper_backend();
		REQUIRE(be->init(c.store, c.cfg, &err) == 0);
		s->fail_launch_after = 3;
		CHECK(be->encode_mel(c.mel.data(), c.cfg.num_mel_bins, c.mel_frames, &err) != 0);
		s->fail_launch_after = -1;
		CHECK_EQ(s->pending_async_ops, 0);

		/* Succeed encode_mel, then inject launch failure in decode_tokens */
		REQUIRE(be->encode_mel(c.mel.data(), c.cfg.num_mel_bins, c.mel_frames, &err) == 0);
		s->fail_launch_after = 5;
		std::vector<float> logits;
		CHECK(be->decode_tokens(c.prompt.data(), static_cast<uint32_t>(c.prompt.size()), 0u,
		                        logits, &err) != 0);
		s->fail_launch_after = -1;
		CHECK(logits.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		be.reset();
		CHECK_EQ(s->active_allocs, 0);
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

	mc.set_signature("whisper_conv1d_gelu_f16", "ppppuuuuu");
	mc.set_signature("whisper_gemm_bias_f16", "ppppuuuuuu");
	mc.set_signature("whisper_gemv_bias_f16", "ppppuuuuu");
	mc.set_signature("whisper_mha_encoder_f16", "ppppuuuf");
	mc.set_signature("whisper_mha_self_causal_f16", "ppppuuuuuf");
	mc.set_signature("whisper_mha_cross_f16", "ppppuuuf");
	mc.set_signature("whisper_lm_head_f16", "pppuu");

	auto c80 = make_whisper_case("80mel_tied", 80u, true, 64u, 4u, 128u, 2u, 2u, 32u, 24u, 64u,
	                             32u, 100u);
	auto c128 = make_whisper_case("128mel_untied", 128u, false, 64u, 4u, 128u, 2u, 2u, 32u, 24u,
	                              75u, 45u, 5000u);
	run_mock_case(mc, *c80);
	run_mock_case(mc, *c128);
	run_mock_error_rollback(mc, *c80);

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

bool run_live_case(WhisperCase &c)
{
	std::string err;
	auto cpu = create_cpu_whisper_backend();
	auto hip = create_hip_whisper_backend();
	if (!cpu || !hip) {
		g_failures++;
		return false;
	}

	const int hip_rc = hip->init(c.store, c.cfg, &err);
	if (hip_rc == -ENODEV) {
		std::printf("[SKIP] test_engine_whisper_hip live parity: %s\n", err.c_str());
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
	if (!check_ok(cpu->encode_mel(c.mel.data(), c.cfg.num_mel_bins, c.mel_frames, &err),
	              "cpu->encode_mel") ||
	    !check_ok(hip->encode_mel(c.mel.data(), c.cfg.num_mel_bins, c.mel_frames, &err),
	              "hip->encode_mel")) {
		return true;
	}

	std::vector<float> enc_cpu, enc_hip;
	if (!check_ok(cpu->debug_copy_encoder_hidden(enc_cpu, &err), "cpu->debug_copy") ||
	    !check_ok(hip->debug_copy_encoder_hidden(enc_hip, &err), "hip->debug_copy")) {
		return true;
	}
	check_parity((c.name + " enc_hidden").c_str(), enc_hip, enc_cpu, false);

	/* Multi-token prefill parity */
	std::vector<float> log_cpu, log_hip;
	if (!check_ok(cpu->decode_tokens(c.prompt.data(), static_cast<uint32_t>(c.prompt.size()),
	                                 0u, log_cpu, &err),
	              "cpu->decode_tokens(prefill)") ||
	    !check_ok(hip->decode_tokens(c.prompt.data(), static_cast<uint32_t>(c.prompt.size()),
	                                 0u, log_hip, &err),
	              "hip->decode_tokens(prefill)")) {
		return true;
	}
	check_parity((c.name + " prefill logits").c_str(), log_hip, log_cpu, true);

	/* Single-token decode step parity */
	for (uint32_t i = 0u; i < c.step_tokens.size(); ++i) {
		const uint32_t pos = static_cast<uint32_t>(c.prompt.size()) + i;
		if (!check_ok(cpu->decode_tokens(&c.step_tokens[i], 1u, pos, log_cpu, &err),
		              "cpu->decode_tokens(step)") ||
		    !check_ok(hip->decode_tokens(&c.step_tokens[i], 1u, pos, log_hip, &err),
		              "hip->decode_tokens(step)")) {
			return true;
		}
		check_parity((c.name + " step_" + std::to_string(i)).c_str(), log_hip, log_cpu,
		             true);
	}

	/* reset_decoder_kv + replay parity */
	cpu->reset_decoder_kv();
	hip->reset_decoder_kv();
	if (!check_ok(cpu->decode_tokens(c.prompt.data(), static_cast<uint32_t>(c.prompt.size()),
	                                 0u, log_cpu, &err),
	              "cpu->decode_tokens(replay)") ||
	    !check_ok(hip->decode_tokens(c.prompt.data(), static_cast<uint32_t>(c.prompt.size()),
	                                 0u, log_hip, &err),
	              "hip->decode_tokens(replay)")) {
		return true;
	}
	check_parity((c.name + " replay logits").c_str(), log_hip, log_cpu, true);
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
			std::fprintf(stderr, "FAIL test_engine_whisper_hip --mock (%d failures)\n",
			             g_failures);
			return 1;
		}
		std::printf("[PASS] test_engine_whisper_hip --mock: lifecycle, kernels, rollback, "
		            "zero leaks\n");
		return 0;
	}

	auto c80 = make_whisper_case("80mel_tied", 80u, true, 128u, 4u, 256u, 2u, 2u, 32u, 24u, 75u,
	                             45u, 200u);
	if (!run_live_case(*c80))
		return 0;
	auto c128 = make_whisper_case("128mel_untied", 128u, false, 64u, 2u, 192u, 2u, 2u, 32u, 24u,
	                              96u, 32u, 7000u);
	run_live_case(*c128);

	if (g_failures > 0) {
		std::fprintf(stderr, "FAIL test_engine_whisper_hip (%d failures)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_whisper_hip: live R9700 HIP-vs-CPU parity passed\n");
	return 0;
}
