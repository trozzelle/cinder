/*
 * Cinder: tests/test_engine_vision_ws1e_hip.cpp
 *
 * Offline mock-HIP & ASan/UBSan tests for WS-1E PR 2b (Gemma 4 & Llama 4 HIP Vision Towers +
 * SWA blockwise bidirectional masking in HipBackend):
 *   1. All 19 HipVisionBackend kernel symbol resolutions (including WS-1E kernels)
 *   2. Gemma 4 unclipped ViT dispatch sequence, arguments, memory accounting, scratch reuse & teardown
 *   3. Gemma 4 clipped (ClippableLinear) ViT dispatch sequence: input/output clamp, split QKV scatter,
 *      QKV RMSNorm, axial NeoX 2D RoPE (rope_mode=1), scale=1.0 attention, GeGLU-tanh, avg-pool*sqrt(D),
 *      standardize, weightless RMSNorm, input_proj
 *   4. Llama 4 multi-tile ViT dispatch sequence: per-tile CLS append/drop, LearnedFixed1D pos_embed,
 *      pre/post LayerNorm, complex 2D RoPE (rope_mode=2), PixelShuffle(0.5), 2-stage GELU adapter + proj
 *   5. HipBackend::set_bidir_attention_spans() SWA vs global forwarding on both FlashAttention
 *      (gqa_attention_paged_flash_d64) and scalar prefill (gqa_attention_paged), transient clear,
 *      mismatch -EINVAL, graph bypass on 1-token bidir span, reset_state() & batched clear, zero leaks
 */
#include "artifact_paths.h"
#include "backend.h"
#include "mock_hip.h"
#include "model_store.h"
#include "vision_backend.h"
#include "vision_config.h"
#include "vision_preprocess.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <memory>
#include <string>
#include <unistd.h>
#include <unordered_map>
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

float u32_bits_to_f32(unsigned long long v)
{
	const uint32_t u = static_cast<uint32_t>(v);
	return std::bit_cast<float>(u);
}

class SyntheticStore : public ModelStore
{
public:
	ModelConfig model_cfg;
	VisionConfig vis_cfg;
	bool has_vis = false;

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
		for (size_t i = 0u; i < dims.size() && i < 4u; i++)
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
		return has_vis;
	}
	int parse_vision_config(VisionConfig &out, std::string *err) const override
	{
		if (!has_vis) {
			if (err)
				*err = "no vision";
			return -ENOTSUP;
		}
		out = vis_cfg;
		return 0;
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
		std::vector<uint8_t> bytes;
		TensorView tv;
	};
	std::unordered_map<std::string, Entry> entries_;
};

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.05f)
{
	std::vector<float> v(n);
	uint32_t s = seed ^ 0x9E3779B9u;
	for (size_t i = 0u; i < n; i++) {
		s = s * 1664525u + 1013904223u;
		float f = static_cast<float>(static_cast<int32_t>(s >> 8) - (1 << 23)) /
		          static_cast<float>(1 << 23);
		v[i] = f * scale;
	}
	return v;
}

DecodedImage make_test_image(uint32_t w, uint32_t h)
{
	DecodedImage img;
	img.width = w;
	img.height = h;
	img.rgb.resize(static_cast<size_t>(w) * h * 3u);
	for (uint32_t y = 0u; y < h; y++) {
		for (uint32_t x = 0u; x < w; x++) {
			const size_t i = (static_cast<size_t>(y) * w + x) * 3u;
			img.rgb[i + 0u] = static_cast<uint8_t>((x * 7u + y * 3u) & 0xFFu);
			img.rgb[i + 1u] = static_cast<uint8_t>((x * 5u + y * 11u + 40u) & 0xFFu);
			img.rgb[i + 2u] = static_cast<uint8_t>((x * 13u + y * 2u + 90u) & 0xFFu);
		}
	}
	return img;
}

struct MockCtx {
	std::string path;
	void *dl = nullptr;
	mock_hip_state *(*get_state)() = nullptr;
	void (*reset_state)() = nullptr;
	const char *(*function_name)(int) = nullptr;
	int (*set_signature)(const char *, const char *) = nullptr;

	~MockCtx()
	{
		if (dl)
			dlclose(dl);
	}
};

std::string temp_hsaco_path()
{
	char tmpl[] = "/tmp/cinder_ws1e_hsaco_XXXXXX";
	int fd = ::mkstemp(tmpl);
	if (fd < 0)
		return {};
	std::vector<uint8_t> hdr(128u, 0u);
	hdr[0] = 0x7Fu;
	hdr[1] = 'E';
	hdr[2] = 'L';
	hdr[3] = 'F';
	const ssize_t wr = ::write(fd, hdr.data(), hdr.size());
	::close(fd);
	if (wr != static_cast<ssize_t>(hdr.size())) {
		::unlink(tmpl);
		return {};
	}
	return std::string(tmpl);
}

int count_launches(const mock_hip_state *s, const char *name)
{
	int n = 0;
	for (int i = 0; i < s->launch_log_count; i++)
		if (std::strcmp(s->launch_log[i].name, name) == 0)
			n++;
	return n;
}

int first_launch(const mock_hip_state *s, const char *name, int from = 0)
{
	for (int i = from; i < s->launch_log_count; i++)
		if (std::strcmp(s->launch_log[i].name, name) == 0)
			return i;
	return -1;
}

bool function_resolved(const MockCtx &mc, const char *name)
{
	const int n = mc.get_state()->get_fn_calls;
	for (int i = 0; i < n; i++)
		if (std::strcmp(mc.function_name(i), name) == 0)
			return true;
	return false;
}

size_t logged_alloc_bytes(const mock_hip_state *s)
{
	size_t n = 0u;
	for (int i = 0; i < s->alloc_log_count; i++)
		n += s->alloc_log[i].bytes;
	return n;
}

/* ------------------------------------------------------------------ */
/* Gemma 4 & Llama 4 synthetic Vision cases                           */
/* ------------------------------------------------------------------ */

struct VisionCase {
	std::string name;
	SyntheticStore st;
	VisionConfig vc;
	PreprocessedImage prep;
};

std::unique_ptr<VisionCase> make_gemma4_case(bool use_clipped)
{
	auto c = std::make_unique<VisionCase>();
	c->name = use_clipped ? "gemma4_clipped" : "gemma4_unclipped";
	const uint32_t D = 16u, I = 24u, O = 20u, H = 2u, hd = 8u, P = 4u, K = 2u, pos_size = 8u;
	const uint32_t patch_dim = 3u * P * P;

	VisionConfig &vc = c->vc;
	vc.arch = VisionArch::Gemma4;
	vc.norm_kind = VisionNormKind::RmsNorm;
	vc.act_kind = VisionActKind::GeluTanhGated;
	vc.pos_embed_kind = VisionPosEmbedKind::Learned2DAxialSum;
	vc.projector_kind = VisionProjectorKind::Gemma4PoolRmsProj;
	vc.has_qkv_bias = false;
	vc.has_mlp_bias = false;
	vc.has_patch_bias = false;
	vc.has_4_norms = true;
	vc.has_qk_norm = true;
	vc.has_v_norm_weightless = true;
	vc.use_clipped_linears = use_clipped;
	vc.standardize = true;
	vc.depth = 2u;
	vc.hidden_size = D;
	vc.intermediate_size = I;
	vc.out_hidden_size = O;
	vc.num_heads = H;
	vc.patch_size = P;
	vc.spatial_merge_size = K;
	vc.pooling_kernel_size = K;
	vc.default_output_length = 4u;
	vc.num_position_embeddings = pos_size;
	vc.rope_theta = 100.0f;
	vc.norm_eps = 1e-6f;
	vc.attn_scale_override = 1.0f;
	c->st.vis_cfg = vc;
	c->st.has_vis = true;

	c->st.add_f32("vision.patch_embed.weight", {patch_dim, D}, det_weights(D * patch_dim, 10u));
	c->st.add_f32("vision.pos_embed.weight", {D, 2u * pos_size},
	              det_weights(2u * pos_size * D, 11u));
	for (uint32_t l = 0u; l < vc.depth; l++) {
		const std::string p = "vision.blk." + std::to_string(l) + ".";
		c->st.add_f32(p + "ln1.weight", {D}, std::vector<float>(D, 1.0f));
		c->st.add_f32(p + "post_attn_ln.weight", {D}, std::vector<float>(D, 1.0f));
		c->st.add_f32(p + "ln2.weight", {D}, std::vector<float>(D, 1.0f));
		c->st.add_f32(p + "post_ffn_ln.weight", {D}, std::vector<float>(D, 1.0f));
		c->st.add_f32(p + "attn_q.weight", {D, D}, det_weights(D * D, 20u + l * 10u));
		c->st.add_f32(p + "attn_k.weight", {D, D}, det_weights(D * D, 21u + l * 10u));
		c->st.add_f32(p + "attn_v.weight", {D, D}, det_weights(D * D, 22u + l * 10u));
		c->st.add_f32(p + "attn_out.weight", {D, D}, det_weights(D * D, 23u + l * 10u));
		c->st.add_f32(p + "attn_q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		c->st.add_f32(p + "attn_k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		c->st.add_f32(p + "mlp_gate.weight", {D, I}, det_weights(D * I, 24u + l * 10u));
		c->st.add_f32(p + "mlp_up.weight", {D, I}, det_weights(D * I, 25u + l * 10u));
		c->st.add_f32(p + "mlp_fc2.weight", {I, D}, det_weights(I * D, 26u + l * 10u));
		if (use_clipped) {
			c->st.add_f32(p + "attn_q.input_min", {1u}, {-0.5f});
			c->st.add_f32(p + "attn_q.input_max", {1u}, {0.5f});
			c->st.add_f32(p + "attn_q.output_min", {1u}, {-0.75f});
			c->st.add_f32(p + "attn_q.output_max", {1u}, {0.75f});
			c->st.add_f32(p + "attn_k.input_min", {1u}, {-0.4f});
			c->st.add_f32(p + "attn_k.input_max", {1u}, {0.4f});
			c->st.add_f32(p + "attn_out.output_min", {1u}, {-0.6f});
			c->st.add_f32(p + "attn_out.output_max", {1u}, {0.6f});
			c->st.add_f32(p + "mlp_gate.input_min", {1u}, {-0.3f});
			c->st.add_f32(p + "mlp_gate.input_max", {1u}, {0.3f});
			c->st.add_f32(p + "mlp_fc2.output_min", {1u}, {-0.8f});
			c->st.add_f32(p + "mlp_fc2.output_max", {1u}, {0.8f});
		}
	}
	c->st.add_f32("vision.std_bias", {D}, det_weights(D, 30u));
	c->st.add_f32("vision.std_scale", {D}, std::vector<float>(D, 1.5f));
	c->st.add_f32("vision.merger.input_proj.weight", {D, O}, det_weights(D * O, 31u));

	DecodedImage img = make_test_image(16u, 16u);
	std::string err;
	if (vision_preprocess_image(vc, img, VisionDetailLevel::Auto, c->prep, &err) != 0)
		std::fprintf(stderr, "preprocess gemma4 failed: %s\n", err.c_str());
	return c;
}

std::unique_ptr<VisionCase> make_llama4_case()
{
	auto c = std::make_unique<VisionCase>();
	c->name = "llama4_multitile";
	const uint32_t S = 16u, P = 4u, m = 2u, D = 16u, I = 24u, H = 2u;
	const uint32_t patch_seg = (S / P) * (S / P); /* 16 */
	const uint32_t seg_len = patch_seg + 1u;      /* 17 (+CLS) */
	const uint32_t patch_dim = 3u * P * P;
	const uint32_t ad_in = m * m * D; /* 64 */
	const uint32_t ad_mid = 20u;
	const uint32_t ad_out = 18u;
	const uint32_t O = 14u;

	VisionConfig &vc = c->vc;
	vc.arch = VisionArch::Llama4;
	vc.norm_kind = VisionNormKind::LayerNorm;
	vc.act_kind = VisionActKind::GeluExact;
	vc.pos_embed_kind = VisionPosEmbedKind::LearnedFixed1D;
	vc.projector_kind = VisionProjectorKind::Llama4PixelShuffleProj;
	vc.has_pre_norm = true;
	vc.has_post_norm = true;
	vc.has_qkv_bias = true;
	vc.has_mlp_bias = true;
	vc.has_patch_bias = false;
	vc.has_cls_token_end = true;
	vc.depth = 2u;
	vc.hidden_size = D;
	vc.intermediate_size = I;
	vc.out_hidden_size = O;
	vc.num_heads = H;
	vc.patch_size = P;
	vc.image_size = S;
	vc.spatial_merge_size = m;
	vc.max_tiles = 16u;
	vc.num_position_embeddings = seg_len;
	vc.rope_theta = 10000.0f;
	vc.norm_eps = 1e-5f;
	c->st.vis_cfg = vc;
	c->st.has_vis = true;

	c->st.add_f32("vision.patch_embed.weight", {patch_dim, D}, det_weights(D * patch_dim, 50u));
	c->st.add_f32("vision.class_embed.weight", {D}, det_weights(D, 51u));
	c->st.add_f32("vision.pos_embed.weight", {D, seg_len}, det_weights(seg_len * D, 52u));
	c->st.add_f32("vision.pre_ln.weight", {D}, std::vector<float>(D, 1.0f));
	c->st.add_f32("vision.pre_ln.bias", {D}, std::vector<float>(D, 0.0f));
	c->st.add_f32("vision.post_ln.weight", {D}, std::vector<float>(D, 1.0f));
	c->st.add_f32("vision.post_ln.bias", {D}, std::vector<float>(D, 0.0f));
	for (uint32_t l = 0u; l < vc.depth; l++) {
		const std::string p = "vision.blk." + std::to_string(l) + ".";
		c->st.add_f32(p + "ln1.weight", {D}, std::vector<float>(D, 1.0f));
		c->st.add_f32(p + "ln1.bias", {D}, std::vector<float>(D, 0.0f));
		c->st.add_f32(p + "ln2.weight", {D}, std::vector<float>(D, 1.0f));
		c->st.add_f32(p + "ln2.bias", {D}, std::vector<float>(D, 0.0f));
		c->st.add_f32(p + "attn_q.weight", {D, D}, det_weights(D * D, 60u + l * 10u));
		c->st.add_f32(p + "attn_q.bias", {D}, det_weights(D, 61u + l * 10u));
		c->st.add_f32(p + "attn_k.weight", {D, D}, det_weights(D * D, 62u + l * 10u));
		c->st.add_f32(p + "attn_k.bias", {D}, det_weights(D, 63u + l * 10u));
		c->st.add_f32(p + "attn_v.weight", {D, D}, det_weights(D * D, 64u + l * 10u));
		c->st.add_f32(p + "attn_v.bias", {D}, det_weights(D, 65u + l * 10u));
		c->st.add_f32(p + "attn_out.weight", {D, D}, det_weights(D * D, 66u + l * 10u));
		c->st.add_f32(p + "attn_out.bias", {D}, det_weights(D, 67u + l * 10u));
		c->st.add_f32(p + "mlp_fc1.weight", {D, I}, det_weights(D * I, 68u + l * 10u));
		c->st.add_f32(p + "mlp_fc1.bias", {I}, det_weights(I, 69u + l * 10u));
		c->st.add_f32(p + "mlp_fc2.weight", {I, D}, det_weights(I * D, 70u + l * 10u));
		c->st.add_f32(p + "mlp_fc2.bias", {D}, det_weights(D, 71u + l * 10u));
	}
	c->st.add_f32("vision.adapter.fc1.weight", {ad_in, ad_mid},
	              det_weights(ad_mid * ad_in, 80u));
	c->st.add_f32("vision.adapter.fc2.weight", {ad_mid, ad_out},
	              det_weights(ad_out * ad_mid, 81u));
	c->st.add_f32("vision.merger.fc1.weight", {ad_out, O}, det_weights(O * ad_out, 82u));

	/* 32x16 -> 1x2 local tiles + 1 global tile = 3 tiles */
	DecodedImage img = make_test_image(32u, 16u);
	std::string err;
	if (vision_preprocess_image(vc, img, VisionDetailLevel::Auto, c->prep, &err) != 0)
		std::fprintf(stderr, "preprocess llama4 failed: %s\n", err.c_str());
	return c;
}

/* ------------------------------------------------------------------ */
/* Vision mock tests                                                  */
/* ------------------------------------------------------------------ */

void test_mock_vision_ws1e(const MockCtx &mc)
{
	::setenv("CINDER_HIP_LIB", mc.path.c_str(), 1);
	const std::string hsaco = temp_hsaco_path();
	REQUIRE(!hsaco.empty());
	::setenv("CINDER_HSACO", hsaco.c_str(), 1);

	mc.set_signature("vision_gemm_f16", "ppppuuuu");
	mc.set_signature("vision_rope_2d", "ppppuuuuu");
	mc.set_signature("vision_flash_attn_bidir", "ppuuuuf");
	mc.set_signature("vision_avg_pool_2d", "ppuuuuuf");
	mc.set_signature("vision_clamp_f32", "ppQff");
	mc.set_signature("vision_scatter_qkv_part", "ppuuu");
	mc.set_signature("vision_qkv_rmsnorm_f32", "pppuuuuuf");
	mc.set_signature("vision_geglu_tanh", "pppQ");
	mc.set_signature("vision_standardize_f32", "ppppuu");
	mc.set_signature("vision_cls_append", "pppuuu");
	mc.set_signature("vision_cls_drop", "ppuuu");
	mc.set_signature("vision_pixel_shuffle_2d", "ppuuuuu");

	/* 1. Gemma 4 unclipped */
	{
		std::printf("[mock] HipVisionBackend Gemma 4 unclipped\n");
		auto c = make_gemma4_case(false);
		auto cpu = create_cpu_vision_backend();
		std::string err;
		VisionOutput ref;
		REQUIRE(cpu->load(c->st, c->vc, &err) == 0);
		REQUIRE(cpu->encode(c->prep, ref, &err) == 0);

		mc.reset_state();
		mock_hip_state *s = mc.get_state();
		auto hip = create_hip_vision_backend();
		REQUIRE(hip != nullptr);
		REQUIRE(hip->load(c->st, c->vc, &err) == 0);
		CHECK_EQ(hip->memory_bytes(), logged_alloc_bytes(s));

		/* Verify all 19 kernel symbols (including all WS-1E kernels) were resolved. */
		const char *kExpectedSyms[] = {
			"vision_gemm_f16",         "vision_layernorm",        "vision_rmsnorm",
			"vision_rope_2d",          "vision_flash_attn_bidir", "vision_gelu_tanh",
			"vision_gelu_exact",       "vision_swiglu",           "vision_add_residual",
			"vision_avg_pool_2d",      "vision_unfold_merge",     "vision_clamp_f32",
			"vision_scatter_qkv_part", "vision_qkv_rmsnorm_f32",  "vision_geglu_tanh",
			"vision_standardize_f32",  "vision_cls_append",       "vision_cls_drop",
			"vision_pixel_shuffle_2d",
		};
		for (const char *sym : kExpectedSyms)
			CHECK(function_resolved(mc, sym));

		s->launch_log_count = 0;
		VisionOutput out;
		REQUIRE(hip->encode(c->prep, out, &err) == 0);
		CHECK_EQ(out.n_tokens, ref.n_tokens);
		CHECK_EQ(out.d_model, ref.d_model);
		CHECK_EQ(out.grid_t, ref.grid_t);
		CHECK_EQ(out.grid_h, ref.grid_h);
		CHECK_EQ(out.grid_w, ref.grid_w);
		CHECK_EQ(hip->memory_bytes(), logged_alloc_bytes(s));
		CHECK_EQ(s->pending_async_ops, 0);

		/* Unclipped Gemma 4: 1 patch_embed + 2*(fused qkv + out + gate + up + down) + 1 input_proj = 12 */
		CHECK_EQ(count_launches(s, "vision_gemm_f16"), 12);
		CHECK_EQ(count_launches(s, "vision_clamp_f32"), 0);
		CHECK_EQ(count_launches(s, "vision_scatter_qkv_part"), 0);
		CHECK_EQ(count_launches(s, "vision_qkv_rmsnorm_f32"), 2);
		CHECK_EQ(count_launches(s, "vision_rope_2d"), 2);
		CHECK_EQ(count_launches(s, "vision_flash_attn_bidir"), 2);
		CHECK_EQ(count_launches(s, "vision_geglu_tanh"), 2);
		CHECK_EQ(count_launches(s, "vision_swiglu"), 0);
		CHECK_EQ(count_launches(s, "vision_rmsnorm"),
		         9); /* 2*4 block norms + 1 projector norm */
		CHECK_EQ(count_launches(s, "vision_avg_pool_2d"), 1);
		CHECK_EQ(count_launches(s, "vision_standardize_f32"), 1);

		const int qkv_n = first_launch(s, "vision_qkv_rmsnorm_f32");
		REQUIRE(qkv_n >= 0);
		CHECK(s->launch_log[qkv_n].args[1] != 0ull); /* q_norm_w */
		CHECK(s->launch_log[qkv_n].args[2] != 0ull); /* k_norm_w */
		CHECK_EQ(s->launch_log[qkv_n].args[7], 1);   /* v_weightless */

		const int r_idx = first_launch(s, "vision_rope_2d");
		REQUIRE(r_idx >= 0);
		CHECK_EQ(s->launch_log[r_idx].args[8], 1); /* rope_mode = 1 (Gemma 4 axial NeoX) */

		const int a_idx = first_launch(s, "vision_flash_attn_bidir");
		REQUIRE(a_idx >= 0);
		CHECK(std::fabs(u32_bits_to_f32(s->launch_log[a_idx].args[6]) - 1.0f) < 1e-6f);

		const int p_idx = first_launch(s, "vision_avg_pool_2d");
		REQUIRE(p_idx >= 0);
		CHECK(std::fabs(u32_bits_to_f32(s->launch_log[p_idx].args[7]) -
		                std::sqrt(static_cast<float>(c->vc.hidden_size))) < 1e-5f);

		const int st_idx = first_launch(s, "vision_standardize_f32");
		REQUIRE(st_idx >= 0);
		CHECK_EQ(s->launch_log[st_idx].args[4], 4);
		CHECK_EQ(s->launch_log[st_idx].args[5], c->vc.hidden_size);

		/* Scratch reuse on second encode: zero new hipMalloc calls. */
		const int allocs = s->malloc_count;
		VisionOutput out2;
		REQUIRE(hip->encode(c->prep, out2, &err) == 0);
		CHECK_EQ(s->malloc_count, allocs);

		hip->unload();
		CHECK_EQ(hip->memory_bytes(), 0);
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 2. Gemma 4 clipped (ClippableLinear) */
	{
		std::printf("[mock] HipVisionBackend Gemma 4 clipped\n");
		auto c = make_gemma4_case(true);
		std::string err;
		mc.reset_state();
		mock_hip_state *s = mc.get_state();
		auto hip = create_hip_vision_backend();
		REQUIRE(hip->load(c->st, c->vc, &err) == 0);
		s->launch_log_count = 0;

		VisionOutput out;
		REQUIRE(hip->encode(c->prep, out, &err) == 0);
		CHECK_EQ(out.n_tokens, 4);
		CHECK_EQ(out.d_model, c->vc.out_hidden_size);
		/* Split Q/K/V adds 2*2=4 extra GEMMs -> 16 GEMMs total + 6 scatter_qkv_part. */
		CHECK_EQ(count_launches(s, "vision_gemm_f16"), 16);
		CHECK_EQ(count_launches(s, "vision_scatter_qkv_part"), 6);
		/* Per block: q_in, q_out, k_in, o_out, gate_in, down_out = 6 clamps/block -> 12 clamps. */
		CHECK_EQ(count_launches(s, "vision_clamp_f32"), 12);

		const int cl0 = first_launch(s, "vision_clamp_f32");
		REQUIRE(cl0 >= 0);
		CHECK(std::fabs(u32_bits_to_f32(s->launch_log[cl0].args[3]) - (-0.5f)) < 1e-6f);
		CHECK(std::fabs(u32_bits_to_f32(s->launch_log[cl0].args[4]) - 0.5f) < 1e-6f);

		hip->unload();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 3. Llama 4 multi-tile */
	{
		std::printf("[mock] HipVisionBackend Llama 4 multi-tile\n");
		auto c = make_llama4_case();
		auto cpu = create_cpu_vision_backend();
		std::string err;
		VisionOutput ref;
		REQUIRE(cpu->load(c->st, c->vc, &err) == 0);
		REQUIRE(cpu->encode(c->prep, ref, &err) == 0);

		mc.reset_state();
		mock_hip_state *s = mc.get_state();
		auto hip = create_hip_vision_backend();
		REQUIRE(hip->load(c->st, c->vc, &err) == 0);
		s->launch_log_count = 0;

		VisionOutput out;
		REQUIRE(hip->encode(c->prep, out, &err) == 0);
		CHECK_EQ(out.n_tokens, ref.n_tokens); /* 12 */
		CHECK_EQ(out.d_model, ref.d_model);
		CHECK_EQ(out.grid_t, 3);
		CHECK_EQ(out.grid_h, 2);
		CHECK_EQ(out.grid_w, 2);
		CHECK_EQ(hip->memory_bytes(), logged_alloc_bytes(s));

		/* 1 patch_embed + 2*(qkv + out + fc1 + fc2) + 3 (adapter fc1/fc2 + llama4_proj) = 12 */
		CHECK_EQ(count_launches(s, "vision_gemm_f16"), 12);
		CHECK_EQ(count_launches(s, "vision_cls_append"), 1);
		CHECK_EQ(count_launches(s, "vision_cls_drop"), 1);
		CHECK_EQ(count_launches(s, "vision_pixel_shuffle_2d"), 1);
		/* pre_ln + 2*(ln1 + ln2) + post_ln = 6 */
		CHECK_EQ(count_launches(s, "vision_layernorm"), 6);
		CHECK_EQ(count_launches(s, "vision_rope_2d"), 2);
		CHECK_EQ(count_launches(s, "vision_flash_attn_bidir"), 2);
		/* 2*block mlp + 2*adapter (fc1 GELU + fc2 GELU) = 4 */
		CHECK_EQ(count_launches(s, "vision_gelu_exact"), 4);

		const int ca = first_launch(s, "vision_cls_append");
		REQUIRE(ca >= 0);
		CHECK_EQ(s->launch_log[ca].args[3], 3);  /* grid_t */
		CHECK_EQ(s->launch_log[ca].args[4], 16); /* patch_seg */
		CHECK_EQ(s->launch_log[ca].args[5], c->vc.hidden_size);

		const int r_idx = first_launch(s, "vision_rope_2d");
		REQUIRE(r_idx >= 0);
		CHECK_EQ(s->launch_log[r_idx].args[4], 51); /* N_enc = 3 * 17 */
		CHECK_EQ(s->launch_log[r_idx].args[8],
		         2); /* rope_mode = 2 (Llama 4 complex interleaved) */

		const int a_idx = first_launch(s, "vision_flash_attn_bidir");
		REQUIRE(a_idx >= 0);
		CHECK_EQ(s->launch_log[a_idx].args[2], 51); /* n_tokens */
		CHECK_EQ(s->launch_log[a_idx].args[3], 17); /* seg_len = 16 + 1 */

		const int cd = first_launch(s, "vision_cls_drop");
		REQUIRE(cd >= 0);
		CHECK_EQ(s->launch_log[cd].args[2], 3);
		CHECK_EQ(s->launch_log[cd].args[3], 16);

		const int ps = first_launch(s, "vision_pixel_shuffle_2d");
		REQUIRE(ps >= 0);
		CHECK_EQ(s->launch_log[ps].args[2], 3);
		CHECK_EQ(s->launch_log[ps].args[3], 4);
		CHECK_EQ(s->launch_log[ps].args[4], 4);
		CHECK_EQ(s->launch_log[ps].args[5], 2);

		hip->unload();
		CHECK_EQ(hip->memory_bytes(), 0);
		CHECK_EQ(s->active_allocs, 0);

		/* Mid-load OOM rollback leaves zero active allocations. */
		for (int fail_at : {0, 4, 12}) {
			auto h2 = create_hip_vision_backend();
			s->fail_malloc_after = fail_at;
			CHECK(h2->load(c->st, c->vc, &err) != 0);
			s->fail_malloc_after = -1;
			CHECK_EQ(s->active_allocs, 0);
		}
	}

	::unlink(hsaco.c_str());
	::unsetenv("CINDER_HSACO");
}

/* ------------------------------------------------------------------ */
/* HipBackend SWA bidirectional masking mock tests                    */
/* ------------------------------------------------------------------ */

std::unique_ptr<SyntheticStore> make_mixed_swa_global_llm()
{
	const uint32_t D = 128u, I = 256u, H = 2u, KVH = 2u, hd = 64u, V = 32u, L = 2u;
	auto st = std::make_unique<SyntheticStore>();
	ModelConfig &c = st->model_cfg;
	c.arch = ArchKind::Gemma4;
	c.arch_name = "gemma4";
	c.vocab_size = V;
	c.n_layers = L;
	c.d_model = D;
	c.d_ff = I;
	c.n_heads = H;
	c.n_kv_heads = KVH;
	c.head_dim = hd;
	c.rotary_dim = hd;
	c.max_seq_len = 64u;
	c.rms_eps = 1e-6f;
	c.rope_theta = 10000.0f;
	c.rope_neox = true;
	c.has_qk_norm = true;
	c.has_v_norm_weightless = true;
	c.has_post_norms = true;
	c.ffn_act = FfnActivation::GeGluTanh;
	c.attn_scale_override = 1.0f;
	c.sliding_window = 32u;
	c.layer_sliding_windows = {32u, 0u}; /* layer 0: SWA (W=32), layer 1: global (W=0) */
	c.layer_kinds = {LayerKind::FullAttention, LayerKind::FullAttention};

	st->add_f32("token_embd.weight", {D, V}, det_weights(D * V, 400u));
	st->add_f32("output_norm.weight", {D}, std::vector<float>(D, 1.0f));
	st->add_f32("output.weight", {D, V}, det_weights(D * V, 401u));
	for (uint32_t l = 0u; l < L; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		st->add_f32(p + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		st->add_f32(p + "post_attention_norm.weight", {D}, std::vector<float>(D, 1.0f));
		st->add_f32(p + "ffn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		st->add_f32(p + "post_ffw_norm.weight", {D}, std::vector<float>(D, 1.0f));
		st->add_f32(p + "attn_q.weight", {D, H * hd},
		            det_weights(D * H * hd, 410u + l * 10u));
		st->add_f32(p + "attn_k.weight", {D, KVH * hd},
		            det_weights(D * KVH * hd, 411u + l * 10u));
		st->add_f32(p + "attn_v.weight", {D, KVH * hd},
		            det_weights(D * KVH * hd, 412u + l * 10u));
		st->add_f32(p + "attn_output.weight", {H * hd, D},
		            det_weights(H * hd * D, 413u + l * 10u));
		st->add_f32(p + "attn_q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		st->add_f32(p + "attn_k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		st->add_f32(p + "ffn_gate.weight", {D, I}, det_weights(D * I, 414u + l * 10u));
		st->add_f32(p + "ffn_up.weight", {D, I}, det_weights(D * I, 415u + l * 10u));
		st->add_f32(p + "ffn_down.weight", {I, D}, det_weights(I * D, 416u + l * 10u));
	}
	return st;
}

void test_mock_hip_bidir_swa(const MockCtx &mc)
{
	std::printf("[mock] HipBackend::set_bidir_attention_spans SWA vs global forwarding\n");
	const std::string hsaco = temp_hsaco_path();
	REQUIRE(!hsaco.empty());

	mc.set_signature("gqa_attention_paged_flash_d64", "ppppppuuuuuuuuuuuffuupuup");
	mc.set_signature("gqa_attention_paged", "ppppppppuuuuuuuuuuuuuffuupuup");
	mc.reset_state();
	mock_hip_state *s = mc.get_state();

	auto st = make_mixed_swa_global_llm();
	{
		auto hip = create_hip_backend(mc.path, hsaco);
		REQUIRE(hip != nullptr);
		REQUIRE(hip->load_model(*st, st->model_cfg, 0u, 2u, true, true) == 0);
		KvPoolConfig kv;
		kv.max_seq_len = 64u;
		kv.max_slots = 2u;
		kv.kv_pool_tokens = 128u;
		kv.kv_type_k = KvCacheType::F16;
		kv.kv_type_v = KvCacheType::F16;
		REQUIRE(hip->alloc_state_paged(kv) == 0);

		/* 1. FlashAttention path (n = 16, Auto): SWA layer 0 gets bidir_max_k, global layer 1 gets nullptr. */
		REQUIRE(hip->set_matmul_path(MatmulPath::Auto) == 0);
		const std::vector<int32_t> toks16(16u, 3);
		const std::vector<uint32_t> mask16 = {0u, 1u, 5u,  5u,  5u,  5u,  6u,  7u,
		                                      8u, 9u, 13u, 13u, 13u, 13u, 14u, 15u};
		REQUIRE(hip->embed_tokens(toks16.data(), 16u) == 0);
		REQUIRE(hip->set_bidir_attention_spans(mask16.data(), 16u) == 0);
		s->launch_log_count = 0;
		REQUIRE(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 16u) == 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_flash_d64"), 2);
		const int f0 = first_launch(s, "gqa_attention_paged_flash_d64");
		const int f1 = first_launch(s, "gqa_attention_paged_flash_d64", f0 + 1);
		REQUIRE(f0 >= 0 && f1 >= 0);
		CHECK_EQ(s->launch_log[f0].args[19], 32); /* layer 0 sliding_window */
		CHECK(s->launch_log[f0].args[24] != 0ull);
		const uint32_t *dev_mask16 =
			reinterpret_cast<const uint32_t *>(s->launch_log[f0].args[24]);
		CHECK(std::memcmp(dev_mask16, mask16.data(), 16u * sizeof(uint32_t)) == 0);
		CHECK_EQ(s->launch_log[f1].args[19], 0); /* layer 1 global */
		CHECK_EQ(s->launch_log[f1].args[24], 0); /* nullptr on global layer */

		/* Consumed and cleared after run_layer_range_slot(): next chunk gets nullptr on both layers. */
		REQUIRE(hip->embed_tokens(toks16.data(), 16u) == 0);
		s->launch_log_count = 0;
		REQUIRE(hip->run_layer_range_slot(0u, 2u, 0u, 16u, 16u) == 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_flash_d64"), 2);
		const int f2 = first_launch(s, "gqa_attention_paged_flash_d64");
		const int f3 = first_launch(s, "gqa_attention_paged_flash_d64", f2 + 1);
		REQUIRE(f2 >= 0 && f3 >= 0);
		CHECK_EQ(s->launch_log[f2].args[24], 0);
		CHECK_EQ(s->launch_log[f3].args[24], 0);

		/* 2. Scalar prefill path (n = 6 < 16): SWA layer 0 gets bidir_max_k, global layer 1 gets nullptr. */
		hip->reset_state();
		const std::vector<int32_t> toks6(6u, 2);
		const std::vector<uint32_t> mask6 = {0u, 3u, 3u, 3u, 4u, 5u};
		REQUIRE(hip->embed_tokens(toks6.data(), 6u) == 0);
		REQUIRE(hip->set_bidir_attention_spans(mask6.data(), 6u) == 0);
		s->launch_log_count = 0;
		REQUIRE(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged"), 2);
		const int g0 = first_launch(s, "gqa_attention_paged");
		const int g1 = first_launch(s, "gqa_attention_paged", g0 + 1);
		REQUIRE(g0 >= 0 && g1 >= 0);
		CHECK_EQ(s->launch_log[g0].args[23], 32);
		CHECK(s->launch_log[g0].args[28] != 0ull);
		const uint32_t *dev_mask6 =
			reinterpret_cast<const uint32_t *>(s->launch_log[g0].args[28]);
		CHECK(std::memcmp(dev_mask6, mask6.data(), 6u * sizeof(uint32_t)) == 0);
		CHECK_EQ(s->launch_log[g1].args[23], 0);
		CHECK_EQ(s->launch_log[g1].args[28], 0);

		/* 3. Error / lifecycle guards: mismatch returns -EINVAL and clears mask; nullptr/0 clears;
		 *    reset_state() clears; batched step clears; 1-token bidir bypasses HIP Graph replay. */
		REQUIRE(hip->set_bidir_attention_spans(mask6.data(), 6u) == 0);
		REQUIRE(hip->embed_tokens(toks6.data(), 4u) == 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, 2u, 0u, 6u, 4u), -EINVAL);
		s->launch_log_count = 0;
		REQUIRE(hip->run_layer_range_slot(0u, 2u, 0u, 6u, 4u) == 0);
		const int g2 = first_launch(s, "gqa_attention_paged");
		REQUIRE(g2 >= 0);
		CHECK_EQ(s->launch_log[g2].args[28], 0);

		REQUIRE(hip->set_bidir_attention_spans(mask6.data(), 6u) == 0);
		REQUIRE(hip->set_bidir_attention_spans(nullptr, 0u) == 0);
		REQUIRE(hip->embed_tokens(toks6.data(), 4u) == 0);
		s->launch_log_count = 0;
		REQUIRE(hip->run_layer_range_slot(0u, 2u, 0u, 10u, 4u) == 0);
		const int g3 = first_launch(s, "gqa_attention_paged");
		REQUIRE(g3 >= 0);
		CHECK_EQ(s->launch_log[g3].args[28], 0);

		REQUIRE(hip->set_bidir_attention_spans(mask6.data(), 6u) == 0);
		hip->reset_state();
		REQUIRE(hip->embed_tokens(toks6.data(), 6u) == 0);
		s->launch_log_count = 0;
		REQUIRE(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		const int g4 = first_launch(s, "gqa_attention_paged");
		REQUIRE(g4 >= 0);
		CHECK_EQ(s->launch_log[g4].args[28], 0);

		/* Batched step drops any pending bidir mask. */
		REQUIRE(hip->set_bidir_attention_spans(mask6.data(), 6u) == 0);
		const BatchItem b_items[2] = {{0u, 6u}, {1u, 0u}};
		const int32_t b_toks[2] = {3, 4};
		REQUIRE(hip->reserve_batch_kv_blocks(b_items, 2u) == 0);
		REQUIRE(hip->embed_tokens(b_toks, 2u) == 0);
		s->launch_log_count = 0;
		REQUIRE(hip->run_layer_range_batched(0u, 2u, b_items, 2u) == 0);
		const int gb = first_launch(s, "gqa_attention_paged");
		REQUIRE(gb >= 0);
		CHECK_EQ(s->launch_log[gb].args[28], 0);

		/* 1-token call with pending bidir mask must bypass HIP Graph capture. */
		::unsetenv("CINDER_NO_HIP_GRAPH");
		const int cap_before = s->capture_begin_calls;
		const uint32_t m1 = 7u;
		const int32_t t1 = 5;
		REQUIRE(hip->embed_tokens(&t1, 1u) == 0);
		REQUIRE(hip->set_bidir_attention_spans(&m1, 1u) == 0);
		REQUIRE(hip->run_layer_range_slot(0u, 2u, 0u, 7u, 1u) == 0);
		CHECK_EQ(s->capture_begin_calls, cap_before);
	}
	CHECK_EQ(s->active_allocs, 0);
	::unlink(hsaco.c_str());
}

} /* namespace */

int main(int argc, char **argv)
{
	std::string mock_path;
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--mock") == 0 && i + 1 < argc)
			mock_path = argv[++i];
		else if (argv[i][0] != '-' && mock_path.empty())
			mock_path = argv[i];
		else {
			std::fprintf(stderr, "usage: %s [--mock] <test_mock_hip.dylib>\n", argv[0]);
			return 2;
		}
	}
	if (mock_path.empty()) {
		std::fprintf(stderr, "usage: %s [--mock] <test_mock_hip.dylib>\n", argv[0]);
		return 2;
	}

	::setenv("CINDER_NO_HIP_GRAPH", "1", 1);
	MockCtx mc;
	mc.path = mock_path;
	mc.dl = dlopen(mock_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	if (!mc.dl) {
		std::fprintf(stderr, "dlopen(%s) failed: %s\n", mock_path.c_str(), dlerror());
		return 2;
	}
	mc.get_state = reinterpret_cast<mock_hip_state *(*)()>(dlsym(mc.dl, "mock_hip_get_state"));
	mc.reset_state = reinterpret_cast<void (*)()>(dlsym(mc.dl, "mock_hip_reset_state"));
	mc.function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mc.dl, "mock_hip_function_name"));
	mc.set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mc.dl, "mock_hip_set_signature"));
	if (!mc.get_state || !mc.reset_state || !mc.function_name || !mc.set_signature) {
		std::fprintf(stderr, "mock runtime missing test entry points\n");
		return 2;
	}

	mc.reset_state();
	test_mock_vision_ws1e(mc);
	test_mock_hip_bidir_swa(mc);

	CHECK_EQ(mc.get_state()->active_allocs, 0);
	CHECK_EQ(mc.get_state()->host_malloc_count, mc.get_state()->host_free_count);
	if (g_failures > 0) {
		std::fprintf(stderr, "[FAIL] test_engine_vision_ws1e_hip: %d failure(s)\n",
		             g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_vision_ws1e_hip: Gemma 4 + Llama 4 vision dispatch and SWA "
	            "bidir masking\n");
	return 0;
}
