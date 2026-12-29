/*
 * Cinder: tests/test_engine_vision_ws1e_metal.cpp
 *
 * Metal parity suite for WS-1E (Gemma 4 & Llama 4 Vision Towers +
 * Exact Blockwise Bidirectional SWA Masking):
 *   1. MetalVisionBackend vs CpuVisionBackend parity (max_abs < 5e-3, cos >= 0.9999):
 *        - Gemma 4 unclipped (4-norm, QK/V-norm, axial NeoX 2D RoPE, GeGLU-tanh,
 *          K x K avg-pool * sqrt(D) -> standardize -> weightless RMSNorm -> proj)
 *        - Gemma 4 clipped (use_clipped_linears = true with active in/out clip bounds)
 *        - Llama 4 multi-tile (grid_t = 3, per-tile trailing CLS, LearnedFixed1D,
 *          complex interleaved 2D RoPE, PixelShuffle(0.5) -> adapter -> proj)
 *   2. MetalBackend vs CpuRefBackend parity (max_abs < 5e-3) for Gemma 4 SWA
 *      blockwise bidirectional attention vs global causal attention on BOTH:
 *        - head_dim = 64, n_tokens = 36 (Metal 3.1 / Metal 4 FlashAttention path)
 *        - head_dim = 48, n_tokens = 20 (scalar prefill fallback path)
 *
 * Set CINDER_TEST_SKIP_METAL=1 to run CPU-only fixture validation without a GPU.
 */
#include "backend.h"
#include "kv_block_pool.h"
#include "model_config.h"
#include "model_store.h"
#include "vision_backend.h"
#include "vision_config.h"
#include "vision_preprocess.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace cinder;

static int g_failures = 0;
static bool g_skip_metal = false;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

#define CHECKF(cond, ...)                                                                          \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);       \
			std::fprintf(stderr, __VA_ARGS__);                                         \
			std::fprintf(stderr, "\n");                                                \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

static std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.05f)
{
	std::vector<float> v(n);
	uint32_t s = seed ? seed : 1u;
	for (size_t i = 0u; i < n; i++) {
		s ^= s << 13;
		s ^= s >> 17;
		s ^= s << 5;
		const float u = static_cast<float>(s & 0xFFFFu) / 32768.0f - 1.0f;
		v[i] = u * scale;
	}
	return v;
}

static double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return INFINITY;
	double m = 0.0;
	for (size_t i = 0u; i < a.size(); i++) {
		if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
			return INFINITY;
		m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
	}
	return m;
}

static double cosine_similarity(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return 0.0;
	double dot = 0.0, na = 0.0, nb = 0.0;
	for (size_t i = 0u; i < a.size(); i++) {
		dot += static_cast<double>(a[i]) * b[i];
		na += static_cast<double>(a[i]) * a[i];
		nb += static_cast<double>(b[i]) * b[i];
	}
	if (na == 0.0 || nb == 0.0)
		return (na == nb) ? 1.0 : 0.0;
	return dot / (std::sqrt(na) * std::sqrt(nb));
}

static void expect_vision_parity(const std::string &label, const std::vector<float> &got,
                                 const std::vector<float> &ref)
{
	const double d = max_abs_diff(got, ref);
	const double c = cosine_similarity(got, ref);
	std::printf("  [PARITY] %-34s max_abs=%.3e  cos=%.7f\n", label.c_str(), d, c);
	CHECKF(d < 5e-3, "%s: max_abs_diff=%.3e (>= 5e-3)", label.c_str(), d);
	CHECKF(c >= 0.9999, "%s: cosine_similarity=%.7f (< 0.9999)", label.c_str(), c);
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
		e.tv.format = WeightFormat::GgmlBlock;
		e.tv.type = GgmlType::F32;
		e.tv.ndims = static_cast<uint32_t>(dims.size());
		for (size_t i = 0u; i < dims.size() && i < 4u; i++)
			e.tv.dims[i] = dims[i];
		e.tv.nbytes = e.bytes.size();
		entries_[name] = std::move(e);
		entries_[name].tv.data = entries_[name].bytes.data();
	}

	void add_ones(const std::string &name, const std::vector<uint64_t> &dims)
	{
		uint64_t ne = 1u;
		for (uint64_t d : dims)
			ne *= d;
		add_f32(name, dims, std::vector<float>(static_cast<size_t>(ne), 1.0f));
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
	int resolve_tokenizer_source(TokenizerSource & /*tok*/, std::string *err) const override
	{
		if (err)
			*err = "not implemented";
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
		TensorView tv;
		std::vector<uint8_t> bytes;
	};
	std::map<std::string, Entry> entries_;
};

static PreprocessedImage make_prep(const VisionConfig &vc, uint32_t gt, uint32_t gh, uint32_t gw,
                                   uint32_t seed)
{
	PreprocessedImage img;
	img.patch_dim = vc.patch_input_dim();
	img.geom.grid_t = gt;
	img.geom.grid_h = gh;
	img.geom.grid_w = gw;
	img.geom.n_patches = gt * gh * gw;
	const uint32_t m = (vc.projector_kind == VisionProjectorKind::Gemma4PoolRmsProj)
	                           ? std::max<uint32_t>(vc.pooling_kernel_size, 1u)
	                           : std::max<uint32_t>(vc.spatial_merge_size, 1u);
	img.geom.merged_h = gh / m;
	img.geom.merged_w = gw / m;
	img.geom.n_visual_tokens = gt * img.geom.merged_h * img.geom.merged_w;
	img.patches =
		det_weights(static_cast<size_t>(img.geom.n_patches) * img.patch_dim, seed, 0.5f);
	return img;
}

static void run_vision_parity(const std::string &label, const ModelStore &st,
                              const VisionConfig &vc, const PreprocessedImage &prep,
                              const PreprocessedImage &prep_large,
                              VisionOutput *out_metal = nullptr)
{
	std::string err;
	auto cpu = create_cpu_vision_backend();
	CHECK(cpu != nullptr);
	if (!cpu)
		return;
	CHECKF(cpu->load(st, vc, &err) == 0, "%s: cpu load: %s", label.c_str(), err.c_str());

	VisionOutput ref, ref2;
	CHECKF(cpu->encode(prep, ref, &err) == 0, "%s: cpu encode 1: %s", label.c_str(),
	       err.c_str());
	CHECKF(cpu->encode(prep_large, ref2, &err) == 0, "%s: cpu encode 2: %s", label.c_str(),
	       err.c_str());
	if (g_skip_metal)
		return;

	auto mtl = create_metal_vision_backend();
	CHECK(mtl != nullptr);
	if (!mtl)
		return;
	CHECKF(mtl->load(st, vc, &err) == 0, "%s: metal load: %s", label.c_str(), err.c_str());
	CHECK(mtl->memory_bytes() > 0u);

	VisionOutput got, got2, again;
	CHECKF(mtl->encode(prep, got, &err) == 0, "%s: metal encode 1: %s", label.c_str(),
	       err.c_str());
	CHECKF(got.n_tokens == ref.n_tokens && got.d_model == ref.d_model &&
	               got.grid_t == ref.grid_t && got.grid_h == ref.grid_h &&
	               got.grid_w == ref.grid_w,
	       "%s: shape mismatch", label.c_str());
	expect_vision_parity(label + " grid1", got.embeddings, ref.embeddings);

	CHECK(mtl->encode(prep, again, &err) == 0);
	CHECK(max_abs_diff(again.embeddings, got.embeddings) == 0.0);

	CHECKF(mtl->encode(prep_large, got2, &err) == 0, "%s: metal encode 2: %s", label.c_str(),
	       err.c_str());
	CHECKF(got2.n_tokens == ref2.n_tokens && got2.d_model == ref2.d_model &&
	               got2.grid_t == ref2.grid_t && got2.grid_h == ref2.grid_h &&
	               got2.grid_w == ref2.grid_w,
	       "%s: grid2 shape mismatch", label.c_str());
	expect_vision_parity(label + " grid2", got2.embeddings, ref2.embeddings);

	if (out_metal)
		*out_metal = std::move(got);

	mtl->unload();
	CHECK(mtl->memory_bytes() == 0u);
	VisionOutput none;
	CHECK(mtl->encode(prep, none, &err) != 0);
}

/* ------------------------------------------------------------------ */
/* 1. Gemma 4 ViT (unclipped + ClippableLinear)                        */
/* ------------------------------------------------------------------ */

static VisionOutput test_gemma4_vision_parity(bool use_clipped)
{
	const uint32_t D = 48u;
	const uint32_t I = 72u;
	const uint32_t O = 32u;
	const uint32_t H = 3u; /* head_dim = 16 */
	const uint32_t hd = D / H;
	const uint32_t P = 4u;
	const uint32_t K = 3u;
	const uint32_t pos_size = 16u;

	SyntheticStore st;
	VisionConfig &vc = st.vis_cfg;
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
	vc.pooling_kernel_size = K;
	vc.num_position_embeddings = pos_size;
	vc.rope_theta = 100.0f;
	vc.norm_eps = 1e-6f;
	vc.attn_scale_override = 1.0f;
	st.has_vis = true;

	const uint32_t pd = vc.patch_input_dim();
	st.add_f32("vision.patch_embed.weight", {pd, D},
	           det_weights(static_cast<size_t>(D) * pd, 11u));
	st.add_f32("vision.pos_embed.weight", {D, 2u * pos_size},
	           det_weights(2u * pos_size * D, 12u, 0.04f));

	for (uint32_t l = 0u; l < vc.depth; l++) {
		const std::string p = "vision.blk." + std::to_string(l) + ".";
		const uint32_t s = 100u + l * 30u;
		auto norm_w = [&](const std::string &nm, uint32_t seed) {
			auto w = det_weights(D, seed, 0.15f);
			for (float &v : w)
				v += 1.0f;
			st.add_f32(p + nm, {D}, std::move(w));
		};
		norm_w("ln1.weight", s + 1u);
		norm_w("post_attn_ln.weight", s + 2u);
		norm_w("ln2.weight", s + 3u);
		norm_w("post_ffn_ln.weight", s + 4u);

		auto qn = det_weights(hd, s + 5u, 0.15f);
		auto kn = det_weights(hd, s + 6u, 0.15f);
		for (float &v : qn)
			v += 1.0f;
		for (float &v : kn)
			v += 1.0f;
		st.add_f32(p + "attn_q_norm.weight", {hd}, std::move(qn));
		st.add_f32(p + "attn_k_norm.weight", {hd}, std::move(kn));

		st.add_f32(p + "attn_q.weight", {D, D}, det_weights(D * D, s + 7u, 0.12f));
		st.add_f32(p + "attn_k.weight", {D, D}, det_weights(D * D, s + 8u, 0.12f));
		st.add_f32(p + "attn_v.weight", {D, D}, det_weights(D * D, s + 9u, 0.12f));
		st.add_f32(p + "attn_out.weight", {D, D}, det_weights(D * D, s + 10u, 0.12f));
		st.add_f32(p + "mlp_gate.weight", {D, I}, det_weights(I * D, s + 11u, 0.12f));
		st.add_f32(p + "mlp_up.weight", {D, I}, det_weights(I * D, s + 12u, 0.12f));
		st.add_f32(p + "mlp_fc2.weight", {I, D}, det_weights(D * I, s + 13u, 0.12f));

		if (use_clipped) {
			/* Asymmetric bounds that actively clip activations without collapsing RMS below 0.1. */
			st.add_f32(p + "attn_q.input_min", {1u}, {-0.75f});
			st.add_f32(p + "attn_q.input_max", {1u}, {0.66f});
			st.add_f32(p + "attn_q.output_min", {1u}, {-0.54f});
			st.add_f32(p + "attn_q.output_max", {1u}, {0.60f});
			st.add_f32(p + "attn_k.input_min", {1u}, {-0.60f});
			st.add_f32(p + "attn_k.input_max", {1u}, {0.75f});
			st.add_f32(p + "attn_v.output_min", {1u}, {-0.57f});
			st.add_f32(p + "attn_v.output_max", {1u}, {0.51f});
			st.add_f32(p + "attn_out.input_min", {1u}, {-0.45f});
			st.add_f32(p + "attn_out.input_max", {1u}, {0.48f});
			st.add_f32(p + "attn_out.output_min", {1u}, {-0.66f});
			st.add_f32(p + "attn_out.output_max", {1u}, {0.63f});
			st.add_f32(p + "mlp_gate.input_min", {1u}, {-0.63f});
			st.add_f32(p + "mlp_gate.input_max", {1u}, {0.72f});
			st.add_f32(p + "mlp_up.output_min", {1u}, {-0.54f});
			st.add_f32(p + "mlp_up.output_max", {1u}, {0.54f});
			st.add_f32(p + "mlp_fc2.input_min", {1u}, {-0.48f});
			st.add_f32(p + "mlp_fc2.input_max", {1u}, {0.57f});
			st.add_f32(p + "mlp_fc2.output_min", {1u}, {-0.72f});
			st.add_f32(p + "mlp_fc2.output_max", {1u}, {0.66f});
		}
	}

	st.add_f32("vision.std_bias", {D}, det_weights(D, 701u, 0.05f));
	auto sc = det_weights(D, 702u, 0.1f);
	for (float &v : sc)
		v += 1.0f;
	st.add_f32("vision.std_scale", {D}, std::move(sc));
	st.add_f32("vision.merger.input_proj.weight", {D, O}, det_weights(O * D, 703u, 0.08f));

	const PreprocessedImage p1 = make_prep(vc, 1u, 6u, 9u, 901u);  /* 2 x 3 pooled */
	const PreprocessedImage p2 = make_prep(vc, 1u, 9u, 12u, 902u); /* 3 x 4 pooled */
	VisionOutput out_mtl;
	run_vision_parity(use_clipped ? "Gemma4 ViT clipped" : "Gemma4 ViT unclipped", st, vc, p1,
	                  p2, &out_mtl);
	return out_mtl;
}

/* ------------------------------------------------------------------ */
/* 2. Llama 4 ViT (multi-tile grid_t = 3)                              */
/* ------------------------------------------------------------------ */

static void test_llama4_vision_parity()
{
	const uint32_t D = 32u;
	const uint32_t I = 48u;
	const uint32_t H = 2u; /* head_dim = 16 */
	const uint32_t P = 4u;
	const uint32_t m = 2u;
	const uint32_t tile_h = 6u;
	const uint32_t tile_w = 6u;
	const uint32_t seg_len = tile_h * tile_w + 1u; /* +1 trailing CLS */
	const uint32_t ad_in = m * m * D;
	const uint32_t ad_mid = 40u;
	const uint32_t ad_out = 36u;
	const uint32_t O = 28u;

	SyntheticStore st;
	VisionConfig &vc = st.vis_cfg;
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
	vc.spatial_merge_size = m;
	vc.num_position_embeddings = seg_len;
	vc.rope_theta = 10000.0f;
	vc.norm_eps = 1e-5f;
	st.has_vis = true;

	const uint32_t pd = vc.patch_input_dim();
	st.add_f32("vision.patch_embed.weight", {pd, D},
	           det_weights(static_cast<size_t>(D) * pd, 301u));
	st.add_f32("vision.class_embed.weight", {D}, det_weights(D, 302u));
	st.add_f32("vision.pos_embed.weight", {D, seg_len},
	           det_weights(static_cast<size_t>(seg_len) * D, 303u, 0.04f));

	auto add_ln = [&](const std::string &prefix, uint32_t seed) {
		auto w = det_weights(D, seed, 0.15f);
		for (float &v : w)
			v += 1.0f;
		st.add_f32(prefix + ".weight", {D}, std::move(w));
		st.add_f32(prefix + ".bias", {D}, det_weights(D, seed + 1u, 0.05f));
	};
	add_ln("vision.pre_ln", 310u);
	add_ln("vision.post_ln", 320u);

	for (uint32_t l = 0u; l < vc.depth; l++) {
		const std::string p = "vision.blk." + std::to_string(l) + ".";
		const uint32_t s = 400u + l * 30u;
		add_ln(p + "ln1", s + 1u);
		add_ln(p + "ln2", s + 3u);
		st.add_f32(p + "attn_q.weight", {D, D}, det_weights(D * D, s + 5u));
		st.add_f32(p + "attn_q.bias", {D}, det_weights(D, s + 6u, 0.03f));
		st.add_f32(p + "attn_k.weight", {D, D}, det_weights(D * D, s + 7u));
		st.add_f32(p + "attn_k.bias", {D}, det_weights(D, s + 8u, 0.03f));
		st.add_f32(p + "attn_v.weight", {D, D}, det_weights(D * D, s + 9u));
		st.add_f32(p + "attn_v.bias", {D}, det_weights(D, s + 10u, 0.03f));
		st.add_f32(p + "attn_out.weight", {D, D}, det_weights(D * D, s + 11u));
		st.add_f32(p + "attn_out.bias", {D}, det_weights(D, s + 12u, 0.03f));
		st.add_f32(p + "mlp_fc1.weight", {D, I}, det_weights(I * D, s + 13u));
		st.add_f32(p + "mlp_fc1.bias", {I}, det_weights(I, s + 14u, 0.03f));
		st.add_f32(p + "mlp_fc2.weight", {I, D}, det_weights(D * I, s + 15u));
		st.add_f32(p + "mlp_fc2.bias", {D}, det_weights(D, s + 16u, 0.03f));
	}

	st.add_f32("vision.adapter.fc1.weight", {ad_in, ad_mid},
	           det_weights(static_cast<size_t>(ad_mid) * ad_in, 501u));
	st.add_f32("vision.adapter.fc2.weight", {ad_mid, ad_out},
	           det_weights(static_cast<size_t>(ad_out) * ad_mid, 502u));
	st.add_f32("vision.merger.fc1.weight", {ad_out, O},
	           det_weights(static_cast<size_t>(O) * ad_out, 503u));

	const PreprocessedImage p1 = make_prep(vc, 3u, tile_h, tile_w, 601u); /* grid_t = 3 */
	const PreprocessedImage p2 = make_prep(vc, 4u, tile_h, tile_w, 602u); /* grid_t = 4 */
	run_vision_parity("Llama4 ViT grid_t=3", st, vc, p1, p2);
}

/* ------------------------------------------------------------------ */
/* 3. Gemma 4 SWA blockwise bidirectional vs global causal attention   */
/* ------------------------------------------------------------------ */

static void build_gemma4_text_store(SyntheticStore &st, uint32_t head_dim, uint32_t sliding_window,
                                    uint32_t seed)
{
	const uint32_t H = 4u;
	const uint32_t KVH = 2u;
	const uint32_t D = H * head_dim;
	const uint32_t I = D + 32u;
	const uint32_t V = 32u;

	ModelConfig &c = st.model_cfg;
	c.arch = ArchKind::Gemma4;
	c.arch_name = "gemma4";
	c.n_layers = 1u;
	c.d_model = D;
	c.d_ff = I;
	c.vocab_size = V;
	c.n_heads = H;
	c.n_kv_heads = KVH;
	c.head_dim = head_dim;
	c.rotary_dim = head_dim;
	c.max_seq_len = 64u;
	c.rms_eps = 1e-6f;
	c.rope_theta = 10000.0f;
	c.rope_neox = true;
	c.has_qk_norm = true;
	c.has_v_norm_weightless = true;
	c.has_post_norms = true;
	c.ffn_act = FfnActivation::GeGluTanh;
	c.attn_scale_override = 1.0f;
	c.embed_scale = std::sqrt(static_cast<float>(D));
	c.sliding_window = sliding_window;
	c.layer_sliding_windows = {sliding_window};
	c.layer_kinds = {LayerKind::FullAttention};

	st.add_f32("token_embd.weight", {D, V},
	           det_weights(static_cast<size_t>(V) * D, seed + 1u, 0.08f));
	st.add_f32("output.weight", {D, V},
	           det_weights(static_cast<size_t>(V) * D, seed + 2u, 0.08f));
	st.add_ones("output_norm.weight", {D});
	st.add_ones("blk.0.attn_norm.weight", {D});
	st.add_ones("blk.0.post_attention_norm.weight", {D});
	st.add_ones("blk.0.ffn_norm.weight", {D});
	st.add_ones("blk.0.post_ffw_norm.weight", {D});
	st.add_f32("blk.0.attn_q.weight", {D, H * head_dim},
	           det_weights(static_cast<size_t>(H) * head_dim * D, seed + 3u, 0.06f));
	st.add_f32("blk.0.attn_k.weight", {D, KVH * head_dim},
	           det_weights(static_cast<size_t>(KVH) * head_dim * D, seed + 4u, 0.06f));
	st.add_f32("blk.0.attn_v.weight", {D, KVH * head_dim},
	           det_weights(static_cast<size_t>(KVH) * head_dim * D, seed + 5u, 0.06f));
	st.add_f32("blk.0.attn_output.weight", {H * head_dim, D},
	           det_weights(static_cast<size_t>(D) * H * head_dim, seed + 6u, 0.06f));
	st.add_ones("blk.0.attn_q_norm.weight", {head_dim});
	st.add_ones("blk.0.attn_k_norm.weight", {head_dim});
	st.add_f32("blk.0.ffn_gate.weight", {D, I},
	           det_weights(static_cast<size_t>(I) * D, seed + 7u, 0.06f));
	st.add_f32("blk.0.ffn_up.weight", {D, I},
	           det_weights(static_cast<size_t>(I) * D, seed + 8u, 0.06f));
	st.add_f32("blk.0.ffn_down.weight", {I, D},
	           det_weights(static_cast<size_t>(D) * I, seed + 9u, 0.06f));
}

static void run_swa_text_case(ComputeBackend &be, const SyntheticStore &st, uint32_t n_tokens,
                              const std::vector<uint32_t> &bidir_max_k, float perturb_tok_last_vis,
                              uint32_t perturb_row, std::vector<float> &out_all_logits)
{
	const ModelConfig &cfg = st.model_cfg;
	const uint32_t D = cfg.d_model;
	const uint32_t V = cfg.vocab_size;
	CHECK(be.load_model(st, cfg, 0u, 1u, true, true) == 0);
	KvPoolConfig kv{};
	kv.max_seq_len = cfg.max_seq_len;
	kv.max_slots = 1u;
	kv.prefill_chunk = cfg.max_seq_len;
	CHECK(be.alloc_state_paged(kv) == 0);

	std::vector<int32_t> toks(n_tokens);
	for (uint32_t i = 0u; i < n_tokens; i++)
		toks[i] = static_cast<int32_t>((i * 7u + 1u) % V);

	CHECK(be.embed_tokens(toks.data(), n_tokens) == 0);
	if (perturb_tok_last_vis != 0.0f) {
		std::vector<float> emb = det_weights(D, 777u, perturb_tok_last_vis);
		CHECK(be.inject_token_embeddings(n_tokens, &perturb_row, emb.data(), 1u) == 0);
	}
	if (!bidir_max_k.empty())
		CHECK(be.set_bidir_attention_spans(bidir_max_k.data(), n_tokens) == 0);
	CHECK(be.run_layer_range_slot(0u, 1u, 0u, 0u, n_tokens) == 0);

	out_all_logits.assign(static_cast<size_t>(n_tokens) * V, 0.0f);
	CHECK(be.final_norm_and_lm_head(n_tokens, false, out_all_logits.data()) == 0);
}

static void test_gemma4_swa_bidir_parity_for_hd(uint32_t head_dim, uint32_t n_tokens,
                                                uint32_t sliding_window, const char *path_label)
{
	/* Image span [2, 18) crosses KV block 0/1 boundary (16); n_tokens >= 20 exercises FA (>16) or scalar. */
	const uint32_t span_begin = 2u;
	const uint32_t span_end = 18u; /* exclusive; last image token is 17 */
	const uint32_t perturb_row = span_end - 1u;
	std::vector<uint32_t> mask(n_tokens);
	for (uint32_t t = 0u; t < n_tokens; t++)
		mask[t] = (t >= span_begin && t < span_end) ? (span_end - 1u) : t;

	auto slice_row = [](const std::vector<float> &all, uint32_t row, uint32_t V) {
		return std::vector<float>(all.begin() + static_cast<ptrdiff_t>(row) * V,
		                          all.begin() + static_cast<ptrdiff_t>(row + 1u) * V);
	};

	/* 1) SWA layer with bidirectional mask: token 1 unchanged, token 2 affected, CPU == Metal */
	{
		SyntheticStore st;
		build_gemma4_text_store(st, head_dim, sliding_window, 1100u + head_dim);
		const uint32_t V = st.model_cfg.vocab_size;

		std::vector<float> cpu_base, cpu_pert;
		{
			auto cpu = create_cpu_backend();
			CHECK(cpu != nullptr);
			run_swa_text_case(*cpu, st, n_tokens, mask, 0.0f, perturb_row, cpu_base);
		}
		{
			auto cpu = create_cpu_backend();
			CHECK(cpu != nullptr);
			run_swa_text_case(*cpu, st, n_tokens, mask, 2.5f, perturb_row, cpu_pert);
		}
		CHECK(max_abs_diff(slice_row(cpu_base, 1u, V), slice_row(cpu_pert, 1u, V)) == 0.0);
		CHECK(max_abs_diff(slice_row(cpu_base, span_begin, V),
		                   slice_row(cpu_pert, span_begin, V)) > 1e-3);

		if (!g_skip_metal) {
			std::vector<float> mtl_base, mtl_pert;
			{
				auto mtl = create_metal_backend(nullptr);
				CHECK(mtl != nullptr);
				if (mtl)
					run_swa_text_case(*mtl, st, n_tokens, mask, 0.0f,
					                  perturb_row, mtl_base);
			}
			{
				auto mtl = create_metal_backend(nullptr);
				CHECK(mtl != nullptr);
				if (mtl)
					run_swa_text_case(*mtl, st, n_tokens, mask, 2.5f,
					                  perturb_row, mtl_pert);
			}
			const double d_base = max_abs_diff(mtl_base, cpu_base);
			const double d_pert = max_abs_diff(mtl_pert, cpu_pert);
			const double d_pre = max_abs_diff(slice_row(mtl_base, 1u, V),
			                                  slice_row(mtl_pert, 1u, V));
			const double d_span = max_abs_diff(slice_row(mtl_base, span_begin, V),
			                                   slice_row(mtl_pert, span_begin, V));
			std::printf("  [PARITY] SWA bidir (%s, hd=%u, N=%u) base=%.3e pert=%.3e "
			            "pre_diff=%.3e span_diff=%.3e\n",
			            path_label, head_dim, n_tokens, d_base, d_pert, d_pre, d_span);
			CHECKF(d_base < 5e-3, "SWA bidir base parity %.3e", d_base);
			CHECKF(d_pert < 5e-3, "SWA bidir pert parity %.3e", d_pert);
			CHECKF(d_pre < 1e-6, "pre-span token 1 leaked future perturbation: %.3e",
			       d_pre);
			CHECKF(d_span > 1e-3, "in-span token %u did not see future token %u: %.3e",
			       span_begin, perturb_row, d_span);
		}
	}

	/* 2) Global layer (W=0) with SAME mask: must stay strictly causal (token 2 unaffected!) */
	{
		SyntheticStore st;
		build_gemma4_text_store(st, head_dim, 0u, 2100u + head_dim);
		const uint32_t V = st.model_cfg.vocab_size;

		std::vector<float> cpu_base, cpu_pert;
		{
			auto cpu = create_cpu_backend();
			run_swa_text_case(*cpu, st, n_tokens, mask, 0.0f, perturb_row, cpu_base);
		}
		{
			auto cpu = create_cpu_backend();
			run_swa_text_case(*cpu, st, n_tokens, mask, 2.5f, perturb_row, cpu_pert);
		}
		CHECK(max_abs_diff(slice_row(cpu_base, span_begin, V),
		                   slice_row(cpu_pert, span_begin, V)) == 0.0);

		if (!g_skip_metal) {
			std::vector<float> mtl_base, mtl_pert;
			{
				auto mtl = create_metal_backend(nullptr);
				CHECK(mtl != nullptr);
				if (mtl)
					run_swa_text_case(*mtl, st, n_tokens, mask, 0.0f,
					                  perturb_row, mtl_base);
			}
			{
				auto mtl = create_metal_backend(nullptr);
				CHECK(mtl != nullptr);
				if (mtl)
					run_swa_text_case(*mtl, st, n_tokens, mask, 2.5f,
					                  perturb_row, mtl_pert);
			}
			const double d_base = max_abs_diff(mtl_base, cpu_base);
			const double d_pert = max_abs_diff(mtl_pert, cpu_pert);
			const double d_span = max_abs_diff(slice_row(mtl_base, span_begin, V),
			                                   slice_row(mtl_pert, span_begin, V));
			std::printf("  [PARITY] Global causal (%s, hd=%u, N=%u) base=%.3e "
			            "pert=%.3e span_diff=%.3e\n",
			            path_label, head_dim, n_tokens, d_base, d_pert, d_span);
			CHECKF(d_base < 5e-3, "Global causal base parity %.3e", d_base);
			CHECKF(d_pert < 5e-3, "Global causal pert parity %.3e", d_pert);
			CHECKF(d_span < 1e-6, "Global layer leaked future token %u: %.3e",
			       perturb_row, d_span);
		}
	}

	/* 3) Single-use pending mask consumption & mismatch guard on Metal */
	if (!g_skip_metal) {
		SyntheticStore st;
		build_gemma4_text_store(st, head_dim, sliding_window, 3100u + head_dim);
		const uint32_t V = st.model_cfg.vocab_size;
		auto mtl = create_metal_backend(nullptr);
		CHECK(mtl != nullptr);
		if (mtl) {
			CHECK(mtl->load_model(st, st.model_cfg, 0u, 1u, true, true) == 0);
			KvPoolConfig kv{};
			kv.max_seq_len = st.model_cfg.max_seq_len;
			kv.max_slots = 2u;
			kv.prefill_chunk = st.model_cfg.max_seq_len;
			CHECK(mtl->alloc_state_paged(kv) == 0);

			std::vector<int32_t> toks(n_tokens);
			for (uint32_t i = 0u; i < n_tokens; i++)
				toks[i] = static_cast<int32_t>((i * 7u + 1u) % V);

			/* Consume mask on slot 0, then verify slot 1 runs strictly causally without mask. */
			std::vector<float> emb = det_weights(st.model_cfg.d_model, 777u, 2.5f);
			CHECK(mtl->embed_tokens(toks.data(), n_tokens) == 0);
			CHECK(mtl->set_bidir_attention_spans(mask.data(), n_tokens) == 0);
			CHECK(mtl->run_layer_range_slot(0u, 1u, 0u, 0u, n_tokens) == 0);

			std::vector<float> s1_base(n_tokens * V), s1_pert(n_tokens * V);
			CHECK(mtl->embed_tokens(toks.data(), n_tokens) == 0);
			CHECK(mtl->run_layer_range_slot(0u, 1u, 1u, 0u, n_tokens) == 0);
			CHECK(mtl->final_norm_and_lm_head(n_tokens, false, s1_base.data()) == 0);

			mtl->reset_slot(1u);
			CHECK(mtl->embed_tokens(toks.data(), n_tokens) == 0);
			CHECK(mtl->inject_token_embeddings(n_tokens, &perturb_row, emb.data(),
			                                   1u) == 0);
			CHECK(mtl->run_layer_range_slot(0u, 1u, 1u, 0u, n_tokens) == 0);
			CHECK(mtl->final_norm_and_lm_head(n_tokens, false, s1_pert.data()) == 0);
			CHECK(max_abs_diff(slice_row(s1_base, span_begin, V),
			                   slice_row(s1_pert, span_begin, V)) < 1e-6);

			/* Length mismatch must reject with -EINVAL and clear pending mask. */
			mtl->reset_slot(0u);
			CHECK(mtl->embed_tokens(toks.data(), n_tokens) == 0);
			CHECK(mtl->set_bidir_attention_spans(mask.data(), n_tokens - 1u) == 0);
			CHECK(mtl->run_layer_range_slot(0u, 1u, 0u, 0u, n_tokens) == -EINVAL);
			CHECK(mtl->run_layer_range_slot(0u, 1u, 0u, 0u, n_tokens) == 0);
		}
	}
}

int main()
{
	const char *skip = std::getenv("CINDER_TEST_SKIP_METAL");
	g_skip_metal = (skip != nullptr && skip[0] != '\0' && skip[0] != '0');

	const VisionOutput gemma4_unclipped = test_gemma4_vision_parity(false);
	const VisionOutput gemma4_clipped = test_gemma4_vision_parity(true);
	if (!g_skip_metal && !gemma4_unclipped.embeddings.empty() &&
	    !gemma4_clipped.embeddings.empty()) {
		const double clip_delta =
			max_abs_diff(gemma4_unclipped.embeddings, gemma4_clipped.embeddings);
		std::printf("  [CHECK]  Gemma4 clipped vs unclipped delta=%.3e\n", clip_delta);
		CHECKF(clip_delta > 1e-3, "ClippableLinear bounds had no effect (%.3e)",
		       clip_delta);
	}
	test_llama4_vision_parity();

	/* Metal 3.1 / 4 FlashAttention path (hd = 64, n_tokens = 36 >= kFlashAttnMinTokens) */
	test_gemma4_swa_bidir_parity_for_hd(64u, 36u, 24u, "FlashAttention");
	/* Scalar prefill fallback path (hd = 48, n_tokens = 20) */
	test_gemma4_swa_bidir_parity_for_hd(48u, 20u, 18u, "Scalar");

	if (g_failures > 0) {
		std::fprintf(stderr, "FAIL test_engine_vision_ws1e_metal: %d failure(s)\n",
		             g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_vision_ws1e_metal: %s\n",
	            g_skip_metal ? "CPU fixture checks passed (Metal skipped)"
	                         : "Gemma 4 & Llama 4 vision + SWA bidir Metal parity passed");
	return 0;
}
