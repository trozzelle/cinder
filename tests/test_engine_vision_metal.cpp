/*
 * Cinder: tests/test_engine_vision_metal.cpp
 *
 * PR 2a Metal multimodal parity suite (run through `macrdna gpu run --device metal`):
 *   1. MetalVisionBackend vs CpuVisionBackend on synthetic Qwen3-VL (+DeepStack, 14x18 = 252
 *      patches, temporal grids and command-buffer chunking), Pixtral (SwiGLU + spatial patch
 *      merger), SigLIP (Gemma SigLipAvgPoolRms) and SigLIP-LLaVA (Mlp2LayerGelu) checkpoints:
 *      max_abs_diff < 5e-3 and cosine_similarity > 0.9999 on every embedding and DeepStack tensor.
 *   2. MetalBackend vs CpuRefBackend text-decoder hooks on a tiny Qwen3-style model (hc_mult = 1)
 *      and a dense hyper-connection model (hc_mult = 4): inject_token_embeddings,
 *      set_deepstack_embeddings, 3D interleaved MRoPE prefill, multi-step decode with
 *      mrope_delta < 0, batched decode, and StateSnapshot capture / restore.
 *
 * Set CINDER_TEST_SKIP_METAL=1 to run only the CPU halves (fixture validation without a GPU).
 */
#include "backend.h"
#include "kv_block_pool.h"
#include "model_config.h"
#include "model_store.h"
#include "quant_format.h"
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
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using namespace cinder;

static int  g_failures   = 0;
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
	uint32_t s = seed ^ 0x9E3779B9u;
	for (size_t i = 0; i < n; i++) {
		s = s * 1664525u + 1013904223u;
		const float f = static_cast<float>(static_cast<int32_t>(s >> 8) - (1 << 23)) /
				static_cast<float>(1 << 23);
		v[i] = f * scale;
	}
	return v;
}

/* ---- Parity metrics --------------------------------------------------------------------- */

static double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return INFINITY;
	double m = 0.0;
	for (size_t i = 0; i < a.size(); i++) {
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
	for (size_t i = 0; i < a.size(); i++) {
		dot += static_cast<double>(a[i]) * b[i];
		na += static_cast<double>(a[i]) * a[i];
		nb += static_cast<double>(b[i]) * b[i];
	}
	if (na == 0.0 || nb == 0.0)
		return (na == nb) ? 1.0 : 0.0;
	return dot / (std::sqrt(na) * std::sqrt(nb));
}

static void expect_parity(const std::string &label, const std::vector<float> &got,
			  const std::vector<float> &ref)
{
	const double d = max_abs_diff(got, ref);
	const double c = cosine_similarity(got, ref);
	CHECKF(d < 5e-3, "%s: max_abs_diff=%.3e (>= 5e-3)", label.c_str(), d);
	CHECKF(c > 0.9999, "%s: cosine_similarity=%.7f (<= 0.9999)", label.c_str(), c);
}

/* ---- Minimal in-memory ModelStore for synthetic F32 ViT checkpoints ----------------------- */

class SyntheticVisionStore : public ModelStore {
public:
	VisionConfig vis_cfg;
	bool         has_vis = false;

	void add_f32(const std::string &name, const std::vector<uint64_t> &dims, std::vector<float> vals)
	{
		Entry e;
		e.bytes.resize(vals.size() * sizeof(float));
		if (!vals.empty())
			std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
		e.tv.name  = name;
		e.tv.type  = GgmlType::F32;
		e.tv.ndims = static_cast<uint32_t>(dims.size());
		for (size_t i = 0; i < dims.size() && i < 4u; i++)
			e.tv.dims[i] = dims[i];
		e.tv.nbytes = e.bytes.size();
		entries_[name] = std::move(e);
		entries_[name].tv.data = entries_[name].bytes.data();
	}

	bool   is_open() const override { return true; }
	size_t file_size() const override { return 1024u; }
	size_t shard_count() const override { return 1u; }
	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = entries_.find(name);
		return (it != entries_.end()) ? &it->second.tv : nullptr;
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn) const override
	{
		for (const auto &kv : entries_)
			fn(kv.first, kv.second.tv);
	}
	int parse_model_config(ModelConfig &out, std::string *) const override
	{
		out = ModelConfig{};
		return 0;
	}
	bool has_vision_weights() const override { return has_vis; }
	int  parse_vision_config(VisionConfig &out, std::string *err) const override
	{
		if (!has_vis) {
			if (err)
				*err = "no vision";
			return -ENOTSUP;
		}
		out = vis_cfg;
		return 0;
	}
	int load_tokenizer(Tokenizer &, std::string *) const override { return -ENOTSUP; }
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &, const uint8_t **out_ptr,
			       size_t *out_nbytes, std::string *) const override
	{
		*out_ptr    = tv.data;
		*out_nbytes = tv.nbytes;
		return 0;
	}

private:
	struct Entry {
		std::vector<uint8_t> bytes;
		TensorView           tv;
	};
	std::unordered_map<std::string, Entry> entries_;
};

static void populate_vit_blocks(SyntheticVisionStore &st, const VisionConfig &vc, bool split_qkv)
{
	const uint32_t D = vc.hidden_size;
	const uint32_t I = vc.intermediate_size;
	const uint32_t K = vc.patch_input_dim();
	st.add_f32("vision.patch_embed.weight", {K, D}, det_weights(static_cast<size_t>(D) * K, 100u));
	if (vc.has_patch_bias)
		st.add_f32("vision.patch_embed.bias", {D}, det_weights(D, 101u));
	if (vc.num_position_embeddings > 0u)
		st.add_f32("vision.pos_embed.weight", {D, vc.num_position_embeddings},
			   det_weights(static_cast<size_t>(vc.num_position_embeddings) * D, 102u));
	if (vc.has_pre_norm)
		st.add_f32("vision.pre_ln.weight", {D}, std::vector<float>(D, 1.0f));
	for (uint32_t l = 0; l < vc.depth; l++) {
		const std::string p = "vision.blk." + std::to_string(l) + ".";
		st.add_f32(p + "ln1.weight", {D}, std::vector<float>(D, 1.0f));
		if (vc.norm_kind == VisionNormKind::LayerNorm)
			st.add_f32(p + "ln1.bias", {D}, det_weights(D, 150u + l));
		if (split_qkv) {
			st.add_f32(p + "attn_q.weight", {D, D}, det_weights(D * D, 200u + l * 20u));
			st.add_f32(p + "attn_k.weight", {D, D}, det_weights(D * D, 201u + l * 20u));
			st.add_f32(p + "attn_v.weight", {D, D}, det_weights(D * D, 202u + l * 20u));
			if (vc.has_qkv_bias) {
				st.add_f32(p + "attn_q.bias", {D}, det_weights(D, 203u + l * 20u));
				st.add_f32(p + "attn_k.bias", {D}, det_weights(D, 204u + l * 20u));
				st.add_f32(p + "attn_v.bias", {D}, det_weights(D, 205u + l * 20u));
			}
		} else {
			st.add_f32(p + "attn_qkv.weight", {D, 3u * D}, det_weights(3u * D * D, 200u + l * 20u));
			if (vc.has_qkv_bias)
				st.add_f32(p + "attn_qkv.bias", {3u * D}, det_weights(3u * D, 203u + l * 20u));
		}
		st.add_f32(p + "attn_out.weight", {D, D}, det_weights(D * D, 206u + l * 20u));
		if (vc.has_qkv_bias)
			st.add_f32(p + "attn_out.bias", {D}, det_weights(D, 207u + l * 20u));
		st.add_f32(p + "ln2.weight", {D}, std::vector<float>(D, 1.0f));
		if (vc.norm_kind == VisionNormKind::LayerNorm)
			st.add_f32(p + "ln2.bias", {D}, det_weights(D, 160u + l));
		if (vc.act_kind == VisionActKind::SiluGated) {
			st.add_f32(p + "mlp_gate.weight", {D, I}, det_weights(D * I, 208u + l * 20u));
			st.add_f32(p + "mlp_up.weight", {D, I}, det_weights(D * I, 209u + l * 20u));
		} else {
			st.add_f32(p + "mlp_fc1.weight", {D, I}, det_weights(D * I, 208u + l * 20u));
			if (vc.has_mlp_bias)
				st.add_f32(p + "mlp_fc1.bias", {I}, det_weights(I, 210u + l * 20u));
		}
		st.add_f32(p + "mlp_fc2.weight", {I, D}, det_weights(I * D, 211u + l * 20u));
		if (vc.has_mlp_bias)
			st.add_f32(p + "mlp_fc2.bias", {D}, det_weights(D, 212u + l * 20u));
	}
	if (vc.has_post_norm) {
		st.add_f32("vision.post_ln.weight", {D}, std::vector<float>(D, 1.0f));
		if (vc.norm_kind == VisionNormKind::LayerNorm)
			st.add_f32("vision.post_ln.bias", {D}, det_weights(D, 170u));
	}
}

static PreprocessedImage make_prep(const VisionConfig &vc, uint32_t gt, uint32_t gh, uint32_t gw,
				   uint32_t seed)
{
	PreprocessedImage p;
	p.geom.grid_t   = gt;
	p.geom.grid_h   = gh;
	p.geom.grid_w   = gw;
	p.geom.n_patches = gt * gh * gw;
	p.geom.resized_w = gw * vc.patch_size;
	p.geom.resized_h = gh * vc.patch_size;
	p.patch_dim      = vc.patch_input_dim();
	p.patches        = det_weights(static_cast<size_t>(p.geom.n_patches) * p.patch_dim, seed, 1.0f);
	return p;
}

/* Encodes with the CPU and Metal backends and checks every output tensor. */
static void run_vision_parity(const std::string &label, const SyntheticVisionStore &st,
			      const VisionConfig &vc, const PreprocessedImage &prep,
			      size_t expect_deepstack)
{
	std::string err;
	auto cpu = create_cpu_vision_backend();
	CHECKF(cpu->load(st, vc, &err) == 0, "%s: cpu load: %s", label.c_str(), err.c_str());
	VisionOutput ref;
	CHECKF(cpu->encode(prep, ref, &err) == 0, "%s: cpu encode: %s", label.c_str(), err.c_str());
	for (float f : ref.embeddings)
		if (!std::isfinite(f)) {
			CHECKF(false, "%s: cpu produced a non-finite embedding", label.c_str());
			break;
		}
	if (g_skip_metal)
		return;

	auto mtl = create_metal_vision_backend();
	CHECKF(mtl != nullptr, "%s: create_metal_vision_backend", label.c_str());
	if (!mtl)
		return;
	CHECK(mtl->kind() == BackendKind::Metal);
	CHECKF(mtl->load(st, vc, &err) == 0, "%s: metal load: %s", label.c_str(), err.c_str());
	CHECK(mtl->memory_bytes() > 0u);
	CHECK(mtl->memory_bytes() < cpu->memory_bytes());
	VisionOutput got;
	CHECKF(mtl->encode(prep, got, &err) == 0, "%s: metal encode: %s", label.c_str(), err.c_str());

	CHECKF(got.n_tokens == ref.n_tokens && got.d_model == ref.d_model, "%s: shape %ux%u vs %ux%u",
	       label.c_str(), got.n_tokens, got.d_model, ref.n_tokens, ref.d_model);
	CHECK(got.grid_t == ref.grid_t && got.grid_h == ref.grid_h && got.grid_w == ref.grid_w);
	expect_parity(label + " embeddings", got.embeddings, ref.embeddings);
	CHECKF(got.deepstack.size() == expect_deepstack && ref.deepstack.size() == expect_deepstack,
	       "%s: deepstack count %zu / %zu", label.c_str(), got.deepstack.size(), ref.deepstack.size());
	for (size_t i = 0; i < std::min(got.deepstack.size(), ref.deepstack.size()); i++) {
		CHECK(got.deepstack[i].first == ref.deepstack[i].first);
		expect_parity(label + " deepstack[" + std::to_string(i) + "]", got.deepstack[i].second,
			      ref.deepstack[i].second);
	}

	/* A second encode on a different grid reuses (and may regrow) the scratch buffers. */
	VisionOutput again;
	CHECK(mtl->encode(prep, again, &err) == 0);
	CHECK(max_abs_diff(again.embeddings, got.embeddings) == 0.0);

	mtl->unload();
	CHECK(mtl->memory_bytes() == 0u);
	VisionOutput none;
	CHECK(mtl->encode(prep, none, &err) != 0);
}

static VisionConfig qwen_cfg(uint32_t depth, std::vector<uint32_t> ds)
{
	VisionConfig vc;
	vc.arch                     = VisionArch::Qwen3Vl;
	vc.norm_kind                = VisionNormKind::LayerNorm;
	vc.act_kind                 = VisionActKind::GeluTanh;
	vc.pos_embed_kind           = VisionPosEmbedKind::Learned2DBilinear;
	vc.projector_kind           = VisionProjectorKind::QwenSpatialMerger;
	vc.depth                    = depth;
	vc.hidden_size              = 24u; /* head_dim 12: not a multiple of 8 / 32 */
	vc.intermediate_size        = 40u; /* not a multiple of 32 */
	vc.out_hidden_size          = 20u;
	vc.num_heads                = 2u;
	vc.patch_size               = 4u;
	vc.temporal_patch_size      = 2u;
	vc.spatial_merge_size       = 2u;
	vc.num_position_embeddings  = 16u;
	vc.deepstack_visual_indexes = std::move(ds);
	return vc;
}

static void populate_qwen_projector(SyntheticVisionStore &st, const VisionConfig &vc)
{
	const uint32_t D  = vc.hidden_size;
	const uint32_t O  = vc.out_hidden_size;
	const uint32_t MD = 4u * D;
	st.add_f32("vision.merger.norm.weight", {D}, std::vector<float>(D, 1.0f));
	st.add_f32("vision.merger.norm.bias", {D}, det_weights(D, 490u));
	st.add_f32("vision.merger.fc1.weight", {MD, MD}, det_weights(static_cast<size_t>(MD) * MD, 500u));
	st.add_f32("vision.merger.fc1.bias", {MD}, det_weights(MD, 501u));
	st.add_f32("vision.merger.fc2.weight", {MD, O}, det_weights(static_cast<size_t>(MD) * O, 502u));
	st.add_f32("vision.merger.fc2.bias", {O}, det_weights(O, 503u));
	for (size_t ds = 0; ds < vc.deepstack_visual_indexes.size(); ds++) {
		const std::string p = "vision.deepstack." + std::to_string(ds) + ".";
		st.add_f32(p + "norm.weight", {MD}, std::vector<float>(MD, 1.0f));
		st.add_f32(p + "norm.bias", {MD}, det_weights(MD, 520u + static_cast<uint32_t>(ds)));
		st.add_f32(p + "fc1.weight", {MD, MD}, det_weights(static_cast<size_t>(MD) * MD, 510u + 10u * static_cast<uint32_t>(ds)));
		st.add_f32(p + "fc1.bias", {MD}, det_weights(MD, 511u + 10u * static_cast<uint32_t>(ds)));
		st.add_f32(p + "fc2.weight", {MD, O}, det_weights(static_cast<size_t>(MD) * O, 512u + 10u * static_cast<uint32_t>(ds)));
		st.add_f32(p + "fc2.bias", {O}, det_weights(O, 513u + 10u * static_cast<uint32_t>(ds)));
	}
}

static void test_vision_qwen3vl()
{
	/* 14 x 18 = 252 patches: boundary tiles for the GEMM (M, N, K % 32 != 0) and attention (252 % 16 != 0, 252 % 32 != 0). */
	{
		SyntheticVisionStore st;
		VisionConfig         vc = qwen_cfg(3u, {0u, 2u});
		st.vis_cfg = vc;
		st.has_vis = true;
		populate_vit_blocks(st, vc, false);
		populate_qwen_projector(st, vc);
		run_vision_parity("qwen3vl 14x18", st, vc, make_prep(vc, 1u, 14u, 18u, 1001u), 2u);
	}
	/* Temporal grid (2 segments of 6 x 8) with depth 10: three command-buffer chunks, DeepStack on blocks 3 and 9. */
	{
		SyntheticVisionStore st;
		VisionConfig         vc = qwen_cfg(10u, {3u, 9u});
		vc.hidden_size       = 16u;
		vc.intermediate_size = 32u;
		st.vis_cfg = vc;
		st.has_vis = true;
		populate_vit_blocks(st, vc, true);
		populate_qwen_projector(st, vc);
		run_vision_parity("qwen3vl 2x6x8 depth10", st, vc, make_prep(vc, 2u, 6u, 8u, 1002u), 2u);
	}
	/* Single merge block (2 x 2 patches). */
	{
		SyntheticVisionStore st;
		VisionConfig         vc = qwen_cfg(2u, {});
		st.vis_cfg = vc;
		st.has_vis = true;
		populate_vit_blocks(st, vc, false);
		populate_qwen_projector(st, vc);
		run_vision_parity("qwen3vl 2x2", st, vc, make_prep(vc, 1u, 2u, 2u, 1003u), 0u);
	}
}

static void test_vision_pixtral()
{
	for (const bool merger : {true, false}) {
		SyntheticVisionStore st;
		VisionConfig         vc;
		vc.arch                     = VisionArch::Pixtral;
		vc.norm_kind                = VisionNormKind::RmsNorm;
		vc.act_kind                 = VisionActKind::SiluGated;
		vc.pos_embed_kind           = VisionPosEmbedKind::None;
		vc.projector_kind           = VisionProjectorKind::PixtralMergerMlp;
		vc.has_pre_norm             = true;
		vc.has_qkv_bias             = false;
		vc.has_mlp_bias             = false;
		vc.has_patch_bias           = false;
		vc.has_spatial_patch_merger = merger;
		vc.depth                    = 3u;
		vc.hidden_size              = 24u;
		vc.intermediate_size        = 40u;
		vc.out_hidden_size          = 20u;
		vc.num_heads                = 2u;
		vc.patch_size               = 4u;
		vc.temporal_patch_size      = 1u;
		vc.spatial_merge_size       = merger ? 2u : 1u;
		vc.image_size               = 64u;
		st.vis_cfg = vc;
		st.has_vis = true;
		populate_vit_blocks(st, vc, true);
		const uint32_t D = vc.hidden_size;
		st.add_f32("vision.merger.norm.weight", {D}, det_weights(D, 599u, 0.5f));
		if (merger)
			st.add_f32("vision.merger.patch_merger.weight", {4u * D, D}, det_weights(4u * D * D, 600u));
		st.add_f32("vision.merger.fc1.weight", {D, 28u}, det_weights(D * 28u, 601u));
		st.add_f32("vision.merger.fc1.bias", {28u}, det_weights(28u, 602u));
		st.add_f32("vision.merger.fc2.weight", {28u, 20u}, det_weights(28u * 20u, 603u));
		st.add_f32("vision.merger.fc2.bias", {20u}, det_weights(20u, 604u));
		run_vision_parity(merger ? "pixtral 14x18 + patch merger" : "pixtral 6x10",
				  st, vc, merger ? make_prep(vc, 1u, 14u, 18u, 1004u) : make_prep(vc, 1u, 6u, 10u, 1005u),
				  0u);
	}
}

static void test_vision_siglip()
{
	/* Gemma SigLIP: 8x8 grid -> 2x2 average pool -> (1 + w) RMSNorm -> input_proj (4x4 = 16 tokens). */
	{
		SyntheticVisionStore st;
		VisionConfig         vc;
		vc.arch                    = VisionArch::SigLip;
		vc.norm_kind               = VisionNormKind::LayerNorm;
		vc.act_kind                = VisionActKind::GeluTanh;
		vc.pos_embed_kind          = VisionPosEmbedKind::Learned2DBicubic;
		vc.projector_kind          = VisionProjectorKind::SigLipAvgPoolRms;
		vc.has_post_norm           = true;
		vc.depth                   = 2u;
		vc.hidden_size             = 24u;
		vc.intermediate_size       = 40u;
		vc.out_hidden_size         = 20u;
		vc.num_heads               = 2u;
		vc.patch_size              = 4u;
		vc.temporal_patch_size     = 1u;
		vc.spatial_merge_size      = 1u;
		vc.image_size              = 16u;
		vc.num_position_embeddings = 16u;
		vc.mm_tokens_per_image     = 16u;
		st.vis_cfg = vc;
		st.has_vis = true;
		populate_vit_blocks(st, vc, true);
		const uint32_t D = vc.hidden_size;
		st.add_f32("vision.merger.soft_emb_norm.weight", {D}, det_weights(D, 700u, 0.2f));
		st.add_f32("vision.merger.input_proj.weight", {D, 20u}, det_weights(D * 20u, 701u));
		run_vision_parity("siglip avgpool-rms 8x8", st, vc, make_prep(vc, 1u, 8u, 8u, 1006u), 0u);
	}
	/* LLaVA-SigLIP: no pooling, FC1 -> exact GELU -> FC2 over every patch (6 x 10 = 60). */
	{
		SyntheticVisionStore st;
		VisionConfig         vc;
		vc.arch                    = VisionArch::SigLip;
		vc.norm_kind               = VisionNormKind::LayerNorm;
		vc.act_kind                = VisionActKind::GeluExact;
		vc.pos_embed_kind          = VisionPosEmbedKind::Learned2DBicubic;
		vc.projector_kind          = VisionProjectorKind::Mlp2LayerGelu;
		vc.has_post_norm           = false;
		vc.depth                   = 2u;
		vc.hidden_size             = 24u;
		vc.intermediate_size       = 40u;
		vc.out_hidden_size         = 20u;
		vc.num_heads               = 2u;
		vc.patch_size              = 4u;
		vc.temporal_patch_size     = 1u;
		vc.spatial_merge_size      = 1u;
		vc.image_size              = 16u;
		vc.num_position_embeddings = 16u;
		st.vis_cfg = vc;
		st.has_vis = true;
		populate_vit_blocks(st, vc, true);
		const uint32_t D = vc.hidden_size;
		st.add_f32("vision.merger.fc1.weight", {D, 36u}, det_weights(D * 36u, 710u));
		st.add_f32("vision.merger.fc1.bias", {36u}, det_weights(36u, 711u));
		st.add_f32("vision.merger.fc2.weight", {36u, 20u}, det_weights(36u * 20u, 712u));
		st.add_f32("vision.merger.fc2.bias", {20u}, det_weights(20u, 713u));
		run_vision_parity("siglip mlp2-gelu 6x10", st, vc, make_prep(vc, 1u, 6u, 10u, 1007u), 0u);
	}
}

/* ---- Synthetic text decoder (F32, GGML-block container) -------------------------------- */

class SyntheticLlmStore : public ModelStore {
public:
	explicit SyntheticLlmStore(const ModelConfig &cfg, uint32_t seed) : cfg_(cfg), state_(seed)
	{
		const uint32_t d    = cfg.d_model;
		const uint32_t d_ff = cfg.d_ff;
		const uint32_t nh   = cfg.n_heads;
		const uint32_t nkvh = cfg.n_kv_heads;
		const uint32_t hd   = cfg.head_dim;
		const uint32_t v    = cfg.vocab_size;
		const uint32_t res  = cfg.residual_dim();

		add_f32("token_embd.weight", {d, v}, 0.15f);
		add_ones("output_norm.weight", {d});
		add_f32("output.weight", {d, v}, 0.15f);
		if (cfg.has_mhc()) {
			const uint32_t lr = cfg.hc_low_rank;
			add_ones("output_hc_norm.weight", {res});
			add_f32("output_hc_down.weight", {res, lr}, 0.08f);
			add_f32("output_hc_up.weight", {lr, res}, 0.08f);
		}
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			add_ones(p + "attn_norm.weight", {d});
			add_ones(p + "ffn_norm.weight", {d});
			add_f32(p + "attn_q.weight", {d, nh * hd}, 0.12f);
			add_f32(p + "attn_k.weight", {d, nkvh * hd}, 0.12f);
			add_f32(p + "attn_v.weight", {d, nkvh * hd}, 0.12f);
			add_f32(p + "attn_output.weight", {nh * hd, d}, 0.12f);
			add_f32(p + "ffn_gate.weight", {d, d_ff}, 0.10f);
			add_f32(p + "ffn_up.weight", {d, d_ff}, 0.10f);
			add_f32(p + "ffn_down.weight", {d_ff, d}, 0.10f);
			if (cfg.has_mhc()) {
				const uint32_t lr = cfg.hc_low_rank;
				for (const char *site : {"hc_attn_", "hc_ffn_"}) {
					add_ones(p + site + "norm.weight", {res});
					add_f32(p + site + "up.weight", {lr, res}, 0.08f);
					add_f32(p + site + "down.weight", {res, lr}, 0.08f);
					add_f32(p + site + "inject.weight", {res, cfg.hc_mult}, 0.08f);
				}
			}
		}
	}

	bool   is_open() const override { return true; }
	size_t file_size() const override { return 0u; }
	size_t shard_count() const override { return 1u; }
	int parse_model_config(ModelConfig &out, std::string *) const override { out = cfg_; return 0; }
	int load_tokenizer(Tokenizer &, std::string *) const override { return -ENOTSUP; }
	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = views_.find(name);
		return (it != views_.end()) ? &it->second : nullptr;
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn) const override
	{
		for (const auto &kv : views_)
			fn(kv.first, kv.second);
	}
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &, const uint8_t **out_ptr,
			       size_t *out_nbytes, std::string *) const override
	{
		*out_ptr    = tv.data;
		*out_nbytes = tv.nbytes;
		return 0;
	}

private:
	float next_f(float scale)
	{
		state_ = state_ * 1664525u + 1013904223u;
		const float u = static_cast<float>(state_ >> 8) / static_cast<float>(1u << 24);
		return (u * 2.0f - 1.0f) * scale;
	}
	void add_f32(const std::string &name, const std::vector<uint64_t> &dims, float scale)
	{
		uint64_t ne = 1u;
		for (uint64_t d : dims)
			ne *= d;
		auto buf = std::make_unique<std::vector<float>>(static_cast<size_t>(ne));
		for (float &x : *buf)
			x = next_f(scale);
		register_view(name, dims, std::move(buf));
	}
	void add_ones(const std::string &name, const std::vector<uint64_t> &dims)
	{
		uint64_t ne = 1u;
		for (uint64_t d : dims)
			ne *= d;
		register_view(name, dims, std::make_unique<std::vector<float>>(static_cast<size_t>(ne), 1.0f));
	}
	void register_view(const std::string &name, const std::vector<uint64_t> &dims,
			   std::unique_ptr<std::vector<float>> buf)
	{
		TensorView tv{};
		tv.name   = name;
		tv.format = WeightFormat::GgmlBlock;
		tv.type   = GgmlType::F32;
		tv.ndims  = static_cast<uint32_t>(dims.size());
		for (size_t i = 0; i < dims.size() && i < 4u; i++)
			tv.dims[i] = dims[i];
		tv.data   = reinterpret_cast<const uint8_t *>(buf->data());
		tv.nbytes = buf->size() * sizeof(float);
		blobs_.push_back(std::move(buf));
		views_[name] = tv;
	}

	ModelConfig                                      cfg_;
	uint32_t                                         state_;
	std::vector<std::unique_ptr<std::vector<float>>> blobs_;
	std::map<std::string, TensorView>                views_;
};

static ModelConfig llm_cfg(bool mhc)
{
	ModelConfig cfg{};
	cfg.arch        = ArchKind::Qwen3;
	cfg.arch_name   = "qwen3";
	cfg.vocab_size  = 64u;
	cfg.n_layers    = 2u;
	cfg.d_model     = 64u;
	cfg.d_ff        = 128u;
	cfg.n_heads     = 4u;
	cfg.n_kv_heads  = 2u;
	cfg.head_dim    = 16u;
	cfg.rotary_dim  = 16u;
	cfg.max_seq_len = 64u;
	cfg.rope_theta  = 10000.0f;
	cfg.rope_neox   = true;
	cfg.mrope.enabled     = true;
	cfg.mrope.interleaved = true;
	cfg.mrope.section[0]  = 4u;
	cfg.mrope.section[1]  = 2u;
	cfg.mrope.section[2]  = 2u;
	if (mhc) {
		cfg.hc_mult     = 4u;
		cfg.hc_low_rank = 8u;
		cfg.mhc_variant = MhcVariant::Qwen4Exp;
	}
	return cfg;
}

struct LlmTrace {
	std::vector<std::string>        names;
	std::vector<std::vector<float>> logits;
	int32_t                         mrope_delta   = 0;
	int32_t                         delta_readback = 99;
	int32_t                         snap_delta    = 99;
	int32_t                         restored_delta = 99;
	int32_t                         reset_delta   = 99;
};

#define STEP(cond, what)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: llm scenario step '%s' failed\n", __FILE__,  \
				     __LINE__, what);                                              \
			g_failures++;                                                              \
			return false;                                                              \
		}                                                                                  \
	} while (0)

/*
 * Prefill 12 tokens (a 2x3 image at tokens 2..7 when `multimodal`), decode 3 steps on slot 0,
 * snapshot -> restore into slot 1 -> decode, batched decode over both slots, slot reset.
 */
static bool run_llm_scenario(ComputeBackend &be, const ModelStore &st, const ModelConfig &cfg,
			     bool multimodal, LlmTrace &tr)
{
	const uint32_t L = cfg.n_layers;
	const uint32_t V = cfg.vocab_size;
	const uint32_t d = cfg.d_model;
	STEP(be.load_model(st, cfg, 0u, L, true, true) == 0, "load_model");
	KvPoolConfig kv{};
	kv.max_seq_len   = 64u;
	kv.max_slots     = 2u;
	kv.prefill_chunk = 16u;
	STEP(be.alloc_state_paged(kv) == 0, "alloc_state_paged");

	const uint32_t n = 12u;
	int32_t toks[12];
	for (uint32_t i = 0; i < n; i++)
		toks[i] = static_cast<int32_t>((i * 11u + 3u) % V);
	std::vector<float> row(V);
	auto push = [&](const char *name) {
		tr.names.push_back(name);
		tr.logits.push_back(row);
	};

	int32_t              delta = 0;
	std::vector<int32_t> pos3;
	const uint32_t       vis_rows[6] = {2u, 3u, 4u, 5u, 6u, 7u};
	std::vector<float>   vis_emb, ds0_emb, ds1_emb;
	if (multimodal) {
		std::vector<VisionImageSpan> spans(1);
		spans[0].token_offset = 2u;
		spans[0].n_tokens     = 6u;
		spans[0].grid_t       = 1u;
		spans[0].grid_h       = 2u;
		spans[0].grid_w       = 3u;
		std::string err;
		STEP(vision_build_mrope_positions(n, spans, pos3, delta, &err) == 0, "vision_build_mrope_positions");
		STEP(delta < 0, "image span yields mrope_delta < 0");
		vis_emb = det_weights(6u * d, 900u, 0.25f);
		ds0_emb = det_weights(6u * d, 901u, 0.10f);
		ds1_emb = det_weights(6u * d, 902u, 0.10f);
	}
	tr.mrope_delta = delta;

	STEP(be.embed_tokens(toks, n) == 0, "embed_tokens");
	if (multimodal) {
		STEP(be.inject_token_embeddings(n, vis_rows, vis_emb.data(), 6u) == 0, "inject_token_embeddings");
		STEP(be.set_deepstack_embeddings(0u, n, vis_rows, ds0_emb.data(), 6u) == 0, "set_deepstack_embeddings(0)");
		STEP(be.set_deepstack_embeddings(L - 1u, n, vis_rows, ds1_emb.data(), 6u) == 0,
		     "set_deepstack_embeddings(last)");
		STEP(be.set_mrope_positions(pos3.data(), n) == 0, "set_mrope_positions");
	}
	STEP(be.run_layer_range_slot(0u, L, 0u, 0u, n) == 0, "prefill");
	STEP(be.final_norm_and_lm_head(n, true, row.data()) == 0, "prefill logits");
	push("prefill");

	/* Transient inputs must not leak into the next chunk: a second text-only prefill chunk is plain RoPE. */
	be.set_slot_mrope_delta(0u, delta);
	tr.delta_readback = be.slot_mrope_delta(0u);

	StateSnapshot snap;
	STEP(be.capture_state_snapshot_slot(0u, n, 0u, snap) == 0, "capture_state_snapshot_slot");
	tr.snap_delta = snap.mrope_delta;

	for (uint32_t i = 0; i < 3u; i++) {
		const int32_t tok = static_cast<int32_t>((i * 7u + 13u) % V);
		STEP(be.embed_tokens(&tok, 1u) == 0, "decode embed");
		STEP(be.run_layer_range_slot(0u, L, 0u, n + i, 1u) == 0, "decode");
		STEP(be.final_norm_and_lm_head(1u, true, row.data()) == 0, "decode logits");
		push(("decode " + std::to_string(i)).c_str());
	}

	STEP(be.restore_state_snapshot_slot(1u, snap, n, 0u) == 0, "restore_state_snapshot_slot");
	tr.restored_delta = be.slot_mrope_delta(1u);
	{
		const int32_t tok = 13 % static_cast<int32_t>(V);
		STEP(be.embed_tokens(&tok, 1u) == 0, "restored decode embed");
		STEP(be.run_layer_range_slot(0u, L, 1u, n, 1u) == 0, "restored decode");
		STEP(be.final_norm_and_lm_head(1u, true, row.data()) == 0, "restored decode logits");
		push("restored decode");
	}

	{
		BatchItem items[2] = {BatchItem{0u, n + 3u}, BatchItem{1u, n + 1u}};
		const int32_t btoks[2] = {5, 9};
		std::vector<float> bl(static_cast<size_t>(2u) * V);
		STEP(be.embed_tokens(btoks, 2u) == 0, "batched embed");
		STEP(be.run_layer_range_batched(0u, L, items, 2u) == 0, "batched decode");
		STEP(be.final_norm_and_lm_head(2u, false, bl.data()) == 0, "batched logits");
		row.assign(bl.begin(), bl.begin() + V);
		push("batched slot 0");
		row.assign(bl.begin() + V, bl.end());
		push("batched slot 1");
	}

	be.reset_slot(0u);
	tr.reset_delta = be.slot_mrope_delta(0u);
	return true;
}

static const std::vector<float> *find_step(const LlmTrace &tr, const char *name)
{
	for (size_t i = 0; i < tr.names.size(); i++)
		if (tr.names[i] == name)
			return &tr.logits[i];
	return nullptr;
}

static void compare_traces(const std::string &label, const LlmTrace &mtl, const LlmTrace &cpu,
			   int32_t expect_delta)
{
	CHECKF(mtl.names == cpu.names, "%s: step lists differ", label.c_str());
	for (size_t i = 0; i < std::min(mtl.logits.size(), cpu.logits.size()); i++)
		expect_parity(label + " " + cpu.names[i], mtl.logits[i], cpu.logits[i]);
	for (const LlmTrace *t : {&mtl, &cpu}) {
		const char *who = (t == &mtl) ? "metal" : "cpu";
		CHECKF(t->delta_readback == expect_delta, "%s %s: slot_mrope_delta readback %d != %d",
		       label.c_str(), who, t->delta_readback, expect_delta);
		CHECKF(t->snap_delta == expect_delta, "%s %s: StateSnapshot::mrope_delta %d != %d",
		       label.c_str(), who, t->snap_delta, expect_delta);
		CHECKF(t->restored_delta == expect_delta, "%s %s: restored slot mrope_delta %d != %d",
		       label.c_str(), who, t->restored_delta, expect_delta);
		CHECKF(t->reset_delta == 0, "%s %s: reset_slot did not zero mrope_delta (%d)", label.c_str(), who,
		       t->reset_delta);
	}
	/* Restoring slot 0's snapshot into slot 1 must decode like slot 0 did. */
	const auto *d0 = find_step(mtl, "decode 0");
	const auto *r0 = find_step(mtl, "restored decode");
	if (d0 && r0)
		expect_parity(label + " metal restored-vs-original decode", *r0, *d0);
}

static void test_llm_hooks(bool mhc)
{
	const std::string tag = mhc ? "hc_mult=4" : "hc_mult=1";
	const ModelConfig cfg = llm_cfg(mhc);
	SyntheticLlmStore st(cfg, mhc ? 4343u : 4242u);

	LlmTrace cpu_mm, cpu_text;
	auto     cpu = create_cpu_backend();
	CHECK(cpu != nullptr);
	if (!cpu)
		return;
	CHECKF(run_llm_scenario(*cpu, st, cfg, true, cpu_mm), "%s: cpu multimodal scenario", tag.c_str());
	{
		auto cpu2 = create_cpu_backend();
		CHECKF(run_llm_scenario(*cpu2, st, cfg, false, cpu_text), "%s: cpu text-only scenario", tag.c_str());
	}
	for (const auto &row : cpu_mm.logits)
		for (float f : row)
			if (!std::isfinite(f)) {
				CHECKF(false, "%s: cpu logits non-finite", tag.c_str());
				break;
			}
	CHECKF(cpu_mm.mrope_delta < 0, "%s: expected mrope_delta < 0", tag.c_str());
	if (g_skip_metal)
		return;

	auto mtl = create_metal_backend(nullptr);
	CHECKF(mtl != nullptr, "%s: create_metal_backend", tag.c_str());
	if (!mtl)
		return;
	LlmTrace mtl_mm, mtl_text;
	CHECKF(run_llm_scenario(*mtl, st, cfg, true, mtl_mm), "%s: metal multimodal scenario", tag.c_str());
	{
		auto mtl2 = create_metal_backend(nullptr);
		CHECK(mtl2 != nullptr);
		if (mtl2)
			CHECKF(run_llm_scenario(*mtl2, st, cfg, false, mtl_text), "%s: metal text-only scenario",
			       tag.c_str());
	}
	if (mtl_mm.logits.empty() || mtl_text.logits.empty())
		return;

	compare_traces(tag + " multimodal", mtl_mm, cpu_mm, cpu_mm.mrope_delta);
	compare_traces(tag + " text-only", mtl_text, cpu_text, 0);

	/* The hooks must change the result (injection + DeepStack + MRoPE are not no-ops on Metal). */
	CHECKF(max_abs_diff(mtl_mm.logits[0], mtl_text.logits[0]) > 1e-3,
	       "%s: multimodal prefill logits equal text-only logits", tag.c_str());
}

int main()
{
	const char *skip = std::getenv("CINDER_TEST_SKIP_METAL");
	g_skip_metal     = (skip != nullptr && skip[0] != '\0' && skip[0] != '0');

	test_vision_qwen3vl();
	test_vision_pixtral();
	test_vision_siglip();
	test_llm_hooks(false);
	test_llm_hooks(true);

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_vision_metal: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_vision_metal: %s\n",
		    g_skip_metal ? "CPU fixture checks passed (Metal skipped)"
				 : "Metal vision + multimodal text-decoder parity checks passed");
	return 0;
}
