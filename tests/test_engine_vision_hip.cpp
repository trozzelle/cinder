/*
 * Cinder: tests/test_engine_vision_hip.cpp
 *
 * HipVisionBackend + HipBackend multimodal hooks.
 *
 *   --mock <test_mock_hip.dylib>   ASan/UBSan lifecycle and launch-structure checks against the mock HIP
 *                                  runtime (no GPU): HipVisionBackend load/encode/unload/rollback/leak
 *                                  behaviour and its kernel sequence, HipBackend inject_token_embeddings /
 *                                  set_deepstack_embeddings / 3D MRoPE dispatch, DECODE_STEP_ARG_ROPE_POS
 *                                  (rope position vs KV position) with HIP Graph decode, mrope_delta
 *                                  snapshot / reset semantics and transient-state clearing.
 *   (default)                      live R9700: HipVisionBackend vs CpuVisionBackend (Qwen3-VL + DeepStack on a
 *                                  14 x 18 grid, Pixtral SwiGLU + spatial merger, SigLIP avg-pool), HipBackend
 *                                  vs CpuRefBackend (injection, DeepStack, interleaved 3D MRoPE prefill and
 *                                  multi-step decode with mrope_delta < 0 under HIP Graph replay, batched
 *                                  decode, snapshot / restore), and direct kernel checks (hc_mult = 4
 *                                  broadcast, odd-shape FP16 GEMM, segmented bidirectional attention).
 *                                  Requires CINDER_HSACO (see `make test-engine-vision-hip`).
 */
#include "backend.h"
#include "artifact_paths.h"
#include "hip_graph_cache.h"
#include "mock_hip.h"
#include "model_config.h"
#include "model_store.h"
#include "vision_backend.h"
#include "vision_config.h"
#include "vision_preprocess.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <functional>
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

/* Aborts the enclosing void function: later steps depend on this one. */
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


/* ---- Minimal in-memory ModelStore for synthetic F32 ViT & LLM tests ---- */
class SyntheticStore : public ModelStore {
public:
	ModelConfig  model_cfg;
	VisionConfig vis_cfg;
	bool         has_vis = false;

	void add_f32(const std::string &name,
		     const std::vector<uint64_t> &dims,
		     std::vector<float> vals)
	{
		Entry e;
		e.bytes.resize(vals.size() * sizeof(float));
		if (!vals.empty())
			std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
		e.tv.name   = name;
		e.tv.type   = GgmlType::F32;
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
	void for_each_tensor(
		const std::function<void(const std::string &, const TensorView &)> &fn) const override
	{
		for (const auto &kv : entries_)
			fn(kv.first, kv.second.tv);
	}
	int parse_model_config(ModelConfig &out, std::string * /*err*/) const override
	{
		out = model_cfg;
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
	int resolve_tokenizer_source(TokenizerSource & /*tok*/, std::string * /*err*/) const override
	{
		return -ENOTSUP;
	}
	int materialize_tensor(const TensorView &tv,
			       std::vector<uint8_t> & /*scratch*/,
			       const uint8_t **out_ptr,
			       size_t *out_nbytes,
			       std::string * /*err*/) const override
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

static std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.05f)
{
	std::vector<float> v(n);
	uint32_t s = seed ^ 0x9E3779B9u;
	for (size_t i = 0; i < n; i++) {
		s = s * 1664525u + 1013904223u;
		float f = static_cast<float>(static_cast<int32_t>(s >> 8) - (1 << 23)) /
			  static_cast<float>(1 << 23);
		v[i] = f * scale;
	}
	return v;
}
static void populate_common_vit_blocks(SyntheticStore &st, const VisionConfig &vc, bool split_qkv)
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
			st.add_f32(p + "ln1.bias", {D}, std::vector<float>(D, 0.0f));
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
			st.add_f32(p + "ln2.bias", {D}, std::vector<float>(D, 0.0f));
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
			st.add_f32("vision.post_ln.bias", {D}, std::vector<float>(D, 0.0f));
	}
}

/* ------------------------------------------------------------------ */
/* Synthetic vision models                                              */
/* ------------------------------------------------------------------ */

struct VisionCase {
	std::string       name;
	SyntheticStore    st;
	VisionConfig      vc;
	PreprocessedImage prep;
	uint32_t          n_matmuls = 0u; /* vision_gemm_f16 launches per encode */
	uint32_t          n_ropes   = 0u;
};

static PreprocessedImage make_prep(const VisionConfig &vc, uint32_t gh, uint32_t gw, uint32_t seed)
{
	PreprocessedImage p;
	const uint32_t m = (vc.projector_kind == VisionProjectorKind::QwenSpatialMerger ||
			    (vc.projector_kind == VisionProjectorKind::PixtralMergerMlp && vc.has_spatial_patch_merger))
				   ? vc.spatial_merge_size
				   : 1u;
	p.geom.grid_t    = 1u;
	p.geom.grid_h    = gh;
	p.geom.grid_w    = gw;
	p.geom.merged_h  = gh / m;
	p.geom.merged_w  = gw / m;
	p.geom.n_patches = gh * gw;
	p.geom.n_visual_tokens = p.geom.merged_h * p.geom.merged_w;
	p.geom.n_prompt_tokens = p.geom.n_visual_tokens;
	p.patch_dim = vc.patch_input_dim();
	p.patches   = det_weights(static_cast<size_t>(p.geom.n_patches) * p.patch_dim, seed, 1.0f);
	return p;
}

/* Qwen3-VL + DeepStack, 14 x 18 = 252 patches (not a multiple of 32 or of the 64-row GEMM tile). */
static std::unique_ptr<VisionCase> make_qwen_case(uint32_t gh = 14u, uint32_t gw = 18u)
{
	auto c = std::make_unique<VisionCase>();
	c->name = "qwen3_vl";
	VisionConfig &vc = c->vc;
	vc.arch                     = VisionArch::Qwen3Vl;
	vc.norm_kind                = VisionNormKind::LayerNorm;
	vc.act_kind                 = VisionActKind::GeluTanh;
	vc.pos_embed_kind           = VisionPosEmbedKind::Learned2DBilinear;
	vc.projector_kind           = VisionProjectorKind::QwenSpatialMerger;
	vc.depth                    = 2u;
	vc.hidden_size              = 16u;
	vc.intermediate_size        = 32u;
	vc.out_hidden_size          = 24u;
	vc.num_heads                = 2u;
	vc.patch_size               = 4u;
	vc.temporal_patch_size      = 2u;
	vc.spatial_merge_size       = 2u;
	vc.num_position_embeddings  = 16u;
	vc.deepstack_visual_indexes = {0u, 1u};
	c->st.vis_cfg = vc;
	c->st.has_vis = true;
	populate_common_vit_blocks(c->st, vc, false);
	const uint32_t MD = 16u * 4u;
	c->st.add_f32("vision.merger.norm.weight", {16u}, det_weights(16u, 480u, 0.2f));
	c->st.add_f32("vision.merger.norm.bias", {16u}, det_weights(16u, 481u, 0.2f));
	c->st.add_f32("vision.merger.fc1.weight", {MD, MD}, det_weights(MD * MD, 500u));
	c->st.add_f32("vision.merger.fc1.bias", {MD}, det_weights(MD, 501u));
	c->st.add_f32("vision.merger.fc2.weight", {MD, 24u}, det_weights(MD * 24u, 502u));
	c->st.add_f32("vision.merger.fc2.bias", {24u}, det_weights(24u, 503u));
	for (uint32_t ds = 0; ds < 2u; ds++) {
		const std::string p = "vision.deepstack." + std::to_string(ds) + ".";
		c->st.add_f32(p + "norm.weight", {MD}, det_weights(MD, 490u + ds, 0.2f));
		c->st.add_f32(p + "norm.bias", {MD}, det_weights(MD, 492u + ds, 0.2f));
		c->st.add_f32(p + "fc1.weight", {MD, MD}, det_weights(MD * MD, 510u + ds * 10u));
		c->st.add_f32(p + "fc1.bias", {MD}, det_weights(MD, 511u + ds * 10u));
		c->st.add_f32(p + "fc2.weight", {MD, 24u}, det_weights(MD * 24u, 512u + ds * 10u));
		c->st.add_f32(p + "fc2.bias", {24u}, det_weights(24u, 513u + ds * 10u));
	}
	c->prep      = make_prep(vc, gh, gw, 7u);
	c->n_matmuls = 1u + vc.depth * 4u + 2u * 2u + 2u;
	c->n_ropes   = vc.depth;
	return c;
}

/* Pixtral: RMSNorm, pre-norm, SwiGLU, torch.unfold spatial merger + GELU MLP, 6 x 10 patches. */
static std::unique_ptr<VisionCase> make_pixtral_case()
{
	auto c = std::make_unique<VisionCase>();
	c->name = "pixtral";
	VisionConfig &vc = c->vc;
	vc.arch                     = VisionArch::Pixtral;
	vc.norm_kind                = VisionNormKind::RmsNorm;
	vc.act_kind                 = VisionActKind::SiluGated;
	vc.pos_embed_kind           = VisionPosEmbedKind::None;
	vc.projector_kind           = VisionProjectorKind::PixtralMergerMlp;
	vc.has_pre_norm             = true;
	vc.has_qkv_bias             = false;
	vc.has_mlp_bias             = false;
	vc.has_patch_bias           = false;
	vc.has_spatial_patch_merger = true;
	vc.depth                    = 2u;
	vc.hidden_size              = 16u;
	vc.intermediate_size        = 32u;
	vc.out_hidden_size          = 24u;
	vc.num_heads                = 2u;
	vc.patch_size               = 4u;
	vc.temporal_patch_size      = 1u;
	vc.spatial_merge_size       = 2u;
	vc.image_size               = 16u;
	c->st.vis_cfg = vc;
	c->st.has_vis = true;
	populate_common_vit_blocks(c->st, vc, true);
	c->st.add_f32("vision.merger.norm.weight", {16u}, det_weights(16u, 580u, 0.3f));
	c->st.add_f32("vision.merger.patch_merger.weight", {64u, 16u}, det_weights(64u * 16u, 600u));
	c->st.add_f32("vision.merger.fc1.weight", {16u, 24u}, det_weights(16u * 24u, 601u));
	c->st.add_f32("vision.merger.fc1.bias", {24u}, det_weights(24u, 602u));
	c->st.add_f32("vision.merger.fc2.weight", {24u, 24u}, det_weights(24u * 24u, 603u));
	c->st.add_f32("vision.merger.fc2.bias", {24u}, det_weights(24u, 604u));
	c->prep      = make_prep(vc, 6u, 10u, 11u);
	c->n_matmuls = 1u + vc.depth * 5u + 1u + 2u;
	c->n_ropes   = vc.depth;
	return c;
}

/* SigLIP: LayerNorm + post-norm, learned (bicubic-resized) positions, 2 x 2 avg-pool + Gemma RMSNorm + input_proj. */
static std::unique_ptr<VisionCase> make_siglip_case()
{
	auto c = std::make_unique<VisionCase>();
	c->name = "siglip";
	VisionConfig &vc = c->vc;
	vc.arch                    = VisionArch::SigLip;
	vc.norm_kind               = VisionNormKind::LayerNorm;
	vc.act_kind                = VisionActKind::GeluTanh;
	vc.pos_embed_kind          = VisionPosEmbedKind::Learned2DBicubic;
	vc.projector_kind          = VisionProjectorKind::SigLipAvgPoolRms;
	vc.has_post_norm           = true;
	vc.depth                   = 2u;
	vc.hidden_size             = 16u;
	vc.intermediate_size       = 32u;
	vc.out_hidden_size         = 24u;
	vc.num_heads               = 2u;
	vc.patch_size              = 4u;
	vc.temporal_patch_size     = 1u;
	vc.spatial_merge_size      = 1u;
	vc.image_size              = 16u;
	vc.num_position_embeddings = 16u;
	vc.mm_tokens_per_image     = 25u; /* 10 x 10 patches -> 2 x 2 avg-pool -> 5 x 5 */
	c->st.vis_cfg = vc;
	c->st.has_vis = true;
	populate_common_vit_blocks(c->st, vc, true);
	c->st.add_f32("vision.merger.soft_emb_norm.weight", {16u}, det_weights(16u, 700u, 0.2f));
	c->st.add_f32("vision.merger.input_proj.weight", {16u, 24u}, det_weights(16u * 24u, 701u));
	c->prep      = make_prep(vc, 10u, 10u, 13u);
	c->n_matmuls = 1u + vc.depth * 4u + 1u;
	c->n_ropes   = 0u;
	return c;
}

/* ------------------------------------------------------------------ */
/* Comparison helpers                                                   */
/* ------------------------------------------------------------------ */

struct DiffStats {
	double max_abs = 0.0;
	double cosine  = 1.0;
	bool   finite  = true;
};

static DiffStats diff_stats(const float *a, const float *b, size_t n)
{
	DiffStats s;
	double dot = 0.0, na = 0.0, nb = 0.0;
	for (size_t i = 0; i < n; i++) {
		if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
			s.finite = false;
		s.max_abs = std::max(s.max_abs, std::fabs(static_cast<double>(a[i]) - b[i]));
		dot += static_cast<double>(a[i]) * b[i];
		na += static_cast<double>(a[i]) * a[i];
		nb += static_cast<double>(b[i]) * b[i];
	}
	s.cosine = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 1.0;
	return s;
}

static bool close_enough(const char *what, const float *a, const float *b, size_t n)
{
	const DiffStats s = diff_stats(a, b, n);
	const bool ok = s.finite && s.max_abs < 5e-3 && s.cosine > 0.9999;
	std::printf("  %-34s n=%-7zu max_abs_diff=%.3e cosine=%.7f %s\n", what, n, s.max_abs, s.cosine,
		    ok ? "ok" : "MISMATCH");
	if (!ok)
		g_failures++;
	return ok;
}

/* ------------------------------------------------------------------ */
/* Mock HIP runtime access                                              */
/* ------------------------------------------------------------------ */

struct MockCtx {
	std::string path;
	void       *dl = nullptr;
	mock_hip_state *(*get_state)() = nullptr;
	void (*reset_state)()          = nullptr;
	const char *(*function_name)(int) = nullptr;
	int (*set_signature)(const char *, const char *) = nullptr;
};

static std::string temp_hsaco_path()
{
	char tmpl[] = "/tmp/cinder_vision_hsaco_XXXXXX";
	int  fd     = ::mkstemp(tmpl);
	if (fd < 0)
		return {};
	std::vector<uint8_t> elf(128u, 0u);
	elf[0] = 0x7Fu;
	elf[1] = 'E';
	elf[2] = 'L';
	elf[3] = 'F';
	const ssize_t w = ::write(fd, elf.data(), elf.size());
	::close(fd);
	if (w != static_cast<ssize_t>(elf.size())) {
		::unlink(tmpl);
		return {};
	}
	return tmpl;
}

static int count_launches(const mock_hip_state *s, const char *name)
{
	int n = 0;
	for (int i = 0; i < s->launch_log_count; i++)
		if (std::strcmp(s->launch_log[i].name, name) == 0)
			n++;
	return n;
}

static int first_launch(const mock_hip_state *s, const char *name, int from = 0)
{
	for (int i = from; i < s->launch_log_count; i++)
		if (std::strcmp(s->launch_log[i].name, name) == 0)
			return i;
	return -1;
}

static bool function_resolved(const MockCtx &mc, const char *name)
{
	const int n = mc.get_state()->get_fn_calls;
	for (int i = 0; i < n; i++)
		if (std::strcmp(mc.function_name(i), name) == 0)
			return true;
	return false;
}

/* ------------------------------------------------------------------ */
/* HipVisionBackend (mock runtime)                                      */
/* ------------------------------------------------------------------ */

static size_t logged_alloc_bytes(const mock_hip_state *s)
{
	size_t n = 0u;
	for (int i = 0; i < s->alloc_log_count; i++)
		n += s->alloc_log[i].bytes;
	return n;
}

static void mock_vision_case(const MockCtx &mc, VisionCase &c)
{
	std::printf("[mock] HipVisionBackend %s\n", c.name.c_str());
	mock_hip_state *s = mc.get_state();
	std::string     err;

	auto cpu = create_cpu_vision_backend();
	REQUIRE(cpu->load(c.st, c.vc, &err) == 0);
	VisionOutput ref;
	REQUIRE(cpu->encode(c.prep, ref, &err) == 0);

	mc.reset_state();
	auto hip = create_hip_vision_backend();
	REQUIRE(hip != nullptr);
	CHECK(hip->kind() == BackendKind::Hip);
	CHECK(hip->memory_bytes() == 0u);
	REQUIRE(hip->load(c.st, c.vc, &err) == 0);
	CHECK(s->module_load_count == 1);
	CHECK(hip->memory_bytes() > 0u);
	CHECK(hip->memory_bytes() == logged_alloc_bytes(s)); /* every device byte is accounted */
	const size_t weight_bytes = hip->memory_bytes();
	CHECK(!hip->device_name().empty());

	/* Encoding before the weights are resident, and a patch buffer of the wrong size, are rejected. */
	{
		PreprocessedImage bad = c.prep;
		bad.patches.pop_back();
		VisionOutput o;
		CHECK(hip->encode(bad, o, &err) == -EINVAL);
		CHECK(o.embeddings.empty());
	}

	s->launch_log_count = 0;
	VisionOutput out;
	REQUIRE(hip->encode(c.prep, out, &err) == 0);
	CHECK(out.n_tokens == ref.n_tokens && out.d_model == ref.d_model);
	CHECK(out.grid_t == ref.grid_t && out.grid_h == ref.grid_h && out.grid_w == ref.grid_w);
	CHECK(out.embeddings.size() == ref.embeddings.size());
	CHECK(out.deepstack.size() == ref.deepstack.size());
	for (size_t i = 0; i < std::min(out.deepstack.size(), ref.deepstack.size()); i++) {
		CHECK(out.deepstack[i].first == ref.deepstack[i].first);
		CHECK(out.deepstack[i].second.size() == ref.deepstack[i].second.size());
	}
	CHECK(hip->memory_bytes() > weight_bytes); /* scratch activations are device-resident now */
	CHECK(hip->memory_bytes() == logged_alloc_bytes(s));
	CHECK_EQ(count_launches(s, "vision_gemm_f16"), c.n_matmuls);
	CHECK_EQ(count_launches(s, "vision_flash_attn_bidir"), c.vc.depth);
	CHECK_EQ(count_launches(s, "vision_rope_2d"), c.n_ropes);
	CHECK_EQ(s->pending_async_ops, 0); /* the stream is drained before encode() returns */

	/* A second encode of the same image reuses the scratch: no new device allocation. */
	const int allocs = s->malloc_count;
	VisionOutput out2;
	REQUIRE(hip->encode(c.prep, out2, &err) == 0);
	CHECK_EQ(s->malloc_count, allocs);
	CHECK(out2.n_tokens == out.n_tokens);

	/* A larger image grows the scratch (old buffers are freed only once the stream is idle). */
	if (c.vc.arch == VisionArch::Qwen3Vl) {
		PreprocessedImage big = make_prep(c.vc, 16u, 20u, 9u);
		VisionOutput o3;
		REQUIRE(hip->encode(big, o3, &err) == 0);
		CHECK(o3.n_tokens == 80u);
		CHECK_EQ(s->free_while_async_pending, 0);
	}

	hip->unload();
	CHECK(hip->memory_bytes() == 0u);
	CHECK_EQ(s->active_allocs, 0);
	CHECK_EQ(s->module_unload_count, s->module_load_count);
	{
		VisionOutput o;
		CHECK(hip->encode(c.prep, o, &err) == -EINVAL);
	}

	/* load() after unload() works again; destruction without unload() releases everything. */
	REQUIRE(hip->load(c.st, c.vc, &err) == 0);
	hip.reset();
	CHECK_EQ(s->active_allocs, 0);
	CHECK_EQ(s->module_unload_count, s->module_load_count);

	/* A device allocation failure mid-upload rolls everything back. */
	for (int fail_at : {0, 3, 17}) {
		auto h2 = create_hip_vision_backend();
		s->fail_malloc_after = fail_at;
		CHECK(h2->load(c.st, c.vc, &err) != 0);
		s->fail_malloc_after = -1;
		CHECK_EQ(s->active_allocs, 0);
		CHECK(h2->memory_bytes() == 0u);
	}
	/* A missing kernel in the code object is a load error, not a crash. */
	{
		auto h3 = create_hip_vision_backend();
		s->fail_get_fn_index = 5;
		CHECK(h3->load(c.st, c.vc, &err) != 0);
		s->fail_get_fn_index = -1;
		CHECK_EQ(s->active_allocs, 0);
	}
}

/* SigLIP projector RMSNorm offset flag and vision_feature_layer block count reach the device kernels. */
static void mock_siglip_variants(const MockCtx &mc)
{
	std::printf("[mock] HipVisionBackend siglip soft_emb_norm_offset / vision_feature_layer\n");
	mock_hip_state *s = mc.get_state();
	struct Variant {
		bool    offset_applied;
		int32_t feature_layer;
		int     blocks;
		int     add_one;
	};
	for (const Variant v : {Variant{false, -1, 2, 1}, Variant{true, -1, 2, 0}, Variant{false, -2, 1, 1},
				Variant{true, -2, 1, 0}, Variant{false, 1, 1, 1}}) {
		auto c = make_siglip_case();
		c->vc.soft_emb_norm_offset_applied = v.offset_applied;
		c->vc.vision_feature_layer         = v.feature_layer;
		std::string err;
		auto        cpu = create_cpu_vision_backend();
		REQUIRE(cpu->load(c->st, c->vc, &err) == 0);
		VisionOutput ref;
		REQUIRE(cpu->encode(c->prep, ref, &err) == 0);

		mc.reset_state();
		mc.set_signature("vision_rmsnorm", "pppuufu");
		auto hip = create_hip_vision_backend();
		REQUIRE(hip->load(c->st, c->vc, &err) == 0);
		s->launch_log_count = 0;
		VisionOutput out;
		REQUIRE(hip->encode(c->prep, out, &err) == 0);
		CHECK_EQ(count_launches(s, "vision_flash_attn_bidir"), v.blocks);
		const int r = first_launch(s, "vision_rmsnorm");
		REQUIRE(r >= 0);
		CHECK_EQ(s->launch_log[r].n_args, 7);
		CHECK_EQ(s->launch_log[r].args[6], static_cast<unsigned long long>(v.add_one));
		CHECK(out.embeddings.size() == ref.embeddings.size());
	}
}

static void test_mock_vision(const MockCtx &mc)
{
	::setenv("CINDER_HIP_LIB", mc.path.c_str(), 1);
	const std::string hsaco = temp_hsaco_path();
	REQUIRE(!hsaco.empty());
	::setenv("CINDER_HSACO", hsaco.c_str(), 1);

	auto qwen    = make_qwen_case();
	auto pixtral = make_pixtral_case();
	auto siglip  = make_siglip_case();
	mock_vision_case(mc, *qwen);
	mock_vision_case(mc, *pixtral);
	mock_vision_case(mc, *siglip);

	/* Multi-slice video grid_t=3 dispatch check on HipVisionBackend mock. */
	{
		auto qvid = make_qwen_case(6u, 8u);
		qvid->prep.geom.grid_t = 3u;
		qvid->prep.geom.n_patches = 3u * 48u;
		qvid->prep.geom.n_visual_tokens = 3u * 12u;
		qvid->prep.patches = det_weights(static_cast<size_t>(qvid->prep.geom.n_patches) *
		                                         qvid->prep.patch_dim,
		                                 777u, 0.5f);
		mock_vision_case(mc, *qvid);
	}
	mock_siglip_variants(mc);

	/* Missing code object / runtime library are reported, not fatal. */
	{
		std::string err;
		::setenv("CINDER_HSACO", "/nonexistent/r9700_ops.hsaco", 1);
		auto h = create_hip_vision_backend();
		CHECK(h->load(qwen->st, qwen->vc, &err) != 0);
		CHECK(!err.empty());
		CHECK_EQ(mc.get_state()->active_allocs, 0);
		::setenv("CINDER_HSACO", hsaco.c_str(), 1);
		::setenv("CINDER_HIP_LIB", "/nonexistent/libamdhip64.dylib", 1);
		err.clear();
		CHECK(h->load(qwen->st, qwen->vc, &err) != 0);
		CHECK(!err.empty());
		::setenv("CINDER_HIP_LIB", mc.path.c_str(), 1);
	}
	::unlink(hsaco.c_str());
	::unsetenv("CINDER_HSACO");
}

/* ------------------------------------------------------------------ */
/* Multimodal text-decoder model                                        */
/* ------------------------------------------------------------------ */

namespace mm {
constexpr uint32_t kD = 128u, kHeads = 2u, kHd = 64u, kFf = 256u, kVocab = 32u, kLayers = 2u, kMaxSeq = 64u;
}

/* Two-layer Qwen3-style decoder, F32 weights. With mrope: interleaved sections (12, 10, 10) over 32 rotary pairs. */
static std::unique_ptr<SyntheticStore> make_llm(bool with_mrope)
{
	using namespace mm;
	auto st = std::make_unique<SyntheticStore>();
	ModelConfig &cfg = st->model_cfg;
	cfg.arch        = ArchKind::Qwen3;
	cfg.arch_name   = "qwen3";
	cfg.vocab_size  = kVocab;
	cfg.n_layers    = kLayers;
	cfg.d_model     = kD;
	cfg.d_ff        = kFf;
	cfg.n_heads     = kHeads;
	cfg.n_kv_heads  = kHeads;
	cfg.head_dim    = kHd;
	cfg.rotary_dim  = kHd;
	cfg.max_seq_len = kMaxSeq;
	cfg.rope_theta  = 10000.0f;
	cfg.rope_neox   = true;
	if (with_mrope) {
		cfg.mrope.enabled     = true;
		cfg.mrope.interleaved = true;
		cfg.mrope.section[0]  = 12u;
		cfg.mrope.section[1]  = 10u;
		cfg.mrope.section[2]  = 10u;
	}
	const float s = 0.08f;
	st->add_f32("token_embd.weight", {kD, kVocab}, det_weights(static_cast<size_t>(kD) * kVocab, 800u, 0.5f));
	st->add_f32("output_norm.weight", {kD}, std::vector<float>(kD, 1.0f));
	st->add_f32("output.weight", {kD, kVocab}, det_weights(static_cast<size_t>(kD) * kVocab, 801u, 0.3f));
	for (uint32_t l = 0; l < kLayers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		const size_t dd = static_cast<size_t>(kD) * kHeads * kHd;
		st->add_f32(p + "attn_norm.weight", {kD}, std::vector<float>(kD, 1.0f));
		st->add_f32(p + "attn_q.weight", {kD, kHeads * kHd}, det_weights(dd, 810u + l * 10u, s));
		st->add_f32(p + "attn_k.weight", {kD, kHeads * kHd}, det_weights(dd, 811u + l * 10u, s));
		st->add_f32(p + "attn_v.weight", {kD, kHeads * kHd}, det_weights(dd, 812u + l * 10u, s));
		st->add_f32(p + "attn_output.weight", {kHeads * kHd, kD}, det_weights(dd, 813u + l * 10u, s));
		st->add_f32(p + "ffn_norm.weight", {kD}, std::vector<float>(kD, 1.0f));
		st->add_f32(p + "ffn_gate.weight", {kD, kFf}, det_weights(static_cast<size_t>(kD) * kFf, 814u + l * 10u, s));
		st->add_f32(p + "ffn_up.weight", {kD, kFf}, det_weights(static_cast<size_t>(kD) * kFf, 815u + l * 10u, s));
		st->add_f32(p + "ffn_down.weight", {kFf, kD}, det_weights(static_cast<size_t>(kD) * kFf, 816u + l * 10u, s));
	}
	return st;
}

static KvPoolConfig mm_kv_pool()
{
	KvPoolConfig kv;
	kv.max_seq_len    = mm::kMaxSeq;
	kv.max_slots      = 2u;
	kv.kv_pool_tokens = mm::kMaxSeq * 2u;
	kv.kv_type_k      = KvCacheType::F16;
	kv.kv_type_v      = KvCacheType::F16;
	return kv;
}

static int mm_load(ComputeBackend &be, SyntheticStore &st)
{
	int rc = be.load_model(st, st.model_cfg, 0u, mm::kLayers, true, true);
	if (rc == 0)
		rc = be.alloc_state_paged(mm_kv_pool());
	return rc;
}

/* The scenario the multimodal prompt path drives: image rows 2..5 of an 8-token prompt. */
struct MmPrompt {
	std::vector<int32_t>  toks   = {1, 2, 3, 4, 5, 6, 7, 8};
	std::vector<uint32_t> rows   = {2u, 3u, 4u, 5u};
	std::vector<float>    emb    = det_weights(4u * mm::kD, 900u, 0.5f);
	std::vector<float>    ds0    = det_weights(4u * mm::kD, 901u, 0.2f);
	std::vector<float>    ds1    = det_weights(4u * mm::kD, 902u, 0.2f);
	std::vector<int32_t>  pos3d;
	int32_t               delta = 0;
	bool                  ok    = false;

	MmPrompt()
	{
		VisionImageSpan span;
		span.token_offset = 2u;
		span.n_tokens     = 4u;
		span.grid_t       = 1u;
		span.grid_h       = 2u;
		span.grid_w       = 2u;
		ok = vision_build_mrope_positions(8u, {span}, pos3d, delta) == 0;
	}

	/* embed -> inject -> DeepStack (layers 0 and 1) -> MRoPE coordinates -> prefill of all 8 tokens. */
	int prefill(ComputeBackend &be, uint32_t slot = 0u) const
	{
		int rc = be.embed_tokens(toks.data(), 8u);
		if (rc == 0)
			rc = be.inject_token_embeddings(8u, rows.data(), emb.data(), 4u);
		if (rc == 0)
			rc = be.set_deepstack_embeddings(0u, 8u, rows.data(), ds0.data(), 4u);
		if (rc == 0)
			rc = be.set_deepstack_embeddings(1u, 8u, rows.data(), ds1.data(), 4u);
		if (rc == 0)
			rc = be.set_mrope_positions(pos3d.data(), 8u);
		if (rc == 0)
			rc = be.run_layer_range_slot(0u, mm::kLayers, slot, 0u, 8u);
		if (rc == 0)
			be.set_slot_mrope_delta(slot, delta);
		return rc;
	}
};

static int decode_logits(ComputeBackend &be, int32_t tok, uint32_t slot, uint32_t pos, std::vector<float> &logits)
{
	logits.assign(mm::kVocab, 0.0f);
	int rc = be.embed_tokens(&tok, 1u);
	if (rc == 0)
		rc = be.run_layer_range_slot(0u, mm::kLayers, slot, pos, 1u);
	if (rc == 0)
		rc = be.final_norm_and_lm_head(1u, true, logits.data());
	if (rc == 0)
		rc = be.sync();
	return rc;
}

struct ScopedGraphEnv {
	std::string saved;
	bool        had = false;
	explicit ScopedGraphEnv(const char *value)
	{
		if (const char *old = std::getenv(kHipGraphDisableEnv)) {
			had   = true;
			saved = old;
		}
		set(value);
	}
	~ScopedGraphEnv() { set(had ? saved.c_str() : nullptr); }
	ScopedGraphEnv(const ScopedGraphEnv &) = delete;
	ScopedGraphEnv &operator=(const ScopedGraphEnv &) = delete;

private:
	static void set(const char *value)
	{
		if (value)
			::setenv(kHipGraphDisableEnv, value, 1);
		else
			::unsetenv(kHipGraphDisableEnv);
	}
};

/* The DecodeStepArgs of the last upload (the mock's "device" pointers are host pointers). */
static const DecodeStepArgs *last_step_args(const mock_hip_state *s)
{
	for (int i = s->copy_log_count - 1; i >= 0; i--) {
		const mock_hip_copy_record &c = s->copy_log[i];
		if (c.kind == MOCK_HIP_COPY_H2D && c.bytes == sizeof(DecodeStepArgs))
			return static_cast<const DecodeStepArgs *>(c.dst);
	}
	return nullptr;
}

/* ------------------------------------------------------------------ */
/* HipBackend multimodal hooks (mock runtime)                           */
/* ------------------------------------------------------------------ */

static void mock_hipbackend_eager(const MockCtx &mc, const std::string &hsaco)
{
	std::printf("[mock] HipBackend multimodal hooks (eager)\n");
	mock_hip_state *s = mc.get_state();
	ScopedGraphEnv graphs_off("1");
	mc.reset_state();
	auto st = make_llm(true);
	MmPrompt P;
	REQUIRE(P.ok);
	CHECK(P.delta < 0);
	{
		auto hip = create_hip_backend(mc.path, hsaco);
		REQUIRE(hip != nullptr);
		REQUIRE(mm_load(*hip, *st) == 0);
		const int32_t toks4[4] = {1, 2, 3, 4};

		/* Text-only: no multimodal kernel is even resolved, and RoPE is the plain scalar kernel. */
		s->launch_log_count = 0;
		REQUIRE(hip->embed_tokens(toks4, 4u) == 0);
		REQUIRE(hip->run_layer_range_slot(0u, mm::kLayers, 0u, 0u, 4u) == 0);
		CHECK(!function_resolved(mc, "rope_apply_mrope"));
		CHECK(!function_resolved(mc, "inject_hidden_rows"));
		CHECK(!function_resolved(mc, "add_hidden_rows"));
		CHECK_EQ(count_launches(s, "rope_apply"), 4);
		CHECK_EQ(count_launches(s, "rope_apply_mrope"), 0);

		/* The MRoPE axis table is resident from load_model on. */
		/* Multimodal prefill. */
		s->launch_log_count = 0;
		REQUIRE(P.prefill(*hip) == 0);
		CHECK_EQ(count_launches(s, "inject_hidden_rows"), 1);
		CHECK_EQ(count_launches(s, "add_hidden_rows"), 2);
		CHECK_EQ(count_launches(s, "rope_apply_mrope"), 4);
		CHECK_EQ(count_launches(s, "rope_apply"), 0);
		{
			const int inj = first_launch(s, "inject_hidden_rows");
			REQUIRE(inj >= 0);
			const auto &r = s->launch_log[inj];
			REQUIRE(r.n_args == 6);
			CHECK_EQ(r.args[3], 4); /* n_rows */
			CHECK_EQ(r.args[4], mm::kD);
			CHECK_EQ(r.args[5], 1); /* hc_mult */
			const uint32_t *rows_dev = reinterpret_cast<const uint32_t *>(r.args[1]);
			const float    *emb_dev  = reinterpret_cast<const float *>(r.args[2]);
			CHECK(std::memcmp(rows_dev, P.rows.data(), 4u * sizeof(uint32_t)) == 0);
			CHECK(std::memcmp(emb_dev, P.emb.data(), P.emb.size() * sizeof(float)) == 0);
			REQUIRE(r.args[0] != 0);
		}
		{
			/* layer 0: [mrope q, mrope k], DeepStack 0, layer 1: [mrope q, mrope k], DeepStack 1 */
			int idx[4] = {-1, -1, -1, -1};
			int from   = 0;
			for (int i = 0; i < 4; i++) {
				idx[i] = first_launch(s, "rope_apply_mrope", from);
				REQUIRE(idx[i] >= 0);
				from = idx[i] + 1;
			}
			const int ds0 = first_launch(s, "add_hidden_rows");
			const int ds1 = first_launch(s, "add_hidden_rows", ds0 + 1);
			CHECK(ds0 > idx[1] && ds0 < idx[2]);
			CHECK(ds1 > idx[3]);
			const auto &r = s->launch_log[idx[0]];
			REQUIRE(r.n_args == 10);
			CHECK_EQ(r.args[3], 8);          /* n_tokens */
			CHECK_EQ(r.args[6], mm::kHd);    /* rotary_dim */
			const int32_t *pos_dev = reinterpret_cast<const int32_t *>(r.args[1]);
			CHECK(std::memcmp(pos_dev, P.pos3d.data(), P.pos3d.size() * sizeof(int32_t)) == 0);
			std::vector<uint8_t> lut;
			vision_build_mrope_axis_lut(st->model_cfg.mrope, mm::kHd, lut);
			const uint8_t *lut_dev = reinterpret_cast<const uint8_t *>(r.args[2]);
			CHECK(std::memcmp(lut_dev, lut.data(), lut.size()) == 0);
		}
		CHECK_EQ(s->free_while_async_pending, 0);
		CHECK_EQ(hip->slot_mrope_delta(0u), P.delta);

		/* DeepStack residual buffers do not outlive the chunk: a second identical prefill allocates nothing new. */
		const int live = s->active_allocs;
		REQUIRE(P.prefill(*hip) == 0);
		CHECK_EQ(s->active_allocs, live);

		/* Transient inputs are consumed: the next chunk is plain scalar RoPE with the slot's delta. */
		s->launch_log_count = 0;
		const int32_t one = 9;
		REQUIRE(hip->embed_tokens(&one, 1u) == 0);
		REQUIRE(hip->run_layer_range_slot(0u, mm::kLayers, 0u, 8u, 1u) == 0);
		CHECK_EQ(count_launches(s, "rope_apply_mrope"), 0);
		CHECK_EQ(count_launches(s, "add_hidden_rows"), 0);
		REQUIRE(count_launches(s, "rope_apply") == 4);
		{
			const int ri = first_launch(s, "rope_apply");
			const auto &r = s->launch_log[ri];
			REQUIRE(r.n_args == 9);
			CHECK_EQ(r.args[5], static_cast<long long>(8 + P.delta)); /* RoPE position = kv_pos + mrope_delta */
		}
		hip->set_slot_mrope_delta(0u, -100);
		s->launch_log_count = 0;
		REQUIRE(hip->embed_tokens(&one, 1u) == 0);
		REQUIRE(hip->run_layer_range_slot(0u, mm::kLayers, 0u, 9u, 1u) == 0);
		CHECK_EQ(s->launch_log[first_launch(s, "rope_apply")].args[5], 0); /* clamped at 0 */

		/* Validation. */
		const int32_t t8[8] = {1, 2, 3, 4, 5, 6, 7, 8};
		REQUIRE(hip->embed_tokens(t8, 8u) == 0);
		const uint32_t dup[2]  = {3u, 3u};
		const uint32_t oob[2]  = {1u, 8u};
		CHECK(hip->inject_token_embeddings(8u, dup, P.emb.data(), 2u) == -EINVAL);
		CHECK(hip->inject_token_embeddings(8u, oob, P.emb.data(), 2u) == -EINVAL);
		CHECK(hip->inject_token_embeddings(8u, P.rows.data(), P.emb.data(), 0u) == 0);
		CHECK(hip->set_deepstack_embeddings(0u, 8u, dup, P.ds0.data(), 2u) == -EINVAL);
		/* A DeepStack residual planned for 8 tokens cannot ride a 4-token chunk; the failed chunk still clears it. */
		CHECK(hip->set_deepstack_embeddings(0u, 8u, P.rows.data(), P.ds0.data(), 4u) == 0);
		REQUIRE(hip->embed_tokens(toks4, 4u) == 0);
		CHECK(hip->run_layer_range_slot(0u, mm::kLayers, 0u, 0u, 4u) == -EINVAL);
		const int live2 = s->active_allocs;
		REQUIRE(hip->run_layer_range_slot(0u, mm::kLayers, 0u, 0u, 4u) == 0);
		CHECK_EQ(s->active_allocs, live2);
		/* MRoPE coordinates must match the chunk. */
		CHECK(hip->set_mrope_positions(P.pos3d.data(), 8u) == 0);
		CHECK(hip->run_layer_range_slot(0u, mm::kLayers, 0u, 0u, 4u) == -EINVAL);
		REQUIRE(hip->run_layer_range_slot(0u, mm::kLayers, 0u, 0u, 4u) == 0);

		/* mrope_delta is part of the per-slot state: snapshot, reset_slot and reset_state. */
		hip->set_slot_mrope_delta(0u, -3);
		hip->set_slot_mrope_delta(1u, -5);
		CHECK_EQ(hip->slot_mrope_delta(0u), -3);
		CHECK_EQ(hip->slot_mrope_delta(7u), 0);
		StateSnapshot snap;
		REQUIRE(hip->capture_state_snapshot_slot(0u, 4u, 0u, snap) == 0);
		CHECK_EQ(snap.mrope_delta, -3);
		hip->reset_slot(0u);
		CHECK_EQ(hip->slot_mrope_delta(0u), 0);
		CHECK_EQ(hip->slot_mrope_delta(1u), -5);
		REQUIRE(hip->restore_state_snapshot_slot(0u, snap, 4u) == 0);
		CHECK_EQ(hip->slot_mrope_delta(0u), -3);
		/* The prefix restore keeps the delta too. */
		hip->reset_slot(0u);
		CHECK_EQ(hip->slot_mrope_delta(0u), 0);
		REQUIRE(hip->restore_state_snapshot_prefix_slot(0u, snap, 4u) == 0);
		CHECK_EQ(hip->slot_mrope_delta(0u), -3);
		hip->reset_state();
		CHECK_EQ(hip->slot_mrope_delta(0u), 0);
		CHECK_EQ(hip->slot_mrope_delta(1u), 0);
	}
	CHECK_EQ(s->active_allocs, 0);

	/* A model without MRoPE rejects coordinates and keeps the plain kernels. */
	{
		auto plain = make_llm(false);
		auto hip   = create_hip_backend(mc.path, hsaco);
		REQUIRE(hip != nullptr);
		REQUIRE(mm_load(*hip, *plain) == 0);
		CHECK(hip->set_mrope_positions(P.pos3d.data(), 8u) == -EINVAL);
		REQUIRE(hip->embed_tokens(P.toks.data(), 8u) == 0);
		REQUIRE(hip->inject_token_embeddings(8u, P.rows.data(), P.emb.data(), 4u) == 0);
		s->launch_log_count = 0;
		REQUIRE(hip->run_layer_range_slot(0u, mm::kLayers, 0u, 0u, 8u) == 0);
		CHECK_EQ(count_launches(s, "rope_apply_mrope"), 0);
	}
	CHECK_EQ(s->active_allocs, 0);
}

/* A shard holding only the DeltaNet layer of a hybrid MRoPE model has no full-attention layer, yet must accept
 * MRoPE coordinates (and drop them after the chunk) like CpuRefBackend. */
static std::unique_ptr<SyntheticStore> make_deltanet_mrope_llm()
{
	auto st = std::make_unique<SyntheticStore>();
	ModelConfig &cfg = st->model_cfg;
	const uint32_t d = 32u, d_ff = 64u, nh = 2u, nkv = 2u, hd = 16u, vocab = 16u;
	const uint32_t kh = 2u, vh = 4u, kd = 8u, vd = 8u, conv_k = 4u;
	const uint32_t inner = vh * vd, qkv_dim = 2u * kh * kd + inner;
	cfg.arch                   = ArchKind::Qwen35;
	cfg.arch_name              = "qwen35";
	cfg.vocab_size             = vocab;
	cfg.n_layers               = 2u;
	cfg.d_model                = d;
	cfg.d_ff                   = d_ff;
	cfg.n_heads                = nh;
	cfg.n_kv_heads             = nkv;
	cfg.head_dim               = hd;
	cfg.rotary_dim             = hd;
	cfg.max_seq_len            = 64u;
	cfg.rope_theta             = 10000.0f;
	cfg.rope_neox              = true;
	cfg.full_attention_interval = 2u;
	cfg.layer_kinds            = {LayerKind::LinearAttention, LayerKind::FullAttention};
	cfg.ssm_conv_kernel        = conv_k;
	cfg.ssm_key_heads          = kh;
	cfg.ssm_val_heads          = vh;
	cfg.ssm_key_dim            = kd;
	cfg.ssm_val_dim            = vd;
	cfg.ssm_qkv_dim            = qkv_dim;
	cfg.ssm_inner_dim          = inner;
	cfg.mrope.enabled          = true;
	cfg.mrope.interleaved      = true;
	cfg.mrope.section[0]       = 4u;
	cfg.mrope.section[1]       = 2u;
	cfg.mrope.section[2]       = 2u;
	uint32_t seed = 1200u;
	auto add = [&](const std::string &n, std::vector<uint64_t> dims, float sc = 0.05f) {
		size_t cnt = 1u;
		for (uint64_t x : dims)
			cnt *= x;
		st->add_f32(n, std::move(dims), det_weights(cnt, seed++, sc));
	};
	add("token_embd.weight", {d, vocab}, 0.5f);
	add("output_norm.weight", {d});
	add("output.weight", {d, vocab});
	add("blk.0.attn_norm.weight", {d});
	add("blk.0.post_attention_norm.weight", {d});
	add("blk.0.attn_qkv.weight", {d, qkv_dim});
	add("blk.0.attn_gate.weight", {d, inner});
	add("blk.0.ssm_alpha.weight", {d, vh});
	add("blk.0.ssm_beta.weight", {d, vh});
	add("blk.0.ssm_dt.bias", {vh});
	add("blk.0.ssm_a", {vh});
	add("blk.0.ssm_conv1d.weight", {conv_k, qkv_dim});
	add("blk.0.ssm_norm.weight", {vd});
	add("blk.0.ssm_out.weight", {inner, d});
	add("blk.0.ffn_gate.weight", {d, d_ff});
	add("blk.0.ffn_up.weight", {d, d_ff});
	add("blk.0.ffn_down.weight", {d_ff, d});
	add("blk.1.attn_norm.weight", {d});
	add("blk.1.post_attention_norm.weight", {d});
	add("blk.1.attn_q.weight", {d, 2u * nh * hd});
	add("blk.1.attn_k.weight", {d, nkv * hd});
	add("blk.1.attn_v.weight", {d, nkv * hd});
	add("blk.1.attn_output.weight", {nh * hd, d});
	add("blk.1.attn_q_norm.weight", {hd});
	add("blk.1.attn_k_norm.weight", {hd});
	add("blk.1.ffn_gate.weight", {d, d_ff});
	add("blk.1.ffn_up.weight", {d, d_ff});
	add("blk.1.ffn_down.weight", {d_ff, d});
	return st;
}

static void mock_hipbackend_deltanet_shard(const MockCtx &mc, const std::string &hsaco)
{
	std::printf("[mock] HipBackend DeltaNet-only shard set_mrope_positions\n");
	mock_hip_state *s = mc.get_state();
	ScopedGraphEnv graphs_off("1");
	mc.reset_state();
	auto st = make_deltanet_mrope_llm();
	{
		auto hip = create_hip_backend(mc.path, hsaco);
		REQUIRE(hip != nullptr);
		/* Layer range [0, 1): the DeltaNet layer alone. */
		REQUIRE(hip->load_model(*st, st->model_cfg, 0u, 1u, true, true) == 0);
		REQUIRE(hip->alloc_state(64u) == 0);
		const int32_t pos[12] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
		const int32_t toks[4] = {1, 2, 3, 4};
		CHECK(hip->set_mrope_positions(nullptr, 4u) == -EINVAL);
		REQUIRE(hip->set_mrope_positions(pos, 4u) == 0);
		REQUIRE(hip->embed_tokens(toks, 4u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, 2u) == -EINVAL); /* coordinates cover 4 tokens, not 2 */
		REQUIRE(hip->set_mrope_positions(pos, 4u) == 0);
		REQUIRE(hip->run_layer_range_slot(0u, 1u, 0u, 0u, 4u) == 0);
		CHECK_EQ(count_launches(s, "rope_apply_mrope"), 0);
	}
	CHECK_EQ(s->active_allocs, 0);
}

static void mock_hipbackend_graph(const MockCtx &mc, const std::string &hsaco)
{
	std::printf("[mock] HipBackend DECODE_STEP_ARG_ROPE_POS (HIP Graph decode)\n");
	mock_hip_state *s = mc.get_state();
	ScopedGraphEnv graphs_on(nullptr);
	mc.reset_state();
	auto st = make_llm(true);
	MmPrompt P;
	REQUIRE(P.ok);
	{
		auto hip = create_hip_backend(mc.path, hsaco);
		REQUIRE(hip != nullptr);
		REQUIRE(mm_load(*hip, *st) == 0);
		REQUIRE(P.prefill(*hip) == 0);
		CHECK_EQ(s->capture_begin_calls, 0); /* multimodal prefill chunks are never graphed */

		std::vector<float> logits;
		s->copy_log_count = 0;
		REQUIRE(decode_logits(*hip, 5, 0u, 8u, logits) == 0);
		CHECK_EQ(s->capture_begin_calls, 1);
		const DecodeStepArgs *a = last_step_args(s);
		REQUIRE(a != nullptr);
		CHECK_EQ(a->pos, 8);
		CHECK_EQ(a->n_kv, 9);
		CHECK_EQ(a->slot_id, 0);
		CHECK_EQ(a->flags, 0);
		CHECK_EQ(a->rope_pos, static_cast<long long>(8 + P.delta)); /* RoPE shifted, KV row not */

		/* The same recorded graph replays at the next position with the new args. */
		s->copy_log_count = 0;
		REQUIRE(decode_logits(*hip, 6, 0u, 9u, logits) == 0);
		CHECK_EQ(s->capture_begin_calls, 1);
		CHECK_EQ(s->graph_launches, 2);
		a = last_step_args(s);
		REQUIRE(a != nullptr);
		CHECK_EQ(a->pos, 9);
		CHECK_EQ(a->n_kv, 10);
		CHECK_EQ(a->rope_pos, static_cast<long long>(9 + P.delta));

		/* Another slot without a delta keeps rope_pos == pos; a delta below -pos clamps to 0. */
		s->copy_log_count = 0;
		REQUIRE(decode_logits(*hip, 6, 1u, 0u, logits) == 0);
		a = last_step_args(s);
		REQUIRE(a != nullptr);
		CHECK_EQ(a->slot_id, 1);
		CHECK_EQ(a->rope_pos, 0);
		hip->set_slot_mrope_delta(1u, -50);
		s->copy_log_count = 0;
		REQUIRE(decode_logits(*hip, 6, 1u, 1u, logits) == 0);
		a = last_step_args(s);
		REQUIRE(a != nullptr);
		CHECK_EQ(a->pos, 1);
		CHECK_EQ(a->rope_pos, 0);
		hip->set_slot_mrope_delta(1u, 0);
		s->copy_log_count = 0;
		REQUIRE(decode_logits(*hip, 6, 1u, 2u, logits) == 0);
		a = last_step_args(s);
		REQUIRE(a != nullptr);
		CHECK_EQ(a->rope_pos, 2);
		CHECK_EQ(s->illegal_capture_ops, 0);

		/* A one-token multimodal chunk (MRoPE coordinates pending) must not be graph-replayed. */
		const int captures = s->capture_begin_calls;
		const int replays  = s->graph_launches;
		const int32_t one  = 4;
		const int32_t p1[3] = {3, 3, 3};
		s->launch_log_count = 0;
		REQUIRE(hip->embed_tokens(&one, 1u) == 0);
		REQUIRE(hip->set_mrope_positions(p1, 1u) == 0);
		REQUIRE(hip->run_layer_range_slot(0u, mm::kLayers, 0u, 10u, 1u) == 0);
		CHECK_EQ(s->capture_begin_calls, captures);
		CHECK_EQ(s->graph_launches, replays);
		CHECK_EQ(count_launches(s, "rope_apply_mrope"), 4);

		/* Batched decode: RoPE reads the delta-shifted positions, KV writes the linear ones. */
		mc.set_signature("rope_apply_batched", "ppuuuupfu");
		mc.set_signature("kv_cache_write_paged", "pppppppuuuuuuuuuuuuu");
		hip->set_slot_mrope_delta(0u, -4);
		hip->set_slot_mrope_delta(1u, 0);
		const int32_t two[2] = {3, 4};
		const BatchItem items[2] = {{0u, 10u}, {1u, 2u}};
		s->launch_log_count = 0;
		REQUIRE(hip->embed_tokens(two, 2u) == 0);
		REQUIRE(hip->run_layer_range_batched(0u, mm::kLayers, items, 2u) == 0);
		const int rb = first_launch(s, "rope_apply_batched");
		const int kw = first_launch(s, "kv_cache_write_paged");
		REQUIRE(rb >= 0 && kw >= 0);
		const uint32_t *rope_pos = reinterpret_cast<const uint32_t *>(s->launch_log[rb].args[1]);
		const uint32_t *kv_pos   = reinterpret_cast<const uint32_t *>(s->launch_log[kw].args[6]);
		CHECK(rope_pos != kv_pos);
		CHECK_EQ(rope_pos[0], 6);
		CHECK_EQ(rope_pos[1], 2);
		CHECK_EQ(kv_pos[0], 10);
		CHECK_EQ(kv_pos[1], 2);
		/* Same items, different delta: the cached batch metadata must refresh the RoPE positions. */
		hip->set_slot_mrope_delta(0u, -1);
		REQUIRE(hip->embed_tokens(two, 2u) == 0);
		REQUIRE(hip->run_layer_range_batched(0u, mm::kLayers, items, 2u) == 0);
		CHECK_EQ(rope_pos[0], 9);
		CHECK_EQ(kv_pos[0], 10);
	}
	CHECK_EQ(s->active_allocs, 0);
}

static void test_mock_hipbackend(const MockCtx &mc)
{
	const std::string hsaco = temp_hsaco_path();
	REQUIRE(!hsaco.empty());
	mc.set_signature("rope_apply", "puuuuupfu");
	mc.set_signature("rope_apply_ind", "ppuuuupfu");
	mc.set_signature("rope_apply_mrope", "pppuuuupfu");
	mc.set_signature("inject_hidden_rows", "pppuuu");
	mc.set_signature("add_hidden_rows", "pppuuu");
	mock_hipbackend_eager(mc, hsaco);
	mock_hipbackend_deltanet_shard(mc, hsaco);
	mock_hipbackend_graph(mc, hsaco);
	::unlink(hsaco.c_str());
}

/* ------------------------------------------------------------------ */
/* Live R9700: vision parity                                            */
/* ------------------------------------------------------------------ */

static void live_vision_case(VisionCase &c)
{
	std::printf("[live] HipVisionBackend vs CpuVisionBackend: %s (%u patches)\n", c.name.c_str(),
		    c.prep.geom.n_patches);
	std::string err;
	auto cpu = create_cpu_vision_backend();
	REQUIRE(cpu->load(c.st, c.vc, &err) == 0);
	VisionOutput ref;
	REQUIRE(cpu->encode(c.prep, ref, &err) == 0);

	auto hip = create_hip_vision_backend();
	REQUIRE(hip->load(c.st, c.vc, &err) == 0);
	std::printf("  device=%s resident=%zu bytes\n", hip->device_name().c_str(), hip->memory_bytes());
	VisionOutput out;
	REQUIRE(hip->encode(c.prep, out, &err) == 0);
	REQUIRE(out.n_tokens == ref.n_tokens && out.d_model == ref.d_model);
	CHECK(out.grid_h == ref.grid_h && out.grid_w == ref.grid_w && out.grid_t == ref.grid_t);
	REQUIRE(out.embeddings.size() == ref.embeddings.size());
	close_enough("embeddings", out.embeddings.data(), ref.embeddings.data(), ref.embeddings.size());
	REQUIRE(out.deepstack.size() == ref.deepstack.size());
	for (size_t i = 0; i < ref.deepstack.size(); i++) {
		CHECK(out.deepstack[i].first == ref.deepstack[i].first);
		REQUIRE(out.deepstack[i].second.size() == ref.deepstack[i].second.size());
		close_enough("deepstack", out.deepstack[i].second.data(), ref.deepstack[i].second.data(),
			     ref.deepstack[i].second.size());
	}

	/* Re-encoding reuses the scratch and is deterministic. */
	VisionOutput again;
	REQUIRE(hip->encode(c.prep, again, &err) == 0);
	CHECK(again.embeddings == out.embeddings);

	if (c.vc.arch == VisionArch::Qwen3Vl) {
		/* A different (larger, still non-multiple-of-32) grid regrows the scratch. */
		PreprocessedImage big = make_prep(c.vc, 18u, 22u, 21u);
		VisionOutput r2, o2;
		REQUIRE(cpu->encode(big, r2, &err) == 0);
		REQUIRE(hip->encode(big, o2, &err) == 0);
		REQUIRE(o2.embeddings.size() == r2.embeddings.size());
		close_enough("embeddings (18x22)", o2.embeddings.data(), r2.embeddings.data(), r2.embeddings.size());
	}
	hip->unload();
	CHECK(hip->memory_bytes() == 0u);
}

/* ------------------------------------------------------------------ */
/* Live R9700: HipBackend vs CpuRefBackend                              */
/* ------------------------------------------------------------------ */

static void compare_logits(const char *what, const std::vector<float> &a, const std::vector<float> &b)
{
	REQUIRE(a.size() == b.size());
	close_enough(what, a.data(), b.data(), a.size());
}

static void live_backend_parity(const std::string &lib, const std::string &hsaco)
{
	std::printf("[live] HipBackend vs CpuRefBackend (inject, DeepStack, 3D MRoPE, graph decode, snapshot)\n");
	auto st = make_llm(true);
	MmPrompt P;
	REQUIRE(P.ok);
	auto cpu = create_cpu_backend();
	auto hip = create_hip_backend(lib, hsaco);
	REQUIRE(hip != nullptr);
	REQUIRE(mm_load(*cpu, *st) == 0);
	REQUIRE(mm_load(*hip, *st) == 0);
	std::vector<float> lc, lh;

	/* Text-only prompt first: delta 0, plain RoPE, graph decode. */
	{
		const int32_t t[5] = {3, 1, 4, 1, 5};
		lc.assign(mm::kVocab, 0.0f);
		lh.assign(mm::kVocab, 0.0f);
		REQUIRE(cpu->embed_tokens(t, 5u) == 0 && hip->embed_tokens(t, 5u) == 0);
		REQUIRE(cpu->run_layer_range_slot(0u, mm::kLayers, 0u, 0u, 5u) == 0);
		REQUIRE(hip->run_layer_range_slot(0u, mm::kLayers, 0u, 0u, 5u) == 0);
		REQUIRE(cpu->final_norm_and_lm_head(5u, true, lc.data()) == 0);
		REQUIRE(hip->final_norm_and_lm_head(5u, true, lh.data()) == 0);
		compare_logits("text prefill logits", lc, lh);
		for (uint32_t k = 0; k < 3u; k++) {
			REQUIRE(decode_logits(*cpu, 7 + static_cast<int32_t>(k), 0u, 5u + k, lc) == 0);
			REQUIRE(decode_logits(*hip, 7 + static_cast<int32_t>(k), 0u, 5u + k, lh) == 0);
			compare_logits("text decode logits", lc, lh);
		}
	}

	/* Multimodal prompt: injection + DeepStack + interleaved 3D MRoPE, then decode with mrope_delta < 0. */
	cpu->reset_state();
	hip->reset_state();
	REQUIRE(P.prefill(*cpu) == 0);
	REQUIRE(P.prefill(*hip) == 0);
	CHECK(hip->slot_mrope_delta(0u) == P.delta && P.delta < 0);
	lc.assign(mm::kVocab, 0.0f);
	lh.assign(mm::kVocab, 0.0f);
	REQUIRE(cpu->final_norm_and_lm_head(8u, true, lc.data()) == 0);
	REQUIRE(hip->final_norm_and_lm_head(8u, true, lh.data()) == 0);
	compare_logits("mm prefill logits", lc, lh);
	/* The image rows really matter: dropping the injection changes the result. */
	{
		auto probe = create_hip_backend(lib, hsaco);
		REQUIRE(probe != nullptr && mm_load(*probe, *st) == 0);
		std::vector<float> lp(mm::kVocab, 0.0f);
		REQUIRE(probe->embed_tokens(P.toks.data(), 8u) == 0);
		REQUIRE(probe->set_mrope_positions(P.pos3d.data(), 8u) == 0);
		REQUIRE(probe->run_layer_range_slot(0u, mm::kLayers, 0u, 0u, 8u) == 0);
		REQUIRE(probe->final_norm_and_lm_head(8u, true, lp.data()) == 0);
		CHECK(diff_stats(lp.data(), lh.data(), lp.size()).max_abs > 1e-3);
	}

	const int32_t steps[4] = {5, 9, 11, 3};
	for (uint32_t k = 0; k < 4u; k++) {
		REQUIRE(decode_logits(*cpu, steps[k], 0u, 8u + k, lc) == 0);
		REQUIRE(decode_logits(*hip, steps[k], 0u, 8u + k, lh) == 0);
		compare_logits("mm decode logits (graph)", lc, lh);
	}

	/* Snapshot at seq_len 12, one more step, restore into a reset backend, same step again. */
	StateSnapshot snap;
	REQUIRE(hip->capture_state_snapshot_slot(0u, 12u, 0u, snap) == 0);
	CHECK(snap.mrope_delta == P.delta);
	std::vector<float> la, lb;
	REQUIRE(decode_logits(*cpu, 13, 0u, 12u, lc) == 0);
	REQUIRE(decode_logits(*hip, 13, 0u, 12u, la) == 0);
	compare_logits("decode after snapshot", lc, la);
	hip->reset_state();
	CHECK(hip->slot_mrope_delta(0u) == 0);
	REQUIRE(hip->restore_state_snapshot_slot(0u, snap, 12u) == 0);
	CHECK(hip->slot_mrope_delta(0u) == P.delta);
	REQUIRE(decode_logits(*hip, 13, 0u, 12u, lb) == 0);
	compare_logits("decode after restore (vs cpu)", lc, lb);
	compare_logits("decode after restore (vs pre-snapshot)", la, lb);

	/* Batched decode: slot 0 keeps its delta, slot 1 is a fresh text prompt. */
	{
		const int32_t t3[3] = {2, 6, 4};
		REQUIRE(cpu->embed_tokens(t3, 3u) == 0 && hip->embed_tokens(t3, 3u) == 0);
		REQUIRE(cpu->run_layer_range_slot(0u, mm::kLayers, 1u, 0u, 3u) == 0);
		REQUIRE(hip->run_layer_range_slot(0u, mm::kLayers, 1u, 0u, 3u) == 0);
		const int32_t two[2] = {7, 9};
		const BatchItem items[2] = {{0u, 13u}, {1u, 3u}};
		std::vector<float> bc(2u * mm::kVocab, 0.0f), bh(2u * mm::kVocab, 0.0f);
		REQUIRE(cpu->embed_tokens(two, 2u) == 0 && hip->embed_tokens(two, 2u) == 0);
		REQUIRE(cpu->run_layer_range_batched(0u, mm::kLayers, items, 2u) == 0);
		REQUIRE(hip->run_layer_range_batched(0u, mm::kLayers, items, 2u) == 0);
		REQUIRE(cpu->final_norm_and_lm_head(2u, false, bc.data()) == 0);
		REQUIRE(hip->final_norm_and_lm_head(2u, false, bh.data()) == 0);
		compare_logits("batched decode logits", bc, bh);
	}
}

/* ------------------------------------------------------------------ */
/* Live R9700: direct kernel checks                                     */
/* ------------------------------------------------------------------ */

struct KernelHarness {
	void *dl = nullptr;
	void *module = nullptr, *stream = nullptr, *event = nullptr;
	int (*hipInit)(unsigned) = nullptr;
	int (*hipSetDevice)(int) = nullptr;
	int (*hipMalloc)(void **, size_t) = nullptr;
	int (*hipFree)(void *) = nullptr;
	int (*hipMemcpyAsync)(void *, const void *, size_t, int, void *) = nullptr;
	int (*hipModuleLoadData)(void **, const void *) = nullptr;
	int (*hipModuleUnload)(void *) = nullptr;
	int (*hipModuleGetFunction)(void **, void *, const char *) = nullptr;
	int (*hipModuleLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
				     void *, void **, void **) = nullptr;
	int (*hipStreamCreateWithFlags)(void **, unsigned) = nullptr;
	int (*hipStreamDestroy)(void *) = nullptr;
	int (*hipEventCreateWithFlags)(void **, unsigned) = nullptr;
	int (*hipEventDestroy)(void *) = nullptr;
	int (*hipEventRecord)(void *, void *) = nullptr;
	int (*hipEventSynchronize)(void *) = nullptr;

	template <typename F>
	bool sym(const char *n, F &out)
	{
		void *p = dlsym(dl, n);
		if (!p)
			return false;
		std::memcpy(&out, &p, sizeof(out));
		return true;
	}

	bool open()
	{
		std::string lib = engine::resolve_env_hip_lib();
		if (lib.empty())
			lib = engine::first_readable(engine::hip_lib_candidates(engine::executable_dir()));
		if (lib.empty()) {
			const char *mh = std::getenv("MACRDNA_HOME");
			const char *h  = std::getenv("HOME");
			lib = engine::first_readable(engine::macrdna_hip_lib_candidates(mh ? mh : "", h ? h : ""));
		}
		const char *code = std::getenv("CINDER_HSACO");
		if (lib.empty() || !code)
			return false;
		dl = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
		if (!dl)
			return false;
		bool ok = sym("hipInit", hipInit) && sym("hipSetDevice", hipSetDevice) && sym("hipMalloc", hipMalloc) &&
			  sym("hipFree", hipFree) && sym("hipMemcpyAsync", hipMemcpyAsync) &&
			  sym("hipModuleLoadData", hipModuleLoadData) && sym("hipModuleUnload", hipModuleUnload) &&
			  sym("hipModuleGetFunction", hipModuleGetFunction) &&
			  sym("hipModuleLaunchKernel", hipModuleLaunchKernel) &&
			  sym("hipStreamCreateWithFlags", hipStreamCreateWithFlags) &&
			  sym("hipStreamDestroy", hipStreamDestroy) &&
			  sym("hipEventCreateWithFlags", hipEventCreateWithFlags) &&
			  sym("hipEventDestroy", hipEventDestroy) && sym("hipEventRecord", hipEventRecord) &&
			  sym("hipEventSynchronize", hipEventSynchronize);
		if (!ok)
			return false;
		FILE *f = std::fopen(code, "rb");
		if (!f)
			return false;
		std::vector<uint8_t> bytes;
		uint8_t buf[65536];
		size_t  n;
		while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0)
			bytes.insert(bytes.end(), buf, buf + n);
		std::fclose(f);
		return hipInit(0u) == 0 && hipSetDevice(0) == 0 && hipStreamCreateWithFlags(&stream, 1u) == 0 &&
		       hipEventCreateWithFlags(&event, 2u) == 0 && hipModuleLoadData(&module, bytes.data()) == 0;
	}

	void close()
	{
		if (module)
			hipModuleUnload(module);
		if (event)
			hipEventDestroy(event);
		if (stream)
			hipStreamDestroy(stream);
		if (dl)
			dlclose(dl);
		*this = KernelHarness{};
	}

	int sync()
	{
		return (hipEventRecord(event, stream) == 0 && hipEventSynchronize(event) == 0) ? 0 : -1;
	}

	void *upload(const void *src, size_t bytes)
	{
		void *d = nullptr;
		if (hipMalloc(&d, bytes ? bytes : 16u) != 0)
			return nullptr;
		if (hipMemcpyAsync(d, src, bytes, 1, stream) != 0 || sync() != 0)
			return nullptr;
		return d;
	}

	bool download(void *dev, void *dst, size_t bytes)
	{
		return hipMemcpyAsync(dst, dev, bytes, 2, stream) == 0 && sync() == 0;
	}

	template <typename... Args>
	bool run(const char *name, unsigned gx, unsigned gy, unsigned bx, Args... args)
	{
		void *fn = nullptr;
		if (hipModuleGetFunction(&fn, module, name) != 0 || !fn)
			return false;
		void *params[] = {const_cast<void *>(static_cast<const void *>(&args))...};
		return hipModuleLaunchKernel(fn, gx, gy, 1u, bx, 1u, 1u, 0u, stream, params, nullptr) == 0 && sync() == 0;
	}
};

static float round_f16(float v) { return static_cast<float>(static_cast<_Float16>(v)); }
static uint16_t f16_bits(float v)
{
	const _Float16 h = static_cast<_Float16>(v);
	uint16_t       b;
	std::memcpy(&b, &h, sizeof(b));
	return b;
}

static void live_kernels()
{
	std::printf("[live] direct kernel checks\n");
	KernelHarness K;
	REQUIRE(K.open());

	/* hc_mult = 4 broadcast of inject_hidden_rows / add_hidden_rows. */
	{
		const uint32_t n_tok = 6u, d = 24u, hc = 4u, n_rows = 3u;
		const uint32_t rows[3] = {4u, 1u, 5u};
		std::vector<float> hidden = det_weights(static_cast<size_t>(n_tok) * hc * d, 31u, 1.0f);
		const std::vector<float> e1 = det_weights(static_cast<size_t>(n_rows) * d, 32u, 1.0f);
		const std::vector<float> e2 = det_weights(static_cast<size_t>(n_rows) * d, 33u, 1.0f);
		std::vector<float> want = hidden;
		for (uint32_t r = 0; r < n_rows; r++)
			for (uint32_t c = 0; c < hc; c++)
				for (uint32_t i = 0; i < d; i++)
					want[(static_cast<size_t>(rows[r]) * hc + c) * d + i] = e1[r * d + i];
		for (uint32_t r = 0; r < n_rows; r++)
			for (uint32_t c = 0; c < hc; c++)
				for (uint32_t i = 0; i < d; i++)
					want[(static_cast<size_t>(rows[r]) * hc + c) * d + i] += e2[r * d + i];
		void *dh = K.upload(hidden.data(), hidden.size() * 4u);
		void *dr = K.upload(rows, sizeof(rows));
		void *d1 = K.upload(e1.data(), e1.size() * 4u);
		void *d2 = K.upload(e2.data(), e2.size() * 4u);
		REQUIRE(dh && dr && d1 && d2);
		const unsigned grid = (n_rows * hc * d + 255u) / 256u;
		REQUIRE(K.run("inject_hidden_rows", grid, 1u, 256u, dh, dr, d1, n_rows, d, hc));
		REQUIRE(K.run("add_hidden_rows", grid, 1u, 256u, dh, dr, d2, n_rows, d, hc));
		std::vector<float> got(hidden.size());
		REQUIRE(K.download(dh, got.data(), got.size() * 4u));
		CHECK(std::memcmp(got.data(), want.data(), got.size() * 4u) == 0);
		K.hipFree(dh); K.hipFree(dr); K.hipFree(d1); K.hipFree(d2);
	}

	/* FP16 GEMM on shapes that are no multiple of the 64 x 64 x 32 tile, with and without bias. */
	const uint32_t shapes[3][3] = {{37u, 45u, 29u}, {130u, 70u, 100u}, {252u, 48u, 17u}};
	for (const auto &sh : shapes) {
		const uint32_t M = sh[0], N = sh[1], Kd = sh[2];
		const std::vector<float> A = det_weights(static_cast<size_t>(M) * Kd, 41u + M, 1.0f);
		const std::vector<float> W = det_weights(static_cast<size_t>(N) * Kd, 42u + N, 0.5f);
		const std::vector<float> b = det_weights(N, 43u, 1.0f);
		std::vector<uint16_t> Wh(W.size());
		for (size_t i = 0; i < W.size(); i++)
			Wh[i] = f16_bits(W[i]);
		void *dA = K.upload(A.data(), A.size() * 4u);
		void *dW = K.upload(Wh.data(), Wh.size() * 2u);
		void *dB = K.upload(b.data(), b.size() * 4u);
		void *dC = K.upload(std::vector<float>(static_cast<size_t>(M) * N, -7.0f).data(), static_cast<size_t>(M) * N * 4u);
		REQUIRE(dA && dW && dB && dC);
		for (uint32_t use_bias = 0; use_bias < 2u; use_bias++) {
			REQUIRE(K.run("vision_gemm_f16", (N + 63u) / 64u, (M + 63u) / 64u, 128u, static_cast<const void *>(dA),
				      static_cast<const void *>(dW), static_cast<const void *>(use_bias ? dB : nullptr), dC, M, N,
				      Kd, use_bias));
			std::vector<float> got(static_cast<size_t>(M) * N), want(got.size());
			REQUIRE(K.download(dC, got.data(), got.size() * 4u));
			for (uint32_t m = 0; m < M; m++)
				for (uint32_t n = 0; n < N; n++) {
					double acc = use_bias ? b[n] : 0.0;
					for (uint32_t k = 0; k < Kd; k++)
						acc += static_cast<double>(round_f16(A[static_cast<size_t>(m) * Kd + k])) *
						       round_f16(W[static_cast<size_t>(n) * Kd + k]);
					want[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
				}
			char what[64];
			std::snprintf(what, sizeof(what), "gemm %ux%ux%u bias=%u", M, N, Kd, use_bias);
			close_enough(what, got.data(), want.data(), got.size());
		}
		K.hipFree(dA); K.hipFree(dW); K.hipFree(dB); K.hipFree(dC);
	}

	/* Segmented bidirectional attention: head_dim 72, token counts that straddle the 16-row query block. */
	const uint32_t att[3][2] = {{45u, 15u}, {45u, 45u}, {70u, 35u}}; /* {tokens, segment length} */
	for (const auto &a : att) {
		const uint32_t N = a[0], seg = a[1], heads = 2u, hd = 72u, D = heads * hd;
		const std::vector<float> qkv = det_weights(static_cast<size_t>(N) * 3u * D, 51u + N + seg, 2.0f);
		void *dq = K.upload(qkv.data(), qkv.size() * 4u);
		void *dc = K.upload(std::vector<float>(static_cast<size_t>(N) * D, 0.0f).data(), static_cast<size_t>(N) * D * 4u);
		REQUIRE(dq && dc);
		const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
		REQUIRE(K.run("vision_flash_attn_bidir", (N + 15u) / 16u, heads, 256u, static_cast<const void *>(dq), dc, N, seg,
			      heads, hd, scale));
		std::vector<float> got(static_cast<size_t>(N) * D), want(got.size());
		REQUIRE(K.download(dc, got.data(), got.size() * 4u));
		for (uint32_t i = 0; i < N; i++) {
			const uint32_t sb = (i / seg) * seg;
			for (uint32_t h = 0; h < heads; h++) {
				std::vector<double> sc(seg);
				double mx = -1e300;
				for (uint32_t j = 0; j < seg; j++) {
					double dot = 0.0;
					for (uint32_t c = 0; c < hd; c++)
						dot += static_cast<double>(qkv[static_cast<size_t>(i) * 3u * D + h * hd + c]) *
						       qkv[static_cast<size_t>(sb + j) * 3u * D + D + h * hd + c];
					sc[j] = dot * scale;
					mx    = std::max(mx, sc[j]);
				}
				double sum = 0.0;
				for (uint32_t j = 0; j < seg; j++) {
					sc[j] = std::exp(sc[j] - mx);
					sum += sc[j];
				}
				for (uint32_t c = 0; c < hd; c++) {
					double o = 0.0;
					for (uint32_t j = 0; j < seg; j++)
						o += sc[j] * qkv[static_cast<size_t>(sb + j) * 3u * D + 2u * D + h * hd + c];
					want[static_cast<size_t>(i) * D + h * hd + c] = static_cast<float>(o / sum);
				}
			}
		}
		char what[64];
		std::snprintf(what, sizeof(what), "attention N=%u seg=%u hd=%u", N, seg, hd);
		close_enough(what, got.data(), want.data(), got.size());
		K.hipFree(dq); K.hipFree(dc);
	}
	K.close();
}

/* ------------------------------------------------------------------ */

int main(int argc, char **argv)
{
	std::string mock_path;
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--mock") == 0 && i + 1 < argc)
			mock_path = argv[++i];
		else {
			std::fprintf(stderr, "usage: %s [--mock <test_mock_hip.dylib>]\n", argv[0]);
			return 2;
		}
	}

	if (!mock_path.empty()) {
		/* The mock suites assert launch structure kernel by kernel; the graph test enables capture itself. */
		::setenv(kHipGraphDisableEnv, "1", 1);
		MockCtx mc;
		mc.path = mock_path;
		mc.dl   = dlopen(mock_path.c_str(), RTLD_NOW | RTLD_LOCAL);
		if (!mc.dl) {
			std::fprintf(stderr, "dlopen(%s) failed: %s\n", mock_path.c_str(), dlerror());
			return 2;
		}
		mc.get_state     = reinterpret_cast<mock_hip_state *(*)()>(dlsym(mc.dl, "mock_hip_get_state"));
		mc.reset_state   = reinterpret_cast<void (*)()>(dlsym(mc.dl, "mock_hip_reset_state"));
		mc.function_name = reinterpret_cast<const char *(*)(int)>(dlsym(mc.dl, "mock_hip_function_name"));
		mc.set_signature = reinterpret_cast<int (*)(const char *, const char *)>(dlsym(mc.dl, "mock_hip_set_signature"));
		if (!mc.get_state || !mc.reset_state || !mc.function_name || !mc.set_signature) {
			std::fprintf(stderr, "mock runtime is missing its test entry points\n");
			return 2;
		}
		mc.reset_state();
		test_mock_vision(mc);
		test_mock_hipbackend(mc);
		CHECK_EQ(mc.get_state()->active_allocs, 0);
		CHECK_EQ(mc.get_state()->host_malloc_count, mc.get_state()->host_free_count);
		if (g_failures > 0) {
			std::fprintf(stderr, "test_engine_vision_hip --mock: %d failure(s)\n", g_failures);
			return 1;
		}
		std::printf("[PASS] test_engine_vision_hip --mock: lifecycle, rollback, launch structure, MRoPE / "
			    "DeepStack / rope_pos checks, zero leaks\n");
		return 0;
	}

	if (!std::getenv("CINDER_HSACO")) {
		std::fprintf(stderr, "CINDER_HSACO must name build/engine/r9700_ops.hsaco (use `make test-engine-vision-hip`)\n");
		return 2;
	}
	::unsetenv(kHipGraphDisableEnv);
	const std::string lib   = engine::resolve_env_hip_lib();
	const std::string hsaco = std::getenv("CINDER_HSACO");

	live_kernels();
	for (auto &c : {make_qwen_case(), make_pixtral_case(), make_siglip_case()})
		live_vision_case(*c);
	live_backend_parity(lib, hsaco);

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_vision_hip: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_vision_hip: R9700 vision kernels, HipVisionBackend and HipBackend multimodal parity\n");
	return 0;
}
