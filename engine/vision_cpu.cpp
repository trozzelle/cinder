/*
 * Cinder: engine/vision_cpu.cpp
 *
 * Format-agnostic canonical vision.* weight loader (ModelStore::materialize_bundle()
 * + dequant_weight_row()), position-embedding / 2D RoPE helpers, and the FP32
 * CpuVisionBackend reference ViT for Qwen3-VL, Pixtral and SigLIP.
 */

#include "vision_backend.h"

#include "model_config.h"
#include "quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace cinder {
namespace {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

/* ------------------------------------------------------------------ */
/* Threading                                                           */
/* ------------------------------------------------------------------ */

uint32_t vision_threads()
{
	static const uint32_t n = []() {
		const unsigned hc = std::thread::hardware_concurrency();
		return static_cast<uint32_t>(std::clamp<unsigned>(hc == 0u ? 1u : hc, 1u, 16u));
	}();
	return n;
}

/* Splits [0, n) into contiguous per-thread ranges; per-element results never depend on the split. */
template <class F>
void par_for(size_t n, size_t min_per_thread, F &&fn)
{
	if (n == 0u)
		return;
	size_t nt = std::min<size_t>(vision_threads(), n / std::max<size_t>(min_per_thread, 1u));
	if (nt <= 1u) {
		fn(static_cast<size_t>(0u), n);
		return;
	}
	std::vector<std::thread> th;
	th.reserve(nt - 1u);
	for (size_t t = 1u; t < nt; t++) {
		const size_t b = n * t / nt;
		const size_t e = n * (t + 1u) / nt;
		th.emplace_back([&fn, b, e]() { fn(b, e); });
	}
	fn(static_cast<size_t>(0u), n / nt);
	for (auto &t : th)
		t.join();
}

/* ------------------------------------------------------------------ */
/* Weight loading                                                      */
/* ------------------------------------------------------------------ */

struct MatShape {
	uint64_t rows = 0u;
	uint64_t cols = 0u;
};

/*
 * Dequantize `name` to FP32. expected_rows/cols == 0 means "infer". 1D tensors use
 * expected_rows == 1 (row 0 of length expected_cols). Absent optional tensors leave
 * `dst` empty and succeed.
 */
int load_matrix_f32(const ModelStore &store,
		    const std::string &name,
		    uint64_t expected_rows,
		    uint64_t expected_cols,
		    std::vector<float> &dst,
		    bool optional,
		    std::string *err,
		    MatShape *shape = nullptr)
{
	dst.clear();
	const TensorView *tv = store.find_tensor(name);
	if (!tv) {
		if (optional)
			return 0;
		set_err(err, "missing vision tensor: " + name);
		return -ENOENT;
	}
	const uint64_t total = tv->nelements();
	uint64_t       rows  = 0u;
	uint64_t       cols  = 0u;
	if (expected_rows == 1u) {
		rows = 1u;
		cols = total;
	} else {
		cols = tv->dims[0];
		rows = (cols > 0u) ? total / cols : 0u;
	}
	if (rows == 0u || cols == 0u || rows * cols != total ||
	    (expected_rows != 0u && rows != expected_rows) ||
	    (expected_cols != 0u && cols != expected_cols)) {
		set_err(err, "vision tensor " + name + " has unexpected shape (rows=" +
				     std::to_string(rows) + ", cols=" + std::to_string(cols) + ")");
		return -EINVAL;
	}

	std::vector<std::vector<uint8_t>> scratch;
	WeightBundle                      bundle{};
	std::string                       lerr;
	const int rc = store.materialize_bundle(*tv, scratch, bundle, &lerr);
	if (rc != 0) {
		set_err(err, "materialize " + name + " failed: " + lerr);
		return rc < 0 ? rc : -EIO;
	}
	dst.resize(static_cast<size_t>(total));
	for (uint64_t r = 0u; r < rows; r++)
		dequant_weight_row(bundle, r, cols, dst.data() + static_cast<size_t>(r * cols));
	for (float v : dst) {
		if (!std::isfinite(v)) {
			dst.clear();
			set_err(err, "vision tensor " + name + " contains non-finite values");
			return -EINVAL;
		}
	}
	if (shape) {
		shape->rows = rows;
		shape->cols = cols;
	}
	return 0;
}

int load_vec(const ModelStore &store, const std::string &name, uint64_t n,
	     std::vector<float> &dst, bool optional, std::string *err)
{
	return load_matrix_f32(store, name, 1u, n, dst, optional, err);
}

/* Loads `<prefix>.weight` / `<prefix>.bias` norm vectors. */
int load_norm(const ModelStore &store, const std::string &prefix, uint64_t n,
	      std::vector<float> &w, std::vector<float> &b, bool required, std::string *err)
{
	int rc = load_vec(store, prefix + ".weight", n, w, !required, err);
	if (rc != 0)
		return rc;
	if (w.empty()) {
		b.clear();
		return 0;
	}
	return load_vec(store, prefix + ".bias", n, b, true, err);
}

int load_block(const ModelStore &store, const VisionConfig &cfg, uint32_t L,
	       VisionBlockWeights &b, std::string *err)
{
	const uint64_t D = cfg.hidden_size;
	const uint64_t I = cfg.intermediate_size;
	const std::string p = "vision.blk." + std::to_string(L) + ".";
	int rc;

	if ((rc = load_norm(store, p + "ln1", D, b.ln1_w, b.ln1_b, true, err)) != 0)
		return rc;
	if ((rc = load_norm(store, p + "ln2", D, b.ln2_w, b.ln2_b, true, err)) != 0)
		return rc;

	if (store.find_tensor(p + "attn_qkv.weight")) {
		if ((rc = load_matrix_f32(store, p + "attn_qkv.weight", 3u * D, D, b.qkv_w, false, err)) != 0)
			return rc;
		if ((rc = load_vec(store, p + "attn_qkv.bias", 3u * D, b.qkv_b, true, err)) != 0)
			return rc;
	} else {
		static const char *const kSplit[3] = {"attn_q", "attn_k", "attn_v"};
		b.qkv_w.assign(static_cast<size_t>(3u * D * D), 0.0f);
		bool any_bias = false;
		std::vector<float> tmp;
		std::vector<float> bias_parts[3];
		for (uint32_t i = 0u; i < 3u; i++) {
			if ((rc = load_matrix_f32(store, p + kSplit[i] + std::string(".weight"), D, D, tmp, false, err)) != 0)
				return rc;
			std::memcpy(b.qkv_w.data() + static_cast<size_t>(i * D * D), tmp.data(),
				    static_cast<size_t>(D * D) * sizeof(float));
			if ((rc = load_vec(store, p + kSplit[i] + std::string(".bias"), D, bias_parts[i], true, err)) != 0)
				return rc;
			any_bias = any_bias || !bias_parts[i].empty();
		}
		b.qkv_b.clear();
		if (any_bias) {
			b.qkv_b.assign(static_cast<size_t>(3u * D), 0.0f);
			for (uint32_t i = 0u; i < 3u; i++) {
				if (!bias_parts[i].empty())
					std::memcpy(b.qkv_b.data() + static_cast<size_t>(i * D), bias_parts[i].data(),
						    static_cast<size_t>(D) * sizeof(float));
			}
		}
	}

	if ((rc = load_matrix_f32(store, p + "attn_out.weight", D, D, b.attn_out_w, false, err)) != 0)
		return rc;
	if ((rc = load_vec(store, p + "attn_out.bias", D, b.attn_out_b, true, err)) != 0)
		return rc;

	if (cfg.act_kind == VisionActKind::SiluGated) {
		if ((rc = load_matrix_f32(store, p + "mlp_gate.weight", I, D, b.mlp_gate_w, false, err)) != 0)
			return rc;
		if ((rc = load_vec(store, p + "mlp_gate.bias", I, b.mlp_gate_b, true, err)) != 0)
			return rc;
		if ((rc = load_matrix_f32(store, p + "mlp_up.weight", I, D, b.mlp_up_w, false, err)) != 0)
			return rc;
		if ((rc = load_vec(store, p + "mlp_up.bias", I, b.mlp_up_b, true, err)) != 0)
			return rc;
	} else {
		if ((rc = load_matrix_f32(store, p + "mlp_fc1.weight", I, D, b.mlp_fc1_w, false, err)) != 0)
			return rc;
		if ((rc = load_vec(store, p + "mlp_fc1.bias", I, b.mlp_fc1_b, true, err)) != 0)
			return rc;
	}
	if ((rc = load_matrix_f32(store, p + "mlp_fc2.weight", D, I, b.mlp_fc2_w, false, err)) != 0)
		return rc;
	return load_vec(store, p + "mlp_fc2.bias", D, b.mlp_fc2_b, true, err);
}

/* fc1 -> act -> fc2 projector weights shared by every projector kind. */
int load_mlp_pair(const ModelStore &store, const std::string &prefix, const VisionConfig &cfg,
		  VisionMergerWeights &m, uint64_t expected_in, std::string *err)
{
	MatShape sh;
	int rc = load_matrix_f32(store, prefix + "fc1.weight", 0u, expected_in, m.fc1_w, false, err, &sh);
	if (rc != 0)
		return rc;
	m.mid_dim = static_cast<uint32_t>(sh.rows);
	m.in_dim  = static_cast<uint32_t>(sh.cols);
	if ((rc = load_vec(store, prefix + "fc1.bias", m.mid_dim, m.fc1_b, true, err)) != 0)
		return rc;
	if ((rc = load_matrix_f32(store, prefix + "fc2.weight", cfg.out_hidden_size, m.mid_dim, m.fc2_w, false, err)) != 0)
		return rc;
	return load_vec(store, prefix + "fc2.bias", cfg.out_hidden_size, m.fc2_b, true, err);
}

int load_qwen_merger(const ModelStore &store, const std::string &prefix, const VisionConfig &cfg,
		     VisionMergerWeights &m, std::string *err)
{
	const uint64_t D  = cfg.hidden_size;
	const uint64_t mm = static_cast<uint64_t>(cfg.spatial_merge_size) * cfg.spatial_merge_size;
	MatShape       sh;
	int rc = load_matrix_f32(store, prefix + "norm.weight", 1u, 0u, m.norm_w, false, err, &sh);
	if (rc != 0)
		return rc;
	const uint64_t norm_dim = sh.cols;
	if (norm_dim != D && norm_dim != mm * D) {
		set_err(err, prefix + "norm.weight has dim " + std::to_string(norm_dim) +
				     ", expected hidden_size or merge^2 * hidden_size");
		return -EINVAL;
	}
	m.postshuffle_norm = (norm_dim == mm * D) && (norm_dim != D);
	if ((rc = load_vec(store, prefix + "norm.bias", norm_dim, m.norm_b, true, err)) != 0)
		return rc;
	return load_mlp_pair(store, prefix, cfg, m, mm * D, err);
}

bool has_tensor(const ModelStore &store, const std::string &name)
{
	return store.find_tensor(name) != nullptr;
}

} /* namespace */

int vision_load_materialized_weights(const ModelStore &store,
				     const VisionConfig &cfg,
				     VisionMaterializedWeights &out,
				     std::string *err)
{
	if (!cfg.valid()) {
		set_err(err, "invalid vision config");
		return -EINVAL;
	}
	out = VisionMaterializedWeights{};
	out.cfg = cfg;

	const uint64_t D = cfg.hidden_size;
	const uint64_t K = cfg.patch_input_dim();
	int rc;

	/* Patch embedding: either one [D, K] matrix or two temporal slices [D, K/T] each. */
	{
		MatShape sh;
		if ((rc = load_matrix_f32(store, "vision.patch_embed.weight", D, 0u, out.patch_w, false, err, &sh)) != 0)
			return rc;
		if (has_tensor(store, "vision.patch_embed.weight.1")) {
			std::vector<float> w1;
			MatShape           sh1;
			if ((rc = load_matrix_f32(store, "vision.patch_embed.weight.1", D, sh.cols, w1, false, err, &sh1)) != 0)
				return rc;
			const uint64_t T = 2u;
			if (cfg.temporal_patch_size != T || sh.cols * T != K) {
				set_err(err, "vision.patch_embed temporal slices do not match patch geometry");
				return -EINVAL;
			}
			/* Patch vectors are laid out (c, t, py, px); interleave the slices per channel. */
			const uint64_t pp = static_cast<uint64_t>(cfg.patch_size) * cfg.patch_size;
			std::vector<float> merged(static_cast<size_t>(D * K));
			for (uint64_t d = 0u; d < D; d++) {
				const float *s0 = out.patch_w.data() + d * sh.cols;
				const float *s1 = w1.data() + d * sh.cols;
				float       *dst = merged.data() + d * K;
				for (uint64_t c = 0u; c < cfg.in_channels; c++) {
					std::memcpy(dst + (c * T + 0u) * pp, s0 + c * pp, static_cast<size_t>(pp) * sizeof(float));
					std::memcpy(dst + (c * T + 1u) * pp, s1 + c * pp, static_cast<size_t>(pp) * sizeof(float));
				}
			}
			out.patch_w = std::move(merged);
		} else if (sh.cols != K) {
			set_err(err, "vision.patch_embed.weight has " + std::to_string(sh.cols) +
					     " columns, expected " + std::to_string(K));
			return -EINVAL;
		}
		if (cfg.patch_embed_channels_last && sh.cols == K) {
			/* MLX kernels flatten as (t, py, px, c); canonical order is (c, t, py, px). */
			const uint64_t T  = cfg.temporal_patch_size;
			const uint64_t P  = cfg.patch_size;
			const uint64_t C  = cfg.in_channels;
			std::vector<float> perm(static_cast<size_t>(D * K));
			for (uint64_t d = 0u; d < D; d++) {
				const float *src = out.patch_w.data() + d * K;
				float       *dst = perm.data() + d * K;
				for (uint64_t t = 0u; t < T; t++)
					for (uint64_t py = 0u; py < P; py++)
						for (uint64_t px = 0u; px < P; px++)
							for (uint64_t c = 0u; c < C; c++)
								dst[((c * T + t) * P + py) * P + px] =
									src[((t * P + py) * P + px) * C + c];
			}
			out.patch_w = std::move(perm);
		}
	}
	if ((rc = load_vec(store, "vision.patch_embed.bias", D, out.patch_b, true, err)) != 0)
		return rc;

	if (cfg.pos_embed_kind != VisionPosEmbedKind::None) {
		MatShape sh;
		if ((rc = load_matrix_f32(store, "vision.pos_embed.weight", cfg.num_position_embeddings, D,
					  out.pos_embed_w, false, err, &sh)) != 0)
			return rc;
	} else if ((rc = load_matrix_f32(store, "vision.pos_embed.weight", 0u, D, out.pos_embed_w, true, err)) != 0) {
		return rc;
	}

	if ((rc = load_norm(store, "vision.pre_ln", D, out.pre_ln_w, out.pre_ln_b, cfg.has_pre_norm, err)) != 0)
		return rc;

	out.blocks.resize(cfg.depth);
	for (uint32_t L = 0u; L < cfg.depth; L++) {
		if ((rc = load_block(store, cfg, L, out.blocks[L], err)) != 0)
			return rc;
	}

	if (cfg.vision_rope_interleaved) {
		/* Interleaved RoPE pairs (2k, 2k+1) -> rotate-half (k, hd/2 + k) in Q and K rows. */
		const size_t hd = cfg.head_dim();
		const size_t Ds = D;
		auto unperm_rows = [&](std::vector<float> &w, size_t row_len, size_t row0) {
			std::vector<float> tmpw(hd * row_len);
			for (size_t h = 0u; h < cfg.num_heads; h++) {
				const size_t base = row0 + h * hd;
				for (size_t k = 0u; k < hd / 2u; k++)
					for (size_t j = 0u; j < 2u; j++) {
						const size_t src = (base + 2u * k + j) * row_len;
						const size_t dst = (j * (hd / 2u) + k) * row_len;
						std::memcpy(tmpw.data() + dst, w.data() + src, row_len * sizeof(float));
					}
				std::memcpy(w.data() + base * row_len, tmpw.data(), hd * row_len * sizeof(float));
			}
			};
		for (VisionBlockWeights &blk : out.blocks) {
			for (size_t r0 : {size_t{0}, Ds}) {
				unperm_rows(blk.qkv_w, Ds, r0);
				if (!blk.qkv_b.empty())
					unperm_rows(blk.qkv_b, 1u, r0);
			}
		}
	}
	out.cfg.patch_embed_channels_last = false;
	out.cfg.vision_rope_interleaved   = false;

	if ((rc = load_norm(store, "vision.post_ln", D, out.post_ln_w, out.post_ln_b, cfg.has_post_norm, err)) != 0)
		return rc;

	const uint64_t mm = static_cast<uint64_t>(cfg.spatial_merge_size) * cfg.spatial_merge_size;
	switch (cfg.projector_kind) {
	case VisionProjectorKind::QwenSpatialMerger: {
		if ((rc = load_qwen_merger(store, "vision.merger.", cfg, out.merger, err)) != 0)
			return rc;
		out.deepstack_mergers.resize(cfg.deepstack_visual_indexes.size());
		for (size_t i = 0u; i < cfg.deepstack_visual_indexes.size(); i++) {
			const std::string by_pos = "vision.deepstack." + std::to_string(i) + ".";
			const std::string by_idx = "vision.deepstack." +
						   std::to_string(cfg.deepstack_visual_indexes[i]) + ".";
			const std::string &pfx = has_tensor(store, by_pos + "fc1.weight") ? by_pos : by_idx;
			if ((rc = load_qwen_merger(store, pfx, cfg, out.deepstack_mergers[i], err)) != 0)
				return rc;
		}
		break;
	}
	case VisionProjectorKind::PixtralMergerMlp: {
		if ((rc = load_vec(store, "vision.merger.norm.weight", D, out.merger.norm_w, true, err)) != 0)
			return rc;
		if (cfg.has_spatial_patch_merger &&
		    (rc = load_matrix_f32(store, "vision.merger.patch_merger.weight", D, mm * D,
					  out.pixtral_patch_merger_w, false, err)) != 0)
			return rc;
		const uint64_t in = D;
		if ((rc = load_mlp_pair(store, "vision.merger.", cfg, out.merger, in, err)) != 0)
			return rc;
		break;
	}
	case VisionProjectorKind::SigLipAvgPoolRms: {
		if ((rc = load_vec(store, "vision.merger.soft_emb_norm.weight", D, out.soft_emb_norm_w, false, err)) != 0)
			return rc;
		const TensorView *tv = store.find_tensor("vision.merger.input_proj.weight");
		if (!tv) {
			set_err(err, "missing vision tensor: vision.merger.input_proj.weight");
			return -ENOENT;
		}
		const uint64_t O = cfg.out_hidden_size;
		if (tv->dims[0] == D && tv->dims[1] == O) {
			if ((rc = load_matrix_f32(store, "vision.merger.input_proj.weight", O, D, out.input_proj_w, false, err)) != 0)
				return rc;
		} else if (tv->dims[0] == O && tv->dims[1] == D) {
			std::vector<float> t;
			if ((rc = load_matrix_f32(store, "vision.merger.input_proj.weight", D, O, t, false, err)) != 0)
				return rc;
			out.input_proj_w.resize(static_cast<size_t>(O * D));
			for (uint64_t d = 0u; d < D; d++)
				for (uint64_t o = 0u; o < O; o++)
					out.input_proj_w[static_cast<size_t>(o * D + d)] = t[static_cast<size_t>(d * O + o)];
		} else {
			set_err(err, "vision.merger.input_proj.weight has unexpected shape");
			return -EINVAL;
		}
		break;
	}
	case VisionProjectorKind::Mlp2LayerGelu:
		if ((rc = load_mlp_pair(store, "vision.merger.", cfg, out.merger, D, err)) != 0)
			return rc;
		break;
	}
	return 0;
}

/* ------------------------------------------------------------------ */
/* Position embeddings & RoPE coordinates                              */
/* ------------------------------------------------------------------ */

namespace {

uint32_t isqrt_u32(uint32_t v)
{
	uint32_t s = static_cast<uint32_t>(std::sqrt(static_cast<double>(v)));
	while (static_cast<uint64_t>(s) * s > v)
		s--;
	while (static_cast<uint64_t>(s + 1u) * (s + 1u) <= v)
		s++;
	return s;
}

/* torch.linspace(0, end, steps) in float32 (symmetric two-sided evaluation). */
void linspace_f32(float end, uint32_t steps, std::vector<float> &out)
{
	out.assign(steps, 0.0f);
	if (steps <= 1u)
		return;
	const float step = end / static_cast<float>(steps - 1u);
	const uint32_t half = steps / 2u;
	for (uint32_t i = 0u; i < steps; i++)
		out[i] = (i < half) ? step * static_cast<float>(i)
				    : end - step * static_cast<float>(steps - 1u - i);
}

float cubic1(float x, float a) { return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f; }
float cubic2(float x, float a) { return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a; }

struct CubicTaps {
	int32_t idx[4];
	float   w[4];
};

void build_cubic_taps(uint32_t in_size, uint32_t out_size, std::vector<CubicTaps> &taps)
{
	const float a     = -0.75f;
	const float scale = static_cast<float>(in_size) / static_cast<float>(out_size);
	taps.resize(out_size);
	for (uint32_t o = 0u; o < out_size; o++) {
		const float src = (static_cast<float>(o) + 0.5f) * scale - 0.5f;
		const float fl  = std::floor(src);
		const float t   = src - fl;
		const int32_t i0 = static_cast<int32_t>(fl);
		taps[o].w[0] = cubic2(t + 1.0f, a);
		taps[o].w[1] = cubic1(t, a);
		taps[o].w[2] = cubic1(1.0f - t, a);
		taps[o].w[3] = cubic2(2.0f - t, a);
		for (int k = 0; k < 4; k++)
			taps[o].idx[k] = std::clamp<int32_t>(i0 - 1 + k, 0, static_cast<int32_t>(in_size) - 1);
	}
}

} /* namespace */

int vision_compute_pos_embed_for_grid(const VisionConfig &cfg,
				      const std::vector<float> &pos_embed_w,
				      const VisionGridGeometry &geom,
				      std::vector<float> &out_pos)
{
	out_pos.clear();
	const size_t D = cfg.hidden_size;
	if (D == 0u || pos_embed_w.empty() || pos_embed_w.size() % D != 0u)
		return -EINVAL;
	const uint32_t num_pos = static_cast<uint32_t>(pos_embed_w.size() / D);
	if (cfg.num_position_embeddings != 0u && cfg.num_position_embeddings != num_pos)
		return -EINVAL;
	const uint32_t side = isqrt_u32(num_pos);
	if (side == 0u || side * side != num_pos)
		return -EINVAL;
	const uint32_t gh = geom.grid_h;
	const uint32_t gw = geom.grid_w;
	const uint32_t gt = std::max<uint32_t>(geom.grid_t, 1u);
	if (gh == 0u || gw == 0u)
		return -EINVAL;

	if (cfg.pos_embed_kind == VisionPosEmbedKind::Learned2DBilinear) {
		const uint32_t m = std::max<uint32_t>(cfg.spatial_merge_size, 1u);
		if (gh % m != 0u || gw % m != 0u)
			return -EINVAL;
		std::vector<float> hi, wi;
		linspace_f32(static_cast<float>(side - 1u), gh, hi);
		linspace_f32(static_cast<float>(side - 1u), gw, wi);
		const size_t frame = static_cast<size_t>(gh) * gw;
		out_pos.assign(frame * gt * D, 0.0f);
		size_t tok = 0u;
		for (uint32_t bh = 0u; bh < gh / m; bh++) {
			for (uint32_t bw = 0u; bw < gw / m; bw++) {
				for (uint32_t mh = 0u; mh < m; mh++) {
					for (uint32_t mw = 0u; mw < m; mw++) {
						const uint32_t h = bh * m + mh;
						const uint32_t w = bw * m + mw;
						const uint32_t hf = static_cast<uint32_t>(hi[h]);
						const uint32_t wf = static_cast<uint32_t>(wi[w]);
						const uint32_t hc = std::min(hf + 1u, side - 1u);
						const uint32_t wc = std::min(wf + 1u, side - 1u);
						const float dh = hi[h] - static_cast<float>(hf);
						const float dw = wi[w] - static_cast<float>(wf);
						const float w00 = (1.0f - dh) * (1.0f - dw);
						const float w01 = (1.0f - dh) * dw;
						const float w10 = dh * (1.0f - dw);
						const float w11 = dh * dw;
						const float *p00 = pos_embed_w.data() + static_cast<size_t>(hf * side + wf) * D;
						const float *p01 = pos_embed_w.data() + static_cast<size_t>(hf * side + wc) * D;
						const float *p10 = pos_embed_w.data() + static_cast<size_t>(hc * side + wf) * D;
						const float *p11 = pos_embed_w.data() + static_cast<size_t>(hc * side + wc) * D;
						float *dst = out_pos.data() + tok * D;
						for (size_t c = 0u; c < D; c++)
							dst[c] = p00[c] * w00 + p01[c] * w01 + p10[c] * w10 + p11[c] * w11;
						tok++;
					}
				}
			}
		}
		for (uint32_t t = 1u; t < gt; t++)
			std::memcpy(out_pos.data() + static_cast<size_t>(t) * frame * D, out_pos.data(),
				    frame * D * sizeof(float));
		return 0;
	}

	if (cfg.pos_embed_kind == VisionPosEmbedKind::Learned2DBicubic) {
		const size_t frame = static_cast<size_t>(gh) * gw;
		out_pos.assign(frame * gt * D, 0.0f);
		if (gh == side && gw == side) {
			std::memcpy(out_pos.data(), pos_embed_w.data(), frame * D * sizeof(float));
		} else {
			std::vector<CubicTaps> th, tw;
			build_cubic_taps(side, gh, th);
			build_cubic_taps(side, gw, tw);
			for (uint32_t h = 0u; h < gh; h++) {
				for (uint32_t w = 0u; w < gw; w++) {
					float *dst = out_pos.data() + (static_cast<size_t>(h) * gw + w) * D;
					for (int a = 0; a < 4; a++) {
						for (int b = 0; b < 4; b++) {
							const float wt = th[h].w[a] * tw[w].w[b];
							const float *src = pos_embed_w.data() +
									   (static_cast<size_t>(th[h].idx[a]) * side + tw[w].idx[b]) * D;
							for (size_t c = 0u; c < D; c++)
								dst[c] += src[c] * wt;
						}
					}
				}
			}
		}
		for (uint32_t t = 1u; t < gt; t++)
			std::memcpy(out_pos.data() + static_cast<size_t>(t) * frame * D, out_pos.data(),
				    frame * D * sizeof(float));
		return 0;
	}
	return -EINVAL;
}

void vision_compute_2d_rope_coords(const VisionConfig &cfg,
				   const VisionGridGeometry &geom,
				   std::vector<uint32_t> &h_idx,
				   std::vector<uint32_t> &w_idx)
{
	const uint32_t gt = std::max<uint32_t>(geom.grid_t, 1u);
	const size_t   n  = static_cast<size_t>(gt) * geom.grid_h * geom.grid_w;
	h_idx.assign(n, 0u);
	w_idx.assign(n, 0u);
	const size_t frame = static_cast<size_t>(geom.grid_h) * geom.grid_w;
	if (cfg.arch == VisionArch::Qwen3Vl) {
		const uint32_t m = std::max<uint32_t>(cfg.spatial_merge_size, 1u);
		size_t tok = 0u;
		for (uint32_t bh = 0u; bh < geom.grid_h / m; bh++)
			for (uint32_t bw = 0u; bw < geom.grid_w / m; bw++)
				for (uint32_t mh = 0u; mh < m; mh++)
					for (uint32_t mw = 0u; mw < m; mw++, tok++) {
						h_idx[tok] = bh * m + mh;
						w_idx[tok] = bw * m + mw;
					}
	} else {
		size_t tok = 0u;
		for (uint32_t h = 0u; h < geom.grid_h; h++)
			for (uint32_t w = 0u; w < geom.grid_w; w++, tok++) {
				h_idx[tok] = h;
				w_idx[tok] = w;
			}
	}
	for (uint32_t t = 1u; t < gt; t++) {
		std::memcpy(h_idx.data() + t * frame, h_idx.data(), frame * sizeof(uint32_t));
		std::memcpy(w_idx.data() + t * frame, w_idx.data(), frame * sizeof(uint32_t));
	}
}

/* ------------------------------------------------------------------ */
/* FP32 kernels                                                        */
/* ------------------------------------------------------------------ */

namespace {

float dot_f32(const float *a, const float *b, size_t n)
{
	float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
	size_t i = 0u;
	for (; i + 8u <= n; i += 8u)
		for (size_t j = 0u; j < 8u; j++)
			acc[j] += a[i + j] * b[i + j];
	float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
	for (; i < n; i++)
		s += a[i] * b[i];
	return s;
}

/* Y[N, M] = X[N, K] @ W[M, K]^T (+ bias[M]) */
void gemm_nt(const float *X, size_t N, size_t K, const std::vector<float> &W,
	     const std::vector<float> &bias, size_t M, float *Y)
{
	constexpr size_t kTile = 32u;
	par_for(M, 16u, [&](size_t m0, size_t m1) {
		for (size_t n0 = 0u; n0 < N; n0 += kTile) {
			const size_t n1 = std::min(N, n0 + kTile);
			for (size_t m = m0; m < m1; m++) {
				const float *w = W.data() + m * K;
				const float  b = bias.empty() ? 0.0f : bias[m];
				for (size_t n = n0; n < n1; n++)
					Y[n * M + m] = dot_f32(X + n * K, w, K) + b;
			}
		}
	});
}

float gelu_tanh_f32(float x)
{
	const float c = 0.7978845608028654f;
	return 0.5f * x * (1.0f + std::tanh(c * (x + 0.044715f * x * x * x)));
}

float gelu_erf_f32(float x)
{
	return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865476f));
}

float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }

void layernorm_rows(const float *x, size_t rows, size_t dim, const std::vector<float> &w,
		    const std::vector<float> &b, float eps, float *out)
{
	par_for(rows, 64u, [&](size_t r0, size_t r1) {
		for (size_t r = r0; r < r1; r++) {
			const float *xi = x + r * dim;
			float       *yo = out + r * dim;
			double mean = 0.0;
			for (size_t i = 0u; i < dim; i++)
				mean += xi[i];
			mean /= static_cast<double>(dim);
			double var = 0.0;
			for (size_t i = 0u; i < dim; i++) {
				const double d = xi[i] - mean;
				var += d * d;
			}
			var /= static_cast<double>(dim);
			const float inv = static_cast<float>(1.0 / std::sqrt(var + eps));
			for (size_t i = 0u; i < dim; i++) {
				float v = (xi[i] - static_cast<float>(mean)) * inv;
				if (!w.empty())
					v *= w[i];
				if (!b.empty())
					v += b[i];
				yo[i] = v;
			}
		}
	});
}

void rmsnorm_rows(const float *x, size_t rows, size_t dim, const std::vector<float> &w,
		  float eps, bool plus_one, float *out)
{
	par_for(rows, 64u, [&](size_t r0, size_t r1) {
		for (size_t r = r0; r < r1; r++) {
			const float *xi = x + r * dim;
			float       *yo = out + r * dim;
			double ss = 0.0;
			for (size_t i = 0u; i < dim; i++)
				ss += static_cast<double>(xi[i]) * xi[i];
			const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + eps));
			for (size_t i = 0u; i < dim; i++) {
				const float wi = w.empty() ? 1.0f : (plus_one ? 1.0f + w[i] : w[i]);
				yo[i] = xi[i] * inv * wi;
			}
		}
	});
}

void apply_norm(const VisionConfig &cfg, const float *x, size_t rows, size_t dim,
		const std::vector<float> &w, const std::vector<float> &b, float *out)
{
	if (cfg.norm_kind == VisionNormKind::RmsNorm)
		rmsnorm_rows(x, rows, dim, w, cfg.norm_eps, false, out);
	else
		layernorm_rows(x, rows, dim, w, b, cfg.norm_eps, out);
}

/* cos/sin [N, hd/2] for 2D vision RoPE; pair i rotates elements (i, i + hd/2). */
void build_rope_tables(const VisionConfig &cfg, const std::vector<uint32_t> &h_idx,
		       const std::vector<uint32_t> &w_idx, std::vector<float> &cosv,
		       std::vector<float> &sinv)
{
	const size_t hd   = cfg.head_dim();
	const size_t half = hd / 2u;
	const size_t q    = half / 2u;
	const size_t n    = h_idx.size();
	std::vector<float> inv(half);
	if (cfg.arch == VisionArch::Pixtral) {
		/* freqs[j] = theta^(-2j/hd); h uses even j, w uses odd j (concatenated halves). */
		for (size_t i = 0u; i < q; i++) {
			inv[i]     = static_cast<float>(std::pow(static_cast<double>(cfg.rope_theta),
								 -static_cast<double>(2u * (2u * i)) / static_cast<double>(hd)));
			inv[q + i] = static_cast<float>(std::pow(static_cast<double>(cfg.rope_theta),
								 -static_cast<double>(2u * (2u * i + 1u)) / static_cast<double>(hd)));
		}
	} else {
		/* Qwen3-VL: dim = hd/2, inv[j] = theta^(-2j/dim) for each of the h / w halves. */
		for (size_t i = 0u; i < q; i++) {
			const float f = static_cast<float>(std::pow(static_cast<double>(cfg.rope_theta),
								    -static_cast<double>(2u * i) / static_cast<double>(half)));
			inv[i]     = f;
			inv[q + i] = f;
		}
	}
	cosv.assign(n * half, 1.0f);
	sinv.assign(n * half, 0.0f);
	for (size_t t = 0u; t < n; t++) {
		for (size_t i = 0u; i < half; i++) {
			const float pos = (i < q) ? static_cast<float>(h_idx[t]) : static_cast<float>(w_idx[t]);
			const float ang = pos * inv[i];
			cosv[t * half + i] = std::cos(ang);
			sinv[t * half + i] = std::sin(ang);
		}
	}
}

void apply_rope(float *qkv, size_t N, size_t D, size_t heads, size_t hd,
		const std::vector<float> &cosv, const std::vector<float> &sinv)
{
	const size_t half = hd / 2u;
	par_for(N, 16u, [&](size_t t0, size_t t1) {
		for (size_t t = t0; t < t1; t++) {
			for (size_t part = 0u; part < 2u; part++) { /* Q then K */
				float *base = qkv + t * 3u * D + part * D;
				for (size_t h = 0u; h < heads; h++) {
					float *v = base + h * hd;
					for (size_t i = 0u; i < half; i++) {
						const float c = cosv[t * half + i];
						const float s = sinv[t * half + i];
						const float a = v[i];
						const float b = v[i + half];
						v[i]        = a * c - b * s;
						v[i + half] = b * c + a * s;
					}
				}
			}
		}
	});
}

/* Bidirectional MHA within contiguous segments of seg_len tokens; ctx[N, D]. */
void attention(const float *qkv, size_t N, size_t seg_len, size_t D, size_t heads, size_t hd, float *ctx)
{
	const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
	par_for(N, 8u, [&](size_t q0, size_t q1) {
		std::vector<float> sc(seg_len);
		for (size_t qi = q0; qi < q1; qi++) {
			const size_t seg_begin = (qi / seg_len) * seg_len;
			for (size_t h = 0u; h < heads; h++) {
				const float *q = qkv + qi * 3u * D + h * hd;
				float mx = -std::numeric_limits<float>::infinity();
				for (size_t j = 0u; j < seg_len; j++) {
					const float *k = qkv + (seg_begin + j) * 3u * D + D + h * hd;
					sc[j] = dot_f32(q, k, hd) * scale;
					mx    = std::max(mx, sc[j]);
				}
				float sum = 0.0f;
				for (size_t j = 0u; j < seg_len; j++) {
					sc[j] = std::exp(sc[j] - mx);
					sum += sc[j];
				}
				const float inv = 1.0f / sum;
				float *o = ctx + qi * D + h * hd;
				for (size_t c = 0u; c < hd; c++)
					o[c] = 0.0f;
				for (size_t j = 0u; j < seg_len; j++) {
					const float  p = sc[j] * inv;
					const float *v = qkv + (seg_begin + j) * 3u * D + 2u * D + h * hd;
					for (size_t c = 0u; c < hd; c++)
						o[c] += p * v[c];
				}
			}
		}
	});
}

/* ------------------------------------------------------------------ */
/* CpuVisionBackend                                                    */
/* ------------------------------------------------------------------ */

class CpuVisionBackend final : public VisionBackend {
public:
	BackendKind kind() const override { return BackendKind::Cpu; }
	std::string device_name() const override { return "cpu"; }

	int load(const ModelStore &store, const VisionConfig &cfg, std::string *err) override
	{
		unload();
		const int rc = vision_load_materialized_weights(store, cfg, w_, err);
		if (rc != 0) {
			w_ = VisionMaterializedWeights{};
			return rc;
		}
		loaded_ = true;
		return 0;
	}

	size_t memory_bytes() const override
	{
		if (!loaded_)
			return 0u;
		size_t n = 0u;
		auto add = [&n](const std::vector<float> &v) { n += v.size() * sizeof(float); };
		add(w_.patch_w); add(w_.patch_b); add(w_.pos_embed_w); add(w_.pre_ln_w); add(w_.pre_ln_b);
		for (const auto &b : w_.blocks) {
			add(b.ln1_w); add(b.ln1_b); add(b.qkv_w); add(b.qkv_b); add(b.attn_out_w);
			add(b.attn_out_b); add(b.ln2_w); add(b.ln2_b); add(b.mlp_fc1_w); add(b.mlp_fc1_b);
			add(b.mlp_gate_w); add(b.mlp_gate_b); add(b.mlp_up_w); add(b.mlp_up_b);
			add(b.mlp_fc2_w); add(b.mlp_fc2_b);
		}
		add(w_.post_ln_w); add(w_.post_ln_b);
		auto add_m = [&](const VisionMergerWeights &m) {
			add(m.norm_w); add(m.norm_b); add(m.fc1_w); add(m.fc1_b); add(m.fc2_w); add(m.fc2_b);
		};
		add_m(w_.merger);
		for (const auto &m : w_.deepstack_mergers)
			add_m(m);
		add(w_.pixtral_patch_merger_w); add(w_.soft_emb_norm_w); add(w_.input_proj_w);
		return n;
	}

	void unload() override
	{
		w_      = VisionMaterializedWeights{};
		loaded_ = false;
	}

	int encode(const PreprocessedImage &img, VisionOutput &out, std::string *err) override
	{
		out = VisionOutput{};
		if (!loaded_) {
			set_err(err, "vision backend not loaded");
			return -EINVAL;
		}
		const VisionConfig &cfg = w_.cfg;
		const VisionGridGeometry &g = img.geom;
		const size_t D  = cfg.hidden_size;
		const size_t gt = std::max<uint32_t>(g.grid_t, 1u);
		const size_t N  = gt * g.grid_h * g.grid_w;
		const size_t seg_len = static_cast<size_t>(g.grid_h) * g.grid_w;
		if (N == 0u || img.patch_dim != cfg.patch_input_dim() ||
		    img.patches.size() != N * img.patch_dim) {
			set_err(err, "preprocessed image does not match vision config");
			return -EINVAL;
		}
		const uint32_t m = (cfg.projector_kind == VisionProjectorKind::QwenSpatialMerger ||
				    (cfg.projector_kind == VisionProjectorKind::PixtralMergerMlp &&
				     cfg.has_spatial_patch_merger))
					   ? std::max<uint32_t>(cfg.spatial_merge_size, 1u)
					   : 1u;
		if (g.grid_h % m != 0u || g.grid_w % m != 0u) {
			set_err(err, "patch grid is not divisible by spatial_merge_size");
			return -EINVAL;
		}

		/* Patch embedding + positions */
		std::vector<float> x(N * D);
		gemm_nt(img.patches.data(), N, img.patch_dim, w_.patch_w, w_.patch_b, D, x.data());
		if (cfg.pos_embed_kind != VisionPosEmbedKind::None) {
			std::vector<float> pos;
			const int rc = vision_compute_pos_embed_for_grid(cfg, w_.pos_embed_w, g, pos);
			if (rc != 0 || pos.size() != x.size()) {
				set_err(err, "failed to compute position embeddings for grid");
				return rc != 0 ? rc : -EINVAL;
			}
			for (size_t i = 0u; i < x.size(); i++)
				x[i] += pos[i];
		}
		std::vector<float> tmp(N * D);
		if (cfg.has_pre_norm) {
			apply_norm(cfg, x.data(), N, D, w_.pre_ln_w, w_.pre_ln_b, tmp.data());
			x.swap(tmp);
		}

		const bool use_rope = (cfg.arch != VisionArch::SigLip);
		std::vector<float> rope_cos, rope_sin;
		if (use_rope) {
			std::vector<uint32_t> hi, wi;
			vision_compute_2d_rope_coords(cfg, g, hi, wi);
			if (hi.size() != N || cfg.head_dim() % 4u != 0u) {
				set_err(err, "unsupported head_dim for 2D vision RoPE");
				return -EINVAL;
			}
			build_rope_tables(cfg, hi, wi, rope_cos, rope_sin);
		}

		const size_t I  = cfg.intermediate_size;
		const size_t hd = cfg.head_dim();
		std::vector<float> qkv(N * 3u * D), ctx(N * D), proj(N * D), h1(N * I), h2;
		if (cfg.act_kind == VisionActKind::SiluGated)
			h2.resize(N * I);

		/* HF hidden_states[vision_feature_layer]: index 0 is the embeddings, depth the last block. */
		uint32_t effective_depth = cfg.depth;
		if (cfg.vision_feature_layer < -1) {
			const int64_t e = static_cast<int64_t>(cfg.depth) + 1 + cfg.vision_feature_layer;
			effective_depth = static_cast<uint32_t>(std::clamp<int64_t>(e, 1, cfg.depth));
		} else if (cfg.vision_feature_layer >= 1) {
			effective_depth = std::min<uint32_t>(cfg.depth, static_cast<uint32_t>(cfg.vision_feature_layer));
		}
		for (uint32_t L = 0u; L < effective_depth; L++) {
			const VisionBlockWeights &b = w_.blocks[L];
			apply_norm(cfg, x.data(), N, D, b.ln1_w, b.ln1_b, tmp.data());
			gemm_nt(tmp.data(), N, D, b.qkv_w, b.qkv_b, 3u * D, qkv.data());
			if (use_rope)
				apply_rope(qkv.data(), N, D, cfg.num_heads, hd, rope_cos, rope_sin);
			attention(qkv.data(), N, seg_len, D, cfg.num_heads, hd, ctx.data());
			gemm_nt(ctx.data(), N, D, b.attn_out_w, b.attn_out_b, D, proj.data());
			for (size_t i = 0u; i < x.size(); i++)
				x[i] += proj[i];

			apply_norm(cfg, x.data(), N, D, b.ln2_w, b.ln2_b, tmp.data());
			if (cfg.act_kind == VisionActKind::SiluGated) {
				gemm_nt(tmp.data(), N, D, b.mlp_gate_w, b.mlp_gate_b, I, h1.data());
				gemm_nt(tmp.data(), N, D, b.mlp_up_w, b.mlp_up_b, I, h2.data());
				for (size_t i = 0u; i < h1.size(); i++)
					h1[i] = silu_f32(h1[i]) * h2[i];
			} else {
				gemm_nt(tmp.data(), N, D, b.mlp_fc1_w, b.mlp_fc1_b, I, h1.data());
				const bool tanh_act = (cfg.act_kind == VisionActKind::GeluTanh);
				for (float &v : h1)
					v = tanh_act ? gelu_tanh_f32(v) : gelu_erf_f32(v);
			}
			gemm_nt(h1.data(), N, I, b.mlp_fc2_w, b.mlp_fc2_b, D, proj.data());
			for (size_t i = 0u; i < x.size(); i++)
				x[i] += proj[i];

			for (size_t di = 0u; di < cfg.deepstack_visual_indexes.size() &&
					     cfg.projector_kind == VisionProjectorKind::QwenSpatialMerger; di++) {
				if (cfg.deepstack_visual_indexes[di] != L)
					continue;
				std::vector<float> ds;
				run_qwen_merger(w_.deepstack_mergers[di], x.data(), N, ds);
				out.deepstack.emplace_back(static_cast<uint32_t>(di), std::move(ds));
			}
		}

		if (cfg.has_post_norm) {
			apply_norm(cfg, x.data(), N, D, w_.post_ln_w, w_.post_ln_b, tmp.data());
			x.swap(tmp);
		}

		const size_t O = cfg.out_hidden_size;
		out.grid_t = static_cast<uint32_t>(gt);
		switch (cfg.projector_kind) {
		case VisionProjectorKind::QwenSpatialMerger: {
			if (w_.merger.in_dim != static_cast<size_t>(m) * m * D) {
				set_err(err, "merger fc1 input width mismatch");
				return -EINVAL;
			}
			run_qwen_merger(w_.merger, x.data(), N, out.embeddings);
			out.grid_h = g.grid_h / m;
			out.grid_w = g.grid_w / m;
			break;
		}
		case VisionProjectorKind::PixtralMergerMlp: {
			if (!w_.merger.norm_w.empty()) {
				rmsnorm_rows(x.data(), N, D, w_.merger.norm_w, cfg.norm_eps, false, tmp.data());
				x.swap(tmp);
			}
			size_t Nm = N;
			std::vector<float> cur;
			if (cfg.has_spatial_patch_merger) {
				const size_t mm = static_cast<size_t>(m) * m;
				const size_t mh = g.grid_h / m;
				const size_t mw = g.grid_w / m;
				Nm = gt * mh * mw;
				std::vector<float> gathered(Nm * mm * D);
				/* torch.unfold channel order: d * m^2 + (kh * m + kw). */
				for (size_t t = 0u; t < gt; t++)
					for (size_t bh = 0u; bh < mh; bh++)
						for (size_t bw = 0u; bw < mw; bw++) {
							float *dst = gathered.data() + ((t * mh + bh) * mw + bw) * mm * D;
							for (size_t kh = 0u; kh < m; kh++)
								for (size_t kw = 0u; kw < m; kw++) {
									const float *src = x.data() +
											   (t * seg_len + (bh * m + kh) * g.grid_w + bw * m + kw) * D;
									for (size_t d = 0u; d < D; d++)
										dst[d * mm + kh * m + kw] = src[d];
								}
						}
				cur.resize(Nm * D);
				gemm_nt(gathered.data(), Nm, mm * D, w_.pixtral_patch_merger_w, {}, D, cur.data());
			} else {
				cur = x;
			}
			if (w_.merger.in_dim != D) {
				set_err(err, "projector fc1 input width mismatch");
				return -EINVAL;
			}
			run_mlp_gelu(w_.merger, cur.data(), Nm, out.embeddings);
			out.grid_h = g.grid_h / m;
			out.grid_w = g.grid_w / m;
			break;
		}
		case VisionProjectorKind::SigLipAvgPoolRms: {
			uint32_t k = 1u;
			if (cfg.mm_tokens_per_image != 0u) {
				const uint32_t side_out = isqrt_u32(cfg.mm_tokens_per_image);
				if (side_out == 0u || g.grid_h % side_out != 0u || g.grid_w % side_out != 0u ||
				    g.grid_h / side_out != g.grid_w / side_out) {
					set_err(err, "patch grid incompatible with mm_tokens_per_image avg-pool");
					return -EINVAL;
				}
				k = g.grid_h / side_out;
			}
			const size_t oh = g.grid_h / k;
			const size_t ow = g.grid_w / k;
			const size_t Np = gt * oh * ow;
			std::vector<float> pooled(Np * D, 0.0f);
			const float inv_area = 1.0f / static_cast<float>(k * k);
			for (size_t t = 0u; t < gt; t++)
				for (size_t ph = 0u; ph < oh; ph++)
					for (size_t pw = 0u; pw < ow; pw++) {
						float *dst = pooled.data() + ((t * oh + ph) * ow + pw) * D;
						for (size_t kh = 0u; kh < k; kh++)
							for (size_t kw = 0u; kw < k; kw++) {
								const float *src = x.data() +
										   (t * seg_len + (ph * k + kh) * g.grid_w + pw * k + kw) * D;
								for (size_t d = 0u; d < D; d++)
									dst[d] += src[d];
							}
						for (size_t d = 0u; d < D; d++)
							dst[d] *= inv_area;
					}
			std::vector<float> normed(Np * D);
			rmsnorm_rows(pooled.data(), Np, D, w_.soft_emb_norm_w, cfg.norm_eps,
				     !cfg.soft_emb_norm_offset_applied, normed.data());
			out.embeddings.resize(Np * O);
			gemm_nt(normed.data(), Np, D, w_.input_proj_w, {}, O, out.embeddings.data());
			out.grid_h = static_cast<uint32_t>(oh);
			out.grid_w = static_cast<uint32_t>(ow);
			break;
		}
		case VisionProjectorKind::Mlp2LayerGelu:
			if (w_.merger.in_dim != D) {
				set_err(err, "projector fc1 input width mismatch");
				return -EINVAL;
			}
			run_mlp_gelu(w_.merger, x.data(), N, out.embeddings);
			out.grid_h = g.grid_h;
			out.grid_w = g.grid_w;
			break;
		}
		out.d_model  = static_cast<uint32_t>(O);
		out.n_tokens = static_cast<uint32_t>(out.embeddings.size() / O);
		return 0;
	}

private:
	/* fc1 -> exact GELU -> fc2 on [n, m.in_dim] rows. */
	static void run_mlp_gelu(const VisionMergerWeights &mw, const float *in, size_t n,
				 std::vector<float> &out)
	{
		std::vector<float> mid(n * mw.mid_dim);
		gemm_nt(in, n, mw.in_dim, mw.fc1_w, mw.fc1_b, mw.mid_dim, mid.data());
		for (float &v : mid)
			v = gelu_erf_f32(v);
		const size_t O = mw.fc2_w.size() / mw.mid_dim;
		out.resize(n * O);
		gemm_nt(mid.data(), n, mw.mid_dim, mw.fc2_w, mw.fc2_b, O, out.data());
	}

	/* x [N, D] in spatial-merge block order -> [N / m^2, out_hidden]. */
	void run_qwen_merger(const VisionMergerWeights &mw, const float *x, size_t N,
			     std::vector<float> &out) const
	{
		const VisionConfig &cfg = w_.cfg;
		const size_t D  = cfg.hidden_size;
		const size_t mm = static_cast<size_t>(cfg.spatial_merge_size) * cfg.spatial_merge_size;
		std::vector<float> normed(N * D);
		if (mw.postshuffle_norm)
			layernorm_rows(x, N / mm, mm * D, mw.norm_w, mw.norm_b, cfg.norm_eps, normed.data());
		else
			layernorm_rows(x, N, D, mw.norm_w, mw.norm_b, cfg.norm_eps, normed.data());
		run_mlp_gelu(mw, normed.data(), N / mm, out);
	}

	VisionMaterializedWeights w_;
	bool                      loaded_ = false;
};

} /* namespace */

std::unique_ptr<VisionBackend> create_cpu_vision_backend()
{
	return std::make_unique<CpuVisionBackend>();
}

} /* namespace cinder */
