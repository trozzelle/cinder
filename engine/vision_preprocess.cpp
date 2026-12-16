/*
 * Cinder: engine/vision_preprocess.cpp
 *
 * Pure C++20 ViT preprocessing (deterministic bicubic resize, per-family
 * geometry + patch packing) and 3D MRoPE helpers.
 */
#include "vision_preprocess.h"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <limits>

namespace cinder {

namespace {

int fail(std::string *err, const char *msg, int code = -EINVAL)
{
	if (err)
		*err = msg;
	return code;
}

uint32_t isqrt_u32(uint32_t n)
{
	uint32_t r = static_cast<uint32_t>(std::sqrt(static_cast<double>(n)));
	while (static_cast<uint64_t>(r) * r > n)
		--r;
	while (static_cast<uint64_t>(r + 1u) * (r + 1u) <= n)
		++r;
	return r;
}

/* Keys cubic convolution kernel, a = -0.75. */
inline double cubic_w(double x)
{
	constexpr double a = -0.75;
	x = std::fabs(x);
	if (x < 1.0)
		return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
	if (x < 2.0)
		return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
	return 0.0;
}

/* Triangle (bilinear / PIL BILINEAR) kernel. */
inline double triangle_w(double x)
{
	x = std::fabs(x);
	return x < 1.0 ? 1.0 - x : 0.0;
}

struct AxisTaps {
	std::vector<int32_t> first;  /* first source index per output */
	std::vector<uint32_t> count; /* tap count per output */
	std::vector<float>   w;      /* stride = max_taps */
	uint32_t             stride = 0u;
};

AxisTaps build_taps(uint32_t in, uint32_t out, bool bilinear)
{
	AxisTaps t;
	const double scale = static_cast<double>(in) / static_cast<double>(out);
	const double fscale = std::max(scale, 1.0);
	const double support = (bilinear ? 1.0 : 2.0) * fscale;
	t.stride = static_cast<uint32_t>(std::ceil(support)) * 2u + 2u;
	t.first.resize(out);
	t.count.resize(out);
	t.w.assign(static_cast<size_t>(out) * t.stride, 0.0f);
	for (uint32_t i = 0u; i < out; ++i) {
		const double center = (static_cast<double>(i) + 0.5) * scale;
		int64_t lo = static_cast<int64_t>(std::floor(center - support));
		int64_t hi = static_cast<int64_t>(std::ceil(center + support));
		lo = std::max<int64_t>(lo, 0);
		hi = std::min<int64_t>(hi, static_cast<int64_t>(in));
		if (hi <= lo) {
			lo = std::min<int64_t>(std::max<int64_t>(static_cast<int64_t>(center), 0), in - 1);
			hi = lo + 1;
		}
		const uint32_t n = static_cast<uint32_t>(std::min<int64_t>(hi - lo, t.stride));
		double sum = 0.0;
		double tmp[64];
		std::vector<double> big;
		double *wp = tmp;
		if (n > 64u) {
			big.resize(n);
			wp = big.data();
		}
		for (uint32_t j = 0u; j < n; ++j) {
			const double d = (static_cast<double>(lo + j) + 0.5 - center) / fscale;
			wp[j] = bilinear ? triangle_w(d) : cubic_w(d);
			sum += wp[j];
		}
		t.first[i] = static_cast<int32_t>(lo);
		t.count[i] = n;
		float *dst = &t.w[static_cast<size_t>(i) * t.stride];
		if (sum == 0.0) {
			dst[0] = 1.0f;
			t.count[i] = 1u;
			continue;
		}
		for (uint32_t j = 0u; j < n; ++j)
			dst[j] = static_cast<float>(wp[j] / sum);
	}
	return t;
}

/* Separable bicubic (or bilinear) RGB8 resize, output clamped and rounded to [0, 255]. */
void resize_rgb8(const uint8_t *src, uint32_t sw, uint32_t sh,
		 uint32_t dw, uint32_t dh, bool bilinear, std::vector<uint8_t> &dst)
{
	dst.resize(static_cast<size_t>(dw) * dh * 3u);
	if (sw == dw && sh == dh) {
		std::copy(src, src + dst.size(), dst.begin());
		return;
	}
	const AxisTaps tx = build_taps(sw, dw, bilinear);
	const AxisTaps ty = build_taps(sh, dh, bilinear);
	std::vector<float> mid(static_cast<size_t>(dw) * sh * 3u);
	for (uint32_t y = 0u; y < sh; ++y) {
		const uint8_t *row = src + static_cast<size_t>(y) * sw * 3u;
		float *mrow = &mid[static_cast<size_t>(y) * dw * 3u];
		for (uint32_t x = 0u; x < dw; ++x) {
			const float *w = &tx.w[static_cast<size_t>(x) * tx.stride];
			const uint8_t *p = row + static_cast<size_t>(tx.first[x]) * 3u;
			float r = 0.0f, g = 0.0f, b = 0.0f;
			for (uint32_t k = 0u; k < tx.count[x]; ++k) {
				r += w[k] * p[k * 3u + 0u];
				g += w[k] * p[k * 3u + 1u];
				b += w[k] * p[k * 3u + 2u];
			}
			mrow[x * 3u + 0u] = r;
			mrow[x * 3u + 1u] = g;
			mrow[x * 3u + 2u] = b;
		}
	}
	const size_t rowf = static_cast<size_t>(dw) * 3u;
	for (uint32_t y = 0u; y < dh; ++y) {
		const float *w = &ty.w[static_cast<size_t>(y) * ty.stride];
		const float *base = &mid[static_cast<size_t>(ty.first[y]) * rowf];
		uint8_t *orow = &dst[static_cast<size_t>(y) * rowf];
		for (size_t i = 0u; i < rowf; ++i) {
			float acc = 0.0f;
			for (uint32_t k = 0u; k < ty.count[y]; ++k)
				acc += w[k] * base[static_cast<size_t>(k) * rowf + i];
			acc = std::min(255.0f, std::max(0.0f, acc));
			orow[i] = static_cast<uint8_t>(std::lrintf(acc));
		}
	}
}

uint64_t round_to_factor(double v, uint32_t factor)
{
	const double q = std::nearbyint(v / static_cast<double>(factor));
	if (!std::isfinite(q) || q <= 0.0)
		return factor;
	const uint64_t max_q = std::numeric_limits<uint64_t>::max() / factor;
	if (q >= static_cast<double>(max_q))
		return max_q * factor;
	return static_cast<uint64_t>(q) * factor;
}

/*
 * Exact port of HF Llama4ImageProcessor's find_supported_resolutions() + get_best_fit():
 * chooses local tile grid (ratio_h, ratio_w) with 1 <= ratio_h * ratio_w <= max_tiles.
 */
constexpr uint32_t kLlama4MaxTilesCap = 64u;

void llama4_best_tile_grid(uint32_t src_h, uint32_t src_w, uint32_t tile_size, uint32_t max_tiles,
                           uint32_t &out_rh, uint32_t &out_rw)
{
	out_rh = 1u;
	out_rw = 1u;
	if (max_tiles <= 1u || tile_size == 0u || src_h == 0u || src_w == 0u)
		return;
	max_tiles = std::min<uint32_t>(max_tiles, kLlama4MaxTilesCap);

	struct Cand {
		uint32_t rh;
		uint32_t rw;
		double scale;
		uint64_t area;
	};
	std::vector<Cand> cands;
	for (uint32_t n = 1u; n <= max_tiles; ++n) {
		for (uint32_t rh = 1u; static_cast<uint64_t>(rh) * rh <= n; ++rh) {
			if (n % rh != 0u)
				continue;
			const uint32_t pairs[2][2] = {{rh, n / rh}, {n / rh, rh}};
			const uint32_t count = (rh * rh == n) ? 1u : 2u;
			for (uint32_t p = 0u; p < count; ++p) {
				const uint32_t r = pairs[p][0];
				const uint32_t c = pairs[p][1];
				const double th = static_cast<double>(r) * tile_size;
				const double tw = static_cast<double>(c) * tile_size;
				const double sc = std::min(tw / static_cast<double>(src_w),
				                           th / static_cast<double>(src_h));
				const uint64_t area =
					static_cast<uint64_t>(r) * c * tile_size * tile_size;
				cands.push_back({r, c, sc, area});
			}
		}
	}
	bool has_up = false;
	double best_sc = 0.0;
	for (const Cand &c : cands) {
		if (c.scale >= 1.0) {
			if (!has_up || c.scale < best_sc) {
				has_up = true;
				best_sc = c.scale;
			}
		} else if (!has_up && c.scale > best_sc) {
			best_sc = c.scale;
		}
	}
	uint64_t best_area = std::numeric_limits<uint64_t>::max();
	uint32_t best_rh = 1u;
	uint32_t best_rw = 1u;
	for (const Cand &c : cands) {
		if (std::fabs(c.scale - best_sc) <= 1e-9 * std::max(1.0, std::fabs(best_sc))) {
			if (c.area < best_area || (c.area == best_area && c.rh < best_rh)) {
				best_area = c.area;
				best_rh = c.rh;
				best_rw = c.rw;
			}
		}
	}
	out_rh = best_rh;
	out_rw = best_rw;
}

void llama4_max_res_no_distortion(uint32_t src_h, uint32_t src_w, uint32_t target_h,
                                  uint32_t target_w, uint32_t &out_h, uint32_t &out_w)
{
	const double sw = static_cast<double>(target_w) / static_cast<double>(src_w);
	const double sh = static_cast<double>(target_h) / static_cast<double>(src_h);
	if (sw < sh) {
		out_w = target_w;
		out_h = std::max<uint32_t>(
			1u, std::min<uint32_t>(static_cast<uint32_t>(
						       std::floor(static_cast<double>(src_h) * sw)),
		                               target_h));
	} else {
		out_h = target_h;
		out_w = std::max<uint32_t>(
			1u, std::min<uint32_t>(static_cast<uint32_t>(
						       std::floor(static_cast<double>(src_w) * sh)),
		                               target_w));
	}
}

} /* namespace */

int vision_compute_grid(const VisionConfig &cfg, uint32_t src_w, uint32_t src_h,
			VisionDetailLevel detail, VisionGridGeometry &out, std::string *err)
{
	out = VisionGridGeometry{};
	if (src_w == 0u || src_h == 0u)
		return fail(err, "empty image");
	if (cfg.patch_size == 0u || cfg.spatial_merge_size == 0u)
		return fail(err, "invalid vision config: patch_size/spatial_merge_size");

	const uint32_t P = cfg.patch_size;
	const uint32_t m = cfg.spatial_merge_size;
	const uint32_t factor = P * m;

	switch (cfg.arch) {
	case VisionArch::Qwen3Vl: {
		uint64_t min_px = cfg.min_pixels ? cfg.min_pixels : 65536ull;
		uint64_t max_px = cfg.max_pixels ? cfg.max_pixels : 16777216ull;
		if (detail == VisionDetailLevel::Low)
			max_px = std::min<uint64_t>(max_px, 262144ull);
		const double h = src_h, w = src_w;
		if (std::max(h, w) / std::min(h, w) > 200.0)
			return fail(err, "absolute aspect ratio must be smaller than 200");
		uint64_t hb = std::max<uint64_t>(factor, round_to_factor(h, factor));
		uint64_t wb = std::max<uint64_t>(factor, round_to_factor(w, factor));
		if (hb * wb > max_px) {
			const double beta = std::sqrt(h * w / static_cast<double>(max_px));
			hb = std::max<uint64_t>(factor, static_cast<uint64_t>(std::floor(h / beta / factor)) * factor);
			wb = std::max<uint64_t>(factor, static_cast<uint64_t>(std::floor(w / beta / factor)) * factor);
		} else if (hb * wb < min_px) {
			const double beta = std::sqrt(static_cast<double>(min_px) / (h * w));
			hb = static_cast<uint64_t>(std::ceil(h * beta / factor)) * factor;
			wb = static_cast<uint64_t>(std::ceil(w * beta / factor)) * factor;
		}
		if (hb > 0xffffffffull || wb > 0xffffffffull)
			return fail(err, "resized image too large");
		out.resized_h = static_cast<uint32_t>(hb);
		out.resized_w = static_cast<uint32_t>(wb);
		out.grid_t = 1u;
		out.grid_h = out.resized_h / P;
		out.grid_w = out.resized_w / P;
		out.merged_h = out.grid_h / m;
		out.merged_w = out.grid_w / m;
		out.n_visual_tokens = out.merged_h * out.merged_w;
		out.n_prompt_tokens = out.n_visual_tokens;
		break;
	}
	case VisionArch::Pixtral: {
		uint32_t max_side = cfg.image_size ? cfg.image_size : 1024u;
		if (detail == VisionDetailLevel::Low)
			max_side = std::min(max_side, 512u);
		max_side = std::max(factor, (max_side / factor) * factor);
		const uint32_t longest = std::max(src_w, src_h);
		double sw = src_w, sh = src_h;
		if (longest > max_side) {
			const double s = static_cast<double>(max_side) / longest;
			sw = std::max(1.0, std::floor(sw * s));
			sh = std::max(1.0, std::floor(sh * s));
		}
		auto up = [&](double v) {
			uint64_t r = static_cast<uint64_t>(std::ceil(v / factor)) * factor;
			return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(r, factor), max_side));
		};
		out.resized_w = up(sw);
		out.resized_h = up(sh);
		out.grid_t = 1u;
		out.grid_h = out.resized_h / P;
		out.grid_w = out.resized_w / P;
		out.merged_h = out.grid_h / m;
		out.merged_w = out.grid_w / m;
		out.n_visual_tokens = out.merged_h * out.merged_w;
		out.n_prompt_tokens = out.n_visual_tokens;
		if (cfg.image_break_token_id >= 0)
			out.n_prompt_tokens += (out.merged_h - 1u) + 1u;
		break;
	}
	case VisionArch::SigLip: {
		const uint32_t side = cfg.image_size ? cfg.image_size : 384u;
		if (side < P)
			return fail(err, "image_size smaller than patch_size");
		out.resized_w = out.resized_h = side;
		out.grid_t = 1u;
		out.grid_h = side / P;
		out.grid_w = side / P;
		if (cfg.projector_kind == VisionProjectorKind::SigLipAvgPoolRms) {
			out.n_visual_tokens = cfg.mm_tokens_per_image ? cfg.mm_tokens_per_image
								      : out.grid_h * out.grid_w;
			out.merged_h = out.merged_w = isqrt_u32(out.n_visual_tokens);
		} else {
			out.n_visual_tokens = out.grid_h * out.grid_w;
			out.merged_h = out.grid_h;
			out.merged_w = out.grid_w;
		}
		out.n_prompt_tokens = out.n_visual_tokens;
		break;
	}
	case VisionArch::Gemma4: {
		const uint32_t K = std::max<uint32_t>(
			cfg.pooling_kernel_size ? cfg.pooling_kernel_size : cfg.spatial_merge_size,
			1u);
		const uint64_t side_mult = static_cast<uint64_t>(K) * P;
		if (side_mult == 0u || side_mult > 0xffffffffull)
			return fail(err, "invalid Gemma 4 pooling_kernel_size * patch_size");
		uint32_t max_soft = cfg.default_output_length ? cfg.default_output_length : 280u;
		if (detail == VisionDetailLevel::Low)
			max_soft = std::min<uint32_t>(max_soft, 70u);
		else if (detail == VisionDetailLevel::High)
			max_soft = std::max<uint32_t>(max_soft, 1120u);
		const unsigned __int128 max_patches_128 =
			static_cast<unsigned __int128>(max_soft) * K * K;
		const unsigned __int128 max_side_128 =
			static_cast<unsigned __int128>(max_soft) * side_mult;
		if (max_patches_128 == 0u || max_patches_128 > 0xffffffffull ||
		    max_side_128 == 0u || max_side_128 > 0xffffffffull)
			return fail(err, "Gemma 4 patch budget overflow");
		const uint64_t max_patches = static_cast<uint64_t>(max_patches_128);
		const double total_px = static_cast<double>(src_h) * static_cast<double>(src_w);
		const double target_px = static_cast<double>(max_patches) * P * P;
		const double scale = std::sqrt(target_px / total_px);
		uint64_t th = static_cast<uint64_t>(std::floor(scale * static_cast<double>(src_h) /
		                                               static_cast<double>(side_mult))) *
		              side_mult;
		uint64_t tw = static_cast<uint64_t>(std::floor(scale * static_cast<double>(src_w) /
		                                               static_cast<double>(side_mult))) *
		              side_mult;
		const uint64_t max_side = static_cast<uint64_t>(max_side_128);
		if (th == 0u && tw == 0u)
			return fail(err, "Gemma 4 aspect-preserving resize collapsed to 0x0");
		if (th == 0u) {
			th = side_mult;
			const uint64_t ratio_w = std::max<uint64_t>(
				1u, static_cast<uint64_t>(std::floor(static_cast<double>(src_w) /
			                                             static_cast<double>(src_h))));
			tw = std::min<uint64_t>(ratio_w * side_mult, max_side);
		} else if (tw == 0u) {
			tw = side_mult;
			const uint64_t ratio_h = std::max<uint64_t>(
				1u, static_cast<uint64_t>(std::floor(static_cast<double>(src_h) /
			                                             static_cast<double>(src_w))));
			th = std::min<uint64_t>(ratio_h * side_mult, max_side);
		}
		const uint64_t gh_u64 = th / P;
		const uint64_t gw_u64 = tw / P;
		if (th > 0xffffffffull || tw > 0xffffffffull || gh_u64 == 0u || gw_u64 == 0u ||
		    gh_u64 > 0xffffffffull / gw_u64 || gh_u64 * gw_u64 > max_patches)
			return fail(err, "Gemma 4 resized dimensions exceed patch budget");
		out.resized_h = static_cast<uint32_t>(th);
		out.resized_w = static_cast<uint32_t>(tw);
		out.grid_t = 1u;
		out.grid_h = static_cast<uint32_t>(gh_u64);
		out.grid_w = static_cast<uint32_t>(gw_u64);
		out.merged_h = out.grid_h / K;
		out.merged_w = out.grid_w / K;
		const uint64_t n_vis_u64 = static_cast<uint64_t>(out.merged_h) * out.merged_w;
		if (n_vis_u64 == 0u || n_vis_u64 > 0xffffffffull)
			return fail(err, "Gemma 4 visual token count overflow");
		out.n_visual_tokens = static_cast<uint32_t>(n_vis_u64);
		out.n_prompt_tokens = out.n_visual_tokens;
		break;
	}
	case VisionArch::Llama4: {
		const uint32_t tile_size = cfg.image_size ? cfg.image_size : 336u;
		if (tile_size < P || (tile_size % P) != 0u || ((tile_size / P) % m) != 0u)
			return fail(err, "Llama 4 image_size must be divisible by patch_size * "
			                 "spatial_merge_size");
		uint32_t max_tiles = cfg.max_tiles ? cfg.max_tiles : 16u;
		if (detail == VisionDetailLevel::Low)
			max_tiles = std::min<uint32_t>(max_tiles, 4u);
		max_tiles = std::min<uint32_t>(max_tiles, kLlama4MaxTilesCap);
		uint32_t rh = 1u, rw = 1u;
		llama4_best_tile_grid(src_h, src_w, tile_size, max_tiles, rh, rw);
		const uint64_t n_local = static_cast<uint64_t>(rh) * rw;
		const uint64_t n_tiles = (n_local > 1u) ? (n_local + 1u) : 1u;
		const uint64_t tile_grid = tile_size / P;
		const uint64_t merged_side = tile_grid / m;
		const uint64_t tokens_per_tile = merged_side * merged_side;
		const uint64_t rh_px = static_cast<uint64_t>(rh) * tile_size;
		const uint64_t rw_px = static_cast<uint64_t>(rw) * tile_size;
		const uint64_t n_vis_u64 = n_tiles * tokens_per_tile;
		uint64_t n_prompt_u64 = 3u + tokens_per_tile;
		if (n_local > 1u)
			n_prompt_u64 += n_local * tokens_per_tile +
			                static_cast<uint64_t>(rh) * (rw - 1u) + rh;
		if (rh_px > 0xffffffffull || rw_px > 0xffffffffull || n_vis_u64 > 0xffffffffull ||
		    n_prompt_u64 > 0xffffffffull || tile_grid > 0xffffffffull ||
		    tile_grid * tile_grid > 0xffffffffull / n_tiles)
			return fail(err, "Llama 4 tile geometry overflow");
		out.resized_h = static_cast<uint32_t>(rh_px);
		out.resized_w = static_cast<uint32_t>(rw_px);
		out.tile_rows = rh;
		out.tile_cols = rw;
		out.grid_t = static_cast<uint32_t>(n_tiles);
		out.grid_h = static_cast<uint32_t>(tile_grid);
		out.grid_w = static_cast<uint32_t>(tile_grid);
		out.merged_h = static_cast<uint32_t>(merged_side);
		out.merged_w = static_cast<uint32_t>(merged_side);
		out.n_visual_tokens = static_cast<uint32_t>(n_vis_u64);
		out.n_prompt_tokens = static_cast<uint32_t>(n_prompt_u64);
		break;
	}
	default:
		return fail(err, "unsupported vision architecture");
	}
	if (out.grid_h == 0u || out.grid_w == 0u || out.merged_h == 0u || out.merged_w == 0u)
		return fail(err, "degenerate vision grid");
	const uint64_t frame_patches = static_cast<uint64_t>(out.grid_h) * out.grid_w;
	if (frame_patches == 0u ||
	    frame_patches > 0xffffffffull / std::max<uint32_t>(out.grid_t, 1u))
		return fail(err, "vision patch count overflow");
	out.n_patches = static_cast<uint32_t>(static_cast<uint64_t>(out.grid_t) * frame_patches);
	return 0;
}

int vision_preprocess_image(const VisionConfig &cfg, const DecodedImage &img,
			    VisionDetailLevel detail, PreprocessedImage &out, std::string *err)
{
	out = PreprocessedImage{};
	if (img.width == 0u || img.height == 0u ||
	    img.rgb.size() != static_cast<size_t>(img.width) * img.height * 3u)
		return fail(err, "malformed decoded image");
	if (cfg.in_channels != 3u)
		return fail(err, "vision preprocessing requires in_channels == 3");
	int rc = vision_compute_grid(cfg, img.width, img.height, detail, out.geom, err);
	if (rc != 0)
		return rc;

	const VisionGridGeometry &g = out.geom;
	const uint32_t P = cfg.patch_size;
	const uint32_t T = (cfg.arch == VisionArch::Qwen3Vl) ? cfg.temporal_patch_size : 1u;
	const unsigned __int128 pdim_128 = static_cast<unsigned __int128>(3u) * T * P * P;
	if (pdim_128 == 0u || pdim_128 > 0xffffffffull)
		return fail(err, "vision patch_dim overflow");
	out.patch_dim = static_cast<uint32_t>(pdim_128);
	if (static_cast<size_t>(g.n_patches) >
	    std::numeric_limits<size_t>::max() / static_cast<size_t>(out.patch_dim))
		return fail(err, "vision patch buffer size overflow");
	out.image_sha256 = img.sha256;

	out.patches.assign(static_cast<size_t>(g.n_patches) * out.patch_dim, 0.0f);

	if (cfg.arch == VisionArch::Llama4) {
		const uint32_t tile_size = g.grid_h * P;
		const uint32_t rh = g.tile_rows;
		const uint32_t rw = g.tile_cols;
		const uint32_t target_h = rh * tile_size;
		const uint32_t target_w = rw * tile_size;
		const uint32_t cap_h = std::min(std::max(img.height, tile_size), target_h);
		const uint32_t cap_w = std::min(std::max(img.width, tile_size), target_w);
		uint32_t fit_h = 1u, fit_w = 1u;
		llama4_max_res_no_distortion(img.height, img.width, cap_h, cap_w, fit_h, fit_w);

		std::vector<uint8_t> resized;
		resize_rgb8(img.rgb.data(), img.width, img.height, fit_w, fit_h,
		            cfg.use_bilinear_resize, resized);

		std::vector<uint8_t> canvas(static_cast<size_t>(target_h) * target_w * 3u, 0u);
		for (uint32_t y = 0u; y < fit_h; ++y) {
			std::copy_n(&resized[static_cast<size_t>(y) * fit_w * 3u],
			            static_cast<size_t>(fit_w) * 3u,
			            &canvas[static_cast<size_t>(y) * target_w * 3u]);
		}

		auto pack_tile_from = [&](const uint8_t *buf, uint32_t buf_w, uint32_t y0,
		                          uint32_t x0, size_t &patch_idx) {
			for (uint32_t r = 0u; r < g.grid_h; ++r) {
				for (uint32_t c = 0u; c < g.grid_w; ++c) {
					float *dst = &out.patches[patch_idx++ * out.patch_dim];
					for (int ch = 0; ch < 3; ++ch) {
						const float inv_std =
							(cfg.image_std[ch] != 0.0f)
								? (1.0f / cfg.image_std[ch])
								: 1.0f;
						for (uint32_t py = 0u; py < P; ++py) {
							for (uint32_t pxx = 0u; pxx < P; ++pxx) {
								const uint32_t y = y0 + r * P + py;
								const uint32_t x = x0 + c * P + pxx;
								const float v = static_cast<float>(
									buf[(static_cast<size_t>(
										     y) *
								                     buf_w +
								             x) * 3u +
								            ch]);
								*dst++ = (v / 255.0f -
								          cfg.image_mean[ch]) *
								         inv_std;
							}
						}
					}
				}
			}
		};

		size_t idx = 0u;
		for (uint32_t ty = 0u; ty < rh; ++ty)
			for (uint32_t tx = 0u; tx < rw; ++tx)
				pack_tile_from(canvas.data(), target_w, ty * tile_size,
				               tx * tile_size, idx);

		if (rh * rw > 1u) {
			std::vector<uint8_t> global_px;
			resize_rgb8(img.rgb.data(), img.width, img.height, tile_size, tile_size,
			            cfg.use_bilinear_resize, global_px);
			pack_tile_from(global_px.data(), tile_size, 0u, 0u, idx);
		}
		return 0;
	}

	std::vector<uint8_t> px;
	resize_rgb8(img.rgb.data(), img.width, img.height, g.resized_w, g.resized_h,
		   cfg.use_bilinear_resize, px);

	const bool gemma4_scale = (cfg.arch == VisionArch::Gemma4);
	auto norm = [&](uint32_t y, uint32_t x, int c) {
		const float v = static_cast<float>(px[(static_cast<size_t>(y) * g.resized_w + x) * 3u + c]);
		if (gemma4_scale)
			return 2.0f * (v / 255.0f - 0.5f);
		return (v / 255.0f - cfg.image_mean[c]) / (cfg.image_std[c] != 0.0f ? cfg.image_std[c] : 1.0f);
	};

	auto pack_patch = [&](float *dst, uint32_t prow, uint32_t pcol) {
		for (int c = 0; c < 3; ++c)
			for (uint32_t t = 0u; t < T; ++t)
				for (uint32_t py = 0u; py < P; ++py)
					for (uint32_t pxx = 0u; pxx < P; ++pxx)
						*dst++ = norm(prow * P + py, pcol * P + pxx, c);
	};

	size_t idx = 0u;
	if (cfg.arch == VisionArch::Qwen3Vl) {
		const uint32_t m = cfg.spatial_merge_size;
		for (uint32_t bh = 0u; bh < g.merged_h; ++bh)
			for (uint32_t bw = 0u; bw < g.merged_w; ++bw)
				for (uint32_t mh = 0u; mh < m; ++mh)
					for (uint32_t mw = 0u; mw < m; ++mw)
						pack_patch(&out.patches[idx++ * out.patch_dim],
							   bh * m + mh, bw * m + mw);
	} else {
		for (uint32_t r = 0u; r < g.grid_h; ++r)
			for (uint32_t c = 0u; c < g.grid_w; ++c)
				pack_patch(&out.patches[idx++ * out.patch_dim], r, c);
	}
	return 0;
}

void vision_compute_video_sha256(DecodedVideo &vid)
{
	const uint32_t n = static_cast<uint32_t>(vid.frames.size());
	const uint8_t hdr[4] = {
		static_cast<uint8_t>(n & 0xFFu),
		static_cast<uint8_t>((n >> 8) & 0xFFu),
		static_cast<uint8_t>((n >> 16) & 0xFFu),
		static_cast<uint8_t>((n >> 24) & 0xFFu),
	};
	CC_SHA256_CTX ctx;
	CC_SHA256_Init(&ctx);
	CC_SHA256_Update(&ctx, hdr, sizeof(hdr));
	for (const DecodedImage &f : vid.frames)
		CC_SHA256_Update(&ctx, f.sha256.data(), static_cast<CC_LONG>(f.sha256.size()));
	CC_SHA256_Final(vid.sha256.data(), &ctx);
}

std::vector<double> vision_plan_video_sample_times(double duration_sec, double source_fps,
                                                   uint32_t total_frames, double target_fps,
                                                   uint32_t min_frames, uint32_t max_frames)
{
	if (!std::isfinite(target_fps) || target_fps <= 0.0)
		target_fps = 1.0;
	target_fps = std::clamp(target_fps, 0.1, 30.0);
	max_frames = std::max<uint32_t>(max_frames, 1u);
	min_frames = std::clamp<uint32_t>(min_frames, 1u, max_frames);

	if (!std::isfinite(duration_sec) || duration_sec <= 0.0)
		return {0.0};

	const double desired_f = std::floor(duration_sec * target_fps);
	const uint32_t desired = (desired_f >= static_cast<double>(max_frames))
	                                 ? max_frames
	                                 : static_cast<uint32_t>(std::max(0.0, desired_f));
	uint32_t n = std::clamp<uint32_t>(desired, min_frames, max_frames);
	if (total_frames > 0u)
		n = std::min<uint32_t>(n, total_frames);
	if (n <= 1u)
		return {0.0};

	double end_t = duration_sec;
	if (std::isfinite(source_fps) && source_fps > 0.0) {
		const double margin = std::min(0.5 / source_fps, 0.5 * duration_sec);
		end_t = duration_sec - margin;
	}

	std::vector<double> out(n);
	for (uint32_t i = 0u; i < n; ++i)
		out[i] = end_t * static_cast<double>(i) / static_cast<double>(n - 1u);
	return out;
}

std::vector<double> vision_video_slice_timestamps(const std::vector<double> &frame_timestamps,
                                                  uint32_t temporal_patch_size)
{
	if (frame_timestamps.empty())
		return {};
	const uint32_t T = std::max<uint32_t>(temporal_patch_size, 1u);
	const size_t n = frame_timestamps.size();
	const size_t t_bar = ((n + T - 1u) / T) * T;
	const size_t grid_t = t_bar / T;
	std::vector<double> out(grid_t, 0.0);
	for (size_t gt = 0u; gt < grid_t; ++gt) {
		const double t0 = frame_timestamps[std::min<size_t>(gt * T, n - 1u)];
		const double t1 = frame_timestamps[std::min<size_t>(gt * T + T - 1u, n - 1u)];
		const double avg = 0.5 * (t0 + t1);
		out[gt] = (std::isfinite(avg) && avg > 0.0) ? avg : 0.0;
	}
	return out;
}

int vision_compute_video_grid(const VisionConfig &cfg, uint32_t n_frames, uint32_t src_w,
                              uint32_t src_h, VisionDetailLevel detail, VisionGridGeometry &out,
                              std::string *err)
{
	out = VisionGridGeometry{};
	if (cfg.arch != VisionArch::Qwen3Vl)
		return fail(err,
		            "native temporal video grid requires Qwen3-VL vision architecture");
	if (n_frames == 0u)
		return fail(err, "empty video");
	if (src_w == 0u || src_h == 0u)
		return fail(err, "empty video frame");
	if (cfg.patch_size == 0u || cfg.spatial_merge_size == 0u || cfg.temporal_patch_size == 0u)
		return fail(
			err,
			"invalid vision config: patch_size/spatial_merge_size/temporal_patch_size");

	const uint32_t P = cfg.patch_size;
	const uint32_t m = cfg.spatial_merge_size;
	const uint32_t T = cfg.temporal_patch_size;
	const uint64_t factor_u64 = static_cast<uint64_t>(P) * m;
	if (factor_u64 == 0u || factor_u64 > 0xffffffffull)
		return fail(err, "invalid vision config: patch_size * spatial_merge_size overflow");
	const uint32_t factor = static_cast<uint32_t>(factor_u64);
	const uint64_t t_bar =
		std::max<uint64_t>(T, ((static_cast<uint64_t>(n_frames) + T - 1u) / T) * T);
	const uint64_t grid_t_u64 = t_bar / T;
	if (grid_t_u64 == 0u || grid_t_u64 > 0xffffffffull)
		return fail(err, "invalid video temporal grid");

	double h = static_cast<double>(src_h);
	double w = static_cast<double>(src_w);
	if (std::max(h, w) / std::min(h, w) > 200.0)
		return fail(err, "absolute aspect ratio must be smaller than 200");
	if (h < factor || w < factor) {
		const double scale =
			std::max(static_cast<double>(factor) / h, static_cast<double>(factor) / w);
		h = std::floor(h * scale);
		w = std::floor(w * scale);
	}

	const uint64_t min_px = cfg.video_min_pixels ? cfg.video_min_pixels : 4096ull;
	const uint64_t max_px_total = cfg.video_max_pixels ? cfg.video_max_pixels : 25165824ull;
	const uint64_t max_video_tokens = (detail == VisionDetailLevel::Low) ? 256ull : 768ull;
	const __uint128_t frame_cap_128 =
		static_cast<__uint128_t>(max_video_tokens) * factor * factor;
	const uint64_t frame_cap = (frame_cap_128 > std::numeric_limits<uint64_t>::max())
	                                   ? std::numeric_limits<uint64_t>::max()
	                                   : static_cast<uint64_t>(frame_cap_128);
	const uint64_t five_pct = (min_px / 20ull) + ((min_px % 20ull) >= 10ull ? 1ull : 0ull);
	const uint64_t min_frame_px = (min_px > std::numeric_limits<uint64_t>::max() - five_pct)
	                                      ? std::numeric_limits<uint64_t>::max()
	                                      : (min_px + five_pct);
	const uint64_t pixels_per_frame = std::max<uint64_t>(
		std::min<uint64_t>(frame_cap, max_px_total / t_bar), min_frame_px);
	const __uint128_t effective_max_px_128 = static_cast<__uint128_t>(pixels_per_frame) * t_bar;
	const double effective_max_px_d = static_cast<double>(effective_max_px_128);

	uint64_t hb = std::max<uint64_t>(factor, round_to_factor(h, factor));
	uint64_t wb = std::max<uint64_t>(factor, round_to_factor(w, factor));
	const __uint128_t cur_vol_128 = static_cast<__uint128_t>(t_bar) * hb * wb;
	const uint64_t max_blocks = 0xffffffffull / factor;
	if (cur_vol_128 > effective_max_px_128) {
		const double beta =
			std::sqrt((static_cast<double>(t_bar) * h * w) / effective_max_px_d);
		if (!std::isfinite(beta) || beta <= 0.0)
			return fail(err, "resized video frame too large");
		const double qh = std::floor(h / beta / static_cast<double>(factor));
		const double qw = std::floor(w / beta / static_cast<double>(factor));
		if (!std::isfinite(qh) || !std::isfinite(qw) ||
		    qh > static_cast<double>(max_blocks) || qw > static_cast<double>(max_blocks))
			return fail(err, "resized video frame too large");
		hb = std::max<uint64_t>(factor, static_cast<uint64_t>(std::max(0.0, qh)) * factor);
		wb = std::max<uint64_t>(factor, static_cast<uint64_t>(std::max(0.0, qw)) * factor);
	} else if (cur_vol_128 < static_cast<__uint128_t>(min_px)) {
		const double beta = std::sqrt(static_cast<double>(min_px) /
		                              (static_cast<double>(t_bar) * h * w));
		if (!std::isfinite(beta) || beta <= 0.0)
			return fail(err, "resized video frame too large");
		const double qh = std::ceil(h * beta / static_cast<double>(factor));
		const double qw = std::ceil(w * beta / static_cast<double>(factor));
		if (!std::isfinite(qh) || !std::isfinite(qw) ||
		    qh > static_cast<double>(max_blocks) || qw > static_cast<double>(max_blocks))
			return fail(err, "resized video frame too large");
		hb = std::max<uint64_t>(factor, static_cast<uint64_t>(std::max(0.0, qh)) * factor);
		wb = std::max<uint64_t>(factor, static_cast<uint64_t>(std::max(0.0, qw)) * factor);
	}
	if (hb > 0xffffffffull || wb > 0xffffffffull)
		return fail(err, "resized video frame too large");

	out.resized_h = static_cast<uint32_t>(hb);
	out.resized_w = static_cast<uint32_t>(wb);
	out.grid_t = static_cast<uint32_t>(grid_t_u64);
	out.grid_h = out.resized_h / P;
	out.grid_w = out.resized_w / P;
	out.merged_h = out.grid_h / m;
	out.merged_w = out.grid_w / m;
	if (out.grid_h == 0u || out.grid_w == 0u || out.merged_h == 0u || out.merged_w == 0u)
		return fail(err, "degenerate video vision grid");

	const unsigned __int128 n_patches_128 =
		static_cast<unsigned __int128>(out.grid_t) * out.grid_h * out.grid_w;
	const unsigned __int128 n_vis_128 =
		static_cast<unsigned __int128>(out.grid_t) * out.merged_h * out.merged_w;
	if (n_patches_128 > 0xffffffffull || n_vis_128 > 0xffffffffull)
		return fail(err, "video patch grid overflow");
	out.n_patches = static_cast<uint32_t>(n_patches_128);
	out.n_visual_tokens = static_cast<uint32_t>(n_vis_128);
	out.n_prompt_tokens = out.n_visual_tokens;
	return 0;
}

int vision_preprocess_video(const VisionConfig &cfg, const DecodedVideo &video,
                            VisionDetailLevel detail, PreprocessedImage &out, std::string *err)
{
	out = PreprocessedImage{};
	if (video.frames.empty())
		return fail(err, "empty video");
	if (cfg.in_channels != 3u)
		return fail(err, "vision preprocessing requires in_channels == 3");

	const uint32_t src_w = video.frames[0].width;
	const uint32_t src_h = video.frames[0].height;
	if (src_w == 0u || src_h == 0u)
		return fail(err, "malformed video frame");
	const size_t expected_rgb = static_cast<size_t>(src_w) * src_h * 3u;
	for (const DecodedImage &f : video.frames) {
		if (f.width != src_w || f.height != src_h || f.rgb.size() != expected_rgb)
			return fail(
				err,
				"video frames must have uniform dimensions and valid RGB8 buffers");
	}

	const uint32_t n_frames = static_cast<uint32_t>(video.frames.size());
	int rc = vision_compute_video_grid(cfg, n_frames, src_w, src_h, detail, out.geom, err);
	if (rc != 0)
		return rc;

	const VisionGridGeometry &g = out.geom;
	const uint32_t P = cfg.patch_size;
	const uint32_t T = cfg.temporal_patch_size;
	const uint32_t m = cfg.spatial_merge_size;
	const unsigned __int128 pdim_128 = static_cast<unsigned __int128>(3u) * T * P * P;
	if (pdim_128 == 0u || pdim_128 > 0xffffffffull)
		return fail(err, "vision patch_dim overflow");
	out.patch_dim = static_cast<uint32_t>(pdim_128);
	if (static_cast<size_t>(g.n_patches) >
	    std::numeric_limits<size_t>::max() / static_cast<size_t>(out.patch_dim))
		return fail(err, "vision video patch buffer size overflow");
	out.image_sha256 = video.sha256;

	std::vector<std::vector<uint8_t>> resized(n_frames);
	for (uint32_t fi = 0u; fi < n_frames; ++fi) {
		resize_rgb8(video.frames[fi].rgb.data(), src_w, src_h, g.resized_w, g.resized_h,
		            cfg.use_bilinear_resize, resized[fi]);
	}

	out.patches.assign(static_cast<size_t>(g.n_patches) * out.patch_dim, 0.0f);

	auto pack_patch = [&](float *dst, uint32_t gt, uint32_t prow, uint32_t pcol) {
		for (int c = 0; c < 3; ++c) {
			const float mean = cfg.image_mean[c];
			const float stdv = cfg.image_std[c] != 0.0f ? cfg.image_std[c] : 1.0f;
			for (uint32_t t = 0u; t < T; ++t) {
				const uint32_t fi = std::min<uint32_t>(gt * T + t, n_frames - 1u);
				const uint8_t *fpx = resized[fi].data();
				for (uint32_t py = 0u; py < P; ++py) {
					const size_t row_off =
						static_cast<size_t>(prow * P + py) * g.resized_w;
					for (uint32_t pxx = 0u; pxx < P; ++pxx) {
						const float v = static_cast<float>(
							fpx[(row_off + pcol * P + pxx) * 3u + c]);
						*dst++ = (v / 255.0f - mean) / stdv;
					}
				}
			}
		}
	};

	size_t idx = 0u;
	for (uint32_t gt = 0u; gt < g.grid_t; ++gt)
		for (uint32_t bh = 0u; bh < g.merged_h; ++bh)
			for (uint32_t bw = 0u; bw < g.merged_w; ++bw)
				for (uint32_t mh = 0u; mh < m; ++mh)
					for (uint32_t mw = 0u; mw < m; ++mw)
						pack_patch(&out.patches[idx++ * out.patch_dim], gt,
						           bh * m + mh, bw * m + mw);
	return 0;
}

int vision_build_mrope_positions(uint32_t n_tokens, const std::vector<VisionImageSpan> &spans,
				 std::vector<int32_t> &out_pos_3d, int32_t &out_delta, std::string *err)
{
	out_pos_3d.assign(static_cast<size_t>(n_tokens) * 3u, 0);
	out_delta = 0;

	std::vector<const VisionImageSpan *> order;
	order.reserve(spans.size());
	for (const auto &s : spans)
		order.push_back(&s);
	std::stable_sort(order.begin(), order.end(),
			 [](const VisionImageSpan *a, const VisionImageSpan *b) {
				 return a->token_offset < b->token_offset;
			 });

	uint32_t cur = 0u;
	uint32_t pos = 0u;
	auto put = [&](uint32_t i, uint32_t t, uint32_t h, uint32_t w) {
		out_pos_3d[static_cast<size_t>(i) * 3u + 0u] = static_cast<int32_t>(t);
		out_pos_3d[static_cast<size_t>(i) * 3u + 1u] = static_cast<int32_t>(h);
		out_pos_3d[static_cast<size_t>(i) * 3u + 2u] = static_cast<int32_t>(w);
	};
	auto text_until = [&](uint32_t end) {
		for (; pos < end; ++pos, ++cur)
			put(pos, cur, cur, cur);
	};

	for (const VisionImageSpan *s : order) {
		const uint64_t count = static_cast<uint64_t>(s->grid_t) * s->grid_h * s->grid_w;
		if (count == 0u)
			return fail(err, "image span has empty grid");
		if (!s->explicit_token_offsets.empty() && s->explicit_token_offsets.size() != count)
			return fail(err, "image span explicit offsets do not match grid");
		if (s->token_offset < pos)
			return fail(err, "overlapping image spans");

		uint32_t first = s->token_offset;
		uint64_t last = static_cast<uint64_t>(s->token_offset) + count; /* exclusive */
		if (!s->explicit_token_offsets.empty()) {
			first = *std::min_element(s->explicit_token_offsets.begin(), s->explicit_token_offsets.end());
			last = static_cast<uint64_t>(*std::max_element(s->explicit_token_offsets.begin(),
								      s->explicit_token_offsets.end())) + 1u;
			if (first < pos)
				return fail(err, "overlapping image spans");
		}
		if (last > n_tokens)
			return fail(err, "image span exceeds prompt length");

		text_until(first);
		/* Non-visual tokens interior to the span (e.g. Pixtral breaks) share the span base. */
		for (uint32_t i = first; i < last; ++i)
			put(i, cur, cur, cur);

		uint32_t idx = 0u;
		for (uint32_t t = 0u; t < s->grid_t; ++t)
			for (uint32_t h = 0u; h < s->grid_h; ++h)
				for (uint32_t w = 0u; w < s->grid_w; ++w, ++idx) {
					const uint32_t at = s->explicit_token_offsets.empty()
								    ? s->token_offset + idx
								    : s->explicit_token_offsets[idx];
					put(at, cur + t, cur + h, cur + w);
				}
		cur += std::max(s->grid_t, std::max(s->grid_h, s->grid_w));
		pos = static_cast<uint32_t>(last);
	}
	text_until(n_tokens);
	out_delta = static_cast<int32_t>(cur) - static_cast<int32_t>(n_tokens);
	return 0;
}

void vision_build_mrope_axis_lut(const MropeParams &mrope, uint32_t rotary_dim,
				 std::vector<uint8_t> &out_lut)
{
	const uint32_t half_r = rotary_dim / 2u;
	out_lut.assign(half_r, 0u);
	const uint32_t s0 = mrope.section[0], s1 = mrope.section[1], s2 = mrope.section[2];
	if (mrope.interleaved) {
		for (uint32_t k = 0u; k < s1; ++k)
			if (1u + 3u * k < half_r)
				out_lut[1u + 3u * k] = 1u;
		for (uint32_t k = 0u; k < s2; ++k)
			if (2u + 3u * k < half_r)
				out_lut[2u + 3u * k] = 2u;
		return;
	}
	for (uint32_t i = 0u; i < half_r; ++i) {
		if (i < s0)
			out_lut[i] = 0u;
		else if (i < s0 + s1)
			out_lut[i] = 1u;
		else if (i < s0 + s1 + s2)
			out_lut[i] = 2u;
	}
}

} /* namespace cinder */
