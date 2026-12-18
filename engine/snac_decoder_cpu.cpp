/*
 * Cinder: engine/snac_decoder_cpu.cpp
 *
 * Pure FP32 CPU reference backend for SNAC 24 kHz neural audio codec decoding
 * (RVQ 3-level [4, 2, 1] -> WNConv1d stem -> 4x [Snake1d + WNConvTranspose1d +
 * NoiseBlock + 3x dilated depthwise ResidualUnit] -> Snake1d + WNConv1d + Tanh).
 * Supports both MLX (.layers., [O,K,I]/[I,K,O], weight_g/weight_v) and PyTorch
 * (no .layers., [O,I,K]/[I,O,K], parametrizations.weight.original{0,1}) safetensors.
 */
#include "snac_decoder_backend.h"

#include "ggml_dequant.h"
#include "hf_config.h"
#include "json.h"
#include "safetensors_hf.h"
#include "tts_backend.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <limits>
#include <random>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace cinder
{
namespace
{

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool path_exists(const std::string &p)
{
	struct stat st = {};
	return !p.empty() && ::stat(p.c_str(), &st) == 0;
}

bool is_dir_path(const std::string &p)
{
	struct stat st = {};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool is_reg_file(const std::string &p)
{
	struct stat st = {};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool has_snac_weights(const std::string &p)
{
	if (is_reg_file(p))
		return true;
	if (!is_dir_path(p))
		return false;
	if (is_reg_file(hf_join_path(p, "model.safetensors")))
		return true;
	DIR *d = ::opendir(p.c_str());
	if (!d)
		return false;
	bool found = false;
	struct dirent *ent = nullptr;
	while ((ent = ::readdir(d)) != nullptr) {
		std::string name(ent->d_name);
		if (name.size() > 12u &&
		    name.compare(name.size() - 12u, 12u, ".safetensors") == 0) {
			found = true;
			break;
		}
	}
	::closedir(d);
	return found;
}

std::string find_hf_snapshot_dir(const std::string &repo_cache_dir)
{
	const std::string snaps = hf_join_path(repo_cache_dir, "snapshots");
	DIR *d = ::opendir(snaps.c_str());
	if (!d)
		return {};
	std::string best;
	struct dirent *ent = nullptr;
	while ((ent = ::readdir(d)) != nullptr) {
		if (ent->d_name[0] == '.')
			continue;
		std::string cand = hf_join_path(snaps, ent->d_name);
		if (has_snac_weights(cand)) {
			best = std::move(cand);
			break;
		}
	}
	::closedir(d);
	return best;
}

int decode_raw_to_f32(const SafetensorsRawTensor &rt, std::vector<float> &out, std::string *err)
{
	uint64_t ne = 1u;
	for (uint64_t d : rt.shape) {
		if (__builtin_mul_overflow(ne, d, &ne)) {
			set_err(err, "SNAC tensor element count overflow on " + rt.raw_name);
			return -EINVAL;
		}
	}
	if (ne > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
		set_err(err, "SNAC tensor too large on " + rt.raw_name);
		return -EINVAL;
	}
	const size_t n = static_cast<size_t>(ne);
	out.resize(n);
	if (rt.dtype == PlaneDtype::F32) {
		if (rt.nbytes < n * sizeof(float)) {
			set_err(err, "SNAC F32 byte size mismatch on " + rt.raw_name);
			return -EINVAL;
		}
		std::memcpy(out.data(), rt.data, n * sizeof(float));
	} else if (rt.dtype == PlaneDtype::F16) {
		if (rt.nbytes < n * sizeof(uint16_t)) {
			set_err(err, "SNAC F16 byte size mismatch on " + rt.raw_name);
			return -EINVAL;
		}
		for (size_t i = 0u; i < n; ++i) {
			uint16_t bits = 0u;
			std::memcpy(&bits, rt.data + i * 2u, 2u);
			out[i] = f16_to_f32(bits);
		}
	} else if (rt.dtype == PlaneDtype::BF16) {
		if (rt.nbytes < n * sizeof(uint16_t)) {
			set_err(err, "SNAC BF16 byte size mismatch on " + rt.raw_name);
			return -EINVAL;
		}
		for (size_t i = 0u; i < n; ++i) {
			uint16_t bits = 0u;
			std::memcpy(&bits, rt.data + i * 2u, 2u);
			out[i] = bf16_to_f32(bits);
		}
	} else {
		set_err(err, "unsupported SNAC tensor dtype on " + rt.raw_name);
		return -ENOTSUP;
	}
	for (float v : out) {
		if (!std::isfinite(v)) {
			set_err(err, "non-finite value in SNAC tensor " + rt.raw_name);
			return -EINVAL;
		}
	}
	return 0;
}

const SafetensorsRawTensor *
find_tensor_any(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                std::initializer_list<std::string> names)
{
	for (const std::string &n : names) {
		auto it = raw.find(n);
		if (it != raw.end())
			return &it->second;
	}
	return nullptr;
}

int load_vec_any(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                 std::initializer_list<std::string> names, size_t expected_len,
                 std::vector<float> &out, std::string *err, const char *label)
{
	const SafetensorsRawTensor *rt = find_tensor_any(raw, names);
	if (!rt) {
		set_err(err, std::string("missing SNAC tensor: ") + label);
		return -ENOENT;
	}
	int rc = decode_raw_to_f32(*rt, out, err);
	if (rc != 0)
		return rc;
	if (out.size() != expected_len) {
		set_err(err, std::string("SNAC tensor ") + label + " length mismatch (got " +
		                     std::to_string(out.size()) + ", expected " +
		                     std::to_string(expected_len) + ")");
		return -EINVAL;
	}
	return 0;
}

/*
 * Normalize weight_norm (weight_g [D0,1,1], weight_v [D0, A, B]) -> [D0, A, B]
 * or direct .weight, transposing [D0, K, C] (MLX) into canonical [D0, C, K].
 */
int load_wn_conv_3d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                    const std::string &pfx_mlx, const std::string &pfx_pt, uint32_t d0,
                    uint32_t d_chan, uint32_t d_k, bool archive_is_mlx,
                    std::vector<float> &out_canon, std::string *err)
{
	const SafetensorsRawTensor *rt_g =
		find_tensor_any(raw, {pfx_mlx + ".weight_g", pfx_pt + ".weight_g",
	                              pfx_mlx + ".parametrizations.weight.original0",
	                              pfx_pt + ".parametrizations.weight.original0"});
	const SafetensorsRawTensor *rt_v =
		find_tensor_any(raw, {pfx_mlx + ".weight_v", pfx_pt + ".weight_v",
	                              pfx_mlx + ".parametrizations.weight.original1",
	                              pfx_pt + ".parametrizations.weight.original1"});
	const SafetensorsRawTensor *rt_w = nullptr;
	if (!rt_g || !rt_v) {
		rt_w = find_tensor_any(raw, {pfx_mlx + ".weight", pfx_pt + ".weight"});
		if (!rt_w) {
			set_err(err, "missing SNAC conv weights for " + pfx_mlx + " / " + pfx_pt);
			return -ENOENT;
		}
	}

	const SafetensorsRawTensor *shape_ref = rt_v ? rt_v : rt_w;
	if (shape_ref->shape.size() != 3u || shape_ref->shape[0] != d0) {
		set_err(err, "unexpected SNAC conv rank/d0 on " + shape_ref->raw_name);
		return -EINVAL;
	}

	bool is_mlx = false;
	if (shape_ref->shape[1] == d_k && shape_ref->shape[2] == d_chan) {
		if (d_k == d_chan)
			is_mlx = archive_is_mlx;
		else
			is_mlx = true;
	} else if (shape_ref->shape[1] == d_chan && shape_ref->shape[2] == d_k) {
		is_mlx = false;
	} else {
		set_err(err, "unexpected SNAC conv shape on " + shape_ref->raw_name);
		return -EINVAL;
	}

	std::vector<float> raw_w;
	if (rt_w) {
		int rc = decode_raw_to_f32(*rt_w, raw_w, err);
		if (rc != 0)
			return rc;
	} else {
		std::vector<float> g;
		std::vector<float> v;
		int rc = decode_raw_to_f32(*rt_g, g, err);
		if (rc != 0)
			return rc;
		rc = decode_raw_to_f32(*rt_v, v, err);
		if (rc != 0)
			return rc;
		if (g.size() != d0) {
			set_err(err, "SNAC weight_g size mismatch on " + rt_g->raw_name);
			return -EINVAL;
		}
		const size_t slice = static_cast<size_t>(d_chan) * d_k;
		if (v.size() != static_cast<size_t>(d0) * slice) {
			set_err(err, "SNAC weight_v size mismatch on " + rt_v->raw_name);
			return -EINVAL;
		}
		raw_w.resize(v.size());
		for (uint32_t o = 0u; o < d0; ++o) {
			const float *vp = v.data() + static_cast<size_t>(o) * slice;
			float *wp = raw_w.data() + static_cast<size_t>(o) * slice;
			double sq = 0.0;
			for (size_t i = 0u; i < slice; ++i)
				sq += static_cast<double>(vp[i]) * static_cast<double>(vp[i]);
			const double norm = std::sqrt(sq);
			const double scale =
				(norm > 1e-12) ? (static_cast<double>(g[o]) / norm) : 0.0;
			for (size_t i = 0u; i < slice; ++i)
				wp[i] = static_cast<float>(static_cast<double>(vp[i]) * scale);
		}
	}

	const size_t slice = static_cast<size_t>(d_chan) * d_k;
	out_canon.resize(static_cast<size_t>(d0) * slice);
	if (!is_mlx) {
		out_canon = std::move(raw_w);
	} else {
		/* [d0, k, chan] -> [d0, chan, k] */
		for (uint32_t o = 0u; o < d0; ++o) {
			const float *src = raw_w.data() + static_cast<size_t>(o) * slice;
			float *dst = out_canon.data() + static_cast<size_t>(o) * slice;
			for (uint32_t k = 0u; k < d_k; ++k) {
				for (uint32_t c = 0u; c < d_chan; ++c) {
					dst[static_cast<size_t>(c) * d_k + k] =
						src[static_cast<size_t>(k) * d_chan + c];
				}
			}
		}
	}
	return 0;
}

int load_snac_conv1d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                     const std::string &pfx_mlx, const std::string &pfx_pt, uint32_t out_c,
                     uint32_t in_c, uint32_t k, uint32_t stride, uint32_t dilation, uint32_t groups,
                     bool has_bias, bool archive_is_mlx, TtsConv1dF32 &dst, std::string *err)
{
	dst = TtsConv1dF32{};
	dst.out_channels = out_c;
	dst.in_channels = in_c / groups;
	dst.kernel_size = k;
	dst.stride = stride;
	dst.dilation = dilation;
	dst.groups = groups;
	int rc = load_wn_conv_3d(raw, pfx_mlx, pfx_pt, out_c, dst.in_channels, k, archive_is_mlx,
	                         dst.weight, err);
	if (rc != 0)
		return rc;
	if (has_bias) {
		rc = load_vec_any(raw, {pfx_mlx + ".bias", pfx_pt + ".bias"}, out_c, dst.bias, err,
		                  pfx_mlx.c_str());
		if (rc != 0)
			return rc;
	}
	return 0;
}

int load_snac_conv_t1d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                       const std::string &pfx_mlx, const std::string &pfx_pt, uint32_t in_c,
                       uint32_t out_c, uint32_t k, uint32_t stride, bool archive_is_mlx,
                       TtsConvTranspose1dF32 &dst, std::string *err)
{
	dst = TtsConvTranspose1dF32{};
	dst.in_channels = in_c;
	dst.out_channels = out_c;
	dst.kernel_size = k;
	dst.stride = stride;
	int rc = load_wn_conv_3d(raw, pfx_mlx, pfx_pt, in_c, out_c, k, archive_is_mlx, dst.weight,
	                         err);
	if (rc != 0)
		return rc;
	return load_vec_any(raw, {pfx_mlx + ".bias", pfx_pt + ".bias"}, out_c, dst.bias, err,
	                    pfx_mlx.c_str());
}

/* Symmetric-padded Conv1d: [C_in, T] -> [C_out, T_out] */
void run_conv1d_pad(const TtsConv1dF32 &c, const float *in, uint32_t t_in, uint32_t pad,
                    std::vector<float> &out, uint32_t &t_out)
{
	const uint32_t k_eff = (c.kernel_size - 1u) * c.dilation + 1u;
	t_out = (t_in + 2u * pad - k_eff) / c.stride + 1u;
	out.assign(static_cast<size_t>(c.out_channels) * t_out, 0.0f);

	const uint32_t out_per_group = c.out_channels / c.groups;
	const bool has_bias = (c.bias.size() == c.out_channels);

	for (uint32_t oc = 0u; oc < c.out_channels; ++oc) {
		const uint32_t g = oc / out_per_group;
		const uint32_t ic_base = g * c.in_channels;
		const float bias = has_bias ? c.bias[oc] : 0.0f;
		const float *w_oc =
			c.weight.data() + static_cast<size_t>(oc) * c.in_channels * c.kernel_size;
		float *y = out.data() + static_cast<size_t>(oc) * t_out;

		for (uint32_t to = 0u; to < t_out; ++to) {
			double acc = static_cast<double>(bias);
			const int64_t t_start =
				static_cast<int64_t>(to * c.stride) - static_cast<int64_t>(pad);
			for (uint32_t ic = 0u; ic < c.in_channels; ++ic) {
				const float *x = in + static_cast<size_t>(ic_base + ic) * t_in;
				const float *wk = w_oc + static_cast<size_t>(ic) * c.kernel_size;
				for (uint32_t k = 0u; k < c.kernel_size; ++k) {
					const int64_t ti =
						t_start + static_cast<int64_t>(k * c.dilation);
					if (ti >= 0 && ti < static_cast<int64_t>(t_in))
						acc += static_cast<double>(x[ti]) *
						       static_cast<double>(wk[k]);
				}
			}
			y[to] = static_cast<float>(acc);
		}
	}
}

/* ConvTranspose1d with pad = stride/2, k = 2*stride -> T_out = T_in * stride */
void run_conv_t1d_pad(const TtsConvTranspose1dF32 &c, const float *in, uint32_t t_in, uint32_t pad,
                      std::vector<float> &out, uint32_t &t_out)
{
	t_out = (t_in - 1u) * c.stride - 2u * pad + c.kernel_size;
	out.assign(static_cast<size_t>(c.out_channels) * t_out, 0.0f);
	const bool has_bias = (c.bias.size() == c.out_channels);

	if (has_bias) {
		for (uint32_t oc = 0u; oc < c.out_channels; ++oc) {
			float *y = out.data() + static_cast<size_t>(oc) * t_out;
			std::fill(y, y + t_out, c.bias[oc]);
		}
	}

	for (uint32_t ic = 0u; ic < c.in_channels; ++ic) {
		const float *x = in + static_cast<size_t>(ic) * t_in;
		const float *w_ic =
			c.weight.data() + static_cast<size_t>(ic) * c.out_channels * c.kernel_size;
		for (uint32_t ti = 0u; ti < t_in; ++ti) {
			const float xv = x[ti];
			if (xv == 0.0f)
				continue;
			const int64_t base_to =
				static_cast<int64_t>(ti * c.stride) - static_cast<int64_t>(pad);
			for (uint32_t oc = 0u; oc < c.out_channels; ++oc) {
				const float *wk = w_ic + static_cast<size_t>(oc) * c.kernel_size;
				float *y = out.data() + static_cast<size_t>(oc) * t_out;
				for (uint32_t k = 0u; k < c.kernel_size; ++k) {
					const int64_t to = base_to + static_cast<int64_t>(k);
					if (to >= 0 && to < static_cast<int64_t>(t_out))
						y[to] += xv * wk[k];
				}
			}
		}
	}
}

void run_snake1d(const std::vector<float> &alpha, uint32_t channels, uint32_t t_len,
                 std::vector<float> &x)
{
	for (uint32_t c = 0u; c < channels; ++c) {
		const double a = static_cast<double>(alpha[c]);
		const double inv_a = 1.0 / (a + 1e-9);
		float *row = x.data() + static_cast<size_t>(c) * t_len;
		for (uint32_t t = 0u; t < t_len; ++t) {
			const double xv = static_cast<double>(row[t]);
			const double s = std::sin(a * xv);
			row[t] = static_cast<float>(xv + s * s * inv_a);
		}
	}
}

struct SnacResUnitWeights {
	std::vector<float> act1_alpha;
	TtsConv1dF32 conv1; /* depthwise k=7, dilation d */
	std::vector<float> act2_alpha;
	TtsConv1dF32 conv2; /* pointwise k=1 */
	uint32_t dilation = 1u;
};

struct SnacDecoderBlockWeights {
	std::vector<float> snake_alpha;
	TtsConvTranspose1dF32 conv_t;
	TtsConv1dF32 noise_linear;
	SnacResUnitWeights res[3];
	uint32_t stride = 1u;
	uint32_t in_channels = 0u;
	uint32_t out_channels = 0u;
};

class CpuSnacDecoderBackend final : public SnacDecoderBackend
{
public:
	const char *name() const override
	{
		return "cpu";
	}
	bool is_ready() const override
	{
		return ready_;
	}
	size_t memory_bytes() const override
	{
		if (!ready_)
			return 0u;
		size_t n = stem_conv0_.weight.size() + stem_conv0_.bias.size() +
		           stem_conv1_.weight.size() + stem_conv1_.bias.size() +
		           head_alpha_.size() + head_conv_.weight.size() + head_conv_.bias.size();
		for (size_t q = 0u; q < 3u; ++q) {
			n += codebooks_[q].size() + out_proj_[q].weight.size() +
			     out_proj_[q].bias.size();
		}
		for (const auto &b : blocks_) {
			n += b.snake_alpha.size() + b.conv_t.weight.size() + b.conv_t.bias.size() +
			     b.noise_linear.weight.size() + b.noise_linear.bias.size();
			for (int u = 0; u < 3; ++u) {
				n += b.res[u].act1_alpha.size() + b.res[u].conv1.weight.size() +
				     b.res[u].conv1.bias.size() + b.res[u].act2_alpha.size() +
				     b.res[u].conv2.weight.size() + b.res[u].conv2.bias.size();
			}
		}
		return n * sizeof(float);
	}
	void unload() override
	{
		ready_ = false;
		cfg_ = SnacConfig{};
		for (size_t q = 0u; q < 3u; ++q) {
			codebooks_[q].clear();
			out_proj_[q] = TtsConv1dF32{};
		}
		stem_conv0_ = TtsConv1dF32{};
		stem_conv1_ = TtsConv1dF32{};
		for (auto &b : blocks_)
			b = SnacDecoderBlockWeights{};
		head_alpha_.clear();
		head_conv_ = TtsConv1dF32{};
	}
	const SnacConfig &config() const override
	{
		return cfg_;
	}
	uint32_t output_sample_rate() const override
	{
		return cfg_.sampling_rate;
	}
	uint32_t samples_per_frame() const override
	{
		return cfg_.samples_per_frame();
	}

	int init(const std::string &model_path, std::string *err) override
	{
		ready_ = false;
		cfg_ = SnacConfig{};

		std::string dir_for_cfg;
		if (is_dir_path(model_path))
			dir_for_cfg = model_path;
		else
			dir_for_cfg = hf_parent_dir(model_path);

		std::string cfg_raw;
		if (!dir_for_cfg.empty() &&
		    hf_read_file_string(hf_join_path(dir_for_cfg, "config.json"), cfg_raw)) {
			JsonValue cj;
			if (json_parse(cfg_raw, cj, err) != 0 || !cj.is_object()) {
				if (err && err->empty())
					set_err(err, "invalid SNAC config.json");
				return -EINVAL;
			}
			auto u32 = [&](const char *k, uint32_t &dst) {
				if (const JsonValue *v = cj.find(k);
				    v && v->is_number() && v->as_int(0) > 0)
					dst = static_cast<uint32_t>(v->as_int(0));
			};
			u32("sampling_rate", cfg_.sampling_rate);
			u32("encoder_dim", cfg_.encoder_dim);
			u32("decoder_dim", cfg_.decoder_dim);
			u32("codebook_size", cfg_.codebook_size);
			u32("codebook_dim", cfg_.codebook_dim);
			u32("latent_dim", cfg_.latent_dim_override);
			if (const JsonValue *nv = cj.find("noise"); nv && nv->is_bool())
				cfg_.noise = nv->as_bool();
			if (const JsonValue *dv = cj.find("depthwise"); dv && dv->is_bool())
				cfg_.depthwise = dv->as_bool();
			if (const JsonValue *dr = cj.find("decoder_rates");
			    dr && dr->is_array() && dr->as_array().size() == 4u) {
				for (size_t i = 0u; i < 4u; ++i) {
					if (dr->as_array()[i].is_number() &&
					    dr->as_array()[i].as_int(0) > 0) {
						cfg_.decoder_rates[i] = static_cast<uint32_t>(
							dr->as_array()[i].as_int(0));
					}
				}
			}
			if (const JsonValue *vq = cj.find("vq_strides");
			    vq && vq->is_array() && vq->as_array().size() == 3u) {
				for (size_t i = 0u; i < 3u; ++i) {
					if (vq->as_array()[i].is_number() &&
					    vq->as_array()[i].as_int(0) > 0) {
						cfg_.vq_strides[i] = static_cast<uint32_t>(
							vq->as_array()[i].as_int(0));
					}
				}
			}
		}

		if (!cfg_.valid()) {
			set_err(err, "invalid SNAC 24 kHz configuration");
			return -EINVAL;
		}

		SafetensorsHfArchive archive;
		int rc = archive.open_weights_only(model_path, err);
		if (rc != 0)
			return rc;
		const auto &raw = archive.raw_tensors();

		const uint32_t L = cfg_.latent_dim();
		const uint32_t D = cfg_.decoder_dim;
		const uint32_t cb_size = cfg_.codebook_size;
		const uint32_t cb_dim = cfg_.codebook_dim;

		/* Detect MLX [O, K, I] vs PyTorch [O, I, K] axis layout from unambiguous stem tensors. */
		bool archive_is_mlx = (raw.find("decoder.model.layers.0.weight_v") != raw.end() ||
		                       raw.find("decoder.model.layers.0.weight") != raw.end());
		if (const SafetensorsRawTensor *stem0 = find_tensor_any(
			    raw, {"decoder.model.layers.0.weight_v", "decoder.model.0.weight_v",
		                  "decoder.model.layers.0.parametrizations.weight.original1",
		                  "decoder.model.0.parametrizations.weight.original1",
		                  "decoder.model.layers.0.weight", "decoder.model.0.weight"});
		    stem0 && stem0->shape.size() == 3u) {
			if (stem0->shape[1] == 7u && stem0->shape[2] == 1u)
				archive_is_mlx = true;
			else if (stem0->shape[1] == 1u && stem0->shape[2] == 7u)
				archive_is_mlx = false;
		}

		for (uint32_t q = 0u; q < 3u; ++q) {
			const std::string qp = "quantizer.quantizers." + std::to_string(q);
			rc = load_vec_any(raw, {qp + ".codebook.weight"},
			                  static_cast<size_t>(cb_size) * cb_dim, codebooks_[q], err,
			                  (qp + ".codebook.weight").c_str());
			if (rc != 0)
				return rc;
			rc = load_snac_conv1d(raw, qp + ".out_proj", qp + ".out_proj", L, cb_dim,
			                      1u, 1u, 1u, 1u, true, archive_is_mlx, out_proj_[q],
			                      err);
			if (rc != 0)
				return rc;
		}

		/* Decoder stem: layers 0 (dw k=7) and 1 (pw k=1) */
		const uint32_t stem_groups = cfg_.depthwise ? L : 1u;
		rc = load_snac_conv1d(raw, "decoder.model.layers.0", "decoder.model.0", L, L, 7u,
		                      1u, 1u, stem_groups, true, archive_is_mlx, stem_conv0_, err);
		if (rc != 0)
			return rc;
		rc = load_snac_conv1d(raw, "decoder.model.layers.1", "decoder.model.1", D, L, 1u,
		                      1u, 1u, 1u, true, archive_is_mlx, stem_conv1_, err);
		if (rc != 0)
			return rc;

		/* 4 Decoder blocks: layers 2..5 */
		constexpr uint32_t kDilations[3] = {1u, 3u, 9u};
		for (uint32_t b = 0u; b < 4u; ++b) {
			SnacDecoderBlockWeights &blk = blocks_[b];
			const uint32_t idx = 2u + b;
			const uint32_t c_in = D >> b;
			const uint32_t c_out = c_in >> 1u;
			const uint32_t stride = cfg_.decoder_rates[b];
			blk.stride = stride;
			blk.in_channels = c_in;
			blk.out_channels = c_out;

			const std::string bm =
				"decoder.model.layers." + std::to_string(idx) + ".block.layers.";
			const std::string bp = "decoder.model." + std::to_string(idx) + ".block.";

			rc = load_vec_any(raw, {bm + "0.alpha", bp + "0.alpha"}, c_in,
			                  blk.snake_alpha, err, (bm + "0.alpha").c_str());
			if (rc != 0)
				return rc;
			rc = load_snac_conv_t1d(raw, bm + "1", bp + "1", c_in, c_out, 2u * stride,
			                        stride, archive_is_mlx, blk.conv_t, err);
			if (rc != 0)
				return rc;
			if (cfg_.noise) {
				rc = load_snac_conv1d(raw, bm + "2.linear", bp + "2.linear", c_out,
				                      c_out, 1u, 1u, 1u, 1u, false, archive_is_mlx,
				                      blk.noise_linear, err);
				if (rc != 0)
					return rc;
			}
			const uint32_t res_base = cfg_.noise ? 3u : 2u;
			for (uint32_t r = 0u; r < 3u; ++r) {
				const uint32_t r_idx = res_base + r;
				const std::string rm =
					bm + std::to_string(r_idx) + ".block.layers.";
				const std::string rp = bp + std::to_string(r_idx) + ".block.";
				SnacResUnitWeights &ru = blk.res[r];
				ru.dilation = kDilations[r];
				rc = load_vec_any(raw, {rm + "0.alpha", rp + "0.alpha"}, c_out,
				                  ru.act1_alpha, err, (rm + "0.alpha").c_str());
				if (rc != 0)
					return rc;
				rc = load_snac_conv1d(raw, rm + "1", rp + "1", c_out, c_out, 7u, 1u,
				                      ru.dilation, cfg_.depthwise ? c_out : 1u,
				                      true, archive_is_mlx, ru.conv1, err);
				if (rc != 0)
					return rc;
				rc = load_vec_any(raw, {rm + "2.alpha", rp + "2.alpha"}, c_out,
				                  ru.act2_alpha, err, (rm + "2.alpha").c_str());
				if (rc != 0)
					return rc;
				rc = load_snac_conv1d(raw, rm + "3", rp + "3", c_out, c_out, 1u, 1u,
				                      1u, 1u, true, archive_is_mlx, ru.conv2, err);
				if (rc != 0)
					return rc;
			}
		}

		/* Head: layers 6 (Snake1d) and 7 (Conv1d k=7 -> 1) */
		const uint32_t c_final = D >> 4u;
		rc = load_vec_any(raw, {"decoder.model.layers.6.alpha", "decoder.model.6.alpha"},
		                  c_final, head_alpha_, err, "decoder.model.layers.6.alpha");
		if (rc != 0)
			return rc;
		rc = load_snac_conv1d(raw, "decoder.model.layers.7", "decoder.model.7", 1u, c_final,
		                      7u, 1u, 1u, 1u, true, archive_is_mlx, head_conv_, err);
		if (rc != 0)
			return rc;

		ready_ = true;
		return 0;
	}

	int decode_frames(const int32_t *frames_7, uint32_t n_frames,
	                  std::vector<float> &out_pcm_24k, bool zero_noise, uint64_t noise_seed,
	                  std::string *err) override
	{
		out_pcm_24k.clear();
		if (!ready_) {
			set_err(err, "CpuSnacDecoderBackend is not initialized");
			return -EINVAL;
		}
		if (!frames_7 || n_frames == 0u) {
			set_err(err, "SNAC decode requires non-null frames and n_frames > 0");
			return -EINVAL;
		}
		const uint32_t cb_size = cfg_.codebook_size;
		for (uint32_t i = 0u; i < n_frames * 7u; ++i) {
			if (frames_7[i] < 0 || static_cast<uint32_t>(frames_7[i]) >= cb_size) {
				set_err(err, "SNAC code index out of range: " +
				                     std::to_string(frames_7[i]));
				return -EINVAL;
			}
		}

		const uint32_t L = cfg_.latent_dim();
		const uint32_t cb_dim = cfg_.codebook_dim;
		const uint32_t t_vq = n_frames * cfg_.vq_strides[0]; /* 4 * n_frames */
		std::vector<float> x(static_cast<size_t>(L) * t_vq, 0.0f);

		auto accum_level = [&](uint32_t q, const std::vector<int32_t> &codes,
		                       uint32_t repeat) {
			const uint32_t t_q = static_cast<uint32_t>(codes.size());
			std::vector<float> emb(static_cast<size_t>(cb_dim) * t_q, 0.0f);
			for (uint32_t t = 0u; t < t_q; ++t) {
				const float *src = codebooks_[q].data() +
				                   static_cast<size_t>(codes[t]) * cb_dim;
				for (uint32_t c = 0u; c < cb_dim; ++c)
					emb[static_cast<size_t>(c) * t_q + t] = src[c];
			}
			std::vector<float> proj;
			uint32_t t_proj = 0u;
			run_conv1d_pad(out_proj_[q], emb.data(), t_q, 0u, proj, t_proj);
			for (uint32_t ch = 0u; ch < L; ++ch) {
				const float *p_row = proj.data() + static_cast<size_t>(ch) * t_proj;
				float *dst = x.data() + static_cast<size_t>(ch) * t_vq;
				for (uint32_t t = 0u; t < t_proj; ++t) {
					const float v = p_row[t];
					for (uint32_t r = 0u; r < repeat; ++r)
						dst[t * repeat + r] += v;
				}
			}
		};

		/* Orpheus 7-token slot order -> SNAC 3 levels [1, 2, 4] */
		std::vector<int32_t> lvl0(n_frames);
		std::vector<int32_t> lvl1(n_frames * 2u);
		std::vector<int32_t> lvl2(n_frames * 4u);
		for (uint32_t f = 0u; f < n_frames; ++f) {
			const int32_t *fr = frames_7 + static_cast<size_t>(f) * 7u;
			lvl0[f] = fr[0];
			lvl1[f * 2u + 0u] = fr[1];
			lvl1[f * 2u + 1u] = fr[4];
			lvl2[f * 4u + 0u] = fr[2];
			lvl2[f * 4u + 1u] = fr[3];
			lvl2[f * 4u + 2u] = fr[5];
			lvl2[f * 4u + 3u] = fr[6];
		}
		accum_level(0u, lvl0, cfg_.vq_strides[0]);
		accum_level(1u, lvl1, cfg_.vq_strides[1]);
		accum_level(2u, lvl2, cfg_.vq_strides[2]);

		uint32_t t_cur = t_vq;
		std::vector<float> tmp;
		uint32_t t_next = 0u;
		run_conv1d_pad(stem_conv0_, x.data(), t_cur, 3u, tmp, t_next);
		x = std::move(tmp);
		t_cur = t_next;
		run_conv1d_pad(stem_conv1_, x.data(), t_cur, 0u, tmp, t_next);
		x = std::move(tmp);
		t_cur = t_next;

		std::seed_seq seq{0x534e4143u, static_cast<uint32_t>(noise_seed),
		                  static_cast<uint32_t>(noise_seed >> 32u)};
		std::mt19937 rng(seq);
		std::normal_distribution<float> norm_dist(0.0f, 1.0f);

		for (uint32_t b = 0u; b < 4u; ++b) {
			const SnacDecoderBlockWeights &blk = blocks_[b];
			run_snake1d(blk.snake_alpha, blk.in_channels, t_cur, x);
			run_conv_t1d_pad(blk.conv_t, x.data(), t_cur, blk.stride / 2u, tmp, t_next);
			x = std::move(tmp);
			t_cur = t_next;

			if (cfg_.noise && !zero_noise) {
				std::vector<float> n_scale;
				uint32_t t_ns = 0u;
				run_conv1d_pad(blk.noise_linear, x.data(), t_cur, 0u, n_scale,
				               t_ns);
				std::vector<float> eps(t_cur);
				for (uint32_t t = 0u; t < t_cur; ++t)
					eps[t] = norm_dist(rng);
				for (uint32_t c = 0u; c < blk.out_channels; ++c) {
					float *xr = x.data() + static_cast<size_t>(c) * t_cur;
					const float *nr =
						n_scale.data() + static_cast<size_t>(c) * t_cur;
					for (uint32_t t = 0u; t < t_cur; ++t)
						xr[t] += eps[t] * nr[t];
				}
			}

			for (uint32_t r = 0u; r < 3u; ++r) {
				const SnacResUnitWeights &ru = blk.res[r];
				std::vector<float> h = x;
				run_snake1d(ru.act1_alpha, blk.out_channels, t_cur, h);
				run_conv1d_pad(ru.conv1, h.data(), t_cur, 3u * ru.dilation, tmp,
				               t_next);
				h = std::move(tmp);
				run_snake1d(ru.act2_alpha, blk.out_channels, t_cur, h);
				run_conv1d_pad(ru.conv2, h.data(), t_cur, 0u, tmp, t_next);
				for (size_t i = 0u; i < x.size(); ++i)
					x[i] += tmp[i];
			}
		}

		run_snake1d(head_alpha_, cfg_.decoder_dim >> 4u, t_cur, x);
		run_conv1d_pad(head_conv_, x.data(), t_cur, 3u, tmp, t_next);
		out_pcm_24k.resize(t_next);
		for (uint32_t t = 0u; t < t_next; ++t)
			out_pcm_24k[t] = std::tanh(tmp[t]);
		return 0;
	}

private:
	bool ready_ = false;
	SnacConfig cfg_;
	std::array<std::vector<float>, 3> codebooks_;
	std::array<TtsConv1dF32, 3> out_proj_;
	TtsConv1dF32 stem_conv0_;
	TtsConv1dF32 stem_conv1_;
	std::array<SnacDecoderBlockWeights, 4> blocks_;
	std::vector<float> head_alpha_;
	TtsConv1dF32 head_conv_;
};

} /* namespace */

int snac_resolve_model_path(const std::string &explicit_path, const std::string &orpheus_model_dir,
                            std::string &out_path, std::string *err)
{
	out_path.clear();
	if (!explicit_path.empty()) {
		if (!has_snac_weights(explicit_path)) {
			set_err(err, "SNAC 24 kHz model path not found or missing .safetensors: " +
			                     explicit_path);
			return -ENOENT;
		}
		out_path = explicit_path;
		return 0;
	}

	if (!orpheus_model_dir.empty()) {
		const std::string c1 = hf_join_path(orpheus_model_dir, "snac_24khz");
		if (has_snac_weights(c1)) {
			out_path = c1;
			return 0;
		}
		const std::string c2 = hf_join_path(orpheus_model_dir, "snac.safetensors");
		if (has_snac_weights(c2)) {
			out_path = c2;
			return 0;
		}
	}

	const char *home = std::getenv("HOME");
	const char *cinder_cache = std::getenv("CINDER_CACHE_DIR");
	std::vector<std::string> dirs;
	if (cinder_cache && *cinder_cache) {
		dirs.push_back(hf_join_path(cinder_cache, "models/mlx-community--snac_24khz"));
		dirs.push_back(hf_join_path(cinder_cache, "models/snac_24khz"));
	}
	if (home && *home) {
		dirs.push_back(
			hf_join_path(home, ".cache/cinder/models/mlx-community--snac_24khz"));
		dirs.push_back(hf_join_path(home, ".cache/cinder/models/snac_24khz"));
	}
	for (const std::string &d : dirs) {
		if (has_snac_weights(d)) {
			out_path = d;
			return 0;
		}
	}

	const char *hf_home = std::getenv("HF_HOME");
	std::string hub_root;
	if (hf_home && *hf_home)
		hub_root = hf_join_path(hf_home, "hub");
	else if (home && *home)
		hub_root = hf_join_path(home, ".cache/huggingface/hub");
	if (!hub_root.empty()) {
		for (const char *repo :
		     {"models--mlx-community--snac_24khz", "models--hubertsiuzdak--snac_24khz"}) {
			const std::string snap = find_hf_snapshot_dir(hf_join_path(hub_root, repo));
			if (!snap.empty()) {
				out_path = snap;
				return 0;
			}
		}
	}

	(void)path_exists;
	set_err(err, "SNAC 24 kHz decoder weights not found; pass --snac-model PATH or place "
	             "mlx-community/snac_24khz under <model_dir>/snac_24khz");
	return -ENOENT;
}

std::unique_ptr<SnacDecoderBackend> create_cpu_snac_decoder_backend()
{
	return std::make_unique<CpuSnacDecoderBackend>();
}

} /* namespace cinder */
