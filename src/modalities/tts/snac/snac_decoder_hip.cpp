/*
 * Cinder: engine/snac_decoder_hip.cpp
 *
 * HipSnacDecoderBackend: SNAC 24 kHz neural audio codec decoder on an AMD
 * Radeon AI PRO R9700 (gfx1201). Discovers libamdhip64.dylib and
 * r9700_ops.hsaco dynamically (honoring CINDER_HIP_LIB / CINDER_HSACO),
 * normalizes weight_norm / MLX-vs-PT conv layouts at init, uploads FP32
 * weights, and executes all stages on an owned HIP stream via
 * engine/kernels/tts_extra_ops.hip.
 */
#include "modalities/tts/snac/snac_decoder_backend.h"

#include "backend/hip/hip_runtime.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
namespace
{

using hipFunction_t = void *;
constexpr uint32_t kMaxKernelElems = std::numeric_limits<uint32_t>::max() - 255u;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

struct DevVec {
	void *p = nullptr;
	uint32_t n = 0u;
};

struct DevConv1dF32 {
	DevVec w;
	DevVec b;
	uint32_t out_ch = 0u;
	uint32_t in_ch = 0u;
	uint32_t ksize = 0u;
	uint32_t stride = 1u;
	uint32_t dilation = 1u;
	uint32_t groups = 1u;
};

struct DevConvTranspose1dF32 {
	DevVec w;
	DevVec b;
	uint32_t in_ch = 0u;
	uint32_t out_ch = 0u;
	uint32_t ksize = 0u;
	uint32_t stride = 1u;
};

struct DevSnacResUnit {
	DevVec act1_alpha;
	DevConv1dF32 conv1;
	DevVec act2_alpha;
	DevConv1dF32 conv2;
	uint32_t dilation = 1u;
};

struct DevSnacBlock {
	DevVec snake_alpha;
	DevConvTranspose1dF32 conv_t;
	DevConv1dF32 noise_linear;
	DevSnacResUnit res[3];
	uint32_t stride = 1u;
	uint32_t in_channels = 0u;
	uint32_t out_channels = 0u;
};

struct ScratchBuf {
	void *p = nullptr;
	size_t cap = 0u;
};

class HipSnacDecoderBackend final : public SnacDecoderBackend
{
public:
	explicit HipSnacDecoderBackend(HipRuntime *shared_rt = nullptr,
	                               const HipRuntimeConfig *rt_cfg = nullptr)
	    : shared_rt_(shared_rt), has_cfg_(rt_cfg != nullptr)
	{
		if (rt_cfg)
			cfg_rt_ = *rt_cfg;
	}

	~HipSnacDecoderBackend() override
	{
		unload();
	}

	const char *name() const override
	{
		return "hip";
	}
	bool is_ready() const override
	{
		return ready_;
	}
	size_t memory_bytes() const override
	{
		return dev_bytes_;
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
		unload();
		SnacConfig cfg;
		SnacHostWeights hw;
		int rc = snac_load_host_weights(model_path, cfg, hw, err);
		if (rc != 0)
			return rc;

		rc = init_runtime(err);
		if (rc == 0)
			rc = upload_weights(hw, err);
		if (rc != 0) {
			unload();
			return rc;
		}

		cfg_ = cfg;
		ready_ = true;
		return 0;
	}

	int decode_frames(const int32_t *frames_7, uint32_t n_frames,
	                  std::vector<float> &out_pcm_24k, bool zero_noise, uint64_t noise_seed,
	                  std::string *err) override
	{
		out_pcm_24k.clear();
		if (!ready_) {
			set_err(err, "HipSnacDecoderBackend is not initialized");
			return -EINVAL;
		}
		if (!frames_7 || n_frames == 0u) {
			set_err(err, "SNAC decode requires non-null frames and n_frames > 0");
			return -EINVAL;
		}
		uint64_t total_codes = 0u;
		uint64_t total_pcm = 0u;
		if (n_frames > kMaxKernelElems ||
		    __builtin_mul_overflow(static_cast<uint64_t>(n_frames), 7ull, &total_codes) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(n_frames),
		                           static_cast<uint64_t>(cfg_.samples_per_frame()),
		                           &total_pcm) ||
		    total_pcm > kMaxKernelElems) {
			set_err(err, "HipSnacDecoderBackend: n_frames overflow");
			return -EINVAL;
		}
		const uint32_t cb_size = cfg_.codebook_size;
		for (uint64_t i = 0u; i < total_codes; ++i) {
			if (frames_7[i] < 0 || static_cast<uint32_t>(frames_7[i]) >= cb_size) {
				set_err(err, "SNAC code index out of range: " +
				                     std::to_string(frames_7[i]));
				return -EINVAL;
			}
		}

		const int rc =
			decode_frames_impl(frames_7, n_frames, static_cast<uint32_t>(total_pcm),
		                           zero_noise, noise_seed, out_pcm_24k, err);
		const int src = sync();
		if (rc != 0) {
			out_pcm_24k.clear();
			return rc;
		}
		if (src != 0) {
			out_pcm_24k.clear();
			set_err(err, "HipSnacDecoderBackend: HIP stream synchronize failed");
			return src;
		}
		return 0;
	}

private:
	struct Fns {
		hipFunction_t vq_embed = nullptr;
		hipFunction_t conv1d = nullptr;
		hipFunction_t conv_t1d = nullptr;
		hipFunction_t repeat_add = nullptr;
		hipFunction_t snake1d = nullptr;
		hipFunction_t noise_add = nullptr;
		hipFunction_t tanh = nullptr;
	};

	struct Alloc {
		void *p = nullptr;
		size_t bytes = 0u;
	};

	int init_runtime(std::string *err)
	{
		if (shared_rt_) {
			if (!shared_rt_->ready()) {
				set_err(err,
				        "HipSnacDecoderBackend: borrowed HipRuntime not ready");
				return -ENODEV;
			}
			rt_ = shared_rt_;
		} else {
			owned_rt_ = std::make_unique<HipRuntime>();
			HipRuntimeConfig cfg;
			if (has_cfg_) {
				cfg = cfg_rt_;
			} else {
				cfg.require_memset = false;
			}
			const int rc = owned_rt_->init(cfg, err);
			if (rc != 0) {
				owned_rt_.reset();
				return rc;
			}
			rt_ = owned_rt_.get();
		}

		struct Spec {
			const char *name;
			hipFunction_t Fns::*slot;
		};
		static const Spec kSpecs[] = {
			{"tts_extra_snac_vq_embed_f32", &Fns::vq_embed},
			{"tts_extra_conv1d_f32", &Fns::conv1d},
			{"tts_extra_conv_transpose1d_f32", &Fns::conv_t1d},
			{"tts_extra_repeat_add_f32", &Fns::repeat_add},
			{"tts_extra_snake1d_f32", &Fns::snake1d},
			{"tts_extra_snac_noise_add_f32", &Fns::noise_add},
			{"tts_extra_tanh_f32", &Fns::tanh},
		};
		for (const auto &spec : kSpecs) {
			hipFunction_t &fn = fn_.*(spec.slot);
			const int rc = rt_->get_function(spec.name, &fn, err);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int sync() const
	{
		return rt_ ? rt_->sync_stream(nullptr, nullptr) : -ENODEV;
	}

	void *alloc_dev(size_t bytes)
	{
		if (bytes == 0u || !rt_)
			return nullptr;
		void *p = nullptr;
		if (rt_->malloc_device(&p, bytes, nullptr) != 0 || !p)
			return nullptr;
		allocs_.push_back({p, bytes});
		dev_bytes_ += bytes;
		return p;
	}

	void free_dev(void *&p)
	{
		if (!p)
			return;
		for (size_t i = 0u; i < allocs_.size(); ++i) {
			if (allocs_[i].p == p) {
				dev_bytes_ -= allocs_[i].bytes;
				allocs_.erase(allocs_.begin() + static_cast<ptrdiff_t>(i));
				break;
			}
		}
		if (rt_ && rt_->ready())
			rt_->free_device(p);
		else
			p = nullptr;
	}

	void free_all_device()
	{
		if (rt_ && rt_->ready()) {
			for (const auto &a : allocs_) {
				void *p = a.p;
				rt_->free_device(p);
			}
		}
		allocs_.clear();
		dev_bytes_ = 0u;
	}

	void reset_scratch(ScratchBuf &b)
	{
		b.p = nullptr;
		b.cap = 0u;
	}

public:
	void unload() override
	{
		if (rt_ && rt_->ready())
			(void)sync();
		free_all_device();
		rt_ = nullptr;
		owned_rt_.reset();
		fn_ = Fns{};
		cfg_ = SnacConfig{};
		ready_ = false;

		codebooks_.fill(DevVec{});
		out_proj_.fill(DevConv1dF32{});
		stem_conv0_ = DevConv1dF32{};
		stem_conv1_ = DevConv1dF32{};
		blocks_.fill(DevSnacBlock{});
		head_alpha_ = DevVec{};
		head_conv_ = DevConv1dF32{};

		reset_scratch(d_frames_);
		for (auto &e : d_emb_)
			reset_scratch(e);
		reset_scratch(d_proj_);
		reset_scratch(d_feat_a_);
		reset_scratch(d_feat_b_);
		reset_scratch(d_feat_c_);
		reset_scratch(d_noise_);
		reset_scratch(d_pcm_);
		host_noise_scratch_.clear();
		dev_bytes_ = 0u;
	}

private:
	int upload(void *dst, const void *src, size_t bytes)
	{
		return rt_ ? rt_->copy_h2d_chunked(dst, src, bytes, nullptr, nullptr) : -ENODEV;
	}

	int upload_vec_f32(const std::vector<float> &v, DevVec &out, std::string *err,
	                   const char *what)
	{
		out = DevVec{};
		if (v.empty())
			return 0;
		if (v.size() > std::numeric_limits<uint32_t>::max()) {
			set_err(err,
			        std::string("HipSnacDecoderBackend: vector too large: ") + what);
			return -EINVAL;
		}
		out.p = alloc_dev(v.size() * sizeof(float));
		if (!out.p) {
			set_err(err, "HipSnacDecoderBackend: device allocation failed");
			return -ENOMEM;
		}
		out.n = static_cast<uint32_t>(v.size());
		const int rc = upload(out.p, v.data(), v.size() * sizeof(float));
		if (rc != 0)
			set_err(err,
			        std::string("HipSnacDecoderBackend: upload failed for ") + what);
		return rc;
	}

	int upload_conv1d(const TtsConv1dF32 &src, DevConv1dF32 &dst, std::string *err,
	                  const char *what)
	{
		dst.out_ch = src.out_channels;
		dst.in_ch = src.in_channels;
		dst.ksize = src.kernel_size;
		dst.stride = src.stride;
		dst.dilation = src.dilation;
		dst.groups = src.groups;
		int rc = upload_vec_f32(src.weight, dst.w, err, what);
		if (rc == 0)
			rc = upload_vec_f32(src.bias, dst.b, err, what);
		return rc;
	}

	int upload_conv_t1d(const TtsConvTranspose1dF32 &src, DevConvTranspose1dF32 &dst,
	                    std::string *err, const char *what)
	{
		dst.in_ch = src.in_channels;
		dst.out_ch = src.out_channels;
		dst.ksize = src.kernel_size;
		dst.stride = src.stride;
		int rc = upload_vec_f32(src.weight, dst.w, err, what);
		if (rc == 0)
			rc = upload_vec_f32(src.bias, dst.b, err, what);
		return rc;
	}

	int upload_weights(const SnacHostWeights &hw, std::string *err)
	{
		int rc = 0;
		for (uint32_t q = 0u; rc == 0 && q < 3u; ++q) {
			rc = upload_vec_f32(hw.codebooks[q], codebooks_[q], err, "snac.cb");
			if (rc == 0)
				rc = upload_conv1d(hw.out_proj[q], out_proj_[q], err,
				                   "snac.out_proj");
		}
		if (rc == 0)
			rc = upload_conv1d(hw.stem_conv0, stem_conv0_, err, "snac.stem0");
		if (rc == 0)
			rc = upload_conv1d(hw.stem_conv1, stem_conv1_, err, "snac.stem1");

		for (uint32_t b = 0u; rc == 0 && b < 4u; ++b) {
			const SnacDecoderBlockWeights &sb = hw.blocks[b];
			DevSnacBlock &db = blocks_[b];
			db.stride = sb.stride;
			db.in_channels = sb.in_channels;
			db.out_channels = sb.out_channels;
			rc = upload_vec_f32(sb.snake_alpha, db.snake_alpha, err, "snac.blk.snake");
			if (rc == 0)
				rc = upload_conv_t1d(sb.conv_t, db.conv_t, err, "snac.blk.conv_t");
			if (rc == 0 && !sb.noise_linear.weight.empty())
				rc = upload_conv1d(sb.noise_linear, db.noise_linear, err,
				                   "snac.blk.noise");
			for (uint32_t r = 0u; rc == 0 && r < 3u; ++r) {
				const SnacResUnitWeights &sr = sb.res[r];
				DevSnacResUnit &dr = db.res[r];
				dr.dilation = sr.dilation;
				rc = upload_vec_f32(sr.act1_alpha, dr.act1_alpha, err,
				                    "snac.ru.act1");
				if (rc == 0)
					rc = upload_conv1d(sr.conv1, dr.conv1, err,
					                   "snac.ru.conv1");
				if (rc == 0)
					rc = upload_vec_f32(sr.act2_alpha, dr.act2_alpha, err,
					                    "snac.ru.act2");
				if (rc == 0)
					rc = upload_conv1d(sr.conv2, dr.conv2, err,
					                   "snac.ru.conv2");
			}
		}
		if (rc == 0)
			rc = upload_vec_f32(hw.head_alpha, head_alpha_, err, "snac.head_alpha");
		if (rc == 0)
			rc = upload_conv1d(hw.head_conv, head_conv_, err, "snac.head_conv");
		return rc;
	}

	int reserve(ScratchBuf &b, size_t bytes)
	{
		if (bytes == 0u)
			bytes = 16u;
		if (b.p && b.cap >= bytes)
			return 0;
		if (b.p) {
			const int rc = sync();
			if (rc != 0)
				return rc;
			free_dev(b.p);
			b.cap = 0u;
		}
		b.p = alloc_dev(bytes);
		if (!b.p)
			return -ENOMEM;
		b.cap = bytes;
		return 0;
	}

	template <typename... Args>
	int launch(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int bx,
	           Args... args)
	{
		if (!rt_)
			return -ENODEV;
		void *params[] = {const_cast<void *>(static_cast<const void *>(&args))...};
		return rt_->launch_kernel(fn, gx, gy, 1u, bx, 1u, 1u, 0u, params, nullptr, nullptr);
	}

	static unsigned int blocks_for(uint64_t n)
	{
		return static_cast<unsigned int>((n + 255u) / 256u);
	}

	int conv1d(const void *in, const DevConv1dF32 &c, void *out, uint32_t t_in, uint32_t pad,
	           uint32_t &t_out, bool add_residual = false)
	{
		const uint32_t k_eff = (c.ksize - 1u) * c.dilation + 1u;
		t_out = (t_in + 2u * pad - k_eff) / c.stride + 1u;
		const uint32_t res_u32 = add_residual ? 1u : 0u;
		return launch(fn_.conv1d, blocks_for(t_out), c.out_ch, 256u, in,
		              static_cast<const void *>(c.w.p), static_cast<const void *>(c.b.p),
		              out, c.in_ch, c.out_ch, t_in, t_out, c.ksize, c.stride, pad,
		              c.dilation, c.groups, res_u32);
	}

	int conv_t1d(const void *in, const DevConvTranspose1dF32 &c, void *out, uint32_t t_in,
	             uint32_t pad, uint32_t &t_out)
	{
		t_out = (t_in - 1u) * c.stride - 2u * pad + c.ksize;
		return launch(fn_.conv_t1d, blocks_for(t_out), c.out_ch, 256u, in,
		              static_cast<const void *>(c.w.p), static_cast<const void *>(c.b.p),
		              out, c.in_ch, c.out_ch, t_in, t_out, c.ksize, c.stride, pad, 1u);
	}

	int snake1d(const void *in, const DevVec &alpha, void *out, uint32_t C, uint32_t T)
	{
		return launch(fn_.snake1d, blocks_for(T), C, 256u, in,
		              static_cast<const void *>(alpha.p), out, C, T, 0u);
	}

	int decode_frames_impl(const int32_t *frames_7, uint32_t n_frames, uint32_t total_pcm,
	                       bool zero_noise, uint64_t noise_seed,
	                       std::vector<float> &out_pcm_24k, std::string *err)
	{
		const uint32_t L = cfg_.latent_dim();
		const uint32_t D = cfg_.decoder_dim;
		const uint32_t cb_dim = cfg_.codebook_dim;
		const uint32_t t_vq = n_frames * cfg_.vq_strides[0];

		size_t max_feat_elems = static_cast<size_t>(std::max(L, D)) * t_vq;
		size_t total_noise_elems = 0u;
		uint32_t noise_off[4] = {};
		uint32_t noise_len[4] = {};
		uint32_t t_sim = t_vq;
		for (uint32_t b = 0u; b < 4u; ++b) {
			t_sim *= cfg_.decoder_rates[b];
			const uint32_t c_out = blocks_[b].out_channels;
			max_feat_elems =
				std::max(max_feat_elems, static_cast<size_t>(c_out) * t_sim);
			noise_off[b] = static_cast<uint32_t>(total_noise_elems);
			noise_len[b] = t_sim;
			total_noise_elems += t_sim;
		}
		if (max_feat_elems > kMaxKernelElems) {
			set_err(err, "HipSnacDecoderBackend: feature buffer overflow");
			return -EINVAL;
		}

		int rc = reserve(d_frames_, static_cast<size_t>(n_frames) * 7u * sizeof(int32_t));
		if (rc == 0)
			rc = reserve(d_emb_[0],
			             static_cast<size_t>(cb_dim) * n_frames * sizeof(float));
		if (rc == 0)
			rc = reserve(d_emb_[1],
			             static_cast<size_t>(cb_dim) * n_frames * 2u * sizeof(float));
		if (rc == 0)
			rc = reserve(d_emb_[2],
			             static_cast<size_t>(cb_dim) * n_frames * 4u * sizeof(float));
		if (rc == 0)
			rc = reserve(d_proj_, static_cast<size_t>(L) * t_vq * sizeof(float));
		if (rc == 0)
			rc = reserve(d_feat_a_, max_feat_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_feat_b_, max_feat_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_feat_c_, max_feat_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_pcm_, static_cast<size_t>(total_pcm) * sizeof(float));
		if (rc == 0 && cfg_.noise && !zero_noise)
			rc = reserve(d_noise_, total_noise_elems * sizeof(float));
		if (rc != 0) {
			set_err(err, "HipSnacDecoderBackend: scratch allocation failed");
			return rc;
		}

		if (upload(d_frames_.p, frames_7,
		           static_cast<size_t>(n_frames) * 7u * sizeof(int32_t)) != 0) {
			set_err(err, "HipSnacDecoderBackend: frame upload failed");
			return -EIO;
		}

		if (cfg_.noise && !zero_noise) {
			host_noise_scratch_.resize(total_noise_elems);
			std::seed_seq seq{0x534e4143u, static_cast<uint32_t>(noise_seed),
			                  static_cast<uint32_t>(noise_seed >> 32u)};
			std::mt19937 rng(seq);
			std::normal_distribution<float> norm_dist(0.0f, 1.0f);
			for (size_t i = 0u; i < total_noise_elems; ++i)
				host_noise_scratch_[i] = norm_dist(rng);
			if (upload(d_noise_.p, host_noise_scratch_.data(),
			           total_noise_elems * sizeof(float)) != 0) {
				set_err(err, "HipSnacDecoderBackend: noise upload failed");
				return -EIO;
			}
		}

		rc = launch(fn_.vq_embed, blocks_for(static_cast<uint64_t>(n_frames) * 4u * cb_dim),
		            1u, 256u, static_cast<const void *>(d_frames_.p),
		            static_cast<const void *>(codebooks_[0].p),
		            static_cast<const void *>(codebooks_[1].p),
		            static_cast<const void *>(codebooks_[2].p), d_emb_[0].p, d_emb_[1].p,
		            d_emb_[2].p, n_frames, cb_dim);

		ScratchBuf *cur = &d_feat_a_;
		ScratchBuf *tmp1 = &d_feat_b_;
		ScratchBuf *tmp2 = &d_feat_c_;

		for (uint32_t q = 0u; rc == 0 && q < 3u; ++q) {
			const uint32_t t_q = n_frames << q;
			uint32_t t_proj = 0u;
			rc = conv1d(d_emb_[q].p, out_proj_[q], d_proj_.p, t_q, 0u, t_proj);
			if (rc == 0) {
				rc = launch(fn_.repeat_add, blocks_for(t_vq), L, 256u, cur->p,
				            static_cast<const void *>(d_proj_.p), L, t_proj,
				            cfg_.vq_strides[q], (q == 0u) ? 1u : 0u);
			}
		}

		uint32_t t_cur = t_vq;
		uint32_t t_next = 0u;
		if (rc == 0) {
			rc = conv1d(cur->p, stem_conv0_, tmp1->p, t_cur, 3u, t_next);
			std::swap(cur, tmp1);
			t_cur = t_next;
		}
		if (rc == 0) {
			rc = conv1d(cur->p, stem_conv1_, tmp1->p, t_cur, 0u, t_next);
			std::swap(cur, tmp1);
			t_cur = t_next;
		}

		for (uint32_t b = 0u; rc == 0 && b < 4u; ++b) {
			const DevSnacBlock &blk = blocks_[b];
			rc = snake1d(cur->p, blk.snake_alpha, tmp1->p, blk.in_channels, t_cur);
			if (rc == 0) {
				rc = conv_t1d(tmp1->p, blk.conv_t, tmp2->p, t_cur, blk.stride / 2u,
				              t_next);
				std::swap(cur, tmp2);
				t_cur = t_next;
			}
			if (rc == 0 && cfg_.noise && !zero_noise) {
				uint32_t t_ns = 0u;
				rc = conv1d(cur->p, blk.noise_linear, tmp1->p, t_cur, 0u, t_ns);
				if (rc == 0) {
					const void *eps_ptr =
						static_cast<const uint8_t *>(d_noise_.p) +
						static_cast<size_t>(noise_off[b]) * sizeof(float);
					rc = launch(fn_.noise_add, blocks_for(noise_len[b]),
					            blk.out_channels, 256u, cur->p,
					            static_cast<const void *>(tmp1->p), eps_ptr,
					            blk.out_channels, t_cur);
				}
			}
			for (uint32_t r = 0u; rc == 0 && r < 3u; ++r) {
				const DevSnacResUnit &ru = blk.res[r];
				rc = snake1d(cur->p, ru.act1_alpha, tmp1->p, blk.out_channels,
				             t_cur);
				if (rc == 0)
					rc = conv1d(tmp1->p, ru.conv1, tmp2->p, t_cur,
					            3u * ru.dilation, t_next);
				if (rc == 0)
					rc = snake1d(tmp2->p, ru.act2_alpha, tmp1->p,
					             blk.out_channels, t_next);
				if (rc == 0)
					rc = conv1d(tmp1->p, ru.conv2, cur->p, t_next, 0u, t_next,
					            true);
			}
		}

		if (rc == 0)
			rc = snake1d(cur->p, head_alpha_, tmp1->p, cfg_.decoder_dim >> 4u, t_cur);
		if (rc == 0)
			rc = conv1d(tmp1->p, head_conv_, d_pcm_.p, t_cur, 3u, t_next);
		if (rc == 0) {
			rc = launch(fn_.tanh, blocks_for(t_next), 1u, 256u,
			            static_cast<const void *>(d_pcm_.p), d_pcm_.p,
			            static_cast<uint64_t>(t_next));
		}
		if (rc != 0) {
			set_err(err, "HipSnacDecoderBackend: kernel launch failed");
			return rc;
		}

		out_pcm_24k.resize(t_next);
		if (rt_->copy_d2h(out_pcm_24k.data(), d_pcm_.p,
		                  static_cast<size_t>(t_next) * sizeof(float), nullptr,
		                  nullptr) != 0) {
			set_err(err, "HipSnacDecoderBackend: PCM D2H copy failed");
			return -EIO;
		}
		return 0;
	}

	HipRuntime *shared_rt_ = nullptr;
	bool has_cfg_ = false;
	HipRuntimeConfig cfg_rt_{};
	std::unique_ptr<HipRuntime> owned_rt_;
	HipRuntime *rt_ = nullptr;
	Fns fn_;

	SnacConfig cfg_;
	bool ready_ = false;
	std::vector<Alloc> allocs_;
	size_t dev_bytes_ = 0u;

	std::array<DevVec, 3> codebooks_;
	std::array<DevConv1dF32, 3> out_proj_;
	DevConv1dF32 stem_conv0_;
	DevConv1dF32 stem_conv1_;
	std::array<DevSnacBlock, 4> blocks_;
	DevVec head_alpha_;
	DevConv1dF32 head_conv_;

	ScratchBuf d_frames_;
	std::array<ScratchBuf, 3> d_emb_;
	ScratchBuf d_proj_;
	ScratchBuf d_feat_a_;
	ScratchBuf d_feat_b_;
	ScratchBuf d_feat_c_;
	ScratchBuf d_noise_;
	ScratchBuf d_pcm_;
	std::vector<float> host_noise_scratch_;
};

} /* namespace */

std::unique_ptr<SnacDecoderBackend> create_hip_snac_decoder_backend(HipRuntime *shared_rt,
                                                                    const HipRuntimeConfig *rt_cfg)
{
	return std::make_unique<HipSnacDecoderBackend>(shared_rt, rt_cfg);
}

} /* namespace cinder */
