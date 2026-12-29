/*
 * Cinder: engine/snac_decoder_metal.mm
 *
 * MetalSnacDecoderBackend: Apple Silicon Metal 4 / MSL SNAC 24 kHz neural
 * audio codec decoder (RVQ 3-level [4, 2, 1] -> WNConv1d stem -> 4x [Snake1d +
 * WNConvTranspose1d + NoiseBlock + 3x dilated depthwise ResidualUnit] -> Snake1d
 * + WNConv1d + Tanh). Supports MLX and PyTorch safetensors layouts in FP32.
 *
 * Compiled with -ObjC++ -fno-objc-arc: every alloc / new* / retain has a
 * matching release.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "base/log.h"
#include "backend/metal/metal_runtime.h"
#include "modalities/tts/snac/snac_decoder_backend.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace cinder
{
namespace
{

struct SnacRvqLookupParams {
	uint32_t n_codes;
	uint32_t cb_dim;
	uint32_t cb_size;
	uint32_t pad0;
};

struct SnacRepeatAddParams {
	uint32_t channels;
	uint32_t src_len;
	uint32_t dst_len;
	uint32_t repeat;
	uint32_t zero_dst;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct SnacConv1dParams {
	uint32_t in_len;
	uint32_t out_len;
	uint32_t out_channels;
	uint32_t in_per_group;
	uint32_t kernel_size;
	uint32_t stride;
	uint32_t dilation;
	uint32_t groups;
	uint32_t pad;
	uint32_t has_bias;
	uint32_t pad0;
	uint32_t pad1;
};

struct SnacConvTranspose1dParams {
	uint32_t in_len;
	uint32_t out_len;
	uint32_t in_channels;
	uint32_t out_channels_pg;
	uint32_t kernel_size;
	uint32_t stride;
	uint32_t pad;
	uint32_t groups;
	uint32_t has_bias;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct SnacSnake1dParams {
	uint32_t channels;
	uint32_t len;
	float eps;
	uint32_t pad0;
};

struct SnacNoiseParams {
	uint32_t channels;
	uint32_t len;
	uint32_t pad0;
	uint32_t pad1;
};

struct TtsElemParams {
	uint32_t count;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

static_assert(sizeof(SnacRvqLookupParams) % 16u == 0u);
static_assert(sizeof(SnacRepeatAddParams) % 16u == 0u);
static_assert(sizeof(SnacConv1dParams) % 16u == 0u);
static_assert(sizeof(SnacConvTranspose1dParams) % 16u == 0u);
static_assert(sizeof(SnacSnake1dParams) % 16u == 0u);
static_assert(sizeof(SnacNoiseParams) % 16u == 0u);
static_assert(sizeof(TtsElemParams) % 16u == 0u);

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline void release_pso(id<MTLComputePipelineState> &p)
{
	if (p != nil) {
		[p release];
		p = nil;
	}
}

struct DevConv1d {
	id<MTLBuffer> w = nil;
	id<MTLBuffer> b = nil;
	uint32_t out_channels = 0u;
	uint32_t in_channels = 0u;
	uint32_t kernel_size = 0u;
	uint32_t stride = 1u;
	uint32_t dilation = 1u;
	uint32_t groups = 1u;
};

struct DevConvT1d {
	id<MTLBuffer> w = nil;
	id<MTLBuffer> b = nil;
	uint32_t in_channels = 0u;
	uint32_t out_channels = 0u;
	uint32_t kernel_size = 0u;
	uint32_t stride = 1u;
};

struct DevResUnit {
	id<MTLBuffer> act1_alpha = nil;
	DevConv1d conv1;
	id<MTLBuffer> act2_alpha = nil;
	DevConv1d conv2;
	uint32_t dilation = 1u;
};

struct DevBlock {
	id<MTLBuffer> snake_alpha = nil;
	DevConvT1d conv_t;
	DevConv1d noise_linear;
	DevResUnit res[3];
	uint32_t stride = 1u;
	uint32_t in_channels = 0u;
	uint32_t out_channels = 0u;
};

struct SnacPsos {
	id<MTLComputePipelineState> rvq_lookup = nil;
	id<MTLComputePipelineState> repeat_add = nil;
	id<MTLComputePipelineState> conv1d = nil;
	id<MTLComputePipelineState> conv_t1d = nil;
	id<MTLComputePipelineState> snake1d = nil;
	id<MTLComputePipelineState> noise_block = nil;
	id<MTLComputePipelineState> res_add = nil;
	id<MTLComputePipelineState> tanh_act = nil;
};

bool checked_buf_bytes(uint64_t elems, size_t elem_sz, NSUInteger max_buf_len, size_t &out_bytes)
{
	if (elems > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max() - 255u))
		return false;
	uint64_t bytes = 0u;
	if (__builtin_mul_overflow(elems, static_cast<uint64_t>(elem_sz), &bytes))
		return false;
	if (bytes > static_cast<uint64_t>(max_buf_len) ||
	    bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
		return false;
	}
	out_bytes = static_cast<size_t>(bytes);
	return true;
}

class MetalSnacDecoderBackend final : public SnacDecoderBackend
{
public:
	explicit MetalSnacDecoderBackend(MetalRuntime *shared_rt = nullptr) : shared_rt_(shared_rt)
	{
	}

	~MetalSnacDecoderBackend() override
	{
		shutdown();
	}

	MetalSnacDecoderBackend(const MetalSnacDecoderBackend &) = delete;
	MetalSnacDecoderBackend &operator=(const MetalSnacDecoderBackend &) = delete;

	int init_device()
	{
		if (rt_ != nullptr)
			return 0;
		if (shared_rt_ != nullptr) {
			if (!shared_rt_->ready())
				return -ENODEV;
			rt_ = shared_rt_;
		} else {
			owned_rt_ = std::make_unique<MetalRuntime>();
			MetalRuntimeConfig rcfg;
			rcfg.residency_label = "cinder-snac";
			const int crc = owned_rt_->init(rcfg);
			if (crc != 0) {
				owned_rt_.reset();
				return crc;
			}
			rt_ = owned_rt_.get();
		}

		int rc = 0;
		@autoreleasepool {
			dummy_ = rt_->alloc_shared_buffer(64u);
			if (dummy_ == nil) {
				rc = -ENOMEM;
			} else {
				std::memset([dummy_ contents], 0, 64u);
				rc = build_pipelines();
			}
		}
		if (rc != 0)
			shutdown();
		return rc;
	}

	const char *name() const override
	{
		return "metal";
	}
	bool is_ready() const override
	{
		return ready_;
	}
	size_t memory_bytes() const override
	{
		return ready_ ? mem_bytes_ : 0u;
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
		cfg_ = SnacConfig{};

		SnacConfig cfg;
		SnacHostWeights hw;
		int rc = snac_load_host_weights(model_path, cfg, hw, err);
		if (rc != 0)
			return rc;

		const int drc = init_device();
		if (drc != 0) {
			set_err(err, "failed to initialize Metal device for SNAC 24 kHz");
			return drc;
		}
		cfg_ = cfg;

		@autoreleasepool {
			for (uint32_t q = 0u; q < 3u; ++q) {
				if (rc == 0)
					rc = upload_f32(hw.codebooks[q], codebooks_[q]);
				if (rc == 0)
					rc = upload_conv1d(hw.out_proj[q], out_proj_[q]);
			}
			if (rc == 0)
				rc = upload_conv1d(hw.stem_conv0, stem_conv0_);
			if (rc == 0)
				rc = upload_conv1d(hw.stem_conv1, stem_conv1_);
			for (uint32_t b = 0u; rc == 0 && b < 4u; ++b) {
				const SnacDecoderBlockWeights &hb = hw.blocks[b];
				DevBlock &db = blocks_[b];
				db.stride = hb.stride;
				db.in_channels = hb.in_channels;
				db.out_channels = hb.out_channels;
				rc = upload_f32(hb.snake_alpha, db.snake_alpha);
				if (rc == 0)
					rc = upload_conv_t1d(hb.conv_t, db.conv_t);
				if (rc == 0 && cfg_.noise)
					rc = upload_conv1d(hb.noise_linear, db.noise_linear);
				for (uint32_t r = 0u; rc == 0 && r < 3u; ++r) {
					db.res[r].dilation = hb.res[r].dilation;
					rc = upload_f32(hb.res[r].act1_alpha, db.res[r].act1_alpha);
					if (rc == 0)
						rc = upload_conv1d(hb.res[r].conv1,
						                   db.res[r].conv1);
					if (rc == 0)
						rc = upload_f32(hb.res[r].act2_alpha,
						                db.res[r].act2_alpha);
					if (rc == 0)
						rc = upload_conv1d(hb.res[r].conv2,
						                   db.res[r].conv2);
				}
			}
			if (rc == 0)
				rc = upload_f32(hw.head_alpha, head_alpha_);
			if (rc == 0)
				rc = upload_conv1d(hw.head_conv, head_conv_);
		}
		if (rc != 0) {
			unload();
			set_err(err, "failed to upload SNAC 24 kHz weights to Metal");
			return rc;
		}
		ready_ = true;
		return 0;
	}

	int decode_frames(const int32_t *frames_7, uint32_t n_frames,
	                  std::vector<float> &out_pcm_24k, bool zero_noise, uint64_t noise_seed,
	                  std::string *err) override
	{
		out_pcm_24k.clear();
		if (!ready_) {
			set_err(err, "MetalSnacDecoderBackend is not initialized");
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

		@autoreleasepool {
			int rc = ensure_scratch(n_frames);
			if (rc != 0) {
				set_err(err, "failed to allocate Metal SNAC scratch buffers");
				return rc;
			}

			/* Unpack 7-token Orpheus slot order -> SNAC 3 levels [1, 2, 4]. */
			int32_t *c0 = static_cast<int32_t *>([buf_codes_ contents]);
			int32_t *c1 = c0 + n_frames;
			int32_t *c2 = c1 + n_frames * 2u;
			for (uint32_t f = 0u; f < n_frames; ++f) {
				const int32_t *fr = frames_7 + static_cast<size_t>(f) * 7u;
				c0[f] = fr[0];
				c1[f * 2u + 0u] = fr[1];
				c1[f * 2u + 1u] = fr[4];
				c2[f * 4u + 0u] = fr[2];
				c2[f * 4u + 1u] = fr[3];
				c2[f * 4u + 2u] = fr[5];
				c2[f * 4u + 3u] = fr[6];
			}

			const uint32_t t_vq = n_frames * cfg_.vq_strides[0];
			const uint32_t L = cfg_.latent_dim();
			const uint32_t cb_dim = cfg_.codebook_dim;

			/* Pre-generate noise vectors for all 4 blocks if non-deterministic. */
			std::array<size_t, 4> eps_byte_offs{};
			if (cfg_.noise && !zero_noise) {
				std::seed_seq seq{0x534e4143u, static_cast<uint32_t>(noise_seed),
				                  static_cast<uint32_t>(noise_seed >> 32u)};
				std::mt19937 rng(seq);
				std::normal_distribution<float> norm_dist(0.0f, 1.0f);
				float *eps_ptr = static_cast<float *>([buf_eps_ contents]);
				size_t elem_off = 0u;
				uint32_t t_sim = t_vq;
				for (uint32_t b = 0u; b < 4u; ++b) {
					t_sim *= blocks_[b].stride;
					eps_byte_offs[b] = elem_off * sizeof(float);
					for (uint32_t t = 0u; t < t_sim; ++t)
						eps_ptr[elem_off + t] = norm_dist(rng);
					elem_off += t_sim;
				}
			}

			MetalCmdBatch cmd(*rt_);
			id<MTLComputeCommandEncoder> enc = cmd.encoder();
			if (enc == nil) {
				set_err(err, "failed to create Metal command encoder for SNAC");
				return -EIO;
			}

			const size_t code_byte_offs[3] = {
				0u,
				static_cast<size_t>(n_frames) * sizeof(int32_t),
				static_cast<size_t>(n_frames) * 3u * sizeof(int32_t),
			};
			const uint32_t level_len[3] = {
				n_frames,
				n_frames * 2u,
				n_frames * 4u,
			};

			for (uint32_t q = 0u; q < 3u; ++q) {
				dispatch_rvq_lookup(enc, buf_codes_, code_byte_offs[q],
				                    codebooks_[q], buf_a_, level_len[q], cb_dim,
				                    cb_size);
				dispatch_conv1d(enc, buf_a_, out_proj_[q], buf_b_, level_len[q],
				                level_len[q], 0u);
				dispatch_repeat_add(enc, buf_b_, buf_x_, L, level_len[q], t_vq,
				                    cfg_.vq_strides[q], q == 0u);
			}

			uint32_t t_cur = t_vq;
			dispatch_conv1d(enc, buf_x_, stem_conv0_, buf_a_, t_cur, t_cur, 3u);
			dispatch_conv1d(enc, buf_a_, stem_conv1_, buf_x_, t_cur, t_cur, 0u);

			for (uint32_t b = 0u; b < 4u; ++b) {
				if (b > 0u) {
					cmd.commit_step();
					enc = cmd.encoder();
					if (enc == nil) {
						set_err(err, "failed to create Metal command "
						             "encoder for SNAC block");
						return -EIO;
					}
				}
				const DevBlock &blk = blocks_[b];
				const uint32_t t_next = t_cur * blk.stride;

				dispatch_snake1d(enc, buf_x_, blk.snake_alpha, buf_a_,
				                 blk.in_channels, t_cur);
				dispatch_conv_t1d(enc, buf_a_, blk.conv_t, buf_x_, t_cur, t_next,
				                  blk.stride / 2u);
				t_cur = t_next;

				if (cfg_.noise && !zero_noise) {
					dispatch_conv1d(enc, buf_x_, blk.noise_linear, buf_a_,
					                t_cur, t_cur, 0u);
					dispatch_noise_block(enc, buf_a_, buf_eps_,
					                     eps_byte_offs[b], buf_x_,
					                     blk.out_channels, t_cur);
				}

				for (uint32_t r = 0u; r < 3u; ++r) {
					const DevResUnit &ru = blk.res[r];
					dispatch_snake1d(enc, buf_x_, ru.act1_alpha, buf_a_,
					                 blk.out_channels, t_cur);
					dispatch_conv1d(enc, buf_a_, ru.conv1, buf_b_, t_cur, t_cur,
					                3u * ru.dilation);
					dispatch_snake1d(enc, buf_b_, ru.act2_alpha, buf_a_,
					                 blk.out_channels, t_cur);
					dispatch_conv1d(enc, buf_a_, ru.conv2, buf_b_, t_cur, t_cur,
					                0u);
					dispatch_res_add(enc, buf_b_, buf_x_,
					                 blk.out_channels * t_cur);
				}
			}

			const uint32_t c_final = cfg_.decoder_dim >> 4u;
			dispatch_snake1d(enc, buf_x_, head_alpha_, buf_a_, c_final, t_cur);
			dispatch_conv1d(enc, buf_a_, head_conv_, buf_b_, t_cur, t_cur, 3u);
			dispatch_tanh(enc, buf_b_, buf_pcm_, t_cur);

			rc = cmd.flush(err);
			if (rc != 0) {
				if (err && err->empty())
					set_err(err,
					        "Metal SNAC 24 kHz decoder command buffer failed");
				return rc;
			}

			out_pcm_24k.resize(t_cur);
			std::memcpy(out_pcm_24k.data(), [buf_pcm_ contents],
			            static_cast<size_t>(t_cur) * sizeof(float));
			return 0;
		}
	}

	void unload() override
	{
		unload_impl();
	}

private:
	void release_buf(id<MTLBuffer> &b)
	{
		if (b == nil)
			return;
		mem_bytes_ -= std::min(mem_bytes_, static_cast<size_t>([b length]));
		if (rt_ != nullptr) {
			rt_->release_buffer(b);
		} else {
			[b release];
			b = nil;
		}
	}

	void release_conv1d(DevConv1d &c)
	{
		release_buf(c.w);
		release_buf(c.b);
	}

	void release_conv_t1d(DevConvT1d &c)
	{
		release_buf(c.w);
		release_buf(c.b);
	}

	id<MTLComputePipelineState> make_pso(const char *name)
	{
		std::string pso_err;
		id<MTLComputePipelineState> pso = rt_->new_pso(name, &pso_err);
		if (pso == nil)
			CINDER_LOG_ERROR("metal", "%s", pso_err.c_str());
		return pso;
	}

	int build_pipelines()
	{
		struct Spec {
			const char *name;
			id<MTLComputePipelineState> SnacPsos::*slot;
		};
		const Spec specs[] = {
			{"snac_rvq_lookup_f32", &SnacPsos::rvq_lookup},
			{"snac_repeat_add_f32", &SnacPsos::repeat_add},
			{"snac_conv1d_f32", &SnacPsos::conv1d},
			{"snac_conv_transpose1d_f32", &SnacPsos::conv_t1d},
			{"snac_snake1d_f32", &SnacPsos::snake1d},
			{"snac_noise_block_f32", &SnacPsos::noise_block},
			{"tts_res_add_f32", &SnacPsos::res_add},
			{"snac_tanh_f32", &SnacPsos::tanh_act},
		};
		for (const Spec &s : specs) {
			psos_.*(s.slot) = make_pso(s.name);
			if (psos_.*(s.slot) == nil)
				return -EINVAL;
		}
		return 0;
	}

	id<MTLBuffer> new_shared(size_t bytes)
	{
		id<MTLBuffer> b = rt_->alloc_shared_buffer(std::max<size_t>(bytes, 16u));
		if (b != nil)
			mem_bytes_ += static_cast<size_t>([b length]);
		return b;
	}

	int upload_f32(const std::vector<float> &v, id<MTLBuffer> &out)
	{
		if (v.empty())
			return 0;
		out = rt_->alloc_shared_buffer(v.size() * sizeof(float), v.data());
		if (out == nil)
			return -ENOMEM;
		mem_bytes_ += static_cast<size_t>([out length]);
		return 0;
	}

	int upload_conv1d(const TtsConv1dF32 &src, DevConv1d &dst)
	{
		dst.out_channels = src.out_channels;
		dst.in_channels = src.in_channels;
		dst.kernel_size = src.kernel_size;
		dst.stride = src.stride;
		dst.dilation = src.dilation;
		dst.groups = src.groups;
		int rc = upload_f32(src.weight, dst.w);
		if (rc == 0)
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int upload_conv_t1d(const TtsConvTranspose1dF32 &src, DevConvT1d &dst)
	{
		dst.in_channels = src.in_channels;
		dst.out_channels = src.out_channels;
		dst.kernel_size = src.kernel_size;
		dst.stride = src.stride;
		int rc = upload_f32(src.weight, dst.w);
		if (rc == 0)
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int ensure_scratch(uint32_t n_frames)
	{
		if (n_frames <= cap_frames_)
			return 0;

		const uint32_t alloc_f = std::max<uint32_t>(n_frames, 4u);
		const uint64_t t_vq = static_cast<uint64_t>(alloc_f) * cfg_.vq_strides[0];
		const uint64_t L = cfg_.latent_dim();
		const uint64_t D = cfg_.decoder_dim;

		uint64_t max_elems = 0u;
		uint64_t stem_elems = 0u;
		uint64_t lat_elems = 0u;
		if (__builtin_mul_overflow(L, t_vq, &lat_elems) ||
		    __builtin_mul_overflow(D, t_vq, &stem_elems)) {
			return -EINVAL;
		}
		max_elems = std::max(lat_elems, stem_elems);

		uint64_t t_sim = t_vq;
		uint64_t eps_elems = 0u;
		for (uint32_t b = 0u; b < 4u; ++b) {
			if (__builtin_mul_overflow(t_sim, static_cast<uint64_t>(blocks_[b].stride),
			                           &t_sim)) {
				return -EINVAL;
			}
			const uint64_t c_out = blocks_[b].out_channels;
			uint64_t stage_elems = 0u;
			if (__builtin_mul_overflow(c_out, t_sim, &stage_elems) ||
			    __builtin_add_overflow(eps_elems, t_sim, &eps_elems)) {
				return -EINVAL;
			}
			max_elems = std::max(max_elems, stage_elems);
		}

		const uint64_t total_codes = static_cast<uint64_t>(alloc_f) * 7u;
		const NSUInteger max_buf_len = static_cast<NSUInteger>(rt_->max_buffer_length());
		size_t codes_bytes = 0u;
		size_t stage_bytes = 0u;
		size_t eps_bytes = 0u;
		size_t pcm_bytes = 0u;
		if (!checked_buf_bytes(total_codes, sizeof(int32_t), max_buf_len, codes_bytes) ||
		    !checked_buf_bytes(max_elems, sizeof(float), max_buf_len, stage_bytes) ||
		    !checked_buf_bytes(eps_elems, sizeof(float), max_buf_len, eps_bytes) ||
		    !checked_buf_bytes(t_sim, sizeof(float), max_buf_len, pcm_bytes)) {
			return -EINVAL;
		}

		release_scratch();
		buf_codes_ = new_shared(codes_bytes);
		buf_x_ = new_shared(stage_bytes);
		buf_a_ = new_shared(stage_bytes);
		buf_b_ = new_shared(stage_bytes);
		buf_eps_ = new_shared(eps_bytes);
		buf_pcm_ = new_shared(pcm_bytes);
		if (buf_codes_ == nil || buf_x_ == nil || buf_a_ == nil || buf_b_ == nil ||
		    buf_eps_ == nil || buf_pcm_ == nil) {
			release_scratch();
			return -ENOMEM;
		}
		cap_frames_ = alloc_f;
		return 0;
	}

	void release_scratch()
	{
		release_buf(buf_codes_);
		release_buf(buf_x_);
		release_buf(buf_a_);
		release_buf(buf_b_);
		release_buf(buf_eps_);
		release_buf(buf_pcm_);
		cap_frames_ = 0u;
	}

	void unload_impl()
	{
		@autoreleasepool {
			release_scratch();
			for (auto &b : codebooks_)
				release_buf(b);
			for (auto &c : out_proj_)
				release_conv1d(c);
			release_conv1d(stem_conv0_);
			release_conv1d(stem_conv1_);
			for (auto &blk : blocks_) {
				release_buf(blk.snake_alpha);
				release_conv_t1d(blk.conv_t);
				release_conv1d(blk.noise_linear);
				for (auto &ru : blk.res) {
					release_buf(ru.act1_alpha);
					release_conv1d(ru.conv1);
					release_buf(ru.act2_alpha);
					release_conv1d(ru.conv2);
				}
			}
			release_buf(head_alpha_);
			release_conv1d(head_conv_);
		}
		mem_bytes_ = 0u;
		ready_ = false;
	}

	void shutdown()
	{
		unload_impl();
		@autoreleasepool {
			id<MTLComputePipelineState> *all[] = {
				&psos_.rvq_lookup, &psos_.repeat_add, &psos_.conv1d,
				&psos_.conv_t1d,   &psos_.snake1d,    &psos_.noise_block,
				&psos_.res_add,    &psos_.tanh_act,
			};
			for (auto *p : all)
				release_pso(*p);
			if (rt_ != nullptr)
				rt_->release_buffer(dummy_);
			else if (dummy_ != nil) {
				[dummy_ release];
				dummy_ = nil;
			}
		}
		rt_ = nullptr;
		owned_rt_.reset();
	}

	/* ---- Dispatch helpers ---- */

	void dispatch_rvq_lookup(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> codes,
	                         size_t codes_byte_off, id<MTLBuffer> codebook,
	                         id<MTLBuffer> out_ct, uint32_t n_codes, uint32_t cb_dim,
	                         uint32_t cb_size) const
	{
		SnacRvqLookupParams p{n_codes, cb_dim, cb_size, 0u};
		const uint32_t total = n_codes * cb_dim;
		[enc setComputePipelineState:psos_.rvq_lookup];
		[enc setBuffer:codes offset:codes_byte_off atIndex:0];
		[enc setBuffer:codebook offset:0 atIndex:1];
		[enc setBuffer:out_ct offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_repeat_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                         id<MTLBuffer> dst, uint32_t channels, uint32_t src_len,
	                         uint32_t dst_len, uint32_t repeat, bool zero_dst) const
	{
		SnacRepeatAddParams p{
			channels, src_len, dst_len, repeat, zero_dst ? 1u : 0u, 0u, 0u, 0u,
		};
		[enc setComputePipelineState:psos_.repeat_add];
		[enc setBuffer:src offset:0 atIndex:0];
		[enc setBuffer:dst offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((dst_len + 255u) / 256u, channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_conv1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, const DevConv1d &c,
	                     id<MTLBuffer> out, uint32_t in_len, uint32_t out_len,
	                     uint32_t pad) const
	{
		SnacConv1dParams p{
			in_len,   out_len,    c.out_channels, c.in_channels, c.kernel_size,
			c.stride, c.dilation, c.groups,       pad,           c.b != nil ? 1u : 0u,
			0u,       0u,
		};
		[enc setComputePipelineState:psos_.conv1d];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:c.w offset:0 atIndex:1];
		[enc setBuffer:(c.b != nil ? c.b : dummy_) offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((out_len + 255u) / 256u, c.out_channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_conv_t1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                       const DevConvT1d &c, id<MTLBuffer> out, uint32_t in_len,
	                       uint32_t out_len, uint32_t pad) const
	{
		SnacConvTranspose1dParams p{
			in_len,
			out_len,
			c.in_channels,
			c.out_channels,
			c.kernel_size,
			c.stride,
			pad,
			1u,
			c.b != nil ? 1u : 0u,
			0u,
			0u,
			0u,
		};
		[enc setComputePipelineState:psos_.conv_t1d];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:c.w offset:0 atIndex:1];
		[enc setBuffer:(c.b != nil ? c.b : dummy_) offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((out_len + 255u) / 256u, c.out_channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_snake1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                      id<MTLBuffer> alpha, id<MTLBuffer> out, uint32_t channels,
	                      uint32_t len) const
	{
		SnacSnake1dParams p{channels, len, 1.0e-9f, 0u};
		[enc setComputePipelineState:psos_.snake1d];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:alpha offset:0 atIndex:1];
		[enc setBuffer:out offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((len + 255u) / 256u, channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_noise_block(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> n_scale,
	                          id<MTLBuffer> eps, size_t eps_byte_off, id<MTLBuffer> x,
	                          uint32_t channels, uint32_t len) const
	{
		SnacNoiseParams p{channels, len, 0u, 0u};
		[enc setComputePipelineState:psos_.noise_block];
		[enc setBuffer:n_scale offset:0 atIndex:0];
		[enc setBuffer:eps offset:eps_byte_off atIndex:1];
		[enc setBuffer:x offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((len + 255u) / 256u, channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_res_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                      id<MTLBuffer> dst, uint32_t count) const
	{
		TtsElemParams p{count, 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.res_add];
		[enc setBuffer:src offset:0 atIndex:0];
		[enc setBuffer:dst offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_tanh(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, id<MTLBuffer> out,
	                   uint32_t count) const
	{
		TtsElemParams p{count, 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.tanh_act];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:out offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	MetalRuntime *shared_rt_ = nullptr;
	std::unique_ptr<MetalRuntime> owned_rt_;
	MetalRuntime *rt_ = nullptr;
	id<MTLBuffer> dummy_ = nil;
	SnacPsos psos_;
	size_t mem_bytes_ = 0u;

	bool ready_ = false;
	SnacConfig cfg_;

	std::array<id<MTLBuffer>, 3> codebooks_{};
	std::array<DevConv1d, 3> out_proj_{};
	DevConv1d stem_conv0_;
	DevConv1d stem_conv1_;
	std::array<DevBlock, 4> blocks_{};
	id<MTLBuffer> head_alpha_ = nil;
	DevConv1d head_conv_;

	uint32_t cap_frames_ = 0u;
	id<MTLBuffer> buf_codes_ = nil;
	id<MTLBuffer> buf_x_ = nil;
	id<MTLBuffer> buf_a_ = nil;
	id<MTLBuffer> buf_b_ = nil;
	id<MTLBuffer> buf_eps_ = nil;
	id<MTLBuffer> buf_pcm_ = nil;
};

} /* namespace */

std::unique_ptr<SnacDecoderBackend> create_metal_snac_decoder_backend(MetalRuntime *shared_rt)
{
	auto backend = std::make_unique<MetalSnacDecoderBackend>(shared_rt);
	if (backend->init_device() != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
