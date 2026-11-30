/*
 * Cinder Stage 2b.1: engine/backend_metal.mm
 *
 * Apple Silicon Metal 4 ComputeBackend implementation (-fno-objc-arc, explicit
 * @autoreleasepool, manual retain/release) matching CpuRefBackend across:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 / Qwen3.6 (hybrid Gated DeltaNet linear + gated full attention)
 *   - GGML types: F32, F16, BF16, Q8_0, Q4_K, Q6_K
 *   - Zero-copy Stage 2a cinder_metal_buf_t hidden & per-layer state transfer
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace cinder {
namespace {

/* -------------------------------------------------------------------------- */
/* Exact kernel parameter structs (matching engine/kernels/metal_ops.metal)   */
/* -------------------------------------------------------------------------- */

struct EmbedParams {
	uint32_t n_tokens;
	uint32_t d_model;
	uint32_t row_bytes;
	uint32_t ggml_type;
};

struct RmsNormParams {
	uint32_t n_rows;
	uint32_t dim;
	float    eps;
	uint32_t x_elem_offset;
};

struct MatmulParams {
	uint32_t n_tokens;
	uint32_t K;
	uint32_t R;
	uint32_t row_bytes;
	uint32_t has_bias;
};

struct SplitQGateParams {
	uint32_t n_tokens;
	uint32_t n_heads;
	uint32_t head_dim;
};

struct RopeParams {
	uint32_t n_tokens;
	uint32_t n_heads;
	uint32_t head_dim;
	uint32_t rotary_dim;
	uint32_t pos;
	float    rope_theta;
	uint32_t rope_neox;
};

struct KvWriteParams {
	uint32_t n_tokens;
	uint32_t n_kv_heads;
	uint32_t head_dim;
	uint32_t pos;
};

struct AttnParams {
	uint32_t n_tokens;
	uint32_t n_heads;
	uint32_t n_kv_heads;
	uint32_t head_dim;
	uint32_t pos;
	uint32_t has_output_gate;
	float    scale;
};

struct ElemParams {
	uint32_t count;
};

struct Conv1dParams {
	uint32_t n_tokens;
	uint32_t qkv_dim;
	uint32_t conv_k;
};

struct DeltaNetParams {
	uint32_t n_tokens;
	uint32_t qkv_dim;
	uint32_t inner_dim;
	uint32_t k_heads;
	uint32_t v_heads;
	uint32_t k_dim;
	uint32_t v_dim;
	float    rms_eps;
};

struct CastWireParams {
	uint64_t half_offset;
	uint32_t count;
	uint32_t pad;
};

/* -------------------------------------------------------------------------- */
/* CPU dequant helpers for 1D norm / bias / conv1d weight upload              */
/* -------------------------------------------------------------------------- */

inline uint16_t read_u16_le(const uint8_t *p)
{
	return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
				     (static_cast<uint16_t>(p[1]) << 8));
}

inline float f16_to_f32(uint16_t h)
{
	uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
	uint32_t exp  = (h >> 10) & 0x1Fu;
	uint32_t mant = h & 0x3FFu;
	uint32_t bits = 0u;

	if (exp == 0u) {
		if (mant == 0u) {
			bits = sign;
		} else {
			int32_t e = 1;
			while ((mant & 0x400u) == 0u) {
				mant <<= 1;
				e--;
			}
			mant &= 0x3FFu;
			bits = sign | (static_cast<uint32_t>(e + 112) << 23) | (mant << 13);
		}
	} else if (exp == 31u) {
		bits = sign | 0x7F800000u | (mant << 13);
	} else {
		bits = sign | ((exp + 112u) << 23) | (mant << 13);
	}

	float out = 0.0f;
	std::memcpy(&out, &bits, sizeof(out));
	return out;
}

inline float bf16_to_f32(uint16_t b)
{
	uint32_t bits = static_cast<uint32_t>(b) << 16;
	float out = 0.0f;
	std::memcpy(&out, &bits, sizeof(out));
	return out;
}

inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t &d, uint8_t &m)
{
	if (j < 4) {
		d = static_cast<uint8_t>(q[j] & 63u);
		m = static_cast<uint8_t>(q[j + 4] & 63u);
	} else {
		d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
		m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
	}
}

void dequantize_row_cpu(GgmlType type, const uint8_t *row_ptr, uint64_t ne0, float *out)
{
	switch (type) {
	case GgmlType::F32:
		std::memcpy(out, row_ptr, static_cast<size_t>(ne0) * sizeof(float));
		return;
	case GgmlType::F16:
		for (uint64_t i = 0; i < ne0; i++)
			out[i] = f16_to_f32(read_u16_le(row_ptr + i * 2u));
		return;
	case GgmlType::BF16:
		for (uint64_t i = 0; i < ne0; i++)
			out[i] = bf16_to_f32(read_u16_le(row_ptr + i * 2u));
		return;
	case GgmlType::Q8_0: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 34u;
			const float d = f16_to_f32(read_u16_le(blk));
			const auto *qs = reinterpret_cast<const int8_t *>(blk + 2u);
			float *dst = out + b * 32u;
			for (int i = 0; i < 32; i++)
				dst[i] = d * static_cast<float>(qs[i]);
		}
		return;
	}
	case GgmlType::Q4_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 144u;
			const float d    = f16_to_f32(read_u16_le(blk));
			const float dmin = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qs     = blk + 16u;
			float *dst = out + b * 256u;
			for (int j = 0; j < 4; j++) {
				uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4(2 * j,     scales, sc0, m0);
				get_scale_min_k4(2 * j + 1, scales, sc1, m1);
				const float d1   = d * static_cast<float>(sc0);
				const float min1 = dmin * static_cast<float>(m0);
				const float d2   = d * static_cast<float>(sc1);
				const float min2 = dmin * static_cast<float>(m1);
				const uint8_t *q = qs + j * 32;
				float *y = dst + j * 64;
				for (int l = 0; l < 32; l++)
					y[l] = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
				for (int l = 0; l < 32; l++)
					y[32 + l] = d2 * static_cast<float>(q[l] >> 4) - min2;
			}
		}
		return;
	}
	case GgmlType::Q5_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk    = row_ptr + b * 176u;
			const float d         = f16_to_f32(read_u16_le(blk));
			const float dmin      = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qh     = blk + 16u;
			const uint8_t *qs     = blk + 48u;
			float *dst = out + b * 256u;
			uint8_t u1 = 1u, u2 = 2u;
			for (int j = 0; j < 4; j++) {
				uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4(2 * j,     scales, sc0, m0);
				get_scale_min_k4(2 * j + 1, scales, sc1, m1);
				const float d1   = d * static_cast<float>(sc0);
				const float min1 = dmin * static_cast<float>(m0);
				const float d2   = d * static_cast<float>(sc1);
				const float min2 = dmin * static_cast<float>(m1);
				const uint8_t *q = qs + j * 32;
				float *y = dst + j * 64;
				for (int l = 0; l < 32; l++)
					y[l] = d1 * static_cast<float>((q[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u)) - min1;
				for (int l = 0; l < 32; l++)
					y[32 + l] = d2 * static_cast<float>((q[l] >> 4) + ((qh[l] & u2) ? 16u : 0u)) - min2;
				u1 <<= 2;
				u2 <<= 2;
			}
		}
		return;
	}
	case GgmlType::Q6_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 210u;
			const uint8_t *ql = blk;
			const uint8_t *qh = blk + 128u;
			const auto *sc = reinterpret_cast<const int8_t *>(blk + 192u);
			const float d = f16_to_f32(read_u16_le(blk + 208u));
			float *dst = out + b * 256u;
			for (int n = 0; n < 2; n++) {
				const uint8_t *qlp = ql + n * 64;
				const uint8_t *qhp = qh + n * 32;
				const int8_t  *scp = sc + n * 8;
				float *y = dst + n * 128;
				for (int l = 0; l < 32; l++) {
					const int is = l / 16;
					const int q1 = static_cast<int>((qlp[l + 0] & 0x0Fu) |
									(((qhp[l] >> 0) & 3u) << 4)) - 32;
					const int q2 = static_cast<int>((qlp[l + 32] & 0x0Fu) |
									(((qhp[l] >> 2) & 3u) << 4)) - 32;
					const int q3 = static_cast<int>((qlp[l + 0] >> 4) |
									(((qhp[l] >> 4) & 3u) << 4)) - 32;
					const int q4 = static_cast<int>((qlp[l + 32] >> 4) |
									(((qhp[l] >> 6) & 3u) << 4)) - 32;
					y[l + 0]  = d * static_cast<float>(scp[is + 0]) * static_cast<float>(q1);
					y[l + 32] = d * static_cast<float>(scp[is + 2]) * static_cast<float>(q2);
					y[l + 64] = d * static_cast<float>(scp[is + 4]) * static_cast<float>(q3);
					y[l + 96] = d * static_cast<float>(scp[is + 6]) * static_cast<float>(q4);
				}
			}
		}
		return;
	}
	default:
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}
}

int load_tensor_f32_cpu(const TensorView *tv, std::vector<float> &out)
{
	if (!tv || !tv->data || !ggml_type_supported(tv->type))
		return -EINVAL;
	const uint64_t ne0 = tv->dims[0];
	const uint64_t nelements = tv->nelements();
	if (ne0 == 0u || (nelements % ne0) != 0u)
		return -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv->type, ne0);
	const uint64_t nrows = nelements / ne0;
	if (row_bytes == 0u || nrows * row_bytes > tv->nbytes)
		return -EINVAL;

	out.resize(static_cast<size_t>(nelements));
	for (uint64_t r = 0; r < nrows; r++)
		dequantize_row_cpu(tv->type, tv->data + r * row_bytes, ne0, out.data() + r * ne0);
	return 0;
}

int validate_matrix_tensor(const TensorView *tv, uint64_t expected_in, uint64_t expected_out)
{
	if (!tv || !tv->data || !ggml_type_supported(tv->type))
		return -EINVAL;
	if (tv->ndims < 2u || tv->dims[0] != expected_in || tv->dims[1] != expected_out)
		return -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv->type, tv->dims[0]);
	if (row_bytes == 0u || tv->dims[1] * row_bytes > tv->nbytes)
		return -EINVAL;
	return 0;
}

inline size_t align16(size_t n)
{
	return (n + 15u) & ~size_t{15u};
}

inline void release_buf(id<MTLBuffer> &buf)
{
	if (buf != nil) {
		[buf release];
		buf = nil;
	}
}

inline void release_pso(id<MTLComputePipelineState> &pso)
{
	if (pso != nil) {
		[pso release];
		pso = nil;
	}
}

bool read_file_to_string(const std::string &path, std::string &out)
{
	std::ifstream ifs(path, std::ios::in | std::ios::binary);
	if (!ifs.is_open())
		return false;
	std::ostringstream oss;
	oss << ifs.rdbuf();
	out = oss.str();
	return !out.empty();
}

std::string load_metal_kernel_source(std::string &resolved_path)
{
	std::vector<std::string> candidates;

	const char *env_path = std::getenv("CINDER_METAL_KERNELS_PATH");
	if (env_path && env_path[0] != '\0')
		candidates.emplace_back(env_path);

	candidates.emplace_back("engine/kernels/metal_ops.metal");
	candidates.emplace_back("../engine/kernels/metal_ops.metal");
	candidates.emplace_back("../../engine/kernels/metal_ops.metal");

	/* Compile-time path relative to this source file */
	std::string self_path(__FILE__);
	size_t slash = self_path.find_last_of('/');
	if (slash != std::string::npos)
		candidates.emplace_back(self_path.substr(0, slash) + "/kernels/metal_ops.metal");
	else
		candidates.emplace_back("kernels/metal_ops.metal");

	std::string src;
	for (const auto &p : candidates) {
		if (read_file_to_string(p, src)) {
			resolved_path = p;
			return src;
		}
	}
	return {};
}

/* -------------------------------------------------------------------------- */
/* Metal weight & state structs                                               */
/* -------------------------------------------------------------------------- */

struct MetalWeight {
	id<MTLBuffer> buf       = nil;
	GgmlType      type      = GgmlType::Unknown;
	uint32_t      K         = 0u;
	uint32_t      R         = 0u;
	uint32_t      row_bytes = 0u;
};

struct MetalLayerWeights {
	LayerKind kind = LayerKind::FullAttention;

	id<MTLBuffer> attn_norm_w = nil;
	id<MTLBuffer> ffn_norm_w  = nil;

	/* FullAttention */
	MetalWeight   attn_q;
	MetalWeight   attn_k;
	MetalWeight   attn_v;
	MetalWeight   attn_output;
	id<MTLBuffer> attn_q_bias      = nil;
	id<MTLBuffer> attn_k_bias      = nil;
	id<MTLBuffer> attn_v_bias      = nil;
	id<MTLBuffer> attn_output_bias = nil;
	id<MTLBuffer> attn_q_norm_w    = nil;
	id<MTLBuffer> attn_k_norm_w    = nil;
	bool          has_output_gate  = false;

	/* LinearAttention (Qwen3.5 / Qwen3.6 Gated DeltaNet) */
	MetalWeight   attn_qkv;
	MetalWeight   attn_gate;
	MetalWeight   ssm_alpha;
	MetalWeight   ssm_beta;
	MetalWeight   ssm_out;
	id<MTLBuffer> ssm_dt_bias  = nil;
	id<MTLBuffer> ssm_a        = nil;
	id<MTLBuffer> ssm_conv1d_w = nil;
	id<MTLBuffer> ssm_norm_w   = nil;

	/* SwiGLU FFN */
	MetalWeight ffn_gate;
	MetalWeight ffn_up;
	MetalWeight ffn_down;
};

struct MetalLayerState {
	/* FullAttention FP16 KV cache */
	id<MTLBuffer> k_cache  = nil;
	id<MTLBuffer> v_cache  = nil;
	size_t        kv_bytes = 0u;

	/* LinearAttention FP32 recurrent states + speculative snapshots */
	id<MTLBuffer> conv_state      = nil;
	id<MTLBuffer> delta_s         = nil;
	id<MTLBuffer> snap_conv_state = nil;
	id<MTLBuffer> snap_delta_s    = nil;
	size_t        conv_bytes      = 0u;
	size_t        s_bytes         = 0u;
};

/* -------------------------------------------------------------------------- */
/* MetalBackend implementation                                                */
/* -------------------------------------------------------------------------- */

class MetalBackend final : public ComputeBackend {
public:
	MetalBackend() = default;

	~MetalBackend() override
	{
		(void)sync();
		@autoreleasepool {
			clear_state();
			clear_scratch();
			clear_weights();
			release_buf(dummy_buf_);
			release_pipelines();
			if (library_ != nil) {
				[library_ release];
				library_ = nil;
			}
			if (queue_ != nil) {
				[queue_ release];
				queue_ = nil;
			}
			if (device_ != nil) {
				[device_ release];
				device_ = nil;
			}
		}
		if (owns_mctx_ && mctx_) {
			cinder_metal_ctx_destroy(mctx_);
			mctx_ = nullptr;
		}
	}

	int init(cinder_metal_ctx_t *mctx)
	{
		if (mctx) {
			mctx_      = mctx;
			owns_mctx_ = false;
		} else {
			int rc = cinder_metal_ctx_create(&mctx_);
			if (rc != 0 || !mctx_)
				return rc != 0 ? rc : -ENODEV;
			owns_mctx_ = true;
		}

		struct cinder_metal_device_info dinfo;
		std::memset(&dinfo, 0, sizeof(dinfo));
		if (cinder_metal_get_device_info(mctx_, &dinfo) == 0 && dinfo.name[0] != '\0')
			device_name_ = dinfo.name;
		else
			device_name_ = "Apple Silicon Metal";

		void *raw_dev   = cinder_metal_ctx_mtl_device(mctx_);
		void *raw_queue = cinder_metal_ctx_mtl_queue(mctx_);
		if (!raw_dev || !raw_queue)
			return -ENODEV;

		int rc = 0;
		@autoreleasepool {
			device_ = [static_cast<id<MTLDevice>>(raw_dev) retain];
			queue_  = [static_cast<id<MTLCommandQueue>>(raw_queue) retain];

			dummy_buf_ = [device_ newBufferWithLength:16u
							  options:MTLResourceStorageModeShared];
			if (dummy_buf_ == nil)
				return -ENOMEM;
			std::memset([dummy_buf_ contents], 0, 16u);

			rc = compile_pipelines();
		}
		return rc;
	}

	BackendKind kind() const override { return BackendKind::Metal; }
	std::string device_name() const override { return device_name_; }

	int load_model(const GgufFile &gguf,
		       const ModelConfig &cfg,
		       uint32_t layer_start,
		       uint32_t layer_end,
		       bool load_embed,
		       bool load_head) override
	{
		if (layer_start > layer_end || layer_end > cfg.n_layers)
			return -EINVAL;
		if (cfg.d_model == 0u || cfg.vocab_size == 0u)
			return -EINVAL;

		(void)sync();

		int rc = 0;
		@autoreleasepool {
			clear_state();
			clear_scratch();
			clear_weights();

			cfg_         = cfg;
			layer_start_ = layer_start;
			layer_end_   = layer_end;
			has_embed_   = load_embed;
			has_head_    = load_head;
			max_seq_len_ = 0u;
			has_any_full_   = false;
			has_any_linear_ = false;
			has_any_gate_   = false;

			if (load_embed) {
				const TensorView *emb = gguf.find_tensor("token_embd.weight");
				rc = validate_matrix_tensor(emb, cfg_.d_model, cfg_.vocab_size);
				if (rc != 0) {
					rc = emb ? rc : -ENOENT;
					goto fail;
				}
				rc = upload_matrix_weight(*emb, token_embd_);
				if (rc != 0)
					goto fail;
			}

			if (load_head) {
				const TensorView *onorm = gguf.find_tensor("output_norm.weight");
				if (!onorm) {
					rc = -ENOENT;
					goto fail;
				}
				rc = upload_f32_tensor(onorm, cfg_.d_model, output_norm_w_);
				if (rc != 0)
					goto fail;

				const TensorView *head = gguf.find_tensor("output.weight");
				bool tied_to_embed = false;
				if (!head && cfg_.tied_embeddings) {
					head = gguf.find_tensor("token_embd.weight");
					tied_to_embed = (head != nullptr && load_embed &&
							 token_embd_.buf != nil);
				}
				if (!head) {
					rc = -ENOENT;
					goto fail;
				}
				rc = validate_matrix_tensor(head, cfg_.d_model, cfg_.vocab_size);
				if (rc != 0)
					goto fail;

				if (tied_to_embed) {
					lm_head_ = token_embd_;
					[lm_head_.buf retain];
				} else {
					rc = upload_matrix_weight(*head, lm_head_);
					if (rc != 0)
						goto fail;
				}
			}

			layers_.resize(layer_end_ - layer_start_);
			for (uint32_t l = layer_start_; l < layer_end_; l++) {
				rc = load_layer(gguf, l, layers_[l - layer_start_]);
				if (rc != 0)
					goto fail;
			}

			return 0;

		fail:
			clear_weights();
			return rc;
		}
	}

	int alloc_state(uint32_t max_seq_len) override
	{
		if (max_seq_len == 0u)
			return -EINVAL;

		(void)sync();

		@autoreleasepool {
			clear_state();
			max_seq_len_ = max_seq_len;
			states_.resize(layers_.size());

			const size_t kv_bytes = static_cast<size_t>(max_seq_len) *
						cfg_.n_kv_heads * cfg_.head_dim * sizeof(uint16_t);
			const size_t conv_hist = (cfg_.ssm_conv_kernel > 1u)
						 ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
						 : 0u;
			const size_t conv_bytes = static_cast<size_t>(cfg_.ssm_qkv_dim) *
						  conv_hist * sizeof(float);
			const size_t s_bytes = static_cast<size_t>(cfg_.ssm_val_heads) *
					       cfg_.ssm_key_dim * cfg_.ssm_val_dim * sizeof(float);

			for (size_t idx = 0; idx < layers_.size(); idx++) {
				auto &st = states_[idx];
				if (layers_[idx].kind == LayerKind::FullAttention) {
					st.kv_bytes = kv_bytes;
					if (kv_bytes > 0u) {
						st.k_cache = alloc_zero_buf(kv_bytes);
						st.v_cache = alloc_zero_buf(kv_bytes);
						if (st.k_cache == nil || st.v_cache == nil) {
							clear_state();
							return -ENOMEM;
						}
					}
				} else {
					st.conv_bytes = conv_bytes;
					st.s_bytes    = s_bytes;
					if (conv_bytes > 0u) {
						st.conv_state      = alloc_zero_buf(conv_bytes);
						st.snap_conv_state = alloc_zero_buf(conv_bytes);
						if (st.conv_state == nil || st.snap_conv_state == nil) {
							clear_state();
							return -ENOMEM;
						}
					}
					if (s_bytes > 0u) {
						st.delta_s      = alloc_zero_buf(s_bytes);
						st.snap_delta_s = alloc_zero_buf(s_bytes);
						if (st.delta_s == nil || st.snap_delta_s == nil) {
							clear_state();
							return -ENOMEM;
						}
					}
				}
			}
		}

		return 0;
	}

	void reset_state() override
	{
		(void)sync();
		@autoreleasepool {
			for (auto &st : states_) {
				if (st.k_cache != nil && st.kv_bytes > 0u)
					std::memset([st.k_cache contents], 0, st.kv_bytes);
				if (st.v_cache != nil && st.kv_bytes > 0u)
					std::memset([st.v_cache contents], 0, st.kv_bytes);
				if (st.conv_state != nil && st.conv_bytes > 0u)
					std::memset([st.conv_state contents], 0, st.conv_bytes);
				if (st.snap_conv_state != nil && st.conv_bytes > 0u)
					std::memset([st.snap_conv_state contents], 0, st.conv_bytes);
				if (st.delta_s != nil && st.s_bytes > 0u)
					std::memset([st.delta_s contents], 0, st.s_bytes);
				if (st.snap_delta_s != nil && st.s_bytes > 0u)
					std::memset([st.snap_delta_s contents], 0, st.s_bytes);
			}
		}
	}

	int snapshot_recurrent_state() override
	{
		return copy_recurrent_states(true);
	}

	int rollback_recurrent_state() override
	{
		return copy_recurrent_states(false);
	}

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		if (!has_embed_ || !token_ids || n_tokens == 0u || token_embd_.buf == nil)
			return -EINVAL;

		for (uint32_t t = 0; t < n_tokens; t++) {
			int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
		}

		int rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;

		const size_t ids_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
		const bool use_inline_bytes = (ids_bytes <= 4096u);
		if (!use_inline_bytes) {
			rc = sync();
			if (rc != 0)
				return rc;
		}

		@autoreleasepool {
			if (!use_inline_bytes)
				std::memcpy([token_ids_buf_ contents], token_ids, ids_bytes);

			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			EmbedParams p{};
			p.n_tokens  = n_tokens;
			p.d_model   = cfg_.d_model;
			p.row_bytes = token_embd_.row_bytes;
			p.ggml_type = static_cast<uint32_t>(token_embd_.type);

			[enc setComputePipelineState:pso_embed_];
			[enc setBuffer:token_embd_.buf offset:0 atIndex:0];
			if (use_inline_bytes)
				[enc setBytes:token_ids length:static_cast<NSUInteger>(ids_bytes) atIndex:1];
			else
				[enc setBuffer:token_ids_buf_ offset:0 atIndex:1];
			[enc setBuffer:hidden_buf_ offset:0 atIndex:2];
			[enc setBytes:&p length:sizeof(p) atIndex:3];

			[enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
			[enc endEncoding];
			[cb commit];
			track_cb(cb);
		}
		return 0;
	}

	int run_layer_range(uint32_t layer_start,
			    uint32_t layer_end,
			    uint32_t pos,
			    uint32_t n_tokens) override
	{
		if (layer_start < layer_start_ || layer_end > layer_end_ ||
		    layer_start > layer_end || n_tokens == 0u)
			return -EINVAL;
		if (states_.size() != layers_.size())
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || hidden_buf_ == nil)
			return -EINVAL;
		if (layer_start == layer_end)
			return 0;

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			for (uint32_t l = layer_start; l < layer_end; l++) {
				const size_t idx = l - layer_start_;
				const auto &lw = layers_[idx];
				auto &st = states_[idx];

				/* Pre-attention RMSNorm */
				encode_rmsnorm(enc, hidden_buf_, 0u, lw.attn_norm_w, x_norm_buf_,
					       n_tokens, cfg_.d_model, cfg_.rms_eps);

				if (lw.kind == LayerKind::FullAttention) {
					encode_full_attention(enc, lw, st, pos, n_tokens);
				} else {
					encode_linear_attention(enc, lw, st, n_tokens);
				}

				/* Post-attention RMSNorm + SwiGLU FFN */
				encode_rmsnorm(enc, hidden_buf_, 0u, lw.ffn_norm_w, x_norm_buf_,
					       n_tokens, cfg_.d_model, cfg_.rms_eps);
				encode_swiglu_ffn(enc, lw, n_tokens);
			}

			[enc endEncoding];
			[cb commit];
			track_cb(cb);
		}

		return 0;
	}

	int final_norm_and_lm_head(uint32_t n_tokens,
				   bool last_token_only,
				   float *logits_out) override
	{
		if (!has_head_ || !logits_out || n_tokens == 0u ||
		    output_norm_w_ == nil || lm_head_.buf == nil)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || hidden_buf_ == nil)
			return -EINVAL;

		const uint32_t first_t    = last_token_only ? (n_tokens - 1u) : 0u;
		const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
		const size_t logits_bytes = static_cast<size_t>(out_tokens) *
					    cfg_.vocab_size * sizeof(float);

		int rc = ensure_logits_buf(logits_bytes);
		if (rc != 0)
			return rc;

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			encode_rmsnorm(enc,
				       hidden_buf_,
				       first_t * cfg_.d_model,
				       output_norm_w_,
				       x_norm_buf_,
				       out_tokens,
				       cfg_.d_model,
				       cfg_.rms_eps);

			encode_matmul(enc, x_norm_buf_, out_tokens, lm_head_, nil, logits_buf_);

			[enc endEncoding];
			rc = commit_and_wait(cb);
			if (rc == 0)
				std::memcpy(logits_out, [logits_buf_ contents], logits_bytes);
		}
		return rc;
	}

	int write_hidden_to_shared(cinder_metal_buf_t *shared,
				   size_t byte_offset,
				   uint32_t n_tokens,
				   bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || cfg_.d_model == 0u)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || hidden_buf_ == nil)
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.mtl_buffer)
			return rc != 0 ? rc : -EIO;

		const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;
		if (!wire_f32 && (byte_offset & 1u) != 0u)
			return -EINVAL;

		@autoreleasepool {
			id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			if (wire_f32) {
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				if (blit == nil)
					return -ENOMEM;
				[blit copyFromBuffer:hidden_buf_
					sourceOffset:0u
					    toBuffer:shared_mtl
				   destinationOffset:static_cast<NSUInteger>(byte_offset)
						size:static_cast<NSUInteger>(n_bytes)];
				[blit endEncoding];
			} else {
				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				if (enc == nil)
					return -ENOMEM;
				CastWireParams p{};
				p.half_offset = static_cast<uint64_t>(byte_offset >> 1);
				p.count       = static_cast<uint32_t>(n_elems);
				p.pad         = 0u;
				[enc setComputePipelineState:pso_pack_f16_];
				[enc setBuffer:hidden_buf_ offset:0 atIndex:0];
				[enc setBuffer:shared_mtl offset:0 atIndex:1];
				[enc setBytes:&p length:sizeof(p) atIndex:2];
				dispatch_1d(enc, pso_pack_f16_, static_cast<uint32_t>(n_elems));
				[enc endEncoding];
			}

			rc = commit_and_wait(cb);
		}
		return rc;
	}

	int read_hidden_from_shared(cinder_metal_buf_t *shared,
				    size_t byte_offset,
				    uint32_t n_tokens,
				    bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || cfg_.d_model == 0u)
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.mtl_buffer)
			return rc != 0 ? rc : -EIO;

		const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;
		if (!wire_f32 && (byte_offset & 1u) != 0u)
			return -EINVAL;

		rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;

		@autoreleasepool {
			id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			if (wire_f32) {
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				if (blit == nil)
					return -ENOMEM;
				[blit copyFromBuffer:shared_mtl
					sourceOffset:static_cast<NSUInteger>(byte_offset)
					    toBuffer:hidden_buf_
				   destinationOffset:0u
						size:static_cast<NSUInteger>(n_bytes)];
				[blit endEncoding];
			} else {
				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				if (enc == nil)
					return -ENOMEM;
				CastWireParams p{};
				p.half_offset = static_cast<uint64_t>(byte_offset >> 1);
				p.count       = static_cast<uint32_t>(n_elems);
				p.pad         = 0u;
				[enc setComputePipelineState:pso_unpack_f16_];
				[enc setBuffer:shared_mtl offset:0 atIndex:0];
				[enc setBuffer:hidden_buf_ offset:0 atIndex:1];
				[enc setBytes:&p length:sizeof(p) atIndex:2];
				dispatch_1d(enc, pso_unpack_f16_, static_cast<uint32_t>(n_elems));
				[enc endEncoding];
			}

			rc = commit_and_wait(cb);
		}
		return rc;
	}

	size_t layer_state_bytes(uint32_t layer, uint32_t n_tokens) const override
	{
		if (layer >= cfg_.n_layers)
			return 0u;
		if (cfg_.layer_kind(layer) == LayerKind::FullAttention) {
			return 2u * static_cast<size_t>(n_tokens) *
			       cfg_.n_kv_heads * cfg_.head_dim * sizeof(uint16_t);
		}
		const size_t conv_hist = (cfg_.ssm_conv_kernel > 1u)
					 ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
					 : 0u;
		const size_t conv_elems = static_cast<size_t>(cfg_.ssm_qkv_dim) * conv_hist;
		const size_t s_elems = static_cast<size_t>(cfg_.ssm_val_heads) *
				       cfg_.ssm_key_dim * cfg_.ssm_val_dim;
		return (conv_elems + s_elems) * sizeof(float);
	}

	int export_layer_state(uint32_t layer,
			       uint32_t pos_start,
			       uint32_t n_tokens,
			       cinder_metal_buf_t *shared,
			       size_t byte_offset) override
	{
		return transfer_layer_state(layer, pos_start, n_tokens, shared, byte_offset, true);
	}

	int import_layer_state(uint32_t layer,
			       uint32_t pos_start,
			       uint32_t n_tokens,
			       cinder_metal_buf_t *shared,
			       size_t byte_offset) override
	{
		return transfer_layer_state(layer, pos_start, n_tokens, shared, byte_offset, false);
	}

	int sync() override
	{
		int rc = 0;
		@autoreleasepool {
			if (last_cb_ != nil) {
				[last_cb_ waitUntilCompleted];
				if ([last_cb_ status] != MTLCommandBufferStatusCompleted)
					rc = -EIO;
				[last_cb_ release];
				last_cb_ = nil;
			}
		}
		return rc;
	}

private:
	/* ------------------------------------------------------------------ */
	/* Pipeline compilation & teardown                                    */
	/* ------------------------------------------------------------------ */

	id<MTLComputePipelineState> make_pso(const char *fn_name)
	{
		NSString *name = [NSString stringWithUTF8String:fn_name];
		id<MTLFunction> fn = [library_ newFunctionWithName:name];
		if (fn == nil) {
			std::fprintf(stderr, "MetalBackend: kernel function '%s' not found\n", fn_name);
			return nil;
		}
		NSError *err = nil;
		id<MTLComputePipelineState> pso =
			[device_ newComputePipelineStateWithFunction:fn error:&err];
		[fn release];
		if (pso == nil) {
			const char *desc = err != nil ? [[err localizedDescription] UTF8String]
						      : "unknown error";
			std::fprintf(stderr, "MetalBackend: PSO '%s' failed: %s\n", fn_name, desc);
		}
		return pso;
	}

	int compile_pipelines()
	{
		std::string resolved_path;
		std::string src = load_metal_kernel_source(resolved_path);
		if (src.empty()) {
			std::fprintf(stderr,
				     "MetalBackend: could not locate engine/kernels/metal_ops.metal "
				     "(set CINDER_METAL_KERNELS_PATH to override)\n");
			return -ENOENT;
		}

		NSString *ns_src = [NSString stringWithUTF8String:src.c_str()];
		if (ns_src == nil)
			return -EINVAL;

		NSError *err = nil;
		library_ = [device_ newLibraryWithSource:ns_src options:nil error:&err];
		if (library_ == nil) {
			const char *desc = err != nil ? [[err localizedDescription] UTF8String]
						      : "Metal library compile failed";
			std::fprintf(stderr, "MetalBackend: compiling %s failed:\n%s\n",
				     resolved_path.c_str(), desc);
			return -EINVAL;
		}

		pso_embed_       = make_pso("embed_lookup");
		pso_rmsnorm_     = make_pso("rmsnorm");
		pso_matmul_f32_  = make_pso("matmul_f32");
		pso_matmul_f16_  = make_pso("matmul_f16");
		pso_matmul_bf16_ = make_pso("matmul_bf16");
		pso_matmul_q8_0_ = make_pso("matmul_q8_0");
		pso_matmul_q4_k_ = make_pso("matmul_q4_k");
		pso_matmul_q5_k_ = make_pso("matmul_q5_k");
		pso_matmul_q6_k_ = make_pso("matmul_q6_k");
		pso_split_q_     = make_pso("split_q_gate");
		pso_rope_        = make_pso("rope_apply");
		pso_kv_write_    = make_pso("kv_cache_write");
		pso_gqa_attn_    = make_pso("gqa_attention");
		pso_swiglu_      = make_pso("swiglu_mul");
		pso_add_res_     = make_pso("add_residual");
		pso_conv1d_      = make_pso("deltanet_conv1d_silu");
		pso_deltanet_    = make_pso("deltanet_recurrence_norm");
		pso_pack_f16_    = make_pso("pack_fp32_to_fp16");
		pso_unpack_f16_  = make_pso("unpack_fp16_to_fp32");

		if (!pso_embed_ || !pso_rmsnorm_ ||
		    !pso_matmul_f32_ || !pso_matmul_f16_ || !pso_matmul_bf16_ ||
		    !pso_matmul_q8_0_ || !pso_matmul_q4_k_ || !pso_matmul_q5_k_ || !pso_matmul_q6_k_ ||
		    !pso_split_q_ || !pso_rope_ || !pso_kv_write_ || !pso_gqa_attn_ ||
		    !pso_swiglu_ || !pso_add_res_ || !pso_conv1d_ || !pso_deltanet_ ||
		    !pso_pack_f16_ || !pso_unpack_f16_) {
			release_pipelines();
			return -EINVAL;
		}

		return 0;
	}

	void release_pipelines()
	{
		release_pso(pso_embed_);
		release_pso(pso_rmsnorm_);
		release_pso(pso_matmul_f32_);
		release_pso(pso_matmul_f16_);
		release_pso(pso_matmul_bf16_);
		release_pso(pso_matmul_q8_0_);
		release_pso(pso_matmul_q4_k_);
		release_pso(pso_matmul_q5_k_);
		release_pso(pso_matmul_q6_k_);
		release_pso(pso_split_q_);
		release_pso(pso_rope_);
		release_pso(pso_kv_write_);
		release_pso(pso_gqa_attn_);
		release_pso(pso_swiglu_);
		release_pso(pso_add_res_);
		release_pso(pso_conv1d_);
		release_pso(pso_deltanet_);
		release_pso(pso_pack_f16_);
		release_pso(pso_unpack_f16_);
	}

	/* ------------------------------------------------------------------ */
	/* Buffer allocation & cleanup helpers                                */
	/* ------------------------------------------------------------------ */

	id<MTLBuffer> alloc_shared_buf(size_t bytes)
	{
		if (bytes == 0u)
			bytes = 16u;
		return [device_ newBufferWithLength:static_cast<NSUInteger>(bytes)
					    options:MTLResourceStorageModeShared];
	}

	id<MTLBuffer> alloc_zero_buf(size_t bytes)
	{
		id<MTLBuffer> b = alloc_shared_buf(bytes);
		if (b != nil && bytes > 0u)
			std::memset([b contents], 0, bytes);
		return b;
	}

	id<MTLBuffer> upload_raw_buf(const void *data, size_t bytes)
	{
		if (!data || bytes == 0u)
			return nil;
		return [device_ newBufferWithBytes:data
					    length:static_cast<NSUInteger>(bytes)
					   options:MTLResourceStorageModeShared];
	}

	int upload_matrix_weight(const TensorView &tv, MetalWeight &out)
	{
		const size_t row_bytes = ggml_row_nbytes(tv.type, tv.dims[0]);
		const size_t total_bytes = static_cast<size_t>(tv.dims[1]) * row_bytes;
		if (row_bytes == 0u || total_bytes == 0u || total_bytes > tv.nbytes)
			return -EINVAL;
		id<MTLBuffer> buf = upload_raw_buf(tv.data, total_bytes);
		if (buf == nil)
			return -ENOMEM;
		out.buf       = buf;
		out.type      = tv.type;
		out.K         = static_cast<uint32_t>(tv.dims[0]);
		out.R         = static_cast<uint32_t>(tv.dims[1]);
		out.row_bytes = static_cast<uint32_t>(row_bytes);
		return 0;
	}

	int upload_f32_tensor(const TensorView *tv, size_t expected_elems, id<MTLBuffer> &out_buf)
	{
		std::vector<float> tmp;
		int rc = load_tensor_f32_cpu(tv, tmp);
		if (rc != 0)
			return rc;
		if (expected_elems > 0u && tmp.size() != expected_elems)
			return -EINVAL;
		id<MTLBuffer> buf = upload_raw_buf(tmp.data(), tmp.size() * sizeof(float));
		if (buf == nil)
			return -ENOMEM;
		out_buf = buf;
		return 0;
	}

	void release_weight(MetalWeight &w)
	{
		release_buf(w.buf);
		w.type      = GgmlType::Unknown;
		w.K         = 0u;
		w.R         = 0u;
		w.row_bytes = 0u;
	}

	void clear_weights()
	{
		release_weight(token_embd_);
		release_weight(lm_head_);
		release_buf(output_norm_w_);

		for (auto &lw : layers_) {
			release_buf(lw.attn_norm_w);
			release_buf(lw.ffn_norm_w);
			release_weight(lw.attn_q);
			release_weight(lw.attn_k);
			release_weight(lw.attn_v);
			release_weight(lw.attn_output);
			release_buf(lw.attn_q_bias);
			release_buf(lw.attn_k_bias);
			release_buf(lw.attn_v_bias);
			release_buf(lw.attn_output_bias);
			release_buf(lw.attn_q_norm_w);
			release_buf(lw.attn_k_norm_w);
			release_weight(lw.attn_qkv);
			release_weight(lw.attn_gate);
			release_weight(lw.ssm_alpha);
			release_weight(lw.ssm_beta);
			release_weight(lw.ssm_out);
			release_buf(lw.ssm_dt_bias);
			release_buf(lw.ssm_a);
			release_buf(lw.ssm_conv1d_w);
			release_buf(lw.ssm_norm_w);
			release_weight(lw.ffn_gate);
			release_weight(lw.ffn_up);
			release_weight(lw.ffn_down);
		}
		layers_.clear();
	}

	void clear_state()
	{
		for (auto &st : states_) {
			release_buf(st.k_cache);
			release_buf(st.v_cache);
			release_buf(st.conv_state);
			release_buf(st.delta_s);
			release_buf(st.snap_conv_state);
			release_buf(st.snap_delta_s);
		}
		states_.clear();
		max_seq_len_ = 0u;
	}

	void clear_scratch()
	{
		release_buf(token_ids_buf_);
		release_buf(hidden_buf_);
		release_buf(x_norm_buf_);
		release_buf(proj_buf_);
		release_buf(q_raw_buf_);
		release_buf(q_buf_);
		release_buf(gate_buf_);
		release_buf(k_buf_);
		release_buf(v_buf_);
		release_buf(attn_out_buf_);
		release_buf(lin_qkv_buf_);
		release_buf(lin_qkv_conv_buf_);
		release_buf(lin_z_buf_);
		release_buf(lin_a_buf_);
		release_buf(lin_b_buf_);
		release_buf(lin_y_buf_);
		release_buf(ffn_gate_buf_);
		release_buf(ffn_up_buf_);
		release_buf(logits_buf_);
		scratch_tokens_ = 0u;
		logits_cap_     = 0u;
	}

	int ensure_scratch(uint32_t n_tokens)
	{
		if (n_tokens <= scratch_tokens_ && hidden_buf_ != nil)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;

		const uint32_t cap = std::max<uint32_t>(128u, n_tokens);
		const size_t d     = cfg_.d_model;
		const size_t d_ff  = cfg_.d_ff;
		const size_t q_dim = static_cast<size_t>(cfg_.n_heads) * cfg_.head_dim;
		const size_t kv_dim = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;

		@autoreleasepool {
			release_buf(token_ids_buf_);
			release_buf(hidden_buf_);
			release_buf(x_norm_buf_);
			release_buf(proj_buf_);
			release_buf(q_raw_buf_);
			release_buf(q_buf_);
			release_buf(gate_buf_);
			release_buf(k_buf_);
			release_buf(v_buf_);
			release_buf(attn_out_buf_);
			release_buf(lin_qkv_buf_);
			release_buf(lin_qkv_conv_buf_);
			release_buf(lin_z_buf_);
			release_buf(lin_a_buf_);
			release_buf(lin_b_buf_);
			release_buf(lin_y_buf_);
			release_buf(ffn_gate_buf_);
			release_buf(ffn_up_buf_);
			scratch_tokens_ = 0u;

			token_ids_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * sizeof(int32_t));
			hidden_buf_    = alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
			x_norm_buf_    = alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
			proj_buf_      = alloc_shared_buf(static_cast<size_t>(cap) * d * sizeof(float));
			if (!token_ids_buf_ || !hidden_buf_ || !x_norm_buf_ || !proj_buf_)
				return -ENOMEM;

			if (d_ff > 0u && !layers_.empty()) {
				ffn_gate_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * d_ff * sizeof(float));
				ffn_up_buf_   = alloc_shared_buf(static_cast<size_t>(cap) * d_ff * sizeof(float));
				if (!ffn_gate_buf_ || !ffn_up_buf_)
					return -ENOMEM;
			}

			if (has_any_full_) {
				const size_t q_raw_dim = has_any_gate_ ? (2u * q_dim) : q_dim;
				q_raw_buf_    = alloc_shared_buf(static_cast<size_t>(cap) * q_raw_dim * sizeof(float));
				k_buf_        = alloc_shared_buf(static_cast<size_t>(cap) * kv_dim * sizeof(float));
				v_buf_        = alloc_shared_buf(static_cast<size_t>(cap) * kv_dim * sizeof(float));
				attn_out_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * q_dim * sizeof(float));
				if (!q_raw_buf_ || !k_buf_ || !v_buf_ || !attn_out_buf_)
					return -ENOMEM;
				if (has_any_gate_) {
					q_buf_    = alloc_shared_buf(static_cast<size_t>(cap) * q_dim * sizeof(float));
					gate_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * q_dim * sizeof(float));
					if (!q_buf_ || !gate_buf_)
						return -ENOMEM;
				}
			}

			if (has_any_linear_) {
				const size_t qkv_d   = cfg_.ssm_qkv_dim;
				const size_t inner_d = cfg_.ssm_inner_dim;
				const size_t vh      = cfg_.ssm_val_heads;
				lin_qkv_buf_      = alloc_shared_buf(static_cast<size_t>(cap) * qkv_d * sizeof(float));
				lin_qkv_conv_buf_ = alloc_shared_buf(static_cast<size_t>(cap) * qkv_d * sizeof(float));
				lin_z_buf_        = alloc_shared_buf(static_cast<size_t>(cap) * inner_d * sizeof(float));
				lin_a_buf_        = alloc_shared_buf(static_cast<size_t>(cap) * vh * sizeof(float));
				lin_b_buf_        = alloc_shared_buf(static_cast<size_t>(cap) * vh * sizeof(float));
				lin_y_buf_        = alloc_shared_buf(static_cast<size_t>(cap) * inner_d * sizeof(float));
				if (!lin_qkv_buf_ || !lin_qkv_conv_buf_ || !lin_z_buf_ ||
				    !lin_a_buf_ || !lin_b_buf_ || !lin_y_buf_)
					return -ENOMEM;
			}

			scratch_tokens_ = cap;
		}
		return 0;
	}

	int ensure_logits_buf(size_t needed_bytes)
	{
		if (needed_bytes <= logits_cap_ && logits_buf_ != nil)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;

		@autoreleasepool {
			release_buf(logits_buf_);
			logits_cap_ = 0u;
			logits_buf_ = alloc_shared_buf(needed_bytes);
			if (logits_buf_ == nil)
				return -ENOMEM;
			logits_cap_ = needed_bytes;
		}
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Per-layer weight loader                                            */
	/* ------------------------------------------------------------------ */

	int load_layer(const GgufFile &gguf, uint32_t l, MetalLayerWeights &lw)
	{
		const std::string pfx = "blk." + std::to_string(l) + ".";
		lw.kind = cfg_.layer_kind(l);

		const TensorView *anorm = gguf.find_tensor(pfx + "attn_norm.weight");
		if (!anorm)
			return -ENOENT;
		int rc = upload_f32_tensor(anorm, cfg_.d_model, lw.attn_norm_w);
		if (rc != 0)
			return rc;

		const TensorView *fnorm = gguf.find_tensor(pfx + "ffn_norm.weight");
		if (!fnorm)
			fnorm = gguf.find_tensor(pfx + "post_attention_norm.weight");
		if (!fnorm)
			return -ENOENT;
		rc = upload_f32_tensor(fnorm, cfg_.d_model, lw.ffn_norm_w);
		if (rc != 0)
			return rc;

		if (lw.kind == LayerKind::FullAttention) {
			has_any_full_ = true;
			if (cfg_.n_heads == 0u || cfg_.n_kv_heads == 0u || cfg_.head_dim == 0u)
				return -EINVAL;
			const uint64_t q_dim  = static_cast<uint64_t>(cfg_.n_heads) * cfg_.head_dim;
			const uint64_t kv_dim = static_cast<uint64_t>(cfg_.n_kv_heads) * cfg_.head_dim;

			const TensorView *wq = gguf.find_tensor(pfx + "attn_q.weight");
			const TensorView *wk = gguf.find_tensor(pfx + "attn_k.weight");
			const TensorView *wv = gguf.find_tensor(pfx + "attn_v.weight");
			const TensorView *wo = gguf.find_tensor(pfx + "attn_output.weight");
			if (!wq || !wk || !wv || !wo)
				return -ENOENT;

			lw.has_output_gate = (wq->dims[1] == 2u * q_dim);
			if (lw.has_output_gate)
				has_any_gate_ = true;
			const uint64_t expected_q_out = lw.has_output_gate ? (2u * q_dim) : q_dim;
			if (validate_matrix_tensor(wq, cfg_.d_model, expected_q_out) != 0 ||
			    validate_matrix_tensor(wk, cfg_.d_model, kv_dim) != 0 ||
			    validate_matrix_tensor(wv, cfg_.d_model, kv_dim) != 0 ||
			    validate_matrix_tensor(wo, q_dim, cfg_.d_model) != 0)
				return -EINVAL;

			if ((rc = upload_matrix_weight(*wq, lw.attn_q)) != 0 ||
			    (rc = upload_matrix_weight(*wk, lw.attn_k)) != 0 ||
			    (rc = upload_matrix_weight(*wv, lw.attn_v)) != 0 ||
			    (rc = upload_matrix_weight(*wo, lw.attn_output)) != 0)
				return rc;

			if (const TensorView *bq = gguf.find_tensor(pfx + "attn_q.bias")) {
				if ((rc = upload_f32_tensor(bq, static_cast<size_t>(expected_q_out),
							    lw.attn_q_bias)) != 0)
					return rc;
			}
			if (const TensorView *bk = gguf.find_tensor(pfx + "attn_k.bias")) {
				if ((rc = upload_f32_tensor(bk, static_cast<size_t>(kv_dim),
							    lw.attn_k_bias)) != 0)
					return rc;
			}
			if (const TensorView *bv = gguf.find_tensor(pfx + "attn_v.bias")) {
				if ((rc = upload_f32_tensor(bv, static_cast<size_t>(kv_dim),
							    lw.attn_v_bias)) != 0)
					return rc;
			}
			if (const TensorView *bo = gguf.find_tensor(pfx + "attn_output.bias")) {
				if ((rc = upload_f32_tensor(bo, cfg_.d_model,
							    lw.attn_output_bias)) != 0)
					return rc;
			}
			if (const TensorView *qn = gguf.find_tensor(pfx + "attn_q_norm.weight")) {
				if ((rc = upload_f32_tensor(qn, cfg_.head_dim,
							    lw.attn_q_norm_w)) != 0)
					return rc;
			}
			if (const TensorView *kn = gguf.find_tensor(pfx + "attn_k_norm.weight")) {
				if ((rc = upload_f32_tensor(kn, cfg_.head_dim,
							    lw.attn_k_norm_w)) != 0)
					return rc;
			}
		} else {
			has_any_linear_ = true;
			if (cfg_.ssm_key_heads == 0u || cfg_.ssm_val_heads == 0u ||
			    cfg_.ssm_key_dim == 0u || cfg_.ssm_val_dim == 0u ||
			    cfg_.ssm_conv_kernel == 0u)
				return -EINVAL;
			const uint64_t expect_qkv =
				2u * static_cast<uint64_t>(cfg_.ssm_key_heads) * cfg_.ssm_key_dim +
				static_cast<uint64_t>(cfg_.ssm_val_heads) * cfg_.ssm_val_dim;
			const uint64_t expect_inner =
				static_cast<uint64_t>(cfg_.ssm_val_heads) * cfg_.ssm_val_dim;
			if (cfg_.ssm_qkv_dim != expect_qkv || cfg_.ssm_inner_dim != expect_inner)
				return -EINVAL;

			const TensorView *qkv   = gguf.find_tensor(pfx + "attn_qkv.weight");
			const TensorView *gate  = gguf.find_tensor(pfx + "attn_gate.weight");
			const TensorView *alpha = gguf.find_tensor(pfx + "ssm_alpha.weight");
			const TensorView *beta  = gguf.find_tensor(pfx + "ssm_beta.weight");
			const TensorView *dt_b  = gguf.find_tensor(pfx + "ssm_dt.bias");
			const TensorView *ssm_a = gguf.find_tensor(pfx + "ssm_a");
			const TensorView *conv  = gguf.find_tensor(pfx + "ssm_conv1d.weight");
			const TensorView *snorm = gguf.find_tensor(pfx + "ssm_norm.weight");
			const TensorView *sout  = gguf.find_tensor(pfx + "ssm_out.weight");
			if (!qkv || !gate || !alpha || !beta || !dt_b || !ssm_a ||
			    !conv || !snorm || !sout)
				return -ENOENT;

			if (validate_matrix_tensor(qkv, cfg_.d_model, cfg_.ssm_qkv_dim) != 0 ||
			    validate_matrix_tensor(gate, cfg_.d_model, cfg_.ssm_inner_dim) != 0 ||
			    validate_matrix_tensor(alpha, cfg_.d_model, cfg_.ssm_val_heads) != 0 ||
			    validate_matrix_tensor(beta, cfg_.d_model, cfg_.ssm_val_heads) != 0 ||
			    validate_matrix_tensor(sout, cfg_.ssm_inner_dim, cfg_.d_model) != 0)
				return -EINVAL;

			if ((rc = upload_matrix_weight(*qkv, lw.attn_qkv)) != 0 ||
			    (rc = upload_matrix_weight(*gate, lw.attn_gate)) != 0 ||
			    (rc = upload_matrix_weight(*alpha, lw.ssm_alpha)) != 0 ||
			    (rc = upload_matrix_weight(*beta, lw.ssm_beta)) != 0 ||
			    (rc = upload_matrix_weight(*sout, lw.ssm_out)) != 0)
				return rc;

			if ((rc = upload_f32_tensor(dt_b, cfg_.ssm_val_heads, lw.ssm_dt_bias)) != 0 ||
			    (rc = upload_f32_tensor(ssm_a, cfg_.ssm_val_heads, lw.ssm_a)) != 0 ||
			    (rc = upload_f32_tensor(snorm, cfg_.ssm_val_dim, lw.ssm_norm_w)) != 0)
				return rc;

			std::vector<float> conv_raw;
			if (load_tensor_f32_cpu(conv, conv_raw) != 0 ||
			    conv_raw.size() != static_cast<size_t>(cfg_.ssm_conv_kernel) * cfg_.ssm_qkv_dim)
				return -EINVAL;

			std::vector<float> conv_ordered;
			if (conv->dims[0] == cfg_.ssm_conv_kernel) {
				conv_ordered = std::move(conv_raw);
			} else if (conv->dims[0] == cfg_.ssm_qkv_dim &&
				   conv->dims[1] == cfg_.ssm_conv_kernel) {
				conv_ordered.resize(conv_raw.size());
				for (uint32_t c = 0; c < cfg_.ssm_qkv_dim; c++) {
					for (uint32_t m = 0; m < cfg_.ssm_conv_kernel; m++) {
						conv_ordered[static_cast<size_t>(c) * cfg_.ssm_conv_kernel + m] =
							conv_raw[static_cast<size_t>(m) * cfg_.ssm_qkv_dim + c];
					}
				}
			} else {
				return -EINVAL;
			}

			lw.ssm_conv1d_w = upload_raw_buf(conv_ordered.data(),
							 conv_ordered.size() * sizeof(float));
			if (lw.ssm_conv1d_w == nil)
				return -ENOMEM;
		}

		const TensorView *fg = gguf.find_tensor(pfx + "ffn_gate.weight");
		const TensorView *fu = gguf.find_tensor(pfx + "ffn_up.weight");
		const TensorView *fd = gguf.find_tensor(pfx + "ffn_down.weight");
		if (!fg || !fu || !fd)
			return -ENOENT;
		if (validate_matrix_tensor(fg, cfg_.d_model, cfg_.d_ff) != 0 ||
		    validate_matrix_tensor(fu, cfg_.d_model, cfg_.d_ff) != 0 ||
		    validate_matrix_tensor(fd, cfg_.d_ff, cfg_.d_model) != 0)
			return -EINVAL;

		if ((rc = upload_matrix_weight(*fg, lw.ffn_gate)) != 0 ||
		    (rc = upload_matrix_weight(*fu, lw.ffn_up)) != 0 ||
		    (rc = upload_matrix_weight(*fd, lw.ffn_down)) != 0)
			return rc;

		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Command buffer tracking helpers                                    */
	/* ------------------------------------------------------------------ */

	void track_cb(id<MTLCommandBuffer> cb)
	{
		if (last_cb_ != nil) {
			[last_cb_ release];
			last_cb_ = nil;
		}
		if (cb != nil)
			last_cb_ = [cb retain];
	}

	int commit_and_wait(id<MTLCommandBuffer> cb)
	{
		[cb commit];
		[cb waitUntilCompleted];
		if (last_cb_ != nil) {
			[last_cb_ release];
			last_cb_ = nil;
		}
		return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -EIO;
	}

	/* ------------------------------------------------------------------ */
	/* Kernel encoding primitives (all append to active compute encoder)  */
	/* ------------------------------------------------------------------ */

	static void dispatch_1d(id<MTLComputeCommandEncoder> enc,
				id<MTLComputePipelineState> pso,
				uint32_t count)
	{
		if (count == 0u)
			return;
		NSUInteger max_tg = [pso maxTotalThreadsPerThreadgroup];
		if (max_tg == 0u)
			max_tg = 1u;
		NSUInteger tg = std::min<NSUInteger>(256u, max_tg);
		NSUInteger tc = static_cast<NSUInteger>(count);
		if (tg > tc)
			tg = tc;
		[enc dispatchThreads:MTLSizeMake(tc, 1u, 1u)
	       threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	id<MTLComputePipelineState> matmul_pso_for(GgmlType type) const
	{
		switch (type) {
		case GgmlType::F32:  return pso_matmul_f32_;
		case GgmlType::F16:  return pso_matmul_f16_;
		case GgmlType::BF16: return pso_matmul_bf16_;
		case GgmlType::Q8_0: return pso_matmul_q8_0_;
		case GgmlType::Q4_K: return pso_matmul_q4_k_;
		case GgmlType::Q5_K: return pso_matmul_q5_k_;
		case GgmlType::Q6_K: return pso_matmul_q6_k_;
		default:             return nil;
		}
	}

	void encode_rmsnorm(id<MTLComputeCommandEncoder> enc,
			    id<MTLBuffer> x,
			    uint32_t x_elem_offset,
			    id<MTLBuffer> w,
			    id<MTLBuffer> out,
			    uint32_t n_rows,
			    uint32_t dim,
			    float eps) const
	{
		if (n_rows == 0u || dim == 0u)
			return;
		RmsNormParams p{};
		p.n_rows        = n_rows;
		p.dim           = dim;
		p.eps           = eps;
		p.x_elem_offset = x_elem_offset;

		[enc setComputePipelineState:pso_rmsnorm_];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:w offset:0 atIndex:1];
		[enc setBuffer:out offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];

		const NSUInteger tg = (dim <= 128u) ? 128u : 256u;
		[enc dispatchThreadgroups:MTLSizeMake(n_rows, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	void encode_matmul(id<MTLComputeCommandEncoder> enc,
			   id<MTLBuffer> x,
			   uint32_t n_tokens,
			   const MetalWeight &w,
			   id<MTLBuffer> bias,
			   id<MTLBuffer> y) const
	{
		if (n_tokens == 0u || w.R == 0u || w.K == 0u)
			return;
		id<MTLComputePipelineState> pso = matmul_pso_for(w.type);
		MatmulParams p{};
		p.n_tokens  = n_tokens;
		p.K         = w.K;
		p.R         = w.R;
		p.row_bytes = w.row_bytes;
		p.has_bias  = (bias != nil) ? 1u : 0u;

		[enc setComputePipelineState:pso];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:w.buf offset:0 atIndex:1];
		[enc setBuffer:(bias != nil ? bias : dummy_buf_) offset:0 atIndex:2];
		[enc setBuffer:y offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];

		/* 4 simdgroups (128 threads) per TG -> 4 rows x up to 4 tokens per TG */
		const uint32_t row_tgs = (w.R + 3u) / 4u;
		const uint32_t tok_tgs = (n_tokens + 3u) / 4u;
		[enc dispatchThreadgroups:MTLSizeMake(row_tgs, tok_tgs, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void encode_add_residual(id<MTLComputeCommandEncoder> enc,
				 id<MTLBuffer> h,
				 id<MTLBuffer> delta,
				 uint32_t count) const
	{
		ElemParams p{count};
		[enc setComputePipelineState:pso_add_res_];
		[enc setBuffer:h offset:0 atIndex:0];
		[enc setBuffer:delta offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		dispatch_1d(enc, pso_add_res_, count);
	}

	void encode_full_attention(id<MTLComputeCommandEncoder> enc,
				   const MetalLayerWeights &lw,
				   MetalLayerState &st,
				   uint32_t pos,
				   uint32_t n_tokens) const
	{
		const uint32_t nh   = cfg_.n_heads;
		const uint32_t nkvh = cfg_.n_kv_heads;
		const uint32_t hd   = cfg_.head_dim;
		const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : hd;

		encode_matmul(enc, x_norm_buf_, n_tokens, lw.attn_q, lw.attn_q_bias, q_raw_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.attn_k, lw.attn_k_bias, k_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.attn_v, lw.attn_v_bias, v_buf_);

		id<MTLBuffer> q_active = q_raw_buf_;
		if (lw.has_output_gate) {
			SplitQGateParams sp{n_tokens, nh, hd};
			[enc setComputePipelineState:pso_split_q_];
			[enc setBuffer:q_raw_buf_ offset:0 atIndex:0];
			[enc setBuffer:q_buf_ offset:0 atIndex:1];
			[enc setBuffer:gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&sp length:sizeof(sp) atIndex:3];
			dispatch_1d(enc, pso_split_q_, n_tokens * nh * hd);
			q_active = q_buf_;
		}

		if (lw.attn_q_norm_w != nil) {
			encode_rmsnorm(enc, q_active, 0u, lw.attn_q_norm_w, q_active,
				       n_tokens * nh, hd, cfg_.rms_eps);
		}
		if (lw.attn_k_norm_w != nil) {
			encode_rmsnorm(enc, k_buf_, 0u, lw.attn_k_norm_w, k_buf_,
				       n_tokens * nkvh, hd, cfg_.rms_eps);
		}

		if (rdim >= 2u) {
			const uint32_t half_r = rdim >> 1;

			RopeParams rpq{};
			rpq.n_tokens   = n_tokens;
			rpq.n_heads    = nh;
			rpq.head_dim   = hd;
			rpq.rotary_dim = rdim;
			rpq.pos        = pos;
			rpq.rope_theta = cfg_.rope_theta;
			rpq.rope_neox  = cfg_.rope_neox ? 1u : 0u;

			[enc setComputePipelineState:pso_rope_];
			[enc setBuffer:q_active offset:0 atIndex:0];
			[enc setBytes:&rpq length:sizeof(rpq) atIndex:1];
			dispatch_1d(enc, pso_rope_, n_tokens * nh * half_r);

			RopeParams rpk = rpq;
			rpk.n_heads = nkvh;
			[enc setBuffer:k_buf_ offset:0 atIndex:0];
			[enc setBytes:&rpk length:sizeof(rpk) atIndex:1];
			dispatch_1d(enc, pso_rope_, n_tokens * nkvh * half_r);
		}

		/* Write K, V as FP16 into KV cache at pos..pos+n_tokens-1 */
		{
			KvWriteParams kp{n_tokens, nkvh, hd, pos};
			[enc setComputePipelineState:pso_kv_write_];
			[enc setBuffer:k_buf_ offset:0 atIndex:0];
			[enc setBuffer:v_buf_ offset:0 atIndex:1];
			[enc setBuffer:st.k_cache offset:0 atIndex:2];
			[enc setBuffer:st.v_cache offset:0 atIndex:3];
			[enc setBytes:&kp length:sizeof(kp) atIndex:4];
			dispatch_1d(enc, pso_kv_write_, n_tokens * nkvh * hd);
		}

		/* Causal GQA attention + optional output gate */
		{
			AttnParams ap{};
			ap.n_tokens        = n_tokens;
			ap.n_heads         = nh;
			ap.n_kv_heads      = nkvh;
			ap.head_dim        = hd;
			ap.pos             = pos;
			ap.has_output_gate = lw.has_output_gate ? 1u : 0u;
			ap.scale           = 1.0f / std::sqrtf(static_cast<float>(hd));

			[enc setComputePipelineState:pso_gqa_attn_];
			[enc setBuffer:q_active offset:0 atIndex:0];
			[enc setBuffer:st.k_cache offset:0 atIndex:1];
			[enc setBuffer:st.v_cache offset:0 atIndex:2];
			[enc setBuffer:(lw.has_output_gate ? gate_buf_ : dummy_buf_) offset:0 atIndex:3];
			[enc setBuffer:attn_out_buf_ offset:0 atIndex:4];
			[enc setBytes:&ap length:sizeof(ap) atIndex:5];
			const size_t tg_bytes = align16(4u * static_cast<size_t>(hd) * sizeof(float));
			[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake(nh, n_tokens, 1u)
			    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}

		/* Output projection + residual add */
		encode_matmul(enc, attn_out_buf_, n_tokens, lw.attn_output, lw.attn_output_bias, proj_buf_);
		encode_add_residual(enc, hidden_buf_, proj_buf_, n_tokens * cfg_.d_model);
	}

	void encode_linear_attention(id<MTLComputeCommandEncoder> enc,
				     const MetalLayerWeights &lw,
				     MetalLayerState &st,
				     uint32_t n_tokens) const
	{
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.attn_qkv,  nil, lin_qkv_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.attn_gate, nil, lin_z_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ssm_alpha, nil, lin_a_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ssm_beta,  nil, lin_b_buf_);

		/* Causal depthwise conv1d + rolling conv_state update + SiLU */
		{
			Conv1dParams cp{n_tokens, cfg_.ssm_qkv_dim, cfg_.ssm_conv_kernel};
			[enc setComputePipelineState:pso_conv1d_];
			[enc setBuffer:lin_qkv_buf_ offset:0 atIndex:0];
			[enc setBuffer:lw.ssm_conv1d_w offset:0 atIndex:1];
			[enc setBuffer:(st.conv_state != nil ? st.conv_state : dummy_buf_)
				offset:0
			       atIndex:2];
			[enc setBuffer:lin_qkv_conv_buf_ offset:0 atIndex:3];
			[enc setBytes:&cp length:sizeof(cp) atIndex:4];
			dispatch_1d(enc, pso_conv1d_, cfg_.ssm_qkv_dim);
		}

		/* Gated DeltaNet recurrence + per-head RMSNorm + SiLU(z) gate */
		{
			DeltaNetParams dp{};
			dp.n_tokens  = n_tokens;
			dp.qkv_dim   = cfg_.ssm_qkv_dim;
			dp.inner_dim = cfg_.ssm_inner_dim;
			dp.k_heads   = cfg_.ssm_key_heads;
			dp.v_heads   = cfg_.ssm_val_heads;
			dp.k_dim     = cfg_.ssm_key_dim;
			dp.v_dim     = cfg_.ssm_val_dim;
			dp.rms_eps   = cfg_.rms_eps;

			[enc setComputePipelineState:pso_deltanet_];
			[enc setBuffer:lin_qkv_conv_buf_ offset:0 atIndex:0];
			[enc setBuffer:lin_z_buf_ offset:0 atIndex:1];
			[enc setBuffer:lin_a_buf_ offset:0 atIndex:2];
			[enc setBuffer:lin_b_buf_ offset:0 atIndex:3];
			[enc setBuffer:lw.ssm_dt_bias offset:0 atIndex:4];
			[enc setBuffer:lw.ssm_a offset:0 atIndex:5];
			[enc setBuffer:lw.ssm_norm_w offset:0 atIndex:6];
			[enc setBuffer:st.delta_s offset:0 atIndex:7];
			[enc setBuffer:lin_y_buf_ offset:0 atIndex:8];
			[enc setBytes:&dp length:sizeof(dp) atIndex:9];

			const size_t tg_bytes = align16(
				(2u * static_cast<size_t>(cfg_.ssm_key_dim) +
				 static_cast<size_t>(cfg_.ssm_val_dim)) * sizeof(float));
			[enc setThreadgroupMemoryLength:static_cast<NSUInteger>(tg_bytes) atIndex:0];
			[enc dispatchThreadgroups:MTLSizeMake(cfg_.ssm_val_heads, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}

		/* Output projection + residual add */
		encode_matmul(enc, lin_y_buf_, n_tokens, lw.ssm_out, nil, proj_buf_);
		encode_add_residual(enc, hidden_buf_, proj_buf_, n_tokens * cfg_.d_model);
	}

	void encode_swiglu_ffn(id<MTLComputeCommandEncoder> enc,
			       const MetalLayerWeights &lw,
			       uint32_t n_tokens) const
	{
		const uint32_t n_ff = n_tokens * cfg_.d_ff;

		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_gate, nil, ffn_gate_buf_);
		encode_matmul(enc, x_norm_buf_, n_tokens, lw.ffn_up,   nil, ffn_up_buf_);

		{
			ElemParams ep{n_ff};
			[enc setComputePipelineState:pso_swiglu_];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:0];
			[enc setBuffer:ffn_up_buf_ offset:0 atIndex:1];
			[enc setBuffer:ffn_gate_buf_ offset:0 atIndex:2];
			[enc setBytes:&ep length:sizeof(ep) atIndex:3];
			dispatch_1d(enc, pso_swiglu_, n_ff);
		}

		encode_matmul(enc, ffn_gate_buf_, n_tokens, lw.ffn_down, nil, proj_buf_);
		encode_add_residual(enc, hidden_buf_, proj_buf_, n_tokens * cfg_.d_model);
	}

	/* ------------------------------------------------------------------ */
	/* Blit helpers for snapshots and per-layer state transfer            */
	/* ------------------------------------------------------------------ */

	int copy_recurrent_states(bool to_snapshot)
	{
		if (states_.size() != layers_.size())
			return -EINVAL;
		if (!has_any_linear_)
			return 0;

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			if (blit == nil)
				return -ENOMEM;

			for (size_t idx = 0; idx < layers_.size(); idx++) {
				if (layers_[idx].kind != LayerKind::LinearAttention)
					continue;
				auto &st = states_[idx];
				if (st.conv_bytes > 0u && st.conv_state != nil && st.snap_conv_state != nil) {
					id<MTLBuffer> src = to_snapshot ? st.conv_state : st.snap_conv_state;
					id<MTLBuffer> dst = to_snapshot ? st.snap_conv_state : st.conv_state;
					[blit copyFromBuffer:src
						sourceOffset:0u
						    toBuffer:dst
					   destinationOffset:0u
							size:static_cast<NSUInteger>(st.conv_bytes)];
				}
				if (st.s_bytes > 0u && st.delta_s != nil && st.snap_delta_s != nil) {
					id<MTLBuffer> src = to_snapshot ? st.delta_s : st.snap_delta_s;
					id<MTLBuffer> dst = to_snapshot ? st.snap_delta_s : st.delta_s;
					[blit copyFromBuffer:src
						sourceOffset:0u
						    toBuffer:dst
					   destinationOffset:0u
							size:static_cast<NSUInteger>(st.s_bytes)];
				}
			}

			[blit endEncoding];
			[cb commit];
			track_cb(cb);
		}
		return 0;
	}

	int transfer_layer_state(uint32_t layer,
				 uint32_t pos_start,
				 uint32_t n_tokens,
				 cinder_metal_buf_t *shared,
				 size_t byte_offset,
				 bool is_export)
	{
		if (!shared || layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		if (states_.size() != layers_.size())
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.mtl_buffer)
			return rc != 0 ? rc : -EIO;

		const size_t idx  = layer - layer_start_;
		const auto &lw    = layers_[idx];
		const auto &st    = states_[idx];
		const size_t need = layer_state_bytes(layer, n_tokens);
		if (byte_offset > info.size || need > info.size - byte_offset)
			return -EINVAL;

		if (lw.kind == LayerKind::FullAttention) {
			if (pos_start > max_seq_len_ || n_tokens > max_seq_len_ - pos_start)
				return -EINVAL;
			if (n_tokens == 0u)
				return sync();
		}

		@autoreleasepool {
			id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			if (blit == nil)
				return -ENOMEM;

			if (lw.kind == LayerKind::FullAttention) {
				const size_t stride     = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
				const size_t half_bytes = static_cast<size_t>(n_tokens) * stride * sizeof(uint16_t);
				const size_t kv_off     = static_cast<size_t>(pos_start) * stride * sizeof(uint16_t);
				if (half_bytes > 0u) {
					if (is_export) {
						[blit copyFromBuffer:st.k_cache
							sourceOffset:static_cast<NSUInteger>(kv_off)
							    toBuffer:shared_mtl
						   destinationOffset:static_cast<NSUInteger>(byte_offset)
								size:static_cast<NSUInteger>(half_bytes)];
						[blit copyFromBuffer:st.v_cache
							sourceOffset:static_cast<NSUInteger>(kv_off)
							    toBuffer:shared_mtl
						   destinationOffset:static_cast<NSUInteger>(byte_offset + half_bytes)
								size:static_cast<NSUInteger>(half_bytes)];
					} else {
						[blit copyFromBuffer:shared_mtl
							sourceOffset:static_cast<NSUInteger>(byte_offset)
							    toBuffer:st.k_cache
						   destinationOffset:static_cast<NSUInteger>(kv_off)
								size:static_cast<NSUInteger>(half_bytes)];
						[blit copyFromBuffer:shared_mtl
							sourceOffset:static_cast<NSUInteger>(byte_offset + half_bytes)
							    toBuffer:st.v_cache
						   destinationOffset:static_cast<NSUInteger>(kv_off)
								size:static_cast<NSUInteger>(half_bytes)];
					}
				}
			} else {
				if (st.conv_bytes > 0u && st.conv_state != nil) {
					if (is_export) {
						[blit copyFromBuffer:st.conv_state
							sourceOffset:0u
							    toBuffer:shared_mtl
						   destinationOffset:static_cast<NSUInteger>(byte_offset)
								size:static_cast<NSUInteger>(st.conv_bytes)];
					} else {
						[blit copyFromBuffer:shared_mtl
							sourceOffset:static_cast<NSUInteger>(byte_offset)
							    toBuffer:st.conv_state
						   destinationOffset:0u
								size:static_cast<NSUInteger>(st.conv_bytes)];
					}
				}
				if (st.s_bytes > 0u && st.delta_s != nil) {
					if (is_export) {
						[blit copyFromBuffer:st.delta_s
							sourceOffset:0u
							    toBuffer:shared_mtl
						   destinationOffset:static_cast<NSUInteger>(byte_offset + st.conv_bytes)
								size:static_cast<NSUInteger>(st.s_bytes)];
					} else {
						[blit copyFromBuffer:shared_mtl
							sourceOffset:static_cast<NSUInteger>(byte_offset + st.conv_bytes)
							    toBuffer:st.delta_s
						   destinationOffset:0u
								size:static_cast<NSUInteger>(st.s_bytes)];
					}
				}
			}

			[blit endEncoding];
			rc = commit_and_wait(cb);
		}
		return rc;
	}

	/* ------------------------------------------------------------------ */
	/* Member fields                                                      */
	/* ------------------------------------------------------------------ */

	cinder_metal_ctx_t *mctx_      = nullptr;
	bool                owns_mctx_ = false;
	std::string         device_name_;

	id<MTLDevice>        device_   = nil;
	id<MTLCommandQueue>  queue_    = nil;
	id<MTLLibrary>       library_  = nil;
	id<MTLCommandBuffer> last_cb_  = nil;
	id<MTLBuffer>        dummy_buf_ = nil;

	/* Compiled compute pipelines */
	id<MTLComputePipelineState> pso_embed_       = nil;
	id<MTLComputePipelineState> pso_rmsnorm_     = nil;
	id<MTLComputePipelineState> pso_matmul_f32_  = nil;
	id<MTLComputePipelineState> pso_matmul_f16_  = nil;
	id<MTLComputePipelineState> pso_matmul_bf16_ = nil;
	id<MTLComputePipelineState> pso_matmul_q8_0_ = nil;
	id<MTLComputePipelineState> pso_matmul_q4_k_ = nil;
	id<MTLComputePipelineState> pso_matmul_q5_k_ = nil;
	id<MTLComputePipelineState> pso_matmul_q6_k_ = nil;
	id<MTLComputePipelineState> pso_split_q_     = nil;
	id<MTLComputePipelineState> pso_rope_        = nil;
	id<MTLComputePipelineState> pso_kv_write_    = nil;
	id<MTLComputePipelineState> pso_gqa_attn_    = nil;
	id<MTLComputePipelineState> pso_swiglu_      = nil;
	id<MTLComputePipelineState> pso_add_res_     = nil;
	id<MTLComputePipelineState> pso_conv1d_      = nil;
	id<MTLComputePipelineState> pso_deltanet_    = nil;
	id<MTLComputePipelineState> pso_pack_f16_    = nil;
	id<MTLComputePipelineState> pso_unpack_f16_  = nil;

	/* Model metadata & layer range */
	ModelConfig cfg_;
	uint32_t    layer_start_    = 0u;
	uint32_t    layer_end_      = 0u;
	uint32_t    max_seq_len_    = 0u;
	bool        has_embed_      = false;
	bool        has_head_       = false;
	bool        has_any_full_   = false;
	bool        has_any_linear_ = false;
	bool        has_any_gate_   = false;

	/* Weights & state */
	MetalWeight                    token_embd_;
	MetalWeight                    lm_head_;
	id<MTLBuffer>                  output_norm_w_ = nil;
	std::vector<MetalLayerWeights> layers_;
	std::vector<MetalLayerState>   states_;

	/* Dynamic scratch buffers */
	uint32_t      scratch_tokens_   = 0u;
	size_t        logits_cap_       = 0u;
	id<MTLBuffer> token_ids_buf_    = nil;
	id<MTLBuffer> hidden_buf_       = nil;
	id<MTLBuffer> x_norm_buf_       = nil;
	id<MTLBuffer> proj_buf_         = nil;
	id<MTLBuffer> q_raw_buf_        = nil;
	id<MTLBuffer> q_buf_            = nil;
	id<MTLBuffer> gate_buf_         = nil;
	id<MTLBuffer> k_buf_            = nil;
	id<MTLBuffer> v_buf_            = nil;
	id<MTLBuffer> attn_out_buf_     = nil;
	id<MTLBuffer> lin_qkv_buf_      = nil;
	id<MTLBuffer> lin_qkv_conv_buf_ = nil;
	id<MTLBuffer> lin_z_buf_        = nil;
	id<MTLBuffer> lin_a_buf_        = nil;
	id<MTLBuffer> lin_b_buf_        = nil;
	id<MTLBuffer> lin_y_buf_        = nil;
	id<MTLBuffer> ffn_gate_buf_     = nil;
	id<MTLBuffer> ffn_up_buf_       = nil;
	id<MTLBuffer> logits_buf_       = nil;
};

} /* anonymous namespace */

std::unique_ptr<ComputeBackend> create_metal_backend(cinder_metal_ctx_t *mctx)
{
	auto backend = std::make_unique<MetalBackend>();
	if (backend->init(mctx) != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
