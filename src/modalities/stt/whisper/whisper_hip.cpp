/*
 * Cinder: engine/whisper_hip.cpp
 *
 * HipWhisperBackend: Whisper speech-to-text encoder-decoder backend on an
 * AMD Radeon AI PRO R9700 (gfx1201). Discovers libamdhip64.dylib and
 * r9700_ops.hsaco dynamically (honoring CINDER_HIP_LIB / CINDER_HSACO),
 * loads canonical whisper.* weights once via whisper_load_host_weights()
 * (ADR 0002 compliant, zero WeightFormat::* references), converts linear /
 * conv / embedding matrices to FP16 while keeping norms, biases, activations,
 * and KV caches in FP32, and executes all encoder/decoder steps on an owned
 * HIP stream via engine/kernels/whisper_ops.hip.
 */

#include "modalities/stt/whisper/whisper_backend.h"

#include "backend/hip/hip_runtime.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
namespace
{

using hipFunction_t = void *;

constexpr uint32_t kWhisperMaxHeadDim = 256u; /* WH_ATTN_MAX_HEAD_DIM of whisper_ops.hip */

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

uint16_t f32_to_f16_bits(float v)
{
	return std::bit_cast<uint16_t>(static_cast<_Float16>(v));
}

struct DevMat {
	void *w = nullptr; /* FP16 bits [rows, cols] */
	uint32_t rows = 0u;
	uint32_t cols = 0u;
};

struct DevVec {
	void *p = nullptr; /* FP32 [n] */
	uint32_t n = 0u;
};

struct DevLayerNorm {
	DevVec w;
	DevVec b;
};

struct DevLinear {
	DevMat w;
	DevVec b;
};

struct DevEncLayer {
	DevLayerNorm self_attn_ln;
	DevLinear q_proj;
	DevLinear k_proj;
	DevLinear v_proj;
	DevLinear out_proj;
	DevLayerNorm final_ln;
	DevLinear fc1;
	DevLinear fc2;
};

struct DevDecLayer {
	DevLayerNorm self_attn_ln;
	DevLinear self_q;
	DevLinear self_k;
	DevLinear self_v;
	DevLinear self_out;
	DevLayerNorm cross_attn_ln;
	DevLinear cross_q;
	DevLinear cross_k;
	DevLinear cross_v;
	DevLinear cross_out;
	DevLayerNorm final_ln;
	DevLinear fc1;
	DevLinear fc2;
};

struct ScratchBuf {
	void *p = nullptr;
	size_t cap = 0u;
};

class HipWhisperBackend final : public WhisperBackend
{
public:
	explicit HipWhisperBackend(HipRuntime *shared_rt = nullptr,
	                           const HipRuntimeConfig *rt_cfg = nullptr)
	    : shared_rt_(shared_rt), has_cfg_(rt_cfg != nullptr)
	{
		if (rt_cfg)
			cfg_rt_ = *rt_cfg;
	}

	~HipWhisperBackend() override
	{
		unload();
	}

	const char *name() const override
	{
		return "hip";
	}

	size_t memory_bytes() const override
	{
		return dev_bytes_;
	}

	int init(const ModelStore &store, const WhisperConfig &cfg, std::string *err) override
	{
		unload();
		if (!cfg.valid()) {
			set_err(err, "HipWhisperBackend: invalid WhisperConfig");
			return -EINVAL;
		}
		if (cfg.encoder_head_dim() > kWhisperMaxHeadDim ||
		    cfg.decoder_head_dim() > kWhisperMaxHeadDim) {
			set_err(err, "HipWhisperBackend: head_dim exceeds HIP attention kernel "
			             "bound (256)");
			return -EINVAL;
		}

		WhisperHostWeights w{};
		int rc = whisper_load_host_weights(store, cfg, w, err);
		if (rc != 0)
			return rc;

		rc = init_runtime(err);
		if (rc == 0)
			rc = upload_weights(w, cfg, err);
		if (rc == 0)
			rc = allocate_persistent_buffers(cfg, err);
		if (rc != 0) {
			unload();
			return rc;
		}

		cfg_ = cfg;
		enc_frames_ = 0u;
		initialized_ = true;
		return 0;
	}

	int encode_mel(const float *mel, uint32_t n_mels, uint32_t n_frames,
	               std::string *err) override
	{
		if (!initialized_) {
			set_err(err, "HipWhisperBackend: not initialized");
			return -EINVAL;
		}
		if (!mel || n_mels != cfg_.num_mel_bins || n_frames == 0u) {
			set_err(err, "HipWhisperBackend: invalid mel tensor dimensions");
			return -EINVAL;
		}
		const uint32_t c1_len = n_frames;
		const uint32_t c2_len = (c1_len + 2u - 3u) / 2u + 1u;
		if (c2_len == 0u || c2_len > cfg_.max_source_positions) {
			set_err(err, "HipWhisperBackend: encoded mel length exceeds "
			             "max_source_positions");
			return -EINVAL;
		}

		enc_frames_ = 0u;
		const int rc = encode_mel_impl(mel, n_mels, n_frames, c1_len, c2_len, err);
		const int src = sync();
		if (rc != 0)
			return rc;
		if (src != 0) {
			set_err(err, "HipWhisperBackend: HIP stream synchronize failed");
			return src;
		}
		enc_frames_ = c2_len;
		return 0;
	}

	void reset_decoder_kv() override
	{
		if (!initialized_)
			return;
		(void)reset_decoder_kv_locked();
		(void)sync();
	}

	int decode_tokens(const int32_t *token_ids, uint32_t n_tokens, uint32_t start_pos,
	                  std::vector<float> &out_logits, std::string *err) override
	{
		out_logits.clear();
		if (!initialized_ || enc_frames_ == 0u) {
			set_err(err, "HipWhisperBackend: encode_mel must run before decode_tokens");
			return -EINVAL;
		}
		if (!token_ids || n_tokens == 0u ||
		    static_cast<uint64_t>(start_pos) + n_tokens > cfg_.max_target_positions) {
			set_err(err, "HipWhisperBackend: decoder token range exceeds "
			             "max_target_positions");
			return -EINVAL;
		}
		for (uint32_t i = 0u; i < n_tokens; ++i) {
			const int32_t tid = token_ids[i];
			if (tid < 0 || static_cast<uint32_t>(tid) >= cfg_.vocab_size) {
				set_err(err, "HipWhisperBackend: decoder token id out of range");
				return -EINVAL;
			}
		}

		const int rc = decode_tokens_impl(token_ids, n_tokens, start_pos, out_logits, err);
		const int src = sync();
		if (rc != 0) {
			out_logits.clear();
			return rc;
		}
		if (src != 0) {
			out_logits.clear();
			set_err(err, "HipWhisperBackend: HIP stream synchronize failed");
			return src;
		}
		return 0;
	}

	void unload() override
	{
		if (rt_ && rt_->ready())
			(void)sync();
		free_all_device();
		rt_ = nullptr;
		owned_rt_.reset();
		fn_ = Fns{};
		cfg_ = WhisperConfig{};
		initialized_ = false;
		enc_frames_ = 0u;
		lm_head_tied_ = true;
		dev_bytes_ = 0u;
		conv1_w_ = DevMat{};
		conv1_b_ = DevVec{};
		conv2_w_ = DevMat{};
		conv2_b_ = DevVec{};
		enc_pos_emb_ = DevMat{};
		enc_ln_ = DevLayerNorm{};
		dec_tok_emb_ = DevMat{};
		dec_pos_emb_ = DevMat{};
		dec_ln_ = DevLayerNorm{};
		proj_out_ = DevMat{};
		enc_layers_.clear();
		dec_layers_.clear();
		self_k_.clear();
		self_v_.clear();
		cross_k_.clear();
		cross_v_.clear();
		enc_mel_ = ScratchBuf{};
		enc_c1_ = ScratchBuf{};
		enc_c2_ = ScratchBuf{};
		enc_h_ = ScratchBuf{};
		enc_norm_ = ScratchBuf{};
		enc_q_ = ScratchBuf{};
		enc_k_ = ScratchBuf{};
		enc_v_ = ScratchBuf{};
		enc_attn_ = ScratchBuf{};
		enc_ffn_ = ScratchBuf{};
		enc_hidden_ = ScratchBuf{};
		dec_tok_ids_ = ScratchBuf{};
		dec_h_ = ScratchBuf{};
		dec_norm_ = ScratchBuf{};
		dec_q_ = ScratchBuf{};
		dec_attn_ = ScratchBuf{};
		dec_ffn_ = ScratchBuf{};
		dec_last_norm_ = ScratchBuf{};
		dec_logits_ = ScratchBuf{};
	}

	int debug_copy_encoder_hidden(std::vector<float> &out, std::string *err) const override
	{
		if (!initialized_ || enc_frames_ == 0u || !enc_hidden_.p) {
			set_err(err, "HipWhisperBackend: no encoded mel window");
			return -EINVAL;
		}
		const size_t total = static_cast<size_t>(enc_frames_) * cfg_.d_model;
		out.resize(total);
		if (!rt_ || rt_->copy_d2h(out.data(), enc_hidden_.p, total * sizeof(float), nullptr,
		                          err) != 0) {
			out.clear();
			set_err(err, "HipWhisperBackend: failed copying encoder hidden states");
			return -EIO;
		}
		return 0;
	}

private:
	struct Fns {
		hipFunction_t conv1d_gelu = nullptr;
		hipFunction_t add_pos = nullptr;
		hipFunction_t embed_tokens = nullptr;
		hipFunction_t layernorm = nullptr;
		hipFunction_t gemm_bias = nullptr;
		hipFunction_t gemv_bias = nullptr;
		hipFunction_t mha_encoder = nullptr;
		hipFunction_t mha_self_causal = nullptr;
		hipFunction_t mha_cross = nullptr;
		hipFunction_t lm_head = nullptr;
	};

	struct Alloc {
		void *p = nullptr;
		size_t bytes = 0u;
	};

	int init_runtime(std::string *err)
	{
		if (shared_rt_) {
			if (!shared_rt_->ready()) {
				set_err(err, "HipWhisperBackend: borrowed HipRuntime not ready");
				return -ENODEV;
			}
			rt_ = shared_rt_;
		} else {
			owned_rt_ = std::make_unique<HipRuntime>();
			const int rc =
				owned_rt_->init(has_cfg_ ? cfg_rt_ : HipRuntimeConfig{}, err);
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
			{"whisper_conv1d_gelu_f16", &Fns::conv1d_gelu},
			{"whisper_add_pos_f16", &Fns::add_pos},
			{"whisper_embed_tokens_f16", &Fns::embed_tokens},
			{"whisper_layernorm_f16", &Fns::layernorm},
			{"whisper_gemm_bias_f16", &Fns::gemm_bias},
			{"whisper_gemv_bias_f16", &Fns::gemv_bias},
			{"whisper_mha_encoder_f16", &Fns::mha_encoder},
			{"whisper_mha_self_causal_f16", &Fns::mha_self_causal},
			{"whisper_mha_cross_f16", &Fns::mha_cross},
			{"whisper_lm_head_f16", &Fns::lm_head},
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

	int upload(void *dst, const void *src, size_t bytes)
	{
		return rt_ ? rt_->copy_h2d_chunked(dst, src, bytes, nullptr, nullptr) : -ENODEV;
	}

	int upload_vec(const std::vector<float> &v, DevVec &out, std::string *err, const char *what)
	{
		out = DevVec{};
		if (v.empty())
			return 0;
		if (v.size() > std::numeric_limits<uint32_t>::max()) {
			set_err(err, std::string("HipWhisperBackend: vector too large: ") + what);
			return -EINVAL;
		}
		out.p = alloc_dev(v.size() * sizeof(float));
		if (!out.p) {
			set_err(err, "HipWhisperBackend: device allocation failed");
			return -ENOMEM;
		}
		out.n = static_cast<uint32_t>(v.size());
		const int rc = upload(out.p, v.data(), v.size() * sizeof(float));
		if (rc != 0)
			set_err(err, std::string("HipWhisperBackend: upload failed for ") + what);
		return rc;
	}

	int upload_mat(const std::vector<float> &v, uint64_t rows, uint64_t cols, DevMat &out,
	               std::string *err, const char *what)
	{
		out = DevMat{};
		if (rows == 0u || cols == 0u || v.size() != rows * cols ||
		    rows > std::numeric_limits<uint32_t>::max() ||
		    cols > std::numeric_limits<uint32_t>::max()) {
			set_err(err,
			        std::string("HipWhisperBackend: unexpected matrix shape: ") + what);
			return -EINVAL;
		}
		std::vector<uint16_t> h(v.size());
		for (size_t i = 0u; i < v.size(); ++i)
			h[i] = f32_to_f16_bits(v[i]);
		out.w = alloc_dev(h.size() * sizeof(uint16_t));
		if (!out.w) {
			set_err(err, "HipWhisperBackend: device allocation failed");
			return -ENOMEM;
		}
		out.rows = static_cast<uint32_t>(rows);
		out.cols = static_cast<uint32_t>(cols);
		const int rc = upload(out.w, h.data(), h.size() * sizeof(uint16_t));
		if (rc != 0)
			set_err(err, std::string("HipWhisperBackend: upload failed for ") + what);
		return rc;
	}

	int upload_ln(const WhisperLayerNormF32 &src, DevLayerNorm &dst, std::string *err,
	              const char *what)
	{
		int rc = upload_vec(src.weight, dst.w, err, what);
		if (rc == 0)
			rc = upload_vec(src.bias, dst.b, err, what);
		return rc;
	}

	int upload_linear(const WhisperLinearF32 &src, DevLinear &dst, std::string *err,
	                  const char *what)
	{
		int rc = upload_mat(src.weight, src.out_dim, src.in_dim, dst.w, err, what);
		if (rc == 0)
			rc = upload_vec(src.bias, dst.b, err, what);
		return rc;
	}

	int upload_weights(const WhisperHostWeights &w, const WhisperConfig &cfg, std::string *err)
	{
		const uint64_t d = cfg.d_model;
		int rc = upload_mat(w.conv1_w, d, static_cast<uint64_t>(cfg.num_mel_bins) * 3ull,
		                    conv1_w_, err, "conv1.weight");
		if (rc == 0)
			rc = upload_vec(w.conv1_b, conv1_b_, err, "conv1.bias");
		if (rc == 0)
			rc = upload_mat(w.conv2_w, d, d * 3ull, conv2_w_, err, "conv2.weight");
		if (rc == 0)
			rc = upload_vec(w.conv2_b, conv2_b_, err, "conv2.bias");
		if (rc == 0)
			rc = upload_mat(w.enc_pos_emb, cfg.max_source_positions, d, enc_pos_emb_,
			                err, "encoder.embed_positions.weight");

		enc_layers_.resize(cfg.encoder_layers);
		for (uint32_t l = 0u; rc == 0 && l < cfg.encoder_layers; ++l) {
			const auto &sw = w.enc_layers[l];
			auto &dw = enc_layers_[l];
			rc = upload_ln(sw.self_attn_ln, dw.self_attn_ln, err, "enc.self_attn_ln");
			if (rc == 0)
				rc = upload_linear(sw.q_proj, dw.q_proj, err, "enc.q_proj");
			if (rc == 0)
				rc = upload_linear(sw.k_proj, dw.k_proj, err, "enc.k_proj");
			if (rc == 0)
				rc = upload_linear(sw.v_proj, dw.v_proj, err, "enc.v_proj");
			if (rc == 0)
				rc = upload_linear(sw.out_proj, dw.out_proj, err, "enc.out_proj");
			if (rc == 0)
				rc = upload_ln(sw.final_ln, dw.final_ln, err, "enc.final_ln");
			if (rc == 0)
				rc = upload_linear(sw.fc1, dw.fc1, err, "enc.fc1");
			if (rc == 0)
				rc = upload_linear(sw.fc2, dw.fc2, err, "enc.fc2");
		}
		if (rc == 0)
			rc = upload_ln(w.enc_ln, enc_ln_, err, "encoder.layer_norm");

		if (rc == 0)
			rc = upload_mat(w.dec_tok_emb, cfg.vocab_size, d, dec_tok_emb_, err,
			                "decoder.embed_tokens.weight");
		if (rc == 0)
			rc = upload_mat(w.dec_pos_emb, cfg.max_target_positions, d, dec_pos_emb_,
			                err, "decoder.embed_positions.weight");

		dec_layers_.resize(cfg.decoder_layers);
		for (uint32_t l = 0u; rc == 0 && l < cfg.decoder_layers; ++l) {
			const auto &sw = w.dec_layers[l];
			auto &dw = dec_layers_[l];
			rc = upload_ln(sw.self_attn_ln, dw.self_attn_ln, err, "dec.self_attn_ln");
			if (rc == 0)
				rc = upload_linear(sw.self_q, dw.self_q, err, "dec.self_q");
			if (rc == 0)
				rc = upload_linear(sw.self_k, dw.self_k, err, "dec.self_k");
			if (rc == 0)
				rc = upload_linear(sw.self_v, dw.self_v, err, "dec.self_v");
			if (rc == 0)
				rc = upload_linear(sw.self_out, dw.self_out, err, "dec.self_out");
			if (rc == 0)
				rc = upload_ln(sw.cross_attn_ln, dw.cross_attn_ln, err,
				               "dec.cross_attn_ln");
			if (rc == 0)
				rc = upload_linear(sw.cross_q, dw.cross_q, err, "dec.cross_q");
			if (rc == 0)
				rc = upload_linear(sw.cross_k, dw.cross_k, err, "dec.cross_k");
			if (rc == 0)
				rc = upload_linear(sw.cross_v, dw.cross_v, err, "dec.cross_v");
			if (rc == 0)
				rc = upload_linear(sw.cross_out, dw.cross_out, err,
				                   "dec.cross_out");
			if (rc == 0)
				rc = upload_ln(sw.final_ln, dw.final_ln, err, "dec.final_ln");
			if (rc == 0)
				rc = upload_linear(sw.fc1, dw.fc1, err, "dec.fc1");
			if (rc == 0)
				rc = upload_linear(sw.fc2, dw.fc2, err, "dec.fc2");
		}
		if (rc == 0)
			rc = upload_ln(w.dec_ln, dec_ln_, err, "decoder.layer_norm");

		lm_head_tied_ = w.proj_out.empty();
		if (rc == 0 && !lm_head_tied_)
			rc = upload_mat(w.proj_out, cfg.vocab_size, d, proj_out_, err,
			                "proj_out.weight");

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

	int allocate_persistent_buffers(const WhisperConfig &cfg, std::string *err)
	{
		const size_t d = cfg.d_model;
		const size_t self_bytes =
			static_cast<size_t>(cfg.max_target_positions) * d * sizeof(float);
		const size_t cross_bytes =
			static_cast<size_t>(cfg.max_source_positions) * d * sizeof(float);

		self_k_.resize(cfg.decoder_layers);
		self_v_.resize(cfg.decoder_layers);
		cross_k_.resize(cfg.decoder_layers);
		cross_v_.resize(cfg.decoder_layers);

		int rc = 0;
		for (uint32_t l = 0u; rc == 0 && l < cfg.decoder_layers; ++l) {
			rc = reserve(self_k_[l], self_bytes);
			if (rc == 0)
				rc = reserve(self_v_[l], self_bytes);
			if (rc == 0)
				rc = reserve(cross_k_[l], cross_bytes);
			if (rc == 0)
				rc = reserve(cross_v_[l], cross_bytes);
		}
		if (rc == 0)
			rc = reserve(dec_last_norm_, d * sizeof(float));
		if (rc == 0)
			rc = reserve(dec_logits_,
			             static_cast<size_t>(cfg.vocab_size) * sizeof(float));
		if (rc != 0) {
			set_err(err, "HipWhisperBackend: KV/output buffer allocation failed");
			return rc;
		}
		return 0;
	}

	int reset_decoder_kv_locked()
	{
		if (!rt_)
			return -ENODEV;
		const size_t bytes = static_cast<size_t>(cfg_.max_target_positions) * cfg_.d_model *
		                     sizeof(float);
		for (uint32_t l = 0u; l < cfg_.decoder_layers; ++l) {
			if (rt_->memset_async(self_k_[l].p, 0, bytes, nullptr, nullptr) != 0 ||
			    rt_->memset_async(self_v_[l].p, 0, bytes, nullptr, nullptr) != 0) {
				return -EIO;
			}
		}
		return 0;
	}

	template <typename... Args>
	int launch(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int bx,
	           Args... args)
	{
		void *params[] = {const_cast<void *>(static_cast<const void *>(&args))...};
		return rt_->launch_kernel(fn, gx, gy, 1u, bx, 1u, 1u, 0u, params, nullptr, nullptr);
	}

	static unsigned int blocks_for(uint64_t n)
	{
		return static_cast<unsigned int>((n + 255u) / 256u);
	}

	int layernorm(const void *x, const DevLayerNorm &ln, void *out, uint32_t rows, uint32_t dim)
	{
		if (rows == 0u)
			return 0;
		return launch(fn_.layernorm, rows, 1u, 256u, x, static_cast<const void *>(ln.w.p),
		              static_cast<const void *>(ln.b.p), out, rows, dim,
		              cfg_.layer_norm_eps);
	}

	int linear(const void *x, uint32_t rows, const DevLinear &lin, void *y,
	           bool add_residual = false, bool apply_gelu = false)
	{
		if (rows == 0u)
			return 0;
		const uint32_t has_bias = lin.b.p != nullptr ? 1u : 0u;
		const uint32_t gelu_u32 = apply_gelu ? 1u : 0u;
		const uint32_t res_u32 = add_residual ? 1u : 0u;
		if (rows == 1u) {
			return launch(fn_.gemv_bias, (lin.w.rows + 7u) / 8u, 1u, 256u, x,
			              static_cast<const void *>(lin.w.w),
			              static_cast<const void *>(lin.b.p), y, lin.w.rows, lin.w.cols,
			              has_bias, gelu_u32, res_u32);
		}
		return launch(fn_.gemm_bias, (lin.w.rows + 63u) / 64u, (rows + 63u) / 64u, 128u, x,
		              static_cast<const void *>(lin.w.w),
		              static_cast<const void *>(lin.b.p), y, rows, lin.w.rows, lin.w.cols,
		              has_bias, gelu_u32, res_u32);
	}

	int encode_mel_impl(const float *mel, uint32_t n_mels, uint32_t n_frames, uint32_t c1_len,
	                    uint32_t c2_len, std::string *err)
	{
		const size_t d = cfg_.d_model;
		int rc = 0;
		auto need = [&](ScratchBuf &b, size_t elems) {
			if (rc == 0)
				rc = reserve(b, elems * sizeof(float));
		};
		need(enc_mel_, static_cast<size_t>(n_mels) * n_frames);
		need(enc_c1_, d * c1_len);
		need(enc_c2_, d * c2_len);
		need(enc_h_, d * c2_len);
		need(enc_norm_, d * c2_len);
		need(enc_q_, d * c2_len);
		need(enc_k_, d * c2_len);
		need(enc_v_, d * c2_len);
		need(enc_attn_, d * c2_len);
		need(enc_ffn_, static_cast<size_t>(c2_len) * cfg_.encoder_ffn_dim);
		need(enc_hidden_, d * c2_len);
		if (rc != 0) {
			set_err(err, "HipWhisperBackend: encoder scratch allocation failed");
			return rc;
		}

		rc = upload(enc_mel_.p, mel,
		            static_cast<size_t>(n_mels) * n_frames * sizeof(float));
		if (rc != 0) {
			set_err(err, "HipWhisperBackend: mel upload failed");
			return rc;
		}

		const uint32_t du = cfg_.d_model;
		/* Conv1 (stride 1) + GELU */
		rc = launch(fn_.conv1d_gelu, blocks_for(c1_len), du, 256u,
		            static_cast<const void *>(enc_mel_.p),
		            static_cast<const void *>(conv1_w_.w),
		            static_cast<const void *>(conv1_b_.p), enc_c1_.p, n_mels, n_frames, du,
		            c1_len, 1u);
		/* Conv2 (stride 2) + GELU */
		if (rc == 0) {
			rc = launch(fn_.conv1d_gelu, blocks_for(c2_len), du, 256u,
			            static_cast<const void *>(enc_c1_.p),
			            static_cast<const void *>(conv2_w_.w),
			            static_cast<const void *>(conv2_b_.p), enc_c2_.p, du, c1_len,
			            du, c2_len, 2u);
		}
		/* Transpose [d, c2_len] -> [c2_len, d] + encoder positional embeddings */
		if (rc == 0) {
			rc = launch(fn_.add_pos, blocks_for(static_cast<uint64_t>(c2_len) * du), 1u,
			            256u, static_cast<const void *>(enc_c2_.p),
			            static_cast<const void *>(enc_pos_emb_.w), enc_h_.p, c2_len,
			            du);
		}

		const uint32_t enc_heads = cfg_.encoder_attention_heads;
		const uint32_t enc_hdim = cfg_.encoder_head_dim();
		const float enc_scale = 1.0f / std::sqrt(static_cast<float>(enc_hdim));

		for (uint32_t l = 0u; rc == 0 && l < cfg_.encoder_layers; ++l) {
			const auto &lw = enc_layers_[l];
			rc = layernorm(enc_h_.p, lw.self_attn_ln, enc_norm_.p, c2_len, du);
			if (rc == 0)
				rc = linear(enc_norm_.p, c2_len, lw.q_proj, enc_q_.p);
			if (rc == 0)
				rc = linear(enc_norm_.p, c2_len, lw.k_proj, enc_k_.p);
			if (rc == 0)
				rc = linear(enc_norm_.p, c2_len, lw.v_proj, enc_v_.p);
			if (rc == 0) {
				rc = launch(fn_.mha_encoder, c2_len, enc_heads, 128u,
				            static_cast<const void *>(enc_q_.p),
				            static_cast<const void *>(enc_k_.p),
				            static_cast<const void *>(enc_v_.p), enc_attn_.p,
				            c2_len, enc_heads, enc_hdim, enc_scale);
			}
			if (rc == 0) {
				rc = linear(enc_attn_.p, c2_len, lw.out_proj, enc_h_.p,
				            /*add_residual=*/true);
			}
			if (rc == 0)
				rc = layernorm(enc_h_.p, lw.final_ln, enc_norm_.p, c2_len, du);
			if (rc == 0) {
				rc = linear(enc_norm_.p, c2_len, lw.fc1, enc_ffn_.p,
				            /*add_residual=*/false, /*apply_gelu=*/true);
			}
			if (rc == 0) {
				rc = linear(enc_ffn_.p, c2_len, lw.fc2, enc_h_.p,
				            /*add_residual=*/true);
			}
		}

		if (rc == 0)
			rc = layernorm(enc_h_.p, enc_ln_, enc_hidden_.p, c2_len, du);

		for (uint32_t l = 0u; rc == 0 && l < cfg_.decoder_layers; ++l) {
			rc = linear(enc_hidden_.p, c2_len, dec_layers_[l].cross_k, cross_k_[l].p);
			if (rc == 0) {
				rc = linear(enc_hidden_.p, c2_len, dec_layers_[l].cross_v,
				            cross_v_[l].p);
			}
		}

		if (rc == 0)
			rc = reset_decoder_kv_locked();

		if (rc != 0)
			set_err(err, "HipWhisperBackend: encoder kernel launch failed");
		return rc;
	}

	int decode_tokens_impl(const int32_t *token_ids, uint32_t n_tokens, uint32_t start_pos,
	                       std::vector<float> &out_logits, std::string *err)
	{
		const size_t d = cfg_.d_model;
		int rc = 0;
		auto need = [&](ScratchBuf &b, size_t bytes) {
			if (rc == 0)
				rc = reserve(b, bytes);
		};
		need(dec_tok_ids_, static_cast<size_t>(n_tokens) * sizeof(int32_t));
		need(dec_h_, static_cast<size_t>(n_tokens) * d * sizeof(float));
		need(dec_norm_, static_cast<size_t>(n_tokens) * d * sizeof(float));
		need(dec_q_, static_cast<size_t>(n_tokens) * d * sizeof(float));
		need(dec_attn_, static_cast<size_t>(n_tokens) * d * sizeof(float));
		need(dec_ffn_,
		     static_cast<size_t>(n_tokens) * cfg_.decoder_ffn_dim * sizeof(float));
		if (rc != 0) {
			set_err(err, "HipWhisperBackend: decoder scratch allocation failed");
			return rc;
		}

		rc = upload(dec_tok_ids_.p, token_ids,
		            static_cast<size_t>(n_tokens) * sizeof(int32_t));
		if (rc != 0) {
			set_err(err, "HipWhisperBackend: token id upload failed");
			return rc;
		}

		const uint32_t du = cfg_.d_model;
		const uint32_t dec_heads = cfg_.decoder_attention_heads;
		const uint32_t dec_hdim = cfg_.decoder_head_dim();
		const float dec_scale = 1.0f / std::sqrt(static_cast<float>(dec_hdim));
		const uint32_t kv_len = start_pos + n_tokens;

		rc = launch(fn_.embed_tokens, blocks_for(static_cast<uint64_t>(n_tokens) * du), 1u,
		            256u, static_cast<const void *>(dec_tok_ids_.p),
		            static_cast<const void *>(dec_tok_emb_.w),
		            static_cast<const void *>(dec_pos_emb_.w), dec_h_.p, n_tokens,
		            start_pos, du, cfg_.vocab_size);

		for (uint32_t l = 0u; rc == 0 && l < cfg_.decoder_layers; ++l) {
			const auto &lw = dec_layers_[l];
			void *sk_dst = static_cast<uint8_t *>(self_k_[l].p) +
			               static_cast<size_t>(start_pos) * d * sizeof(float);
			void *sv_dst = static_cast<uint8_t *>(self_v_[l].p) +
			               static_cast<size_t>(start_pos) * d * sizeof(float);

			/* 1. Causal self-attention */
			rc = layernorm(dec_h_.p, lw.self_attn_ln, dec_norm_.p, n_tokens, du);
			if (rc == 0)
				rc = linear(dec_norm_.p, n_tokens, lw.self_q, dec_q_.p);
			if (rc == 0)
				rc = linear(dec_norm_.p, n_tokens, lw.self_k, sk_dst);
			if (rc == 0)
				rc = linear(dec_norm_.p, n_tokens, lw.self_v, sv_dst);
			if (rc == 0) {
				rc = launch(fn_.mha_self_causal, n_tokens, dec_heads, 128u,
				            static_cast<const void *>(dec_q_.p),
				            static_cast<const void *>(self_k_[l].p),
				            static_cast<const void *>(self_v_[l].p), dec_attn_.p,
				            n_tokens, kv_len, start_pos, dec_heads, dec_hdim,
				            dec_scale);
			}
			if (rc == 0) {
				rc = linear(dec_attn_.p, n_tokens, lw.self_out, dec_h_.p,
				            /*add_residual=*/true);
			}

			/* 2. Cross-attention over cached encoder K/V */
			if (rc == 0)
				rc = layernorm(dec_h_.p, lw.cross_attn_ln, dec_norm_.p, n_tokens,
				               du);
			if (rc == 0)
				rc = linear(dec_norm_.p, n_tokens, lw.cross_q, dec_q_.p);
			if (rc == 0) {
				rc = launch(fn_.mha_cross, n_tokens, dec_heads, 128u,
				            static_cast<const void *>(dec_q_.p),
				            static_cast<const void *>(cross_k_[l].p),
				            static_cast<const void *>(cross_v_[l].p), dec_attn_.p,
				            n_tokens, enc_frames_, dec_heads, dec_hdim, dec_scale);
			}
			if (rc == 0) {
				rc = linear(dec_attn_.p, n_tokens, lw.cross_out, dec_h_.p,
				            /*add_residual=*/true);
			}

			/* 3. FFN (GELU) */
			if (rc == 0)
				rc = layernorm(dec_h_.p, lw.final_ln, dec_norm_.p, n_tokens, du);
			if (rc == 0) {
				rc = linear(dec_norm_.p, n_tokens, lw.fc1, dec_ffn_.p,
				            /*add_residual=*/false, /*apply_gelu=*/true);
			}
			if (rc == 0) {
				rc = linear(dec_ffn_.p, n_tokens, lw.fc2, dec_h_.p,
				            /*add_residual=*/true);
			}
		}

		/* Final LayerNorm + LM head on the last token only. */
		if (rc == 0) {
			const void *last_h = static_cast<const uint8_t *>(dec_h_.p) +
			                     static_cast<size_t>(n_tokens - 1u) * d * sizeof(float);
			rc = layernorm(last_h, dec_ln_, dec_last_norm_.p, 1u, du);
		}
		if (rc == 0) {
			const DevMat &lm_w = lm_head_tied_ ? dec_tok_emb_ : proj_out_;
			rc = launch(fn_.lm_head, (cfg_.vocab_size + 7u) / 8u, 1u, 256u,
			            static_cast<const void *>(dec_last_norm_.p),
			            static_cast<const void *>(lm_w.w), dec_logits_.p,
			            cfg_.vocab_size, du);
		}
		if (rc != 0) {
			set_err(err, "HipWhisperBackend: decoder kernel launch failed");
			return rc;
		}

		out_logits.resize(cfg_.vocab_size);
		if (!rt_ || rt_->copy_d2h(out_logits.data(), dec_logits_.p,
		                          static_cast<size_t>(cfg_.vocab_size) * sizeof(float),
		                          nullptr, err) != 0) {
			set_err(err, "HipWhisperBackend: logits D2H copy failed");
			return -EIO;
		}
		return 0;
	}

	HipRuntime *shared_rt_ = nullptr;
	bool has_cfg_ = false;
	HipRuntimeConfig cfg_rt_{};
	std::unique_ptr<HipRuntime> owned_rt_;
	HipRuntime *rt_ = nullptr;
	Fns fn_{};

	WhisperConfig cfg_{};
	bool initialized_ = false;
	uint32_t enc_frames_ = 0u;
	bool lm_head_tied_ = true;
	size_t dev_bytes_ = 0u;
	std::vector<Alloc> allocs_;

	DevMat conv1_w_;
	DevVec conv1_b_;
	DevMat conv2_w_;
	DevVec conv2_b_;
	DevMat enc_pos_emb_;
	std::vector<DevEncLayer> enc_layers_;
	DevLayerNorm enc_ln_;

	DevMat dec_tok_emb_;
	DevMat dec_pos_emb_;
	std::vector<DevDecLayer> dec_layers_;
	DevLayerNorm dec_ln_;
	DevMat proj_out_;

	std::vector<ScratchBuf> self_k_;
	std::vector<ScratchBuf> self_v_;
	std::vector<ScratchBuf> cross_k_;
	std::vector<ScratchBuf> cross_v_;

	ScratchBuf enc_mel_;
	ScratchBuf enc_c1_;
	ScratchBuf enc_c2_;
	ScratchBuf enc_h_;
	ScratchBuf enc_norm_;
	ScratchBuf enc_q_;
	ScratchBuf enc_k_;
	ScratchBuf enc_v_;
	ScratchBuf enc_attn_;
	ScratchBuf enc_ffn_;
	ScratchBuf enc_hidden_;

	ScratchBuf dec_tok_ids_;
	ScratchBuf dec_h_;
	ScratchBuf dec_norm_;
	ScratchBuf dec_q_;
	ScratchBuf dec_attn_;
	ScratchBuf dec_ffn_;
	ScratchBuf dec_last_norm_;
	ScratchBuf dec_logits_;
};

} /* namespace */

std::unique_ptr<WhisperBackend> create_hip_whisper_backend(HipRuntime *shared_rt,
                                                           const HipRuntimeConfig *rt_cfg)
{
	return std::make_unique<HipWhisperBackend>(shared_rt, rt_cfg);
}

} /* namespace cinder */
