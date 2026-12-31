/*
 * Cinder: backend/cpu/backend_cpu.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/common/backend.h"
#include "backend/common/backend_capabilities.h"
#include "backend/common/sidecar_host.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "base/cpu_parallel.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <macrdna/metal.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace cinder::cpu_internal
{

CpuRefBackend::CpuRefBackend()
{
	uint32_t hw = std::thread::hardware_concurrency();
	if (hw == 0u)
		hw = 1u;
	if (hw > 8u)
		hw = 8u;
	pool_ = std::make_unique<SimplePool>(hw);
	sidecar_host_ = create_cpu_sidecar_host(*this);
}

CpuRefBackend::~CpuRefBackend() = default;

BackendKind CpuRefBackend::kind() const
{
	return BackendKind::Cpu;
}

std::string CpuRefBackend::device_name() const
{
	return "CPU FP32 Reference";
}

int CpuRefBackend::sync()
{
	return 0;
}

ScopeCapability *CpuRefBackend::scope_capability()
{
	return this;
}

LoraCapability *CpuRefBackend::lora_capability()
{
	return this;
}

int CpuRefBackend::embed_tokens(const int32_t *token_ids, uint32_t n_tokens)
{
	return embed_tokens_with_types(token_ids, nullptr, n_tokens);
}

int CpuRefBackend::embed_tokens_with_types(const int32_t *token_ids, const int32_t *token_type_ids,
                                           uint32_t n_tokens)
{
	if (!has_embed_ || !token_ids || n_tokens == 0u)
		return -EINVAL;

	const size_t d = cfg_.d_model;
	const size_t hc = cfg_.hc_mult;
	const size_t res_dim = cfg_.residual_dim();
	const WeightBundle emb_b = weight_bundle_from_tensor_view(token_embd_);
	const WeightBundle pos_b = has_position_embd_
	                                   ? weight_bundle_from_tensor_view(position_embd_)
	                                   : WeightBundle{};
	const WeightBundle typ_b = has_token_type_embd_
	                                   ? weight_bundle_from_tensor_view(token_type_embd_)
	                                   : WeightBundle{};
	const float emb_scale =
		cfg_.is_bidirectional() ? cfg_.encoder.embed_scale : cfg_.embed_scale;
	std::vector<float> row_tmp;
	if (has_position_embd_ || has_token_type_embd_)
		row_tmp.resize(d);

	hidden_.resize(static_cast<size_t>(n_tokens) * res_dim);
	h_nextn_tokens_ = 0u;

	for (uint32_t t = 0; t < n_tokens; t++) {
		int32_t id = token_ids[t];
		if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
			return -EINVAL;
		float *dst0 = hidden_.data() + static_cast<size_t>(t) * res_dim;
		dequant_weight_row(emb_b, static_cast<uint64_t>(id), d, dst0);
		if (emb_scale != 1.0f) {
			for (size_t i = 0; i < d; i++)
				dst0[i] *= emb_scale;
		}
		if (has_position_embd_) {
			const uint64_t pos_idx =
				static_cast<uint64_t>(cfg_.encoder.pos_embd_offset) + t;
			if (pos_idx >= position_embd_.dims[1])
				return -EINVAL;
			dequant_weight_row(pos_b, pos_idx, d, row_tmp.data());
			for (size_t i = 0; i < d; i++)
				dst0[i] += row_tmp[i];
		}
		if (has_token_type_embd_) {
			const int32_t tid = token_type_ids ? token_type_ids[t] : 0;
			if (tid < 0 || static_cast<uint64_t>(tid) >= token_type_embd_.dims[1])
				return -EINVAL;
			dequant_weight_row(typ_b, static_cast<uint64_t>(tid), d, row_tmp.data());
			for (size_t i = 0; i < d; i++)
				dst0[i] += row_tmp[i];
		}
		if (!token_embd_norm_w_.empty()) {
			layernorm_vec(dst0, token_embd_norm_w_.data(),
			              token_embd_norm_b_.empty() ? nullptr
			                                         : token_embd_norm_b_.data(),
			              dst0, static_cast<uint32_t>(d), cfg_.rms_eps);
		}
		if (!cfg_.has_altup()) {
			for (size_t c = 1; c < hc; c++)
				std::memcpy(dst0 + c * d, dst0, d * sizeof(float));
		}
	}
	if (cfg_.has_altup())
		altup_expand_rows(hidden_.data(), n_tokens);
	return 0;
}

int CpuRefBackend::inject_token_embeddings(uint32_t n_tokens, const uint32_t *row_indices,
                                           const float *embeddings, uint32_t n_rows)
{
	if (n_rows == 0u)
		return 0;
	if (!has_embed_ || !row_indices || !embeddings || n_tokens == 0u)
		return -EINVAL;
	const size_t d = cfg_.d_model;
	const size_t hc = cfg_.hc_mult;
	const size_t res_dim = cfg_.residual_dim();
	if (hidden_.size() < static_cast<size_t>(n_tokens) * res_dim)
		return -EINVAL;
	for (uint32_t i = 0u; i < n_rows; i++) {
		if (row_indices[i] >= n_tokens)
			return -EINVAL;
	}
	if (cfg_.has_altup()) {
		for (uint32_t i = 0u; i < n_rows; i++) {
			float *dst = hidden_.data() + static_cast<size_t>(row_indices[i]) * res_dim;
			std::memcpy(dst, embeddings + static_cast<size_t>(i) * d,
			            d * sizeof(float));
			altup_expand_rows(dst, 1u);
		}
		return 0;
	}
	for (uint32_t i = 0u; i < n_rows; i++) {
		float *dst = hidden_.data() + static_cast<size_t>(row_indices[i]) * res_dim;
		const float *src = embeddings + static_cast<size_t>(i) * d;
		for (size_t c = 0u; c < hc; c++)
			std::memcpy(dst + c * d, src, d * sizeof(float));
	}
	return 0;
}

int CpuRefBackend::set_deepstack_embeddings(uint32_t layer, uint32_t n_tokens,
                                            const uint32_t *row_indices, const float *embeddings,
                                            uint32_t n_rows)
{
	if (n_rows == 0u) {
		pending_deepstack_.erase(layer);
		return 0;
	}
	if (!has_embed_ || !row_indices || !embeddings || n_tokens == 0u)
		return -EINVAL;
	for (uint32_t i = 0u; i < n_rows; i++) {
		if (row_indices[i] >= n_tokens)
			return -EINVAL;
	}
	DeepStackEntry &e = pending_deepstack_[layer];
	e.rows.assign(row_indices, row_indices + n_rows);
	e.emb.assign(embeddings, embeddings + static_cast<size_t>(n_rows) * cfg_.d_model);
	return 0;
}

int CpuRefBackend::set_mrope_positions(const int32_t *pos_3d, uint32_t n_tokens)
{
	pending_mrope_pos_.clear();
	if (n_tokens == 0u)
		return 0;
	if (!pos_3d || !cfg_.has_mrope() || mrope_axis_lut_.empty())
		return -EINVAL;
	pending_mrope_pos_.assign(pos_3d, pos_3d + static_cast<size_t>(n_tokens) * 3u);
	return 0;
}

int CpuRefBackend::set_bidir_attention_spans(const uint32_t *max_k_pos, uint32_t n_tokens)
{
	pending_bidir_max_k_.clear();
	if (!max_k_pos || n_tokens == 0u)
		return 0;
	pending_bidir_max_k_.assign(max_k_pos, max_k_pos + n_tokens);
	return 0;
}

void CpuRefBackend::set_slot_mrope_delta(uint32_t slot_id, int32_t delta)
{
	if (slot_id < slot_mrope_delta_.size())
		slot_mrope_delta_[slot_id] = delta;
}

int32_t CpuRefBackend::slot_mrope_delta(uint32_t slot_id) const
{
	return slot_id < slot_mrope_delta_.size() ? slot_mrope_delta_[slot_id] : 0;
}

int CpuRefBackend::final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only,
                                          float *logits_out)
{
	if (!has_head_ || !logits_out || n_tokens == 0u)
		return -EINVAL;
	if (!has_lm_head_)
		return -ENOTSUP;
	const uint32_t d = cfg_.d_model;
	const uint32_t res_dim = cfg_.residual_dim();
	if (hidden_.size() < static_cast<size_t>(n_tokens) * res_dim)
		return -EINVAL;

	const uint32_t first_t = last_token_only ? (n_tokens - 1u) : 0u;
	const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
	const float *h_src = hidden_.data() + static_cast<size_t>(first_t) * res_dim;

	std::vector<float> normed(static_cast<size_t>(out_tokens) * d);
	if (cfg_.is_glm5()) {
		if (glm5_head_norm(h_src, out_tokens, output_norm_w_, normed.data()) != 0)
			return -EINVAL;
		/* Save the head-normed [out_tokens, d_model] hidden for MTP */
		h_nextn_ = normed;
		h_nextn_tokens_ = out_tokens;
	} else if (cfg_.has_altup()) {
		std::vector<float> collapsed(static_cast<size_t>(out_tokens) * d);
		altup_unembed_rows(h_src, out_tokens, collapsed.data());
		rmsnorm_rows(collapsed.data(), output_norm_w_.data(), normed.data(), out_tokens, d,
		             cfg_.rms_eps);
		h_nextn_ = normed;
		h_nextn_tokens_ = out_tokens;
	} else if (cfg_.has_mhc()) {
		/* Save pre-head [out_tokens, hc_mult * d_model] for MTP */
		h_nextn_.assign(h_src, h_src + static_cast<size_t>(out_tokens) * res_dim);
		h_nextn_tokens_ = out_tokens;
		run_hc_mix(h_src, output_hc_head_, out_tokens, normed.data(), nullptr);
	} else if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
		layernorm_rows(h_src, output_norm_w_.data(),
		               output_norm_b_.empty() ? nullptr : output_norm_b_.data(),
		               normed.data(), out_tokens, d, cfg_.rms_eps);
		/* Save post-output_norm [out_tokens, d_model] for MTP */
		h_nextn_ = normed;
		h_nextn_tokens_ = out_tokens;
	} else {
		rmsnorm_rows(h_src, output_norm_w_.data(), normed.data(), out_tokens, d,
		             cfg_.rms_eps);
		/* Save post-output_norm [out_tokens, d_model] for MTP */
		h_nextn_ = normed;
		h_nextn_tokens_ = out_tokens;
	}

	matmul(normed.data(), out_tokens, lm_head_, nullptr, logits_out);
	apply_logit_scale(logits_out, static_cast<size_t>(out_tokens) * cfg_.vocab_size,
	                  cfg_.logit_scale);
	apply_logit_softcap(logits_out, static_cast<size_t>(out_tokens) * cfg_.vocab_size,
	                    cfg_.final_logit_softcap);
	return 0;
}

int CpuRefBackend::extract_last_hidden(uint32_t n_tokens, float *out_hidden)
{
	if (!has_head_ || !out_hidden || n_tokens == 0u)
		return -EINVAL;
	const uint32_t d = cfg_.d_model;
	const uint32_t res_dim = cfg_.residual_dim();
	if (hidden_.size() < static_cast<size_t>(n_tokens) * res_dim)
		return -EINVAL;

	if (cfg_.is_glm5()) {
		if (glm5_head_norm(hidden_.data(), n_tokens, output_norm_w_, out_hidden) != 0)
			return -EINVAL;
	} else if (cfg_.has_altup()) {
		std::vector<float> collapsed(static_cast<size_t>(n_tokens) * d);
		altup_unembed_rows(hidden_.data(), n_tokens, collapsed.data());
		if (output_norm_w_.empty()) {
			std::memcpy(out_hidden, collapsed.data(),
			            static_cast<size_t>(n_tokens) * d * sizeof(float));
		} else {
			rmsnorm_rows(collapsed.data(), output_norm_w_.data(), out_hidden, n_tokens,
			             d, cfg_.rms_eps);
		}
	} else if (cfg_.has_mhc()) {
		run_hc_mix(hidden_.data(), output_hc_head_, n_tokens, out_hidden, nullptr);
	} else if (output_norm_w_.empty()) {
		std::memcpy(out_hidden, hidden_.data(),
		            static_cast<size_t>(n_tokens) * d * sizeof(float));
	} else if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
		layernorm_rows(hidden_.data(), output_norm_w_.data(),
		               output_norm_b_.empty() ? nullptr : output_norm_b_.data(), out_hidden,
		               n_tokens, d, cfg_.rms_eps);
	} else {
		rmsnorm_rows(hidden_.data(), output_norm_w_.data(), out_hidden, n_tokens, d,
		             cfg_.rms_eps);
	}
	return 0;
}

int CpuRefBackend::collapse_hc_hidden(const float *res_rows, uint32_t n_rows, float *d_model_out)
{
	if (!has_head_ || experts_only_)
		return -ENOTSUP;
	if (!res_rows || !d_model_out || n_rows == 0u)
		return -EINVAL;
	const uint32_t d = cfg_.d_model;
	if (cfg_.is_glm5()) {
		const uint32_t hc = cfg_.hc_mult;
		for (uint32_t t = 0u; t < n_rows; t++) {
			const float *src = res_rows + static_cast<size_t>(t) * hc * d;
			float *dst = d_model_out + static_cast<size_t>(t) * d;
			for (uint32_t i = 0u; i < d; i++) {
				float s = 0.0f;
				for (uint32_t c = 0u; c < hc; c++)
					s += src[static_cast<size_t>(c) * d + i];
				dst[i] = s / static_cast<float>(hc);
			}
		}
		return 0;
	}
	if (cfg_.has_altup()) {
		altup_unembed_rows(res_rows, n_rows, d_model_out);
		return 0;
	}
	if (cfg_.has_mhc()) {
		run_hc_mix(res_rows, output_hc_head_, n_rows, d_model_out, nullptr);
		return 0;
	}
	std::memcpy(d_model_out, res_rows, static_cast<size_t>(n_rows) * d * sizeof(float));
	return 0;
}

int CpuRefBackend::project_hidden_to_logits(const float *d_model_rows, uint32_t n_rows,
                                            float *logits_out)
{
	if (!has_head_ || experts_only_)
		return -ENOTSUP;
	if (!d_model_rows || !logits_out || n_rows == 0u)
		return -EINVAL;
	const uint32_t d = cfg_.d_model;
	if (cfg_.has_mhc() && !cfg_.is_glm5()) {
		matmul(d_model_rows, n_rows, lm_head_, nullptr, logits_out);
		return 0;
	}
	if (output_norm_w_.size() != d)
		return -EINVAL;
	std::vector<float> normed(static_cast<size_t>(n_rows) * d);
	if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
		layernorm_rows(d_model_rows, output_norm_w_.data(),
		               output_norm_b_.empty() ? nullptr : output_norm_b_.data(),
		               normed.data(), n_rows, d, cfg_.rms_eps);
	} else {
		rmsnorm_rows(d_model_rows, output_norm_w_.data(), normed.data(), n_rows, d,
		             cfg_.rms_eps);
	}
	matmul(normed.data(), n_rows, lm_head_, nullptr, logits_out);
	apply_logit_scale(logits_out, static_cast<size_t>(n_rows) * cfg_.vocab_size,
	                  cfg_.logit_scale);
	apply_logit_softcap(logits_out, static_cast<size_t>(n_rows) * cfg_.vocab_size,
	                    cfg_.final_logit_softcap);
	return 0;
}

SidecarDrafterHost *CpuRefBackend::sidecar_drafter_host()
{
	return sidecar_host_.get();
}

int CpuRefBackend::write_hidden_to_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
                                          uint32_t n_tokens, bool wire_f32)
{
	if (!shared || n_tokens == 0u)
		return -EINVAL;

	struct macrdna_metal_buf_info info;
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.cpu_ptr)
		return rc != 0 ? rc : -EIO;

	const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.residual_dim();
	const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	if (hidden_.size() < n_elems)
		return -EINVAL;
	if (byte_offset > info.size || n_bytes > info.size - byte_offset)
		return -EINVAL;

	write_floats_wire(static_cast<uint8_t *>(info.cpu_ptr) + byte_offset, hidden_.data(),
	                  n_elems, wire_f32);
	return 0;
}

int CpuRefBackend::read_hidden_from_shared(macrdna_metal_buf_t *shared, size_t byte_offset,
                                           uint32_t n_tokens, bool wire_f32)
{
	if (!shared || n_tokens == 0u)
		return -EINVAL;

	struct macrdna_metal_buf_info info;
	int rc = macrdna_metal_buf_get_info(shared, &info);
	if (rc != 0 || !info.cpu_ptr)
		return rc != 0 ? rc : -EIO;

	const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.residual_dim();
	const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
	if (byte_offset > info.size || n_bytes > info.size - byte_offset)
		return -EINVAL;

	hidden_.resize(n_elems);
	read_floats_wire(static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset, hidden_.data(),
	                 n_elems, wire_f32);
	h_nextn_tokens_ = 0u;
	return 0;
}

} /* namespace cinder::cpu_internal */

namespace cinder
{

std::unique_ptr<ComputeBackend> create_cpu_backend()
{
	return std::make_unique<cpu_internal::CpuRefBackend>();
}

} /* namespace cinder */
