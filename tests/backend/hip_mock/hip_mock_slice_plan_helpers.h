#pragma once

#include "backend/hip_mock/hip_mock_harness.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "harness/mini_gguf.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_exl3.h"
#include "quant/quant_fitq.h"

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder::hip_mock_test
{

inline uint32_t sp_f32_to_bits(float v)
{
	uint32_t u = 0u;
	std::memcpy(&u, &v, sizeof(u));
	return u;
}

struct QuantOverlayTensor {
	TensorView tv;
	std::vector<std::vector<uint8_t>> planes;
};

inline QuantOverlayTensor make_fitq_packed_overlay(const std::string &name, uint32_t K, uint32_t R,
                                                   uint32_t ro_log2)
{
	QuantOverlayTensor out;
	const FitqCodeSpec *sp = fitq_code_spec(FitqCode::T4);
	const uint32_t W = sp ? sp->W : 32u;
	const uint32_t row_bytes = (K / 16u) * W * 4u;
	const size_t w_bytes = static_cast<size_t>(R / 16u) * row_bytes;
	const size_t s_bytes = static_cast<size_t>(R) * 2u;

	const bool has_out_signs = (ro_log2 > 0u);
	const size_t os_bytes = ((static_cast<size_t>(R) + 31u) / 32u) * 4u;
	out.planes.resize(has_out_signs ? 3u : 2u);
	out.planes[0].assign(w_bytes, 0x11u);
	out.planes[1].assign(s_bytes, 0u);
	const uint16_t one_f16 = 0x3C00u;
	for (uint32_t r = 0u; r < R; r++)
		std::memcpy(out.planes[1].data() + static_cast<size_t>(r) * 2u, &one_f16, 2u);
	if (has_out_signs)
		out.planes[2].assign(os_bytes, 0u);

	TensorView &tv = out.tv;
	tv.name = name;
	tv.format = WeightFormat::Fitq;
	tv.type = GgmlType::Unknown;
	tv.ndims = 2u;
	tv.dims[0] = K;
	tv.dims[1] = R;
	tv.dims[2] = 1u;
	tv.dims[3] = 1u;
	tv.bundle.format = WeightFormat::Fitq;
	tv.bundle.ggml_type = GgmlType::Unknown;
	tv.bundle.bits = sp ? sp->bits_half / 2u : 4u;
	tv.bundle.format_flags = fitq_pack_flags(FitqKind::Packed, FitqCode::T4, 0u, ro_log2, false,
	                                         has_out_signs, false);
	tv.bundle.format_meta[0] = fitq_pack_meta0(sp_f32_to_bits(0.5f), W);
	tv.bundle.n_planes = has_out_signs ? 3u : 2u;
	tv.bundle.materialized = false;
	tv.bundle.planes[0].dtype = PlaneDtype::U32;
	tv.bundle.planes[0].layout = PlaneLayout::Tiled2D;
	tv.bundle.planes[0].tile_r = 16u;
	tv.bundle.planes[0].tile_k = 16u;
	tv.bundle.planes[0].row_bytes = row_bytes;
	tv.bundle.planes[0].nbytes = w_bytes;
	tv.bundle.planes[1].dtype = PlaneDtype::F16;
	tv.bundle.planes[1].layout = PlaneLayout::OutputVec;
	tv.bundle.planes[1].tile_r = 1u;
	tv.bundle.planes[1].tile_k = 1u;
	tv.bundle.planes[1].row_bytes = 2u;
	tv.bundle.planes[1].nbytes = s_bytes;
	if (has_out_signs) {
		tv.bundle.planes[2].dtype = PlaneDtype::U32;
		tv.bundle.planes[2].layout = PlaneLayout::Tiled2D;
		tv.bundle.planes[2].tile_r = 32u;
		tv.bundle.planes[2].tile_k = 1u;
		tv.bundle.planes[2].row_bytes = 4u;
		tv.bundle.planes[2].nbytes = os_bytes;
	}
	return out;
}

inline QuantOverlayTensor make_exl3_overlay(const std::string &name, uint32_t K, uint32_t R)
{
	QuantOverlayTensor out;
	const uint32_t halves = 8u;
	const uint32_t n_pad = ((R + 127u) / 128u) * 128u;
	const size_t trellis_bytes = static_cast<size_t>(exl3_trellis_nbytes(K, n_pad, halves));
	out.planes.resize(3u);
	out.planes[0].assign(trellis_bytes, 0x22u);
	out.planes[1].assign(static_cast<size_t>(K) * 2u, 0u);
	out.planes[2].assign(static_cast<size_t>(n_pad) * 2u, 0u);

	TensorView &tv = out.tv;
	tv.name = name;
	tv.format = WeightFormat::Exl3;
	tv.type = GgmlType::Unknown;
	tv.ndims = 2u;
	tv.dims[0] = K;
	tv.dims[1] = R;
	tv.dims[2] = 1u;
	tv.dims[3] = 1u;
	tv.bundle.format = WeightFormat::Exl3;
	tv.bundle.ggml_type = GgmlType::Unknown;
	tv.bundle.bits = halves / 2u;
	tv.bundle.group_size = 128u;
	tv.bundle.format_flags = static_cast<uint32_t>(Exl3Codebook::Mcg);
	tv.bundle.format_meta[0] = halves;
	tv.bundle.format_meta[1] = n_pad;
	tv.bundle.n_planes = 3u;
	tv.bundle.materialized = false;
	tv.bundle.planes[0].dtype = PlaneDtype::I16;
	tv.bundle.planes[0].layout = PlaneLayout::OpaqueBlob;
	tv.bundle.planes[0].tile_r = 16u;
	tv.bundle.planes[0].tile_k = 16u;
	tv.bundle.planes[0].row_bytes = 0u;
	tv.bundle.planes[0].nbytes = trellis_bytes;
	tv.bundle.planes[1].dtype = PlaneDtype::F16;
	tv.bundle.planes[1].layout = PlaneLayout::InputVec;
	tv.bundle.planes[1].tile_r = 1u;
	tv.bundle.planes[1].tile_k = 1u;
	tv.bundle.planes[1].row_bytes = 0u;
	tv.bundle.planes[1].nbytes = out.planes[1].size();
	tv.bundle.planes[2].dtype = PlaneDtype::F16;
	tv.bundle.planes[2].layout = (n_pad > R) ? PlaneLayout::Tiled2D : PlaneLayout::OutputVec;
	tv.bundle.planes[2].tile_r = (n_pad > R) ? 128u : 1u;
	tv.bundle.planes[2].tile_k = 1u;
	tv.bundle.planes[2].row_bytes = (n_pad > R) ? (128u * 2u) : 2u;
	tv.bundle.planes[2].nbytes = out.planes[2].size();
	return out;
}

inline QuantOverlayTensor make_awq_overlay(const std::string &name, uint32_t K, uint32_t R)
{
	QuantOverlayTensor out;
	const uint32_t gs = 32u;
	const uint32_t w_rb = (R / 8u) * 4u;
	const uint32_t s_rb = R * 2u;
	out.planes.resize(3u);
	out.planes[0].assign(static_cast<size_t>(K) * w_rb, 0u);
	out.planes[1].assign(static_cast<size_t>(K / gs) * s_rb, 0u);
	out.planes[2].assign(static_cast<size_t>(K / gs) * w_rb, 0u);

	TensorView &tv = out.tv;
	tv.name = name;
	tv.format = WeightFormat::AwqGptq;
	tv.type = GgmlType::Unknown;
	tv.ndims = 2u;
	tv.dims[0] = K;
	tv.dims[1] = R;
	tv.dims[2] = 1u;
	tv.dims[3] = 1u;
	tv.bundle.format = WeightFormat::AwqGptq;
	tv.bundle.ggml_type = GgmlType::Unknown;
	tv.bundle.bits = 4u;
	tv.bundle.group_size = gs;
	tv.bundle.format_flags = kAwqGptqKindAwqGemm | kAwqGptqFlagHasQzeros;
	tv.bundle.format_meta[0] = R;
	tv.bundle.n_planes = 3u;
	tv.bundle.materialized = false;
	tv.bundle.planes[0].dtype = PlaneDtype::I32;
	tv.bundle.planes[0].layout = PlaneLayout::OpaqueBlob;
	tv.bundle.planes[0].tile_r = 1u;
	tv.bundle.planes[0].tile_k = 1u;
	tv.bundle.planes[0].row_bytes = 0u;
	tv.bundle.planes[0].nbytes = out.planes[0].size();
	tv.bundle.planes[1].dtype = PlaneDtype::F16;
	tv.bundle.planes[1].layout = PlaneLayout::OpaqueBlob;
	tv.bundle.planes[1].tile_r = 1u;
	tv.bundle.planes[1].tile_k = 1u;
	tv.bundle.planes[1].row_bytes = 0u;
	tv.bundle.planes[1].nbytes = out.planes[1].size();
	tv.bundle.planes[2].dtype = PlaneDtype::I32;
	tv.bundle.planes[2].layout = PlaneLayout::OpaqueBlob;
	tv.bundle.planes[2].tile_r = 1u;
	tv.bundle.planes[2].tile_k = 1u;
	tv.bundle.planes[2].row_bytes = 0u;
	tv.bundle.planes[2].nbytes = out.planes[2].size();
	return out;
}

class OverlayStore final : public ModelStore
{
public:
	explicit OverlayStore(const ModelStore &base) : base_(base) {}

	void put(QuantOverlayTensor t)
	{
		std::string nm = t.tv.name;
		overlays_[nm] = std::move(t);
	}

	bool is_open() const override
	{
		return base_.is_open();
	}
	size_t file_size() const override
	{
		return base_.file_size();
	}
	size_t shard_count() const override
	{
		return base_.shard_count();
	}
	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = overlays_.find(name);
		if (it != overlays_.end())
			return &it->second.tv;
		return base_.find_tensor(name);
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override
	{
		base_.for_each_tensor([&](const std::string &nm, const TensorView &tv) {
			auto it = overlays_.find(nm);
			fn(nm, it != overlays_.end() ? it->second.tv : tv);
		});
		for (const auto &kv : overlays_) {
			if (!base_.find_tensor(kv.first))
				fn(kv.first, kv.second.tv);
		}
	}
	int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override
	{
		return base_.parse_model_config(out, err);
	}
	int resolve_tokenizer_source(TokenizerSource &tok,
	                             std::string *err = nullptr) const override
	{
		return base_.resolve_tokenizer_source(tok, err);
	}
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
	                       const uint8_t **out_ptr, size_t *out_nbytes,
	                       std::string *err = nullptr) const override
	{
		if (overlays_.count(tv.name))
			return -ENOTSUP;
		return base_.materialize_tensor(tv, scratch, out_ptr, out_nbytes, err);
	}
	int materialize_bundle(const TensorView &tv,
	                       std::vector<std::vector<uint8_t>> &plane_scratch, WeightBundle &out,
	                       std::string *err = nullptr) const override
	{
		auto it = overlays_.find(tv.name);
		if (it != overlays_.end()) {
			plane_scratch = it->second.planes;
			out = it->second.tv.bundle;
			out.materialized = true;
			for (uint32_t p = 0u; p < out.n_planes; p++)
				out.planes[p].data = plane_scratch[p].data();
			return 0;
		}
		return base_.materialize_bundle(tv, plane_scratch, out, err);
	}

private:
	const ModelStore &base_;
	std::unordered_map<std::string, QuantOverlayTensor> overlays_;
};

inline void write_qwen35_fused_capable_gguf(const TempFile &tf, uint32_t d, uint32_t vh,
                                            uint32_t vd, uint32_t kh, uint32_t kd,
                                            bool include_split_tensors)
{
	test_synth::MiniGgufWriter w;
	const uint32_t n_layers = 2u;
	const uint32_t nh = 2u, nkv = 2u, hd = 16u, vocab = 16u, d_ff = 64u, conv_k = 4u;
	const uint32_t inner = vh * vd;
	const uint32_t qkv_dim = 2u * kh * kd + inner;

	w.add_str("general.architecture", "qwen35");
	w.add_u32("qwen35.block_count", n_layers);
	w.add_u32("qwen35.embedding_length", d);
	w.add_u32("qwen35.feed_forward_length", d_ff);
	w.add_u32("qwen35.attention.head_count", nh);
	w.add_u32("qwen35.attention.head_count_kv", nkv);
	w.add_u32("qwen35.attention.key_length", hd);
	w.add_u32("qwen35.full_attention_interval", 2u);
	w.add_u32("qwen35.ssm.conv_kernel", conv_k);
	w.add_u32("qwen35.ssm.state_size", kd);
	w.add_u32("qwen35.ssm.group_count", kh);
	w.add_u32("qwen35.ssm.time_step_rank", vh);
	w.add_u32("qwen35.ssm.inner_size", inner);

	std::mt19937 rng(1234u);
	w.add_f32_tensor("token_embd.weight", {d, vocab}, test_synth::rvec(rng, d * vocab, 0.05f));
	w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));

	w.add_f32_tensor("blk.0.attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
	w.add_f32_tensor("blk.0.post_attention_norm.weight", {d}, std::vector<float>(d, 1.0f));
	if (include_split_tensors) {
		w.add_f32_tensor("blk.0.attn_qkv.weight", {d, qkv_dim},
		                 test_synth::rvec(rng, d * qkv_dim, 0.05f));
		w.add_f32_tensor("blk.0.attn_gate.weight", {d, inner},
		                 test_synth::rvec(rng, d * inner, 0.05f));
		w.add_f32_tensor("blk.0.ssm_alpha.weight", {d, vh},
		                 test_synth::rvec(rng, d * vh, 0.05f));
		w.add_f32_tensor("blk.0.ssm_beta.weight", {d, vh},
		                 test_synth::rvec(rng, d * vh, 0.05f));
	} else {
		w.add_f32_tensor("blk.0.attn_qkvz.weight", {d, qkv_dim + inner},
		                 test_synth::rvec(rng, d * (qkv_dim + inner), 0.05f));
		w.add_f32_tensor("blk.0.ssm_ba.weight", {d, 2u * vh},
		                 test_synth::rvec(rng, d * 2u * vh, 0.05f));
	}
	w.add_f32_tensor("blk.0.ssm_dt.bias", {vh}, std::vector<float>(vh, 0.01f));
	w.add_f32_tensor("blk.0.ssm_a", {vh}, std::vector<float>(vh, -0.5f));
	w.add_f32_tensor("blk.0.ssm_conv1d.weight", {conv_k, qkv_dim},
	                 std::vector<float>(conv_k * qkv_dim, 0.01f));
	w.add_f32_tensor("blk.0.ssm_norm.weight", {vd}, std::vector<float>(vd, 1.0f));
	w.add_f32_tensor("blk.0.ssm_out.weight", {inner, d},
	                 test_synth::rvec(rng, inner * d, 0.05f));
	w.add_f32_tensor("blk.0.ffn_gate.weight", {d, d_ff},
	                 test_synth::rvec(rng, d * d_ff, 0.05f));
	w.add_f32_tensor("blk.0.ffn_up.weight", {d, d_ff}, test_synth::rvec(rng, d * d_ff, 0.05f));
	w.add_f32_tensor("blk.0.ffn_down.weight", {d_ff, d},
	                 test_synth::rvec(rng, d_ff * d, 0.05f));

	w.add_f32_tensor("blk.1.attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
	w.add_f32_tensor("blk.1.post_attention_norm.weight", {d}, std::vector<float>(d, 1.0f));
	w.add_f32_tensor("blk.1.attn_q.weight", {d, 2u * nh * hd},
	                 test_synth::rvec(rng, d * 2u * nh * hd, 0.05f));
	w.add_f32_tensor("blk.1.attn_k.weight", {d, nkv * hd},
	                 test_synth::rvec(rng, d * nkv * hd, 0.05f));
	w.add_f32_tensor("blk.1.attn_v.weight", {d, nkv * hd},
	                 test_synth::rvec(rng, d * nkv * hd, 0.05f));
	w.add_f32_tensor("blk.1.attn_output.weight", {nh * hd, d},
	                 test_synth::rvec(rng, nh * hd * d, 0.05f));
	w.add_f32_tensor("blk.1.attn_q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
	w.add_f32_tensor("blk.1.attn_k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
	w.add_f32_tensor("blk.1.ffn_gate.weight", {d, d_ff},
	                 test_synth::rvec(rng, d * d_ff, 0.05f));
	w.add_f32_tensor("blk.1.ffn_up.weight", {d, d_ff}, test_synth::rvec(rng, d * d_ff, 0.05f));
	w.add_f32_tensor("blk.1.ffn_down.weight", {d_ff, d},
	                 test_synth::rvec(rng, d_ff * d, 0.05f));
	CHECK(w.write(tf.path));
}

} /* namespace cinder::hip_mock_test */
