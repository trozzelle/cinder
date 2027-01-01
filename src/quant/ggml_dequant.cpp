/*
 * Cinder Stage 2b.1 / 2b.2: quant/ggml_dequant.cpp
 *
 * Shared GGML dequantization (F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q2_K,
 * Q3_K, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ4_NL, IQ3_S, IQ4_XS, NVFP4) and tensor
 * validation helpers.
 */

#include "quant/ggml_dequant.h"
#include "quant/internal/ggml_dequant_internal.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace cinder
{

void dequantize_row(GgmlType type, const uint8_t *row_ptr, uint64_t ne0, float *out)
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

	case GgmlType::Q4_0: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 18u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			float *dst = out + b * 32u;
			for (int l = 0; l < 16; l++) {
				const int q0 = static_cast<int>(qs[l] & 0x0Fu) - 8;
				const int q1 = static_cast<int>(qs[l] >> 4) - 8;
				dst[l] = d * static_cast<float>(q0);
				dst[l + 16] = d * static_cast<float>(q1);
			}
		}
		return;
	}

	case GgmlType::Q4_1: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 20u;
			const float d = f16_to_f32(read_u16_le(blk));
			const float m = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *qs = blk + 4u;
			float *dst = out + b * 32u;
			for (int l = 0; l < 16; l++) {
				dst[l] = d * static_cast<float>(qs[l] & 0x0Fu) + m;
				dst[l + 16] = d * static_cast<float>(qs[l] >> 4) + m;
			}
		}
		return;
	}

	case GgmlType::MXFP4: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 17u;
			const float d = ggml_e8m0_to_fp32_half(blk[0]);
			const uint8_t *qs = blk + 1u;
			float *dst = out + b * 32u;
			for (int l = 0; l < 16; l++) {
				dst[l] = static_cast<float>(kvalues_nvfp4[qs[l] & 0x0Fu]) * d;
				dst[l + 16] = static_cast<float>(kvalues_nvfp4[qs[l] >> 4]) * d;
			}
		}
		return;
	}

	case GgmlType::Q5_0: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 22u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint32_t qh = read_u32_le(blk + 2u);
			const uint8_t *qs = blk + 6u;
			float *dst = out + b * 32u;
			for (int l = 0; l < 16; l++) {
				const uint32_t xh0 = ((qh >> l) & 1u) << 4;
				const uint32_t xh1 = ((qh >> (l + 16)) & 1u) << 4;
				const int q0 = static_cast<int>((qs[l] & 0x0Fu) | xh0) - 16;
				const int q1 = static_cast<int>((qs[l] >> 4) | xh1) - 16;
				dst[l] = d * static_cast<float>(q0);
				dst[l + 16] = d * static_cast<float>(q1);
			}
		}
		return;
	}

	case GgmlType::Q5_1: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 24u;
			const float d = f16_to_f32(read_u16_le(blk));
			const float m = f16_to_f32(read_u16_le(blk + 2u));
			const uint32_t qh = read_u32_le(blk + 4u);
			const uint8_t *qs = blk + 8u;
			float *dst = out + b * 32u;
			for (int l = 0; l < 16; l++) {
				const uint32_t xh0 = ((qh >> l) & 1u) << 4;
				const uint32_t xh1 = ((qh >> (l + 16)) & 1u) << 4;
				const uint32_t q0 = (qs[l] & 0x0Fu) | xh0;
				const uint32_t q1 = (qs[l] >> 4) | xh1;
				dst[l] = d * static_cast<float>(q0) + m;
				dst[l + 16] = d * static_cast<float>(q1) + m;
			}
		}
		return;
	}

	case GgmlType::IQ4_NL: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 18u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			float *dst = out + b * 32u;
			for (int l = 0; l < 16; l++) {
				dst[l] = d * static_cast<float>(kvalues_iq4nl[qs[l] & 0x0Fu]);
				dst[l + 16] = d * static_cast<float>(kvalues_iq4nl[qs[l] >> 4]);
			}
		}
		return;
	}

	case GgmlType::NVFP4: {
		const uint64_t nb = ne0 / 64u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 36u;
			const uint8_t *qs = blk + 4u;
			float *dst = out + b * 64u;
			for (int s = 0; s < 4; s++) {
				const float d = ue4m3_to_f32(blk[s]);
				for (int j = 0; j < 8; j++) {
					const uint8_t q = qs[s * 8 + j];
					dst[s * 16 + j] =
						static_cast<float>(kvalues_nvfp4[q & 0x0Fu]) * d;
					dst[s * 16 + j + 8] =
						static_cast<float>(kvalues_nvfp4[q >> 4]) * d;
				}
			}
		}
		return;
	}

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
			const float d = f16_to_f32(read_u16_le(blk));
			const float dmin = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qs = blk + 16u;
			float *dst = out + b * 256u;

			for (int j = 0; j < 4; j++) {
				uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4(2 * j, scales, sc0, m0);
				get_scale_min_k4(2 * j + 1, scales, sc1, m1);
				const float d1 = d * static_cast<float>(sc0);
				const float min1 = dmin * static_cast<float>(m0);
				const float d2 = d * static_cast<float>(sc1);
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
			const uint8_t *blk = row_ptr + b * 176u;
			const float d = f16_to_f32(read_u16_le(blk));
			const float dmin = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qh = blk + 16u;
			const uint8_t *qs = blk + 48u;
			float *dst = out + b * 256u;

			uint8_t u1 = 1u;
			uint8_t u2 = 2u;
			for (int j = 0; j < 4; j++) {
				uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4(2 * j, scales, sc0, m0);
				get_scale_min_k4(2 * j + 1, scales, sc1, m1);
				const float d1 = d * static_cast<float>(sc0);
				const float min1 = dmin * static_cast<float>(m0);
				const float d2 = d * static_cast<float>(sc1);
				const float min2 = dmin * static_cast<float>(m1);
				const uint8_t *q = qs + j * 32;
				float *y = dst + j * 64;
				for (int l = 0; l < 32; l++) {
					const uint8_t q1 = static_cast<uint8_t>(
						(q[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u));
					y[l] = d1 * static_cast<float>(q1) - min1;
				}
				for (int l = 0; l < 32; l++) {
					const uint8_t q2 = static_cast<uint8_t>(
						(q[l] >> 4) + ((qh[l] & u2) ? 16u : 0u));
					y[32 + l] = d2 * static_cast<float>(q2) - min2;
				}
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
				const int8_t *scp = sc + n * 8;
				float *y = dst + n * 128;

				for (int l = 0; l < 32; l++) {
					const int is = l / 16;
					const int q1 =
						static_cast<int>((qlp[l + 0] & 0x0Fu) |
					                         (((qhp[l] >> 0) & 3u) << 4)) -
						32;
					const int q2 =
						static_cast<int>((qlp[l + 32] & 0x0Fu) |
					                         (((qhp[l] >> 2) & 3u) << 4)) -
						32;
					const int q3 =
						static_cast<int>((qlp[l + 0] >> 4) |
					                         (((qhp[l] >> 4) & 3u) << 4)) -
						32;
					const int q4 =
						static_cast<int>((qlp[l + 32] >> 4) |
					                         (((qhp[l] >> 6) & 3u) << 4)) -
						32;

					y[l + 0] = d * static_cast<float>(scp[is + 0]) *
					           static_cast<float>(q1);
					y[l + 32] = d * static_cast<float>(scp[is + 2]) *
					            static_cast<float>(q2);
					y[l + 64] = d * static_cast<float>(scp[is + 4]) *
					            static_cast<float>(q3);
					y[l + 96] = d * static_cast<float>(scp[is + 6]) *
					            static_cast<float>(q4);
				}
			}
		}
		return;
	}

	case GgmlType::Q2_K:
		ggml_dequant_detail::dequant_super_blocks(
			type, &ggml_dequant_detail::dequant_block_q2_k, row_ptr, ne0, out);
		return;

	case GgmlType::Q3_K:
		ggml_dequant_detail::dequant_super_blocks(
			type, &ggml_dequant_detail::dequant_block_q3_k, row_ptr, ne0, out);
		return;

	case GgmlType::IQ3_XXS:
		ggml_dequant_detail::dequant_super_blocks(
			type, &ggml_dequant_detail::dequant_block_iq3_xxs, row_ptr, ne0, out);
		return;

	case GgmlType::IQ3_S:
		ggml_dequant_detail::dequant_super_blocks(
			type, &ggml_dequant_detail::dequant_block_iq3_s, row_ptr, ne0, out);
		return;

	case GgmlType::IQ4_XS:
		ggml_dequant_detail::dequant_super_blocks(
			type, &ggml_dequant_detail::dequant_block_iq4_xs, row_ptr, ne0, out);
		return;

	case GgmlType::IQ2_XXS:
		ggml_dequant_detail::dequant_super_blocks(
			type, &ggml_dequant_detail::dequant_block_iq2_xxs, row_ptr, ne0, out);
		return;

	case GgmlType::IQ2_XS:
		ggml_dequant_detail::dequant_super_blocks(
			type, &ggml_dequant_detail::dequant_block_iq2_xs, row_ptr, ne0, out);
		return;

	case GgmlType::IQ2_S:
		ggml_dequant_detail::dequant_super_blocks(
			type, &ggml_dequant_detail::dequant_block_iq2_s, row_ptr, ne0, out);
		return;

	case GgmlType::IQ1_S:
		ggml_dequant_detail::dequant_super_blocks(
			type, &ggml_dequant_detail::dequant_block_iq1_s, row_ptr, ne0, out);
		return;

	case GgmlType::IQ1_M:
		ggml_dequant_detail::dequant_super_blocks(
			type, &ggml_dequant_detail::dequant_block_iq1_m, row_ptr, ne0, out);
		return;

	case GgmlType::TQ1_0:
		ggml_dequant_detail::dequant_super_blocks(
			type, &ggml_dequant_detail::dequant_block_tq1_0, row_ptr, ne0, out);
		return;

	case GgmlType::TQ2_0:
		ggml_dequant_detail::dequant_super_blocks(
			type, &ggml_dequant_detail::dequant_block_tq2_0, row_ptr, ne0, out);
		return;

	default:
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}
}

int load_tensor_f32(const TensorView *tv, std::vector<float> &out)
{
	if (!tv || tv->format != WeightFormat::GgmlBlock)
		return -EINVAL;
	return load_weight_f32(tv, out);
}

int validate_matrix_tensor(const TensorView *tv, uint64_t expected_in, uint64_t expected_out)
{
	if (!tv || tv->format != WeightFormat::GgmlBlock)
		return -EINVAL;
	return validate_weight_matrix(tv, expected_in, expected_out);
}

int validate_expert_tensor(const TensorView *tv, uint64_t expected_in, uint64_t expected_out,
                           uint64_t expected_experts)
{
	if (!tv || tv->format != WeightFormat::GgmlBlock)
		return -EINVAL;
	return validate_weight_expert(tv, expected_in, expected_out, expected_experts);
}

int load_conv1d_weight_f32(const TensorView *conv, uint32_t ssm_conv_kernel, uint32_t ssm_qkv_dim,
                           std::vector<float> &out)
{
	if (!conv || ssm_conv_kernel == 0u || ssm_qkv_dim == 0u)
		return -EINVAL;

	std::vector<float> conv_raw;
	if (load_tensor_f32(conv, conv_raw) != 0 ||
	    conv_raw.size() != static_cast<size_t>(ssm_conv_kernel) * ssm_qkv_dim)
		return -EINVAL;

	if (conv->dims[0] == ssm_conv_kernel) {
		out = std::move(conv_raw);
		return 0;
	}
	if (conv->dims[0] == ssm_qkv_dim && conv->dims[1] == ssm_conv_kernel) {
		out.resize(conv_raw.size());
		for (uint32_t c = 0; c < ssm_qkv_dim; c++) {
			for (uint32_t m = 0; m < ssm_conv_kernel; m++) {
				out[static_cast<size_t>(c) * ssm_conv_kernel + m] =
					conv_raw[static_cast<size_t>(m) * ssm_qkv_dim + c];
			}
		}
		return 0;
	}
	return -EINVAL;
}

int gather_ple_ngram_embeddings(const ModelConfig &cfg, const std::vector<int32_t> &tok_hist,
                                uint32_t pos, uint32_t n_tokens, size_t ple_layer_idx,
                                GgmlType table_type, const uint8_t *table_data, uint64_t table_rows,
                                size_t table_row_bytes, float table_scale, float *dst_out)
{
	if (!table_data || table_rows == 0u || table_row_bytes == 0u || !dst_out)
		return -EINVAL;
	if (table_row_bytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;
	uint64_t total_bytes = 0u;
	if (__builtin_mul_overflow(table_rows, static_cast<uint64_t>(table_row_bytes),
	                           &total_bytes) ||
	    total_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
		return -EINVAL;

	WeightBundle wb{};
	wb.format = WeightFormat::GgmlBlock;
	wb.ggml_type = table_type;
	wb.n_planes = 1u;
	wb.materialized = true;
	wb.planes[0].data = table_data;
	wb.planes[0].nbytes = static_cast<size_t>(total_bytes);
	wb.planes[0].row_bytes = static_cast<uint32_t>(table_row_bytes);
	wb.planes[0].dtype = (table_type == GgmlType::F32)    ? PlaneDtype::F32
	                     : (table_type == GgmlType::F16)  ? PlaneDtype::F16
	                     : (table_type == GgmlType::BF16) ? PlaneDtype::BF16
	                                                      : PlaneDtype::RawBlock;
	wb.planes[0].layout = PlaneLayout::RowMajor;
	return gather_ple_ngram_embeddings_bundle(cfg, tok_hist, pos, n_tokens, ple_layer_idx, wb,
	                                          table_rows, table_scale, dst_out);
}

} /* namespace cinder */
