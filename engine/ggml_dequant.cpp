/*
 * Cinder Stage 2b.1 / 2b.2: engine/ggml_dequant.cpp
 *
 * Shared GGML dequantization (F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q4_K,
 * Q5_K, Q6_K, IQ4_NL) and tensor validation helpers.
 */

#include "ggml_dequant.h"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <utility>

namespace cinder {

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
				dst[l]      = d * static_cast<float>(q0);
				dst[l + 16] = d * static_cast<float>(q1);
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
				dst[l]      = d * static_cast<float>(q0);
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
				dst[l]      = d * static_cast<float>(q0) + m;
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
				dst[l]      = d * static_cast<float>(kvalues_iq4nl[qs[l] & 0x0Fu]);
				dst[l + 16] = d * static_cast<float>(kvalues_iq4nl[qs[l] >> 4]);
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

			uint8_t u1 = 1u;
			uint8_t u2 = 2u;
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

	case GgmlType::MLX_Q4_G32:
	case GgmlType::MLX_Q4_G64:
	case GgmlType::MLX_Q4_G128: {
		const uint32_t gs = ggml_block_size(type);
		const size_t blk_bytes = ggml_type_size(type);
		const uint32_t n_words = gs / 8u;
		const uint64_t nb = ne0 / gs;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * blk_bytes;
			float sc = 0.0f, bi = 0.0f;
			std::memcpy(&sc, blk, 4u);
			std::memcpy(&bi, blk + 4u, 4u);
			float *dst = out + b * gs;
			for (uint32_t w = 0; w < n_words; w++) {
				uint32_t word = 0u;
				std::memcpy(&word, blk + 8u + w * 4u, 4u);
				for (uint32_t j = 0; j < 8u; j++) {
					uint32_t q = (word >> (j * 4u)) & 0xFu;
					dst[w * 8u + j] = std::fmaf(static_cast<float>(q), sc, bi);
				}
			}
		}
		return;
	}

	case GgmlType::MLX_Q8_G32:
	case GgmlType::MLX_Q8_G64:
	case GgmlType::MLX_Q8_G128: {
		const uint32_t gs = ggml_block_size(type);
		const size_t blk_bytes = ggml_type_size(type);
		const uint32_t n_words = gs / 4u;
		const uint64_t nb = ne0 / gs;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * blk_bytes;
			float sc = 0.0f, bi = 0.0f;
			std::memcpy(&sc, blk, 4u);
			std::memcpy(&bi, blk + 4u, 4u);
			float *dst = out + b * gs;
			for (uint32_t w = 0; w < n_words; w++) {
				uint32_t word = 0u;
				std::memcpy(&word, blk + 8u + w * 4u, 4u);
				for (uint32_t j = 0; j < 4u; j++) {
					uint32_t q = (word >> (j * 8u)) & 0xFFu;
					dst[w * 4u + j] = std::fmaf(static_cast<float>(q), sc, bi);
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

int load_tensor_f32(const TensorView *tv, std::vector<float> &out)
{
	if (!tv || tv->format != WeightFormat::GgmlBlock || !tv->data || !ggml_type_supported(tv->type))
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
		dequantize_row(tv->type, tv->data + r * row_bytes, ne0, out.data() + r * ne0);
	return 0;
}

int validate_matrix_tensor(const TensorView *tv, uint64_t expected_in, uint64_t expected_out)
{
	if (!tv || !tv->data || !ggml_type_supported(tv->type))
		return -EINVAL;
	if (tv->ndims < 2u || tv->dims[0] != expected_in || tv->dims[1] != expected_out)
		return -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv->type, tv->dims[0]);
	uint64_t total_bytes = 0u;
	if (row_bytes == 0u ||
	    __builtin_mul_overflow(tv->dims[1], static_cast<uint64_t>(row_bytes), &total_bytes) ||
	    total_bytes > tv->nbytes)
		return -EINVAL;
	return 0;
}

int validate_expert_tensor(const TensorView *tv,
			   uint64_t expected_in,
			   uint64_t expected_out,
			   uint64_t expected_experts)
{
	if (!tv || !tv->data || !ggml_type_supported(tv->type))
		return -EINVAL;
	if (tv->ndims < 3u ||
	    tv->dims[0] != expected_in ||
	    tv->dims[1] != expected_out ||
	    tv->dims[2] != expected_experts)
		return -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv->type, expected_in);
	uint64_t exp_bytes = 0u;
	uint64_t total_bytes = 0u;
	if (row_bytes == 0u ||
	    __builtin_mul_overflow(expected_out, static_cast<uint64_t>(row_bytes), &exp_bytes) ||
	    __builtin_mul_overflow(exp_bytes, expected_experts, &total_bytes) ||
	    total_bytes > tv->nbytes)
		return -EINVAL;
	return 0;
}

int load_conv1d_weight_f32(const TensorView *conv,
			   uint32_t ssm_conv_kernel,
			   uint32_t ssm_qkv_dim,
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

int gather_ple_ngram_embeddings(const ModelConfig &cfg,
				const std::vector<int32_t> &tok_hist,
				uint32_t pos,
				uint32_t n_tokens,
				size_t ple_layer_idx,
				GgmlType table_type,
				const uint8_t *table_data,
				uint64_t table_rows,
				size_t table_row_bytes,
				float table_scale,
				float *dst_out)
{
	if (!table_data || table_rows == 0u || table_row_bytes == 0u || !dst_out)
		return -EINVAL;
	if (pos > tok_hist.size() || n_tokens > tok_hist.size() - pos)
		return -EINVAL;

	const uint32_t ngram   = cfg.ple_ngram_size;
	const uint32_t h_per_n = cfg.ple_heads_per_ngram;
	const uint32_t n_heads = cfg.ple_n_heads;
	const uint32_t hdim    = cfg.ple_head_dim;
	if (ngram < 2u || h_per_n == 0u || n_heads == 0u || hdim == 0u)
		return -EINVAL;

	const size_t n_pl    = cfg.ple_layers.empty() ? 1u : cfg.ple_layers.size();
	const bool has_eos   = (cfg.ple_eos_token_id >= 0);
	const int32_t eos    = has_eos ? cfg.ple_eos_token_id : 0;
	const int32_t img_id = cfg.ple_image_token_id;
	const size_t emb_dim = static_cast<size_t>(n_heads) * hdim;

	std::memset(dst_out, 0, static_cast<size_t>(n_tokens) * emb_dim * sizeof(float));
	std::vector<int32_t> ctx(ngram);

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint32_t p = pos + t;
		ctx[0] = tok_hist[p];
		bool cut = false;
		for (uint32_t s = 1u; s < ngram; s++) {
			if (cut || p < s) {
				cut = true;
				ctx[s] = eos;
			} else {
				const int32_t prev = tok_hist[p - s];
				if ((has_eos && prev == eos) || (img_id >= 0 && prev == img_id)) {
					cut = true;
					ctx[s] = eos;
				} else {
					ctx[s] = prev;
				}
			}
		}

		float *tok_dst = dst_out + static_cast<size_t>(t) * emb_dim;
		for (uint32_t n = 2u; n <= ngram; n++) {
			for (uint32_t k = 0u; k < h_per_n; k++) {
				const uint32_t h_i = (n - 2u) * h_per_n + k;
				if (h_i >= n_heads)
					break;

				size_t m_base = 0u;
				if (cfg.ple_layer_multipliers.size() == n_pl * n_heads * ngram)
					m_base = (ple_layer_idx * n_heads + h_i) * ngram;
				else if (cfg.ple_layer_multipliers.size() == n_pl * ngram)
					m_base = ple_layer_idx * ngram;
				else if (cfg.ple_layer_multipliers.size() == static_cast<size_t>(n_heads) * ngram)
					m_base = static_cast<size_t>(h_i) * ngram;

				uint64_t mixed = 0u;
				for (uint32_t j = 0u; j < n; j++) {
					const uint64_t mult_j =
						(m_base + j < cfg.ple_layer_multipliers.size())
							? cfg.ple_layer_multipliers[m_base + j]
							: 1u;
					mixed ^= static_cast<uint64_t>(static_cast<int64_t>(ctx[j])) * mult_j;
				}

				uint32_t hv = 1u;
				if (cfg.ple_head_vocab_sizes.size() == n_pl * n_heads)
					hv = cfg.ple_head_vocab_sizes[ple_layer_idx * n_heads + h_i];
				else if (h_i < cfg.ple_head_vocab_sizes.size())
					hv = cfg.ple_head_vocab_sizes[h_i];
				if (hv == 0u)
					hv = 1u;

				uint32_t ho = 0u;
				if (cfg.ple_head_offsets.size() == n_pl * n_heads)
					ho = cfg.ple_head_offsets[ple_layer_idx * n_heads + h_i];
				else if (h_i < cfg.ple_head_offsets.size())
					ho = cfg.ple_head_offsets[h_i];

				const uint64_t row = (mixed % static_cast<uint64_t>(hv)) +
						     static_cast<uint64_t>(ho);
				if (row >= table_rows)
					return -EINVAL;

				float *h_dst = tok_dst + static_cast<size_t>(h_i) * hdim;
				dequantize_row(table_type,
					       table_data + static_cast<size_t>(row) * table_row_bytes,
					       hdim, h_dst);
				if (table_scale != 1.0f) {
					for (uint32_t d = 0u; d < hdim; d++)
						h_dst[d] *= table_scale;
				}
			}
		}
	}
	return 0;
}

} /* namespace cinder */
