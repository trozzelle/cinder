/*
 * Cinder Unit Test: tests/test_engine_quant_encode.cpp
 *
 * Round-trip accuracy, bit-packing exactness, edge-case hygiene, and
 * multi-threaded determinism tests for engine/quant_encode.{h,cpp}.
 */

#include "ggml_dequant.h"
#include "quant_encode.h"
#include "quant_format.h"
#include "quant_fp4.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace cinder;

namespace
{

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (cond) {                                                                        \
			g_pass++;                                                                  \
		} else {                                                                           \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fail++;                                                                  \
		}                                                                                  \
	} while (0)

double compute_rmse(const std::vector<float> &a, const std::vector<float> &b)
{
	double sum = 0.0;
	for (size_t i = 0; i < a.size(); i++) {
		const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
		sum += d * d;
	}
	return std::sqrt(sum / static_cast<double>(a.size()));
}

double compute_max_abs(const std::vector<float> &a, const std::vector<float> &b)
{
	double m = 0.0;
	for (size_t i = 0; i < a.size(); i++) {
		const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
		if (d > m)
			m = d;
	}
	return m;
}

std::vector<float> make_signal(size_t n, uint32_t seed)
{
	std::vector<float> v(n);
	uint32_t s = seed;
	for (size_t i = 0; i < n; i++) {
		s = s * 1664525u + 1013904223u;
		const float u = static_cast<float>(static_cast<int32_t>(s)) / 2147483648.0f;
		v[i] = 0.85f * u + 0.15f * std::sin(static_cast<float>(i) * 0.13f);
	}
	return v;
}

void test_mlx_affine_all_configs()
{
	static constexpr uint32_t kBits[] = {2u, 3u, 4u, 5u, 6u, 8u};
	static constexpr uint32_t kGroups[] = {32u, 64u, 128u};
	static constexpr double kMaxRmse[] = {0.26, 0.12, 0.055, 0.028, 0.015, 0.005};

	const QuantCpuOps *qops = find_quant_cpu_ops(WeightFormat::MlxAffine);
	CHECK(qops != nullptr, "MlxAffine QuantCpuOps registered");
	if (!qops)
		return;

	for (size_t bi = 0; bi < 6; bi++) {
		const uint32_t bits = kBits[bi];
		for (uint32_t gs : kGroups) {
			const uint32_t K = 384u; /* divisible by 32, 64, and 128 */
			const std::vector<float> src = make_signal(K, 100u + bits * 17u + gs);
			const size_t w_bytes = static_cast<size_t>(K / 32u) * bits * 4u;
			const size_t sb_bytes = static_cast<size_t>(K / gs) * 2u;
			std::vector<uint8_t> words(w_bytes, 0xAAu);
			std::vector<uint8_t> scales(sb_bytes, 0u);
			std::vector<uint8_t> biases(sb_bytes, 0u);

			quant_encode_row_mlx_affine(src.data(), K, bits, gs, words.data(),
			                            scales.data(), biases.data());

			WeightBundle wb{};
			wb.format = WeightFormat::MlxAffine;
			wb.ggml_type = GgmlType::Unknown;
			wb.n_planes = 3u;
			wb.bits = static_cast<uint16_t>(bits);
			wb.group_size = static_cast<uint16_t>(gs);
			wb.materialized = true;
			wb.planes[0] = WeightPlane{words.data(),
			                           w_bytes,
			                           static_cast<uint32_t>(w_bytes),
			                           w_bytes,
			                           PlaneDtype::U32,
			                           PlaneLayout::RowMajor,
			                           1,
			                           1,
			                           0};
			wb.planes[1] = WeightPlane{scales.data(),
			                           sb_bytes,
			                           static_cast<uint32_t>(sb_bytes),
			                           sb_bytes,
			                           PlaneDtype::F16,
			                           PlaneLayout::RowMajor,
			                           1,
			                           1,
			                           0};
			wb.planes[2] = WeightPlane{biases.data(),
			                           sb_bytes,
			                           static_cast<uint32_t>(sb_bytes),
			                           sb_bytes,
			                           PlaneDtype::F16,
			                           PlaneLayout::RowMajor,
			                           1,
			                           1,
			                           0};

			std::vector<float> dst(K, 0.0f);
			qops->dequant_row(wb, 0u, K, dst.data());
			const double rmse = compute_rmse(src, dst);
			CHECK(rmse < kMaxRmse[bi], "MLX affine round-trip RMSE within bound");

			/* Edge cases: zeros, constants, negative-only, non-finite */
			std::vector<float> edge(K, 0.0f);
			for (uint32_t k = 0; k < gs; k++)
				edge[k] = 0.0f;
			for (uint32_t k = gs; k < 2u * gs && k < K; k++)
				edge[k] = -2.5f;
			if (3u * gs <= K) {
				edge[2u * gs] = std::numeric_limits<float>::quiet_NaN();
				edge[2u * gs + 1u] = std::numeric_limits<float>::infinity();
				edge[2u * gs + 2u] = -3.0f;
				edge[2u * gs + 3u] = -1.0f;
			}
			quant_encode_row_mlx_affine(edge.data(), K, bits, gs, words.data(),
			                            scales.data(), biases.data());
			qops->dequant_row(wb, 0u, K, dst.data());
			bool all_finite = true;
			for (float v : dst) {
				if (!std::isfinite(v))
					all_finite = false;
			}
			CHECK(all_finite, "MLX affine edge case produces only finite values");
			CHECK(std::fabs(dst[0]) < 1e-5f, "MLX affine zero group stays zero");
			CHECK(std::fabs(dst[gs] - (-2.5f)) < 1e-2f,
			      "MLX affine constant negative group preserved");
		}
	}
}

void test_mxfp4_packed()
{
	const QuantCpuOps *qops = find_quant_cpu_ops(WeightFormat::Fp4);
	CHECK(qops != nullptr, "Fp4 QuantCpuOps registered");
	if (!qops)
		return;

	const uint32_t K = 256u;
	/* Block 0: exact E2M1 grid * 0.5 (e8m0=126 -> scale 0.5, max 3.0) */
	static constexpr float kE2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
	                                    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
	std::vector<float> src = make_signal(K, 777u);
	for (uint32_t i = 0; i < 32u; i++)
		src[i] = kE2M1[i & 15u] * 0.5f;
	for (uint32_t i = 32u; i < 64u; i++)
		src[i] = 0.0f;

	std::vector<uint8_t> words(K / 2u, 0u);
	std::vector<uint8_t> e8m0(K / 32u, 0u);
	quant_encode_row_mxfp4_packed(src.data(), K, words.data(), e8m0.data());

	WeightBundle wb{};
	wb.format = WeightFormat::Fp4;
	wb.ggml_type = GgmlType::Unknown;
	wb.n_planes = 2u;
	wb.bits = 4u;
	wb.group_size = 32u;
	wb.format_flags = kFp4FlagMxfp4;
	wb.materialized = true;
	wb.planes[0] = WeightPlane{words.data(),
	                           words.size(),
	                           K / 2u,
	                           words.size(),
	                           PlaneDtype::U8,
	                           PlaneLayout::RowMajor,
	                           1,
	                           1,
	                           0};
	wb.planes[1] = WeightPlane{e8m0.data(),
	                           e8m0.size(),
	                           K / 32u,
	                           e8m0.size(),
	                           PlaneDtype::U8,
	                           PlaneLayout::Tiled2D,
	                           1,
	                           32,
	                           0};

	std::vector<float> dst(K, 0.0f);
	qops->dequant_row(wb, 0u, K, dst.data());

	double exact_err = 0.0;
	for (uint32_t i = 0; i < 32u; i++)
		exact_err = std::max(exact_err, std::fabs(static_cast<double>(src[i] - dst[i])));
	CHECK(exact_err < 1e-6, "MXFP4 packed exact E2M1 grid round-trip");
	CHECK(e8m0[1] == 127u, "MXFP4 packed zero block uses E8M0=127");
	for (uint32_t i = 32u; i < 64u; i++)
		CHECK(dst[i] == 0.0f, "MXFP4 packed zero block decodes to 0");
	CHECK(compute_rmse(src, dst) < 0.12, "MXFP4 packed signal RMSE < 0.12");
}

void test_fp8_row_and_block2d()
{
	const QuantCpuOps *qops = find_quant_cpu_ops(WeightFormat::Fp8Block2D);
	CHECK(qops != nullptr, "Fp8Block2D QuantCpuOps registered");
	if (!qops)
		return;

	/* Row mode */
	{
		const uint32_t K = 192u;
		const std::vector<float> src = make_signal(K, 314u);
		std::vector<uint8_t> fp8(K, 0u);
		float scale = 0.0f;
		quant_encode_row_fp8(src.data(), K, fp8.data(), &scale);
		CHECK(scale > 0.0f && std::isfinite(scale), "FP8 row scale positive finite");

		WeightBundle wb{};
		wb.format = WeightFormat::Fp8Block2D;
		wb.ggml_type = GgmlType::Unknown;
		wb.n_planes = 2u;
		wb.bits = 8u;
		wb.materialized = true;
		wb.planes[0] = WeightPlane{fp8.data(),
		                           fp8.size(),
		                           K,
		                           fp8.size(),
		                           PlaneDtype::F8E4M3,
		                           PlaneLayout::RowMajor,
		                           1,
		                           1,
		                           0};
		wb.planes[1] = WeightPlane{reinterpret_cast<const uint8_t *>(&scale),
		                           4u,
		                           4u,
		                           4u,
		                           PlaneDtype::F32,
		                           PlaneLayout::OutputVec,
		                           1,
		                           1,
		                           0};
		std::vector<float> dst(K, 0.0f);
		qops->dequant_row(wb, 0u, K, dst.data());
		CHECK(compute_rmse(src, dst) < 0.025, "FP8 row round-trip RMSE < 0.025");
	}

	/* 2D block mode with non-divisible edge tiles (130 x 192 with 64x64 tiles) + thread determinism */
	{
		const uint32_t R = 130u;
		const uint32_t K = 192u;
		const uint32_t br = 64u;
		const uint32_t bk = 64u;
		std::vector<float> src = make_signal(static_cast<size_t>(R) * K, 999u);
		/* Make last partial tile all zeros to verify zero-tile scale == 1.0f */
		for (uint32_t r = 128u; r < R; r++) {
			for (uint32_t k = 128u; k < K; k++)
				src[static_cast<size_t>(r) * K + k] = 0.0f;
		}
		const uint32_t n_tr = (R + br - 1u) / br;
		const uint32_t n_tk = (K + bk - 1u) / bk;

		std::vector<uint8_t> fp8_1(static_cast<size_t>(R) * K, 0u);
		std::vector<float> sc_1(static_cast<size_t>(n_tr) * n_tk, 0.0f);
		quant_encode_matrix_fp8_block2d(src.data(), R, K, br, bk, 1u, fp8_1.data(),
		                                sc_1.data());

		std::vector<uint8_t> fp8_4(static_cast<size_t>(R) * K, 0u);
		std::vector<float> sc_4(static_cast<size_t>(n_tr) * n_tk, 0.0f);
		quant_encode_matrix_fp8_block2d(src.data(), R, K, br, bk, 4u, fp8_4.data(),
		                                sc_4.data());

		CHECK(fp8_1 == fp8_4 && sc_1 == sc_4,
		      "FP8 block2d deterministic across 1 vs 4 threads");
		CHECK(sc_1[static_cast<size_t>(n_tr - 1u) * n_tk + (n_tk - 1u)] == 1.0f,
		      "FP8 block2d all-zero tile scale is 1.0f");

		WeightBundle wb{};
		wb.format = WeightFormat::Fp8Block2D;
		wb.ggml_type = GgmlType::Unknown;
		wb.n_planes = 2u;
		wb.bits = 8u;
		wb.materialized = true;
		wb.planes[0] = WeightPlane{fp8_1.data(),
		                           fp8_1.size(),
		                           K,
		                           fp8_1.size(),
		                           PlaneDtype::F8E4M3,
		                           PlaneLayout::RowMajor,
		                           1,
		                           1,
		                           0};
		wb.planes[1] = WeightPlane{reinterpret_cast<const uint8_t *>(sc_1.data()),
		                           sc_1.size() * 4u,
		                           n_tk * 4u,
		                           sc_1.size() * 4u,
		                           PlaneDtype::F32,
		                           PlaneLayout::Tiled2D,
		                           static_cast<uint16_t>(br),
		                           static_cast<uint16_t>(bk),
		                           0};

		std::vector<float> dst(static_cast<size_t>(R) * K, 0.0f);
		for (uint32_t r = 0u; r < R; r++)
			qops->dequant_row(wb, r, K, dst.data() + static_cast<size_t>(r) * K);
		CHECK(compute_rmse(src, dst) < 0.025, "FP8 block2d edge-tile RMSE < 0.025");
	}
}

void test_ggml_encoders()
{
	struct Case {
		GgmlType type;
		uint32_t K;
		double max_rmse;
		const char *label;
	};
	static constexpr Case kCases[] = {
		{GgmlType::Q8_0, 256u, 0.006, "Q8_0"},  {GgmlType::Q4_0, 256u, 0.085, "Q4_0"},
		{GgmlType::MXFP4, 256u, 0.16, "MXFP4"}, {GgmlType::Q4_K, 512u, 0.055, "Q4_K"},
		{GgmlType::Q6_K, 512u, 0.02, "Q6_K"},
	};

	for (const Case &c : kCases) {
		std::vector<float> src = make_signal(c.K, 500u + static_cast<uint32_t>(c.type));
		/* Add asymmetric sub-block ranges to exercise Q4_K mins and Q6_K signed scales */
		for (uint32_t k = 0; k < 64u && k < c.K; k++)
			src[k] += 1.25f;
		for (uint32_t k = 128u; k < 192u && k < c.K; k++)
			src[k] -= 1.1f;

		const size_t nbytes = ggml_row_nbytes(c.type, c.K);
		std::vector<uint8_t> blk(nbytes, 0xCCu);
		const int rc = quant_encode_row_ggml(c.type, src.data(), c.K, blk.data());
		CHECK(rc == 0, c.label);

		std::vector<float> dst(c.K, 0.0f);
		dequantize_row(c.type, blk.data(), c.K, dst.data());
		const double rmse = compute_rmse(src, dst);
		if (rmse >= c.max_rmse) {
			std::fprintf(stderr, "  %s RMSE=%.6f (limit=%.6f, max_abs=%.6f)\n", c.label,
			             rmse, c.max_rmse, compute_max_abs(src, dst));
		}
		CHECK(rmse < c.max_rmse, "GGML encoder round-trip RMSE within bound");

		/* Edge cases: all zeros + NaN/Inf sanitization */
		std::vector<float> zeros(c.K, 0.0f);
		zeros[0] = std::numeric_limits<float>::quiet_NaN();
		zeros[1] = -std::numeric_limits<float>::infinity();
		CHECK(quant_encode_row_ggml(c.type, zeros.data(), c.K, blk.data()) == 0,
		      "GGML encoder handles zero/non-finite row");
		dequantize_row(c.type, blk.data(), c.K, dst.data());
		bool ok = true;
		for (float v : dst) {
			if (!std::isfinite(v) || std::fabs(v) > 1e-5f)
				ok = false;
		}
		CHECK(ok, "GGML encoder zero/non-finite row decodes to finite zeros");
	}

	/* GGML MXFP4 exact E2M1 grid check (validates split-half nibble layout vs dequantize_row) */
	{
		static constexpr float kE2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,
		                                    4.0f,  6.0f,  -0.0f, -0.5f, -1.0f, -1.5f,
		                                    -2.0f, -3.0f, -4.0f, -6.0f};
		std::vector<float> src(32u);
		for (uint32_t i = 0; i < 32u; i++)
			src[i] = kE2M1[i & 15u] * 2.0f;
		std::vector<uint8_t> blk(17u, 0u);
		CHECK(quant_encode_row_ggml(GgmlType::MXFP4, src.data(), 32u, blk.data()) == 0,
		      "GGML MXFP4 exact grid encode");
		std::vector<float> dst(32u, 0.0f);
		dequantize_row(GgmlType::MXFP4, blk.data(), 32u, dst.data());
		CHECK(compute_max_abs(src, dst) < 1e-5, "GGML MXFP4 exact grid round-trip");
	}

	/* Q4_K negative-shifted & constant-negative sub-blocks (Round 1 regression) */
	{
		std::vector<float> neg(256u, 0.0f);
		/* Sub-block 0: constant -2.5f; Sub-block 1: narrow [-5.1f, -5.0f]; Sub-block 2..7: [-0.5, 0.5] */
		for (int i = 0; i < 32; i++)
			neg[i] = -2.5f;
		for (int i = 0; i < 32; i++)
			neg[32 + i] = -5.1f + 0.1f * (static_cast<float>(i) / 31.0f);
		for (int i = 64; i < 256; i++)
			neg[i] = 0.5f * std::sin(static_cast<float>(i) * 0.17f);
		std::vector<uint8_t> blk(ggml_row_nbytes(GgmlType::Q4_K, 256u), 0u);
		CHECK(quant_encode_row_ggml(GgmlType::Q4_K, neg.data(), 256u, blk.data()) == 0,
		      "Q4_K encodes negative-shifted sub-blocks");
		std::vector<float> dst(256u, 0.0f);
		dequantize_row(GgmlType::Q4_K, blk.data(), 256u, dst.data());
		double err_const = 0.0;
		for (int i = 0; i < 32; i++)
			err_const = std::max(err_const,
			                     std::fabs(static_cast<double>(dst[i] - (-2.5f))));
		double err_narrow = 0.0;
		for (int i = 32; i < 64; i++)
			err_narrow = std::max(err_narrow,
			                      std::fabs(static_cast<double>(dst[i] - neg[i])));
		CHECK(err_const < 0.06, "Q4_K constant negative sub-block stays accurate");
		CHECK(err_narrow < 0.02,
		      "Q4_K narrow negative sub-block [-5.1,-5.0] does not collapse");
		CHECK(dst[63] - dst[32] > 0.05f, "Q4_K narrow negative sub-block preserves spread");
	}

	/* Tiny normals/subnormals and extreme finite FP32 outliers (Round 1 UBSan/overflow regression) */
	for (GgmlType gt :
	     {GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::MXFP4, GgmlType::Q4_K, GgmlType::Q6_K}) {
		const uint32_t K = 256u;
		std::vector<float> tiny(K, 0.0f);
		tiny[0] = 1.5e-38f;
		tiny[1] = -1.5e-38f;
		tiny[2] = 2.0f * std::numeric_limits<float>::denorm_min();
		tiny[3] = -2.0f * std::numeric_limits<float>::denorm_min();
		std::vector<uint8_t> blk(ggml_row_nbytes(gt, K), 0u);
		std::vector<float> dst(K, 0.0f);
		CHECK(quant_encode_row_ggml(gt, tiny.data(), K, blk.data()) == 0,
		      "GGML encoder handles tiny normals/subnormals");
		dequantize_row(gt, blk.data(), K, dst.data());
		bool all_finite = true;
		for (float v : dst) {
			if (!std::isfinite(v))
				all_finite = false;
		}
		CHECK(all_finite, "GGML tiny normal/subnormal decodes finite");

		std::vector<float> huge(K, 0.0f);
		huge[0] = 1.786e16f;
		huge[1] = -1.786e16f;
		huge[2] = std::numeric_limits<float>::max();
		huge[3] = -std::numeric_limits<float>::max();
		huge[4] = 4.5e15f;
		huge[5] = -4.5e15f;
		CHECK(quant_encode_row_ggml(gt, huge.data(), K, blk.data()) == 0,
		      "GGML encoder handles huge finite outliers without UB");
		dequantize_row(gt, blk.data(), K, dst.data());
		all_finite = true;
		for (float v : dst) {
			if (!std::isfinite(v))
				all_finite = false;
		}
		CHECK(all_finite, "GGML huge outlier decodes finite");
		CHECK(dst[2] > 0.0f && dst[3] < 0.0f,
		      "GGML huge outliers preserve sign (no int wraparound)");
	}

	/* Error cases */
	float dummy[100] = {};
	uint8_t out[512] = {};
	CHECK(quant_encode_row_ggml(GgmlType::Q4_K, dummy, 100u, out) == -EINVAL,
	      "Q4_K rejects unaligned K=100");
	CHECK(quant_encode_row_ggml(GgmlType::F32, dummy, 32u, out) == -ENOTSUP,
	      "F32 returns -ENOTSUP from quant_encode_row_ggml");
}

void test_float_rows_and_allowlist()
{
	const std::vector<float> src = {-3.5f, -0.125f, 0.0f, 1.25f, 42.0f, 100.5f, -0.01f, 7.0f};
	for (PlaneDtype dt : {PlaneDtype::F32, PlaneDtype::F16, PlaneDtype::BF16}) {
		const size_t eb = (dt == PlaneDtype::F32) ? 4u : 2u;
		std::vector<uint8_t> buf(src.size() * eb, 0u);
		std::vector<float> dst(src.size(), 0.0f);
		quant_encode_float_row(src.data(), static_cast<uint32_t>(src.size()), dt,
		                       buf.data());
		quant_decode_float_row(buf.data(), dt, static_cast<uint32_t>(src.size()),
		                       dst.data());
		const double tol =
			(dt == PlaneDtype::F32) ? 1e-6 : (dt == PlaneDtype::F16 ? 0.08 : 0.6);
		CHECK(compute_max_abs(src, dst) < tol, "float row encode/decode round-trip");
	}

	CHECK(is_quantizable_canonical_projection("blk.0.attn_q.weight"), "attn_q eligible");
	CHECK(is_quantizable_canonical_projection("blk.12.ffn_down_exps.weight"),
	      "ffn_down_exps eligible");
	CHECK(is_quantizable_canonical_projection("blk.2.nextn.ffn_up.weight"),
	      "nextn.ffn_up eligible");
	CHECK(!is_quantizable_canonical_projection("blk.0.attn_norm.weight"), "norm excluded");
	CHECK(!is_quantizable_canonical_projection("blk.0.ffn_gate_inp.weight"), "router excluded");
	CHECK(!is_quantizable_canonical_projection("blk.0.ssm_conv1d.weight"), "conv1d excluded");
	CHECK(!is_quantizable_canonical_projection("vision.blk.0.attn_q.weight"),
	      "vision excluded");

	CHECK(!is_quantizable_canonical_tensor("token_embd.weight", 2u, 256u, 32u, false, false),
	      "embed excluded by default");
	CHECK(is_quantizable_canonical_tensor("token_embd.weight", 2u, 256u, 32u, true, false),
	      "embed included when opted in");
	CHECK(!is_quantizable_canonical_tensor("output.weight", 2u, 256u, 32u, false, false),
	      "output excluded by default");
	CHECK(is_quantizable_canonical_tensor("output.weight", 2u, 256u, 32u, false, true),
	      "output included when opted in");
	/* Float row edge cases: K=0 nullptr safety, NaN/Inf sanitization, BF16 +/-FLT_MAX clamp */
	quant_encode_float_row(nullptr, 0u, PlaneDtype::F32, nullptr);
	quant_decode_float_row(nullptr, PlaneDtype::F32, 0u, nullptr);
	{
		const std::vector<float> edge = {
			std::numeric_limits<float>::quiet_NaN(),
			std::numeric_limits<float>::infinity(),
			-std::numeric_limits<float>::infinity(),
			std::numeric_limits<float>::max(),
			-std::numeric_limits<float>::max(),
		};
		for (PlaneDtype dt : {PlaneDtype::F32, PlaneDtype::F16, PlaneDtype::BF16}) {
			const size_t eb = (dt == PlaneDtype::F32) ? 4u : 2u;
			std::vector<uint8_t> buf(edge.size() * eb, 0u);
			std::vector<float> dst(edge.size(), 0.0f);
			quant_encode_float_row(edge.data(), static_cast<uint32_t>(edge.size()), dt,
			                       buf.data());
			quant_decode_float_row(buf.data(), dt, static_cast<uint32_t>(edge.size()),
			                       dst.data());
			bool ok = true;
			for (float v : dst) {
				if (!std::isfinite(v))
					ok = false;
			}
			CHECK(ok,
			      "float row encoder produces only finite outputs for NaN/Inf/FLT_MAX");
			CHECK(dst[0] == 0.0f && dst[1] == 0.0f && dst[2] == 0.0f,
			      "float row encoder sanitizes NaN/Inf to 0");
			CHECK(dst[3] > 0.0f && dst[4] < 0.0f,
			      "float row encoder clamps +/-FLT_MAX to finite signed extremes");
		}
	}

	CHECK(!is_quantizable_canonical_tensor("blk.0.attn_q.weight", 2u, 100u, 64u, false, false),
	      "unaligned K excluded");
	CHECK(!is_quantizable_canonical_tensor("blk.0.attn_q.weight", 2u, 0x100000000ull, 32u,
	                                       false, false),
	      "K > UINT32_MAX excluded");
}

} /* namespace */

int main()
{
	test_mlx_affine_all_configs();
	test_mxfp4_packed();
	test_fp8_row_and_block2d();
	test_ggml_encoders();
	test_float_rows_and_allowlist();

	std::printf("test_engine_quant_encode: %d passed, %d failed\n", g_pass, g_fail);
	return g_fail == 0 ? 0 : 1;
}
