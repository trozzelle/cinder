/*
 * Cinder: tests/test_engine_head_screen.cpp
 *
 * Offline unit & ASan/UBSan tests for HeadScreenData and the Cauchy-Schwarz
 * exact vocabulary screening builder + CPU oracle (engine/head_screen.{h,cpp}).
 */
#include "quant/ggml_dequant.h"
#include "fit/head_screen.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

using namespace cinder;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                          \
	do {                                                                                 \
		if (!(cond)) {                                                               \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
			g_failures++;                                                        \
			return;                                                              \
		}                                                                            \
	} while (0)

WeightBundle make_f16_bundle(const std::vector<uint16_t> &raw, uint32_t V, uint32_t K)
{
	WeightBundle wb{};
	wb.format             = WeightFormat::GgmlBlock;
	wb.ggml_type          = GgmlType::F16;
	wb.n_planes           = 1u;
	wb.materialized       = true;
	wb.planes[0].data     = reinterpret_cast<const uint8_t *>(raw.data());
	wb.planes[0].nbytes   = raw.size() * sizeof(uint16_t);
	wb.planes[0].row_bytes = K * sizeof(uint16_t);
	wb.planes[0].dtype    = PlaneDtype::F16;
	wb.planes[0].layout   = PlaneLayout::RowMajor;
	(void)V;
	return wb;
}

WeightBundle make_f32_bundle(const std::vector<float> &raw, uint32_t V, uint32_t K)
{
	WeightBundle wb{};
	wb.format              = WeightFormat::GgmlBlock;
	wb.ggml_type           = GgmlType::F32;
	wb.n_planes            = 1u;
	wb.materialized        = true;
	wb.planes[0].data      = reinterpret_cast<const uint8_t *>(raw.data());
	wb.planes[0].nbytes    = raw.size() * sizeof(float);
	wb.planes[0].row_bytes = K * sizeof(float);
	wb.planes[0].dtype     = PlaneDtype::F32;
	wb.planes[0].layout    = PlaneLayout::RowMajor;
	(void)V;
	return wb;
}

WeightBundle make_q8_0_bundle(const std::vector<uint8_t> &raw, uint32_t V, uint32_t K)
{
	WeightBundle wb{};
	wb.format              = WeightFormat::GgmlBlock;
	wb.ggml_type           = GgmlType::Q8_0;
	wb.n_planes            = 1u;
	wb.materialized        = true;
	wb.planes[0].data      = raw.data();
	wb.planes[0].nbytes    = raw.size();
	wb.planes[0].row_bytes = static_cast<uint32_t>(ggml_row_nbytes(GgmlType::Q8_0, K));
	wb.planes[0].dtype     = PlaneDtype::RawBlock;
	wb.planes[0].layout    = PlaneLayout::RowMajor;
	(void)V;
	return wb;
}

void quantize_row_q8_0(const float *src, uint32_t K, uint8_t *dst)
{
	const uint32_t nb = K / 32u;
	for (uint32_t b = 0u; b < nb; b++) {
		const float *xb = src + static_cast<size_t>(b) * 32u;
		float amax = 0.0f;
		for (uint32_t i = 0u; i < 32u; i++)
			amax = std::max(amax, std::fabs(xb[i]));
		const float d  = amax / 127.0f;
		const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
		uint8_t *blk = dst + static_cast<size_t>(b) * 34u;
		write_u16_le(blk, f32_to_f16(d));
		for (uint32_t i = 0u; i < 32u; i++) {
			const int q = static_cast<int>(std::clamp(std::rintf(xb[i] * id), -127.0f, 127.0f));
			blk[2u + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
		}
	}
}

std::vector<std::pair<int32_t, float>> brute_force_topk(const WeightBundle &wb,
							uint32_t V,
							uint32_t K,
							const float *x,
							uint32_t top_k)
{
	std::vector<std::pair<int32_t, float>> all(V);
	for (uint32_t j = 0u; j < V; j++) {
		all[j] = {static_cast<int32_t>(j), dot_weight_row(wb, j, x, K)};
	}
	std::sort(all.begin(), all.end(), [](const auto &a, const auto &b) {
		if (a.second != b.second)
			return a.second > b.second;
		return a.first < b.first;
	});
	if (all.size() > top_k)
		all.resize(top_k);
	return all;
}

void test_invalid_inputs()
{
	std::vector<uint16_t> raw(256u * 130u, 0u);
	WeightBundle wb{};
	wb.format             = WeightFormat::GgmlBlock;
	wb.ggml_type          = GgmlType::F16;
	wb.n_planes           = 1u;
	wb.materialized       = true;
	wb.planes[0].data     = reinterpret_cast<const uint8_t *>(raw.data());
	wb.planes[0].nbytes   = raw.size() * sizeof(uint16_t);
	wb.planes[0].row_bytes = 130u * sizeof(uint16_t);
	wb.planes[0].dtype    = PlaneDtype::F16;
	wb.planes[0].layout   = PlaneLayout::RowMajor;

	HeadScreenData hs;
	/* Non-multiple-of-128 K */
	CHECK(build_head_screen(wb, 256u, 130u, hs) == -EINVAL);
	CHECK(build_head_screen_draft2b(wb, 256u, 130u, hs) == -EINVAL);
	/* V == 0 and K == 0 */
	CHECK(build_head_screen(wb, 0u, 128u, hs) == -EINVAL);
	CHECK(build_head_screen(wb, 256u, 0u, hs) == -EINVAL);

	/* Invalid bundle */
	WeightBundle bad{};
	bad.materialized = false;
	CHECK(build_head_screen(bad, 256u, 128u, hs) == -EINVAL);

	/* Invalid oracle calls */
	std::vector<uint16_t> f16_ok(256u * 128u, 0u);
	WeightBundle wb_ok = make_f16_bundle(f16_ok, 256u, 128u);
	CHECK(build_head_screen(wb_ok, 256u, 128u, hs) == 0);
	std::vector<float> x(128u, 0.1f);
	std::vector<std::pair<int32_t, float>> topk;
	CHECK(head_screen_exact_topk_cpu(hs, wb_ok, nullptr, 1u, 1u, topk) == -EINVAL);
	CHECK(head_screen_exact_topk_cpu(hs, wb_ok, x.data(), 0u, 1u, topk) == -EINVAL);

	std::printf("  [PASS] invalid dimension & argument rejection\n");
}

void run_matrix_suite(const char *label,
		      const WeightBundle &wb,
		      uint32_t V,
		      uint32_t K,
		      uint32_t hot_blocks,
		      std::mt19937 &rng,
		      const std::vector<float> &planted_dir)
{
	HeadScreenData hs;
	CHECK(build_head_screen(wb, V, K, hs) == 0);
	CHECK(hs.valid_exact());
	CHECK(hs.total_device_bytes() > 0u);

	const uint32_t total_blocks = (V + kHeadScreenBlockRows - 1u) / kHeadScreenBlockRows;
	std::normal_distribution<float> norm(0.0f, 1.0f);

	uint64_t total_eval_blocks = 0u;
	constexpr uint32_t kTrials = 32u;
	for (uint32_t t = 0u; t < kTrials; t++) {
		std::vector<float> x(K);
		for (uint32_t i = 0u; i < K; i++) {
			/* Mix planted direction with random Gaussian to trigger both sharp winners and near-ties. */
			const float scale = (t % 2u == 0u) ? 0.5f : 0.15f;
			x[i] = norm(rng) * 0.25f + scale * planted_dir[i];
		}

		/* top_k = 1 exactness + pruning ratio */
		std::vector<std::pair<int32_t, float>> got1;
		uint32_t eval_blocks = 0u;
		CHECK(head_screen_exact_topk_cpu(hs, wb, x.data(), 1u, hot_blocks, got1, &eval_blocks) == 0);
		auto ref1 = brute_force_topk(wb, V, K, x.data(), 1u);
		CHECK(got1.size() == 1u);
		CHECK(got1[0].first == ref1[0].first);
		CHECK(got1[0].second == ref1[0].second);
		total_eval_blocks += eval_blocks;

		/* top_k = 20 exactness */
		if (t < 8u) {
			std::vector<std::pair<int32_t, float>> got20;
			CHECK(head_screen_exact_topk_cpu(hs, wb, x.data(), 20u, hot_blocks, got20, nullptr) == 0);
			auto ref20 = brute_force_topk(wb, V, K, x.data(), 20u);
			CHECK(got20.size() == 20u);
			for (size_t k = 0u; k < 20u; k++) {
				CHECK(got20[k].first == ref20[k].first);
				CHECK(got20[k].second == ref20[k].second);
			}
		}
	}

	const double avg_ratio = static_cast<double>(total_eval_blocks) /
				 (static_cast<double>(kTrials) * static_cast<double>(total_blocks));
	CHECK(avg_ratio < 0.15);

	/* Also verify build_head_screen_draft2b succeeds cleanly */
	HeadScreenData d2;
	CHECK(build_head_screen_draft2b(wb, V, K, d2) == 0);
	CHECK(d2.valid_draft2b());
	CHECK(d2.codes4.empty() && d2.scales4.empty() && d2.enorm4.empty() && d2.enorm6.empty());

	std::printf("  [PASS] %s (V=%u, K=%u): 100%% top1/top20 exact match, avg evaluated blocks=%.1f%%\n",
		    label, V, K, avg_ratio * 100.0);
}

void test_f16_and_q8_suites()
{
	std::mt19937 rng(20261209u);
	std::normal_distribution<float> norm(0.0f, 0.25f);

	struct Shape {
		uint32_t V;
		uint32_t K;
		uint32_t hot;
	};
	const Shape shapes[] = {
		{4096u, 256u,  2u},
		{4096u, 2048u, 2u},
	};

	for (const auto &sh : shapes) {
		std::vector<float> planted_dir(sh.K);
		for (uint32_t i = 0u; i < sh.K; i++)
			planted_dir[i] = norm(rng);

		/* Synthetic F16 matrix with planted outliers and near-tie rows */
		std::vector<float> rows_f32(static_cast<size_t>(sh.V) * sh.K);
		for (uint32_t j = 0u; j < sh.V; j++) {
			float *dst = rows_f32.data() + static_cast<size_t>(j) * sh.K;
			for (uint32_t i = 0u; i < sh.K; i++)
				dst[i] = norm(rng);
			if (j == 137u || j == 138u) {
				/* Near-tie winner rows across adjacent indices */
				for (uint32_t i = 0u; i < sh.K; i++)
					dst[i] = planted_dir[i] * 1.8f + ((j == 137u && i == 0u) ? 0.005f : 0.0f);
			} else if (j == 2049u || j == 3500u) {
				/* Heavy-tail outlier columns (tests Cauchy-Schwarz bound under 4-bit saturation) */
				dst[0] = 28.0f;
				dst[7] = -24.0f;
				for (uint32_t i = 16u; i < sh.K; i++)
					dst[i] += 0.5f * planted_dir[i];
			}
		}

		std::vector<uint16_t> f16_raw(rows_f32.size());
		for (size_t i = 0u; i < rows_f32.size(); i++)
			f16_raw[i] = f32_to_f16(rows_f32[i]);
		WeightBundle wb_f16 = make_f16_bundle(f16_raw, sh.V, sh.K);
		run_matrix_suite("F16", wb_f16, sh.V, sh.K, sh.hot, rng, planted_dir);

		const size_t q8_rb = ggml_row_nbytes(GgmlType::Q8_0, sh.K);
		std::vector<uint8_t> q8_raw(static_cast<size_t>(sh.V) * q8_rb);
		for (uint32_t j = 0u; j < sh.V; j++) {
			quantize_row_q8_0(rows_f32.data() + static_cast<size_t>(j) * sh.K,
					  sh.K, q8_raw.data() + static_cast<size_t>(j) * q8_rb);
		}
		WeightBundle wb_q8 = make_q8_0_bundle(q8_raw, sh.V, sh.K);
		run_matrix_suite("Q8_0", wb_q8, sh.V, sh.K, sh.hot, rng, planted_dir);
	}
}

void test_exact_tie_break()
{
	/* Verify lowest-token-ID tie breaking when two distant blocks produce identical exact logits */
	constexpr uint32_t V = 4096u;
	constexpr uint32_t K = 128u;
	std::vector<uint16_t> f16_raw(static_cast<size_t>(V) * K, f32_to_f16(0.0f));
	for (uint32_t i = 0u; i < K; i++) {
		f16_raw[static_cast<size_t>(10u) * K + i]   = f32_to_f16(1.0f);
		f16_raw[static_cast<size_t>(3500u) * K + i] = f32_to_f16(1.0f);
		f16_raw[static_cast<size_t>(500u) * K + i]  = f32_to_f16(0.5f);
	}
	WeightBundle wb = make_f16_bundle(f16_raw, V, K);
	HeadScreenData hs;
	CHECK(build_head_screen(wb, V, K, hs) == 0);

	std::vector<float> x(K, 1.0f);
	std::vector<std::pair<int32_t, float>> got;
	CHECK(head_screen_exact_topk_cpu(hs, wb, x.data(), 3u, 1u, got, nullptr) == 0);
	CHECK(got.size() == 3u);
	CHECK(got[0].first == 10);
	CHECK(got[1].first == 3500);
	CHECK(got[2].first == 500);
	std::printf("  [PASS] exact tie-break lowest-token-ID ordering\n");
}

void test_fp32_cancellation_not_pruned()
{
	/*
	 * Catastrophic cancellation: x[0] = +2^16 and x[96] = -2^16 swamp the 64 small 2^-9 terms in
	 * FP32 accumulation, so |yhat| is tiny while the FP32 rounding error is orders of magnitude
	 * above any |yhat|-proportional margin. The row-norm-based slack must keep row 128 alive.
	 */
	constexpr uint32_t V = 256u;
	constexpr uint32_t K = 128u;
	std::vector<float> rows(static_cast<size_t>(V) * K, 0.0f);
	for (uint32_t i = 0u; i < K; i++)
		rows[static_cast<size_t>(128u) * K + i] = 7500.0f;
	/* A modest in-hot-block competitor (exact dot ~100) sets kth_best well above 0. */
	for (uint32_t i = 32u; i < 96u; i++)
		rows[static_cast<size_t>(3u) * K + i] = 800.0f;
	const size_t q8_rb = ggml_row_nbytes(GgmlType::Q8_0, K);
	std::vector<uint8_t> q8_raw(static_cast<size_t>(V) * q8_rb);
	for (uint32_t j = 0u; j < V; j++)
		quantize_row_q8_0(rows.data() + static_cast<size_t>(j) * K, K, q8_raw.data() + static_cast<size_t>(j) * q8_rb);
	WeightBundle wb = make_q8_0_bundle(q8_raw, V, K);

	HeadScreenData hs;
	CHECK(build_head_screen(wb, V, K, hs) == 0);
	CHECK(hs.enorm4[128] > hs.enorm4[0]);

	std::vector<float> x(K, 0.0f);
	x[0] = 65536.0f;
	for (uint32_t i = 32u; i < 96u; i++)
		x[i] = 1.0f / 512.0f;
	x[96] = -65536.0f;

	for (uint32_t hot : {1u, 2u}) {
		std::vector<std::pair<int32_t, float>> got;
		CHECK(head_screen_exact_topk_cpu(hs, wb, x.data(), 1u, hot, got, nullptr) == 0);
		const auto ref = brute_force_topk(wb, V, K, x.data(), 1u);
		CHECK(got.size() == 1u);
		CHECK(ref[0].first == 128);
		CHECK(got[0].first == ref[0].first);
		CHECK(got[0].second == ref[0].second);
	}
	std::printf("  [PASS] FP32 cancellation does not prune the true argmax\n");
}

void test_zero_x_with_overflowing_enorm()
{
	/* A row of 3e38 overflows enorm to +Inf; x == 0 must not turn 0 * Inf into NaN bounds. */
	constexpr uint32_t V = 256u;
	constexpr uint32_t K = 128u;
	std::vector<float> rows(static_cast<size_t>(V) * K, 0.0f);
	for (uint32_t i = 0u; i < K; i++)
		rows[static_cast<size_t>(5u) * K + i] = 3.0e38f;
	WeightBundle wb = make_f32_bundle(rows, V, K);

	HeadScreenData hs;
	CHECK(build_head_screen(wb, V, K, hs) == 0);
	CHECK(std::isinf(hs.enorm4[5]) && hs.enorm4[5] > 0.0f);
	CHECK(std::isinf(hs.enorm6[5]) && hs.enorm6[5] > 0.0f);
	CHECK(std::isfinite(hs.enorm4[0]) && std::isfinite(hs.enorm6[0]));

	std::vector<float> x0(K, 0.0f);
	std::vector<std::pair<int32_t, float>> got;
	uint32_t eval_blocks = 0u;
	CHECK(head_screen_exact_topk_cpu(hs, wb, x0.data(), 3u, 1u, got, &eval_blocks) == 0);
	CHECK(got.size() == 3u);
	for (int32_t k = 0; k < 3; k++) {
		CHECK(got[static_cast<size_t>(k)].first == k);
		CHECK(got[static_cast<size_t>(k)].second == 0.0f);
	}

	/* Tiny nonzero x: the infinite margin keeps the overflowing row alive and it wins exactly. */
	std::vector<float> xs(K, 1.0e-30f);
	CHECK(head_screen_exact_topk_cpu(hs, wb, xs.data(), 1u, 1u, got, nullptr) == 0);
	const auto ref = brute_force_topk(wb, V, K, xs.data(), 1u);
	CHECK(got.size() == 1u);
	CHECK(got[0].first == ref[0].first);
	CHECK(got[0].first == 5);
	CHECK(got[0].second == ref[0].second);
	std::printf("  [PASS] x == 0 with overflowing enorm stays NaN-free and exact\n");
}

} /* namespace */

int main()
{
	test_invalid_inputs();
	test_f16_and_q8_suites();
	test_exact_tie_break();
	test_fp32_cancellation_not_pruned();
	test_zero_x_with_overflowing_enorm();
	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_head_screen: %d FAILED\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_head_screen: all HeadScreenIndex & exactness checks passed\n");
	return 0;
}
