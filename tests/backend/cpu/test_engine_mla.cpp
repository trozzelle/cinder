/*
 * Cinder: tests/test_engine_mla.cpp
 *
 * Offline CPU suite for DeepSeek-family Multi-head Latent Attention
 * (ArchKind::DeepSeekMla):
 *   - compressed KV sizing, YaRN scale / frequencies, RoPE,
 *   - noaux_tc / softmax expert routing and the SwiGLU activation limit,
 *   - exact FP32 decompressed vs absorbed attention parity,
 *   - GGUF (deepseek2) and HF / MLX config parsing and manifest wiring,
 *   - synthetic GGUF and MLX checkpoints executed on CpuRefBackend against an
 *     independent textbook model: prefill, chunked prefill, decode, batched
 *     slots, snapshots and embedded MTP.
 */
#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "formats/gguf.h"
#include "base/json.h"
#include "core/mla_model.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "runtime/scheduler/scheduler.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, (msg));                  \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do {                                   \
	const double a_ = static_cast<double>(a);                         \
	const double b_ = static_cast<double>(b);                         \
	if (!(std::fabs(a_ - b_) <= static_cast<double>(tol))) {          \
		std::fprintf(stderr, "[FAIL] %s:%d: %s (%.9g vs %.9g)\n", \
			     __FILE__, __LINE__, (msg), a_, b_);          \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

std::vector<float> rand_vec(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> u(-scale, scale);
	std::vector<float> v(n);
	for (float &x : v)
		x = u(rng);
	return v;
}

float max_abs_diff(const float *a, const float *b, size_t n)
{
	float m = 0.0f;
	for (size_t i = 0; i < n; i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

/* ------------------------------------------------------------------------- */
/* Sizing, YaRN and RoPE                                                     */
/* ------------------------------------------------------------------------- */

void test_compressed_row_sizing()
{
	MlaParams v3;
	v3.q_lora_rank = 1536u;
	v3.kv_lora_rank = 512u;
	v3.qk_nope_head_dim = 128u;
	v3.qk_rope_head_dim = 64u;
	v3.v_head_dim = 128u;
	CHECK(mla_compressed_kv_row_elems(v3) == 576u, "DeepSeek-V3 row is 512 + 64 elements");
	CHECK(v3.kv_row_elems() == 576u && v3.rope_dim() == 64u && v3.qk_head_dim() == 192u,
	      "MlaParams helpers agree with mla_compressed_kv_row_elems");

	MlaParams nope = v3;
	nope.mla_use_nope = true; /* qk_rope_head_dim stays configured but is not cached */
	CHECK(mla_compressed_kv_row_elems(nope) == 512u, "mla_use_nope drops the k_pe branch");
	CHECK(nope.rope_dim() == 0u && nope.qk_head_dim() == 128u, "NoPE head dim is qk_nope only");

	MlaParams zero_rope = v3;
	zero_rope.qk_rope_head_dim = 0u;
	CHECK(mla_compressed_kv_row_elems(zero_rope) == 512u, "qk_rope_head_dim == 0 is NoPE as well");

	ModelConfig cfg;
	cfg.arch = ArchKind::DeepSeekMla;
	cfg.n_layers = 2u;
	cfg.mla = v3;
	CHECK(cfg.layer_state_bytes(0u, 10u) == 10u * 576u * sizeof(uint16_t),
	      "MLA layer state is one latent row per token, no V cache");
	std::printf("[PASS] compressed KV row sizing\n");
}

double yarn_get_mscale_ref(double scale, double mscale)
{
	return scale <= 1.0 ? 1.0 : 0.1 * mscale * std::log(scale) + 1.0;
}

void test_yarn_scale_and_frequencies()
{
	CHECK_NEAR(mla_yarn_get_mscale(1.0f, 1.0f), 1.0, 1e-7, "factor 1 keeps unit magnitude");
	CHECK_NEAR(mla_yarn_get_mscale(0.5f, 1.0f), 1.0, 1e-7, "factor < 1 keeps unit magnitude");
	CHECK_NEAR(mla_yarn_get_mscale(40.0f, 1.0f), 0.1 * std::log(40.0) + 1.0, 1e-6, "factor 40");
	CHECK_NEAR(mla_yarn_get_mscale(40.0f, 0.0f), 1.0, 1e-7, "mscale 0 keeps unit magnitude");
	CHECK_NEAR(mla_yarn_get_mscale(40.0f, 0.707f), 0.1 * 0.707 * std::log(40.0) + 1.0, 1e-6,
		   "DeepSeek-V2-Lite mscale");

	const double inv_sqrt192 = 1.0 / std::sqrt(192.0);
	CHECK_NEAR(mla_attn_scale(192u, 1.0f, 1.0f), inv_sqrt192, 1e-7, "no YaRN: plain 1/sqrt(d)");
	const double m = yarn_get_mscale_ref(40.0, 1.0);
	CHECK_NEAR(mla_attn_scale(192u, 40.0f, 1.0f), m * m * inv_sqrt192, 1e-6,
		   "YaRN scale is mscale^2 / sqrt(d), as in the reference attention");
	CHECK_NEAR(mla_attn_scale(192u, 40.0f, 0.0f), inv_sqrt192, 1e-7,
		   "mscale_all_dim 0 leaves the softmax scale untouched");

	/* Plain RoPE frequencies: theta^(-2i / d). */
	MlaParams p;
	p.qk_rope_head_dim = 8u;
	std::vector<float> inv;
	mla_rope_inv_freq(p, 10000.0f, inv);
	CHECK(inv.size() == 4u, "rope_dim / 2 pairs");
	for (uint32_t i = 0; i < 4u; i++)
		CHECK_NEAR(inv[i], std::pow(10000.0, -2.0 * i / 8.0), 1e-6, "plain RoPE frequency");

	/* NoPE has no frequencies. */
	MlaParams nope = p;
	nope.mla_use_nope = true;
	mla_rope_inv_freq(nope, 10000.0f, inv);
	CHECK(inv.empty(), "NoPE has no RoPE frequencies");

	/* YaRN: factor 4, original context 64, dim 16: correction range [0, 3]. */
	MlaParams y;
	y.qk_rope_head_dim = 16u;
	y.rope_yarn_factor = 4.0f;
	y.rope_yarn_orig_ctx = 64u;
	y.rope_yarn_beta_fast = 32.0f;
	y.rope_yarn_beta_slow = 1.0f;
	mla_rope_inv_freq(y, 10000.0f, inv);
	CHECK(inv.size() == 8u, "YaRN keeps rope_dim / 2 pairs");
	const double two_pi = 6.283185307179586;
	auto corr_dim = [&](double rot) {
		return 16.0 * std::log(64.0 / (rot * two_pi)) / (2.0 * std::log(10000.0));
	};
	const double low = std::max(std::floor(corr_dim(32.0)), 0.0);
	const double high = std::min(std::ceil(corr_dim(1.0)), 15.0);
	CHECK(low == 0.0 && high == 3.0, "worked example: correction range is [0, 3]");
	for (uint32_t i = 0; i < 8u; i++) {
		const double extra = std::pow(10000.0, -2.0 * i / 16.0);
		const double inter = extra / 4.0;
		const double ramp = std::min(std::max((i - low) / (high - low), 0.0), 1.0);
		const double mask = 1.0 - ramp;
		CHECK_NEAR(inv[i], inter * (1.0 - mask) + extra * mask, 1e-7 + 1e-6 * extra,
			   "YaRN blended frequency");
	}
	CHECK_NEAR(inv[0], 1.0, 1e-7, "highest frequency is extrapolated unchanged");
	CHECK_NEAR(inv[7], std::pow(10000.0, -14.0 / 16.0) / 4.0, 1e-9, "lowest frequency is interpolated by 1/factor");
	std::printf("[PASS] YaRN scale and frequencies\n");
}

void test_rope_rotation()
{
	const float inv[2] = {1.0f, 0.1f};
	const float x[4] = {0.5f, -1.0f, 2.0f, 0.25f};
	const double a0 = 3.0 * 1.0, a1 = 3.0 * 0.1;

	/* Interleaved pairs (0,1) and (2,3). */
	float v[4];
	std::memcpy(v, x, sizeof(v));
	mla_apply_rope(v, 4u, 3u, inv, 1.0f, true);
	CHECK_NEAR(v[0], x[0] * std::cos(a0) - x[1] * std::sin(a0), 1e-6, "interleaved pair 0 (even)");
	CHECK_NEAR(v[1], x[0] * std::sin(a0) + x[1] * std::cos(a0), 1e-6, "interleaved pair 0 (odd)");
	CHECK_NEAR(v[2], x[2] * std::cos(a1) - x[3] * std::sin(a1), 1e-6, "interleaved pair 1 (even)");
	CHECK_NEAR(v[3], x[2] * std::sin(a1) + x[3] * std::cos(a1), 1e-6, "interleaved pair 1 (odd)");

	/* NeoX pairs (0,2) and (1,3). */
	std::memcpy(v, x, sizeof(v));
	mla_apply_rope(v, 4u, 3u, inv, 1.0f, false);
	CHECK_NEAR(v[0], x[0] * std::cos(a0) - x[2] * std::sin(a0), 1e-6, "neox pair 0 (low)");
	CHECK_NEAR(v[2], x[0] * std::sin(a0) + x[2] * std::cos(a0), 1e-6, "neox pair 0 (high)");
	CHECK_NEAR(v[1], x[1] * std::cos(a1) - x[3] * std::sin(a1), 1e-6, "neox pair 1 (low)");
	CHECK_NEAR(v[3], x[1] * std::sin(a1) + x[3] * std::cos(a1), 1e-6, "neox pair 1 (high)");

	/* The magnitude factor scales every rotated element; position 0 only scales. */
	std::memcpy(v, x, sizeof(v));
	mla_apply_rope(v, 4u, 0u, inv, 1.5f, true);
	for (int i = 0; i < 4; i++)
		CHECK_NEAR(v[i], 1.5 * x[i], 1e-6, "mscale at position 0");
	std::printf("[PASS] RoPE rotation (interleaved, NeoX, mscale)\n");
}

/* ------------------------------------------------------------------------- */
/* Routing and activation                                                    */
/* ------------------------------------------------------------------------- */

using DVec = std::vector<double>;

/* Textbook DeepSeek-V3 gate (HF DeepseekV3TopkRouter / reference Gate): independent of mla_model.cpp. */
void textbook_noaux_tc(const std::vector<float> &logits, const std::vector<float> *bias, uint32_t E,
		       uint32_t K, uint32_t G, uint32_t TG, bool norm, float scale,
		       std::vector<int32_t> &ids, std::vector<float> &wts)
{
	std::vector<double> s(E), sel(E);
	for (uint32_t e = 0; e < E; e++) {
		s[e] = 1.0 / (1.0 + std::exp(-static_cast<double>(logits[e])));
		sel[e] = s[e] + (bias ? static_cast<double>((*bias)[e]) : 0.0);
	}
	std::vector<bool> allowed(E, true);
	if (G > 1u) {
		const uint32_t gs = E / G;
		std::vector<std::pair<double, uint32_t>> gscore(G);
		for (uint32_t g = 0; g < G; g++) {
			std::vector<double> in(sel.begin() + g * gs, sel.begin() + (g + 1u) * gs);
			std::sort(in.begin(), in.end(), std::greater<double>());
			gscore[g] = {in[0] + (gs > 1u ? in[1] : 0.0), g};
		}
		std::stable_sort(gscore.begin(), gscore.end(),
				 [](const auto &a, const auto &b) { return a.first > b.first; });
		std::fill(allowed.begin(), allowed.end(), false);
		for (uint32_t i = 0; i < TG; i++)
			for (uint32_t j = 0; j < gs; j++)
				allowed[gscore[i].second * gs + j] = true;
	}
	std::vector<std::pair<double, uint32_t>> cand;
	for (uint32_t e = 0; e < E; e++)
		if (allowed[e])
			cand.push_back({sel[e], e});
	std::stable_sort(cand.begin(), cand.end(),
			 [](const auto &a, const auto &b) { return a.first > b.first; });
	ids.assign(K, -1);
	wts.assign(K, 0.0f);
	double sum = 0.0;
	for (uint32_t k = 0; k < K && k < cand.size(); k++) {
		ids[k] = static_cast<int32_t>(cand[k].second);
		sum += s[cand[k].second];
	}
	for (uint32_t k = 0; k < K && k < cand.size(); k++) {
		double w = s[cand[k].second];
		if (norm)
			w /= (sum + 1e-20);
		wts[k] = static_cast<float>(w * scale);
	}
}

/* Textbook DeepSeek-V2 group_limited_greedy gate: softmax, best-probability groups, top-k, optional renorm. */
void textbook_softmax_route(const DVec &logits, uint32_t E, uint32_t K, uint32_t G, uint32_t TG, bool norm,
			    double scale, std::vector<int32_t> &ids, DVec &wts)
{
	DVec p(E);
	double mx = *std::max_element(logits.begin(), logits.end()), z = 0.0;
	for (uint32_t e = 0; e < E; e++) {
		p[e] = std::exp(logits[e] - mx);
		z += p[e];
	}
	for (double &x : p)
		x /= z;
	std::vector<bool> allowed(E, true);
	if (G > 1u) {
		const uint32_t gs = E / G;
		std::vector<std::pair<double, uint32_t>> gscore(G);
		for (uint32_t g = 0; g < G; g++) {
			double best = 0.0;
			for (uint32_t j = 0; j < gs; j++)
				best = std::max(best, p[g * gs + j]);
			gscore[g] = {best, g};
		}
		std::stable_sort(gscore.begin(), gscore.end(),
				 [](const auto &a, const auto &b) { return a.first > b.first; });
		std::fill(allowed.begin(), allowed.end(), false);
		for (uint32_t i = 0; i < TG; i++)
			for (uint32_t j = 0; j < gs; j++)
				allowed[gscore[i].second * gs + j] = true;
	}
	std::vector<std::pair<double, uint32_t>> cand;
	for (uint32_t e = 0; e < E; e++)
		if (allowed[e])
			cand.push_back({p[e], e});
	std::stable_sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) {
		return a.first != b.first ? a.first > b.first : a.second < b.second;
	});
	ids.assign(K, -1);
	wts.assign(K, 0.0);
	double sum = 0.0;
	for (uint32_t k = 0; k < K && k < cand.size(); k++)
		sum += cand[k].first;
	for (uint32_t k = 0; k < K && k < cand.size(); k++) {
		ids[k] = static_cast<int32_t>(cand[k].second);
		wts[k] = (norm ? cand[k].first / (sum + 1e-20) : cand[k].first) * scale;
	}
}

void test_route_noaux_tc_worked_example()
{
	const std::vector<float> logits(8, 0.0f); /* sigmoid -> 0.5 everywhere */
	const std::vector<float> bias = {0.0f, 0.3f, 0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.2f};
	int32_t ids[3];
	float wts[3];

	/* No grouping: bias picks experts 1 (0.8), 7 (0.7), 4 (0.6); the weights stay unbiased. */
	mla_route_noaux_tc_cpu(logits.data(), bias.data(), 8u, 3u, 1u, 1u, true, 2.5f, ids, wts);
	CHECK(ids[0] == 1 && ids[1] == 7 && ids[2] == 4, "bias reorders the selection");
	for (int k = 0; k < 3; k++)
		CHECK_NEAR(wts[k], 2.5 / 3.0, 1e-6, "unbiased weights, normalised then scaled");

	/* Groups of two: group scores 1.3, 1.0, 1.1, 1.2 keep groups 0 and 3; tie 0 vs 6 -> lower index. */
	mla_route_noaux_tc_cpu(logits.data(), bias.data(), 8u, 3u, 4u, 2u, true, 2.5f, ids, wts);
	CHECK(ids[0] == 1 && ids[1] == 7 && ids[2] == 0, "group limit removes experts 4 and 2/3/5");

	/* Without the correction bias all scores tie: ids ascending. */
	mla_route_noaux_tc_cpu(logits.data(), nullptr, 8u, 3u, 1u, 1u, false, 1.0f, ids, wts);
	CHECK(ids[0] == 0 && ids[1] == 1 && ids[2] == 2, "ties resolve to lower expert index");
	for (int k = 0; k < 3; k++)
		CHECK_NEAR(wts[k], 0.5, 1e-6, "sigmoid(0), no normalisation, scale 1");

	/* The weight is the unbiased sigmoid of the router logit. */
	std::vector<float> lg(8, -2.0f);
	lg[5] = 1.5f;
	mla_route_noaux_tc_cpu(lg.data(), bias.data(), 8u, 1u, 1u, 1u, false, 1.0f, ids, wts);
	CHECK(ids[0] == 5, "largest logit wins");
	CHECK_NEAR(wts[0], 1.0 / (1.0 + std::exp(-1.5)), 1e-6, "weight is sigmoid(logit), not sigmoid + bias");
	std::printf("[PASS] noaux_tc routing worked examples\n");
}

void test_route_noaux_tc_random_vs_textbook()
{
	std::mt19937 rng(20241203u);
	struct Cfg { uint32_t E, K, G, TG; };
	const Cfg cfgs[] = {
		{8u, 2u, 1u, 1u},  {8u, 3u, 4u, 2u},   {16u, 4u, 4u, 2u}, {16u, 8u, 8u, 4u},
		{64u, 6u, 8u, 3u}, {64u, 8u, 1u, 1u},  {32u, 4u, 2u, 1u}, {12u, 5u, 3u, 3u},
		{16u, 3u, 16u, 2u}, /* groups of one expert */
	};
	for (const Cfg &c : cfgs) {
		for (int iter = 0; iter < 300; iter++) {
			std::vector<float> lg = rand_vec(rng, c.E, 3.0f);
			std::vector<float> b = rand_vec(rng, c.E, 0.6f);
			const bool norm = (iter & 1) != 0;
			const bool use_bias = (iter % 3) != 0;
			const float scale = 0.5f + static_cast<float>(iter % 7);
			std::vector<int32_t> ids(c.K);
			std::vector<float> wts(c.K);
			mla_route_noaux_tc_cpu(lg.data(), use_bias ? b.data() : nullptr, c.E, c.K, c.G, c.TG,
					       norm, scale, ids.data(), wts.data());
			std::vector<int32_t> rids;
			std::vector<float> rwts;
			textbook_noaux_tc(lg, use_bias ? &b : nullptr, c.E, c.K, c.G, c.TG, norm, scale, rids, rwts);
			for (uint32_t k = 0; k < c.K; k++) {
				if (ids[k] != rids[k] || std::fabs(wts[k] - rwts[k]) > 1e-5f * std::max(1.0f, scale)) {
					std::fprintf(stderr,
						     "[FAIL] noaux_tc E=%u K=%u G=%u TG=%u iter=%d slot=%u: id %d vs %d, w %.7g vs %.7g\n",
						     c.E, c.K, c.G, c.TG, iter, k, ids[k], rids[k], wts[k], rwts[k]);
					g_fails++;
					return;
				}
			}
		}
	}
	std::printf("[PASS] noaux_tc routing vs textbook gate (%zu configs x 300 draws)\n",
		    sizeof(cfgs) / sizeof(cfgs[0]));
}

void test_route_noaux_tc_unfillable_slots()
{
	/* 4 experts in 2 groups, one group kept: only 2 candidates remain for top_k = 3. */
	const std::vector<float> lg = {1.0f, 0.0f, -1.0f, -2.0f};
	int32_t ids[3] = {7, 7, 7};
	float wts[3] = {9.0f, 9.0f, 9.0f};
	mla_route_noaux_tc_cpu(lg.data(), nullptr, 4u, 3u, 2u, 1u, true, 1.0f, ids, wts);
	CHECK(ids[0] == 0 && ids[1] == 1, "the two experts of the winning group");
	CHECK(ids[2] == -1 && wts[2] == 0.0f, "unfillable slot is id -1 / weight 0");
	CHECK_NEAR(wts[0] + wts[1], 1.0, 1e-6, "normalised over the filled slots only");
	std::printf("[PASS] noaux_tc routing unfillable slots\n");
}

void test_route_softmax_group_limited()
{
	std::mt19937 rng(77u);
	for (int iter = 0; iter < 200; iter++) {
		const uint32_t E = 16u, K = 3u, G = 4u, TG = 2u;
		std::vector<float> lg = rand_vec(rng, E, 2.5f);
		const bool norm = (iter & 1) != 0;
		int32_t ids[3];
		float wts[3];
		mla_route_softmax_cpu(lg.data(), E, K, G, TG, norm, 2.0f, ids, wts);

		std::vector<int32_t> rids;
		DVec rwts;
		textbook_softmax_route(DVec(lg.begin(), lg.end()), E, K, G, TG, norm, 2.0, rids, rwts);
		for (uint32_t k = 0; k < K; k++) {
			CHECK(ids[k] == rids[k], "softmax group-limited expert id");
			CHECK_NEAR(wts[k], rwts[k], 1e-5, "softmax group-limited weight");
		}
	}
	std::printf("[PASS] softmax group-limited routing vs textbook\n");
}

void test_swiglu_limit()
{
	auto silu = [](double x) { return x / (1.0 + std::exp(-x)); };
	CHECK_NEAR(mla_swiglu(1.5f, -0.5f, 0.0f), silu(1.5) * -0.5, 1e-6, "limit 0 is plain SwiGLU");
	CHECK_NEAR(mla_swiglu(20.0f, 3.0f, 10.0f), silu(10.0) * 3.0, 1e-5, "gate is clamped from above");
	CHECK_NEAR(mla_swiglu(-20.0f, 3.0f, 10.0f), silu(-20.0) * 3.0, 1e-6, "negative gate is not clamped");
	CHECK_NEAR(mla_swiglu(2.0f, 50.0f, 10.0f), silu(2.0) * 10.0, 1e-5, "up is clamped to +limit");
	CHECK_NEAR(mla_swiglu(2.0f, -50.0f, 10.0f), silu(2.0) * -10.0, 1e-5, "up is clamped to -limit");
	CHECK_NEAR(mla_swiglu(1.0f, 2.0f, 10.0f), silu(1.0) * 2.0, 1e-6, "inside the limit nothing changes");
	std::printf("[PASS] SwiGLU activation limit\n");
}

/* ------------------------------------------------------------------------- */
/* Attention references                                                      */
/* ------------------------------------------------------------------------- */

struct MlaCase {
	uint32_t heads;
	uint32_t rope;     /* qk_rope_head_dim */
	bool     use_nope;
	uint32_t pos0;
	uint32_t n_tokens;
};

/* Textbook HF attention: explicit per-head K / V matrices, no absorption. */
void textbook_mla_attention(const MlaParams &p, uint32_t H, const std::vector<float> &q,
			    const std::vector<float> &latent, const std::vector<float> &w_uk,
			    const std::vector<float> &w_uv, uint32_t pos0, uint32_t n_tokens,
			    std::vector<float> &out)
{
	const uint32_t nope = p.qk_nope_head_dim, rope = p.rope_dim(), dq = nope + rope;
	const uint32_t dv = p.v_head_dim, kvl = p.kv_lora_rank, row = kvl + rope;
	const uint32_t total = pos0 + n_tokens;
	/* k[s][h] = [k_nope | k_pe], v[s][h] */
	std::vector<double> k(static_cast<size_t>(total) * H * dq), v(static_cast<size_t>(total) * H * dv);
	for (uint32_t s = 0; s < total; s++) {
		for (uint32_t h = 0; h < H; h++) {
			for (uint32_t i = 0; i < nope; i++) {
				double a = 0.0;
				for (uint32_t c = 0; c < kvl; c++)
					a += static_cast<double>(w_uk[(static_cast<size_t>(h) * nope + i) * kvl + c]) *
					     latent[static_cast<size_t>(s) * row + c];
				k[(static_cast<size_t>(s) * H + h) * dq + i] = a;
			}
			for (uint32_t i = 0; i < rope; i++)
				k[(static_cast<size_t>(s) * H + h) * dq + nope + i] = latent[static_cast<size_t>(s) * row + kvl + i];
			for (uint32_t j = 0; j < dv; j++) {
				double a = 0.0;
				for (uint32_t c = 0; c < kvl; c++)
					a += static_cast<double>(w_uv[(static_cast<size_t>(h) * dv + j) * kvl + c]) *
					     latent[static_cast<size_t>(s) * row + c];
				v[(static_cast<size_t>(s) * H + h) * dv + j] = a;
			}
		}
	}
	out.assign(static_cast<size_t>(n_tokens) * H * dv, 0.0f);
	for (uint32_t t = 0; t < n_tokens; t++) {
		const uint32_t last = pos0 + t;
		for (uint32_t h = 0; h < H; h++) {
			std::vector<double> sc(last + 1u);
			double mx = -1e300;
			for (uint32_t s = 0; s <= last; s++) {
				double a = 0.0;
				for (uint32_t i = 0; i < dq; i++)
					a += static_cast<double>(q[(static_cast<size_t>(t) * H + h) * dq + i]) *
					     k[(static_cast<size_t>(s) * H + h) * dq + i];
				sc[s] = a * static_cast<double>(p.attn_scale);
				mx = std::max(mx, sc[s]);
			}
			double z = 0.0;
			for (double &x : sc) {
				x = std::exp(x - mx);
				z += x;
			}
			for (uint32_t j = 0; j < dv; j++) {
				double a = 0.0;
				for (uint32_t s = 0; s <= last; s++)
					a += sc[s] / z * v[(static_cast<size_t>(s) * H + h) * dv + j];
				out[(static_cast<size_t>(t) * H + h) * dv + j] = static_cast<float>(a);
			}
		}
	}
}

void test_absorbed_matches_decompressed()
{
	const MlaCase cases[] = {
		{3u, 6u, false, 0u, 1u},  /* single-token decode from an empty cache */
		{3u, 6u, false, 0u, 9u},  /* pure prefill */
		{3u, 6u, false, 7u, 1u},  /* decode after a prefill */
		{3u, 6u, false, 5u, 4u},  /* chunked continuation */
		{2u, 0u, false, 4u, 6u},  /* qk_rope_head_dim == 0 */
		{2u, 6u, true, 4u, 6u},   /* mla_use_nope with a configured rope width */
		{1u, 4u, false, 3u, 5u},  /* single head */
		{5u, 2u, false, 0u, 3u},
	};
	std::mt19937 rng(424242u);
	for (const MlaCase &c : cases) {
		MlaParams p;
		p.kv_lora_rank = 12u;
		p.qk_nope_head_dim = 8u;
		p.qk_rope_head_dim = c.rope;
		p.mla_use_nope = c.use_nope;
		p.v_head_dim = 5u; /* v_head_dim != qk dims: asymmetric attention */
		p.attn_scale = 0.31f;
		const uint32_t H = c.heads, nope = 8u, rope = p.rope_dim(), dq = nope + rope, dv = 5u;
		const uint32_t kvl = 12u, row = kvl + rope, total = c.pos0 + c.n_tokens;

		std::vector<float> q = rand_vec(rng, static_cast<size_t>(c.n_tokens) * H * dq, 1.2f);
		std::vector<float> latent = rand_vec(rng, static_cast<size_t>(total) * row, 1.2f);
		std::vector<float> w_uk = rand_vec(rng, static_cast<size_t>(H) * nope * kvl, 0.5f);
		std::vector<float> w_uv = rand_vec(rng, static_cast<size_t>(H) * dv * kvl, 0.5f);

		const size_t n_out = static_cast<size_t>(c.n_tokens) * H * dv;
		std::vector<float> dec(n_out, -9.0f), absb(n_out, -9.0f), ref;
		mla_attention_decompressed_ref(p, H, q.data(), latent.data(), w_uk.data(), w_uv.data(), c.pos0,
					       c.n_tokens, dec.data());
		mla_attention_absorbed_ref(p, H, q.data(), latent.data(), w_uk.data(), w_uv.data(), c.pos0,
					   c.n_tokens, absb.data());
		textbook_mla_attention(p, H, q, latent, w_uk, w_uv, c.pos0, c.n_tokens, ref);

		const float d_abs = max_abs_diff(dec.data(), absb.data(), n_out);
		const float d_dec = max_abs_diff(dec.data(), ref.data(), n_out);
		const float d_ab2 = max_abs_diff(absb.data(), ref.data(), n_out);
		if (!(d_abs < 1e-5f) || !(d_dec < 1e-5f) || !(d_ab2 < 1e-5f)) {
			std::fprintf(stderr,
				     "[FAIL] MLA parity H=%u rope=%u nope=%d pos0=%u n=%u: dec-vs-abs %.3e, dec-vs-text %.3e, abs-vs-text %.3e\n",
				     H, c.rope, c.use_nope ? 1 : 0, c.pos0, c.n_tokens, d_abs, d_dec, d_ab2);
			g_fails++;
			return;
		}
		/* The attention output must be non-trivial, or parity would be vacuous. */
		float mag = 0.0f;
		for (float x : dec)
			mag = std::max(mag, std::fabs(x));
		CHECK(mag > 1e-3f, "attention output is non-degenerate");
	}
	std::printf("[PASS] absorbed MLA decode == decompressed MLA prefill == textbook (< 1e-5)\n");
}

void test_attention_is_causal()
{
	/* Changing a FUTURE latent row must not change an earlier query's output. */
	MlaParams p;
	p.kv_lora_rank = 12u;
	p.qk_nope_head_dim = 8u;
	p.qk_rope_head_dim = 6u;
	p.v_head_dim = 5u;
	p.attn_scale = 0.3f;
	const uint32_t H = 2u, dq = 14u, dv = 5u, row = 18u, n = 6u;
	std::mt19937 rng(5u);
	std::vector<float> q = rand_vec(rng, static_cast<size_t>(n) * H * dq, 1.0f);
	std::vector<float> latent = rand_vec(rng, static_cast<size_t>(n) * row, 1.0f);
	std::vector<float> w_uk = rand_vec(rng, static_cast<size_t>(H) * 8u * 12u, 0.5f);
	std::vector<float> w_uv = rand_vec(rng, static_cast<size_t>(H) * dv * 12u, 0.5f);
	std::vector<float> a(static_cast<size_t>(n) * H * dv), b(a.size());
	mla_attention_decompressed_ref(p, H, q.data(), latent.data(), w_uk.data(), w_uv.data(), 0u, n, a.data());
	for (uint32_t i = 0; i < row; i++)
		latent[static_cast<size_t>(4) * row + i] += 3.0f; /* perturb position 4 */
	mla_attention_decompressed_ref(p, H, q.data(), latent.data(), w_uk.data(), w_uv.data(), 0u, n, b.data());
	CHECK(max_abs_diff(a.data(), b.data(), static_cast<size_t>(4) * H * dv) == 0.0f,
	      "queries 0..3 never see position 4");
	CHECK(max_abs_diff(a.data() + static_cast<size_t>(4) * H * dv, b.data() + static_cast<size_t>(4) * H * dv,
			   static_cast<size_t>(2) * H * dv) > 1e-4f,
	      "queries 4..5 do see it");
	std::printf("[PASS] MLA attention is causal\n");
}

void test_latent_row_and_q_rope_helpers()
{
	MlaParams p;
	p.kv_lora_rank = 6u;
	p.qk_nope_head_dim = 4u;
	p.qk_rope_head_dim = 4u;
	p.v_head_dim = 4u;
	p.rope_interleave = true;
	std::vector<float> inv;
	mla_rope_inv_freq(p, 10000.0f, inv);

	std::mt19937 rng(11u);
	std::vector<float> raw = rand_vec(rng, 10u, 1.0f);
	std::vector<float> w = rand_vec(rng, 6u, 1.0f);
	std::vector<float> row(10u);
	mla_make_latent_row(p, raw.data(), w.data(), 1e-6f, 5u, inv.data(), row.data());

	double ss = 0.0;
	for (int i = 0; i < 6; i++)
		ss += static_cast<double>(raw[i]) * raw[i];
	const double rs = 1.0 / std::sqrt(ss / 6.0 + 1e-6);
	for (int i = 0; i < 6; i++)
		CHECK_NEAR(row[i], raw[i] * rs * w[i], 1e-6, "c_kv is the RMS-normalised compressed vector");
	std::vector<float> pe(raw.begin() + 6, raw.end());
	mla_apply_rope(pe.data(), 4u, 5u, inv.data(), p.rope_yarn_mscale, true);
	for (int i = 0; i < 4; i++)
		CHECK_NEAR(row[6 + i], pe[i], 1e-6, "k_pe is rotated, not normalised");

	/* mla_rope_q rotates only the pe slice of every head. */
	std::vector<float> q = rand_vec(rng, 2u * 8u, 1.0f), q0 = q;
	mla_rope_q(p, 2u, 3u, inv.data(), q.data());
	for (uint32_t h = 0; h < 2u; h++) {
		for (uint32_t i = 0; i < 4u; i++)
			CHECK(q[h * 8u + i] == q0[h * 8u + i], "q_nope is untouched");
		std::vector<float> pe_h(q0.begin() + h * 8u + 4u, q0.begin() + h * 8u + 8u);
		mla_apply_rope(pe_h.data(), 4u, 3u, inv.data(), p.rope_yarn_mscale, true);
		for (uint32_t i = 0; i < 4u; i++)
			CHECK_NEAR(q[h * 8u + 4u + i], pe_h[i], 1e-6, "q_pe is rotated per head");
	}

	/* NoPE: the latent row is c_kv only and q is untouched. */
	MlaParams n = p;
	n.mla_use_nope = true;
	std::vector<float> row2(6u);
	mla_make_latent_row(n, raw.data(), w.data(), 1e-6f, 5u, nullptr, row2.data());
	for (int i = 0; i < 6; i++)
		CHECK_NEAR(row2[i], row[i], 1e-6, "NoPE latent row is just c_kv");
	std::vector<float> q2 = q0;
	mla_rope_q(n, 2u, 3u, nullptr, q2.data());
	CHECK(q2 == q0, "NoPE q is never rotated");
	std::printf("[PASS] latent row and q RoPE helpers\n");
}

/* ------------------------------------------------------------------------- */
/* Synthetic DeepSeek-MLA checkpoints                                        */
/* ------------------------------------------------------------------------- */

enum class QuantKind { None, Q8_0, Mlx4 };

float bf16_round(float x)
{
	return bf16_to_f32(f32_to_bf16(x));
}

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() /
		       ("cinder_mla_test_" + tag + "_" + std::to_string(getpid()));
		fs::remove_all(path);
		fs::create_directories(path);
	}
	~TempDir() { fs::remove_all(path); }
};

struct SynthCfg {
	uint32_t D = 64u, H = 4u, nope = 16u, rope = 8u, v = 16u, kvl = 32u, qlora = 32u;
	bool     use_nope   = false; /* NoPE: no positional branch at all */
	bool     interleave = true;
	uint32_t layers = 2u, first_dense = 1u, vocab = 48u;
	uint32_t dense_ff = 64u, n_exp = 8u, top_k = 2u, d_ff_exp = 32u, n_shared = 1u;
	uint32_t n_group = 4u, topk_group = 2u;
	float    routed_scale = 1.7f;
	bool     norm_topk = true, sigmoid = true, bias = true;
	float    swiglu_limit = 0.0f;
	bool     mtp  = true;
	bool     tied = false;
	bool     presplit_kv_b = false; /* mlx-lm layout: 3D self_attn.embed_q / unembed_out instead of kv_b_proj */
	float    yarn_factor = 1.0f, yarn_mscale = 1.0f;
	uint32_t yarn_orig = 16u;
	float    yarn_mscale_rope = 0.0f; /* YaRN "mscale" of the RoPE magnitude; 0: equals mscale_all_dim */
	float    rms_eps = 1e-5f, rope_theta = 10000.0f;
	std::string hf_model_type = "deepseek_v3";

	uint32_t rope_dim() const { return use_nope ? 0u : rope; }
	uint32_t dq() const { return nope + rope_dim(); }
	uint32_t d_ff_shared() const { return d_ff_exp * n_shared; }
	uint32_t row_elems() const { return kvl + rope_dim(); }
	/* Final softmax scale written from the HF formula, independent of mla_model.cpp. */
	float    attn_scale() const
	{
		const double m = yarn_get_mscale_ref(yarn_factor, yarn_mscale);
		return static_cast<float>(m * m / std::sqrt(static_cast<double>(dq())));
	}
	float    rope_mscale() const { return yarn_mscale_rope > 0.0f ? yarn_mscale_rope : yarn_mscale; }
	/* cos / sin magnitude: yarn_get_mscale(factor, mscale) / yarn_get_mscale(factor, mscale_all_dim). */
	double   rope_mag() const
	{
		return yarn_get_mscale_ref(yarn_factor, rope_mscale()) / yarn_get_mscale_ref(yarn_factor, yarn_mscale);
	}
};

/* A weight matrix [rows][cols]: `w` holds exactly what the loader will reconstruct. */
struct Mat {
	uint32_t rows = 0u, cols = 0u;
	std::vector<float> w;
	QuantKind kind = QuantKind::None;
	std::vector<uint8_t>  q8;               /* Q8_0 blocks, row-major */
	std::vector<uint32_t> mlx_w;            /* MLX 4-bit codes, 8 per word, [rows][cols / 8] */
	std::vector<uint16_t> mlx_s, mlx_b;     /* MLX bf16 scales / biases, [rows][cols / 32] */
};

Mat gen_mat(std::mt19937 &rng, uint32_t rows, uint32_t cols, float amp, QuantKind kind)
{
	Mat m;
	m.rows = rows;
	m.cols = cols;
	m.kind = kind;
	m.w.resize(static_cast<size_t>(rows) * cols);
	std::uniform_real_distribution<float> u(-amp, amp), jit(0.7f, 1.3f);
	if (kind == QuantKind::None) {
		for (float &x : m.w)
			x = u(rng);
		return m;
	}
	std::uniform_int_distribution<int> c8(-127, 127), c4(0, 15);
	const uint32_t groups = cols / 32u;
	if (kind == QuantKind::Mlx4) {
		m.mlx_w.assign(static_cast<size_t>(rows) * (cols / 8u), 0u);
		m.mlx_s.resize(static_cast<size_t>(rows) * groups);
		m.mlx_b.resize(static_cast<size_t>(rows) * groups);
	}
	for (uint32_t r = 0u; r < rows; r++) {
		for (uint32_t g = 0u; g < groups; g++) {
			const float j = jit(rng);
			if (kind == QuantKind::Q8_0) {
				const uint16_t dh = f32_to_f16(amp * j / 127.0f);
				const float d = f16_to_f32(dh);
				m.q8.push_back(static_cast<uint8_t>(dh & 0xFFu));
				m.q8.push_back(static_cast<uint8_t>(dh >> 8));
				for (uint32_t i = 0u; i < 32u; i++) {
					const int q = c8(rng);
					m.q8.push_back(static_cast<uint8_t>(static_cast<int8_t>(q)));
					m.w[static_cast<size_t>(r) * cols + g * 32u + i] = d * static_cast<float>(q);
				}
			} else {
				const float s = bf16_round(2.0f * amp * j / 15.0f);
				const float b = bf16_round(-amp * j);
				m.mlx_s[static_cast<size_t>(r) * groups + g] = f32_to_bf16(s);
				m.mlx_b[static_cast<size_t>(r) * groups + g] = f32_to_bf16(b);
				for (uint32_t i = 0u; i < 32u; i++) {
					const uint32_t q = static_cast<uint32_t>(c4(rng));
					m.w[static_cast<size_t>(r) * cols + g * 32u + i] = static_cast<float>(q) * s + b;
					m.mlx_w[static_cast<size_t>(r) * (cols / 8u) + g * 4u + i / 8u] |= q << (4u * (i % 8u));
				}
			}
		}
	}
	return m;
}

std::vector<float> norm_vec(std::mt19937 &rng, size_t n)
{
	std::uniform_real_distribution<float> u(-0.25f, 0.25f);
	std::vector<float> v(n);
	for (float &x : v)
		x = bf16_round(1.0f + u(rng));
	return v;
}

struct SynthLayer {
	std::vector<float> attn_norm, ffn_norm, q_a_norm, kv_a_norm;
	Mat q_a, q_b, q, kv_a, kv_b, o;
	Mat embed_q, unembed_out;                    /* mlx-lm pre-split kv_b (SynthCfg::presplit_kv_b) */
	bool moe = false;
	Mat gate, up, down;                          /* dense FFN */
	Mat router;                                  /* [E][D], never quantized */
	std::vector<float> router_bias;
	std::vector<Mat> exp_gate, exp_up, exp_down; /* per expert [Fe][D], [Fe][D], [D][Fe] */
	Mat sh_gate, sh_up, sh_down;
};

struct SynthModel {
	SynthCfg c;
	Mat embed, lm_head;
	std::vector<float> out_norm;
	std::vector<SynthLayer> layers;
	SynthLayer mtp;
	Mat eh;
	std::vector<float> enorm, hnorm, head_norm;
};

SynthLayer gen_layer(const SynthCfg &c, std::mt19937 &rng, QuantKind qk, bool moe)
{
	SynthLayer L;
	auto amp = [](uint32_t in) { return 1.7f / std::sqrt(static_cast<float>(in)); };
	L.attn_norm = norm_vec(rng, c.D);
	L.ffn_norm  = norm_vec(rng, c.D);
	if (c.qlora > 0u) {
		L.q_a      = gen_mat(rng, c.qlora, c.D, amp(c.D), qk);
		L.q_a_norm = norm_vec(rng, c.qlora);
		L.q_b      = gen_mat(rng, c.H * c.dq(), c.qlora, amp(c.qlora), qk);
	} else {
		L.q = gen_mat(rng, c.H * c.dq(), c.D, amp(c.D), qk);
	}
	L.kv_a      = gen_mat(rng, c.row_elems(), c.D, amp(c.D), qk);
	L.kv_a_norm = norm_vec(rng, c.kvl);
	L.kv_b      = gen_mat(rng, c.H * (c.nope + c.v), c.kvl, amp(c.kvl), qk);
	if (c.presplit_kv_b) {
		/* mlx-lm splits kv_b per head: embed_q[h] = W_UK[h]^T ([kv_lora][nope]), unembed_out[h] = W_UV[h] ([v][kv_lora]).
		 * The oracle reads kv_b, so rebuild it from the (possibly quantized) split matrices. */
		L.embed_q     = gen_mat(rng, c.H * c.kvl, c.nope, amp(c.nope), qk);
		L.unembed_out = gen_mat(rng, c.H * c.v, c.kvl, amp(c.kvl), qk);
		for (uint32_t h = 0u; h < c.H; h++) {
			for (uint32_t j = 0u; j < c.kvl; j++) {
				for (uint32_t i = 0u; i < c.nope; i++)
					L.kv_b.w[(static_cast<size_t>(h) * (c.nope + c.v) + i) * c.kvl + j] =
						L.embed_q.w[(static_cast<size_t>(h) * c.kvl + j) * c.nope + i];
				for (uint32_t i = 0u; i < c.v; i++)
					L.kv_b.w[(static_cast<size_t>(h) * (c.nope + c.v) + c.nope + i) * c.kvl + j] =
						L.unembed_out.w[(static_cast<size_t>(h) * c.v + i) * c.kvl + j];
			}
		}
	}
	L.o         = gen_mat(rng, c.D, c.H * c.v, amp(c.H * c.v), qk);
	L.moe       = moe;
	if (!moe) {
		L.gate = gen_mat(rng, c.dense_ff, c.D, amp(c.D), qk);
		L.up   = gen_mat(rng, c.dense_ff, c.D, amp(c.D), qk);
		L.down = gen_mat(rng, c.D, c.dense_ff, amp(c.dense_ff), qk);
		return L;
	}
	L.router = gen_mat(rng, c.n_exp, c.D, 3.0f / std::sqrt(static_cast<float>(c.D)), QuantKind::None);
	for (float &x : L.router.w)
		x = bf16_round(x);
	std::uniform_real_distribution<float> ub(-0.4f, 0.4f);
	L.router_bias.resize(c.n_exp);
	for (float &x : L.router_bias)
		x = bf16_round(ub(rng));
	for (uint32_t e = 0u; e < c.n_exp; e++) {
		L.exp_gate.push_back(gen_mat(rng, c.d_ff_exp, c.D, amp(c.D), qk));
		L.exp_up.push_back(gen_mat(rng, c.d_ff_exp, c.D, amp(c.D), qk));
		L.exp_down.push_back(gen_mat(rng, c.D, c.d_ff_exp, amp(c.d_ff_exp), qk));
	}
	L.sh_gate = gen_mat(rng, c.d_ff_shared(), c.D, amp(c.D), qk);
	L.sh_up   = gen_mat(rng, c.d_ff_shared(), c.D, amp(c.D), qk);
	L.sh_down = gen_mat(rng, c.D, c.d_ff_shared(), amp(c.d_ff_shared()), qk);
	return L;
}

SynthModel gen_model(const SynthCfg &c, uint32_t seed, QuantKind qk)
{
	std::mt19937 rng(seed);
	SynthModel m;
	m.c = c;
	m.embed    = gen_mat(rng, c.vocab, c.D, 1.0f, qk);
	m.lm_head  = gen_mat(rng, c.vocab, c.D, 1.7f / std::sqrt(static_cast<float>(c.D)), qk);
	m.out_norm = norm_vec(rng, c.D);
	for (uint32_t l = 0u; l < c.layers; l++)
		m.layers.push_back(gen_layer(c, rng, qk, l >= c.first_dense));
	if (c.mtp) {
		m.mtp       = gen_layer(c, rng, qk, true);
		m.eh        = gen_mat(rng, c.D, 2u * c.D, 1.2f / std::sqrt(static_cast<float>(2u * c.D)), qk);
		m.enorm     = norm_vec(rng, c.D);
		m.hnorm     = norm_vec(rng, c.D);
		m.head_norm = norm_vec(rng, c.D);
	}
	return m;
}

std::vector<uint8_t> f32_bytes(const std::vector<float> &v)
{
	std::vector<uint8_t> b(v.size() * 4u);
	std::memcpy(b.data(), v.data(), b.size());
	return b;
}

/* ---- GGUF writer ---------------------------------------------------------- */

class GgufWriter {
public:
	void u32(const std::string &k, uint32_t v) { scalar(k, 4u, &v, 4u); }
	void f32(const std::string &k, float v) { scalar(k, 6u, &v, 4u); }
	void boolean(const std::string &k, bool v)
	{
		const uint8_t b = v ? 1u : 0u;
		scalar(k, 7u, &b, 1u);
	}
	void str(const std::string &k, const std::string &s)
	{
		Kv e{k, 8u, {}};
		app64(e.raw, s.size());
		e.raw.insert(e.raw.end(), s.begin(), s.end());
		kvs_.push_back(std::move(e));
	}
	void str_arr(const std::string &k, const std::vector<std::string> &v)
	{
		Kv e{k, 9u, {}};
		app32(e.raw, 8u);
		app64(e.raw, v.size());
		for (const auto &s : v) {
			app64(e.raw, s.size());
			e.raw.insert(e.raw.end(), s.begin(), s.end());
		}
		kvs_.push_back(std::move(e));
	}
	void tensor(const std::string &name, std::vector<uint64_t> dims, uint32_t type, std::vector<uint8_t> bytes)
	{
		tensors_.push_back({name, std::move(dims), type, std::move(bytes)});
	}
	bool write(const std::string &path) const
	{
		std::vector<uint8_t> h{'G', 'G', 'U', 'F'};
		app32(h, 3u);
		app64(h, tensors_.size());
		app64(h, kvs_.size());
		for (const auto &kv : kvs_) {
			app64(h, kv.key.size());
			h.insert(h.end(), kv.key.begin(), kv.key.end());
			app32(h, kv.type);
			h.insert(h.end(), kv.raw.begin(), kv.raw.end());
		}
		uint64_t off = 0u;
		for (const auto &t : tensors_) {
			app64(h, t.name.size());
			h.insert(h.end(), t.name.begin(), t.name.end());
			app32(h, static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				app64(h, d);
			app32(h, t.type);
			app64(h, off);
			off = (off + t.bytes.size() + 31u) & ~uint64_t(31u);
		}
		while (h.size() % 32u)
			h.push_back(0u);
		std::ofstream f(path, std::ios::binary);
		f.write(reinterpret_cast<const char *>(h.data()), static_cast<std::streamsize>(h.size()));
		for (const auto &t : tensors_) {
			f.write(reinterpret_cast<const char *>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
			const size_t pad = ((t.bytes.size() + 31u) & ~size_t(31u)) - t.bytes.size();
			const uint8_t z[32]{};
			f.write(reinterpret_cast<const char *>(z), static_cast<std::streamsize>(pad));
		}
		return f.good();
	}

private:
	struct Kv {
		std::string key;
		uint32_t type;
		std::vector<uint8_t> raw;
	};
	struct T {
		std::string name;
		std::vector<uint64_t> dims;
		uint32_t type;
		std::vector<uint8_t> bytes;
	};
	static void app32(std::vector<uint8_t> &b, uint32_t v)
	{
		const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
		b.insert(b.end(), p, p + 4);
	}
	static void app64(std::vector<uint8_t> &b, uint64_t v)
	{
		const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
		b.insert(b.end(), p, p + 8);
	}
	void scalar(const std::string &k, uint32_t type, const void *v, size_t n)
	{
		Kv e{k, type, std::vector<uint8_t>(n)};
		std::memcpy(e.raw.data(), v, n);
		kvs_.push_back(std::move(e));
	}
	std::vector<Kv> kvs_;
	std::vector<T> tensors_;
};

constexpr uint32_t kGgmlF32 = 0u, kGgmlQ8_0 = 8u;

struct SynthOpts {
	std::string drop;                 /* canonical (GGUF) tensor name to omit */
	uint32_t    wrong_q_b_rows = 0u;  /* non-zero: emit q_b with this many output rows */
	bool        legacy_key_length = false; /* pre-MLA-absorption key_length / value_length layout */
	bool        omit_router_bias  = false;
	bool        omit_gating_func  = false; /* no expert_gating_func key: the router bias decides sigmoid vs softmax */
	bool        split_kv_b        = false; /* ship kv_b as per-head attn_k_b / attn_v_b (F32 weights only) */
	bool        mtp_only          = false; /* omit every trunk layer: the standalone MTP checkpoint of a speculative draft */
};

void gguf_mat(GgufWriter &w, const SynthOpts &o, const std::string &name, const Mat &m)
{
	if (name == o.drop)
		return;
	if (m.kind == QuantKind::Q8_0)
		w.tensor(name, {m.cols, m.rows}, kGgmlQ8_0, m.q8);
	else
		w.tensor(name, {m.cols, m.rows}, kGgmlF32, f32_bytes(m.w));
}

void gguf_vec(GgufWriter &w, const SynthOpts &o, const std::string &name, const std::vector<float> &v)
{
	if (name == o.drop)
		return;
	w.tensor(name, {v.size()}, kGgmlF32, f32_bytes(v));
}

void gguf_experts(GgufWriter &w, const SynthOpts &o, const std::string &name, const std::vector<Mat> &es)
{
	if (name == o.drop)
		return;
	std::vector<uint8_t> bytes;
	for (const Mat &m : es) {
		const std::vector<uint8_t> b = (m.kind == QuantKind::Q8_0) ? m.q8 : f32_bytes(m.w);
		bytes.insert(bytes.end(), b.begin(), b.end());
	}
	const uint32_t type = (es[0].kind == QuantKind::Q8_0) ? kGgmlQ8_0 : kGgmlF32;
	w.tensor(name, {es[0].cols, es[0].rows, es.size()}, type, std::move(bytes));
}

void gguf_layer(GgufWriter &w, const SynthOpts &o, const SynthCfg &c, const SynthLayer &L, const std::string &b)
{
	gguf_vec(w, o, b + "attn_norm.weight", L.attn_norm);
	if (c.qlora > 0u) {
		gguf_mat(w, o, b + "attn_q_a.weight", L.q_a);
		gguf_vec(w, o, b + "attn_q_a_norm.weight", L.q_a_norm);
		if (o.wrong_q_b_rows != 0u && b == "blk.0.") {
			Mat bad = L.q_b;
			bad.rows = o.wrong_q_b_rows;
			bad.w.resize(static_cast<size_t>(bad.rows) * bad.cols);
			bad.q8.clear();
			bad.kind = QuantKind::None;
			gguf_mat(w, o, b + "attn_q_b.weight", bad);
		} else {
			gguf_mat(w, o, b + "attn_q_b.weight", L.q_b);
		}
	} else {
		gguf_mat(w, o, b + "attn_q.weight", L.q);
	}
	gguf_mat(w, o, b + "attn_kv_a_mqa.weight", L.kv_a);
	gguf_vec(w, o, b + "attn_kv_a_norm.weight", L.kv_a_norm);
	if (o.split_kv_b) {
		/* attn_k_b is [H][kv_lora][nope] (the transpose of W_UK), attn_v_b is [H][v][kv_lora] (W_UV). */
		std::vector<float> kb(static_cast<size_t>(c.H) * c.kvl * c.nope), vb(static_cast<size_t>(c.H) * c.v * c.kvl);
		for (uint32_t h = 0u; h < c.H; h++) {
			for (uint32_t i = 0u; i < c.nope; i++)
				for (uint32_t j = 0u; j < c.kvl; j++)
					kb[(static_cast<size_t>(h) * c.kvl + j) * c.nope + i] =
						L.kv_b.w[(static_cast<size_t>(h) * (c.nope + c.v) + i) * c.kvl + j];
			for (uint32_t i = 0u; i < c.v; i++)
				for (uint32_t j = 0u; j < c.kvl; j++)
					vb[(static_cast<size_t>(h) * c.v + i) * c.kvl + j] =
						L.kv_b.w[(static_cast<size_t>(h) * (c.nope + c.v) + c.nope + i) * c.kvl + j];
		}
		w.tensor(b + "attn_k_b.weight", {c.nope, c.kvl, c.H}, kGgmlF32, f32_bytes(kb));
		w.tensor(b + "attn_v_b.weight", {c.kvl, c.v, c.H}, kGgmlF32, f32_bytes(vb));
	} else {
		gguf_mat(w, o, b + "attn_kv_b.weight", L.kv_b);
	}
	gguf_mat(w, o, b + "attn_output.weight", L.o);
	gguf_vec(w, o, b + "ffn_norm.weight", L.ffn_norm);
	if (!L.moe) {
		gguf_mat(w, o, b + "ffn_gate.weight", L.gate);
		gguf_mat(w, o, b + "ffn_up.weight", L.up);
		gguf_mat(w, o, b + "ffn_down.weight", L.down);
		return;
	}
	gguf_mat(w, o, b + "ffn_gate_inp.weight", L.router);
	if (c.bias && !o.omit_router_bias)
		gguf_vec(w, o, b + "exp_probs_b.bias", L.router_bias);
	gguf_experts(w, o, b + "ffn_gate_exps.weight", L.exp_gate);
	gguf_experts(w, o, b + "ffn_up_exps.weight", L.exp_up);
	gguf_experts(w, o, b + "ffn_down_exps.weight", L.exp_down);
	gguf_mat(w, o, b + "ffn_gate_shexp.weight", L.sh_gate);
	gguf_mat(w, o, b + "ffn_up_shexp.weight", L.sh_up);
	gguf_mat(w, o, b + "ffn_down_shexp.weight", L.sh_down);
}

bool write_gguf(const SynthModel &m, const std::string &path, const SynthOpts &o = {})
{
	const SynthCfg &c = m.c;
	GgufWriter w;
	const std::string a = "deepseek2.";
	w.str("general.architecture", "deepseek2");
	w.u32(a + "block_count", c.layers + (c.mtp ? 1u : 0u));
	w.u32(a + "context_length", 256u);
	w.u32(a + "embedding_length", c.D);
	w.u32(a + "feed_forward_length", c.dense_ff);
	w.u32(a + "attention.head_count", c.H);
	w.u32(a + "attention.head_count_kv", 1u);
	w.f32(a + "attention.layer_norm_rms_epsilon", c.rms_eps);
	w.f32(a + "rope.freq_base", c.rope_theta);
	w.u32(a + "leading_dense_block_count", c.first_dense);
	if (c.qlora > 0u)
		w.u32(a + "attention.q_lora_rank", c.qlora);
	w.u32(a + "attention.kv_lora_rank", c.kvl);
	if (o.legacy_key_length) {
		w.u32(a + "attention.key_length", c.dq());
		w.u32(a + "attention.value_length", c.v);
	} else {
		w.u32(a + "attention.key_length", c.kvl + c.rope_dim());
		w.u32(a + "attention.value_length", c.kvl);
		w.u32(a + "attention.key_length_mla", c.dq());
		w.u32(a + "attention.value_length_mla", c.v);
	}
	w.u32(a + "rope.dimension_count", c.rope_dim());
	w.u32(a + "expert_feed_forward_length", c.d_ff_exp);
	w.u32(a + "expert_count", c.n_exp);
	w.u32(a + "expert_used_count", c.top_k);
	w.u32(a + "expert_shared_count", c.n_shared);
	w.f32(a + "expert_weights_scale", c.routed_scale);
	w.boolean(a + "expert_weights_norm", c.norm_topk);
	if (!o.omit_gating_func)
		w.u32(a + "expert_gating_func", c.sigmoid ? 2u : 1u);
	if (c.n_group > 1u) {
		w.u32(a + "expert_group_count", c.n_group);
		w.u32(a + "expert_group_used_count", c.topk_group);
	}
	if (c.mtp)
		w.u32(a + "nextn_predict_layers", 1u);
	if (c.yarn_factor > 1.0f) {
		w.str(a + "rope.scaling.type", "yarn");
		w.f32(a + "rope.scaling.factor", c.yarn_factor);
		w.u32(a + "rope.scaling.original_context_length", c.yarn_orig);
		w.f32(a + "rope.scaling.yarn_log_multiplier", 0.1f * c.yarn_mscale);
	}

	/* Placeholder pieces: the engine tests feed token ids and never detokenize. */
	{
		std::vector<std::string> vocab;
		for (uint32_t i = 0u; i < c.vocab; i++)
			vocab.push_back("t" + std::to_string(i));
		w.str("tokenizer.ggml.model", "gpt2");
		w.str_arr("tokenizer.ggml.tokens", vocab);
	}

	gguf_mat(w, o, "token_embd.weight", m.embed);
	gguf_vec(w, o, "output_norm.weight", m.out_norm);
	if (!c.tied)
		gguf_mat(w, o, "output.weight", m.lm_head);
	for (uint32_t l = 0u; !o.mtp_only && l < c.layers; l++)
		gguf_layer(w, o, c, m.layers[l], "blk." + std::to_string(l) + ".");
	if (c.mtp) {
		const std::string b = "blk." + std::to_string(c.layers) + ".";
		gguf_layer(w, o, c, m.mtp, b);
		gguf_mat(w, o, b + "nextn.eh_proj.weight", m.eh);
		gguf_vec(w, o, b + "nextn.enorm.weight", m.enorm);
		gguf_vec(w, o, b + "nextn.hnorm.weight", m.hnorm);
		gguf_vec(w, o, b + "nextn.shared_head_norm.weight", m.head_norm);
	}
	return w.write(path);
}

/* ---- HF / MLX safetensors writer ---------------------------------------------- */

struct SfTensor {
	std::string           name;
	std::string           dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

void write_safetensors_file(const fs::path &path, const std::vector<SfTensor> &tensors)
{
	JsonValue hdr = JsonValue::make_object();
	size_t off = 0u;
	for (const auto &t : tensors) {
		JsonValue entry = JsonValue::make_object();
		entry["dtype"] = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(static_cast<int64_t>(d));
		entry["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(off));
		offs.push_back(static_cast<int64_t>(off + t.bytes.size()));
		entry["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(entry);
		off += t.bytes.size();
	}
	std::string hstr = json_stringify(hdr);
	while ((hstr.size() % 8u) != 0u)
		hstr.push_back(' ');
	std::ofstream f(path, std::ios::binary);
	const uint64_t hlen = hstr.size();
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
	for (const auto &t : tensors)
		f.write(reinterpret_cast<const char *>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
}

void write_text(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void sf_vec(std::vector<SfTensor> &ts, const std::string &name, const std::vector<float> &v)
{
	SfTensor t;
	t.name = name;
	t.dtype = "BF16"; /* every small tensor is generated bf16-representable */
	t.shape = {v.size()};
	t.bytes.resize(v.size() * 2u);
	for (size_t i = 0u; i < v.size(); i++) {
		const uint16_t h = f32_to_bf16(v[i]);
		std::memcpy(t.bytes.data() + i * 2u, &h, 2u);
	}
	ts.push_back(std::move(t));
}

void sf_mat(std::vector<SfTensor> &ts, const std::string &stem, const Mat &m)
{
	SfTensor w;
	w.name = stem + ".weight";
	if (m.kind == QuantKind::Mlx4) {
		w.dtype = "U32";
		w.shape = {m.rows, m.cols / 8u};
		w.bytes.resize(m.mlx_w.size() * 4u);
		std::memcpy(w.bytes.data(), m.mlx_w.data(), w.bytes.size());
		ts.push_back(std::move(w));
		for (int which = 0; which < 2; which++) {
			const std::vector<uint16_t> &src = which == 0 ? m.mlx_s : m.mlx_b;
			SfTensor t;
			t.name = stem + (which == 0 ? ".scales" : ".biases");
			t.dtype = "BF16";
			t.shape = {m.rows, m.cols / 32u};
			t.bytes.resize(src.size() * 2u);
			std::memcpy(t.bytes.data(), src.data(), t.bytes.size());
			ts.push_back(std::move(t));
		}
		return;
	}
	w.dtype = "F32";
	w.shape = {m.rows, m.cols};
	w.bytes = f32_bytes(m.w);
	ts.push_back(std::move(w));
}

/* `heads` per-head matrices stacked as one 3D tensor [heads][rows / heads][cols] (mlx-lm MultiLinear). */
void sf_mat3(std::vector<SfTensor> &ts, const std::string &stem, const Mat &m, uint32_t heads)
{
	const uint64_t per = m.rows / heads;
	SfTensor w;
	w.name = stem + ".weight";
	if (m.kind == QuantKind::Mlx4) {
		w.dtype = "U32";
		w.shape = {heads, per, m.cols / 8u};
		w.bytes.resize(m.mlx_w.size() * 4u);
		std::memcpy(w.bytes.data(), m.mlx_w.data(), w.bytes.size());
		ts.push_back(std::move(w));
		for (int which = 0; which < 2; which++) {
			const std::vector<uint16_t> &src = which == 0 ? m.mlx_s : m.mlx_b;
			SfTensor t;
			t.name = stem + (which == 0 ? ".scales" : ".biases");
			t.dtype = "BF16";
			t.shape = {heads, per, m.cols / 32u};
			t.bytes.resize(src.size() * 2u);
			std::memcpy(t.bytes.data(), src.data(), t.bytes.size());
			ts.push_back(std::move(t));
		}
		return;
	}
	w.dtype = "F32";
	w.shape = {heads, per, m.cols};
	w.bytes = f32_bytes(m.w);
	ts.push_back(std::move(w));
}

void sf_layer(std::vector<SfTensor> &ts, const SynthCfg &c, const SynthLayer &L, const std::string &p)
{
	sf_vec(ts, p + "input_layernorm.weight", L.attn_norm);
	if (c.qlora > 0u) {
		sf_mat(ts, p + "self_attn.q_a_proj", L.q_a);
		sf_vec(ts, p + "self_attn.q_a_layernorm.weight", L.q_a_norm);
		sf_mat(ts, p + "self_attn.q_b_proj", L.q_b);
	} else {
		sf_mat(ts, p + "self_attn.q_proj", L.q);
	}
	sf_mat(ts, p + "self_attn.kv_a_proj_with_mqa", L.kv_a);
	sf_vec(ts, p + "self_attn.kv_a_layernorm.weight", L.kv_a_norm);
	if (c.presplit_kv_b) {
		sf_mat3(ts, p + "self_attn.embed_q", L.embed_q, c.H);
		sf_mat3(ts, p + "self_attn.unembed_out", L.unembed_out, c.H);
	} else {
		sf_mat(ts, p + "self_attn.kv_b_proj", L.kv_b);
	}
	sf_mat(ts, p + "self_attn.o_proj", L.o);
	sf_vec(ts, p + "post_attention_layernorm.weight", L.ffn_norm);
	if (!L.moe) {
		sf_mat(ts, p + "mlp.gate_proj", L.gate);
		sf_mat(ts, p + "mlp.up_proj", L.up);
		sf_mat(ts, p + "mlp.down_proj", L.down);
		return;
	}
	sf_mat(ts, p + "mlp.gate", L.router);
	if (c.bias)
		sf_vec(ts, p + "mlp.gate.e_score_correction_bias", L.router_bias);
	for (uint32_t e = 0u; e < c.n_exp; e++) {
		const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
		sf_mat(ts, ep + "gate_proj", L.exp_gate[e]);
		sf_mat(ts, ep + "up_proj", L.exp_up[e]);
		sf_mat(ts, ep + "down_proj", L.exp_down[e]);
	}
	sf_mat(ts, p + "mlp.shared_experts.gate_proj", L.sh_gate);
	sf_mat(ts, p + "mlp.shared_experts.up_proj", L.sh_up);
	sf_mat(ts, p + "mlp.shared_experts.down_proj", L.sh_down);
}

JsonValue hf_config_json(const SynthCfg &c, QuantKind qk)
{
	JsonValue j = JsonValue::make_object();
	j["model_type"] = c.hf_model_type;
	j["vocab_size"] = static_cast<int64_t>(c.vocab);
	j["hidden_size"] = static_cast<int64_t>(c.D);
	j["intermediate_size"] = static_cast<int64_t>(c.dense_ff);
	j["moe_intermediate_size"] = static_cast<int64_t>(c.d_ff_exp);
	j["num_hidden_layers"] = static_cast<int64_t>(c.layers);
	j["num_attention_heads"] = static_cast<int64_t>(c.H);
	j["num_key_value_heads"] = static_cast<int64_t>(c.H);
	j["n_routed_experts"] = static_cast<int64_t>(c.n_exp);
	j["n_shared_experts"] = static_cast<int64_t>(c.n_shared);
	j["num_experts_per_tok"] = static_cast<int64_t>(c.top_k);
	j["first_k_dense_replace"] = static_cast<int64_t>(c.first_dense);
	j["n_group"] = static_cast<int64_t>(c.n_group);
	j["topk_group"] = static_cast<int64_t>(c.topk_group);
	j["routed_scaling_factor"] = static_cast<double>(c.routed_scale);
	j["norm_topk_prob"] = c.norm_topk;
	j["scoring_func"] = c.sigmoid ? "sigmoid" : "softmax";
	j["topk_method"] = c.bias ? "noaux_tc" : "greedy";
	if (c.qlora > 0u)
		j["q_lora_rank"] = static_cast<int64_t>(c.qlora);
	else
		j["q_lora_rank"] = JsonValue(nullptr);
	j["kv_lora_rank"] = static_cast<int64_t>(c.kvl);
	j["qk_nope_head_dim"] = static_cast<int64_t>(c.nope);
	j["qk_rope_head_dim"] = static_cast<int64_t>(c.use_nope ? 0u : c.rope);
	j["v_head_dim"] = static_cast<int64_t>(c.v);
	j["rope_theta"] = static_cast<double>(c.rope_theta);
	j["rope_interleave"] = c.interleave;
	if (c.use_nope)
		j["mla_use_nope"] = true;
	if (c.yarn_factor > 1.0f) {
		JsonValue rs = JsonValue::make_object();
		rs["type"] = "yarn";
		rs["factor"] = static_cast<double>(c.yarn_factor);
		rs["original_max_position_embeddings"] = static_cast<int64_t>(c.yarn_orig);
		rs["beta_fast"] = 32.0;
		rs["beta_slow"] = 1.0;
		rs["mscale"] = static_cast<double>(c.rope_mscale());
		rs["mscale_all_dim"] = static_cast<double>(c.yarn_mscale);
		j["rope_scaling"] = std::move(rs);
	} else {
		j["rope_scaling"] = JsonValue(nullptr);
	}
	if (c.swiglu_limit > 0.0f)
		j["swiglu_limit"] = static_cast<double>(c.swiglu_limit);
	j["rms_norm_eps"] = static_cast<double>(c.rms_eps);
	j["max_position_embeddings"] = 256;
	j["tie_word_embeddings"] = c.tied;
	j["num_nextn_predict_layers"] = static_cast<int64_t>(c.mtp ? 1 : 0);
	if (qk == QuantKind::Mlx4) {
		JsonValue q = JsonValue::make_object();
		q["bits"] = 4;
		q["group_size"] = 32;
		j["quantization"] = std::move(q);
	}
	return j;
}

/* A minimal HF tokenizer.json whose vocabulary is the placeholder pieces t0 .. t<vocab - 1>. */
void write_tiny_tokenizer(const fs::path &dir, uint32_t vocab_size)
{
	JsonValue vocab = JsonValue::make_object();
	for (uint32_t i = 0u; i < vocab_size; i++)
		vocab["t" + std::to_string(i)] = static_cast<int64_t>(i);
	JsonValue model = JsonValue::make_object();
	model["type"]   = "BPE";
	model["vocab"]  = std::move(vocab);
	model["merges"] = JsonValue::make_array();
	JsonValue root  = JsonValue::make_object();
	root["model"]   = std::move(model);
	write_text(dir / "tokenizer.json", json_stringify(root));
}

void write_mlx_dir(const SynthModel &m, const fs::path &dir, QuantKind qk, const JsonValue *cfg_override = nullptr,
		   bool mtp_only = false)
{
	const SynthCfg &c = m.c;
	std::vector<SfTensor> ts;
	sf_mat(ts, "model.embed_tokens", m.embed);
	sf_vec(ts, "model.norm.weight", m.out_norm);
	if (!c.tied)
		sf_mat(ts, "lm_head", m.lm_head);
	for (uint32_t l = 0u; !mtp_only && l < c.layers; l++)
		sf_layer(ts, c, m.layers[l], "model.layers." + std::to_string(l) + ".");
	if (c.mtp) {
		const std::string p = "model.layers." + std::to_string(c.layers) + ".";
		sf_layer(ts, c, m.mtp, p);
		sf_mat(ts, p + "eh_proj", m.eh);
		sf_vec(ts, p + "enorm.weight", m.enorm);
		sf_vec(ts, p + "hnorm.weight", m.hnorm);
		sf_vec(ts, p + "shared_head.norm.weight", m.head_norm);
		/* Duplicates of the trunk embedding / head that the loader must ignore. */
		sf_mat(ts, p + "embed_tokens", m.embed);
		sf_mat(ts, p + "shared_head.head", m.lm_head);
	}
	write_safetensors_file(dir / "model.safetensors", ts);
	write_text(dir / "config.json", json_stringify(cfg_override ? *cfg_override : hf_config_json(c, qk)));
	write_tiny_tokenizer(dir, c.vocab);
}

/* ------------------------------------------------------------------------- */
/* Config parsing                                                            */
/* ------------------------------------------------------------------------- */

/* Field-by-field check of a parsed ModelConfig against the synthetic definition. */
bool config_matches(const ModelConfig &cfg, const SynthCfg &c, bool gguf, const char *what)
{
	auto bad = [&](const char *field) {
		std::fprintf(stderr, "[FAIL] %s: ModelConfig.%s mismatch\n", what, field);
		g_fails++;
		return false;
	};
	if (cfg.arch != ArchKind::DeepSeekMla)                  return bad("arch");
	if (cfg.n_layers != c.layers)                           return bad("n_layers");
	if (cfg.n_mtp_layers != (c.mtp ? 1u : 0u))              return bad("n_mtp_layers");
	if (cfg.d_model != c.D || cfg.vocab_size != c.vocab)    return bad("d_model/vocab_size");
	if (cfg.n_heads != c.H || cfg.n_kv_heads != 1u)         return bad("n_heads/n_kv_heads");
	if (cfg.head_dim != c.dq())                             return bad("head_dim");
	if (cfg.rotary_dim != c.rope_dim())                     return bad("rotary_dim");
	if (cfg.rope_neox != !c.interleave)                     return bad("rope_neox");
	if (cfg.hc_mult != 1u || cfg.has_mhc())                 return bad("hc_mult");
	if (cfg.tied_embeddings != c.tied)                      return bad("tied_embeddings");
	if (cfg.d_ff != c.dense_ff)                             return bad("d_ff");
	if (std::fabs(cfg.rms_eps - c.rms_eps) > 1e-9f)         return bad("rms_eps");
	if (std::fabs(cfg.rope_theta - c.rope_theta) > 1e-3f)   return bad("rope_theta");

	const MlaParams &p = cfg.mla;
	if (p.q_lora_rank != c.qlora || p.kv_lora_rank != c.kvl) return bad("mla.lora ranks");
	if (p.qk_nope_head_dim != c.nope || p.v_head_dim != c.v) return bad("mla.nope/v");
	if (p.qk_rope_head_dim != c.rope_dim())                  return bad("mla.qk_rope_head_dim");
	if (p.mla_use_nope != (c.rope_dim() == 0u))              return bad("mla.mla_use_nope");
	if (p.rope_interleave != c.interleave)                   return bad("mla.rope_interleave");
	if (p.kv_row_elems() != c.row_elems())                   return bad("mla.kv_row_elems");
	if (std::fabs(p.attn_scale - c.attn_scale()) > 1e-6f)    return bad("mla.attn_scale");
	if (c.yarn_factor > 1.0f) {
		if (p.rope_yarn_factor != c.yarn_factor || p.rope_yarn_orig_ctx != c.yarn_orig)
			return bad("mla.rope_yarn_*");
		const double want_mag = gguf ? 1.0 : c.rope_mag();
		if (std::fabs(p.rope_yarn_mscale - want_mag) > 1e-6)  return bad("mla.rope_yarn_mscale");
	} else if (p.rope_yarn_factor > 1.0f) {
		return bad("mla.rope_yarn_factor");
	}

	if (cfg.n_experts != c.n_exp || cfg.n_experts_used != c.top_k) return bad("experts");
	if (cfg.d_ff_expert != c.d_ff_exp)                       return bad("d_ff_expert");
	if (cfg.d_ff_shared != c.d_ff_shared() || !cfg.has_shared_expert) return bad("shared expert");
	if (cfg.first_k_dense_replace != c.first_dense)          return bad("first_k_dense_replace");
	if (cfg.n_group != std::max(c.n_group, 1u) || cfg.topk_group != (c.n_group > 1u ? c.topk_group : 1u))
		return bad("n_group/topk_group");
	if (std::fabs(cfg.routed_scaling_factor - c.routed_scale) > 1e-6f) return bad("routed_scaling_factor");
	if (cfg.norm_topk_prob != c.norm_topk)                   return bad("norm_topk_prob");
	if (cfg.expert_weights_norm != c.norm_topk ||
	    std::fabs(cfg.expert_weights_scale - c.routed_scale) > 1e-6f)
		return bad("expert_weights_* mirror");
	if (cfg.moe_router_sigmoid != c.sigmoid)                 return bad("moe_router_sigmoid");
	if (cfg.has_router_bias != (c.sigmoid && c.bias))        return bad("has_router_bias");
	if (std::fabs(cfg.swiglu_limit - (gguf ? 0.0f : c.swiglu_limit)) > 1e-6f) return bad("swiglu_limit");
	return true;
}

void test_gguf_meta_layouts()
{
	ModelConfig base;
	base.arch = ArchKind::DeepSeekMla;
	base.n_heads = 4u;
	base.n_experts = 8u;
	base.n_experts_used = 2u;
	base.d_ff_expert = 32u;

	MlaGgufMeta cur;
	cur.q_lora_rank = 32u;
	cur.kv_lora_rank = 32u;
	cur.key_length = 40u;          /* kv_lora + rope */
	cur.value_length = 32u;        /* kv_lora */
	cur.key_length_mla = 24u;      /* nope + rope */
	cur.value_length_mla = 16u;
	cur.rope_dim = 8u;
	cur.expert_weights_scale = 2.5f;
	cur.expert_weights_norm = true;
	cur.expert_gating_func = 2u;
	cur.has_router_bias = true;
	cur.expert_group_count = 4u;
	cur.expert_group_used = 2u;
	cur.leading_dense_blocks = 1u;
	cur.expert_shared_count = 2u;

	MlaGgufMeta legacy = cur;
	legacy.key_length = 24u;       /* qk_nope + qk_rope */
	legacy.value_length = 16u;     /* v_head_dim */
	legacy.key_length_mla = 0u;
	legacy.value_length_mla = 0u;

	std::string err;
	ModelConfig a = base, b = base;
	CHECK(mla_apply_gguf_meta(cur, a, &err) == 0, err.c_str());
	CHECK(mla_apply_gguf_meta(legacy, b, &err) == 0, err.c_str());
	for (const ModelConfig *c : {&a, &b}) {
		CHECK(c->mla.kv_lora_rank == 32u && c->mla.q_lora_rank == 32u, "ranks");
		CHECK(c->mla.qk_nope_head_dim == 16u && c->mla.qk_rope_head_dim == 8u && c->mla.v_head_dim == 16u,
		      "current and legacy key_length layouts yield the same per-head sizes");
		CHECK(c->head_dim == 24u && c->rotary_dim == 8u && c->n_kv_heads == 1u, "attention geometry");
		CHECK(!c->rope_neox && c->mla.rope_interleave, "GGUF deepseek2 RoPE is interleaved");
		CHECK_NEAR(c->mla.attn_scale, 1.0 / std::sqrt(24.0), 1e-7, "no YaRN: plain 1/sqrt(d)");
		CHECK(c->moe_router_sigmoid && c->has_router_bias && c->norm_topk_prob, "sigmoid gating + bias");
		CHECK(c->n_group == 4u && c->topk_group == 2u && c->first_k_dense_replace == 1u, "group routing");
		CHECK_NEAR(c->routed_scaling_factor, 2.5, 1e-7, "routed scaling");
		CHECK(c->d_ff_shared == 64u && c->has_shared_expert, "shared FFN = expert FFN x shared count");
	}

	/* YaRN: yarn_log_multiplier = 0.1 * mscale_all_dim drives the softmax scale. */
	MlaGgufMeta yarn = cur;
	yarn.rope_scaling_yarn = true;
	yarn.rope_scaling_factor = 40.0f;
	yarn.rope_orig_ctx = 4096u;
	yarn.yarn_log_mul = 0.1f;
	ModelConfig y = base;
	CHECK(mla_apply_gguf_meta(yarn, y, &err) == 0, err.c_str());
	const double m = 1.0 + 0.1 * std::log(40.0);
	CHECK_NEAR(y.mla.attn_scale, m * m / std::sqrt(24.0), 1e-6, "YaRN softmax scale");
	CHECK(y.mla.rope_yarn_factor == 40.0f && y.mla.rope_yarn_orig_ctx == 4096u, "YaRN rope parameters");
	CHECK_NEAR(y.mla.rope_yarn_mscale, 1.0, 1e-7, "GGUF rope magnitude factor is 1 (mscale == mscale_all_dim)");

	/* V2-Lite style: no q_lora, softmax gating by default, no router bias, no groups. */
	MlaGgufMeta v2 = cur;
	v2.q_lora_rank = 0u;
	v2.expert_gating_func = 0u;
	v2.has_router_bias = false;
	v2.expert_group_count = 0u;
	v2.expert_group_used = 0u;
	v2.expert_weights_norm = false;
	ModelConfig l = base;
	CHECK(mla_apply_gguf_meta(v2, l, &err) == 0, err.c_str());
	CHECK(l.mla.q_lora_rank == 0u && !l.moe_router_sigmoid && !l.has_router_bias, "V2-Lite gating");
	CHECK(l.n_group == 1u && l.topk_group == 1u && !l.norm_topk_prob, "V2-Lite routing");

	/* NoPE: no rotary dimension at all. */
	MlaGgufMeta np = cur;
	np.rope_dim = 0u;
	np.key_length = 32u;
	np.key_length_mla = 16u;
	ModelConfig n = base;
	CHECK(mla_apply_gguf_meta(np, n, &err) == 0, err.c_str());
	CHECK(n.mla.mla_use_nope && n.mla.qk_rope_head_dim == 0u && n.head_dim == 16u && n.rotary_dim == 0u,
	      "rope.dimension_count == 0 is NoPE");
	CHECK(n.mla.kv_row_elems() == 32u, "NoPE caches c_kv only");

	/* Malformed metadata is rejected. */
	MlaGgufMeta bad = cur;
	bad.kv_lora_rank = 0u;
	ModelConfig e1 = base;
	CHECK(mla_apply_gguf_meta(bad, e1, &err) == -EINVAL && !err.empty(), "missing kv_lora_rank");
	bad = cur;
	bad.key_length_mla = 4u; /* smaller than the rotary width */
	ModelConfig e2 = base;
	CHECK(mla_apply_gguf_meta(bad, e2, &err) == -EINVAL, "key_length_mla below rope dim");
	bad = cur;
	bad.rope_dim = 7u; /* odd rotary width */
	ModelConfig e3 = base;
	CHECK(mla_apply_gguf_meta(bad, e3, &err) == -EINVAL, "odd rotary width");
	std::printf("[PASS] GGUF deepseek2 metadata layouts (current / legacy / YaRN / V2-Lite / NoPE)\n");
}

void test_gating_function_resolution()
{
	ModelConfig base;
	base.arch = ArchKind::DeepSeekMla;
	base.n_heads = 4u;
	base.n_experts = 8u;
	base.n_experts_used = 2u;
	base.d_ff_expert = 32u;
	std::string err;

	/* GGUF expert_gating_func: 1 softmax, 2 sigmoid; unset (0) follows the correction bias. */
	MlaGgufMeta g;
	g.kv_lora_rank = 32u;
	g.key_length = 40u;
	g.value_length = 32u;
	g.key_length_mla = 24u;
	g.value_length_mla = 16u;
	g.rope_dim = 8u;
	struct GgufCase {
		uint32_t    func;
		bool        bias;
		int         rc;
		bool        sigmoid;
		const char *what;
	};
	const GgufCase gguf_cases[] = {
		{0u, true,  0,        true,  "unset gating function + correction bias: sigmoid noaux_tc gate"},
		{0u, false, 0,        false, "unset gating function, no bias: DeepSeek-V2 softmax"},
		{2u, false, 0,        true,  "explicit sigmoid without a bias"},
		{2u, true,  0,        true,  "explicit sigmoid with a bias"},
		{1u, false, 0,        false, "explicit softmax"},
		{1u, true,  -EINVAL,  false, "softmax cannot carry a correction bias"},
		{3u, false, -ENOTSUP, false, "unknown gating function"},
		{3u, true,  -ENOTSUP, false, "unknown gating function, even with a bias"},
	};
	for (const GgufCase &k : gguf_cases) {
		MlaGgufMeta m = g;
		m.expert_gating_func = k.func;
		m.has_router_bias = k.bias;
		ModelConfig out = base;
		err.clear();
		const int rc = mla_apply_gguf_meta(m, out, &err);
		const bool bad = rc != k.rc || (rc == 0 && (out.moe_router_sigmoid != k.sigmoid || out.has_router_bias != k.bias)) ||
				 (rc != 0 && err.empty());
		if (bad) {
			std::fprintf(stderr, "[FAIL] GGUF gating (%s): rc %d (want %d), sigmoid %d\n", k.what, rc, k.rc,
				     out.moe_router_sigmoid ? 1 : 0);
			g_fails++;
			return;
		}
	}

	/* HF: scoring_func names the activation; topk_method decides when it is absent. */
	const JsonValue proto = hf_config_json(SynthCfg{}, QuantKind::None); /* sigmoid + noaux_tc */
	struct HfCase {
		const char *what;
		const char *arch;
		std::function<void(JsonValue &)> mutate;
		int  rc;
		bool sigmoid;
		bool bias;
	};
	const auto no_scoring = [](JsonValue &j) { j.as_object().erase("scoring_func"); };
	const std::vector<HfCase> hf_cases = {
		{"sigmoid + noaux_tc", "deepseek_v3", [](JsonValue &) {}, 0, true, true},
		{"softmax + greedy", "deepseek_v3",
		 [](JsonValue &j) { j["scoring_func"] = "softmax"; j["topk_method"] = "greedy"; }, 0, false, false},
		{"unknown scoring_func", "deepseek_v3", [](JsonValue &j) { j["scoring_func"] = "tanh"; }, -ENOTSUP, false, false},
		{"softmax scoring combined with noaux_tc", "deepseek_v3",
		 [](JsonValue &j) { j["scoring_func"] = "softmax"; }, -EINVAL, false, false},
		{"no scoring_func + noaux_tc is the sigmoid gate", "deepseek_v3", no_scoring, 0, true, true},
		{"an empty scoring_func counts as absent", "deepseek_v3",
		 [](JsonValue &j) { j["scoring_func"] = ""; }, 0, true, true},
		{"no scoring_func + group_limited_greedy is V2 softmax", "deepseek_v3",
		 [](JsonValue &j) { j.as_object().erase("scoring_func"); j["topk_method"] = "group_limited_greedy"; }, 0, false, false},
		{"unknown topk_method", "deepseek_v3", [](JsonValue &j) { j["topk_method"] = "magic"; }, -ENOTSUP, false, false},
		{"bare deepseek_v2 config is softmax", "deepseek_v2",
		 [](JsonValue &j) { j.as_object().erase("scoring_func"); j.as_object().erase("topk_method"); }, 0, false, false},
		{"bare deepseek_v3 config is sigmoid with a bias", "deepseek_v3",
		 [](JsonValue &j) { j.as_object().erase("scoring_func"); j.as_object().erase("topk_method"); }, 0, true, true},
	};
	for (const HfCase &k : hf_cases) {
		JsonValue j = proto;
		k.mutate(j);
		ModelConfig out = base;
		out.arch_name = k.arch;
		err.clear();
		const int rc = mla_apply_hf_config(&j, &j, out, &err);
		const bool bad = rc != k.rc || (rc == 0 && (out.moe_router_sigmoid != k.sigmoid || out.has_router_bias != k.bias)) ||
				 (rc != 0 && err.empty());
		if (bad) {
			std::fprintf(stderr, "[FAIL] HF gating (%s): rc %d (want %d), sigmoid %d bias %d\n", k.what, rc, k.rc,
				     out.moe_router_sigmoid ? 1 : 0, out.has_router_bias ? 1 : 0);
			g_fails++;
			return;
		}
	}
	std::printf("[PASS] expert gating resolution (GGUF expert_gating_func, HF scoring_func / topk_method)\n");
}

void test_gguf_config_end_to_end()
{
	TempDir td("gguf_cfg");
	for (int variant = 0; variant < 5; variant++) {
		SynthCfg c;
		SynthOpts o;
		if (variant == 1) {
			c.qlora = 0u;
			c.n_group = 1u;
			c.sigmoid = false;
			c.bias = false;
			c.norm_topk = false;
			c.mtp = false;
		} else if (variant == 2) {
			c.use_nope = true;
			c.yarn_factor = 4.0f;
			o.legacy_key_length = true;
		} else if (variant == 3) {
			c.n_shared = 2u;
			c.tied = true;
			c.first_dense = 0u; /* every trunk layer is MoE */
		} else if (variant == 4) {
			o.omit_gating_func = true; /* no expert_gating_func key, but exp_probs_b.bias present: sigmoid */
		}
		const SynthModel m = gen_model(c, 900u + static_cast<uint32_t>(variant), QuantKind::None);
		const std::string path = (td.path / ("m" + std::to_string(variant) + ".gguf")).string();
		CHECK(write_gguf(m, path, o), "write synthetic GGUF");

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(path, store, &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());
		const std::string what = "GGUF variant " + std::to_string(variant);
		if (!config_matches(cfg, c, /*gguf=*/true, what.c_str()))
			return;
		CHECK(cfg.arch_name == "deepseek2", "arch_name");
	}
	std::printf("[PASS] GGUF deepseek2 config from synthetic checkpoints (5 variants)\n");
}

void test_hf_config_end_to_end()
{
	TempDir td("hf_cfg");
	for (int variant = 0; variant < 6; variant++) {
		SynthCfg c;
		QuantKind qk = QuantKind::None;
		c.layers = 2u;
		if (variant == 1) { /* DeepSeek-V2-Lite: direct Q, softmax gating, no bias, no groups */
			c.hf_model_type = "deepseek_v2";
			c.qlora = 0u;
			c.n_group = 1u;
			c.sigmoid = false;
			c.bias = false;
			c.norm_topk = false;
			c.yarn_factor = 40.0f;
			c.yarn_orig = 4096u;
			c.yarn_mscale = 0.707f;
		} else if (variant == 2) { /* NeoX RoPE */
			c.hf_model_type = "glm4_moe_lite";
			c.interleave = false;
			c.n_shared = 2u;
		} else if (variant == 3) { /* NoPE with a clamped SwiGLU */
			c.hf_model_type = "kimi_k2";
			c.use_nope = true;
			c.swiglu_limit = 7.0f;
		} else if (variant == 4) { /* glm4_moe carrying MLA tensors */
			c.hf_model_type = "glm4_moe";
			c.tied = true;
			c.mtp = false;
		} else if (variant == 5) { /* MLX affine quantization config */
			qk = QuantKind::Mlx4;
		}
		const SynthModel m = gen_model(c, 700u + static_cast<uint32_t>(variant), qk);
		const fs::path dir = td.path / ("m" + std::to_string(variant));
		fs::create_directories(dir);
		write_mlx_dir(m, dir, qk);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(dir.string(), store, &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());
		const std::string what = "HF variant " + std::to_string(variant);
		if (!config_matches(cfg, c, /*gguf=*/false, what.c_str()))
			return;
		CHECK(cfg.arch_name == c.hf_model_type, "arch_name keeps the HF model_type");
	}
	std::printf("[PASS] HF / MLX deepseek_v2 / deepseek_v3 / kimi_k2 / glm4_moe(_lite) config (6 variants)\n");
}

void test_hf_config_rejections()
{
	TempDir td("hf_bad");
	auto open_with = [&](const std::string &tag, const std::function<void(JsonValue &)> &mutate,
			     const std::string &model_type, std::string &err) {
		SynthCfg c;
		c.hf_model_type = model_type;
		c.mtp = false;
		const SynthModel m = gen_model(c, 31u, QuantKind::None);
		JsonValue j = hf_config_json(c, QuantKind::None);
		mutate(j);
		const fs::path dir = td.path / tag;
		fs::create_directories(dir);
		write_mlx_dir(m, dir, QuantKind::None, &j);
		std::unique_ptr<ModelStore> store;
		int rc = open_model_store(dir.string(), store, &err);
		if (rc != 0)
			return rc;
		ModelConfig cfg;
		return store->parse_model_config(cfg, &err);
	};
	std::string err;

	/* glm4_moe without MLA keys is the grouped-query GLM-4.5 architecture, not served here. */
	CHECK(open_with("glm_gqa", [](JsonValue &j) {
		      j.as_object().erase("kv_lora_rank");
		      j.as_object().erase("qk_nope_head_dim");
	      }, "glm4_moe", err) == -ENOTSUP, "glm4_moe without kv_lora_rank is unsupported");

	CHECK(open_with("no_kv", [](JsonValue &j) { j.as_object().erase("kv_lora_rank"); },
			"deepseek_v3", err) == -EINVAL, "deepseek_v3 requires kv_lora_rank");
	CHECK(open_with("odd_rope", [](JsonValue &j) { j["qk_rope_head_dim"] = 7; },
			"deepseek_v3", err) == -EINVAL, "odd rotary width");
	CHECK(open_with("bad_scaling", [](JsonValue &j) {
		      JsonValue rs = JsonValue::make_object();
		      rs["type"] = "linear";
		      rs["factor"] = 4.0;
		      j["rope_scaling"] = std::move(rs);
	      }, "deepseek_v3", err) == -ENOTSUP, "non-YaRN RoPE scaling is not implemented for MLA");

	/* transformers v5 spelling: rope_parameters with rope_type. */
	CHECK(open_with("rope_parameters", [](JsonValue &j) {
		      JsonValue rp = JsonValue::make_object();
		      rp["rope_type"] = "yarn";
		      rp["factor"] = 8.0;
		      rp["original_max_position_embeddings"] = 64;
		      rp["rope_theta"] = 10000.0;
		      j["rope_parameters"] = std::move(rp);
		      j.as_object().erase("rope_scaling");
	      }, "deepseek_v3", err) == 0, err.c_str());
	std::printf("[PASS] HF config rejections and rope_parameters spelling\n");
}

/* ------------------------------------------------------------------------- */
/* Manifest wiring                                                           */
/* ------------------------------------------------------------------------- */

bool manifest_matches(const ModelStore &store, const ModelConfig &cfg, const SynthCfg &c, const char *what)
{
	auto bad = [&](const char *field) {
		std::fprintf(stderr, "[FAIL] %s: manifest %s mismatch\n", what, field);
		g_fails++;
		return false;
	};
	ExpertSlice slice;
	slice.load_mtp = c.mtp;
	WeightLoadPlan plan{0u, cfg.n_layers, true, true, slice};
	ModelWeightManifest man;
	const int rc = resolve_model_weights(store, cfg, plan, man);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] %s: resolve_model_weights -> %d\n", what, rc);
		g_fails++;
		return false;
	}
	if (!man.token_embd || !man.lm_head || !man.output_norm) return bad("embed/head");
	if (!man.has_any_mla || !man.has_any_moe)                return bad("aggregate flags");
	if (man.layers.size() != c.layers)                       return bad("layer count");
	for (uint32_t l = 0u; l < c.layers; l++) {
		const LayerWeightManifest &lw = man.layers[l];
		const MlaAttnWeightManifest &a = lw.mla_attn;
		if (lw.kind != LayerKind::FullAttention || !a.present) return bad("mla layer kind");
		if (!lw.attn_norm || !lw.ffn_norm)                     return bad("norms");
		if (a.has_q_lora != (c.qlora > 0u))                    return bad("has_q_lora");
		if (a.has_q_lora) {
			if (!a.q_a || !a.q_a_norm || !a.q_b || a.q)    return bad("lora q tensors");
			if (a.q_b->dims[0] != c.qlora || a.q_b->dims[1] != c.H * c.dq()) return bad("q_b shape");
		} else if (!a.q || a.q_a || a.q_b) {
			return bad("direct q tensors");
		}
		if (!a.kv_a || !a.kv_a_norm || !a.kv_b || !a.output)   return bad("kv/output tensors");
		if (a.kv_a->dims[1] != c.row_elems())                  return bad("kv_a rows = kv_lora + rope");
		if (a.kv_b->dims[0] != c.kvl || a.kv_b->dims[1] != c.H * (c.nope + c.v)) return bad("kv_b shape");
		if (a.output->dims[0] != c.H * c.v || a.output->dims[1] != c.D) return bad("o_proj shape");
		const bool moe = l >= c.first_dense;
		if (lw.moe.present != moe)                             return bad("moe presence");
		if (!moe) {
			if (!lw.dense_ffn.gate || lw.dense_ffn.d_ff != c.dense_ff) return bad("dense ffn");
			continue;
		}
		if (!lw.moe.router || !lw.moe.gate_exps || !lw.moe.up_exps || !lw.moe.down_exps) return bad("moe tensors");
		if (!lw.moe.has_shared_expert || lw.moe.d_ff_shared != c.d_ff_shared() || !lw.moe.shared_down)
			return bad("shared expert");
		if ((lw.moe.router_bias != nullptr) != (c.sigmoid && c.bias)) return bad("router bias");
	}
	if (c.mtp) {
		if (!man.mtp.present || !man.mtp.eh_proj || !man.mtp.enorm || !man.mtp.hnorm || !man.mtp.shared_head_norm)
			return bad("mtp tensors");
		if (!man.mtp.layer.mla_attn.present || !man.mtp.layer.moe.present) return bad("mtp layer");
		if ((man.mtp.layer.moe.router_bias != nullptr) != (c.sigmoid && c.bias)) return bad("mtp router bias");
	}
	return true;
}

void test_manifest_gguf_and_mlx()
{
	TempDir td("manifest");
	for (int variant = 0; variant < 4; variant++) {
		SynthCfg c;
		if (variant == 1) {
			c.qlora = 0u;
			c.sigmoid = false;
			c.bias = false;
			c.n_group = 1u;
		} else if (variant == 2) {
			c.use_nope = true;
		} else if (variant == 3) {
			c.first_dense = 0u;
			c.mtp = false;
		}
		for (int fmt = 0; fmt < 2; fmt++) {
			const bool gguf = (fmt == 0);
			const QuantKind qk = gguf ? QuantKind::Q8_0 : QuantKind::Mlx4;
			const SynthModel m = gen_model(c, 300u + static_cast<uint32_t>(variant), qk);
			std::string path;
			if (gguf) {
				path = (td.path / ("m" + std::to_string(variant) + ".gguf")).string();
				CHECK(write_gguf(m, path), "write GGUF");
			} else {
				const fs::path dir = td.path / ("mlx" + std::to_string(variant));
				fs::create_directories(dir);
				write_mlx_dir(m, dir, qk);
				path = dir.string();
			}
			std::unique_ptr<ModelStore> store;
			std::string err;
			CHECK(open_model_store(path, store, &err) == 0, err.c_str());
			ModelConfig cfg;
			CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());
			const std::string what = std::string(gguf ? "GGUF" : "MLX") + " manifest variant " + std::to_string(variant);
			if (!manifest_matches(*store, cfg, c, what.c_str()))
				return;
		}
	}
	std::printf("[PASS] manifest resolves MLA + MoE + MTP from GGUF and MLX (format-agnostic)\n");
}

void test_manifest_errors_and_expert_only()
{
	TempDir td("manifest_err");
	const SynthCfg c;
	const SynthModel m = gen_model(c, 55u, QuantKind::None);
	std::unique_ptr<ModelStore> keep; /* the manifest holds pointers into the store: keep it alive */
	auto resolve = [&](const SynthOpts &o, const std::string &tag, const ExpertSlice &slice,
			   ModelWeightManifest &man) {
		const std::string path = (td.path / (tag + ".gguf")).string();
		write_gguf(m, path, o);
		std::string err;
		if (open_model_store(path, keep, &err) != 0)
			return -999;
		ModelConfig cfg;
		if (keep->parse_model_config(cfg, &err) != 0)
			return -998;
		WeightLoadPlan plan{0u, cfg.n_layers, !slice.experts_only, !slice.experts_only, slice};
		return resolve_model_weights(*keep, cfg, plan, man);
	};
	ModelWeightManifest man;
	SynthOpts o;
	o.drop = "blk.1.attn_kv_b.weight";
	CHECK(resolve(o, "no_kvb", ExpertSlice{}, man) == -ENOENT, "missing kv_b is -ENOENT");
	o = SynthOpts{};
	o.drop = "blk.0.attn_kv_a_norm.weight";
	CHECK(resolve(o, "no_kva_norm", ExpertSlice{}, man) == -ENOENT, "missing kv_a_layernorm is -ENOENT");
	o = SynthOpts{};
	o.wrong_q_b_rows = c.H * c.dq() + 3u;
	CHECK(resolve(o, "bad_qb", ExpertSlice{}, man) == -EINVAL, "q_b with the wrong row count is -EINVAL");

	/* A GGUF without exp_probs_b.bias is a sigmoid router with no correction bias. */
	o = SynthOpts{};
	o.omit_router_bias = true;
	CHECK(resolve(o, "no_bias", ExpertSlice{}, man) == 0, "GGUF without a router bias resolves");
	CHECK(man.layers[1].moe.present && man.layers[1].moe.router_bias == nullptr, "no bias tensor, none resolved");

	/* An HF config that promises noaux_tc but ships no e_score_correction_bias is an error. */
	{
		SynthCfg nb = c;
		nb.bias = false;
		const SynthModel mb = gen_model(nb, 56u, QuantKind::None);
		const JsonValue promised = hf_config_json(c, QuantKind::None);
		const fs::path dir = td.path / "hf_no_bias";
		fs::create_directories(dir);
		write_mlx_dir(mb, dir, QuantKind::None, &promised);
		std::string err;
		CHECK(open_model_store(dir.string(), keep, &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(keep->parse_model_config(cfg, &err) == 0 && cfg.has_router_bias, "config promises a router bias");
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, ExpertSlice{}};
		CHECK(resolve_model_weights(*keep, cfg, plan, man) == -ENOENT,
		      "config promises e_score_correction_bias but the tensor is absent");
	}

	/* Expert-only workers skip the leading dense layer instead of failing on it. */
	ExpertSlice es;
	es.experts_only = true;
	es.exp_start = 0u;
	es.exp_end = 4u;
	CHECK(resolve(SynthOpts{}, "experts_only", es, man) == 0, "experts_only over a dense + MoE model");
	CHECK(man.layers.size() == 2u && !man.layers[0].moe.present && man.layers[1].moe.present,
	      "dense layer has no experts; MoE layer keeps them");
	CHECK(man.layers[1].moe.router == nullptr && man.layers[1].moe.gate_exps != nullptr,
	      "worker holds experts, not the router");
	std::printf("[PASS] manifest errors and expert-only dense layers\n");
}

/* ------------------------------------------------------------------------- */
/* Independent textbook model: double precision, HF-style decompressed MLA   */
/* ------------------------------------------------------------------------- */

constexpr double kPi = 3.14159265358979323846;

double silu_d(double x) { return x / (1.0 + std::exp(-x)); }

double swiglu_d(double gate, double up, double limit)
{
	if (limit > 0.0) {
		gate = std::min(gate, limit);
		up = std::min(std::max(up, -limit), limit);
	}
	return silu_d(gate) * up;
}

/* The cache stores [c_kv | k_pe] as FP16. */
float f16_round(double v)
{
	return f16_to_f32(f32_to_f16(static_cast<float>(v)));
}

DVec o_matvec(const Mat &M, const DVec &x)
{
	DVec y(M.rows, 0.0);
	for (uint32_t r = 0u; r < M.rows; r++) {
		const float *w = M.w.data() + static_cast<size_t>(r) * M.cols;
		double a = 0.0;
		for (uint32_t c = 0u; c < M.cols; c++)
			a += static_cast<double>(w[c]) * x[c];
		y[r] = a;
	}
	return y;
}

DVec o_rmsnorm(const DVec &x, const std::vector<float> &w, double eps)
{
	double ss = 0.0;
	for (double v : x)
		ss += v * v;
	const double inv = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + eps);
	DVec y(x.size());
	for (size_t i = 0u; i < x.size(); i++)
		y[i] = x[i] * inv * static_cast<double>(w[i]);
	return y;
}

/* HF DeepseekV3YarnRotaryEmbedding inverse frequencies, from the YaRN paper's formulas. */
DVec o_inv_freq(const SynthCfg &c)
{
	const uint32_t dim = c.rope_dim();
	DVec f(dim / 2u);
	const double theta = c.rope_theta;
	for (uint32_t i = 0u; i < dim / 2u; i++)
		f[i] = std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(dim));
	if (!(c.yarn_factor > 1.0f) || dim == 0u)
		return f;
	auto corr_dim = [&](double rotations) {
		return static_cast<double>(dim) *
		       std::log(static_cast<double>(c.yarn_orig) / (rotations * 2.0 * kPi)) / (2.0 * std::log(theta));
	};
	const double low = std::max(std::floor(corr_dim(32.0)), 0.0);
	const double high = std::min(std::ceil(corr_dim(1.0)), static_cast<double>(dim) - 1.0);
	const double span = (high == low) ? 0.001 : (high - low);
	for (uint32_t i = 0u; i < dim / 2u; i++) {
		const double ramp = std::min(std::max((static_cast<double>(i) - low) / span, 0.0), 1.0);
		const double extrapolate = 1.0 - ramp;
		f[i] = (f[i] / static_cast<double>(c.yarn_factor)) * (1.0 - extrapolate) + f[i] * extrapolate;
	}
	return f;
}

void o_rope(DVec &v, size_t off, uint32_t dim, uint32_t pos, const DVec &inv, double mag, bool interleave)
{
	for (uint32_t i = 0u; i < dim / 2u; i++) {
		const double ang = static_cast<double>(pos) * inv[i];
		const double cs = std::cos(ang) * mag, sn = std::sin(ang) * mag;
		const size_t i0 = off + (interleave ? 2u * i : i);
		const size_t i1 = off + (interleave ? 2u * i + 1u : i + dim / 2u);
		const double x0 = v[i0], x1 = v[i1];
		v[i0] = x0 * cs - x1 * sn;
		v[i1] = x0 * sn + x1 * cs;
	}
}

/*
 * A whole DeepSeek-MLA model evaluated token by token: materialized per-head keys / values (no
 * absorption), FP16-rounded cached rows, textbook routing, double precision everywhere else.
 */
class Oracle {
public:
	explicit Oracle(const SynthModel &m) : m_(m), c_(m.c), inv_(o_inv_freq(m.c)), cache_(m.c.layers) {}

	uint32_t pos() const { return pos_; }

	/* One trunk token at the next position: post-output-norm hidden and logits. */
	void step(int32_t tok, DVec &hn, DVec &logits)
	{
		DVec h = embed_row(tok);
		for (uint32_t l = 0u; l < c_.layers; l++)
			h = block(m_.layers[l], cache_[l], pos_, h);
		pos_++;
		hn = o_rmsnorm(h, m_.out_norm, c_.rms_eps);
		logits = head(hn);
	}

	/* One embedded-MTP draft step: `tok` is the token after the one `h_in` was computed at. */
	void mtp_step(int32_t tok, const DVec &h_in, DVec &head_in, DVec &logits)
	{
		const DVec e = o_rmsnorm(embed_row(tok), m_.enorm, c_.rms_eps);
		const DVec hh = o_rmsnorm(h_in, m_.hnorm, c_.rms_eps);
		DVec eh(e);
		eh.insert(eh.end(), hh.begin(), hh.end());
		const uint32_t mpos = static_cast<uint32_t>(mtp_cache_.size());
		const DVec h = block(m_.mtp, mtp_cache_, mpos, o_matvec(m_.eh, eh));
		head_in = o_rmsnorm(h, m_.head_norm, c_.rms_eps);
		logits = head(head_in);
	}

private:
	DVec embed_row(int32_t tok) const
	{
		DVec r(c_.D);
		for (uint32_t i = 0u; i < c_.D; i++)
			r[i] = m_.embed.w[static_cast<size_t>(tok) * c_.D + i];
		return r;
	}

	DVec head(const DVec &hn) const { return o_matvec(c_.tied ? m_.embed : m_.lm_head, hn); }

	DVec block(const SynthLayer &L, std::vector<std::vector<float>> &cache, uint32_t pos, DVec h) const
	{
		const DVec a = attention(L, cache, pos, o_rmsnorm(h, L.attn_norm, c_.rms_eps));
		for (size_t i = 0u; i < h.size(); i++)
			h[i] += a[i];
		const DVec f = ffn(L, o_rmsnorm(h, L.ffn_norm, c_.rms_eps));
		for (size_t i = 0u; i < h.size(); i++)
			h[i] += f[i];
		return h;
	}

	DVec attention(const SynthLayer &L, std::vector<std::vector<float>> &cache, uint32_t pos, const DVec &x) const
	{
		const SynthCfg &c = c_;
		const uint32_t H = c.H, nope = c.nope, rope = c.rope_dim(), dq = c.dq(), dv = c.v, kvl = c.kvl;
		const double mag = c.rope_mag();

		DVec q;
		if (c.qlora > 0u)
			q = o_matvec(L.q_b, o_rmsnorm(o_matvec(L.q_a, x), L.q_a_norm, c.rms_eps));
		else
			q = o_matvec(L.q, x);
		for (uint32_t h = 0u; h < H; h++)
			o_rope(q, static_cast<size_t>(h) * dq + nope, rope, pos, inv_, mag, c.interleave);

		const DVec kv = o_matvec(L.kv_a, x);
		const DVec c_kv = o_rmsnorm(DVec(kv.begin(), kv.begin() + kvl), L.kv_a_norm, c.rms_eps);
		DVec k_pe(kv.begin() + kvl, kv.end());
		o_rope(k_pe, 0u, rope, pos, inv_, mag, c.interleave);
		std::vector<float> row(kvl + rope);
		for (uint32_t i = 0u; i < kvl; i++)
			row[i] = f16_round(c_kv[i]);
		for (uint32_t i = 0u; i < rope; i++)
			row[kvl + i] = f16_round(k_pe[i]);
		cache.push_back(row);

		const size_t total = cache.size(); /* positions 0..pos: causal by construction */
		const double scale = static_cast<double>(c.attn_scale());
		DVec cat(static_cast<size_t>(H) * dv, 0.0);
		for (uint32_t h = 0u; h < H; h++) {
			const size_t kvb = static_cast<size_t>(h) * (nope + dv); /* first kv_b row of this head */
			std::vector<DVec> k_nope(total, DVec(nope)), val(total, DVec(dv));
			for (size_t s = 0u; s < total; s++) {
				for (uint32_t i = 0u; i < nope; i++) {
					double a = 0.0;
					for (uint32_t j = 0u; j < kvl; j++)
						a += static_cast<double>(L.kv_b.w[(kvb + i) * kvl + j]) * cache[s][j];
					k_nope[s][i] = a;
				}
				for (uint32_t i = 0u; i < dv; i++) {
					double a = 0.0;
					for (uint32_t j = 0u; j < kvl; j++)
						a += static_cast<double>(L.kv_b.w[(kvb + nope + i) * kvl + j]) * cache[s][j];
					val[s][i] = a;
				}
			}
			DVec sc(total);
			double mx = -1e300;
			for (size_t s = 0u; s < total; s++) {
				double a = 0.0;
				for (uint32_t i = 0u; i < nope; i++)
					a += q[static_cast<size_t>(h) * dq + i] * k_nope[s][i];
				for (uint32_t i = 0u; i < rope; i++)
					a += q[static_cast<size_t>(h) * dq + nope + i] * cache[s][kvl + i];
				sc[s] = a * scale;
				mx = std::max(mx, sc[s]);
			}
			double z = 0.0;
			for (double &v : sc) {
				v = std::exp(v - mx);
				z += v;
			}
			for (uint32_t i = 0u; i < dv; i++) {
				double a = 0.0;
				for (size_t s = 0u; s < total; s++)
					a += sc[s] / z * val[s][i];
				cat[static_cast<size_t>(h) * dv + i] = a;
			}
		}
		return o_matvec(L.o, cat);
	}

	DVec ffn(const SynthLayer &L, const DVec &x) const
	{
		const SynthCfg &c = c_;
		if (!L.moe) { /* dense FFN: plain SwiGLU, never limited */
			DVec g = o_matvec(L.gate, x);
			const DVec u = o_matvec(L.up, x);
			for (size_t i = 0u; i < g.size(); i++)
				g[i] = swiglu_d(g[i], u[i], 0.0);
			return o_matvec(L.down, g);
		}
		const DVec logits = o_matvec(L.router, x);
		const uint32_t G = c.n_group > 1u ? c.n_group : 1u, TG = c.n_group > 1u ? c.topk_group : 1u;
		std::vector<int32_t> ids;
		DVec wts;
		if (c.sigmoid) {
			const std::vector<float> lg(logits.begin(), logits.end());
			std::vector<float> w32;
			textbook_noaux_tc(lg, c.bias ? &L.router_bias : nullptr, c.n_exp, c.top_k, G, TG, c.norm_topk,
					  c.routed_scale, ids, w32);
			wts.assign(w32.begin(), w32.end());
		} else {
			textbook_softmax_route(logits, c.n_exp, c.top_k, G, TG, c.norm_topk, c.routed_scale, ids, wts);
		}
		auto expert = [&](const Mat &gate, const Mat &up, const Mat &down) {
			DVec g = o_matvec(gate, x);
			const DVec u = o_matvec(up, x);
			for (size_t i = 0u; i < g.size(); i++)
				g[i] = swiglu_d(g[i], u[i], static_cast<double>(c.swiglu_limit));
			return o_matvec(down, g);
		};
		DVec out(c.D, 0.0);
		for (uint32_t k = 0u; k < c.top_k; k++) {
			if (ids[k] < 0)
				continue;
			const size_t e = static_cast<size_t>(ids[k]);
			const DVec d = expert(L.exp_gate[e], L.exp_up[e], L.exp_down[e]);
			for (uint32_t i = 0u; i < c.D; i++)
				out[i] += wts[k] * d[i];
		}
		const DVec sh = expert(L.sh_gate, L.sh_up, L.sh_down); /* shared experts: ungated, same activation */
		for (uint32_t i = 0u; i < c.D; i++)
			out[i] += sh[i];
		return out;
	}

	const SynthModel &m_;
	const SynthCfg &c_;
	DVec inv_;
	uint32_t pos_ = 0u;
	std::vector<std::vector<std::vector<float>>> cache_; /* [layer][position] -> [c_kv | k_pe] */
	std::vector<std::vector<float>> mtp_cache_;
};

struct OracleRun {
	std::vector<DVec> hn;
	std::vector<DVec> logits;
};

OracleRun run_oracle(const SynthModel &m, const std::vector<int32_t> &toks)
{
	Oracle o(m);
	OracleRun r;
	for (int32_t t : toks) {
		DVec hn, lg;
		o.step(t, hn, lg);
		r.hn.push_back(std::move(hn));
		r.logits.push_back(std::move(lg));
	}
	return r;
}

std::vector<int32_t> rand_tokens(uint32_t seed, size_t n, uint32_t vocab)
{
	std::mt19937 rng(seed);
	std::uniform_int_distribution<int32_t> u(0, static_cast<int32_t>(vocab) - 1);
	std::vector<int32_t> t(n);
	for (int32_t &x : t)
		x = u(rng);
	return t;
}

/* ------------------------------------------------------------------------- */
/* CpuRefBackend rigs                                                        */
/* ------------------------------------------------------------------------- */

class ScopedSharedBuf {
public:
	ScopedSharedBuf() = default;
	~ScopedSharedBuf()
	{
		if (buf_)
			(void)macrdna_metal_buf_destroy(buf_);
		if (mctx_)
			macrdna_metal_ctx_destroy(mctx_);
	}
	ScopedSharedBuf(const ScopedSharedBuf &) = delete;
	ScopedSharedBuf &operator=(const ScopedSharedBuf &) = delete;

	bool init(size_t min_bytes)
	{
		if (macrdna_metal_ctx_create(&mctx_) != 0 || !mctx_)
			return false;
		const size_t sz = ((std::max<size_t>(min_bytes, MACRDNA_METAL_PAGE_SIZE) + MACRDNA_METAL_PAGE_SIZE - 1u) /
				   MACRDNA_METAL_PAGE_SIZE) * MACRDNA_METAL_PAGE_SIZE;
		void *raw = nullptr;
		if (posix_memalign(&raw, MACRDNA_METAL_PAGE_SIZE, sz) != 0 || !raw)
			return false;
		std::memset(raw, 0, sz);
		auto free_raw = [](void *, void *ptr, size_t) { std::free(ptr); };
		if (macrdna_metal_buf_wrap(mctx_, raw, 0u, sz, MACRDNA_METAL_FLAG_ALLOW_STAGED, free_raw, nullptr,
					  &buf_) != 0 || !buf_) {
			std::free(raw);
			return false;
		}
		return true;
	}
	macrdna_metal_buf_t *buf() const { return buf_; }
	uint8_t *host() const
	{
		struct macrdna_metal_buf_info info{};
		return (buf_ && macrdna_metal_buf_get_info(buf_, &info) == 0) ? static_cast<uint8_t *>(info.cpu_ptr) : nullptr;
	}

private:
	macrdna_metal_ctx_t *mctx_ = nullptr;
	macrdna_metal_buf_t *buf_  = nullptr;
};

struct Rig {
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::unique_ptr<ComputeBackend> be;
};

bool open_rig(const std::string &path, Rig &r, const ExpertSlice &slice = {}, bool embed = true, bool head = true)
{
	std::string err;
	if (open_model_store(path, r.store, &err) != 0 || r.store->parse_model_config(r.cfg, &err) != 0) {
		std::fprintf(stderr, "[FAIL] cannot open '%s': %s\n", path.c_str(), err.c_str());
		g_fails++;
		return false;
	}
	r.be = create_cpu_backend();
	const int rc = r.be->load_model(*r.store, r.cfg, 0u, r.cfg.n_layers, embed, head, slice);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] CpuRefBackend::load_model('%s') -> %d\n", path.c_str(), rc);
		g_fails++;
		return false;
	}
	return true;
}

bool make_rig(const std::string &path, Rig &r, uint32_t max_seq, uint32_t slots, bool load_mtp = false)
{
	ExpertSlice slice;
	slice.load_mtp = load_mtp;
	if (!open_rig(path, r, slice))
		return false;
	const int rc = r.be->alloc_state_slots(max_seq, slots);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] alloc_state_slots(%u, %u) -> %d\n", max_seq, slots, rc);
		g_fails++;
		return false;
	}
	return true;
}

bool forward(Rig &r, uint32_t slot, uint32_t pos, const int32_t *toks, uint32_t n, std::vector<float> &logits)
{
	logits.assign(static_cast<size_t>(n) * r.cfg.vocab_size, 0.0f);
	int rc = r.be->embed_tokens(toks, n);
	if (rc == 0)
		rc = r.be->run_layer_range_slot(0u, r.cfg.n_layers, slot, pos, n);
	if (rc == 0)
		rc = r.be->final_norm_and_lm_head(n, false, logits.data());
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] forward slot %u pos %u n %u -> %d\n", slot, pos, n, rc);
		g_fails++;
		return false;
	}
	return true;
}

bool logits_close(const float *got, const DVec &want, double tol, const std::string &what, uint32_t pos)
{
	double scale = 1.0, worst = 0.0;
	for (double w : want)
		scale = std::max(scale, std::fabs(w));
	for (size_t i = 0u; i < want.size(); i++)
		worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
	if (!(worst <= tol * scale)) {
		std::fprintf(stderr, "[FAIL] %s: position %u logits differ by %.3e (limit %.3e)\n", what.c_str(), pos,
			     worst, tol * scale);
		g_fails++;
		return false;
	}
	return true;
}

bool materialize(const SynthModel &m, bool gguf, QuantKind qk, bool split_kv_b, TempDir &td,
		 const std::string &tag, std::string &path, bool mtp_only = false)
{
	if (gguf) {
		SynthOpts o;
		o.split_kv_b = split_kv_b;
		o.mtp_only   = mtp_only;
		path = (td.path / (tag + ".gguf")).string();
		if (write_gguf(m, path, o))
			return true;
		std::fprintf(stderr, "[FAIL] cannot write synthetic GGUF '%s'\n", tag.c_str());
		g_fails++;
		return false;
	}
	const fs::path dir = td.path / tag;
	fs::create_directories(dir);
	write_mlx_dir(m, dir, qk, nullptr, mtp_only);
	path = dir.string();
	return true;
}

struct E2eVariant {
	const char *name;
	SynthCfg    cfg;
	QuantKind   qk;
	bool        gguf;
	bool        split_kv_b;
	double      tol;
};

std::vector<E2eVariant> e2e_variants()
{
	std::vector<E2eVariant> v;
	{
		SynthCfg c;
		v.push_back({"GGUF F32: LoRA-Q, interleaved RoPE, noaux_tc groups, shared expert, dense layer 0",
			     c, QuantKind::None, true, false, 2e-3});
		v.push_back({"GGUF F32: kv_b shipped as split attn_k_b / attn_v_b", c, QuantKind::None, true, true, 2e-3});
	}
	{
		SynthCfg c;
		c.hf_model_type = "deepseek_v2";
		c.qlora = 0u;
		c.interleave = false;
		c.sigmoid = false;
		c.bias = false;
		c.norm_topk = false;
		c.mtp = false;
		v.push_back({"HF F32 deepseek_v2: direct Q, NeoX RoPE, softmax group-limited routing",
			     c, QuantKind::None, false, false, 2e-3});
	}
	{
		SynthCfg c;
		c.hf_model_type = "kimi_k2";
		c.use_nope = true;
		c.swiglu_limit = 0.45f;
		c.tied = true;
		c.first_dense = 0u;
		c.mtp = false;
		v.push_back({"HF F32 kimi_k2: NoPE, SwiGLU limit, tied embeddings, every layer MoE",
			     c, QuantKind::None, false, false, 2e-3});
	}
	{
		SynthCfg c;
		c.yarn_factor = 4.0f;
		c.yarn_orig = 64u;
		c.yarn_mscale = 0.8f;
		c.yarn_mscale_rope = 1.0f;
		c.mtp = false;
		v.push_back({"HF F32 deepseek_v3: YaRN RoPE (mscale != mscale_all_dim)", c, QuantKind::None, false, false,
			     2e-3});
	}
	{
		SynthCfg c;
		v.push_back({"GGUF Q8_0 weights", c, QuantKind::Q8_0, true, false, 4e-3});
	}
	{
		SynthCfg c;
		c.hf_model_type = "glm4_moe_lite";
		c.n_shared = 2u;
		v.push_back({"MLX 4-bit affine: GLM-4.7-Flash layout, two shared experts", c, QuantKind::Mlx4, false, false,
			     4e-3});
	}
	{
		SynthCfg c;
		c.nope = 32u; /* the 4-bit groups of embed_q run along the nope axis */
		c.presplit_kv_b = true;
		v.push_back({"HF F32 deepseek_v3: mlx-lm pre-split kv_b (3D embed_q / unembed_out)", c, QuantKind::None, false,
			     false, 2e-3});
	}
	{
		SynthCfg c;
		c.hf_model_type = "glm4_moe_lite";
		c.nope = 32u;
		c.presplit_kv_b = true;
		v.push_back({"MLX 4-bit affine: mlx-lm pre-split kv_b (3D quantized embed_q / unembed_out)", c,
			     QuantKind::Mlx4, false, false, 4e-3});
	}
	return v;
}

void test_manifest_mlx_presplit_kv_b()
{
	TempDir td("presplit");
	for (int q = 0; q < 2; q++) {
		SynthCfg c;
		c.nope = 32u;
		c.presplit_kv_b = true;
		const QuantKind qk = (q == 0) ? QuantKind::None : QuantKind::Mlx4;
		const SynthModel m = gen_model(c, 440u + static_cast<uint32_t>(q), qk);
		std::string path;
		if (!materialize(m, false, qk, false, td, "p" + std::to_string(q), path))
			return;
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(path, store, &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());
		ExpertSlice slice;
		slice.load_mtp = true;
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, slice};
		ModelWeightManifest man;
		CHECK(resolve_model_weights(*store, cfg, plan, man) == 0, "pre-split kv_b resolves");
		auto split_ok = [&](const LayerWeightManifest &lw) {
			const MlaAttnWeightManifest &a = lw.mla_attn;
			return a.present && a.split_kv_b && !a.kv_b && a.k_b && a.v_b && a.k_b->ndims == 3u && a.v_b->ndims == 3u &&
			       a.k_b->dims[0] == c.nope && a.k_b->dims[1] == c.kvl && a.k_b->dims[2] == c.H &&
			       a.v_b->dims[0] == c.kvl && a.v_b->dims[1] == c.v && a.v_b->dims[2] == c.H;
		};
		for (const LayerWeightManifest &lw : man.layers)
			CHECK(split_ok(lw), "embed_q / unembed_out resolve as the split per-head k_b / v_b");
		CHECK(man.mtp.present && split_ok(man.mtp.layer), "the MTP layer is pre-split as well");
	}
	std::printf("[PASS] mlx-lm pre-split kv_b (embed_q / unembed_out) resolves as split k_b / v_b (F32 and 4-bit)\n");
}

void test_backend_matches_textbook_oracle()
{
	TempDir td("e2e");
	const std::vector<E2eVariant> variants = e2e_variants();
	for (size_t vi = 0u; vi < variants.size(); vi++) {
		const E2eVariant &V = variants[vi];
		const std::string name = V.name;
		const SynthModel m = gen_model(V.cfg, 5000u + static_cast<uint32_t>(vi), V.qk);
		std::string path;
		if (!materialize(m, V.gguf, V.qk, V.split_kv_b, td, "v" + std::to_string(vi), path))
			return;
		constexpr uint32_t kPrefill = 14u, kDecode = 6u;
		const uint32_t Vn = V.cfg.vocab;
		const std::vector<int32_t> toks = rand_tokens(900u + static_cast<uint32_t>(vi), kPrefill + kDecode, Vn);
		const OracleRun ref = run_oracle(m, toks);
		{
			double lo = 1e9, hi = -1e9;
			for (double x : ref.logits[kPrefill - 1u]) {
				lo = std::min(lo, x);
				hi = std::max(hi, x);
			}
			CHECK(hi - lo > 0.5, "the oracle's logits carry signal (the comparison is not vacuous)");
		}
		std::vector<float> lg;

		/* (a) one-shot prefill (decompressed attention), then single-token decode (absorbed attention) */
		{
			Rig r;
			if (!make_rig(path, r, 64u, 1u) || !forward(r, 0u, 0u, toks.data(), kPrefill, lg))
				return;
			for (uint32_t p = 0u; p < kPrefill; p++)
				if (!logits_close(lg.data() + static_cast<size_t>(p) * Vn, ref.logits[p], V.tol,
						  name + " / prefill", p))
					return;
			for (uint32_t p = kPrefill; p < kPrefill + kDecode; p++) {
				if (!forward(r, 0u, p, &toks[p], 1u, lg) ||
				    !logits_close(lg.data(), ref.logits[p], V.tol, name + " / decode", p))
					return;
			}
		}
		/* (b) chunked prefill 9 + 5: an absorbed chunk over a cache a decompressed chunk filled */
		{
			Rig r;
			if (!make_rig(path, r, 64u, 1u) || !forward(r, 0u, 0u, toks.data(), 9u, lg))
				return;
			for (uint32_t p = 0u; p < 9u; p++)
				if (!logits_close(lg.data() + static_cast<size_t>(p) * Vn, ref.logits[p], V.tol,
						  name + " / chunk 1", p))
					return;
			if (!forward(r, 0u, 9u, &toks[9], 5u, lg))
				return;
			for (uint32_t p = 9u; p < kPrefill; p++)
				if (!logits_close(lg.data() + static_cast<size_t>(p - 9u) * Vn, ref.logits[p], V.tol,
						  name + " / chunk 2", p))
					return;
		}
		/* (c) every token as its own step (absorbed attention throughout) */
		{
			Rig r;
			if (!make_rig(path, r, 64u, 1u))
				return;
			for (uint32_t p = 0u; p < kPrefill + kDecode; p++) {
				if (!forward(r, 0u, p, &toks[p], 1u, lg) ||
				    !logits_close(lg.data(), ref.logits[p], V.tol, name + " / single-token", p))
					return;
			}
		}
	}
	std::printf("[PASS] CpuRefBackend MLA == textbook oracle (%zu checkpoints: prefill / chunked / decode)\n",
		    variants.size());
}

void test_backend_decompressed_equals_absorbed()
{
	TempDir td("dec_abs");
	SynthCfg c;
	c.mtp = false;
	const SynthModel m = gen_model(c, 6100u, QuantKind::None);
	std::string path;
	if (!materialize(m, true, QuantKind::None, false, td, "m", path))
		return;
	constexpr uint32_t n = 12u;
	static_assert(n >= kMlaDecompressMinTokens, "a 12-token call takes the decompressed path");
	const std::vector<int32_t> toks = rand_tokens(61u, n, c.vocab);
	Rig a, b;
	std::vector<float> la, lb(static_cast<size_t>(n) * c.vocab), one;
	if (!make_rig(path, a, 64u, 1u) || !make_rig(path, b, 64u, 1u) || !forward(a, 0u, 0u, toks.data(), n, la))
		return;
	for (uint32_t p = 0u; p < n; p++) {
		if (!forward(b, 0u, p, &toks[p], 1u, one))
			return;
		std::memcpy(lb.data() + static_cast<size_t>(p) * c.vocab, one.data(), c.vocab * sizeof(float));
	}
	const float d = max_abs_diff(la.data(), lb.data(), la.size());
	CHECK(d < 5e-5f, "12-token decompressed prefill and 12 absorbed decode steps agree");
	std::printf("[PASS] backend decompressed prefill == absorbed decode (max |diff| %.2e)\n", static_cast<double>(d));
}

void test_backend_batched_slots_are_isolated()
{
	TempDir td("batch");
	SynthCfg c;
	c.mtp = false;
	const SynthModel m = gen_model(c, 6200u, QuantKind::None);
	std::string path;
	if (!materialize(m, true, QuantKind::None, false, td, "m", path))
		return;
	const uint32_t lens[3] = {6u, 11u, 3u};
	std::vector<int32_t> seq[3];
	OracleRun ref[3];
	Rig r;
	if (!make_rig(path, r, 64u, 3u))
		return;
	std::vector<float> lg;
	for (uint32_t s = 0u; s < 3u; s++) {
		seq[s] = rand_tokens(300u + s, lens[s] + 4u, c.vocab);
		ref[s] = run_oracle(m, seq[s]);
		if (!forward(r, s, 0u, seq[s].data(), lens[s], lg))
			return;
	}
	uint32_t done[3] = {0u, 0u, 0u};
	auto step = [&](const std::vector<uint32_t> &order) {
		std::vector<BatchItem> items;
		std::vector<int32_t> tk;
		for (uint32_t s : order) {
			const uint32_t pos = lens[s] + done[s];
			items.push_back({s, pos});
			tk.push_back(seq[s][pos]);
		}
		const uint32_t n = static_cast<uint32_t>(items.size());
		std::vector<float> out(static_cast<size_t>(n) * c.vocab);
		const int rc = r.be->embed_tokens(tk.data(), n) == 0
				       ? (r.be->run_layer_range_batched(0u, r.cfg.n_layers, items.data(), n) == 0
						  ? r.be->final_norm_and_lm_head(n, false, out.data())
						  : -1)
				       : -1;
		if (rc != 0) {
			std::fprintf(stderr, "[FAIL] batched decode step failed (%d)\n", rc);
			g_fails++;
			return false;
		}
		for (uint32_t i = 0u; i < n; i++) {
			const uint32_t s = order[i];
			if (!logits_close(out.data() + static_cast<size_t>(i) * c.vocab, ref[s].logits[items[i].pos], 2e-3,
					  "batched decode slot " + std::to_string(s), items[i].pos))
				return false;
			done[s]++;
		}
		return true;
	};
	if (!step({0u, 1u, 2u}) || !step({2u, 0u}) || !step({1u, 2u, 0u}) || !step({1u}))
		return;
	std::printf("[PASS] batched decode across slots with distinct positions is isolated\n");
}

void test_backend_snapshot_restore()
{
	TempDir td("snap");
	SynthCfg c;
	c.mtp = false;
	const SynthModel m = gen_model(c, 6300u, QuantKind::None);
	std::string path;
	if (!materialize(m, true, QuantKind::None, false, td, "m", path))
		return;
	constexpr uint32_t N = 14u;
	const std::vector<int32_t> toks = rand_tokens(63u, N + 3u, c.vocab);
	const OracleRun ref = run_oracle(m, toks);

	Rig a;
	std::vector<float> lg0, lg1, lg;
	if (!make_rig(path, a, 64u, 2u) || !forward(a, 0u, 0u, toks.data(), N, lg))
		return;
	StateSnapshot snap;
	CHECK(a.be->capture_state_snapshot_slot(0u, N, 0u, snap) == 0, "capture slot 0");
	CHECK(snap.payload.size() == sizeof(StateSnapshotHeader) + static_cast<size_t>(c.layers) * N * c.row_elems() * 2u,
	      "the snapshot carries the FP16 latent rows only (no V cache)");

	/* Restore into another slot of the same backend. */
	CHECK(a.be->restore_state_snapshot_slot(1u, snap, 0u, 0u) == 0, "restore into slot 1");
	if (!forward(a, 1u, N, &toks[N], 1u, lg1) || !forward(a, 0u, N, &toks[N], 1u, lg0))
		return;
	CHECK(max_abs_diff(lg0.data(), lg1.data(), c.vocab) == 0.0f, "restored slot decodes bit-identically to the original");
	if (!logits_close(lg1.data(), ref.logits[N], 2e-3, "restored slot decode", N))
		return;

	/* Restore into a fresh backend, truncated to the first 8 positions, then re-decode from there. */
	Rig b;
	if (!make_rig(path, b, 64u, 1u))
		return;
	CHECK(b.be->restore_state_snapshot_slot(0u, snap, 8u, 0u) == 0, "truncated restore");
	for (uint32_t p = 8u; p < N + 2u; p++) {
		if (!forward(b, 0u, p, &toks[p], 1u, lg) ||
		    !logits_close(lg.data(), ref.logits[p], 2e-3, "decode after truncated restore", p))
			return;
	}
	std::printf("[PASS] latent-KV state snapshot: capture, cross-slot restore, truncated restore\n");
}

void test_backend_embedded_mtp()
{
	TempDir td("mtp");
	for (int fmt = 0; fmt < 2; fmt++) {
		SynthCfg c; /* mtp = true */
		const bool gguf = (fmt == 0);
		const SynthModel m = gen_model(c, 6400u + static_cast<uint32_t>(fmt), QuantKind::None);
		std::string path;
		if (!materialize(m, gguf, QuantKind::None, false, td, "m" + std::to_string(fmt), path))
			return;
		const std::string what = gguf ? "GGUF MTP" : "HF MTP";
		constexpr uint32_t N = 10u;
		const uint32_t V = c.vocab;
		const std::vector<int32_t> toks = rand_tokens(64u + static_cast<uint32_t>(fmt), N + 2u, V);

		/* Oracle: trunk, then one MTP position per trunk position, then a chained draft step. */
		const OracleRun ref = run_oracle(m, toks);
		Oracle mo(m);
		std::vector<DVec> head_in(N), mtp_logits(N);
		for (uint32_t i = 0u; i < N; i++)
			mo.mtp_step(toks[i + 1u], ref.hn[i], head_in[i], mtp_logits[i]);
		DVec chain_head, chain_logits;
		mo.mtp_step(toks[N + 1u], head_in[N - 1u], chain_head, chain_logits);

		Rig r;
		std::vector<float> lg;
		if (!make_rig(path, r, 64u, 1u, /*load_mtp=*/true) || !forward(r, 0u, 0u, toks.data(), N, lg))
			return;
		CHECK(r.cfg.n_mtp_layers == 1u, "an MTP block is configured");
		ScopedSharedBuf sh;
		CHECK(sh.init(1u << 16), "shared buffer");
		CHECK(r.be->export_mtp_hidden(sh.buf(), 0u, N, true) == 0, "export the trunk hidden for the MTP block");
		std::vector<float> mlg(static_cast<size_t>(N) * V);
		CHECK(r.be->run_mtp_step(&toks[1], 0u, N, sh.buf(), 0u, true, mlg.data()) == 0, "MTP over the prefix");
		for (uint32_t i = 0u; i < N; i++)
			if (!logits_close(mlg.data() + static_cast<size_t>(i) * V, mtp_logits[i], 2e-3, what + " / position", i))
				return;
		std::vector<float> clg(V);
		const int32_t draft = toks[N + 1u];
		CHECK(r.be->run_mtp_step(&draft, N, 1u, nullptr, 0u, true, clg.data()) == 0, "chained MTP draft step");
		if (!logits_close(clg.data(), chain_logits, 2e-3, what + " / chained draft", N))
			return;

		/* Snapshot: the MTP cache travels as latent rows only. */
		StateSnapshot snap;
		CHECK(r.be->capture_state_snapshot_slot(0u, N, N - 1u, snap) == 0, "capture with MTP rows");
		const size_t row_b = static_cast<size_t>(c.row_elems()) * 2u;
		CHECK(snap.payload.size() == sizeof(StateSnapshotHeader) + static_cast<size_t>(c.layers) * N * row_b +
						     static_cast<size_t>(N - 1u) * row_b,
		      "MTP snapshot payload holds one K row per token and no V");
		Rig r2;
		if (!make_rig(path, r2, 64u, 1u, /*load_mtp=*/true))
			return;
		CHECK(r2.be->restore_state_snapshot_slot(0u, snap, 0u, 0u) == 0, "restore MTP snapshot");
		/* Recompute the MTP row of the last trunk position over the restored rows 0..N-2. */
		uint8_t *host = sh.host();
		CHECK(host != nullptr, "shared buffer host pointer");
		std::vector<float> hlast(ref.hn[N - 1u].begin(), ref.hn[N - 1u].end());
		std::memcpy(host, hlast.data(), hlast.size() * sizeof(float));
		std::vector<float> one(V);
		CHECK(r2.be->run_mtp_step(&toks[N], N - 1u, 1u, sh.buf(), 0u, true, one.data()) == 0, "MTP step after restore");
		if (!logits_close(one.data(), mtp_logits[N - 1u], 2e-3, what + " / after restore", N - 1u))
			return;
	}
	std::printf("[PASS] embedded MTP block: prefix, chained draft and snapshot over the latent cache\n");
}

void test_backend_layer_state_transfer()
{
	TempDir td("xfer");
	SynthCfg c;
	c.mtp = false;
	const SynthModel m = gen_model(c, 6500u, QuantKind::None);
	std::string path;
	if (!materialize(m, true, QuantKind::None, false, td, "m", path))
		return;
	constexpr uint32_t N = 12u;
	const std::vector<int32_t> toks = rand_tokens(65u, N + 1u, c.vocab);
	const OracleRun ref = run_oracle(m, toks);

	Rig a, b;
	std::vector<float> lg, la, lb;
	if (!make_rig(path, a, 64u, 1u) || !make_rig(path, b, 64u, 1u) || !forward(a, 0u, 0u, toks.data(), N, lg))
		return;
	ScopedSharedBuf sh;
	CHECK(sh.init(1u << 16), "shared buffer");
	std::vector<size_t> offs;
	size_t off = 0u;
	for (uint32_t l = 0u; l < c.layers; l++) {
		const size_t need = a.be->layer_state_bytes(l, N);
		CHECK(need == static_cast<size_t>(N) * c.row_elems() * 2u, "layer state is the latent rows only");
		CHECK(a.be->export_layer_state(l, 0u, N, sh.buf(), off) == 0, "export layer state");
		offs.push_back(off);
		off += need;
	}
	for (uint32_t l = 0u; l < c.layers; l++)
		CHECK(b.be->import_layer_state(l, 0u, N, sh.buf(), offs[l]) == 0, "import layer state");
	if (!forward(a, 0u, N, &toks[N], 1u, la) || !forward(b, 0u, N, &toks[N], 1u, lb))
		return;
	CHECK(max_abs_diff(la.data(), lb.data(), c.vocab) == 0.0f, "decode over imported layer state is bit-identical");
	if (!logits_close(lb.data(), ref.logits[N], 2e-3, "decode after layer-state import", N))
		return;
	std::printf("[PASS] prefill/decode layer-state export + import of latent rows\n");
}

void test_backend_kv_cache_types()
{
	TempDir td("kvtypes");
	/* A NoPE model caches 32-element rows: a multiple of the Q8_0 block size. */
	SynthCfg nope;
	nope.use_nope = true;
	nope.mtp = false;
	const SynthModel mn = gen_model(nope, 6600u, QuantKind::None);
	std::string pn;
	if (!materialize(mn, true, QuantKind::None, false, td, "nope", pn))
		return;
	KvPoolConfig q8{};
	q8.max_seq_len = 64u;
	q8.max_slots = 1u;
	q8.kv_type_k = KvCacheType::Q8_0;
	q8.kv_type_v = KvCacheType::Q4_0; /* there is no V cache: any valid type is accepted and unused */
	Rig rq, rf;
	if (!open_rig(pn, rq) || !open_rig(pn, rf))
		return;
	CHECK(rq.be->alloc_state_paged(q8) == 0, "Q8_0 latent cache over a 32-element row");
	CHECK(rf.be->alloc_state(64u) == 0, "F16 latent cache");
	const std::vector<int32_t> toks = rand_tokens(66u, 11u, nope.vocab);
	std::vector<float> lq, lf_pre, lf_dec;
	if (!forward(rq, 0u, 0u, toks.data(), 10u, lq) || !forward(rf, 0u, 0u, toks.data(), 10u, lf_pre))
		return;
	const float d = max_abs_diff(lq.data(), lf_pre.data(), lq.size());
	CHECK(d > 1e-6f, "quantizing the cache changes the result");
	CHECK(d < 0.25f, "Q8_0 latent cache stays close to the F16 cache");
	if (!forward(rq, 0u, 10u, &toks[10], 1u, lq) || !forward(rf, 0u, 10u, &toks[10], 1u, lf_dec))
		return;
	CHECK(max_abs_diff(lq.data(), lf_dec.data(), nope.vocab) < 0.25f, "absorbed decode over a Q8_0 cache");

	/* Extended KV formats (BF16, F8_E4M3, TQ4, TQ3) over a 32-element latent row. */
	const struct { KvCacheType t; float tol; const char *name; } ext_cases[] = {
		{KvCacheType::BF16,    0.15f, "BF16 latent cache"},
		{KvCacheType::F8_E4M3, 0.75f, "F8_E4M3 latent cache"},
		{KvCacheType::TQ4,     1.50f, "TQ4 latent cache"},
		{KvCacheType::TQ3,     2.50f, "TQ3 latent cache"},
	};
	for (const auto &ec : ext_cases) {
		KvPoolConfig kc = q8;
		kc.kv_type_k = ec.t;
		kc.kv_type_v = ec.t;
		Rig re;
		if (!open_rig(pn, re))
			return;
		CHECK(re.be->alloc_state_paged(kc) == 0, ec.name);
		std::vector<float> le;
		if (!forward(re, 0u, 0u, toks.data(), 10u, le))
			return;
		CHECK(max_abs_diff(le.data(), lf_pre.data(), le.size()) < ec.tol, ec.name);
		if (!forward(re, 0u, 10u, &toks[10], 1u, le))
			return;
		CHECK(max_abs_diff(le.data(), lf_dec.data(), nope.vocab) < ec.tol, ec.name);
	}
	/* A 40-element row (kv_lora 32 + rope 8) accepts BF16/F8_E4M3 but rejects block-32 Q8_0/TQ4/TQ3. */
	SynthCfg dflt;
	dflt.mtp = false;
	const SynthModel md = gen_model(dflt, 6601u, QuantKind::None);
	std::string pd;
	if (!materialize(md, true, QuantKind::None, false, td, "dflt", pd))
		return;
	Rig rd;
	if (!open_rig(pd, rd))
		return;
	CHECK(rd.be->alloc_state_paged(q8) == -EINVAL, "Q8_0 over a 40-element row is rejected");
	KvPoolConfig tq4_cfg = q8;
	tq4_cfg.kv_type_k = KvCacheType::TQ4;
	CHECK(rd.be->alloc_state_paged(tq4_cfg) == -EINVAL, "TQ4 over a 40-element row is rejected");
	KvPoolConfig fp8_cfg = q8;
	fp8_cfg.kv_type_k = KvCacheType::F8_E4M3;
	CHECK(rd.be->alloc_state_paged(fp8_cfg) == 0, "F8_E4M3 over a 40-element row is accepted");
	std::printf("[PASS] latent KV cache types (F16, Q8_0, BF16, F8_E4M3, TQ4, TQ3) and row-width validation\n");
}

void test_backend_prefix_cache_over_latent_blocks()
{
	TempDir td("prefix");
	SynthCfg c;
	c.mtp = false;
	const SynthModel m = gen_model(c, 6700u, QuantKind::None);
	std::string path;
	if (!materialize(m, true, QuantKind::None, false, td, "m", path))
		return;
	constexpr uint32_t N = 40u; /* two full 16-token blocks plus 8 tokens */
	const std::vector<int32_t> toks = rand_tokens(67u, N, c.vocab);
	const OracleRun ref = run_oracle(m, toks);
	Rig r;
	std::vector<float> lg;
	if (!make_rig(path, r, 128u, 2u) || !forward(r, 0u, 0u, toks.data(), N, lg))
		return;
	CHECK(r.be->kv_pool_stats().used_blocks == 3u, "40 tokens occupy 3 blocks of one latent pool");
	CHECK(r.be->layer_state_bytes(0u, N) == static_cast<size_t>(N) * c.row_elems() * 2u, "backend layer_state_bytes");
	CHECK(r.cfg.layer_state_bytes(0u, N) == r.be->layer_state_bytes(0u, N), "ModelConfig::layer_state_bytes agrees");
	CHECK(r.be->commit_full_kv_blocks(0u, toks.data(), 0u, N) == 0, "seal the full blocks");
	uint32_t matched = 0u;
	CHECK(r.be->match_and_pin_prefix_blocks(1u, toks.data(), N, matched) == 0 && matched == 32u,
	      "slot 1 pins the two sealed blocks");
	/* Continue slot 1 from the shared prefix: attention reads slot 0's latent rows. */
	if (!forward(r, 1u, 32u, &toks[32], 8u, lg))
		return;
	for (uint32_t p = 32u; p < N; p++)
		if (!logits_close(lg.data() + static_cast<size_t>(p - 32u) * c.vocab, ref.logits[p], 2e-3,
				  "continuation over a shared prefix", p))
			return;
	std::printf("[PASS] prefix-cache block sharing over compressed latent blocks\n");
}

void test_backend_expert_split_matches_monolithic()
{
	TempDir td("split");
	SynthCfg c;
	c.mtp = false;
	const SynthModel m = gen_model(c, 6805u, QuantKind::None); /* routes about half of the picks to the worker */
	std::string path;
	if (!materialize(m, true, QuantKind::None, false, td, "m", path))
		return;
	const uint32_t half = c.n_exp / 2u;
	ExpertSlice pri_sl, sec_sl;
	pri_sl.exp_start = 0u;
	pri_sl.exp_end = half;
	sec_sl.exp_start = half;
	sec_sl.exp_end = c.n_exp;
	sec_sl.experts_only = true; /* leading dense layer 0 owns no experts */
	Rig mono, pri, sec;
	if (!open_rig(path, mono) || !open_rig(path, pri, pri_sl) || !open_rig(path, sec, sec_sl, false, false))
		return;
	CHECK(mono.be->alloc_state_slots(64u, 1u) == 0 && pri.be->alloc_state_slots(64u, 1u) == 0 &&
		      sec.be->alloc_state(64u) == 0,
	      "allocate state");
	ScopedSharedBuf sh;
	CHECK(sh.init(1u << 16), "shared buffer");
	const size_t in_off = 0u, route_off = 16384u, out_off = 32768u;

	const std::vector<int32_t> toks = rand_tokens(68u, 12u, c.vocab);
	uint32_t remote_hits = 0u;
	auto split_forward = [&](uint32_t pos, uint32_t n, std::vector<float> &out) {
		out.assign(static_cast<size_t>(n) * c.vocab, 0.0f);
		if (pri.be->embed_tokens(&toks[pos], n) != 0)
			return false;
		for (uint32_t l = 0u; l < pri.cfg.n_layers; l++) {
			uint32_t rem = 0u;
			if (pri.be->run_layer_split_moe_begin_slot(l, 0u, pos, n, sec_sl.exp_start, sec_sl.exp_end, sh.buf(),
								   in_off, route_off, true, &rem) != 0)
				return false;
			if (rem > 0u) {
				remote_hits += rem;
				if (sec.be->run_moe_experts_from_shared(l, n, sh.buf(), in_off, route_off, out_off, true) != 0)
					return false;
			}
			if (pri.be->run_layer_split_moe_local(l, n) != 0 ||
			    pri.be->run_layer_split_moe_finish(l, n, sh.buf(), out_off, rem > 0u, true) != 0)
				return false;
		}
		return pri.be->final_norm_and_lm_head(n, false, out.data()) == 0;
	};
	std::vector<float> lm, ls;
	if (!forward(mono, 0u, 0u, toks.data(), 9u, lm))
		return;
	CHECK(split_forward(0u, 9u, ls), "split prefill");
	CHECK(max_abs_diff(lm.data(), ls.data(), lm.size()) < 1e-4f, "expert-split prefill == monolithic");
	for (uint32_t p = 9u; p < 12u; p++) {
		if (!forward(mono, 0u, p, &toks[p], 1u, lm))
			return;
		CHECK(split_forward(p, 1u, ls), "split decode");
		CHECK(max_abs_diff(lm.data(), ls.data(), lm.size()) < 1e-4f, "expert-split decode == monolithic");
	}
	CHECK(remote_hits >= 8u, "the worker served a substantial share of the routed experts");
	std::printf("[PASS] expert-split MoE (noaux_tc routing, dense layer 0) == monolithic (%u remote expert hits)\n",
		    remote_hits);
}

/* ------------------------------------------------------------------------- */
/* DualGpuEngine over synthetic MLA checkpoints                              */
/* ------------------------------------------------------------------------- */

/* CPU+CPU engine options over `path`: greedy, last logits dumped, FP32 wire, no host prefix cache. */
EngineOptions engine_opts(const std::string &path, ExecMode mode)
{
	EngineOptions o;
	o.mode               = mode;
	o.model_path         = path;
	o.first_gpu          = GpuChoice::Cpu;
	o.second_gpu         = GpuChoice::Cpu;
	o.prefill_gpu        = GpuChoice::Cpu;
	o.decode_gpu         = GpuChoice::Cpu;
	o.target_gpu         = GpuChoice::Cpu;
	o.draft_gpu          = GpuChoice::Cpu;
	o.context_len        = 96u;
	o.max_tokens         = 8u;
	o.prefill_chunk      = 64u;
	o.draft_tokens       = 3u;
	o.temperature        = 0.0f;
	o.dump_logits        = true;
	o.wire_f32           = true;
	o.prefix_cache_slots = 0u;
	return o;
}

bool engine_run(const EngineOptions &o, const std::vector<int32_t> &prompt, RunStats &st, const std::string &what)
{
	DualGpuEngine eng;
	std::string err;
	int rc = eng.init(o, &err);
	if (rc == 0)
		rc = eng.generate(prompt, o.max_tokens, st, nullptr, &err);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] %s: engine returned %d (%s)\n", what.c_str(), rc, err.c_str());
		g_fails++;
		return false;
	}
	return true;
}

/* `got` generated the very tokens of `ref`, and its last logits row is within tol * max(1, max|ref|) of the reference's. */
bool same_generation(const RunStats &got, const RunStats &ref, double tol, const std::string &what)
{
	if (got.generated_ids != ref.generated_ids) {
		std::fprintf(stderr, "[FAIL] %s: greedy tokens differ from the reference\n", what.c_str());
		g_fails++;
		return false;
	}
	if (ref.last_logits.empty() || got.last_logits.size() != ref.last_logits.size()) {
		std::fprintf(stderr, "[FAIL] %s: last logits missing (%zu vs %zu values)\n", what.c_str(),
			     got.last_logits.size(), ref.last_logits.size());
		g_fails++;
		return false;
	}
	double scale = 1.0, worst = 0.0;
	for (size_t i = 0u; i < ref.last_logits.size(); i++) {
		scale = std::max(scale, static_cast<double>(std::fabs(ref.last_logits[i])));
		worst = std::max(worst, static_cast<double>(std::fabs(got.last_logits[i] - ref.last_logits[i])));
	}
	if (!(worst <= tol * scale)) {
		std::fprintf(stderr, "[FAIL] %s: last logits differ by %.3e (limit %.3e)\n", what.c_str(), worst, tol * scale);
		g_fails++;
		return false;
	}
	return true;
}

/*
 * The engine's generation is the textbook oracle's greedy continuation: the oracle, teacher-forced over
 * prompt + generated tokens, picks every generated token with a decisive margin, and its logits at the last
 * generated position match the dumped row.
 */
bool matches_oracle(const SynthModel &m, const std::vector<int32_t> &prompt, const RunStats &st, double tol,
		    const std::string &what)
{
	const size_t P = prompt.size(), T = st.generated_ids.size();
	if (T < 2u || st.last_logits.empty()) {
		std::fprintf(stderr, "[FAIL] %s: too few generated tokens to check the oracle\n", what.c_str());
		g_fails++;
		return false;
	}
	std::vector<int32_t> seq = prompt;
	seq.insert(seq.end(), st.generated_ids.begin(), st.generated_ids.end() - 1);
	const OracleRun ref = run_oracle(m, seq);
	double min_margin = 1e300;
	for (size_t k = 0u; k < T; k++) {
		const DVec &lg = ref.logits[P - 1u + k];
		size_t best = 0u;
		double scale = 1.0, second = -1e300;
		for (size_t i = 0u; i < lg.size(); i++) {
			scale = std::max(scale, std::fabs(lg[i]));
			if (lg[i] > lg[best])
				best = i;
		}
		for (size_t i = 0u; i < lg.size(); i++)
			if (i != best)
				second = std::max(second, lg[i]);
		if (static_cast<int32_t>(best) != st.generated_ids[k]) {
			std::fprintf(stderr, "[FAIL] %s: generated token %zu is %d, the oracle's greedy token is %zu\n",
				     what.c_str(), k, st.generated_ids[k], best);
			g_fails++;
			return false;
		}
		min_margin = std::min(min_margin, (lg[best] - second) / scale);
	}
	if (!(min_margin > 1e-3)) {
		std::fprintf(stderr, "[FAIL] %s: greedy margin %.2e is a near-tie (reseed the synthetic model)\n", what.c_str(),
			     min_margin);
		g_fails++;
		return false;
	}
	return logits_close(st.last_logits.data(), ref.logits[P + T - 2u], tol, what + " / last logits",
			    static_cast<uint32_t>(P + T - 2u));
}

struct EngineModel {
	SynthModel  m;
	std::string path;     /* the full checkpoint */
	std::string mtp_path; /* its standalone MTP slice (empty when the model has no MTP block) */
};

bool make_engine_model(const SynthCfg &c, uint32_t seed, QuantKind qk, bool gguf, TempDir &td, const std::string &tag,
		       EngineModel &em)
{
	em.m = gen_model(c, seed, qk);
	if (!materialize(em.m, gguf, qk, false, td, tag, em.path))
		return false;
	return !c.mtp || materialize(em.m, gguf, qk, false, td, tag + "_mtp", em.mtp_path, /*mtp_only=*/true);
}

struct EngineVariant {
	const char *name;
	SynthCfg    cfg;
	QuantKind   qk;
	bool        gguf;
	double      tol; /* against the oracle, relative to max(1, max |logit|) */
};

std::vector<EngineVariant> engine_variants()
{
	std::vector<EngineVariant> v;
	v.push_back({"GGUF F32: dense layer 0, LoRA-Q, interleaved RoPE, MTP", SynthCfg{}, QuantKind::None, true, 2e-3});
	{
		SynthCfg c;
		c.vocab = 6u; /* few tokens: the MTP drafter often agrees with the target, so accepted drafts get exercised */
		v.push_back({"GGUF F32: 6-token vocabulary, MTP drafts often accepted", c, QuantKind::None, true, 2e-3});
	}
	v.push_back({"GGUF Q8_0 weights, MTP", SynthCfg{}, QuantKind::Q8_0, true, 4e-3});
	{
		SynthCfg c;
		c.hf_model_type = "glm4_moe_lite";
		c.n_shared      = 2u;
		v.push_back({"MLX 4-bit affine: GLM-4.7-Flash layout, two shared experts, MTP", c, QuantKind::Mlx4, false, 4e-3});
	}
	{
		SynthCfg c;
		c.hf_model_type  = "glm4_moe_lite";
		c.nope           = 32u;
		c.presplit_kv_b  = true;
		v.push_back({"MLX 4-bit affine: mlx-lm pre-split kv_b (embed_q / unembed_out), MTP", c, QuantKind::Mlx4, false, 4e-3});
	}
	{
		SynthCfg c;
		c.hf_model_type = "kimi_k2";
		c.use_nope      = true;
		c.swiglu_limit  = 0.45f;
		c.tied          = true;
		c.first_dense   = 0u;
		c.mtp           = false;
		v.push_back({"HF F32 kimi_k2: NoPE, SwiGLU limit, tied embeddings, every layer MoE", c, QuantKind::None, false, 2e-3});
	}
	return v;
}

/* Runs `prompts` through submit_batch_request() / step_batch() on one engine; out[i] is request i's final stats. */
int run_batched(const EngineOptions &opts, const std::vector<std::vector<int32_t>> &prompts, uint32_t max_tokens,
		std::vector<RunStats> &out, std::string *err)
{
	DualGpuEngine eng;
	int rc = eng.init(opts, err);
	if (rc != 0)
		return rc;
	const size_t n = prompts.size();
	out.assign(n, RunStats{});
	std::vector<int> rcs(n, -1);
	size_t done = 0u;
	for (size_t i = 0u; i < n; i++) {
		BatchSubmitItem item{};
		item.req.prompt_ids = prompts[i];
		item.req.max_tokens = max_tokens;
		item.on_done = [&, i](int cb_rc, const RunStats &st, const std::string &cb_err) {
			rcs[i] = cb_rc;
			out[i] = st;
			if (cb_rc != 0 && err)
				*err = cb_err;
			done++;
		};
		rc = eng.submit_batch_request(std::move(item));
		if (rc != 0)
			return rc;
	}
	std::string step_err;
	while (done < n) {
		if (!eng.step_batch(&step_err, false) && done < n) {
			if (err)
				*err = step_err.empty() ? "the batch stalled" : step_err;
			return -EIO;
		}
	}
	for (size_t i = 0u; i < n; i++)
		if (rcs[i] != 0)
			return rcs[i];
	return 0;
}

/* ---- Placement sizing ------------------------------------------------------ */

struct SizingModel {
	std::unique_ptr<ModelStore> store;
	ModelConfig                 cfg;
};

/*
 * Opens a tiny synthetic checkpoint (negligible stored weight bytes) and scales the attention geometry of its
 * config to DeepSeek-V3 class: placement reads weight sizes from the store and every shape from the config.
 */
bool open_sizing_model(const std::string &path, uint32_t n_heads, SizingModel &sm)
{
	std::string err;
	if (open_model_store(path, sm.store, &err) != 0 || sm.store->parse_model_config(sm.cfg, &err) != 0) {
		std::fprintf(stderr, "[FAIL] cannot open '%s': %s\n", path.c_str(), err.c_str());
		g_fails++;
		return false;
	}
	ModelConfig &c         = sm.cfg;
	c.max_seq_len          = 1u << 20;
	c.n_heads              = n_heads;
	c.mla.q_lora_rank      = 1536u;
	c.mla.kv_lora_rank     = 512u;
	c.mla.qk_nope_head_dim = 128u;
	c.mla.qk_rope_head_dim = 64u;
	c.mla.v_head_dim       = 128u;
	c.head_dim             = c.mla.qk_head_dim();
	c.rotary_dim           = c.mla.rope_dim();
	return true;
}

FitPlan mla_fit_plan(const SizingModel &sm, const EngineOptions &o)
{
	ModelFootprint fp;
	inspect_model_footprint_store(*sm.store, sm.cfg, o.kv_type_k, o.kv_type_v, fp,
	                              o.state_format);
	FitRequest req;
	std::string err;
	if (build_engine_fit_request(o, *sm.store, sm.cfg, req, &err) != 0)
		return FitPlan{};
	HardwareProfile hw;
	hw.hip_available = true;
	hw.hip_vram_total_bytes = 32ull * 1024ull * 1024ull * 1024ull;
	hw.hip_vram_free_bytes = hw.hip_vram_total_bytes;
	hw.metal_working_set_bytes = 512ull * 1024ull * 1024ull * 1024ull;
	hw.host_ram_bytes = 512ull * 1024ull * 1024ull * 1024ull;
	return plan_model_fit(fp, hw, req);
}

/* A layer-split placement leaves the R9700 `layers` trunk layers (forward) or tail layers (reverse). */
uint32_t hip_layers_of(const SizingModel &sm, EngineOptions o, bool hip_first)
{
	o.mode       = ExecMode::LayerSplit;
	o.first_gpu  = hip_first ? GpuChoice::Hip : GpuChoice::Metal;
	o.second_gpu = hip_first ? GpuChoice::Metal : GpuChoice::Hip;
	/* Bias ties toward filling the R9700 budget cap so sizing checks measure the VRAM ceiling. */
	o.calibrated.hip_active = true;
	o.calibrated.hip_split_ratio = 0.85f;
	const FitPlan plan = mla_fit_plan(sm, o);
	if (!plan.fits)
		return 0u;
	return hip_first ? plan.split_layer : (sm.cfg.n_layers - plan.split_layer);
}

/* resolve_hip_budget_bytes() charges 90% of the cap. */
constexpr double kHipUsableShare = 0.9;

/* K-plane bytes of one DeepSeek-V3-class layer (576-element latent rows) in the paged pool of `slots` slots of `ctx` tokens. */
uint64_t latent_layer_kv_bytes(KvCacheType k, uint32_t slots, uint32_t ctx)
{
	return KvBlockPool::default_pool_blocks(slots, ctx, 0u) * kKvBlockSize * kv_row_bytes(k, 576u);
}

/* The KV charge per layer is one compressed [c_kv | k_pe] row per token (1152 B in F16), K plane only. */
void sizing_charges_latent_kv_row(const std::string &path)
{
	SizingModel sm;
	if (!open_sizing_model(path, 16u, sm))
		return;
	EngineOptions o;
	o.context_len        = 131072u;
	o.max_batch_size     = 8u;
	o.hip_vram_budget_gb = 19.9f;
	const double budget  = o.hip_vram_budget_gb * 1e9 * kHipUsableShare;
	const double per     = static_cast<double>(latent_layer_kv_bytes(KvCacheType::F16, 8u, 131072u));
	/* 2 GB bounds every byte placement charges besides the KV pool (scratch, embedding, weights, kv_b) */
	const uint32_t lo    = static_cast<uint32_t>(std::floor((budget - 2.0e9) / (per * 1.02)));
	const uint32_t hi    = static_cast<uint32_t>(std::floor(budget / per));
	for (int dir = 0; dir < 2; dir++) {
		const uint32_t got = hip_layers_of(sm, o, dir == 0);
		if (got < lo || got > hi) {
			std::fprintf(stderr, "[FAIL] latent KV placement (%s): %u R9700 layers, expected %u..%u\n",
				     dir == 0 ? "trunk" : "tail", got, lo, hi);
			g_fails++;
			return;
		}
	}
}

/* MLA has no V plane: the V cache type cannot move a placement. */
void sizing_ignores_v_cache_type(const std::string &path)
{
	SizingModel sm;
	if (!open_sizing_model(path, 16u, sm))
		return;
	for (KvCacheType k : {KvCacheType::F16, KvCacheType::Q8_0}) {
		EngineOptions o;
		o.context_len        = 131072u;
		o.max_batch_size     = 8u;
		o.kv_type_k          = k;
		o.hip_vram_budget_gb = static_cast<float>(
			(12.5 * static_cast<double>(latent_layer_kv_bytes(k, 8u, 131072u)) + 5.0e8) / (1e9 * kHipUsableShare));
		for (int dir = 0; dir < 2; dir++) {
			o.kv_type_v        = KvCacheType::F16;
			const uint32_t f16 = hip_layers_of(sm, o, dir == 0);
			o.kv_type_v        = KvCacheType::Q4_0;
			const uint32_t q4  = hip_layers_of(sm, o, dir == 0);
			CHECK(f16 == q4, "--kv-type-v does not change where MLA layers are placed");
			CHECK(f16 > 1u && f16 < sm.cfg.n_layers - 1u, "the budget is tight enough to cut the model");
		}
	}
}

/* The absorbed kv_b (dense FP32 on the R9700) is charged per layer, however small the stored kv_b is. */
void sizing_charges_dense_kv_b(const std::string &path)
{
	SizingModel sm;
	if (!open_sizing_model(path, 128u, sm))
		return;
	EngineOptions o;
	o.context_len        = 512u;
	o.matmul_path        = MatmulPath::Scalar; /* no decompressed-prefill scratch: the dense kv_b dominates */
	o.hip_vram_budget_gb = 1.275f;
	const double budget  = o.hip_vram_budget_gb * 1e9 * kHipUsableShare;
	const double dense   = 128.0 * (128.0 + 128.0) * 512.0 * sizeof(float); /* H * (nope + v) * kv_lora * 4 B */
	const uint32_t lo    = static_cast<uint32_t>(std::floor((budget - 1.5e8) / (dense * 1.02)));
	const uint32_t hi    = static_cast<uint32_t>(std::floor(budget / dense));
	CHECK(lo > 0.35 * sm.cfg.n_layers + 1.0, "the window sits above the unconstrained 35% target");
	for (int dir = 0; dir < 2; dir++) {
		const uint32_t got = hip_layers_of(sm, o, dir == 0);
		if (got < lo || got > hi) {
			std::fprintf(stderr, "[FAIL] dense kv_b placement (%s): %u R9700 layers, expected %u..%u\n",
				     dir == 0 ? "trunk" : "tail", got, lo, hi);
			g_fails++;
			return;
		}
	}
}

/* Expert-split with the R9700 as trunk: latent KV beyond the cap rejects; tight budget pushes experts off; V type ignored. */
void sizing_expert_split_follows_latent_kv(const std::string &path)
{
	SizingModel sm;
	if (!open_sizing_model(path, 16u, sm))
		return;
	auto worker_experts = [&](const EngineOptions &opt) -> uint32_t {
		const FitPlan p = mla_fit_plan(sm, opt);
		if (!p.fits)
			return 0u;
		return static_cast<uint32_t>(
			std::lround(static_cast<double>(p.expert_ratio) * sm.cfg.n_experts));
	};

	EngineOptions o;
	o.mode               = ExecMode::ExpertSplit;
	o.first_gpu          = GpuChoice::Hip;
	o.second_gpu         = GpuChoice::Metal;
	o.calibrated.hip_active = true;
	o.calibrated.hip_split_ratio = 0.65f; /* 1.0 - 0.65 = 0.35 worker target when ample */
	o.context_len        = 65536u;
	o.max_batch_size     = 8u;
	const double tokens  = static_cast<double>(sm.cfg.n_layers) * static_cast<double>(o.max_batch_size) * o.context_len;
	/* Between a K+V charge at head_dim 192 (768 B) and the real latent row (1152 B): trunk KV cannot fit. */
	o.hip_vram_budget_gb = static_cast<float>(0.5 * tokens * (1152.0 + 768.0) / (1e9 * kHipUsableShare));
	CHECK(!mla_fit_plan(sm, o).fits,
	      "latent KV that exceeds trunk budget cannot fit expert-split");
	o.kv_type_v = KvCacheType::Q4_0;
	CHECK(!mla_fit_plan(sm, o).fits,
	      "the V cache type does not make overflowing MLA expert-split fit");

	/* Tight trunk below calibrated 5/8 trunk expert retention forces > 3 experts off HIP and ignores --kv-type-v. */
	o.kv_type_v = KvCacheType::F16;
	ModelFootprint fp;
	inspect_model_footprint_store(*sm.store, sm.cfg, o.kv_type_k, o.kv_type_v, fp,
	                              o.state_format);
	EngineOptions ample = o;
	ample.hip_vram_budget_gb = 28.0f;
	const FitPlan ample_plan = mla_fit_plan(sm, ample);
	CHECK(ample_plan.fits && worker_experts(ample) == 3u, "28 GB keeps 3/8 experts on worker");
	const double tight_usable = static_cast<double>(ample_plan.hip_bytes) -
	                            0.25 * static_cast<double>(fp.routed_expert_bytes);
	o.hip_vram_budget_gb = static_cast<float>(tight_usable / (1e9 * kHipUsableShare));
	const uint32_t tight_f16 = worker_experts(o);
	o.kv_type_v = KvCacheType::Q4_0;
	const uint32_t tight_q4 = worker_experts(o);
	CHECK(tight_f16 > 3u && tight_f16 == tight_q4,
	      "tight latent KV forces extra expert offload and ignores --kv-type-v");

	o.kv_type_v          = KvCacheType::F16;
	o.context_len        = 512u;
	o.max_batch_size     = 1u;
	o.hip_vram_budget_gb = 28.0f;
	CHECK(worker_experts(o) == 3u, "an ample budget keeps calibrated 35% on the worker");
}

void test_engine_placement_sizes_mla()
{
	TempDir td("engine_sizing");
	SynthCfg c;
	c.layers = 24u;
	c.mtp    = false;
	const SynthModel m = gen_model(c, 8100u, QuantKind::None);
	std::string path;
	if (!materialize(m, true, QuantKind::None, false, td, "m", path))
		return;
	const int fails_before = g_fails;
	sizing_charges_latent_kv_row(path);
	sizing_ignores_v_cache_type(path);
	sizing_charges_dense_kv_b(path);
	sizing_expert_split_follows_latent_kv(path);
	if (g_fails == fails_before)
		std::printf("[PASS] placement sizes MLA KV as a K-only latent row and charges the dense absorbed kv_b\n");
}

/* ---- KV cache types ----------------------------------------------------------- */

/* NoPE caches 32-element latent rows (a Q8_0 block) although its head_dim is 16. */
void kv_type_q8_over_nope_latent_row()
{
	TempDir td("engine_kvt_nope");
	SynthCfg nope;
	nope.use_nope = true;
	nope.mtp      = false;
	EngineModel mn;
	if (!make_engine_model(nope, 7400u, QuantKind::None, true, td, "nope", mn))
		return;
	const std::vector<int32_t> prompt = rand_tokens(740u, 12u, nope.vocab);
	EngineOptions o = engine_opts(mn.path, ExecMode::SingleCpu);
	o.max_tokens    = 4u;
	RunStats f16, q8;
	if (!engine_run(o, prompt, f16, "NoPE F16 latent cache"))
		return;
	o.kv_type_k = KvCacheType::Q8_0;
	o.kv_type_v = KvCacheType::Q4_0; /* no V plane: this type is never used */
	if (!engine_run(o, prompt, q8, "NoPE Q8_0 latent cache"))
		return;
	CHECK(q8.generated_ids.size() == f16.generated_ids.size(), "the Q8_0 cache generates as many tokens");
	CHECK(max_abs_diff(q8.last_logits.data(), f16.last_logits.data(), f16.last_logits.size()) < 0.25f,
	      "a Q8_0 latent cache stays close to the F16 one");
}

/* 40-element rows cannot form Q8_0 blocks, and the V type is not constrained by any width at all. */
void kv_type_validation_uses_latent_row()
{
	TempDir td("engine_kvt_dflt");
	SynthCfg dflt;
	dflt.mtp = false;
	EngineModel md;
	if (!make_engine_model(dflt, 7401u, QuantKind::None, true, td, "dflt", md))
		return;
	DualGpuEngine eng;
	std::string err;
	EngineOptions od = engine_opts(md.path, ExecMode::SingleCpu);
	od.kv_type_k = KvCacheType::Q8_0;
	CHECK(eng.init(od, &err) == -EINVAL, "a Q8_0 K cache over a 40-element latent row is rejected");
	od.kv_type_k = KvCacheType::F16;
	od.kv_type_v = KvCacheType::Q8_0;
	CHECK(eng.init(od, &err) == 0, "an MLA cache has no V plane, so --kv-type-v never meets head_dim");
}

void test_engine_kv_types_follow_latent_row()
{
	kv_type_q8_over_nope_latent_row();
	kv_type_validation_uses_latent_row();
	std::printf("[PASS] KV cache types are validated against the latent row, and V is unconstrained\n");
}

/* ---- Execution modes ---------------------------------------------------------- */

void test_engine_modes_match_single_cpu()
{
	TempDir td("engine_modes");
	const std::vector<EngineVariant> variants = engine_variants();
	uint64_t mtp_drafted = 0u, mtp_accepted = 0u;
	for (size_t vi = 0u; vi < variants.size(); vi++) {
		const EngineVariant &V = variants[vi];
		const std::string tag  = V.name;
		EngineModel em;
		if (!make_engine_model(V.cfg, 7000u + static_cast<uint32_t>(vi), V.qk, V.gguf, td, "m" + std::to_string(vi), em))
			return;
		constexpr uint32_t kPrompt = 20u;
		const std::vector<int32_t> prompt = rand_tokens(700u + static_cast<uint32_t>(vi), kPrompt, V.cfg.vocab);
		const EngineOptions single = engine_opts(em.path, ExecMode::SingleCpu);

		RunStats ref;
		if (!engine_run(single, prompt, ref, tag + " / single-cpu"))
			return;
		CHECK(ref.generated_ids.size() == single.max_tokens, "single-cpu generates every requested token");
		if (!matches_oracle(em.m, prompt, ref, V.tol, tag + " / single-cpu"))
			return;

		/* layer-split: an explicit cut, the automatic cut, and the FP16 hidden-state wire */
		for (int variant = 0; variant < 3; variant++) {
			EngineOptions o = single;
			o.mode          = ExecMode::LayerSplit;
			o.split_layer   = (variant == 1) ? 0u : 1u;
			o.wire_f32      = (variant != 2);
			const std::string what = tag + (variant == 0 ? " / layer-split" : variant == 1 ? " / layer-split, auto cut"
											       : " / layer-split, FP16 wire");
			RunStats st;
			if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, o.wire_f32 ? 1e-4 : 5e-3, what))
				return;
			CHECK(st.handoff_count > 0u, "layer-split hands the residual across");
		}

		/* expert-split: 3 of 8 experts on the worker, the automatic ratio, and the FP16 wire */
		for (int variant = 0; variant < 3; variant++) {
			EngineOptions o = single;
			o.mode          = ExecMode::ExpertSplit;
			o.expert_ratio  = (variant == 1) ? 0.0f : 0.375f;
			o.wire_f32      = (variant != 2);
			const std::string what = tag + (variant == 0 ? " / expert-split" : variant == 1 ? " / expert-split, auto ratio"
											       : " / expert-split, FP16 wire");
			RunStats st;
			if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, o.wire_f32 ? 1e-4 : 5e-3, what))
				return;
			CHECK(st.expert_split_count == 3u, "3 of the 8 routed experts live on the worker");
			CHECK(st.expert_split_active_layers > 0u, "the worker serves routed experts");
			if (V.cfg.first_dense > 0u)
				CHECK(st.expert_split_skip_layers > 0u, "the leading dense layers run locally");
		}

		/* prefill-decode: one overlapped pass, then chunked prefill streaming through the ring */
		for (int variant = 0; variant < 2; variant++) {
			EngineOptions o = single;
			o.mode          = ExecMode::PrefillDecode;
			o.prefill_chunk = (variant == 0) ? 64u : 6u;
			const std::string what = tag + (variant == 0 ? " / prefill-decode" : " / prefill-decode, chunked");
			RunStats st;
			if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, 1e-4, what))
				return;
			CHECK(st.state_transfer_bytes ==
				      static_cast<size_t>(V.cfg.layers) * kPrompt * V.cfg.row_elems() * sizeof(uint16_t),
			      "prefill-decode streams one latent K row per token per layer and no V rows");
		}

		/* prefill-accel: partial-layer [0, K) remote prefill + BoundaryHidden handoff to secondary [K, L) */
		for (int variant = 0; variant < 2; variant++) {
			EngineOptions o = single;
			o.mode = ExecMode::PrefillAccel;
			o.split_layer = 1u;
			o.wire_f32 = (variant == 1);
			o.prefill_chunk = (variant == 0) ? 64u : 6u;
			const std::string what =
				tag + (variant == 0 ? " / prefill-accel"
			                            : " / prefill-accel, chunked+f32");
			RunStats st;
			if (!engine_run(o, prompt, st, what) ||
			    !same_generation(st, ref, 2e-3, what))
				return;
			CHECK(st.state_transfer_bytes > 0u,
			      "prefill-accel streams [0, K) state and boundary hidden");
		}

		/* native MTP speculation: embedded block, standalone MTP checkpoint, chunk-by-chunk MTP prefill */
		if (V.cfg.mtp) {
			for (int variant = 0; variant < 3; variant++) {
				EngineOptions o = single;
				o.mode          = ExecMode::Speculative;
				o.draft_mode    = DraftMode::Mtp;
				if (variant == 1)
					o.mtp_model_path = em.mtp_path;
				if (variant == 2)
					o.prefill_chunk = 7u;
				const std::string what = tag + (variant == 0 ? " / native MTP" : variant == 1
											 ? " / native MTP, standalone checkpoint"
											 : " / native MTP, chunked prefill");
				RunStats st;
				if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, 1e-4, what))
					return;
				CHECK(st.spec_zero_replay, "an attention-only target speculates without replay");
				CHECK(st.spec_rounds > 0u && st.spec_drafted > 0u, "the MTP block drafted tokens");
				mtp_drafted += st.spec_drafted;
				mtp_accepted += st.spec_accepted;
			}
		}
	}
	if (!(mtp_accepted > 0u && mtp_accepted < mtp_drafted)) {
		std::fprintf(stderr,
			     "[FAIL] the MTP runs must accept some drafts and reject others (verification, KV refresh and rollback), "
			     "got %llu of %llu\n",
			     static_cast<unsigned long long>(mtp_accepted), static_cast<unsigned long long>(mtp_drafted));
		g_fails++;
		return;
	}
	std::printf("[PASS] DualGpuEngine MLA CPU+CPU: layer-split / expert-split / prefill-decode / native MTP == single-cpu "
		    "(%zu checkpoints; MTP accepted %llu of %llu drafts)\n",
		    variants.size(), static_cast<unsigned long long>(mtp_accepted), static_cast<unsigned long long>(mtp_drafted));
}

/* ---- Embeddings ---------------------------------------------------------------- */

/* The oracle's per-token final hidden states pooled the way embed_sequence() pools them, optionally scaled to unit length. */
DVec pooled_oracle_hidden(const OracleRun &ref, EmbedPoolMode pool, bool l2)
{
	DVec v = ref.hn.back();
	if (pool == EmbedPoolMode::Mean) {
		v.assign(v.size(), 0.0);
		for (const DVec &h : ref.hn)
			for (size_t j = 0u; j < h.size(); j++)
				v[j] += h[j] / static_cast<double>(ref.hn.size());
	}
	if (l2) {
		double norm_sq = 0.0;
		for (double x : v)
			norm_sq += x * x;
		for (double &x : v)
			x /= std::sqrt(norm_sq);
	}
	return v;
}

/*
 * Every pooling mode of embed_sequence() on a fresh engine matches the oracle, and the engine still generates the
 * reference tokens afterwards (the embedding released slot 0's latent blocks).
 */
bool embeddings_match_oracle(const EngineOptions &o, const std::vector<int32_t> &prompt, const OracleRun &ref,
			     const RunStats &want_gen, double tol, const std::string &what)
{
	DualGpuEngine eng;
	std::string err;
	int rc = eng.init(o, &err);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] %s: init returned %d (%s)\n", what.c_str(), rc, err.c_str());
		g_fails++;
		return false;
	}
	static const struct {
		EmbedPoolMode pool;
		bool          l2;
		const char   *name;
	} kPools[] = {{EmbedPoolMode::Mean, false, "mean"},
		      {EmbedPoolMode::LastToken, false, "last token"},
		      {EmbedPoolMode::Mean, true, "mean, unit length"}};
	for (const auto &p : kPools) {
		std::vector<float> got;
		rc = eng.embed_sequence(prompt, p.pool, p.l2, got, &err);
		if (rc != 0) {
			std::fprintf(stderr, "[FAIL] %s / %s embedding: returned %d (%s)\n", what.c_str(), p.name, rc,
				     err.c_str());
			g_fails++;
			return false;
		}
		const DVec want = pooled_oracle_hidden(ref, p.pool, p.l2);
		double scale = 1.0, worst = 0.0;
		for (double w : want)
			scale = std::max(scale, std::fabs(w));
		if (got.size() != want.size()) {
			std::fprintf(stderr, "[FAIL] %s / %s embedding: %zu values, expected %zu\n", what.c_str(), p.name,
				     got.size(), want.size());
			g_fails++;
			return false;
		}
		for (size_t j = 0u; j < want.size(); j++)
			worst = std::max(worst, std::fabs(static_cast<double>(got[j]) - want[j]));
		if (!(worst <= tol * scale)) {
			std::fprintf(stderr, "[FAIL] %s / %s embedding differs from the oracle by %.3e (limit %.3e)\n",
				     what.c_str(), p.name, worst, tol * scale);
			g_fails++;
			return false;
		}
	}
	RunStats st;
	rc = eng.generate(prompt, o.max_tokens, st, nullptr, &err);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] %s: generating after the embeddings returned %d (%s)\n", what.c_str(), rc,
			     err.c_str());
		g_fails++;
		return false;
	}
	return same_generation(st, want_gen, 1e-4, what + " / generation after the embeddings");
}

void test_engine_embeddings_match_oracle()
{
	TempDir td("engine_embed");
	SynthCfg c;
	EngineModel em;
	if (!make_engine_model(c, 7500u, QuantKind::None, true, td, "m", em))
		return;
	const std::vector<int32_t> prompt = rand_tokens(750u, 22u, c.vocab);
	const OracleRun ref = run_oracle(em.m, prompt);
	const EngineOptions single = engine_opts(em.path, ExecMode::SingleCpu);
	RunStats want_gen;
	if (!engine_run(single, prompt, want_gen, "single-cpu reference generation"))
		return;

	struct Case {
		const char *name;
		ExecMode    mode;
		uint32_t    chunk;
	};
	const Case cases[] = {{"single-cpu", ExecMode::SingleCpu, 64u},
	                      {"single-cpu, chunked prefill", ExecMode::SingleCpu, 6u},
	                      {"layer-split", ExecMode::LayerSplit, 64u},
	                      {"layer-split, chunked prefill", ExecMode::LayerSplit, 6u},
	                      {"expert-split", ExecMode::ExpertSplit, 64u},
	                      {"prefill-decode", ExecMode::PrefillDecode, 64u},
	                      {"prefill-accel", ExecMode::PrefillAccel, 64u},
	                      {"native MTP target", ExecMode::Speculative, 64u}};
	for (const Case &k : cases) {
		EngineOptions o = single;
		o.mode          = k.mode;
		o.prefill_chunk = k.chunk;
		o.split_layer   = 1u;
		o.expert_ratio  = 0.375f;
		if (k.mode == ExecMode::Speculative)
			o.draft_mode = DraftMode::Mtp;
		if (!embeddings_match_oracle(o, prompt, ref, want_gen, 2e-3, k.name))
			return;
	}
	std::printf("[PASS] embedding pooling over MLA == oracle (single-cpu / layer-split / expert-split / prefill-decode / "
		    "MTP target)\n");
}

/* ---- Batched decode ------------------------------------------------------------ */

void test_engine_batched_slots_match_single_slot()
{
	TempDir td("engine_batch");
	SynthCfg c;
	EngineModel em;
	if (!make_engine_model(c, 7300u, QuantKind::None, true, td, "m", em))
		return;
	const uint32_t lens[4] = {6u, 21u, 3u, 35u};
	std::vector<std::vector<int32_t>> prompts;
	for (uint32_t i = 0u; i < 4u; i++)
		prompts.push_back(rand_tokens(730u + i, lens[i], c.vocab));
	constexpr uint32_t kTokens = 6u;

	EngineOptions one = engine_opts(em.path, ExecMode::SingleCpu);
	one.max_tokens    = kTokens;
	one.prefill_chunk = 4u; /* chunked prefill interleaves with the other slots' decode steps */
	std::vector<RunStats> ref(prompts.size());
	for (size_t i = 0u; i < prompts.size(); i++)
		if (!engine_run(one, prompts[i], ref[i], "single-slot reference " + std::to_string(i)))
			return;

	for (int mode = 0; mode < 4; mode++) {
		EngineOptions o  = one;
		o.max_batch_size = 4u;
		const char *name = "single-cpu";
		if (mode == 1) {
			o.mode        = ExecMode::LayerSplit;
			o.split_layer = 1u;
			name          = "layer-split";
		} else if (mode == 2) {
			o.mode         = ExecMode::ExpertSplit;
			o.expert_ratio = 0.375f;
			name           = "expert-split";
		} else if (mode == 3) {
			o.mode       = ExecMode::Speculative; /* four requests at once decode batched on the target */
			o.draft_mode = DraftMode::Mtp;
			name         = "native MTP target";
		}
		std::vector<RunStats> st;
		std::string err;
		const int rc = run_batched(o, prompts, kTokens, st, &err);
		if (rc != 0) {
			std::fprintf(stderr, "[FAIL] batched %s: engine returned %d (%s)\n", name, rc, err.c_str());
			g_fails++;
			return;
		}
		for (size_t i = 0u; i < prompts.size(); i++)
			if (!same_generation(st[i], ref[i], 1e-4, std::string("batched ") + name + " slot " + std::to_string(i)))
				return;
	}
	std::printf("[PASS] batched decode over 4 slots (single-cpu / layer-split / expert-split / MTP target) == single-slot\n");
}

/* ---- Prefix sharing --------------------------------------------------------------- */

void test_engine_prefix_sharing_over_latent_blocks()
{
	TempDir td("engine_prefix");
	SynthCfg c;
	c.mtp = false;
	EngineModel em;
	if (!make_engine_model(c, 7500u, QuantKind::None, true, td, "m", em))
		return;
	/* B shares A's first 33 tokens: two full 16-token latent blocks plus one more token. */
	const std::vector<int32_t> a = rand_tokens(750u, 40u, c.vocab);
	std::vector<int32_t> b(a.begin(), a.begin() + 33u);
	const std::vector<int32_t> tail = rand_tokens(751u, 7u, c.vocab);
	b.insert(b.end(), tail.begin(), tail.end());

	EngineOptions o  = engine_opts(em.path, ExecMode::SingleCpu);
	o.max_tokens     = 6u;
	o.max_batch_size = 2u;
	RunStats ref_a, ref_b;
	if (!engine_run(o, a, ref_a, "cold A") || !engine_run(o, b, ref_b, "cold B"))
		return;

	/* sequentially: B pins A's sealed (now warm) blocks, no host cache involved */
	{
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, "init");
		RunStats sa, sb;
		CHECK(eng.generate(a, o.max_tokens, sa, nullptr, &err) == 0, "generate A");
		CHECK(!sa.prefix_cache_hit, "the first request finds nothing to share");
		CHECK(eng.generate(b, o.max_tokens, sb, nullptr, &err) == 0, "generate B");
		CHECK(sb.prefix_cache_hit && sb.cached_prompt_tokens == 32u && sb.prefill_tokens_computed == 8u,
		      "B reuses the two sealed latent blocks and prefills only the other 8 tokens");
		CHECK(eng.kv_pool_stats().pool.shared_block_hits >= 2u, "the pool counted two shared blocks");
		if (!same_generation(sa, ref_a, 1e-4, "A") || !same_generation(sb, ref_b, 1e-4, "B over shared blocks"))
			return;
	}

	/* concurrently: B joins while A decodes and shares A's live (active) blocks */
	{
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, "init");
		RunStats st[2];
		int rcs[2] = {-1, -1};
		size_t done = 0u;
		auto submit = [&](size_t i, const std::vector<int32_t> &p) {
			BatchSubmitItem item{};
			item.req.prompt_ids = p;
			item.req.max_tokens = o.max_tokens;
			item.on_done = [&, i](int rc, const RunStats &s, const std::string &) {
				rcs[i] = rc;
				st[i]  = s;
				done++;
			};
			return eng.submit_batch_request(std::move(item));
		};
		CHECK(submit(0u, a) == 0, "submit A");
		std::string step_err;
		while (eng.batch_status().decoding_slots == 0u && done == 0u)
			CHECK(eng.step_batch(&step_err, false), "A reaches decode");
		CHECK(submit(1u, b) == 0, "submit B");
		while (done < 2u)
			CHECK(eng.step_batch(&step_err, false) || done == 2u, "the batch drains");
		CHECK(rcs[0] == 0 && rcs[1] == 0, "both requests complete");
		CHECK(st[1].prefix_cache_hit && st[1].cached_prompt_tokens == 32u, "B pins A's active blocks");
		if (!same_generation(st[0], ref_a, 1e-4, "A (shared)") || !same_generation(st[1], ref_b, 1e-4, "B (sharing A live)"))
			return;
	}
	std::printf("[PASS] CoW prefix sharing over compressed latent blocks (warm and live), engine level\n");
}

/* ---- Host-RAM snapshots through native MTP ---------------------------------------- */

void test_engine_mtp_snapshot_prefix_cache()
{
	TempDir td("engine_mtpcache");
	SynthCfg c; /* MTP block present */
	EngineModel em;
	if (!make_engine_model(c, 7600u, QuantKind::None, true, td, "m", em))
		return;
	const std::vector<int32_t> a = rand_tokens(760u, 20u, c.vocab);

	EngineOptions o        = engine_opts(em.path, ExecMode::Speculative);
	o.draft_mode           = DraftMode::Mtp;
	o.max_tokens           = 7u;
	o.prefix_cache_slots   = 4u;
	o.prefix_cache_mb      = 64u;
	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(o, &err) == 0, "init");
	RunStats sa;
	CHECK(eng.generate(a, o.max_tokens, sa, nullptr, &err) == 0, "generate A");
	CHECK(sa.spec_rounds > 0u, "A decoded speculatively");
	CHECK(eng.prefix_cache_stats().entries >= 1u, "the finished request left a snapshot behind");

	/* A's snapshot covers its prompt and every generated token but the last; B continues that exact history. */
	std::vector<int32_t> b = a;
	b.insert(b.end(), sa.generated_ids.begin(), sa.generated_ids.end());
	const std::vector<int32_t> tail = rand_tokens(761u, 4u, c.vocab);
	b.insert(b.end(), tail.begin(), tail.end());
	RunStats sb;
	CHECK(eng.generate(b, 6u, sb, nullptr, &err) == 0, "generate B");
	CHECK(sb.prefix_cache_hit && sb.cached_prompt_tokens == a.size() + sa.generated_ids.size() - 1u,
	      "B restores the latent KV, the MTP cache and the boundary hidden state of A's snapshot");
	CHECK(eng.prefix_cache_stats().hits >= 1u, "the host snapshot cache counted the hit");

	EngineOptions cold = o;
	cold.prefix_cache_slots = 0u;
	cold.max_tokens         = 6u;
	RunStats ref_b;
	if (!engine_run(cold, b, ref_b, "cold B") || !same_generation(sb, ref_b, 1e-4, "B restored from a snapshot"))
		return;
	std::printf("[PASS] host snapshot of a native-MTP request restores the compressed KV and MTP cache\n");
}

} /* namespace */

int main()
{
	test_compressed_row_sizing();
	test_gguf_meta_layouts();
	test_gguf_config_end_to_end();
	test_hf_config_end_to_end();
	test_hf_config_rejections();
	test_manifest_gguf_and_mlx();
	test_manifest_errors_and_expert_only();
	test_gating_function_resolution();
	test_manifest_mlx_presplit_kv_b();
	test_backend_matches_textbook_oracle();
	test_backend_decompressed_equals_absorbed();
	test_backend_batched_slots_are_isolated();
	test_backend_snapshot_restore();
	test_backend_embedded_mtp();
	test_backend_layer_state_transfer();
	test_backend_kv_cache_types();
	test_backend_prefix_cache_over_latent_blocks();
	test_backend_expert_split_matches_monolithic();
	test_engine_placement_sizes_mla();
	test_engine_kv_types_follow_latent_row();
	test_engine_modes_match_single_cpu();
	test_engine_batched_slots_match_single_slot();
	test_engine_embeddings_match_oracle();
	test_engine_prefix_sharing_over_latent_blocks();
	test_engine_mtp_snapshot_prefix_cache();
	test_yarn_scale_and_frequencies();
	test_rope_rotation();
	test_route_noaux_tc_worked_example();
	test_route_noaux_tc_random_vs_textbook();
	test_route_noaux_tc_unfillable_slots();
	test_route_softmax_group_limited();
	test_swiglu_limit();
	test_absorbed_matches_decompressed();
	test_attention_is_causal();
	test_latent_row_and_q_rope_helpers();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_mla: %d FAILED\n", g_fails);
		return 1;
	}
	std::printf("test_engine_mla: ALL PASSED\n");
	return 0;
}
