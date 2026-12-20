/*
 * Cinder: tests/test_engine_glm5.cpp
 *
 * Offline CPU suite for GLM-5.3-Flash (ArchKind::Glm5Next):
 *   - generalized mHC: Sinkhorn mixing, stream collapse and expansion,
 *   - Kimi Delta Attention: decay gate, causal convolution, the step recurrence
 *     and its chunked (C = 32) WY-form prefill equivalent,
 *   - DeepSeek Sparse Attention: key pooling, block scoring, top-k selection
 *     with tail retention, and absorbed MLA over a selected key set,
 *   - HF / MLX config parsing, manifest wiring and layer-kind assignment,
 *   - synthetic MLX checkpoints executed on CpuRefBackend against an
 *     independent double-precision textbook model.
 */
#include "backend.h"
#include "ggml_dequant.h"
#include "glm5_model.h"
#include "json.h"
#include "mla_model.h"
#include "model_config.h"
#include "model_store.h"
#include "model_weight_manifest.h"
#include "safetensors_hf.h"
#include "scheduler.h"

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

double sigmoid_d(double x)
{
	return 1.0 / (1.0 + std::exp(-x));
}

double silu_d(double x)
{
	return x * sigmoid_d(x);
}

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
/* Generalized mHC                                                           */
/* ------------------------------------------------------------------------- */

/* Textbook Sinkhorn-Knopp in double: row softmax + eps, column normalization, then (iters - 1) row / column rounds. */
std::vector<double> sinkhorn_oracle(const std::vector<double> &logits, uint32_t hc, uint32_t iters, double eps)
{
	std::vector<double> m(static_cast<size_t>(hc) * hc);
	for (uint32_t i = 0; i < hc; i++) {
		double mx = -1e300;
		for (uint32_t j = 0; j < hc; j++)
			mx = std::max(mx, logits[i * hc + j]);
		double z = 0.0;
		for (uint32_t j = 0; j < hc; j++)
			z += std::exp(logits[i * hc + j] - mx);
		for (uint32_t j = 0; j < hc; j++)
			m[i * hc + j] = std::exp(logits[i * hc + j] - mx) / z + eps;
	}
	auto columns = [&]() {
		for (uint32_t j = 0; j < hc; j++) {
			double cs = 0.0;
			for (uint32_t i = 0; i < hc; i++)
				cs += m[i * hc + j];
			for (uint32_t i = 0; i < hc; i++)
				m[i * hc + j] /= cs + eps;
		}
	};
	auto rows = [&]() {
		for (uint32_t i = 0; i < hc; i++) {
			double rs = 0.0;
			for (uint32_t j = 0; j < hc; j++)
				rs += m[i * hc + j];
			for (uint32_t j = 0; j < hc; j++)
				m[i * hc + j] /= rs + eps;
		}
	};
	if (iters == 0u)
		return m;
	columns();
	for (uint32_t it = 1; it < iters; it++) {
		rows();
		columns();
	}
	return m;
}

void test_sinkhorn_worked_examples()
{
	const float ln3 = static_cast<float>(std::log(3.0));
	const float ln9 = static_cast<float>(std::log(9.0));
	float comb[4];

	/* Row softmax of [[0, ln3], [ln3, 0]] = [[1/4, 3/4], [3/4, 1/4]] is already doubly stochastic. */
	const float sym[4] = {0.0f, ln3, ln3, 0.0f};
	glm5_sinkhorn_cpu(sym, 2u, 20u, 1e-6f, comb);
	CHECK_NEAR(comb[0], 0.25, 1e-5, "symmetric example [0][0]");
	CHECK_NEAR(comb[1], 0.75, 1e-5, "symmetric example [0][1]");
	CHECK_NEAR(comb[2], 0.75, 1e-5, "symmetric example [1][0]");
	CHECK_NEAR(comb[3], 0.25, 1e-5, "symmetric example [1][1]");

	/*
	 * exp(logits) = [[1, 1], [1, 9]]. Row softmax: [[.5, .5], [.1, .9]]; the first column pass divides
	 * column sums .6 / 1.4 out: [[.83333, .35714], [.16667, .64286]]. The first two rounds are checked
	 * against hand-computed values, the limit is the doubly stochastic matrix with cross-ratio 9.
	 */
	const float skew[4] = {0.0f, 0.0f, 0.0f, ln9};
	glm5_sinkhorn_cpu(skew, 2u, 1u, 1e-6f, comb);
	CHECK_NEAR(comb[0], 0.8333308, 2e-6, "one iteration [0][0]");
	CHECK_NEAR(comb[1], 0.3571428, 2e-6, "one iteration [0][1]");
	CHECK_NEAR(comb[2], 0.1666675, 2e-6, "one iteration [1][0]");
	CHECK_NEAR(comb[3], 0.6428565, 2e-6, "one iteration [1][1]");
	glm5_sinkhorn_cpu(skew, 2u, 2u, 1e-6f, comb);
	CHECK_NEAR(comb[0], 0.7727255, 2e-6, "two iterations [0][0]");
	CHECK_NEAR(comb[1], 0.2741940, 2e-6, "two iterations [0][1]");
	CHECK_NEAR(comb[2], 0.2272734, 2e-6, "two iterations [1][0]");
	CHECK_NEAR(comb[3], 0.7258051, 2e-6, "two iterations [1][1]");
	glm5_sinkhorn_cpu(skew, 2u, 20u, 1e-6f, comb);
	CHECK_NEAR(comb[0], 0.75, 1e-4, "converged [0][0]");
	CHECK_NEAR(comb[1], 0.25, 1e-4, "converged [0][1]");
	CHECK_NEAR(comb[2], 0.25, 1e-4, "converged [1][0]");
	CHECK_NEAR(comb[3], 0.75, 1e-4, "converged [1][1]");

	/* iters == 0 is just the (eps-shifted) row softmax. */
	glm5_sinkhorn_cpu(skew, 2u, 0u, 1e-6f, comb);
	CHECK_NEAR(comb[0], 0.5, 2e-6, "zero iterations keep the row softmax [0][0]");
	CHECK_NEAR(comb[3], 0.9, 2e-6, "zero iterations keep the row softmax [1][1]");
	std::printf("[PASS] Sinkhorn worked examples (1, 2 and 20 iterations)\n");
}

void test_sinkhorn_is_doubly_stochastic()
{
	std::mt19937 rng(41u);
	for (uint32_t trial = 0; trial < 12u; trial++) {
		const uint32_t hc = (trial % 3u == 0u) ? 2u : (trial % 3u == 1u) ? 4u : 3u;
		std::vector<float> logits = rand_vec(rng, static_cast<size_t>(hc) * hc, 2.0f);
		std::vector<float> comb(static_cast<size_t>(hc) * hc);
		glm5_sinkhorn_cpu(logits.data(), hc, 20u, 1e-6f, comb.data());
		for (uint32_t i = 0; i < hc; i++) {
			double rs = 0.0, cs = 0.0;
			for (uint32_t j = 0; j < hc; j++) {
				rs += comb[i * hc + j];
				cs += comb[j * hc + i];
				CHECK(comb[i * hc + j] > 0.0f, "comb entries are positive");
			}
			CHECK_NEAR(rs, 1.0, 1e-5, "row sums are 1");
			CHECK_NEAR(cs, 1.0, 1e-5, "column sums are 1");
		}
		std::vector<double> want = sinkhorn_oracle(std::vector<double>(logits.begin(), logits.end()), hc, 20u, 1e-6);
		for (size_t i = 0; i < comb.size(); i++)
			CHECK_NEAR(comb[i], want[i], 2e-6, "Sinkhorn matches the textbook iteration");
	}
	std::printf("[PASS] Sinkhorn output is doubly stochastic and matches the textbook iteration\n");
}

void test_mhc_mix_matches_textbook()
{
	std::mt19937 rng(7u);
	const uint32_t hc = 4u, dim = 12u;
	Glm5MhcParams p;
	p.hc = hc;
	p.dim = dim;
	p.sinkhorn_iters = 20u;
	p.eps = 1e-6f;
	p.rms_eps = 1e-5f;
	const uint32_t rows = (2u + hc) * hc;
	for (uint32_t trial = 0; trial < 4u; trial++) {
		std::vector<float> x = rand_vec(rng, static_cast<size_t>(hc) * dim, 1.5f);
		std::vector<float> fn = rand_vec(rng, static_cast<size_t>(rows) * hc * dim, 0.5f);
		std::vector<float> base = rand_vec(rng, rows, 1.0f);
		std::vector<float> scale = rand_vec(rng, 3u, 1.5f);
		float pre[4], post[4], comb[16];
		glm5_mhc_mix_cpu(x.data(), fn.data(), base.data(), scale.data(), p, pre, post, comb);

		double ss = 0.0;
		for (float v : x)
			ss += static_cast<double>(v) * v;
		const double inv_rms = 1.0 / std::sqrt(ss / (hc * dim) + 1e-5);
		std::vector<double> mix(rows);
		for (uint32_t m = 0; m < rows; m++) {
			double acc = 0.0;
			for (uint32_t f = 0; f < hc * dim; f++)
				acc += static_cast<double>(fn[static_cast<size_t>(m) * hc * dim + f]) * x[f];
			mix[m] = acc * inv_rms;
		}
		std::vector<double> logits(hc * hc);
		for (uint32_t s = 0; s < hc; s++) {
			CHECK_NEAR(pre[s], sigmoid_d(mix[s] * scale[0] + base[s]) + 1e-6, 2e-6, "pre gate");
			CHECK_NEAR(post[s], 2.0 * sigmoid_d(mix[hc + s] * scale[1] + base[hc + s]), 2e-6, "post gate");
		}
		for (uint32_t i = 0; i < hc * hc; i++)
			logits[i] = mix[2 * hc + i] * scale[2] + base[2 * hc + i];
		const std::vector<double> want = sinkhorn_oracle(logits, hc, 20u, 1e-6);
		for (uint32_t i = 0; i < hc * hc; i++)
			CHECK_NEAR(comb[i], want[i], 3e-6, "comb is the Sinkhorn projection of the mixed logits");
	}
	std::printf("[PASS] mHC mixing matches the textbook formulas\n");
}

void test_mhc_collapse_and_expand()
{
	/* hc = 2, dim = 1: x_old = [1, 2], branch = [10]. */
	const float x_old[2] = {1.0f, 2.0f};
	const float branch[1] = {10.0f};
	const float post[2] = {0.5f, 1.5f};
	const float comb[4] = {0.9f, 0.1f, 0.2f, 0.8f}; /* row = source stream, column = destination */
	float x_new[2];
	glm5_mhc_expand_cpu(x_old, branch, post, comb, 2u, 1u, x_new);
	CHECK_NEAR(x_new[0], 0.5 * 10.0 + 0.9 * 1.0 + 0.2 * 2.0, 1e-6, "stream 0 = post * branch + sum_j comb[j][0] x[j]");
	CHECK_NEAR(x_new[1], 1.5 * 10.0 + 0.1 * 1.0 + 0.8 * 2.0, 1e-6, "stream 1 = post * branch + sum_j comb[j][1] x[j]");

	/* In-place expansion gives the same streams. */
	float inplace[2] = {1.0f, 2.0f};
	glm5_mhc_expand_cpu(inplace, branch, post, comb, 2u, 1u, inplace);
	CHECK_NEAR(inplace[0], x_new[0], 1e-6, "in-place expansion, stream 0");
	CHECK_NEAR(inplace[1], x_new[1], 1e-6, "in-place expansion, stream 1");

	/* Collapse: out[d] = sum_s pre[s] x[s][d]; random 4 x 6 stream state against the textbook sum. */
	std::mt19937 rng(23u);
	const uint32_t hc = 4u, dim = 6u;
	std::vector<float> x = rand_vec(rng, hc * dim, 1.0f);
	std::vector<float> pre = rand_vec(rng, hc, 1.0f);
	std::vector<float> out(dim);
	glm5_mhc_collapse_cpu(x.data(), pre.data(), hc, dim, out.data());
	for (uint32_t d = 0; d < dim; d++) {
		double acc = 0.0;
		for (uint32_t s = 0; s < hc; s++)
			acc += static_cast<double>(pre[s]) * x[s * dim + d];
		CHECK_NEAR(out[d], acc, 1e-6, "collapse");
	}

	/* 4 x 6 expansion against the textbook sum, with the Sinkhorn matrix of a random mix. */
	std::vector<float> br = rand_vec(rng, dim, 1.0f);
	std::vector<float> po = rand_vec(rng, hc, 1.0f);
	std::vector<float> cb = rand_vec(rng, hc * hc, 1.0f);
	std::vector<float> got(hc * dim);
	glm5_mhc_expand_cpu(x.data(), br.data(), po.data(), cb.data(), hc, dim, got.data());
	for (uint32_t s = 0; s < hc; s++) {
		for (uint32_t d = 0; d < dim; d++) {
			double acc = static_cast<double>(po[s]) * br[d];
			for (uint32_t j = 0; j < hc; j++)
				acc += static_cast<double>(cb[j * hc + s]) * x[j * dim + d];
			CHECK_NEAR(got[s * dim + d], acc, 1e-6, "expand");
		}
	}
	CHECK(glm5_mhc_inject_width(4u) == 20u, "an injection record is post[4] | comb[16]");
	std::printf("[PASS] mHC collapse / expand (worked example, in-place, random 4 x 6)\n");
}

/* ------------------------------------------------------------------------- */
/* Kimi Delta Attention                                                      */
/* ------------------------------------------------------------------------- */

void test_kda_log_decay()
{
	/* a_log = 0, f_raw + dt_bias = 0: lb * sigmoid(0) = lb / 2. */
	CHECK_NEAR(kda_log_decay(0.0f, 0.0f, 0.0f, -5.0f), -2.5, 1e-6, "midpoint gate");
	/* rate = exp(ln 2) = 2; f_raw + dt_bias = 0.5: sigmoid(1) = 0.7310585786. */
	CHECK_NEAR(kda_log_decay(0.25f, 0.25f, static_cast<float>(std::log(2.0)), -5.0f), -5.0 * 0.7310585786300049, 1e-5,
		   "rate scales the pre-activation");
	/* The gate saturates at the lower bound and at zero. */
	CHECK_NEAR(kda_log_decay(40.0f, 0.0f, 0.0f, -5.0f), -5.0, 1e-5, "fast decay clamps at the lower bound");
	CHECK_NEAR(kda_log_decay(-40.0f, 0.0f, 0.0f, -5.0f), 0.0, 1e-5, "slow decay approaches no decay");
	CHECK(kda_log_decay(3.0f, 1.0f, 0.5f, -5.0f) <= 0.0f, "log-decay is never positive");
	/* dt_bias adds to f_raw before the rate: f_raw = 1, dt_bias = 2 equals f_raw = 3, dt_bias = 0. */
	CHECK_NEAR(kda_log_decay(1.0f, 2.0f, 0.3f, -4.0f), kda_log_decay(3.0f, 0.0f, 0.3f, -4.0f), 1e-7, "dt_bias is additive");
	std::printf("[PASS] KDA log-decay gate\n");
}

void test_kda_conv_silu_and_state()
{
	const uint32_t K = 4u, W = 3u, n = 7u;
	std::mt19937 rng(5u);
	std::vector<float> w = rand_vec(rng, W * K, 1.0f);
	std::vector<float> x = rand_vec(rng, n * W, 1.0f);

	/* Textbook: zero-padded causal depthwise conv, tap K-1 on the current token, then SiLU. */
	std::vector<double> want(n * W);
	for (uint32_t t = 0; t < n; t++) {
		for (uint32_t c = 0; c < W; c++) {
			double acc = 0.0;
			for (uint32_t j = 0; j < K; j++) {
				const int64_t src = static_cast<int64_t>(t) - static_cast<int64_t>(K - 1u - j);
				if (src >= 0)
					acc += static_cast<double>(w[c * K + j]) * x[static_cast<size_t>(src) * W + c];
			}
			want[t * W + c] = silu_d(acc);
		}
	}

	std::vector<float> state(W * (K - 1u), 0.0f), out(n * W);
	kda_conv_silu_cpu(w.data(), K, W, n, x.data(), state.data(), out.data());
	for (size_t i = 0; i < out.size(); i++)
		CHECK_NEAR(out[i], want[i], 1e-5, "causal depthwise convolution + SiLU from a zero state");
	/* The state keeps the last K - 1 raw inputs of every channel, oldest first. */
	for (uint32_t c = 0; c < W; c++) {
		for (uint32_t j = 0; j < K - 1u; j++)
			CHECK_NEAR(state[c * (K - 1u) + j], x[(n - (K - 1u) + j) * W + c], 0.0, "conv state = last K-1 raw inputs");
	}

	/* The same stream in two calls (3 + 4 tokens) with the carried state is identical. */
	std::vector<float> state2(W * (K - 1u), 0.0f), out2(n * W);
	kda_conv_silu_cpu(w.data(), K, W, 3u, x.data(), state2.data(), out2.data());
	kda_conv_silu_cpu(w.data(), K, W, 4u, x.data() + 3u * W, state2.data(), out2.data() + 3u * W);
	CHECK(max_abs_diff(out.data(), out2.data(), out.size()) == 0.0f, "split calls equal one call bit for bit");
	CHECK(max_abs_diff(state.data(), state2.data(), state.size()) == 0.0f, "split calls end in the same state");

	/* A call shorter than the history still shifts the state correctly (1 + 1 + 5 tokens). */
	std::vector<float> state3(W * (K - 1u), 0.0f), out3(n * W);
	kda_conv_silu_cpu(w.data(), K, W, 1u, x.data(), state3.data(), out3.data());
	kda_conv_silu_cpu(w.data(), K, W, 1u, x.data() + W, state3.data(), out3.data() + W);
	kda_conv_silu_cpu(w.data(), K, W, 5u, x.data() + 2u * W, state3.data(), out3.data() + 2u * W);
	CHECK(max_abs_diff(out.data(), out3.data(), out.size()) == 0.0f, "single-token calls equal one call bit for bit");
	std::printf("[PASS] KDA causal convolution + SiLU and its carried state\n");
}

void test_kda_norms_and_output_gate()
{
	std::mt19937 rng(11u);
	const uint32_t H = 3u, D = 8u;
	std::vector<float> x = rand_vec(rng, H * D, 2.0f), orig = x;
	kda_l2norm_heads_cpu(x.data(), H, D, 1e-6f, 0.25f);
	for (uint32_t h = 0; h < H; h++) {
		double ss = 0.0;
		for (uint32_t d = 0; d < D; d++)
			ss += static_cast<double>(orig[h * D + d]) * orig[h * D + d];
		const double inv = 1.0 / std::sqrt(ss + 1e-6) * 0.25;
		for (uint32_t d = 0; d < D; d++)
			CHECK_NEAR(x[h * D + d], orig[h * D + d] * inv, 1e-6, "per-head L2 normalization (eps added to the sum)");
	}

	std::vector<float> y = rand_vec(rng, H * D, 1.5f), g = rand_vec(rng, H * D, 2.0f), nw = rand_vec(rng, D, 1.0f), out(H * D);
	kda_output_gate_cpu(y.data(), g.data(), nw.data(), 1e-5f, H, D, out.data());
	for (uint32_t h = 0; h < H; h++) {
		double ss = 0.0;
		for (uint32_t d = 0; d < D; d++)
			ss += static_cast<double>(y[h * D + d]) * y[h * D + d];
		const double inv = 1.0 / std::sqrt(ss / D + 1e-5);
		for (uint32_t d = 0; d < D; d++) {
			const double want = y[h * D + d] * inv * nw[d] * sigmoid_d(g[h * D + d]);
			CHECK_NEAR(out[h * D + d], want, 1e-6, "output = rmsnorm(y) * sigmoid(g_raw) per head, one shared norm weight");
		}
	}
	std::printf("[PASS] KDA per-head L2 norm and gated output norm\n");
}

void test_kda_step_worked_example()
{
	/* One head, head_dim 2; state rows are values, columns keys. */
	float S[4] = {1.0f, 2.0f, 3.0f, 4.0f};
	const float q[2] = {1.0f, 2.0f};
	const float k[2] = {0.6f, 0.8f};
	const float v[2] = {1.0f, -1.0f};
	const float g[2] = {static_cast<float>(std::log(0.5)), static_cast<float>(std::log(0.25))};
	const float beta[1] = {0.5f};
	float y[2];
	kda_step_ref_cpu(q, k, v, g, beta, S, y, 1u, 2u);
	/*
	 * Decay by key channel: [[.5, .5], [1.5, 1.0]]; kv = S k = [.7, 1.7]; delta = (v - kv) * beta = [.15, -1.35];
	 * S += delta (x) k = [[.59, .62], [.69, -.08]]; y = S q = [1.83, .53].
	 */
	CHECK_NEAR(S[0], 0.59, 1e-6, "S[0][0]");
	CHECK_NEAR(S[1], 0.62, 1e-6, "S[0][1]");
	CHECK_NEAR(S[2], 0.69, 1e-6, "S[1][0]");
	CHECK_NEAR(S[3], -0.08, 1e-6, "S[1][1]");
	CHECK_NEAR(y[0], 1.83, 1e-6, "y[0]");
	CHECK_NEAR(y[1], 0.53, 1e-6, "y[1]");
	std::printf("[PASS] KDA step recurrence worked example\n");
}

enum class DecayKind { Slow, Fast, Clamped, Mixed };

struct KdaStream {
	uint32_t n = 0, H = 0, D = 0;
	std::vector<float> q, k, v, g, beta, S0;
};

KdaStream make_kda_stream(uint32_t seed, uint32_t n, uint32_t H, uint32_t D, DecayKind decay, bool nonzero_state)
{
	std::mt19937 rng(seed);
	KdaStream s;
	s.n = n;
	s.H = H;
	s.D = D;
	s.q = rand_vec(rng, static_cast<size_t>(n) * H * D, 1.0f);
	s.k = rand_vec(rng, static_cast<size_t>(n) * H * D, 1.0f);
	s.v = rand_vec(rng, static_cast<size_t>(n) * H * D, 1.0f);
	/* q is L2-normalized and scaled by 1 / sqrt(D), k is L2-normalized, as the layer feeds them. */
	for (uint32_t t = 0; t < n; t++) {
		kda_l2norm_heads_cpu(s.q.data() + static_cast<size_t>(t) * H * D, H, D, 1e-6f, 1.0f / std::sqrt(static_cast<float>(D)));
		kda_l2norm_heads_cpu(s.k.data() + static_cast<size_t>(t) * H * D, H, D, 1e-6f, 1.0f);
	}
	std::uniform_real_distribution<float> u01(0.0f, 1.0f);
	s.g.resize(static_cast<size_t>(n) * H * D);
	for (float &g : s.g) {
		switch (decay) {
		case DecayKind::Slow:    g = -(0.001f + 0.05f * u01(rng)); break;
		case DecayKind::Fast:    g = -(2.0f + 3.0f * u01(rng)); break;
		case DecayKind::Clamped: g = -5.0f; break;
		case DecayKind::Mixed:   g = -5.0f * u01(rng); break;
		}
	}
	s.beta.resize(static_cast<size_t>(n) * H);
	for (float &b : s.beta)
		b = static_cast<float>(sigmoid_d(4.0 * u01(rng) - 2.0));
	s.S0.assign(static_cast<size_t>(H) * D * D, 0.0f);
	if (nonzero_state) {
		s.S0 = rand_vec(rng, static_cast<size_t>(H) * D * D, 0.5f);
	}
	return s;
}

/* The step recurrence over a whole stream. */
void kda_run_steps(const KdaStream &s, std::vector<float> &S, std::vector<float> &y)
{
	S = s.S0;
	y.assign(static_cast<size_t>(s.n) * s.H * s.D, 0.0f);
	for (uint32_t t = 0; t < s.n; t++) {
		const size_t o = static_cast<size_t>(t) * s.H * s.D;
		kda_step_ref_cpu(s.q.data() + o, s.k.data() + o, s.v.data() + o, s.g.data() + o,
				 s.beta.data() + static_cast<size_t>(t) * s.H, S.data(), y.data() + o, s.H, s.D);
	}
}

void test_kda_chunk_wy_matches_steps()
{
	const struct {
		DecayKind kind;
		const char *name;
	} decays[] = {
		{DecayKind::Slow, "slow decay"},
		{DecayKind::Fast, "fast decay"},
		{DecayKind::Clamped, "decay clamped at the lower bound"},
		{DecayKind::Mixed, "mixed decay"},
	};
	const uint32_t H = 2u, D = 16u;
	uint32_t seed = 100u;
	for (const auto &d : decays) {
		for (uint32_t n : {1u, 5u, 31u, 32u, 33u, 64u, 70u}) {
			for (bool carried : {false, true}) {
				const KdaStream s = make_kda_stream(seed++, n, H, D, d.kind, carried);
				std::vector<float> S_step, y_step;
				kda_run_steps(s, S_step, y_step);
				/* Guard against a vacuous comparison: the recurrence must actually move the state and emit output. */
				float y_mag = 0.0f;
				for (float v : y_step)
					y_mag = std::max(y_mag, std::fabs(v));
				if (y_mag < 1e-3f || max_abs_diff(S_step.data(), s.S0.data(), S_step.size()) < 1e-3f) {
					std::fprintf(stderr, "[FAIL] step recurrence produced no output / state change (%s, n=%u)\n", d.name, n);
					g_fails++;
					return;
				}
				for (uint32_t chunk : {kKdaChunkSize, 8u, 16u}) {
					std::vector<float> S = s.S0, y(static_cast<size_t>(n) * H * D, 0.0f);
					kda_chunk_wy_ref_cpu(chunk, s.q.data(), s.k.data(), s.v.data(), s.g.data(), s.beta.data(),
							     S.data(), y.data(), n, H, D);
					const float dy = max_abs_diff(y.data(), y_step.data(), y.size());
					const float ds = max_abs_diff(S.data(), S_step.data(), S.size());
					if (dy > 2e-5f || ds > 2e-5f) {
						std::fprintf(stderr,
							     "[FAIL] chunked WY (%s, n=%u, chunk=%u, carried=%d) vs step: dy=%g dS=%g\n",
							     d.name, n, chunk, carried ? 1 : 0, dy, ds);
						g_fails++;
						return;
					}
				}
			}
		}
	}
	std::printf("[PASS] KDA chunked WY prefill == step recurrence (n = 1..70, chunks 8 / 16 / 32, four decay regimes)\n");
}

void test_kda_chunk_wy_carries_state_across_calls()
{
	const uint32_t H = 2u, D = 16u, n = 70u;
	const KdaStream s = make_kda_stream(901u, n, H, D, DecayKind::Mixed, true);
	std::vector<float> S_one = s.S0, y_one(static_cast<size_t>(n) * H * D);
	kda_chunk_wy_ref_cpu(kKdaChunkSize, s.q.data(), s.k.data(), s.v.data(), s.g.data(), s.beta.data(), S_one.data(),
			     y_one.data(), n, H, D);

	/* 23 + 47 tokens: the second call starts from the first call's state. */
	const uint32_t a = 23u, b = n - a;
	const size_t row = static_cast<size_t>(H) * D;
	std::vector<float> S_two = s.S0, y_two(static_cast<size_t>(n) * H * D);
	kda_chunk_wy_ref_cpu(kKdaChunkSize, s.q.data(), s.k.data(), s.v.data(), s.g.data(), s.beta.data(), S_two.data(),
			     y_two.data(), a, H, D);
	kda_chunk_wy_ref_cpu(kKdaChunkSize, s.q.data() + a * row, s.k.data() + a * row, s.v.data() + a * row,
			     s.g.data() + a * row, s.beta.data() + static_cast<size_t>(a) * H, S_two.data(),
			     y_two.data() + a * row, b, H, D);
	CHECK(max_abs_diff(y_one.data(), y_two.data(), y_one.size()) < 2e-5f, "split prefill equals one prefill (outputs)");
	CHECK(max_abs_diff(S_one.data(), S_two.data(), S_one.size()) < 2e-5f, "split prefill equals one prefill (state)");

	/* The state really evolves: a prefill that left S untouched would pass the equality above vacuously. */
	CHECK(max_abs_diff(S_one.data(), s.S0.data(), S_one.size()) > 1e-2f, "the prefill changes the state");
	std::printf("[PASS] KDA chunked prefill carries state across calls\n");
}

/* ------------------------------------------------------------------------- */
/* DeepSeek Sparse Attention indexer                                         */
/* ------------------------------------------------------------------------- */

void test_dsa_layernorm()
{
	const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
	const float w[4] = {1.0f, 2.0f, 0.5f, -1.0f};
	const float b[4] = {0.1f, -0.2f, 0.3f, 0.0f};
	float out[4];
	dsa_layernorm_cpu(x, w, b, out, 4u, 1e-6f);
	/* mean 2.5, biased variance 1.25. */
	const double inv = 1.0 / std::sqrt(1.25 + 1e-6);
	for (int i = 0; i < 4; i++)
		CHECK_NEAR(out[i], (x[i] - 2.5) * inv * w[i] + b[i], 1e-6, "LayerNorm subtracts the mean and adds the bias");
	dsa_layernorm_cpu(x, w, nullptr, out, 4u, 1e-6f);
	for (int i = 0; i < 4; i++)
		CHECK_NEAR(out[i], (x[i] - 2.5) * inv * w[i], 1e-6, "LayerNorm without a bias");
	std::printf("[PASS] DSA indexer LayerNorm\n");
}

void test_dsa_pool_block()
{
	/* kpool 2, one channel: softmax over (gate + ape) weights [1/4, 3/4]. */
	const float key[2] = {1.0f, 3.0f};
	const float gate[2] = {0.0f, static_cast<float>(std::log(3.0))};
	const float ape0[2] = {0.0f, 0.0f};
	float out[1];
	dsa_pool_block_cpu(key, gate, ape0, 2u, 1u, out);
	CHECK_NEAR(out[0], 0.25 * 1.0 + 0.75 * 3.0, 1e-6, "pool = gate-softmax weighted keys");
	/* The learned position bias adds to the gate before the softmax. */
	const float gate0[2] = {0.0f, 0.0f};
	const float ape1[2] = {0.0f, static_cast<float>(std::log(3.0))};
	dsa_pool_block_cpu(key, gate0, ape1, 2u, 1u, out);
	CHECK_NEAR(out[0], 2.5, 1e-6, "ape shifts the gate");

	/* Random block: every channel has its own softmax over the block's positions. */
	std::mt19937 rng(3u);
	const uint32_t kpool = 4u, dim = 6u;
	std::vector<float> k = rand_vec(rng, kpool * dim, 1.0f), g = rand_vec(rng, kpool * dim, 2.0f), a = rand_vec(rng, kpool * dim, 1.0f);
	std::vector<float> pooled(dim);
	dsa_pool_block_cpu(k.data(), g.data(), a.data(), kpool, dim, pooled.data());
	for (uint32_t c = 0; c < dim; c++) {
		double z = 0.0, acc = 0.0;
		for (uint32_t j = 0; j < kpool; j++)
			z += std::exp(static_cast<double>(g[j * dim + c]) + a[j * dim + c]);
		for (uint32_t j = 0; j < kpool; j++)
			acc += std::exp(static_cast<double>(g[j * dim + c]) + a[j * dim + c]) / z * k[j * dim + c];
		CHECK_NEAR(pooled[c], acc, 1e-6, "per-channel softmax pooling");
	}
	std::printf("[PASS] DSA block key pooling\n");
}

void test_dsa_index_scores()
{
	std::mt19937 rng(17u);
	const uint32_t H = 3u, D = 5u, nb = 6u;
	std::vector<float> q = rand_vec(rng, H * D, 1.0f), w = rand_vec(rng, H, 1.0f), pool = rand_vec(rng, nb * D, 1.0f);
	std::vector<float> scores(nb);
	dsa_index_scores_cpu(q.data(), w.data(), pool.data(), nb, H, D, scores.data());
	bool clipped = false;
	for (uint32_t b = 0; b < nb; b++) {
		double acc = 0.0;
		for (uint32_t h = 0; h < H; h++) {
			double dot = 0.0;
			for (uint32_t d = 0; d < D; d++)
				dot += static_cast<double>(q[h * D + d]) * pool[b * D + d];
			clipped = clipped || dot < 0.0;
			acc += static_cast<double>(w[h]) * std::max(dot, 0.0);
		}
		CHECK_NEAR(scores[b], acc, 1e-6, "score = sum_h w[h] * relu(q[h] . pool[b])");
	}
	CHECK(clipped, "the example exercises the ReLU");
	std::printf("[PASS] DSA block scores\n");
}

/* Selection fixture: one head of width 2 with weight 1, q = [1, 0], pool[b] = [score_b, 0] => score_b = relu(score_b). */
struct SelectFixture {
	DsaIndexerParams p;
	std::vector<float> pool;
	float q[2] = {1.0f, 0.0f};
	float w[1] = {1.0f};
};

SelectFixture make_select_fixture(uint32_t kpool, uint32_t topk, const std::vector<float> &block_scores)
{
	SelectFixture f;
	f.p.n_heads = 1u;
	f.p.head_dim = 2u;
	f.p.kpool = kpool;
	f.p.topk = topk;
	f.pool.resize(block_scores.size() * 2u, 0.0f);
	for (size_t b = 0; b < block_scores.size(); b++)
		f.pool[b * 2u] = block_scores[b];
	return f;
}

std::vector<int32_t> select_keys(const SelectFixture &f, uint32_t seq_len)
{
	std::vector<int32_t> out(f.p.topk + f.p.kpool + seq_len + 8u, -7);
	uint32_t count = 0xDEADu;
	dsa_select_topk_cpu(f.q, f.w, f.pool.data(), seq_len, f.p, out.data(), &count);
	if (count > out.size())
		count = 0u;
	out.resize(count);
	return out;
}

bool is_ascending(const std::vector<int32_t> &v)
{
	for (size_t i = 1; i < v.size(); i++) {
		if (v[i] <= v[i - 1])
			return false;
	}
	return true;
}

void test_dsa_select_attends_everything_when_short()
{
	/* kpool 4, topk 8 => 2 blocks. Up to np = 2 complete blocks plus a tail, every key is attended. */
	const SelectFixture f = make_select_fixture(4u, 8u, {0.3f, 0.9f, 0.1f, 0.5f, 0.2f});
	for (uint32_t seq : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 10u, 11u}) {
		const std::vector<int32_t> got = select_keys(f, seq);
		CHECK(got.size() == seq, "every key is selected while the pooled blocks fit in topk");
		for (uint32_t i = 0; i < seq; i++)
			CHECK(got[i] == static_cast<int32_t>(i), "keys are 0..seq_len-1 in order");
	}
	std::printf("[PASS] DSA selection attends every key while seq_len <= topk (+ tail)\n");
}

void test_dsa_select_topk_blocks_and_tail()
{
	/* kpool 4, topk 8 => the 2 best of np blocks. Scores of blocks 0..4: 0.3 0.9 0.1 0.5 0.2. */
	const SelectFixture f = make_select_fixture(4u, 8u, {0.3f, 0.9f, 0.1f, 0.5f, 0.2f});

	/* seq_len 12: np = 3 blocks (0.3, 0.9, 0.1), no tail: blocks 1 and 0, emitted in block order. */
	std::vector<int32_t> got = select_keys(f, 12u);
	std::vector<int32_t> want = {0, 1, 2, 3, 4, 5, 6, 7};
	CHECK(got == want, "top-2 of 3 blocks, ascending: blocks 0 and 1");

	/* seq_len 16: np = 4 (0.3, 0.9, 0.1, 0.5): blocks 1 and 3. */
	got = select_keys(f, 16u);
	want = {4, 5, 6, 7, 12, 13, 14, 15};
	CHECK(got == want, "top-2 of 4 blocks: blocks 1 and 3");

	/* Tail of 1, 2 and 3 tokens is always attended in full, after the selected blocks. */
	for (uint32_t tail = 1u; tail <= 3u; tail++) {
		got = select_keys(f, 16u + tail);
		want = {4, 5, 6, 7, 12, 13, 14, 15};
		for (uint32_t i = 0; i < tail; i++)
			want.push_back(static_cast<int32_t>(16u + i));
		CHECK(got == want, "selected blocks plus the incomplete tail block's tokens");
		CHECK(is_ascending(got), "selection is ascending");
	}

	/* seq_len 20: np = 5 (0.3 0.9 0.1 0.5 0.2): blocks 1 (0.9) and 3 (0.5) again; block 0 (0.3) loses. */
	got = select_keys(f, 20u);
	want = {4, 5, 6, 7, 12, 13, 14, 15};
	CHECK(got == want, "top-2 of 5 blocks");
	std::printf("[PASS] DSA selection: best blocks in block order plus tail tokens\n");
}

void test_dsa_select_ties_and_relu_floor()
{
	/* Equal scores: the lower block indices win. */
	SelectFixture f = make_select_fixture(2u, 4u, {0.5f, 0.5f, 0.5f, 0.5f, 0.5f});
	std::vector<int32_t> got = select_keys(f, 10u); /* np 5, 2 blocks kept */
	std::vector<int32_t> want = {0, 1, 2, 3};
	CHECK(got == want, "ties keep the lower block indices");

	/* Negative dot products are floored to 0 by the ReLU: those blocks tie at 0 with each other and lose to positives. */
	f = make_select_fixture(2u, 4u, {-3.0f, -1.0f, 0.2f, -2.0f, 0.0f});
	got = select_keys(f, 10u);
	want = {0, 1, 4, 5}; /* block 2 (0.2) first, then the lowest of the tied zero-score blocks (block 0) */
	CHECK(got == want, "ReLU-floored scores tie; the lower block wins");

	/* kpool 1: every pooled entry is one token, topk tokens are kept and there is no tail. */
	f = make_select_fixture(1u, 3u, {0.1f, 0.8f, 0.4f, 0.9f, 0.2f, 0.7f});
	got = select_keys(f, 6u);
	want = {1, 3, 5};
	CHECK(got == want, "kpool 1 keeps the topk best tokens");
	got = select_keys(f, 3u);
	want = {0, 1, 2};
	CHECK(got == want, "kpool 1 attends everything up to topk");
	std::printf("[PASS] DSA selection ties, ReLU floor and kpool = 1\n");
}

/* Latent MLA fixture shared by the attention tests: n_heads 2, nope 8, rope 0, v 6, kv_lora 10. */
struct MlaFixture {
	MlaParams p;
	uint32_t n_heads = 2u;
	std::vector<float> q, latent, w_uk, w_uv;
};

MlaFixture make_mla_fixture(uint32_t seed, uint32_t n_keys, uint32_t rope)
{
	std::mt19937 rng(seed);
	MlaFixture f;
	f.p.q_lora_rank = 8u;
	f.p.kv_lora_rank = 10u;
	f.p.qk_nope_head_dim = 8u;
	f.p.qk_rope_head_dim = rope;
	f.p.mla_use_nope = (rope == 0u);
	f.p.v_head_dim = 6u;
	f.p.attn_scale = 1.0f / std::sqrt(static_cast<float>(f.p.qk_head_dim()));
	f.q = rand_vec(rng, static_cast<size_t>(f.n_heads) * f.p.qk_head_dim(), 1.5f);
	f.latent = rand_vec(rng, static_cast<size_t>(n_keys) * f.p.kv_row_elems(), 1.0f);
	f.w_uk = rand_vec(rng, static_cast<size_t>(f.n_heads) * f.p.qk_nope_head_dim * f.p.kv_lora_rank, 0.6f);
	f.w_uv = rand_vec(rng, static_cast<size_t>(f.n_heads) * f.p.v_head_dim * f.p.kv_lora_rank, 0.6f);
	return f;
}

void test_dsa_attention_over_all_keys_equals_dense_mla()
{
	for (uint32_t rope : {0u, 4u}) {
		const uint32_t n = 13u;
		const MlaFixture f = make_mla_fixture(31u + rope, n, rope);
		std::vector<int32_t> ids(n);
		for (uint32_t i = 0; i < n; i++)
			ids[i] = static_cast<int32_t>(i);
		const size_t out_n = static_cast<size_t>(f.n_heads) * f.p.v_head_dim;
		std::vector<float> got(out_n), want(out_n);
		dsa_mla_attention_ref(f.p, f.n_heads, f.q.data(), f.latent.data(), f.w_uk.data(), f.w_uv.data(), ids.data(), n, got.data());
		/* The E1 reference attends the last of n tokens over positions 0..n-1: query position pos0 = n - 1. */
		mla_attention_absorbed_ref(f.p, f.n_heads, f.q.data(), f.latent.data(), f.w_uk.data(), f.w_uv.data(), n - 1u, 1u,
					   want.data());
		CHECK(max_abs_diff(got.data(), want.data(), out_n) < 1e-6f, "selecting every key equals absorbed MLA");
	}
	std::printf("[PASS] DSA attention over every key == absorbed MLA (NoPE and RoPE rows)\n");
}

void test_dsa_attention_over_subset_equals_decompressed_subset()
{
	const uint32_t n = 17u;
	const MlaFixture f = make_mla_fixture(53u, n, 0u);
	const std::vector<int32_t> ids = {0, 3, 4, 5, 9, 12, 16};
	const size_t out_n = static_cast<size_t>(f.n_heads) * f.p.v_head_dim;
	std::vector<float> got(out_n);
	dsa_mla_attention_ref(f.p, f.n_heads, f.q.data(), f.latent.data(), f.w_uk.data(), f.w_uv.data(), ids.data(),
			      static_cast<uint32_t>(ids.size()), got.data());

	/* Textbook: decompress K / V of only the selected rows and run plain softmax attention. */
	const uint32_t kvl = f.p.kv_lora_rank, nope = f.p.qk_nope_head_dim, dv = f.p.v_head_dim;
	for (uint32_t h = 0; h < f.n_heads; h++) {
		std::vector<double> score(ids.size());
		double mx = -1e300;
		for (size_t s = 0; s < ids.size(); s++) {
			const float *c = f.latent.data() + static_cast<size_t>(ids[s]) * kvl;
			double acc = 0.0;
			for (uint32_t i = 0; i < nope; i++) {
				double kn = 0.0;
				for (uint32_t j = 0; j < kvl; j++)
					kn += static_cast<double>(f.w_uk[(static_cast<size_t>(h) * nope + i) * kvl + j]) * c[j];
				acc += static_cast<double>(f.q[static_cast<size_t>(h) * nope + i]) * kn;
			}
			score[s] = acc * f.p.attn_scale;
			mx = std::max(mx, score[s]);
		}
		double z = 0.0;
		for (double &sc : score) {
			sc = std::exp(sc - mx);
			z += sc;
		}
		for (uint32_t i = 0; i < dv; i++) {
			double acc = 0.0;
			for (size_t s = 0; s < ids.size(); s++) {
				const float *c = f.latent.data() + static_cast<size_t>(ids[s]) * kvl;
				double v = 0.0;
				for (uint32_t j = 0; j < kvl; j++)
					v += static_cast<double>(f.w_uv[(static_cast<size_t>(h) * dv + i) * kvl + j]) * c[j];
				acc += score[s] / z * v;
			}
			CHECK_NEAR(got[static_cast<size_t>(h) * dv + i], acc, 1e-5, "absorbed attention over a subset == decompressed subset");
		}
	}
	std::printf("[PASS] DSA attention over a key subset == decompressed attention restricted to that subset\n");
}

/* ------------------------------------------------------------------------- */
/* Config parsing                                                            */
/* ------------------------------------------------------------------------- */

/* The GLM-5.3-Flash text config at its real size and with its real key set. */
JsonValue flash_text_config()
{
	JsonValue j = JsonValue::make_object();
	j["model_type"] = "glm5_next_text";
	j["vocab_size"] = 154880;
	j["hidden_size"] = 4096;
	j["intermediate_size"] = 12288;
	j["moe_intermediate_size"] = 2048;
	j["num_hidden_layers"] = 45;
	j["num_attention_heads"] = 64;
	j["num_key_value_heads"] = 64;
	j["head_dim"] = 0;
	j["n_routed_experts"] = 288;
	j["n_shared_experts"] = 1;
	j["num_experts_per_tok"] = 8;
	j["first_k_dense_replace"] = 3;
	j["n_group"] = 1;
	j["topk_group"] = 1;
	j["routed_scaling_factor"] = 2.5;
	j["norm_topk_prob"] = true;
	j["scoring_func"] = "sigmoid";
	j["topk_method"] = "noaux_tc";
	j["swiglu_limit"] = 10.0;
	j["q_lora_rank"] = 1536;
	j["kv_lora_rank"] = 512;
	j["qk_nope_head_dim"] = 256;
	j["qk_head_dim"] = 256;
	j["v_head_dim"] = 256;
	j["qk_rope_head_dim"] = 0;
	j["mla_use_nope"] = true;
	j["index_n_heads"] = 32;
	j["index_head_dim"] = 128;
	j["index_topk"] = 2048;
	j["index_kpool"] = 4;
	j["index_kpool_compress"] = true;
	j["index_kpool_always_select_tail"] = true;
	j["index_share_for_mtp_iteration"] = true;
	j["indexer_rope_interleave"] = true;
	j["mhc"] = true;
	j["hc_mult"] = 4;
	j["hc_eps"] = 1e-6;
	j["hc_sinkhorn_iters"] = 20;
	j["rms_norm_eps"] = 1e-5;
	j["num_nextn_predict_layers"] = 1;
	j["max_position_embeddings"] = 1048576;

	JsonValue lac = JsonValue::make_object();
	lac["num_heads"] = 64;
	lac["head_dim"] = 128;
	lac["short_conv_kernel_size"] = 4;
	lac["gate_lower_bound"] = -5.0;
	JsonValue full = JsonValue::make_array(), kda = JsonValue::make_array();
	JsonValue types = JsonValue::make_array(), mlp = JsonValue::make_array(), indexer = JsonValue::make_array();
	for (int l = 0; l < 45; l++) {
		const bool dsa = l >= 3 && (l - 3) % 4 == 0;
		(dsa ? full : kda).push_back(l);
		types.push_back(dsa ? "deepseek_sparse_attention" : "linear_attention");
		mlp.push_back(l < 3 ? "dense" : "sparse");
		indexer.push_back("full");
	}
	lac["full_attn_layers"] = std::move(full);
	lac["kda_layers"] = std::move(kda);
	j["linear_attn_config"] = std::move(lac);
	j["layer_types"] = std::move(types);
	j["mlp_layer_types"] = std::move(mlp);
	j["indexer_types"] = std::move(indexer);
	return j;
}

/* What build_config_from_json reads before handing the model-specific keys to glm5_apply_hf_config. */
ModelConfig flash_base_config(const JsonValue &j)
{
	ModelConfig c;
	c.arch_name = j.find("model_type")->as_string();
	c.vocab_size = static_cast<uint32_t>(j.find("vocab_size")->as_int());
	c.n_layers = static_cast<uint32_t>(j.find("num_hidden_layers")->as_int());
	c.d_model = static_cast<uint32_t>(j.find("hidden_size")->as_int());
	c.d_ff = static_cast<uint32_t>(j.find("intermediate_size")->as_int());
	c.n_heads = static_cast<uint32_t>(j.find("num_attention_heads")->as_int());
	c.n_kv_heads = c.n_heads;
	c.head_dim = c.d_model / c.n_heads;
	c.rms_eps = static_cast<float>(j.find("rms_norm_eps")->as_double());
	c.n_experts_used = static_cast<uint32_t>(j.find("num_experts_per_tok")->as_int());
	c.d_ff_expert = static_cast<uint32_t>(j.find("moe_intermediate_size")->as_int());
	c.max_seq_len = static_cast<uint32_t>(j.find("max_position_embeddings")->as_int());
	c.n_mtp_layers = 0u;
	return c;
}

void test_glm5_model_type_gate()
{
	CHECK(glm5_hf_model_type_supported("glm5_next"), "glm5_next is served as Glm5Next");
	CHECK(glm5_hf_model_type_supported("glm5_next_text"), "glm5_next_text is served as Glm5Next");
	CHECK(!glm5_hf_model_type_supported("glm4_moe"), "GLM-4.5 stays on its own path");
	CHECK(!glm5_hf_model_type_supported("glm_moe_dsa"), "full GLM-5.3 is not Flash");
	CHECK(!glm5_hf_model_type_supported("deepseek_v3"), "DeepSeek stays on the MLA path");
	CHECK(!glm5_hf_model_type_supported(""), "empty model_type");
	std::printf("[PASS] glm5_next model_type gate\n");
}

void test_glm5_config_flash_real_size()
{
	for (int wrapped = 0; wrapped < 2; wrapped++) {
		JsonValue text = flash_text_config();
		JsonValue root = JsonValue::make_object();
		const JsonValue *tc = &text;
		const JsonValue *rc = &text;
		if (wrapped) {
			text["model_type"] = "glm5_next_text";
			root["model_type"] = "glm5_next";
			root["text_config"] = text;
			tc = root.find("text_config");
			rc = &root;
		}
		ModelConfig cfg = flash_base_config(text);
		std::string err;
		const int rc_code = glm5_apply_hf_config(tc, rc, cfg, &err);
		CHECK(rc_code == 0, err.c_str());
		CHECK(cfg.arch == ArchKind::Glm5Next && cfg.is_glm5() && cfg.uses_mla() && !cfg.is_deepseek_mla(), "arch");
		CHECK(cfg.n_mtp_layers == 1u && cfg.mtp_layer_idx() == 45u, "one embedded MTP layer at index n_layers");

		/* Layer kinds: DSA at 3, 7, ..., 43; KDA elsewhere (34 + 11). */
		CHECK(cfg.layer_kinds.size() == 45u, "one kind per trunk layer");
		uint32_t kda = 0u, dsa = 0u;
		for (uint32_t l = 0; l < 45u; l++) {
			const bool want_dsa = (l >= 3u && (l - 3u) % 4u == 0u);
			CHECK(cfg.layer_kind(l) == (want_dsa ? LayerKind::DsaMla : LayerKind::KdaLinearAttention), "layer kind pattern");
			(want_dsa ? dsa : kda)++;
		}
		CHECK(kda == 34u && dsa == 11u, "34 KDA + 11 DSA layers");
		CHECK(layer_kind_has_kv(LayerKind::DsaMla) && !layer_kind_has_kv(LayerKind::KdaLinearAttention), "kv ownership");
		CHECK(layer_kind_is_recurrent(LayerKind::KdaLinearAttention) && !layer_kind_is_recurrent(LayerKind::DsaMla), "recurrent state ownership");

		/* MLA geometry: NoPE, 512 + 0 row, scale 1 / sqrt(256). */
		const MlaParams &m = cfg.mla;
		CHECK(m.q_lora_rank == 1536u && m.kv_lora_rank == 512u, "lora ranks");
		CHECK(m.qk_nope_head_dim == 256u && m.v_head_dim == 256u && m.rope_dim() == 0u && m.mla_use_nope, "NoPE head geometry");
		CHECK(m.kv_row_elems() == 512u && cfg.head_dim == 256u && cfg.n_kv_heads == 1u && cfg.rotary_dim == 0u, "latent row");
		CHECK_NEAR(m.attn_scale, 1.0 / 16.0, 1e-7, "attention scale");

		/* KDA / DSA / mHC. */
		const KdaParams &k = cfg.glm5.kda;
		CHECK(k.num_heads == 64u && k.head_dim == 128u && k.conv_kernel == 4u && k.gate_lower_bound == -5.0f, "KDA params");
		CHECK(k.width() == 8192u && k.conv_hist() == 3u, "KDA widths");
		CHECK(k.conv_state_elems() == 3u * 8192u * 3u && k.delta_state_elems() == 64u * 128u * 128u, "KDA state sizes");
		const DsaIndexerParams &d = cfg.glm5.dsa;
		CHECK(d.n_heads == 32u && d.head_dim == 128u && d.kpool == 4u && d.topk == 2048u, "DSA params");
		CHECK(d.always_select_tail && d.compress && d.rope_interleave, "DSA defaults");
		CHECK(cfg.hc_mult == 4u && cfg.has_mhc() && cfg.mhc_variant == MhcVariant::Glm5Next, "generalized mHC");
		CHECK(cfg.glm5.sinkhorn_iters == 20u && cfg.glm5.hc_eps == 1e-6f, "Sinkhorn parameters");

		/* MoE. */
		CHECK(cfg.n_experts == 288u && cfg.n_experts_used == 8u && cfg.d_ff_expert == 2048u, "experts");
		CHECK(cfg.d_ff_shared == 2048u && cfg.has_shared_expert, "one ungated shared expert");
		CHECK(cfg.first_k_dense_replace == 3u && cfg.d_ff == 12288u, "three dense layers");
		CHECK(cfg.moe_router_sigmoid && cfg.has_router_bias && cfg.norm_topk_prob, "noaux_tc sigmoid routing");
		CHECK_NEAR(cfg.routed_scaling_factor, 2.5, 1e-7, "routed scaling");
		CHECK_NEAR(cfg.swiglu_limit, 10.0, 1e-7, "swiglu limit");

		/* One layer's resident state: KDA matrix 4 MiB + conv; DSA latent rows + per-token [key | pool gate] indexer rows. */
		CHECK(cfg.layer_state_bytes(0u, 100u) == (3u * 8192u * 3u + 64u * 128u * 128u) * 4u, "KDA layer state bytes");
		const size_t dsa_bytes = 100u * 512u * 2u + 100u * 2u * 128u * 4u;
		CHECK(cfg.layer_state_bytes(3u, 100u) == dsa_bytes, "DSA layer state bytes");
	}
	std::printf("[PASS] GLM-5.3-Flash config at real size (wrapper and flat text config)\n");
}

/* Drop the layer-pattern keys a case wants to leave out. */
void erase_layer_pattern(JsonValue &j, bool layer_types, bool full_attn, bool kda_layers)
{
	if (layer_types)
		j.as_object().erase("layer_types");
	if (full_attn)
		j["linear_attn_config"].as_object().erase("full_attn_layers");
	if (kda_layers)
		j["linear_attn_config"].as_object().erase("kda_layers");
}

void test_glm5_config_layer_types()
{
	/* Quantized exports list the MTP layer too: 46 layer_types / mlp_layer_types entries, the MTP layer being DSA + sparse. */
	{
		JsonValue j = flash_text_config();
		j["layer_types"].push_back("deepseek_sparse_attention");
		j["mlp_layer_types"].push_back("sparse");
		ModelConfig cfg = flash_base_config(j);
		std::string err;
		CHECK(glm5_apply_hf_config(&j, &j, cfg, &err) == 0, err.c_str());
		CHECK(cfg.layer_kinds.size() == 45u && cfg.layer_kind(3u) == LayerKind::DsaMla &&
		      cfg.layer_kind(4u) == LayerKind::KdaLinearAttention, "46-entry layer_types keeps 45 trunk kinds");
	}
	/* layer_types alone drives the pattern, including a non-default one. */
	{
		JsonValue j = flash_text_config();
		erase_layer_pattern(j, false, true, true);
		JsonValue types = JsonValue::make_array();
		for (int l = 0; l < 45; l++)
			types.push_back(l == 5 || l == 6 ? "deepseek_sparse_attention" : "linear_attention");
		j["layer_types"] = std::move(types);
		ModelConfig cfg = flash_base_config(j);
		std::string err;
		CHECK(glm5_apply_hf_config(&j, &j, cfg, &err) == 0, err.c_str());
		uint32_t dsa = 0u;
		for (uint32_t l = 0; l < 45u; l++)
			dsa += cfg.layer_kind(l) == LayerKind::DsaMla ? 1u : 0u;
		CHECK(dsa == 2u && cfg.layer_kind(5u) == LayerKind::DsaMla && cfg.layer_kind(6u) == LayerKind::DsaMla, "layer_types alone");
	}
	/* full_attn_layers alone (zero-based DSA indices). */
	{
		JsonValue j = flash_text_config();
		erase_layer_pattern(j, true, false, true);
		j["linear_attn_config"]["full_attn_layers"] = JsonValue::make_array();
		j["linear_attn_config"]["full_attn_layers"].push_back(0);
		j["linear_attn_config"]["full_attn_layers"].push_back(44);
		ModelConfig cfg = flash_base_config(j);
		std::string err;
		CHECK(glm5_apply_hf_config(&j, &j, cfg, &err) == 0, err.c_str());
		CHECK(cfg.layer_kind(0u) == LayerKind::DsaMla && cfg.layer_kind(44u) == LayerKind::DsaMla &&
		      cfg.layer_kind(3u) == LayerKind::KdaLinearAttention, "full_attn_layers alone");
	}
	/* Neither key: every fourth layer starting at index 3. */
	{
		JsonValue j = flash_text_config();
		erase_layer_pattern(j, true, true, true);
		ModelConfig cfg = flash_base_config(j);
		std::string err;
		CHECK(glm5_apply_hf_config(&j, &j, cfg, &err) == 0, err.c_str());
		CHECK(cfg.layer_kind(3u) == LayerKind::DsaMla && cfg.layer_kind(43u) == LayerKind::DsaMla &&
		      cfg.layer_kind(0u) == LayerKind::KdaLinearAttention && cfg.layer_kind(44u) == LayerKind::KdaLinearAttention,
		      "default every-fourth pattern");
	}
	std::printf("[PASS] GLM-5.3 layer-kind sources (layer_types, full_attn_layers, default pattern, MTP-inclusive lists)\n");
}

void test_glm5_config_rejections()
{
	struct Case {
		const char *what;
		std::function<void(JsonValue &)> mutate;
		int rc;
	};
	const std::vector<Case> cases = {
		{"layer_types contradicting full_attn_layers",
		 [](JsonValue &j) {
			 JsonValue types = JsonValue::make_array();
			 for (int l = 0; l < 45; l++)
				 types.push_back("linear_attention");
			 j["layer_types"] = std::move(types);
		 },
		 -EINVAL},
		{"kda_layers naming a DSA layer", [](JsonValue &j) { j["linear_attn_config"]["kda_layers"].push_back(3); }, -EINVAL},
		{"unknown layer type",
		 [](JsonValue &j) {
			 JsonValue types = JsonValue::make_array();
			 for (int l = 0; l < 45; l++)
				 types.push_back((l >= 3 && (l - 3) % 4 == 0) ? "deepseek_sparse_attention" : "gated_ssm");
			 j["layer_types"] = std::move(types);
		 },
		 -EINVAL},
		{"layer_types of the wrong length",
		 [](JsonValue &j) {
			 JsonValue types = JsonValue::make_array();
			 for (int l = 0; l < 20; l++)
				 types.push_back("linear_attention");
			 j["layer_types"] = std::move(types);
		 },
		 -EINVAL},
		{"a linear-attention MTP layer",
		 [](JsonValue &j) { j["layer_types"].push_back("linear_attention"); }, -EINVAL},
		{"full_attn_layers index out of range",
		 [](JsonValue &j) { j["linear_attn_config"]["full_attn_layers"].push_back(45); }, -EINVAL},
		{"mlp_layer_types contradicting first_k_dense_replace",
		 [](JsonValue &j) { j["mlp_layer_types"].as_array()[3] = "dense"; }, -EINVAL},
		{"unknown mlp layer type", [](JsonValue &j) { j["mlp_layer_types"].as_array()[0] = "expert_choice"; }, -EINVAL},
		{"a shared-index layer", [](JsonValue &j) { j["indexer_types"].as_array()[7] = "shared"; }, -ENOTSUP},
		{"missing linear_attn_config", [](JsonValue &j) { j.as_object().erase("linear_attn_config"); }, -EINVAL},
		{"zero KDA heads", [](JsonValue &j) { j["linear_attn_config"]["num_heads"] = 0; }, -EINVAL},
		{"zero KDA convolution kernel", [](JsonValue &j) { j["linear_attn_config"]["short_conv_kernel_size"] = 0; }, -EINVAL},
		{"non-negative gate lower bound", [](JsonValue &j) { j["linear_attn_config"]["gate_lower_bound"] = 0.0; }, -EINVAL},
		{"hc_mult of 1 is not a hyper-connection model", [](JsonValue &j) { j["hc_mult"] = 1; }, -EINVAL},
		{"missing index_n_heads", [](JsonValue &j) { j.as_object().erase("index_n_heads"); }, -EINVAL},
		{"index_topk not a multiple of index_kpool", [](JsonValue &j) { j["index_topk"] = 2050; }, -EINVAL},
		{"index_topk of zero", [](JsonValue &j) { j["index_topk"] = 0; }, -EINVAL},
		{"indexer without key compression", [](JsonValue &j) { j["index_kpool_compress"] = false; }, -ENOTSUP},
		{"indexer without tail retention", [](JsonValue &j) { j["index_kpool_always_select_tail"] = false; }, -ENOTSUP},
		{"MLA softmax scoring with noaux_tc", [](JsonValue &j) { j["scoring_func"] = "softmax"; }, -EINVAL},
		{"positional head wider than the indexer head (index_head_dim is 128)",
		 [](JsonValue &j) {
			 j["qk_rope_head_dim"] = 192;
			 j["mla_use_nope"] = false;
		 },
		 -EINVAL},
		{"YaRN scaling of the indexer's positional head",
		 [](JsonValue &j) {
			 j["qk_rope_head_dim"] = 8;
			 j["mla_use_nope"] = false;
			 JsonValue rs = JsonValue::make_object();
			 rs["type"] = "yarn";
			 rs["factor"] = 4.0;
			 rs["original_max_position_embeddings"] = 64;
			 j["rope_scaling"] = std::move(rs);
		 },
		 -ENOTSUP},
	};
	for (const Case &c : cases) {
		JsonValue j = flash_text_config();
		c.mutate(j);
		ModelConfig cfg = flash_base_config(flash_text_config());
		std::string err;
		const int rc = glm5_apply_hf_config(&j, &j, cfg, &err);
		if (rc != c.rc || err.empty()) {
			std::fprintf(stderr, "[FAIL] config rejection (%s): rc %d (want %d), err '%s'\n", c.what, rc, c.rc, err.c_str());
			g_fails++;
			return;
		}
	}

	/* An uncompressed indexer is fine when kpool is 1 (nothing to compress or retain); the indexer RoPE layout is a plain flag. */
	{
		JsonValue j = flash_text_config();
		j["index_kpool"] = 1;
		j["index_kpool_compress"] = false;
		j["index_kpool_always_select_tail"] = false;
		j["indexer_rope_interleave"] = false;
		ModelConfig cfg = flash_base_config(j);
		std::string err;
		CHECK(glm5_apply_hf_config(&j, &j, cfg, &err) == 0, err.c_str());
		CHECK(cfg.glm5.dsa.kpool == 1u && !cfg.glm5.dsa.compress && !cfg.glm5.dsa.always_select_tail, "kpool 1 indexer flags");
		CHECK(!cfg.glm5.dsa.rope_interleave, "indexer_rope_interleave is parsed");
	}

	/* The indexer rotates the first qk_rope_head_dim elements of its heads: exactly index_head_dim of them is the limit. */
	{
		JsonValue j = flash_text_config();
		j["qk_rope_head_dim"] = 128;
		j["mla_use_nope"] = false;
		ModelConfig cfg = flash_base_config(j);
		std::string err;
		CHECK(glm5_apply_hf_config(&j, &j, cfg, &err) == 0, err.c_str());
		CHECK(cfg.mla.rope_dim() == 128u && cfg.glm5.dsa.head_dim == 128u, "a positional head as wide as the indexer head is accepted");
	}
	std::printf("[PASS] GLM-5.3 config rejections\n");
}

/* The quantization probe asks hf_expected_in_dim_for_canonical for the input width of each projection by canonical name. */
void test_hf_expected_in_dim_for_glm5_names()
{
	JsonValue j = flash_text_config();
	ModelConfig cfg = flash_base_config(j);
	std::string err;
	CHECK(glm5_apply_hf_config(&j, &j, cfg, &err) == 0, err.c_str());
	const uint64_t D = cfg.d_model;
	struct Probe {
		const char *canon;
		uint64_t    want;
	};
	const Probe probes[] = {
		/* the key-pool gate is a [head_dim][d_model] projection whose canonical name carries no `.weight` */
		{"blk.3.indexer.index_kpool_compress_gate", D},
		{"blk.3.indexer.wk.weight", D},
		{"blk.3.indexer.weights_proj.weight", D},
		{"blk.3.indexer.wq_b.weight", cfg.mla.q_lora_rank},
		{"blk.0.kda_f_a.weight", D},
		{"blk.0.kda_g_a.weight", D},
		{"blk.0.kda_b.weight", D},
		{"blk.0.kda_f_b.weight", cfg.glm5.kda.head_dim},
		{"blk.0.kda_g_b.weight", cfg.glm5.kda.head_dim},
		{"blk.0.attn_output.weight", cfg.glm5.kda.width()},                                    /* KDA: the heads' values */
		{"blk.3.attn_output.weight", static_cast<uint64_t>(cfg.n_heads) * cfg.mla.v_head_dim}, /* DSA: MLA heads */
		{"blk.45.nextn.eh_proj.weight", 2u * D},
		{"blk.3.indexer.k_norm.weight", 0u}, /* a norm vector has no quantized input width */
	};
	for (const Probe &pr : probes) {
		const uint64_t got = hf_expected_in_dim_for_canonical(pr.canon, cfg);
		if (got != pr.want) {
			std::fprintf(stderr, "[FAIL] hf_expected_in_dim_for_canonical('%s') = %llu (want %llu)\n", pr.canon,
				     static_cast<unsigned long long>(got), static_cast<unsigned long long>(pr.want));
			g_fails++;
			return;
		}
	}
	std::printf("[PASS] expected input widths of the GLM-5.3 projections by canonical name (%zu probes)\n",
		    sizeof(probes) / sizeof(probes[0]));
}

/* ------------------------------------------------------------------------- */
/* Synthetic GLM-5.3-Flash checkpoints                                       */
/* ------------------------------------------------------------------------- */

enum class QuantKind { None, Mlx4 };
enum class Layout { Original, MlxLm };

float bf16_round(float x)
{
	return bf16_to_f32(f32_to_bf16(x));
}

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() / ("cinder_glm5_test_" + tag + "_" + std::to_string(getpid()));
		fs::remove_all(path);
		fs::create_directories(path);
	}
	~TempDir() { fs::remove_all(path); }
};

struct SynthCfg {
	uint32_t D = 64u, vocab = 48u;
	uint32_t layers = 4u, first_dense = 2u;
	std::vector<uint8_t> dsa_layer = {0u, 1u, 0u, 1u}; /* per trunk layer: 1 = DSA-MLA, 0 = KDA */
	uint32_t hc = 4u, sinkhorn = 6u;
	float    hc_eps = 1e-6f, rms_eps = 1e-5f;
	/* Kimi Delta Attention */
	uint32_t kh = 2u, kd = 32u, conv = 4u;
	float    lb = -5.0f;
	/* MLA geometry of the DSA layers (rope == 0: NoPE, the GLM-5.3-Flash configuration) */
	uint32_t H = 4u, nope = 32u, v = 32u, kvl = 32u, qlora = 32u, rope = 0u;
	float    rope_theta = 10000.0f;
	/* DSA indexer */
	uint32_t ih = 4u, id = 32u, kpool = 2u, topk = 64u;
	bool     compress = true; /* index_kpool_compress; false: an uncompressed indexer (kpool 1) with no key-pool tensors */
	/* MoE */
	uint32_t dense_ff = 64u, n_exp = 8u, top_k = 2u, d_ff_exp = 32u, n_shared = 1u;
	float    routed_scale = 1.7f;
	bool     norm_topk = true;
	float    swiglu_limit = 2.0f;
	bool     mtp = true, tied = false, presplit_kv_b = false;
	Layout   layout = Layout::Original;
	bool     wrapped = true; /* text_config wrapper (glm5_next) vs the flat glm5_next_text config */

	uint32_t kw() const { return kh * kd; }
	uint32_t dq() const { return nope + rope; }
	uint32_t row() const { return kvl + rope; }
	uint32_t d_ff_shared() const { return d_ff_exp * n_shared; }
	/* qk_head_dim ^ -0.5 (no YaRN), written independently of the library. */
	float    attn_scale() const { return static_cast<float>(1.0 / std::sqrt(static_cast<double>(dq()))); }
	bool     is_dsa(uint32_t l) const { return dsa_layer[l] != 0u; }
};

/* A weight matrix [rows][cols]: `w` holds exactly what the loader will reconstruct. */
struct Mat {
	uint32_t rows = 0u, cols = 0u;
	std::vector<float> w;
	QuantKind kind = QuantKind::None;
	std::vector<uint32_t> mlx_w;        /* MLX 4-bit codes, 8 per word, [rows][cols / 8] */
	std::vector<uint16_t> mlx_s, mlx_b; /* MLX bf16 scales / biases, [rows][cols / 32] */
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
			x = bf16_round(u(rng));
		return m;
	}
	std::uniform_int_distribution<int> c4(0, 15);
	const uint32_t groups = cols / 32u;
	m.mlx_w.assign(static_cast<size_t>(rows) * (cols / 8u), 0u);
	m.mlx_s.resize(static_cast<size_t>(rows) * groups);
	m.mlx_b.resize(static_cast<size_t>(rows) * groups);
	for (uint32_t r = 0u; r < rows; r++) {
		for (uint32_t g = 0u; g < groups; g++) {
			const float j = jit(rng);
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
	return m;
}

/* Row-wise concatenation of same-shaped matrices: the stacked-experts tensor of an mlx-lm checkpoint. */
Mat stack_mats(const std::vector<Mat> &ms)
{
	Mat s;
	s.rows = 0u;
	s.cols = ms[0].cols;
	s.kind = ms[0].kind;
	for (const Mat &m : ms) {
		s.rows += m.rows;
		s.w.insert(s.w.end(), m.w.begin(), m.w.end());
		s.mlx_w.insert(s.mlx_w.end(), m.mlx_w.begin(), m.mlx_w.end());
		s.mlx_s.insert(s.mlx_s.end(), m.mlx_s.begin(), m.mlx_s.end());
		s.mlx_b.insert(s.mlx_b.end(), m.mlx_b.begin(), m.mlx_b.end());
	}
	return s;
}

std::vector<float> norm_vec(std::mt19937 &rng, size_t n)
{
	std::uniform_real_distribution<float> u(-0.25f, 0.25f);
	std::vector<float> v(n);
	for (float &x : v)
		x = bf16_round(1.0f + u(rng));
	return v;
}

std::vector<float> small_vec(std::mt19937 &rng, size_t n, float amp)
{
	std::uniform_real_distribution<float> u(-amp, amp);
	std::vector<float> v(n);
	for (float &x : v)
		x = bf16_round(u(rng));
	return v;
}

struct HcW {
	std::vector<float> fn, base, scale;
};

struct KdaW {
	Mat q, k, v, f_a, f_b, g_a, g_b, b, o;
	std::vector<float> conv_q, conv_k, conv_v; /* [width][conv] taps, oldest first */
	std::vector<float> a_log, dt_bias, o_norm;
};

struct DsaW {
	Mat q_a, q_b, kv_a, kv_b, embed_q, unembed_out, o;
	std::vector<float> q_a_norm, kv_a_norm;
	Mat wq_b, wk, wproj, gate;                 /* indexer; `gate` is index_kpool_compress_gate [id][D], never quantized */
	std::vector<float> k_norm_w, k_norm_b, ape; /* ape [kpool][id] */
};

struct FfnW {
	bool moe = false;
	Mat gate, up, down;
	Mat router; /* [E][D], never quantized */
	std::vector<float> router_bias;
	std::vector<Mat> exp_gate, exp_up, exp_down;
	Mat sh_gate, sh_up, sh_down;
};

struct SynthLayer {
	bool dsa = false;
	std::vector<float> attn_norm, ffn_norm;
	HcW hc_attn, hc_ffn; /* empty for the MTP layer */
	KdaW kda;
	DsaW mla;
	FfnW ffn;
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

HcW gen_hc(const SynthCfg &c, std::mt19937 &rng)
{
	HcW h;
	const uint32_t rows = (2u + c.hc) * c.hc;
	h.fn    = small_vec(rng, static_cast<size_t>(rows) * c.hc * c.D, 1.0f / 16.0f);
	h.base  = small_vec(rng, rows, 1.0f);
	std::uniform_real_distribution<float> us(0.3f, 1.2f);
	h.scale = {bf16_round(us(rng)), bf16_round(us(rng)), bf16_round(us(rng))};
	return h;
}

FfnW gen_ffn(const SynthCfg &c, std::mt19937 &rng, QuantKind qk, bool moe)
{
	auto amp = [](uint32_t in) { return 1.7f / std::sqrt(static_cast<float>(in)); };
	FfnW f;
	f.moe = moe;
	if (!moe) {
		f.gate = gen_mat(rng, c.dense_ff, c.D, amp(c.D), qk);
		f.up   = gen_mat(rng, c.dense_ff, c.D, amp(c.D), qk);
		f.down = gen_mat(rng, c.D, c.dense_ff, amp(c.dense_ff), qk);
		return f;
	}
	f.router = gen_mat(rng, c.n_exp, c.D, 3.0f / std::sqrt(static_cast<float>(c.D)), QuantKind::None);
	f.router_bias = small_vec(rng, c.n_exp, 0.4f);
	for (uint32_t e = 0u; e < c.n_exp; e++) {
		f.exp_gate.push_back(gen_mat(rng, c.d_ff_exp, c.D, amp(c.D), qk));
		f.exp_up.push_back(gen_mat(rng, c.d_ff_exp, c.D, amp(c.D), qk));
		f.exp_down.push_back(gen_mat(rng, c.D, c.d_ff_exp, amp(c.d_ff_exp), qk));
	}
	f.sh_gate = gen_mat(rng, c.d_ff_shared(), c.D, amp(c.D), qk);
	f.sh_up   = gen_mat(rng, c.d_ff_shared(), c.D, amp(c.D), qk);
	f.sh_down = gen_mat(rng, c.D, c.d_ff_shared(), amp(c.d_ff_shared()), qk);
	return f;
}

SynthLayer gen_layer(const SynthCfg &c, std::mt19937 &rng, QuantKind qk, bool dsa, bool moe, bool with_hc)
{
	auto amp = [](uint32_t in) { return 1.7f / std::sqrt(static_cast<float>(in)); };
	SynthLayer L;
	L.dsa       = dsa;
	L.attn_norm = norm_vec(rng, c.D);
	L.ffn_norm  = norm_vec(rng, c.D);
	if (with_hc) {
		L.hc_attn = gen_hc(c, rng);
		L.hc_ffn  = gen_hc(c, rng);
	}
	if (!dsa) {
		KdaW &k = L.kda;
		k.q = gen_mat(rng, c.kw(), c.D, amp(c.D), qk);
		k.k = gen_mat(rng, c.kw(), c.D, amp(c.D), qk);
		k.v = gen_mat(rng, c.kw(), c.D, amp(c.D), qk);
		k.f_a = gen_mat(rng, c.kd, c.D, amp(c.D), qk);
		k.f_b = gen_mat(rng, c.kw(), c.kd, 2.5f * amp(c.kd), qk);
		k.g_a = gen_mat(rng, c.kd, c.D, amp(c.D), qk);
		k.g_b = gen_mat(rng, c.kw(), c.kd, 2.5f * amp(c.kd), qk);
		k.b   = gen_mat(rng, c.kh, c.D, 2.0f * amp(c.D), qk);
		k.o   = gen_mat(rng, c.D, c.kw(), amp(c.kw()), qk);
		k.conv_q = small_vec(rng, static_cast<size_t>(c.kw()) * c.conv, 0.8f);
		k.conv_k = small_vec(rng, static_cast<size_t>(c.kw()) * c.conv, 0.8f);
		k.conv_v = small_vec(rng, static_cast<size_t>(c.kw()) * c.conv, 0.8f);
		k.a_log    = small_vec(rng, c.kh, 0.7f);
		k.dt_bias  = small_vec(rng, c.kw(), 1.0f);
		k.o_norm   = norm_vec(rng, c.kd);
	} else {
		DsaW &m = L.mla;
		m.q_a      = gen_mat(rng, c.qlora, c.D, amp(c.D), qk);
		m.q_a_norm = norm_vec(rng, c.qlora);
		m.q_b      = gen_mat(rng, c.H * c.dq(), c.qlora, amp(c.qlora), qk);
		m.kv_a      = gen_mat(rng, c.row(), c.D, amp(c.D), qk);
		m.kv_a_norm = norm_vec(rng, c.kvl);
		m.kv_b      = gen_mat(rng, c.H * (c.nope + c.v), c.kvl, amp(c.kvl), qk);
		if (c.presplit_kv_b) {
			/* mlx-lm splits kv_b per head: embed_q[h] = W_UK[h]^T ([kv_lora][nope]), unembed_out[h] = W_UV[h] ([v][kv_lora]). */
			m.embed_q     = gen_mat(rng, c.H * c.kvl, c.nope, amp(c.nope), qk);
			m.unembed_out = gen_mat(rng, c.H * c.v, c.kvl, amp(c.kvl), qk);
			for (uint32_t h = 0u; h < c.H; h++) {
				for (uint32_t j = 0u; j < c.kvl; j++) {
					for (uint32_t i = 0u; i < c.nope; i++)
						m.kv_b.w[(static_cast<size_t>(h) * (c.nope + c.v) + i) * c.kvl + j] =
							m.embed_q.w[(static_cast<size_t>(h) * c.kvl + j) * c.nope + i];
					for (uint32_t i = 0u; i < c.v; i++)
						m.kv_b.w[(static_cast<size_t>(h) * (c.nope + c.v) + c.nope + i) * c.kvl + j] =
							m.unembed_out.w[(static_cast<size_t>(h) * c.v + i) * c.kvl + j];
				}
			}
		}
		m.o       = gen_mat(rng, c.D, c.H * c.v, amp(c.H * c.v), qk);
		m.wq_b    = gen_mat(rng, c.ih * c.id, c.qlora, 2.0f * amp(c.qlora), qk);
		m.wk      = gen_mat(rng, c.id, c.D, amp(c.D), qk);
		m.wproj   = gen_mat(rng, c.ih, c.D, 4.0f * amp(c.D), qk);
		m.gate    = gen_mat(rng, c.id, c.D, 2.0f * amp(c.D), QuantKind::None);
		m.k_norm_w = norm_vec(rng, c.id);
		m.k_norm_b = small_vec(rng, c.id, 0.3f);
		m.ape      = small_vec(rng, static_cast<size_t>(c.kpool) * c.id, 1.0f);
	}
	L.ffn = gen_ffn(c, rng, qk, moe);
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
		m.layers.push_back(gen_layer(c, rng, qk, c.is_dsa(l), l >= c.first_dense, true));
	if (c.mtp) {
		m.mtp       = gen_layer(c, rng, qk, true, true, false);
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

/* ---- safetensors writer ---------------------------------------------------- */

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

/* A float tensor of any shape as BF16 (every small tensor is generated bf16-representable) or F32. */
void sf_floats(std::vector<SfTensor> &ts, const std::string &name, const std::vector<float> &v,
	       std::vector<uint64_t> shape, bool f32 = false)
{
	SfTensor t;
	t.name  = name;
	t.shape = std::move(shape);
	if (f32) {
		t.dtype = "F32";
		t.bytes = f32_bytes(v);
	} else {
		t.dtype = "BF16";
		t.bytes.resize(v.size() * 2u);
		for (size_t i = 0u; i < v.size(); i++) {
			const uint16_t h = f32_to_bf16(v[i]);
			std::memcpy(t.bytes.data() + i * 2u, &h, 2u);
		}
	}
	ts.push_back(std::move(t));
}

void sf_vec(std::vector<SfTensor> &ts, const std::string &name, const std::vector<float> &v)
{
	sf_floats(ts, name, v, {v.size()});
}

/* `heads` stacked matrices as one tensor [heads][rows / heads][cols] (heads == 0: a plain 2D matrix). */
void sf_mat_n(std::vector<SfTensor> &ts, const std::string &stem, const Mat &m, uint32_t heads)
{
	const uint64_t per = heads ? m.rows / heads : m.rows;
	auto shape = [&](uint64_t cols) {
		return heads ? std::vector<uint64_t>{heads, per, cols} : std::vector<uint64_t>{per, cols};
	};
	if (m.kind == QuantKind::Mlx4) {
		SfTensor w;
		w.name  = stem + ".weight";
		w.dtype = "U32";
		w.shape = shape(m.cols / 8u);
		w.bytes.resize(m.mlx_w.size() * 4u);
		std::memcpy(w.bytes.data(), m.mlx_w.data(), w.bytes.size());
		ts.push_back(std::move(w));
		for (int which = 0; which < 2; which++) {
			const std::vector<uint16_t> &src = which == 0 ? m.mlx_s : m.mlx_b;
			SfTensor t;
			t.name  = stem + (which == 0 ? ".scales" : ".biases");
			t.dtype = "BF16";
			t.shape = shape(m.cols / 32u);
			t.bytes.resize(src.size() * 2u);
			std::memcpy(t.bytes.data(), src.data(), t.bytes.size());
			ts.push_back(std::move(t));
		}
		return;
	}
	sf_floats(ts, stem + ".weight", m.w, shape(m.cols), /*f32=*/true);
}

void sf_mat(std::vector<SfTensor> &ts, const std::string &stem, const Mat &m)
{
	sf_mat_n(ts, stem, m, 0u);
}

/* One hyper-connection parameter set: original `hc_attn_fn` / mlx-lm `attn_hc.fn` names. */
void sf_hc(std::vector<SfTensor> &ts, const SynthCfg &c, const std::string &p, const char *site, const HcW &h)
{
	const bool mlx = c.layout == Layout::MlxLm;
	const std::string base = mlx ? p + site + "_hc." : p + "hc_" + site + "_";
	const uint64_t rows = (2u + c.hc) * c.hc;
	sf_floats(ts, base + "fn", h.fn, {rows, static_cast<uint64_t>(c.hc) * c.D});
	sf_vec(ts, base + "base", h.base);
	sf_vec(ts, base + "scale", h.scale);
}

void sf_ffn(std::vector<SfTensor> &ts, const SynthCfg &c, const std::string &p, const FfnW &f)
{
	if (!f.moe) {
		sf_mat(ts, p + "mlp.gate_proj", f.gate);
		sf_mat(ts, p + "mlp.up_proj", f.up);
		sf_mat(ts, p + "mlp.down_proj", f.down);
		return;
	}
	sf_mat(ts, p + "mlp.gate", f.router);
	sf_vec(ts, p + "mlp.gate.e_score_correction_bias", f.router_bias);
	if (c.layout == Layout::MlxLm) {
		sf_mat_n(ts, p + "mlp.switch_mlp.gate_proj", stack_mats(f.exp_gate), c.n_exp);
		sf_mat_n(ts, p + "mlp.switch_mlp.up_proj", stack_mats(f.exp_up), c.n_exp);
		sf_mat_n(ts, p + "mlp.switch_mlp.down_proj", stack_mats(f.exp_down), c.n_exp);
	} else {
		for (uint32_t e = 0u; e < c.n_exp; e++) {
			const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
			sf_mat(ts, ep + "gate_proj", f.exp_gate[e]);
			sf_mat(ts, ep + "up_proj", f.exp_up[e]);
			sf_mat(ts, ep + "down_proj", f.exp_down[e]);
		}
	}
	sf_mat(ts, p + "mlp.shared_experts.gate_proj", f.sh_gate);
	sf_mat(ts, p + "mlp.shared_experts.up_proj", f.sh_up);
	sf_mat(ts, p + "mlp.shared_experts.down_proj", f.sh_down);
}

/* `p` is the layer prefix; the MTP block is the layer after the trunk (original) or `mtp.0.block.` (mlx-lm). */
void sf_layer(std::vector<SfTensor> &ts, const SynthCfg &c, const SynthLayer &L, const std::string &p, bool with_hc)
{
	const bool mlx = c.layout == Layout::MlxLm;
	sf_vec(ts, p + "input_layernorm.weight", L.attn_norm);
	sf_vec(ts, p + "post_attention_layernorm.weight", L.ffn_norm);
	if (with_hc) {
		sf_hc(ts, c, p, "attn", L.hc_attn);
		sf_hc(ts, c, p, "ffn", L.hc_ffn);
	}
	const std::string a = p + "self_attn.";
	if (!L.dsa) {
		const KdaW &k = L.kda;
		sf_mat(ts, a + "q_proj", k.q);
		sf_mat(ts, a + "k_proj", k.k);
		sf_mat(ts, a + "v_proj", k.v);
		sf_mat(ts, a + "o_proj", k.o);
		sf_mat(ts, a + "g_a_proj", k.g_a);
		sf_mat(ts, a + "g_b_proj", k.g_b);
		sf_mat(ts, a + "b_proj", k.b);
		sf_vec(ts, a + "o_norm.weight", k.o_norm);
		const std::string f = mlx ? a + "forget_gate." : a;
		sf_mat(ts, f + "f_a_proj", k.f_a);
		sf_mat(ts, f + "f_b_proj", k.f_b);
		sf_floats(ts, f + "A_log", k.a_log, mlx ? std::vector<uint64_t>{c.kh} : std::vector<uint64_t>{1u, 1u, c.kh, 1u}, /*f32=*/true);
		sf_vec(ts, f + "dt_bias", k.dt_bias);
		const uint64_t W = c.kw();
		if (mlx) {
			std::vector<float> fused(k.conv_q);
			fused.insert(fused.end(), k.conv_k.begin(), k.conv_k.end());
			fused.insert(fused.end(), k.conv_v.begin(), k.conv_v.end());
			sf_floats(ts, a + "conv1d.weight", fused, {3u * W, c.conv, 1u});
		} else {
			sf_floats(ts, a + "q_conv1d.weight", k.conv_q, {W, 1u, c.conv});
			sf_floats(ts, a + "k_conv1d.weight", k.conv_k, {W, 1u, c.conv});
			sf_floats(ts, a + "v_conv1d.weight", k.conv_v, {W, 1u, c.conv});
		}
	} else {
		const DsaW &m = L.mla;
		sf_mat(ts, a + "q_a_proj", m.q_a);
		sf_vec(ts, a + "q_a_layernorm.weight", m.q_a_norm);
		sf_mat(ts, a + "q_b_proj", m.q_b);
		sf_mat(ts, a + "kv_a_proj_with_mqa", m.kv_a);
		sf_vec(ts, a + "kv_a_layernorm.weight", m.kv_a_norm);
		if (c.presplit_kv_b) {
			sf_mat_n(ts, a + "embed_q", m.embed_q, c.H);
			sf_mat_n(ts, a + "unembed_out", m.unembed_out, c.H);
		} else {
			sf_mat(ts, a + "kv_b_proj", m.kv_b);
		}
		sf_mat(ts, a + "o_proj", m.o);
		const std::string ix = a + "indexer.";
		sf_mat(ts, ix + "wq_b", m.wq_b);
		sf_mat(ts, ix + "wk", m.wk);
		sf_mat(ts, ix + "weights_proj", m.wproj);
		sf_vec(ts, ix + "k_norm.weight", m.k_norm_w);
		sf_vec(ts, ix + "k_norm.bias", m.k_norm_b);
		if (c.compress) {
			sf_floats(ts, ix + "index_kpool_compress_ape", m.ape, {c.kpool, c.id});
			sf_floats(ts, ix + "index_kpool_compress_gate", m.gate.w, {c.id, c.D});
		}
	}
	sf_ffn(ts, c, p, L.ffn);
}

JsonValue hf_config_json(const SynthCfg &c, QuantKind qk)
{
	JsonValue t = JsonValue::make_object();
	t["model_type"] = "glm5_next_text";
	t["vocab_size"] = static_cast<int64_t>(c.vocab);
	t["hidden_size"] = static_cast<int64_t>(c.D);
	t["intermediate_size"] = static_cast<int64_t>(c.dense_ff);
	t["moe_intermediate_size"] = static_cast<int64_t>(c.d_ff_exp);
	t["num_hidden_layers"] = static_cast<int64_t>(c.layers);
	t["num_attention_heads"] = static_cast<int64_t>(c.H);
	t["num_key_value_heads"] = static_cast<int64_t>(c.H);
	t["head_dim"] = 0;
	t["n_routed_experts"] = static_cast<int64_t>(c.n_exp);
	t["n_shared_experts"] = static_cast<int64_t>(c.n_shared);
	t["num_experts_per_tok"] = static_cast<int64_t>(c.top_k);
	t["first_k_dense_replace"] = static_cast<int64_t>(c.first_dense);
	t["n_group"] = 1;
	t["topk_group"] = 1;
	t["routed_scaling_factor"] = static_cast<double>(c.routed_scale);
	t["norm_topk_prob"] = c.norm_topk;
	t["scoring_func"] = "sigmoid";
	t["topk_method"] = "noaux_tc";
	if (c.swiglu_limit > 0.0f)
		t["swiglu_limit"] = static_cast<double>(c.swiglu_limit);
	t["q_lora_rank"] = static_cast<int64_t>(c.qlora);
	t["kv_lora_rank"] = static_cast<int64_t>(c.kvl);
	t["qk_nope_head_dim"] = static_cast<int64_t>(c.nope);
	t["v_head_dim"] = static_cast<int64_t>(c.v);
	t["qk_rope_head_dim"] = static_cast<int64_t>(c.rope);
	if (c.rope == 0u)
		t["mla_use_nope"] = true;
	t["rope_theta"] = static_cast<double>(c.rope_theta);
	t["index_n_heads"] = static_cast<int64_t>(c.ih);
	t["index_head_dim"] = static_cast<int64_t>(c.id);
	t["index_topk"] = static_cast<int64_t>(c.topk);
	t["index_kpool"] = static_cast<int64_t>(c.kpool);
	t["index_kpool_compress"] = c.compress;
	t["index_kpool_always_select_tail"] = true;
	t["index_share_for_mtp_iteration"] = true;
	t["indexer_rope_interleave"] = true;
	t["mhc"] = true;
	t["hc_mult"] = static_cast<int64_t>(c.hc);
	t["hc_eps"] = static_cast<double>(c.hc_eps);
	t["hc_sinkhorn_iters"] = static_cast<int64_t>(c.sinkhorn);
	t["rms_norm_eps"] = static_cast<double>(c.rms_eps);
	t["max_position_embeddings"] = 256;
	t["tie_word_embeddings"] = c.tied;
	t["num_nextn_predict_layers"] = static_cast<int64_t>(c.mtp ? 1 : 0);

	JsonValue lac = JsonValue::make_object();
	lac["num_heads"] = static_cast<int64_t>(c.kh);
	lac["head_dim"] = static_cast<int64_t>(c.kd);
	lac["short_conv_kernel_size"] = static_cast<int64_t>(c.conv);
	lac["gate_lower_bound"] = static_cast<double>(c.lb);
	JsonValue full = JsonValue::make_array(), kda = JsonValue::make_array();
	JsonValue types = JsonValue::make_array(), mlp = JsonValue::make_array(), indexer = JsonValue::make_array();
	for (uint32_t l = 0u; l < c.layers; l++) {
		(c.is_dsa(l) ? full : kda).push_back(static_cast<int64_t>(l));
		types.push_back(c.is_dsa(l) ? "deepseek_sparse_attention" : "linear_attention");
		mlp.push_back(l < c.first_dense ? "dense" : "sparse");
		indexer.push_back("full");
	}
	lac["full_attn_layers"] = std::move(full);
	lac["kda_layers"] = std::move(kda);
	t["linear_attn_config"] = std::move(lac);
	t["layer_types"] = std::move(types);
	t["mlp_layer_types"] = std::move(mlp);
	t["indexer_types"] = std::move(indexer);

	JsonValue root;
	if (c.wrapped) {
		root = JsonValue::make_object();
		root["model_type"] = "glm5_next";
		root["tie_word_embeddings"] = c.tied;
		root["text_config"] = std::move(t);
	} else {
		root = std::move(t);
	}
	if (qk == QuantKind::Mlx4) {
		JsonValue q = JsonValue::make_object();
		q["bits"] = 4;
		q["group_size"] = 32;
		root["quantization"] = std::move(q);
	}
	return root;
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
		   const std::function<void(std::vector<SfTensor> &)> &mutate = nullptr, bool mtp_only = false)
{
	const SynthCfg &c = m.c;
	const bool mlx = c.layout == Layout::MlxLm;
	const std::string root = mlx ? "language_model.model." : "model.language_model.";
	std::vector<SfTensor> ts;
	sf_mat(ts, root + "embed_tokens", m.embed);
	sf_vec(ts, root + "norm.weight", m.out_norm);
	if (!c.tied)
		sf_mat(ts, mlx ? "language_model.lm_head" : "lm_head", m.lm_head);
	for (uint32_t l = 0u; !mtp_only && l < c.layers; l++)
		sf_layer(ts, c, m.layers[l], root + "layers." + std::to_string(l) + ".", true);
	if (c.mtp) {
		if (mlx) {
			const std::string p = "language_model.mtp.0.";
			sf_layer(ts, c, m.mtp, p + "block.", false);
			sf_mat(ts, p + "eh_proj", m.eh);
			sf_vec(ts, p + "enorm.weight", m.enorm);
			sf_vec(ts, p + "hnorm.weight", m.hnorm);
			sf_vec(ts, p + "norm.weight", m.head_norm);
		} else {
			const std::string p = root + "layers." + std::to_string(c.layers) + ".";
			sf_layer(ts, c, m.mtp, p, false);
			sf_mat(ts, p + "eh_proj", m.eh);
			sf_vec(ts, p + "enorm.weight", m.enorm);
			sf_vec(ts, p + "hnorm.weight", m.hnorm);
			sf_vec(ts, p + "shared_head.norm.weight", m.head_norm);
			/* Duplicates of the trunk embedding / head the loader must ignore. */
			sf_mat(ts, p + "embed_tokens", m.embed);
			sf_mat(ts, p + "shared_head.head", m.lm_head);
		}
	}
	if (mutate)
		mutate(ts);
	write_safetensors_file(dir / "model.safetensors", ts);
	write_text(dir / "config.json", json_stringify(cfg_override ? *cfg_override : hf_config_json(c, qk)));
	write_tiny_tokenizer(dir, c.vocab);
}

/* ------------------------------------------------------------------------- */
/* Config and manifest wiring                                                */
/* ------------------------------------------------------------------------- */

/* Field-by-field check of a parsed ModelConfig against the synthetic definition. */
bool config_matches(const ModelConfig &cfg, const SynthCfg &c, const char *what)
{
	auto bad = [&](const char *field) {
		std::fprintf(stderr, "[FAIL] %s: ModelConfig.%s mismatch\n", what, field);
		g_fails++;
		return false;
	};
	if (cfg.arch != ArchKind::Glm5Next || !cfg.is_glm5())          return bad("arch");
	if (cfg.n_layers != c.layers || cfg.layer_kinds.size() != c.layers) return bad("n_layers");
	if (cfg.n_mtp_layers != (c.mtp ? 1u : 0u))                    return bad("n_mtp_layers");
	if (cfg.d_model != c.D || cfg.vocab_size != c.vocab)          return bad("d_model/vocab_size");
	if (cfg.n_heads != c.H || cfg.n_kv_heads != 1u)               return bad("n_heads/n_kv_heads");
	if (cfg.head_dim != c.dq() || cfg.rotary_dim != c.rope)       return bad("head_dim/rotary_dim");
	if (cfg.hc_mult != c.hc || !cfg.has_mhc() || cfg.mhc_variant != MhcVariant::Glm5Next) return bad("hc");
	if (cfg.tied_embeddings != c.tied)                            return bad("tied_embeddings");
	if (cfg.d_ff != c.dense_ff)                                   return bad("d_ff");
	if (std::fabs(cfg.rms_eps - c.rms_eps) > 1e-9f)               return bad("rms_eps");
	if (std::fabs(cfg.rope_theta - c.rope_theta) > 1e-3f)         return bad("rope_theta");
	for (uint32_t l = 0u; l < c.layers; l++) {
		if (cfg.layer_kind(l) != (c.is_dsa(l) ? LayerKind::DsaMla : LayerKind::KdaLinearAttention))
			return bad("layer_kinds");
	}
	const MlaParams &p = cfg.mla;
	if (p.q_lora_rank != c.qlora || p.kv_lora_rank != c.kvl)      return bad("mla ranks");
	if (p.qk_nope_head_dim != c.nope || p.v_head_dim != c.v)      return bad("mla nope/v");
	if (p.rope_dim() != c.rope || p.mla_use_nope != (c.rope == 0u)) return bad("mla rope");
	if (p.kv_row_elems() != c.row())                              return bad("mla row");
	if (std::fabs(p.attn_scale - c.attn_scale()) > 1e-6f)         return bad("mla attn_scale");
	const KdaParams &k = cfg.glm5.kda;
	if (k.num_heads != c.kh || k.head_dim != c.kd || k.conv_kernel != c.conv || k.gate_lower_bound != c.lb)
		return bad("kda");
	const DsaIndexerParams &d = cfg.glm5.dsa;
	if (d.n_heads != c.ih || d.head_dim != c.id || d.kpool != c.kpool || d.topk != c.topk) return bad("dsa");
	if (d.compress != c.compress || !d.always_select_tail || !d.rope_interleave || !d.share_for_mtp) return bad("dsa flags");
	if (cfg.glm5.sinkhorn_iters != c.sinkhorn || cfg.glm5.hc_eps != c.hc_eps)              return bad("sinkhorn");
	if (cfg.n_experts != c.n_exp || cfg.n_experts_used != c.top_k || cfg.d_ff_expert != c.d_ff_exp) return bad("experts");
	if (cfg.d_ff_shared != c.d_ff_shared() || !cfg.has_shared_expert) return bad("shared expert");
	if (cfg.first_k_dense_replace != c.first_dense)               return bad("first_k_dense_replace");
	if (cfg.n_group != 1u || cfg.topk_group != 1u)                return bad("groups");
	if (std::fabs(cfg.routed_scaling_factor - c.routed_scale) > 1e-6f || cfg.norm_topk_prob != c.norm_topk)
		return bad("routing scale / norm");
	if (!cfg.moe_router_sigmoid || !cfg.has_router_bias)          return bad("noaux_tc sigmoid gating");
	if (std::fabs(cfg.swiglu_limit - c.swiglu_limit) > 1e-6f)     return bad("swiglu_limit");
	return true;
}

struct OpenedStore {
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
};

bool open_synth(const std::string &path, OpenedStore &o)
{
	std::string err;
	if (open_model_store(path, o.store, &err) != 0 || o.store->parse_model_config(o.cfg, &err) != 0) {
		std::fprintf(stderr, "[FAIL] cannot open '%s': %s\n", path.c_str(), err.c_str());
		g_fails++;
		return false;
	}
	return true;
}

void test_hf_config_end_to_end()
{
	TempDir td("hf_cfg");
	for (int variant = 0; variant < 5; variant++) {
		SynthCfg c;
		QuantKind qk = QuantKind::None;
		if (variant == 1) { /* the flat text config and mlx-lm tensor names */
			c.wrapped = false;
			c.layout = Layout::MlxLm;
			c.tied = true;
		} else if (variant == 2) { /* 4-bit affine, a different Sinkhorn depth and indexer shape */
			qk = QuantKind::Mlx4;
			c.sinkhorn = 20u;
			c.kpool = 4u;
			c.topk = 8u;
			c.ih = 2u;
		} else if (variant == 3) { /* a RoPE branch next to the latent row */
			c.rope = 8u;
			c.mtp = false;
		} else if (variant == 4) { /* two shared experts, no clamp, one dense layer */
			c.n_shared = 2u;
			c.swiglu_limit = 0.0f;
			c.first_dense = 1u;
			c.hc = 2u;
		}
		const SynthModel m = gen_model(c, 700u + static_cast<uint32_t>(variant), qk);
		const fs::path dir = td.path / ("m" + std::to_string(variant));
		fs::create_directories(dir);
		write_mlx_dir(m, dir, qk);
		OpenedStore o;
		if (!open_synth(dir.string(), o))
			return;
		const std::string what = "HF variant " + std::to_string(variant);
		if (!config_matches(o.cfg, c, what.c_str()))
			return;
		CHECK(o.cfg.arch_name == "glm5_next_text", "arch_name keeps the text model_type");
	}
	std::printf("[PASS] glm5_next / glm5_next_text HF config from synthetic checkpoints (5 variants)\n");
}

bool manifest_matches(const OpenedStore &o, const SynthCfg &c, const char *what)
{
	auto bad = [&](const char *field) {
		std::fprintf(stderr, "[FAIL] %s: manifest %s mismatch\n", what, field);
		g_fails++;
		return false;
	};
	ExpertSlice slice;
	slice.load_mtp = c.mtp;
	WeightLoadPlan plan{0u, o.cfg.n_layers, true, true, slice};
	ModelWeightManifest man;
	const int rc = resolve_model_weights(*o.store, o.cfg, plan, man);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] %s: resolve_model_weights -> %d\n", what, rc);
		g_fails++;
		return false;
	}
	const bool mlx = c.layout == Layout::MlxLm;
	const uint64_t rows = (2u + c.hc) * c.hc, flat = static_cast<uint64_t>(c.hc) * c.D;
	if (!man.token_embd || !man.lm_head || !man.output_norm || man.hc_head.valid) return bad("embed / head / output norm");
	if (man.has_any_linear || !man.has_any_kda || !man.has_any_dsa || !man.has_any_mla || !man.has_any_moe) return bad("aggregate flags");
	if (man.layers.size() != c.layers)                                             return bad("layer count");

	auto hc_ok = [&](const Glm5HcWeightManifest &h) {
		return h.valid && h.fn && h.base && h.scale && h.fn->ndims == 2u && h.fn->dims[0] == flat && h.fn->dims[1] == rows &&
		       h.base->nelements() == rows && h.scale->nelements() == 3u;
	};
	auto mat_ok = [&](const TensorView *t, uint64_t in, uint64_t out) {
		return t && t->ndims == 2u && t->dims[0] == in && t->dims[1] == out;
	};
	auto mla_ok = [&](const MlaAttnWeightManifest &a) {
		if (!a.present || !a.has_q_lora || !a.q_a || !a.q_a_norm || !a.q_b || !a.kv_a || !a.kv_a_norm || !a.output)
			return false;
		const bool split = c.presplit_kv_b;
		return mat_ok(a.q_a, c.D, c.qlora) && mat_ok(a.q_b, c.qlora, c.H * c.dq()) && mat_ok(a.kv_a, c.D, c.row()) &&
		       mat_ok(a.output, c.H * c.v, c.D) && a.split_kv_b == split && (split ? (a.k_b && a.v_b && !a.kv_b) : (a.kv_b && !a.k_b));
	};
	auto indexer_ok = [&](const DsaIndexerWeightManifest &x) {
		return x.present && mat_ok(x.wq_b, c.qlora, static_cast<uint64_t>(c.ih) * c.id) && mat_ok(x.wk, c.D, c.id) &&
		       mat_ok(x.weights_proj, c.D, c.ih) && x.k_norm && x.k_norm->nelements() == c.id && x.k_norm_bias &&
		       x.k_norm_bias->nelements() == c.id &&
		       (c.compress ? (x.pool_ape && x.pool_ape->nelements() == static_cast<uint64_t>(c.kpool) * c.id &&
				      mat_ok(x.pool_gate, c.D, c.id))
				   : (!x.pool_ape && !x.pool_gate)); /* no key compression: no key-pool tensors */
	};
	auto ffn_ok = [&](const LayerWeightManifest &lw, bool moe) {
		if (lw.moe.present != moe)
			return false;
		if (!moe)
			return lw.dense_ffn.gate && lw.dense_ffn.up && lw.dense_ffn.down && lw.dense_ffn.d_ff == c.dense_ff;
		return lw.moe.router && lw.moe.gate_exps && lw.moe.up_exps && lw.moe.down_exps && lw.moe.router_bias &&
		       lw.moe.has_shared_expert && lw.moe.d_ff_shared == c.d_ff_shared() && lw.moe.shared_down && !lw.moe.shared_gate_inp;
	};

	for (uint32_t l = 0u; l < c.layers; l++) {
		const LayerWeightManifest &lw = man.layers[l];
		if (lw.kind != (c.is_dsa(l) ? LayerKind::DsaMla : LayerKind::KdaLinearAttention)) return bad("layer kind");
		if (!lw.attn_norm || !lw.ffn_norm || lw.hc_attn.valid || lw.hc_ffn.valid)         return bad("norms (Qwen mHC block must stay unused)");
		if (!hc_ok(lw.glm5_hc_attn) || !hc_ok(lw.glm5_hc_ffn))                            return bad("mHC fn / base / scale");
		if (c.is_dsa(l)) {
			if (!mla_ok(lw.mla_attn) || !indexer_ok(lw.dsa_indexer) || lw.kda_attn.present) return bad("DSA tensors");
		} else {
			const KdaAttnWeightManifest &k = lw.kda_attn;
			if (!k.present || lw.mla_attn.present || lw.dsa_indexer.present)             return bad("KDA presence");
			if (!mat_ok(k.q, c.D, c.kw()) || !mat_ok(k.k, c.D, c.kw()) || !mat_ok(k.v, c.D, c.kw())) return bad("KDA q/k/v");
			if (!mat_ok(k.f_a, c.D, c.kd) || !mat_ok(k.f_b, c.kd, c.kw()))                return bad("KDA decay projections");
			if (!mat_ok(k.g_a, c.D, c.kd) || !mat_ok(k.g_b, c.kd, c.kw()))                return bad("KDA output-gate projections");
			if (!mat_ok(k.b, c.D, c.kh) || !mat_ok(k.output, c.kw(), c.D))               return bad("KDA beta / output");
			if (!k.a_log || k.a_log->nelements() != c.kh || !k.dt_bias || k.dt_bias->nelements() != c.kw() ||
			    !k.o_norm || k.o_norm->nelements() != c.kd)
				return bad("KDA decay parameters");
			if (k.fused_conv != mlx)                                                       return bad("KDA conv layout");
			if (mlx ? (!k.conv || k.q_conv || k.k_conv || k.v_conv || k.conv->nelements() != 3u * c.kw() * c.conv)
				: (k.conv || !k.q_conv || !k.k_conv || !k.v_conv || k.q_conv->nelements() != static_cast<uint64_t>(c.kw()) * c.conv))
				return bad("KDA conv tensors");
		}
		if (!ffn_ok(lw, l >= c.first_dense))                                              return bad("FFN");
	}
	if (c.mtp) {
		const MtpWeightManifest &t = man.mtp;
		if (!t.present || !t.eh_proj || !t.enorm || !t.hnorm || !t.shared_head_norm)       return bad("MTP tensors");
		if (!mat_ok(t.eh_proj, 2u * c.D, c.D) || t.hc_head.valid)                          return bad("MTP eh_proj / head");
		const LayerWeightManifest &lw = t.layer;
		if (lw.kind != LayerKind::DsaMla || !mla_ok(lw.mla_attn) || !indexer_ok(lw.dsa_indexer)) return bad("MTP layer is DSA");
		if (lw.glm5_hc_attn.valid || lw.glm5_hc_ffn.valid || !lw.attn_norm || !lw.ffn_norm)  return bad("MTP layer is a plain residual block");
		if (!ffn_ok(lw, true))                                                            return bad("MTP FFN");
	}
	return true;
}

void test_manifest_original_and_mlx_lm_layouts()
{
	TempDir td("manifest");
	for (int variant = 0; variant < 6; variant++) {
		SynthCfg c;
		QuantKind qk = (variant % 2 == 0) ? QuantKind::None : QuantKind::Mlx4;
		if (variant >= 2 && variant < 4) { /* mlx-lm: fused conv, forget_gate names, stacked experts, mtp.0.block */
			c.layout = Layout::MlxLm;
		} else if (variant >= 4) { /* mlx-lm with pre-split kv_b */
			c.layout = Layout::MlxLm;
			c.presplit_kv_b = true;
		}
		const SynthModel m = gen_model(c, 300u + static_cast<uint32_t>(variant), qk);
		const fs::path dir = td.path / ("m" + std::to_string(variant));
		fs::create_directories(dir);
		write_mlx_dir(m, dir, qk);
		OpenedStore o;
		if (!open_synth(dir.string(), o))
			return;
		const std::string what = std::string(c.layout == Layout::MlxLm ? "mlx-lm" : "original") +
					 (qk == QuantKind::Mlx4 ? " 4-bit" : " F32") + (c.presplit_kv_b ? " pre-split" : "");
		if (!manifest_matches(o, c, what.c_str()))
			return;
	}
	std::printf("[PASS] manifest resolves mHC + KDA + DSA + MoE + MTP from original and mlx-lm layouts (F32 and 4-bit)\n");
}

void test_manifest_errors_and_expert_only()
{
	TempDir td("manifest_err");
	const SynthCfg c;
	const SynthModel m = gen_model(c, 55u, QuantKind::None);
	std::unique_ptr<ModelStore> keep; /* the manifest holds pointers into the store: keep it alive */
	int serial = 0;
	auto resolve = [&](const std::function<void(std::vector<SfTensor> &)> &mutate, const ExpertSlice &slice,
			   ModelWeightManifest &man) {
		const fs::path dir = td.path / ("e" + std::to_string(serial++));
		fs::create_directories(dir);
		write_mlx_dir(m, dir, QuantKind::None, nullptr, mutate);
		std::string err;
		if (open_model_store(dir.string(), keep, &err) != 0)
			return -999;
		ModelConfig cfg;
		if (keep->parse_model_config(cfg, &err) != 0)
			return -998;
		WeightLoadPlan plan{0u, cfg.n_layers, !slice.experts_only, !slice.experts_only, slice};
		return resolve_model_weights(*keep, cfg, plan, man);
	};
	const std::string L0 = "model.language_model.layers.0.", L1 = "model.language_model.layers.1.",
			  L2 = "model.language_model.layers.2.", MT = "model.language_model.layers.4.";
	auto drop = [](const std::string &name) {
		return [name](std::vector<SfTensor> &ts) {
			ts.erase(std::remove_if(ts.begin(), ts.end(), [&](const SfTensor &t) { return t.name == name; }), ts.end());
		};
	};
	/* Replace a tensor by a zero-filled one of another shape (same dtype): a wrong-shape checkpoint. */
	auto reshape = [](const std::string &name, std::vector<uint64_t> shape) {
		return [name, shape](std::vector<SfTensor> &ts) {
			for (SfTensor &t : ts) {
				if (t.name != name)
					continue;
				uint64_t n = 1u;
				for (uint64_t d : shape)
					n *= d;
				const size_t elem = (t.dtype == "F32" || t.dtype == "U32") ? 4u : 2u;
				t.shape = shape;
				t.bytes.assign(static_cast<size_t>(n) * elem, 0u);
			}
		};
	};
	ModelWeightManifest man;
	CHECK(resolve([](std::vector<SfTensor> &) {}, ExpertSlice{}, man) == 0, "the unmodified model resolves");

	struct Case {
		const char *what;
		std::function<void(std::vector<SfTensor> &)> mutate;
		int rc;
	};
	const uint64_t rows = (2u + c.hc) * c.hc, flat = static_cast<uint64_t>(c.hc) * c.D, W = c.kw();
	const std::vector<Case> cases = {
		{"missing hc_attn_fn", drop(L2 + "hc_attn_fn"), -ENOENT},
		{"missing hc_ffn_scale", drop(L2 + "hc_ffn_scale"), -ENOENT},
		{"missing hc_attn_base", drop(L0 + "hc_attn_base"), -ENOENT},
		{"hc fn with too few rows", reshape(L0 + "hc_attn_fn", {rows - 1u, flat}), -EINVAL},
		{"hc fn with the wrong stream width", reshape(L0 + "hc_ffn_fn", {rows * 2u, flat / 2u}), -EINVAL},
		{"missing KDA v_proj", drop(L0 + "self_attn.v_proj.weight"), -ENOENT},
		{"missing KDA g_b_proj", drop(L2 + "self_attn.g_b_proj.weight"), -ENOENT},
		{"missing KDA f_a_proj", drop(L0 + "self_attn.f_a_proj.weight"), -ENOENT},
		{"KDA f_b_proj with the wrong row count", reshape(L0 + "self_attn.f_b_proj.weight", {W + 1u, c.kd}), -EINVAL},
		{"KDA b_proj with the wrong head count", reshape(L2 + "self_attn.b_proj.weight", {c.kh + 1u, c.D}), -EINVAL},
		{"missing KDA o_norm", drop(L0 + "self_attn.o_norm.weight"), -ENOENT},
		{"KDA o_norm of the wrong width", reshape(L0 + "self_attn.o_norm.weight", {c.kd - 1u}), -EINVAL},
		{"missing A_log", drop(L0 + "self_attn.A_log"), -ENOENT},
		{"A_log with the wrong element count", reshape(L0 + "self_attn.A_log", {1u, 1u, c.kh + 1u, 1u}), -EINVAL},
		{"missing dt_bias", drop(L2 + "self_attn.dt_bias"), -ENOENT},
		{"only some separate convolutions", drop(L0 + "self_attn.k_conv1d.weight"), -ENOENT},
		{"no convolution at all", [&](std::vector<SfTensor> &ts) {
			 for (const char *n : {"q_conv1d", "k_conv1d", "v_conv1d"})
				 drop(L0 + "self_attn." + n + ".weight")(ts);
		 }, -ENOENT},
		{"convolution with the wrong channel count", reshape(L0 + "self_attn.q_conv1d.weight", {W + 1u, 1u, c.conv}), -EINVAL},
		{"convolution with the wrong kernel", reshape(L0 + "self_attn.v_conv1d.weight", {W, 1u, c.conv + 1u}), -EINVAL},
		{"missing indexer wq_b", drop(L1 + "self_attn.indexer.wq_b.weight"), -ENOENT},
		{"missing indexer wk", drop(L1 + "self_attn.indexer.wk.weight"), -ENOENT},
		{"missing indexer weights_proj", drop(L1 + "self_attn.indexer.weights_proj.weight"), -ENOENT},
		{"indexer weights_proj with the wrong head count",
		 reshape(L1 + "self_attn.indexer.weights_proj.weight", {c.ih + 1u, c.D}), -EINVAL},
		{"missing k_norm", drop(L1 + "self_attn.indexer.k_norm.weight"), -ENOENT},
		{"missing key-pool ape", drop(L1 + "self_attn.indexer.index_kpool_compress_ape"), -ENOENT},
		{"key-pool ape with the wrong block size",
		 reshape(L1 + "self_attn.indexer.index_kpool_compress_ape", {c.kpool + 1u, c.id}), -EINVAL},
		{"missing key-pool gate", drop(L1 + "self_attn.indexer.index_kpool_compress_gate"), -ENOENT},
		{"key-pool gate with the wrong width",
		 reshape(L1 + "self_attn.indexer.index_kpool_compress_gate", {c.id, c.D + 8u}), -EINVAL},
		{"missing kv_a_layernorm", drop(L1 + "self_attn.kv_a_layernorm.weight"), -ENOENT},
		{"missing MTP block hc-free norms", drop(MT + "input_layernorm.weight"), -ENOENT},
		{"missing MTP indexer", drop(MT + "self_attn.indexer.wk.weight"), -ENOENT},
		/* A convolution tensor must reduce to exactly a [kernel, channels] matrix once its singleton axes are dropped. */
		{"convolution with three non-singleton axes", reshape(L0 + "self_attn.q_conv1d.weight", {2u, W / 2u, c.conv}), -EINVAL},
		{"convolution flattened to one axis", reshape(L0 + "self_attn.k_conv1d.weight", {W * c.conv}), -EINVAL},
		{"convolution folded into one column", reshape(L0 + "self_attn.k_conv1d.weight", {W * c.conv, 1u}), -EINVAL},
		{"convolution with four axes", reshape(L0 + "self_attn.v_conv1d.weight", {W, 1u, 1u, c.conv}), -EINVAL},
		/* The MTP block mixes d_model-wide rows: [enorm(embed) | hnorm(h)] -> eh_proj -> d_model. */
		{"MTP enorm, hnorm and eh_proj sized for the hc streams",
		 [&](std::vector<SfTensor> &ts) {
			 reshape(MT + "enorm.weight", {4u * c.D})(ts);
			 reshape(MT + "hnorm.weight", {4u * c.D})(ts);
			 reshape(MT + "eh_proj.weight", {c.D, 8u * c.D})(ts);
		 },
		 -EINVAL},
		{"MTP enorm sized for the hc streams",
		 [&](std::vector<SfTensor> &ts) {
			 reshape(MT + "enorm.weight", {4u * c.D})(ts);
			 reshape(MT + "eh_proj.weight", {c.D, 5u * c.D})(ts);
		 },
		 -EINVAL},
		{"MTP hnorm sized for the hc streams",
		 [&](std::vector<SfTensor> &ts) {
			 reshape(MT + "hnorm.weight", {4u * c.D})(ts);
			 reshape(MT + "eh_proj.weight", {c.D, 5u * c.D})(ts);
		 },
		 -EINVAL},
		{"MTP eh_proj projecting onto the hc streams", reshape(MT + "eh_proj.weight", {4u * c.D, 2u * c.D}), -EINVAL},
	};
	for (const Case &k : cases) {
		ExpertSlice slice;
		slice.load_mtp = true;
		const int rc = resolve(k.mutate, slice, man);
		if (rc != k.rc) {
			std::fprintf(stderr, "[FAIL] manifest error case '%s': rc %d (want %d)\n", k.what, rc, k.rc);
			g_fails++;
			return;
		}
	}

	/* Expert-only workers hold the experts of the MoE layers and skip the leading dense layers. */
	ExpertSlice es;
	es.experts_only = true;
	es.exp_start = 0u;
	es.exp_end = 4u;
	CHECK(resolve([](std::vector<SfTensor> &) {}, es, man) == 0, "experts_only over a dense + MoE GLM-5.3 model");
	CHECK(man.layers.size() == 4u && !man.layers[0].moe.present && !man.layers[1].moe.present &&
		      man.layers[2].moe.present && man.layers[3].moe.present,
	      "dense layers have no experts; MoE layers keep them");
	CHECK(man.layers[2].moe.router == nullptr && man.layers[2].moe.gate_exps != nullptr &&
		      man.layers[2].moe.exp_start == 0u && man.layers[2].moe.exp_end == 4u,
	      "worker holds its expert slice, not the router");
	CHECK(!man.layers[2].glm5_hc_attn.valid && !man.layers[2].kda_attn.present, "worker resolves no attention or mHC tensors");
	std::printf("[PASS] manifest errors (%zu cases) and expert-only dense layers\n", cases.size());
}

/* The manifest re-checks the indexer geometry the config parser guarantees: a config built by hand must not slip past it. */
void test_manifest_rejects_inconsistent_indexer_params()
{
	TempDir td("indexer_params");
	auto build = [&](const SynthCfg &sc, const char *tag, uint32_t seed, const JsonValue *cfg_json, OpenedStore &o) {
		const SynthModel m = gen_model(sc, seed, QuantKind::None);
		const fs::path dir = td.path / tag;
		fs::create_directories(dir);
		write_mlx_dir(m, dir, QuantKind::None, cfg_json);
		return open_synth(dir.string(), o);
	};
	auto resolve = [&](const OpenedStore &o, const std::function<void(ModelConfig &)> &mutate) {
		ModelConfig cfg = o.cfg;
		mutate(cfg);
		ModelWeightManifest man;
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, ExpertSlice{}};
		return resolve_model_weights(*o.store, cfg, plan, man);
	};

	SynthCfg ok;
	ok.rope = 8u;
	ok.id = 8u; /* the indexer head is exactly as wide as the positional head */
	OpenedStore o_ok;
	if (!build(ok, "ok", 62u, nullptr, o_ok))
		return;
	CHECK(resolve(o_ok, [](ModelConfig &) {}) == 0, "an indexer head as wide as the positional head resolves");
	CHECK(resolve(o_ok, [](ModelConfig &cfg) { cfg.glm5.dsa.topk = 0u; }) == -EINVAL, "index_topk of zero is refused");
	CHECK(resolve(o_ok, [](ModelConfig &cfg) { cfg.glm5.dsa.topk = 7u; }) == -EINVAL,
	      "index_topk that is not a multiple of index_kpool is refused");

	/* Indexer head 4 under a positional head of 8: the tensors match the narrow head, so only the width rule can refuse. */
	SynthCfg narrow = ok;
	narrow.id = 4u;
	const JsonValue valid_json = hf_config_json(ok, QuantKind::None); /* parses; the mutation below narrows the indexer */
	OpenedStore o_narrow;
	if (!build(narrow, "narrow", 63u, &valid_json, o_narrow))
		return;
	CHECK(resolve(o_narrow, [&](ModelConfig &cfg) { cfg.glm5.dsa.head_dim = narrow.id; }) == -EINVAL,
	      "an indexer head narrower than the positional head is refused");

	/* The same narrow indexer is fine once the positional head fits in it. */
	SynthCfg fits = narrow;
	fits.rope = 4u;
	OpenedStore o_fits;
	if (!build(fits, "fits", 64u, nullptr, o_fits))
		return;
	CHECK(resolve(o_fits, [](ModelConfig &) {}) == 0, "a narrow indexer head resolves when the positional head fits");
	std::printf("[PASS] manifest rejects an indexer narrower than the positional head and inconsistent index_topk\n");
}

/* Without key compression (index_kpool 1) there is nothing to pool: such a checkpoint carries no key-pool tensors. */
void test_uncompressed_indexer_manifest()
{
	TempDir td("uncompressed_indexer");
	SynthCfg c;
	c.kpool = 1u;
	c.topk = 6u;
	c.compress = false;
	const SynthModel m = gen_model(c, 65u, QuantKind::None);
	const fs::path plain = td.path / "plain";
	fs::create_directories(plain);
	write_mlx_dir(m, plain, QuantKind::None);
	OpenedStore o;
	if (!open_synth(plain.string(), o) || !manifest_matches(o, c, "uncompressed indexer without key-pool tensors"))
		return;
	CHECK(o.cfg.glm5.dsa.kpool == 1u && !o.cfg.glm5.dsa.compress, "the indexer is configured uncompressed");

	/* The same model shipping its (unused) key-pool tensors: tolerated, and validated when present. */
	SynthCfg shipped = c;
	shipped.compress = true;
	const SynthModel ms = gen_model(shipped, 65u, QuantKind::None);
	const JsonValue uncompressed_json = hf_config_json(c, QuantKind::None);
	std::unique_ptr<ModelStore> keep;
	int serial = 0;
	auto resolve = [&](const std::function<void(std::vector<SfTensor> &)> &mutate, ModelWeightManifest &man) {
		const fs::path dir = td.path / ("s" + std::to_string(serial++));
		fs::create_directories(dir);
		write_mlx_dir(ms, dir, QuantKind::None, &uncompressed_json, mutate);
		std::string err;
		ModelConfig cfg;
		if (open_model_store(dir.string(), keep, &err) != 0 || keep->parse_model_config(cfg, &err) != 0)
			return -999;
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, ExpertSlice{}};
		return resolve_model_weights(*keep, cfg, plan, man);
	};
	ModelWeightManifest man;
	CHECK(resolve([](std::vector<SfTensor> &) {}, man) == 0, "key-pool tensors on an uncompressed indexer are tolerated");
	CHECK(man.layers[1].dsa_indexer.pool_ape && man.layers[1].dsa_indexer.pool_gate, "and resolved when present");
	const std::string gate = "model.language_model.layers.1.self_attn.indexer.index_kpool_compress_gate";
	CHECK(resolve(
		      [&](std::vector<SfTensor> &ts) {
			      for (SfTensor &t : ts) {
				      if (t.name != gate)
					      continue;
				      t.shape = {c.id, c.D + 8u};
				      t.bytes.assign(static_cast<size_t>(c.id) * (c.D + 8u) * 2u, 0u);
			      }
		      },
		      man) == -EINVAL,
	      "a key-pool gate of the wrong shape is refused even when compression is off");
	std::printf("[PASS] uncompressed indexer: no key-pool tensors required, shipped ones validated\n");
}

void test_store_ignores_vision_tower_and_duplicate_mtp_tensors()
{
	TempDir td("vision");
	for (int mlx = 0; mlx < 2; mlx++) {
		SynthCfg c;
		c.layout = mlx ? Layout::MlxLm : Layout::Original;
		const SynthModel m = gen_model(c, 90u + static_cast<uint32_t>(mlx), QuantKind::None);
		const fs::path dir = td.path / ("m" + std::to_string(mlx));
		fs::create_directories(dir);
		std::vector<SfTensor> junk;
		const std::string vis = mlx ? "vision_tower.blocks.0.attn.qkv.weight" : "model.visual.blocks.0.attn.qkv.weight";
		sf_floats(junk, vis, std::vector<float>(12u, 1.0f), {3u, 4u});
		sf_floats(junk, mlx ? "vision_tower.merger.proj.weight" : "model.visual.merger.proj.weight",
			  std::vector<float>(6u, 2.0f), {2u, 3u});
		write_mlx_dir(m, dir, QuantKind::None, nullptr, [&](std::vector<SfTensor> &ts) { ts.insert(ts.end(), junk.begin(), junk.end()); });
		OpenedStore o;
		if (!open_synth(dir.string(), o))
			return;
		if (!manifest_matches(o, c, mlx ? "mlx-lm with a vision tower" : "original with a vision tower"))
			return;
		bool saw_raw_visual = false;
		bool saw_canonical_qkv = false;
		o.store->for_each_tensor([&](const std::string &name, const TensorView &) {
			if (name == "vision.blk.0.attn_qkv.weight")
				saw_canonical_qkv = true;
			else if (name.find("visual") != std::string::npos || name.find("vision_tower") != std::string::npos)
				saw_raw_visual = true;
		});
		CHECK(saw_canonical_qkv, "mapped vision-tower tensor registers under canonical vision.*");
		CHECK(!saw_raw_visual, "raw unmapped vision-tower names never leak into the canonical store");
	}
	std::printf("[PASS] vision tower tensors map canonically (ignored by text manifest) and duplicated MTP tensors are ignored\n");
}

/* ------------------------------------------------------------------------- */
/* Independent textbook model: double precision, HF-style, token by token    */
/* ------------------------------------------------------------------------- */

using DVec = std::vector<double>;

double swiglu_d(double gate, double up, double limit)
{
	if (limit > 0.0) {
		gate = std::min(gate, limit);
		up = std::min(std::max(up, -limit), limit);
	}
	return silu_d(gate) * up;
}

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

DVec o_slice(const DVec &v, size_t off, size_t n)
{
	return DVec(v.begin() + static_cast<ptrdiff_t>(off), v.begin() + static_cast<ptrdiff_t>(off + n));
}

/* Plain RoPE on `dim` elements at `off`: theta^(-2i / dim), interleaved (2i, 2i + 1) pairs or NeoX (i, i + dim / 2). */
void o_rope(DVec &v, size_t off, uint32_t dim, uint32_t pos, double theta, bool interleave)
{
	for (uint32_t i = 0u; i < dim / 2u; i++) {
		const double ang = static_cast<double>(pos) * std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(dim));
		const double cs = std::cos(ang), sn = std::sin(ang);
		const size_t i0 = off + (interleave ? 2u * i : i);
		const size_t i1 = off + (interleave ? 2u * i + 1u : i + dim / 2u);
		const double x0 = v[i0], x1 = v[i1];
		v[i0] = x0 * cs - x1 * sn;
		v[i1] = x0 * sn + x1 * cs;
	}
}

/* Textbook noaux_tc gate (sigmoid, correction bias on the selection only, no groups). */
void textbook_noaux_tc(const DVec &logits, const std::vector<float> &bias, uint32_t K, bool norm, double scale,
		       std::vector<int32_t> &ids, DVec &wts, double *gap)
{
	const uint32_t E = static_cast<uint32_t>(logits.size());
	DVec s(E), sel(E);
	for (uint32_t e = 0u; e < E; e++) {
		s[e] = sigmoid_d(logits[e]);
		sel[e] = s[e] + static_cast<double>(bias[e]);
	}
	std::vector<uint32_t> order(E);
	for (uint32_t e = 0u; e < E; e++)
		order[e] = e;
	std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return sel[a] > sel[b]; });
	if (gap && K < E)
		*gap = std::min(*gap, sel[order[K - 1u]] - sel[order[K]]);
	ids.assign(K, -1);
	wts.assign(K, 0.0);
	double sum = 0.0;
	for (uint32_t k = 0u; k < K; k++) {
		ids[k] = static_cast<int32_t>(order[k]);
		sum += s[order[k]];
	}
	for (uint32_t k = 0u; k < K; k++)
		wts[k] = (norm ? s[order[k]] / (sum + 1e-20) : s[order[k]]) * scale;
}

struct OracleStats {
	double   min_route_gap  = 1e30; /* smallest selection-score gap between the last winner and the first loser */
	double   min_select_gap = 1e30; /* smallest relative DSA block-score gap at a sparse selection boundary */
	uint64_t sparse_queries = 0u;   /* queries that really selected a subset of the keys */
	uint64_t clamped        = 0u;   /* SwiGLU gate / up elements the activation limit changed */
};

/*
 * A whole GLM-5.3 model evaluated token by token: mHC streams with the Sinkhorn mix, KDA as the plain
 * per-token delta-rule recurrence over materialized convolution history, DSA with materialized per-head
 * keys / values (no absorption) over a freshly pooled key set, textbook routing, FP16-rounded latent rows.
 */
class Oracle {
public:
	explicit Oracle(const SynthModel &m) : m_(m), c_(m.c), cache_(m.c.layers) {}

	const OracleStats &stats() const { return stats_; }

	/* One trunk token at the next position: post-output-norm hidden and logits. */
	void step(int32_t tok, DVec &hn, DVec &logits)
	{
		const uint32_t D = c_.D, hc = c_.hc;
		DVec x(static_cast<size_t>(hc) * D);
		for (uint32_t s = 0u; s < hc; s++)
			for (uint32_t d = 0u; d < D; d++)
				x[static_cast<size_t>(s) * D + d] = m_.embed.w[static_cast<size_t>(tok) * D + d];
		for (uint32_t l = 0u; l < c_.layers; l++)
			x = trunk_layer(m_.layers[l], cache_[l], pos_, x);
		pos_++;
		DVec mean(D, 0.0);
		for (uint32_t s = 0u; s < hc; s++)
			for (uint32_t d = 0u; d < D; d++)
				mean[d] += x[static_cast<size_t>(s) * D + d] / static_cast<double>(hc);
		hn = o_rmsnorm(mean, m_.out_norm, c_.rms_eps);
		logits = head(hn);
	}

	/*
	 * One embedded-MTP draft step: `tok` is the token after the one `h_in` was computed at. The first draft
	 * feeds the trunk's final-normed hidden, later ones the block output before shared_head.norm (`h_out`).
	 */
	void mtp_step(int32_t tok, const DVec &h_in, DVec &h_out, DVec &logits)
	{
		const uint32_t D = c_.D;
		DVec e(m_.embed.w.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(tok) * D),
		       m_.embed.w.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(tok + 1) * D));
		DVec cat = o_rmsnorm(e, m_.enorm, c_.rms_eps);
		const DVec hh = o_rmsnorm(h_in, m_.hnorm, c_.rms_eps);
		cat.insert(cat.end(), hh.begin(), hh.end());
		DVec h = o_matvec(m_.eh, cat);
		const uint32_t mpos = static_cast<uint32_t>(mtp_cache_.latent.size());
		const DVec a = dsa_attention(m_.mtp, mtp_cache_, mpos, o_rmsnorm(h, m_.mtp.attn_norm, c_.rms_eps));
		for (size_t i = 0u; i < h.size(); i++)
			h[i] += a[i];
		const DVec f = ffn(m_.mtp, o_rmsnorm(h, m_.mtp.ffn_norm, c_.rms_eps));
		for (size_t i = 0u; i < h.size(); i++)
			h[i] += f[i];
		h_out = h;
		logits = head(o_rmsnorm(h, m_.head_norm, c_.rms_eps));
	}

private:
	struct LayerCache {
		std::vector<std::vector<float>> latent; /* DSA: [c_kv | k_pe] rows per position, FP16-rounded */
		std::vector<DVec> ik, ig;               /* DSA: indexer key / pool gate per position */
		std::vector<DVec> raw[3];               /* KDA: raw q / k / v projections per position */
		std::vector<DVec> S;                    /* KDA: per head [value][key] state, flattened */
	};

	DVec head(const DVec &hn) const { return o_matvec(c_.tied ? m_.embed : m_.lm_head, hn); }

	/* The mHC mix of one sub-layer: pre / post gates and the Sinkhorn-projected residual mixing matrix. */
	void mhc(const HcW &hc, const DVec &x, DVec &pre, DVec &post, DVec &comb) const
	{
		const uint32_t H = c_.hc, rows = (2u + H) * H, flat = H * c_.D;
		double ss = 0.0;
		for (double v : x)
			ss += v * v;
		const double inv = 1.0 / std::sqrt(ss / flat + static_cast<double>(c_.rms_eps));
		DVec mix(rows);
		for (uint32_t r = 0u; r < rows; r++) {
			double a = 0.0;
			for (uint32_t f = 0u; f < flat; f++)
				a += static_cast<double>(hc.fn[static_cast<size_t>(r) * flat + f]) * x[f];
			mix[r] = a * inv;
		}
		pre.resize(H);
		post.resize(H);
		for (uint32_t s = 0u; s < H; s++) {
			pre[s]  = sigmoid_d(mix[s] * hc.scale[0] + hc.base[s]) + static_cast<double>(c_.hc_eps);
			post[s] = 2.0 * sigmoid_d(mix[H + s] * hc.scale[1] + hc.base[H + s]);
		}
		DVec logits(H * H);
		for (uint32_t i = 0u; i < H * H; i++)
			logits[i] = mix[2u * H + i] * hc.scale[2] + hc.base[2u * H + i];
		comb = sinkhorn_oracle(logits, H, c_.sinkhorn, static_cast<double>(c_.hc_eps));
	}

	DVec sub_layer(const HcW &hc, const std::vector<float> &norm_w, const DVec &x,
		       const std::function<DVec(const DVec &)> &branch_fn) const
	{
		const uint32_t H = c_.hc, D = c_.D;
		DVec pre, post, comb;
		mhc(hc, x, pre, post, comb);
		DVec xc(D, 0.0);
		for (uint32_t s = 0u; s < H; s++)
			for (uint32_t d = 0u; d < D; d++)
				xc[d] += pre[s] * x[static_cast<size_t>(s) * D + d];
		const DVec branch = branch_fn(o_rmsnorm(xc, norm_w, c_.rms_eps));
		DVec out(static_cast<size_t>(H) * D);
		for (uint32_t s = 0u; s < H; s++) {
			for (uint32_t d = 0u; d < D; d++) {
				double a = post[s] * branch[d];
				for (uint32_t j = 0u; j < H; j++)
					a += comb[static_cast<size_t>(j) * H + s] * x[static_cast<size_t>(j) * D + d];
				out[static_cast<size_t>(s) * D + d] = a;
			}
		}
		return out;
	}

	DVec trunk_layer(const SynthLayer &L, LayerCache &cache, uint32_t pos, const DVec &x) const
	{
		DVec y = sub_layer(L.hc_attn, L.attn_norm, x, [&](const DVec &nx) {
			return L.dsa ? dsa_attention(L, cache, pos, nx) : kda_attention(L, cache, pos, nx);
		});
		return sub_layer(L.hc_ffn, L.ffn_norm, y, [&](const DVec &nx) { return ffn(L, nx); });
	}

	DVec kda_attention(const SynthLayer &L, LayerCache &cache, uint32_t pos, const DVec &x) const
	{
		const KdaW &k = L.kda;
		const uint32_t W = c_.kw(), H = c_.kh, hd = c_.kd, K = c_.conv;
		const Mat *proj[3] = {&k.q, &k.k, &k.v};
		const std::vector<float> *taps[3] = {&k.conv_q, &k.conv_k, &k.conv_v};
		DVec conv[3];
		for (int s = 0; s < 3; s++) {
			cache.raw[s].push_back(o_matvec(*proj[s], x));
			conv[s].resize(W);
			for (uint32_t c = 0u; c < W; c++) {
				double acc = 0.0;
				for (uint32_t j = 0u; j < K; j++) {
					const int64_t src = static_cast<int64_t>(pos) - static_cast<int64_t>(K - 1u - j);
					if (src >= 0)
						acc += static_cast<double>((*taps[s])[static_cast<size_t>(c) * K + j]) *
						       cache.raw[s][static_cast<size_t>(src)][c];
				}
				conv[s][c] = silu_d(acc);
			}
		}
		DVec &q = conv[0], &kk = conv[1], &v = conv[2];
		for (uint32_t h = 0u; h < H; h++) {
			double qs = 0.0, ks = 0.0;
			for (uint32_t d = 0u; d < hd; d++) {
				qs += q[h * hd + d] * q[h * hd + d];
				ks += kk[h * hd + d] * kk[h * hd + d];
			}
			for (uint32_t d = 0u; d < hd; d++) {
				q[h * hd + d] *= 1.0 / std::sqrt(qs + 1e-6) / std::sqrt(static_cast<double>(hd));
				kk[h * hd + d] *= 1.0 / std::sqrt(ks + 1e-6);
			}
		}
		const DVec f_raw = o_matvec(k.f_b, o_matvec(k.f_a, x));
		const DVec g_raw = o_matvec(k.g_b, o_matvec(k.g_a, x));
		const DVec b_raw = o_matvec(k.b, x);
		if (cache.S.empty())
			cache.S.assign(H, DVec(static_cast<size_t>(hd) * hd, 0.0));
		DVec gated(W);
		for (uint32_t h = 0u; h < H; h++) {
			DVec &S = cache.S[h]; /* [value][key] */
			const double rate = std::exp(static_cast<double>(k.a_log[h]));
			const double beta = sigmoid_d(b_raw[h]);
			DVec decay(hd), kv(hd, 0.0), y(hd, 0.0);
			for (uint32_t d = 0u; d < hd; d++) {
				const double g = static_cast<double>(c_.lb) *
						 sigmoid_d(rate * (f_raw[h * hd + d] + static_cast<double>(k.dt_bias[h * hd + d])));
				decay[d] = std::exp(g);
			}
			for (uint32_t r = 0u; r < hd; r++) {
				for (uint32_t d = 0u; d < hd; d++) {
					S[static_cast<size_t>(r) * hd + d] *= decay[d];
					kv[r] += S[static_cast<size_t>(r) * hd + d] * kk[h * hd + d];
				}
			}
			for (uint32_t r = 0u; r < hd; r++) {
				const double delta = (v[h * hd + r] - kv[r]) * beta;
				for (uint32_t d = 0u; d < hd; d++) {
					S[static_cast<size_t>(r) * hd + d] += delta * kk[h * hd + d];
					y[r] += S[static_cast<size_t>(r) * hd + d] * q[h * hd + d];
				}
			}
			const DVec yn = o_rmsnorm(y, k.o_norm, c_.rms_eps);
			for (uint32_t d = 0u; d < hd; d++)
				gated[h * hd + d] = yn[d] * sigmoid_d(g_raw[h * hd + d]);
		}
		return o_matvec(k.o, gated);
	}

	DVec dsa_attention(const SynthLayer &L, LayerCache &cache, uint32_t pos, const DVec &x) const
	{
		const DsaW &m = L.mla;
		const SynthCfg &c = c_;
		const uint32_t H = c.H, nope = c.nope, rope = c.rope, dq = c.dq(), dv = c.v, kvl = c.kvl;
		const uint32_t ih = c.ih, id = c.id, kpool = c.kpool;

		const DVec qr = o_rmsnorm(o_matvec(m.q_a, x), m.q_a_norm, c.rms_eps);
		DVec q = o_matvec(m.q_b, qr);
		for (uint32_t h = 0u; h < H; h++)
			o_rope(q, static_cast<size_t>(h) * dq + nope, rope, pos, c.rope_theta, true);

		const DVec kv = o_matvec(m.kv_a, x);
		const DVec c_kv = o_rmsnorm(o_slice(kv, 0u, kvl), m.kv_a_norm, c.rms_eps);
		DVec k_pe = o_slice(kv, kvl, rope);
		o_rope(k_pe, 0u, rope, pos, c.rope_theta, true);
		std::vector<float> row(kvl + rope);
		for (uint32_t i = 0u; i < kvl; i++)
			row[i] = f16_round(c_kv[i]);
		for (uint32_t i = 0u; i < rope; i++)
			row[kvl + i] = f16_round(k_pe[i]);
		cache.latent.push_back(row);

		/* Indexer: queries from the normalized q_a latent, LayerNormed keys, per-head weights, pool gates. */
		DVec iq = o_matvec(m.wq_b, qr);
		for (uint32_t h = 0u; h < ih; h++)
			o_rope(iq, static_cast<size_t>(h) * id, rope, pos, c.rope_theta, true);
		DVec ik = o_matvec(m.wk, x);
		{
			double mean = 0.0, var = 0.0;
			for (double v : ik)
				mean += v / id;
			for (double v : ik)
				var += (v - mean) * (v - mean) / id;
			for (uint32_t i = 0u; i < id; i++)
				ik[i] = (ik[i] - mean) / std::sqrt(var + 1e-6) * static_cast<double>(m.k_norm_w[i]) +
					static_cast<double>(m.k_norm_b[i]);
		}
		o_rope(ik, 0u, rope, pos, c.rope_theta, true);
		DVec iw = o_matvec(m.wproj, x);
		for (double &w : iw)
			w /= std::sqrt(static_cast<double>(ih) * id);
		cache.ik.push_back(ik);
		cache.ig.push_back(o_matvec(m.gate, x));

		/* Selection over the complete pooled blocks, then the incomplete tail. */
		const uint32_t seq = pos + 1u, keep = c.topk / kpool, np = seq / kpool;
		std::vector<uint32_t> ids;
		if (np <= keep) {
			for (uint32_t i = 0u; i < seq; i++)
				ids.push_back(i);
		} else {
			stats_.sparse_queries++;
			DVec score(np, 0.0);
			for (uint32_t b = 0u; b < np; b++) {
				DVec pool(id, 0.0);
				for (uint32_t ch = 0u; ch < id; ch++) {
					double mx = -1e300, z = 0.0;
					for (uint32_t j = 0u; j < kpool; j++)
						mx = std::max(mx, cache.ig[b * kpool + j][ch] + static_cast<double>(m.ape[j * id + ch]));
					for (uint32_t j = 0u; j < kpool; j++) {
						const double e = std::exp(cache.ig[b * kpool + j][ch] + static_cast<double>(m.ape[j * id + ch]) - mx);
						z += e;
						pool[ch] += e * cache.ik[b * kpool + j][ch];
					}
					pool[ch] /= z;
				}
				for (uint32_t h = 0u; h < ih; h++) {
					double dot = 0.0;
					for (uint32_t ch = 0u; ch < id; ch++)
						dot += iq[static_cast<size_t>(h) * id + ch] * pool[ch];
					score[b] += iw[h] * std::max(dot, 0.0);
				}
			}
			std::vector<uint32_t> order(np);
			for (uint32_t b = 0u; b < np; b++)
				order[b] = b;
			std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return score[a] > score[b]; });
			const double top = std::max(std::fabs(score[order[0]]), 1e-9);
			stats_.min_select_gap = std::min(stats_.min_select_gap, (score[order[keep - 1u]] - score[order[keep]]) / top);
			std::vector<uint32_t> chosen(order.begin(), order.begin() + keep);
			std::sort(chosen.begin(), chosen.end());
			for (uint32_t b : chosen)
				for (uint32_t j = 0u; j < kpool; j++)
					ids.push_back(b * kpool + j);
			for (uint32_t i = np * kpool; i < seq; i++)
				ids.push_back(i);
		}

		/* Attention over the selected rows with materialized per-head keys / values. */
		const double scale = static_cast<double>(c.attn_scale());
		DVec cat(static_cast<size_t>(H) * dv, 0.0);
		for (uint32_t h = 0u; h < H; h++) {
			const size_t kvb = static_cast<size_t>(h) * (nope + dv);
			std::vector<DVec> k_nope(ids.size(), DVec(nope)), val(ids.size(), DVec(dv));
			for (size_t s = 0u; s < ids.size(); s++) {
				const std::vector<float> &r = cache.latent[ids[s]];
				for (uint32_t i = 0u; i < nope; i++) {
					double a = 0.0;
					for (uint32_t j = 0u; j < kvl; j++)
						a += static_cast<double>(m.kv_b.w[(kvb + i) * kvl + j]) * r[j];
					k_nope[s][i] = a;
				}
				for (uint32_t i = 0u; i < dv; i++) {
					double a = 0.0;
					for (uint32_t j = 0u; j < kvl; j++)
						a += static_cast<double>(m.kv_b.w[(kvb + nope + i) * kvl + j]) * r[j];
					val[s][i] = a;
				}
			}
			DVec sc(ids.size());
			double mx = -1e300;
			for (size_t s = 0u; s < ids.size(); s++) {
				double a = 0.0;
				for (uint32_t i = 0u; i < nope; i++)
					a += q[static_cast<size_t>(h) * dq + i] * k_nope[s][i];
				for (uint32_t i = 0u; i < rope; i++)
					a += q[static_cast<size_t>(h) * dq + nope + i] * cache.latent[ids[s]][kvl + i];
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
				for (size_t s = 0u; s < ids.size(); s++)
					a += sc[s] / z * val[s][i];
				cat[static_cast<size_t>(h) * dv + i] = a;
			}
		}
		return o_matvec(m.o, cat);
	}

	DVec ffn(const SynthLayer &L, const DVec &x) const
	{
		const SynthCfg &c = c_;
		const FfnW &f = L.ffn;
		const double limit = static_cast<double>(c.swiglu_limit);
		auto act = [&](double g, double u) {
			if (limit > 0.0 && (g > limit || u > limit || u < -limit))
				stats_.clamped++;
			return swiglu_d(g, u, limit);
		};
		if (!f.moe) {
			DVec g = o_matvec(f.gate, x);
			const DVec u = o_matvec(f.up, x);
			for (size_t i = 0u; i < g.size(); i++)
				g[i] = act(g[i], u[i]);
			return o_matvec(f.down, g);
		}
		std::vector<int32_t> ids;
		DVec wts;
		textbook_noaux_tc(o_matvec(f.router, x), f.router_bias, c.top_k, c.norm_topk, static_cast<double>(c.routed_scale),
				  ids, wts, &stats_.min_route_gap);
		auto expert = [&](const Mat &gate, const Mat &up, const Mat &down) {
			DVec g = o_matvec(gate, x);
			const DVec u = o_matvec(up, x);
			for (size_t i = 0u; i < g.size(); i++)
				g[i] = act(g[i], u[i]);
			return o_matvec(down, g);
		};
		DVec out(c.D, 0.0);
		for (uint32_t k = 0u; k < c.top_k; k++) {
			const size_t e = static_cast<size_t>(ids[k]);
			const DVec d = expert(f.exp_gate[e], f.exp_up[e], f.exp_down[e]);
			for (uint32_t i = 0u; i < c.D; i++)
				out[i] += wts[k] * d[i];
		}
		const DVec sh = expert(f.sh_gate, f.sh_up, f.sh_down); /* ungated shared expert, same activation */
		for (uint32_t i = 0u; i < c.D; i++)
			out[i] += sh[i];
		return out;
	}

	const SynthModel &m_;
	const SynthCfg &c_;
	uint32_t pos_ = 0u;
	std::vector<LayerCache> cache_;
	LayerCache mtp_cache_;
	mutable OracleStats stats_;
};

struct OracleRun {
	std::vector<DVec> hn;
	std::vector<DVec> logits;
	OracleStats stats;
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
	r.stats = o.stats();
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

bool materialize(const SynthModel &m, QuantKind qk, TempDir &td, const std::string &tag, std::string &path,
		 bool mtp_only = false)
{
	const fs::path dir = td.path / tag;
	fs::create_directories(dir);
	write_mlx_dir(m, dir, qk, nullptr, nullptr, mtp_only);
	path = dir.string();
	return true;
}

struct E2eVariant {
	const char *name;
	SynthCfg    cfg;
	QuantKind   qk;
	double      tol;
	uint32_t    seed;
};

SynthCfg sparse_cfg(uint32_t kpool, uint32_t topk)
{
	SynthCfg c;
	c.kpool = kpool;
	c.topk = topk;
	return c;
}

std::vector<E2eVariant> e2e_variants()
{
	std::vector<E2eVariant> v;
	v.push_back({"original layout, F32: every key attended (topk 64), dense + MoE, KDA + DSA, mHC x4", SynthCfg{},
		     QuantKind::None, 2e-3, 5000u});
	v.push_back({"original layout, F32: sparse DSA (kpool 2, topk 8)", sparse_cfg(2u, 8u), QuantKind::None, 2e-3, 5001u});
	v.push_back({"original layout, MLX 4-bit: sparse DSA (kpool 4, topk 8)", sparse_cfg(4u, 8u), QuantKind::Mlx4, 4e-3, 5002u});
	{
		SynthCfg c = sparse_cfg(1u, 6u); /* an uncompressed indexer: one pooled entry per token */
		c.layout = Layout::MlxLm;
		c.tied = true;
		v.push_back({"mlx-lm layout, F32: kpool 1, tied head, fused conv, stacked experts", c, QuantKind::None, 2e-3, 5003u});
	}
	{
		SynthCfg c = sparse_cfg(2u, 8u);
		c.layout = Layout::MlxLm;
		c.presplit_kv_b = true;
		v.push_back({"mlx-lm layout, MLX 4-bit: pre-split kv_b, sparse DSA", c, QuantKind::Mlx4, 4e-3, 5008u});
	}
	{
		SynthCfg c = sparse_cfg(2u, 8u);
		c.rope = 8u;
		v.push_back({"original layout, F32: RoPE branch on the latent row and the indexer", c, QuantKind::None, 2e-3, 5005u});
	}
	{
		SynthCfg c = sparse_cfg(2u, 8u);
		c.hc = 2u;
		c.sinkhorn = 20u;
		c.n_shared = 2u;
		c.swiglu_limit = 0.0f;
		v.push_back({"original layout, F32: two mHC streams, unclamped SwiGLU, two shared experts", c, QuantKind::None, 2e-3, 5011u});
	}
	{
		SynthCfg c = sparse_cfg(1u, 6u); /* index_kpool 1, index_kpool_compress false: no key-pool tensors in the checkpoint */
		c.compress = false;
		v.push_back({"original layout, F32: uncompressed indexer (index_kpool 1), no key-pool tensors", c, QuantKind::None, 2e-3, 5021u});
	}
	return v;
}

/* The oracle must really exercise what a variant claims to test, or the comparison is vacuous. */
bool oracle_covers(const OracleRun &ref, const SynthCfg &c, const char *what)
{
	auto bad = [&](const char *why) {
		std::fprintf(stderr, "[FAIL] %s: textbook run is not a meaningful reference: %s\n", what, why);
		g_fails++;
		return false;
	};
	if (!(ref.stats.min_route_gap > 1e-3))
		return bad("a router decision is within float rounding of a tie");
	const bool sparse = c.topk < 16u;
	if (sparse) {
		if (ref.stats.sparse_queries == 0u)
			return bad("no DSA query selected a subset of the keys");
		if (!(ref.stats.min_select_gap > 5e-4))
			return bad("a DSA block selection is within float rounding of a tie");
	} else if (ref.stats.sparse_queries != 0u) {
		return bad("the dense-regime variant selected a subset");
	}
	if (c.swiglu_limit > 0.0f && ref.stats.clamped == 0u)
		return bad("the SwiGLU limit never clamped anything");
	return true;
}

void test_backend_matches_textbook_oracle()
{
	TempDir td("e2e");
	const std::vector<E2eVariant> variants = e2e_variants();
	for (size_t vi = 0u; vi < variants.size(); vi++) {
		const E2eVariant &V = variants[vi];
		const std::string name = V.name;
		SynthCfg cfg = V.cfg;
		cfg.mtp = false;
		const SynthModel m = gen_model(cfg, V.seed, V.qk);
		std::string path;
		if (!materialize(m, V.qk, td, "v" + std::to_string(vi), path))
			return;
		constexpr uint32_t kPrefill = 14u, kDecode = 6u;
		const uint32_t Vn = cfg.vocab;
		const std::vector<int32_t> toks = rand_tokens(900u + static_cast<uint32_t>(vi), kPrefill + kDecode, Vn);
		const OracleRun ref = run_oracle(m, toks);
		if (!oracle_covers(ref, cfg, name.c_str()))
			return;
		{
			double lo = 1e9, hi = -1e9;
			for (double x : ref.logits[kPrefill - 1u]) {
				lo = std::min(lo, x);
				hi = std::max(hi, x);
			}
			CHECK(hi - lo > 0.5, "the oracle's logits carry signal (the comparison is not vacuous)");
		}
		std::vector<float> lg;

		/* (a) one-shot prefill (chunked KDA, per-token sparse DSA), then single-token decode */
		{
			Rig r;
			if (!make_rig(path, r, 64u, 1u) || !forward(r, 0u, 0u, toks.data(), kPrefill, lg))
				return;
			CHECK(r.be->set_hidden_tap_layers({0u}) == -ENOTSUP, "GLM-5.3 has no DFlash2 tap definition");
			for (uint32_t p = 0u; p < kPrefill; p++)
				if (!logits_close(lg.data() + static_cast<size_t>(p) * Vn, ref.logits[p], V.tol, name + " / prefill", p))
					return;
			for (uint32_t p = kPrefill; p < kPrefill + kDecode; p++) {
				if (!forward(r, 0u, p, &toks[p], 1u, lg) ||
				    !logits_close(lg.data(), ref.logits[p], V.tol, name + " / decode", p))
					return;
			}
		}
		/* (b) chunked prefill 9 + 5: a chunked KDA call, then a step call over its state; DSA pools carried across */
		{
			Rig r;
			if (!make_rig(path, r, 64u, 1u) || !forward(r, 0u, 0u, toks.data(), 9u, lg))
				return;
			for (uint32_t p = 0u; p < 9u; p++)
				if (!logits_close(lg.data() + static_cast<size_t>(p) * Vn, ref.logits[p], V.tol, name + " / chunk 1", p))
					return;
			if (!forward(r, 0u, 9u, &toks[9], 5u, lg))
				return;
			for (uint32_t p = 9u; p < kPrefill; p++)
				if (!logits_close(lg.data() + static_cast<size_t>(p - 9u) * Vn, ref.logits[p], V.tol, name + " / chunk 2", p))
					return;
		}
		/* (c) every token as its own step (the recurrence and the per-token selection throughout) */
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
	std::printf("[PASS] CpuRefBackend GLM-5.3 == textbook oracle (%zu checkpoints: prefill / chunked / decode)\n", variants.size());
}

void test_backend_kda_prefill_across_chunk_boundary()
{
	TempDir td("kda_chunks");
	SynthCfg c;
	c.mtp = false;
	const SynthModel m = gen_model(c, 5100u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "m", path))
		return;
	constexpr uint32_t N = 40u; /* a full 32-token WY chunk and an 8-token one */
	static_assert(N > kKdaChunkSize, "the prefill spans two chunks");
	const std::vector<int32_t> toks = rand_tokens(51u, N + 3u, c.vocab);
	const OracleRun ref = run_oracle(m, toks);
	Rig r;
	std::vector<float> lg;
	if (!make_rig(path, r, 64u, 1u) || !forward(r, 0u, 0u, toks.data(), N, lg))
		return;
	for (uint32_t p = 0u; p < N; p++)
		if (!logits_close(lg.data() + static_cast<size_t>(p) * c.vocab, ref.logits[p], 2e-3, "40-token prefill", p))
			return;
	for (uint32_t p = N; p < N + 3u; p++)
		if (!forward(r, 0u, p, &toks[p], 1u, lg) || !logits_close(lg.data(), ref.logits[p], 2e-3, "decode after a chunked prefill", p))
			return;
	std::printf("[PASS] KDA prefill across the 32-token chunk boundary (40 + 3 tokens) == textbook\n");
}

void test_backend_chunked_prefill_equals_single_steps()
{
	TempDir td("chunk_vs_step");
	const SynthCfg c = [] {
		SynthCfg k = sparse_cfg(2u, 8u);
		k.mtp = false;
		return k;
	}();
	const SynthModel m = gen_model(c, 5200u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "m", path))
		return;
	constexpr uint32_t n = 12u;
	static_assert(n >= 8u, "a 12-token call takes the chunked KDA path");
	const std::vector<int32_t> toks = rand_tokens(52u, n, c.vocab);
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
	float scale = 1.0f; /* the logits' magnitude: the two evaluation orders agree to float rounding relative to it */
	for (float x : la)
		scale = std::max(scale, std::fabs(x));
	const bool agree = d < 2e-4f * scale;
	if (!agree)
		std::fprintf(stderr, "       chunked vs single-token max |diff| = %.3e (limit %.3e)\n", static_cast<double>(d),
			     static_cast<double>(2e-4f * scale));
	CHECK(agree, "a 12-token chunked prefill and 12 single-token steps agree");
	std::printf("[PASS] chunked prefill == token-by-token steps (max |diff| %.2e)\n", static_cast<double>(d));
}

void test_backend_batched_slots_are_isolated()
{
	TempDir td("batch");
	SynthCfg c = sparse_cfg(2u, 8u);
	c.mtp = false;
	const SynthModel m = gen_model(c, 5300u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "m", path))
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
	std::printf("[PASS] batched decode across slots (KDA states, DSA indexer caches) with distinct positions is isolated\n");
}

/* Bytes one trunk layer adds to a snapshot of `n` tokens (F16 latent rows). */
size_t layer_payload_bytes(const SynthCfg &c, uint32_t l, uint32_t n)
{
	if (c.is_dsa(l))
		return static_cast<size_t>(n) * c.row() * 2u + static_cast<size_t>(n) * 2u * c.id * sizeof(float);
	return (static_cast<size_t>(3u) * c.kw() * (c.conv - 1u) + static_cast<size_t>(c.kh) * c.kd * c.kd) * sizeof(float);
}

void test_backend_snapshot_restore()
{
	TempDir td("snap");
	SynthCfg c = sparse_cfg(2u, 8u);
	c.mtp = false;
	const SynthModel m = gen_model(c, 5400u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "m", path))
		return;
	constexpr uint32_t N = 14u;
	const std::vector<int32_t> toks = rand_tokens(54u, N + 4u, c.vocab);
	const OracleRun ref = run_oracle(m, toks);

	Rig a;
	std::vector<float> lg0, lg1, lg;
	if (!make_rig(path, a, 64u, 2u) || !forward(a, 0u, 0u, toks.data(), N, lg))
		return;
	StateSnapshot snap;
	CHECK(a.be->capture_state_snapshot_slot(0u, N, 0u, snap) == 0, "capture slot 0");
	size_t want = sizeof(StateSnapshotHeader);
	for (uint32_t l = 0u; l < c.layers; l++)
		want += layer_payload_bytes(c, l, N);
	CHECK(snap.payload.size() == want, "the snapshot carries latent rows + indexer rows (DSA) and conv + delta state (KDA)");

	/* Restore into another slot of the same backend. */
	CHECK(a.be->restore_state_snapshot_slot(1u, snap, 0u, 0u) == 0, "restore into slot 1");
	if (!forward(a, 1u, N, &toks[N], 1u, lg1) || !forward(a, 0u, N, &toks[N], 1u, lg0))
		return;
	CHECK(max_abs_diff(lg0.data(), lg1.data(), c.vocab) == 0.0f, "restored slot decodes bit-identically to the original");
	if (!logits_close(lg1.data(), ref.logits[N], 2e-3, "restored slot decode", N))
		return;
	/* The restored indexer pool is rebuilt: keep decoding across the next block boundaries on the restored slot. */
	for (uint32_t p = N + 1u; p < N + 4u; p++) {
		if (!forward(a, 1u, p, &toks[p], 1u, lg1) || !logits_close(lg1.data(), ref.logits[p], 2e-3, "restored slot, later decode", p))
			return;
	}

	/* A fresh backend restores the same snapshot. */
	Rig b;
	if (!make_rig(path, b, 64u, 1u))
		return;
	CHECK(b.be->restore_state_snapshot_slot(0u, snap, 0u, 0u) == 0, "restore into a fresh backend");
	if (!forward(b, 0u, N, &toks[N], 1u, lg) || !logits_close(lg.data(), ref.logits[N], 2e-3, "fresh backend decode", N))
		return;

	/* The recurrent state cannot be cut back to an earlier position. */
	Rig t;
	if (!make_rig(path, t, 64u, 1u))
		return;
	CHECK(t.be->restore_state_snapshot_slot(0u, snap, 8u, 0u) == -EINVAL, "truncated restore is refused: KDA state is not positional");

	/* A snapshot of the wrong length is refused before anything is overwritten. */
	StateSnapshot cut = snap;
	cut.payload.resize(cut.payload.size() - 4u);
	CHECK(t.be->restore_state_snapshot_slot(0u, cut, 0u, 0u) == -EINVAL, "short payload is refused");
	std::printf("[PASS] state snapshot: capture, cross-slot / fresh-backend restore, indexer pool rebuild, refusals\n");
}

void test_backend_embedded_mtp()
{
	TempDir td("mtp");
	for (int layout = 0; layout < 2; layout++) {
		SynthCfg c = sparse_cfg(2u, 8u); /* mtp = true */
		c.layout = layout ? Layout::MlxLm : Layout::Original;
		const SynthModel m = gen_model(c, 5500u + static_cast<uint32_t>(layout), QuantKind::None);
		std::string path;
		if (!materialize(m, QuantKind::None, td, "m" + std::to_string(layout), path))
			return;
		const std::string what = layout ? "mlx-lm MTP" : "original MTP";
		constexpr uint32_t N = 10u;
		const uint32_t V = c.vocab;
		const std::vector<int32_t> toks = rand_tokens(55u + static_cast<uint32_t>(layout), N + 2u, V);

		/* Oracle: trunk, then one MTP position per trunk position (first draft from the final-normed hidden), then chained. */
		const OracleRun ref = run_oracle(m, toks);
		Oracle mo(m);
		std::vector<DVec> h_out(N), mtp_logits(N);
		for (uint32_t i = 0u; i < N; i++)
			mo.mtp_step(toks[i + 1u], ref.hn[i], h_out[i], mtp_logits[i]);
		DVec chain_h, chain_logits;
		mo.mtp_step(toks[N + 1u], h_out[N - 1u], chain_h, chain_logits); /* chained drafts feed the pre-norm block output */
		CHECK(mo.stats().sparse_queries > 0u, "the MTP block's own indexer selects a subset");

		Rig r;
		std::vector<float> lg;
		if (!make_rig(path, r, 64u, 1u, /*load_mtp=*/true) || !forward(r, 0u, 0u, toks.data(), N, lg))
			return;
		CHECK(r.cfg.n_mtp_layers == 1u, "an MTP block is configured");
		ScopedSharedBuf sh;
		CHECK(sh.init(1u << 16), "shared buffer");
		CHECK(r.be->export_mtp_hidden(sh.buf(), 0u, N, true) == 0, "export the trunk hidden for the MTP block");
		/* The exported rows are the final-normed trunk hidden states (d_model wide, not the mHC streams). */
		{
			const float *host = reinterpret_cast<const float *>(sh.host());
			CHECK(host != nullptr, "shared buffer host pointer");
			for (uint32_t i = 0u; i < N; i++)
				for (uint32_t d = 0u; d < c.D; d++)
					CHECK_NEAR(host[static_cast<size_t>(i) * c.D + d], ref.hn[i][d], 2e-3 * (1.0 + std::fabs(ref.hn[i][d])),
						   "exported MTP hidden row is the normed trunk hidden");
		}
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

		/* Snapshot: the MTP cache travels as latent rows plus its own indexer rows. */
		StateSnapshot snap;
		CHECK(r.be->capture_state_snapshot_slot(0u, N, N - 1u, snap) == 0, "capture with MTP rows");
		size_t want = sizeof(StateSnapshotHeader);
		for (uint32_t l = 0u; l < c.layers; l++)
			want += layer_payload_bytes(c, l, N);
		want += static_cast<size_t>(N - 1u) * c.row() * 2u + static_cast<size_t>(N - 1u) * 2u * c.id * sizeof(float);
		CHECK(snap.payload.size() == want, "MTP snapshot payload: K rows + indexer rows, no V plane");
		Rig r2;
		if (!make_rig(path, r2, 64u, 1u, /*load_mtp=*/true))
			return;
		CHECK(r2.be->restore_state_snapshot_slot(0u, snap, 0u, 0u) == 0, "restore MTP snapshot");
		/* Recompute the MTP row of the last trunk position over the restored rows 0..N-2. */
		uint8_t *host = sh.host();
		std::vector<float> hlast(ref.hn[N - 1u].begin(), ref.hn[N - 1u].end());
		std::memcpy(host, hlast.data(), hlast.size() * sizeof(float));
		std::vector<float> one(V);
		CHECK(r2.be->run_mtp_step(&toks[N], N - 1u, 1u, sh.buf(), 0u, true, one.data()) == 0, "MTP step after restore");
		if (!logits_close(one.data(), mtp_logits[N - 1u], 2e-3, what + " / after restore", N - 1u))
			return;
	}
	std::printf("[PASS] embedded MTP block: prefix, chained draft (pre-norm feed), snapshot over the latent + indexer caches\n");
}

void test_backend_layer_state_transfer()
{
	TempDir td("xfer");
	SynthCfg c = sparse_cfg(2u, 8u);
	c.mtp = false;
	const SynthModel m = gen_model(c, 5600u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "m", path))
		return;
	constexpr uint32_t N = 12u;
	const std::vector<int32_t> toks = rand_tokens(56u, N + 2u, c.vocab);
	const OracleRun ref = run_oracle(m, toks);

	Rig a, b;
	std::vector<float> lg, la, lb;
	if (!make_rig(path, a, 64u, 1u) || !make_rig(path, b, 64u, 1u) || !forward(a, 0u, 0u, toks.data(), N, lg))
		return;
	ScopedSharedBuf sh;
	CHECK(sh.init(1u << 17), "shared buffer");
	std::vector<size_t> offs;
	size_t off = 0u;
	for (uint32_t l = 0u; l < c.layers; l++) {
		const size_t need = a.be->layer_state_bytes(l, N);
		CHECK(need == layer_payload_bytes(c, l, N), "layer state is latent + indexer rows (DSA) or conv + delta state (KDA)");
		CHECK(a.cfg.layer_state_bytes(l, N) == need, "ModelConfig::layer_state_bytes agrees with the backend");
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
	if (!forward(b, 0u, N + 1u, &toks[N + 1u], 1u, lb) || !logits_close(lb.data(), ref.logits[N + 1u], 2e-3, "second decode after import", N + 1u))
		return;
	std::printf("[PASS] prefill/decode layer-state export + import (KDA conv + delta state, DSA latent + indexer rows)\n");
}

void test_backend_recurrent_snapshot_rollback_and_history()
{
	TempDir td("rollback");
	SynthCfg c = sparse_cfg(2u, 8u);
	c.mtp = false;
	const SynthModel m = gen_model(c, 5700u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "m", path))
		return;
	constexpr uint32_t N = 11u;
	const std::vector<int32_t> toks = rand_tokens(57u, N + 6u, c.vocab);
	std::vector<int32_t> alt = toks;
	for (uint32_t i = N; i < N + 6u; i++)
		alt[i] = (toks[i] + 7) % static_cast<int32_t>(c.vocab); /* a different continuation */
	const OracleRun ref = run_oracle(m, toks);
	const OracleRun alt_ref = run_oracle(m, alt);

	/* snapshot / rollback: speculative tokens are undone, then a different continuation is exact. */
	{
		Rig r;
		std::vector<float> lg;
		if (!make_rig(path, r, 64u, 1u) || !forward(r, 0u, 0u, toks.data(), N, lg))
			return;
		CHECK(r.be->snapshot_recurrent_state() == 0, "snapshot recurrent state");
		for (uint32_t p = N; p < N + 3u; p++) {
			if (!forward(r, 0u, p, &toks[p], 1u, lg) || !logits_close(lg.data(), ref.logits[p], 2e-3, "speculative decode", p))
				return;
		}
		CHECK(r.be->rollback_recurrent_state() == 0, "roll the recurrent state back");
		for (uint32_t p = N; p < N + 5u; p++) {
			if (!forward(r, 0u, p, &alt[p], 1u, lg) ||
			    !logits_close(lg.data(), alt_ref.logits[p], 2e-3, "decode after rollback (rewritten latent rows, rebuilt pools)", p))
				return;
		}
	}
	/* zero-replay history: a 4-token verification call, then commit to the state after its second token. */
	{
		Rig r;
		std::vector<float> lg;
		if (!make_rig(path, r, 64u, 1u))
			return;
		if (!forward(r, 0u, 0u, toks.data(), N, lg))
			return;
		CHECK(r.be->set_recurrent_history_mode(true, 4u) == 0, "enable the recurrent history ring after the prefill");
		if (!forward(r, 0u, N, &toks[N], 4u, lg))
			return;
		for (uint32_t i = 0u; i < 4u; i++)
			if (!logits_close(lg.data() + static_cast<size_t>(i) * c.vocab, ref.logits[N + i], 2e-3, "verification call", N + i))
				return;
		CHECK(r.be->commit_recurrent_slot(1u) == 0, "commit the state after 2 of the 4 tokens");
		for (uint32_t p = N + 2u; p < N + 5u; p++) {
			if (!forward(r, 0u, p, &toks[p], 1u, lg) ||
			    !logits_close(lg.data(), ref.logits[p], 2e-3, "decode after a partial commit", p))
				return;
		}
	}
	std::printf("[PASS] recurrent snapshot / rollback and zero-replay history commit (KDA state, DSA pools after rewrites)\n");
}

void test_backend_expert_split_matches_monolithic()
{
	TempDir td("split");
	SynthCfg c = sparse_cfg(2u, 8u);
	c.mtp = false;
	const SynthModel m = gen_model(c, 5805u, QuantKind::None);
	std::string path;
	if (!materialize(m, QuantKind::None, td, "m", path))
		return;
	const uint32_t half = c.n_exp / 2u;
	ExpertSlice pri_sl, sec_sl;
	pri_sl.exp_start = 0u;
	pri_sl.exp_end = half;
	sec_sl.exp_start = half;
	sec_sl.exp_end = c.n_exp;
	sec_sl.experts_only = true; /* leading dense layers own no experts */
	Rig mono, pri, sec;
	if (!open_rig(path, mono) || !open_rig(path, pri, pri_sl) || !open_rig(path, sec, sec_sl, false, false))
		return;
	CHECK(mono.be->alloc_state_slots(64u, 1u) == 0 && pri.be->alloc_state_slots(64u, 1u) == 0 && sec.be->alloc_state(64u) == 0,
	      "allocate state");
	ScopedSharedBuf sh;
	CHECK(sh.init(1u << 16), "shared buffer");
	const size_t in_off = 0u, route_off = 16384u, out_off = 32768u;

	const std::vector<int32_t> toks = rand_tokens(58u, 12u, c.vocab);
	uint32_t remote_hits = 0u;
	auto split_forward = [&](uint32_t pos, uint32_t n, std::vector<float> &out) {
		out.assign(static_cast<size_t>(n) * c.vocab, 0.0f);
		if (pri.be->embed_tokens(&toks[pos], n) != 0)
			return false;
		for (uint32_t l = 0u; l < pri.cfg.n_layers; l++) {
			uint32_t rem = 0u;
			if (pri.be->run_layer_split_moe_begin_slot(l, 0u, pos, n, sec_sl.exp_start, sec_sl.exp_end, sh.buf(), in_off,
								   route_off, true, &rem) != 0)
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
	std::printf("[PASS] expert-split MoE with mHC streams and mixed KDA / DSA layers == monolithic (%u remote expert hits)\n",
		    remote_hits);
}

void test_backend_kv_cache_types()
{
	TempDir td("kvtypes");
	SynthCfg nope = sparse_cfg(2u, 8u); /* NoPE: 32-element latent rows, a multiple of the Q8_0 block size */
	nope.mtp = false;
	const SynthModel mn = gen_model(nope, 5900u, QuantKind::None);
	std::string pn;
	if (!materialize(mn, QuantKind::None, td, "nope", pn))
		return;
	KvPoolConfig q8{};
	q8.max_seq_len = 64u;
	q8.max_slots = 1u;
	q8.kv_type_k = KvCacheType::Q8_0;
	q8.kv_type_v = KvCacheType::Q4_0; /* no V cache: any valid type is accepted and unused */
	Rig rq, rf;
	if (!open_rig(pn, rq) || !open_rig(pn, rf))
		return;
	CHECK(rq.be->alloc_state_paged(q8) == 0, "Q8_0 latent cache over a 32-element row");
	CHECK(rf.be->alloc_state(64u) == 0, "F16 latent cache");
	const std::vector<int32_t> toks = rand_tokens(59u, 14u, nope.vocab);
	std::vector<float> lq, lf;
	if (!forward(rq, 0u, 0u, toks.data(), 12u, lq) || !forward(rf, 0u, 0u, toks.data(), 12u, lf))
		return;
	const float d = max_abs_diff(lq.data(), lf.data(), lq.size());
	CHECK(d > 1e-6f, "quantizing the cache changes the result");
	CHECK(d < 0.3f, "a Q8_0 latent cache stays close to the F16 cache");

	/* Extended KV formats (BF16, F8_E4M3, TQ4, TQ3) + live Bf16 / cached Q8_0 KDA state. */
	const struct {
		KvCacheType          kt;
		RecurrentStateFormat live_s;
		RecurrentStateFormat cached_s;
		float                tol;
		const char          *name;
	} ext_cases[] = {
		{KvCacheType::BF16,    RecurrentStateFormat::Bf16, RecurrentStateFormat::Bf16, 0.10f, "DSA BF16 + KDA Bf16"},
		{KvCacheType::F8_E4M3, RecurrentStateFormat::Bf16, RecurrentStateFormat::Q8_0, 3.00f, "DSA F8_E4M3 + KDA Bf16/Q8_0"},
		{KvCacheType::TQ4,     RecurrentStateFormat::Bf16, RecurrentStateFormat::Q8_0, 4.50f, "DSA TQ4 + KDA Bf16/Q8_0"},
		{KvCacheType::TQ3,     RecurrentStateFormat::Fp32, RecurrentStateFormat::Q8_0, 7.50f, "DSA TQ3 + KDA Fp32/Q8_0"},
	};
	for (const auto &ec : ext_cases) {
		KvPoolConfig kc{};
		kc.max_seq_len         = 64u;
		kc.max_slots           = 2u;
		kc.kv_type_k           = ec.kt;
		kc.kv_type_v           = ec.kt;
		kc.live_state_format   = ec.live_s;
		kc.cached_state_format = ec.cached_s;
		Rig re;
		if (!open_rig(pn, re))
			return;
		CHECK(re.be->alloc_state_paged(kc) == 0, ec.name);
		std::vector<float> le;
		if (!forward(re, 0u, 0u, toks.data(), 12u, le))
			return;
		const float ed = max_abs_diff(le.data(), lf.data(), le.size());
		std::printf("  [info] %s max_abs_diff=%.4e (tol=%.4e)\n", ec.name, ed, ec.tol);
		CHECK(ed < ec.tol, ec.name);
		StateSnapshot snap;
		CHECK(re.be->capture_state_snapshot_slot(0u, 12u, 0u, snap) == 0 &&
		      re.be->restore_state_snapshot_slot(1u, snap, 12u, 0u) == 0,
		      "GLM-5 compressed KDA snapshot capture/restore");
		std::vector<float> d0, d1;
		if (!forward(re, 0u, 12u, &toks[12], 1u, d0) || !forward(re, 1u, 12u, &toks[12], 1u, d1))
			return;
		CHECK(max_abs_diff(d0.data(), d1.data(), nope.vocab) < 0.15f,
		      "GLM-5 restored compressed KDA decode tracks live slot");
	}

	/* A 40-element row (kv_lora 32 + rope 8) cannot use Q8_0/TQ4/TQ3 blocks, but accepts BF16/F8_E4M3. */
	SynthCfg roped = sparse_cfg(2u, 8u);
	roped.rope = 8u;
	roped.mtp = false;
	const SynthModel mr = gen_model(roped, 5901u, QuantKind::None);
	std::string pr;
	if (!materialize(mr, QuantKind::None, td, "roped", pr))
		return;
	Rig rr;
	if (!open_rig(pr, rr))
		return;
	CHECK(rr.be->alloc_state_paged(q8) == -EINVAL, "Q8_0 over a 40-element row is rejected");
	KvPoolConfig bf16_cfg = q8;
	bf16_cfg.kv_type_k = KvCacheType::BF16;
	CHECK(rr.be->alloc_state_paged(bf16_cfg) == 0, "BF16 over a 40-element row is accepted");
	std::printf("[PASS] latent KV cache types + compressed KDA recurrent state under DSA path\n");
}

/* ------------------------------------------------------------------------- */
/* DualGpuEngine integration: placement sizing, topologies, batching, cache  */
/* ------------------------------------------------------------------------- */

EngineOptions engine_opts(const std::string &path, ExecMode mode)
{
	EngineOptions o;
	o.model_path    = path;
	o.mode          = mode;
	o.first_gpu     = GpuChoice::Cpu;
	o.second_gpu    = GpuChoice::Cpu;
	o.target_gpu    = GpuChoice::Cpu;
	o.draft_gpu     = GpuChoice::Cpu;
	o.prefill_gpu   = GpuChoice::Cpu;
	o.decode_gpu    = GpuChoice::Cpu;
	o.context_len   = 96u;
	o.prefill_chunk = 64u;
	o.max_tokens    = 8u;
	o.draft_tokens  = 3u;
	o.temperature   = 0.0f;
	o.wire_f32      = true;
	o.dump_logits   = true;
	return o;
}

bool engine_run(const EngineOptions &o, const std::vector<int32_t> &prompt, RunStats &st, const std::string &what)
{
	DualGpuEngine eng;
	std::string err;
	int rc = eng.init(o, &err);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] %s: init returned %d (%s)\n", what.c_str(), rc, err.c_str());
		g_fails++;
		return false;
	}
	rc = eng.generate(prompt, o.max_tokens, st, nullptr, &err);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] %s: generate returned %d (%s)\n", what.c_str(), rc, err.c_str());
		g_fails++;
		return false;
	}
	return true;
}

int run_batched(const EngineOptions &o, const std::vector<std::vector<int32_t>> &prompts, uint32_t max_tokens,
		std::vector<RunStats> &out, std::string *err)
{
	DualGpuEngine eng;
	int rc = eng.init(o, err);
	if (rc != 0)
		return rc;
	const size_t N = prompts.size();
	out.assign(N, RunStats{});
	std::vector<int> rcs(N, -1);
	std::vector<bool> done(N, false);
	std::string done_err;
	for (size_t i = 0u; i < N; i++) {
		BatchSubmitItem item;
		item.req.prompt_ids = prompts[i];
		item.req.max_tokens = max_tokens;
		item.on_done = [&, i](int r, const RunStats &s, const std::string &e) {
			rcs[i] = r;
			out[i] = s;
			if (r != 0 && done_err.empty())
				done_err = e;
			done[i] = true;
		};
		rc = eng.submit_batch_request(std::move(item));
		if (rc != 0)
			return rc;
	}
	std::string step_err;
	while (eng.step_batch(&step_err, false)) {
	}
	for (size_t i = 0u; i < N; i++) {
		if (!done[i] || rcs[i] != 0) {
			if (err)
				*err = !done_err.empty() ? done_err : step_err;
			return rcs[i] != 0 ? rcs[i] : -EIO;
		}
	}
	return 0;
}

bool same_generation(const RunStats &got, const RunStats &ref, double tol, const std::string &what)
{
	if (got.generated_ids != ref.generated_ids) {
		std::fprintf(stderr, "[FAIL] %s: greedy tokens differ from the reference\n", what.c_str());
		g_fails++;
		return false;
	}
	if (ref.last_logits.empty() || got.last_logits.size() != ref.last_logits.size()) {
		std::fprintf(stderr, "[FAIL] %s: last logits missing (%zu vs %zu values)\n", what.c_str(), got.last_logits.size(),
			     ref.last_logits.size());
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

struct EngineModel {
	SynthModel  m;
	std::string path;
	std::string mtp_path;
};

bool make_engine_model(const SynthCfg &c, uint32_t seed, QuantKind qk, TempDir &td, const std::string &tag, EngineModel &em)
{
	em.m = gen_model(c, seed, qk);
	if (!materialize(em.m, qk, td, tag, em.path))
		return false;
	return !c.mtp || materialize(em.m, qk, td, tag + "_mtp", em.mtp_path, /*mtp_only=*/true);
}

size_t expected_pd_transfer_bytes(const SynthCfg &c, uint32_t prompt_len, KvCacheType kv_k)
{
	const size_t kda_b = (static_cast<size_t>(3u) * c.kw() * (c.conv > 1u ? c.conv - 1u : 0u) +
			      static_cast<size_t>(c.kh) * c.kd * c.kd) *
			     sizeof(float);
	const size_t dsa_b = static_cast<size_t>(prompt_len) *
			     (kv_row_bytes(kv_k, c.row()) + 2u * static_cast<size_t>(c.id) * sizeof(float));
	size_t total = 0u;
	for (uint32_t l = 0u; l < c.layers; l++)
		total += c.is_dsa(l) ? dsa_b : kda_b;
	return total;
}

/* ---- Placement & KV-type validation --------------------------------------------- */

struct SizingModel {
	std::unique_ptr<ModelStore> store;
	ModelConfig                 cfg;
};

/*
 * Scales a synthetic checkpoint's ModelConfig to GLM-5.3-Flash geometry (48 layers: 36 KDA + 12 DSA,
 * 288 routed experts, 4 mHC streams, NoPE 512-elem MLA latent row) to verify placement sizing windows.
 */
bool open_glm5_sizing_model(const std::string &path, uint32_t n_layers, bool all_dsa, SizingModel &sm)
{
	std::string err;
	if (open_model_store(path, sm.store, &err) != 0 || sm.store->parse_model_config(sm.cfg, &err) != 0) {
		std::fprintf(stderr, "[FAIL] cannot open '%s': %s\n", path.c_str(), err.c_str());
		g_fails++;
		return false;
	}
	ModelConfig &c              = sm.cfg;
	c.n_layers                  = n_layers;
	c.max_seq_len               = 1u << 20;
	c.d_model                   = 2048u;
	c.hc_mult                   = 4u;
	c.n_heads                   = 32u;
	c.n_kv_heads                = 1u;
	c.n_experts                 = 288u;
	c.n_experts_used            = 8u;
	c.d_ff                      = 10240u;
	c.d_ff_expert               = 1024u;
	c.d_ff_shared               = 1024u;
	c.first_k_dense_replace     = 1u;
	c.mla.q_lora_rank           = 1536u;
	c.mla.kv_lora_rank          = 512u;
	c.mla.qk_nope_head_dim      = 128u;
	c.mla.qk_rope_head_dim      = 0u;
	c.mla.mla_use_nope          = true;
	c.mla.v_head_dim            = 128u;
	c.head_dim                  = c.mla.qk_head_dim();
	c.rotary_dim                = 0u;
	c.glm5.kda.num_heads        = 16u;
	c.glm5.kda.head_dim         = 128u;
	c.glm5.kda.conv_kernel      = 4u;
	c.glm5.dsa.n_heads          = 16u;
	c.glm5.dsa.head_dim         = 128u;
	c.glm5.dsa.kpool            = 4u;
	c.glm5.dsa.topk             = 2048u;
	c.layer_kinds.assign(n_layers, LayerKind::KdaLinearAttention);
	for (uint32_t l = 0u; l < n_layers; l++) {
		if (all_dsa || (l % 4u) == 3u)
			c.layer_kinds[l] = LayerKind::DsaMla;
	}
	return true;
}

FitPlan glm5_fit_plan(const SizingModel &sm, const EngineOptions &o, uint64_t hip_locked_bytes = 0u)
{
	ModelFootprint fp;
	inspect_model_footprint_store(*sm.store, sm.cfg, o.kv_type_k, o.kv_type_v, fp,
	                              o.state_format);
	FitRequest req;
	std::string err;
	if (build_engine_fit_request(o, *sm.store, sm.cfg, req, &err) != 0)
		return FitPlan{};
	req.hip_locked_bytes = hip_locked_bytes;
	HardwareProfile hw;
	hw.hip_available = true;
	hw.hip_vram_total_bytes = 32ull * 1024ull * 1024ull * 1024ull;
	hw.hip_vram_free_bytes = hw.hip_vram_total_bytes;
	hw.metal_working_set_bytes = 512ull * 1024ull * 1024ull * 1024ull;
	hw.host_ram_bytes = 512ull * 1024ull * 1024ull * 1024ull;
	return plan_model_fit(fp, hw, req);
}

uint32_t hip_layers_of(const SizingModel &sm, EngineOptions o, bool hip_first)
{
	o.mode       = ExecMode::LayerSplit;
	o.first_gpu  = hip_first ? GpuChoice::Hip : GpuChoice::Metal;
	o.second_gpu = hip_first ? GpuChoice::Metal : GpuChoice::Hip;
	o.calibrated.hip_active = true;
	if (o.calibrated.hip_split_ratio <= 0.0f)
		o.calibrated.hip_split_ratio = 0.35f;
	const FitPlan plan = glm5_fit_plan(sm, o);
	if (!plan.fits)
		return 0u;
	return hip_first ? plan.split_layer : (sm.cfg.n_layers - plan.split_layer);
}

void test_engine_placement_and_kv_validation()
{
	TempDir td("engine_sizing");
	SynthCfg c = sparse_cfg(2u, 8u);
	c.layers   = 4u;
	c.dsa_layer = {0u, 1u, 0u, 1u};
	c.mtp      = false;
	std::string path;
	if (!materialize(gen_model(c, 7100u, QuantKind::None), QuantKind::None, td, "m", path))
		return;

	/* 1. DSA layers charge one K-only latent row + per-slot indexer keys and ignore --kv-type-v. */
	{
		SizingModel sm;
		if (!open_glm5_sizing_model(path, 24u, /*all_dsa=*/true, sm))
			return;
		constexpr double kHipUsableShare = 0.9;
		const uint32_t ctx = 65536u, slots = 4u;
		for (KvCacheType k : {KvCacheType::F16, KvCacheType::Q8_0}) {
			const uint64_t kv_b = KvBlockPool::default_pool_blocks(slots, ctx, 0u) * kKvBlockSize * kv_row_bytes(k, 512u);
			const uint64_t dsa_b = static_cast<uint64_t>(slots) *
					       (static_cast<uint64_t>(ctx) * 2ull * 128ull + ((ctx / 4ull) + 2ull) * 128ull) *
					       sizeof(float);
			const uint64_t per_l = kv_b + dsa_b;
			EngineOptions o;
			o.context_len        = ctx;
			o.max_batch_size     = slots;
			o.kv_type_k          = k;
			o.matmul_path        = MatmulPath::Scalar;
			o.hip_vram_budget_gb = static_cast<float>((10.5 * static_cast<double>(per_l) + 6.0e8) / (1e9 * kHipUsableShare));
			for (int dir = 0; dir < 2; dir++) {
				o.kv_type_v        = KvCacheType::F16;
				const uint32_t f16 = hip_layers_of(sm, o, dir == 0);
				o.kv_type_v        = KvCacheType::Q4_0;
				const uint32_t q4  = hip_layers_of(sm, o, dir == 0);
				CHECK(f16 == q4, "Glm5Next placement ignores --kv-type-v (K-only latent cache)");
				CHECK(f16 > 1u && f16 < sm.cfg.n_layers - 1u, "budget cuts the DSA model in both directions");
			}
		}
	}

	/* 2. Mixed 48-layer (36 KDA + 12 DSA) charges KDA fixed recurrent state on KDA layers (not paged KV). */
	{
		SizingModel sm_mix, sm_all_dsa;
		if (!open_glm5_sizing_model(path, 48u, false, sm_mix) || !open_glm5_sizing_model(path, 48u, true, sm_all_dsa))
			return;
		EngineOptions o;
		o.context_len        = 131072u;
		o.max_batch_size     = 8u;
		o.matmul_path        = MatmulPath::Scalar;
		o.hip_vram_budget_gb = 14.0f;
		const uint32_t mix_layers = hip_layers_of(sm_mix, o, true);
		const uint32_t dsa_layers = hip_layers_of(sm_all_dsa, o, true);
		CHECK(mix_layers > dsa_layers, "3:1 KDA/DSA hybrid fits more R9700 layers at long context than all-DSA");

		/* Speculative mode adds KDA history ring slots on KDA layers, reducing fit under a tight budget. */
		EngineOptions o_tight = o;
		o_tight.context_len   = 1024u;
		o_tight.max_batch_size = 1u;
		o_tight.hip_vram_budget_gb = 0.70f;
		const uint32_t non_spec = hip_layers_of(sm_mix, o_tight, true);
		o_tight.mode            = ExecMode::Speculative;
		o_tight.draft_tokens    = 8u;
		const uint32_t spec_fit = hip_layers_of(sm_mix, o_tight, true);
		CHECK(spec_fit <= non_spec, "speculative KDA history ring is accounted for in placement");
	}

	/* 3. Expert-split sizing over 288 routed experts produces valid non-trivial worker counts in both directions. */
	{
		SizingModel sm;
		if (!open_glm5_sizing_model(path, 48u, false, sm))
			return;
		EngineOptions o;
		o.mode               = ExecMode::ExpertSplit;
		o.first_gpu          = GpuChoice::Metal;
		o.second_gpu         = GpuChoice::Hip;
		o.hip_vram_budget_gb = 28.0f;
		o.calibrated.hip_active = true;
		o.calibrated.hip_split_ratio = 0.35f;
		const FitPlan p_hip = glm5_fit_plan(sm, o);
		const uint32_t hip_worker = static_cast<uint32_t>(
			std::lround(static_cast<double>(p_hip.expert_ratio) * sm.cfg.n_experts));
		CHECK(p_hip.fits && hip_worker == 101u,
		      "288-expert default 35% ratio assigns 101 experts to the R9700 worker");

		o.first_gpu  = GpuChoice::Hip;
		o.second_gpu = GpuChoice::Metal;
		const FitPlan p_metal = glm5_fit_plan(sm, o);
		const uint32_t metal_worker = static_cast<uint32_t>(
			std::lround(static_cast<double>(p_metal.expert_ratio) * sm.cfg.n_experts));
		CHECK(p_metal.fits && metal_worker >= 101u && metal_worker < 288u,
		      "HIP-trunk 288-expert split offloads >= 35% to Metal");
	}

	/* 3b. PrefillAccel auto split_layer accounts for HIP FP32 kv_b expansion vs Metal FP16 kv_b. */
	{
		SynthCfg all_dsa_c = sparse_cfg(2u, 8u);
		all_dsa_c.layers = 4u;
		all_dsa_c.dsa_layer = {1u, 1u, 1u, 1u};
		all_dsa_c.mtp = false;
		std::string dsa_path;
		if (!materialize(gen_model(all_dsa_c, 7102u, QuantKind::None), QuantKind::None, td,
		                 "m_dsa", dsa_path))
			return;
		SizingModel sm;
		if (!open_glm5_sizing_model(dsa_path, 4u, /*all_dsa=*/true, sm))
			return;
		EngineOptions o;
		o.mode = ExecMode::PrefillAccel;
		o.context_len = 128u;
		o.prefill_chunk = 128u;
		o.matmul_path = MatmulPath::Scalar;
		o.split_layer = 0u;
		/*
		 * Each DSA layer expands kv_b to 32*512*256*4 = 16 MiB on HIP vs 8 MiB on Metal.
		 * Pick a budget where 3 layers fit at Metal FP16 kv_b but strictly fewer fit at HIP FP32 kv_b.
		 */
		const uint64_t hip_delta_per_layer = 32ull * 512ull * 256ull * sizeof(uint16_t);
		o.decode_gpu = GpuChoice::Cpu;
		o.hip_vram_budget_gb = 1.0f;
		constexpr uint64_t kHip1GUsable = 900000000ull;
		uint64_t metal_3_budget = 0u;
		for (uint64_t step = 1ull << 20; step <= 256ull << 20; step += 1ull << 20) {
			o.prefill_gpu = GpuChoice::Metal;
			o.metal_vram_budget_gb =
				static_cast<float>(static_cast<double>(step) / 1e9);
			const FitPlan mp = glm5_fit_plan(sm, o);
			if (mp.fits && mp.split_layer == 3u) {
				metal_3_budget = step;
				break;
			}
		}
		CHECK(metal_3_budget > 0u,
		      "Metal prefill-accel finds minimal budget fitting 3 DSA layers");
		o.prefill_gpu = GpuChoice::Metal;
		o.metal_vram_budget_gb =
			static_cast<float>(static_cast<double>(metal_3_budget) / 1e9);
		const uint32_t k_metal = glm5_fit_plan(sm, o).split_layer;
		o.prefill_gpu = GpuChoice::Hip;
		o.metal_vram_budget_gb = 0.0f;
		const uint64_t lock_tight =
			(kHip1GUsable > metal_3_budget) ? (kHip1GUsable - metal_3_budget) : 0u;
		const uint32_t k_hip = glm5_fit_plan(sm, o, lock_tight).split_layer;
		const uint64_t wider_budget =
			metal_3_budget + 3u * hip_delta_per_layer + (2ull << 20);
		const uint64_t lock_wide =
			(kHip1GUsable > wider_budget) ? (kHip1GUsable - wider_budget) : 0u;
		const uint32_t k_hip_plus = glm5_fit_plan(sm, o, lock_wide).split_layer;
		CHECK(k_metal == 3u && k_hip < k_metal && k_hip_plus == 3u,
		      "PrefillAccel HIP auto split_layer charges FP32 MLA kv_b expansion");
	}

	/* 4. DualGpuEngine::init validates --kv-type-k against mla.kv_row_elems() and ignores --kv-type-v. */
	{
		EngineOptions q8 = engine_opts(path, ExecMode::SingleCpu);
		q8.kv_type_k     = KvCacheType::Q8_0;
		q8.kv_type_v     = KvCacheType::Q4_0;
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(q8, &err) == 0, "Glm5Next NoPE (32-elem latent row) accepts Q8_0 K and unconstrained V");

		SynthCfg roped = sparse_cfg(2u, 8u);
		roped.rope     = 8u; /* 32 + 8 = 40 elements, not divisible by 32 */
		roped.mtp      = false;
		std::string rpath;
		if (!materialize(gen_model(roped, 7101u, QuantKind::None), QuantKind::None, td, "roped", rpath))
			return;
		q8.model_path = rpath;
		DualGpuEngine eng2;
		CHECK(eng2.init(q8, &err) == -EINVAL, "Glm5Next 40-elem latent row rejects Q8_0 K cache at init");
	}
	std::printf("[PASS] DualGpuEngine Glm5Next placement sizing (48-layer KDA+DSA, 288 experts) and KV-type validation\n");
}

/* ---- DualGpuEngine CPU+CPU topologies ------------------------------------------- */

void test_engine_cpu_topologies()
{
	TempDir td("engine_topo");
	struct Variant {
		const char *name;
		SynthCfg    cfg;
		QuantKind   qk;
		uint32_t    seed;
	};
	std::vector<Variant> variants;
	{
		SynthCfg c = sparse_cfg(2u, 8u);
		c.first_dense = 1u;
		variants.push_back({"original F32: KDA+DSA, mHC x4, sparse DSA, MTP", c, QuantKind::None, 7210u});
	}
	{
		SynthCfg c = sparse_cfg(2u, 8u);
		c.vocab    = 6u; /* small vocab so the MTP drafter accepts some drafts and rejects others */
		c.first_dense = 1u;
		variants.push_back({"original F32: 6-token vocab (accepted + rejected MTP drafts)", c, QuantKind::None, 7211u});
	}
	{
		SynthCfg c      = sparse_cfg(4u, 8u);
		c.layout        = Layout::MlxLm;
		c.presplit_kv_b = true;
		c.first_dense   = 1u;
		variants.push_back({"mlx-lm 4-bit: pre-split kv_b, KDA+DSA, mHC x4, MTP", c, QuantKind::Mlx4, 7212u});
	}

	constexpr uint32_t kPrompt = 22u;
	uint64_t mtp_drafted = 0u, mtp_accepted = 0u;
	for (size_t vi = 0u; vi < variants.size(); vi++) {
		const Variant &V = variants[vi];
		const std::string tag = V.name;
		EngineModel em;
		if (!make_engine_model(V.cfg, V.seed, V.qk, td, "v" + std::to_string(vi), em))
			return;
		const std::vector<int32_t> prompt = rand_tokens(720u + static_cast<uint32_t>(vi), kPrompt, V.cfg.vocab);

		const EngineOptions single = engine_opts(em.path, ExecMode::SingleCpu);
		RunStats ref;
		if (!engine_run(single, prompt, ref, tag + " / single-cpu"))
			return;

		/* Check single-cpu against the double-precision textbook oracle over the full generated sequence. */
		{
			std::vector<int32_t> full = prompt;
			full.insert(full.end(), ref.generated_ids.begin(), ref.generated_ids.end() - 1);
			const OracleRun oref = run_oracle(em.m, full);
			const DVec &want     = oref.logits.back();
			double scale = 1.0, worst = 0.0;
			for (size_t i = 0u; i < want.size(); i++) {
				scale = std::max(scale, std::fabs(want[i]));
				worst = std::max(worst, std::fabs(static_cast<double>(ref.last_logits[i]) - want[i]));
			}
			CHECK(worst <= 3e-3 * scale, "single-cpu DualGpuEngine matches textbook oracle");
		}

		/* LayerSplit: explicit split across KDA/DSA boundary, auto cut, FP16 wire, solo overlapped chunked prefill */
		for (int variant = 0; variant < 4; variant++) {
			EngineOptions o = single;
			o.mode          = ExecMode::LayerSplit;
			o.split_layer   = (variant == 1) ? 0u : 2u;
			o.wire_f32      = (variant != 2);
			o.prefill_chunk = (variant == 3) ? 7u : 64u;
			const std::string what = tag + (variant == 0   ? " / layer-split"
							: variant == 1 ? " / layer-split, auto cut"
							: variant == 2 ? " / layer-split, FP16 wire"
								       : " / layer-split, chunked overlapped prefill");
			RunStats st;
			if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, o.wire_f32 ? 1e-4 : 5e-3, what))
				return;
			CHECK(st.handoff_count > 0u, "layer-split hands the 4x mHC residual across");
		}

		/* ExpertSplit: explicit ratio, automatic ratio, FP16 wire */
		for (int variant = 0; variant < 3; variant++) {
			EngineOptions o = single;
			o.mode          = ExecMode::ExpertSplit;
			o.expert_ratio  = (variant == 1) ? 0.0f : 0.375f;
			o.wire_f32      = (variant != 2);
			const std::string what = tag + (variant == 0   ? " / expert-split"
							: variant == 1 ? " / expert-split, auto ratio"
								       : " / expert-split, FP16 wire");
			RunStats st;
			if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, o.wire_f32 ? 1e-4 : 5e-3, what))
				return;
			CHECK(st.expert_split_count == 3u, "3 of the 8 routed experts live on the worker");
			CHECK(st.expert_split_active_layers > 0u, "the worker serves routed experts");
			if (V.cfg.first_dense > 0u)
				CHECK(st.expert_split_skip_layers > 0u, "the leading dense layer runs locally");
		}

		/* PrefillDecode: single overlapped pass + chunked prefill streaming KDA fixed state & DSA latent+indexer */
		for (int variant = 0; variant < 2; variant++) {
			EngineOptions o = single;
			o.mode          = ExecMode::PrefillDecode;
			o.prefill_chunk = (variant == 0) ? 64u : 6u;
			const std::string what = tag + (variant == 0 ? " / prefill-decode" : " / prefill-decode, chunked");
			RunStats st;
			if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, 1e-4, what))
				return;
			CHECK(st.state_transfer_bytes == expected_pd_transfer_bytes(V.cfg, kPrompt, KvCacheType::F16),
			      "prefill-decode streams KDA recurrent state once per layer and DSA latent+indexer rows without V");
		}

		/* PrefillAccel: partial-layer [0, K) remote prefill + mHC residual_dim() BoundaryHidden handoff */
		for (int variant = 0; variant < 2; variant++) {
			EngineOptions o = single;
			o.mode = ExecMode::PrefillAccel;
			o.split_layer = 2u;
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
			      "prefill-accel streams [0, K) state and mHC boundary hidden");
		}

		/* Native MTP speculation: embedded block, standalone checkpoint, chunked prefill (exercises d_model MTP handoff!) */
		if (V.cfg.mtp) {
			for (int variant = 0; variant < 3; variant++) {
				EngineOptions o = single;
				o.mode          = ExecMode::Speculative;
				o.draft_mode    = DraftMode::Mtp;
				if (variant == 1)
					o.mtp_model_path = em.mtp_path;
				if (variant == 2)
					o.prefill_chunk = 7u;
				const std::string what = tag + (variant == 0   ? " / native MTP"
								: variant == 1 ? " / native MTP, standalone checkpoint"
									       : " / native MTP, chunked prefill");
				RunStats st;
				if (!engine_run(o, prompt, st, what) || !same_generation(st, ref, 1e-4, what))
					return;
				CHECK(st.spec_zero_replay, "Glm5Next KDA+DSA target speculates zero-replay via KDA history ring");
				CHECK(st.spec_rounds > 0u && st.spec_drafted > 0u, "the MTP block drafted tokens");
				mtp_drafted += st.spec_drafted;
				mtp_accepted += st.spec_accepted;
			}
		}
	}
	if (!(mtp_accepted > 0u && mtp_accepted < mtp_drafted)) {
		std::fprintf(stderr,
			     "[FAIL] Glm5Next MTP runs must both accept and reject drafts (history commit + rollback), got %llu of %llu\n",
			     static_cast<unsigned long long>(mtp_accepted), static_cast<unsigned long long>(mtp_drafted));
		g_fails++;
		return;
	}
	std::printf("[PASS] DualGpuEngine Glm5Next CPU+CPU: layer-split / expert-split / prefill-decode / zero-replay MTP == "
		    "single-cpu (%zu checkpoints; MTP accepted %llu of %llu drafts)\n",
		    variants.size(), static_cast<unsigned long long>(mtp_accepted), static_cast<unsigned long long>(mtp_drafted));
}

/* ---- Batched decode ------------------------------------------------------------- */

void test_engine_batched_slots_match_single_slot()
{
	TempDir td("engine_batch");
	SynthCfg c    = sparse_cfg(2u, 8u);
	c.first_dense = 1u;
	EngineModel em;
	if (!make_engine_model(c, 7300u, QuantKind::None, td, "m", em))
		return;
	const uint32_t lens[4] = {6u, 21u, 3u, 35u};
	std::vector<std::vector<int32_t>> prompts;
	for (uint32_t i = 0u; i < 4u; i++)
		prompts.push_back(rand_tokens(730u + i, lens[i], c.vocab));
	constexpr uint32_t kTokens = 6u;

	EngineOptions one = engine_opts(em.path, ExecMode::SingleCpu);
	one.max_tokens    = kTokens;
	one.prefill_chunk = 4u;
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
			o.split_layer = 2u;
			name          = "layer-split";
		} else if (mode == 2) {
			o.mode         = ExecMode::ExpertSplit;
			o.expert_ratio = 0.375f;
			name           = "expert-split";
		} else if (mode == 3) {
			o.mode       = ExecMode::Speculative;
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
	std::printf("[PASS] DualGpuEngine Glm5Next batched decode over 4 slots (single-cpu / layer-split / expert-split / MTP "
		    "target) == single-slot\n");
}

/* ---- Prefix cache & pure-DSA CoW safety ----------------------------------------- */

void test_engine_prefix_cache_and_pure_dsa_safety()
{
	TempDir td("engine_prefix");
	SynthCfg c    = sparse_cfg(2u, 8u);
	c.first_dense = 1u;
	EngineModel em;
	if (!make_engine_model(c, 7400u, QuantKind::None, td, "m", em))
		return;

	const std::vector<int32_t> a = rand_tokens(740u, 22u, c.vocab);

	/* 1. Hybrid KDA+DSA host-RAM PrefixCache on SingleCpu, LayerSplit, and Speculative native MTP. */
	struct CacheCase {
		const char *name;
		ExecMode    mode;
	};
	const CacheCase cases[] = {
		{"single-cpu", ExecMode::SingleCpu},
		{"layer-split", ExecMode::LayerSplit},
		{"native MTP", ExecMode::Speculative},
	};
	for (const CacheCase &k : cases) {
		EngineOptions o      = engine_opts(em.path, k.mode);
		o.max_tokens         = 7u;
		o.split_layer        = 2u;
		o.draft_mode         = DraftMode::Mtp;
		o.prefix_cache_slots = 4u;
		o.prefix_cache_mb    = 64u;
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, (std::string(k.name) + " prefix-cache init").c_str());
		RunStats sa;
		CHECK(eng.generate(a, o.max_tokens, sa, nullptr, &err) == 0, (std::string(k.name) + " generate A").c_str());
		CHECK(eng.prefix_cache_stats().entries >= 1u, "finished request stored a Glm5Next snapshot");

		std::vector<int32_t> b = a;
		b.insert(b.end(), sa.generated_ids.begin(), sa.generated_ids.end());
		const std::vector<int32_t> tail = rand_tokens(741u, 5u, c.vocab);
		b.insert(b.end(), tail.begin(), tail.end());

		RunStats sb;
		CHECK(eng.generate(b, 6u, sb, nullptr, &err) == 0, (std::string(k.name) + " generate B").c_str());
		CHECK(sb.prefix_cache_hit && sb.cached_prompt_tokens == a.size() + sa.generated_ids.size() - 1u,
		      "B restored KDA + DSA (+ MTP boundary hidden) from host PrefixCache");

		EngineOptions cold = engine_opts(em.path, ExecMode::SingleCpu);
		cold.max_tokens    = 6u;
		RunStats ref_b;
		if (!engine_run(cold, b, ref_b, std::string(k.name) + " cold B") ||
		    !same_generation(sb, ref_b, 1e-4, std::string(k.name) + " restored B == cold B"))
			return;
	}

	/* 2. Pure-DSA Glm5Next (zero KDA layers) with PrefixCache OFF must not CoW-skip indexer prefill. */
	{
		SynthCfg dsa_only  = sparse_cfg(2u, 8u);
		dsa_only.dsa_layer = {1u, 1u, 1u, 1u};
		dsa_only.mtp       = false;
		std::string dpath;
		if (!materialize(gen_model(dsa_only, 7402u, QuantKind::None), QuantKind::None, td, "pure_dsa", dpath))
			return;
		const std::vector<int32_t> pa = rand_tokens(742u, 38u, dsa_only.vocab);
		std::vector<int32_t> pb(pa.begin(), pa.begin() + 33u);
		const std::vector<int32_t> tail = rand_tokens(743u, 5u, dsa_only.vocab);
		pb.insert(pb.end(), tail.begin(), tail.end());

		EngineOptions o = engine_opts(dpath, ExecMode::SingleCpu);
		o.max_tokens    = 6u;
		RunStats ref_b;
		if (!engine_run(o, pb, ref_b, "pure-DSA cold B"))
			return;
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, "pure-DSA init");
		RunStats sa, sb;
		CHECK(eng.generate(pa, o.max_tokens, sa, nullptr, &err) == 0, "pure-DSA generate A");
		CHECK(eng.generate(pb, o.max_tokens, sb, nullptr, &err) == 0, "pure-DSA generate B");
		CHECK(!sb.prefix_cache_hit, "pure-DSA without PrefixCache does not KV-only CoW-skip per-slot indexer rows");
		if (!same_generation(sb, ref_b, 1e-4, "pure-DSA second request == cold reference"))
			return;
	}
	std::printf("[PASS] DualGpuEngine Glm5Next PrefixCache (single-cpu / layer-split / MTP) and pure-DSA indexer safety\n");
}

/* ---- Pooled embeddings ---------------------------------------------------------- */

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
			std::fprintf(stderr, "[FAIL] %s / %s embedding: returned %d (%s)\n", what.c_str(), p.name, rc, err.c_str());
			g_fails++;
			return false;
		}
		const DVec want = pooled_oracle_hidden(ref, p.pool, p.l2);
		double scale = 1.0, worst = 0.0;
		for (double w : want)
			scale = std::max(scale, std::fabs(w));
		if (got.size() != want.size()) {
			std::fprintf(stderr, "[FAIL] %s / %s embedding: %zu values, expected %zu\n", what.c_str(), p.name, got.size(),
				     want.size());
			g_fails++;
			return false;
		}
		for (size_t j = 0u; j < want.size(); j++)
			worst = std::max(worst, std::fabs(static_cast<double>(got[j]) - want[j]));
		if (!(worst <= tol * scale)) {
			std::fprintf(stderr, "[FAIL] %s / %s embedding differs from oracle by %.3e (limit %.3e)\n", what.c_str(),
				     p.name, worst, tol * scale);
			g_fails++;
			return false;
		}
	}
	RunStats st;
	rc = eng.generate(prompt, o.max_tokens, st, nullptr, &err);
	if (rc != 0) {
		std::fprintf(stderr, "[FAIL] %s: generating after embeddings returned %d (%s)\n", what.c_str(), rc, err.c_str());
		g_fails++;
		return false;
	}
	return same_generation(st, want_gen, 1e-4, what + " / generation after embeddings");
}

void test_engine_embeddings_match_oracle()
{
	TempDir td("engine_embed");
	SynthCfg c    = sparse_cfg(2u, 8u);
	c.first_dense = 1u;
	EngineModel em;
	if (!make_engine_model(c, 7500u, QuantKind::None, td, "m", em))
		return;
	const std::vector<int32_t> prompt = rand_tokens(750u, 22u, c.vocab);
	const OracleRun ref               = run_oracle(em.m, prompt);
	const EngineOptions single        = engine_opts(em.path, ExecMode::SingleCpu);
	RunStats want_gen;
	if (!engine_run(single, prompt, want_gen, "single-cpu reference generation"))
		return;

	struct Case {
		const char *name;
		ExecMode    mode;
		uint32_t    chunk;
	};
	const Case cases[] = {
		{"single-cpu", ExecMode::SingleCpu, 64u},
		{"single-cpu, chunked prefill", ExecMode::SingleCpu, 6u},
		{"layer-split", ExecMode::LayerSplit, 64u},
		{"layer-split, chunked prefill", ExecMode::LayerSplit, 6u},
		{"expert-split", ExecMode::ExpertSplit, 64u},
		{"prefill-decode", ExecMode::PrefillDecode, 64u},
		{"prefill-accel", ExecMode::PrefillAccel, 64u},
		{"native MTP target", ExecMode::Speculative, 64u},
	};
	for (const Case &k : cases) {
		EngineOptions o = single;
		o.mode          = k.mode;
		o.prefill_chunk = k.chunk;
		o.split_layer   = 2u;
		o.expert_ratio  = 0.375f;
		if (k.mode == ExecMode::Speculative)
			o.draft_mode = DraftMode::Mtp;
		if (!embeddings_match_oracle(o, prompt, ref, want_gen, 3e-3, k.name))
			return;
	}
	std::printf("[PASS] DualGpuEngine Glm5Next embeddings == oracle (single-cpu / layer-split / expert-split / "
		    "prefill-decode / MTP target)\n");
}

} /* namespace */

int main()
{
	test_sinkhorn_worked_examples();
	test_sinkhorn_is_doubly_stochastic();
	test_mhc_mix_matches_textbook();
	test_mhc_collapse_and_expand();
	test_kda_log_decay();
	test_kda_conv_silu_and_state();
	test_kda_norms_and_output_gate();
	test_kda_step_worked_example();
	test_kda_chunk_wy_matches_steps();
	test_kda_chunk_wy_carries_state_across_calls();
	test_dsa_layernorm();
	test_dsa_pool_block();
	test_dsa_index_scores();
	test_dsa_select_attends_everything_when_short();
	test_dsa_select_topk_blocks_and_tail();
	test_dsa_select_ties_and_relu_floor();
	test_dsa_attention_over_all_keys_equals_dense_mla();
	test_dsa_attention_over_subset_equals_decompressed_subset();
	test_glm5_model_type_gate();
	test_glm5_config_flash_real_size();
	test_glm5_config_layer_types();
	test_glm5_config_rejections();
	test_hf_expected_in_dim_for_glm5_names();
	test_hf_config_end_to_end();
	test_manifest_original_and_mlx_lm_layouts();
	test_manifest_errors_and_expert_only();
	test_manifest_rejects_inconsistent_indexer_params();
	test_uncompressed_indexer_manifest();
	test_store_ignores_vision_tower_and_duplicate_mtp_tensors();
	test_backend_matches_textbook_oracle();
	test_backend_kda_prefill_across_chunk_boundary();
	test_backend_chunked_prefill_equals_single_steps();
	test_backend_batched_slots_are_isolated();
	test_backend_snapshot_restore();
	test_backend_embedded_mtp();
	test_backend_layer_state_transfer();
	test_backend_recurrent_snapshot_rollback_and_history();
	test_backend_expert_split_matches_monolithic();
	test_backend_kv_cache_types();
	test_engine_placement_and_kv_validation();
	test_engine_cpu_topologies();
	test_engine_batched_slots_match_single_slot();
	test_engine_prefix_cache_and_pure_dsa_safety();
	test_engine_embeddings_match_oracle();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_glm5: %d FAILED\n", g_fails);
		return 1;
	}
	std::printf("test_engine_glm5: ALL PASSED\n");
	return 0;
}
