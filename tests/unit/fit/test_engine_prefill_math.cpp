/*
 * Cinder: tests/test_engine_prefill_math.cpp
 *
 * Unit tests for the Stage 1B shared contracts (engine/prefill_kernels.h):
 *   - flash_attn_prefill_eligible / deltanet_chunk_prefill_eligible boundaries
 *   - deltanet_chunk_scratch_bytes formula and 64-bit overflow safety
 *   - deltanet_chunk_wy_ref_cpu (exact Chunked WY algorithm) vs the step-by-step recurrence
 *     of backend_cpu.cpp on both y_out and the final recurrent state.
 */

#include "core/prefill_kernels.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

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

inline float silu_f32(float x)    { return x / (1.0f + std::exp(-x)); }
inline float sigmoid_f32(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void test_flash_attn_eligible()
{
	CHECK(kFlashAttnBlockN == kKvBlockSize, "FlashAttn block == KV block");
	CHECK(flash_attn_prefill_eligible(16u, 64u, false), "16 tokens / hd64 eligible");
	CHECK(flash_attn_prefill_eligible(16u, 128u, false), "16 tokens / hd128 eligible");
	CHECK(flash_attn_prefill_eligible(16u, 256u, false), "16 tokens / hd256 eligible");
	CHECK(flash_attn_prefill_eligible(4096u, 128u, false), "long prompt eligible");
	CHECK(flash_attn_prefill_eligible(0xFFFFFFFFu, 128u, false), "max n_tokens eligible");
	CHECK(!flash_attn_prefill_eligible(15u, 128u, false), "15 tokens below threshold");
	CHECK(!flash_attn_prefill_eligible(1u, 128u, false), "decode token ineligible");
	CHECK(!flash_attn_prefill_eligible(0u, 128u, false), "0 tokens ineligible");
	CHECK(!flash_attn_prefill_eligible(64u, 128u, true), "batched ineligible");
	CHECK(!flash_attn_prefill_eligible(64u, 32u, false), "hd32 ineligible");
	CHECK(!flash_attn_prefill_eligible(64u, 96u, false), "hd96 ineligible");
	CHECK(!flash_attn_prefill_eligible(64u, 192u, false), "hd192 ineligible");
	CHECK(!flash_attn_prefill_eligible(64u, 512u, false), "hd512 ineligible");
	CHECK(!flash_attn_prefill_eligible(64u, 0u, false), "hd0 ineligible");
}

void test_flash_splitk_policy()
{
	/* Per-split byte cap: 128 items * 16 heads * (128 * 4 + 8) = 1,064,960 B (~1.02 MiB). */
	CHECK(flash_splitk_max_splits_for_bytes(kMaxFlashSplitKBytes, 128u, 16u, 128u) == 31u,
	      "32 MiB cap yields 31 splits for 128x16x128");
	CHECK(flash_splitk_max_splits_for_bytes(kMaxFlashSplitKBytes, 128u, 32u, 128u) == 15u,
	      "32 MiB cap yields 15 splits for 128x32x128");
	CHECK(flash_splitk_max_splits_for_bytes(kMaxFlashSplitKBytes, 512u, 64u, 256u) == 0u,
	      "oversized shape yields 0 splits under 32 MiB cap");
	CHECK(flash_splitk_max_splits_for_bytes(kMaxFlashSplitKBytes, 16u, 4u, 64u, 32u) == 32u,
	      "small shape clamped to max_split_k=32");
	CHECK(flash_splitk_max_splits_for_bytes(0u, 128u, 16u, 128u) == 0u, "zero cap -> 0 splits");
	CHECK(flash_splitk_max_splits_for_bytes(kMaxFlashSplitKBytes, 0u, 16u, 128u) == 0u,
	      "zero items -> 0");
	CHECK(flash_splitk_max_splits_for_bytes(kMaxFlashSplitKBytes, 128u, 0u, 128u) == 0u,
	      "zero heads -> 0");
	CHECK(flash_splitk_max_splits_for_bytes(kMaxFlashSplitKBytes, 128u, 16u, 0u) == 0u,
	      "zero hd -> 0");
	CHECK(flash_splitk_max_splits_for_bytes(kMaxFlashSplitKBytes, 0xFFFFFFFFu, 64u, 256u) == 0u,
	      "overflow-safe huge n_items");

	/* Short KV stays single-pass (< 2 * 16 blocks = 512 tokens, 31 blocks = 496 tokens). */
	CHECK(choose_flash_split_k(496u, 4u, 16u, 32u, 160u, 32u) == 1u,
	      "496 KV tokens stays single-pass");
	CHECK(choose_flash_split_k(512u, 4u, 16u, 32u, 160u, 32u) == 2u,
	      "512 KV tokens enables 2 splits");

	/* Narrow grid over long context scales up to saturate target_wg = 160. */
	/* 16 heads * ceil(128 / 32) = 64 base_wg -> want = ceil(160/64) = 3 splits. */
	CHECK(choose_flash_split_k(4096u, 16u, 128u, 32u, 160u, 16u) == 3u,
	      "16h x 128t @ 4k -> 3 splits");
	/* Br = 64 halves base_wg to 32 -> want = ceil(160/32) = 5 splits. */
	CHECK(choose_flash_split_k(4096u, 16u, 128u, 64u, 160u, 16u) == 5u,
	      "Br=64 16h x 128t @ 4k -> 5 splits");
	/* Wide grid already saturates target_wg -> single-pass. */
	CHECK(choose_flash_split_k(16384u, 32u, 256u, 32u, 160u, 16u) == 1u,
	      "256 base_wg stays single-pass");
	/* Buffer capacity cap clamps splits cleanly, falling back to 1 when < 2. */
	CHECK(choose_flash_split_k(16384u, 4u, 16u, 32u, 160u, 4u) == 4u,
	      "clamped by max_splits_by_buf=4");
	CHECK(choose_flash_split_k(16384u, 4u, 16u, 32u, 160u, 1u) == 1u,
	      "buf cap 1 -> single-pass");
	CHECK(choose_flash_split_k(16384u, 4u, 16u, 32u, 160u, 0u) == 1u,
	      "buf cap 0 -> single-pass");
	/* Clamped by max_split_k = 32 even when 4 base_wg wants 40 splits. */
	CHECK(choose_flash_split_k(65536u, 4u, 16u, 32u, 160u, 64u, 32u) == 32u,
	      "clamped to max_split_k=32");
	/* Zero guards. */
	CHECK(choose_flash_split_k(4096u, 0u, 16u, 32u, 160u, 32u) == 1u, "zero heads -> 1");
	CHECK(choose_flash_split_k(4096u, 4u, 0u, 32u, 160u, 32u) == 1u, "zero items -> 1");
	CHECK(choose_flash_split_k(4096u, 4u, 16u, 0u, 160u, 32u) == 1u, "zero tile_br -> 1");
	CHECK(choose_flash_split_k(4096u, 4u, 16u, 32u, 0u, 32u) == 1u, "zero target_wg -> 1");

	/* Br = 64 promotion policy for single-pass Metal 4 MPP FlashAttention. */
	CHECK(!flash_attn_mpp_use_br64(64u, 16u, 63u), "n_items < 64 stays Br=32");
	CHECK(!flash_attn_mpp_use_br64(64u, 16u, 128u), "16 * 2 = 32 TGs < 64 stays Br=32");
	CHECK(flash_attn_mpp_use_br64(64u, 16u, 256u), "hd=64 16 * 4 = 64 TGs uses Br=64");
	CHECK(flash_attn_mpp_use_br64(128u, 16u, 257u), "hd=128 16 * 5 = 80 TGs uses Br=64");
	CHECK(!flash_attn_mpp_use_br64(256u, 32u, 512u), "hd=256 always stays Br=32");
	CHECK(!flash_attn_mpp_use_br64(128u, 0u, 512u), "zero heads stays Br=32");
}

void test_deltanet_eligible()
{
	CHECK(deltanet_chunk_prefill_eligible(32u, 128u, 128u, false, false), "32 / 128 / 128 eligible");
	CHECK(deltanet_chunk_prefill_eligible(32u, 64u, 32u, false, false), "k64 / v32 eligible");
	CHECK(deltanet_chunk_prefill_eligible(32u, 64u, 64u, false, false), "k64 / v64 eligible");
	CHECK(deltanet_chunk_prefill_eligible(32u, 128u, 256u, false, false), "v256 eligible");
	CHECK(deltanet_chunk_prefill_eligible(1000u, 128u, 192u, false, false), "v192 eligible");
	CHECK(!deltanet_chunk_prefill_eligible(31u, 128u, 128u, false, false), "31 tokens below threshold");
	CHECK(!deltanet_chunk_prefill_eligible(1u, 128u, 128u, false, false), "decode ineligible");
	CHECK(!deltanet_chunk_prefill_eligible(0u, 128u, 128u, false, false), "0 tokens ineligible");
	CHECK(!deltanet_chunk_prefill_eligible(64u, 128u, 128u, true, false), "batched ineligible");
	CHECK(!deltanet_chunk_prefill_eligible(64u, 128u, 128u, false, true), "record_history ineligible");
	CHECK(!deltanet_chunk_prefill_eligible(64u, 32u, 128u, false, false), "k32 ineligible");
	CHECK(!deltanet_chunk_prefill_eligible(64u, 96u, 128u, false, false), "k96 ineligible");
	CHECK(!deltanet_chunk_prefill_eligible(64u, 256u, 128u, false, false), "k256 ineligible");
	CHECK(!deltanet_chunk_prefill_eligible(64u, 0u, 128u, false, false), "k0 ineligible");
	CHECK(!deltanet_chunk_prefill_eligible(64u, 128u, 0u, false, false), "v0 ineligible");
	CHECK(!deltanet_chunk_prefill_eligible(64u, 128u, 16u, false, false), "v16 ineligible");
	CHECK(!deltanet_chunk_prefill_eligible(64u, 128u, 48u, false, false), "v48 (not tile-aligned) ineligible");
	CHECK(!deltanet_chunk_prefill_eligible(64u, 128u, 288u, false, false), "v288 > 256 ineligible");
	CHECK(!deltanet_chunk_prefill_eligible(64u, 128u, 512u, false, false), "v512 ineligible");
}

void test_scratch_bytes()
{
	/* cap * v_heads * (3K + 2V + 1) * 4 */
	CHECK(deltanet_chunk_scratch_bytes(128u, 32u, 128u, 128u) == 128ull * 32ull * (3ull * 128 + 2ull * 128 + 1ull) * 4ull,
	      "scratch bytes cap=128 vh=32 K=V=128");
	CHECK(deltanet_chunk_scratch_bytes(128u, 32u, 128u, 128u) == 10502144ull, "cap=128 ~10.0 MiB literal");
	CHECK(deltanet_chunk_scratch_bytes(512u, 32u, 128u, 128u) == 42008576ull, "cap=512 literal");
	CHECK(deltanet_chunk_scratch_bytes(1u, 1u, 64u, 32u) == (3ull * 64 + 2ull * 32 + 1ull) * 4ull, "minimal shape");
	CHECK(deltanet_chunk_scratch_bytes(0u, 32u, 128u, 128u) == 0ull, "zero tokens -> zero bytes");
	CHECK(deltanet_chunk_scratch_bytes(128u, 0u, 128u, 128u) == 0ull, "zero heads -> zero bytes");
	/* Linear in tokens. */
	CHECK(deltanet_chunk_scratch_bytes(256u, 8u, 64u, 64u) == 2ull * deltanet_chunk_scratch_bytes(128u, 8u, 64u, 64u),
	      "linear in max_tokens");
	/* 64-bit arithmetic without 32-bit intermediate wraparound (exact in-range product > 4 GiB). */
	const uint64_t big = deltanet_chunk_scratch_bytes(1u << 20, 1u << 10, 256u, 256u);
	CHECK(big == (1ull << 30) * (3ull * 256ull + 2ull * 256ull + 1ull) * 4ull,
	      "exact 64-bit product for large tokens*heads without 32-bit wrap");
	CHECK(big > 0xFFFFFFFFull, "exceeds 4 GiB without wrap");
}

/* ---- Step-by-step recurrence oracle (identical math to backend_cpu.cpp) ---- */

void deltanet_step_oracle(const float *qkv_conv, const float *z_all, const float *a_all, const float *b_all,
			  const float *dt_bias, const float *ssm_a, const float *norm_w,
			  float *S_all, float *y_out, uint32_t n_tokens,
			  uint32_t k_heads, uint32_t v_heads, uint32_t k_dim, uint32_t v_dim,
			  uint32_t qkv_dim, float rms_eps, bool gate_sigmoid,
			  bool v_head_interleaved = false)
{
	const uint32_t qk_total  = k_heads * k_dim;
	const uint32_t inner_dim = v_heads * v_dim;
	const float    q_scale   = 1.0f / std::sqrt(static_cast<float>(k_dim));
	std::vector<float> row(qkv_dim), delta(v_dim), y_head(v_dim);

	for (uint32_t t = 0; t < n_tokens; t++) {
		for (uint32_t c = 0; c < qkv_dim; c++)
			row[c] = qkv_conv[static_cast<size_t>(t) * qkv_dim + c];
		float *q_ptr = row.data();
		float *k_ptr = row.data() + qk_total;
		const float *v_ptr = row.data() + 2u * qk_total;
		for (uint32_t kh = 0; kh < k_heads; kh++) {
			float *qh = q_ptr + static_cast<size_t>(kh) * k_dim;
			float *kp = k_ptr + static_cast<size_t>(kh) * k_dim;
			float q_ss = 0.0f, k_ss = 0.0f;
			for (uint32_t i = 0; i < k_dim; i++) {
				q_ss += qh[i] * qh[i];
				k_ss += kp[i] * kp[i];
			}
			const float q_inv = q_scale / std::sqrt(q_ss + 1e-6f);
			const float k_inv = 1.0f / std::sqrt(k_ss + 1e-6f);
			for (uint32_t i = 0; i < k_dim; i++) {
				qh[i] *= q_inv;
				kp[i] *= k_inv;
			}
		}

		for (uint32_t vh = 0; vh < v_heads; vh++) {
			const uint32_t kh_rep = (v_heads >= k_heads) ? (v_heads / k_heads) : 1u;
			const uint32_t kh     = v_head_interleaved ? ((vh / kh_rep) % k_heads) : (vh % k_heads);
			const float *qh = q_ptr + static_cast<size_t>(kh) * k_dim;
			const float *kp = k_ptr + static_cast<size_t>(kh) * k_dim;
			const float *vp = v_ptr + static_cast<size_t>(vh) * v_dim;
			const float a_in = a_all[static_cast<size_t>(t) * v_heads + vh] + dt_bias[vh];
			const float sp   = (a_in > 20.0f) ? a_in : std::log1p(std::exp(a_in));
			const float decay = std::exp(ssm_a[vh] * sp);
			const float beta  = sigmoid_f32(b_all[static_cast<size_t>(t) * v_heads + vh]);
			float *S = S_all + static_cast<size_t>(vh) * k_dim * v_dim;

			for (size_t idx = 0; idx < static_cast<size_t>(k_dim) * v_dim; idx++)
				S[idx] *= decay;
			for (uint32_t j = 0; j < v_dim; j++) {
				float s = 0.0f;
				for (uint32_t i = 0; i < k_dim; i++)
					s += S[static_cast<size_t>(i) * v_dim + j] * kp[i];
				delta[j] = beta * (vp[j] - s);
			}
			for (uint32_t i = 0; i < k_dim; i++)
				for (uint32_t j = 0; j < v_dim; j++)
					S[static_cast<size_t>(i) * v_dim + j] += kp[i] * delta[j];
			for (uint32_t j = 0; j < v_dim; j++) {
				float s = 0.0f;
				for (uint32_t i = 0; i < k_dim; i++)
					s += S[static_cast<size_t>(i) * v_dim + j] * qh[i];
				y_head[j] = s;
			}

			float ss = 0.0f;
			for (uint32_t j = 0; j < v_dim; j++)
				ss += y_head[j] * y_head[j];
			const float inv = 1.0f / std::sqrt(ss / static_cast<float>(v_dim) + rms_eps);
			float *yo = y_out + static_cast<size_t>(t) * inner_dim + static_cast<size_t>(vh) * v_dim;
			const float *zh = z_all + static_cast<size_t>(t) * inner_dim + static_cast<size_t>(vh) * v_dim;
			for (uint32_t j = 0; j < v_dim; j++) {
				yo[j] = y_head[j] * inv * norm_w[j];
				yo[j] *= gate_sigmoid ? sigmoid_f32(zh[j]) : silu_f32(zh[j]);
			}
		}
	}
}

struct Lcg {
	uint64_t s;
	float next() /* uniform [-1, 1) */
	{
		s = s * 6364136223846793005ULL + 1442695040888963407ULL;
		return static_cast<float>(static_cast<int32_t>(s >> 33)) / 1073741824.0f - 1.0f;
	}
};

enum class DecayMode { Slow, Fast, Mixed };

const char *decay_name(DecayMode m)
{
	switch (m) {
	case DecayMode::Slow:  return "slow";
	case DecayMode::Fast:  return "fast";
	case DecayMode::Mixed: return "mixed";
	}
	return "?";
}

bool all_finite(const std::vector<float> &v)
{
	for (float x : v)
		if (!std::isfinite(x))
			return false;
	return true;
}

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	double m = 0.0;
	for (size_t i = 0; i < a.size(); i++)
		m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
	return m;
}

void run_wy_case(uint32_t n_tokens, uint32_t k_dim, uint32_t v_dim, bool gate_sigmoid, DecayMode mode,
		 bool v_head_interleaved = false)
{
	constexpr uint32_t k_heads = 2u, v_heads = 4u;
	const uint32_t qk_total  = k_heads * k_dim;
	const uint32_t inner_dim = v_heads * v_dim;
	const uint32_t qkv_dim   = 2u * qk_total + inner_dim;
	const float    rms_eps   = 1e-6f;

	Lcg rng{0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(n_tokens) << 32) ^ (k_dim << 8) ^ v_dim ^
		(gate_sigmoid ? 0x55ull : 0ull) ^ (static_cast<uint64_t>(mode) << 20)};

	std::vector<float> qkv(static_cast<size_t>(n_tokens) * qkv_dim);
	std::vector<float> z(static_cast<size_t>(n_tokens) * inner_dim);
	std::vector<float> a(static_cast<size_t>(n_tokens) * v_heads);
	std::vector<float> b(static_cast<size_t>(n_tokens) * v_heads);
	std::vector<float> dt_bias(v_heads), ssm_a(v_heads), norm_w(v_dim);
	std::vector<float> S0(static_cast<size_t>(v_heads) * k_dim * v_dim);

	for (auto &x : qkv) x = rng.next();
	for (auto &x : z)   x = 2.0f * rng.next();
	for (auto &x : b)   x = 2.0f * rng.next();
	for (auto &x : norm_w) x = 1.0f + 0.25f * rng.next();
	for (auto &x : S0)  x = 0.3f * rng.next();
	for (auto &x : a)   x = 2.0f * rng.next();
	for (uint32_t h = 0; h < v_heads; h++) {
		switch (mode) {
		case DecayMode::Slow:  /* g ~ -1e-3 .. -1e-2 per token: near-identity decay */
			dt_bias[h] = -4.0f;
			ssm_a[h]   = -0.05f - 0.01f * static_cast<float>(h);
			break;
		case DecayMode::Fast:  /* g ~ -80 per token: decay underflows to 0 within a chunk */
			dt_bias[h] = 10.0f;
			ssm_a[h]   = -8.0f - static_cast<float>(h);
			break;
		case DecayMode::Mixed: /* per-head slow / medium / fast / extreme */
			dt_bias[h] = (h == 0u) ? -4.0f : (h == 1u) ? 0.0f : (h == 2u) ? 2.0f : 25.0f;
			ssm_a[h]   = (h == 0u) ? -0.02f : (h == 1u) ? -0.5f : (h == 2u) ? -3.0f : -12.0f;
			break;
		}
	}

	std::vector<float> S_ref = S0, S_wy = S0;
	std::vector<float> y_ref(static_cast<size_t>(n_tokens) * inner_dim, 0.0f);
	std::vector<float> y_wy(y_ref.size(), 0.0f);

	deltanet_step_oracle(qkv.data(), z.data(), a.data(), b.data(), dt_bias.data(), ssm_a.data(), norm_w.data(),
			     S_ref.data(), y_ref.data(), n_tokens, k_heads, v_heads, k_dim, v_dim, qkv_dim,
			     rms_eps, gate_sigmoid, v_head_interleaved);
	deltanet_chunk_wy_ref_cpu(qkv.data(), z.data(), a.data(), b.data(), dt_bias.data(), ssm_a.data(),
				  norm_w.data(), S_wy.data(), y_wy.data(), n_tokens, k_heads, v_heads, k_dim, v_dim,
				  qkv_dim, rms_eps, gate_sigmoid, v_head_interleaved);

	char label[180];
	std::snprintf(label, sizeof(label), "n=%u K=%u V=%u gate=%s decay=%s vh=%s", n_tokens, k_dim, v_dim,
		      gate_sigmoid ? "sigmoid" : "silu", decay_name(mode),
		      v_head_interleaved ? "interleaved" : "tiled");

	if (!all_finite(y_wy) || !all_finite(S_wy) || !all_finite(y_ref) || !all_finite(S_ref)) {
		std::fprintf(stderr, "[FAIL] %s: NaN/Inf in outputs\n", label);
		g_fails++;
		return;
	}
	const double dy = max_abs_diff(y_ref, y_wy);
	const double ds = max_abs_diff(S_ref, S_wy);
	if (!(dy < 1e-4) || !(ds < 1e-4)) {
		std::fprintf(stderr, "[FAIL] %s: max_abs y=%.3e S=%.3e (limit 1e-4)\n", label, dy, ds);
		g_fails++;
		return;
	}
	std::printf("[ ok ] %s: max_abs y=%.2e S=%.2e\n", label, dy, ds);
}

void test_wy_vs_recurrence()
{
	/* Exhaustive sweep across every chunk boundary (partial, exact, multi-chunk). */
	const uint32_t boundary_ns[] = {1u, 31u, 32u, 33u, 64u, 95u};
	const uint32_t ks[] = {64u, 128u};
	const uint32_t vs[] = {64u, 128u};
	const DecayMode modes[] = {DecayMode::Slow, DecayMode::Fast, DecayMode::Mixed};
	for (uint32_t n : boundary_ns)
		for (uint32_t k : ks)
			for (uint32_t v : vs)
				for (bool gs : {false, true})
					for (DecayMode m : modes)
						run_wy_case(n, k, v, gs, m);

	/* Long-horizon multi-chunk stability covering every (K, V) shape, gate, and decay regime. */
	struct LongCase {
		uint32_t n, k, v;
		bool gate_sigmoid;
		DecayMode mode;
	};
	const LongCase long_cases[] = {
		{128u, 64u, 64u, false, DecayMode::Slow},
		{128u, 64u, 128u, true, DecayMode::Fast},
		{128u, 128u, 64u, false, DecayMode::Mixed},
		{128u, 128u, 128u, true, DecayMode::Mixed},
		{256u, 128u, 128u, false, DecayMode::Slow},
		{256u, 128u, 128u, true, DecayMode::Fast},
		{256u, 128u, 128u, false, DecayMode::Mixed},
		{512u, 128u, 128u, false, DecayMode::Slow},
		{512u, 128u, 128u, true, DecayMode::Fast},
		{512u, 128u, 128u, true, DecayMode::Mixed},
	};
	for (const LongCase &c : long_cases)
		run_wy_case(c.n, c.k, c.v, c.gate_sigmoid, c.mode);

	for (uint32_t n : {1u, 32u, 65u})
		for (bool gs : {false, true})
			run_wy_case(n, 64u, 64u, gs, DecayMode::Mixed, true);
}

/* Prefill split into two calls must carry the state: chunking is invisible across call boundaries. */
void test_wy_state_carry()
{
	constexpr uint32_t k_heads = 2u, v_heads = 4u, k_dim = 64u, v_dim = 64u, n = 100u, split = 37u;
	const uint32_t qk_total = k_heads * k_dim, inner_dim = v_heads * v_dim;
	const uint32_t qkv_dim = 2u * qk_total + inner_dim;
	Lcg rng{12345u};
	std::vector<float> qkv(static_cast<size_t>(n) * qkv_dim), z(static_cast<size_t>(n) * inner_dim);
	std::vector<float> a(static_cast<size_t>(n) * v_heads), b(a.size());
	std::vector<float> dt(v_heads, 0.1f), sa(v_heads, -0.4f), nw(v_dim, 1.0f);
	for (auto &x : qkv) x = rng.next();
	for (auto &x : z) x = rng.next();
	for (auto &x : a) x = rng.next();
	for (auto &x : b) x = rng.next();

	std::vector<float> S_one(static_cast<size_t>(v_heads) * k_dim * v_dim, 0.0f), S_two = S_one;
	std::vector<float> y_one(static_cast<size_t>(n) * inner_dim), y_two(y_one.size());
	deltanet_chunk_wy_ref_cpu(qkv.data(), z.data(), a.data(), b.data(), dt.data(), sa.data(), nw.data(),
				  S_one.data(), y_one.data(), n, k_heads, v_heads, k_dim, v_dim, qkv_dim, 1e-6f, false);
	deltanet_chunk_wy_ref_cpu(qkv.data(), z.data(), a.data(), b.data(), dt.data(), sa.data(), nw.data(),
				  S_two.data(), y_two.data(), split, k_heads, v_heads, k_dim, v_dim, qkv_dim, 1e-6f, false);
	deltanet_chunk_wy_ref_cpu(qkv.data() + static_cast<size_t>(split) * qkv_dim,
				  z.data() + static_cast<size_t>(split) * inner_dim,
				  a.data() + static_cast<size_t>(split) * v_heads,
				  b.data() + static_cast<size_t>(split) * v_heads, dt.data(), sa.data(), nw.data(),
				  S_two.data(), y_two.data() + static_cast<size_t>(split) * inner_dim, n - split,
				  k_heads, v_heads, k_dim, v_dim, qkv_dim, 1e-6f, false);
	CHECK(max_abs_diff(y_one, y_two) < 1e-4, "split prefill y matches single call");
	CHECK(max_abs_diff(S_one, S_two) < 1e-4, "split prefill state matches single call");
}

} /* namespace */

int main()
{
	test_flash_attn_eligible();
	test_flash_splitk_policy();
	test_deltanet_eligible();
	test_scratch_bytes();
	test_wy_vs_recurrence();
	test_wy_state_carry();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_prefill_math: %d FAILED\n", g_fails);
		return 1;
	}
	std::printf("test_engine_prefill_math: ALL PASS\n");
	return 0;
}
