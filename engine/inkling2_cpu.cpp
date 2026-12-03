/*
 * Cinder engine: engine/inkling2_cpu.cpp
 *
 * Exact FP32 reference ComputeBackend for Inkling 2 (inkling2_loop):
 *   - 48-visit looped schedule (prelude, 3 x shared-weight core, coda) with
 *     per-visit KV cache (F16, ring buffer on sliding layers) and per-visit
 *     causal short-convolution state,
 *   - depth attention residuals (AttnRes) over normalized block states,
 *   - relative-bias + per-token sink attention without RoPE, with L2-clipped
 *     Q / K / relative states, RMS-normalized V and log-scaled positions on
 *     full-attention layers,
 *   - cross-pass message controllers on looped passes,
 *   - sigmoid-routed MoE with per-expert output scales and the softcapped
 *     SiTU activation, and softcapped output logits.
 *
 * Serves as the numerical oracle for the Metal and HIP Inkling 2 backends.
 * Matrices are read through the format-dispatched quant_format API, so any
 * weight format with a QuantCpuOps handler works unchanged.
 */

#include "backend.h"
#include "cpu_parallel.h"
#include "ggml_dequant.h"
#include "inkling2_model.h"
#include "quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace cinder {

std::unique_ptr<ComputeBackend> create_inkling2_cpu_backend();

namespace {

constexpr float kMixNormEps    = 1e-6f;  /* depth-mix and controller RMS norms */
constexpr float kRouterNormEps = 1e-20f; /* router weight normalization */

inline float sigmoid_f32(float x)
{
	return 1.0f / (1.0f + std::exp(-x));
}

/* y = x / rms(x) (unweighted) or x / rms(x) * w */
void rmsnorm_row(const float *x, const float *w, float *y, uint32_t n, float eps)
{
	float ss = 0.0f;
	for (uint32_t i = 0u; i < n; i++)
		ss += x[i] * x[i];
	const float s = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
	for (uint32_t i = 0u; i < n; i++)
		y[i] = x[i] * s * (w ? w[i] : 1.0f);
}

/* x <- (x * scale) * t / max(|x * scale|, t), per contiguous vector of n */
void l2_clip_row(float *x, const float *scale, uint32_t n, float t)
{
	float ss = 0.0f;
	for (uint32_t i = 0u; i < n; i++) {
		if (scale)
			x[i] *= scale[i];
		ss += x[i] * x[i];
	}
	const float f = t / std::max(std::sqrt(ss), t);
	for (uint32_t i = 0u; i < n; i++)
		x[i] *= f;
}

float dot_f32(const float *a, const float *b, uint64_t n)
{
	float s = 0.0f;
	for (uint64_t i = 0u; i < n; i++)
		s += a[i] * b[i];
	return s;
}

struct VisitState {
	std::vector<uint16_t> k;    /* [kv_rows][kv_dim] F16 */
	std::vector<uint16_t> v;
	uint32_t              kv_rows = 0u; /* ring size (sliding) or max_seq_len (full) */
	std::vector<float>    conv; /* [conv_channels][kernel - 1], oldest tap first */
};

class Inkling2CpuBackend final : public ComputeBackend {
public:
	Inkling2CpuBackend()
	{
		uint32_t hw = std::thread::hardware_concurrency();
		hw = std::max(1u, std::min(hw, 8u));
		pool_ = std::make_unique<SimplePool>(hw);
	}

	BackendKind kind() const override { return BackendKind::Cpu; }
	std::string device_name() const override { return "CPU FP32 Reference (Inkling 2)"; }

	int load_model(const ModelStore &store,
		       const ModelConfig &cfg,
		       uint32_t layer_start,
		       uint32_t layer_end,
		       bool load_embed,
		       bool load_head,
		       const ExpertSlice &slice) override
	{
		if (!cfg.is_inkling2())
			return -EINVAL;
		/* The looped core and depth residuals need the whole stack on one backend. */
		if (layer_start != 0u || layer_end != cfg.n_layers || !load_embed || !load_head ||
		    slice.experts_only || slice.load_mtp || slice.exp_start != 0u ||
		    (slice.exp_end != 0xFFFFFFFFu && slice.exp_end != cfg.n_experts))
			return -ENOTSUP;
		Inkling2Weights w;
		int rc = resolve_inkling2_weights(store, cfg, w, &load_err_);
		if (rc != 0)
			return rc;
		cfg_      = cfg;
		w_        = std::move(w);
		schedule_ = inkling2_visit_schedule(cfg_);
		slots_.clear();
		max_seq_len_ = 0u;
		return 0;
	}

	int alloc_state_paged(const KvPoolConfig &kv) override
	{
		if (schedule_.empty())
			return -EINVAL;
		if (kv.max_seq_len == 0u || kv.max_slots == 0u || kv.max_slots > kMaxBatchSlots)
			return -EINVAL;
		if (kv.kv_type_k != KvCacheType::F16 || kv.kv_type_v != KvCacheType::F16)
			return -ENOTSUP;
		const uint32_t kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
		const size_t conv_n = static_cast<size_t>(inkling2_conv_channels(cfg_)) *
				      (cfg_.inkling2.shortconv_kernel - 1u);
		slots_.assign(kv.max_slots, {});
		for (auto &slot : slots_) {
			slot.resize(schedule_.size());
			for (size_t v = 0u; v < schedule_.size(); v++) {
				VisitState &st = slot[v];
				st.kv_rows = cfg_.inkling2.is_swa(schedule_[v].layer)
						     ? std::min(cfg_.inkling2.sliding_window, kv.max_seq_len)
						     : kv.max_seq_len;
				st.k.assign(static_cast<size_t>(st.kv_rows) * kv_dim, 0u);
				st.v.assign(static_cast<size_t>(st.kv_rows) * kv_dim, 0u);
				st.conv.assign(conv_n, 0.0f);
			}
		}
		max_seq_len_ = kv.max_seq_len;
		return 0;
	}

	uint32_t max_slots() const override
	{
		return static_cast<uint32_t>(std::max<size_t>(1u, slots_.size()));
	}

	void reset_slot(uint32_t slot_id) override
	{
		if (slot_id >= slots_.size())
			return;
		for (VisitState &st : slots_[slot_id])
			std::fill(st.conv.begin(), st.conv.end(), 0.0f);
	}

	void reset_state() override
	{
		for (uint32_t s = 0u; s < slots_.size(); s++)
			reset_slot(s);
	}

	int snapshot_recurrent_state() override { return -ENOTSUP; }
	int rollback_recurrent_state() override { return -ENOTSUP; }

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		if (schedule_.empty() || !token_ids || n_tokens == 0u)
			return -EINVAL;
		const uint32_t d = cfg_.d_model;
		const WeightBundle eb = weight_bundle_from_tensor_view(w_.token_embd);
		std::vector<float> row(d);
		hidden_.assign(static_cast<size_t>(n_tokens) * d, 0.0f);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
			dequant_weight_row(eb, static_cast<uint64_t>(id), d, row.data());
			rmsnorm_row(row.data(), w_.token_embd_norm.data(),
				    hidden_.data() + static_cast<size_t>(t) * d, d, cfg_.rms_eps);
		}
		n_hidden_ = n_tokens;
		return 0;
	}

	int run_layer_range_slot(uint32_t layer_start,
				 uint32_t layer_end,
				 uint32_t slot_id,
				 uint32_t pos,
				 uint32_t n_tokens) override
	{
		if (layer_start == layer_end)
			return 0;
		if (layer_start != 0u || layer_end != cfg_.n_layers)
			return -ENOTSUP;
		if (slot_id >= slots_.size() || n_tokens == 0u || n_tokens > n_hidden_)
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		Chunk c;
		c.slot = slot_id;
		c.pos  = pos;
		c.n    = n_tokens;
		c.x.assign(hidden_.begin(), hidden_.begin() + static_cast<ptrdiff_t>(
							      static_cast<size_t>(n_tokens) * cfg_.d_model));
		run_stack(c);
		std::copy(c.x.begin(), c.x.end(), hidden_.begin());
		final_blocks_ = std::move(c.blocks);
		return 0;
	}

	int run_layer_range_batched(uint32_t layer_start,
				    uint32_t layer_end,
				    const BatchItem *items,
				    uint32_t n_items) override
	{
		if (n_items == 0u || layer_start == layer_end)
			return 0;
		if (layer_start != 0u || layer_end != cfg_.n_layers)
			return -ENOTSUP;
		int rc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
		if (rc != 0)
			return rc;
		if (n_items > n_hidden_ || slots_.empty())
			return -EINVAL;
		const size_t d = cfg_.d_model;
		std::vector<std::vector<float>> merged;
		for (uint32_t i = 0u; i < n_items; i++) {
			Chunk c;
			c.slot = items[i].slot_id;
			c.pos  = items[i].pos;
			c.n    = 1u;
			c.x.assign(hidden_.begin() + static_cast<ptrdiff_t>(i * d),
				   hidden_.begin() + static_cast<ptrdiff_t>((i + 1u) * d));
			run_stack(c);
			std::copy(c.x.begin(), c.x.end(), hidden_.begin() + static_cast<ptrdiff_t>(i * d));
			if (merged.empty())
				merged.assign(c.blocks.size(), std::vector<float>(n_items * d, 0.0f));
			for (size_t b = 0u; b < c.blocks.size(); b++)
				std::copy(c.blocks[b].begin(), c.blocks[b].end(),
					  merged[b].begin() + static_cast<ptrdiff_t>(i * d));
		}
		final_blocks_ = std::move(merged);
		return 0;
	}

	int final_norm_and_lm_head(uint32_t n_tokens,
				   bool last_token_only,
				   float *logits_out) override
	{
		if (!logits_out || n_tokens == 0u || n_tokens > n_hidden_ || final_blocks_.empty())
			return -EINVAL;
		const uint32_t d = cfg_.d_model;
		const uint32_t first = last_token_only ? n_tokens - 1u : 0u;
		const uint32_t n_out = last_token_only ? 1u : n_tokens;

		/* Depth mix of the final residual stream with all block states. */
		std::vector<float> h(static_cast<size_t>(n_out) * d);
		std::vector<float> normed_cur(d);
		for (uint32_t t = 0u; t < n_out; t++) {
			const size_t row = static_cast<size_t>(first + t) * d;
			rmsnorm_row(hidden_.data() + row, nullptr, normed_cur.data(), d, kMixNormEps);
			std::vector<const float *> states;
			for (const auto &b : final_blocks_)
				states.push_back(b.data() + row);
			states.push_back(normed_cur.data());
			float *dst = h.data() + static_cast<size_t>(t) * d;
			mix_states(states, w_.output_res_query.data(), dst);
			rmsnorm_row(dst, w_.output_norm.data(), dst, d, cfg_.rms_eps);
		}

		const uint32_t vocab = cfg_.vocab_size; /* unpadded rows only */
		matmul(w_.lm_head, h.data(), n_out, d, vocab, logits_out);
		const float cap = cfg_.inkling2.final_logit_softcap;
		if (cap > 0.0f) {
			const size_t n = static_cast<size_t>(n_out) * vocab;
			for (size_t i = 0u; i < n; i++)
				logits_out[i] = std::tanh(logits_out[i] / cap) * cap;
		}
		return 0;
	}

	/* Single-backend topologies only: hidden/state transport is not offered. */
	int write_hidden_to_shared(cinder_metal_buf_t *, size_t, uint32_t, bool) override
	{
		return -ENOTSUP;
	}
	int read_hidden_from_shared(cinder_metal_buf_t *, size_t, uint32_t, bool) override
	{
		return -ENOTSUP;
	}
	size_t layer_state_bytes(uint32_t, uint32_t) const override { return 0u; }
	int export_layer_state(uint32_t, uint32_t, uint32_t, cinder_metal_buf_t *, size_t) override
	{
		return -ENOTSUP;
	}
	int import_layer_state(uint32_t, uint32_t, uint32_t, cinder_metal_buf_t *, size_t) override
	{
		return -ENOTSUP;
	}

	int sync() override { return 0; }

private:
	/* One token chunk of one slot flowing through the visit schedule. */
	struct Chunk {
		uint32_t slot = 0u;
		uint32_t pos  = 0u;
		uint32_t n    = 0u;
		std::vector<float> x;                    /* [n][d] residual stream */
		std::vector<std::vector<float>> blocks;  /* normalized block states, each [n][d] */
	};

	/* Y[t][r] = W[r] . X[t] for rows [0, out_rows) of a [in, *] matrix. */
	void matmul(const TensorView &w, const float *X, uint32_t n, uint64_t in,
		    uint64_t out_rows, float *Y)
	{
		const WeightBundle b = weight_bundle_from_tensor_view(w);
		pool_->parallel_rows(static_cast<uint32_t>(out_rows), [&](uint32_t r0, uint32_t r1) {
			std::vector<float> row(in);
			for (uint32_t r = r0; r < r1; r++) {
				dequant_weight_row(b, r, in, row.data());
				for (uint32_t t = 0u; t < n; t++)
					Y[static_cast<size_t>(t) * out_rows + r] =
						dot_f32(row.data(), X + static_cast<size_t>(t) * in, in);
			}
		});
	}

	/* out = sum_j softmax_j(q . s_j / sqrt(d)) s_j over already-normalized states. */
	void mix_states(const std::vector<const float *> &states, const float *q, float *out) const
	{
		const uint32_t d = cfg_.d_model;
		const float scale = 1.0f / std::sqrt(static_cast<float>(d));
		std::vector<float> sc(states.size());
		float m = -INFINITY;
		for (size_t j = 0u; j < states.size(); j++) {
			sc[j] = dot_f32(q, states[j], d) * scale;
			m = std::max(m, sc[j]);
		}
		float den = 0.0f;
		for (float &s : sc) {
			s = std::exp(s - m);
			den += s;
		}
		std::fill(out, out + d, 0.0f);
		for (size_t j = 0u; j < states.size(); j++) {
			const float p = sc[j] / den;
			for (uint32_t i = 0u; i < d; i++)
				out[i] += p * states[j][i];
		}
	}

	/*
	 * Depth mix for every token of a chunk with nq learned queries:
	 * out[qi][t] = mix(blocks[*][t] U {norm(cur[t])}, query[qi]).
	 */
	std::vector<std::vector<float>> mix(const std::vector<std::vector<float>> &blocks,
					    const std::vector<float> &cur,
					    const float *queries,
					    uint32_t nq,
					    uint32_t n) const
	{
		const uint32_t d = cfg_.d_model;
		std::vector<std::vector<float>> out(nq, std::vector<float>(static_cast<size_t>(n) * d));
		std::vector<float> nc(d);
		std::vector<const float *> states(blocks.size() + 1u);
		for (uint32_t t = 0u; t < n; t++) {
			const size_t row = static_cast<size_t>(t) * d;
			rmsnorm_row(cur.data() + row, nullptr, nc.data(), d, kMixNormEps);
			for (size_t b = 0u; b < blocks.size(); b++)
				states[b] = blocks[b].data() + row;
			states.back() = nc.data();
			for (uint32_t qi = 0u; qi < nq; qi++)
				mix_states(states, queries + static_cast<size_t>(qi) * d, out[qi].data() + row);
		}
		return out;
	}

	/* (1 - forget) * cur + gain * message, gates read [norm(cur); norm(message)]. */
	void control(std::vector<float> &cur, const std::vector<float> &msg,
		     const Inkling2LayerWeights &lw, uint32_t ctrl, uint32_t n)
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t rank = cfg_.inkling2.loop_gate_rank;
		std::vector<float> g(static_cast<size_t>(n) * 2u * d);
		for (uint32_t t = 0u; t < n; t++) {
			const size_t row = static_cast<size_t>(t) * d;
			rmsnorm_row(cur.data() + row, nullptr, g.data() + 2u * row, d, kMixNormEps);
			rmsnorm_row(msg.data() + row, nullptr, g.data() + 2u * row + d, d, kMixNormEps);
		}
		std::vector<float> low(static_cast<size_t>(n) * rank);
		matmul(lw.ctrl_down[ctrl], g.data(), n, 2u * d, rank, low.data());
		std::vector<float> gain(static_cast<size_t>(n) * d);
		std::vector<float> forget(static_cast<size_t>(n) * d);
		matmul(lw.ctrl_gain[ctrl], low.data(), n, rank, d, gain.data());
		matmul(lw.ctrl_forget[ctrl], low.data(), n, rank, d, forget.data());
		for (size_t i = 0u; i < cur.size(); i++) {
			const float f = std::tanh(forget[i]);
			const float a = std::tanh(gain[i]);
			cur[i] = cur[i] - f * cur[i] + a * msg[i];
		}
	}

	/*
	 * Causal depthwise short convolution with residual over a token chunk,
	 * carrying the last kernel-1 inputs of each channel in `hist`
	 * ([channels][kernel - 1], oldest first). Dynamic taps (full-attention K/V)
	 * add per-token, per-head weights `dyn` ([n][heads][kernel], lag-major).
	 */
	void convolve(std::vector<float> &x, uint32_t channels, const std::vector<float> &w,
		      const float *dyn, uint32_t dyn_heads, float *hist, uint32_t n)
	{
		const uint32_t K = cfg_.inkling2.shortconv_kernel;
		const uint32_t P = K - 1u;
		const float norm = 1.0f / std::sqrt(static_cast<float>((dyn ? 2u : 1u) * K + 1u));
		const uint32_t group = dyn ? channels / dyn_heads : 1u;
		std::vector<float> win(P + n);
		for (uint32_t c = 0u; c < channels; c++) {
			float *hc = hist + static_cast<size_t>(c) * P;
			for (uint32_t i = 0u; i < P; i++)
				win[i] = hc[i];
			for (uint32_t t = 0u; t < n; t++)
				win[P + t] = x[static_cast<size_t>(t) * channels + c];
			const float *wc = w.data() + static_cast<size_t>(c) * K;
			for (uint32_t t = 0u; t < n; t++) {
				float acc = 0.0f;
				for (uint32_t k = 0u; k < K; k++)
					acc += wc[k] * win[t + k];
				if (dyn) {
					const float *taps = dyn + (static_cast<size_t>(t) * dyn_heads + c / group) * K;
					for (uint32_t lag = 0u; lag < K; lag++)
						acc += taps[lag] * win[P + t - lag];
				}
				float &out = x[static_cast<size_t>(t) * channels + c];
				out = (win[P + t] + acc) * norm;
			}
			for (uint32_t i = 0u; i < P; i++)
				hc[i] = win[n + i];
		}
	}

	void run_stack(Chunk &c)
	{
		const Inkling2Params &ik = cfg_.inkling2;
		size_t v = 0u;
		for (; v < schedule_.size() && !schedule_[v].core; v++)
			run_visit(c, v, nullptr);

		const std::vector<float> prelude_x = c.x;
		const std::vector<std::vector<float>> prelude_blocks = c.blocks;
		for (uint32_t pass = 0u; pass < ik.loop_passes; pass++) {
			std::vector<std::vector<float>> bank;
			std::vector<float> bank_out;
			if (pass > 0u) {
				bank.assign(c.blocks.begin() + static_cast<ptrdiff_t>(prelude_blocks.size() + 1u),
					    c.blocks.end());
				bank_out = c.x;
				c.x      = prelude_x;
				c.blocks = prelude_blocks;
			}
			for (uint32_t l = ik.loop_start; l < ik.loop_end; l++, v++) {
				if (pass == 0u) {
					run_visit(c, v, nullptr);
					continue;
				}
				const Inkling2LayerWeights &lw = w_.layers[l];
				auto msgs = mix(bank, bank_out, lw.msg_query.data(), kInkling2CtrlCount, c.n);
				run_visit(c, v, &msgs);
			}
		}
		for (; v < schedule_.size(); v++)
			run_visit(c, v, nullptr);
	}

	void run_visit(Chunk &c, size_t v, const std::vector<std::vector<float>> *msgs)
	{
		const Inkling2Params &ik = cfg_.inkling2;
		const uint32_t layer = schedule_[v].layer;
		const Inkling2LayerWeights &lw = w_.layers[layer];
		VisitState &st = slots_[c.slot][v];
		const uint32_t n = c.n;
		const uint32_t d = cfg_.d_model;
		const uint32_t H = cfg_.n_heads;
		const uint32_t Hkv = cfg_.n_kv_heads;
		const uint32_t hd = cfg_.head_dim;
		const uint32_t qd = H * hd;
		const uint32_t kvd = Hkv * hd;
		const uint32_t R = ik.rel_dim;
		const uint32_t K = ik.shortconv_kernel;
		const uint32_t P = K - 1u;
		const size_t nd = static_cast<size_t>(n) * d;

		const std::vector<float> inp = c.x;

		/* Attention inputs: one depth mix (sliding) or one each for Q, K, V (full). */
		std::vector<std::vector<float>> in(3u, c.x);
		if (lw.attn_res_nq > 0u) {
			auto mixed = mix(c.blocks, c.x, lw.attn_res_query.data(), lw.attn_res_nq, n);
			for (uint32_t j = 0u; j < 3u; j++)
				in[j] = mixed[lw.swa ? 0u : j];
		}
		if (msgs) {
			for (uint32_t j = 0u; j < 3u; j++)
				control(in[j], (*msgs)[j], lw, j, n);
		}
		auto norm_rows = [&](std::vector<float> &x, const std::vector<float> &wn) {
			for (uint32_t t = 0u; t < n; t++)
				rmsnorm_row(x.data() + static_cast<size_t>(t) * d, wn.data(),
					    x.data() + static_cast<size_t>(t) * d, d, cfg_.rms_eps);
		};
		if (lw.swa && msgs) {
			for (uint32_t j = 0u; j < 3u; j++)
				norm_rows(in[j], lw.attn_norm);
		} else if (lw.swa) {
			norm_rows(in[0], lw.attn_norm);
			in[1] = in[0];
			in[2] = in[0];
		} else {
			norm_rows(in[0], lw.q_inp_norm);
			norm_rows(in[1], lw.k_inp_norm);
			norm_rows(in[2], lw.v_inp_norm);
		}

		std::vector<float> q(static_cast<size_t>(n) * qd), k(static_cast<size_t>(n) * kvd),
			val(static_cast<size_t>(n) * kvd), rel(static_cast<size_t>(n) * H * R),
			sink(static_cast<size_t>(n) * H), gate(static_cast<size_t>(n) * qd);
		matmul(lw.wq, in[0].data(), n, d, qd, q.data());
		matmul(lw.wk, in[1].data(), n, d, kvd, k.data());
		matmul(lw.wv, in[2].data(), n, d, kvd, val.data());
		matmul(lw.wrel, in[0].data(), n, d, static_cast<uint64_t>(H) * R, rel.data());
		matmul(lw.wsink, in[0].data(), n, d, H, sink.data());
		matmul(lw.wgate, in[0].data(), n, d, qd, gate.data());

		std::vector<float> dyn_k, dyn_v;
		if (!lw.swa) {
			dyn_k.resize(static_cast<size_t>(n) * K * Hkv);
			dyn_v.resize(static_cast<size_t>(n) * K * Hkv);
			matmul(lw.k_conv_proj, in[1].data(), n, d, static_cast<uint64_t>(K) * Hkv, dyn_k.data());
			matmul(lw.v_conv_proj, in[2].data(), n, d, static_cast<uint64_t>(K) * Hkv, dyn_v.data());
		}
		float *hist = st.conv.data();
		convolve(k, kvd, lw.k_conv, lw.swa ? nullptr : dyn_k.data(), Hkv, hist, n);
		convolve(val, kvd, lw.v_conv, lw.swa ? nullptr : dyn_v.data(), Hkv,
			 hist + static_cast<size_t>(kvd) * P, n);

		for (uint32_t t = 0u; t < n; t++) {
			const float tau = lw.swa ? 1.0f
						 : 1.0f + ik.log_scale_alpha *
							  std::log(std::max(1.0f,
									    static_cast<float>(c.pos + t + 1u) /
										    static_cast<float>(ik.log_scale_floor)));
			for (uint32_t h = 0u; h < H; h++) {
				float *qh = q.data() + static_cast<size_t>(t) * qd + static_cast<size_t>(h) * hd;
				l2_clip_row(qh, lw.q_clip.data() + static_cast<size_t>(h) * hd, hd, ik.qk_clip);
				float *rh = rel.data() + (static_cast<size_t>(t) * H + h) * R;
				l2_clip_row(rh, lw.rel_clip.data() + static_cast<size_t>(h) * R, R, ik.rel_clip);
				if (!lw.swa) {
					for (uint32_t i = 0u; i < hd; i++)
						qh[i] *= tau;
					for (uint32_t i = 0u; i < R; i++)
						rh[i] *= tau;
				}
			}
			for (uint32_t h = 0u; h < Hkv; h++) {
				float *kh = k.data() + static_cast<size_t>(t) * kvd + static_cast<size_t>(h) * hd;
				l2_clip_row(kh, nullptr, hd, ik.qk_clip);
				float *vh = val.data() + static_cast<size_t>(t) * kvd + static_cast<size_t>(h) * hd;
				rmsnorm_row(vh, nullptr, vh, hd, cfg_.rms_eps);
			}
		}

		/* Attention: write each token's K/V, then attend (ring-safe ordering). */
		std::vector<float> att(static_cast<size_t>(n) * qd, 0.0f);
		const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
		const uint32_t window = lw.swa ? ik.sliding_window : 0u;
		std::vector<float> kf(kvd), sc;
		for (uint32_t t = 0u; t < n; t++) {
			const uint32_t p = c.pos + t;
			const size_t wr = static_cast<size_t>(p % st.kv_rows) * kvd;
			for (uint32_t i = 0u; i < kvd; i++) {
				st.k[wr + i] = f32_to_f16(k[static_cast<size_t>(t) * kvd + i]);
				st.v[wr + i] = f32_to_f16(val[static_cast<size_t>(t) * kvd + i]);
			}
			const uint32_t j0 = (window > 0u && p + 1u > window) ? p + 1u - window : 0u;
			const uint32_t nk = p + 1u - j0;
			sc.resize(nk);
			for (uint32_t h = 0u; h < H; h++) {
				const uint32_t g = h / (H / Hkv);
				const float *qh = q.data() + static_cast<size_t>(t) * qd + static_cast<size_t>(h) * hd;
				const float *rh = rel.data() + (static_cast<size_t>(t) * H + h) * R;
				const float s_logit = sink[static_cast<size_t>(t) * H + h];
				float m = s_logit;
				for (uint32_t j = j0; j <= p; j++) {
					const size_t row = static_cast<size_t>(j % st.kv_rows) * kvd +
							   static_cast<size_t>(g) * hd;
					float s = 0.0f;
					for (uint32_t i = 0u; i < hd; i++)
						s += qh[i] * f16_to_f32(st.k[row + i]);
					s *= scale;
					const uint32_t dist = p - j;
					if (dist < lw.rel_extent)
						s += dot_f32(lw.rel_bias.data() + static_cast<size_t>(dist) * R, rh, R);
					sc[j - j0] = s;
					m = std::max(m, s);
				}
				float den = std::exp(s_logit - m);
				for (float &s : sc) {
					s = std::exp(s - m);
					den += s;
				}
				float *oh = att.data() + static_cast<size_t>(t) * qd + static_cast<size_t>(h) * hd;
				for (uint32_t j = j0; j <= p; j++) {
					const float pj = sc[j - j0] / den;
					const size_t row = static_cast<size_t>(j % st.kv_rows) * kvd +
							   static_cast<size_t>(g) * hd;
					for (uint32_t i = 0u; i < hd; i++)
						oh[i] += pj * f16_to_f32(st.v[row + i]);
				}
			}
		}
		for (size_t i = 0u; i < att.size(); i++)
			att[i] *= sigmoid_f32(gate[i]);

		std::vector<float> o(nd);
		matmul(lw.wo, att.data(), n, qd, d, o.data());
		convolve(o, d, lw.attn_post_conv, nullptr, 0u, hist + 2u * static_cast<size_t>(kvd) * P, n);

		/* The first layer of each block opens a new residual stream. */
		if (layer % ik.attn_res_block == 0u) {
			std::vector<float> nb(nd);
			for (uint32_t t = 0u; t < n; t++)
				rmsnorm_row(inp.data() + static_cast<size_t>(t) * d, nullptr,
					    nb.data() + static_cast<size_t>(t) * d, d, kMixNormEps);
			c.blocks.push_back(std::move(nb));
			c.x = std::move(o);
		} else {
			for (size_t i = 0u; i < nd; i++)
				c.x[i] = inp[i] + o[i];
		}

		/* MoE branch */
		std::vector<float> f = std::move(mix(c.blocks, c.x, lw.ffn_res_query.data(), 1u, n)[0]);
		if (msgs)
			control(f, (*msgs)[kInkling2CtrlFfn], lw, kInkling2CtrlFfn, n);
		norm_rows(f, lw.ffn_norm);
		std::vector<float> moe_out(nd, 0.0f);
		run_moe(lw, f, n, moe_out);
		convolve(moe_out, d, lw.ffn_post_conv, nullptr, 0u,
			 hist + (2u * static_cast<size_t>(kvd) + d) * P, n);
		for (size_t i = 0u; i < nd; i++)
			c.x[i] += moe_out[i];
	}

	void run_moe(const Inkling2LayerWeights &lw, const std::vector<float> &x, uint32_t n,
		     std::vector<float> &out)
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t E = cfg_.n_experts;
		const uint32_t topk = cfg_.n_experts_used;
		const uint32_t ff = cfg_.d_ff_expert;
		const Inkling2Params &ik = cfg_.inkling2;

		std::vector<float> logits(static_cast<size_t>(n) * E);
		matmul(lw.router, x.data(), n, d, E, logits.data());

		/* Per-expert token lists with routing weights. */
		std::vector<std::vector<std::pair<uint32_t, float>>> routed(E);
		std::vector<uint32_t> idx(E);
		std::vector<float> probs(E);
		for (uint32_t t = 0u; t < n; t++) {
			for (uint32_t e = 0u; e < E; e++)
				probs[e] = sigmoid_f32(logits[static_cast<size_t>(t) * E + e]);
			std::iota(idx.begin(), idx.end(), 0u);
			std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
				return probs[a] + lw.router_bias[a] > probs[b] + lw.router_bias[b];
			});
			float sum = 0.0f;
			for (uint32_t i = 0u; i < topk; i++)
				sum += probs[idx[i]];
			const float denom = cfg_.expert_weights_norm ? sum + kRouterNormEps : 1.0f;
			for (uint32_t i = 0u; i < topk; i++) {
				const float wt = probs[idx[i]] / denom * cfg_.expert_weights_scale;
				routed[idx[i]].push_back({t, wt});
			}
		}

		std::vector<float> xs, gu, act, dn;
		for (uint32_t e = 0u; e < E; e++) {
			const auto &toks = routed[e];
			if (toks.empty())
				continue;
			const uint32_t m = static_cast<uint32_t>(toks.size());
			xs.resize(static_cast<size_t>(m) * d);
			for (uint32_t i = 0u; i < m; i++)
				std::copy_n(x.data() + static_cast<size_t>(toks[i].first) * d, d,
					    xs.data() + static_cast<size_t>(i) * d);
			TensorView wgu{}, wdn{};
			if (slice_weight_expert_2d(lw.gate_up_exps, e, 0u, 2u * ff, wgu) != 0 ||
			    slice_weight_expert_2d(lw.down_exps, e, 0u, d, wdn) != 0)
				continue;
			gu.resize(static_cast<size_t>(m) * 2u * ff);
			matmul(wgu, xs.data(), m, d, 2u * ff, gu.data());
			act.resize(static_cast<size_t>(m) * ff);
			const float gs = lw.gate_up_scale[e];
			for (uint32_t i = 0u; i < m; i++) {
				const float *row = gu.data() + static_cast<size_t>(i) * 2u * ff;
				for (uint32_t j = 0u; j < ff; j++) {
					const float g = row[j] * gs;
					const float u = row[ff + j] * gs;
					const float a = ik.situ_beta * std::tanh(g / ik.situ_beta) * sigmoid_f32(g);
					const float b = ik.situ_linear_beta * std::tanh(u / ik.situ_linear_beta);
					act[static_cast<size_t>(i) * ff + j] = a * b;
				}
			}
			dn.resize(static_cast<size_t>(m) * d);
			matmul(wdn, act.data(), m, ff, d, dn.data());
			const float ds = lw.down_scale[e];
			for (uint32_t i = 0u; i < m; i++) {
				float *dst = out.data() + static_cast<size_t>(toks[i].first) * d;
				const float wt = toks[i].second * ds;
				for (uint32_t j = 0u; j < d; j++)
					dst[j] += wt * dn[static_cast<size_t>(i) * d + j];
			}
		}
	}

	ModelConfig                cfg_;
	Inkling2Weights            w_;
	std::vector<Inkling2Visit> schedule_;
	std::vector<std::vector<VisitState>> slots_;
	uint32_t                   max_seq_len_ = 0u;
	std::vector<float>         hidden_;
	uint32_t                   n_hidden_ = 0u;
	std::vector<std::vector<float>> final_blocks_;
	std::unique_ptr<SimplePool> pool_;
	std::string                load_err_;
};

} /* anonymous namespace */

std::unique_ptr<ComputeBackend> create_inkling2_cpu_backend()
{
	return std::make_unique<Inkling2CpuBackend>();
}

} /* namespace cinder */
