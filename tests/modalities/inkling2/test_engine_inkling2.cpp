/*
 * Cinder engine: tests/test_engine_inkling2.cpp
 *
 * Offline tests for Inkling 2 (inkling2_loop):
 *   - GGUF hyperparameter parsing and the looped visit schedule,
 *   - CPU reference backend vs an independent full-sequence FP32 recompute
 *     on a tiny synthetic checkpoint (NVFP4 + Q8_0 experts, BF16 sink /
 *     dynamic-tap projections, sliding + full layers, loop core x3),
 *   - chunked prefill == token-by-token decode, slot isolation under batched
 *     decode, reset_slot, and unsupported-topology / KV-format rejection.
 */

#include "backend/common/backend.h"
#include <macrdna/metal.h>
#include "quant/ggml_dequant.h"
#include "formats/gguf.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "modalities/inkling2/inkling2_model.h"
#include "harness/inkling2_synth.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "quant/quant_format.h"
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
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;
using namespace ink2_synth;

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

/* ------------------------------------------------------------------------ */
/* Independent full-sequence FP32 recompute                                 */
/* ------------------------------------------------------------------------ */

class Reference {
public:
	explicit Reference(const ModelStore &st) : st_(st) {}

	const std::vector<float> &w(const std::string &name)
	{
		auto it = cache_.find(name);
		if (it != cache_.end())
			return it->second;
		std::vector<float> v;
		const TensorView *tv = st_.find_tensor(name);
		if (tv)
			load_weight_f32(tv, v);
		return cache_[name] = std::move(v);
	}
	bool has(const std::string &name) const { return st_.find_tensor(name) != nullptr; }

	/* logits[t][kVocab] for every position of `ids`. */
	std::vector<std::vector<float>> forward(const std::vector<int32_t> &ids)
	{
		const uint32_t T = static_cast<uint32_t>(ids.size());
		Seq x(T, Vec(kD));
		const auto &emb = w("token_embd.weight");
		for (uint32_t t = 0u; t < T; t++) {
			Vec e(emb.begin() + ids[t] * kD, emb.begin() + (ids[t] + 1) * kD);
			x[t] = rms(e, &w("token_embd_norm.weight"), 1e-6f);
		}
		Blocks blocks;
		uint32_t visit = 0u;
		for (uint32_t l = 0u; l < kLoopStart; l++)
			layer(l, visit++, x, blocks, nullptr);
		const Seq px = x;
		const Blocks pb = blocks;
		for (uint32_t p = 0u; p < kPasses; p++) {
			Blocks bank;
			Seq bank_out;
			if (p > 0u) {
				bank.assign(blocks.begin() + static_cast<ptrdiff_t>(pb.size() + 1u), blocks.end());
				bank_out = x;
				x = px;
				blocks = pb;
			}
			for (uint32_t l = kLoopStart; l < kLoopEnd; l++) {
				if (p == 0u) {
					layer(l, visit++, x, blocks, nullptr);
					continue;
				}
				const auto &mq = w("blk." + std::to_string(l) + ".loop_msg_query.weight");
				std::vector<Seq> msgs(4u, Seq(T));
				for (uint32_t t = 0u; t < T; t++)
					for (uint32_t c = 0u; c < 4u; c++)
						msgs[c][t] = mixtok(bank, bank_out[t], t, mq.data() + c * kD);
				layer(l, visit++, x, blocks, &msgs);
			}
		}
		for (uint32_t l = kLoopEnd; l < kLayers; l++)
			layer(l, visit++, x, blocks, nullptr);

		std::vector<std::vector<float>> logits(T);
		const auto &head = w("output.weight");
		for (uint32_t t = 0u; t < T; t++) {
			Vec h = mixtok(blocks, x[t], t, w("output_res_query.weight").data());
			h = rms(h, &w("output_norm.weight"), 1e-6f);
			logits[t].resize(kVocab);
			for (uint32_t r = 0u; r < kVocab; r++) {
				float z = 0.0f;
				for (uint32_t i = 0u; i < kD; i++)
					z += head[r * kD + i] * h[i];
				logits[t][r] = std::tanh(z / kSoftcap) * kSoftcap;
			}
		}
		return logits;
	}

private:
	using Vec = std::vector<float>;
	using Seq = std::vector<Vec>;
	using Blocks = std::vector<Seq>; /* normalized */

	static Vec rms(const Vec &x, const Vec *wt, float eps)
	{
		double ss = 0.0;
		for (float v : x)
			ss += static_cast<double>(v) * v;
		const float s = 1.0f / std::sqrt(static_cast<float>(ss / x.size()) + eps);
		Vec y(x.size());
		for (size_t i = 0u; i < x.size(); i++)
			y[i] = x[i] * s * (wt ? (*wt)[i] : 1.0f);
		return y;
	}
	static Vec mv(const Vec &W, const Vec &x, size_t out, size_t off = 0u)
	{
		Vec y(out, 0.0f);
		for (size_t r = 0u; r < out; r++)
			for (size_t i = 0u; i < x.size(); i++)
				y[r] += W[off + r * x.size() + i] * x[i];
		return y;
	}
	static void clip(float *v, const float *scale, uint32_t n, float t)
	{
		double ss = 0.0;
		for (uint32_t i = 0u; i < n; i++) {
			if (scale)
				v[i] *= scale[i];
			ss += static_cast<double>(v[i]) * v[i];
		}
		const float nrm = std::sqrt(static_cast<float>(ss));
		if (nrm > t)
			for (uint32_t i = 0u; i < n; i++)
				v[i] *= t / nrm;
	}
	static float sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }

	Vec mixtok(const Blocks &blocks, const Vec &cur, uint32_t t, const float *q)
	{
		std::vector<Vec> states;
		for (const auto &b : blocks)
			states.push_back(b[t]);
		states.push_back(rms(cur, nullptr, 1e-6f));
		std::vector<double> sc;
		double mx = -1e300;
		for (const auto &s : states) {
			double z = 0.0;
			for (uint32_t i = 0u; i < kD; i++)
				z += q[i] * s[i];
			z /= std::sqrt(static_cast<double>(kD));
			sc.push_back(z);
			mx = std::max(mx, z);
		}
		double den = 0.0;
		for (double &z : sc)
			den += (z = std::exp(z - mx));
		Vec out(kD, 0.0f);
		for (size_t j = 0u; j < states.size(); j++)
			for (uint32_t i = 0u; i < kD; i++)
				out[i] += static_cast<float>(sc[j] / den) * states[j][i];
		return out;
	}

	Vec control(const Vec &cur, const Vec &msg, const std::string &cb)
	{
		Vec g = rms(cur, nullptr, 1e-6f);
		Vec m = rms(msg, nullptr, 1e-6f);
		g.insert(g.end(), m.begin(), m.end());
		const Vec low = mv(w(cb + "down.weight"), g, kRank);
		const Vec gain = mv(w(cb + "gain.weight"), low, kD);
		const Vec fg = mv(w(cb + "forget.weight"), low, kD);
		Vec out(kD);
		for (uint32_t i = 0u; i < kD; i++)
			out[i] = (1.0f - std::tanh(fg[i])) * cur[i] + std::tanh(gain[i]) * msg[i];
		return out;
	}

	/* Full-sequence causal short convolution from zero history. */
	Seq conv(const Seq &x, const Vec &wt, const Seq *dyn, uint32_t heads)
	{
		const size_t C = x[0].size();
		const float nrm = 1.0f / std::sqrt(static_cast<float>((dyn ? 2u : 1u) * kConv + 1u));
		Seq y(x.size(), Vec(C));
		for (size_t t = 0u; t < x.size(); t++) {
			for (size_t c = 0u; c < C; c++) {
				float acc = 0.0f;
				for (uint32_t k = 0u; k < kConv; k++) {
					const ptrdiff_t src = static_cast<ptrdiff_t>(t) - (kConv - 1 - k);
					if (src >= 0)
						acc += wt[c * kConv + k] * x[src][c];
				}
				if (dyn) {
					const size_t h = c / (C / heads);
					for (uint32_t lag = 0u; lag < kConv; lag++) {
						const ptrdiff_t src = static_cast<ptrdiff_t>(t) - lag;
						if (src >= 0)
							acc += (*dyn)[t][h * kConv + lag] * x[src][c];
					}
				}
				y[t][c] = (x[t][c] + acc) * nrm;
			}
		}
		return y;
	}

	void layer(uint32_t l, uint32_t visit, Seq &x, Blocks &blocks, const std::vector<Seq> *msgs)
	{
		(void)visit;
		const std::string b = "blk." + std::to_string(l) + ".";
		const bool swa = is_swa_layer(l);
		const uint32_t T = static_cast<uint32_t>(x.size());
		const uint32_t qd = kH * kHd, kvd = kHkv * kHd;
		const Seq inp = x;
		std::vector<Seq> in(3u, x);
		if (l > 0u) {
			const uint32_t nq = swa ? 1u : 3u;
			const auto &q = w(b + "attn_res_query.weight");
			for (uint32_t t = 0u; t < T; t++)
				for (uint32_t j = 0u; j < 3u; j++)
					in[j][t] = mixtok(blocks, x[t], t, q.data() + (swa ? 0u : j) * kD);
			(void)nq;
		}
		static const char *const kc[4] = {"q", "k", "v", "ffn"};
		if (msgs)
			for (uint32_t j = 0u; j < 3u; j++)
				for (uint32_t t = 0u; t < T; t++)
					in[j][t] = control(in[j][t], (*msgs)[j][t],
							   b + "loop_" + kc[j] + "_ctrl_");
		const char *norms[3] = {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight",
					"attn_v_inp_norm.weight"};
		for (uint32_t j = 0u; j < 3u; j++)
			for (uint32_t t = 0u; t < T; t++)
				in[j][t] = rms(in[j][t], &w(b + (swa ? "attn_norm.weight" : norms[j])), 1e-6f);

		Seq q(T), kr(T), vr(T), rel(T), sink(T), gate(T), dk(T), dv(T);
		for (uint32_t t = 0u; t < T; t++) {
			q[t] = mv(w(b + "attn_q.weight"), in[0][t], qd);
			kr[t] = mv(w(b + "attn_k.weight"), in[1][t], kvd);
			vr[t] = mv(w(b + "attn_v.weight"), in[2][t], kvd);
			rel[t] = mv(w(b + "attn_rel.weight"), in[0][t], kH * kRel);
			sink[t] = mv(w(b + "attn_sink_proj.weight"), in[0][t], kH);
			gate[t] = mv(w(b + "attn_gate.weight"), in[0][t], qd);
			if (!swa) {
				dk[t] = mv(w(b + "attn_k_conv_proj.weight"), in[1][t], kConv * kHkv);
				dv[t] = mv(w(b + "attn_v_conv_proj.weight"), in[2][t], kConv * kHkv);
			}
		}
		Seq k = conv(kr, w(b + "attn_k_conv.weight"), swa ? nullptr : &dk, kHkv);
		Seq v = conv(vr, w(b + "attn_v_conv.weight"), swa ? nullptr : &dv, kHkv);
		const auto &qc = w(b + "attn_q_clip.weight");
		const auto &rc = w(b + "attn_rel_clip.weight");
		for (uint32_t t = 0u; t < T; t++) {
			const float tau = swa ? 1.0f
					      : 1.0f + kAlpha * std::log(std::max(1.0f, (t + 1.0f) / kLogFloor));
			for (uint32_t h = 0u; h < kH; h++) {
				clip(&q[t][h * kHd], &qc[h * kHd], kHd, kQkClip);
				clip(&rel[t][h * kRel], &rc[h * kRel], kRel, kRelClip);
				for (uint32_t i = 0u; i < kHd; i++)
					q[t][h * kHd + i] *= tau;
				for (uint32_t i = 0u; i < kRel; i++)
					rel[t][h * kRel + i] *= tau;
			}
			for (uint32_t h = 0u; h < kHkv; h++) {
				clip(&k[t][h * kHd], nullptr, kHd, kQkClip);
				Vec vh(v[t].begin() + h * kHd, v[t].begin() + (h + 1) * kHd);
				vh = rms(vh, nullptr, 1e-6f);
				std::copy(vh.begin(), vh.end(), v[t].begin() + h * kHd);
			}
			for (uint32_t i = 0u; i < kvd; i++) { /* the cache stores F16 */
				k[t][i] = f16_to_f32(f32_to_f16(k[t][i]));
				v[t][i] = f16_to_f32(f32_to_f16(v[t][i]));
			}
		}
		const auto &bias = w(b + "attn_rel_bias.weight");
		const uint32_t ext = swa ? kWindow : kExtent;
		Seq o(T);
		for (uint32_t t = 0u; t < T; t++) {
			Vec att(qd, 0.0f);
			for (uint32_t h = 0u; h < kH; h++) {
				const uint32_t g = h / (kH / kHkv);
				std::vector<double> sc;
				std::vector<uint32_t> js;
				double mx = sink[t][h];
				for (uint32_t j = 0u; j <= t; j++) {
					const uint32_t dist = t - j;
					if (swa && dist >= kWindow)
						continue;
					double z = 0.0;
					for (uint32_t i = 0u; i < kHd; i++)
						z += q[t][h * kHd + i] * k[j][g * kHd + i];
					z /= std::sqrt(static_cast<double>(kHd));
					if (dist < ext)
						for (uint32_t r = 0u; r < kRel; r++)
							z += bias[dist * kRel + r] * rel[t][h * kRel + r];
					sc.push_back(z);
					js.push_back(j);
					mx = std::max(mx, z);
				}
				double den = std::exp(sink[t][h] - mx);
				for (double &z : sc)
					den += (z = std::exp(z - mx));
				for (size_t n = 0u; n < js.size(); n++)
					for (uint32_t i = 0u; i < kHd; i++)
						att[h * kHd + i] += static_cast<float>(sc[n] / den) * v[js[n]][g * kHd + i];
			}
			for (uint32_t i = 0u; i < qd; i++)
				att[i] *= sig(gate[t][i]);
			o[t] = mv(w(b + "attn_output.weight"), att, kD);
		}
		o = conv(o, w(b + "attn_post_conv.weight"), nullptr, 1u);
		if (l % kBlock == 0u) {
			Seq nb(T);
			for (uint32_t t = 0u; t < T; t++)
				nb[t] = rms(inp[t], nullptr, 1e-6f);
			blocks.push_back(nb);
			x = o;
		} else {
			for (uint32_t t = 0u; t < T; t++)
				for (uint32_t i = 0u; i < kD; i++)
					x[t][i] = inp[t][i] + o[t][i];
		}

		const auto &gu = w(b + "ffn_gate_up_exps.weight");
		const auto &dn = w(b + "ffn_down_exps.weight");
		const bool scaled = has(b + "ffn_gate_up_exps.scale");
		Seq moe(T, Vec(kD, 0.0f));
		for (uint32_t t = 0u; t < T; t++) {
			Vec f = mixtok(blocks, x[t], t, w(b + "ffn_res_query.weight").data());
			if (msgs)
				f = control(f, (*msgs)[3][t], b + "loop_ffn_ctrl_");
			f = rms(f, &w(b + "ffn_norm.weight"), 1e-6f);
			const Vec logit = mv(w(b + "ffn_gate_inp.weight"), f, kExperts);
			const auto &eb = w(b + "exp_probs_b.bias");
			std::vector<uint32_t> order(kExperts);
			for (uint32_t e = 0u; e < kExperts; e++)
				order[e] = e;
			std::stable_sort(order.begin(), order.end(), [&](uint32_t a2, uint32_t b2) {
				return sig(logit[a2]) + eb[a2] > sig(logit[b2]) + eb[b2];
			});
			float sum = 0.0f;
			for (uint32_t i = 0u; i < kTopK; i++)
				sum += sig(logit[order[i]]);
			for (uint32_t i = 0u; i < kTopK; i++) {
				const uint32_t e = order[i];
				const float wt = sig(logit[e]) / (sum + 1e-20f) * 8.0f;
				const float gs = scaled ? w(b + "ffn_gate_up_exps.scale")[e] : 1.0f;
				const float ds = scaled ? w(b + "ffn_down_exps.scale")[e] : 1.0f;
				const Vec h = mv(gu, f, 2u * kFf, static_cast<size_t>(e) * 2u * kFf * kD);
				Vec act(kFf);
				for (uint32_t j = 0u; j < kFf; j++) {
					const float g = h[j] * gs, u = h[kFf + j] * gs;
					act[j] = 4.0f * std::tanh(g / 4.0f) * sig(g) * 25.0f * std::tanh(u / 25.0f);
				}
				const Vec y = mv(dn, act, kD, static_cast<size_t>(e) * kD * kFf);
				for (uint32_t i2 = 0u; i2 < kD; i2++)
					moe[t][i2] += wt * ds * y[i2];
			}
		}
		moe = conv(moe, w(b + "ffn_post_conv.weight"), nullptr, 1u);
		for (uint32_t t = 0u; t < T; t++)
			for (uint32_t i = 0u; i < kD; i++)
				x[t][i] += moe[t][i];
	}

	const ModelStore &st_;
	std::map<std::string, std::vector<float>> cache_;
};

/* ------------------------------------------------------------------------ */
/* Harness                                                                  */
/* ------------------------------------------------------------------------ */

struct Loaded {
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::unique_ptr<ComputeBackend> be;
};

/* Per-process scratch directory; removed at exit so a CHECK that returns early
 * (skipping its own unlink) cannot leave model files behind. */
struct ScratchDir {
	std::filesystem::path dir;
	ScratchDir()
	{
		dir = std::filesystem::temp_directory_path() / ("cinder_inkling2_" + std::to_string(getpid()));
		std::error_code ec;
		std::filesystem::remove_all(dir, ec);
		std::filesystem::create_directories(dir, ec);
		if (ec || !std::filesystem::is_directory(dir, ec)) {
			std::fprintf(stderr, "FAIL: create scratch dir %s: %s\n",
				     dir.c_str(), ec.message().c_str());
			std::exit(1);
		}
	}
	~ScratchDir()
	{
		std::error_code ec;
		std::filesystem::remove_all(dir, ec);
	}
	ScratchDir(const ScratchDir &) = delete;
	ScratchDir &operator=(const ScratchDir &) = delete;
};

std::string tmp_path(const char *tag)
{
	static ScratchDir scratch;
	return (scratch.dir / (std::string(tag) + ".gguf")).string();
}

int load(const std::string &path, Loaded &m, uint32_t slots = 2u)
{
	std::string err;
	int rc = open_model_store(path, m.store, &err);
	if (rc != 0)
		return rc;
	rc = m.store->parse_model_config(m.cfg, &err);
	if (rc != 0)
		return rc;
	m.be = create_inkling2_cpu_backend();
	rc = m.be->load_model(*m.store, m.cfg, 0u, m.cfg.n_layers, true, true);
	if (rc != 0)
		return rc;
	KvPoolConfig kv{};
	kv.max_seq_len = 64u;
	kv.max_slots = slots;
	return m.be->alloc_state_paged(kv);
}

/* Logits of the last token after feeding `ids[from, to)` as one chunk. */
int step(ComputeBackend &be, const std::vector<int32_t> &ids, uint32_t from, uint32_t to,
	 uint32_t slot, std::vector<float> &logits)
{
	int rc = be.embed_tokens(ids.data() + from, to - from);
	if (rc == 0)
		rc = be.run_layer_range_slot(0u, kLayers, slot, from, to - from);
	logits.assign(kVocab, 0.0f);
	if (rc == 0)
		rc = be.final_norm_and_lm_head(to - from, true, logits.data());
	return rc;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	float m = 0.0f;
	for (size_t i = 0u; i < a.size() && i < b.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return a.size() == b.size() ? m : INFINITY;
}

const std::vector<int32_t> kSeq = {3, 17, 5, 29, 11, 2, 38, 7, 21, 13, 34, 9, 1};

void test_config_and_schedule()
{
	const std::string p = tmp_path("cfg");
	CHECK(!write_model(p, 7u).empty(), "write model");
	Loaded m;
	std::string err;
	int rc = open_model_store(p, m.store, &err);
	unlink(p.c_str());
	CHECK(rc == 0, "open store");
	CHECK(m.store->parse_model_config(m.cfg, &err) == 0, err.c_str());
	const ModelConfig &c = m.cfg;
	const Inkling2Params &ik = c.inkling2;
	CHECK(c.arch == ArchKind::Inkling2Loop && c.is_inkling2(), "arch");
	CHECK(c.vocab_size == kVocab && ik.vocab_padded == kVocabPad, "padded vocabulary");
	CHECK(c.n_layers == kLayers && c.d_model == kD && c.n_heads == kH && c.n_kv_heads == kHkv &&
		      c.head_dim == kHd && c.rotary_dim == 0u, "attention geometry, no RoPE");
	CHECK(c.n_experts == kExperts && c.n_experts_used == kTopK && c.d_ff_expert == kFf &&
		      c.expert_weights_scale == 8.0f, "MoE geometry");
	CHECK(ik.loop_start == kLoopStart && ik.loop_end == kLoopEnd && ik.loop_passes == kPasses &&
		      ik.loop_gate_rank == kRank && ik.attn_res_block == kBlock, "loop plan");
	CHECK(ik.sliding_window == kWindow && ik.rel_extent == kExtent && ik.rel_dim == kRel &&
		      ik.shortconv_kernel == kConv && ik.log_scale_floor == kLogFloor, "attention params");
	CHECK(ik.qk_clip == kQkClip && ik.rel_clip == kRelClip && ik.final_logit_softcap == kSoftcap &&
		      ik.situ_beta == 4.0f && ik.situ_linear_beta == 25.0f, "float params");
	for (uint32_t l = 0u; l < kLayers; l++)
		CHECK(ik.is_swa(l) == is_swa_layer(l), "sliding pattern");
	CHECK(ik.n_visits(c.n_layers) == 10u, "visit count");
	const auto sched = inkling2_visit_schedule(c);
	const uint32_t want_layer[10] = {0, 1, 2, 3, 2, 3, 2, 3, 4, 5};
	const uint32_t want_pass[10]  = {0, 0, 0, 0, 1, 1, 2, 2, 0, 0};
	CHECK(sched.size() == 10u, "schedule size");
	for (uint32_t v = 0u; v < 10u; v++)
		CHECK(sched[v].layer == want_layer[v] && sched[v].pass == want_pass[v] &&
			      sched[v].core == (v >= 2u && v < 8u), "schedule order");
	std::printf("  [PASS] inkling2_loop GGUF config + looped visit schedule\n");
}

void test_cpu_vs_reference()
{
	const std::string p = tmp_path("ref");
	CHECK(!write_model(p, 11u).empty(), "write model");
	Loaded m;
	const int lrc = load(p, m);
	unlink(p.c_str());
	CHECK(lrc == 0, "load inkling2 CPU backend");

	Reference ref(*m.store);
	const auto want = ref.forward(kSeq);
	float worst = 0.0f;
	float spread = 0.0f;
	std::vector<float> got;
	for (uint32_t t = 0u; t < kSeq.size(); t++) {
		CHECK(step(*m.be, kSeq, t, t + 1u, 0u, got) == 0, "decode step");
		worst = std::max(worst, max_abs_diff(got, want[t]));
		const auto [lo, hi] = std::minmax_element(want[t].begin(), want[t].end());
		spread = std::max(spread, *hi - *lo);
	}
	CHECK(spread > 0.5f, "synthetic logits must be non-degenerate");
	if (worst > 2e-3f)
		std::fprintf(stderr, "  max |cpu - ref| = %g\n", worst);
	CHECK(worst <= 2e-3f, "token-by-token decode matches the full-sequence reference");
	std::printf("  [PASS] CPU backend == full-sequence reference over %zu tokens (max diff %.2e)\n",
		    kSeq.size(), static_cast<double>(worst));
}

void test_chunked_prefill_and_slots()
{
	const std::string p = tmp_path("chunk");
	CHECK(!write_model(p, 23u).empty(), "write model");
	Loaded m;
	const int lrc = load(p, m, 3u);
	unlink(p.c_str());
	CHECK(lrc == 0, "load");
	const uint32_t T = static_cast<uint32_t>(kSeq.size());

	std::vector<float> tok, chunk, tmp;
	for (uint32_t t = 0u; t < T; t++)
		CHECK(step(*m.be, kSeq, t, t + 1u, 0u, tok) == 0, "token decode");

	/* Chunks larger than the sliding window exercise ring-buffer ordering. */
	const uint32_t cuts[] = {0u, 3u, 9u, T};
	for (size_t i = 0u; i + 1u < 4u; i++)
		CHECK(step(*m.be, kSeq, cuts[i], cuts[i + 1u], 1u, chunk) == 0, "chunk prefill");
	CHECK(max_abs_diff(tok, chunk) <= 1e-5f, "chunked prefill == token-by-token decode");

	/* reset_slot fully restarts a sequence. */
	m.be->reset_slot(1u);
	CHECK(step(*m.be, kSeq, 0u, T, 1u, chunk) == 0, "single-chunk prefill after reset");
	CHECK(max_abs_diff(tok, chunk) <= 1e-5f, "reset_slot restores a clean sequence");

	/*
	 * Batched decode across slots at different positions (tau, ring row,
	 * window start and bias distances all differ) matches per-slot decode.
	 */
	std::vector<int32_t> other = {8, 8, 30, 4, 19};
	m.be->reset_slot(0u);
	m.be->reset_slot(2u);
	std::vector<float> solo0, solo2;
	for (uint32_t t = 0u; t < 6u; t++)
		CHECK(step(*m.be, kSeq, t, t + 1u, 0u, solo0) == 0, "slot 0 prefill");
	for (uint32_t t = 0u; t < 3u; t++)
		CHECK(step(*m.be, other, t, t + 1u, 2u, solo2) == 0, "slot 2 prefill");
	const int32_t pair[2] = {kSeq[6], other[3]};
	const BatchItem items[2] = {{0u, 6u}, {2u, 3u}};
	std::vector<float> both(2u * kVocab);
	CHECK(m.be->embed_tokens(pair, 2u) == 0, "batched embed");
	CHECK(m.be->run_layer_range_batched(0u, kLayers, items, 2u) == 0, "batched decode");
	CHECK(m.be->final_norm_and_lm_head(2u, false, both.data()) == 0, "batched head");

	Loaded ref;
	const std::string p2 = tmp_path("chunk2");
	CHECK(!write_model(p2, 23u).empty(), "write model 2");
	const int rrc = load(p2, ref, 1u);
	unlink(p2.c_str());
	CHECK(rrc == 0, "load 2");
	CHECK(step(*ref.be, kSeq, 0u, 7u, 0u, solo0) == 0, "solo slot 0");
	ref.be->reset_slot(0u);
	CHECK(step(*ref.be, other, 0u, 4u, 0u, solo2) == 0, "solo slot 2");
	CHECK(max_abs_diff(std::vector<float>(both.begin(), both.begin() + kVocab), solo0) <= 1e-5f,
	      "batched row 0 == solo decode");
	CHECK(max_abs_diff(std::vector<float>(both.begin() + kVocab, both.end()), solo2) <= 1e-5f,
	      "batched row 1 == solo decode");
	std::printf("  [PASS] chunked prefill, reset_slot, and batched multi-slot isolation\n");
}

void test_rejections()
{
	const std::string p = tmp_path("rej");
	CHECK(!write_model(p, 5u).empty(), "write model");
	Loaded m;
	std::string err;
	CHECK(open_model_store(p, m.store, &err) == 0, "open");
	CHECK(m.store->parse_model_config(m.cfg, &err) == 0, "parse");
	auto be = create_inkling2_cpu_backend();

	ExpertSlice bad_mtp{};
	bad_mtp.load_mtp = true;
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, true, bad_mtp) == -ENOTSUP,
	      "MTP loading is rejected");
	ExpertSlice bad_exp_only{};
	bad_exp_only.experts_only = true;
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, false, bad_exp_only) == -EINVAL,
	      "experts_only with load_embed is rejected");
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, false, true, bad_exp_only) == -EINVAL,
	      "experts_only with load_head is rejected");
	ExpertSlice bad_exp_range{};
	bad_exp_range.exp_start = 5u;
	bad_exp_range.exp_end   = 3u;
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers, true, true, bad_exp_range) == -EINVAL,
	      "inverted expert range is rejected");
	CHECK(be->load_model(*m.store, m.cfg, 4u, 2u, true, true) == -EINVAL,
	      "inverted layer range is rejected");
	CHECK(be->load_model(*m.store, m.cfg, 0u, kLayers + 1u, true, true) == -EINVAL,
	      "out-of-bounds layer_end is rejected");

	CHECK(be->load_model(*m.store, m.cfg, 0u, 3u, true, false) == 0, "partial layer-split load");
	KvPoolConfig kv{};
	kv.max_seq_len = 32u;
	kv.max_slots = 1u;
	kv.kv_type_k = KvCacheType::Q8_0;
	CHECK(be->alloc_state_paged(kv) == -EINVAL, "quantized KV needs head_dim % 32 == 0");
	kv.kv_type_k = static_cast<KvCacheType>(7u);
	CHECK(be->alloc_state_paged(kv) == -EINVAL, "unknown KV type is rejected");
	kv.kv_type_k = KvCacheType::F16;
	kv.live_state_format = RecurrentStateFormat::Q8_0;
	CHECK(be->alloc_state_paged(kv) == -EINVAL, "invalid live recurrent format is rejected");
	kv.live_state_format = RecurrentStateFormat::Fp32;
	kv.cached_state_format = static_cast<RecurrentStateFormat>(99u);
	CHECK(be->alloc_state_paged(kv) == -EINVAL, "unknown cached recurrent format is rejected");
	kv.cached_state_format = RecurrentStateFormat::Fp32;
	CHECK(be->alloc_state_paged(kv) == 0, "F16 KV");
	const int32_t tok0 = 3;
	CHECK(be->embed_tokens(&tok0, 1u) == 0, "embed on partial primary");
	CHECK(be->run_layer_range_slot(0u, 4u, 0u, 0u, 1u) == -EINVAL,
	      "visit owning unowned physical layer is rejected");
	std::vector<float> dummy_logits(kVocab, 0.0f);
	CHECK(be->final_norm_and_lm_head(1u, true, dummy_logits.data()) == -ENOTSUP,
	      "lm_head without load_head is rejected");

	for (ExecMode bad_mode :
	     {ExecMode::Speculative, ExecMode::PrefillDecode, ExecMode::PrefillAccel}) {
		EngineOptions opts{};
		opts.model_path       = p;
		opts.draft_model_path = p;
		opts.mode             = bad_mode;
		opts.context_len      = 32u;
		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == -ENOTSUP,
		      "speculative, prefill-decode, and prefill-accel remain gated for "
		      "inkling2_loop");
	}

	const std::string q = tmp_path("rej_missing");
	CHECK(!write_model(q, 5u, true).empty(), "write model without a controller tensor");
	Loaded broken;
	CHECK(open_model_store(q, broken.store, &err) == 0, "open broken");
	CHECK(broken.store->parse_model_config(broken.cfg, &err) == 0, "parse broken");
	auto be2 = create_inkling2_cpu_backend();
	CHECK(be2->load_model(*broken.store, broken.cfg, 0u, kLayers, true, true) == -ENOENT,
	      "missing tensors fail the load");
	unlink(q.c_str());
	Inkling2Weights partial;
	std::string rerr;
	CHECK(resolve_inkling2_weights(*broken.store, broken.cfg, partial, &rerr) == -ENOENT,
	      "resolver reports the missing tensor");
	CHECK(rerr.find("blk.2.loop_v_ctrl_forget.weight") != std::string::npos,
	      "the error names the first missing tensor");

	/* Output-scale companions on dense matrices are attached natively as plane 1 and supported. */
	const std::string sq = tmp_path("ok_scaled");
	CHECK(!write_model(sq, 5u, false, kPasses, true).empty(), "write scaled model");
	Loaded scaled;
	CHECK(open_model_store(sq, scaled.store, &err) == 0, "open scaled");
	CHECK(scaled.store->parse_model_config(scaled.cfg, &err) == 0, "parse scaled");
	const TensorView *wq_s = scaled.store->find_tensor("blk.0.attn_q.weight");
	CHECK(wq_s != nullptr && wq_s->bundle.n_planes == 2u, "scaled dense matrix has 2-plane bundle");
	auto be3 = create_inkling2_cpu_backend();
	CHECK(be3->load_model(*scaled.store, scaled.cfg, 0u, kLayers, true, true) == 0,
	      "scaled dense matrices load cleanly via native 2-plane bundle");
	unlink(sq.c_str());

	/* An oversized loop count is rejected before any schedule is built. */
	const std::string big = tmp_path("rej_loop");
	CHECK(!write_model(big, 5u, false, 0x80000001u).empty(), "write oversized loop model");
	Loaded huge;
	CHECK(open_model_store(big, huge.store, &err) == 0, "open oversized loop");
	CHECK(huge.store->parse_model_config(huge.cfg, &err) == -EINVAL, "oversized loop rejected");
	unlink(big.c_str());
	unlink(p.c_str());
	std::printf("  [PASS] unsupported ranges, slices, KV formats, topologies, missing tensors\n");
}

void test_engine_single_cpu_generate()
{
	const std::string p = tmp_path("eng");
	CHECK(!write_model(p, 31u).empty(), "write model");
	EngineOptions opts{};
	opts.model_path = p;
	opts.mode = ExecMode::SingleCpu;
	opts.context_len = 48u;
	opts.prefill_chunk = 5u;
	opts.prefix_cache_slots = 0u;
	DualGpuEngine eng;
	std::string err;
	const int rc = eng.init(opts, &err);
	if (rc != 0)
		std::fprintf(stderr, "  init: %s\n", err.c_str());
	CHECK(rc == 0, "single-cpu engine init");
	RunStats st;
	std::vector<int32_t> prompt(kSeq.begin(), kSeq.begin() + 9);
	CHECK(eng.generate(prompt, 4u, st, nullptr, &err) == 0, "generate");
	CHECK(st.generated_tokens >= 1u, "generated tokens");

	/* Greedy tokens equal the reference argmax chain. */
	Loaded m;
	CHECK(open_model_store(p, m.store, &err) == 0, "open");
	Reference ref(*m.store);
	std::vector<int32_t> seq = prompt;
	for (size_t i = 0u; i < st.generated_ids.size(); i++) {
		const auto logits = ref.forward(seq);
		const auto &last = logits.back();
		const int32_t arg = static_cast<int32_t>(
			std::max_element(last.begin(), last.end()) - last.begin());
		CHECK(arg == st.generated_ids[i], "greedy token equals the reference argmax");
		seq.push_back(arg);
	}
	unlink(p.c_str());
	std::printf("  [PASS] single-cpu engine greedy generation == reference argmax (%u tokens)\n",
		    st.generated_tokens);
}

class ScopedSharedBuf {
public:
	ScopedSharedBuf() = default;
	~ScopedSharedBuf()
	{
		if (buf_)
			macrdna_metal_buf_destroy(buf_);
		if (mctx_)
			macrdna_metal_ctx_destroy(mctx_);
	}
	ScopedSharedBuf(const ScopedSharedBuf &) = delete;
	ScopedSharedBuf &operator=(const ScopedSharedBuf &) = delete;

	bool init(size_t min_bytes)
	{
		if (macrdna_metal_ctx_create(&mctx_) != 0 || !mctx_)
			return false;
		const size_t sz = ((std::max<size_t>(min_bytes, MACRDNA_METAL_PAGE_SIZE) +
				    MACRDNA_METAL_PAGE_SIZE - 1u) /
				   MACRDNA_METAL_PAGE_SIZE) * MACRDNA_METAL_PAGE_SIZE;
		void *raw = nullptr;
		if (posix_memalign(&raw, MACRDNA_METAL_PAGE_SIZE, sz) != 0 || !raw)
			return false;
		std::memset(raw, 0, sz);
		auto free_raw = [](void *, void *ptr, size_t) { std::free(ptr); };
		if (macrdna_metal_buf_wrap(mctx_, raw, 0u, sz, MACRDNA_METAL_FLAG_ALLOW_STAGED,
					  free_raw, nullptr, &buf_) != 0 || !buf_) {
			std::free(raw);
			return false;
		}
		size_ = sz;
		return true;
	}

	macrdna_metal_buf_t *buf() const { return buf_; }
	size_t size() const { return size_; }

private:
	macrdna_metal_ctx_t *mctx_ = nullptr;
	macrdna_metal_buf_t *buf_  = nullptr;
	size_t              size_ = 0u;
};

/* Helper writing a synthetic Inkling 2 model with configurable attn_res.block_size. */
std::string write_model_block_size(const std::string &path, uint32_t seed, uint32_t block_size)
{
	Synth s(seed);
	GgufWriter w;
	const std::string a = "inkling2_loop.";
	w.str("general.architecture", "inkling2_loop");
	w.u32(a + "block_count", kLayers);
	w.u32(a + "context_length", 4096u);
	w.u32(a + "embedding_length", kD);
	w.u32(a + "feed_forward_length", kFf);
	w.u32_arr(a + "attention.head_count", std::vector<uint32_t>(kLayers, kH));
	w.u32_arr(a + "attention.head_count_kv", std::vector<uint32_t>(kLayers, kHkv));
	w.f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
	w.u32(a + "expert_count", kExperts);
	w.u32(a + "expert_used_count", kTopK);
	w.u32(a + "attention.key_length", kHd);
	w.u32(a + "attention.value_length", kHd);
	w.u32(a + "attention.key_length_swa", kHd);
	w.u32(a + "attention.value_length_swa", kHd);
	w.u32(a + "loop.count", kPasses);
	w.u32(a + "loop.start", kLoopStart);
	w.u32(a + "loop.end", kLoopEnd);
	w.u32(a + "loop.gate_rank", kRank);
	w.boolean(a + "loop.varying", false);
	w.u32(a + "vocab_size", kVocabPad);
	w.u32(a + "vocab_size_unpadded", kVocab);
	w.u32(a + "expert_feed_forward_length", kFf);
	w.u32(a + "rope.dimension_count", 0u);
	w.u32(a + "attention.sliding_window", kWindow);
	std::vector<bool> pattern;
	for (uint32_t l = 0u; l < kLayers; l++)
		pattern.push_back(is_swa_layer(l));
	w.bool_arr(a + "attention.sliding_window_pattern", pattern);
	w.u32(a + "shortconv.l_cache", kConv);
	w.f32(a + "expert_weights_scale", 8.0f);
	w.f32(a + "activation.situ_beta", 4.0f);
	w.f32(a + "activation.situ_linear_beta", 25.0f);
	w.u32(a + "attn_res.block_size", block_size);
	w.f32(a + "final_logit_softcapping", kSoftcap);
	w.u32(a + "attention.relative_length", kRel);
	w.u32(a + "attention.relative_extent", kExtent);
	w.f32(a + "attention.qk_clip", kQkClip);
	w.f32(a + "attention.relative_clip", kRelClip);
	w.u32(a + "attention.log_scale_floor", kLogFloor);
	w.f32(a + "attention.log_scale_alpha", kAlpha);
	w.str("tokenizer.ggml.model", "gpt2");
	w.str("tokenizer.ggml.pre", "inkling2");
	std::vector<std::string> vocab;
	for (uint32_t i = 0u; i < kVocab; i++)
		vocab.push_back("t" + std::to_string(i));
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32("tokenizer.ggml.eos_token_id", kVocab - 1u);

	const uint32_t qd = kH * kHd, kvd = kHkv * kHd;
	w.tensor("token_embd.weight", {kD, kVocabPad}, kTypeQ8_0, s.q8_0(kD * kVocabPad, 0.01f));
	w.tensor("token_embd_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output.weight", {kD, kVocabPad}, kTypeQ8_0, s.q8_0(kD * kVocabPad, 0.004f));
	w.tensor("output_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
	w.tensor("output_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
	for (uint32_t l = 0u; l < kLayers; l++) {
		const std::string b = "blk." + std::to_string(l) + ".";
		const bool swa = is_swa_layer(l);
		const uint32_t ext = swa ? kWindow : kExtent;
		w.tensor(b + "attn_q.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_k.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_v.weight", {kD, kvd}, kTypeQ8_0, s.q8_0(kD * kvd, 0.003f));
		w.tensor(b + "attn_output.weight", {qd, kD}, kTypeQ8_0, s.q8_0(qd * kD, 0.003f));
		w.tensor(b + "attn_gate.weight", {kD, qd}, kTypeQ8_0, s.q8_0(kD * qd, 0.003f));
		w.tensor(b + "attn_rel.weight", {kD, kH * kRel}, kTypeQ8_0, s.q8_0(kD * kH * kRel, 0.003f));
		w.tensor(b + "attn_sink_proj.weight", {kD, kH}, kTypeBf16, s.bf16(kD * kH, 0.2f));
		w.tensor(b + "attn_q_clip.weight", {kHd, kH}, kTypeF32, s.f32(kHd * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_clip.weight", {kRel, kH}, kTypeF32, s.f32(kRel * kH, 0.3f, 1.0f));
		w.tensor(b + "attn_rel_bias.weight", {kRel, ext}, kTypeF32, s.f32(kRel * ext, 0.8f));
		w.tensor(b + "attn_k_conv.weight", {kConv, kvd}, kTypeF32, s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_v_conv.weight", {kConv, kvd}, kTypeF32, s.f32(kConv * kvd, 0.5f));
		w.tensor(b + "attn_post_conv.weight", {kConv, kD}, kTypeF32, s.f32(kConv * kD, 0.5f));
		w.tensor(b + "ffn_post_conv.weight", {kConv, kD}, kTypeF32, s.f32(kConv * kD, 0.5f));
		if (swa) {
			w.tensor(b + "attn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		} else {
			w.tensor(b + "attn_q_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_v_inp_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
			w.tensor(b + "attn_k_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16,
				 s.bf16(kD * kConv * kHkv, 0.1f));
			w.tensor(b + "attn_v_conv_proj.weight", {kD, kConv * kHkv}, kTypeBf16,
				 s.bf16(kD * kConv * kHkv, 0.1f));
		}
		if (l > 0u) {
			const uint32_t nq = swa ? 1u : 3u;
			w.tensor(b + "attn_res_query.weight", {kD, nq}, kTypeF32, s.f32(kD * nq, 0.5f));
		}
		w.tensor(b + "ffn_res_query.weight", {kD}, kTypeF32, s.f32(kD, 0.5f));
		w.tensor(b + "ffn_norm.weight", {kD}, kTypeF32, s.f32(kD, 0.1f, 1.0f));
		w.tensor(b + "ffn_gate_inp.weight", {kD, kExperts}, kTypeF32, s.f32(kD * kExperts, 0.3f));
		w.tensor(b + "exp_probs_b.bias", {kExperts}, kTypeF32, s.f32(kExperts, 0.2f));
		w.tensor(b + "ffn_gate_up_exps.weight", {kD, 2u * kFf, kExperts}, kTypeQ8_0,
			 s.q8_0(static_cast<size_t>(kD) * 2u * kFf * kExperts, 0.002f));
		w.tensor(b + "ffn_down_exps.weight", {kFf, kD, kExperts}, kTypeQ8_0,
			 s.q8_0(static_cast<size_t>(kFf) * kD * kExperts, 0.002f));
		w.tensor(b + "ffn_gate_up_exps.scale", {kExperts}, kTypeF32, s.f32(kExperts, 0.3f, 1.0f));
		w.tensor(b + "ffn_down_exps.scale", {kExperts}, kTypeF32, s.f32(kExperts, 0.3f, 1.0f));
		if (l >= kLoopStart && l < kLoopEnd) {
			w.tensor(b + "loop_msg_query.weight", {kD, 4u}, kTypeF32, s.f32(kD * 4u, 0.5f));
			for (const char *c : {"q", "k", "v", "ffn"}) {
				const std::string cb = b + "loop_" + c + "_ctrl_";
				w.tensor(cb + "down.weight", {2u * kD, kRank}, kTypeF32, s.f32(2u * kD * kRank, 0.2f));
				w.tensor(cb + "gain.weight", {kRank, kD}, kTypeF32, s.f32(kRank * kD, 0.3f));
				w.tensor(cb + "forget.weight", {kRank, kD}, kTypeF32, s.f32(kRank * kD, 0.3f));
			}
		}
	}
	return w.write(path) ? path : std::string();
}

void test_layer_split_segments_and_boundary_bytes()
{
	ModelConfig cfg{};
	cfg.arch                    = ArchKind::Inkling2Loop;
	cfg.n_layers                = kLayers;
	cfg.d_model                 = kD;
	cfg.inkling2.loop_start     = kLoopStart;
	cfg.inkling2.loop_end       = kLoopEnd;
	cfg.inkling2.loop_passes    = kPasses;
	cfg.inkling2.attn_res_block = kBlock;

	std::vector<Inkling2VisitSegment> segs;
	CHECK(inkling2_plan_layer_split_segments(cfg, 0u, segs) == -EINVAL && segs.empty(),
	      "split_layer 0 rejected");
	CHECK(inkling2_plan_layer_split_segments(cfg, kLayers, segs) == -EINVAL && segs.empty(),
	      "split_layer == n_layers rejected");

	ModelConfig non_ik = cfg;
	non_ik.arch = ArchKind::Llama;
	CHECK(inkling2_plan_layer_split_segments(non_ik, 2u, segs) == -EINVAL,
	      "non-inkling2 rejected");

	/* Split at loop_start (2): 2 segments, 1 handoff */
	CHECK(inkling2_plan_layer_split_segments(cfg, kLoopStart, segs) == 0, "plan loop_start");
	CHECK(segs.size() == 2u, "loop_start has 2 segments");
	CHECK(segs[0].visit_start == 0u && segs[0].visit_end == 2u && segs[0].owner_gpu == 0u &&
	      segs[1].visit_start == 2u && segs[1].visit_end == 10u && segs[1].owner_gpu == 1u,
	      "loop_start segment bounds");

	/* Split at loop_end (4): 2 segments, 1 handoff */
	CHECK(inkling2_plan_layer_split_segments(cfg, kLoopEnd, segs) == 0, "plan loop_end");
	CHECK(segs.size() == 2u, "loop_end has 2 segments");
	CHECK(segs[0].visit_start == 0u && segs[0].visit_end == 8u && segs[0].owner_gpu == 0u &&
	      segs[1].visit_start == 8u && segs[1].visit_end == 10u && segs[1].owner_gpu == 1u,
	      "loop_end segment bounds");

	/* Split in prelude (1) and coda (5): 2 segments each */
	CHECK(inkling2_plan_layer_split_segments(cfg, 1u, segs) == 0 && segs.size() == 2u &&
	      segs[0].visit_end == 1u && segs[1].visit_start == 1u && segs[1].visit_end == 10u,
	      "prelude split segments");
	CHECK(inkling2_plan_layer_split_segments(cfg, 5u, segs) == 0 && segs.size() == 2u &&
	      segs[0].visit_end == 9u && segs[1].visit_start == 9u && segs[1].visit_end == 10u,
	      "coda split segments");

	/* Mid-core split (loop_start + 1 = 3): 2 * loop_passes = 6 alternating segments */
	CHECK(inkling2_plan_layer_split_segments(cfg, kLoopStart + 1u, segs) == 0, "plan mid-core");
	CHECK(segs.size() == 2u * kPasses, "mid-core has 2*passes segments");
	const uint32_t want_s[6] = {0u, 3u, 4u, 5u, 6u, 7u};
	const uint32_t want_e[6] = {3u, 4u, 5u, 6u, 7u, 10u};
	const uint32_t want_g[6] = {0u, 1u, 0u, 1u, 0u, 1u};
	for (size_t i = 0u; i < 6u; i++) {
		CHECK(segs[i].visit_start == want_s[i] && segs[i].visit_end == want_e[i] &&
		      segs[i].owner_gpu == want_g[i], "mid-core segment match");
	}

	/* Full Inkling 2 Mini geometry (24 layers, loop [4, 16) x 3, 48 visits) */
	ModelConfig mini{};
	mini.arch                    = ArchKind::Inkling2Loop;
	mini.n_layers                = 24u;
	mini.d_model                 = 2048u;
	mini.inkling2.loop_start     = 4u;
	mini.inkling2.loop_end       = 16u;
	mini.inkling2.loop_passes    = 3u;
	mini.inkling2.attn_res_block = 2u;
	CHECK(inkling2_plan_layer_split_segments(mini, 4u, segs) == 0 && segs.size() == 2u &&
	      segs[0].visit_end == 4u && segs[1].visit_end == 48u, "mini loop_start");
	CHECK(inkling2_plan_layer_split_segments(mini, 16u, segs) == 0 && segs.size() == 2u &&
	      segs[0].visit_end == 40u && segs[1].visit_end == 48u, "mini loop_end");
	CHECK(inkling2_plan_layer_split_segments(mini, 10u, segs) == 0 && segs.size() == 6u &&
	      segs[0].visit_end == 10u && segs[1].visit_end == 16u && segs[2].visit_end == 22u &&
	      segs[3].visit_end == 28u && segs[4].visit_end == 34u && segs[5].visit_end == 48u,
	      "mini mid-core");

	/* Boundary packet byte sizing */
	CHECK(inkling2_prelude_blocks(mini) == 2u && inkling2_core_blocks(mini) == 6u &&
	      inkling2_bank_blocks(mini) == 5u && inkling2_max_blocks(mini) == 12u,
	      "mini block counts");
	const size_t mini_f16 = inkling2_boundary_state_bytes(mini, 1u, false);
	const size_t mini_f32 = inkling2_boundary_state_bytes(mini, 1u, true);
	/* worst case: 1(x) + 8(blk) + 1(prelude_x) + 5(bank) + 1(bank_out) = 16 tensors */
	CHECK(mini_f16 == sizeof(Inkling2BoundaryHeader) + 16u * 2048u * 2u, "mini FP16 bytes");
	CHECK(mini_f32 == sizeof(Inkling2BoundaryHeader) + 16u * 2048u * 4u, "mini FP32 bytes");
	CHECK(inkling2_boundary_state_bytes(0u, 64u, 1u, 0u, false, false, true) == 0u,
	      "zero tokens returns 0");
	CHECK(inkling2_boundary_state_bytes(1u, 64u, 1u, 2u, false, false, true) == 0u,
	      "n_bank > 0 without has_bank returns 0");
	CHECK(inkling2_boundary_state_bytes(UINT32_MAX, UINT32_MAX, 1u, 0u, false, false, true) == 0u,
	      "overflow n_tokens * d_model returns 0");
	CHECK(inkling2_boundary_state_bytes(UINT32_MAX, 65536u, UINT32_MAX, 0u, true, false, true) == 0u,
	      "overflow tensor count returns 0");

	/* loop_passes == 1: 2 segments even when split mid-core, no prelude_x/bank overhead */
	ModelConfig pass1 = cfg;
	pass1.inkling2.loop_passes = 1u;
	CHECK(inkling2_plan_layer_split_segments(pass1, kLoopStart + 1u, segs) == 0 &&
	      segs.size() == 2u && segs[0].visit_start == 0u && segs[0].visit_end == 3u &&
	      segs[1].visit_start == 3u && segs[1].visit_end == 6u,
	      "loop_passes == 1 produces 2 segments even mid-core");
	const size_t pass1_bytes = inkling2_boundary_state_bytes(pass1, 1u, true);
	CHECK(pass1_bytes == sizeof(Inkling2BoundaryHeader) + (1u + inkling2_max_blocks(pass1)) * kD * 4u,
	      "loop_passes == 1 carries no prelude_x or bank");
	{
		uint32_t nb = 99u, n_bank = 99u;
		bool hp = true, hb = true;
		CHECK(inkling2_expected_boundary_shape(pass1, 3u, nb, n_bank, hp, hb) == 0 &&
		      nb == 2u && n_bank == 0u && !hp && !hb,
		      "loop_passes == 1 expected shape has no prelude_x/bank");
	}

	/* Invalid loop configs rejected by both planner and byte sizer */
	{
		ModelConfig bad = cfg;
		bad.n_layers = 0u;
		CHECK(inkling2_plan_layer_split_segments(bad, 1u, segs) == -EINVAL &&
		      inkling2_boundary_state_bytes(bad, 1u, true) == 0u, "n_layers == 0 rejected");

		bad = cfg;
		bad.inkling2.loop_passes = 0u;
		CHECK(inkling2_plan_layer_split_segments(bad, 2u, segs) == -EINVAL &&
		      inkling2_boundary_state_bytes(bad, 1u, true) == 0u, "loop_passes == 0 rejected");

		bad = cfg;
		bad.inkling2.loop_start = 5u;
		bad.inkling2.loop_end   = 3u;
		CHECK(inkling2_plan_layer_split_segments(bad, 2u, segs) == -EINVAL &&
		      inkling2_boundary_state_bytes(bad, 1u, true) == 0u, "loop_start > loop_end rejected");

		bad = cfg;
		bad.inkling2.loop_end = kLayers + 1u;
		CHECK(inkling2_plan_layer_split_segments(bad, 2u, segs) == -EINVAL &&
		      inkling2_boundary_state_bytes(bad, 1u, true) == 0u, "loop_end > n_layers rejected");
	}

	/* HipQuantRegistry::supports_grouped_moe_situ_layer never falls back to SwiGLU veto */
	{
		HipQuantRegistry reg;
		HipExpertWeight gw{}, dw{};
		gw.format = WeightFormat::GgmlBlock;
		dw.format = WeightFormat::GgmlBlock;
		/* The built-in GGML handler serves grouped SiTU once its kernels are loaded ... */
		CHECK(reg.supports_grouped_moe_situ(WeightFormat::GgmlBlock),
		      "built-in GGML handler carries the grouped SiTU launchers");
		/* ... and no layer qualifies before they are: an unbound weight never reaches a launcher. */
		CHECK(!reg.supports_grouped_moe_situ_layer(gw, dw),
		      "supports_grouped_moe_situ_layer returns false without loaded kernels or bound weights");

		static bool swiglu_veto_called = false;
		static bool situ_veto_called   = false;
		static bool situ_veto_result   = false;
		swiglu_veto_called = false;
		situ_veto_called   = false;

		constexpr WeightFormat kTestFmt = static_cast<WeightFormat>(99u);
		HipQuantOps custom{};
		custom.format = kTestFmt;
		custom.name   = "test-situ";
		custom.load_functions = [](void *, void *, HipQuantGetFn,
					   const HipQuantDeviceOps *) { return 0; };
		custom.reset = [](void *, const HipQuantDeviceOps *) {};
		custom.validate_bundle = [](const WeightBundle &, uint32_t, uint32_t, bool) {
			return 0;
		};
		custom.launch_embed = [](const void *, const HipQuantLaunchCtx &,
					 const HipWeight &, void *, void *,
					 uint32_t, uint32_t, int32_t) { return 0; };
		custom.launch_matmul = [](const void *, const HipQuantLaunchCtx &,
					  void *, uint32_t, const HipWeight &,
					  void *, void *) { return 0; };
		custom.launch_moe_gate_up = [](const void *, const HipQuantLaunchCtx &,
					       void *, const HipExpertWeight &,
					       const HipExpertWeight &, bool, void *, void *,
					       uint32_t, uint32_t, uint32_t, uint32_t,
					       uint32_t, uint32_t) { return 0; };
		custom.launch_moe_down = [](const void *, const HipQuantLaunchCtx &,
					    void *, const HipExpertWeight &, void *, void *,
					    void *, uint32_t, uint32_t, uint32_t, uint32_t,
					    uint32_t, uint32_t) { return 0; };
		custom.launch_moe_grouped_down = [](const void *, const HipQuantLaunchCtx &,
						    void *, const HipExpertWeight &, void *,
						    void *, void *, uint32_t, uint32_t, uint32_t, uint32_t) {
			return 0;
		};
		custom.launch_moe_grouped_gate_up_situ = [](const void *, const HipQuantLaunchCtx &,
							    void *, const HipExpertWeight &, void *,
							    void *, void *, void *, uint32_t,
							    uint32_t, uint32_t, uint32_t, float, float) {
			return 0;
		};
		custom.supports_grouped_moe_layer = [](const void *, const HipExpertWeight &,
						       const HipExpertWeight &, bool,
						       const HipExpertWeight &, uint32_t) {
			swiglu_veto_called = true;
			return true;
		};
		custom.supports_grouped_moe_situ_layer = [](const void *, const HipExpertWeight &,
							    const HipExpertWeight &) {
			situ_veto_called = true;
			return situ_veto_result;
		};
		CHECK(reg.register_ops(custom, nullptr) == 0, "register custom grouped SiTU ops");
		HipExpertWeight egw{}, edw{};
		egw.format = kTestFmt;
		edw.format = kTestFmt;
		situ_veto_result = false;
		CHECK(!reg.supports_grouped_moe_situ_layer(egw, edw) &&
		      situ_veto_called && !swiglu_veto_called,
		      "supports_grouped_moe_situ_layer invokes SiTU veto and returns false");
		situ_veto_called = false;
		situ_veto_result = true;
		CHECK(reg.supports_grouped_moe_situ_layer(egw, edw) &&
		      situ_veto_called && !swiglu_veto_called,
		      "supports_grouped_moe_situ_layer invokes SiTU veto and returns true");
	}

	std::printf("  [PASS] inkling2_plan_layer_split_segments + Inkling2BoundaryHeader sizing\n");
}

int run_expert_split_step(ComputeBackend &primary,
			  ComputeBackend &secondary,
			  const ModelConfig &cfg,
			  uint32_t remote_start,
			  uint32_t remote_end,
			  macrdna_metal_buf_t *shared,
			  const std::vector<int32_t> &ids,
			  uint32_t from,
			  uint32_t to,
			  uint32_t slot,
			  bool wire_f32,
			  std::vector<float> &logits,
			  uint32_t &active_visits_out,
			  uint32_t &skipped_visits_out)
{
	const uint32_t n = to - from;
	const uint32_t n_visits = cfg.inkling2.n_visits(cfg.n_layers);
	const size_t elem_b = wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t io_b   = static_cast<size_t>(n) * cfg.d_model * elem_b;
	const size_t in_off    = 0u;
	const size_t out_off   = ((io_b + 63u) & ~size_t(63u));
	const size_t route_off = ((out_off + io_b + 63u) & ~size_t(63u));

	int rc = primary.embed_tokens(ids.data() + from, n);
	if (rc != 0)
		return rc;
	for (uint32_t v = 0u; v < n_visits; v++) {
		uint32_t remote_active = 0u;
		rc = primary.run_layer_split_moe_begin_slot(
			v, slot, from, n, remote_start, remote_end,
			shared, in_off, route_off, wire_f32, &remote_active);
		if (rc != 0)
			return rc;
		if (remote_active > 0u) {
			active_visits_out++;
			rc = secondary.run_moe_experts_from_shared(
				v, n, shared, in_off, route_off, out_off, wire_f32);
			if (rc != 0)
				return rc;
		} else {
			skipped_visits_out++;
		}
		rc = primary.run_layer_split_moe_local(v, n);
		if (rc != 0)
			return rc;
		rc = primary.run_layer_split_moe_finish(
			v, n, shared, out_off, remote_active > 0u, wire_f32);
		if (rc != 0)
			return rc;
	}
	logits.assign(cfg.vocab_size, 0.0f);
	return primary.final_norm_and_lm_head(n, true, logits.data());
}

void test_cpu_expert_split_parity()
{
	const std::string p = tmp_path("expsplit");
	CHECK(!write_model(p, 41u).empty(), "write model");
	Loaded ref;
	const int lrc = load(p, ref, 3u);
	CHECK(lrc == 0, "load single-CPU ref");

	ScopedSharedBuf slab;
	CHECK(slab.init(64u * 1024u), "alloc shared slab");

	const uint32_t T = static_cast<uint32_t>(kSeq.size());
	std::vector<float> ref_logits;
	const uint32_t cuts[] = {0u, 4u, 9u, T};
	for (size_t i = 0u; i + 1u < 4u; i++)
		CHECK(step(*ref.be, kSeq, cuts[i], cuts[i + 1u], 0u, ref_logits) == 0, "ref chunked");

	/* Test 50/50 (4/4), 25/75 (2/6), and 75/25 (6/2) expert splits in FP32 and FP16 wire. */
	const uint32_t split_counts[] = {4u, 2u, 6u};
	for (uint32_t remote_n : split_counts) {
		for (bool wire_f32 : {true, false}) {
			auto prim = create_inkling2_cpu_backend();
			auto sec  = create_inkling2_cpu_backend();
			ExpertSlice pslice{};
			pslice.exp_start    = remote_n;
			pslice.exp_end      = kExperts;
			pslice.experts_only = false;
			ExpertSlice sslice{};
			sslice.exp_start    = 0u;
			sslice.exp_end      = remote_n;
			sslice.experts_only = true;

			CHECK(prim->load_model(*ref.store, ref.cfg, 0u, kLayers, true, true, pslice) == 0,
			      "load primary expert-split");
			CHECK(sec->load_model(*ref.store, ref.cfg, 0u, kLayers, false, false, sslice) == 0,
			      "load secondary experts_only");
			KvPoolConfig kv{};
			kv.max_seq_len = 64u;
			kv.max_slots   = 3u;
			CHECK(prim->alloc_state_paged(kv) == 0 && sec->alloc_state_paged(kv) == 0,
			      "alloc expert-split state");

			std::vector<float> got_logits;
			uint32_t active_v = 0u, skip_v = 0u;
			for (size_t i = 0u; i + 1u < 4u; i++) {
				CHECK(run_expert_split_step(*prim, *sec, ref.cfg, 0u, remote_n,
							    slab.buf(), kSeq, cuts[i], cuts[i + 1u],
							    0u, wire_f32, got_logits, active_v, skip_v) == 0,
				      "expert-split chunk");
			}
			const float diff = max_abs_diff(ref_logits, got_logits);
			const float tol  = wire_f32 ? 1e-5f : 5e-2f;
			if (diff > tol) {
				std::fprintf(stderr, "  expert-split remote=%u wire_f32=%d diff=%g\n",
					     remote_n, wire_f32 ? 1 : 0, diff);
			}
			CHECK(diff <= tol, "expert-split chunked prefill parity");
			CHECK(active_v > 0u, "remote experts executed");

			/* Also verify token-by-token decode on slot 1 + batched decode across slots 0 & 1. */
			std::vector<int32_t> other = {8, 30, 4, 19, 12};
			std::vector<float> ref_tok, split_tok;
			ref.be->reset_slot(1u);
			prim->reset_slot(1u);
			for (uint32_t t = 0u; t < 4u; t++) {
				CHECK(step(*ref.be, other, t, t + 1u, 1u, ref_tok) == 0, "ref slot1");
				CHECK(run_expert_split_step(*prim, *sec, ref.cfg, 0u, remote_n,
							    slab.buf(), other, t, t + 1u,
							    1u, wire_f32, split_tok, active_v, skip_v) == 0,
				      "split slot1");
			}
			const float tdiff = max_abs_diff(ref_tok, split_tok);
			if (tdiff > tol) {
				std::fprintf(stderr, "  expert-split tok remote=%u wire_f32=%d diff=%g\n",
					     remote_n, wire_f32 ? 1 : 0, tdiff);
			}
			CHECK(tdiff <= tol, "expert-split token decode parity");

			if (wire_f32 && remote_n == 4u) {
				auto ref_b_be = create_inkling2_cpu_backend();
				CHECK(ref_b_be->load_model(*ref.store, ref.cfg, 0u, kLayers, true, true) == 0 &&
				      ref_b_be->alloc_state_paged(kv) == 0, "fresh ref for expert batched");
				std::vector<float> tmp_s0, tmp_s1;
				for (size_t i = 0u; i + 1u < 4u; i++)
					CHECK(step(*ref_b_be, kSeq, cuts[i], cuts[i + 1u], 0u, tmp_s0) == 0,
					      "fresh ref s0");
				for (uint32_t t = 0u; t < 4u; t++)
					CHECK(step(*ref_b_be, other, t, t + 1u, 1u, tmp_s1) == 0,
					      "fresh ref s1");

				const int32_t pair[2] = {kSeq[0], other[4]};
				const BatchItem items[2] = {{0u, T}, {1u, 4u}};
				std::vector<float> ref_both(2u * kVocab), split_both(2u * kVocab);
				CHECK(ref_b_be->embed_tokens(pair, 2u) == 0 &&
				      ref_b_be->run_layer_range_batched(0u, kLayers, items, 2u) == 0 &&
				      ref_b_be->final_norm_and_lm_head(2u, false, ref_both.data()) == 0,
				      "ref batched decode");

				const uint32_t n_visits = ref.cfg.inkling2.n_visits(ref.cfg.n_layers);
				const size_t io_b      = 2u * kD * sizeof(float);
				const size_t out_off   = ((io_b + 63u) & ~size_t(63u));
				const size_t route_off = ((out_off + io_b + 63u) & ~size_t(63u));
				CHECK(prim->embed_tokens(pair, 2u) == 0, "split batched embed");
				for (uint32_t v = 0u; v < n_visits; v++) {
					uint32_t ra = 0u;
					CHECK(prim->run_layer_split_moe_begin_batched(
						      v, items, 2u, 0u, remote_n, slab.buf(),
						      0u, route_off, true, &ra) == 0,
					      "split batched begin");
					if (ra > 0u) {
						CHECK(sec->run_moe_experts_from_shared(
							      v, 2u, slab.buf(), 0u, route_off,
							      out_off, true) == 0,
						      "split batched remote");
					}
					CHECK(prim->run_layer_split_moe_local(v, 2u) == 0 &&
					      prim->run_layer_split_moe_finish(
						      v, 2u, slab.buf(), out_off, ra > 0u, true) == 0,
					      "split batched local+finish");
				}
				CHECK(prim->final_norm_and_lm_head(2u, false, split_both.data()) == 0,
				      "split batched head");
				CHECK(max_abs_diff(ref_both, split_both) <= 1e-5f,
				      "expert-split batched decode parity");
			}
		}
	}

	/* Explicit zero-remote-active expert-split fast path (skipped_visits_out > 0) + route_offset alignment */
	{
		auto prim = create_inkling2_cpu_backend();
		auto sec  = create_inkling2_cpu_backend();
		ExpertSlice pslice{};
		pslice.exp_start    = 1u;
		pslice.exp_end      = kExperts;
		pslice.experts_only = false;
		ExpertSlice sslice{};
		sslice.exp_start    = 0u;
		sslice.exp_end      = 1u;
		sslice.experts_only = true;
		KvPoolConfig kv{};
		kv.max_seq_len = 64u;
		kv.max_slots   = 2u;
		CHECK(prim->load_model(*ref.store, ref.cfg, 0u, kLayers, true, true, pslice) == 0 &&
		      sec->load_model(*ref.store, ref.cfg, 0u, kLayers, false, false, sslice) == 0 &&
		      prim->alloc_state_paged(kv) == 0 && sec->alloc_state_paged(kv) == 0,
		      "load 1/7 expert split for skip-path check");

		/* Misaligned route_offset rejected on both primary and secondary */
		uint32_t ra = 0u;
		CHECK(prim->embed_tokens(kSeq.data(), 1u) == 0, "embed for route_offset check");
		CHECK(prim->run_layer_split_moe_begin_slot(0u, 0u, 0u, 1u, 0u, 1u,
							   slab.buf(), 0u, 258u, true, &ra) == -EINVAL,
		      "misaligned route_offset rejected on begin_slot");
		CHECK(sec->run_moe_experts_from_shared(0u, 1u, slab.buf(), 0u, 258u, 512u, true) == -EINVAL,
		      "misaligned route_offset rejected on run_moe_experts_from_shared");

		auto ref_skip = create_inkling2_cpu_backend();
		CHECK(ref_skip->load_model(*ref.store, ref.cfg, 0u, kLayers, true, true) == 0 &&
		      ref_skip->alloc_state_paged(kv) == 0, "fresh ref for skip-path");
		uint32_t active_v = 0u, skip_v = 0u;
		std::vector<float> ref_l, got_l;
		for (uint32_t t = 0u; t < 4u; t++) {
			CHECK(step(*ref_skip, kSeq, t, t + 1u, 0u, ref_l) == 0, "ref skip-path tok");
			CHECK(run_expert_split_step(*prim, *sec, ref.cfg, 0u, 1u, slab.buf(),
						    kSeq, t, t + 1u, 0u, true, got_l,
						    active_v, skip_v) == 0,
			      "1/7 expert-split tok");
		}
		CHECK(skip_v > 0u, "zero-remote-active fast path exercised (skipped_visits_out > 0)");
		CHECK(max_abs_diff(ref_l, got_l) <= 1e-5f, "skip-path parity");
	}

	unlink(p.c_str());
	std::printf("  [PASS] CPU+CPU expert-split parity (50/50, 25/75, 75/25, skip-path; FP32 & FP16; batched)\n");
}

int run_layer_split_step(ComputeBackend &primary,
			 ComputeBackend &secondary,
			 const ModelConfig &cfg,
			 const std::vector<Inkling2VisitSegment> &segs,
			 macrdna_metal_buf_t *shared,
			 const std::vector<int32_t> &ids,
			 uint32_t from,
			 uint32_t to,
			 uint32_t slot,
			 bool wire_f32,
			 std::vector<float> &logits)
{
	const uint32_t n = to - from;
	int rc = primary.embed_tokens(ids.data() + from, n);
	if (rc != 0)
		return rc;
	for (size_t s = 0u; s < segs.size(); s++) {
		ComputeBackend &owner = (segs[s].owner_gpu == 0u) ? primary : secondary;
		if (s > 0u) {
			rc = owner.read_hidden_from_shared(shared, 0u, n, wire_f32);
			if (rc != 0)
				return rc;
		}
		rc = owner.run_layer_range_slot(segs[s].visit_start, segs[s].visit_end,
						slot, from, n);
		if (rc != 0)
			return rc;
		if (s + 1u < segs.size()) {
			rc = owner.write_hidden_to_shared(shared, 0u, n, wire_f32);
			if (rc != 0)
				return rc;
		}
	}
	logits.assign(cfg.vocab_size, 0.0f);
	return secondary.final_norm_and_lm_head(n, true, logits.data());
}

void test_cpu_layer_split_parity()
{
	const std::string p = tmp_path("lyrsplit");
	CHECK(!write_model(p, 53u).empty(), "write model");
	Loaded ref;
	CHECK(load(p, ref, 3u) == 0, "load single-CPU ref");

	ScopedSharedBuf slab;
	CHECK(slab.init(256u * 1024u), "alloc shared slab");

	const uint32_t T = static_cast<uint32_t>(kSeq.size());
	const uint32_t cuts[] = {0u, 3u, 8u, T};
	std::vector<float> ref_logits;
	for (size_t i = 0u; i + 1u < 4u; i++)
		CHECK(step(*ref.be, kSeq, cuts[i], cuts[i + 1u], 0u, ref_logits) == 0, "ref chunked");

	/* Split at loop_start (2), loop_end (4), and mid-core (loop_start + 1 = 3). */
	const uint32_t splits[] = {kLoopStart, kLoopEnd, kLoopStart + 1u};
	for (uint32_t split_layer : splits) {
		std::vector<Inkling2VisitSegment> segs;
		CHECK(inkling2_plan_layer_split_segments(ref.cfg, split_layer, segs) == 0, "plan");
		for (bool wire_f32 : {true, false}) {
			auto prim = create_inkling2_cpu_backend();
			auto sec  = create_inkling2_cpu_backend();
			CHECK(prim->load_model(*ref.store, ref.cfg, 0u, split_layer, true, false) == 0,
			      "load primary layer-split");
			CHECK(sec->load_model(*ref.store, ref.cfg, split_layer, kLayers, false, true) == 0,
			      "load secondary layer-split");
			KvPoolConfig kv{};
			kv.max_seq_len = 64u;
			kv.max_slots   = 3u;
			CHECK(prim->alloc_state_paged(kv) == 0 && sec->alloc_state_paged(kv) == 0,
			      "alloc layer-split state");

			std::vector<float> got_logits;
			for (size_t i = 0u; i + 1u < 4u; i++) {
				CHECK(run_layer_split_step(*prim, *sec, ref.cfg, segs, slab.buf(),
							   kSeq, cuts[i], cuts[i + 1u], 0u,
							   wire_f32, got_logits) == 0,
				      "layer-split chunk");
			}
			const float diff = max_abs_diff(ref_logits, got_logits);
			const float tol  = wire_f32 ? 1e-5f : 5e-3f;
			if (diff > tol) {
				std::fprintf(stderr, "  layer-split split=%u wire_f32=%d diff=%g\n",
					     split_layer, wire_f32 ? 1 : 0, diff);
			}
			CHECK(diff <= tol, "layer-split chunked prefill parity");

			/* Batched multi-slot decode across layer-split boundaries. */
			if (wire_f32) {
				auto ref_b_be = create_inkling2_cpu_backend();
				CHECK(ref_b_be->load_model(*ref.store, ref.cfg, 0u, kLayers, true, true) == 0 &&
				      ref_b_be->alloc_state_paged(kv) == 0, "fresh ref for batched");
				std::vector<float> tmp_s0;
				for (size_t i = 0u; i + 1u < 4u; i++)
					CHECK(step(*ref_b_be, kSeq, cuts[i], cuts[i + 1u], 0u, tmp_s0) == 0,
					      "fresh ref s0");

				std::vector<int32_t> other = {6, 15, 22};
				std::vector<float> ref_s1, lyr_s1;
				for (uint32_t t = 0u; t < 3u; t++) {
					CHECK(step(*ref_b_be, other, t, t + 1u, 1u, ref_s1) == 0, "ref s1");
					CHECK(run_layer_split_step(*prim, *sec, ref.cfg, segs, slab.buf(),
								   other, t, t + 1u, 1u, true, lyr_s1) == 0,
					      "layer-split s1");
				}
				CHECK(max_abs_diff(ref_s1, lyr_s1) <= 1e-5f, "layer-split slot1 parity");

				const int32_t pair[2] = {kSeq[1], other[0]};
				const BatchItem items[2] = {{0u, T}, {1u, 3u}};
				std::vector<float> ref_both(2u * kVocab), lyr_both(2u * kVocab);
				CHECK(ref_b_be->embed_tokens(pair, 2u) == 0 &&
				      ref_b_be->run_layer_range_batched(0u, kLayers, items, 2u) == 0 &&
				      ref_b_be->final_norm_and_lm_head(2u, false, ref_both.data()) == 0,
				      "ref batched");

				CHECK(prim->embed_tokens(pair, 2u) == 0, "lyr batched embed");
				for (size_t s = 0u; s < segs.size(); s++) {
					ComputeBackend &owner = (segs[s].owner_gpu == 0u) ? *prim : *sec;
					if (s > 0u)
						CHECK(owner.read_hidden_from_shared(slab.buf(), 0u, 2u, true) == 0,
						      "lyr batched read");
					CHECK(owner.run_layer_range_batched(segs[s].visit_start,
									    segs[s].visit_end,
									    items, 2u) == 0,
					      "lyr batched range");
					if (s + 1u < segs.size())
						CHECK(owner.write_hidden_to_shared(slab.buf(), 0u, 2u, true) == 0,
						      "lyr batched write");
				}
				CHECK(sec->final_norm_and_lm_head(2u, false, lyr_both.data()) == 0,
				      "lyr batched head");
				CHECK(max_abs_diff(ref_both, lyr_both) <= 1e-5f,
				      "layer-split batched parity");
			}
		}
	}

	/*
	 * Verify non-empty bank[0..n_bank) + bank_out + prelude_x round-trip across
	 * a mid-core split using block_size = 1 (core_blocks = 2 => n_bank = 1 > 0).
	 */
	const std::string pb = tmp_path("lyrsplit_bank");
	CHECK(!write_model_block_size(pb, 67u, 1u).empty(), "write block_size=1 model");
	Loaded ref_b;
	CHECK(load(pb, ref_b, 1u) == 0, "load block_size=1 ref");
	unlink(pb.c_str());
	CHECK(inkling2_bank_blocks(ref_b.cfg) == 1u, "n_bank == 1 for block_size=1 core");

	std::vector<float> ref_b_logits, got_b_logits;
	CHECK(step(*ref_b.be, kSeq, 0u, 5u, 0u, ref_b_logits) == 0, "ref bank prefill");
	CHECK(step(*ref_b.be, kSeq, 5u, 6u, 0u, ref_b_logits) == 0, "ref bank decode");

	std::vector<Inkling2VisitSegment> segs_b;
	CHECK(inkling2_plan_layer_split_segments(ref_b.cfg, kLoopStart + 1u, segs_b) == 0,
	      "plan bank mid-core");
	auto pb0 = create_inkling2_cpu_backend();
	auto pb1 = create_inkling2_cpu_backend();
	CHECK(pb0->load_model(*ref_b.store, ref_b.cfg, 0u, kLoopStart + 1u, true, false) == 0 &&
	      pb1->load_model(*ref_b.store, ref_b.cfg, kLoopStart + 1u, kLayers, false, true) == 0,
	      "load bank layer-split");
	KvPoolConfig kv1{};
	kv1.max_seq_len = 64u;
	kv1.max_slots   = 1u;
	CHECK(pb0->alloc_state_paged(kv1) == 0 && pb1->alloc_state_paged(kv1) == 0, "alloc bank state");
	CHECK(run_layer_split_step(*pb0, *pb1, ref_b.cfg, segs_b, slab.buf(),
				   kSeq, 0u, 5u, 0u, true, got_b_logits) == 0,
	      "bank mid-core prefill");
	CHECK(run_layer_split_step(*pb0, *pb1, ref_b.cfg, segs_b, slab.buf(),
				   kSeq, 5u, 6u, 0u, true, got_b_logits) == 0,
	      "bank mid-core decode");
	CHECK(max_abs_diff(ref_b_logits, got_b_logits) <= 1e-5f,
	      "mid-core non-empty bank[0..n_bank) + bank_out parity");

	/* Boundary header validation rejects misaligned offsets, truncated slabs, and malformed headers. */
	CHECK(pb0->write_hidden_to_shared(slab.buf(), 2u, 1u, true) == -EINVAL,
	      "misaligned byte_offset rejected on write_hidden_to_shared");
	CHECK(pb1->read_hidden_from_shared(slab.buf(), 2u, 1u, true) == -EINVAL,
	      "misaligned byte_offset rejected on read_hidden_from_shared");
	CHECK(pb1->read_hidden_from_shared(slab.buf(), 0u, 1u, false) == -EINVAL,
	      "mismatched wire_f32 rejected");

	struct macrdna_metal_buf_info sinfo{};
	CHECK(macrdna_metal_buf_get_info(slab.buf(), &sinfo) == 0 && sinfo.cpu_ptr != nullptr,
	      "slab info");
	Inkling2BoundaryHeader orig_hdr{};
	std::memcpy(&orig_hdr, sinfo.cpu_ptr, sizeof(orig_hdr));

	/* Truncated boundary slab (offset near end of buffer) rejected */
	const size_t near_end = slab.size() - sizeof(Inkling2BoundaryHeader);
	std::memcpy(static_cast<uint8_t *>(sinfo.cpu_ptr) + near_end, &orig_hdr, sizeof(orig_hdr));
	CHECK(pb1->read_hidden_from_shared(slab.buf(), near_end, 1u, true) == -EINVAL,
	      "truncated boundary slab payload rejected");
	CHECK(pb1->read_hidden_from_shared(slab.buf(), slab.size() - 16u, 1u, true) == -EINVAL,
	      "truncated boundary slab header rejected");

	/* Malformed nb / n_bank / has_prelude_x / has_bank / visit_idx / magic rejected */
	auto check_bad_hdr = [&](auto mutator, const char *msg) {
		Inkling2BoundaryHeader h = orig_hdr;
		mutator(h);
		std::memcpy(sinfo.cpu_ptr, &h, sizeof(h));
		CHECK(pb1->read_hidden_from_shared(slab.buf(), 0u, 1u, true) == -EINVAL, msg);
	};
	check_bad_hdr([](Inkling2BoundaryHeader &h) { h.magic = 0xDEADBEEFu; },
		      "corrupt boundary magic rejected");
	check_bad_hdr([](Inkling2BoundaryHeader &h) { h.nb = h.nb + 1u; },
		      "wrong nb for visit_idx rejected");
	check_bad_hdr([](Inkling2BoundaryHeader &h) { h.n_bank = 0u; },
		      "wrong n_bank when has_bank == 1 rejected");
	check_bad_hdr([](Inkling2BoundaryHeader &h) { h.has_prelude_x = 1u - h.has_prelude_x; },
		      "wrong has_prelude_x for visit_idx rejected");
	check_bad_hdr([](Inkling2BoundaryHeader &h) { h.has_bank = 0u; h.n_bank = 0u; },
		      "wrong has_bank for visit_idx rejected");
	check_bad_hdr([](Inkling2BoundaryHeader &h) { h.visit_idx = 999u; },
		      "out-of-range visit_idx rejected");
	std::memcpy(sinfo.cpu_ptr, &orig_hdr, sizeof(orig_hdr));

	/* final_norm_and_lm_head() bounds check after n_tokens < n_hidden_ */
	{
		auto be_sub = create_inkling2_cpu_backend();
		auto be_ref = create_inkling2_cpu_backend();
		CHECK(be_sub->load_model(*ref.store, ref.cfg, 0u, kLayers, true, true) == 0 &&
		      be_sub->alloc_state_paged(kv1) == 0 &&
		      be_ref->load_model(*ref.store, ref.cfg, 0u, kLayers, true, true) == 0 &&
		      be_ref->alloc_state_paged(kv1) == 0,
		      "load backends for n_tokens < n_hidden_ check");
		/* Embed 4 tokens, run layers on only 2 tokens */
		CHECK(be_sub->embed_tokens(kSeq.data(), 4u) == 0 &&
		      be_sub->run_layer_range_slot(0u, kLayers, 0u, 0u, 2u) == 0,
		      "run_layer_range_slot with n_tokens < embedded count");
		std::vector<float> big_logits(4u * kVocab, 0.0f);
		CHECK(be_sub->final_norm_and_lm_head(4u, false, big_logits.data()) == -EINVAL,
		      "final_norm_and_lm_head rejects stale n_tokens > ran count");
		std::vector<float> sub_logits(kVocab, 0.0f), ref2_logits(kVocab, 0.0f);
		CHECK(be_sub->final_norm_and_lm_head(2u, true, sub_logits.data()) == 0,
		      "final_norm_and_lm_head succeeds for ran token count");
		CHECK(step(*be_ref, kSeq, 0u, 2u, 0u, ref2_logits) == 0, "fresh 2-token ref");
		CHECK(max_abs_diff(sub_logits, ref2_logits) <= 1e-5f,
		      "n_tokens < embedded count matches fresh 2-token run");
	}

	unlink(p.c_str());
	std::printf("  [PASS] CPU+CPU layer-split parity (loop_start, loop_end, mid-core + n_bank>0)\n");
}

int run_batched_prompts(const EngineOptions &opts,
			const std::vector<std::vector<int32_t>> &prompts,
			uint32_t max_tokens,
			std::vector<RunStats> &out_stats,
			std::string *err_out)
{
	DualGpuEngine eng;
	int rc = eng.init(opts, err_out);
	if (rc != 0)
		return rc;

	const size_t n = prompts.size();
	out_stats.assign(n, RunStats{});
	std::vector<int> rcs(n, -1);
	std::vector<std::string> errs(n);
	size_t done_cnt = 0u;

	for (size_t i = 0u; i < n; i++) {
		BatchSubmitItem item{};
		item.req.prompt_ids = prompts[i];
		item.req.max_tokens = max_tokens;
		item.on_done = [&, i](int cb_rc, const RunStats &st, const std::string &cb_err) {
			rcs[i]       = cb_rc;
			out_stats[i] = st;
			errs[i]      = cb_err;
			done_cnt++;
		};
		rc = eng.submit_batch_request(std::move(item));
		if (rc != 0) {
			if (err_out)
				*err_out = "submit_batch_request failed";
			return rc;
		}
	}

	std::string step_err;
	while (done_cnt < n) {
		if (!eng.step_batch(&step_err, false) && done_cnt < n) {
			if (err_out)
				*err_out = step_err.empty() ? "batch stalled" : step_err;
			return -EIO;
		}
	}
	for (size_t i = 0u; i < n; i++) {
		if (rcs[i] != 0) {
			if (err_out)
				*err_out = errs[i];
			return rcs[i];
		}
	}
	return 0;
}

void test_inkling2_auto_split_resolver()
{
	const std::string p = tmp_path("autosplit");
	CHECK(!write_model(p, 19u).empty(), "write model");
	Loaded m;
	std::string err;
	CHECK(open_model_store(p, m.store, &err) == 0 &&
	      m.store->parse_model_config(m.cfg, &err) == 0, "open/parse model");
	unlink(p.c_str());

	auto solve_split = [&](const ModelConfig &cfg, const EngineOptions &opts) -> FitPlan {
		ModelFootprint fp;
		inspect_model_footprint_store(*m.store, cfg, opts.kv_type_k, opts.kv_type_v, fp,
		                              opts.state_format);
		FitRequest req;
		std::string req_err;
		if (build_engine_fit_request(opts, *m.store, cfg, req, &req_err) != 0)
			return FitPlan{};
		HardwareProfile hw;
		hw.hip_available = true;
		hw.hip_vram_total_bytes = 32ull * 1024ull * 1024ull * 1024ull;
		hw.hip_vram_free_bytes = hw.hip_vram_total_bytes;
		hw.metal_working_set_bytes = 512ull * 1024ull * 1024ull * 1024ull;
		hw.host_ram_bytes = 512ull * 1024ull * 1024ull * 1024ull;
		return plan_model_fit(fp, hw, req);
	};

	/* Symmetric CPU+CPU auto-split prefers clean loop boundary over mid-core layer 3. */
	{
		EngineOptions opts{};
		opts.mode        = ExecMode::LayerSplit;
		opts.first_gpu   = GpuChoice::Cpu;
		opts.second_gpu  = GpuChoice::Cpu;
		opts.split_layer = 0u;
		opts.context_len = 48u;
		const FitPlan p = solve_split(m.cfg, opts);
		CHECK(p.fits && (p.split_layer == kLoopStart || p.split_layer == kLoopEnd),
		      "symmetric auto-split picks loop_start or loop_end");
		std::vector<Inkling2VisitSegment> segs;
		CHECK(inkling2_plan_layer_split_segments(m.cfg, p.split_layer, segs) == 0 &&
		              segs.size() == 2u,
		      "symmetric auto-split produces 2 segments");
	}

	/* Asymmetric Hip+Metal / Metal+Hip prefers clean boundary when VRAM allows, and falls back under tight budget. */
	{
		ModelConfig big = m.cfg;
		big.n_layers            = 16u;
		big.d_model             = 4096u;
		big.n_heads             = 32u;
		big.n_kv_heads          = 8u;
		big.head_dim            = 128u;
		big.max_seq_len         = 65536u;
		big.inkling2.loop_start = 4u;
		big.inkling2.loop_end   = 12u;
		big.inkling2.swa_layers.assign(16u, 0u);

		EngineOptions fwd{};
		fwd.mode               = ExecMode::LayerSplit;
		fwd.first_gpu          = GpuChoice::Hip;
		fwd.second_gpu         = GpuChoice::Metal;
		fwd.split_layer        = 0u;
		fwd.context_len        = 64u;
		fwd.hip_vram_budget_gb = 28.0f;
		const FitPlan p_fwd = solve_split(big, fwd);
		CHECK(p_fwd.fits && (p_fwd.split_layer == 4u || p_fwd.split_layer == 12u),
		      "ample Hip+Metal picks clean loop boundary");

		EngineOptions rev = fwd;
		rev.first_gpu  = GpuChoice::Metal;
		rev.second_gpu = GpuChoice::Hip;
		const FitPlan p_rev = solve_split(big, rev);
		CHECK(p_rev.fits && p_rev.split_layer == 12u, "ample Metal+Hip picks loop_end");

		EngineOptions tight = fwd;
		tight.context_len = 8192u;
		tight.max_batch_size = 8u;
		tight.hip_vram_budget_gb = 1.0f;
		const FitPlan p_tight = solve_split(big, tight);
		CHECK(p_tight.fits && p_tight.split_layer > 0u &&
		              p_tight.split_layer < big.inkling2.loop_start,
		      "tight VRAM budget falls back below loop_start");
	}
	std::printf("  [PASS] inkling2_loop auto-split resolver (clean loop boundaries + tight-VRAM fallback)\n");
}

void test_engine_cpu_expert_split()
{
	const std::string p = tmp_path("eng_expsplit");
	CHECK(!write_model(p, 41u).empty(), "write model");
	const std::vector<int32_t> prompt(kSeq.begin(), kSeq.begin() + 9);

	EngineOptions ref_opts{};
	ref_opts.model_path         = p;
	ref_opts.mode               = ExecMode::SingleCpu;
	ref_opts.context_len        = 48u;
	ref_opts.prefill_chunk      = 5u;
	ref_opts.prefix_cache_slots = 0u;
	ref_opts.dump_logits        = true;

	DualGpuEngine ref_eng;
	std::string err;
	CHECK(ref_eng.init(ref_opts, &err) == 0, "single-cpu init");
	RunStats ref_st;
	CHECK(ref_eng.generate(prompt, 6u, ref_st, nullptr, &err) == 0, "single-cpu generate");
	CHECK(ref_st.generated_tokens == 6u, "single-cpu generated 6 tokens");

	struct Case {
		float ratio;
		bool  wire_f32;
	};
	const Case cases[] = {
		{0.0f, true},
		{0.5f, true},
		{0.5f, false},
	};
	RunStats ref_1tok;
	{
		DualGpuEngine r1;
		CHECK(r1.init(ref_opts, &err) == 0 && r1.generate(prompt, 1u, ref_1tok, nullptr, &err) == 0,
		      "single-cpu 1-token ref");
	}
	for (const Case &c : cases) {
		EngineOptions opts = ref_opts;
		opts.mode         = ExecMode::ExpertSplit;
		opts.first_gpu    = GpuChoice::Cpu;
		opts.second_gpu   = GpuChoice::Cpu;
		opts.expert_ratio = c.ratio;
		opts.wire_f32     = c.wire_f32;

		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == 0, "cpu+cpu expert-split init");
		RunStats st;
		CHECK(eng.generate(prompt, 6u, st, nullptr, &err) == 0, "cpu+cpu expert-split generate");
		CHECK(st.generated_tokens == 6u, "cpu+cpu expert-split generated 6 tokens");
		CHECK(st.expert_split_count > 0u, "expert_split_count > 0");
		CHECK(st.expert_split_active_layers > 0u, "expert_split_active_layers > 0");
		CHECK(st.handoff_count > 0u, "expert-split handoff_count > 0");
		if (c.wire_f32) {
			CHECK(st.generated_ids == ref_st.generated_ids,
			      "cpu+cpu expert-split FP32 greedy tokens match single-cpu");
			CHECK(max_abs_diff(st.last_logits, ref_st.last_logits) <= 1e-5f,
			      "cpu+cpu expert-split FP32 logits match single-cpu");
		} else {
			RunStats st1;
			DualGpuEngine eng1;
			CHECK(eng1.init(opts, &err) == 0 && eng1.generate(prompt, 1u, st1, nullptr, &err) == 0,
			      "cpu+cpu expert-split FP16 1-token generate");
			const float d16 = max_abs_diff(st1.last_logits, ref_1tok.last_logits);
			if (d16 > 5e-2f)
				std::fprintf(stderr, "  FP16 1-tok prefill diff=%g\n", d16);
			CHECK(d16 <= 5e-2f,
			      "cpu+cpu expert-split FP16 prefill logits match single-cpu");
		}
	}

	/* Batched multi-slot across 3 prompts of varying lengths */
	const std::vector<std::vector<int32_t>> prompts = {
		std::vector<int32_t>(kSeq.begin(), kSeq.begin() + 9),
		{8, 30, 4, 19, 12},
		{6, 15, 22},
	};
	EngineOptions bref = ref_opts;
	bref.prefill_chunk  = 4u;
	bref.max_batch_size = 3u;
	EngineOptions bes = bref;
	bes.mode         = ExecMode::ExpertSplit;
	bes.first_gpu    = GpuChoice::Cpu;
	bes.second_gpu   = GpuChoice::Cpu;
	bes.expert_ratio = 0.5f;
	bes.wire_f32     = true;

	std::vector<RunStats> ref_batch, es_batch;
	CHECK(run_batched_prompts(bref, prompts, 5u, ref_batch, &err) == 0, "single-cpu batched");
	CHECK(run_batched_prompts(bes, prompts, 5u, es_batch, &err) == 0, "expert-split batched");
	for (size_t i = 0u; i < prompts.size(); i++) {
		CHECK(es_batch[i].generated_ids == ref_batch[i].generated_ids,
		      "batched expert-split greedy tokens match single-cpu");
		CHECK(max_abs_diff(es_batch[i].last_logits, ref_batch[i].last_logits) <= 1e-5f,
		      "batched expert-split logits match single-cpu");
		CHECK(es_batch[i].expert_split_active_layers > 0u, "batched active layers > 0");
	}

	unlink(p.c_str());
	std::printf("  [PASS] CPU+CPU DualGpuEngine ExpertSplit (auto/0.5, f32/f16, chunked+decode, batched)\n");
}

void test_engine_cpu_layer_split()
{
	const std::string p = tmp_path("eng_lyrsplit");
	CHECK(!write_model(p, 43u).empty(), "write model");
	const std::vector<int32_t> prompt(kSeq.begin(), kSeq.begin() + 9);

	EngineOptions ref_opts{};
	ref_opts.model_path         = p;
	ref_opts.mode               = ExecMode::SingleCpu;
	ref_opts.context_len        = 48u;
	ref_opts.prefill_chunk      = 5u; /* 9-token prompt prefills as 5 + 4 */
	ref_opts.prefix_cache_slots = 0u;
	ref_opts.dump_logits        = true;

	DualGpuEngine ref_eng;
	std::string err;
	CHECK(ref_eng.init(ref_opts, &err) == 0, "single-cpu init");
	RunStats ref_st;
	CHECK(ref_eng.generate(prompt, 6u, ref_st, nullptr, &err) == 0, "single-cpu generate");
	CHECK(ref_st.generated_tokens == 6u, "single-cpu generated 6 tokens");

	struct Case {
		uint32_t split_layer;
		bool     wire_f32;
		uint64_t expected_handoffs; /* (2 prefill chunks + 5 decode steps) * (n_segs - 1) */
	};
	const Case cases[] = {
		{0u, true, 7u},
		{kLoopStart, true, 7u},
		{kLoopStart, false, 7u},
		{kLoopEnd, true, 7u},
		{kLoopStart + 1u, true, 35u},
		{kLoopStart + 1u, false, 35u},
	};
	for (const Case &c : cases) {
		EngineOptions opts = ref_opts;
		opts.mode        = ExecMode::LayerSplit;
		opts.first_gpu   = GpuChoice::Cpu;
		opts.second_gpu  = GpuChoice::Cpu;
		opts.split_layer = c.split_layer;
		opts.wire_f32    = c.wire_f32;

		DualGpuEngine eng;
		CHECK(eng.init(opts, &err) == 0, "cpu+cpu layer-split init");
		RunStats st;
		CHECK(eng.generate(prompt, 6u, st, nullptr, &err) == 0, "cpu+cpu layer-split generate");
		CHECK(st.generated_ids == ref_st.generated_ids,
		      "cpu+cpu layer-split greedy tokens match single-cpu");
		CHECK(st.handoff_count == c.expected_handoffs,
		      "cpu+cpu layer-split handoff_count matches segment schedule");
		if (c.wire_f32) {
			CHECK(max_abs_diff(st.last_logits, ref_st.last_logits) <= 1e-5f,
			      "cpu+cpu layer-split FP32 logits match single-cpu");
		}
	}

	/* Mid-core split with block_size = 1 (n_bank > 0 + prelude_x + bank_out across shared slab) */
	{
		const std::string pb = tmp_path("eng_lyr_bank");
		CHECK(!write_model_block_size(pb, 67u, 1u).empty(), "write block_size=1 model");
		EngineOptions oref = ref_opts;
		oref.model_path    = pb;
		oref.prefill_chunk = 4u;
		EngineOptions ols  = oref;
		ols.mode           = ExecMode::LayerSplit;
		ols.first_gpu      = GpuChoice::Cpu;
		ols.second_gpu     = GpuChoice::Cpu;
		ols.split_layer    = kLoopStart + 1u;
		ols.wire_f32       = true;

		DualGpuEngine e_ref, e_ls;
		CHECK(e_ref.init(oref, &err) == 0 && e_ls.init(ols, &err) == 0, "block_size=1 init");
		RunStats s_ref, s_ls;
		const std::vector<int32_t> p7(kSeq.begin(), kSeq.begin() + 7);
		CHECK(e_ref.generate(p7, 4u, s_ref, nullptr, &err) == 0 &&
		      e_ls.generate(p7, 4u, s_ls, nullptr, &err) == 0, "block_size=1 generate");
		unlink(pb.c_str());
		CHECK(s_ls.generated_ids == s_ref.generated_ids, "block_size=1 mid-core tokens match");
		CHECK(max_abs_diff(s_ls.last_logits, s_ref.last_logits) <= 1e-5f,
		      "block_size=1 mid-core logits match");
	}

	/* Batched multi-slot across 3 prompts for both loop_start and mid-core splits */
	const std::vector<std::vector<int32_t>> prompts = {
		std::vector<int32_t>(kSeq.begin(), kSeq.begin() + 9),
		{8, 30, 4, 19, 12},
		{6, 15, 22},
	};
	EngineOptions bref = ref_opts;
	bref.prefill_chunk  = 4u;
	bref.max_batch_size = 3u;
	std::vector<RunStats> ref_batch;
	CHECK(run_batched_prompts(bref, prompts, 5u, ref_batch, &err) == 0, "single-cpu batched");

	for (uint32_t split_l : {kLoopStart, kLoopStart + 1u}) {
		EngineOptions bls = bref;
		bls.mode        = ExecMode::LayerSplit;
		bls.first_gpu   = GpuChoice::Cpu;
		bls.second_gpu  = GpuChoice::Cpu;
		bls.split_layer = split_l;
		bls.wire_f32    = true;

		std::vector<RunStats> ls_batch;
		CHECK(run_batched_prompts(bls, prompts, 5u, ls_batch, &err) == 0, "layer-split batched");
		for (size_t i = 0u; i < prompts.size(); i++) {
			CHECK(ls_batch[i].generated_ids == ref_batch[i].generated_ids,
			      "batched layer-split greedy tokens match single-cpu");
			CHECK(max_abs_diff(ls_batch[i].last_logits, ref_batch[i].last_logits) <= 1e-5f,
			      "batched layer-split logits match single-cpu");
		}
	}

	unlink(p.c_str());
	std::printf("  [PASS] CPU+CPU DualGpuEngine LayerSplit (auto, loop_start/end, mid-core, n_bank>0, batched)\n");
}

/* ------------------------------------------------------------------------ */
/* Paged / quantized per-visit KV and copy-on-write prefix snapshots         */
/* ------------------------------------------------------------------------ */

constexpr uint32_t kHd32 = 32u; /* quantized KV caches need head_dim % 32 == 0 */

/* Deterministic token stream that never contains the EOS token (kVocab - 1). */
std::vector<int32_t> lcg_tokens(uint32_t n, uint32_t seed)
{
	std::vector<int32_t> out(n);
	uint32_t x = seed;
	for (uint32_t i = 0u; i < n; i++) {
		x = x * 1664525u + 1013904223u;
		out[i] = static_cast<int32_t>((x >> 16) % (kVocab - 1u));
	}
	return out;
}

KvPoolConfig kv_cfg(uint32_t slots,
		    KvCacheType k = KvCacheType::F16,
		    KvCacheType v = KvCacheType::F16,
		    uint32_t pool_tokens = 0u)
{
	KvPoolConfig kv{};
	kv.max_seq_len    = 64u;
	kv.max_slots      = slots;
	kv.kv_pool_tokens = pool_tokens;
	kv.kv_type_k      = k;
	kv.kv_type_v      = v;
	return kv;
}

int load_kv(const std::string &path, Loaded &m, const KvPoolConfig &kv)
{
	std::string err;
	int rc = open_model_store(path, m.store, &err);
	if (rc != 0)
		return rc;
	rc = m.store->parse_model_config(m.cfg, &err);
	if (rc != 0)
		return rc;
	m.be = create_inkling2_cpu_backend();
	rc = m.be->load_model(*m.store, m.cfg, 0u, m.cfg.n_layers, true, true);
	if (rc != 0)
		return rc;
	return m.be->alloc_state_paged(kv);
}

int32_t argmax_of(const std::vector<float> &v)
{
	return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

void test_paged_kv_geometry_and_snapshot_layout()
{
	const std::string p = tmp_path("kvgeo");
	CHECK(!write_model(p, 7u).empty(), "write model");
	Loaded m;
	std::string err;
	int rc = open_model_store(p, m.store, &err);
	unlink(p.c_str());
	CHECK(rc == 0 && m.store->parse_model_config(m.cfg, &err) == 0, "open + parse");
	const ModelConfig &cfg = m.cfg;
	const auto sched = inkling2_visit_schedule(cfg);

	/* A sliding visit rings over ceil(window / 16) + 1 blocks, never more than the context needs. */
	CHECK(inkling2_swa_ring_blocks(4u, 64u) == 2u, "window 4 -> 2 blocks");
	CHECK(inkling2_swa_ring_blocks(16u, 64u) == 2u, "window 16 -> 2 blocks");
	CHECK(inkling2_swa_ring_blocks(17u, 64u) == 3u, "window 17 -> 3 blocks");
	CHECK(inkling2_swa_ring_blocks(1024u, 64u) == 4u, "ring is capped by the context's blocks");
	CHECK(inkling2_swa_ring_blocks(4u, 16u) == 1u, "single-block context");

	Inkling2KvState kv;
	CHECK(kv.configure(cfg, sched, 0u, kLayers, kv_cfg(2u)) == 0, "configure F16");
	CHECK(kv.has_pool() && kv.pool().total_blocks() == 8u, "pool = max_slots * blocks_for(max_seq_len)");
	CHECK(kv.k_row_bytes() == kHd * 2u && kv.v_row_bytes() == kHd * 2u, "F16 row bytes");
	uint32_t n_ring = 0u, n_table = 0u;
	for (uint32_t v = 0u; v < sched.size(); v++) {
		const Inkling2VisitKv &g = kv.visit(v);
		CHECK(g.owned, "full stack: every visit is owned");
		if (is_swa_layer(sched[v].layer)) {
			CHECK(g.ring_blocks == 2u && g.phys_blocks == 2u * 2u, "sliding visit: ring per slot");
			n_ring++;
		} else {
			CHECK(g.ring_blocks == 0u && g.phys_blocks == kv.pool().total_blocks(),
			      "full visit: shared pool");
			n_table++;
		}
	}
	CHECK(n_ring == 5u && n_table == 5u, "5 sliding + 5 full visits");

	/* Snapshot layout: header + per-visit K | V | conv; sliding visits keep only their window. */
	const size_t conv = static_cast<size_t>(inkling2_conv_channels(cfg)) * (kConv - 1u) * sizeof(float);
	const size_t row_kv = static_cast<size_t>(kHkv) * (kHd * 2u) * 2u; /* K + V of one position */
	Inkling2SnapshotLayout lay;
	CHECK(inkling2_snapshot_layout(cfg, sched, 0u, kLayers, 21u, KvCacheType::F16, KvCacheType::F16, lay) == 0,
	      "layout");
	CHECK(lay.visits.size() == sched.size(), "one entry per owned visit");
	CHECK(lay.total_bytes == sizeof(StateSnapshotHeader) + 5u * (21u * row_kv + conv) +
					 5u * (kWindow * row_kv + conv),
	      "total bytes: full visits keep every row, sliding visits their window");
	size_t cursor = sizeof(StateSnapshotHeader);
	for (const auto &sv : lay.visits) {
		CHECK(sv.k_offset == cursor, "K follows the previous entry");
		CHECK(sv.v_offset == sv.k_offset + sv.n_rows * kHkv * kHd * 2u, "V follows K");
		CHECK(sv.conv_offset == sv.v_offset + sv.n_rows * kHkv * kHd * 2u, "conv follows V");
		cursor = sv.conv_offset + conv;
		if (sv.swa)
			CHECK(sv.n_rows == kWindow && sv.pos_start == 21u - kWindow, "window tail");
		else
			CHECK(sv.n_rows == 21u && sv.pos_start == 0u, "all rows");
	}
	CHECK(cursor == lay.total_bytes, "entries tile the payload");

	/* A short sequence stores fewer rows than the window; a partial stack owns only its visits. */
	CHECK(inkling2_snapshot_layout(cfg, sched, 0u, kLayers, 2u, KvCacheType::F16, KvCacheType::F16, lay) == 0,
	      "short layout");
	for (const auto &sv : lay.visits)
		CHECK(sv.n_rows == 2u && sv.pos_start == 0u, "short sequences keep every row");
	CHECK(inkling2_snapshot_layout(cfg, sched, 0u, 3u, 21u, KvCacheType::F16, KvCacheType::F16, lay) == 0,
	      "partial layout");
	CHECK(lay.visits.size() == 5u, "layers 0, 1 and three passes of layer 2");
	for (const auto &sv : lay.visits)
		CHECK(sched[sv.visit].layer < 3u, "owned visits only");
	CHECK(inkling2_snapshot_layout(cfg, sched, 0u, kLayers, 21u, KvCacheType::Q8_0, KvCacheType::F16, lay) ==
		      -EINVAL,
	      "Q8_0 rows need head_dim % 32 == 0");

	Inkling2KvState bad;
	CHECK(bad.configure(cfg, sched, 0u, kLayers, kv_cfg(2u, KvCacheType::Q4_0)) == -EINVAL,
	      "quantized KV on head_dim 16 is rejected");
	CHECK(!bad.configured(), "a rejected configure leaves nothing behind");

	/* A backend that owns only sliding visits has no pool and never reserves blocks. */
	Inkling2KvState swa_only;
	CHECK(swa_only.configure(cfg, sched, 0u, 1u, kv_cfg(2u)) == 0, "layer 0 alone");
	CHECK(!swa_only.has_pool(), "sliding layer 0 needs no pool");
	std::printf("  [PASS] paged per-visit KV geometry + snapshot layout\n");
}

void test_sliding_ring_wraps_over_paged_blocks()
{
	const std::string p = tmp_path("kvring");
	CHECK(!write_model(p, 11u).empty(), "write model");
	Loaded m;
	CHECK(load_kv(p, m, kv_cfg(1u)) == 0, "load");
	const std::vector<int32_t> ids = lcg_tokens(48u, 11u); /* the 32-row ring of a sliding visit wraps */
	Reference ref(*m.store);
	const auto want = ref.forward(ids);
	unlink(p.c_str());
	float worst = 0.0f;
	for (uint32_t t = 0u; t < ids.size(); t++) {
		std::vector<float> got;
		CHECK(step(*m.be, ids, t, t + 1u, 0u, got) == 0, "decode");
		worst = std::max(worst, max_abs_diff(got, want[t]));
	}
	CHECK(worst <= 2e-3f, "decode past the ring size matches the full-sequence reference");
	std::printf("  [PASS] sliding-window ring wraps over paged blocks (48 tokens, max diff %.2e)\n", worst);
}

/*
 * Quantized caches against the F16 cache. The synthetic network is chaotic (random weights, ten attention
 * visits, discrete expert selection), so one seed's worst-case logit gap reflects the model's conditioning
 * rather than the codec. These checks therefore use dense routing (top_k == experts, no expert flips), judge
 * the relative RMS logit error over several seeds, and require it to order with the cache precision.
 */
struct QuantCase {
	const char *name;
	KvCacheType k, v;
	double      max_rel; /* ceiling on the relative RMS logit error vs the F16 cache */
	double      min_agree; /* floor on the greedy-token agreement fraction */
};

void test_quantized_kv_tracks_f16()
{
	const QuantCase cases[] = {
		{"k=q8_0 v=f16", KvCacheType::Q8_0, KvCacheType::F16, 0.08, 0.90},
		{"k=f16 v=q8_0", KvCacheType::F16, KvCacheType::Q8_0, 0.08, 0.90},
		{"q8_0", KvCacheType::Q8_0, KvCacheType::Q8_0, 0.08, 0.90},
		{"k=q8_0 v=q4_0", KvCacheType::Q8_0, KvCacheType::Q4_0, 0.65, 0.40},
		{"q4_0", KvCacheType::Q4_0, KvCacheType::Q4_0, 0.65, 0.40},
		{"bf16", KvCacheType::BF16, KvCacheType::BF16, 0.05, 0.95},
		{"f8_e4m3", KvCacheType::F8_E4M3, KvCacheType::F8_E4M3, 0.25, 0.70},
		{"tq4", KvCacheType::TQ4, KvCacheType::TQ4, 0.55, 0.45},
		{"tq3", KvCacheType::TQ3, KvCacheType::TQ3, 0.85, 0.25},
		{"k=q8_0 v=tq4", KvCacheType::Q8_0, KvCacheType::TQ4, 0.45, 0.55},
	};
	constexpr size_t kCases = sizeof(cases) / sizeof(cases[0]);
	constexpr uint32_t kSeedCount = 6u, kTokens = 13u;
	const std::vector<int32_t> ids = lcg_tokens(kTokens, 5u);

	double err2[kCases] = {}, ref2 = 0.0;
	uint32_t agree[kCases] = {};
	for (uint32_t seed = 1u; seed <= kSeedCount; seed++) {
		const std::string p = tmp_path("qkv");
		CHECK(!write_model(p, seed, false, kPasses, false, 1e-6f, kHd32, kExperts).empty(), "write model");
		Loaded ref;
		CHECK(load_kv(p, ref, kv_cfg(1u)) == 0, "load F16 reference");
		std::vector<std::vector<float>> want(ids.size());
		for (uint32_t t = 0u; t < ids.size(); t++) {
			CHECK(step(*ref.be, ids, t, t + 1u, 0u, want[t]) == 0, "F16 decode");
			for (float x : want[t])
				ref2 += static_cast<double>(x) * x;
		}
		for (size_t ci = 0u; ci < kCases; ci++) {
			const QuantCase &c = cases[ci];
			Loaded q;
			CHECK(load_kv(p, q, kv_cfg(1u, c.k, c.v)) == 0, c.name);
			std::vector<float> got;
			for (uint32_t t = 0u; t < ids.size(); t++) {
				CHECK(step(*q.be, ids, t, t + 1u, 0u, got) == 0, "quantized decode");
				for (size_t i = 0u; i < got.size(); i++) {
					const double d = static_cast<double>(got[i]) - want[t][i];
					err2[ci] += d * d;
				}
				agree[ci] += argmax_of(got) == argmax_of(want[t]) ? 1u : 0u;
			}

			/* Prefill chunks read every key back from the cache, so chunking never changes the result. */
			Loaded chunked;
			CHECK(load_kv(p, chunked, kv_cfg(1u, c.k, c.v)) == 0, "load chunked");
			const uint32_t cuts[] = {0u, 4u, 9u, kTokens};
			std::vector<float> last;
			for (size_t i = 0u; i + 1u < sizeof(cuts) / sizeof(cuts[0]); i++)
				CHECK(step(*chunked.be, ids, cuts[i], cuts[i + 1u], 0u, last) == 0, "chunked prefill");
			CHECK(max_abs_diff(last, got) <= 1e-4f, "chunked prefill == token-by-token on a quantized cache");
		}
		unlink(p.c_str());
	}

	double rel[kCases];
	for (size_t ci = 0u; ci < kCases; ci++) {
		rel[ci] = std::sqrt(err2[ci] / ref2);
		const double frac = static_cast<double>(agree[ci]) / (kSeedCount * kTokens);
		std::printf("    %-14s rel RMS %.4f greedy agreement %.2f\n", cases[ci].name, rel[ci], frac);
		CHECK(rel[ci] > 0.0, "the cache really is quantized");
		CHECK(rel[ci] <= cases[ci].max_rel, cases[ci].name);
		CHECK(frac >= cases[ci].min_agree, cases[ci].name);
	}
	CHECK(rel[2] * 4.0 < rel[4], "Q8_0 is far more precise than Q4_0");
	std::printf("  [PASS] Q8_0 / Q4_0 / mixed K,V caches track the F16 cache\n");
}

void test_cow_blocks_and_state_snapshots()
{
	const std::string p = tmp_path("cow");
	CHECK(!write_model(p, 53u, false, kPasses, false, 1e-6f, kHd32).empty(), "write model");
	const std::vector<int32_t> ids = lcg_tokens(48u, 9u);
	const KvCacheType kts[] = {KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0};

	for (KvCacheType kt : kts) {
		Loaded m;
		CHECK(load_kv(p, m, kv_cfg(2u, kt, kt)) == 0, "load");
		ComputeBackend &be = *m.be;
		CHECK(be.kv_pool_stats().total_blocks == 8u, "pool = 2 slots * 4 blocks");

		/* Slot 0: 40 tokens in one chunk; sealing publishes the two full blocks. */
		std::vector<float> l0;
		CHECK(step(be, ids, 0u, 40u, 0u, l0) == 0, "slot 0 prefill");
		CHECK(be.commit_full_kv_blocks(0u, ids.data(), 0u, 40u) == 0, "seal blocks");
		KvPoolStats ps = be.kv_pool_stats();
		CHECK(ps.used_blocks == 3u && ps.shared_block_hits == 0u, "3 blocks held, nothing shared yet");

		StateSnapshot snap;
		CHECK(be.capture_state_snapshot_slot(0u, 40u, 0u, snap) == 0, "capture");
		CHECK(snap.seq_len == 40u && !snap.empty(), "snapshot");
		StateSnapshotHeader hdr{};
		std::memcpy(&hdr, snap.payload.data(), sizeof(hdr));
		CHECK(hdr.magic == kSnapMagicCpu && hdr.seq_len == 40u &&
			      hdr.kv_type_k == static_cast<uint32_t>(kt) && hdr.kv_type_v == static_cast<uint32_t>(kt),
		      "snapshot header names the backend, length and KV types");

		/* Slot 1 shares the two sealed blocks and copies only the tail block. */
		uint32_t matched = 0u;
		CHECK(be.match_and_pin_prefix_blocks(1u, ids.data(), 40u, matched) == 0 && matched == 32u,
		      "two full blocks match");
		ps = be.kv_pool_stats();
		CHECK(ps.shared_block_hits == 2u, "two shared-block hits");
		CHECK(be.restore_state_snapshot_slot(1u, snap, 40u, matched >> kKvBlockShift) == 0, "restore");
		ps = be.kv_pool_stats();
		CHECK(ps.used_blocks == 4u, "shared blocks are not copied: one private tail block");

		/* Shared (immutable) blocks are never written. */
		const int32_t tok0 = ids[16];
		CHECK(be.embed_tokens(&tok0, 1u) == 0, "embed");
		CHECK(be.run_layer_range_slot(0u, kLayers, 1u, 16u, 1u) == -EINVAL, "write into a shared block is rejected");

		/* Both slots continue identically: bit-for-bit the same state. */
		std::vector<float> a, b;
		for (uint32_t t = 40u; t < 46u; t++) {
			CHECK(step(be, ids, t, t + 1u, 0u, a) == 0 && step(be, ids, t, t + 1u, 1u, b) == 0, "continue");
			CHECK(max_abs_diff(a, b) <= 1e-6f, "restored slot continues like the original");
		}

		/* Releasing both slots leaves the sealed blocks warm and nothing in use. */
		be.reset_slot(0u);
		be.reset_slot(1u);
		ps = be.kv_pool_stats();
		CHECK(ps.used_blocks == 0u && ps.warm_blocks == 2u, "slot release: used == 0, sealed blocks warm");

		/* Cold restore (nothing pinned) copies every row. */
		CHECK(be.restore_state_snapshot_slot(1u, snap, 40u, 0u) == 0, "cold restore");
		CHECK(step(be, ids, 40u, 41u, 1u, b) == 0, "continue after the cold restore");
		Loaded cold;
		CHECK(load_kv(p, cold, kv_cfg(1u, kt, kt)) == 0, "reference");
		std::vector<float> r;
		CHECK(step(*cold.be, ids, 0u, 41u, 0u, r) == 0, "full recompute");
		CHECK(max_abs_diff(b, r) <= 1e-5f, "cold-restored slot == full recompute");
		be.reset_slot(1u);
		CHECK(be.kv_pool_stats().used_blocks == 0u, "clean");

		/* Malformed snapshots are rejected before anything is modified. */
		StateSnapshot bad = snap;
		bad.payload[0] ^= 0x5Au;
		CHECK(be.restore_state_snapshot_slot(1u, bad, 40u, 0u) == -EINVAL, "wrong magic");
		bad = snap;
		bad.payload.pop_back();
		CHECK(be.restore_state_snapshot_slot(1u, bad, 40u, 0u) == -EINVAL, "truncated payload");
		CHECK(be.restore_state_snapshot_slot(1u, snap, 32u, 0u) == -EINVAL,
		      "recurrent state only restores at the captured length");
		CHECK(be.restore_state_snapshot_slot(1u, snap, 40u, 3u) == -EINVAL, "skip beyond the slot's blocks");
		CHECK(be.kv_pool_stats().used_blocks == 0u, "rejections allocate nothing");
		CHECK(be.capture_state_snapshot_slot(1u, 8u, 0u, snap) == -EINVAL, "capture of an empty slot");
	}

	/* Pool exhaustion is reported without modifying the pool. */
	{
		Loaded m;
		CHECK(load_kv(p, m, kv_cfg(2u, KvCacheType::F16, KvCacheType::F16, 48u)) == 0, "3-block pool");
		std::vector<float> l;
		CHECK(step(*m.be, ids, 0u, 40u, 0u, l) == 0, "slot 0 takes every block");
		StateSnapshot snap;
		CHECK(m.be->capture_state_snapshot_slot(0u, 40u, 0u, snap) == 0, "capture");
		const KvPoolStats before = m.be->kv_pool_stats();
		CHECK(m.be->restore_state_snapshot_slot(1u, snap, 40u, 0u) == -ENOSPC, "no block left");
		const KvPoolStats after = m.be->kv_pool_stats();
		CHECK(after.used_blocks == before.used_blocks && after.free_blocks == before.free_blocks &&
			      after.warm_blocks == before.warm_blocks,
		      "-ENOSPC leaves the pool untouched");
		BatchItem need{1u, 0u};
		CHECK(!m.be->can_reserve_batch_kv_blocks(&need, 1u), "reservation preflight agrees");
		CHECK(m.be->reserve_batch_kv_blocks(&need, 1u) == -ENOSPC, "reservation reports -ENOSPC");
	}
	unlink(p.c_str());
	std::printf("  [PASS] CoW block sharing + state snapshots (F16 / Q8_0 / Q4_0, cold + shared restore, rejections)\n");
}

void test_engine_prefix_cache_hit()
{
	struct Case {
		const char *name;
		uint32_t    head_dim;
		KvCacheType k, v;
	};
	const Case cases[] = {
		{"f16", kHd, KvCacheType::F16, KvCacheType::F16},
		{"k=q8_0 v=q4_0", kHd32, KvCacheType::Q8_0, KvCacheType::Q4_0},
	};
	for (const Case &c : cases) {
		const std::string p = tmp_path("eng_pfx");
		CHECK(!write_model(p, 71u, false, kPasses, false, 1e-6f, c.head_dim).empty(), "write model");
		EngineOptions opts{};
		opts.model_path         = p;
		opts.mode               = ExecMode::SingleCpu;
		opts.context_len        = 64u;
		opts.prefill_chunk      = 7u;
		opts.dump_logits        = true;
		opts.prefix_cache_slots = 4u;
		opts.kv_type_k          = c.k;
		opts.kv_type_v          = c.v;
		DualGpuEngine eng;
		std::string err;
		const int rc = eng.init(opts, &err);
		if (rc != 0)
			std::fprintf(stderr, "  init: %s\n", err.c_str());
		CHECK(rc == 0, "init");

		/* Turn 1: 20 prompt tokens, 3 generated; the finished request leaves a snapshot at 22 tokens. */
		std::vector<int32_t> prompt = lcg_tokens(20u, 3u);
		RunStats t1;
		CHECK(eng.generate(prompt, 3u, t1, nullptr, &err) == 0 && t1.generated_ids.size() == 3u, "turn 1");
		CHECK(!t1.prefix_cache_hit && t1.cached_prompt_tokens == 0u, "cold prefill");
		CHECK(eng.prefix_cache_stats().entries >= 1u, "turn 1 left a snapshot behind");
		CHECK(eng.kv_pool_stats().pool.used_blocks == 0u, "slot released after turn 1");

		/* Turn 2 extends turn 1 (prompt + its first two generated tokens) with new text. */
		std::vector<int32_t> prompt2 = prompt;
		prompt2.push_back(t1.generated_ids[0]);
		prompt2.push_back(t1.generated_ids[1]);
		const std::vector<int32_t> tail = lcg_tokens(6u, 99u);
		prompt2.insert(prompt2.end(), tail.begin(), tail.end());
		RunStats t2;
		CHECK(eng.generate(prompt2, 3u, t2, nullptr, &err) == 0, "turn 2");
		CHECK(t2.prefix_cache_hit && t2.cached_prompt_tokens == 22u, "turn 2 reuses the 22-token prefix");
		CHECK(t2.prefill_tokens_computed == prompt2.size() - 22u, "only the new tokens are computed");
		const KvPoolStats pool = eng.kv_pool_stats().pool;
		CHECK(pool.shared_block_hits > 0u, "the sealed 16-token block was shared copy-on-write");
		CHECK(pool.used_blocks == 0u, "slot released after turn 2");

		/* Uncached full-prompt reference. */
		eng.clear_prefix_cache();
		RunStats full;
		CHECK(eng.generate(prompt2, 3u, full, nullptr, &err) == 0, "uncached turn 2");
		CHECK(!full.prefix_cache_hit && full.cached_prompt_tokens == 0u, "no hit after clear");
		CHECK(full.generated_ids == t2.generated_ids, "same tokens");
		CHECK(max_abs_diff(full.last_logits, t2.last_logits) <= 1e-5f,
		      "prefix-cache hit == uncached logits");
		CHECK(eng.kv_pool_stats().pool.used_blocks == 0u, "clean teardown");
		unlink(p.c_str());
		std::printf("  [PASS] DualGpuEngine prefix-cache hit == uncached logits (%s)\n", c.name);
	}

	/* Quantized KV on head_dim 16 is refused by the engine with a clear error. */
	{
		const std::string p = tmp_path("eng_pfx_bad");
		CHECK(!write_model(p, 71u).empty(), "write model");
		EngineOptions opts{};
		opts.model_path = p;
		opts.mode       = ExecMode::SingleCpu;
		opts.context_len = 32u;
		opts.kv_type_k  = KvCacheType::Q8_0;
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(opts, &err) == -EINVAL && err.find("head_dim") != std::string::npos,
		      "q8_0 needs head_dim % 32 == 0");
		unlink(p.c_str());
	}
}

/*
 * Geometry arithmetic never wraps: a request or a model whose block counts or snapshot offsets overflow their
 * integer type is rejected, never turned into a smaller allocation or a garbled layout than it needs.
 */
void test_kv_ring_block_overflow_guard()
{
	const std::string p = tmp_path("kvring_ovf");
	CHECK(!write_model(p, 7u).empty(), "write model");
	Loaded m;
	std::string err;
	int rc = open_model_store(p, m.store, &err);
	unlink(p.c_str());
	CHECK(rc == 0 && m.store->parse_model_config(m.cfg, &err) == 0, "open + parse");
	const auto sched = inkling2_visit_schedule(m.cfg);

	/*
	 * 16 slots over a sliding window and a context of 2^32 - 1 tokens: every slot rings over 2^28 blocks and
	 * 16 * 2^28 wraps 32 bits to zero. Layer 0 alone is a sliding layer, so no block pool is sized (and nothing
	 * allocated) before the ring product is formed.
	 */
	ModelConfig wide = m.cfg;
	wide.inkling2.sliding_window = 0xFFFFFFFFu;
	KvPoolConfig huge = kv_cfg(16u);
	huge.max_seq_len  = 0xFFFFFFFFu;
	Inkling2KvState kv;
	CHECK(kv.configure(wide, sched, 0u, 1u, huge) == -EINVAL, "16 slots * 2^28 ring blocks wrap 32 bits");
	CHECK(!kv.configured(), "a rejected configure leaves nothing behind");

	huge.max_slots = 15u; /* 15 * 2^28 is the largest ring product that still fits 32 bits */
	CHECK(kv.configure(wide, sched, 0u, 1u, huge) == 0, "the largest ring that fits is accepted");
	CHECK(kv.visit(0u).ring_blocks == (1u << 28) && kv.visit(0u).phys_blocks == 15u * (1u << 28),
	      "ring geometry at the limit");
	std::printf("  [PASS] KV geometry: slots * ring blocks overflow is rejected, the largest fitting ring is accepted\n");
}

void test_snapshot_layout_overflow_guard()
{
	const std::string p = tmp_path("snap_ovf");
	CHECK(!write_model(p, 7u).empty(), "write model");
	Loaded m;
	std::string err;
	int rc = open_model_store(p, m.store, &err);
	unlink(p.c_str());
	CHECK(rc == 0 && m.store->parse_model_config(m.cfg, &err) == 0, "open + parse");
	const auto sched = inkling2_visit_schedule(m.cfg);

	/*
	 * KV rows of 2^31 bytes (2^14 heads x 2^16 dims, F16) over 2^32 - 1 tokens make one entry span about 2^64
	 * bytes: the running offset wraps 64 bits to a small number the 2^63 size limit would accept.
	 */
	ModelConfig fat = m.cfg;
	fat.n_kv_heads  = 1u << 14;
	fat.head_dim    = 1u << 16;
	Inkling2SnapshotLayout lay;
	CHECK(inkling2_snapshot_layout(fat, sched, 0u, kLayers, 0xFFFFFFFFu, KvCacheType::F16, KvCacheType::F16,
				       lay) == -EINVAL,
	      "full entries of 2^32 - 1 rows wrap the offsets");
	CHECK(lay.visits.empty() && lay.total_bytes == 0u, "a rejected layout is empty");
	fat.inkling2.sliding_window = 0xFFFFFFFFu; /* sliding entries as large as full ones: the very first entry wraps */
	CHECK(inkling2_snapshot_layout(fat, sched, 0u, kLayers, 0xFFFFFFFFu, KvCacheType::F16, KvCacheType::F16,
				       lay) == -EINVAL,
	      "sliding entries of 2^32 - 1 rows wrap the offsets too");
	CHECK(lay.visits.empty() && lay.total_bytes == 0u, "a rejected layout is empty");

	/* Large but representable layouts keep exact offsets, well above 2^32. */
	fat.inkling2.sliding_window = kWindow;
	const uint32_t rows = 1u << 20;
	CHECK(inkling2_snapshot_layout(fat, sched, 0u, kLayers, rows, KvCacheType::F16, KvCacheType::F16, lay) == 0,
	      "a 2^20-row layout of 2^31-byte rows fits");
	const uint64_t row_bytes = 1ull << 31; /* K or V of one position */
	const uint64_t conv      = static_cast<uint64_t>(inkling2_conv_channels(fat)) * (kConv - 1u) * sizeof(float);
	CHECK(lay.conv_bytes == conv, "conv bytes of one visit");
	uint64_t cursor = sizeof(StateSnapshotHeader);
	for (const auto &sv : lay.visits) {
		const uint64_t n = is_swa_layer(sched[sv.visit].layer) ? kWindow : rows;
		CHECK(sv.n_rows == n, "rows per entry");
		CHECK(sv.k_offset == cursor && sv.v_offset == cursor + n * row_bytes &&
			      sv.conv_offset == cursor + 2u * n * row_bytes,
		      "offsets chain exactly past 2^32");
		cursor += 2u * n * row_bytes + conv;
	}
	CHECK(lay.total_bytes == cursor && cursor > (1ull << 32), "entries tile the payload");
	std::printf("  [PASS] snapshot layout: offset wraparound is rejected, huge exact layouts keep exact offsets\n");
}

} /* namespace */

int main()
{
	std::printf("=== test_engine_inkling2 ===\n");
	test_config_and_schedule();
	test_layer_split_segments_and_boundary_bytes();
	test_cpu_vs_reference();
	test_chunked_prefill_and_slots();
	test_cpu_expert_split_parity();
	test_cpu_layer_split_parity();
	test_rejections();
	test_engine_single_cpu_generate();
	test_inkling2_auto_split_resolver();
	test_engine_cpu_expert_split();
	test_engine_cpu_layer_split();
	test_paged_kv_geometry_and_snapshot_layout();
	test_sliding_ring_wraps_over_paged_blocks();
	test_quantized_kv_tracks_f16();
	test_cow_blocks_and_state_snapshots();
	test_engine_prefix_cache_hit();
	test_kv_ring_block_overflow_guard();
	test_snapshot_layout_overflow_guard();
	if (g_fails) {
		std::printf("test_engine_inkling2: %d FAILED\n", g_fails);
		return 1;
	}
	std::printf("=== ALL test_engine_inkling2 PASSED ===\n");
	return 0;
}
