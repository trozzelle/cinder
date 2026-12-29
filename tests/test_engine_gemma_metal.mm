/*
 * Cinder: tests/test_engine_gemma_metal.mm
 *
 * MetalBackend vs CpuRefBackend parity for Gemma 1 / 2 / 3 text models:
 *   - Gemma 1: 2-norm block, sqrt(d_model) embedding scale, tanh-GeGLU, tied lm_head
 *   - Gemma 2: 4-norm block, query_pre_attn_scalar score scale, attention + final logit softcap,
 *     1:1 sliding-window attention; FlashAttention prefill (head_dim 64 / 128 / 256), Split-K decode,
 *     4-slot batched decode past 3 * W + 19 tokens, extract_last_hidden (pre-softcap)
 *   - Gemma 3: 4-norm block, QK-norm, 5:1 SWA/full, dual local/global RoPE with Linear scaling,
 *     across GGUF (F16 / Q8_0 / Q4_K) and HF safetensors (F32 / MLX 4-bit / FP8), all 7 KV formats,
 *     and DualGpuEngine LayerSplit (Metal + CPU) greedy token parity.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend.h"
#include "json.h"
#include "kv_block_pool.h"
#include "model_config.h"
#include "model_store.h"
#include "scheduler.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;
namespace fs = std::filesystem;

namespace
{

int g_fails = 0;
double g_worst = 0.0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,             \
			             std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

/* ------------------------------------------------------------------------ */
/* Encoding helpers                                                         */
/* ------------------------------------------------------------------------ */

uint16_t f32_to_f16(float f)
{
	uint32_t u = 0;
	std::memcpy(&u, &f, 4);
	const uint32_t sign = (u >> 16) & 0x8000u;
	const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
	const uint32_t mant = (u >> 13) & 0x03FFu;
	if (exp <= 0)
		return static_cast<uint16_t>(sign);
	if (exp >= 31)
		return static_cast<uint16_t>(sign | 0x7C00u);
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

class Lcg
{
public:
	explicit Lcg(uint32_t seed) : s_(seed) {}
	float next(float scale)
	{
		s_ = s_ * 1664525u + 1013904223u;
		const float u = static_cast<float>((s_ >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
		return u * scale;
	}
	uint32_t bits()
	{
		s_ = s_ * 1664525u + 1013904223u;
		return s_ >> 8;
	}

private:
	uint32_t s_;
};

/* ------------------------------------------------------------------------ */
/* Synthetic Gemma weights                                                  */
/* ------------------------------------------------------------------------ */

struct GemmaLayerW {
	std::vector<float> attn_norm, attn_post_norm, ffn_norm, ffn_post_norm, q_norm, k_norm;
	std::vector<float> wq, wk, wv, wo, wgate, wup, wdown; /* row-major [out, in] */
};

struct GemmaW {
	std::vector<float> embd; /* [vocab, d] */
	std::vector<float> out_norm;
	std::vector<GemmaLayerW> layers;
};

GemmaW make_weights(const ModelConfig &cfg, uint32_t seed)
{
	Lcg rng(seed);
	auto mat = [&](size_t n, float scale) {
		std::vector<float> v(n);
		for (float &x : v)
			x = rng.next(scale);
		return v;
	};
	auto norm = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = 1.0f + rng.next(0.15f); /* effective weight */
		return v;
	};
	const size_t d = cfg.d_model, ff = cfg.d_ff;
	const size_t qd = static_cast<size_t>(cfg.n_heads) * cfg.head_dim;
	const size_t kvd = static_cast<size_t>(cfg.n_kv_heads) * cfg.head_dim;
	GemmaW w;
	w.embd = mat(static_cast<size_t>(cfg.vocab_size) * d, 0.15f);
	w.out_norm = norm(d);
	w.layers.resize(cfg.n_layers);
	for (GemmaLayerW &l : w.layers) {
		l.attn_norm = norm(d);
		l.ffn_norm = norm(d);
		if (cfg.has_post_norms) {
			l.attn_post_norm = norm(d);
			l.ffn_post_norm = norm(d);
		}
		if (cfg.has_qk_norm) {
			l.q_norm = norm(cfg.head_dim);
			l.k_norm = norm(cfg.head_dim);
		}
		l.wq = mat(qd * d, 0.12f);
		l.wk = mat(kvd * d, 0.12f);
		l.wv = mat(kvd * d, 0.12f);
		l.wo = mat(d * qd, 0.12f);
		l.wgate = mat(ff * d, 0.10f);
		l.wup = mat(ff * d, 0.10f);
		l.wdown = mat(d * ff, 0.10f);
	}
	return w;
}

/* In-memory F32 store with GGUF canonical tensor names. */
class MemStore : public ModelStore
{
public:
	MemStore(const ModelConfig &cfg, const GemmaW &w) : cfg_(cfg)
	{
		const uint64_t d = cfg.d_model, ff = cfg.d_ff;
		const uint64_t qd = static_cast<uint64_t>(cfg.n_heads) * cfg.head_dim;
		const uint64_t kvd = static_cast<uint64_t>(cfg.n_kv_heads) * cfg.head_dim;
		add("token_embd.weight", {d, cfg.vocab_size}, w.embd);
		add("output_norm.weight", {d}, w.out_norm);
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			const GemmaLayerW &lw = w.layers[l];
			add(p + "attn_norm.weight", {d}, lw.attn_norm);
			add(p + "ffn_norm.weight", {d}, lw.ffn_norm);
			if (cfg.has_post_norms) {
				add(p + "attn_post_norm.weight", {d}, lw.attn_post_norm);
				add(p + "ffn_post_norm.weight", {d}, lw.ffn_post_norm);
			}
			if (cfg.has_qk_norm) {
				add(p + "attn_q_norm.weight", {cfg.head_dim}, lw.q_norm);
				add(p + "attn_k_norm.weight", {cfg.head_dim}, lw.k_norm);
			}
			add(p + "attn_q.weight", {d, qd}, lw.wq);
			add(p + "attn_k.weight", {d, kvd}, lw.wk);
			add(p + "attn_v.weight", {d, kvd}, lw.wv);
			add(p + "attn_output.weight", {qd, d}, lw.wo);
			add(p + "ffn_gate.weight", {d, ff}, lw.wgate);
			add(p + "ffn_up.weight", {d, ff}, lw.wup);
			add(p + "ffn_down.weight", {ff, d}, lw.wdown);
		}
	}

	bool is_open() const override
	{
		return true;
	}
	size_t file_size() const override
	{
		return 0u;
	}
	size_t shard_count() const override
	{
		return 1u;
	}
	int parse_model_config(ModelConfig &out, std::string *) const override
	{
		out = cfg_;
		return 0;
	}
	int resolve_tokenizer_source(TokenizerSource &, std::string *) const override
	{
		return -ENOTSUP;
	}
	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = views_.find(name);
		return it != views_.end() ? &it->second : nullptr;
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override
	{
		for (const auto &kv : views_)
			fn(kv.first, kv.second);
	}
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &,
	                       const uint8_t **out_ptr, size_t *out_nbytes,
	                       std::string *) const override
	{
		*out_ptr = tv.data;
		*out_nbytes = tv.nbytes;
		return 0;
	}

private:
	void add(const std::string &name, const std::vector<uint64_t> &dims,
	         const std::vector<float> &vals)
	{
		auto buf = std::make_unique<std::vector<float>>(vals);
		TensorView tv{};
		tv.name = name;
		tv.format = WeightFormat::GgmlBlock;
		tv.type = GgmlType::F32;
		tv.ndims = static_cast<uint32_t>(dims.size());
		for (size_t i = 0; i < dims.size() && i < 4u; i++)
			tv.dims[i] = dims[i];
		tv.data = reinterpret_cast<const uint8_t *>(buf->data());
		tv.nbytes = buf->size() * sizeof(float);
		blobs_.push_back(std::move(buf));
		views_[name] = tv;
	}

	ModelConfig cfg_;
	std::vector<std::unique_ptr<std::vector<float>>> blobs_;
	std::map<std::string, TensorView> views_;
};

/* ------------------------------------------------------------------------ */
/* Scenario driver                                                          */
/* ------------------------------------------------------------------------ */

struct Scenario {
	uint32_t max_seq = 256u;
	uint32_t max_slots = 1u;
	uint32_t prefill_chunk = 16u;
	uint32_t seq_len = 91u;
	uint32_t n_decode = 3u;
	KvCacheType kv_type = KvCacheType::F16;
	MatmulPath path = MatmulPath::Scalar;
	bool batched_tail = false;
	bool want_hidden =
		false; /* append extract_last_hidden of the last prefill chunk of slot 0 */
};

bool run_scenario(ComputeBackend &be, const ModelStore &store, const ModelConfig &cfg,
                  const Scenario &sc, std::vector<float> &out, std::vector<float> *hidden = nullptr)
{
	out.clear();
	if (be.load_model(store, cfg, 0u, cfg.n_layers, true, true) != 0)
		return false;
	if (be.kind() == BackendKind::Metal && be.set_matmul_path(sc.path) != 0)
		return false;
	KvPoolConfig kv{};
	kv.max_seq_len = sc.max_seq;
	kv.max_slots = sc.max_slots;
	kv.kv_type_k = sc.kv_type;
	kv.kv_type_v = sc.kv_type;
	kv.prefill_chunk = sc.prefill_chunk;
	if (be.alloc_state_paged(kv) != 0)
		return false;

	const uint32_t V = cfg.vocab_size;
	const uint32_t D = cfg.d_model;
	std::vector<float> row(V);
	std::vector<uint32_t> lens(sc.max_slots);
	for (uint32_t slot = 0u; slot < sc.max_slots; slot++) {
		const uint32_t len = sc.seq_len + 7u * slot;
		lens[slot] = len;
		std::vector<int32_t> toks(len);
		for (uint32_t i = 0u; i < len; i++)
			toks[i] = static_cast<int32_t>((i * 11u + 3u + slot * 5u) % V);
		uint32_t pos = 0u, last_n = 1u;
		while (pos < len) {
			const uint32_t n = std::min(sc.prefill_chunk, len - pos);
			if (be.embed_tokens(toks.data() + pos, n) != 0 ||
			    be.run_layer_range_slot(0u, cfg.n_layers, slot, pos, n) != 0)
				return false;
			pos += n;
			last_n = n;
		}
		if (slot == 0u && hidden != nullptr) {
			std::vector<float> all_h(static_cast<size_t>(last_n) * D);
			if (be.extract_last_hidden(last_n, all_h.data()) != 0)
				return false;
			hidden->assign(all_h.begin() + static_cast<size_t>(last_n - 1u) * D,
			               all_h.end());
		}
		if (be.final_norm_and_lm_head(last_n, true, row.data()) != 0)
			return false;
		out.insert(out.end(), row.begin(), row.end());
	}
	for (uint32_t step = 0u; step < sc.n_decode; step++) {
		const int32_t tok = static_cast<int32_t>((step * 7u + 13u) % V);
		if (be.embed_tokens(&tok, 1u) != 0 ||
		    be.run_layer_range_slot(0u, cfg.n_layers, 0u, lens[0] + step, 1u) != 0 ||
		    be.final_norm_and_lm_head(1u, true, row.data()) != 0)
			return false;
		out.insert(out.end(), row.begin(), row.end());
	}
	if (sc.batched_tail) {
		BatchItem items[kMaxBatchSlots]{};
		int32_t toks[kMaxBatchSlots]{};
		for (uint32_t s = 0u; s < sc.max_slots; s++) {
			items[s] = BatchItem{s, lens[s] + (s == 0u ? sc.n_decode : 0u)};
			toks[s] = static_cast<int32_t>((s * 3u + 5u) % V);
		}
		std::vector<float> bl(static_cast<size_t>(sc.max_slots) * V);
		if (be.embed_tokens(toks, sc.max_slots) != 0 ||
		    be.run_layer_range_batched(0u, cfg.n_layers, items, sc.max_slots) != 0 ||
		    be.final_norm_and_lm_head(sc.max_slots, false, bl.data()) != 0)
			return false;
		out.insert(out.end(), bl.begin(), bl.end());
	}
	return true;
}

double max_abs(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return INFINITY;
	double m = 0.0;
	for (size_t i = 0u; i < a.size(); i++) {
		if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
			return INFINITY;
		m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
	}
	return m;
}

double ref_peak(const std::vector<float> &r)
{
	double m = 0.0;
	for (float v : r)
		m = std::max(m, static_cast<double>(std::fabs(v)));
	return m;
}

/*
 * project_hidden_to_logits on synthetic d_model rows: Metal == CPU, and with final_logit_softcap > 0
 * the result is cap * tanh(raw / cap) of the uncapped projection, bounded by the cap.
 */
void expect_projection_parity(const char *label, const ModelStore &store, const ModelConfig &cfg,
                              double tol)
{
	constexpr uint32_t kRows = 3u;
	const uint32_t D = cfg.d_model, V = cfg.vocab_size;
	Lcg rng(9001u);
	std::vector<float> rows(static_cast<size_t>(kRows) * D);
	for (float &v : rows)
		v = 4.0f * (static_cast<float>(rng.bits() & 0xFFFFu) / 32768.0f - 1.0f);

	auto project = [&](auto make, const ModelConfig &c, std::vector<float> &out) {
		auto be = make();
		out.assign(static_cast<size_t>(kRows) * V, 0.0f);
		auto *sc = be->scope_capability();
		return sc != nullptr && be->load_model(store, c, 0u, c.n_layers, true, true) == 0 &&
		       sc->project_hidden_to_logits(rows.data(), kRows, out.data()) == 0;
	};
	std::vector<float> pc, pm;
	CHECK(project([] { return create_cpu_backend(); }, cfg, pc) &&
	              project([] { return create_metal_backend(nullptr); }, cfg, pm),
	      std::string(label) + ": project_hidden_to_logits ran");
	const double dp = max_abs(pm, pc) / std::max(1.0, ref_peak(pc));
	CHECK(dp < tol, std::string(label) + ": project_hidden_to_logits diverges from CPU");

	const float cap = cfg.final_logit_softcap;
	if (cap <= 0.0f)
		return;
	ModelConfig nocap = cfg;
	nocap.final_logit_softcap = 0.0f;
	std::vector<float> raw;
	CHECK(project([] { return create_metal_backend(nullptr); }, nocap, raw),
	      std::string(label) + ": uncapped projection ran");
	double worst = 0.0;
	for (size_t i = 0u; i < raw.size(); i++)
		worst = std::max(worst,
		                 std::fabs(static_cast<double>(pm[i]) -
		                           static_cast<double>(cap) *
		                                   std::tanh(static_cast<double>(raw[i]) / cap)));
	CHECK(worst < 1e-3 * std::max(1.0f, cap),
	      std::string(label) + ": capped projection != cap*tanh(raw/cap)");
	CHECK(ref_peak(pm) <= static_cast<double>(cap) + 1e-4,
	      std::string(label) + ": capped projection exceeds final softcap");
	/* Tight cap below the raw peak: the cap must visibly squash the Metal logits. */
	ModelConfig tight = cfg;
	tight.final_logit_softcap = 0.25f * static_cast<float>(ref_peak(raw));
	std::vector<float> tm;
	CHECK(tight.final_logit_softcap > 0.0f &&
	              project([] { return create_metal_backend(nullptr); }, tight, tm),
	      std::string(label) + ": tight-cap projection ran");
	double tworst = 0.0;
	for (size_t i = 0u; i < raw.size(); i++)
		tworst = std::max(tworst, std::fabs(static_cast<double>(tm[i]) -
		                                    static_cast<double>(tight.final_logit_softcap) *
		                                            std::tanh(static_cast<double>(raw[i]) /
		                                                      tight.final_logit_softcap)));
	CHECK(tworst < 1e-3 * std::max(1.0f, tight.final_logit_softcap),
	      std::string(label) + ": tight-cap projection != cap*tanh(raw/cap)");
	CHECK(ref_peak(tm) <= static_cast<double>(tight.final_logit_softcap) + 1e-4 &&
	              ref_peak(raw) > static_cast<double>(tight.final_logit_softcap),
	      std::string(label) + ": tight cap bounds logits below the raw pre-cap peak");
}

/* Metal vs CPU on the same store; error is max_abs / max(1, peak |ref|). */
void expect_parity(const char *label, const ModelStore &store, const ModelConfig &cfg,
                   const Scenario &sc, double tol, bool check_hidden = false)
{
	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu != nullptr && mtl != nullptr, "backends created");
	std::vector<float> lc, lm, hc, hm;
	CHECK(run_scenario(*cpu, store, cfg, sc, lc, check_hidden ? &hc : nullptr),
	      std::string(label) + ": CPU scenario ran");
	CHECK(run_scenario(*mtl, store, cfg, sc, lm, check_hidden ? &hm : nullptr),
	      std::string(label) + ": Metal scenario ran");
	const double d = max_abs(lm, lc) / std::max(1.0, ref_peak(lc));
	g_worst = std::max(g_worst, std::isfinite(d) ? d : 1e9);
	std::printf("  %-46s err=%.3e (tol %.1e)\n", label, d, tol);
	if (!(d < tol)) {
		size_t bad_cpu = 0u, bad_mtl = 0u;
		for (float v : lc)
			bad_cpu += std::isfinite(v) ? 0u : 1u;
		for (float v : lm)
			bad_mtl += std::isfinite(v) ? 0u : 1u;
		std::fprintf(stderr, "  %s: non-finite logits cpu=%zu metal=%zu of %zu\n", label,
		             bad_cpu, bad_mtl, lc.size());
	}
	CHECK(d < tol, std::string(label) + ": Metal logits diverge from CPU oracle");
	if (check_hidden) {
		const double dh = max_abs(hm, hc) / std::max(1.0, ref_peak(hc));
		CHECK(dh < tol,
		      std::string(label) + ": extract_last_hidden diverges from CPU oracle");

		/* extract_last_hidden is post-norm and pre-head: the capped head row is bounded. */
		const float cap = cfg.final_logit_softcap;
		if (cap > 0.0f)
			CHECK(ref_peak(std::vector<float>(lm.begin(),
			                                  lm.begin() + cfg.vocab_size)) <=
			              static_cast<double>(cap) + 1e-4,
			      std::string(label) + ": head logits exceed final softcap");
		expect_projection_parity(label, store, cfg, tol);
	}
}

/* ------------------------------------------------------------------------ */
/* Model configs                                                            */
/* ------------------------------------------------------------------------ */

ModelConfig gemma_cfg(uint32_t n_layers, uint32_t d_model, uint32_t d_ff, uint32_t n_heads,
                      uint32_t n_kv, uint32_t head_dim, uint32_t max_seq)
{
	ModelConfig cfg{};
	cfg.arch = ArchKind::Gemma;
	cfg.vocab_size = 64u;
	cfg.n_layers = n_layers;
	cfg.d_model = d_model;
	cfg.d_ff = d_ff;
	cfg.n_heads = n_heads;
	cfg.n_kv_heads = n_kv;
	cfg.head_dim = head_dim;
	cfg.rotary_dim = head_dim;
	cfg.max_seq_len = max_seq;
	cfg.rms_eps = 1e-6f;
	cfg.rope_theta = 10000.0f;
	cfg.rope_neox = true;
	cfg.tied_embeddings = true;
	cfg.embed_scale = std::sqrt(static_cast<float>(d_model));
	cfg.ffn_act = FfnActivation::GeGluTanh;
	return cfg;
}

ModelConfig gemma1_cfg()
{
	ModelConfig cfg = gemma_cfg(2u, 64u, 128u, 2u, 1u, 32u, 256u);
	cfg.has_post_norms = false;
	return cfg;
}

ModelConfig gemma2_cfg(uint32_t head_dim, uint32_t window, uint32_t max_seq, float attn_cap,
                       float final_cap)
{
	ModelConfig cfg = gemma_cfg(2u, 64u, 128u, 2u, 1u, head_dim, max_seq);
	cfg.has_post_norms = true;
	cfg.attn_scale_override =
		1.0f / std::sqrt(static_cast<float>(head_dim) * 1.5f); /* != 1/sqrt(hd) */
	cfg.attn_logit_softcap = attn_cap;
	cfg.final_logit_softcap = final_cap;
	cfg.sliding_window = window;
	cfg.layer_sliding_windows = {window, 0u}; /* 1:1 local / global */
	return cfg;
}

/* ------------------------------------------------------------------------ */
/* Gemma 1                                                                  */
/* ------------------------------------------------------------------------ */

void test_gemma1()
{
	const ModelConfig cfg = gemma1_cfg();
	const GemmaW w = make_weights(cfg, 101u);
	MemStore store(cfg, w);
	Scenario sc;
	sc.seq_len = 91u;
	expect_parity("gemma1 prefill+decode (scalar)", store, cfg, sc, 2e-3);
	sc.path = MatmulPath::Auto;
	expect_parity("gemma1 prefill+decode (auto)", store, cfg, sc, 3e-3);

	/* The embedding scale must matter: unscaled Metal logits differ. */
	ModelConfig noscale = cfg;
	noscale.embed_scale = 1.0f;
	MemStore s2(noscale, w);
	auto m0 = create_metal_backend(nullptr);
	auto m1 = create_metal_backend(nullptr);
	std::vector<float> a, b;
	Scenario one;
	one.n_decode = 0u;
	CHECK(run_scenario(*m0, store, cfg, one, a) && run_scenario(*m1, s2, noscale, one, b),
	      "embed-scale Metal runs");
	CHECK(max_abs(a, b) > 1e-2, "embed_scale changes Metal logits");
}

/* ------------------------------------------------------------------------ */
/* Gemma 2                                                                  */
/* ------------------------------------------------------------------------ */

double kv_tol(KvCacheType kt)
{
	switch (kt) {
	case KvCacheType::F16:
	case KvCacheType::BF16:
		return 2e-3;
	case KvCacheType::F8_E4M3:
	case KvCacheType::Q8_0:
		return 8e-3;
	default:
		return 5e-2;
	}
}

void test_gemma2()
{
	/* FlashAttention prefill, head_dim 64 / 128 / 256, several 48-token chunks (n_items >= 16). */
	for (uint32_t hd : {64u, 128u, 256u}) {
		const ModelConfig cfg = gemma2_cfg(hd, 24u, 256u, 50.0f, 30.0f);
		const GemmaW w = make_weights(cfg, 202u + hd);
		MemStore store(cfg, w);
		Scenario sc;
		sc.prefill_chunk = 48u;
		sc.seq_len = 3u * 48u;
		sc.path = MatmulPath::Auto;
		expect_parity(("gemma2 flash hd" + std::to_string(hd) + " softcap50/30").c_str(),
		              store, cfg, sc, 3e-3, true);
		/* Aggressive caps so a missing tanh is visible in the logits. */
		const ModelConfig hard = gemma2_cfg(hd, 24u, 256u, 2.0f, 3.0f);
		MemStore hstore(hard, make_weights(hard, 212u + hd));
		expect_parity(("gemma2 flash hd" + std::to_string(hd) + " softcap2/3").c_str(),
		              hstore, hard, sc, 3e-3, true);
	}

	/* Scalar (FP32 attention) parity at the strict tolerance, decode past several ring wraps. */
	{
		const ModelConfig cfg = gemma2_cfg(32u, 24u, 256u, 50.0f, 30.0f);
		MemStore store(cfg, make_weights(cfg, 222u));
		Scenario sc;
		sc.seq_len = 3u * 24u + 19u;
		expect_parity("gemma2 scalar prefill+decode softcap50/30", store, cfg, sc, 3e-3,
		              true);
		const ModelConfig hard = gemma2_cfg(32u, 24u, 256u, 2.0f, 3.0f);
		MemStore hstore(hard, make_weights(hard, 223u));
		expect_parity("gemma2 scalar prefill+decode softcap2/3", hstore, hard, sc, 3e-3,
		              true);

		/* The caps must actually change the Metal result. */
		const ModelConfig nocap = gemma2_cfg(32u, 24u, 256u, 0.0f, 0.0f);
		MemStore nstore(nocap, make_weights(hard, 223u));
		auto m0 = create_metal_backend(nullptr);
		auto m1 = create_metal_backend(nullptr);
		std::vector<float> a, b;
		Scenario one;
		one.n_decode = 0u;
		CHECK(run_scenario(*m0, hstore, hard, one, a) &&
		              run_scenario(*m1, nstore, nocap, one, b),
		      "softcap bite Metal runs");
		CHECK(max_abs(a, b) > 1e-2, "softcap changes Metal logits");
		double peak = 0.0;
		for (float v : a)
			peak = std::max(peak, static_cast<double>(std::fabs(v)));
		CHECK(peak <= 3.0 + 1e-4, "final logit softcap bounds Metal logits");
	}

	/* Quantized-K scores (Q8_0 KV) with attn_logit_softcap > 0, scalar and flash paths. */
	{
		const ModelConfig cfg = gemma2_cfg(32u, 24u, 256u, 2.0f, 3.0f);
		MemStore store(cfg, make_weights(cfg, 252u));
		Scenario sc;
		sc.kv_type = KvCacheType::Q8_0;
		sc.seq_len = 3u * 24u + 19u;
		expect_parity("gemma2 q8_0-kv scalar softcap2/3", store, cfg, sc,
		              kv_tol(KvCacheType::Q8_0), true);
		const ModelConfig fcfg = gemma2_cfg(64u, 24u, 256u, 2.0f, 3.0f);
		MemStore fstore(fcfg, make_weights(fcfg, 253u));
		Scenario fs;
		fs.kv_type = KvCacheType::Q8_0;
		fs.prefill_chunk = 48u;
		fs.seq_len = 3u * 48u;
		fs.path = MatmulPath::Auto;
		expect_parity("gemma2 q8_0-kv flash softcap2/3", fstore, fcfg, fs,
		              kv_tol(KvCacheType::Q8_0), true);
	}

	/* Split-K decode: seq 700, W = 256 local layer + global layer. */
	{
		const ModelConfig cfg = gemma2_cfg(32u, 256u, 1024u, 50.0f, 30.0f);
		MemStore store(cfg, make_weights(cfg, 232u));
		Scenario sc;
		sc.max_seq = 1024u;
		sc.prefill_chunk = 64u;
		sc.seq_len = 700u;
		expect_parity("gemma2 splitk-decode seq700 W256", store, cfg, sc, 3e-3);
		const ModelConfig hard = gemma2_cfg(32u, 256u, 1024u, 2.0f, 3.0f);
		MemStore hstore(hard, make_weights(hard, 233u));
		expect_parity("gemma2 splitk-decode seq700 softcap2/3", hstore, hard, sc, 3e-3);
	}

	/* 4-slot batched decode past 3 * W + 19. */
	{
		const ModelConfig cfg = gemma2_cfg(32u, 24u, 256u, 2.0f, 30.0f);
		MemStore store(cfg, make_weights(cfg, 242u));
		Scenario sc;
		sc.max_slots = 4u;
		sc.seq_len = 3u * 24u + 19u;
		sc.n_decode = 1u;
		sc.batched_tail = true;
		expect_parity("gemma2 batched4 decode", store, cfg, sc, 3e-3);
	}
}

/* ------------------------------------------------------------------------ */
/* Gemma 3 file-backed stores                                               */
/* ------------------------------------------------------------------------ */

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() /
		       ("cinder_gemma_metal_" + tag + "_" + std::to_string(getpid()));
		fs::remove_all(path);
		fs::create_directories(path);
	}
	~TempDir()
	{
		fs::remove_all(path);
	}
};

/* Gemma 3 geometry: every projection input dim is a multiple of 256 (Q4_K) and 64 (MLX group). */
constexpr uint32_t kG3Layers = 6u, kG3D = 256u, kG3Ff = 256u, kG3Heads = 4u, kG3Kv = 2u,
		   kG3Hd = 64u, kG3Vocab = 64u, kG3Window = 24u;

ModelConfig gemma3_ref_cfg()
{
	ModelConfig cfg = gemma_cfg(kG3Layers, kG3D, kG3Ff, kG3Heads, kG3Kv, kG3Hd, 256u);
	cfg.rope_theta = 1000000.0f;
	cfg.rope_theta_local = 10000.0f;
	cfg.rope_scaling.type = RopeScalingType::Linear;
	cfg.rope_scaling.factor = 8.0f;
	cfg.has_qk_norm = true;
	cfg.has_post_norms = true;
	cfg.sliding_window = kG3Window;
	cfg.layer_sliding_windows = {kG3Window, kG3Window, kG3Window, kG3Window, kG3Window, 0u};
	return cfg;
}

enum class WeightKind { F16, Q8_0, Q4_K };

std::vector<uint8_t> encode_matrix(WeightKind kind, const std::vector<float> &vals, Lcg &rng)
{
	std::vector<uint8_t> out;
	auto put_half = [&](float f) {
		const uint16_t h = f32_to_f16(f);
		out.push_back(static_cast<uint8_t>(h & 0xFFu));
		out.push_back(static_cast<uint8_t>(h >> 8));
	};
	switch (kind) {
	case WeightKind::F16:
		for (float v : vals)
			put_half(v);
		break;
	case WeightKind::Q8_0:
		for (size_t b = 0u; b < vals.size() / 32u; b++) {
			put_half(0.0015f);
			for (int i = 0; i < 32; i++)
				out.push_back(static_cast<uint8_t>(
					static_cast<int8_t>(vals[b * 32u + i] / 0.0015f)));
		}
		break;
	case WeightKind::Q4_K:
		/* Valid random super-blocks; d / dmin chosen so the dequantized mean is near zero. */
		for (size_t b = 0u; b < vals.size() / 256u; b++) {
			put_half(2e-4f);
			put_half(1.2e-3f);
			for (int i = 0; i < 12 + 128; i++)
				out.push_back(static_cast<uint8_t>(rng.bits() & 0xFFu));
		}
		break;
	}
	return out;
}

uint32_t ggml_type_id(WeightKind kind)
{
	return kind == WeightKind::F16 ? 1u : (kind == WeightKind::Q8_0 ? 8u : 12u);
}

struct GgufWriter {
	std::vector<uint8_t> kv, ti, data;
	uint64_t n_kv = 0u, n_t = 0u;
	static void u32(std::vector<uint8_t> &b, uint32_t v)
	{
		for (int i = 0; i < 4; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void u64(std::vector<uint8_t> &b, uint64_t v)
	{
		for (int i = 0; i < 8; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void str(std::vector<uint8_t> &b, const std::string &s)
	{
		u64(b, s.size());
		b.insert(b.end(), s.begin(), s.end());
	}
	void kv_str(const std::string &k, const std::string &v)
	{
		str(kv, k);
		u32(kv, 8u);
		str(kv, v);
		n_kv++;
	}
	void kv_u32(const std::string &k, uint32_t v)
	{
		str(kv, k);
		u32(kv, 4u);
		u32(kv, v);
		n_kv++;
	}
	void kv_f32(const std::string &k, float v)
	{
		str(kv, k);
		u32(kv, 6u);
		uint32_t u = 0u;
		std::memcpy(&u, &v, 4u);
		u32(kv, u);
		n_kv++;
	}
	void kv_str_arr(const std::string &k, const std::vector<std::string> &vals)
	{
		str(kv, k);
		u32(kv, 9u);
		u32(kv, 8u);
		u64(kv, vals.size());
		for (const std::string &s : vals)
			str(kv, s);
		n_kv++;
	}
	void tensor(const std::string &name, const std::vector<uint64_t> &dims, uint32_t type,
	            const std::vector<uint8_t> &bytes)
	{
		while ((data.size() & 31u) != 0u)
			data.push_back(0u);
		str(ti, name);
		u32(ti, static_cast<uint32_t>(dims.size()));
		for (uint64_t d : dims)
			u64(ti, d);
		u32(ti, type);
		u64(ti, data.size());
		data.insert(data.end(), bytes.begin(), bytes.end());
		n_t++;
	}
	void f32_tensor(const std::string &name, const std::vector<uint64_t> &dims,
	                const std::vector<float> &vals)
	{
		std::vector<uint8_t> b(vals.size() * 4u);
		std::memcpy(b.data(), vals.data(), b.size());
		tensor(name, dims, 0u, b);
	}
	bool write(const fs::path &path) const
	{
		std::vector<uint8_t> out;
		u32(out, 0x46554747u);
		u32(out, 3u);
		u64(out, n_t);
		u64(out, n_kv);
		out.insert(out.end(), kv.begin(), kv.end());
		out.insert(out.end(), ti.begin(), ti.end());
		while ((out.size() & 31u) != 0u)
			out.push_back(0u);
		out.insert(out.end(), data.begin(), data.end());
		std::ofstream f(path, std::ios::binary);
		f.write(reinterpret_cast<const char *>(out.data()),
		        static_cast<std::streamsize>(out.size()));
		return static_cast<bool>(f);
	}
};

bool write_gemma3_gguf(const fs::path &path, const ModelConfig &cfg, const GemmaW &w,
                       WeightKind kind)
{
	Lcg rng(77u);
	GgufWriter g;
	g.kv_str("general.architecture", "gemma3");
	g.kv_u32("gemma3.block_count", cfg.n_layers);
	g.kv_u32("gemma3.embedding_length", cfg.d_model);
	g.kv_u32("gemma3.feed_forward_length", cfg.d_ff);
	g.kv_u32("gemma3.attention.head_count", cfg.n_heads);
	g.kv_u32("gemma3.attention.head_count_kv", cfg.n_kv_heads);
	g.kv_u32("gemma3.attention.key_length", cfg.head_dim);
	g.kv_u32("gemma3.attention.sliding_window", cfg.sliding_window);
	g.kv_f32("gemma3.attention.layer_norm_rms_epsilon", cfg.rms_eps);
	g.kv_f32("gemma3.rope.freq_base", cfg.rope_theta);
	g.kv_f32("gemma3.rope.freq_base_swa", cfg.rope_theta_local);
	g.kv_str("gemma3.rope.scaling.type", "linear");
	g.kv_f32("gemma3.rope.scaling.factor", cfg.rope_scaling.factor);
	g.kv_str("tokenizer.ggml.model", "gpt2");
	std::vector<std::string> vocab;
	for (uint32_t i = 0u; i < cfg.vocab_size; i++)
		vocab.push_back("t" + std::to_string(i));
	g.kv_str_arr("tokenizer.ggml.tokens", vocab);
	g.kv_u32("tokenizer.ggml.eos_token_id", cfg.vocab_size - 1u);

	const uint64_t d = cfg.d_model, ff = cfg.d_ff;
	const uint64_t qd = static_cast<uint64_t>(cfg.n_heads) * cfg.head_dim;
	const uint64_t kvd = static_cast<uint64_t>(cfg.n_kv_heads) * cfg.head_dim;
	auto mat = [&](const std::string &n, const std::vector<uint64_t> &dims,
	               const std::vector<float> &vals) {
		g.tensor(n, dims, ggml_type_id(kind), encode_matrix(kind, vals, rng));
	};
	mat("token_embd.weight", {d, cfg.vocab_size}, w.embd);
	g.f32_tensor("output_norm.weight", {d}, w.out_norm);
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		const GemmaLayerW &lw = w.layers[l];
		g.f32_tensor(p + "attn_norm.weight", {d}, lw.attn_norm);
		g.f32_tensor(p + "ffn_norm.weight", {d}, lw.ffn_norm);
		g.f32_tensor(p + "post_attention_norm.weight", {d}, lw.attn_post_norm);
		g.f32_tensor(p + "post_ffw_norm.weight", {d}, lw.ffn_post_norm);
		g.f32_tensor(p + "attn_q_norm.weight", {cfg.head_dim}, lw.q_norm);
		g.f32_tensor(p + "attn_k_norm.weight", {cfg.head_dim}, lw.k_norm);
		mat(p + "attn_q.weight", {d, qd}, lw.wq);
		mat(p + "attn_k.weight", {d, kvd}, lw.wk);
		mat(p + "attn_v.weight", {d, kvd}, lw.wv);
		mat(p + "attn_output.weight", {qd, d}, lw.wo);
		mat(p + "ffn_gate.weight", {d, ff}, lw.wgate);
		mat(p + "ffn_up.weight", {d, ff}, lw.wup);
		mat(p + "ffn_down.weight", {ff, d}, lw.wdown);
	}
	return g.write(path);
}

/* ---- HF safetensors ---- */

struct SfTensor {
	std::string name, dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void write_safetensors(const fs::path &path, const std::vector<SfTensor> &ts)
{
	JsonValue hdr = JsonValue::make_object();
	size_t off = 0u;
	for (const SfTensor &t : ts) {
		JsonValue e = JsonValue::make_object();
		e["dtype"] = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t x : t.shape)
			sh.push_back(static_cast<int64_t>(x));
		e["shape"] = std::move(sh);
		JsonValue o = JsonValue::make_array();
		o.push_back(static_cast<int64_t>(off));
		o.push_back(static_cast<int64_t>(off + t.bytes.size()));
		e["data_offsets"] = std::move(o);
		hdr[t.name] = std::move(e);
		off += t.bytes.size();
	}
	std::string h = json_stringify(hdr);
	while ((h.size() % 8u) != 0u)
		h.push_back(' ');
	std::ofstream f(path, std::ios::binary);
	const uint64_t hl = h.size();
	f.write(reinterpret_cast<const char *>(&hl), 8);
	f.write(h.data(), static_cast<std::streamsize>(h.size()));
	for (const SfTensor &t : ts)
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
		        static_cast<std::streamsize>(t.bytes.size()));
}

void write_text(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

SfTensor sf_f32(const std::string &name, const std::vector<uint64_t> &shape,
                const std::vector<float> &vals)
{
	SfTensor t;
	t.name = name;
	t.dtype = "F32";
	t.shape = shape;
	t.bytes.resize(vals.size() * 4u);
	std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	return t;
}

enum class HfKind { F32, Mlx4, Fp8 };

/* MLX affine 4-bit / group 64 (U32 words + F16 scales + F16 biases), quantized from vals. */
void add_mlx4(std::vector<SfTensor> &ts, const std::string &stem, uint64_t rows, uint64_t in_dim,
              const std::vector<float> &vals)
{
	const uint32_t bits = 4u, gs = 64u;
	const uint64_t w_cols = (in_dim >> 5) * bits, n_groups = in_dim / gs;
	std::vector<uint32_t> words(static_cast<size_t>(rows * w_cols), 0u);
	std::vector<uint16_t> sc(static_cast<size_t>(rows * n_groups)), bi(sc.size());
	for (uint64_t r = 0u; r < rows; r++) {
		for (uint64_t gi = 0u; gi < n_groups; gi++) {
			const float *src = vals.data() + r * in_dim + gi * gs;
			float lo = src[0], hi = src[0];
			for (uint32_t i = 1u; i < gs; i++) {
				lo = std::min(lo, src[i]);
				hi = std::max(hi, src[i]);
			}
			const float scale = (hi > lo) ? (hi - lo) / 15.0f : 1e-3f;
			sc[r * n_groups + gi] = f32_to_f16(scale);
			bi[r * n_groups + gi] = f32_to_f16(lo);
			for (uint32_t i = 0u; i < gs; i++) {
				int q = static_cast<int>(std::lround((src[i] - lo) / scale));
				q = std::max(0, std::min(15, q));
				const uint64_t bit = static_cast<uint64_t>(i) * bits;
				words[r * w_cols + gi * ((gs >> 5) * bits) + (bit >> 5)] |=
					static_cast<uint32_t>(q) << (bit & 31u);
			}
		}
	}
	SfTensor wt;
	wt.name = stem + ".weight";
	wt.dtype = "U32";
	wt.shape = {rows, w_cols};
	wt.bytes.resize(words.size() * 4u);
	std::memcpy(wt.bytes.data(), words.data(), wt.bytes.size());
	ts.push_back(std::move(wt));
	for (int which = 0; which < 2; which++) {
		const std::vector<uint16_t> &src = which == 0 ? sc : bi;
		SfTensor t;
		t.name = stem + (which == 0 ? ".scales" : ".biases");
		t.dtype = "F16";
		t.shape = {rows, n_groups};
		t.bytes.resize(src.size() * 2u);
		std::memcpy(t.bytes.data(), src.data(), t.bytes.size());
		ts.push_back(std::move(t));
	}
}

/* FP8 E4M3 with 32x32 block-wise F32 weight_scale_inv. Magnitudes are random but bounded. */
void add_fp8(std::vector<SfTensor> &ts, const std::string &stem, uint64_t rows, uint64_t in_dim,
             Lcg &rng)
{
	SfTensor wt;
	wt.name = stem + ".weight";
	wt.dtype = "F8_E4M3";
	wt.shape = {rows, in_dim};
	wt.bytes.resize(static_cast<size_t>(rows * in_dim));
	for (uint8_t &b : wt.bytes) {
		const uint32_t s = rng.bits() & 1u;
		const uint32_t e = 3u + (rng.bits() % 5u); /* 2^-4 .. 2^0 */
		const uint32_t m = rng.bits() & 7u;
		b = static_cast<uint8_t>((s << 7) | (e << 3) | m);
	}
	ts.push_back(std::move(wt));
	const uint64_t sr = (rows + 31u) / 32u, sk = (in_dim + 31u) / 32u;
	std::vector<float> scales(static_cast<size_t>(sr * sk));
	for (float &x : scales)
		x = 0.2f + 0.1f * (rng.next(1.0f) * 0.5f + 0.5f);
	ts.push_back(sf_f32(stem + ".weight_scale_inv", {sr, sk}, scales));
}

bool write_gemma3_hf(const fs::path &dir, const ModelConfig &cfg, const GemmaW &w, HfKind kind)
{
	Lcg rng(91u);
	const uint64_t d = cfg.d_model, ff = cfg.d_ff;
	const uint64_t qd = static_cast<uint64_t>(cfg.n_heads) * cfg.head_dim;
	const uint64_t kvd = static_cast<uint64_t>(cfg.n_kv_heads) * cfg.head_dim;

	JsonValue text = JsonValue::make_object();
	text["model_type"] = "gemma3_text";
	text["vocab_size"] = static_cast<int64_t>(cfg.vocab_size);
	text["num_hidden_layers"] = static_cast<int64_t>(cfg.n_layers);
	text["hidden_size"] = static_cast<int64_t>(d);
	text["intermediate_size"] = static_cast<int64_t>(ff);
	text["num_attention_heads"] = static_cast<int64_t>(cfg.n_heads);
	text["num_key_value_heads"] = static_cast<int64_t>(cfg.n_kv_heads);
	text["head_dim"] = static_cast<int64_t>(cfg.head_dim);
	text["rms_norm_eps"] = 1e-6;
	text["rope_theta"] = 1000000.0;
	text["rope_local_base_freq"] = 10000.0;
	JsonValue rs = JsonValue::make_object();
	rs["rope_type"] = "linear";
	rs["factor"] = 8.0;
	text["rope_scaling"] = std::move(rs);
	text["sliding_window"] = static_cast<int64_t>(cfg.sliding_window);
	JsonValue top = JsonValue::make_object();
	top["model_type"] = "gemma3";
	top["text_config"] = std::move(text);
	if (kind == HfKind::Mlx4) {
		JsonValue q = JsonValue::make_object();
		q["bits"] = static_cast<int64_t>(4);
		q["group_size"] = static_cast<int64_t>(64);
		q["mode"] = "affine";
		top["quantization"] = std::move(q);
	} else if (kind == HfKind::Fp8) {
		JsonValue q = JsonValue::make_object();
		q["quant_method"] = "fp8";
		q["fmt"] = "e4m3";
		q["activation_scheme"] = "dynamic";
		top["quantization_config"] = std::move(q);
	}
	write_text(dir / "config.json", json_stringify(top));

	auto sub_one = [](const std::vector<float> &in) {
		std::vector<float> out(in.size());
		for (size_t i = 0u; i < in.size(); i++)
			out[i] = in[i] - 1.0f;
		return out;
	};
	std::vector<SfTensor> ts;
	auto mat = [&](const std::string &stem, uint64_t rows, uint64_t in_dim,
	               const std::vector<float> &vals) {
		switch (kind) {
		case HfKind::F32:
			ts.push_back(sf_f32(stem + ".weight", {rows, in_dim}, vals));
			break;
		case HfKind::Mlx4:
			add_mlx4(ts, stem, rows, in_dim, vals);
			break;
		case HfKind::Fp8:
			add_fp8(ts, stem, rows, in_dim, rng);
			break;
		}
	};
	const std::string pfx = "language_model.model.";
	mat(pfx + "embed_tokens", cfg.vocab_size, d, w.embd);
	ts.push_back(sf_f32(pfx + "norm.weight", {d}, sub_one(w.out_norm)));
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		const std::string p = pfx + "layers." + std::to_string(l) + ".";
		const GemmaLayerW &lw = w.layers[l];
		ts.push_back(sf_f32(p + "input_layernorm.weight", {d}, sub_one(lw.attn_norm)));
		ts.push_back(sf_f32(p + "post_attention_layernorm.weight", {d},
		                    sub_one(lw.attn_post_norm)));
		ts.push_back(
			sf_f32(p + "pre_feedforward_layernorm.weight", {d}, sub_one(lw.ffn_norm)));
		ts.push_back(sf_f32(p + "post_feedforward_layernorm.weight", {d},
		                    sub_one(lw.ffn_post_norm)));
		ts.push_back(
			sf_f32(p + "self_attn.q_norm.weight", {cfg.head_dim}, sub_one(lw.q_norm)));
		ts.push_back(
			sf_f32(p + "self_attn.k_norm.weight", {cfg.head_dim}, sub_one(lw.k_norm)));
		mat(p + "self_attn.q_proj", qd, d, lw.wq);
		mat(p + "self_attn.k_proj", kvd, d, lw.wk);
		mat(p + "self_attn.v_proj", kvd, d, lw.wv);
		mat(p + "self_attn.o_proj", d, qd, lw.wo);
		mat(p + "mlp.gate_proj", ff, d, lw.wgate);
		mat(p + "mlp.up_proj", ff, d, lw.wup);
		mat(p + "mlp.down_proj", d, ff, lw.wdown);
	}
	write_safetensors(dir / "model.safetensors", ts);
	return true;
}

const KvCacheType kAllKvTypes[] = {
	KvCacheType::F16,  KvCacheType::BF16, KvCacheType::F8_E4M3, KvCacheType::Q8_0,
	KvCacheType::Q4_0, KvCacheType::TQ4,  KvCacheType::TQ3,
};

/* Opens a store from a path, parses its config and checks the Gemma 3 shape was recovered. */
bool open_gemma3(const std::string &path, std::unique_ptr<ModelStore> &store, ModelConfig &cfg)
{
	std::string err;
	if (open_model_store(path, store, &err) != 0 || store->parse_model_config(cfg, &err) != 0) {
		std::fprintf(stderr, "open %s failed: %s\n", path.c_str(), err.c_str());
		return false;
	}
	return cfg.arch == ArchKind::Gemma && cfg.has_qk_norm && cfg.has_post_norms &&
	       cfg.has_any_swa() && cfg.rope_theta_local > 0.0f &&
	       cfg.final_logit_softcap == 0.0f && cfg.attn_logit_softcap == 0.0f;
}

void test_gemma3_formats()
{
	const ModelConfig ref = gemma3_ref_cfg();
	const GemmaW w = make_weights(ref, 303u);

	struct Case {
		const char *name;
		bool gguf;
		WeightKind wk;
		HfKind hk;
		double tol;
	};
	const Case cases[] = {
		{"gguf-F16", true, WeightKind::F16, HfKind::F32, 3e-3},
		{"gguf-Q8_0", true, WeightKind::Q8_0, HfKind::F32, 3e-3},
		{"gguf-Q4_K", true, WeightKind::Q4_K, HfKind::F32, 3e-3},
		{"hf-F32", false, WeightKind::F16, HfKind::F32, 3e-3},
		{"hf-mlx4", false, WeightKind::F16, HfKind::Mlx4, 3e-3},
		{"hf-fp8", false, WeightKind::F16, HfKind::Fp8, 3e-3},
	};
	for (const Case &c : cases) {
		TempDir td(c.name);
		fs::path path;
		if (c.gguf) {
			path = td.path / "model.gguf";
			CHECK(write_gemma3_gguf(path, ref, w, c.wk),
			      std::string(c.name) + ": write gguf");
		} else {
			path = td.path;
			CHECK(write_gemma3_hf(td.path, ref, w, c.hk),
			      std::string(c.name) + ": write hf");
		}
		std::unique_ptr<ModelStore> store;
		ModelConfig cfg{};
		CHECK(open_gemma3(path.string(), store, cfg), std::string(c.name) + ": open store");
		Scenario sc;
		sc.seq_len = 3u * kG3Window + 19u;
		sc.n_decode = 3u;
		expect_parity((std::string("gemma3 ") + c.name).c_str(), *store, cfg, sc, c.tol);
	}
}

void test_gemma3_kv_types()
{
	const ModelConfig ref = gemma3_ref_cfg();
	const GemmaW w = make_weights(ref, 404u);
	TempDir td("kv");
	const fs::path path = td.path / "model.gguf";
	CHECK(write_gemma3_gguf(path, ref, w, WeightKind::F16), "write kv gguf");
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg{};
	CHECK(open_gemma3(path.string(), store, cfg), "open kv gguf");
	for (KvCacheType kt : kAllKvTypes) {
		Scenario sc;
		sc.kv_type = kt;
		sc.seq_len = 3u * kG3Window + 19u;
		sc.n_decode = 3u;
		expect_parity(("gemma3 kv" + std::to_string(static_cast<int>(kt))).c_str(), *store,
		              cfg, sc, kv_tol(kt));
	}
	/* 4-slot batched decode and FlashAttention prefill on the real Gemma 3 geometry. */
	Scenario b;
	b.max_slots = 4u;
	b.seq_len = 3u * kG3Window + 19u;
	b.n_decode = 1u;
	b.batched_tail = true;
	expect_parity("gemma3 batched4", *store, cfg, b, 3e-3);
	Scenario f;
	f.prefill_chunk = 48u;
	f.seq_len = 3u * 48u;
	f.path = MatmulPath::Auto;
	expect_parity("gemma3 flash prefill", *store, cfg, f, 3e-3);
}

/*
 * DualGpuEngine LayerSplit, PrefillDecode and PrefillAccel (Metal + CPU, both orders): greedy
 * tokens equal the single-CPU run.
 */
void test_gemma3_layer_split()
{
	const ModelConfig ref = gemma3_ref_cfg();
	const GemmaW w = make_weights(ref, 505u);
	TempDir td("split");
	const fs::path path = td.path / "model.gguf";
	CHECK(write_gemma3_gguf(path, ref, w, WeightKind::F16), "write split gguf");

	EngineOptions ref_opts{};
	ref_opts.model_path = path.string();
	ref_opts.mode = ExecMode::SingleCpu;
	ref_opts.context_len = 128u;
	ref_opts.prefill_chunk = 5u;
	ref_opts.prefix_cache_slots = 0u;
	ref_opts.temperature = 0.0f;
	ref_opts.matmul_path = MatmulPath::Scalar;

	std::vector<int32_t> prompt;
	for (int i = 0; i < 11; i++)
		prompt.push_back((i * 5 + 1) % static_cast<int>(kG3Vocab - 1u));

	std::string err;
	DualGpuEngine ref_eng;
	RunStats ref_st;
	CHECK(ref_eng.init(ref_opts, &err) == 0 &&
	              ref_eng.generate(prompt, 8u, ref_st, nullptr, &err) == 0,
	      "single-cpu reference: " + err);
	CHECK(ref_st.generated_ids.size() == 8u, "reference generated 8 tokens");

	auto run_case = [&](const EngineOptions &o, const std::string &tag) {
		DualGpuEngine eng;
		RunStats st;
		std::string e;
		CHECK(eng.init(o, &e) == 0 && eng.generate(prompt, 8u, st, nullptr, &e) == 0,
		      tag + ": " + e);
		CHECK(st.generated_ids == ref_st.generated_ids,
		      tag + " greedy tokens diverge from single-cpu");
		std::printf("  gemma3 %-34s greedy tokens match\n", tag.c_str());
	};

	for (bool metal_first : {true, false}) {
		const char *order = metal_first ? "Metal+CPU" : "CPU+Metal";
		const GpuChoice metal = GpuChoice::Metal, cpu = GpuChoice::Cpu;
		for (uint32_t split : {2u, 3u}) {
			EngineOptions o = ref_opts;
			o.mode = ExecMode::LayerSplit;
			o.first_gpu = metal_first ? metal : cpu;
			o.second_gpu = metal_first ? cpu : metal;
			o.split_layer = split;
			o.wire_f32 = true;
			run_case(o, std::string("layer-split ") + order +
			                    " split=" + std::to_string(split));
		}
		{
			EngineOptions o = ref_opts;
			o.mode = ExecMode::PrefillDecode;
			o.prefill_gpu = metal_first ? metal : cpu;
			o.decode_gpu = metal_first ? cpu : metal;
			o.pd_min_prompt_tokens = 0u;
			o.wire_f32 = true;
			run_case(o, std::string("prefill-decode ") + order);
		}
		for (uint32_t split : {2u, 3u}) {
			EngineOptions o = ref_opts;
			o.mode = ExecMode::PrefillAccel;
			o.prefill_gpu = metal_first ? metal : cpu;
			o.decode_gpu = metal_first ? cpu : metal;
			o.split_layer = split;
			o.pd_min_prompt_tokens = 0u;
			o.wire_f32 = true;
			run_case(o, std::string("prefill-accel ") + order +
			                    " split=" + std::to_string(split));
		}
	}
}

/*
 * Gemma 3 host-RAM and persistent .cpx SSD PrefixCache integration on Metal:
 * checkpoint past 2*W (64 tokens), verify RAM hit and cold-restart SSD reload hit past 3*W
 * match uncached single-CPU greedy tokens identically.
 */
void test_gemma3_prefix_cache_ram_and_ssd()
{
	const ModelConfig ref = gemma3_ref_cfg();
	const GemmaW w = make_weights(ref, 606u);
	TempDir td("prefix_cache");
	const fs::path model_path = td.path / "model.gguf";
	const fs::path cache_dir = td.path / "cpx_cache";
	CHECK(write_gemma3_gguf(model_path, ref, w, WeightKind::F16), "write prefix cache gguf");

	/* 64-token shared prefix (> 2*W=48), distinct suffixes reaching 82 tokens (> 3*W=72) */
	std::vector<int32_t> p1(80u), p2(82u);
	for (size_t i = 0u; i < 64u; i++) {
		const int32_t tok = static_cast<int32_t>((i * 7u + 3u) % (kG3Vocab - 1u));
		p1[i] = tok;
		p2[i] = tok;
	}
	for (size_t i = 64u; i < p1.size(); i++)
		p1[i] = static_cast<int32_t>((i * 3u + 5u) % (kG3Vocab - 1u));
	for (size_t i = 64u; i < p2.size(); i++)
		p2[i] = static_cast<int32_t>((i * 11u + 1u) % (kG3Vocab - 1u));

	EngineOptions ref_opts{};
	ref_opts.model_path = model_path.string();
	ref_opts.mode = ExecMode::SingleCpu;
	ref_opts.context_len = 256u;
	ref_opts.prefill_chunk = 16u;
	ref_opts.prefix_cache_slots = 0u;
	ref_opts.temperature = 0.0f;
	ref_opts.matmul_path = MatmulPath::Scalar;

	std::string err;
	RunStats ref_st;
	{
		DualGpuEngine ref_eng;
		CHECK(ref_eng.init(ref_opts, &err) == 0 &&
		              ref_eng.generate(p2, 6u, ref_st, nullptr, &err) == 0,
		      "gemma3 prefix-cache cpu ref: " + err);
		CHECK(ref_st.generated_ids.size() == 6u, "gemma3 prefix-cache ref 6 tokens");
	}

	EngineOptions mo = ref_opts;
	mo.mode = ExecMode::SingleMetal;
	mo.prefix_cache_slots = 4u;
	mo.prefix_cache_disk_mb = 32u;
	mo.prefix_cache_dir = cache_dir.string();

	/* Engine 1: cold prefill p1 with checkpoint at 64, RAM hit on p2, flush to SSD */
	{
		DualGpuEngine eng1;
		CHECK(eng1.init(mo, &err) == 0, "gemma3 prefix-cache eng1 init: " + err);
		CHECK(eng1.prefix_cache_stats().disk_enabled,
		      "gemma3 SingleMetal enables PrefixDiskStore");
		GenerateRequest req1{};
		req1.prompt_ids = p1;
		req1.max_tokens = 2u;
		req1.prefix_checkpoint_pos = 64u;
		RunStats st1;
		CHECK(eng1.generate(req1, st1, nullptr, &err) == 0,
		      "gemma3 prefix-cache p1 cold: " + err);

		RunStats st_ram;
		CHECK(eng1.generate(p2, 6u, st_ram, nullptr, &err) == 0,
		      "gemma3 prefix-cache p2 RAM hit: " + err);
		CHECK(st_ram.prefix_cache_hit && st_ram.cached_prompt_tokens == 64u,
		      "gemma3 Metal RAM prefix cache hit 64-token SWA+full checkpoint");
		CHECK(st_ram.generated_ids == ref_st.generated_ids,
		      "gemma3 Metal RAM prefix cache hit matches single-CPU greedy tokens");
		eng1.shutdown();
	}

	/* Engine 2: cold restart -> restore 64-token hybrid SWA+full checkpoint from .cpx SSD */
	{
		DualGpuEngine eng2;
		CHECK(eng2.init(mo, &err) == 0, "gemma3 prefix-cache eng2 init: " + err);
		RunStats st_ssd;
		CHECK(eng2.generate(p2, 6u, st_ssd, nullptr, &err) == 0,
		      "gemma3 prefix-cache p2 SSD hit: " + err);
		CHECK(st_ssd.prefix_cache_hit && st_ssd.cached_prompt_tokens == 64u,
		      "gemma3 Metal SSD prefix cache hit 64-token SWA+full checkpoint");
		CHECK(eng2.prefix_cache_stats().disk_hits > 0u,
		      "gemma3 Metal SSD prefix cache disk_hits > 0");
		CHECK(st_ssd.generated_ids == ref_st.generated_ids,
		      "gemma3 Metal SSD prefix cache hit matches single-CPU greedy tokens");
		std::printf("  gemma3 prefix-cache RAM+SSD (Metal)      greedy tokens match\n");
	}
}

} /* namespace */

int main()
{
	@autoreleasepool {
		test_gemma1();
		test_gemma2();
		test_gemma3_formats();
		test_gemma3_kv_types();
		test_gemma3_layer_split();
		test_gemma3_prefix_cache_ram_and_ssd();
	}
	std::printf("worst normalized diff: %.3e\n", g_worst);
	if (g_fails != 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_gemma_metal\n");
	return 0;
}
