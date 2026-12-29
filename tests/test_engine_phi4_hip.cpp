/*
 * Cinder: tests/test_engine_phi4_hip.cpp
 *
 * Live R9700 HIP parity of Phi-3 / Phi-4 (ArchKind::Phi3) against the CpuRefBackend oracle:
 *   - Fused QKV (attn_qkv.weight / attn_qkv.bias) and fused gate_up (2*d_ff ffn_up.weight /
 *     ffn_gate_up.weight + ffn_down.bias), verified against split projections.
 *   - Partial RoPE (rotary_dim < head_dim) and LongRoPE short vs. long regime switching
 *     on alloc_state_paged(max_seq_len).
 *   - Scalar attention, FlashAttention prefill (head_dim 64/128/256), Split-K, GQA-grouped Split-K,
 *     eager and HIP Graph decode (indirect kernels), snapshot capture/restore, all 7 KV cache
 *     formats, and 4-slot batched decode.
 *
 * Skips (exit 0) when no live R9700 device is attached unless CINDER_REQUIRE_HIP=1. Honors
 * CINDER_HIP_LIB and CINDER_HSACO like the other live HIP suites.
 */
#include "backend.h"
#include "hip_graph_cache.h"
#include "kv_block_pool.h"
#include "model_config.h"
#include "model_store.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace cinder;

namespace
{

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

std::string env_or(const char *name, const char *fallback)
{
	const char *v = std::getenv(name);
	return (v && v[0]) ? std::string(v) : std::string(fallback);
}

void set_graphs(bool on)
{
	if (on)
		::unsetenv(kHipGraphDisableEnv);
	else
		::setenv(kHipGraphDisableEnv, "1", 1);
}

std::unique_ptr<ComputeBackend> make_hip()
{
	return create_hip_backend(env_or("CINDER_HIP_LIB", ""), env_or("CINDER_HSACO", ""));
}

/* Deterministic synthetic Phi-3 / Phi-4 weights (F32 GGML blocks), fused or split. */
class SyntheticPhiStore : public ModelStore
{
public:
	SyntheticPhiStore(const ModelConfig &cfg, uint32_t seed, bool fused = true,
	                  bool with_bias = true)
	    : cfg_(cfg), state_(seed)
	{
		const uint32_t d = cfg.d_model;
		const uint32_t nh = cfg.n_heads;
		const uint32_t nkvh = cfg.n_kv_heads;
		const uint32_t hd = cfg.head_dim;
		const uint32_t q_dim = nh * hd;
		const uint32_t kv_dim = nkvh * hd;

		add_f32("token_embd.weight", {d, cfg.vocab_size}, 0.15f);
		add_norm("output_norm.weight", {d});
		add_f32("output.weight", {d, cfg.vocab_size}, 0.15f);
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			add_norm(p + "attn_norm.weight", {d});
			add_norm(p + "ffn_norm.weight", {d});

			auto wq = gen_vec(static_cast<size_t>(d) * q_dim, 0.10f);
			auto wk = gen_vec(static_cast<size_t>(d) * kv_dim, 0.10f);
			auto wv = gen_vec(static_cast<size_t>(d) * kv_dim, 0.10f);
			auto bq = gen_vec(q_dim, 0.03f);
			auto bk = gen_vec(kv_dim, 0.03f);
			auto bv = gen_vec(kv_dim, 0.03f);
			if (fused) {
				std::vector<float> qkv;
				qkv.reserve(wq.size() + wk.size() + wv.size());
				qkv.insert(qkv.end(), wq.begin(), wq.end());
				qkv.insert(qkv.end(), wk.begin(), wk.end());
				qkv.insert(qkv.end(), wv.begin(), wv.end());
				add_vec(p + "attn_qkv.weight", {d, q_dim + 2u * kv_dim},
				        std::move(qkv));
				if (with_bias) {
					std::vector<float> bqkv;
					bqkv.reserve(bq.size() + bk.size() + bv.size());
					bqkv.insert(bqkv.end(), bq.begin(), bq.end());
					bqkv.insert(bqkv.end(), bk.begin(), bk.end());
					bqkv.insert(bqkv.end(), bv.begin(), bv.end());
					add_vec(p + "attn_qkv.bias", {q_dim + 2u * kv_dim},
					        std::move(bqkv));
				}
			} else {
				add_vec(p + "attn_q.weight", {d, q_dim}, std::move(wq));
				add_vec(p + "attn_k.weight", {d, kv_dim}, std::move(wk));
				add_vec(p + "attn_v.weight", {d, kv_dim}, std::move(wv));
				if (with_bias) {
					add_vec(p + "attn_q.bias", {q_dim}, std::move(bq));
					add_vec(p + "attn_k.bias", {kv_dim}, std::move(bk));
					add_vec(p + "attn_v.bias", {kv_dim}, std::move(bv));
				}
			}
			add_f32(p + "attn_output.weight", {q_dim, d}, 0.10f);
			if (with_bias)
				add_f32(p + "attn_output.bias", {d}, 0.03f);

			auto wg = gen_vec(static_cast<size_t>(d) * cfg.d_ff, 0.10f);
			auto wu = gen_vec(static_cast<size_t>(d) * cfg.d_ff, 0.10f);
			auto bg = gen_vec(cfg.d_ff, 0.02f);
			auto bu = gen_vec(cfg.d_ff, 0.02f);
			if (fused) {
				std::vector<float> gu;
				gu.reserve(wg.size() + wu.size());
				gu.insert(gu.end(), wg.begin(), wg.end());
				gu.insert(gu.end(), wu.begin(), wu.end());
				add_vec(p + "ffn_up.weight", {d, 2u * cfg.d_ff}, std::move(gu));
				if (with_bias) {
					std::vector<float> bgu;
					bgu.reserve(bg.size() + bu.size());
					bgu.insert(bgu.end(), bg.begin(), bg.end());
					bgu.insert(bgu.end(), bu.begin(), bu.end());
					add_vec(p + "ffn_up.bias", {2u * cfg.d_ff}, std::move(bgu));
				}
			} else {
				add_vec(p + "ffn_gate.weight", {d, cfg.d_ff}, std::move(wg));
				add_vec(p + "ffn_up.weight", {d, cfg.d_ff}, std::move(wu));
				if (with_bias) {
					add_vec(p + "ffn_gate.bias", {cfg.d_ff}, std::move(bg));
					add_vec(p + "ffn_up.bias", {cfg.d_ff}, std::move(bu));
				}
			}
			add_f32(p + "ffn_down.weight", {cfg.d_ff, d}, 0.10f);
			if (with_bias)
				add_f32(p + "ffn_down.bias", {d}, 0.02f);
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
		return (it != views_.end()) ? &it->second : nullptr;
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
	float next_f(float scale)
	{
		state_ = state_ * 1664525u + 1013904223u;
		const float u = static_cast<float>(state_ >> 8) / static_cast<float>(1u << 24);
		return (u * 2.0f - 1.0f) * scale;
	}
	std::vector<float> gen_vec(size_t n, float scale)
	{
		std::vector<float> v(n);
		for (float &x : v)
			x = next_f(scale);
		return v;
	}
	void add_f32(const std::string &name, const std::vector<uint64_t> &dims, float scale)
	{
		uint64_t ne = 1u;
		for (uint64_t x : dims)
			ne *= x;
		add_vec(name, dims, gen_vec(static_cast<size_t>(ne), scale));
	}
	void add_norm(const std::string &name, const std::vector<uint64_t> &dims)
	{
		uint64_t ne = 1u;
		for (uint64_t x : dims)
			ne *= x;
		auto buf = std::make_unique<std::vector<float>>(static_cast<size_t>(ne));
		for (float &v : *buf)
			v = 1.0f + next_f(0.15f);
		register_view(name, dims, std::move(buf));
	}
	void add_vec(const std::string &name, const std::vector<uint64_t> &dims,
	             std::vector<float> vals)
	{
		auto buf = std::make_unique<std::vector<float>>(std::move(vals));
		register_view(name, dims, std::move(buf));
	}
	void register_view(const std::string &name, const std::vector<uint64_t> &dims,
	                   std::unique_ptr<std::vector<float>> buf)
	{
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
	uint32_t state_;
	std::vector<std::unique_ptr<std::vector<float>>> blobs_;
	std::map<std::string, TensorView> views_;
};

struct Scenario {
	const char *name;
	uint32_t n_layers;
	uint32_t hd;
	uint32_t rdim;
	uint32_t nh;
	uint32_t nkv;
	uint32_t seq_len;
	uint32_t chunk;
	uint32_t orig_ctx;
	uint32_t max_seq;
	uint32_t n_decode;
};

ModelConfig make_cfg(const Scenario &sc)
{
	ModelConfig cfg{};
	cfg.arch = ArchKind::Phi3;
	cfg.vocab_size = 64u;
	cfg.n_layers = sc.n_layers;
	cfg.d_model = 64u;
	cfg.d_ff = 128u;
	cfg.n_heads = sc.nh;
	cfg.n_kv_heads = sc.nkv;
	cfg.head_dim = sc.hd;
	cfg.rotary_dim = sc.rdim;
	cfg.max_seq_len = sc.max_seq;
	cfg.rope_theta = 10000.0f;
	cfg.rope_neox = true;
	cfg.rms_eps = 1e-5f;
	cfg.tied_embeddings = false;
	cfg.has_qkv_bias = true;
	cfg.ffn_act = FfnActivation::SwiGlu;

	RopeScalingParams rs{};
	rs.type = RopeScalingType::LongRope;
	rs.orig_ctx = sc.orig_ctx;
	rs.longrope_max_pos = std::max(sc.max_seq, sc.orig_ctx * 2u);
	const uint32_t half_r = sc.rdim / 2u;
	rs.short_factors.resize(half_r);
	rs.long_factors.resize(half_r);
	for (uint32_t i = 0u; i < half_r; i++) {
		rs.short_factors[i] = 1.0f + 0.125f * static_cast<float>(i);
		rs.long_factors[i] = 2.0f + 0.5f * static_cast<float>(i);
	}
	cfg.rope_scaling = std::move(rs);
	return cfg;
}

int tok_at(uint32_t i, uint32_t vocab, uint32_t salt)
{
	return static_cast<int>((i * 11u + 3u + salt * 5u) % vocab);
}

float tolerance_for(KvCacheType t)
{
	switch (t) {
	case KvCacheType::F16:
		return 4e-3f;
	case KvCacheType::BF16:
	case KvCacheType::Q8_0:
		return 2e-2f;
	default:
		return 8e-2f;
	}
}

float rel_diff(const std::vector<float> &got, const std::vector<float> &ref)
{
	float scale = 1.0f, worst = 0.0f;
	for (float v : ref)
		scale = std::max(scale, std::fabs(v));
	for (size_t i = 0; i < ref.size() && i < got.size(); i++) {
		if (!std::isfinite(got[i]))
			return INFINITY;
		worst = std::max(worst, std::fabs(got[i] - ref[i]));
	}
	return worst / scale;
}

int load_and_alloc(ComputeBackend &be, const SyntheticPhiStore &store, const ModelConfig &cfg,
                   uint32_t max_seq, uint32_t slots, uint32_t chunk, KvCacheType kv)
{
	int rc = be.load_model(store, cfg, 0u, cfg.n_layers, true, true);
	if (rc != 0)
		return rc;
	KvPoolConfig pc{};
	pc.max_seq_len = max_seq;
	pc.max_slots = slots;
	pc.kv_pool_tokens = 0u;
	pc.kv_type_k = kv;
	pc.kv_type_v = kv;
	pc.prefill_chunk = chunk;
	return be.alloc_state_paged(pc);
}

int prefill(ComputeBackend &be, const ModelConfig &cfg, uint32_t slot,
            const std::vector<int32_t> &tokens, uint32_t chunk)
{
	uint32_t pos = 0u;
	while (pos < tokens.size()) {
		const uint32_t n =
			std::min<uint32_t>(chunk, static_cast<uint32_t>(tokens.size()) - pos);
		int rc = be.embed_tokens(tokens.data() + pos, n);
		if (rc == 0)
			rc = be.run_layer_range_slot(0u, cfg.n_layers, slot, pos, n);
		if (rc != 0)
			return rc;
		pos += n;
	}
	return 0;
}

int decode_one(ComputeBackend &be, const ModelConfig &cfg, uint32_t slot, uint32_t pos, int32_t tok,
               std::vector<float> &logits)
{
	logits.assign(cfg.vocab_size, 0.0f);
	int rc = be.embed_tokens(&tok, 1u);
	if (rc == 0)
		rc = be.run_layer_range_slot(0u, cfg.n_layers, slot, pos, 1u);
	if (rc == 0)
		rc = be.final_norm_and_lm_head(1u, true, logits.data());
	return rc;
}

void run_scenario(const Scenario &sc, KvCacheType kv, bool graphs)
{
	const ModelConfig cfg = make_cfg(sc);
	SyntheticPhiStore store(cfg, 7373u + sc.hd, /*fused=*/true, /*with_bias=*/true);
	char label[160];
	std::snprintf(label, sizeof(label), "%s kv=%u graphs=%d", sc.name,
	              static_cast<unsigned>(kv), graphs ? 1 : 0);

	auto cpu = create_cpu_backend();
	if (load_and_alloc(*cpu, store, cfg, sc.max_seq, 4u, sc.chunk, kv) != 0)
		return;

	set_graphs(graphs);
	auto hip = make_hip();
	CHECK(hip != nullptr, "create HIP backend");
	if (!hip)
		return;
	const int arc = load_and_alloc(*hip, store, cfg, sc.max_seq, 4u, sc.chunk, kv);
	if (arc != 0) {
		std::fprintf(stderr, "  [%s] HIP load/alloc rc=%d\n", label, arc);
		CHECK(false, "HIP load + alloc state");
		return;
	}

	std::vector<int32_t> toks(sc.seq_len);
	for (uint32_t i = 0u; i < sc.seq_len; i++)
		toks[i] = tok_at(i, cfg.vocab_size, 0u);
	const float tol = tolerance_for(kv);

	CHECK(prefill(*cpu, cfg, 0u, toks, sc.chunk) == 0, "cpu prefill");
	CHECK(prefill(*hip, cfg, 0u, toks, sc.chunk) == 0, "hip prefill");

	{
		const uint32_t n_last = sc.seq_len - ((sc.seq_len - 1u) / sc.chunk) * sc.chunk;
		std::vector<float> hc(static_cast<size_t>(n_last) * cfg.d_model),
			hh(static_cast<size_t>(n_last) * cfg.d_model);
		CHECK(cpu->extract_last_hidden(n_last, hc.data()) == 0, "cpu extract_last_hidden");
		CHECK(hip->extract_last_hidden(n_last, hh.data()) == 0, "hip extract_last_hidden");
		const std::vector<float> rc(hc.end() - cfg.d_model, hc.end());
		const std::vector<float> rh(hh.end() - cfg.d_model, hh.end());
		const float d = rel_diff(rh, rc);
		if (!(d <= tol)) {
			std::fprintf(stderr, "  [%s] last hidden: rel diff %.5f > %.5f\n", label, d,
			             tol);
			CHECK(false, "HIP last hidden matches CPU oracle");
		}
	}

	for (uint32_t i = 0u; i < sc.n_decode; i++) {
		std::vector<float> lc, lh;
		const int32_t t = tok_at(sc.seq_len + i, cfg.vocab_size, 1u);
		CHECK(decode_one(*cpu, cfg, 0u, sc.seq_len + i, t, lc) == 0, "cpu decode");
		CHECK(decode_one(*hip, cfg, 0u, sc.seq_len + i, t, lh) == 0, "hip decode");
		const float d = rel_diff(lh, lc);
		if (!(d <= tol)) {
			std::fprintf(stderr, "  [%s] decode step %u: rel diff %.5f > %.5f\n", label,
			             i, d, tol);
			CHECK(false, "HIP decode logits match CPU oracle");
		}
	}

	/* Snapshot capture/restore parity. */
	{
		const uint32_t cur = sc.seq_len + sc.n_decode;
		StateSnapshot snap;
		CHECK(hip->capture_state_snapshot_slot(0u, cur, 0u, snap) == 0,
		      "hip capture snapshot");
		CHECK(hip->restore_state_snapshot_slot(1u, snap, cur, 0u) == 0,
		      "hip restore snapshot");
		std::vector<float> l0, l1, lc;
		const int32_t t = tok_at(cur, cfg.vocab_size, 2u);
		CHECK(decode_one(*hip, cfg, 0u, cur, t, l0) == 0, "hip decode slot 0");
		CHECK(decode_one(*hip, cfg, 1u, cur, t, l1) == 0, "hip decode slot 1");
		CHECK(decode_one(*cpu, cfg, 0u, cur, t, lc) == 0, "cpu decode slot 0");
		CHECK(rel_diff(l1, l0) <= tol, "restored slot continues like captured slot");
		CHECK(rel_diff(l1, lc) <= tol, "restored slot matches CPU oracle");
	}

	/* 4-slot batched decode parity. */
	{
		const uint32_t lens[4] = {sc.seq_len + sc.n_decode + 1u, sc.seq_len / 2u + 3u,
		                          sc.seq_len / 3u + 5u, sc.seq_len - 7u};
		for (uint32_t s = 2u; s < 4u; s++) {
			std::vector<int32_t> t(lens[s]);
			for (uint32_t i = 0u; i < lens[s]; i++)
				t[i] = tok_at(i, cfg.vocab_size, s);
			CHECK(prefill(*cpu, cfg, s, t, sc.chunk) == 0, "cpu prefill batch slot");
			CHECK(prefill(*hip, cfg, s, t, sc.chunk) == 0, "hip prefill batch slot");
		}
		std::vector<int32_t> t1(lens[1]);
		for (uint32_t i = 0u; i < lens[1]; i++)
			t1[i] = tok_at(i, cfg.vocab_size, 1u);
		cpu->reset_slot(1u);
		hip->reset_slot(1u);
		CHECK(prefill(*cpu, cfg, 1u, t1, sc.chunk) == 0, "cpu prefill batch slot 1");
		CHECK(prefill(*hip, cfg, 1u, t1, sc.chunk) == 0, "hip prefill batch slot 1");

		BatchItem items[4];
		int32_t btoks[4];
		for (uint32_t s = 0u; s < 4u; s++) {
			items[s] = BatchItem{s, lens[s]};
			btoks[s] = tok_at(lens[s], cfg.vocab_size, 3u);
		}
		std::vector<float> bc(4u * cfg.vocab_size), bh(4u * cfg.vocab_size);
		CHECK(cpu->embed_tokens(btoks, 4u) == 0 &&
		              cpu->run_layer_range_batched(0u, cfg.n_layers, items, 4u) == 0 &&
		              cpu->final_norm_and_lm_head(4u, false, bc.data()) == 0,
		      "cpu batched decode");
		CHECK(hip->embed_tokens(btoks, 4u) == 0 &&
		              hip->run_layer_range_batched(0u, cfg.n_layers, items, 4u) == 0 &&
		              hip->final_norm_and_lm_head(4u, false, bh.data()) == 0,
		      "hip batched decode");
		for (uint32_t s = 0u; s < 4u; s++) {
			const std::vector<float> rc(
				bc.begin() + static_cast<ptrdiff_t>(s) * cfg.vocab_size,
				bc.begin() + static_cast<ptrdiff_t>(s + 1u) * cfg.vocab_size);
			const std::vector<float> rh(
				bh.begin() + static_cast<ptrdiff_t>(s) * cfg.vocab_size,
				bh.begin() + static_cast<ptrdiff_t>(s + 1u) * cfg.vocab_size);
			const float d = rel_diff(rh, rc);
			if (!(d <= tol)) {
				std::fprintf(stderr,
				             "  [%s] batched slot %u: rel diff %.5f > %.5f\n",
				             label, s, d, tol);
				CHECK(false, "HIP batched decode logits match CPU oracle");
			}
		}
	}
}

void run_fused_vs_split_and_longrope_regime_check()
{
	const Scenario sc{"phi3-longrope-switch", 2u, 32u, 16u, 4u, 2u, 24u, 16u, 64u, 256u, 2u};
	const ModelConfig cfg = make_cfg(sc);
	SyntheticPhiStore fused_store(cfg, 8888u, /*fused=*/true, /*with_bias=*/true);
	SyntheticPhiStore split_store(cfg, 8888u, /*fused=*/false, /*with_bias=*/true);

	set_graphs(false);
	auto hip_fused = make_hip();
	auto hip_split = make_hip();
	CHECK(hip_fused != nullptr && hip_split != nullptr, "create HIP backends for fused/split");
	if (!hip_fused || !hip_split)
		return;

	std::vector<int32_t> toks(sc.seq_len);
	for (uint32_t i = 0u; i < sc.seq_len; i++)
		toks[i] = tok_at(i, cfg.vocab_size, 0u);

	/* Short regime (max_seq_len = 64 <= orig_ctx = 64). */
	CHECK(load_and_alloc(*hip_fused, fused_store, cfg, 64u, 1u, sc.chunk, KvCacheType::F16) ==
	              0,
	      "load/alloc fused short");
	CHECK(load_and_alloc(*hip_split, split_store, cfg, 64u, 1u, sc.chunk, KvCacheType::F16) ==
	              0,
	      "load/alloc split short");
	CHECK(prefill(*hip_fused, cfg, 0u, toks, sc.chunk) == 0, "prefill fused short");
	CHECK(prefill(*hip_split, cfg, 0u, toks, sc.chunk) == 0, "prefill split short");
	std::vector<float> lf_short, ls_short;
	CHECK(decode_one(*hip_fused, cfg, 0u, sc.seq_len, 7, lf_short) == 0, "decode fused short");
	CHECK(decode_one(*hip_split, cfg, 0u, sc.seq_len, 7, ls_short) == 0, "decode split short");
	CHECK(rel_diff(lf_short, ls_short) <= 4e-3f,
	      "HIP fused QKV/gate_up matches split projections (short regime)");

	/* Long regime re-allocation (max_seq_len = 256 > orig_ctx = 64). */
	KvPoolConfig long_pc{};
	long_pc.max_seq_len = 256u;
	long_pc.max_slots = 1u;
	long_pc.kv_type_k = KvCacheType::F16;
	long_pc.kv_type_v = KvCacheType::F16;
	long_pc.prefill_chunk = sc.chunk;
	CHECK(hip_fused->alloc_state_paged(long_pc) == 0, "realloc fused long");
	CHECK(hip_split->alloc_state_paged(long_pc) == 0, "realloc split long");
	CHECK(prefill(*hip_fused, cfg, 0u, toks, sc.chunk) == 0, "prefill fused long");
	CHECK(prefill(*hip_split, cfg, 0u, toks, sc.chunk) == 0, "prefill split long");
	std::vector<float> lf_long, ls_long;
	CHECK(decode_one(*hip_fused, cfg, 0u, sc.seq_len, 7, lf_long) == 0, "decode fused long");
	CHECK(decode_one(*hip_split, cfg, 0u, sc.seq_len, 7, ls_long) == 0, "decode split long");
	CHECK(rel_diff(lf_long, ls_long) <= 4e-3f,
	      "HIP fused QKV/gate_up matches split projections (long regime)");
	CHECK(rel_diff(lf_short, lf_long) > 1e-3f,
	      "LongRoPE short vs. long regime produces distinct logits on live R9700");
}

} /* namespace */

int main()
{
	{
		auto probe = make_hip();
		if (!probe) {
			const char *req = std::getenv("CINDER_REQUIRE_HIP");
			if (req && req[0] && std::strcmp(req, "0") != 0) {
				std::fprintf(stderr, "[FAIL] CINDER_REQUIRE_HIP=1 set but no live "
				                     "R9700 HIP device is available\n");
				return 1;
			}
			std::printf("[SKIP] No live R9700 HIP device available (set "
			            "CINDER_REQUIRE_HIP=1 to fail).\n");
			return 0;
		}
	}

	const KvCacheType all_types[] = {KvCacheType::F16,  KvCacheType::BF16, KvCacheType::F8_E4M3,
	                                 KvCacheType::Q8_0, KvCacheType::Q4_0, KvCacheType::TQ4,
	                                 KvCacheType::TQ3};
	const KvCacheType quick_types[] = {KvCacheType::F16, KvCacheType::Q8_0};

	/* Short LongRoPE regime across all 7 KV cache types, eager & HIP Graph decode. */
	const Scenario s_short{"phi3-short", 2u, 32u, 16u, 4u, 2u, 45u, 16u, 128u, 128u, 4u};
	for (const bool graphs : {false, true}) {
		for (KvCacheType kv : all_types)
			run_scenario(s_short, kv, graphs);
	}
	std::printf(
		"  [done] Phi-3/4 short LongRoPE (7 KV types, partial RoPE, eager + HIP Graph)\n");

	/* Long LongRoPE regime (> orig_ctx) + fused vs. split verification. */
	const Scenario s_long{"phi3-long", 2u, 32u, 16u, 4u, 2u, 45u, 16u, 32u, 256u, 4u};
	for (const bool graphs : {false, true}) {
		for (KvCacheType kv : quick_types)
			run_scenario(s_long, kv, graphs);
	}
	run_fused_vs_split_and_longrope_regime_check();
	std::printf("  [done] Phi-3/4 long LongRoPE + fused vs. split parity\n");

	/* FlashAttention prefill (head_dim 64, 128, 256) with partial RoPE. */
	for (const uint32_t hd : {64u, 128u, 256u}) {
		const Scenario fa{"phi3-flash", 2u, hd, hd / 2u, 2u, 2u, 99u, 80u, 64u, 512u, 3u};
		for (KvCacheType kv : quick_types)
			run_scenario(fa, kv, false);
	}
	std::printf("  [done] Phi-3/4 FlashAttention prefill (hd 64/128/256, partial RoPE)\n");

	/* Split-K and GQA-grouped Split-K with eager & HIP Graph decode. */
	const Scenario sk{"phi3-splitk", 2u, 32u, 16u, 2u, 2u, 700u, 128u, 512u, 1024u, 3u};
	const Scenario sk_gqa{"phi3-splitk-gqa", 2u, 64u, 32u, 4u, 2u, 700u, 128u, 512u, 1024u, 3u};
	for (const bool graphs : {false, true}) {
		for (KvCacheType kv : quick_types) {
			run_scenario(sk, kv, graphs);
			run_scenario(sk_gqa, kv, graphs);
		}
	}
	std::printf("  [done] Phi-3/4 Split-K + GQA Split-K + HIP Graph\n");

	if (g_failures > 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_phi4_hip\n");
	return 0;
}
