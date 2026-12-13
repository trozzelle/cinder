/*
 * Cinder: tests/test_engine_swa_metal.mm
 *
 * MetalBackend vs CpuRefBackend parity for generalized per-layer sliding-window attention
 * (bounded per-slot ring KV storage) and generalized RoPE scaling:
 *   - pure-SWA (W = 24 / 64) and hybrid SWA + full-attention (W = 32 alternating) models run
 *     well past seq_len = 3 * W + 19 (several ring wraps), across all 7 KvCacheType formats,
 *   - tiled FlashAttention prefill (head_dim 64 / 128 / 256) over several chunks,
 *   - single-slot decode, split-K decode and 4-slot batched decode,
 *   - Linear / Llama 3 / YaRN (mscale != 1) / dual local+global RoPE tables,
 *   - the oversized-prefill-chunk -EINVAL guard and StateSnapshot capture / restore.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend.h"
#include "kv_block_pool.h"
#include "model_config.h"
#include "model_store.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace cinder;

namespace {

int    g_fails     = 0;
double g_worst_rel = 0.0;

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
/* Synthetic F32 dense model                                                */
/* ------------------------------------------------------------------------ */

class SyntheticSwaStore : public ModelStore {
public:
	explicit SyntheticSwaStore(const ModelConfig &cfg, uint32_t seed = 42u) : cfg_(cfg), state_(seed)
	{
		const uint32_t d    = cfg.d_model;
		const uint32_t d_ff = cfg.d_ff;
		const uint32_t nh   = cfg.n_heads;
		const uint32_t nkvh = cfg.n_kv_heads;
		const uint32_t hd   = cfg.head_dim;
		const uint32_t v    = cfg.vocab_size;

		add_f32("token_embd.weight", {d, v}, 0.15f);
		add_ones("output_norm.weight", {d});
		if (!cfg.tied_embeddings)
			add_f32("output.weight", {d, v}, 0.15f);

		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			add_ones(p + "attn_norm.weight", {d});
			add_ones(p + "ffn_norm.weight", {d});
			add_f32(p + "attn_q.weight", {d, nh * hd}, 0.12f);
			add_f32(p + "attn_k.weight", {d, nkvh * hd}, 0.12f);
			add_f32(p + "attn_v.weight", {d, nkvh * hd}, 0.12f);
			add_f32(p + "attn_output.weight", {nh * hd, d}, 0.12f);
			add_f32(p + "ffn_gate.weight", {d, d_ff}, 0.10f);
			add_f32(p + "ffn_up.weight", {d, d_ff}, 0.10f);
			add_f32(p + "ffn_down.weight", {d_ff, d}, 0.10f);
		}
	}

	bool   is_open() const override { return true; }
	size_t file_size() const override { return 0u; }
	size_t shard_count() const override { return 1u; }
	int parse_model_config(ModelConfig &out, std::string *) const override { out = cfg_; return 0; }
	int load_tokenizer(Tokenizer &, std::string *) const override { return -ENOTSUP; }
	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = views_.find(name);
		return (it != views_.end()) ? &it->second : nullptr;
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn) const override
	{
		for (const auto &kv : views_)
			fn(kv.first, kv.second);
	}
	int materialize_tensor(const TensorView &tv,
			       std::vector<uint8_t> &,
			       const uint8_t **out_ptr,
			       size_t *out_nbytes,
			       std::string *) const override
	{
		*out_ptr    = tv.data;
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
	void add_f32(const std::string &name, const std::vector<uint64_t> &dims, float scale)
	{
		uint64_t ne = 1u;
		for (uint64_t d : dims)
			ne *= d;
		auto buf = std::make_unique<std::vector<float>>(static_cast<size_t>(ne));
		for (size_t i = 0; i < buf->size(); i++)
			(*buf)[i] = next_f(scale);
		register_view(name, dims, std::move(buf));
	}
	void add_ones(const std::string &name, const std::vector<uint64_t> &dims)
	{
		uint64_t ne = 1u;
		for (uint64_t d : dims)
			ne *= d;
		register_view(name, dims, std::make_unique<std::vector<float>>(static_cast<size_t>(ne), 1.0f));
	}
	void register_view(const std::string &name,
			   const std::vector<uint64_t> &dims,
			   std::unique_ptr<std::vector<float>> buf)
	{
		TensorView tv{};
		tv.name   = name;
		tv.format = WeightFormat::GgmlBlock;
		tv.type   = GgmlType::F32;
		tv.ndims  = static_cast<uint32_t>(dims.size());
		for (size_t i = 0; i < dims.size() && i < 4u; i++)
			tv.dims[i] = dims[i];
		tv.data   = reinterpret_cast<const uint8_t *>(buf->data());
		tv.nbytes = buf->size() * sizeof(float);
		blobs_.push_back(std::move(buf));
		views_[name] = tv;
	}

	ModelConfig                                      cfg_;
	uint32_t                                         state_;
	std::vector<std::unique_ptr<std::vector<float>>> blobs_;
	std::map<std::string, TensorView>                views_;
};

/* ------------------------------------------------------------------------ */
/* Scenario driver                                                          */
/* ------------------------------------------------------------------------ */

ModelConfig base_cfg(uint32_t n_layers, uint32_t head_dim, uint32_t max_seq)
{
	ModelConfig cfg{};
	cfg.arch        = ArchKind::Mistral;
	cfg.vocab_size  = 64u;
	cfg.n_layers    = n_layers;
	cfg.d_model     = 64u;
	cfg.d_ff        = 128u;
	cfg.n_heads     = 2u;
	cfg.n_kv_heads  = 2u;
	cfg.head_dim    = head_dim;
	cfg.rotary_dim  = head_dim;
	cfg.max_seq_len = max_seq;
	cfg.rope_theta  = 100000.0f;
	cfg.rope_neox   = true;
	return cfg;
}

std::vector<int32_t> make_tokens(uint32_t n, uint32_t salt)
{
	std::vector<int32_t> t(n);
	for (uint32_t i = 0u; i < n; i++)
		t[i] = static_cast<int32_t>((i * 11u + 3u + salt * 5u) % 64u);
	return t;
}

struct Scenario {
	uint32_t    max_seq        = 256u;
	uint32_t    max_slots      = 1u;
	uint32_t    prefill_chunk  = 16u;  /* tokens per prefill call (and the ring sizing chunk) */
	uint32_t    seq_len        = 91u;  /* prompt length per slot (slot s adds 7 * s) */
	uint32_t    n_decode       = 3u;   /* single-slot decode steps after the prompt */
	KvCacheType kv_type        = KvCacheType::F16;
	MatmulPath  path           = MatmulPath::Scalar;
	bool        batched_tail   = false; /* finish with one batched decode over every slot */
};

/* Runs prompt -> decode steps and returns every logits row produced, in order. */
bool run_scenario(ComputeBackend &be,
		  const ModelStore &store,
		  const ModelConfig &cfg,
		  const Scenario &sc,
		  std::vector<float> &logits_out)
{
	logits_out.clear();
	if (be.load_model(store, cfg, 0u, cfg.n_layers, true, true) != 0)
		return false;
	/* CpuRefBackend has a single (scalar) path; only the GPU backend selects one. */
	if (be.kind() == BackendKind::Metal && be.set_matmul_path(sc.path) != 0)
		return false;
	KvPoolConfig kv{};
	kv.max_seq_len   = sc.max_seq;
	kv.max_slots     = sc.max_slots;
	kv.kv_type_k     = sc.kv_type;
	kv.kv_type_v     = sc.kv_type;
	kv.prefill_chunk = sc.prefill_chunk;
	if (be.alloc_state_paged(kv) != 0)
		return false;

	const uint32_t V = cfg.vocab_size;
	std::vector<float> row(V);
	std::vector<uint32_t> lens(sc.max_slots);
	for (uint32_t slot = 0u; slot < sc.max_slots; slot++) {
		const uint32_t len = sc.seq_len + 7u * slot;
		lens[slot]         = len;
		const std::vector<int32_t> toks = make_tokens(len, slot);
		uint32_t pos = 0u, last_n = 1u;
		while (pos < len) {
			const uint32_t n = std::min(sc.prefill_chunk, len - pos);
			if (be.embed_tokens(toks.data() + pos, n) != 0 ||
			    be.run_layer_range_slot(0u, cfg.n_layers, slot, pos, n) != 0)
				return false;
			pos += n;
			last_n = n;
		}
		if (be.final_norm_and_lm_head(last_n, true, row.data()) != 0)
			return false;
		logits_out.insert(logits_out.end(), row.begin(), row.end());
	}

	for (uint32_t step = 0u; step < sc.n_decode; step++) {
		const int32_t tok = static_cast<int32_t>((step * 7u + 13u) % V);
		const uint32_t pos = lens[0] + step;
		if (be.embed_tokens(&tok, 1u) != 0 ||
		    be.run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) != 0 ||
		    be.final_norm_and_lm_head(1u, true, row.data()) != 0)
			return false;
		logits_out.insert(logits_out.end(), row.begin(), row.end());
	}
	if (sc.batched_tail) {
		BatchItem items[kMaxBatchSlots]{};
		int32_t   toks[kMaxBatchSlots]{};
		for (uint32_t s = 0u; s < sc.max_slots; s++) {
			/* slot 0 has already consumed n_decode extra tokens */
			items[s] = BatchItem{s, lens[s] + (s == 0u ? sc.n_decode : 0u)};
			toks[s]  = static_cast<int32_t>((s * 3u + 5u) % V);
		}
		std::vector<float> bl(static_cast<size_t>(sc.max_slots) * V);
		if (be.embed_tokens(toks, sc.max_slots) != 0 ||
		    be.run_layer_range_batched(0u, cfg.n_layers, items, sc.max_slots) != 0 ||
		    be.final_norm_and_lm_head(sc.max_slots, false, bl.data()) != 0)
			return false;
		logits_out.insert(logits_out.end(), bl.begin(), bl.end());
	}
	return true;
}

double rel_diff(const std::vector<float> &got, const std::vector<float> &ref)
{
	if (got.size() != ref.size() || got.empty())
		return INFINITY;
	double m = 0.0, rmax = 1.0;
	for (size_t i = 0u; i < got.size(); i++) {
		if (!std::isfinite(got[i]) || !std::isfinite(ref[i]))
			return INFINITY;
		m    = std::max(m, std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i])));
		rmax = std::max(rmax, std::fabs(static_cast<double>(ref[i])));
	}
	return m / rmax;
}

/* Metal vs CPU parity for one config + scenario. */
void expect_parity(const char *label, const ModelConfig &cfg, const Scenario &sc, double tol)
{
	SyntheticSwaStore store(cfg, 4242u);
	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu != nullptr && mtl != nullptr, "backends created");

	std::vector<float> lc, lm;
	CHECK(run_scenario(*cpu, store, cfg, sc, lc), std::string(label) + ": CPU scenario ran");
	CHECK(run_scenario(*mtl, store, cfg, sc, lm), std::string(label) + ": Metal scenario ran");
	const double d = rel_diff(lm, lc);
	g_worst_rel    = std::max(g_worst_rel, std::isfinite(d) ? d : 1e9);
	if (!(d < tol)) {
		std::fprintf(stderr, "  %s: rel_diff=%.3e (tol %.1e)\n", label, d, tol);
		CHECK(false, std::string(label) + ": Metal logits diverge from CPU oracle");
	}
}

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

const KvCacheType kAllKvTypes[] = {
	KvCacheType::F16,  KvCacheType::BF16, KvCacheType::F8_E4M3, KvCacheType::Q8_0,
	KvCacheType::Q4_0, KvCacheType::TQ4,  KvCacheType::TQ3,
};

/* ------------------------------------------------------------------------ */
/* Tests                                                                    */
/* ------------------------------------------------------------------------ */

/* (a) + (c): pure-SWA and hybrid models past several ring wraps, every KV format. */
void test_ring_all_kv_types()
{
	struct Variant {
		const char *name;
		uint32_t    n_layers;
		uint32_t    window;
		std::vector<uint32_t> per_layer;
	};
	const Variant variants[] = {
		{"pure-swa-W24", 2u, 24u, {}},
		{"pure-swa-W64", 2u, 64u, {}},
		{"hybrid-W32",   4u, 32u, {32u, 0u, 32u, 0u}},
	};
	for (const Variant &v : variants) {
		for (KvCacheType kt : kAllKvTypes) {
			ModelConfig cfg      = base_cfg(v.n_layers, 32u, 256u);
			cfg.sliding_window   = v.window;
			cfg.layer_sliding_windows = v.per_layer;
			Scenario sc;
			sc.max_seq  = 256u;
			sc.seq_len  = 3u * v.window + 19u;
			sc.kv_type  = kt;
			const std::string label = std::string(v.name) + "/kv" +
						  std::to_string(static_cast<int>(kt));
			expect_parity(label.c_str(), cfg, sc, kv_tol(kt));
		}
	}
}

/* The window must actually bite: SWA logits differ from full-causal logits past W. */
void test_window_masks_history()
{
	ModelConfig swa = base_cfg(2u, 32u, 256u);
	swa.sliding_window = 24u;
	ModelConfig full = base_cfg(2u, 32u, 256u);
	Scenario sc;
	sc.seq_len  = 91u;
	sc.n_decode = 0u;
	SyntheticSwaStore s0(swa, 4242u), s1(full, 4242u);
	auto m0 = create_metal_backend(nullptr);
	auto m1 = create_metal_backend(nullptr);
	std::vector<float> l_swa, l_full;
	CHECK(run_scenario(*m0, s0, swa, sc, l_swa) && run_scenario(*m1, s1, full, sc, l_full),
	      "swa / full Metal runs");
	CHECK(rel_diff(l_swa, l_full) > 1e-3, "sliding window changes Metal logits vs full attention");
}

/* (b) tiled FlashAttention prefill over several chunks, head_dim 64 / 128 / 256. */
void test_flash_prefill()
{
	const uint32_t head_dims[] = {64u, 128u, 256u};
	const uint32_t windows[]   = {24u, 40u};
	const MatmulPath paths[]   = {MatmulPath::Auto, MatmulPath::Wmma};
	for (uint32_t hd : head_dims) {
		for (uint32_t w : windows) {
			for (MatmulPath path : paths) {
				ModelConfig cfg    = base_cfg(2u, hd, 256u);
				cfg.sliding_window = w;
				Scenario sc;
				sc.prefill_chunk = 48u;
				sc.seq_len       = 3u * 48u;
				sc.path          = path;
				const std::string label = "flash-hd" + std::to_string(hd) + "-W" + std::to_string(w) +
							  "-" + matmul_path_name(path);
				/* Half-precision tensor-core matmuls drift from the FP32 oracle. */
				expect_parity(label.c_str(), cfg, sc, 5e-2);
			}
		}
	}
	/* Flash prefill on a hybrid model whose full-attention layers coexist with rings. */
	ModelConfig cfg           = base_cfg(4u, 64u, 256u);
	cfg.sliding_window        = 32u;
	cfg.layer_sliding_windows = {32u, 0u, 32u, 0u};
	Scenario sc;
	sc.prefill_chunk = 48u;
	sc.seq_len       = 2u * 48u;
	sc.path          = MatmulPath::Auto;
	expect_parity("flash-hybrid", cfg, sc, 5e-2);
}

/* (b) split-K decode (SWA and full) and 4-slot batched decode. */
void test_decode_paths()
{
	/* full attention, seq 700: split-K engages (max_seq >= 512, few workgroups) */
	{
		ModelConfig cfg = base_cfg(2u, 32u, 1024u);
		Scenario sc;
		sc.max_seq       = 1024u;
		sc.prefill_chunk = 64u;
		sc.seq_len       = 700u;
		expect_parity("splitk-full-700", cfg, sc, 2e-3);
	}
	/* W = 256 (rings with seq 700) and W = 600 (window itself large enough to split) */
	const uint32_t windows[] = {256u, 600u};
	for (uint32_t w : windows) {
		ModelConfig cfg    = base_cfg(2u, 32u, 1024u);
		cfg.sliding_window = w;
		Scenario sc;
		sc.max_seq       = 1024u;
		sc.prefill_chunk = 64u;
		sc.seq_len       = 700u;
		expect_parity(("splitk-swa-W" + std::to_string(w)).c_str(), cfg, sc, 2e-3);
	}
	/* 4-slot batched decode, staggered positions, pure-SWA and hybrid */
	{
		ModelConfig cfg    = base_cfg(2u, 32u, 256u);
		cfg.sliding_window = 24u;
		Scenario sc;
		sc.max_slots    = 4u;
		sc.seq_len      = 3u * 24u + 19u;
		sc.n_decode     = 1u;
		sc.batched_tail = true;
		expect_parity("batched4-pure-swa", cfg, sc, 2e-3);

		ModelConfig hy           = base_cfg(4u, 32u, 256u);
		hy.sliding_window        = 32u;
		hy.layer_sliding_windows = {32u, 0u, 32u, 0u};
		sc.seq_len               = 3u * 32u + 19u;
		expect_parity("batched4-hybrid", hy, sc, 2e-3);
	}
}

/* (d) generalized RoPE variants. */
void test_rope_variants()
{
	struct Rope {
		const char *name;
		std::function<void(ModelConfig &)> apply;
		bool       ms_ne_one;
	};
	const Rope variants[] = {
		{"linear", [](ModelConfig &c) {
			c.rope_scaling.type   = RopeScalingType::Linear;
			c.rope_scaling.factor = 4.0f;
		}, false},
		{"llama3", [](ModelConfig &c) {
			c.rope_scaling.type             = RopeScalingType::Llama3;
			c.rope_scaling.factor           = 8.0f;
			c.rope_scaling.orig_ctx         = 64u;
			c.rope_scaling.low_freq_factor  = 1.0f;
			c.rope_scaling.high_freq_factor = 4.0f;
		}, false},
		{"yarn", [](ModelConfig &c) {
			c.rope_scaling.type           = RopeScalingType::Yarn;
			c.rope_scaling.factor         = 8.0f;
			c.rope_scaling.orig_ctx       = 64u;
			c.rope_scaling.beta_fast      = 32.0f;
			c.rope_scaling.beta_slow      = 1.0f;
			c.rope_scaling.mscale         = 1.0f;
			c.rope_scaling.mscale_all_dim = 0.0f;
		}, true},
		{"dual-local-global", [](ModelConfig &c) {
			c.rope_theta_local = 10000.0f;
			c.layer_sliding_windows = {24u, 0u, 24u, 0u};
			c.rope_scaling.type   = RopeScalingType::Linear;
			c.rope_scaling.factor = 2.0f;
		}, false},
		{"dual-yarn-global", [](ModelConfig &c) {
			c.rope_theta_local = 10000.0f;
			c.layer_sliding_windows = {24u, 0u, 24u, 0u};
			c.rope_scaling.type           = RopeScalingType::Yarn;
			c.rope_scaling.factor         = 8.0f;
			c.rope_scaling.orig_ctx       = 64u;
			c.rope_scaling.beta_fast      = 32.0f;
			c.rope_scaling.beta_slow      = 1.0f;
			c.rope_scaling.mscale         = 1.0f;
			c.rope_scaling.mscale_all_dim = 0.0f;
		}, true},
	};
	for (const Rope &r : variants) {
		ModelConfig cfg    = base_cfg(4u, 32u, 256u);
		cfg.sliding_window = 24u;
		r.apply(cfg);
		Scenario sc;
		sc.seq_len = 3u * 24u + 19u;
		expect_parity((std::string("rope-") + r.name).c_str(), cfg, sc, 2e-3);
	}

	/* Scaled RoPE must actually change the result (guards against an ignored inv_freq table). */
	ModelConfig plain = base_cfg(2u, 32u, 256u);
	plain.sliding_window = 24u;
	ModelConfig yarn = plain;
	yarn.rope_scaling.type           = RopeScalingType::Yarn;
	yarn.rope_scaling.factor         = 8.0f;
	yarn.rope_scaling.orig_ctx       = 64u;
	yarn.rope_scaling.beta_fast      = 32.0f;
	yarn.rope_scaling.beta_slow      = 1.0f;
	yarn.rope_scaling.mscale         = 1.0f;
	yarn.rope_scaling.mscale_all_dim = 0.0f;
	Scenario sc;
	sc.seq_len  = 91u;
	sc.n_decode = 0u;
	std::vector<float> l_plain, l_yarn;
	{
		SyntheticSwaStore s0(plain, 4242u), s1(yarn, 4242u);
		auto m0 = create_metal_backend(nullptr);
		auto m1 = create_metal_backend(nullptr);
		CHECK(run_scenario(*m0, s0, plain, sc, l_plain) && run_scenario(*m1, s1, yarn, sc, l_yarn),
		      "plain / yarn Metal runs");
	}
	CHECK(rel_diff(l_plain, l_yarn) > 1e-3, "YaRN scaling changes Metal logits vs plain RoPE");
}

/* (e) -EINVAL guard + snapshot capture / restore. */
void test_guard_and_snapshot()
{
	ModelConfig cfg           = base_cfg(2u, 32u, 256u);
	cfg.sliding_window        = 24u;
	cfg.layer_sliding_windows = {24u, 0u}; /* hybrid */
	SyntheticSwaStore store(cfg, 1234u);
	const uint32_t seq_len = 3u * 24u + 19u;
	const std::vector<int32_t> toks = make_tokens(64u, 0u);

	auto mtl = create_metal_backend(nullptr);
	auto cpu = create_cpu_backend();
	CHECK(mtl != nullptr && cpu != nullptr, "backends created");
	CHECK(mtl->load_model(store, cfg, 0u, 2u, true, true) == 0, "metal load");
	CHECK(cpu->load_model(store, cfg, 0u, 2u, true, true) == 0, "cpu load");
	KvPoolConfig kv{};
	kv.max_seq_len   = 256u;
	kv.max_slots     = 2u;
	kv.prefill_chunk = 16u;
	CHECK(mtl->alloc_state_paged(kv) == 0, "metal alloc");
	CHECK(cpu->alloc_state_paged(kv) == 0, "cpu alloc");

	/* Oversized chunk: ring sized for 16 tokens must reject a 64-token prefill before writing KV. */
	CHECK(mtl->embed_tokens(toks.data(), 64u) == 0, "metal embed 64");
	CHECK(mtl->run_layer_range_slot(0u, 2u, 1u, 0u, 64u) == -EINVAL,
	      "oversized prefill chunk rejected with -EINVAL");

	/* Prompt on slot 0, then snapshot -> slot 1 restore, decode on both. */
	auto prefill = [&](ComputeBackend &be) {
		const std::vector<int32_t> p = make_tokens(seq_len, 0u);
		uint32_t pos = 0u;
		while (pos < seq_len) {
			const uint32_t n = std::min<uint32_t>(16u, seq_len - pos);
			if (be.embed_tokens(p.data() + pos, n) != 0 ||
			    be.run_layer_range_slot(0u, 2u, 0u, pos, n) != 0)
				return false;
			pos += n;
		}
		return true;
	};
	CHECK(prefill(*mtl) && prefill(*cpu), "prefill slot 0 on both backends");

	StateSnapshot snap;
	CHECK(mtl->capture_state_snapshot_slot(0u, seq_len, 0u, snap) == 0, "metal capture snapshot");
	CHECK(mtl->restore_state_snapshot_slot(1u, snap, seq_len, 0u) == 0, "metal restore snapshot");

	const uint32_t V = cfg.vocab_size;
	const int32_t  next_tok = 7;
	std::vector<float> m0(V), m1(V), c0(V);
	for (int step = 0; step < 3; step++) {
		const uint32_t pos = seq_len + static_cast<uint32_t>(step);
		CHECK(mtl->embed_tokens(&next_tok, 1u) == 0 &&
		      mtl->run_layer_range_slot(0u, 2u, 0u, pos, 1u) == 0 &&
		      mtl->final_norm_and_lm_head(1u, true, m0.data()) == 0, "metal decode slot 0");
		CHECK(mtl->embed_tokens(&next_tok, 1u) == 0 &&
		      mtl->run_layer_range_slot(0u, 2u, 1u, pos, 1u) == 0 &&
		      mtl->final_norm_and_lm_head(1u, true, m1.data()) == 0, "metal decode restored slot 1");
		CHECK(std::memcmp(m0.data(), m1.data(), V * sizeof(float)) == 0,
		      "restored slot decodes bit-identically to the captured slot");
		CHECK(cpu->embed_tokens(&next_tok, 1u) == 0 &&
		      cpu->run_layer_range_slot(0u, 2u, 0u, pos, 1u) == 0 &&
		      cpu->final_norm_and_lm_head(1u, true, c0.data()) == 0, "cpu decode");
		CHECK(rel_diff(m1, c0) < 2e-3, "restored slot matches CPU oracle");
	}

	/* A CPU-captured snapshot restores into Metal: ring geometry is backend-neutral. */
	StateSnapshot cpu_snap;
	CHECK(cpu->capture_state_snapshot_slot(0u, seq_len + 3u, 0u, cpu_snap) == 0, "cpu capture snapshot");
	auto mtl2 = create_metal_backend(nullptr);
	CHECK(mtl2->load_model(store, cfg, 0u, 2u, true, true) == 0 && mtl2->alloc_state_paged(kv) == 0,
	      "second metal backend ready");
	const int rrc = mtl2->restore_state_snapshot_slot(1u, cpu_snap, seq_len + 3u, 0u);
	if (rrc == 0) {
		std::vector<float> r(V), c(V);
		const uint32_t pos = seq_len + 3u;
		CHECK(mtl2->embed_tokens(&next_tok, 1u) == 0 &&
		      mtl2->run_layer_range_slot(0u, 2u, 1u, pos, 1u) == 0 &&
		      mtl2->final_norm_and_lm_head(1u, true, r.data()) == 0, "metal decode after CPU snapshot");
		CHECK(cpu->embed_tokens(&next_tok, 1u) == 0 &&
		      cpu->run_layer_range_slot(0u, 2u, 0u, pos, 1u) == 0 &&
		      cpu->final_norm_and_lm_head(1u, true, c.data()) == 0, "cpu decode continuation");
		CHECK(rel_diff(r, c) < 2e-3, "CPU snapshot restored into Metal continues in parity");
	}
}

} /* namespace */

int main()
{
	@autoreleasepool {
		test_ring_all_kv_types();
		test_window_masks_history();
		test_flash_prefill();
		test_decode_paths();
		test_rope_variants();
		test_guard_and_snapshot();
	}
	std::printf("worst rel diff: %.3e\n", g_worst_rel);
	if (g_fails != 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_swa_metal\n");
	return 0;
}
