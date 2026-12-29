/*
 * Cinder: tests/test_engine_kv_grow_metal.mm
 *
 * MetalBackend dynamic KV pool growth (WS-4A) tests:
 *   1. Mid-generation KV pool growth (4 -> 16 blocks) logit parity vs fixed-pool Metal baseline
 *   2. SWA + GQA hybrid model mid-generation KV pool growth (SWA ring untouched + parity)
 *   3. grow_kv_pool() exceeding max_buffer_length() returns -ENOMEM, clamps max_blocks,
 *      and preserves existing slot decode integrity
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
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace cinder;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,             \
			             std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

class SyntheticKvGrowStore : public ModelStore
{
public:
	explicit SyntheticKvGrowStore(const ModelConfig &cfg, uint32_t seed = 42u)
	    : cfg_(cfg), state_(seed)
	{
		const uint32_t d = cfg.d_model;
		const uint32_t d_ff = cfg.d_ff;
		const uint32_t nh = cfg.n_heads;
		const uint32_t nkvh = cfg.n_kv_heads;
		const uint32_t hd = cfg.head_dim;
		const uint32_t v = cfg.vocab_size;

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
		register_view(name, dims,
		              std::make_unique<std::vector<float>>(static_cast<size_t>(ne), 1.0f));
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

ModelConfig make_gqa_cfg(uint32_t n_layers, uint32_t n_heads, uint32_t n_kv_heads,
                         uint32_t head_dim, uint32_t max_seq)
{
	ModelConfig cfg{};
	cfg.arch = ArchKind::Mistral;
	cfg.vocab_size = 64u;
	cfg.n_layers = n_layers;
	cfg.d_model = 64u;
	cfg.d_ff = 128u;
	cfg.n_heads = n_heads;
	cfg.n_kv_heads = n_kv_heads;
	cfg.head_dim = head_dim;
	cfg.rotary_dim = head_dim;
	cfg.max_seq_len = max_seq;
	cfg.rope_theta = 100000.0f;
	cfg.rope_neox = true;
	return cfg;
}

std::vector<int32_t> make_tokens(uint32_t n, uint32_t salt, uint32_t vocab_size)
{
	std::vector<int32_t> t(n);
	for (uint32_t i = 0u; i < n; i++)
		t[i] = static_cast<int32_t>((i * (5u + salt * 6u) + 2u + salt) % (vocab_size - 1u));
	return t;
}

bool prefill_chunked(ComputeBackend &be, uint32_t n_layers, uint32_t slot_id,
                     const std::vector<int32_t> &toks, uint32_t chunk)
{
	const uint32_t len = static_cast<uint32_t>(toks.size());
	uint32_t pos = 0u;
	while (pos < len) {
		const uint32_t n = std::min(chunk, len - pos);
		if (be.embed_tokens(toks.data() + pos, n) != 0 ||
		    be.run_layer_range_slot(0u, n_layers, slot_id, pos, n) != 0)
			return false;
		pos += n;
	}
	return true;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return INFINITY;
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++) {
		if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
			return INFINITY;
		m = std::max(m, std::fabs(a[i] - b[i]));
	}
	return m;
}

/* Test 1: Dynamic KV grow mid-generation (4 -> 16 blocks) parity vs fixed-pool Metal baseline. */
void test_metal_kv_grow_mid_generation()
{
	const ModelConfig cfg = make_gqa_cfg(2u, 4u, 2u, 32u, 128u);
	SyntheticKvGrowStore store(cfg, 456u);

	const std::vector<int32_t> p0 = make_tokens(35u, 0u, cfg.vocab_size);
	const std::vector<int32_t> p1 = make_tokens(35u, 1u, cfg.vocab_size);

	auto run_metal = [&](bool dynamic_grow, std::vector<float> &out_lg) {
		out_lg.clear();
		auto be = create_metal_backend(nullptr);
		CHECK(be != nullptr, "create_metal_backend");
		CHECK(be->load_model(store, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "load metal model");

		KvPoolConfig pcfg{};
		pcfg.max_seq_len = 128u;
		pcfg.max_slots = 2u;
		pcfg.kv_pool_tokens = dynamic_grow ? 64u : 256u; /* 4 vs 16 blocks */
		pcfg.kv_pool_max_tokens = dynamic_grow ? 256u : 0u;
		pcfg.kv_type_k = KvCacheType::F16;
		pcfg.kv_type_v = KvCacheType::F16;
		CHECK(be->alloc_state_paged(pcfg) == 0, "alloc_state_paged");

		if (dynamic_grow) {
			const KvPoolStats st0 = be->kv_pool_stats();
			CHECK(st0.initial_blocks == 4u && st0.total_blocks == 4u &&
			              st0.max_blocks == 16u && st0.grow_count == 0u,
			      "initial kv_pool_stats before grow");
		}

		/* Slot 0 prefills 35 tokens (3 blocks) and commits 2 full prefix blocks. */
		CHECK(be->embed_tokens(p0.data(), 35u) == 0 &&
		              be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 35u) == 0,
		      "slot 0 prefill");
		CHECK(be->commit_full_kv_blocks(0u, p0.data(), 0u, 35u) == 0, "commit slot 0");

		if (dynamic_grow) {
			CHECK(be->grow_kv_pool(16u) == 0, "metal grow_kv_pool 4 -> 16 mid-gen");
			const KvPoolStats st1 = be->kv_pool_stats();
			CHECK(st1.grow_count == 1u && st1.total_blocks == 16u &&
			              st1.initial_blocks == 4u && st1.max_blocks == 16u,
			      "metal grow_kv_pool stats");
		}

		/* Slot 1 prefills 35 tokens, then 4 batched decode steps on both slots. */
		CHECK(be->embed_tokens(p1.data(), 35u) == 0 &&
		              be->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 35u) == 0,
		      "slot 1 prefill");

		int32_t t0 = 5, t1 = 7;
		std::vector<float> step_lg(2u * cfg.vocab_size, 0.0f);
		for (uint32_t step = 0u; step < 4u; step++) {
			const int32_t toks[2] = {t0, t1};
			const BatchItem items[2] = {{0u, 35u + step}, {1u, 35u + step}};
			CHECK(be->embed_tokens(toks, 2u) == 0 &&
			              be->run_layer_range_batched(0u, cfg.n_layers, items, 2u) ==
			                      0 &&
			              be->final_norm_and_lm_head(2u, false, step_lg.data()) == 0,
			      "batched decode step");
			out_lg.insert(out_lg.end(), step_lg.begin(), step_lg.end());
			t0 = (t0 + 1) % static_cast<int32_t>(cfg.vocab_size);
			t1 = (t1 + 2) % static_cast<int32_t>(cfg.vocab_size);
		}
	};

	std::vector<float> ref_lg, grow_lg;
	run_metal(false, ref_lg);
	if (g_fails != 0)
		return;
	run_metal(true, grow_lg);
	if (g_fails != 0)
		return;

	const float diff = max_abs_diff(ref_lg, grow_lg);
	CHECK(diff < 1e-4f,
	      "Metal dynamic KV grow mid-generation logits diverge: " + std::to_string(diff));
	std::printf("[PASS] test_metal_kv_grow_mid_generation (max_abs_diff=%.3e)\n", diff);
}

/* Test 2: SWA+GQA hybrid model (1 SWA ring layer + 1 full-attention layer) dynamic grow. */
void test_metal_kv_grow_swa_gqa_hybrid()
{
	ModelConfig cfg = make_gqa_cfg(2u, 4u, 2u, 32u, 128u);
	cfg.sliding_window = 24u;
	cfg.layer_sliding_windows = {24u, 0u}; /* layer 0: SWA ring, layer 1: full attention GQA */
	SyntheticKvGrowStore store(cfg, 789u);

	const uint32_t seq_len = 40u; /* wraps SWA window=24 and uses 3 paged blocks */
	const std::vector<int32_t> p0 = make_tokens(seq_len, 0u, cfg.vocab_size);
	const std::vector<int32_t> p1 = make_tokens(seq_len, 1u, cfg.vocab_size);

	auto run_hybrid = [&](bool dynamic_grow, std::vector<float> &out_lg) {
		out_lg.clear();
		auto be = create_metal_backend(nullptr);
		CHECK(be != nullptr, "create_metal_backend");
		CHECK(be->load_model(store, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "load hybrid metal model");

		KvPoolConfig pcfg{};
		pcfg.max_seq_len = 128u;
		pcfg.max_slots = 2u;
		pcfg.kv_pool_tokens = dynamic_grow ? 64u : 256u; /* 4 vs 16 blocks */
		pcfg.kv_pool_max_tokens = dynamic_grow ? 256u : 0u;
		pcfg.prefill_chunk = 16u;
		pcfg.kv_type_k = KvCacheType::F16;
		pcfg.kv_type_v = KvCacheType::F16;
		CHECK(be->alloc_state_paged(pcfg) == 0, "alloc_state_paged hybrid");

		CHECK(prefill_chunked(*be, cfg.n_layers, 0u, p0, pcfg.prefill_chunk),
		      "hybrid slot 0 prefill");
		CHECK(be->commit_full_kv_blocks(0u, p0.data(), 0u, seq_len) == 0,
		      "hybrid commit slot 0");

		if (dynamic_grow) {
			StateSnapshot snap_before, snap_after;
			CHECK(be->capture_state_snapshot_slot(0u, seq_len, 0u, snap_before) == 0,
			      "hybrid capture snapshot before grow");
			CHECK(be->grow_kv_pool(16u) == 0, "hybrid grow_kv_pool 4 -> 16");
			const KvPoolStats st = be->kv_pool_stats();
			CHECK(st.grow_count == 1u && st.total_blocks == 16u &&
			              st.initial_blocks == 4u && st.max_blocks == 16u,
			      "hybrid grow stats");
			CHECK(be->capture_state_snapshot_slot(0u, seq_len, 0u, snap_after) == 0,
			      "hybrid capture snapshot after grow");
			CHECK(snap_before.payload == snap_after.payload,
			      "hybrid SWA ring and slot 0 KV snapshot untouched across grow");
		}

		CHECK(prefill_chunked(*be, cfg.n_layers, 1u, p1, pcfg.prefill_chunk),
		      "hybrid slot 1 prefill");

		int32_t t0 = 9, t1 = 11;
		std::vector<float> step_lg(2u * cfg.vocab_size, 0.0f);
		for (uint32_t step = 0u; step < 4u; step++) {
			const int32_t toks[2] = {t0, t1};
			const BatchItem items[2] = {{0u, seq_len + step}, {1u, seq_len + step}};
			CHECK(be->embed_tokens(toks, 2u) == 0 &&
			              be->run_layer_range_batched(0u, cfg.n_layers, items, 2u) ==
			                      0 &&
			              be->final_norm_and_lm_head(2u, false, step_lg.data()) == 0,
			      "hybrid batched decode step");
			out_lg.insert(out_lg.end(), step_lg.begin(), step_lg.end());
			t0 = (t0 + 1) % static_cast<int32_t>(cfg.vocab_size);
			t1 = (t1 + 2) % static_cast<int32_t>(cfg.vocab_size);
		}
	};

	std::vector<float> ref_lg, grow_lg;
	run_hybrid(false, ref_lg);
	if (g_fails != 0)
		return;
	run_hybrid(true, grow_lg);
	if (g_fails != 0)
		return;

	const float diff = max_abs_diff(ref_lg, grow_lg);
	CHECK(diff < 1e-4f,
	      "Hybrid SWA+GQA dynamic KV grow logits diverge: " + std::to_string(diff));
	std::printf("[PASS] test_metal_kv_grow_swa_gqa_hybrid (max_abs_diff=%.3e)\n", diff);
}

/* Test 3: grow_kv_pool() > max_buffer_length() returns -ENOMEM, clamps max_blocks, keeps decode intact. */
void test_metal_kv_grow_enomem_clamps_max_blocks()
{
	/* Large KV head geometry (64 KiB/block) ensures over-limit block count fits in uint32 tokens. */
	const ModelConfig cfg = make_gqa_cfg(2u, 16u, 16u, 128u, 128u);
	SyntheticKvGrowStore store(cfg, 999u);
	const std::vector<int32_t> p0 = make_tokens(35u, 0u, cfg.vocab_size);

	auto run_decode_tail = [&](ComputeBackend &be, std::vector<float> &out_lg) {
		out_lg.clear();
		std::vector<float> step_lg(cfg.vocab_size, 0.0f);
		for (uint32_t step = 0u; step < 3u; step++) {
			const int32_t tok = static_cast<int32_t>((13u + step) % cfg.vocab_size);
			CHECK(be.embed_tokens(&tok, 1u) == 0 &&
			              be.run_layer_range_slot(0u, cfg.n_layers, 0u, 35u + step,
			                                      1u) == 0 &&
			              be.final_norm_and_lm_head(1u, true, step_lg.data()) == 0,
			      "slot 0 decode step");
			out_lg.insert(out_lg.end(), step_lg.begin(), step_lg.end());
		}
	};

	/* Fixed-pool reference */
	std::vector<float> ref_lg;
	{
		auto ref = create_metal_backend(nullptr);
		CHECK(ref != nullptr, "create_metal_backend ref");
		CHECK(ref->load_model(store, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "load ref model");
		KvPoolConfig pcfg{};
		pcfg.max_seq_len = 128u;
		pcfg.max_slots = 1u;
		pcfg.kv_pool_tokens = 64u;
		pcfg.kv_type_k = KvCacheType::F16;
		pcfg.kv_type_v = KvCacheType::F16;
		CHECK(ref->alloc_state_paged(pcfg) == 0, "alloc ref state");
		CHECK(ref->embed_tokens(p0.data(), 35u) == 0 &&
		              ref->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 35u) == 0,
		      "ref prefill");
		run_decode_tail(*ref, ref_lg);
		if (g_fails != 0)
			return;
	}

	/* Exceed max_buffer_length() -> -ENOMEM, clamp max_blocks == total_blocks, keep decode intact */
	std::vector<float> after_fail_lg;
	{
		auto be = create_metal_backend(nullptr);
		CHECK(be != nullptr, "create_metal_backend enomem");
		CHECK(be->load_model(store, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "load enomem model");

		const uint64_t max_buf = be->max_buffer_length();
		CHECK(max_buf > 0u, "max_buffer_length() > 0");
		const uint64_t bytes_per_block = static_cast<uint64_t>(cfg.n_kv_heads) *
		                                 kKvBlockSize * cfg.head_dim * sizeof(uint16_t);
		const uint64_t over_blocks_u64 = (max_buf / bytes_per_block) + 16ULL;
		CHECK(over_blocks_u64 > 4ULL &&
		              over_blocks_u64 <=
		                      (std::numeric_limits<uint32_t>::max() / kKvBlockSize),
		      "over-limit block count fits in uint32 token budget");
		const uint32_t over_blocks = static_cast<uint32_t>(over_blocks_u64);

		KvPoolConfig pcfg{};
		pcfg.max_seq_len = 128u;
		pcfg.max_slots = 1u;
		pcfg.kv_pool_tokens = 64u;
		pcfg.kv_pool_max_tokens = over_blocks * kKvBlockSize;
		pcfg.kv_type_k = KvCacheType::F16;
		pcfg.kv_type_v = KvCacheType::F16;
		CHECK(be->alloc_state_paged(pcfg) == 0, "alloc enomem state");
		CHECK(be->kv_pool_stats().total_blocks == 4u &&
		              be->kv_pool_stats().max_blocks == over_blocks,
		      "initial max_blocks set to over_blocks");

		CHECK(be->embed_tokens(p0.data(), 35u) == 0 &&
		              be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 35u) == 0,
		      "enomem prefill");

		CHECK(be->grow_kv_pool(over_blocks) == -ENOMEM,
		      "grow_kv_pool exceeding max_buffer_length returns -ENOMEM");
		const KvPoolStats st = be->kv_pool_stats();
		CHECK(st.total_blocks == 4u && st.max_blocks == 4u && st.grow_count == 0u,
		      "max_blocks clamped to total_blocks on -ENOMEM");
		CHECK(be->grow_kv_pool(5u) == -EINVAL,
		      "subsequent grow above clamped max_blocks rejected with -EINVAL");

		run_decode_tail(*be, after_fail_lg);
		if (g_fails != 0)
			return;
	}

	const float diff = max_abs_diff(ref_lg, after_fail_lg);
	CHECK(diff < 1e-4f, "Decode after -ENOMEM grow diverges: " + std::to_string(diff));
	std::printf("[PASS] test_metal_kv_grow_enomem_clamps_max_blocks (max_abs_diff=%.3e)\n",
	            diff);
}

} /* namespace */

int main()
{
	@autoreleasepool {
		test_metal_kv_grow_mid_generation();
		test_metal_kv_grow_swa_gqa_hybrid();
		test_metal_kv_grow_enomem_clamps_max_blocks();
	}
	if (g_fails != 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_kv_grow_metal\n");
	return 0;
}
