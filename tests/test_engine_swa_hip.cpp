/*
 * Cinder: tests/test_engine_swa_hip.cpp
 *
 * Live R9700 HIP parity of generalized per-layer Sliding Window Attention (bounded ring KV storage) and
 * generalized RoPE (Linear / Llama 3 / YaRN / dual local theta) against the CpuRefBackend oracle:
 * pure-SWA and hybrid SWA + full stacks past 3 * W + 19 tokens, FlashAttention prefill (D = 64 / 128 / 256),
 * eager and HIP Graph decode, Split-K and GQA-grouped Split-K, 4-slot batched decode, every KvCacheType,
 * the SWA ring chunk-span guard and StateSnapshot capture / restore.
 *
 * Skips (exit 0) when no live R9700 device is attached unless CINDER_REQUIRE_HIP=1. Honors CINDER_HIP_LIB
 * and CINDER_HSACO like the other live HIP suites.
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

/* HIP Graph capture on / off for backends created after the call. */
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

/* Deterministic synthetic transformer weights (F32 GGML blocks) for any ModelConfig, no files involved. */
class SyntheticStore : public ModelStore
{
public:
	SyntheticStore(const ModelConfig &cfg, uint32_t seed) : cfg_(cfg), state_(seed)
	{
		const uint32_t d = cfg.d_model;
		const uint32_t nh = cfg.n_heads;
		const uint32_t nkvh = cfg.n_kv_heads;
		const uint32_t hd = cfg.head_dim;

		add_f32("token_embd.weight", {d, cfg.vocab_size}, 0.15f);
		add_ones("output_norm.weight", {d});
		if (!cfg.tied_embeddings)
			add_f32("output.weight", {d, cfg.vocab_size}, 0.15f);
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			add_ones(p + "attn_norm.weight", {d});
			add_ones(p + "ffn_norm.weight", {d});
			add_f32(p + "attn_q.weight", {d, nh * hd}, 0.12f);
			add_f32(p + "attn_k.weight", {d, nkvh * hd}, 0.12f);
			add_f32(p + "attn_v.weight", {d, nkvh * hd}, 0.12f);
			add_f32(p + "attn_output.weight", {nh * hd, d}, 0.12f);
			add_f32(p + "ffn_gate.weight", {d, cfg.d_ff}, 0.10f);
			add_f32(p + "ffn_up.weight", {d, cfg.d_ff}, 0.10f);
			add_f32(p + "ffn_down.weight", {cfg.d_ff, d}, 0.10f);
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
		for (uint64_t x : dims)
			ne *= x;
		auto buf = std::make_unique<std::vector<float>>(static_cast<size_t>(ne));
		for (float &v : *buf)
			v = next_f(scale);
		register_view(name, dims, std::move(buf));
	}
	void add_ones(const std::string &name, const std::vector<uint64_t> &dims)
	{
		uint64_t ne = 1u;
		for (uint64_t x : dims)
			ne *= x;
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

struct Scenario {
	const char *name;
	uint32_t n_layers;
	uint32_t hd;
	uint32_t nh;
	uint32_t nkv;
	std::vector<uint32_t> windows; /* per layer, 0 = full attention */
	uint32_t seq_len;              /* tokens prefilled before decoding */
	uint32_t chunk;                /* prefill chunk == ring sizing chunk */
	uint32_t max_seq;
	uint32_t n_decode; /* decoded tokens compared after the prefill */
	RopeScalingParams scaling;
	float theta_local;
};

ModelConfig make_cfg(const Scenario &sc)
{
	ModelConfig cfg{};
	cfg.arch = ArchKind::Mistral;
	cfg.vocab_size = 64u;
	cfg.n_layers = sc.n_layers;
	cfg.d_model = 64u;
	cfg.d_ff = 128u;
	cfg.n_heads = sc.nh;
	cfg.n_kv_heads = sc.nkv;
	cfg.head_dim = sc.hd;
	cfg.rotary_dim = sc.hd;
	cfg.max_seq_len = sc.max_seq;
	cfg.rope_theta = 100000.0f;
	cfg.rope_neox = true;
	cfg.layer_sliding_windows = sc.windows;
	cfg.rope_scaling = sc.scaling;
	cfg.rope_theta_local = sc.theta_local;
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
		return 8e-2f; /* F8_E4M3 / Q4_0 / TQ4 / TQ3: coarse formats, same rounding on both sides */
	}
}

/* max |a - b| normalized by max(1, max |ref|). */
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

int load_and_alloc(ComputeBackend &be, const SyntheticStore &store, const ModelConfig &cfg,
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

/* Prefills tokens[0, n) of one slot in `chunk`-sized forwards. */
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

/*
 * One scenario on one KV format: prefill + n_decode eager / graph decode steps, a 4-slot batched decode, and a
 * snapshot capture / restore, each compared against the CPU oracle.
 */
void run_scenario(const Scenario &sc, KvCacheType kv, bool graphs)
{
	const ModelConfig cfg = make_cfg(sc);
	SyntheticStore store(cfg, 4242u + sc.hd);
	char label[160];
	std::snprintf(label, sizeof(label), "%s kv=%u graphs=%d", sc.name,
	              static_cast<unsigned>(kv), graphs ? 1 : 0);

	auto cpu = create_cpu_backend();
	if (load_and_alloc(*cpu, store, cfg, sc.max_seq, 4u, sc.chunk, kv) != 0)
		return; /* this KV format is not valid for the head dimension */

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

	/* Prefill + token-by-token decode on slot 0. */
	CHECK(prefill(*cpu, cfg, 0u, toks, sc.chunk) == 0, "cpu prefill");
	CHECK(prefill(*hip, cfg, 0u, toks, sc.chunk) == 0, "hip prefill");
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

	/* Snapshot: capture slot 0 at the current length, restore into slot 1, decode the same token on both. */
	{
		const uint32_t cur = sc.seq_len + sc.n_decode;
		StateSnapshot snap;
		CHECK(hip->capture_state_snapshot_slot(0u, cur, 0u, snap) == 0,
		      "hip capture snapshot");
		CHECK(hip->restore_state_snapshot_slot(1u, snap, cur, 0u) == 0,
		      "hip restore snapshot");
		std::vector<float> l0, l1, lc;
		const int32_t t = tok_at(cur, cfg.vocab_size, 2u);
		CHECK(decode_one(*hip, cfg, 0u, cur, t, l0) == 0,
		      "hip decode slot 0 after snapshot");
		CHECK(decode_one(*hip, cfg, 1u, cur, t, l1) == 0,
		      "hip decode slot 1 after restore");
		CHECK(decode_one(*cpu, cfg, 0u, cur, t, lc) == 0, "cpu decode after snapshot");
		/* The restored ring reproduces the original slot's attention exactly (same kernels, same rows). */
		CHECK(rel_diff(l1, l0) <= tol, "restored slot continues like the captured slot");
		CHECK(rel_diff(l1, lc) <= tol, "restored slot matches the CPU oracle");
	}

	/* 4-slot batched decode: slots 1..3 are prefilled to different lengths and decoded together with slot 0. */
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
		/* Slot 1 was restored from slot 0's state above: rebuild it from tokens on both backends instead. */
		cpu->reset_slot(1u);
		hip->reset_slot(1u);
		CHECK(prefill(*cpu, cfg, 1u, t1, sc.chunk) == 0, "cpu prefill batch slot 1");
		CHECK(prefill(*hip, cfg, 1u, t1, sc.chunk) == 0, "hip prefill batch slot 1");

		/* Slot 0 already holds seq_len + n_decode + 1 tokens (decode_one after the snapshot). */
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

/* A prefill chunk wider than the ring was sized for is rejected before KV is written. */
void run_chunk_guard()
{
	Scenario sc{"chunk-guard",       2u,  32u, 2u, 2u, {24u, 24u}, 0u, 16u, 256u, 0u,
	            RopeScalingParams{}, 0.0f};
	const ModelConfig cfg = make_cfg(sc);
	SyntheticStore store(cfg, 77u);
	set_graphs(false);
	auto hip = make_hip();
	CHECK(hip != nullptr, "create HIP backend");
	if (!hip)
		return;
	CHECK(load_and_alloc(*hip, store, cfg, sc.max_seq, 2u, sc.chunk, KvCacheType::F16) == 0,
	      "alloc ring for chunk 16");
	std::vector<int32_t> toks(64u);
	for (uint32_t i = 0u; i < toks.size(); i++)
		toks[i] = tok_at(i, cfg.vocab_size, 0u);
	CHECK(hip->embed_tokens(toks.data(), 64u) == 0, "embed 64");
	CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 64u) == -EINVAL,
	      "chunk wider than the SWA ring is rejected with -EINVAL");
	/* A conforming chunk still works afterwards. */
	CHECK(prefill(*hip, cfg, 0u, std::vector<int32_t>(toks.begin(), toks.begin() + 16), 16u) ==
	              0,
	      "conforming chunk accepted after the guard");
}

RopeScalingParams scaling(RopeScalingType t, float factor, uint32_t orig)
{
	RopeScalingParams p{};
	p.type = t;
	p.factor = factor;
	p.orig_ctx = orig;
	return p;
}

} /* namespace */

int main()
{
	std::printf("=== test_engine_swa_hip ===\n");
	{
		set_graphs(false);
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

	const RopeScalingParams none{};
	const KvCacheType all_types[] = {KvCacheType::F16,  KvCacheType::BF16, KvCacheType::F8_E4M3,
	                                 KvCacheType::Q8_0, KvCacheType::Q4_0, KvCacheType::TQ4,
	                                 KvCacheType::TQ3};
	const KvCacheType quick_types[] = {KvCacheType::F16, KvCacheType::Q8_0};

	/* Pure SWA (W = 24, 64) and hybrid alternating SWA(32) + full, past 3 * W + 19 tokens; every KV format. */
	const Scenario pure24{"pure-swa-w24", 2u,  32u,  2u, 2u,   {24u, 24u},
	                      3u * 24u + 19u, 16u, 256u, 4u, none, 0.0f};
	const Scenario pure64{"pure-swa-w64", 2u,  64u,  4u, 2u,   {64u, 64u},
	                      3u * 64u + 19u, 80u, 512u, 4u, none, 0.0f};
	const Scenario hybrid32{"hybrid-w32",   4u,  32u,  2u, 2u,   {32u, 0u, 32u, 0u},
	                        3u * 32u + 19u, 16u, 256u, 4u, none, 0.0f};
	for (const bool graphs : {false, true}) {
		for (KvCacheType kv : all_types) {
			run_scenario(pure24, kv, graphs);
			run_scenario(hybrid32, kv, graphs);
		}
		for (KvCacheType kv : quick_types)
			run_scenario(pure64, kv, graphs);
	}
	std::printf("  [done] pure / hybrid SWA across KV formats, eager + HIP Graph decode, "
	            "batched, snapshot\n");

	/* FlashAttention prefill: 80-token chunks at D = 64 / 128 / 256 on both SWA-first and full-first stacks. */
	for (const uint32_t hd : {64u, 128u, 256u}) {
		const Scenario fa_swa_first{"flash-swa-first", 2u,  hd,   2u, 2u,   {40u, 0u},
		                            3u * 40u + 19u,    80u, 512u, 3u, none, 0.0f};
		const Scenario fa_full_first{"flash-full-first", 2u,  hd,   2u, 2u,   {0u, 40u},
		                             3u * 40u + 19u,     80u, 512u, 3u, none, 0.0f};
		for (KvCacheType kv : quick_types) {
			run_scenario(fa_swa_first, kv, false);
			run_scenario(fa_full_first, kv, false);
		}
	}
	std::printf("  [done] FlashAttention D=64/128/256 with window + full-first causal + ring "
	            "addressing\n");

	/* Split-K (ungrouped hd = 32, grouped hd = 64) over a long context; an SWA layer wide enough to split too. */
	const Scenario sk{"splitk", 2u, 32u, 2u, 2u, {0u, 0u}, 600u, 128u, 1024u, 3u, none, 0.0f};
	const Scenario sk_swa{"splitk-swa", 2u,   32u,   2u, 2u,   {520u, 0u},
	                      700u,         128u, 1024u, 3u, none, 0.0f};
	const Scenario sk_gqa{"splitk-gqa", 2u,   64u,   4u, 2u,   {520u, 0u},
	                      700u,         128u, 1024u, 3u, none, 0.0f};
	for (const bool graphs : {false, true}) {
		for (KvCacheType kv : quick_types) {
			run_scenario(sk, kv, graphs);
			run_scenario(sk_swa, kv, graphs);
			run_scenario(sk_gqa, kv, graphs);
		}
	}
	std::printf("  [done] Split-K / GQA-grouped Split-K with sliding windows\n");

	/* Generalized RoPE: Linear, Llama 3, YaRN (mscale) and dual local / global tables on a hybrid stack. */
	const Scenario rope_linear{"rope-linear",
	                           4u,
	                           32u,
	                           2u,
	                           2u,
	                           {32u, 0u, 32u, 0u},
	                           115u,
	                           16u,
	                           256u,
	                           3u,
	                           scaling(RopeScalingType::Linear, 4.0f, 0u),
	                           0.0f};
	RopeScalingParams llama3 = scaling(RopeScalingType::Llama3, 8.0f, 64u);
	llama3.low_freq_factor = 1.0f;
	llama3.high_freq_factor = 4.0f;
	const Scenario rope_llama3{"rope-llama3", 4u,  32u,  2u, 2u,     {32u, 0u, 32u, 0u},
	                           115u,          16u, 256u, 3u, llama3, 0.0f};
	const Scenario rope_yarn{"rope-yarn",
	                         4u,
	                         32u,
	                         2u,
	                         2u,
	                         {32u, 0u, 32u, 0u},
	                         115u,
	                         16u,
	                         256u,
	                         3u,
	                         scaling(RopeScalingType::Yarn, 4.0f, 64u),
	                         0.0f};
	const Scenario rope_dual{"rope-dual",
	                         4u,
	                         32u,
	                         2u,
	                         2u,
	                         {32u, 0u, 32u, 0u},
	                         115u,
	                         16u,
	                         256u,
	                         3u,
	                         scaling(RopeScalingType::Yarn, 4.0f, 64u),
	                         10000.0f};
	for (const bool graphs : {false, true}) {
		for (const Scenario *sc : {&rope_linear, &rope_llama3, &rope_yarn, &rope_dual})
			run_scenario(*sc, KvCacheType::F16, graphs);
	}
	std::printf("  [done] Linear / Llama3 / YaRN / dual local RoPE tables\n");

	run_chunk_guard();
	std::printf("  [done] SWA ring chunk-span guard\n");

	if (g_failures > 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_swa_hip\n");
	return 0;
}
