/*
 * Cinder: tests/test_engine_gemma_hip.cpp
 *
 * Live R9700 HIP parity of Gemma 1 / Gemma 2 / Gemma 3 (text) against the CpuRefBackend oracle:
 *   - Gemma 1: embedding scale, GeGLU, two norms per layer, tied lm head.
 *   - Gemma 2: post-attention / post-FFN norms, custom attention scale, attention + final logit soft-cap on
 *     FlashAttention prefill, scalar, Split-K and GQA-grouped Split-K attention, eager and HIP Graph decode
 *     (indirect kernels), the pre-cap extract_last_hidden contract and HeadScreen top-k.
 *   - Gemma 3: 5:1 sliding-window schedule, dual local / global RoPE theta, Linear RoPE scaling, QK-norm, every
 *     KV cache format and 4-slot batched decode.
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
		add_norm("output_norm.weight", {d});
		if (!cfg.tied_embeddings)
			add_f32("output.weight", {d, cfg.vocab_size}, 0.15f);
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			add_norm(p + "attn_norm.weight", {d});
			add_norm(p + "ffn_norm.weight", {d});
			if (cfg.has_post_norms) {
				add_norm(p + "attn_post_norm.weight", {d});
				add_norm(p + "ffn_post_norm.weight", {d});
			}
			if (cfg.has_qk_norm) {
				add_norm(p + "attn_q_norm.weight", {hd});
				add_norm(p + "attn_k_norm.weight", {hd});
			}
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
	/* Effective Gemma norm weights (1 + raw): near one, but not one, so a skipped or doubled norm shows. */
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

enum class Gen { Gemma1, Gemma2, Gemma3 };

struct Scenario {
	const char *name;
	Gen gen;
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
	cfg.arch = ArchKind::Gemma;
	cfg.vocab_size = 64u;
	cfg.n_layers = sc.n_layers;
	cfg.d_model = 64u;
	cfg.d_ff = 128u;
	cfg.n_heads = sc.nh;
	cfg.n_kv_heads = sc.nkv;
	cfg.head_dim = sc.hd;
	cfg.rotary_dim = sc.hd;
	cfg.max_seq_len = sc.max_seq;
	cfg.rope_theta = 10000.0f;
	cfg.rope_neox = true;
	cfg.rms_eps = 1e-6f;
	cfg.tied_embeddings = true;
	cfg.embed_scale = std::sqrt(static_cast<float>(cfg.d_model));
	cfg.ffn_act = FfnActivation::GeGluTanh;
	if (sc.gen == Gen::Gemma2) {
		cfg.has_post_norms = true;
		cfg.attn_scale_override = 1.0f / std::sqrt(12.0f); /* != 1 / sqrt(head_dim) */
		cfg.attn_logit_softcap = 1.5f; /* small caps so tanh visibly bends the logits */
		cfg.final_logit_softcap = 0.5f;
	} else if (sc.gen == Gen::Gemma3) {
		cfg.has_post_norms = true;
		cfg.has_qk_norm = true;
		cfg.attn_scale_override = 1.0f / std::sqrt(24.0f);
		cfg.rope_theta = 1000000.0f;
		cfg.rope_theta_local = 10000.0f;
	}
	cfg.layer_sliding_windows = sc.windows;
	cfg.rope_scaling = sc.scaling;
	if (sc.theta_local > 0.0f)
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

	/* extract_last_hidden is the normalized hidden state before the lm head: no final soft-cap is applied to it. */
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

/*
 * HeadScreen top-k: the device ranks raw logits and the backend soft-caps only the gathered rows. Runs only when the
 * screen is available for the synthetic head (d_model % 128 == 0), so -ENOTSUP is a failure.
 */
void run_head_screen_topk()
{
	Scenario sc{"head-screen",       Gen::Gemma2, 2u, 64u, 2u, 2u, {0u, 0u}, 16u, 16u, 256u, 1u,
	            RopeScalingParams{}, 0.0f};
	ModelConfig cfg = make_cfg(sc);
	cfg.d_model = 128u; /* HeadScreen needs d_model % 128 == 0 */
	cfg.d_ff = 256u;
	cfg.embed_scale = std::sqrt(static_cast<float>(cfg.d_model));
	cfg.vocab_size = 65536u;
	SyntheticStore store(cfg, 99u);
	auto cpu = create_cpu_backend();
	if (load_and_alloc(*cpu, store, cfg, sc.max_seq, 1u, sc.chunk, KvCacheType::F16) != 0)
		return;
	set_graphs(false);
	auto hip = make_hip();
	CHECK(hip != nullptr, "create HIP backend");
	if (!hip)
		return;
	hip->set_head_screen_mode(HeadScreenMode::Auto);
	CHECK(load_and_alloc(*hip, store, cfg, sc.max_seq, 1u, sc.chunk, KvCacheType::F16) == 0,
	      "HIP load + alloc head-screen model");
	hip->prepare_head_screen(0u);

	std::vector<int32_t> toks(sc.seq_len);
	for (uint32_t i = 0u; i < sc.seq_len; i++)
		toks[i] = tok_at(i, cfg.vocab_size, 0u);
	CHECK(prefill(*cpu, cfg, 0u, toks, sc.chunk) == 0, "cpu prefill");
	CHECK(prefill(*hip, cfg, 0u, toks, sc.chunk) == 0, "hip prefill");

	std::vector<float> ref(cfg.vocab_size, 0.0f);
	CHECK(cpu->final_norm_and_lm_head(sc.chunk, true, ref.data()) == 0, "cpu lm head");
	CompactLogitRow row{};
	const int rc = hip->final_norm_and_lm_head_topk(sc.chunk, true, 8u, &row);
	CHECK(rc == 0, "hip HeadScreen top-k");
	if (rc != 0)
		return;
	CHECK(row.count > 0u && row.count <= 8u, "HeadScreen returned top-k rows");
	for (uint32_t i = 0u; i < row.count; i++) {
		const int32_t id = row.ids[i];
		CHECK(id >= 0 && static_cast<uint32_t>(id) < cfg.vocab_size,
		      "HeadScreen id in range");
		if (id < 0 || static_cast<uint32_t>(id) >= cfg.vocab_size)
			continue;
		/* The returned value is the capped logit: bounded by the cap and equal to the oracle's capped logit. */
		CHECK(std::fabs(row.logits[i]) <= cfg.final_logit_softcap + 1e-4f,
		      "top-k logit is soft-capped");
		CHECK(std::fabs(row.logits[i] - ref[static_cast<size_t>(id)]) <= 4e-3f,
		      "top-k logit matches the CPU oracle's capped logit");
	}
}

} /* namespace */

int main()
{
	std::printf("=== test_engine_gemma_hip ===\n");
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

	/* Gemma 1: embedding scale + GeGLU + 2 norms, GQA 2:1 (hd = 32), eager and HIP Graph decode, batched, snapshot. */
	const Scenario g1{"gemma1", Gen::Gemma1, 2u,   32u, 2u,   1u,  {0u, 0u},
	                  45u,      16u,         256u, 4u,  none, 0.0f};
	for (const bool graphs : {false, true}) {
		for (KvCacheType kv : quick_types)
			run_scenario(g1, kv, graphs);
	}
	std::printf("  [done] Gemma 1 (embed scale, GeGLU, 2-norm)\n");

	/* Gemma 2: 4 norms, soft-caps, alternating SWA / full; scalar, FlashAttention, Split-K, GQA Split-K. */
	const Scenario g2{"gemma2",       Gen::Gemma2, 4u,   32u, 2u,   1u,  {24u, 0u, 24u, 0u},
	                  3u * 24u + 19u, 16u,         256u, 4u,  none, 0.0f};
	for (const bool graphs : {false, true}) {
		for (KvCacheType kv : quick_types)
			run_scenario(g2, kv, graphs);
	}
	for (const uint32_t hd : {64u, 128u, 256u}) {
		const Scenario fa_swa_first{
			"gemma2-flash-swa-first", Gen::Gemma2, 2u,   hd, 2u,   2u,  {40u, 0u},
			3u * 40u + 19u,           80u,         512u, 3u, none, 0.0f};
		const Scenario fa_full_first{"gemma2-flash-full-first",
		                             Gen::Gemma2,
		                             2u,
		                             hd,
		                             2u,
		                             2u,
		                             {0u, 40u},
		                             3u * 40u + 19u,
		                             80u,
		                             512u,
		                             3u,
		                             none,
		                             0.0f};
		for (KvCacheType kv : quick_types) {
			run_scenario(fa_swa_first, kv, false);
			run_scenario(fa_full_first, kv, false);
		}
	}
	const Scenario g2_sk{
		"gemma2-splitk", Gen::Gemma2, 2u,   32u, 2u, 2u, {520u, 0u}, 700u, 128u,
		1024u,           3u,          none, 0.0f};
	const Scenario g2_sk_gqa{"gemma2-splitk-gqa",
	                         Gen::Gemma2,
	                         2u,
	                         64u,
	                         4u,
	                         2u,
	                         {520u, 0u},
	                         700u,
	                         128u,
	                         1024u,
	                         3u,
	                         none,
	                         0.0f};
	for (const bool graphs : {false, true}) {
		for (KvCacheType kv : quick_types) {
			run_scenario(g2_sk, kv, graphs);
			run_scenario(g2_sk_gqa, kv, graphs);
		}
	}
	run_head_screen_topk();
	std::printf("  [done] Gemma 2 (4-norm, attention + final soft-cap, FlashAttention, "
	            "Split-K, GQA Split-K, "
	            "HIP Graph, HeadScreen top-k)\n");

	/* Gemma 3: 5:1 SWA schedule, dual local / global theta, Linear RoPE, QK-norm, every KV format, batched decode. */
	RopeScalingParams linear8{};
	linear8.type = RopeScalingType::Linear;
	linear8.factor = 8.0f;
	const Scenario g3{"gemma3",
	                  Gen::Gemma3,
	                  6u,
	                  32u,
	                  2u,
	                  1u,
	                  {32u, 32u, 32u, 32u, 32u, 0u},
	                  3u * 32u + 19u,
	                  16u,
	                  256u,
	                  4u,
	                  linear8,
	                  10000.0f};
	for (const bool graphs : {false, true}) {
		for (KvCacheType kv : all_types)
			run_scenario(g3, kv, graphs);
	}
	const Scenario g3_flash{"gemma3-flash",
	                        Gen::Gemma3,
	                        6u,
	                        64u,
	                        2u,
	                        1u,
	                        {40u, 40u, 40u, 40u, 40u, 0u},
	                        3u * 40u + 19u,
	                        80u,
	                        512u,
	                        3u,
	                        linear8,
	                        10000.0f};
	for (KvCacheType kv : quick_types)
		run_scenario(g3_flash, kv, false);
	std::printf("  [done] Gemma 3 (5:1 SWA, rope_theta_local, Linear RoPE, QK-norm, 7 KV "
	            "types, 4-slot batched)\n");

	if (g_failures > 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_gemma_hip\n");
	return 0;
}
