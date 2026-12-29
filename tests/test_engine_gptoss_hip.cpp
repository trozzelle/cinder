/*
 * Cinder: tests/test_engine_gptoss_hip.cpp
 *
 * Live R9700 HIP parity of OpenAI gpt-oss (ArchKind::GptOss) against the CpuRefBackend oracle:
 *   - Per-head attention sinks (attn_sinks.weight) across FlashAttention prefill (head_dim
 *     64/128/256), single-pass paged decode, Split-K, GQA-grouped Split-K, batched decode,
 *     and HIP Graph indirect decode (_ind).
 *   - MoE pre-gate router bias (moe_router_bias_pre_gate), softmax-after-top-K, fused
 *     interleaved gate_up_exps vs. split gate_exps / up_exps, per-expert biases,
 *     GptOssSwiGlu (alpha=1.702, up_bias=1.0, upper-only gate clamp, symmetric up clamp),
 *     pre-weight down_exps_bias, and ExpertSplit slicing.
 *   - Alternating sliding-window attention + YaRN RoPE, snapshot capture/restore, all 7 KV
 *     cache formats, and 4-slot batched decode.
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

class SyntheticGptOssStore : public ModelStore
{
public:
	SyntheticGptOssStore(const ModelConfig &cfg, uint32_t seed, bool fused_interleaved = true,
	                     bool with_biases = true)
	    : cfg_(cfg), state_(seed)
	{
		const uint32_t d = cfg.d_model;
		const uint32_t nh = cfg.n_heads;
		const uint32_t nkvh = cfg.n_kv_heads;
		const uint32_t hd = cfg.head_dim;
		const uint32_t q_dim = nh * hd;
		const uint32_t kv_dim = nkvh * hd;
		const uint32_t n_exp = cfg.n_experts;
		const uint32_t d_ff_exp = cfg.d_ff_expert;

		add_f32("token_embd.weight", {d, cfg.vocab_size}, 0.15f);
		add_norm("output_norm.weight", {d});
		add_f32("output.weight", {d, cfg.vocab_size}, 0.15f);

		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			add_norm(p + "attn_norm.weight", {d});
			add_norm(p + "ffn_norm.weight", {d});

			add_f32(p + "attn_q.weight", {d, q_dim}, 0.08f);
			add_f32(p + "attn_k.weight", {d, kv_dim}, 0.08f);
			add_f32(p + "attn_v.weight", {d, kv_dim}, 0.08f);
			add_f32(p + "attn_output.weight", {q_dim, d}, 0.08f);
			if (with_biases) {
				add_f32(p + "attn_q.bias", {q_dim}, 0.03f);
				add_f32(p + "attn_k.bias", {kv_dim}, 0.03f);
				add_f32(p + "attn_v.bias", {kv_dim}, 0.03f);
				add_f32(p + "attn_output.bias", {d}, 0.03f);
			}
			if (cfg.has_attn_sinks) {
				std::vector<float> sinks(nh);
				for (uint32_t h = 0u; h < nh; h++)
					sinks[h] = -0.35f + 0.8f * static_cast<float>(h) +
					           0.2f * static_cast<float>(l);
				add_vec(p + "attn_sinks.weight", {nh}, std::move(sinks));
			}

			if (n_exp > 0u) {
				add_f32(p + "ffn_gate_inp.weight", {d, n_exp}, 0.12f);
				if (with_biases && cfg.moe_router_bias_pre_gate)
					add_f32(p + "ffn_gate_inp.bias", {n_exp}, 0.20f);

				auto wg = gen_vec(static_cast<size_t>(n_exp) * d_ff_exp * d, 0.10f);
				auto wu = gen_vec(static_cast<size_t>(n_exp) * d_ff_exp * d, 0.10f);
				auto bg = gen_vec(static_cast<size_t>(n_exp) * d_ff_exp, 0.15f);
				auto bu = gen_vec(static_cast<size_t>(n_exp) * d_ff_exp, 0.15f);

				if (fused_interleaved) {
					std::vector<float> gu(static_cast<size_t>(n_exp) * 2u *
					                      d_ff_exp * d);
					for (uint32_t e = 0u; e < n_exp; e++) {
						for (uint32_t j = 0u; j < d_ff_exp; j++) {
							const float *gr =
								wg.data() +
								(static_cast<size_t>(e) * d_ff_exp +
							         j) * d;
							const float *ur =
								wu.data() +
								(static_cast<size_t>(e) * d_ff_exp +
							         j) * d;
							std::memcpy(
								gu.data() +
									(static_cast<size_t>(e) *
							                         2u * d_ff_exp +
							                 2u * j) *
										d,
								gr, d * sizeof(float));
							std::memcpy(
								gu.data() +
									(static_cast<size_t>(e) *
							                         2u * d_ff_exp +
							                 2u * j + 1u) *
										d,
								ur, d * sizeof(float));
						}
					}
					add_vec(p + "ffn_gate_up_exps.weight",
					        {d, 2u * d_ff_exp, n_exp}, std::move(gu));
					if (with_biases) {
						std::vector<float> bgu(static_cast<size_t>(n_exp) *
						                       2u * d_ff_exp);
						for (uint32_t e = 0u; e < n_exp; e++) {
							for (uint32_t j = 0u; j < d_ff_exp; j++) {
								bgu[static_cast<size_t>(e) * 2u *
								            d_ff_exp +
								    2u * j] =
									bg[static_cast<size_t>(e) *
								                   d_ff_exp +
								           j];
								bgu[static_cast<size_t>(e) * 2u *
								            d_ff_exp +
								    2u * j + 1u] =
									bu[static_cast<size_t>(e) *
								                   d_ff_exp +
								           j];
							}
						}
						add_vec(p + "ffn_gate_up_exps.bias",
						        {2u * d_ff_exp, n_exp}, std::move(bgu));
					}
				} else {
					add_vec(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp},
					        std::move(wg));
					add_vec(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp},
					        std::move(wu));
					if (with_biases) {
						add_vec(p + "ffn_gate_exps.bias", {d_ff_exp, n_exp},
						        std::move(bg));
						add_vec(p + "ffn_up_exps.bias", {d_ff_exp, n_exp},
						        std::move(bu));
					}
				}
				add_f32(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp}, 0.10f);
				if (with_biases)
					add_f32(p + "ffn_down_exps.bias", {d, n_exp}, 0.10f);
			} else {
				add_f32(p + "ffn_gate.weight", {d, cfg.d_ff}, 0.08f);
				add_f32(p + "ffn_up.weight", {d, cfg.d_ff}, 0.08f);
				add_f32(p + "ffn_down.weight", {cfg.d_ff, d}, 0.08f);
			}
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
	uint32_t nh;
	uint32_t nkv;
	uint32_t n_exp;
	uint32_t top_k;
	uint32_t sw;
	uint32_t seq_len;
	uint32_t chunk;
	uint32_t max_seq;
	uint32_t n_decode;
};

ModelConfig make_gptoss_cfg(const Scenario &sc, bool fused_interleaved = true)
{
	ModelConfig cfg{};
	cfg.arch = (sc.n_exp > 0u) ? ArchKind::GptOss : ArchKind::Qwen3;
	cfg.vocab_size = 64u;
	cfg.n_layers = sc.n_layers;
	cfg.d_model = 64u;
	cfg.d_ff = 128u;
	cfg.d_ff_expert = (sc.n_exp > 0u) ? 64u : 0u;
	cfg.n_experts = sc.n_exp;
	cfg.n_experts_used = sc.top_k;
	cfg.n_heads = sc.nh;
	cfg.n_kv_heads = sc.nkv;
	cfg.head_dim = sc.hd;
	cfg.rotary_dim = sc.hd;
	cfg.max_seq_len = sc.max_seq;
	cfg.rope_theta = 150000.0f;
	cfg.rope_neox = true;
	cfg.rms_eps = 1e-5f;
	cfg.has_qkv_bias = true;
	cfg.has_attn_sinks = true;
	if (sc.sw > 0u) {
		cfg.sliding_window = sc.sw;
		cfg.layer_sliding_windows.resize(sc.n_layers);
		for (uint32_t l = 0u; l < sc.n_layers; l++)
			cfg.layer_sliding_windows[l] = ((l & 1u) == 0u) ? sc.sw : 0u;
	}
	if (sc.n_exp > 0u) {
		cfg.expert_weights_norm = false;
		cfg.expert_weights_scale = 1.0f;
		cfg.moe_softmax_after_topk = true;
		cfg.moe_router_bias_pre_gate = true;
		cfg.moe_gate_up_interleaved = fused_interleaved;
		cfg.ffn_act = FfnActivation::GptOssSwiGlu;
		cfg.swiglu_limit = 7.0f;
		cfg.swiglu_alpha = 1.702f;
		cfg.swiglu_up_bias = 1.0f;
	} else {
		cfg.ffn_act = FfnActivation::SwiGlu;
	}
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
		return 5e-3f;
	case KvCacheType::BF16:
	case KvCacheType::Q8_0:
		return 2.5e-2f;
	default:
		return 9e-2f;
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

int load_and_alloc(ComputeBackend &be, const SyntheticGptOssStore &store, const ModelConfig &cfg,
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

void run_scenario(const Scenario &sc, KvCacheType kv, bool graphs, bool fused_interleaved = true)
{
	const ModelConfig cfg = make_gptoss_cfg(sc, fused_interleaved);
	SyntheticGptOssStore store(cfg, 9191u + sc.hd, fused_interleaved, /*with_biases=*/true);
	char label[160];
	std::snprintf(label, sizeof(label), "%s kv=%u graphs=%d fused=%d", sc.name,
	              static_cast<unsigned>(kv), graphs ? 1 : 0, fused_interleaved ? 1 : 0);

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

void run_fused_vs_split_and_expertsplit_check()
{
	const Scenario sc{"gptoss-split", 2u, 32u, 4u, 2u, 4u, 2u, 16u, 24u, 16u, 128u, 2u};
	const ModelConfig cfg_fused = make_gptoss_cfg(sc, /*fused_interleaved=*/true);
	const ModelConfig cfg_split = make_gptoss_cfg(sc, /*fused_interleaved=*/false);
	SyntheticGptOssStore fused_store(cfg_fused, 4242u, /*fused_interleaved=*/true, true);
	SyntheticGptOssStore split_store(cfg_split, 4242u, /*fused_interleaved=*/false, true);

	set_graphs(false);
	auto hip_fused = make_hip();
	auto hip_split = make_hip();
	CHECK(hip_fused != nullptr && hip_split != nullptr, "create HIP backends for fused/split");
	if (!hip_fused || !hip_split)
		return;

	CHECK(load_and_alloc(*hip_fused, fused_store, cfg_fused, 128u, 1u, sc.chunk,
	                     KvCacheType::F16) == 0,
	      "load/alloc fused");
	CHECK(load_and_alloc(*hip_split, split_store, cfg_split, 128u, 1u, sc.chunk,
	                     KvCacheType::F16) == 0,
	      "load/alloc split");

	std::vector<int32_t> toks(sc.seq_len);
	for (uint32_t i = 0u; i < sc.seq_len; i++)
		toks[i] = tok_at(i, cfg_fused.vocab_size, 0u);
	CHECK(prefill(*hip_fused, cfg_fused, 0u, toks, sc.chunk) == 0, "prefill fused");
	CHECK(prefill(*hip_split, cfg_split, 0u, toks, sc.chunk) == 0, "prefill split");

	std::vector<float> lf, ls;
	CHECK(decode_one(*hip_fused, cfg_fused, 0u, sc.seq_len, 7, lf) == 0, "decode fused");
	CHECK(decode_one(*hip_split, cfg_split, 0u, sc.seq_len, 7, ls) == 0, "decode split");
	CHECK(rel_diff(lf, ls) <= 4e-3f,
	      "HIP fused interleaved gate_up matches split gate/up projections");

	/* ExpertSplit parity: primary [0, 2) + worker [2, 4) vs. CPU oracle. */
	auto cpu = create_cpu_backend();
	auto prim = make_hip();
	auto work = make_hip();
	CHECK(cpu && prim && work, "create ExpertSplit backends");
	if (!cpu || !prim || !work)
		return;
	CHECK(load_and_alloc(*cpu, fused_store, cfg_fused, 128u, 1u, sc.chunk, KvCacheType::F16) ==
	              0,
	      "cpu load for expertsplit");
	const ExpertSlice ps{0u, 2u, false, false};
	const ExpertSlice ws{2u, 4u, true, false};
	CHECK(prim->load_model(fused_store, cfg_fused, 0u, cfg_fused.n_layers, true, true, ps) == 0,
	      "prim load expertsplit");
	CHECK(work->load_model(fused_store, cfg_fused, 0u, cfg_fused.n_layers, false, false, ws) ==
	              0,
	      "work load expertsplit");
	KvPoolConfig pc{};
	pc.max_seq_len = 128u;
	pc.max_slots = 1u;
	pc.kv_type_k = KvCacheType::F16;
	pc.kv_type_v = KvCacheType::F16;
	pc.prefill_chunk = sc.chunk;
	CHECK(prim->alloc_state_paged(pc) == 0, "prim alloc_state_paged");
	CHECK(work->alloc_state(sc.chunk) == 0, "work alloc_state");

	macrdna_metal_ctx_t *mctx = nullptr;
	macrdna_metal_buf_t *shared = nullptr;
	CHECK(macrdna_metal_ctx_create(&mctx) == 0, "create metal ctx");
	CHECK(macrdna_metal_hip_alloc(mctx, work->hip_alloc_fns(), 65536u,
	                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0,
	      "alloc shared slab");
	if (shared) {
		const int32_t tok = 7;
		CHECK(cpu->embed_tokens(&tok, 1u) == 0 &&
		              cpu->run_layer_range_slot(0u, cfg_fused.n_layers, 0u, 0u, 1u) == 0,
		      "cpu single tok");
		CHECK(prim->embed_tokens(&tok, 1u) == 0, "prim embed");
		for (uint32_t l = 0u; l < cfg_fused.n_layers; l++) {
			uint32_t remote = 0u;
			CHECK(prim->run_layer_split_moe_begin_slot(l, 0u, 0u, 1u, 2u, 4u, shared,
			                                           0u, 4096u, true, &remote) == 0,
			      "split moe begin");
			CHECK(prim->run_layer_split_moe_local(l, 1u) == 0, "split moe local");
			if (remote != 0u) {
				CHECK(work->run_moe_experts_from_shared(l, 1u, shared, 0u, 4096u,
				                                        8192u, true) == 0,
				      "split moe worker");
			}
			CHECK(prim->run_layer_split_moe_finish(l, 1u, shared, 8192u, remote != 0u,
			                                       true) == 0,
			      "split moe finish");
		}
		std::vector<float> lc(cfg_fused.vocab_size), lp(cfg_fused.vocab_size);
		CHECK(cpu->final_norm_and_lm_head(1u, true, lc.data()) == 0 &&
		              prim->final_norm_and_lm_head(1u, true, lp.data()) == 0,
		      "final norm expertsplit");
		CHECK(rel_diff(lp, lc) <= 4e-3f, "ExpertSplit gpt-oss matches CPU oracle");
		macrdna_metal_buf_destroy(shared);
	}
	if (mctx)
		macrdna_metal_ctx_destroy(mctx);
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

	/* 1. Full gpt-oss MoE across all 7 KV cache types (fused interleaved + biases). */
	const Scenario s_moe{"gptoss-moe", 2u, 32u, 4u, 2u, 4u, 2u, 16u, 37u, 16u, 128u, 4u};
	for (const bool graphs : {false, true}) {
		for (KvCacheType kv : all_types)
			run_scenario(s_moe, kv, graphs, /*fused_interleaved=*/true);
	}
	std::printf("  [done] gpt-oss MoE short SWA/Full (7 KV types, eager + graph fallback)\n");

	/* 2. Dense attention-sinks scenario with HIP Graph capture (_ind + Split-K _ind). */
	const Scenario s_sink_ind{
		"gptoss-sinks-ind", 2u, 32u, 4u, 2u, 0u, 0u, 16u, 37u, 16u, 128u, 4u};
	for (KvCacheType kv : quick_types)
		run_scenario(s_sink_ind, kv, true, false);
	std::printf("  [done] gpt-oss attention sinks HIP Graph (_ind)\n");

	/* 3. FlashAttention prefill (head_dim 64, 128, 256) with attention sinks + gpt-oss MoE. */
	for (const uint32_t hd : {64u, 128u, 256u}) {
		const Scenario fa{"gptoss-flash", 2u, hd, 4u, 2u, 4u, 2u, 32u, 99u, 80u, 512u, 3u};
		for (KvCacheType kv : quick_types)
			run_scenario(fa, kv, false, true);
	}
	std::printf("  [done] gpt-oss FlashAttention prefill (hd 64/128/256, sinks)\n");

	/* 4. Split-K and GQA-grouped Split-K with attention sinks (MoE + graph-captured dense). */
	const Scenario sk{"gptoss-splitk", 2u, 32u, 2u, 2u, 4u, 2u, 0u, 700u, 128u, 1024u, 3u};
	const Scenario sk_gqa{
		"gptoss-splitk-gqa", 2u, 64u, 4u, 2u, 4u, 2u, 0u, 700u, 128u, 1024u, 3u};
	const Scenario sk_ind{
		"gptoss-splitk-ind", 2u, 64u, 4u, 2u, 0u, 0u, 0u, 700u, 128u, 1024u, 3u};
	for (KvCacheType kv : quick_types) {
		run_scenario(sk, kv, false, true);
		run_scenario(sk_gqa, kv, false, true);
		run_scenario(sk_ind, kv, true, false);
	}
	run_fused_vs_split_and_expertsplit_check();
	std::printf("  [done] gpt-oss Split-K + GQA Split-K + fused-interleaved vs. split + "
	            "ExpertSplit parity\n");

	if (g_failures > 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_gptoss_hip\n");
	return 0;
}
