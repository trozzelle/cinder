/*
 * Cinder: tests/test_engine_gemma4_hip.cpp
 *
 * Live AMD R9700 (gfx1201) HIP 7 parity tests for Google Gemma 4 text variants
 * against the FP32 CPU reference oracle:
 *   1. E2B / E4B: heterogeneous SWA (hd=256) / Global (hd=512 non-flash paged GQA),
 *      cross-layer KV sharing, k_eq_v, weightless v_norm, double-wide shared MLP,
 *      proportional global RoPE, layer_output_scale, stateless host token PLE,
 *      prefill + eager decode + HIP Graph decode capture + batched decode.
 *   2. 26B-A4B MoE: parallel dense GeGLU + routed GeGLU MoE (fused gate_up & split),
 *      Gemma4TextRouter (unit RMS norm + 1/sqrt(d_model) * router_scale + per_expert_scale),
 *      ffn_post_norm_1/2, ExpertSplit primary/worker split MoE.
 *
 * Skips with exit 0 when no live R9700 HIP device is attached unless CINDER_REQUIRE_HIP=1.
 */
#include "backend.h"
#include "model_store.h"
#include "rope_math.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace
{

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

struct ScopedGraphEnv {
	bool had = false;
	std::string prev;
	explicit ScopedGraphEnv(const char *val)
	{
		if (const char *cur = std::getenv("CINDER_NO_HIP_GRAPH")) {
			had = true;
			prev = cur;
		}
		if (val)
			::setenv("CINDER_NO_HIP_GRAPH", val, 1);
		else
			::unsetenv("CINDER_NO_HIP_GRAPH");
	}
	~ScopedGraphEnv()
	{
		if (had)
			::setenv("CINDER_NO_HIP_GRAPH", prev.c_str(), 1);
		else
			::unsetenv("CINDER_NO_HIP_GRAPH");
	}
};

float rel_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 1e9f;
	double num = 0.0, den = 0.0;
	for (size_t i = 0; i < a.size(); i++) {
		const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
		num += d * d;
		den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
	}
	return static_cast<float>(std::sqrt(num / (den + 1e-12)));
}

int32_t tok_at(uint32_t i, uint32_t vocab, uint32_t bias)
{
	return static_cast<int32_t>(((i * 7u + 3u + bias) % (vocab - 1u)) + 1u);
}

class SyntheticGemma4Store final : public ModelStore
{
public:
	SyntheticGemma4Store(ModelConfig cfg, uint32_t seed, bool fused_exps)
	    : cfg_(std::move(cfg)), state_(seed)
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t nh = cfg_.n_heads;
		const uint32_t v = cfg_.vocab_size;

		add_f32("token_embd.weight", {d, v}, 0.08f);
		add_norm("output_norm.weight", {d});
		add_f32("output.weight", {d, v}, 0.08f);

		if (!cfg_.rope_scaling.rope_freqs_factors.empty())
			add_vec("rope_freqs.weight", {cfg_.rope_scaling.rope_freqs_factors.size()},
			        cfg_.rope_scaling.rope_freqs_factors);

		if (cfg_.has_gemma4_ple()) {
			const uint32_t ple_d = cfg_.gemma4_ple_dim;
			const uint64_t ple_v = cfg_.gemma4_ple_vocab_size;
			add_f32("per_layer_token_embd.weight", {cfg_.n_layers * ple_d, ple_v},
			        0.06f);
			add_f32("per_layer_model_proj.weight", {d, cfg_.n_layers * ple_d}, 0.06f);
			add_norm("per_layer_proj_norm.weight", {ple_d});
		}

		for (uint32_t l = 0u; l < cfg_.n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			const uint32_t hd = cfg_.head_dim_for_layer(l);
			const uint32_t nkvh = cfg_.n_kv_heads_for_layer(l);
			const uint32_t dff = cfg_.d_ff_for_layer(l);
			const bool owns_kv = cfg_.layer_owns_kv(l);
			const bool k_eq_v = cfg_.layer_k_eq_v(l);

			add_norm(p + "attn_norm.weight", {d});
			add_norm(p + "attn_post_norm.weight", {d});
			add_norm(p + "ffn_norm.weight", {d});
			add_norm(p + "ffn_post_norm.weight", {d});

			add_f32(p + "attn_q.weight", {d, nh * hd}, 0.05f);
			add_norm(p + "attn_q_norm.weight", {hd});
			if (owns_kv) {
				add_f32(p + "attn_k.weight", {d, nkvh * hd}, 0.05f);
				add_norm(p + "attn_k_norm.weight", {hd});
				if (!k_eq_v)
					add_f32(p + "attn_v.weight", {d, nkvh * hd}, 0.05f);
			}
			add_f32(p + "attn_output.weight", {nh * hd, d}, 0.05f);

			add_f32(p + "ffn_gate.weight", {d, dff}, 0.05f);
			add_f32(p + "ffn_up.weight", {d, dff}, 0.05f);
			add_f32(p + "ffn_down.weight", {dff, d}, 0.05f);

			if (cfg_.moe_parallel_dense && cfg_.n_experts > 0u) {
				const uint32_t ne = cfg_.n_experts;
				const uint32_t edff = cfg_.d_ff_expert;
				add_norm(p + "post_ffw_norm_1.weight", {d});
				add_norm(p + "pre_ffw_norm_2.weight", {d});
				add_norm(p + "post_ffw_norm_2.weight", {d});
				add_f32(p + "ffn_gate_inp.weight", {d, ne}, 0.1f);
				add_norm(p + "ffn_gate_inp.scale", {d});
				add_norm(p + "ffn_down_exps.scale", {ne});
				/* Draw in identical [e][gate | up] logical order so fused and split
				 * stores represent the exact same expert weights. */
				const size_t half = static_cast<size_t>(d) * edff;
				std::vector<float> fused(static_cast<size_t>(ne) * 2u * half);
				for (float &x : fused)
					x = next_f(0.05f);
				if (fused_exps) {
					add_vec(p + "ffn_gate_up_exps.weight", {d, 2u * edff, ne},
					        std::move(fused));
				} else {
					std::vector<float> gate(static_cast<size_t>(ne) * half);
					std::vector<float> up(static_cast<size_t>(ne) * half);
					for (uint32_t e = 0u; e < ne; ++e) {
						const float *src =
							fused.data() +
							static_cast<size_t>(e) * 2u * half;
						std::memcpy(gate.data() +
						                    static_cast<size_t>(e) * half,
						            src, half * sizeof(float));
						std::memcpy(up.data() +
						                    static_cast<size_t>(e) * half,
						            src + half, half * sizeof(float));
					}
					add_vec(p + "ffn_gate_exps.weight", {d, edff, ne},
					        std::move(gate));
					add_vec(p + "ffn_up_exps.weight", {d, edff, ne},
					        std::move(up));
				}
				add_f32(p + "ffn_down_exps.weight", {edff, d, ne}, 0.05f);
			}

			if (cfg_.has_gemma4_ple()) {
				const uint32_t ple_d = cfg_.gemma4_ple_dim;
				add_f32(p + "inp_gate.weight", {d, ple_d}, 0.05f);
				add_f32(p + "proj.weight", {ple_d, d}, 0.05f);
				add_norm(p + "post_norm.weight", {d});
			}

			if (cfg_.has_layer_scalar)
				add_vec(p + "layer_output_scale.weight", {1u}, {0.75f});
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
		const float u = static_cast<float>(state_ & 0xFFFFu) / 32768.0f - 1.0f;
		return u * scale;
	}
	void add_f32(const std::string &name, const std::vector<uint64_t> &dims, float scale)
	{
		uint64_t ne = 1u;
		for (uint64_t x : dims)
			ne *= x;
		std::vector<float> v(ne);
		for (float &x : v)
			x = next_f(scale);
		add_vec(name, dims, std::move(v));
	}
	void add_norm(const std::string &name, const std::vector<uint64_t> &dims)
	{
		uint64_t ne = 1u;
		for (uint64_t x : dims)
			ne *= x;
		std::vector<float> v(ne);
		for (float &x : v)
			x = 1.0f + next_f(0.15f);
		add_vec(name, dims, std::move(v));
	}
	void add_vec(const std::string &name, const std::vector<uint64_t> &dims,
	             std::vector<float> vals)
	{
		auto buf = std::make_unique<std::vector<float>>(std::move(vals));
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

const char *env_or(const char *k, const char *def)
{
	const char *v = std::getenv(k);
	return (v && v[0]) ? v : def;
}

std::unique_ptr<ComputeBackend> make_hip()
{
	return create_hip_backend(env_or("CINDER_HIP_LIB", ""), env_or("CINDER_HSACO", ""));
}

int load_and_alloc(ComputeBackend &b, const ModelStore &st, const ModelConfig &cfg,
                   uint32_t max_seq, uint32_t max_slots, uint32_t chunk, KvCacheType kv)
{
	int rc = b.load_model(st, cfg, 0u, cfg.n_layers, true, true);
	if (rc != 0)
		return rc;
	KvPoolConfig pc{};
	pc.max_seq_len = max_seq;
	pc.max_slots = max_slots;
	pc.kv_type_k = kv;
	pc.kv_type_v = kv;
	pc.prefill_chunk = chunk;
	return b.alloc_state_paged(pc);
}

int prefill_gemma4(ComputeBackend &b, const ModelConfig &cfg, uint32_t slot,
                   const std::vector<int32_t> &toks, uint32_t chunk)
{
	const uint32_t total = static_cast<uint32_t>(toks.size());
	for (uint32_t off = 0u; off < total; off += chunk) {
		const uint32_t n = std::min(chunk, total - off);
		if (cfg.needs_ple_tokens()) {
			int rc = b.set_ple_tokens_slot(slot, toks.data() + off, off, n);
			if (rc != 0)
				return rc;
		}
		int rc = b.embed_tokens(toks.data() + off, n);
		if (rc != 0)
			return rc;
		rc = b.run_layer_range_slot(0u, cfg.n_layers, slot, off, n);
		if (rc != 0)
			return rc;
	}
	return 0;
}

int decode_one_gemma4(ComputeBackend &b, const ModelConfig &cfg, uint32_t slot, uint32_t pos,
                      int32_t tok, std::vector<float> &logits)
{
	if (cfg.needs_ple_tokens()) {
		int rc = b.set_ple_tokens_slot(slot, &tok, pos, 1u);
		if (rc != 0)
			return rc;
	}
	int rc = b.embed_tokens(&tok, 1u);
	if (rc != 0)
		return rc;
	rc = b.run_layer_range_slot(0u, cfg.n_layers, slot, pos, 1u);
	if (rc != 0)
		return rc;
	logits.resize(cfg.vocab_size);
	return b.final_norm_and_lm_head(1u, true, logits.data());
}

ModelConfig make_e2b_cfg()
{
	ModelConfig cfg{};
	cfg.arch = ArchKind::Gemma4;
	cfg.vocab_size = 48u;
	cfg.n_layers = 4u;
	cfg.d_model = 128u;
	cfg.d_ff = 128u;
	cfg.layer_d_ff = {128u, 128u, 256u, 256u};
	cfg.n_heads = 4u;
	cfg.n_kv_heads = 2u;
	cfg.layer_n_kv_heads = {2u, 1u, 2u, 1u};
	cfg.head_dim = 512u;
	cfg.rotary_dim = 512u;
	cfg.layer_head_dims = {256u, 512u, 256u, 512u};
	cfg.sliding_window = 6u;
	cfg.layer_sliding_windows = {6u, 0u, 6u, 0u};
	cfg.layer_kv_source = {-1, -1, 0, 1};
	cfg.max_seq_len = 128u;
	cfg.rope_theta = 1000000.0f;
	cfg.rope_theta_local = 10000.0f;
	cfg.rope_neox = true;
	cfg.rms_eps = 1e-6f;
	cfg.embed_scale = std::sqrt(static_cast<float>(cfg.d_model));
	cfg.ffn_act = FfnActivation::GeGluTanh;
	cfg.has_post_norms = true;
	cfg.has_qk_norm = true;
	cfg.has_v_norm_weightless = true;
	cfg.attention_k_eq_v = true;
	cfg.has_layer_scalar = true;
	cfg.final_logit_softcap = 30.0f;
	cfg.gemma4_ple_dim = 16u;
	cfg.gemma4_ple_vocab_size = 32u;
	cfg.rope_scaling.type = RopeScalingType::Proportional;
	cfg.rope_scaling.partial_rotary_factor = 0.25f;
	cfg.rope_scaling.rope_freqs_factors.assign(256u, 0.0f);
	for (uint32_t i = 0u; i < 64u; i++)
		cfg.rope_scaling.rope_freqs_factors[i] =
			std::pow(1000000.0f, static_cast<float>(i) / 64.0f);
	return cfg;
}

ModelConfig make_26b_moe_cfg()
{
	ModelConfig cfg{};
	cfg.arch = ArchKind::Gemma4;
	cfg.vocab_size = 48u;
	cfg.n_layers = 2u;
	cfg.d_model = 128u;
	cfg.d_ff = 128u;
	cfg.d_ff_expert = 64u;
	cfg.n_experts = 4u;
	cfg.n_experts_used = 2u;
	cfg.n_heads = 4u;
	cfg.n_kv_heads = 2u;
	cfg.layer_n_kv_heads = {2u, 1u};
	cfg.head_dim = 256u;
	cfg.rotary_dim = 256u;
	cfg.sliding_window = 6u;
	cfg.layer_sliding_windows = {6u, 0u};
	cfg.max_seq_len = 128u;
	cfg.rope_theta = 1000000.0f;
	cfg.rope_theta_local = 10000.0f;
	cfg.rope_neox = true;
	cfg.rms_eps = 1e-6f;
	cfg.embed_scale = std::sqrt(static_cast<float>(cfg.d_model));
	cfg.ffn_act = FfnActivation::GeGluTanh;
	cfg.moe_ffn_act = FfnActivation::GeGluTanh;
	cfg.moe_parallel_dense = true;
	cfg.moe_router_rms_scale = true;
	cfg.norm_topk_prob = true;
	cfg.expert_weights_norm = true;
	cfg.routed_scaling_factor = 1.0f;
	cfg.has_post_norms = true;
	cfg.has_qk_norm = true;
	cfg.has_v_norm_weightless = true;
	cfg.attention_k_eq_v = true;
	cfg.has_layer_scalar = true;
	return cfg;
}

void test_e2b_parity(KvCacheType kv, bool use_graphs)
{
	const ModelConfig cfg = make_e2b_cfg();
	SyntheticGemma4Store store(cfg, 1001u + static_cast<uint32_t>(kv), false);

	ScopedGraphEnv graph_guard(use_graphs ? nullptr : "1");
	auto cpu = create_cpu_backend();
	auto hip = make_hip();
	CHECK(cpu && hip, "create CPU & HIP backends for E2B");
	if (!cpu || !hip)
		return;

	CHECK(load_and_alloc(*cpu, store, cfg, 128u, 2u, 16u, kv) == 0, "cpu load E2B");
	CHECK(load_and_alloc(*hip, store, cfg, 128u, 2u, 16u, kv) == 0, "hip load E2B");

	const uint32_t seq_len = 19u;
	std::vector<int32_t> toks(seq_len);
	for (uint32_t i = 0u; i < seq_len; i++)
		toks[i] = tok_at(i, cfg.vocab_size, 0u);
	CHECK(prefill_gemma4(*cpu, cfg, 0u, toks, 16u) == 0, "cpu prefill E2B");
	CHECK(prefill_gemma4(*hip, cfg, 0u, toks, 16u) == 0, "hip prefill E2B");

	for (uint32_t step = 0u; step < 3u; step++) {
		const int32_t tok = tok_at(seq_len + step, cfg.vocab_size, 1u);
		std::vector<float> lc, lh;
		CHECK(decode_one_gemma4(*cpu, cfg, 0u, seq_len + step, tok, lc) == 0,
		      "cpu decode E2B");
		CHECK(decode_one_gemma4(*hip, cfg, 0u, seq_len + step, tok, lh) == 0,
		      "hip decode E2B");
		const float tol =
			(kv == KvCacheType::F16 || kv == KvCacheType::BF16) ? 4e-3f : 2e-2f;
		CHECK(rel_diff(lh, lc) <= tol, "E2B parity decode logits match CPU oracle");
	}

	/* 2-slot batched decode parity (exercises set_ple_tokens_batched + run_layer_range_batched). */
	std::vector<int32_t> toks1(10u);
	for (uint32_t i = 0u; i < 10u; i++)
		toks1[i] = tok_at(i, cfg.vocab_size, 3u);
	CHECK(prefill_gemma4(*cpu, cfg, 1u, toks1, 16u) == 0, "cpu slot1 prefill E2B");
	CHECK(prefill_gemma4(*hip, cfg, 1u, toks1, 16u) == 0, "hip slot1 prefill E2B");
	const BatchItem items[2] = {{0u, seq_len + 3u}, {1u, 10u}};
	const int32_t btoks[2] = {tok_at(seq_len + 3u, cfg.vocab_size, 2u),
	                          tok_at(10u, cfg.vocab_size, 4u)};
	std::vector<float> bcpu(2u * cfg.vocab_size), bhip(2u * cfg.vocab_size);
	auto run_batched = [&](ComputeBackend &be, std::vector<float> &out) -> int {
		int rc = be.reserve_batch_kv_blocks(items, 2u);
		if (rc != 0)
			return rc;
		rc = be.set_ple_tokens_batched(items, btoks, 2u);
		if (rc != 0)
			return rc;
		rc = be.embed_tokens(btoks, 2u);
		if (rc != 0)
			return rc;
		rc = be.run_layer_range_batched(0u, cfg.n_layers, items, 2u);
		if (rc != 0)
			return rc;
		return be.final_norm_and_lm_head(2u, false, out.data());
	};
	CHECK(run_batched(*cpu, bcpu) == 0, "cpu batched decode E2B");
	CHECK(run_batched(*hip, bhip) == 0, "hip batched decode E2B");
	const float btol = (kv == KvCacheType::F16 || kv == KvCacheType::BF16) ? 4e-3f : 2e-2f;
	CHECK(rel_diff(bhip, bcpu) <= btol, "E2B parity 2-slot batched decode matches CPU oracle");
}

void test_26b_moe_parity()
{
	const ModelConfig cfg = make_26b_moe_cfg();
	SyntheticGemma4Store fused_store(cfg, 2001u, true);
	SyntheticGemma4Store split_store(cfg, 2001u, false);

	ScopedGraphEnv graph_guard("1");
	auto cpu = create_cpu_backend();
	auto hip_fused = make_hip();
	auto hip_split = make_hip();
	CHECK(cpu && hip_fused && hip_split, "create backends for 26B-A4B");
	if (!cpu || !hip_fused || !hip_split)
		return;

	CHECK(load_and_alloc(*cpu, fused_store, cfg, 128u, 1u, 16u, KvCacheType::F16) == 0,
	      "cpu load 26B");
	CHECK(load_and_alloc(*hip_fused, fused_store, cfg, 128u, 1u, 16u, KvCacheType::F16) == 0,
	      "hip fused load 26B");
	CHECK(load_and_alloc(*hip_split, split_store, cfg, 128u, 1u, 16u, KvCacheType::F16) == 0,
	      "hip split load 26B");

	std::vector<int32_t> toks(12u);
	for (uint32_t i = 0u; i < 12u; i++)
		toks[i] = tok_at(i, cfg.vocab_size, 2u);
	CHECK(prefill_gemma4(*cpu, cfg, 0u, toks, 8u) == 0, "cpu prefill 26B");
	CHECK(prefill_gemma4(*hip_fused, cfg, 0u, toks, 8u) == 0, "hip fused prefill 26B");
	CHECK(prefill_gemma4(*hip_split, cfg, 0u, toks, 8u) == 0, "hip split prefill 26B");

	std::vector<float> lc, lf, ls;
	CHECK(decode_one_gemma4(*cpu, cfg, 0u, 12u, 9, lc) == 0, "cpu decode 26B");
	CHECK(decode_one_gemma4(*hip_fused, cfg, 0u, 12u, 9, lf) == 0, "hip fused decode 26B");
	CHECK(decode_one_gemma4(*hip_split, cfg, 0u, 12u, 9, ls) == 0, "hip split decode 26B");
	CHECK(rel_diff(lf, lc) <= 4e-3f, "26B fused MoE matches CPU oracle");
	CHECK(rel_diff(ls, lc) <= 4e-3f, "26B split MoE matches CPU oracle");

	/* ExpertSplit primary [0, 2) + worker [2, 4) vs CPU oracle. */
	auto es_cpu = create_cpu_backend();
	auto pri = make_hip();
	auto wrk = make_hip();
	CHECK(es_cpu && pri && wrk, "create ExpertSplit backends");
	if (!es_cpu || !pri || !wrk)
		return;
	CHECK(load_and_alloc(*es_cpu, fused_store, cfg, 128u, 1u, 16u, KvCacheType::F16) == 0,
	      "es_cpu load");
	const ExpertSlice ps{0u, 2u, false, false};
	const ExpertSlice ws{2u, 4u, true, false};
	CHECK(pri->load_model(fused_store, cfg, 0u, cfg.n_layers, true, true, ps) == 0, "pri load");
	CHECK(wrk->load_model(fused_store, cfg, 0u, cfg.n_layers, false, false, ws) == 0,
	      "wrk load");
	KvPoolConfig pc{128u, 1u, 16u, KvCacheType::F16, KvCacheType::F16};
	CHECK(pri->alloc_state_paged(pc) == 0, "pri alloc");
	CHECK(wrk->alloc_state(16u) == 0, "wrk alloc");

	macrdna_metal_ctx_t *mctx = nullptr;
	macrdna_metal_buf_t *shared = nullptr;
	CHECK(macrdna_metal_ctx_create(&mctx) == 0, "metal ctx");
	CHECK(macrdna_metal_hip_alloc(mctx, wrk->hip_alloc_fns(), 65536u,
	                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0,
	      "shared buf");
	if (shared) {
		const int32_t tok = 7;
		CHECK(es_cpu->embed_tokens(&tok, 1u) == 0 &&
		              es_cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0,
		      "es_cpu step");
		CHECK(pri->embed_tokens(&tok, 1u) == 0, "pri embed");
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			uint32_t remote = 0u;
			CHECK(pri->run_layer_split_moe_begin_slot(l, 0u, 0u, 1u, 2u, 4u, shared, 0u,
			                                          4096u, true, &remote) == 0,
			      "es begin");
			CHECK(pri->run_layer_split_moe_local(l, 1u) == 0, "es local");
			if (remote != 0u)
				CHECK(wrk->run_moe_experts_from_shared(l, 1u, shared, 0u, 4096u,
				                                       8192u, true) == 0,
				      "es worker");
			CHECK(pri->run_layer_split_moe_finish(l, 1u, shared, 8192u, remote != 0u,
			                                      true) == 0,
			      "es finish");
		}
		std::vector<float> ec, ep;
		ec.resize(cfg.vocab_size);
		ep.resize(cfg.vocab_size);
		CHECK(es_cpu->final_norm_and_lm_head(1u, true, ec.data()) == 0 &&
		              pri->final_norm_and_lm_head(1u, true, ep.data()) == 0,
		      "es final norm");
		CHECK(rel_diff(ep, ec) <= 4e-3f, "26B ExpertSplit matches CPU oracle");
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
				std::fprintf(
					stderr,
					"[FAIL] CINDER_REQUIRE_HIP=1 set but no live R9700 HIP "
					"device is available\n");
				return 1;
			}
			std::printf("[SKIP] No live R9700 HIP device available (set "
			            "CINDER_REQUIRE_HIP=1 to fail).\n");
			return 0;
		}
	}

	for (const bool graphs : {false, true}) {
		test_e2b_parity(KvCacheType::F16, graphs);
		test_e2b_parity(KvCacheType::Q8_0, graphs);
	}
	std::printf("  [done] Gemma 4 E2B/E4B parity (hd=512, KV sharing, k_eq_v, v_norm, PLE, "
	            "eager + graph)\n");

	test_26b_moe_parity();
	std::printf("  [done] Gemma 4 26B-A4B MoE + parallel dense + ExpertSplit parity\n");

	if (g_failures != 0) {
		std::fprintf(stderr, "[FAIL] test_engine_gemma4_hip: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_gemma4_hip: all Gemma 4 HIP parity tests passed\n");
	return 0;
}
