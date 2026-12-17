/*
 * Cinder: tests/test_engine_moe_cache.cpp
 *
 * Zero-GPU ASan/UBSan unit and parity tests for WS-4B PR 1:
 *   - MoeExpertCache LRU/frequency eviction, wave chunking (S=1..E-1),
 *     Auto discrete CPU-cold promotion threshold, and tentative/invalidate_slot rollback
 *   - ModelStore::materialize_expert_slice() (GgufFile, IsqModelStore, MetadataOnlyStore)
 *   - eval_moe_cold_cpu() numerical parity vs direct reference across SwiGLU,
 *     GPT-OSS clamped SwiGLU + biases + moe_scale_input, GeGluTanh, and ISQ formats
 */

#include "ggml_dequant.h"
#include "gguf.h"
#include "mla_model.h"
#include "model_config.h"
#include "model_store.h"
#include "moe_cold_cpu.h"
#include "moe_expert_cache.h"
#include "quant_format.h"
#include "quant_isq.h"
#include "mini_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace
{

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

struct ScopedTempFile {
	std::string path;
	explicit ScopedTempFile(std::string p) : path(std::move(p)) {}
	~ScopedTempFile()
	{
		if (!path.empty())
			(void)::unlink(path.c_str());
	}
};

std::string make_temp_gguf_path(const char *tag)
{
	char tmpl[128];
	std::snprintf(tmpl, sizeof(tmpl), "/tmp/cinder_%s_XXXXXX", tag);
	int fd = ::mkstemp(tmpl);
	if (fd >= 0)
		::close(fd);
	return std::string(tmpl);
}

void test_moe_cache_lru_and_frequency()
{
	MoeExpertCache cache;
	cache.init(/*n_layers=*/2u, MoeColdTier::GpuStream, /*promote_threshold=*/2u);
	CHECK(cache.configure_layer(0u, 0u, 8u, 3u) == 0, "configure layer 0 (S=3, E=8)");
	CHECK(cache.configure_layer(0u, 0u, 8u, 0u) == -EINVAL, "reject S=0");
	CHECK(cache.configure_layer(0u, 0u, 8u, 8u) == -EINVAL, "reject S==E");
	CHECK(cache.enabled() && cache.layer_cached(0u) && !cache.layer_cached(1u),
	      "layer_cached flags");

	MoeWavePlan plan;
	auto run_and_commit = [&](const std::vector<int32_t> &ids, uint32_t n_tok, uint32_t top_k) {
		std::vector<float> wts(ids.size(), 1.0f / static_cast<float>(top_k));
		CHECK(cache.plan_layer_waves(0u, ids.data(), wts.data(), n_tok, top_k,
		                             /*is_discrete=*/false, plan) == 0,
		      "plan_layer_waves");
		for (const auto &w : plan.gpu_waves) {
			for (const auto &up : w.uploads) {
				CHECK(cache.commit_slot(0u, up.slot_id, up.local_expert, 1024u) ==
				              0,
				      "commit_slot");
			}
		}
	};

	/* Fill all 3 slots with experts {0, 1, 2}. */
	run_and_commit({0, 1, 2}, 1u, 3u);
	CHECK(plan.gpu_waves.size() == 1u && plan.gpu_waves[0].uploads.size() == 3u,
	      "cold fill in 1 wave");
	CHECK(cache.local_resident_slot(0u, 0u) >= 0 && cache.local_resident_slot(0u, 1u) >= 0 &&
	              cache.local_resident_slot(0u, 2u) >= 0,
	      "experts 0,1,2 resident");

	/* Heat up expert 0 repeatedly so its frequency exceeds 1 and 2. */
	for (int r = 0; r < 5; r++)
		run_and_commit({0}, 1u, 1u);
	/* Touch expert 2 once so expert 1 is both low-freq and oldest LRU. */
	run_and_commit({2}, 1u, 1u);

	/* Bring in cold expert 5 -> must evict expert 1 (lowest freq & oldest), keeping hot 0 and 2. */
	run_and_commit({5}, 1u, 1u);
	CHECK(cache.local_resident_slot(0u, 0u) >= 0, "hot expert 0 survived eviction");
	CHECK(cache.local_resident_slot(0u, 2u) >= 0, "warmer expert 2 survived eviction");
	CHECK(cache.local_resident_slot(0u, 1u) == -1, "coldest expert 1 evicted");
	CHECK(cache.local_resident_slot(0u, 5u) >= 0, "new expert 5 resident");

	const MoeCacheStats st = cache.stats();
	CHECK(st.enabled && st.slots_per_layer == 3u && st.total_local_experts == 8u &&
	              st.n_cached_layers == 1u && st.hits >= 6u && st.misses == 4u &&
	              st.evictions == 1u && st.stream_bytes == 4096u,
	      "cache stats accurate");
	std::printf("[PASS] test_moe_cache_lru_and_frequency\n");
}

void test_moe_cache_wave_chunking_oversubscription()
{
	const uint32_t E = 8u;
	const uint32_t n_tok = 12u;
	const uint32_t top_k = 4u;
	std::vector<int32_t> ids(n_tok * top_k);
	std::vector<float> wts(n_tok * top_k, 0.25f);
	for (uint32_t t = 0u; t < n_tok; t++) {
		for (uint32_t k = 0u; k < top_k; k++) {
			/* Include some out-of-slice IDs (>= 10) to verify partition filtering. */
			if (t == 0u && k == 3u)
				ids[t * top_k + k] = 10;
			else
				ids[t * top_k + k] =
					static_cast<int32_t>((t * 3u + k * 2u) % E + 2u);
		}
	}

	const uint32_t slot_sizes[] = {1u, 2u, 4u, 7u};
	for (uint32_t S : slot_sizes) {
		MoeExpertCache cache;
		cache.init(1u, MoeColdTier::GpuStream);
		/* Local slice [2, 10) -> 8 local experts. */
		CHECK(cache.configure_layer(0u, 2u, 10u, S) == 0, "configure wave test");

		/* Pre-warm 1 expert (global 2 -> local 0) so Wave 0 hits are exercised. */
		MoeWavePlan warm;
		int32_t w_id = 2;
		float w_wt = 1.0f;
		CHECK(cache.plan_layer_waves(0u, &w_id, &w_wt, 1u, 1u, false, warm) == 0, "warm");
		CHECK(cache.commit_slot(0u, warm.gpu_waves[0].uploads[0].slot_id, 0u, 0u) == 0,
		      "commit warm");

		MoeWavePlan plan;
		CHECK(cache.plan_layer_waves(0u, ids.data(), wts.data(), n_tok, top_k, false,
		                             plan) == 0,
		      "plan oversubscribed waves");
		CHECK(plan.cpu_cold_entries.empty(), "GpuStream emits zero CPU-cold entries");
		CHECK(!plan.gpu_waves.empty() && plan.gpu_waves[0].uploads.empty(),
		      "Wave 0 holds resident hit with zero uploads");

		/* Verify every routed local entry appears in EXACTLY ONE wave with valid slot_id. */
		std::vector<uint32_t> seen_count(n_tok * top_k, 0u);
		std::vector<int32_t> sim_slots(S, -1);
		sim_slots[static_cast<size_t>(cache.local_resident_slot(0u, 0u))] = 2;
		std::vector<uint8_t> read_earlier(S, 0u);

		for (size_t wi = 0u; wi < plan.gpu_waves.size(); wi++) {
			const auto &w = plan.gpu_waves[wi];
			CHECK(w.uploads.size() <= S, "wave upload count <= S");
			bool overwrites_earlier = false;
			for (const auto &up : w.uploads) {
				CHECK(up.slot_id < S, "upload slot_id in [0, S)");
				if (read_earlier[up.slot_id])
					overwrites_earlier = true;
				sim_slots[up.slot_id] = static_cast<int32_t>(up.global_expert);
				CHECK(cache.commit_slot(0u, up.slot_id, up.local_expert, 0u) == 0,
				      "commit wave upload");
			}
			CHECK(w.needs_pre_sync == overwrites_earlier,
			      "needs_pre_sync exact when overwriting slot read by earlier wave");
			for (size_t idx = 0u; idx < ids.size(); idx++) {
				if (w.remapped_ids[idx] >= 0) {
					const uint32_t sid =
						static_cast<uint32_t>(w.remapped_ids[idx]);
					CHECK(sid < S, "remapped slot_id < S");
					CHECK(sim_slots[sid] == ids[idx],
					      "remapped slot holds exact global expert");
					read_earlier[sid] = 1u;
					seen_count[idx]++;
				}
			}
		}

		for (size_t idx = 0u; idx < ids.size(); idx++) {
			const bool in_slice = (ids[idx] >= 2 && ids[idx] < 10);
			CHECK(seen_count[idx] == (in_slice ? 1u : 0u),
			      "each in-slice (token,k) covered exactly once");
		}
	}
	std::printf("[PASS] test_moe_cache_wave_chunking_oversubscription\n");
}

void test_moe_cache_auto_cpu_cold_promotion()
{
	MoeExpertCache cache;
	cache.init(1u, MoeColdTier::Auto, /*promote_threshold=*/2u);
	CHECK(cache.configure_layer(0u, 0u, 8u, 2u) == 0, "configure auto cpu-cold");

	MoeWavePlan plan;
	int32_t id = 3;
	float wt = 0.75f;

	/* Discrete single-token first miss (freq=1 < 2): routed to CPU-cold, 0 GPU uploads. */
	CHECK(cache.plan_layer_waves(0u, &id, &wt, 1u, 1u, /*is_discrete=*/true, plan) == 0,
	      "auto discrete 1st miss");
	CHECK(plan.gpu_waves.empty() && plan.cpu_cold_entries.size() == 1u &&
	              plan.cpu_cold_entries[0].global_expert == 3u &&
	              std::fabs(plan.cpu_cold_entries[0].weight - 0.75f) < 1e-6f,
	      "1st discrete decode miss routed to CPU-cold");
	CHECK(cache.local_resident_slot(0u, 3u) == -1, "slot not polluted on 1st miss");

	/* Discrete single-token second hit (freq=2 >= 2): promoted to GPU cache! */
	CHECK(cache.plan_layer_waves(0u, &id, &wt, 1u, 1u, /*is_discrete=*/true, plan) == 0,
	      "auto discrete 2nd hit promotes");
	CHECK(plan.cpu_cold_entries.empty() && plan.gpu_waves.size() == 1u &&
	              plan.gpu_waves[0].uploads.size() == 1u &&
	              plan.gpu_waves[0].uploads[0].global_expert == 3u,
	      "2nd hit promoted to GPU upload");
	CHECK(cache.commit_slot(0u, plan.gpu_waves[0].uploads[0].slot_id, 3u, 512u) == 0,
	      "commit promoted expert");

	/* Non-discrete (Metal) Auto always streams even on 1st miss (freq=1). */
	int32_t id2 = 6;
	CHECK(cache.plan_layer_waves(0u, &id2, &wt, 1u, 1u, /*is_discrete=*/false, plan) == 0,
	      "auto non-discrete streams immediately");
	CHECK(plan.cpu_cold_entries.empty() && plan.gpu_waves.size() == 1u &&
	              plan.gpu_waves[0].uploads.size() == 1u,
	      "Metal Auto never routes to CPU-cold");

	/* Multi-token prefill (n_tokens=2) on discrete Auto always streams to GPU. */
	int32_t batch_ids[2] = {4, 5};
	float batch_wts[2] = {0.5f, 0.5f};
	CHECK(cache.plan_layer_waves(0u, batch_ids, batch_wts, 2u, 1u, /*is_discrete=*/true,
	                             plan) == 0,
	      "auto discrete prefill streams to GPU");
	CHECK(plan.cpu_cold_entries.empty() && !plan.gpu_waves.empty(),
	      "prefill always uses GPU waves in Auto mode");

	/* Explicit Cpu tier always sends misses to CPU-cold, even for n_tokens > 1 and non-discrete. */
	MoeExpertCache cpu_cache;
	cpu_cache.init(1u, MoeColdTier::Cpu, 2u);
	CHECK(cpu_cache.configure_layer(0u, 0u, 8u, 2u) == 0, "configure Cpu tier");
	CHECK(cpu_cache.plan_layer_waves(0u, batch_ids, batch_wts, 2u, 1u, /*is_discrete=*/false,
	                                 plan) == 0,
	      "Cpu tier routes all misses to CPU");
	CHECK(plan.gpu_waves.empty() && plan.cpu_cold_entries.size() == 2u,
	      "Cpu tier emits zero GPU uploads on miss");

	std::printf("[PASS] test_moe_cache_auto_cpu_cold_promotion\n");
}

void test_moe_cache_tentative_and_invalidate_slot()
{
	MoeExpertCache cache;
	cache.init(1u, MoeColdTier::GpuStream);
	CHECK(cache.configure_layer(0u, 0u, 4u, 2u) == 0, "configure rollback test");

	/* Fill slot 0 with expert 0. */
	MoeWavePlan plan;
	int32_t e0 = 0;
	float w1 = 1.0f;
	CHECK(cache.plan_layer_waves(0u, &e0, &w1, 1u, 1u, false, plan) == 0, "plan e0");
	const uint32_t s0 = plan.gpu_waves[0].uploads[0].slot_id;
	CHECK(cache.commit_slot(0u, s0, 0u, 100u) == 0, "commit e0");

	/* Plan expert 1 WITHOUT committing -> committed state must remain unchanged. */
	int32_t e1 = 1;
	CHECK(cache.plan_layer_waves(0u, &e1, &w1, 1u, 1u, false, plan) == 0, "tentative e1");
	CHECK(cache.local_resident_slot(0u, 1u) == -1, "uncommitted plan does not mutate cache");
	CHECK(cache.slot_resident_local(0u, s0) == 0, "slot 0 still owns expert 0");

	/* Simulate partial upload overwriting s0 then failing -> invalidate_slot(0, s0). */
	cache.invalidate_slot(0u, s0);
	CHECK(cache.slot_resident_local(0u, s0) == -1 && cache.local_resident_slot(0u, 0u) == -1,
	      "invalidate_slot clears torn slot and reverse map");
	std::printf("[PASS] test_moe_cache_tentative_and_invalidate_slot\n");
}

void test_materialize_expert_slice_and_cpu_cold_parity()
{
	const uint32_t D = 32u;
	const uint32_t DFF = 16u;
	const uint32_t E = 6u;
	const uint32_t n_tokens = 4u;
	const uint32_t top_k = 2u;

	std::mt19937 rng(4242u);
	std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

	auto rand_vec = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = dist(rng);
		return v;
	};

	const std::vector<float> w_gu = rand_vec(static_cast<size_t>(E) * (2u * DFF) * D);
	const std::vector<float> w_g = rand_vec(static_cast<size_t>(E) * DFF * D);
	const std::vector<float> w_u = rand_vec(static_cast<size_t>(E) * DFF * D);
	const std::vector<float> w_d = rand_vec(static_cast<size_t>(E) * D * DFF);
	const std::vector<float> b_gu = rand_vec(static_cast<size_t>(E) * (2u * DFF));
	const std::vector<float> b_g = rand_vec(static_cast<size_t>(E) * DFF);
	const std::vector<float> b_u = rand_vec(static_cast<size_t>(E) * DFF);
	const std::vector<float> b_d = rand_vec(static_cast<size_t>(E) * D);
	const std::vector<float> s_gu = rand_vec(static_cast<size_t>(E));

	cinder::test_synth::MiniGgufWriter writer;
	writer.add_str("general.architecture", "qwen35moe");
	writer.add_u32("qwen35moe.block_count", 1u);
	writer.add_u32("qwen35moe.embedding_length", D);
	writer.add_u32("qwen35moe.expert_count", E);
	writer.add_u32("qwen35moe.expert_used_count", top_k);
	writer.add_u32("qwen35moe.expert_feed_forward_length", DFF);
	writer.add_f32_tensor("blk.0.ffn_gate_up_exps.weight", {D, 2u * DFF, E}, w_gu);
	writer.add_f32_tensor("blk.0.ffn_gate_exps.weight", {D, DFF, E}, w_g);
	writer.add_f32_tensor("blk.0.ffn_up_exps.weight", {D, DFF, E}, w_u);
	writer.add_f32_tensor("blk.0.ffn_down_exps.weight", {DFF, D, E}, w_d);
	writer.add_f32_tensor("blk.0.ffn_gate_up_exps.bias", {2u * DFF, E}, b_gu);
	writer.add_f32_tensor("blk.0.ffn_gate_exps.bias", {DFF, E}, b_g);
	writer.add_f32_tensor("blk.0.ffn_up_exps.bias", {DFF, E}, b_u);
	writer.add_f32_tensor("blk.0.ffn_down_exps.bias", {D, E}, b_d);
	writer.add_f32_tensor("blk.0.test_situ_scale", {E}, s_gu);

	ScopedTempFile tmp(make_temp_gguf_path("moe_cache"));
	CHECK(writer.write(tmp.path), "write synthetic MoE GGUF");

	/* 1. Verify Metadata mode refuses materialize_expert_slice with -EPERM. */
	{
		std::unique_ptr<ModelStore> meta_store;
		std::string err;
		CHECK(open_model_store(tmp.path, meta_store, &err, ModelStoreOpenMode::Metadata) ==
		              0,
		      err.c_str());
		const TensorView *tv = meta_store->find_tensor("blk.0.ffn_down_exps.weight");
		CHECK(tv != nullptr, "find tensor in metadata store");
		std::vector<std::vector<uint8_t>> psc;
		WeightBundle wb{};
		CHECK(meta_store->materialize_expert_slice(*tv, 0u, psc, wb, &err) == -EPERM,
		      "metadata store refuses materialize_expert_slice");
	}

	/* 2. Verify GgufFile + IsqModelStore (Q8_0 & Mlx4) single-expert slice bit-exactness. */
	std::unique_ptr<ModelStore> raw_store;
	std::string err;
	CHECK(open_model_store(tmp.path, raw_store, &err) == 0, err.c_str());

	const TensorView *tv_gu = raw_store->find_tensor("blk.0.ffn_gate_up_exps.weight");
	const TensorView *tv_g = raw_store->find_tensor("blk.0.ffn_gate_exps.weight");
	const TensorView *tv_u = raw_store->find_tensor("blk.0.ffn_up_exps.weight");
	const TensorView *tv_d = raw_store->find_tensor("blk.0.ffn_down_exps.weight");
	const TensorView *tv_bgu = raw_store->find_tensor("blk.0.ffn_gate_up_exps.bias");
	const TensorView *tv_bg = raw_store->find_tensor("blk.0.ffn_gate_exps.bias");
	const TensorView *tv_bu = raw_store->find_tensor("blk.0.ffn_up_exps.bias");
	const TensorView *tv_bd = raw_store->find_tensor("blk.0.ffn_down_exps.bias");
	const TensorView *tv_sgu = raw_store->find_tensor("blk.0.test_situ_scale");
	CHECK(tv_g && tv_u && tv_gu && tv_d && tv_bgu && tv_bg && tv_bu && tv_bd && tv_sgu,
	      "all MoE tensors found");

	{
		std::vector<std::vector<uint8_t>> psc_full, psc_one;
		WeightBundle full{}, one{};
		CHECK(raw_store->materialize_bundle(*tv_gu, psc_full, full, &err) == 0,
		      err.c_str());
		CHECK(raw_store->materialize_expert_slice(*tv_gu, E, psc_one, one, &err) == -EINVAL,
		      "out-of-range expert_id rejected");
		for (uint32_t e = 0u; e < E; e++) {
			CHECK(raw_store->materialize_expert_slice(*tv_gu, e, psc_one, one, &err) ==
			              0,
			      "gguf materialize_expert_slice");
			CHECK(psc_one.empty(), "GGUF single-expert slice is zero-copy");
			uint64_t stride = 0u;
			size_t off = 0u, len = 0u;
			CHECK(weight_plane_expert_slice_span(full.planes[0], tv_gu->dims[1], e, 1u,
			                                     stride, off, len) == 0,
			      "span");
			CHECK(one.planes[0].nbytes == len &&
			              std::memcmp(one.planes[0].data, full.planes[0].data + off,
			                          len) == 0,
			      "GGUF expert slice bytes match full bundle");
		}
	}

	/* Verify IsqModelStore (Q8_0 & Mlx4) single-expert quantization matches full bundle slice. */
	for (IsqScheme scheme : {IsqScheme::Q8_0, IsqScheme::Mlx4}) {
		std::unique_ptr<ModelStore> base;
		CHECK(open_model_store(tmp.path, base, &err) == 0, err.c_str());
		IsqOptions iopts{};
		iopts.scheme = scheme;
		std::unique_ptr<ModelStore> isq = wrap_model_store_isq(std::move(base), iopts);
		const TensorView *itv = isq->find_tensor("blk.0.ffn_gate_up_exps.weight");
		CHECK(itv != nullptr, "find ISQ expert tensor");
		std::vector<std::vector<uint8_t>> psc_full, psc_one;
		WeightBundle full{}, one{};
		CHECK(isq->materialize_bundle(*itv, psc_full, full, &err) == 0, err.c_str());
		for (uint32_t e = 0u; e < E; e++) {
			CHECK(isq->materialize_expert_slice(*itv, e, psc_one, one, &err) == 0,
			      "ISQ materialize_expert_slice");
			CHECK(one.n_planes == full.n_planes, "ISQ plane count matches");
			for (uint32_t p = 0u; p < full.n_planes; p++) {
				uint64_t stride = 0u;
				size_t off = 0u, len = 0u;
				CHECK(weight_plane_expert_slice_span(full.planes[p], itv->dims[1],
				                                     e, 1u, stride, off, len) == 0,
				      "ISQ span");
				CHECK(one.planes[p].nbytes == len &&
				              std::memcmp(one.planes[p].data,
				                          full.planes[p].data + off, len) == 0,
				      "ISQ single-expert slice bit-identical to full bundle");
			}
		}
	}

	/* 3. Verify eval_moe_cold_cpu parity across SwiGLU, GeGluTanh, and GPT-OSS clamped + biases. */
	const std::vector<float> x_in = rand_vec(static_cast<size_t>(n_tokens) * D);
	std::vector<MoeColdEntry> entries;
	for (uint32_t t = 0u; t < n_tokens; t++) {
		entries.push_back(MoeColdEntry{t, 0u, (t * 2u) % E, 0.6f});
		entries.push_back(MoeColdEntry{t, 1u, (t * 2u + 3u) % E, 0.4f});
	}

	auto ref_eval = [&](const ModelConfig &cfg, bool fused, bool use_biases) {
		std::vector<float> out(static_cast<size_t>(n_tokens) * D, 0.0f);
		for (const auto &ent : entries) {
			const float *xt = x_in.data() + static_cast<size_t>(ent.token_idx) * D;
			float *yt = out.data() + static_cast<size_t>(ent.token_idx) * D;
			const uint32_t eid = ent.global_expert;
			std::vector<float> g(DFF, 0.0f), u(DFF, 0.0f), act(DFF, 0.0f),
				d_out(D, 0.0f);

			if (fused && cfg.moe_gate_up_interleaved) {
				const float *wg =
					w_gu.data() + static_cast<size_t>(eid) * 2u * DFF * D;
				for (uint32_t i = 0u; i < DFF; i++) {
					float gv = 0.0f, uv = 0.0f;
					for (uint32_t k = 0u; k < D; k++) {
						gv += wg[(2u * i) * D + k] * xt[k];
						uv += wg[(2u * i + 1u) * D + k] * xt[k];
					}
					if (cfg.moe_scale_input) {
						gv *= ent.weight;
						uv *= ent.weight;
					}
					if (use_biases) {
						gv += b_gu[static_cast<size_t>(eid) * 2u * DFF +
						           2u * i];
						uv += b_gu[static_cast<size_t>(eid) * 2u * DFF +
						           2u * i + 1u];
					}
					if (cfg.ffn_act == FfnActivation::GptOssSwiGlu) {
						act[i] = gpt_oss_swiglu_f32(
							gv, uv, cfg.swiglu_limit, cfg.swiglu_alpha,
							cfg.swiglu_up_bias);
					} else {
						act[i] = (gv / (1.0f + std::expf(-gv))) * uv;
					}
				}
			} else {
				const float *wg =
					fused ? (w_gu.data() +
				                 static_cast<size_t>(eid) * 2u * DFF * D)
					      : (w_g.data() + static_cast<size_t>(eid) * DFF * D);
				const float *wu =
					fused ? (w_gu.data() +
				                 static_cast<size_t>(eid) * 2u * DFF * D + DFF * D)
					      : (w_u.data() + static_cast<size_t>(eid) * DFF * D);
				const float gu_scale = cfg.is_inkling2() ? s_gu[eid] : 1.0f;
				for (uint32_t i = 0u; i < DFF; i++) {
					float gv = 0.0f, uv = 0.0f;
					if (cfg.is_inkling2()) {
						for (uint32_t k = 0u; k < D; k++) {
							gv += wg[i * D + k] * xt[k];
							uv += wu[i * D + k] * xt[k];
						}
						gv *= gu_scale;
						uv *= gu_scale;
						const float beta = cfg.inkling2.situ_beta;
						const float lbeta = cfg.inkling2.situ_linear_beta;
						const float g_act = beta * std::tanh(gv / beta) /
						                    (1.0f + std::expf(-gv));
						const float u_act = lbeta * std::tanh(uv / lbeta);
						act[i] = g_act * u_act;
					} else {
						for (uint32_t k = 0u; k < D; k++) {
							gv += wg[i * D + k] * xt[k];
							uv += wu[i * D + k] * xt[k];
						}
						if (use_biases && !fused) {
							gv += b_g[static_cast<size_t>(eid) * DFF +
							          i];
							uv += b_u[static_cast<size_t>(eid) * DFF +
							          i];
						}
						if (cfg.moe_ffn_act == FfnActivation::GeGluTanh) {
							constexpr float kS = 0.7978845608028654f;
							act[i] = 0.5f * gv *
							         (1.0f +
							          std::tanh(kS *
							                    (gv + 0.044715f * gv *
							                                  gv *
							                                  gv))) *
							         uv;
						} else if (cfg.swiglu_limit > 0.0f) {
							act[i] = mla_swiglu(gv, uv,
							                    cfg.swiglu_limit);
						} else {
							act[i] =
								(gv / (1.0f + std::expf(-gv))) * uv;
						}
					}
				}
			}

			const float *wd = w_d.data() + static_cast<size_t>(eid) * D * DFF;
			const float os = cfg.moe_scale_input ? 1.0f : ent.weight;
			for (uint32_t j = 0u; j < D; j++) {
				float acc = 0.0f;
				for (uint32_t i = 0u; i < DFF; i++)
					acc += wd[j * DFF + i] * act[i];
				if (use_biases)
					acc += b_d[static_cast<size_t>(eid) * D + j];
				yt[j] += os * acc;
			}
		}
		return out;
	};

	auto check_variant = [&](const char *label, const ModelConfig &cfg, bool fused,
	                         bool biases) {
		MoeColdLayerViews views{};
		views.gate_up = fused ? tv_gu : nullptr;
		views.gate = fused ? nullptr : tv_g;
		views.up = fused ? nullptr : tv_u;
		views.down = tv_d;
		views.gate_up_bias = (fused && biases) ? tv_bgu : nullptr;
		views.gate_bias = (!fused && biases) ? tv_bg : nullptr;
		views.up_bias = (!fused && biases) ? tv_bu : nullptr;
		views.down_bias = biases ? tv_bd : nullptr;
		views.situ_scale = cfg.is_inkling2() ? tv_sgu : nullptr;
		views.d_ff_expert = DFF;
		views.fused_gate_up = fused;
		views.is_inkling2 = cfg.is_inkling2();

		std::vector<float> got(static_cast<size_t>(n_tokens) * D, 0.0f);
		std::vector<std::vector<uint8_t>> psc;
		std::vector<float> act_sc;
		CHECK(eval_moe_cold_cpu(*raw_store, cfg, views, x_in.data(), n_tokens,
		                        entries.data(), entries.size(), got.data(), psc,
		                        act_sc) == 0,
		      label);
		const std::vector<float> ref = ref_eval(cfg, fused, biases);
		float max_diff = 0.0f;
		for (size_t i = 0u; i < got.size(); i++)
			max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
		CHECK(max_diff < 1e-5f, label);
		std::printf("  [PASS] eval_moe_cold_cpu parity (%s): max_diff=%.3e\n", label,
		            max_diff);
	};

	ModelConfig cfg{};
	cfg.d_model = D;
	cfg.d_ff_expert = DFF;
	cfg.n_experts = E;
	cfg.n_experts_used = top_k;

	check_variant("separate-swiglu", cfg, false, false);
	check_variant("fused-swiglu", cfg, true, false);

	ModelConfig cfg_geglu = cfg;
	cfg_geglu.moe_ffn_act = FfnActivation::GeGluTanh;
	check_variant("fused-geglu-tanh", cfg_geglu, true, false);

	ModelConfig cfg_mla = cfg;
	cfg_mla.swiglu_limit = 7.0f;
	check_variant("separate-mla-swiglu", cfg_mla, false, false);

	ModelConfig cfg_gptoss = cfg;
	cfg_gptoss.ffn_act = FfnActivation::GptOssSwiGlu;
	cfg_gptoss.moe_gate_up_interleaved = true;
	cfg_gptoss.moe_scale_input = true;
	cfg_gptoss.swiglu_limit = 7.0f;
	cfg_gptoss.swiglu_alpha = 1.702f;
	cfg_gptoss.swiglu_up_bias = 1.0f;
	check_variant("gptoss-interleaved-biases", cfg_gptoss, true, true);
	check_variant("separate-swiglu-biases", cfg, false, true);

	ModelConfig cfg_ink = cfg;
	cfg_ink.arch = ArchKind::Inkling2Loop;
	cfg_ink.inkling2.situ_beta = 4.0f;
	cfg_ink.inkling2.situ_linear_beta = 6.0f;
	check_variant("inkling2-situ", cfg_ink, true, false);

	std::printf("[PASS] test_materialize_expert_slice_and_cpu_cold_parity\n");
}

} /* namespace */

int main()
{
	test_moe_cache_lru_and_frequency();
	test_moe_cache_wave_chunking_oversubscription();
	test_moe_cache_auto_cpu_cold_promotion();
	test_moe_cache_tentative_and_invalidate_slot();
	test_materialize_expert_slice_and_cpu_cold_parity();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_moe_cache: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_moe_cache: ALL TESTS PASSED\n");
	return 0;
}
