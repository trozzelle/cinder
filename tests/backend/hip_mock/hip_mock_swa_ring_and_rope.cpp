#include "backend/hip_mock/hip_mock_suites.h"
#include "backend/hip_mock/hip_mock_synth_gguf.h"
#include "backend/hip_mock/hip_mock_wmma_helpers.h"
#include "backend/hip_mock/hip_mock_graph_helpers.h"
#include "base/artifact_paths.h"
#include "base/json.h"
#include "core/rope_math.h"
#include "core/scope_types.h"
#include "fit/cli_options.h"
#include "fit/head_screen.h"
#include "formats/lora.h"
#include "harness/mini_gguf.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_exl3.h"
#include "quant/quant_fitq.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/spec/spec_drafter.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder::hip_mock_test
{

namespace swa_mock
{

bool register_swa_signatures(void *mock)
{
	auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	if (!set_signature || !register_graph_signatures(mock))
		return false;
	const auto sig = [](unsigned n_p, unsigned n_u, const char *tail = "") {
		return std::string(n_p, 'p') + std::string(n_u, 'u') + tail;
	};
	return set_signature("rope_apply", "puuuuupfu") == 0 &&
	       set_signature("rope_apply_batched", "ppuuuupfu") == 0 &&
	       /* k_in, v_in, k_pool, v_pool, block_tables, slot_ids, positions | 13 scalars ending in ring_blocks */
	       set_signature("kv_cache_write_paged", sig(7u, 13u).c_str()) == 0 &&
	       /* q, k, v, block_tables, gate|splitk_o, out|splitk_ml, slot_ids, positions | 13 scalars, scale, sliding, ring, sinks, has_sinks, swa_is_chunked */
	       set_signature("gqa_attention_paged", sig(8u, 13u, "ffuupuu").c_str()) == 0 &&
	       set_signature("gqa_attention_paged_splitk", sig(8u, 13u, "ffuuu").c_str()) == 0 &&
	       set_signature("gqa_attention_paged_splitk_gqa", sig(8u, 13u, "ffuuu").c_str()) ==
	               0 &&
	       /* q, k, v, block_tables, gate, out | 11 scalars, scale, sliding, ring, sinks, has_sinks, swa_is_chunked */
	       set_signature("gqa_attention_paged_flash_d64", sig(6u, 11u, "ffuupuu").c_str()) ==
	               0 &&
	       set_signature("gqa_attention_paged_flash_d128", sig(6u, 11u, "ffuupuu").c_str()) ==
	               0 &&
	       set_signature("gqa_attention_paged_flash_d256", sig(6u, 11u, "ffuupuu").c_str()) ==
	               0;
}

float arg_f32(unsigned long long bits)
{
	const uint32_t b = static_cast<uint32_t>(bits);
	float f;
	std::memcpy(&f, &b, sizeof(f));
	return f;
}

/* A loaded two-layer Qwen3 checkpoint whose layer windows / RoPE parameters the caller chooses. */
struct SwaFixture {
	GraphDecodeFixture fx;
	ModelConfig cfg;

	bool open(const std::string &lib, const std::string &hsaco, uint32_t hd, uint32_t w0,
	          uint32_t w1)
	{
		fx.lib = lib;
		fx.hsaco = hsaco;
		if (!fx.open(hd, 2u, 2u))
			return false;
		cfg = fx.cfg;
		cfg.layer_sliding_windows = {w0, w1};
		return true;
	}

	std::unique_ptr<ComputeBackend> backend(uint32_t max_seq, uint32_t slots, uint32_t chunk,
	                                        int *rc_out = nullptr)
	{
		auto hip = create_hip_backend(fx.lib, fx.hsaco);
		if (!hip)
			return nullptr;
		int rc = hip->load_model(fx.gguf, cfg, 0u, cfg.n_layers, true, true);
		if (rc == 0) {
			KvPoolConfig pc{};
			pc.max_seq_len = max_seq;
			pc.max_slots = slots;
			pc.kv_pool_tokens = max_seq * slots;
			pc.prefill_chunk = chunk;
			rc = hip->alloc_state_paged(pc);
		}
		if (rc_out)
			*rc_out = rc;
		return rc == 0 ? std::move(hip) : nullptr;
	}

	int prefill(ComputeBackend &hip, uint32_t slot, uint32_t pos, uint32_t n)
	{
		const std::vector<int32_t> toks(n, 2);
		int rc = hip.embed_tokens(toks.data(), n);
		return rc != 0 ? rc : hip.run_layer_range_slot(0u, cfg.n_layers, slot, pos, n);
	}
};

std::vector<const mock_hip_launch_record *> launches_of(const mock_hip_state *s, const char *name)
{
	std::vector<const mock_hip_launch_record *> out;
	for (int i = 0; i < s->launch_log_count; i++) {
		if (std::strcmp(s->launch_log[i].name, name) == 0)
			out.push_back(&s->launch_log[i]);
	}
	return out;
}

/* Bytes of one layer's K (== V for F16) ring/pool buffers in allocation order. */
std::vector<const mock_hip_alloc_record *> allocs_of_size(const mock_hip_state *s, size_t bytes)
{
	std::vector<const mock_hip_alloc_record *> out;
	for (int i = 0; i < s->alloc_log_count; i++) {
		if (s->alloc_log[i].bytes == bytes)
			out.push_back(&s->alloc_log[i]);
	}
	return out;
}

void test_ring_allocation_and_dispatch(const std::string &lib, const std::string &hsaco,
                                       mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_swa_signatures(mock));

	constexpr uint32_t kHd = 64u, kNkvh = 2u, kW = 32u, kMaxSeq = 256u, kSlots = 2u,
			   kChunk = 32u;
	const uint32_t ring = KvBlockPool::swa_ring_blocks_for(kW, kMaxSeq, kChunk);
	const size_t row_bytes = kHd * sizeof(uint16_t);
	const size_t ring_bytes =
		static_cast<size_t>(kSlots) * ring * kNkvh * kKvBlockSize * row_bytes;
	const size_t full_bytes = static_cast<size_t>(kSlots) * (kMaxSeq / kKvBlockSize) * kNkvh *
	                          kKvBlockSize * row_bytes;
	CHECK(ring > 0u && ring < kMaxSeq / kKvBlockSize);
	CHECK(ring_bytes != full_bytes);

	/* 1. Pure SWA: K/V of both layers are bounded rings, no shared paged pool exists, and every kernel is told so. */
	{
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		SwaFixture sf;
		CHECK(sf.open(lib, hsaco, kHd, kW, kW));
		s->alloc_log_count = 0;
		auto hip = sf.backend(kMaxSeq, kSlots, kChunk);
		CHECK(hip != nullptr);
		CHECK_EQ(allocs_of_size(s, ring_bytes).size(), 4u); /* K + V of 2 layers */
		CHECK_EQ(allocs_of_size(s, full_bytes).size(), 0u);

		/* A chunk wider than the ring was sized for is rejected before any kernel runs. */
		const uint32_t wide = kChunk + 8u;
		CHECK(KvBlockPool::swa_ring_blocks_for(kW, kMaxSeq, wide) > ring);
		s->launch_log_count = 0;
		CHECK_EQ(sf.prefill(*hip, 0u, 0u, wide), -EINVAL);
		CHECK_EQ(count_kernel(host_launches(s), "kv_cache_write_paged"), 0);
		CHECK_EQ(count_kernel(host_launches(s), "gqa_attention_paged_flash_d64"), 0);

		/* A chunk that fits: FlashAttention on the window with ring addressing. */
		s->launch_log_count = 0;
		CHECK_EQ(sf.prefill(*hip, 1u, 40u, kChunk), 0);
		{
			const auto kv = launches_of(s, "kv_cache_write_paged");
			CHECK_EQ(kv.size(), 2u);
			for (const auto *r : kv)
				CHECK_EQ(r->args[kKvWriteRing], ring);
			const auto fl = launches_of(s, "gqa_attention_paged_flash_d64");
			CHECK_EQ(fl.size(), 2u);
			for (const auto *r : fl) {
				CHECK_EQ(r->args[kFlashSliding], kW);
				CHECK_EQ(r->args[kFlashRing], ring);
				CHECK_EQ(r->args[3], 0ull); /* no block table in a pure-SWA state */
			}
		}

		/* Scalar prefill path. */
		CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
		s->launch_log_count = 0;
		CHECK_EQ(sf.prefill(*hip, 0u, 0u, kChunk), 0);
		{
			const auto at = launches_of(s, "gqa_attention_paged");
			CHECK_EQ(at.size(), 2u);
			for (const auto *r : at) {
				CHECK_EQ(r->args[kAttnSliding], kW);
				CHECK_EQ(r->args[kAttnRing], ring);
			}
		}
		CHECK(hip->set_matmul_path(MatmulPath::Auto) == 0);

		/* Eager single-token decode and a 2-slot batched decode. */
		s->launch_log_count = 0;
		CHECK_EQ(sf.fx.decode(*hip, 1u, 70u), 0);
		for (const auto *r : launches_of(s, "gqa_attention_paged")) {
			CHECK_EQ(r->args[kAttnSliding], kW);
			CHECK_EQ(r->args[kAttnRing], ring);
		}
		CHECK_EQ(launches_of(s, "gqa_attention_paged").size(), 2u);
		for (const auto *r : launches_of(s, "kv_cache_write_paged"))
			CHECK_EQ(r->args[kKvWriteRing], ring);

		const std::vector<int32_t> two(2u, 3);
		const BatchItem items[2] = {{0u, 50u}, {1u, 90u}};
		CHECK(hip->embed_tokens(two.data(), 2u) == 0);
		s->launch_log_count = 0;
		CHECK(hip->run_layer_range_batched(0u, sf.cfg.n_layers, items, 2u) == 0);
		CHECK_EQ(launches_of(s, "gqa_attention_paged").size(), 2u);
		CHECK_EQ(launches_of(s, "rope_apply_batched").size(), 4u);
		for (const auto *r : launches_of(s, "gqa_attention_paged")) {
			CHECK_EQ(r->args[kAttnSliding], kW);
			CHECK_EQ(r->args[kAttnRing], ring);
		}
		for (const auto *r : launches_of(s, "kv_cache_write_paged"))
			CHECK_EQ(r->args[kKvWriteRing], ring);

		/* A pure-SWA window never needs Split-K: the attended span is the window, not the position. */
		s->launch_log_count = 0;
		CHECK_EQ(sf.fx.decode(*hip, 0u, 200u), 0);
		CHECK_EQ(launches_of(s, "gqa_attention_paged_splitk").size() +
		                 launches_of(s, "gqa_attention_paged_splitk_gqa").size(),
		         0u);
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 2. Hybrid SWA + full attention: layer 0 is a ring, layer 1 lives in the shared paged pool. */
	{
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		SwaFixture sf;
		CHECK(sf.open(lib, hsaco, kHd, kW, 0u));
		s->alloc_log_count = 0;
		auto hip = sf.backend(kMaxSeq, kSlots, kChunk);
		CHECK(hip != nullptr);
		CHECK_EQ(allocs_of_size(s, ring_bytes).size(), 2u);
		CHECK_EQ(allocs_of_size(s, full_bytes).size(), 2u);

		s->launch_log_count = 0;
		CHECK_EQ(sf.prefill(*hip, 0u, 0u, kChunk), 0);
		const auto kv = launches_of(s, "kv_cache_write_paged");
		CHECK_EQ(kv.size(), 2u);
		CHECK_EQ(kv[0]->args[kKvWriteRing], ring);
		CHECK_EQ(kv[1]->args[kKvWriteRing], 0u);
		const auto fl = launches_of(s, "gqa_attention_paged_flash_d64");
		CHECK_EQ(fl.size(), 2u);
		CHECK_EQ(fl[0]->args[kFlashSliding], kW);
		CHECK_EQ(fl[0]->args[kFlashRing], ring);
		CHECK_EQ(fl[1]->args[kFlashSliding], 0u);
		CHECK_EQ(fl[1]->args[kFlashRing], 0u);
		CHECK(fl[1]->args[3] != 0ull); /* the full layer keeps its block table */
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}
}

void test_split_k_window(const std::string &lib, const std::string &hsaco,
                         mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_swa_signatures(mock));
	constexpr uint32_t kW = 700u, kMaxSeq = 1024u;
	const uint32_t ring = KvBlockPool::swa_ring_blocks_for(kW, kMaxSeq, 128u);

	/* The SWA layer splits over its (bounded) window, the full layer over the whole context. */
	for (const bool graphs : {false, true}) {
		ScopedGraphEnv env(graphs ? nullptr : "1");
		reset_state();
		mock_hip_state *s = get_state();
		SwaFixture sf;
		CHECK(sf.open(lib, hsaco, 64u, kW, 0u));
		auto hip = sf.backend(kMaxSeq, 1u, 128u);
		CHECK(hip != nullptr);
		s->launch_log_count = 0;
		s->graph_node_log_count = 0;
		CHECK_EQ(sf.fx.decode(*hip, 0u, 800u), 0);
		const auto nodes = graphs ? graph_nodes(s) : host_launches(s);
		const char *name =
			graphs ? "gqa_attention_paged_splitk_ind" : "gqa_attention_paged_splitk";
		int seen = 0;
		for (const NodeView &n : nodes) {
			if (n.name != name)
				continue;
			const int sw = graphs ? kAttnIndSliding : kAttnSliding;
			const int rg = graphs ? kAttnIndRing : kAttnRing;
			if (seen == 0) {
				CHECK_EQ(n.a[sw], kW);
				CHECK_EQ(n.a[rg], ring);
			} else {
				CHECK_EQ(n.a[sw], 0u);
				CHECK_EQ(n.a[rg], 0u);
			}
			seen++;
		}
		CHECK_EQ(seen, 2);
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}
}

void test_graph_ind_args(const std::string &lib, const std::string &hsaco,
                         mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_swa_signatures(mock));
	constexpr uint32_t kW = 32u, kMaxSeq = 256u, kChunk = 32u;
	const uint32_t ring = KvBlockPool::swa_ring_blocks_for(kW, kMaxSeq, kChunk);

	ScopedGraphEnv on(nullptr);
	reset_state();
	mock_hip_state *s = get_state();
	SwaFixture sf;
	CHECK(sf.open(lib, hsaco, 64u, kW, kW));
	auto hip = sf.backend(kMaxSeq, 1u, kChunk);
	CHECK(hip != nullptr);
	s->graph_node_log_count = 0;
	CHECK_EQ(sf.fx.decode(*hip, 0u, 100u), 0);
	CHECK_EQ(s->captures, 1); /* a pure-SWA decode replays as a HIP Graph */
	const auto nodes = graph_nodes(s);
	CHECK_EQ(count_kernel(nodes, "kv_cache_write_paged_ind"), 2);
	CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_ind"), 2);
	for (const NodeView &n : nodes) {
		if (n.name == "kv_cache_write_paged_ind")
			CHECK_EQ(n.a[kKvWriteIndRing], ring);
		else if (n.name == "gqa_attention_paged_ind") {
			CHECK_EQ(n.a[kAttnIndSliding], kW);
			CHECK_EQ(n.a[kAttnIndRing], ring);
		}
	}
	/* The window saturates the split count: positions far apart share the recording. */
	CHECK_EQ(sf.fx.decode(*hip, 0u, 101u), 0);
	CHECK_EQ(sf.fx.decode(*hip, 0u, 200u), 0);
	CHECK_EQ(s->captures, 1);
	hip.reset();
	CHECK_EQ(s->active_allocs, 0);
}

void test_rope_tables(const std::string &lib, const std::string &hsaco,
                      mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_swa_signatures(mock));

	struct Case {
		const char *name;
		RopeScalingParams scaling;
		float theta_local;
	};
	RopeScalingParams none{};
	RopeScalingParams linear{};
	linear.type = RopeScalingType::Linear;
	linear.factor = 4.0f;
	RopeScalingParams llama3{};
	llama3.type = RopeScalingType::Llama3;
	llama3.factor = 8.0f;
	llama3.orig_ctx = 64u;
	llama3.low_freq_factor = 1.0f;
	llama3.high_freq_factor = 4.0f;
	RopeScalingParams yarn{};
	yarn.type = RopeScalingType::Yarn;
	yarn.factor = 4.0f;
	yarn.orig_ctx = 64u;
	yarn.mscale = 1.0f;
	const Case cases[] = {{"none", none, 0.0f},
	                      {"linear", linear, 0.0f},
	                      {"llama3", llama3, 0.0f},
	                      {"yarn", yarn, 0.0f},
	                      {"yarn+local", yarn, 123.0f}};

	for (const Case &c : cases) {
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		SwaFixture sf;
		CHECK(sf.open(lib, hsaco, 64u, 32u, 0u));
		sf.cfg.rope_scaling = c.scaling;
		sf.cfg.rope_theta_local = c.theta_local;
		const uint32_t rdim =
			(sf.cfg.rotary_dim > 0u) ? sf.cfg.rotary_dim : sf.cfg.head_dim;

		std::vector<float> global_tbl, local_tbl;
		float global_ms = 1.0f, local_ms = 1.0f;
		CHECK(compute_rope_inv_freq(rdim, sf.cfg.rope_theta, c.scaling, global_tbl,
		                            global_ms) == 0);
		if (c.theta_local > 0.0f)
			CHECK(compute_rope_inv_freq(rdim, c.theta_local, RopeScalingParams{},
			                            local_tbl, local_ms) == 0);

		auto hip = sf.backend(256u, 2u, 32u);
		CHECK(hip != nullptr);

		auto check_launch = [&](const mock_hip_launch_record &r,
		                        const std::vector<float> &tbl, float ms) {
			const float *dev = reinterpret_cast<const float *>(
				static_cast<uintptr_t>(r.args[kRopeInvFreq]));
			CHECK(dev != nullptr);
			if (!dev)
				return;
			CHECK(std::memcmp(dev, tbl.data(), tbl.size() * sizeof(float)) == 0);
			CHECK(arg_f32(r.args[kRopeMscale]) == ms);
		};

		/* Layer 0 (windowed) then layer 1 (full), Q then K each. */
		s->launch_log_count = 0;
		CHECK_EQ(sf.fx.decode(*hip, 0u, 5u), 0);
		const auto ropes = launches_of(s, "rope_apply");
		CHECK_EQ(ropes.size(), 4u);
		if (ropes.size() == 4u) {
			const bool local = c.theta_local > 0.0f;
			check_launch(*ropes[0], local ? local_tbl : global_tbl,
			             local ? local_ms : global_ms);
			check_launch(*ropes[1], local ? local_tbl : global_tbl,
			             local ? local_ms : global_ms);
			check_launch(*ropes[2], global_tbl, global_ms);
			check_launch(*ropes[3], global_tbl, global_ms);
		}

		/* Batched decode uses the same per-layer tables. */
		const std::vector<int32_t> two(2u, 3);
		const BatchItem items[2] = {{0u, 3u}, {1u, 4u}};
		CHECK(hip->embed_tokens(two.data(), 2u) == 0);
		s->launch_log_count = 0;
		CHECK(hip->run_layer_range_batched(0u, sf.cfg.n_layers, items, 2u) == 0);
		const auto bropes = launches_of(s, "rope_apply_batched");
		CHECK_EQ(bropes.size(), 4u);
		if (bropes.size() == 4u) {
			const bool local = c.theta_local > 0.0f;
			check_launch(*bropes[0], local ? local_tbl : global_tbl,
			             local ? local_ms : global_ms);
			check_launch(*bropes[1], local ? local_tbl : global_tbl,
			             local ? local_ms : global_ms);
			check_launch(*bropes[2], global_tbl, global_ms);
			check_launch(*bropes[3], global_tbl, global_ms);
		}
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* Graph decode reads the same tables through rope_apply_ind. */
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *s = get_state();
		SwaFixture sf;
		CHECK(sf.open(lib, hsaco, 64u, 32u, 0u));
		sf.cfg.rope_scaling = linear;
		sf.cfg.rope_theta_local = 77.0f;
		const uint32_t rdim =
			(sf.cfg.rotary_dim > 0u) ? sf.cfg.rotary_dim : sf.cfg.head_dim;
		std::vector<float> g, l;
		float gms = 1.0f, lms = 1.0f;
		CHECK(compute_rope_inv_freq(rdim, sf.cfg.rope_theta, linear, g, gms) == 0);
		CHECK(compute_rope_inv_freq(rdim, 77.0f, RopeScalingParams{}, l, lms) == 0);
		auto hip = sf.backend(256u, 1u, 32u);
		CHECK(hip != nullptr);
		s->graph_node_log_count = 0;
		CHECK_EQ(sf.fx.decode(*hip, 0u, 5u), 0);
		int idx = 0;
		for (const NodeView &n : graph_nodes(s)) {
			if (n.name != "rope_apply_ind")
				continue;
			const std::vector<float> &want = (idx < 2) ? l : g;
			const float *dev = reinterpret_cast<const float *>(
				static_cast<uintptr_t>(n.a[kRopeIndInvFreq]));
			CHECK(dev != nullptr &&
			      std::memcmp(dev, want.data(), want.size() * sizeof(float)) == 0);
			CHECK(arg_f32(n.a[kRopeIndMscale]) == ((idx < 2) ? lms : gms));
			idx++;
		}
		CHECK_EQ(idx, 4);
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}
}

/* Ring snapshot: positions of the window travel through ring-addressed DMA and land in another slot's ring. */
void test_ring_snapshot(const std::string &lib, const std::string &hsaco,
                        mock_hip_state *(*get_state)(), void (*reset_state)())
{
	constexpr uint32_t kHd = 64u, kNkvh = 2u, kW = 32u, kMaxSeq = 256u, kSlots = 2u,
			   kChunk = 32u, kSeq = 83u;
	const uint32_t ring = KvBlockPool::swa_ring_blocks_for(kW, kMaxSeq, kChunk);
	const size_t row_bytes = kHd * sizeof(uint16_t);
	const size_t ring_bytes =
		static_cast<size_t>(kSlots) * ring * kNkvh * kKvBlockSize * row_bytes;
	const size_t blk_bytes = static_cast<size_t>(kNkvh) * kKvBlockSize * row_bytes;

	ScopedGraphEnv off("1");
	reset_state();
	mock_hip_state *s = get_state();
	SwaFixture sf;
	CHECK(sf.open(lib, hsaco, kHd, kW, kW));
	s->alloc_log_count = 0;
	auto hip = sf.backend(kMaxSeq, kSlots, kChunk);
	CHECK(hip != nullptr);
	const auto bufs = allocs_of_size(s, ring_bytes);
	CHECK_EQ(bufs.size(), 4u);
	if (bufs.size() != 4u)
		return;

	auto row_ptr = [&](const mock_hip_alloc_record *buf, uint32_t slot, uint32_t pos,
	                   uint32_t kvh) {
		const size_t phys =
			static_cast<size_t>(slot) * ring + ((pos >> kKvBlockShift) % ring);
		return static_cast<uint8_t *>(const_cast<void *>(buf->ptr)) + phys * blk_bytes +
		       (static_cast<size_t>(kvh) * kKvBlockSize + (pos & (kKvBlockSize - 1u))) *
		               row_bytes;
	};
	auto pattern = [](uint32_t buf, uint32_t pos, uint32_t kvh, size_t j) {
		return static_cast<uint8_t>(1u + ((buf * 131u + pos * 17u + kvh * 7u + j) % 251u));
	};

	/* Fill the last window's rows of slot 0 as a prefill would have left them (ring-addressed). */
	for (uint32_t b = 0u; b < 4u; b++) {
		for (uint32_t pos = kSeq - kW; pos < kSeq; pos++) {
			for (uint32_t kvh = 0u; kvh < kNkvh; kvh++) {
				uint8_t *p = row_ptr(bufs[b], 0u, pos, kvh);
				for (size_t j = 0u; j < row_bytes; j++)
					p[j] = pattern(b, pos, kvh, j);
			}
		}
	}

	StateSnapshot snap;
	CHECK_EQ(hip->capture_state_snapshot_slot(0u, kSeq, 0u, snap), 0);
	/* Only the window travels, not the whole 83-token history. */
	const size_t window_bytes = static_cast<size_t>(kW) * kNkvh * row_bytes * 2u * 2u;
	CHECK(snap.payload.size() >= window_bytes);
	CHECK(snap.payload.size() < static_cast<size_t>(kSeq) * kNkvh * row_bytes * 2u * 2u);

	CHECK_EQ(hip->restore_state_snapshot_slot(1u, snap, kSeq, 0u), 0);
	CHECK(hip->sync() == 0);
	for (uint32_t b = 0u; b < 4u; b++) {
		for (uint32_t pos = kSeq - kW; pos < kSeq; pos++) {
			for (uint32_t kvh = 0u; kvh < kNkvh; kvh++) {
				const uint8_t *p = row_ptr(bufs[b], 1u, pos, kvh);
				bool ok = true;
				for (size_t j = 0u; j < row_bytes; j++)
					ok = ok && p[j] == pattern(b, pos, kvh, j);
				CHECK(ok);
			}
		}
	}
	hip.reset();
	CHECK_EQ(s->active_allocs, 0);
}

} /* namespace swa_mock */

void test_hip_swa_ring_and_rope(const std::string &lib, const std::string &hsaco,
                                mock_hip_state *(*get_state)(), void (*reset_state)())
{
	swa_mock::test_ring_allocation_and_dispatch(lib, hsaco, get_state, reset_state);
	swa_mock::test_split_k_window(lib, hsaco, get_state, reset_state);
	swa_mock::test_graph_ind_args(lib, hsaco, get_state, reset_state);
	swa_mock::test_rope_tables(lib, hsaco, get_state, reset_state);
	swa_mock::test_ring_snapshot(lib, hsaco, get_state, reset_state);
}

} /* namespace cinder::hip_mock_test */
