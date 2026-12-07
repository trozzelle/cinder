/*
 * Cinder: tests/test_engine_ring1_contracts.cpp
 *
 * Offline CPU unit tests for Ring 1 contracts:
 *   - GpuSampleSpec layout, greedy/stochastic eligibility predicates
 *   - gpu_sample_reference() exact parity against sample_token_u() / sample_token()
 *   - HipGraphKey batch_size & step_kind discrimination and LRU cache eviction
 *   - ComputeBackend default -ENOTSUP contracts on CpuRefBackend
 */
#include "backend.h"
#include "hip_graph_cache.h"
#include "sampling.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

using namespace cinder;

namespace {

#define CHECK(cond)                                                                             \
	do {                                                                                    \
		if (!(cond)) {                                                                  \
			std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__,      \
				     __LINE__, #cond);                                          \
			std::exit(1);                                                           \
		}                                                                               \
	} while (0)

void test_gpu_sample_spec_predicates()
{
	GpuSampleSpec s{};
	CHECK(gpu_sample_spec_is_greedy(s));
	CHECK(gpu_sample_spec_supported(s));

	s.temperature = -1.0f;
	CHECK(gpu_sample_spec_is_greedy(s));
	CHECK(gpu_sample_spec_supported(s));

	s.temperature = std::numeric_limits<float>::quiet_NaN();
	CHECK(gpu_sample_spec_is_greedy(s));
	CHECK(gpu_sample_spec_supported(s));

	s.temperature = std::numeric_limits<float>::infinity();
	CHECK(gpu_sample_spec_is_greedy(s));
	CHECK(gpu_sample_spec_supported(s));

	/* Stochastic requires temperature >= kGpuSampleMinTemp and top_k in [1, kGpuSampleMaxTopK]. */
	s.temperature = 0.7f;
	s.top_k       = 0u;
	CHECK(!gpu_sample_spec_is_greedy(s));
	CHECK(!gpu_sample_spec_supported(s));

	s.top_k = kGpuSampleMaxTopK + 1u;
	CHECK(!gpu_sample_spec_supported(s));

	s.top_k = kGpuSampleMaxTopK;
	CHECK(gpu_sample_spec_supported(s));

	s.top_k       = 40u;
	s.temperature = 1e-6f; /* below kGpuSampleMinTemp */
	CHECK(!gpu_sample_spec_supported(s));

	s.temperature = kGpuSampleMinTemp;
	CHECK(gpu_sample_spec_supported(s));

	std::printf("[PASS] test_gpu_sample_spec_predicates\n");
}

void test_gpu_sample_reference_greedy()
{
	const float inf = std::numeric_limits<float>::infinity();
	const float nan = std::numeric_limits<float>::quiet_NaN();
	GpuSampleSpec greedy{};
	greedy.temperature = 0.0f;

	/* Lowest index wins on ties, NaNs ignored. */
	{
		const float logits[] = {nan, 2.5f, 2.5f, 1.0f, nan};
		CHECK(gpu_sample_reference(logits, 5u, greedy) == 1);
		CHECK(gpu_sample_reference(logits, 5u, greedy) == argmax_token(logits, 5u));
	}
	/* All -Inf -> index 0. */
	{
		const float logits[] = {-inf, -inf, -inf};
		CHECK(gpu_sample_reference(logits, 3u, greedy) == 0);
		CHECK(gpu_sample_reference(logits, 3u, greedy) == argmax_token(logits, 3u));
	}
	/* +Inf beats finite, lowest +Inf wins ties. */
	{
		const float logits[] = {100.0f, inf, inf, 50.0f};
		CHECK(gpu_sample_reference(logits, 4u, greedy) == 1);
		CHECK(gpu_sample_reference(logits, 4u, greedy) == argmax_token(logits, 4u));
	}
	/* Empty / null safety. */
	CHECK(gpu_sample_reference(nullptr, 10u, greedy) == 0);
	{
		const float x = 1.0f;
		CHECK(gpu_sample_reference(&x, 0u, greedy) == 0);
	}
	std::printf("[PASS] test_gpu_sample_reference_greedy\n");
}

void test_gpu_sample_reference_stochastic_parity()
{
	std::mt19937_64 rng(20261207ull);
	std::uniform_real_distribution<float> u_dist(0.0f, 1.0f);
	std::normal_distribution<float> logit_dist(0.0f, 3.0f);

	const uint32_t top_ks[]  = {1u, 2u, 5u, 16u, 40u, 64u};
	const float    top_ps[]  = {0.1f, 0.5f, 0.95f, 1.0f};
	const float    temps[]   = {0.05f, 0.7f, 1.0f, 2.0f};
	const uint32_t vocabs[]  = {1u, 7u, 64u, 257u, 1024u};

	uint32_t checked = 0u;
	for (uint32_t V : vocabs) {
		std::vector<float> logits(V);
		for (uint32_t i = 0u; i < V; i++)
			logits[i] = logit_dist(rng);
		/* Inject ties, NaN, and -Inf in larger vocabs. */
		if (V >= 16u) {
			logits[3]  = logits[1];
			logits[7]  = std::numeric_limits<float>::quiet_NaN();
			logits[11] = -std::numeric_limits<float>::infinity();
		}

		for (uint32_t k : top_ks) {
			for (float p : top_ps) {
				for (float t : temps) {
					const float u = u_dist(rng);
					EngineOptions opts{};
					opts.temperature = t;
					opts.top_k       = k;
					opts.top_p       = p;

					GpuSampleSpec spec{};
					spec.temperature = t;
					spec.top_k       = k;
					spec.top_p       = p;
					spec.u           = u;

					const int32_t ref_tok = sample_token_u(logits.data(), V, opts, u);
					const int32_t gpu_tok = gpu_sample_reference(logits.data(), V, spec);
					CHECK(gpu_tok == ref_tok);
					checked++;
				}
			}
		}
	}

	/* Verify exact RNG reproducibility between sample_token(rng) and pre-drawn u + sample_token_u(). */
	{
		std::vector<float> logits(256u);
		for (uint32_t i = 0u; i < 256u; i++)
			logits[i] = logit_dist(rng);
		EngineOptions opts{};
		opts.temperature = 0.8f;
		opts.top_k       = 40u;
		opts.top_p       = 0.95f;

		std::mt19937_64 r1(9999ull);
		std::mt19937_64 r2(9999ull);
		for (int step = 0; step < 32; step++) {
			const int32_t t1 = sample_token(logits.data(), 256u, opts, r1);
			const float   u  = std::uniform_real_distribution<float>(0.0f, 1.0f)(r2);
			GpuSampleSpec spec{opts.temperature, opts.top_k, opts.top_p, u};
			const int32_t t2 = gpu_sample_reference(logits.data(), 256u, spec);
			const int32_t t3 = sample_token_u(logits.data(), 256u, opts, u);
			CHECK(t1 == t2);
			CHECK(t1 == t3);
		}
	}

	std::printf("[PASS] test_gpu_sample_reference_stochastic_parity (%u cases)\n", checked);
}

void test_hip_graph_key_and_lru_capacity()
{
	HipGraphKey k1{};
	k1.v_start    = 0u;
	k1.v_end      = 12u;
	k1.batch_size = 1u;
	k1.step_kind  = static_cast<uint32_t>(HipGraphStepKind::LayersOnly);

	HipGraphKey k2 = k1;
	CHECK(k1 == k2);

	k2.batch_size = 4u;
	CHECK(!(k1 == k2));

	k2.batch_size = 1u;
	k2.step_kind  = static_cast<uint32_t>(HipGraphStepKind::FullStepSample);
	CHECK(!(k1 == k2));

	/* Verify LRU cache holds HipGraphDecodeCache::kMaxEntries (8) distinct keys and evicts cleanly. */
	static uint64_t next_handle = 1u;
	static uint32_t destroyed   = 0u;
	next_handle = 1u;
	destroyed   = 0u;
	HipGraphApi api{};
	api.stream_begin_capture = [](void *, int) -> int { return 0; };
	api.stream_end_capture   = [](void *, void **g) -> int {
		*g = reinterpret_cast<void *>(static_cast<uintptr_t>(next_handle++));
		return 0;
	};
	api.graph_instantiate = [](void **e, void *, void *, char *, size_t) -> int {
		*e = reinterpret_cast<void *>(static_cast<uintptr_t>(next_handle++));
		return 0;
	};
	api.graph_launch       = [](void *, void *) -> int { return 0; };
	api.graph_destroy      = [](void *) -> int { return 0; };
	api.graph_exec_destroy = [](void *) -> int {
		destroyed++;
		return 0;
	};

	int dummy_stream_obj = 0;
	void *dummy_stream   = &dummy_stream_obj;
	HipGraphDecodeCache cache;
	cache.init(api);
	for (uint32_t i = 0u; i < HipGraphDecodeCache::kMaxEntries; i++) {
		HipGraphKey k{};
		k.v_end      = 12u;
		k.batch_size = (i % 4u) + 1u;
		k.step_kind  = (i / 4u) % 3u;
		k.shape      = i;
		bool used = false;
		CHECK(cache.run_or_capture(k, dummy_stream, []() { return 0; }, &used) == 0);
		CHECK(used);
	}
	CHECK(cache.size() == HipGraphDecodeCache::kMaxEntries);
	CHECK(destroyed == 0u);

	HipGraphKey k_extra{};
	k_extra.v_end      = 12u;
	k_extra.batch_size = 8u;
	k_extra.step_kind  = static_cast<uint32_t>(HipGraphStepKind::FullStepSample);
	k_extra.shape      = 99u;
	bool used = false;
	CHECK(cache.run_or_capture(k_extra, dummy_stream, []() { return 0; }, &used) == 0);
	CHECK(destroyed == 1u);

	cache.invalidate_all();
	CHECK(cache.size() == 0u);
	std::printf("[PASS] test_hip_graph_key_and_lru_capacity\n");
}

void test_cpu_backend_default_enotsup()
{
	std::unique_ptr<ComputeBackend> cpu = create_cpu_backend();
	CHECK(cpu != nullptr);
	CHECK(!cpu->supports_gpu_sample());

	GpuSampleSpec spec{};
	int32_t tok = -1;
	CHECK(cpu->final_norm_and_sample(1u, true, &spec, &tok) == -ENOTSUP);

	BatchItem item{0u, 0u};
	int32_t in_tok = 0;
	CHECK(cpu->run_decode_step_batched(&in_tok, &item, 1u, &spec, &tok, nullptr) == -ENOTSUP);
	std::printf("[PASS] test_cpu_backend_default_enotsup\n");
}

} /* anonymous namespace */

int main()
{
	test_gpu_sample_spec_predicates();
	test_gpu_sample_reference_greedy();
	test_gpu_sample_reference_stochastic_parity();
	test_hip_graph_key_and_lru_capacity();
	test_cpu_backend_default_enotsup();
	std::printf("[PASS] test_engine_ring1_contracts\n");
	return 0;
}
