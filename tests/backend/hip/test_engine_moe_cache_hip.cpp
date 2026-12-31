/*
 * Cinder: tests/test_engine_moe_cache_hip.cpp
 *
 * Offline unit & ASan/UBSan tests for the HipBackend / CudaBackend slot-cached routed-expert path
 * (WS-4B PR 2b, ExpertSlice::cache_slots) using test_mock_hip.dylib and test_mock_cuda.dylib.
 *
 * The mock runtimes never execute a kernel, so the router's picks are whatever the test leaves in the
 * backend's device-side expert-id / weight buffers (which are plain host memory in the mock). mock-HIP logs
 * the arguments of moe_router_topk, so there the test finds those two buffers and seeds real routing. The
 * mock-CUDA launch log carries no arguments: its buffers stay zero-filled and every token routes expert 0 with
 * weight 0, so the CUDA suite checks the same state machine on that single expert.
 *
 *   1. GpuStream, E = 8, S = 2: a 12-token prefill spans several waves (hits first, then cold chunks of <= S
 *      experts), decode steps hit resident slots without streaming; decode graph capture is bypassed.
 *   2. Auto on a discrete runtime: a first single-token miss is evaluated on the CPU, the second touch promotes
 *      the expert into VRAM; MoeColdTier::Cpu never streams.
 *   3. mock-HIP fail_memcpy_after swept over every copy of a forward: a failed expert upload fails the forward,
 *      leaves no async work behind a free, forgets the torn slot, and a healthy forward recovers.
 */

#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "formats/gguf.h"
#include "harness/mini_gguf.h"
#include "harness/mock_cuda.h"
#include "harness/mock_hip.h"
#include "core/model_config.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace
{

int g_failures = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

#define CHECK_EQ(actual, expected)                                                                 \
	do {                                                                                       \
		const long long a_ = static_cast<long long>(actual);                               \
		const long long e_ = static_cast<long long>(expected);                             \
		if (a_ != e_) {                                                                    \
			std::fprintf(stderr,                                                       \
			             "FAIL %s:%d: %s == %s (actual %lld, expected %lld)\n",        \
			             __FILE__, __LINE__, #actual, #expected, a_, e_);              \
			g_failures++;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

constexpr uint32_t kExperts = 8u;
constexpr uint32_t kTopK = 2u;
constexpr uint32_t kModelDim = 32u;
constexpr uint32_t kExpertFf = 32u;
/* One expert's gate + up + down planes (F32): what every successful slot upload copies. */
constexpr uint64_t kExpertBytes = 3u * static_cast<uint64_t>(kModelDim) * kExpertFf * sizeof(float);

struct MockEnv {
	std::string path;
	void *dl = nullptr;
	bool is_cuda = false;

	mock_hip_state *(*hip_get_state)() = nullptr;
	void (*hip_reset_state)() = nullptr;
	mock_cuda_state *(*cuda_get_state)() = nullptr;
	void (*cuda_reset_state)() = nullptr;

	mock_hip_state *hst() const
	{
		return hip_get_state ? hip_get_state() : nullptr;
	}
	mock_cuda_state *cst() const
	{
		return cuda_get_state ? cuda_get_state() : nullptr;
	}

	void reset() const
	{
		if (is_cuda)
			cuda_reset_state();
		else
			hip_reset_state();
	}

	int active_allocs() const
	{
		return is_cuda ? cst()->active_allocs : hst()->active_allocs;
	}
	int malloc_count() const
	{
		return is_cuda ? cst()->malloc_count : hst()->malloc_count;
	}
	int free_count() const
	{
		return is_cuda ? cst()->free_count : hst()->free_count;
	}
	int host_malloc_count() const
	{
		return is_cuda ? cst()->host_malloc_count : hst()->host_malloc_count;
	}
	int host_free_count() const
	{
		return is_cuda ? cst()->host_free_count : hst()->host_free_count;
	}
	int free_while_async_pending() const
	{
		return is_cuda ? 0 : hst()->free_while_async_pending;
	}
	int captures() const
	{
		return is_cuda ? cst()->captures : hst()->captures;
	}
	int graph_launches() const
	{
		return is_cuda ? cst()->graph_launches : hst()->graph_launches;
	}
	int live_graphs() const
	{
		return is_cuda ? cst()->live_graphs : hst()->live_graphs;
	}
	int live_graph_execs() const
	{
		return is_cuda ? cst()->live_graph_execs : hst()->live_graph_execs;
	}
	int illegal_capture_ops() const
	{
		return is_cuda ? cst()->illegal_capture_ops : hst()->illegal_capture_ops;
	}
	int graph_bad_destroys() const
	{
		return is_cuda ? cst()->graph_bad_destroys : hst()->graph_bad_destroys;
	}

	std::unique_ptr<ComputeBackend> create_backend(const std::string &code_path) const
	{
		return is_cuda ? create_cuda_backend(path, code_path)
		               : create_hip_backend(path, code_path);
	}
};

MockEnv g_mock;

struct TempFile {
	std::string path;
	TempFile()
	{
		char tmpl[] = "/tmp/cinder_moe_cache_hip_XXXXXX";
		const int fd = ::mkstemp(tmpl);
		if (fd >= 0) {
			::close(fd);
			path = tmpl;
		}
	}
	~TempFile()
	{
		if (!path.empty())
			::unlink(path.c_str());
	}
	bool write_bytes(const void *data, size_t n) const
	{
		const int fd = ::open(path.c_str(), O_WRONLY | O_TRUNC);
		if (fd < 0)
			return false;
		size_t off = 0u;
		while (off < n) {
			const ssize_t w =
				::write(fd, static_cast<const uint8_t *>(data) + off, n - off);
			if (w <= 0) {
				::close(fd);
				return false;
			}
			off += static_cast<size_t>(w);
		}
		::close(fd);
		return true;
	}
};

/* One-layer qwen35moe (full attention + 8 routed experts, top-2, one shared expert) with F32 weights. */
void write_moe_gguf(const TempFile &tf)
{
	const uint32_t d = kModelDim, nh = 2u, nkv = 2u, hd = 16u, vocab = 16u;
	const uint32_t d_ff_sh = 32u;

	test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "qwen35moe");
	w.add_u32("qwen35moe.block_count", 1u);
	w.add_u32("qwen35moe.context_length", 256u);
	w.add_u32("qwen35moe.embedding_length", d);
	w.add_u32("qwen35moe.attention.head_count", nh);
	w.add_u32("qwen35moe.attention.head_count_kv", nkv);
	w.add_u32("qwen35moe.attention.key_length", hd);
	w.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen35moe.rope.freq_base", 10000.0f);
	w.add_u32("qwen35moe.full_attention_interval", 1u);
	w.add_u32("qwen35moe.expert_count", kExperts);
	w.add_u32("qwen35moe.expert_used_count", kTopK);
	w.add_u32("qwen35moe.expert_feed_forward_length", kExpertFf);
	w.add_u32("qwen35moe.expert_shared_feed_forward_length", d_ff_sh);

	std::mt19937 rng(7u);
	auto mat = [&](const std::string &name, std::vector<uint64_t> dims) {
		size_t n = 1u;
		for (uint64_t v : dims)
			n *= static_cast<size_t>(v);
		w.add_f32_tensor(name, dims, test_synth::rvec(rng, n, 0.05f));
	};
	mat("token_embd.weight", {d, vocab});
	w.add_f32_tensor("output_norm.weight", {d}, test_synth::nvec(rng, d));
	mat("output.weight", {d, vocab});

	const std::string p = "blk.0.";
	w.add_f32_tensor(p + "attn_norm.weight", {d}, test_synth::nvec(rng, d));
	w.add_f32_tensor(p + "post_attention_norm.weight", {d}, test_synth::nvec(rng, d));
	mat(p + "attn_q.weight", {d, nh * hd});
	mat(p + "attn_k.weight", {d, nkv * hd});
	mat(p + "attn_v.weight", {d, nkv * hd});
	mat(p + "attn_output.weight", {nh * hd, d});
	mat(p + "ffn_gate_inp.weight", {d, kExperts});
	mat(p + "ffn_gate_exps.weight", {d, kExpertFf, kExperts});
	mat(p + "ffn_up_exps.weight", {d, kExpertFf, kExperts});
	mat(p + "ffn_down_exps.weight", {kExpertFf, d, kExperts});
	mat(p + "ffn_gate_shexp.weight", {d, d_ff_sh});
	mat(p + "ffn_up_shexp.weight", {d, d_ff_sh});
	mat(p + "ffn_down_shexp.weight", {d_ff_sh, d});
	if (!w.write(tf.path))
		std::abort();
}

struct Model {
	TempFile file;
	GgufFile gguf;
	ModelConfig cfg;

	bool open()
	{
		write_moe_gguf(file);
		return gguf.open(file.path) == 0 && gguf.parse_model_config(cfg) == 0 &&
		       cfg.n_experts == kExperts && cfg.n_experts_used == kTopK;
	}
};

ExpertSlice make_slice(uint32_t slots, MoeColdTier tier, uint32_t promote = 2u)
{
	ExpertSlice s{};
	s.exp_start = 0u;
	s.exp_end = kExperts;
	s.cache_slots = slots;
	s.cold_tier = tier;
	s.promote_threshold = promote;
	return s;
}

KvPoolConfig kv_config()
{
	KvPoolConfig p{};
	p.max_seq_len = 256u;
	p.max_slots = 1u;
	p.kv_pool_tokens = 128u;
	p.kv_pool_max_tokens = 128u;
	p.kv_type_k = KvCacheType::F16;
	p.kv_type_v = KvCacheType::F16;
	return p;
}

/*
 * The backend's router-output buffers as the mock exposes them (device memory is host memory there). Only
 * mock-HIP can find them: it logs the arguments of moe_router_topk (registered signature "pppuuuufuup").
 */
struct Routing {
	int32_t *ids = nullptr;
	float *weights = nullptr;
	bool ok() const
	{
		return ids != nullptr && weights != nullptr;
	}
};

using Pick = std::function<int32_t(uint32_t token, uint32_t k)>;

Routing find_routing()
{
	Routing r{};
	if (g_mock.is_cuda)
		return r;
	const mock_hip_state *st = g_mock.hst();
	for (int i = st->launch_log_count - 1; i >= 0; i--) {
		const mock_hip_launch_record &rec = st->launch_log[i];
		if (std::strcmp(rec.name, "moe_router_topk") == 0 && rec.n_args >= 3) {
			r.ids = reinterpret_cast<int32_t *>(static_cast<uintptr_t>(rec.args[1]));
			r.weights = reinterpret_cast<float *>(static_cast<uintptr_t>(rec.args[2]));
			break;
		}
	}
	return r;
}

/* Embeds n_tokens, plants the router's picks (when the mock lets us) and runs the one layer. */
int forward(ComputeBackend &be, const ModelConfig &cfg, uint32_t n_tokens, uint32_t pos,
            const Routing &routing, const Pick &pick)
{
	std::vector<int32_t> toks(n_tokens);
	for (uint32_t t = 0u; t < n_tokens; t++)
		toks[t] = static_cast<int32_t>((pos + t) % 14u + 1u);
	int rc = be.embed_tokens(toks.data(), n_tokens);
	if (rc != 0)
		return rc;
	if (routing.ok()) {
		for (uint32_t t = 0u; t < n_tokens; t++) {
			for (uint32_t k = 0u; k < kTopK; k++) {
				routing.ids[t * kTopK + k] = pick(t, k);
				routing.weights[t * kTopK + k] = 0.5f;
			}
		}
	}
	return be.run_layer_range_slot(0u, cfg.n_layers, 0u, pos, n_tokens);
}

/* The first forward only exists to learn where the router writes; it routes whatever the buffers hold (zeros). */
int warm_up(ComputeBackend &be, const ModelConfig &cfg, Routing &routing)
{
	g_mock.is_cuda ? void() : void(g_mock.hst()->launch_log_count = 0);
	const int rc = forward(be, cfg, 1u, 0u, Routing{}, nullptr);
	if (rc == 0)
		routing = find_routing();
	return rc;
}

void check_no_leaks()
{
	CHECK_EQ(g_mock.active_allocs(), 0);
	CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
	CHECK_EQ(g_mock.host_malloc_count(), g_mock.host_free_count());
	CHECK_EQ(g_mock.free_while_async_pending(), 0);
	CHECK_EQ(g_mock.live_graphs(), 0);
	CHECK_EQ(g_mock.live_graph_execs(), 0);
	CHECK_EQ(g_mock.graph_bad_destroys(), 0);
}

const char *mock_name()
{
	return g_mock.is_cuda ? "mock-CUDA" : "mock-HIP";
}

void test_streaming_and_waves(const std::string &code_path)
{
	Model m;
	CHECK(m.open());

	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(m.gguf, m.cfg, 0u, m.cfg.n_layers, true, true,
		                        make_slice(2u, MoeColdTier::GpuStream)),
		         0);
		CHECK_EQ(be->alloc_state_paged(kv_config()), 0);

		const auto *mc = be->moe_cache_capability();
		CHECK(mc != nullptr);
		MoeCacheStats st = mc->moe_cache_stats();
		CHECK(st.enabled);
		CHECK(st.cold_tier == MoeColdTier::GpuStream);
		CHECK_EQ(st.slots_per_layer, 2u);
		CHECK_EQ(st.total_local_experts, kExperts);
		CHECK_EQ(st.n_cached_layers, 1u);
		CHECK_EQ(st.cache_vram_bytes, 2u * kExpertBytes);
		CHECK_EQ(st.stream_bytes, 0u);

		Routing routing{};
		CHECK_EQ(warm_up(*be, m.cfg, routing), 0);
		const bool seeded = routing.ok();
		CHECK_EQ(g_mock.is_cuda ? 1 : (seeded ? 1 : 0),
		         1); /* mock-HIP must expose its routing buffers */

		/* 12-token prefill: token t picks experts 2t + 1 and 2t + 2 (mod 8) -> all 8 experts, S = 2 slots. */
		const Pick spread = [](uint32_t t, uint32_t k) {
			return static_cast<int32_t>((2u * t + 1u + k) % kExperts);
		};
		const MoeCacheStats before_prefill = mc->moe_cache_stats();
		CHECK_EQ(forward(*be, m.cfg, 12u, 1u, routing, spread), 0);
		st = mc->moe_cache_stats();
		CHECK(st.waves_total >= before_prefill.waves_total + (seeded ? 2u : 1u));
		CHECK_EQ(st.stream_bytes % kExpertBytes, 0u);
		if (seeded) {
			CHECK(st.misses > before_prefill.misses);
			CHECK(st.stream_bytes > before_prefill.stream_bytes);
			/* Expert 0 from the warm-up is resident (wave 0); the other 7 stream in chunks of 2: 4 cold waves. */
			CHECK_EQ(st.hits - before_prefill.hits, 1u);
			CHECK_EQ(st.misses - before_prefill.misses, 7u);
			CHECK_EQ(st.waves_total - before_prefill.waves_total, 5u);
			CHECK(st.evictions > 0u);
			CHECK_EQ(st.stream_bytes, st.misses * kExpertBytes);
		}

		/* Decode: the same two experts twice. The second step finds both resident, streams nothing. */
		const Pick pair = [](uint32_t, uint32_t k) {
			return static_cast<int32_t>(k == 0u ? 2 : 5);
		};
		CHECK_EQ(forward(*be, m.cfg, 1u, 13u, routing, pair), 0);
		const MoeCacheStats first_decode = mc->moe_cache_stats();
		CHECK_EQ(forward(*be, m.cfg, 1u, 14u, routing, pair), 0);
		st = mc->moe_cache_stats();
		CHECK_EQ(st.misses, first_decode.misses);
		CHECK_EQ(st.stream_bytes, first_decode.stream_bytes);
		CHECK_EQ(st.evictions, first_decode.evictions);
		CHECK(st.hits > first_decode.hits);
		CHECK_EQ(st.hits - first_decode.hits, seeded ? 2u : 1u);
		CHECK(st.hits > 0u);
		CHECK(st.misses > 0u);
		CHECK(st.waves_total >= 2u);
		CHECK_EQ(st.cpu_cold_evals, 0u); /* GpuStream never evaluates on the CPU */

		/* Graph capture is bypassed whenever the cache is on: no capture, replay or leftover executable. */
		CHECK_EQ(g_mock.captures(), 0);
		CHECK_EQ(g_mock.graph_launches(), 0);
		CHECK_EQ(g_mock.live_graph_execs(), 0);
		CHECK_EQ(g_mock.illegal_capture_ops(), 0);
		CHECK_EQ(g_mock.free_while_async_pending(), 0);
	}
	check_no_leaks();
	CHECK_EQ(g_mock.captures(), 0);

	std::printf("  [PASS] %s GpuStream E=8 S=2: multi-wave prefill, resident decode hits, "
	            "graph bypass\n",
	            mock_name());
}

/* The same decode steps on a fully resident backend do record a graph: the bypass above is not vacuous. */
void test_uncached_control_still_captures(const std::string &code_path)
{
	Model m;
	CHECK(m.open());

	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		const auto *mc = be->moe_cache_capability();
		CHECK(mc != nullptr);
		CHECK_EQ(be->load_model(m.gguf, m.cfg, 0u, m.cfg.n_layers, true, true), 0);
		CHECK(!mc->moe_cache_stats().enabled);
		CHECK_EQ(be->alloc_state_paged(kv_config()), 0);
		for (uint32_t pos = 0u; pos < 3u; pos++)
			CHECK_EQ(forward(*be, m.cfg, 1u, pos, Routing{}, nullptr), 0);
		CHECK_EQ(g_mock.captures(), 1);
		CHECK(g_mock.graph_launches() >= 1);
	}
	check_no_leaks();

	std::printf("  [PASS] %s fully resident control backend still captures decode graphs\n",
	            mock_name());
}

void test_cache_disabled_when_all_experts_fit(const std::string &code_path)
{
	Model m;
	CHECK(m.open());

	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		/* S >= n_local leaves the layer fully resident: no cache, no stats, graphs allowed. */
		CHECK_EQ(be->load_model(m.gguf, m.cfg, 0u, m.cfg.n_layers, true, true,
		                        make_slice(kExperts, MoeColdTier::GpuStream)),
		         0);
		const auto *mc = be->moe_cache_capability();
		CHECK(mc != nullptr);
		const MoeCacheStats st = mc->moe_cache_stats();
		CHECK(!st.enabled);
		CHECK_EQ(st.n_cached_layers, 0u);
		CHECK_EQ(st.cache_vram_bytes, 0u);
		CHECK_EQ(be->alloc_state_paged(kv_config()), 0);
		for (uint32_t pos = 0u; pos < 3u; pos++)
			CHECK_EQ(forward(*be, m.cfg, 1u, pos, Routing{}, nullptr), 0);
		CHECK_EQ(g_mock.captures(), 1);
		CHECK_EQ(mc->moe_cache_stats().waves_total, 0u);
	}
	check_no_leaks();

	std::printf("  [PASS] %s cache_slots >= n_local stays fully resident\n", mock_name());
}

void test_auto_cpu_cold_promotion(const std::string &code_path)
{
	Model m;
	CHECK(m.open());

	/* Experts 0 and 5 every step (mock-CUDA: expert 0 twice). */
	const Pick zero_five = [](uint32_t, uint32_t k) {
		return static_cast<int32_t>(k == 0u ? 0 : 5);
	};

	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(m.gguf, m.cfg, 0u, m.cfg.n_layers, true, true,
		                        make_slice(2u, MoeColdTier::Auto, 2u)),
		         0);
		CHECK_EQ(be->alloc_state_paged(kv_config()), 0);

		/* Touch 1 of expert 0 (frequency 1 < 2): the single-token miss runs on the CPU, nothing is streamed. */
		Routing routing{};
		CHECK_EQ(warm_up(*be, m.cfg, routing), 0);
		const bool seeded = routing.ok();
		const auto *mc = be->moe_cache_capability();
		CHECK(mc != nullptr);
		MoeCacheStats st = mc->moe_cache_stats();
		CHECK(st.cold_tier == MoeColdTier::Auto);
		CHECK_EQ(st.cpu_cold_evals,
		         kTopK); /* both top-k slots of the one token hold expert 0 */
		CHECK_EQ(st.stream_bytes, 0u);
		CHECK_EQ(st.waves_total, 0u);

		/* Touch 2: expert 0 reaches the threshold and is promoted into a slot; expert 5 (first touch) stays CPU. */
		CHECK_EQ(forward(*be, m.cfg, 1u, 1u, routing, zero_five), 0);
		st = mc->moe_cache_stats();
		CHECK(st.cpu_cold_evals >= 1u);
		CHECK_EQ(st.stream_bytes, kExpertBytes);
		CHECK_EQ(st.waves_total, 1u);
		CHECK_EQ(
			st.misses,
			1u + (seeded ? 2u
		                     : 1u)); /* warm_up miss + promoted GPU miss + (mock-HIP) CPU-cold expert 5 */
		CHECK_EQ(st.cpu_cold_evals, kTopK + (seeded ? 1u : 0u));

		/* Touch 3: expert 0 is a resident hit; expert 5 reaches the threshold and promotes too. */
		CHECK_EQ(forward(*be, m.cfg, 1u, 2u, routing, zero_five), 0);
		st = mc->moe_cache_stats();
		CHECK_EQ(st.stream_bytes, seeded ? 2u * kExpertBytes : kExpertBytes);
		CHECK(st.hits >= 1u);
		CHECK_EQ(st.cpu_cold_evals,
		         kTopK + (seeded ? 1u : 0u)); /* no further CPU-cold work */
		CHECK(st.stream_bytes > 0u);
		CHECK_EQ(g_mock.captures(), 0);
	}
	check_no_leaks();

	/* MoeColdTier::Cpu: every miss, decode or prefill, stays on the host; slots are never written. */
	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(m.gguf, m.cfg, 0u, m.cfg.n_layers, true, true,
		                        make_slice(2u, MoeColdTier::Cpu)),
		         0);
		CHECK_EQ(be->alloc_state_paged(kv_config()), 0);

		Routing routing{};
		CHECK_EQ(warm_up(*be, m.cfg, routing), 0);
		CHECK_EQ(forward(*be, m.cfg, 1u, 1u, routing, zero_five), 0);
		const Pick spread = [](uint32_t t, uint32_t k) {
			return static_cast<int32_t>((2u * t + 1u + k) % kExperts);
		};
		CHECK_EQ(forward(*be, m.cfg, 12u, 2u, routing, spread), 0);
		CHECK_EQ(forward(*be, m.cfg, 1u, 14u, routing, zero_five), 0);

		const auto *mc = be->moe_cache_capability();
		CHECK(mc != nullptr);
		const MoeCacheStats st = mc->moe_cache_stats();
		CHECK(st.cold_tier == MoeColdTier::Cpu);
		CHECK_EQ(st.stream_bytes, 0u);
		CHECK_EQ(st.hits, 0u);
		CHECK_EQ(st.waves_total, 0u);
		CHECK_EQ(st.evictions, 0u);
		CHECK_EQ(st.cpu_cold_evals, 2u * kTopK + 12u * kTopK + kTopK);
		CHECK(st.cpu_cold_evals > 0u);
	}
	check_no_leaks();

	std::printf(
		"  [PASS] %s Auto CPU-cold first touch + VRAM promotion; Cpu tier never streams\n",
		mock_name());
}

void test_partial_upload_error_rollback(const std::string &code_path)
{
	if (g_mock.is_cuda) {
		std::printf("  [SKIP] mock-CUDA partial-upload fault injection (no "
		            "fail_memcpy_after hook)\n");
		return;
	}

	Model m;
	CHECK(m.open());

	const Pick warm_pair = [](uint32_t, uint32_t k) {
		return static_cast<int32_t>(k);
	}; /* experts 0, 1 */
	const Pick cold_pair = [](uint32_t, uint32_t k) {
		return static_cast<int32_t>(k == 0u ? 2 : 5);
	};

	uint32_t upload_faults = 0u;
	bool ran_clean = false;
	for (int fail_idx = 0; fail_idx < 64 && !ran_clean; fail_idx++) {
		g_mock.reset();
		{
			auto be = g_mock.create_backend(code_path);
			CHECK(be != nullptr);
			CHECK_EQ(be->load_model(m.gguf, m.cfg, 0u, m.cfg.n_layers, true, true,
			                        make_slice(2u, MoeColdTier::GpuStream)),
			         0);
			CHECK_EQ(be->alloc_state_paged(kv_config()), 0);

			Routing routing{};
			CHECK_EQ(warm_up(*be, m.cfg, routing), 0);
			CHECK(routing.ok());
			/* Slots 0 / 1 now hold experts 0 / 1 (expert 0 from the warm-up, expert 1 here). */
			CHECK_EQ(forward(*be, m.cfg, 1u, 1u, routing, warm_pair), 0);
			const auto *mc = be->moe_cache_capability();
			CHECK(mc != nullptr);
			const MoeCacheStats base = mc->moe_cache_stats();
			const int allocs_before = g_mock.active_allocs();

			/* Cold experts 2 and 5 evict slot 0 first; the (fail_idx + 1)-th copy of the forward fails. */
			g_mock.hst()->fail_memcpy_after = fail_idx;
			const int rc = forward(*be, m.cfg, 1u, 2u, routing, cold_pair);
			g_mock.hst()->fail_memcpy_after = -1;
			CHECK_EQ(g_mock.free_while_async_pending(), 0);
			if (rc == 0) {
				ran_clean =
					true; /* the sweep has walked past the last copy of a forward */
			} else {
				CHECK(rc != 0);
				CHECK_EQ(g_mock.active_allocs(), allocs_before);
				const MoeCacheStats failed = mc->moe_cache_stats();
				const bool hit_upload = failed.misses > base.misses &&
				                        failed.stream_bytes == base.stream_bytes;

				/* A healthy forward on the same picks recovers: both experts 2 and 5 end up resident. */
				CHECK_EQ(forward(*be, m.cfg, 1u, 3u, routing, cold_pair), 0);
				const MoeCacheStats healed = mc->moe_cache_stats();
				CHECK_EQ(healed.stream_bytes,
				         base.stream_bytes + 2u * kExpertBytes);
				if (hit_upload) {
					upload_faults++;
					CHECK_EQ(healed.misses - failed.misses, 2u);
				}
			}
			CHECK_EQ(g_mock.free_while_async_pending(), 0);
		}
		check_no_leaks();
	}
	CHECK(ran_clean);
	CHECK(upload_faults >= 1u);

	/* Directly observable invalidation: fail the very first expert upload, then ask for the evicted expert. */
	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(m.gguf, m.cfg, 0u, m.cfg.n_layers, true, true,
		                        make_slice(2u, MoeColdTier::GpuStream)),
		         0);
		CHECK_EQ(be->alloc_state_paged(kv_config()), 0);
		Routing routing{};
		CHECK_EQ(warm_up(*be, m.cfg, routing), 0);
		CHECK_EQ(forward(*be, m.cfg, 1u, 1u, routing, warm_pair), 0);

		/* Find the copy index of the first expert upload: the smallest fail_idx whose forward misses without committing. */
		int first_upload_idx = -1;
		const auto *mc = be->moe_cache_capability();
		CHECK(mc != nullptr);
		for (int fail_idx = 0; fail_idx < 64 && first_upload_idx < 0; fail_idx++) {
			g_mock.hst()->fail_memcpy_after = fail_idx;
			const MoeCacheStats b = mc->moe_cache_stats();
			const int rc = forward(*be, m.cfg, 1u, 2u, routing, cold_pair);
			g_mock.hst()->fail_memcpy_after = -1;
			if (rc == 0)
				break;
			const MoeCacheStats a = mc->moe_cache_stats();
			if (a.misses > b.misses && a.stream_bytes == b.stream_bytes) {
				first_upload_idx = fail_idx;
				break;
			}
		}
		CHECK(first_upload_idx >= 0);
		/* Slot 0 (expert 0) was the victim of the failed upload; slot 1 (expert 1) is untouched. */
		const MoeCacheStats failed = mc->moe_cache_stats();
		CHECK_EQ(forward(*be, m.cfg, 1u, 3u, routing, warm_pair), 0);
		const MoeCacheStats after = mc->moe_cache_stats();
		CHECK_EQ(after.hits - failed.hits, 1u);     /* expert 1 */
		CHECK_EQ(after.misses - failed.misses, 1u); /* expert 0 must stream again */
		CHECK_EQ(after.stream_bytes - failed.stream_bytes, kExpertBytes);
		CHECK_EQ(g_mock.free_while_async_pending(), 0);
	}
	check_no_leaks();

	/* Torn upload #2 in a 2-upload wave: upload #1 stays committed while slot #2 is invalidated. */
	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(m.gguf, m.cfg, 0u, m.cfg.n_layers, true, true,
		                        make_slice(2u, MoeColdTier::GpuStream)),
		         0);
		CHECK_EQ(be->alloc_state_paged(kv_config()), 0);
		Routing routing{};
		CHECK_EQ(warm_up(*be, m.cfg, routing), 0);
		CHECK_EQ(forward(*be, m.cfg, 1u, 1u, routing, warm_pair), 0);

		int second_upload_idx = -1;
		uint32_t pos = 2u;
		const auto *mc = be->moe_cache_capability();
		CHECK(mc != nullptr);
		for (int fail_idx = 0; fail_idx < 64 && second_upload_idx < 0; fail_idx++) {
			g_mock.hst()->fail_memcpy_after = fail_idx;
			const MoeCacheStats b = mc->moe_cache_stats();
			const int rc = forward(*be, m.cfg, 1u, pos, routing, cold_pair);
			g_mock.hst()->fail_memcpy_after = -1;
			CHECK_EQ(g_mock.free_while_async_pending(), 0);
			if (rc == 0)
				break;
			const MoeCacheStats a = mc->moe_cache_stats();
			if (a.stream_bytes == b.stream_bytes + kExpertBytes) {
				second_upload_idx = fail_idx;
				break;
			}
			/* Upload #1 failed and invalidated its slot; restore {0, 1} before trying next fail_idx. */
			CHECK_EQ(forward(*be, m.cfg, 1u, pos + 1u, routing, warm_pair), 0);
			pos += 2u;
		}
		CHECK(second_upload_idx >= 0);

		const MoeCacheStats failed = mc->moe_cache_stats();
		const Pick two_zero = [](uint32_t, uint32_t k) {
			return static_cast<int32_t>(k == 0u ? 2 : 0);
		};
		CHECK_EQ(forward(*be, m.cfg, 1u, pos + 1u, routing, two_zero), 0);
		const MoeCacheStats after = mc->moe_cache_stats();
		CHECK_EQ(after.hits - failed.hits, 1u); /* upload #1 (expert 2) stayed committed */
		CHECK_EQ(after.misses - failed.misses,
		         1u); /* torn slot (expert 0) was invalidated */
		CHECK_EQ(after.stream_bytes - failed.stream_bytes, kExpertBytes);
		CHECK_EQ(g_mock.free_while_async_pending(), 0);
	}
	check_no_leaks();

	std::printf("  [PASS] mock-HIP failed expert upload invalidates its slot, drains, and "
	            "recovers\n");
}

} /* namespace */

int run_suite_for_mock(const std::string &mock_path, const std::string &elf_path)
{
	g_mock = MockEnv{};
	g_mock.path = mock_path;
	g_mock.dl = dlopen(mock_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	if (!g_mock.dl) {
		std::fprintf(stderr, "cannot load %s: %s\n", mock_path.c_str(), dlerror());
		return 1;
	}
	g_mock.hip_get_state =
		reinterpret_cast<mock_hip_state *(*)()>(dlsym(g_mock.dl, "mock_hip_get_state"));
	g_mock.cuda_get_state =
		reinterpret_cast<mock_cuda_state *(*)()>(dlsym(g_mock.dl, "mock_cuda_get_state"));

	if (g_mock.hip_get_state) {
		g_mock.is_cuda = false;
		g_mock.hip_reset_state =
			reinterpret_cast<void (*)()>(dlsym(g_mock.dl, "mock_hip_reset_state"));
		auto set_sig = reinterpret_cast<int (*)(const char *, const char *)>(
			dlsym(g_mock.dl, "mock_hip_set_signature"));
		if (!g_mock.hip_reset_state || !set_sig ||
		    set_sig("moe_router_topk", "pppuuuufuup") != 0) {
			std::fprintf(stderr, "mock HIP dylib missing reset / signature hooks\n");
			return 1;
		}
	} else if (g_mock.cuda_get_state) {
		g_mock.is_cuda = true;
		g_mock.cuda_reset_state =
			reinterpret_cast<void (*)()>(dlsym(g_mock.dl, "mock_cuda_reset_state"));
		if (!g_mock.cuda_reset_state) {
			std::fprintf(stderr, "mock CUDA dylib missing mock_cuda_reset_state\n");
			return 1;
		}
	} else {
		std::fprintf(stderr, "%s is neither mock_hip nor mock_cuda\n", mock_path.c_str());
		return 1;
	}

	const int fail_before = g_failures;
	std::printf("=== test_engine_moe_cache_hip (%s) ===\n", mock_name());
	test_streaming_and_waves(elf_path);
	test_uncached_control_still_captures(elf_path);
	test_cache_disabled_when_all_experts_fit(elf_path);
	test_auto_cpu_cold_promotion(elf_path);
	test_partial_upload_error_rollback(elf_path);
	if (g_failures == fail_before)
		std::printf("=== ALL test_engine_moe_cache_hip (%s) PASSED ===\n", mock_name());
	return (g_failures == fail_before) ? 0 : 1;
}

int main(int argc, char **argv)
{
	TempFile elf_code;
	const uint8_t elf_hdr[128] = {0x7Fu, 'E', 'L', 'F', 2u, 1u, 1u};
	if (!elf_code.write_bytes(elf_hdr, sizeof(elf_hdr))) {
		std::fprintf(stderr, "failed to create dummy HSACO/cubin\n");
		return 1;
	}

	if (argc <= 1) {
		if (run_suite_for_mock("./build/test_mock_hip.dylib", elf_code.path) != 0)
			return 1;
	} else {
		for (int i = 1; i < argc; i++) {
			if (run_suite_for_mock(argv[i], elf_code.path) != 0)
				return 1;
		}
	}
	return (g_failures == 0) ? 0 : 1;
}
