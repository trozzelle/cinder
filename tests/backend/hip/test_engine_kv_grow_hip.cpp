/*
 * Cinder: tests/test_engine_kv_grow_hip.cpp
 *
 * Offline unit & ASan/UBSan tests for HipBackend / CudaBackend dynamic KV pool
 * growth (WS-4A PR 2b) using test_mock_hip.dylib and test_mock_cuda.dylib:
 *   1. Grow 4 -> 16 blocks on a 2-layer GQA model: verifies grow_count,
 *      total_blocks, D2D preservation of existing KV bytes on both layers via
 *      StateSnapshot round-trip, and allocation/writes into newly grown blocks.
 *   2. Graph cache invalidation: verifies captured decode graphs are destroyed
 *      cleanly on grow_kv_pool() and re-captured without stale pointers or bad
 *      handle destroys.
 *   3. Partial -ENOMEM fault injection on layer 1 (mock-HIP): verifies -ENOMEM
 *      propagation, max_blocks clamping to old_blocks, graph invalidation when
 *      layer 0 swapped, bit-exact KV preservation on both layers, and zero leaks.
 */

#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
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

	void clear_logs() const
	{
		if (is_cuda) {
			cst()->launch_log_count = 0;
			cst()->graph_node_log_count = 0;
		} else {
			hst()->launch_log_count = 0;
			hst()->copy_log_count = 0;
			hst()->graph_node_log_count = 0;
		}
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
	int graph_instantiates() const
	{
		return is_cuda ? cst()->graph_instantiates : hst()->graph_instantiates;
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
		char tmpl[] = "/tmp/cinder_kv_grow_hip_XXXXXX";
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

void write_qwen3_gqa_gguf(const TempFile &tf, uint32_t n_layers = 2u, uint32_t d = 32u,
                          uint32_t d_ff = 64u, uint32_t nh = 4u, uint32_t nkv = 2u,
                          uint32_t hd = 16u, uint32_t vocab = 48u, uint32_t max_seq = 256u)
{
	test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "qwen3");
	w.add_u32("qwen3.block_count", n_layers);
	w.add_u32("qwen3.embedding_length", d);
	w.add_u32("qwen3.feed_forward_length", d_ff);
	w.add_u32("qwen3.attention.head_count", nh);
	w.add_u32("qwen3.attention.head_count_kv", nkv);
	w.add_u32("qwen3.attention.key_length", hd);
	w.add_u32("qwen3.attention.value_length", hd);
	w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen3.rope.freq_base", 10000.0f);
	w.add_u32("qwen3.context_length", max_seq);

	std::mt19937 rng(42u);
	w.add_matrix_quant("token_embd.weight", d, vocab, GgmlType::F32,
	                   test_synth::rvec(rng, static_cast<size_t>(vocab) * d, 0.05f));
	w.add_f32_tensor("output_norm.weight", {d}, test_synth::nvec(rng, d));
	w.add_matrix_quant("output.weight", d, vocab, GgmlType::F32,
	                   test_synth::rvec(rng, static_cast<size_t>(vocab) * d, 0.05f));

	const uint32_t qd = nh * hd;
	const uint32_t kvd = nkv * hd;
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {d}, test_synth::nvec(rng, d));
		w.add_f32_tensor(p + "ffn_norm.weight", {d}, test_synth::nvec(rng, d));
		w.add_f32_tensor(p + "attn_q_norm.weight", {hd}, test_synth::nvec(rng, hd));
		w.add_f32_tensor(p + "attn_k_norm.weight", {hd}, test_synth::nvec(rng, hd));
		w.add_matrix_quant(p + "attn_q.weight", d, qd, GgmlType::F32,
		                   test_synth::rvec(rng, static_cast<size_t>(qd) * d, 0.05f));
		w.add_matrix_quant(p + "attn_k.weight", d, kvd, GgmlType::F32,
		                   test_synth::rvec(rng, static_cast<size_t>(kvd) * d, 0.05f));
		w.add_matrix_quant(p + "attn_v.weight", d, kvd, GgmlType::F32,
		                   test_synth::rvec(rng, static_cast<size_t>(kvd) * d, 0.05f));
		w.add_matrix_quant(p + "attn_output.weight", qd, d, GgmlType::F32,
		                   test_synth::rvec(rng, static_cast<size_t>(d) * qd, 0.05f));
		w.add_matrix_quant(p + "ffn_gate.weight", d, d_ff, GgmlType::F32,
		                   test_synth::rvec(rng, static_cast<size_t>(d_ff) * d, 0.05f));
		w.add_matrix_quant(p + "ffn_up.weight", d, d_ff, GgmlType::F32,
		                   test_synth::rvec(rng, static_cast<size_t>(d_ff) * d, 0.05f));
		w.add_matrix_quant(p + "ffn_down.weight", d_ff, d, GgmlType::F32,
		                   test_synth::rvec(rng, static_cast<size_t>(d) * d_ff, 0.05f));
	}
	if (!w.write(tf.path))
		std::abort();
}

StateSnapshot make_f16_kv_snapshot(const ModelConfig &cfg, uint32_t seq_len, uint8_t seed)
{
	StateSnapshot snap{};
	snap.seq_len = seq_len;
	snap.mtp_seq_len = 0u;

	StateSnapshotHeader hdr{};
	hdr.magic = g_mock.is_cuda ? kSnapMagicCuda : kSnapMagicHip;
	hdr.version = 2u;
	hdr.layer_start = 0u;
	hdr.layer_end = cfg.n_layers;
	hdr.seq_len = seq_len;
	hdr.mtp_seq_len = 0u;
	hdr.has_mtp = 0u;
	hdr.experts_only = 0u;
	hdr.kv_type_k = static_cast<uint32_t>(KvCacheType::F16);
	hdr.kv_type_v = static_cast<uint32_t>(KvCacheType::F16);

	const size_t row_bytes =
		static_cast<size_t>(cfg.n_kv_heads) * cfg.head_dim * sizeof(uint16_t);
	const size_t data_bytes = static_cast<size_t>(cfg.n_layers) * seq_len * 2u * row_bytes;
	snap.payload.resize(sizeof(hdr) + data_bytes);
	std::memcpy(snap.payload.data(), &hdr, sizeof(hdr));
	for (size_t i = 0u; i < data_bytes; i++) {
		const uint8_t v = static_cast<uint8_t>(((i * 131u) + seed) & 0xFFu);
		snap.payload[sizeof(hdr) + i] = (v == 0u) ? 0x5Au : v;
	}
	return snap;
}

void test_grow_preserves_kv_and_expands_capacity(const std::string &code_path)
{
	TempFile tf;
	write_qwen3_gqa_gguf(tf);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);

	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);

		KvPoolConfig pcfg{};
		pcfg.max_seq_len = 256u;
		pcfg.max_slots = 2u;
		pcfg.kv_pool_tokens = 64u;      /* 4 blocks */
		pcfg.kv_pool_max_tokens = 256u; /* 16 blocks */
		pcfg.kv_type_k = KvCacheType::F16;
		pcfg.kv_type_v = KvCacheType::F16;
		CHECK_EQ(be->alloc_state_paged(pcfg), 0);

		KvPoolStats st = be->kv_pool_stats();
		CHECK_EQ(st.total_blocks, 4u);
		CHECK_EQ(st.initial_blocks, 4u);
		CHECK_EQ(st.max_blocks, 16u);
		CHECK_EQ(st.grow_count, 0u);
		CHECK_EQ(st.free_blocks, 4u);

		/* Write 32 tokens (2 blocks) of deterministic non-zero KV bytes into slot 0. */
		const StateSnapshot snap0 = make_f16_kv_snapshot(cfg, 32u, 17u);
		CHECK_EQ(be->restore_state_snapshot_slot(0u, snap0, 32u, 0u), 0);
		StateSnapshot verify0;
		CHECK_EQ(be->capture_state_snapshot_slot(0u, 32u, 0u, verify0), 0);
		CHECK(verify0.payload == snap0.payload);

		/* Commit slot 0 prefix blocks and occupy 1 block on slot 1 (3/4 blocks used). */
		std::vector<int32_t> toks32(32u);
		for (uint32_t i = 0u; i < 32u; i++)
			toks32[i] = static_cast<int32_t>(i + 1u);
		CHECK_EQ(be->commit_full_kv_blocks(0u, toks32.data(), 0u, 32u), 0);
		const BatchItem s1_blk0{1u, 15u};
		CHECK_EQ(be->reserve_batch_kv_blocks(&s1_blk0, 1u), 0);

		/* Before grow, slot 1 cannot expand to 4 blocks (needs 3 more, only 1 free). */
		const BatchItem s1_need4{1u, 63u};
		CHECK(!be->can_reserve_batch_kv_blocks(&s1_need4, 1u));
		CHECK_EQ(be->reserve_batch_kv_blocks(&s1_need4, 1u), -ENOSPC);

		g_mock.clear_logs();
		CHECK_EQ(be->grow_kv_pool(16u), 0);

		/* Invalid grow targets (same size, shrink, beyond max_blocks) return -EINVAL. */
		CHECK_EQ(be->grow_kv_pool(16u), -EINVAL);
		CHECK_EQ(be->grow_kv_pool(8u), -EINVAL);
		CHECK_EQ(be->grow_kv_pool(32u), -EINVAL);

		st = be->kv_pool_stats();
		CHECK_EQ(st.total_blocks, 16u);
		CHECK_EQ(st.initial_blocks, 4u);
		CHECK_EQ(st.max_blocks, 16u);
		CHECK_EQ(st.grow_count, 1u);
		CHECK_EQ(st.used_blocks, 3u);
		CHECK_EQ(st.free_blocks, 13u);

		if (!g_mock.is_cuda) {
			int d2d_copies = 0;
			const mock_hip_state *hst = g_mock.hst();
			for (int i = 0; i < hst->copy_log_count; i++) {
				if (hst->copy_log[i].kind == MOCK_HIP_COPY_D2D)
					d2d_copies++;
			}
			CHECK(d2d_copies >= 4); /* 2 layers * (K + V) */
		}

		/* Old KV bytes on both layers survived D2D copy bit-for-bit. */
		StateSnapshot after_grow0;
		CHECK_EQ(be->capture_state_snapshot_slot(0u, 32u, 0u, after_grow0), 0);
		CHECK(after_grow0.payload == snap0.payload);

		/* Newly grown blocks [4..15] are allocatable and writable across both layers. */
		const StateSnapshot snap1 = make_f16_kv_snapshot(cfg, 128u, 73u);
		CHECK_EQ(be->restore_state_snapshot_slot(1u, snap1, 128u, 0u), 0);
		CHECK_EQ(be->kv_pool_stats().used_blocks, 10u); /* 2 (slot 0) + 8 (slot 1) */

		StateSnapshot verify1;
		CHECK_EQ(be->capture_state_snapshot_slot(1u, 128u, 0u, verify1), 0);
		CHECK(verify1.payload == snap1.payload);

		StateSnapshot recheck0;
		CHECK_EQ(be->capture_state_snapshot_slot(0u, 32u, 0u, recheck0), 0);
		CHECK(recheck0.payload == snap0.payload);
	}
	CHECK_EQ(g_mock.active_allocs(), 0);
	CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
	CHECK_EQ(g_mock.host_malloc_count(), g_mock.host_free_count());
	CHECK_EQ(g_mock.free_while_async_pending(), 0);

	std::printf("  [PASS] %s grow 4->16 preserves KV bit-for-bit and expands writable blocks\n",
	            g_mock.is_cuda ? "mock-CUDA" : "mock-HIP");
}

void test_grow_invalidates_graph_cache(const std::string &code_path)
{
	TempFile tf;
	write_qwen3_gqa_gguf(tf);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);

	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);

		KvPoolConfig pcfg{};
		pcfg.max_seq_len = 256u;
		pcfg.max_slots = 2u;
		pcfg.kv_pool_tokens = 64u;
		pcfg.kv_pool_max_tokens = 256u;
		pcfg.kv_type_k = KvCacheType::F16;
		pcfg.kv_type_v = KvCacheType::F16;
		CHECK_EQ(be->alloc_state_paged(pcfg), 0);

		/* Prefill 4 tokens, then run 2 single-token decodes to capture + replay a graph. */
		const int32_t prompt[4] = {1, 2, 3, 4};
		CHECK_EQ(be->embed_tokens(prompt, 4u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u), 0);

		const int32_t tok = 5;
		CHECK_EQ(be->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, cfg.n_layers, 0u, 4u, 1u), 0);
		CHECK_EQ(g_mock.captures(), 1);
		CHECK_EQ(g_mock.graph_instantiates(), 1);
		CHECK_EQ(g_mock.graph_launches(), 1);
		CHECK_EQ(g_mock.live_graph_execs(), 1);
		CHECK_EQ(g_mock.live_graphs(), 0);
		CHECK_EQ(g_mock.illegal_capture_ops(), 0);
		CHECK_EQ(g_mock.graph_bad_destroys(), 0);

		CHECK_EQ(be->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, cfg.n_layers, 0u, 5u, 1u), 0);
		CHECK_EQ(g_mock.captures(), 1);
		CHECK_EQ(g_mock.graph_launches(), 2);
		CHECK_EQ(g_mock.live_graph_execs(), 1);

		/* Growing the KV pool must invalidate and destroy the cached graph executable. */
		CHECK_EQ(be->grow_kv_pool(16u), 0);
		CHECK_EQ(g_mock.live_graph_execs(), 0);
		CHECK_EQ(g_mock.live_graphs(), 0);
		CHECK_EQ(g_mock.graph_bad_destroys(), 0);

		/* Subsequent decode re-captures cleanly against the new pool buffers and replays. */
		CHECK_EQ(be->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, cfg.n_layers, 0u, 6u, 1u), 0);
		CHECK_EQ(g_mock.captures(), 2);
		CHECK_EQ(g_mock.graph_instantiates(), 2);
		CHECK_EQ(g_mock.graph_launches(), 3);
		CHECK_EQ(g_mock.live_graph_execs(), 1);

		CHECK_EQ(be->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, cfg.n_layers, 0u, 7u, 1u), 0);
		CHECK_EQ(g_mock.captures(), 2);
		CHECK_EQ(g_mock.graph_launches(), 4);
		CHECK_EQ(g_mock.illegal_capture_ops(), 0);
		CHECK_EQ(g_mock.graph_bad_destroys(), 0);
	}
	CHECK_EQ(g_mock.live_graphs(), 0);
	CHECK_EQ(g_mock.live_graph_execs(), 0);
	CHECK_EQ(g_mock.graph_bad_destroys(), 0);
	CHECK_EQ(g_mock.active_allocs(), 0);
	CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
	CHECK_EQ(g_mock.free_while_async_pending(), 0);

	std::printf("  [PASS] %s grow_kv_pool() invalidates graph_cache_ and recaptures cleanly\n",
	            g_mock.is_cuda ? "mock-CUDA" : "mock-HIP");
}

void test_grow_partial_enomem_rollback(const std::string &code_path)
{
	if (g_mock.is_cuda) {
		std::printf("  [SKIP] mock-CUDA partial -ENOMEM fault injection (no "
		            "fail_malloc_after hook)\n");
		return;
	}

	TempFile tf;
	write_qwen3_gqa_gguf(tf);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);

	/*
	 * Inject hipMalloc OOM at every allocation index across a 2-layer grow:
	 *   0: layer 0 new_k fails
	 *   1: layer 0 new_v fails (partial new_k on layer 0 freed)
	 *   2: layer 1 new_k fails (after layer 0 swapped -> graph invalidated)
	 *   3: layer 1 new_v fails (after layer 0 swapped and layer 1 new_k allocated -> partial new_k freed)
	 */
	for (int fail_idx = 0; fail_idx < 4; fail_idx++) {
		g_mock.reset();
		{
			auto be = g_mock.create_backend(code_path);
			CHECK(be != nullptr);
			CHECK_EQ(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);

			KvPoolConfig pcfg{};
			pcfg.max_seq_len = 256u;
			pcfg.max_slots = 2u;
			pcfg.kv_pool_tokens = 64u;      /* 4 blocks */
			pcfg.kv_pool_max_tokens = 256u; /* 16 blocks */
			pcfg.kv_type_k = KvCacheType::F16;
			pcfg.kv_type_v = KvCacheType::F16;
			CHECK_EQ(be->alloc_state_paged(pcfg), 0);

			const StateSnapshot orig_snap = make_f16_kv_snapshot(cfg, 32u, 91u);
			CHECK_EQ(be->restore_state_snapshot_slot(0u, orig_snap, 32u, 0u), 0);

			/* Capture a decode graph at pos 32 so we can verify invalidation when layer 0 swaps. */
			const int32_t tok = 7;
			CHECK_EQ(be->embed_tokens(&tok, 1u), 0);
			CHECK_EQ(be->run_layer_range_slot(0u, cfg.n_layers, 0u, 32u, 1u), 0);
			CHECK_EQ(g_mock.captures(), 1);
			CHECK_EQ(g_mock.live_graph_execs(), 1);

			const int allocs_before = g_mock.active_allocs();
			g_mock.hst()->fail_malloc_after = fail_idx;
			CHECK_EQ(be->grow_kv_pool(16u), -ENOMEM);
			g_mock.hst()->fail_malloc_after = -1;

			/* Net active device allocations match: layer 0 swapped (+2 - 2 = 0), partial allocs freed. */
			CHECK_EQ(g_mock.active_allocs(), allocs_before);

			const KvPoolStats st = be->kv_pool_stats();
			CHECK_EQ(st.total_blocks, 4u);
			CHECK_EQ(st.max_blocks, 4u);
			CHECK_EQ(st.grow_count, 0u);
			CHECK_EQ(be->grow_kv_pool(16u), -EINVAL);

			if (fail_idx >= 2) {
				CHECK_EQ(g_mock.live_graph_execs(), 0);
				CHECK_EQ(g_mock.graph_bad_destroys(), 0);
			}

			/* Existing KV data on both layers remains bit-exact after partial OOM. */
			StateSnapshot after_oom;
			CHECK_EQ(be->capture_state_snapshot_slot(0u, 32u, 0u, after_oom), 0);
			CHECK(after_oom.payload == orig_snap.payload);
		}
		CHECK_EQ(g_mock.live_graphs(), 0);
		CHECK_EQ(g_mock.live_graph_execs(), 0);
		CHECK_EQ(g_mock.graph_bad_destroys(), 0);
		CHECK_EQ(g_mock.active_allocs(), 0);
		CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
		CHECK_EQ(g_mock.host_malloc_count(), g_mock.host_free_count());
		CHECK_EQ(g_mock.free_while_async_pending(), 0);
	}

	std::printf("  [PASS] mock-HIP partial -ENOMEM across layers 0..1 clamps max_blocks and "
	            "preserves KV\n");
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
		if (!g_mock.hip_reset_state) {
			std::fprintf(stderr, "mock HIP dylib missing mock_hip_reset_state\n");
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
	std::printf("=== test_engine_kv_grow_hip (%s) ===\n",
	            g_mock.is_cuda ? "mock-CUDA" : "mock-HIP");
	test_grow_preserves_kv_and_expands_capacity(elf_path);
	test_grow_invalidates_graph_cache(elf_path);
	test_grow_partial_enomem_rollback(elf_path);
	if (g_failures == fail_before) {
		std::printf("=== ALL test_engine_kv_grow_hip (%s) PASSED ===\n",
		            g_mock.is_cuda ? "mock-CUDA" : "mock-HIP");
	}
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
