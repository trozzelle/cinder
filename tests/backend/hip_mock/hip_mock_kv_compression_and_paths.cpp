#include "backend/hip_mock/hip_mock_glm5_helpers.h"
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

std::string join_paths(const std::vector<std::string> &v)
{
	std::string out;
	for (const auto &p : v) {
		out += p;
		out += '\n';
	}
	return out;
}

/* Every candidate must be rooted at the executable directory (no working-directory probes) and must
 * stay inside the layout's root after lexical normalization (no escape to a sibling such as /tmp/lib). */
bool candidates_confined(const std::vector<std::string> &cands, const std::string &exe_dir,
                         const std::string &confine_root)
{
	for (const auto &c : cands) {
		if (c.compare(0, exe_dir.size() + 1u, exe_dir + "/") != 0)
			return false;
		const std::string norm = std::filesystem::path(c).lexically_normal().string();
		if (norm.compare(0, confine_root.size(), confine_root) != 0)
			return false;
	}
	return true;
}

void test_artifact_path_layouts()
{
	using engine::ExeLayout;
	const std::string kInstalled = "/opt/homebrew/Cellar/cinder/0.1.0/libexec/libexec/cinder";
	const std::string kBuild = "/tmp/myrepo/build";
	const std::string kAsan = "/tmp/myrepo/build/asan";
	const std::string kOther = "/custom/dir";

	CHECK(engine::classify_exe_dir(kInstalled) == ExeLayout::Installed);
	CHECK(engine::classify_exe_dir(kBuild) == ExeLayout::InTreeBuild);
	CHECK(engine::classify_exe_dir(kAsan) == ExeLayout::InTreeBuildSubdir);
	CHECK(engine::classify_exe_dir(kOther) == ExeLayout::Other);
	CHECK(engine::classify_exe_dir(kInstalled + "/") == ExeLayout::Installed);
	CHECK(engine::classify_exe_dir(kBuild + "///") == ExeLayout::InTreeBuild);
	CHECK(engine::classify_exe_dir(kAsan + "/") == ExeLayout::InTreeBuildSubdir);
	CHECK_EQ_STR(join_paths(engine::hip_lib_candidates(kBuild + "/")),
	             join_paths(engine::hip_lib_candidates(kBuild)));
	CHECK_EQ_STR(
		join_paths(engine::metallib_candidates(kInstalled + "/", "metal_ops.metallib")),
		join_paths(engine::metallib_candidates(kInstalled, "metal_ops.metallib")));
	CHECK(engine::classify_exe_dir("/tmp/myrepo/build/asan/deeper") == ExeLayout::Other);
	CHECK(engine::classify_exe_dir("/tmp/myrepo/rebuild") == ExeLayout::Other);
	CHECK_EQ_STR(join_paths(engine::hip_lib_candidates(kInstalled)),
	             kInstalled + "/../../lib/libamdhip64.dylib\n");
	CHECK_EQ_STR(join_paths(engine::hip_lib_candidates(kBuild)),
	             kBuild + "/libamdhip64.dylib\n");
	CHECK_EQ_STR(join_paths(engine::hip_lib_candidates(kAsan)),
	             kAsan + "/../libamdhip64.dylib\n");
	CHECK_EQ_STR(join_paths(engine::hip_lib_candidates(kOther)),
	             kOther + "/libamdhip64.dylib\n" + kOther + "/../lib/libamdhip64.dylib\n");

	/* External macrdna SDK prefix and libamdhip64.dylib candidate ordering */
	CHECK_EQ_STR(
		join_paths(engine::macrdna_prefix_candidates("/custom/macrdna/", "/Users/tester/")),
		"/custom/macrdna\n"
		"/Users/tester/.local/macrdna\n"
		"/opt/macrdna\n"
		"/opt/homebrew/opt/macrdna/libexec\n"
		"/usr/local/opt/macrdna/libexec\n");
	CHECK_EQ_STR(join_paths(engine::macrdna_prefix_candidates("", "/Users/tester")),
	             "/Users/tester/.local/macrdna\n"
	             "/opt/macrdna\n"
	             "/opt/homebrew/opt/macrdna/libexec\n"
	             "/usr/local/opt/macrdna/libexec\n");
	CHECK_EQ_STR(join_paths(engine::macrdna_prefix_candidates("/opt/macrdna", "")),
	             "/opt/macrdna\n"
	             "/opt/homebrew/opt/macrdna/libexec\n"
	             "/usr/local/opt/macrdna/libexec\n");
	CHECK_EQ_STR(join_paths(engine::macrdna_hip_lib_candidates("/custom/macrdna", "")),
	             "/custom/macrdna/lib/libamdhip64.dylib\n"
	             "/opt/macrdna/lib/libamdhip64.dylib\n"
	             "/opt/homebrew/opt/macrdna/libexec/lib/libamdhip64.dylib\n"
	             "/usr/local/opt/macrdna/libexec/lib/libamdhip64.dylib\n");

	/* Environment override precedence: CINDER_HIP_LIB > MACRDNA_HIP_LIB */
	{
		const char *prev_cinder = std::getenv("CINDER_HIP_LIB");
		const char *prev_macrdna = std::getenv("MACRDNA_HIP_LIB");
		const std::string saved_cinder = prev_cinder ? prev_cinder : "";
		const std::string saved_macrdna = prev_macrdna ? prev_macrdna : "";
		const bool had_cinder = (prev_cinder != nullptr);
		const bool had_macrdna = (prev_macrdna != nullptr);

		::unsetenv("CINDER_HIP_LIB");
		::unsetenv("MACRDNA_HIP_LIB");
		CHECK_EQ_STR(engine::resolve_env_hip_lib(), "");
		::setenv("MACRDNA_HIP_LIB", "/opt/macrdna/lib/libamdhip64.dylib", 1);
		CHECK_EQ_STR(engine::resolve_env_hip_lib(), "/opt/macrdna/lib/libamdhip64.dylib");
		::setenv("CINDER_HIP_LIB", "/custom/libamdhip64.dylib", 1);
		CHECK_EQ_STR(engine::resolve_env_hip_lib(), "/custom/libamdhip64.dylib");

		if (had_cinder)
			::setenv("CINDER_HIP_LIB", saved_cinder.c_str(), 1);
		else
			::unsetenv("CINDER_HIP_LIB");
		if (had_macrdna)
			::setenv("MACRDNA_HIP_LIB", saved_macrdna.c_str(), 1);
		else
			::unsetenv("MACRDNA_HIP_LIB");
	}
	CHECK_EQ_STR(join_paths(engine::hsaco_candidates(kInstalled)),
	             kInstalled + "/../../share/cinder/r9700_ops.hsaco\n");
	CHECK_EQ_STR(join_paths(engine::hsaco_candidates(kBuild)),
	             kBuild + "/engine/r9700_ops.hsaco\n" + kBuild + "/r9700_ops.hsaco\n");
	CHECK_EQ_STR(join_paths(engine::hsaco_candidates(kAsan)),
	             kAsan + "/../engine/r9700_ops.hsaco\n");
	CHECK_EQ_STR(join_paths(engine::hsaco_candidates(kOther)),
	             kOther + "/r9700_ops.hsaco\n" + kOther + "/../share/cinder/r9700_ops.hsaco\n" +
	                     kOther + "/engine/r9700_ops.hsaco\n");

	for (const char *name : {"metal_ops.metallib", "metal4_ops.metallib"}) {
		const std::string n = name;
		CHECK_EQ_STR(join_paths(engine::metallib_candidates(kInstalled, name)),
		             kInstalled + "/../../share/cinder/" + n + "\n");
		CHECK_EQ_STR(join_paths(engine::metallib_candidates(kBuild, name)),
		             kBuild + "/engine/" + n + "\n" + kBuild + "/" + n + "\n");
		CHECK_EQ_STR(join_paths(engine::metallib_candidates(kAsan, name)),
		             kAsan + "/../engine/" + n + "\n");
		CHECK_EQ_STR(join_paths(engine::metallib_candidates(kOther, name)),
		             kOther + "/" + n + "\n" + kOther + "/../share/cinder/" + n + "\n" +
		                     kOther + "/engine/" + n + "\n");
	}

	/* No candidate probes the working directory or escapes its layout root (e.g. build/../../lib -> /tmp/lib). */
	struct Case {
		const std::string *dir;
		std::string root;
	};
	const Case cases[] = {
		{&kInstalled, "/opt/homebrew/Cellar/cinder/0.1.0/"},
		{&kBuild, "/tmp/myrepo/"},
		{&kAsan, "/tmp/myrepo/"},
		{&kOther, "/custom/"},
	};
	for (const Case &c : cases) {
		CHECK(candidates_confined(engine::hip_lib_candidates(*c.dir), *c.dir, c.root));
		CHECK(candidates_confined(engine::hsaco_candidates(*c.dir), *c.dir, c.root));
		CHECK(candidates_confined(engine::metallib_candidates(*c.dir, "metal_ops.metallib"),
		                          *c.dir, c.root));
		CHECK(candidates_confined(
			engine::metallib_candidates(*c.dir, "metal4_ops.metallib"), *c.dir,
			c.root));
	}
	for (const auto &p : engine::hip_lib_candidates(kBuild))
		CHECK(std::filesystem::path(p).lexically_normal().string().compare(
			      0, 8u, "/tmp/lib") != 0);
	for (const auto &p : engine::hip_lib_candidates(kAsan))
		CHECK(std::filesystem::path(p).lexically_normal().string().compare(
			      0, 8u, "/tmp/lib") != 0);

	CHECK(engine::hip_lib_candidates("").empty());
	CHECK(engine::hsaco_candidates("").empty());
	CHECK(engine::metallib_candidates("", "metal_ops.metallib").empty());
	CHECK(engine::metallib_candidates(kBuild, "").empty());
}

/*
 * A weight plane above 128 MiB reaches the device in synchronized chunks of at most 128 MiB: one device
 * allocation, consecutive source / destination offsets, every chunk synchronized before the next is queued, and
 * a failing chunk drains the stream and leaks nothing.
 */
struct BigUploadState {
	const uint8_t *host = nullptr;
	size_t bytes = 0u;
	void *dev = nullptr;
	int rc = 1;
	int log_first = 0; /* [log_first, log_last): the copy log entries of the upload */
	int log_last = 0;
	int copies_before = 0; /* hipMemcpyAsync calls issued before the upload */
	int mallocs = 0;       /* device allocations made by the upload */
	int syncs = 0;         /* event synchronizations inside the upload */
	int pending = -1;     /* asynchronous operations still in flight when the upload returned */
	int live_before = -1; /* device allocations alive before the upload ... */
	int live_after = -1;  /* ... and the moment it returned, before any backend teardown */
};

mock_hip_state *g_big_upload_mock_state = nullptr;

HipQuantOps big_upload_ops()
{
	HipQuantOps ops{};
	ops.format = static_cast<WeightFormat>(98u);
	ops.name = "big_upload_handler";
	ops.load_functions = [](void *state, void *, HipQuantGetFn,
	                        const HipQuantDeviceOps *dev_ops) -> int {
		auto *u = static_cast<BigUploadState *>(state);
		if (!dev_ops || !dev_ops->alloc_upload)
			return -EINVAL;
		const mock_hip_state *s = g_big_upload_mock_state;
		u->log_first = s->copy_log_count;
		u->copies_before = s->memcpy_count;
		const int mallocs = s->malloc_count;
		const int syncs = s->event_sync_count;
		u->live_before = s->active_allocs;
		u->rc = dev_ops->alloc_upload(dev_ops->ctx, u->host, u->bytes, u->dev);
		u->log_last = s->copy_log_count;
		u->pending = s->pending_async_ops;
		u->live_after = s->active_allocs;
		u->mallocs = s->malloc_count - mallocs;
		u->syncs = s->event_sync_count - syncs;
		return u->rc;
	};
	ops.reset = [](void *state, const HipQuantDeviceOps *dev_ops) {
		auto *u = static_cast<BigUploadState *>(state);
		if (u->dev && dev_ops && dev_ops->free_dev)
			dev_ops->free_dev(dev_ops->ctx, u->dev);
		u->dev = nullptr;
	};
	ops.validate_bundle = [](const WeightBundle &, uint32_t, uint32_t, bool) -> int {
		return 0;
	};
	ops.launch_embed = [](const void *, const HipQuantLaunchCtx &, const HipWeight &, void *,
	                      void *, uint32_t, uint32_t, int32_t) -> int { return 0; };
	ops.launch_matmul = [](const void *, const HipQuantLaunchCtx &, void *, uint32_t,
	                       const HipWeight &, void *, void *) -> int { return 0; };
	ops.launch_moe_gate_up = [](const void *, const HipQuantLaunchCtx &, void *,
	                            const HipExpertWeight &, const HipExpertWeight &, bool, void *,
	                            void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
	                            uint32_t) -> int { return 0; };
	ops.launch_moe_down = [](const void *, const HipQuantLaunchCtx &, void *,
	                         const HipExpertWeight &, void *, void *, void *, uint32_t,
	                         uint32_t, uint32_t, uint32_t, uint32_t,
	                         uint32_t) -> int { return 0; };
	return ops;
}

void test_hip_chunked_h2d_upload(const std::string &mock_lib_path, const std::string &hsaco_path,
                                 mock_hip_state *(*get_state)(), void (*reset_state)())
{
	constexpr size_t kChunk = 128u * 1024u * 1024u;
	constexpr size_t kBigPlane =
		kChunk + kChunk / 2u + 4097u; /* 192 MiB + 4097 B: two chunks, the second short */
	g_big_upload_mock_state = get_state();
	/* Never read: with copy_skip_h2d_data the mock logs host-to-device copies without moving bytes, so no
	 * page of this buffer or of the mock's device allocation is ever touched. */
	std::unique_ptr<uint8_t[]> host(new uint8_t[kBigPlane]);

	struct Case {
		size_t bytes;
		size_t chunks;
	};
	const Case cases[] = {
		{64u, 1u},                       /* a small tensor is one copy */
		{kChunk - 1u, 1u}, {kChunk, 1u}, /* exactly one full chunk */
		{kChunk + 1u, 2u},               /* one byte more: a second, one-byte chunk */
		{kBigPlane, 2u},
	};
	int copies_before_upload = -1;
	for (const Case &c : cases) {
		reset_state();
		get_state()->copy_skip_h2d_data = 1;
		BigUploadState u;
		u.host = host.get();
		u.bytes = c.bytes;
		HipQuantOps ops = big_upload_ops();
		{
			auto be = create_hip_backend(mock_lib_path, hsaco_path, &ops, &u);
			CHECK(be != nullptr);
			CHECK_EQ(u.rc, 0);
			CHECK(u.dev != nullptr);
			CHECK_EQ(u.mallocs, 1); /* one device allocation holds the whole plane */
			CHECK_EQ(u.log_last - u.log_first, static_cast<int>(c.chunks));
			CHECK_EQ(
				u.syncs,
				static_cast<int>(
					c.chunks)); /* every chunk is synchronized before the next */
			size_t copied = 0u;
			for (size_t k = 0u; k < c.chunks; k++) {
				const mock_hip_copy_record &r =
					get_state()->copy_log[u.log_first + static_cast<int>(k)];
				const size_t want = std::min(kChunk, c.bytes - k * kChunk);
				CHECK_EQ(r.kind, MOCK_HIP_COPY_H2D);
				CHECK(r.dst ==
				      static_cast<uint8_t *>(u.dev) +
				              k * kChunk); /* consecutive destination offsets */
				CHECK(r.src == host.get() + k * kChunk);
				CHECK_EQ(r.bytes, want);
				CHECK(r.bytes <= kChunk);
				copied += r.bytes;
			}
			CHECK_EQ(copied, c.bytes); /* nothing lost, nothing copied twice */
			CHECK_EQ(u.pending, 0);    /* the host source is releasable on return */
			copies_before_upload = u.copies_before;
		}
		CHECK_EQ(get_state()->active_allocs, 0);
		CHECK_EQ(get_state()->free_while_async_pending, 0);
	}

	/* A failing chunk fails the upload and the backend, drains the stream before any buffer is freed and leaks
	 * nothing: the first and the last chunk of the two-chunk plane in turn. */
	CHECK(copies_before_upload >= 0);
	for (int fail_chunk = 0; fail_chunk < 2; fail_chunk++) {
		reset_state();
		mock_hip_state *st = get_state();
		st->copy_skip_h2d_data = 1;
		st->fail_memcpy_after = copies_before_upload + fail_chunk;
		BigUploadState u;
		u.host = host.get();
		u.bytes = kBigPlane;
		HipQuantOps ops = big_upload_ops();
		CHECK(create_hip_backend(mock_lib_path, hsaco_path, &ops, &u) == nullptr);
		CHECK_EQ(u.rc, -EIO);
		CHECK(u.dev == nullptr);
		CHECK_EQ(u.mallocs, 1);
		CHECK_EQ(
			u.live_after,
			u.live_before); /* the failed plane is freed on return, not at backend teardown */
		CHECK_EQ(u.log_last - u.log_first,
		         fail_chunk); /* the chunks before the failing one went through */
		CHECK_EQ(st->active_allocs, 0);
		CHECK_EQ(st->free_while_async_pending, 0);
		CHECK_EQ(st->pending_async_ops, 0);
	}
	std::printf("  [PASS] HipBackend weight planes upload in <= 128 MiB synchronized chunks\n");
}

void test_hip_kv_recurrent_compression(const std::string &mock_lib_path,
                                       const std::string &hsaco_path,
                                       mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	auto set_sig = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	CHECK(set_sig != nullptr);
	CHECK(set_sig("gqa_splitk_reduce", "ppppuuuuuupu") == 0);
	CHECK(set_sig("mla_decode_splitk_p2", "pppuuuuu") == 0);
	CHECK(set_sig("mla_decode_sparse_splitk_p2", "pppuuuuu") == 0);
	CHECK(set_sig("deltanet_chunk_state_out_k64", "pppppppuuuuu") == 0);
	CHECK(set_sig("deltanet_recurrence_norm", "ppppppppppuuuuuuufuuuuuu") == 0);
	CHECK(set_sig("deltanet_recurrence_norm_batched", "ppppppppppuuuuuuufuuu") == 0);
	CHECK(set_sig("kda_decode_step", "pppppppppuuuuuuuuffu") == 0);
	CHECK(set_sig("kda_chunk_wy_state", "ppppppppuuuuuu") == 0);

	/* 1. Non-32-aligned head_dim (48): BF16 & F8_E4M3 accepted, TQ4 & TQ3 rejected with -EINVAL */
	{
		TempFile tf48;
		write_minimal_qwen3_gguf(tf48, 48u);
		GgufFile g48;
		ModelConfig c48;
		CHECK(g48.open(tf48.path) == 0);
		CHECK(g48.parse_model_config(c48) == 0);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(g48, c48, 0u, c48.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, KvCacheType::TQ4,
		                                          KvCacheType::F16}) == -EINVAL);
		CHECK(hip->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, KvCacheType::F16,
		                                          KvCacheType::TQ3}) == -EINVAL);
		for (KvCacheType kt : {KvCacheType::BF16, KvCacheType::F8_E4M3}) {
			CHECK(hip->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, kt, kt}) == 0);
			const size_t exp_bytes = 6u * c48.n_kv_heads * 2u * kv_row_bytes(kt, 48u);
			CHECK(hip->layer_state_bytes(0u, 6u) == exp_bytes);
		}
	}
	CHECK(get_state()->active_allocs == 0);

	/* 2. All 7 KV types + rotated TQ4/TQ3 Split-K reduce kv_type_v argument on Qwen3 (hd=64) */
	{
		TempFile tf64;
		write_minimal_qwen3_gguf(tf64, 64u);
		GgufFile g64;
		ModelConfig c64;
		CHECK(g64.open(tf64.path) == 0);
		CHECK(g64.parse_model_config(c64) == 0);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(g64, c64, 0u, c64.n_layers, true, true) == 0);
		const KvCacheType all7[7] = {
			KvCacheType::F16,  KvCacheType::Q8_0,    KvCacheType::Q4_0,
			KvCacheType::BF16, KvCacheType::F8_E4M3, KvCacheType::TQ4,
			KvCacheType::TQ3,
		};
		for (KvCacheType kt : all7) {
			CHECK(hip->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, kt, kt}) == 0);
			const KvPoolStats ks = hip->kv_pool_stats();
			CHECK(ks.kv_type_k == kt && ks.kv_type_v == kt);
			CHECK(hip->layer_state_bytes(0u, 8u) ==
			      8u * c64.n_kv_heads * 2u * kv_row_bytes(kt, 64u));
		}
		CHECK(hip->alloc_state_paged(KvPoolConfig{768u, 1u, 768u, KvCacheType::TQ4,
		                                          KvCacheType::TQ3}) == 0);
		const int32_t tok = 1;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		mock_hip_state *st = get_state();
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, c64.n_layers, 0u, 520u, 1u) == 0);
		const mock_hip_launch_record *red = mla_find(st, "gqa_splitk_reduce");
		CHECK(red != nullptr);
		CHECK_EQ(red->n_args, 12);
		CHECK_EQ(red->args[9], static_cast<unsigned>(KvCacheType::TQ3));
	}
	CHECK(get_state()->active_allocs == 0);

	/* 3. MLA with BF16 / F8_E4M3 / TQ4 / TQ3 verifies mla_decode_splitk_p2 kv_type arg */
	{
		MlaGgufSpec bad_spec;
		TempFile tf_bad;
		write_minimal_deepseek2_gguf(tf_bad, bad_spec);
		GgufFile g_bad;
		ModelConfig c_bad;
		CHECK(g_bad.open(tf_bad.path) == 0);
		CHECK(g_bad.parse_model_config(c_bad) == 0);
		reset_state();
		{
			auto hip_bad = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip_bad != nullptr);
			CHECK(hip_bad->load_model(g_bad, c_bad, 0u, c_bad.n_layers, true, true) ==
			      0);
			CHECK(hip_bad->alloc_state_paged(KvPoolConfig{
				      64u, 2u, 64u, KvCacheType::TQ4, KvCacheType::TQ4}) ==
			      -ENOTSUP);
			CHECK(hip_bad->alloc_state_paged(KvPoolConfig{
				      64u, 2u, 64u, KvCacheType::TQ3, KvCacheType::TQ3}) ==
			      -ENOTSUP);
		}

		MlaGgufSpec spec;
		spec.kvl = 64u;
		spec.rope = 32u;
		TempFile tf;
		write_minimal_deepseek2_gguf(tf, spec);
		GgufFile g;
		ModelConfig c;
		CHECK(g.open(tf.path) == 0);
		CHECK(g.parse_model_config(c) == 0);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
		for (KvCacheType kt : {KvCacheType::BF16, KvCacheType::F8_E4M3, KvCacheType::TQ4,
		                       KvCacheType::TQ3}) {
			CHECK(hip->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, kt, kt}) == 0);
			const int32_t tok = 1;
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			mock_hip_state *st = get_state();
			st->launch_log_count = 0;
			CHECK(hip->run_layer_range(0u, c.n_layers, 16u, 1u) == 0);
			const mock_hip_launch_record *p2 = mla_find(st, "mla_decode_splitk_p2");
			CHECK(p2 != nullptr);
			CHECK_EQ(p2->n_args, 8);
			CHECK_EQ(p2->args[7], static_cast<unsigned>(kt));
		}
	}
	CHECK(get_state()->active_allocs == 0);

	/* 4. Live BF16 + Cached Q8_0 GDN state & TQ4/TQ3 KV: state_is_bf16=1 args + compressed snapshot round-trip */
	{
		TempFile tf;
		write_minimal_qwen35_gguf(tf, 64u, 64u, 32u);
		GgufFile g;
		ModelConfig c;
		CHECK(g.open(tf.path) == 0);
		CHECK(g.parse_model_config(c) == 0);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
		mock_hip_state *st = get_state();

		const KvPoolConfig bf16_cfg{
			128u,
			2u,
			256u,
			KvCacheType::TQ4,
			KvCacheType::TQ3,
			RecurrentStateFormat::Bf16,
			RecurrentStateFormat::Q8_0,
		};
		CHECK(hip->alloc_state_paged(bf16_cfg) == 0);
		/* Invalid live recurrent state format rejected with -EINVAL */
		KvPoolConfig bad_live = bf16_cfg;
		bad_live.live_state_format = RecurrentStateFormat::Q8_0;
		CHECK(hip->alloc_state_paged(bad_live) == -EINVAL);
		CHECK(hip->alloc_state_paged(bf16_cfg) == 0);

		/* Chunked prefill (32 tokens) -> deltanet_chunk_state_out_k64 state_is_bf16=1 */
		const std::vector<int32_t> tok32(32u, 2);
		CHECK(hip->embed_tokens(tok32.data(), 32u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, c.n_layers, 0u, 0u, 32u) == 0);
		const mock_hip_launch_record *cs = mla_find(st, "deltanet_chunk_state_out_k64");
		CHECK(cs != nullptr);
		CHECK_EQ(cs->n_args, 12);
		CHECK_EQ(cs->args[11], 1u);

		/* Single-token decode -> deltanet_recurrence_norm state_is_bf16=1 */
		const int32_t one = 3;
		CHECK(hip->embed_tokens(&one, 1u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, c.n_layers, 0u, 32u, 1u) == 0);
		const mock_hip_launch_record *rn = mla_find(st, "deltanet_recurrence_norm");
		CHECK(rn != nullptr);
		CHECK_EQ(rn->n_args, 24);
		CHECK_EQ(rn->args[23], 1u);

		/* Batched decode -> deltanet_recurrence_norm_batched state_is_bf16=1 */
		const BatchItem items[2] = {{0u, 33u}, {1u, 0u}};
		const int32_t btoks[2] = {4, 5};
		CHECK(hip->reserve_batch_kv_blocks(items, 2u) == 0);
		CHECK(hip->embed_tokens(btoks, 2u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_batched(0u, c.n_layers, items, 2u) == 0);
		const mock_hip_launch_record *rb = mla_find(st, "deltanet_recurrence_norm_batched");
		CHECK(rb != nullptr);
		CHECK_EQ(rb->n_args, 21);
		CHECK_EQ(rb->args[20], 1u);

		/* Snapshot capture/restore with Q8_0 cached recurrent state & TQ4/TQ3 KV */
		StateSnapshot snap;
		CHECK(hip->capture_state_snapshot_slot(0u, 34u, 0u, snap) == 0);
		StateSnapshotHeader hdr{};
		StateSnapshotHeaderV3Ext ext{};
		CHECK(snap.payload.size() >= sizeof(hdr) + sizeof(ext));
		std::memcpy(&hdr, snap.payload.data(), sizeof(hdr));
		std::memcpy(&ext, snap.payload.data() + sizeof(hdr), sizeof(ext));
		CHECK(hdr.magic == kSnapMagicHip && hdr.version == 3u);
		CHECK(ext.state_format == static_cast<uint32_t>(RecurrentStateFormat::Q8_0) &&
		      ext.reserved == 0u);
		CHECK(hdr.kv_type_k == static_cast<uint32_t>(KvCacheType::TQ4));
		CHECK(hdr.kv_type_v == static_cast<uint32_t>(KvCacheType::TQ3));
		CHECK(hip->restore_state_snapshot_slot(1u, snap, 34u, 0u) == 0);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 5. Live BF16 KDA + F8_E4M3 MLA in GLM5: kda_chunk_wy_state, kda_decode_step, mla_decode_sparse_splitk_p2 */
	{
		const Glm5HipSpec spec;
		TempDir td("glm5_kvrec");
		CHECK(!td.path.empty());
		write_glm5_hip_checkpoint(td.path, spec);
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig cfg;
		CHECK(store->parse_model_config(cfg, &err) == 0);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{
			      128u,
			      2u,
			      256u,
			      KvCacheType::F8_E4M3,
			      KvCacheType::F8_E4M3,
			      RecurrentStateFormat::Bf16,
			      RecurrentStateFormat::Bf16,
		      }) == 0);
		mock_hip_state *st = get_state();
		std::vector<int32_t> tok80(80u, 1);
		CHECK(hip->embed_tokens(tok80.data(), 80u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 80u) == 0);
		const mock_hip_launch_record *ks = mla_find(st, "kda_chunk_wy_state");
		CHECK(ks != nullptr && ks->n_args == 14 && ks->args[13] == 1u);
		const int32_t one = 2;
		CHECK(hip->embed_tokens(&one, 1u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 80u, 1u) == 0);
		const mock_hip_launch_record *kd = mla_find(st, "kda_decode_step");
		CHECK(kd != nullptr && kd->n_args == 20 && kd->args[19] == 1u);
		const mock_hip_launch_record *sp2 = mla_find(st, "mla_decode_sparse_splitk_p2");
		CHECK(sp2 != nullptr && sp2->n_args == 8 &&
		      sp2->args[7] == static_cast<unsigned>(KvCacheType::F8_E4M3));
	}
	CHECK(get_state()->active_allocs == 0);
	dlclose(mock);
	std::printf("  [PASS] Tier 1D KV (7 formats) & live BF16 GDN/KDA recurrent state "
	            "launch/snapshot checks\n");
}

} /* namespace cinder::hip_mock_test */
