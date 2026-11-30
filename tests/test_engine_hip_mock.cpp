/*
 * Cinder Stage 2b.1: tests/test_engine_hip_mock.cpp
 *
 * Offline unit & ASan/UBSan tests for HipBackend using build/test_mock_hip.dylib:
 *   1. Missing library path & missing-symbol dylib error paths
 *   2. hipInit / hipGetDeviceCount(0) / hipSetDevice failure handling
 *   3. HSACO header validation (rejects garbage/short files before hipModuleLoadData,
 *      accepts both ELF and __CLANG_OFFLOAD_BUNDLE__ headers)
 *   4. Missing HSACO kernel symbol rollback
 *   5. alloc_state() mid-way OOM drains in-flight hipMemsetAsync BEFORE hipFree()
 *   6. stream_dirty_ elides redundant back-to-back hipEventRecord/Synchronize calls
 *   7. Full mock forward + zero-copy shared transfer + zero-leak VRAM teardown
 */
#include "backend.h"
#include "cinder_metal.h"
#include "cinder_metal_hip.h"
#include "gguf.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace {

struct MockHipState {
	int fail_init;
	int device_count;
	int fail_set_device;
	int fail_get_fn_index;
	int fail_malloc_after;
	int fail_memcpy_after;
	int malloc_count;
	int free_count;
	int active_allocs;
	int host_malloc_count;
	int host_free_count;
	int memcpy_count;
	int memset_count;
	int launch_count;
	int event_record_count;
	int event_sync_count;
	int module_load_count;
	int module_unload_count;
	int pending_async_ops;
	int free_while_async_pending;
	int get_fn_calls;
};

int g_failures = 0;

#define CHECK(cond)                                                                          \
	do {                                                                                 \
		if (!(cond)) {                                                               \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
			g_failures++;                                                        \
			return;                                                              \
		}                                                                            \
	} while (0)

struct TempFile {
	std::string path;
	TempFile()
	{
		char tmpl[] = "/tmp/cinder_hip_mock_XXXXXX";
		int fd = ::mkstemp(tmpl);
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
		int fd = ::open(path.c_str(), O_WRONLY | O_TRUNC);
		if (fd < 0)
			return false;
		size_t off = 0;
		while (off < n) {
			ssize_t w = ::write(fd, static_cast<const uint8_t *>(data) + off, n - off);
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

/* Minimal valid 2-layer Qwen3 GGUF builder for HipBackend load/alloc/dispatch tests */
void write_minimal_qwen3_gguf(const TempFile &tf)
{
	std::vector<uint8_t> out;
	auto push_pod = [&](auto v) {
		uint8_t b[sizeof(v)];
		std::memcpy(b, &v, sizeof(v));
		out.insert(out.end(), b, b + sizeof(v));
	};
	auto push_str = [&](const std::string &s) {
		push_pod(static_cast<uint64_t>(s.size()));
		out.insert(out.end(), s.begin(), s.end());
	};
	auto add_kv_str = [&](const std::string &k, const std::string &v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::String));
		push_str(v);
	};
	auto add_kv_u32 = [&](const std::string &k, uint32_t v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::Uint32));
		push_pod(v);
	};

	const uint32_t d = 32, d_ff = 64, nh = 2, nkv = 2, hd = 16, vocab = 16, n_layers = 2;

	struct TSpec {
		std::string name;
		std::vector<uint64_t> dims;
		size_t nbytes;
	};
	std::vector<TSpec> tensors;
	auto add_t = [&](const std::string &name, std::vector<uint64_t> dims) {
		size_t n = 1;
		for (uint64_t v : dims) n *= static_cast<size_t>(v);
		tensors.push_back(TSpec{name, std::move(dims), n * sizeof(float)});
	};
	add_t("token_embd.weight", {d, vocab});
	add_t("output_norm.weight", {d});
	for (uint32_t l = 0; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		add_t(p + "attn_norm.weight", {d});
		add_t(p + "ffn_norm.weight", {d});
		add_t(p + "attn_q.weight", {d, nh * hd});
		add_t(p + "attn_k.weight", {d, nkv * hd});
		add_t(p + "attn_v.weight", {d, nkv * hd});
		add_t(p + "attn_output.weight", {nh * hd, d});
		add_t(p + "ffn_gate.weight", {d, d_ff});
		add_t(p + "ffn_up.weight", {d, d_ff});
		add_t(p + "ffn_down.weight", {d_ff, d});
	}

	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(7u));

	add_kv_str("general.architecture", "qwen3");
	add_kv_u32("qwen3.block_count", n_layers);
	add_kv_u32("qwen3.embedding_length", d);
	add_kv_u32("qwen3.feed_forward_length", d_ff);
	add_kv_u32("qwen3.attention.head_count", nh);
	add_kv_u32("qwen3.attention.head_count_kv", nkv);
	add_kv_u32("qwen3.attention.key_length", hd);

	size_t rel = 0;
	for (const auto &t : tensors) {
		push_str(t.name);
		push_pod(static_cast<uint32_t>(t.dims.size()));
		for (uint64_t dim : t.dims) push_pod(dim);
		push_pod(static_cast<uint32_t>(GgmlType::F32));
		push_pod(static_cast<uint64_t>(rel));
		rel = (rel + t.nbytes + 31u) & ~size_t{31u};
	}
	while ((out.size() % 32u) != 0u)
		out.push_back(0);
	out.resize(out.size() + rel, 0);
	(void)tf.write_bytes(out.data(), out.size());
}

void run_tests(const std::string &mock_lib_path)
{
	/* Load mock dylib in test harness so we can inspect/control mock state */
	void *dl = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(dl != nullptr);
	auto get_state   = reinterpret_cast<MockHipState *(*)()>(dlsym(dl, "mock_hip_get_state"));
	auto reset_state = reinterpret_cast<void (*)()>(dlsym(dl, "mock_hip_reset_state"));
	CHECK(get_state != nullptr && reset_state != nullptr);

	/* Prepare HSACO files: invalid garbage, valid ELF, and valid Clang Offload Bundle */
	TempFile bad_hsaco;
	const char bad_data[64] = "NOT_AN_ELF_OR_BUNDLE";
	CHECK(bad_hsaco.write_bytes(bad_data, sizeof(bad_data)));

	TempFile elf_hsaco;
	std::vector<uint8_t> elf_data(128, 0);
	elf_data[0] = 0x7Fu; elf_data[1] = 'E'; elf_data[2] = 'L'; elf_data[3] = 'F';
	CHECK(elf_hsaco.write_bytes(elf_data.data(), elf_data.size()));

	TempFile bundle_hsaco;
	std::vector<uint8_t> bundle_data(128, 0);
	std::memcpy(bundle_data.data(), "__CLANG_OFFLOAD_BUNDLE__", 24u);
	CHECK(bundle_hsaco.write_bytes(bundle_data.data(), bundle_data.size()));

	/* 1. Nonexistent dylib path fails cleanly */
	CHECK(create_hip_backend("/tmp/nonexistent_cinder_mock_hip_12345.dylib", elf_hsaco.path) == nullptr);

	/* 2. Missing symbols dylib (libc/libSystem) fails cleanly */
	CHECK(create_hip_backend("/usr/lib/libSystem.B.dylib", elf_hsaco.path) == nullptr);

	/* 3. hipInit / hipGetDeviceCount(0) / hipSetDevice failures before g_ready latches */
	reset_state();
	get_state()->fail_init = 1;
	CHECK(create_hip_backend(mock_lib_path, elf_hsaco.path) == nullptr);

	reset_state();
	get_state()->device_count = 0;
	CHECK(create_hip_backend(mock_lib_path, elf_hsaco.path) == nullptr);

	reset_state();
	get_state()->fail_set_device = 1;
	CHECK(create_hip_backend(mock_lib_path, elf_hsaco.path) == nullptr);

	/* 4. Now let HIP init succeed and test HSACO validation + missing kernel rollback */
	reset_state();
	CHECK(create_hip_backend(mock_lib_path, bad_hsaco.path) == nullptr);
	CHECK(get_state()->module_load_count == 0); /* rejected BEFORE hipModuleLoadData! */

	reset_state();
	get_state()->fail_get_fn_index = 5;
	CHECK(create_hip_backend(mock_lib_path, elf_hsaco.path) == nullptr);
	CHECK(get_state()->module_load_count == 1);
	CHECK(get_state()->module_unload_count == 1); /* cleanly unloaded in ~HipBackend */

	/* 5. Valid __CLANG_OFFLOAD_BUNDLE__ HSACO + alloc_state mid-way OOM rollback check */
	reset_state();
	TempFile model_tf;
	write_minimal_qwen3_gguf(model_tf);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK(gguf.open(model_tf.path) == 0);
	CHECK(gguf.parse_model_config(cfg) == 0);

	{
		auto hip = create_hip_backend(mock_lib_path, bundle_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->kind() == BackendKind::Hip);
		CHECK(hip->device_name() == "Mock R9700 (gfx1201)");
		CHECK(hip->hip_alloc_fns() != nullptr);

		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);

		/* Force OOM on 3rd hipMalloc inside alloc_state (after layer 0 k_cache & v_cache
		 * have queued hipMemsetAsync!) -> must sync BEFORE hipFree! */
		MockHipState *st = get_state();
		st->free_while_async_pending = 0;
		st->fail_malloc_after = 2;
		CHECK(hip->alloc_state(32u) == -ENOMEM);
		CHECK(st->free_while_async_pending == 0); /* C2 invariant: sync ran before hipFree! */
		st->fail_malloc_after = -1;

		/* Allocate state cleanly */
		CHECK(hip->alloc_state(32u) == 0);

		/* 6. Verify stream_dirty_ elides redundant back-to-back sync() calls (R1) */
		const int syncs_before = st->event_sync_count;
		CHECK(hip->sync() == 0);
		CHECK(hip->sync() == 0);
		CHECK(st->event_sync_count == syncs_before); /* 0 extra syncs when clean! */

		/* 7. Full forward + zero-copy shared buffer + layer state transfer */
		const int32_t tok = 3;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 1u) == 0);
		std::vector<float> logits(cfg.vocab_size, 1.0f);
		CHECK(hip->final_norm_and_lm_head(1u, true, logits.data()) == 0);
		/* Calling sync() immediately after final_norm_and_lm_head must be a no-op! */
		const int syncs_after_lm = st->event_sync_count;
		CHECK(hip->sync() == 0);
		CHECK(st->event_sync_count == syncs_after_lm);

		cinder_metal_ctx_t *mctx = nullptr;
		cinder_metal_buf_t *shared = nullptr;
		CHECK(cinder_metal_ctx_create(&mctx) == 0);
		CHECK(cinder_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
					     CINDER_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		CHECK(hip->write_hidden_to_shared(shared, 0u, 1u, false) == 0);
		CHECK(hip->read_hidden_from_shared(shared, 0u, 1u, false) == 0);
		CHECK(hip->export_layer_state(0u, 0u, 1u, shared, 0u) == 0);
		CHECK(hip->import_layer_state(0u, 0u, 1u, shared, 0u) == 0);

		/* Test transfer_layer_state partial copy failure drains async op cleanly */
		st->fail_memcpy_after = 1; /* k_cache succeeds, v_cache fails */
		CHECK(hip->export_layer_state(0u, 0u, 1u, shared, 0u) == -EIO);
		CHECK(st->pending_async_ops == 0); /* synced before returning! */
		st->fail_memcpy_after = -1;

		CHECK(cinder_metal_buf_destroy(shared) == 0);
		cinder_metal_ctx_destroy(mctx);
	}

	/* Verify zero VRAM and host leaks on teardown */
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->host_malloc_count == get_state()->host_free_count);
	std::printf("[PASS] test_engine_hip_mock: all error/rollback/sync-elision/zero-leak checks passed\n");
}

} /* namespace */

int main(int argc, char **argv)
{
	std::string mock_path = (argc > 1) ? argv[1] : "./build/test_mock_hip.dylib";
	run_tests(mock_path);
	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_hip_mock: %d FAILED\n", g_failures);
		return 1;
	}
	return 0;
}
