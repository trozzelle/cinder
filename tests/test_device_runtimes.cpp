/*
 * Cinder: tests/test_device_runtimes.cpp
 *
 * Offline ASan/UBSan tests for shared device runtime & format-agnostic
 * materialization seams:
 *   1. HipRuntime explicit mock injection (zero setenv), ELF/offload-bundle validation,
 *      process-wide refcounted module cache reuse, and BAR0-safe chunked H2D + D2H roundtrip.
 *   2. weight_materializer (materialize_f32_rows, load_f32_1d, load_f32_2d) roundtrip,
 *      optional/missing handling, shape rejection, and NaN/Inf rejection.
 *   3. Canonical ggml_type_index() 26-type bijection and Unknown/-1 handling.
 */
#include "hip_runtime.h"
#include "mini_gguf.h"
#include "mock_hip.h"
#include "model_store.h"
#include "quant_format.h"
#include "weight_materializer.h"

#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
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

struct TempFile {
	std::string path;
	explicit TempFile(const char *prefix)
	{
		std::string tmpl = std::string("/tmp/") + prefix + "_XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		const int fd = ::mkstemp(buf.data());
		if (fd >= 0) {
			::close(fd);
			path = buf.data();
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

void test_hip_runtime_injected_mock_and_bar0_chunking(const std::string &mock_lib_path)
{
	void *dl = ::dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
	CHECK(dl != nullptr);
	auto get_state =
		reinterpret_cast<struct mock_hip_state *(*)()>(::dlsym(dl, "mock_hip_get_state"));
	auto reset_state = reinterpret_cast<void (*)()>(::dlsym(dl, "mock_hip_reset_state"));
	CHECK(get_state != nullptr && reset_state != nullptr);
	reset_state();

	TempFile elf_hsaco("cinder_rt_elf");
	std::vector<uint8_t> elf_bytes(128u, 0u);
	elf_bytes[0] = 0x7Fu;
	elf_bytes[1] = 'E';
	elf_bytes[2] = 'L';
	elf_bytes[3] = 'F';
	CHECK(elf_hsaco.write_bytes(elf_bytes.data(), elf_bytes.size()));

	TempFile bundle_hsaco("cinder_rt_bndl");
	std::vector<uint8_t> bundle_bytes(128u, 0u);
	std::memcpy(bundle_bytes.data(), "__CLANG_OFFLOAD_BUNDLE__", 24u);
	CHECK(bundle_hsaco.write_bytes(bundle_bytes.data(), bundle_bytes.size()));

	TempFile bad_hsaco("cinder_rt_bad");
	const uint8_t garbage[64] = {1u, 2u, 3u, 4u};
	CHECK(bad_hsaco.write_bytes(garbage, sizeof(garbage)));

	/* Invalid code-object header rejected before hipModuleLoadData */
	{
		HipRuntimeConfig cfg{};
		cfg.lib_path = mock_lib_path;
		cfg.module_path = bad_hsaco.path;
		HipRuntime rt;
		std::string err;
		CHECK_EQ(rt.init(cfg, &err), -EINVAL);
		CHECK(!err.empty());
		CHECK(!rt.ready());
		CHECK_EQ(get_state()->module_load_count, 0);
	}

	/* Offload-bundle header accepted */
	{
		HipRuntimeConfig cfg{};
		cfg.lib_path = mock_lib_path;
		cfg.module_path = bundle_hsaco.path;
		HipRuntime rt;
		std::string err;
		CHECK_EQ(rt.init(cfg, &err), 0);
		CHECK(rt.ready());
		CHECK_EQ(get_state()->module_load_count, 1);
		rt.shutdown();
		CHECK_EQ(get_state()->module_unload_count, 1);
	}

	reset_state();

	/* Module cache reuse across two HipRuntime instances + BAR0 chunked H2D/D2H */
	{
		HipRuntimeConfig cfg1{};
		cfg1.lib_path = mock_lib_path;
		cfg1.module_path = elf_hsaco.path;

		HipRuntime rt1;
		std::string err;
		CHECK_EQ(rt1.init(cfg1, &err), 0);
		CHECK(rt1.ready());
		CHECK_EQ(rt1.h2d_chunk_bytes(), kHipBar0H2dChunkBytes);
		CHECK_EQ(get_state()->module_load_count, 1);

		void *fn = nullptr;
		CHECK_EQ(rt1.get_function("unit_test_kernel", &fn, &err), 0);
		CHECK(fn != nullptr);

		/* Second HipRuntime reuses the cached hipModule_t without calling hipModuleLoadData */
		HipRuntimeConfig cfg2 = cfg1;
		cfg2.h2d_chunk_bytes =
			64u * 1024u; /* parameterized chunk limit aligned to 16 KiB */
		HipRuntime rt2;
		CHECK_EQ(rt2.init(cfg2, &err), 0);
		CHECK(rt2.ready());
		CHECK_EQ(rt2.h2d_chunk_bytes(), 64u * 1024u);
		CHECK(rt2.module() == rt1.module());
		CHECK_EQ(get_state()->module_load_count, 1);

		/* Chunk limit > 128 MiB is clamped to kHipBar0H2dChunkBytes and aligned to 16 KiB */
		HipRuntimeConfig cfg_clamp = cfg1;
		cfg_clamp.h2d_chunk_bytes = (256u * 1024u * 1024u) + 777u;
		HipRuntime rt_clamp;
		CHECK_EQ(rt_clamp.init(cfg_clamp, &err), 0);
		CHECK_EQ(rt_clamp.h2d_chunk_bytes(), kHipBar0H2dChunkBytes);
		rt_clamp.shutdown();

		/* Transfer 160 KiB + 123 B with 64 KiB limit -> 3 H2D chunks, exact D2H payload */
		const size_t total_bytes = (160u * 1024u) + 123u;
		std::vector<uint8_t> host_in(total_bytes);
		std::vector<uint8_t> host_out(total_bytes, 0u);
		for (size_t i = 0u; i < total_bytes; ++i)
			host_in[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);

		void *dev_buf = nullptr;
		CHECK_EQ(rt2.malloc_device(&dev_buf, total_bytes, &err), 0);
		CHECK(dev_buf != nullptr);

		auto *st = get_state();
		st->copy_log_count = 0;
		st->h2d_memcpy_count = 0;
		st->h2d_memcpy_bytes = 0u;

		CHECK_EQ(rt2.copy_h2d_chunked(dev_buf, host_in.data(), total_bytes, nullptr, &err),
		         0);
		CHECK_EQ(st->h2d_memcpy_count, 3);
		CHECK_EQ(st->h2d_memcpy_bytes, total_bytes);
		CHECK_EQ(st->copy_log_count, 3);
		CHECK_EQ(st->copy_log[0].bytes, 64u * 1024u);
		CHECK_EQ(st->copy_log[1].bytes, 64u * 1024u);
		CHECK_EQ(st->copy_log[2].bytes, total_bytes - (128u * 1024u));
		for (int c = 0; c < 3; ++c) {
			CHECK(st->copy_log[c].kind == MOCK_HIP_COPY_H2D);
			CHECK(st->copy_log[c].bytes <= 64u * 1024u);
		}

		CHECK_EQ(rt2.copy_d2h(host_out.data(), dev_buf, total_bytes, nullptr, &err), 0);
		CHECK(std::memcmp(host_in.data(), host_out.data(), total_bytes) == 0);

		rt2.free_device(dev_buf);
		CHECK(dev_buf == nullptr);
		CHECK_EQ(st->active_allocs, 0);

		rt2.shutdown();
		CHECK_EQ(st->module_unload_count, 0); /* rt1 still holds cached module */
		rt1.shutdown();
		CHECK_EQ(st->module_unload_count, 1);
	}
}

void test_hip_runtime_concurrent_sync_stream(const std::string &mock_lib_path)
{
	void *dl = ::dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
	CHECK(dl != nullptr);
	auto get_state =
		reinterpret_cast<struct mock_hip_state *(*)()>(::dlsym(dl, "mock_hip_get_state"));
	auto reset_state = reinterpret_cast<void (*)()>(::dlsym(dl, "mock_hip_reset_state"));
	CHECK(get_state != nullptr && reset_state != nullptr);
	reset_state();

	HipRuntimeConfig cfg{};
	cfg.lib_path = mock_lib_path;
	cfg.load_module = false;

	HipRuntime rt;
	std::string err;
	CHECK_EQ(rt.init(cfg, &err), 0);
	CHECK(rt.ready());

	/* Single-threaded baseline on both default and borrowed stream paths */
	void *const single_other_stream = reinterpret_cast<void *>(uintptr_t{0x5000u});
	CHECK_EQ(rt.sync_stream(nullptr, &err), 0);
	CHECK(err.empty());
	CHECK_EQ(rt.sync_stream(single_other_stream, &err), 0);
	CHECK(err.empty());
	CHECK_EQ(get_state()->event_record_count, 2);
	CHECK_EQ(get_state()->event_sync_count, 2);

	/* Multi-threaded concurrent sync_stream across default and distinct borrowed streams */
	constexpr int kThreads = 8;
	constexpr int kIters = 200;
	std::mutex start_mu;
	std::condition_variable start_cv;
	bool start_go = false;
	std::atomic<int> ready_threads{0};
	std::atomic<int> thread_failures{0};
	std::mutex err_mu;
	std::string first_err;

	std::vector<std::thread> workers;
	workers.reserve(kThreads);
	for (int tid = 0; tid < kThreads; ++tid) {
		workers.emplace_back([&, tid]() {
			if (rt.bind_current_thread() != 0) {
				thread_failures.fetch_add(1, std::memory_order_relaxed);
				return;
			}
			if (ready_threads.fetch_add(1, std::memory_order_acq_rel) + 1 == kThreads) {
				std::lock_guard<std::mutex> lk(start_mu);
				start_go = true;
				start_cv.notify_all();
			} else {
				std::unique_lock<std::mutex> lk(start_mu);
				start_cv.wait(lk, [&]() { return start_go; });
			}

			void *const borrowed_stream =
				reinterpret_cast<void *>(static_cast<uintptr_t>(
					0x5100u + static_cast<uintptr_t>(tid) * 0x100u));
			for (int iter = 0; iter < kIters; ++iter) {
				void *stream_arg = nullptr;
				if ((tid & 1) == 0) {
					stream_arg = ((iter & 1) == 0) ? nullptr : rt.stream();
				} else {
					stream_arg = borrowed_stream;
				}
				std::string local_err;
				const int rc = rt.sync_stream(stream_arg, &local_err);
				if (rc != 0 || !local_err.empty()) {
					thread_failures.fetch_add(1, std::memory_order_relaxed);
					std::lock_guard<std::mutex> lk(err_mu);
					if (first_err.empty()) {
						first_err = "tid=" + std::to_string(tid) +
						            " rc=" + std::to_string(rc) +
						            " err=" + local_err;
					}
					return;
				}
			}
		});
	}
	for (auto &w : workers)
		w.join();

	if (!first_err.empty())
		std::fprintf(stderr, "concurrent sync_stream error: %s\n", first_err.c_str());
	CHECK_EQ(thread_failures.load(), 0);
	CHECK(get_state()->event_record_count > 2);
	CHECK(get_state()->event_sync_count > 2);

	rt.shutdown();
	CHECK(!rt.ready());
}

void test_weight_materializer_roundtrip_and_nan_reject()
{
	TempFile gguf_file("cinder_wmat");
	CHECK(!gguf_file.path.empty());

	test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "qwen3");
	w.add_u32("qwen3.block_count", 1u);
	w.add_u32("qwen3.embedding_length", 32u);
	w.add_u32("qwen3.feed_forward_length", 64u);
	w.add_u32("qwen3.attention.head_count", 2u);
	w.add_u32("qwen3.attention.head_count_kv", 2u);
	w.add_u32("qwen3.attention.key_length", 16u);

	std::vector<float> vec_f32(32u);
	for (size_t i = 0u; i < 32u; ++i)
		vec_f32[i] = static_cast<float>(i) * 0.25f - 3.5f;
	w.add_f32_tensor("vec_f32", {32u}, vec_f32);

	std::vector<float> vec_q8(32u);
	for (size_t i = 0u; i < 32u; ++i)
		vec_q8[i] = std::sin(static_cast<float>(i) * 0.2f) * 2.0f;
	w.add_f32_tensor("vec_q8_ref", {32u}, vec_q8);
	/* 1D quantized tensor via raw matrix_quant reshaped as 1D */
	std::vector<float> mat_q8(4u * 32u);
	for (size_t i = 0u; i < mat_q8.size(); ++i)
		mat_q8[i] = std::cos(static_cast<float>(i) * 0.15f) * 1.5f;
	w.add_matrix_quant("mat_q8", 32u, 4u, GgmlType::Q8_0, mat_q8);

	std::vector<float> vec_nan = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.0f};
	w.add_f32_tensor("vec_nan", {4u}, vec_nan);

	std::vector<float> mat_inf = {
		1.0f, 2.0f, 3.0f, 4.0f, 5.0f, std::numeric_limits<float>::infinity(), 7.0f, 8.0f};
	w.add_f32_tensor("mat_inf", {4u, 2u}, mat_inf);

	CHECK(w.write(gguf_file.path));

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK_EQ(open_model_store(gguf_file.path, store, &err), 0);
	CHECK(store != nullptr);

	std::vector<float> out;
	CHECK_EQ(load_f32_1d(*store, "vec_f32", 32u, out, false, &err), 0);
	CHECK_EQ(out.size(), 32u);
	for (size_t i = 0u; i < 32u; ++i)
		CHECK(std::fabs(out[i] - vec_f32[i]) < 1e-6f);

	/* Optional missing returns 0 with empty out; required missing returns -ENOENT */
	out.assign(3u, 1.0f);
	CHECK_EQ(load_f32_1d(*store, "does_not_exist", 32u, out, true, &err), 0);
	CHECK(out.empty());
	CHECK_EQ(load_f32_1d(*store, "does_not_exist", 32u, out, false, &err), -ENOENT);

	/* Shape mismatch */
	CHECK_EQ(load_f32_1d(*store, "vec_f32", 16u, out, false, &err), -EINVAL);

	/* Q8_0 2D matrix roundtrip + shape mismatch */
	CHECK_EQ(load_f32_2d(*store, "mat_q8", 4u, 32u, out, &err), 0);
	CHECK_EQ(out.size(), 4u * 32u);
	for (size_t i = 0u; i < mat_q8.size(); ++i)
		CHECK(std::fabs(out[i] - mat_q8[i]) < 0.05f);
	CHECK_EQ(load_f32_2d(*store, "mat_q8", 3u, 32u, out, &err), -EINVAL);

	/* materialize_f32_rows direct + element mismatch */
	CHECK_EQ(materialize_f32_rows(*store, "mat_q8", 4u, 32u, out, &err), 0);
	CHECK_EQ(out.size(), 4u * 32u);
	CHECK_EQ(materialize_f32_rows(*store, "mat_q8", 2u, 32u, out, &err), -EINVAL);

	/* Non-finite values rejected cleanly */
	CHECK_EQ(load_f32_1d(*store, "vec_nan", 4u, out, false, &err), -EINVAL);
	CHECK(out.empty());
	CHECK_EQ(load_f32_2d(*store, "mat_inf", 2u, 4u, out, &err), -EINVAL);
	CHECK(out.empty());
}

void test_canonical_ggml_type_index_bijection()
{
	static constexpr std::array<GgmlType, kGgmlTypeCount> kTypes = {
		GgmlType::F32,     GgmlType::F16,    GgmlType::BF16,    GgmlType::Q4_0,
		GgmlType::Q4_1,    GgmlType::Q5_0,   GgmlType::Q5_1,    GgmlType::Q8_0,
		GgmlType::Q4_K,    GgmlType::Q5_K,   GgmlType::Q6_K,    GgmlType::IQ4_NL,
		GgmlType::MXFP4,   GgmlType::NVFP4,  GgmlType::Q2_K,    GgmlType::Q3_K,
		GgmlType::IQ2_XXS, GgmlType::IQ2_XS, GgmlType::IQ3_XXS, GgmlType::IQ1_S,
		GgmlType::IQ3_S,   GgmlType::IQ2_S,  GgmlType::IQ4_XS,  GgmlType::IQ1_M,
		GgmlType::TQ1_0,   GgmlType::TQ2_0,
	};
	bool seen[kGgmlTypeCount] = {};
	for (size_t i = 0u; i < kTypes.size(); ++i) {
		const int idx = ggml_type_index(kTypes[i]);
		CHECK_EQ(idx, static_cast<int>(i));
		CHECK(idx >= 0 && idx < static_cast<int>(kGgmlTypeCount));
		CHECK(!seen[idx]);
		seen[idx] = true;
	}
	for (bool s : seen)
		CHECK(s);
	CHECK_EQ(ggml_type_index(GgmlType::Unknown), -1);
	CHECK_EQ(ggml_type_index(static_cast<GgmlType>(999u)), -1);
}

std::string resolve_default_mock_hip_path()
{
	if (::access("./build/asan/test_mock_hip.dylib", R_OK) == 0)
		return "./build/asan/test_mock_hip.dylib";
	return "./build/test_mock_hip.dylib";
}

} /* namespace */

int main(int argc, char **argv)
{
	const std::string mock_path =
		(argc > 1) ? std::string(argv[1]) : resolve_default_mock_hip_path();
	test_hip_runtime_injected_mock_and_bar0_chunking(mock_path);
	test_hip_runtime_concurrent_sync_stream(mock_path);
	test_weight_materializer_roundtrip_and_nan_reject();
	test_canonical_ggml_type_index_bijection();

	if (g_failures > 0) {
		std::fprintf(stderr, "test_device_runtimes: %d FAILED\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_device_runtimes: HipRuntime mock/BAR0, weight_materializer, "
	            "and canonical ggml_type_index verified\n");
	return 0;
}
