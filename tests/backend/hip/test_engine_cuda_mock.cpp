/*
 * Cinder: tests/test_engine_cuda_mock.cpp
 *
 * Offline ASan/UBSan tests for NVIDIA CUDA runtime wiring using test_mock_cuda.dylib:
 *   1. artifact_paths: cuda_lib_candidates() and cubin_candidates()
 *   2. BackendKind::Cuda, kSnapMagicCuda, module_load_data_ex exact length, ELF check
 *   3. Inkling 2 create_inkling2_cuda_backend()
 *   4. ExecMode::SingleCuda via DualGpuEngine (generate, prefix cache, embed_sequence)
 *   5. CUDA Graph capture/replay, enable_cuda_graph=false, and CINDER_NO_CUDA_GRAPH=1
 *   6. FP8 *_wmma_fp8 absent (sm_86) cleanly falls back to *_wmma_f16 (dense + grouped MoE)
 *   7. Dual-GPU modes with GpuChoice::Cuda cleanly return -ENOTSUP
 */
#include "base/artifact_paths.h"
#include "backend/common/backend.h"
#include "fit/cli_options.h"
#include "formats/gguf.h"
#include "backend/hip/hip_graph_cache.h"
#include "base/json.h"
#include "harness/mini_gguf.h"
#include "harness/mock_cuda.h"
#include "formats/model_store.h"
#include "runtime/scheduler/scheduler.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace {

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
		char tmpl[] = "/tmp/cinder_cuda_mock_XXXXXX";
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
		size_t off = 0u;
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

struct TempDir {
	std::filesystem::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_cuda_") + tag + "_XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		char *res = ::mkdtemp(buf.data());
		if (res)
			path = res;
	}
	~TempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}
	}
};

std::vector<uint8_t> make_mock_elf_cubin(size_t total_len)
{
	std::vector<uint8_t> bytes(total_len, 0u);
	if (bytes.size() >= 4u) {
		bytes[0] = 0x7Fu;
		bytes[1] = 'E';
		bytes[2] = 'L';
		bytes[3] = 'F';
	}
	return bytes;
}

void write_minimal_qwen3_gguf(const TempFile &tf, uint32_t hd = 16u, uint32_t d = 32u,
                              uint32_t d_ff = 64u, uint32_t gemma_norms = 0u)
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
	auto add_kv_str_arr = [&](const std::string &k, const std::vector<std::string> &vals) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::Array));
		push_pod(static_cast<uint32_t>(GgufValType::String));
		push_pod(static_cast<uint64_t>(vals.size()));
		for (const auto &v : vals)
			push_str(v);
	};

	const uint32_t nh = 2u, nkv = 2u, vocab = 16u, n_layers = 2u;
	std::vector<std::string> tokens(vocab);
	for (uint32_t i = 0u; i < vocab; i++)
		tokens[i] = "t" + std::to_string(i);

	struct TSpec {
		std::string name;
		std::vector<uint64_t> dims;
		size_t nbytes;
	};
	std::vector<TSpec> tensors;
	auto add_t = [&](const std::string &name, std::vector<uint64_t> dims) {
		size_t n = 1u;
		for (uint64_t v : dims)
			n *= static_cast<size_t>(v);
		tensors.push_back(TSpec{name, std::move(dims), n * sizeof(float)});
	};
	add_t("token_embd.weight", {d, vocab});
	add_t("output_norm.weight", {d});
	for (uint32_t l = 0u; l < n_layers; l++) {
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
		if ((gemma_norms & 1u) != 0u) { /* Gemma 2/3 post-attention and post-FFN norms */
			add_t(p + "attn_post_norm.weight", {d});
			add_t(p + "ffn_post_norm.weight", {d});
		}
		if ((gemma_norms & 2u) != 0u) { /* Gemma 3 QK-norm */
			add_t(p + "attn_q_norm.weight", {hd});
			add_t(p + "attn_k_norm.weight", {hd});
		}
	}

	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(10u));

	add_kv_str("general.architecture", "qwen3");
	add_kv_u32("qwen3.block_count", n_layers);
	add_kv_u32("qwen3.embedding_length", d);
	add_kv_u32("qwen3.feed_forward_length", d_ff);
	add_kv_u32("qwen3.attention.head_count", nh);
	add_kv_u32("qwen3.attention.head_count_kv", nkv);
	add_kv_u32("qwen3.attention.key_length", hd);
	add_kv_str("tokenizer.ggml.model", "gpt2");
	add_kv_str_arr("tokenizer.ggml.tokens", tokens);
	add_kv_u32("tokenizer.ggml.eos_token_id", 15u);

	size_t rel = 0u;
	for (const auto &t : tensors) {
		push_str(t.name);
		push_pod(static_cast<uint32_t>(t.dims.size()));
		for (uint64_t dim : t.dims)
			push_pod(dim);
		push_pod(static_cast<uint32_t>(GgmlType::F32));
		push_pod(static_cast<uint64_t>(rel));
		rel = (rel + t.nbytes + 31u) & ~size_t{31u};
	}
	while ((out.size() % 32u) != 0u)
		out.push_back(0u);
	out.resize(out.size() + rel, 0u);
	(void)tf.write_bytes(out.data(), out.size());
}

struct SfTensor {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> data;
};

void write_text_file(const std::filesystem::path &p, const std::string &s)
{
	FILE *f = std::fopen(p.c_str(), "wb");
	if (f) {
		std::fwrite(s.data(), 1u, s.size(), f);
		std::fclose(f);
	}
}

void write_tiny_tokenizer(const std::filesystem::path &dir, uint32_t vocab)
{
	JsonValue tok = JsonValue::make_object();
	tok["version"] = "1.0";
	JsonValue model = JsonValue::make_object();
	model["type"] = "BPE";
	JsonValue vmap = JsonValue::make_object();
	for (uint32_t i = 0u; i < vocab; i++)
		vmap["t" + std::to_string(i)] = static_cast<int64_t>(i);
	model["vocab"] = std::move(vmap);
	model["merges"] = JsonValue::make_array();
	tok["model"] = std::move(model);
	write_text_file(dir / "tokenizer.json", json_stringify(tok));

	JsonValue tc = JsonValue::make_object();
	tc["eos_token"] = "t" + std::to_string(vocab - 1u);
	write_text_file(dir / "tokenizer_config.json", json_stringify(tc));
}

void write_safetensors(const std::filesystem::path &p, const std::vector<SfTensor> &ts)
{
	JsonValue hdr = JsonValue::make_object();
	uint64_t off = 0u;
	for (const auto &t : ts) {
		JsonValue entry = JsonValue::make_object();
		entry["dtype"] = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(static_cast<int64_t>(d));
		entry["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(off));
		off += t.data.size();
		offs.push_back(static_cast<int64_t>(off));
		entry["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(entry);
	}
	std::string hstr = json_stringify(hdr);
	while ((hstr.size() % 8u) != 0u)
		hstr.push_back(' ');

	FILE *f = std::fopen(p.c_str(), "wb");
	if (!f)
		return;
	uint64_t hlen = hstr.size();
	std::fwrite(&hlen, sizeof(hlen), 1u, f);
	std::fwrite(hstr.data(), 1u, hstr.size(), f);
	for (const auto &t : ts)
		std::fwrite(t.data.data(), 1u, t.data.size(), f);
	std::fclose(f);
}

void add_f32_tensor(std::vector<SfTensor> &ts,
		    const std::string &name,
		    std::vector<uint64_t> shape,
		    const std::vector<float> &vals)
{
	SfTensor t;
	t.name  = name;
	t.dtype = "F32";
	t.shape = std::move(shape);
	t.data.resize(vals.size() * sizeof(float));
	std::memcpy(t.data.data(), vals.data(), t.data.size());
	ts.push_back(std::move(t));
}

void add_fp8_2d(std::vector<SfTensor> &ts,
		const std::string &base,
		uint32_t R,
		uint32_t K,
		uint32_t tr,
		uint32_t tk,
		std::mt19937 &rng)
{
	SfTensor w;
	w.name  = base + ".weight";
	w.dtype = "F8_E4M3";
	w.shape = {R, K};
	w.data.resize(static_cast<size_t>(R) * K);
	for (auto &b : w.data)
		b = static_cast<uint8_t>((rng() & 0x3Fu) | 0x20u);
	ts.push_back(std::move(w));

	const uint32_t sr = (R + tr - 1u) / tr;
	const uint32_t sk = (K + tk - 1u) / tk;
	std::vector<float> sc(static_cast<size_t>(sr) * sk, 0.25f);
	add_f32_tensor(ts, base + ".weight_scale_inv", {sr, sk}, sc);
}

void add_fp8_3d(std::vector<SfTensor> &ts,
		const std::string &base,
		uint32_t E,
		uint32_t R,
		uint32_t K,
		uint32_t tr,
		uint32_t tk,
		std::mt19937 &rng)
{
	SfTensor w;
	w.name  = base + ".weight";
	w.dtype = "F8_E4M3";
	w.shape = {E, R, K};
	w.data.resize(static_cast<size_t>(E) * R * K);
	for (auto &b : w.data)
		b = static_cast<uint8_t>((rng() & 0x3Fu) | 0x20u);
	ts.push_back(std::move(w));

	const uint32_t sr = (R + tr - 1u) / tr;
	const uint32_t sk = (K + tk - 1u) / tk;
	std::vector<float> sc(static_cast<size_t>(E) * sr * sk, 0.25f);
	add_f32_tensor(ts, base + ".weight_scale_inv", {E, sr, sk}, sc);
}

bool has_launch_named(const mock_cuda_state *st, const char *name)
{
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0)
			return true;
	}
	return false;
}

void test_artifact_paths_and_cli()
{
	const auto libs = engine::cuda_lib_candidates("/opt/cinder/libexec/cinder");
	CHECK(!libs.empty());
	CHECK(libs[0] == "/opt/cinder/libexec/cinder/../../lib/libcuda.dylib");

	const auto in_tree_libs = engine::cuda_lib_candidates("/tmp/repo/build");
	CHECK(in_tree_libs.size() >= 2u);
	CHECK(in_tree_libs[0] == "/tmp/repo/build/lib/libcuda.dylib");
	CHECK(in_tree_libs[1] == "/tmp/repo/build/libcuda.dylib");

	const auto macnv_libs = engine::macnv_cuda_lib_candidates("/custom/macnv", "/Users/dev");
	CHECK(macnv_libs.size() >= 3u);
	CHECK(macnv_libs[0] == "/custom/macnv/lib/libcuda.dylib");
	CHECK(macnv_libs[1] == "/Users/dev/.local/macnv/lib/libcuda.dylib");
	CHECK(macnv_libs[2] == "/opt/macnv/lib/libcuda.dylib");
	const auto sm89 = engine::cubin_candidates("/tmp/repo/build", 8, 9);
	CHECK(sm89.size() >= 4u);
	CHECK(sm89[0] == "/tmp/repo/build/engine/cuda_sm89_ops.cubin");
	CHECK(sm89[2] == "/tmp/repo/build/engine/cuda_sm86_ops.cubin");

	const auto inst86 = engine::cubin_candidates("/opt/cinder/libexec/cinder", 8, 6);
	CHECK(inst86.size() == 1u);
	CHECK(inst86[0] == "/opt/cinder/libexec/cinder/../../share/cinder/cuda_sm86_ops.cubin");

	ExecMode mode = ExecMode::SingleCpu;
	CHECK(cli::parse_mode("single-cuda", mode) && mode == ExecMode::SingleCuda);
	mode = ExecMode::SingleCpu;
	CHECK(cli::parse_mode("cuda", mode) && mode == ExecMode::SingleCuda);
	CHECK(std::strcmp(cli::mode_name(ExecMode::SingleCuda), "single-cuda") == 0);

	EngineOptions opts;
	cli::EngineCliState state;
	const char *argv_storage[] = {
		"cinder-infer",
		"--mode", "single-cuda",
		"--cuda-lib", "/tmp/lib.dylib",
		"--cubin", "/tmp/ops.cubin",
		"--cuda-vram-budget-gb", "18.5",
		"--no-cuda-graph",
	};
	constexpr int kArgc = static_cast<int>(sizeof(argv_storage) / sizeof(argv_storage[0]));
	char *argv[kArgc];
	for (int i = 0; i < kArgc; i++)
		argv[i] = const_cast<char *>(argv_storage[i]);
	for (int i = 1; i < kArgc; i++)
		CHECK(cli::try_parse_engine_flag(kArgc, argv, i, opts, state) == 1);
	CHECK(opts.mode == ExecMode::SingleCuda);
	CHECK(opts.cuda_lib_path == "/tmp/lib.dylib");
	CHECK(opts.cubin_path == "/tmp/ops.cubin");
	CHECK(std::fabs(opts.cuda_vram_budget_gb - 18.5f) < 1e-4f);
	CHECK(!opts.enable_cuda_graph);

	constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
	CHECK(std::fabs(resolve_auto_cuda_budget_gb(0.0f, 0u) - 21.0f) < 1e-4f);
	CHECK(std::fabs(resolve_auto_cuda_budget_gb(0.0f, 24ull * kGiB) - 21.0f) < 1e-4f);
	CHECK(std::fabs(resolve_auto_cuda_budget_gb(12.0f, 24ull * kGiB) - 12.0f) < 1e-4f);
}

void test_backend_contracts_and_cubin_len(const std::string &mock_path,
					  mock_cuda_state *(*get_state)(),
					  void (*reset_state)())
{
	TempFile bad_cubin;
	const char garbage[] = "not an ELF cubin";
	CHECK(bad_cubin.write_bytes(garbage, sizeof(garbage)));

	TempFile elf_cubin;
	const std::vector<uint8_t> cubin_bytes = make_mock_elf_cubin(4233u);
	CHECK(elf_cubin.write_bytes(cubin_bytes.data(), cubin_bytes.size()));

	reset_state();
	CHECK(create_cuda_backend("/tmp/nonexistent_libcuda_12345.dylib", elf_cubin.path) == nullptr);
	CHECK(create_cuda_backend(mock_path, bad_cubin.path) == nullptr);
	CHECK(get_state()->module_load_count == 0);

	/* Valid ELF cubin loads via cuModuleLoad with exact file size */
	reset_state();
	{
		auto be = create_cuda_backend(mock_path, elf_cubin.path);
		CHECK(be != nullptr);
		CHECK(be->kind() == BackendKind::Cuda);
		CHECK(be->hip_alloc_fns() == nullptr);
		CHECK(get_state()->module_load_count == 1);
		CHECK(get_state()->module_load_data_count == 0);
		CHECK(get_state()->last_module_image_len == cubin_bytes.size());
		/* StateSnapshot uses kSnapMagicCuda and rejects kSnapMagicHip */
		TempFile q3_tf;
		write_minimal_qwen3_gguf(q3_tf);
		GgufFile gguf;
		ModelConfig cfg;
		CHECK(gguf.open(q3_tf.path) == 0);
		CHECK(gguf.parse_model_config(cfg) == 0);
		CHECK(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(be->alloc_state(32u) == 0);

		const int32_t tok = 1;
		CHECK(be->embed_tokens(&tok, 1u) == 0);
		CHECK(be->run_layer_range(0u, cfg.n_layers, 0u, 1u) == 0);
		StateSnapshot snap;
		CHECK(be->capture_state_snapshot_slot(0u, 1u, 0u, snap) == 0);
		CHECK(snap.payload.size() >= sizeof(StateSnapshotHeader));
		StateSnapshotHeader hdr{};
		std::memcpy(&hdr, snap.payload.data(), sizeof(hdr));
		CHECK(hdr.magic == kSnapMagicCuda);

		CHECK(be->restore_state_snapshot_slot(0u, snap, 1u, 0u) == 0);
		/* Pure-KV snapshots are cross-backend portable; unknown magics fail fast. */
		hdr.magic = kSnapMagicHip;
		std::memcpy(snap.payload.data(), &hdr, sizeof(hdr));
		CHECK(be->restore_state_snapshot_slot(0u, snap, 1u, 0u) == 0);
		hdr.magic = 0xDEADBEEFu;
		std::memcpy(snap.payload.data(), &hdr, sizeof(hdr));
		CHECK(be->restore_state_snapshot_slot(0u, snap, 1u, 0u) == -EINVAL);
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->module_unload_count == 1);

	/* Inkling 2 CUDA backend */
	reset_state();
	{
		auto ink = create_inkling2_cuda_backend(mock_path, elf_cubin.path);
		CHECK(ink != nullptr);
		CHECK(ink->kind() == BackendKind::Cuda);
		CHECK(ink->hip_alloc_fns() == nullptr);
		CHECK(get_state()->module_load_count == 1);
		CHECK(get_state()->last_module_image_len == cubin_bytes.size());
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->module_unload_count == 1);
}

void test_scheduler_single_cuda_and_graphs(const std::string &mock_path,
					   mock_cuda_state *(*get_state)(),
					   void (*reset_state)())
{
	TempFile elf_cubin;
	const std::vector<uint8_t> cubin_bytes = make_mock_elf_cubin(2048u);
	CHECK(elf_cubin.write_bytes(cubin_bytes.data(), cubin_bytes.size()));

	TempFile q3_tf;
	write_minimal_qwen3_gguf(q3_tf);

	/* 1. SingleCuda via DualGpuEngine with CUDA Graph capture/replay */
	reset_state();
	get_state()->total_vram_bytes = 24ull * 1024ull * 1024ull * 1024ull;
	{
		DualGpuEngine eng;
		EngineOptions opts;
		opts.mode               = ExecMode::SingleCuda;
		opts.model_path         = q3_tf.path;
		opts.cuda_lib_path      = mock_path;
		opts.cubin_path         = elf_cubin.path;
		opts.context_len        = 64u;
		opts.max_tokens         = 4u;
		opts.enable_cuda_graph  = true;
		opts.prefix_cache_slots = 2u;

		std::string err;
		CHECK(eng.init(opts, &err) == 0);
		CHECK(eng.options().mode == ExecMode::SingleCuda);
		CHECK(std::fabs(eng.options().cuda_vram_budget_gb - 21.0f) < 1e-4f);

		RunStats st1;
		CHECK(eng.generate({1, 2, 3}, 4u, st1, nullptr, &err) == 0);
		CHECK(st1.generated_tokens == 4u);
		CHECK(get_state()->captures >= 1);
		CHECK(get_state()->graph_launches >= 2);
		CHECK(get_state()->illegal_capture_ops == 0);

		/* Second prompt with shared prefix exercises kSnapMagicCuda snapshot restore */
		RunStats st2;
		CHECK(eng.generate({1, 2, 3, 4}, 2u, st2, nullptr, &err) == 0);
		CHECK(st2.prefix_cache_hit);
		CHECK(st2.generated_tokens == 2u);

		/* Embeddings work on SingleCuda */
		std::vector<float> emb;
		CHECK(eng.embed_sequence({1, 2, 3}, EmbedPoolMode::Mean, true, emb, &err) == 0);
		CHECK(emb.size() == eng.config().d_model);
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->live_graphs == 0);
	CHECK(get_state()->live_graph_execs == 0);

	/* 2. enable_cuda_graph = false disables capture */
	reset_state();
	{
		DualGpuEngine eng;
		EngineOptions opts;
		opts.mode               = ExecMode::SingleCuda;
		opts.model_path         = q3_tf.path;
		opts.cuda_lib_path      = mock_path;
		opts.cubin_path         = elf_cubin.path;
		opts.context_len        = 64u;
		opts.enable_cuda_graph  = false;
		opts.prefix_cache_slots = 0u;

		std::string err;
		CHECK(eng.init(opts, &err) == 0);
		RunStats st;
		CHECK(eng.generate({1, 2, 3}, 4u, st, nullptr, &err) == 0);
		CHECK(get_state()->captures == 0);
		CHECK(get_state()->graph_launches == 0);
		CHECK(get_state()->launch_count > 0);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 3. CINDER_NO_CUDA_GRAPH=1 disables capture at backend creation */
	reset_state();
	::setenv(kCudaGraphDisableEnv, "1", 1);
	CHECK(cuda_graph_disabled_by_env());
	{
		DualGpuEngine eng;
		EngineOptions opts;
		opts.mode               = ExecMode::SingleCuda;
		opts.model_path         = q3_tf.path;
		opts.cuda_lib_path      = mock_path;
		opts.cubin_path         = elf_cubin.path;
		opts.context_len        = 64u;
		opts.enable_cuda_graph  = true;
		opts.prefix_cache_slots = 0u;

		std::string err;
		CHECK(eng.init(opts, &err) == 0);
		RunStats st;
		CHECK(eng.generate({1, 2, 3}, 4u, st, nullptr, &err) == 0);
		CHECK(get_state()->captures == 0);
		CHECK(get_state()->graph_launches == 0);
		CHECK(get_state()->launch_count > 0);
	}
	::unsetenv(kCudaGraphDisableEnv);
	CHECK(!cuda_graph_disabled_by_env());
	CHECK(get_state()->active_allocs == 0);

	/* 4. Dual-GPU modes with GpuChoice::Cuda cleanly return -ENOTSUP */
	{
		struct DualCase {
			ExecMode  mode;
			GpuChoice a;
			GpuChoice b;
		};
		const DualCase cases[] = {
			{ExecMode::LayerSplit,    GpuChoice::Cuda,  GpuChoice::Metal},
			{ExecMode::LayerSplit,    GpuChoice::Metal, GpuChoice::Cuda},
			{ExecMode::ExpertSplit,   GpuChoice::Cuda,  GpuChoice::Metal},
			{ExecMode::ExpertSplit,   GpuChoice::Metal, GpuChoice::Cuda},
			{ExecMode::PrefillDecode, GpuChoice::Cuda,  GpuChoice::Metal},
			{ExecMode::PrefillDecode, GpuChoice::Metal, GpuChoice::Cuda},
			{ExecMode::Speculative,   GpuChoice::Cuda,  GpuChoice::Metal},
			{ExecMode::Speculative,   GpuChoice::Metal, GpuChoice::Cuda},
		};
		for (const auto &c : cases) {
			DualGpuEngine eng;
			EngineOptions opts;
			opts.mode          = c.mode;
			opts.model_path    = q3_tf.path;
			opts.cuda_lib_path = mock_path;
			opts.cubin_path    = elf_cubin.path;
			opts.first_gpu     = c.a;
			opts.second_gpu    = c.b;
			opts.prefill_gpu   = c.a;
			opts.decode_gpu    = c.b;
			opts.draft_gpu     = c.a;
			opts.target_gpu    = c.b;
			std::string err;
			CHECK(eng.init(opts, &err) == -ENOTSUP);
			CHECK(!err.empty());
		}
	}
}

void test_fp8_wmma_f16_fallback(const std::string &mock_path,
				mock_cuda_state *(*get_state)(),
				void (*reset_state)())
{
	TempFile elf_cubin;
	const std::vector<uint8_t> cubin_bytes = make_mock_elf_cubin(2048u);
	CHECK(elf_cubin.write_bytes(cubin_bytes.data(), cubin_bytes.size()));

	/* Minimal 1-layer Qwen3.5-MoE FP8 checkpoint with block_size=[64,64] (tile_k % 16 == 0,
	 * which uses *_wmma_fp8 when present and falls back to *_wmma_f16 when absent). */
	const uint32_t V = 32u, D = 128u, NH = 4u, NKV = 2u, HD = 32u;
	const uint32_t NE = 4u, NK = 2u, DFF_E = 64u, DFF_S = 64u;
	const uint32_t TR = 64u, TK = 64u;

	TempDir td("fp8_moe_fb");
	CHECK(!td.path.empty());
	std::mt19937 rng(4242u);

	JsonValue tc = JsonValue::make_object();
	tc["model_type"]                      = "qwen3_5_moe_text";
	tc["vocab_size"]                      = static_cast<int64_t>(V);
	tc["num_hidden_layers"]               = 1;
	tc["hidden_size"]                     = static_cast<int64_t>(D);
	tc["num_attention_heads"]             = static_cast<int64_t>(NH);
	tc["num_key_value_heads"]             = static_cast<int64_t>(NKV);
	tc["head_dim"]                        = static_cast<int64_t>(HD);
	tc["rms_norm_eps"]                    = 1e-6;
	tc["tie_word_embeddings"]             = true;
	tc["attn_output_gate"]                = true;
	tc["full_attention_interval"]         = 1;
	tc["num_experts"]                     = static_cast<int64_t>(NE);
	tc["num_experts_per_tok"]             = static_cast<int64_t>(NK);
	tc["moe_intermediate_size"]           = static_cast<int64_t>(DFF_E);
	tc["shared_expert_intermediate_size"] = static_cast<int64_t>(DFF_S);
	JsonValue lt = JsonValue::make_array();
	lt.push_back("full_attention");
	tc["layer_types"] = std::move(lt);

	JsonValue qcfg = JsonValue::make_object();
	qcfg["quant_method"] = "fp8";
	qcfg["fmt"] = "e4m3";
	JsonValue wbs = JsonValue::make_array();
	wbs.push_back(static_cast<int64_t>(TR));
	wbs.push_back(static_cast<int64_t>(TK));
	qcfg["weight_block_size"] = std::move(wbs);

	JsonValue root = JsonValue::make_object();
	root["model_type"]          = "qwen3_5_moe";
	root["quantization_config"] = std::move(qcfg);
	root["text_config"]         = std::move(tc);
	write_text_file(td.path / "config.json", json_stringify(root));
	write_tiny_tokenizer(td.path, V);

	std::vector<SfTensor> ts;
	add_f32_tensor(ts, "language_model.model.embed_tokens.weight", {V, D}, std::vector<float>(V * D, 0.05f));
	add_f32_tensor(ts, "language_model.model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	const std::string p0 = "language_model.model.layers.0.";
	add_f32_tensor(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
	add_f32_tensor(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
	add_f32_tensor(ts, p0 + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
	add_f32_tensor(ts, p0 + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
	add_fp8_2d(ts, p0 + "self_attn.q_proj", 2u * NH * HD, D, TR, TK, rng);
	add_fp8_2d(ts, p0 + "self_attn.k_proj", NKV * HD, D, TR, TK, rng);
	add_fp8_2d(ts, p0 + "self_attn.v_proj", NKV * HD, D, TR, TK, rng);
	add_fp8_2d(ts, p0 + "self_attn.o_proj", D, NH * HD, TR, TK, rng);
	add_f32_tensor(ts, p0 + "mlp.gate.weight", {NE, D}, std::vector<float>(NE * D, 0.02f));
	add_fp8_3d(ts, p0 + "mlp.switch_mlp.gate_proj", NE, DFF_E, D, TR, TK, rng);
	add_fp8_3d(ts, p0 + "mlp.switch_mlp.up_proj", NE, DFF_E, D, TR, TK, rng);
	add_fp8_3d(ts, p0 + "mlp.switch_mlp.down_proj", NE, D, DFF_E, TR, TK, rng);
	add_f32_tensor(ts, p0 + "mlp.shared_expert_gate.weight", {1u, D}, std::vector<float>(D, 0.01f));
	add_fp8_2d(ts, p0 + "mlp.shared_expert.gate_proj", DFF_S, D, TR, TK, rng);
	add_fp8_2d(ts, p0 + "mlp.shared_expert.up_proj", DFF_S, D, TR, TK, rng);
	add_fp8_2d(ts, p0 + "mlp.shared_expert.down_proj", D, DFF_S, TR, TK, rng);
	write_safetensors(td.path / "model.safetensors", ts);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0);
	ModelConfig mcfg;
	CHECK(store->parse_model_config(mcfg, &err) == 0);

	/* Simulate sm_86: omit matmul_fp8_wmma_fp8 & moe_grouped_*_fp8_wmma_fp8 */
	reset_state();
	get_state()->omit_fp8_wmma_fp8 = 1;
	{
		auto be = create_cuda_backend(mock_path, elf_cubin.path);
		CHECK(be != nullptr);
		CHECK(be->load_model(*store, mcfg, 0u, 1u, true, true) == 0);
		CHECK(be->alloc_state(32u) == 0);

		const int32_t toks[8] = {1, 2, 3, 4, 5, 6, 7, 8};
		std::vector<float> logits(V, 0.0f);
		CHECK(be->embed_tokens(toks, 8u) == 0);
		CHECK(be->run_layer_range(0u, 1u, 0u, 8u) == 0);
		CHECK(be->final_norm_and_lm_head(8u, true, logits.data()) == 0);
		CHECK(be->sync() == 0);

		const mock_cuda_state *st = get_state();
		CHECK(has_launch_named(st, "matmul_fp8_wmma_f16"));
		CHECK(has_launch_named(st, "moe_grouped_gate_up_swiglu_fp8_wmma_f16"));
		CHECK(has_launch_named(st, "moe_grouped_down_fp8_wmma_f16"));
		CHECK(!has_launch_named(st, "matmul_fp8_wmma_fp8"));
		CHECK(!has_launch_named(st, "moe_grouped_gate_up_swiglu_fp8_wmma_fp8"));
		CHECK(!has_launch_named(st, "moe_grouped_down_fp8_wmma_fp8"));
	}
	CHECK(get_state()->active_allocs == 0);

	/* Transport / OOM errors on optional *_wmma_fp8 must fail fast, NOT silently fall back. */
	for (int err_code : {-EIO, -ENOMEM, -EPIPE}) {
		reset_state();
		mock_cuda_state *st = get_state();
		std::snprintf(st->fail_get_fn_name, sizeof(st->fail_get_fn_name), "%s", "matmul_fp8_wmma_fp8");
		st->fail_get_fn_err = err_code;
		CHECK(create_cuda_backend(mock_path, elf_cubin.path) == nullptr);
		CHECK(st->active_allocs == 0);
		CHECK(create_inkling2_cuda_backend(mock_path, elf_cubin.path) == nullptr);
		CHECK(st->active_allocs == 0);
	}

	/* Missing required kernels ("rmsnorm" / quant kernels) must fail fast too. */
	for (const char *req_name : {"rmsnorm", "matmul_fp8_wmma_f16"}) {
		reset_state();
		mock_cuda_state *st = get_state();
		std::snprintf(st->fail_get_fn_name, sizeof(st->fail_get_fn_name), "%s", req_name);
		st->fail_get_fn_err = -ENOENT;
		CHECK(create_cuda_backend(mock_path, elf_cubin.path) == nullptr);
		CHECK(st->active_allocs == 0);
	}
}

void test_cuda_kv_recurrent_compression(const std::string &mock_path,
					mock_cuda_state *(*get_state)(),
					void (*reset_state)())
{
	TempFile elf_cubin;
	const std::vector<uint8_t> cubin_bytes = make_mock_elf_cubin(2048u);
	CHECK(elf_cubin.write_bytes(cubin_bytes.data(), cubin_bytes.size()));

	TempFile q3_tf;
	write_minimal_qwen3_gguf(q3_tf, 64u, 128u, 256u);
	GgufFile    gguf;
	ModelConfig cfg;
	CHECK(gguf.open(q3_tf.path) == 0);
	CHECK(gguf.parse_model_config(cfg) == 0);

	/* 1. All 4 new KV formats + mixed TQ4/TQ3 allocate & run on CUDA mock */
	reset_state();
	{
		auto cu = create_cuda_backend(mock_path, elf_cubin.path);
		CHECK(cu != nullptr);
		CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		for (KvCacheType kt : {KvCacheType::BF16, KvCacheType::F8_E4M3, KvCacheType::TQ4, KvCacheType::TQ3}) {
			CHECK(cu->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, kt, kt}) == 0);
			const KvPoolStats ks = cu->kv_pool_stats();
			CHECK(ks.kv_type_k == kt && ks.kv_type_v == kt);
			CHECK(cu->layer_state_bytes(0u, 8u) == 8u * cfg.n_kv_heads * 2u * kv_row_bytes(kt, 64u));
		}
		CHECK(cu->alloc_state_paged(KvPoolConfig{
			64u, 2u, 64u, KvCacheType::TQ4, KvCacheType::TQ3,
			RecurrentStateFormat::Bf16, RecurrentStateFormat::Q8_0,
		}) == 0);
		const std::vector<int32_t> prompt = {1, 2, 3, 4};
		CHECK(cu->embed_tokens(prompt.data(), 4u) == 0);
		CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u) == 0);
		const int32_t dec = 5;
		CHECK(cu->embed_tokens(&dec, 1u) == 0);
		CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 4u, 1u) == 0);

		StateSnapshot snap;
		CHECK(cu->capture_state_snapshot_slot(0u, 5u, 0u, snap) == 0);
		StateSnapshotHeader hdr{};
		CHECK(snap.payload.size() >= sizeof(hdr));
		std::memcpy(&hdr, snap.payload.data(), sizeof(hdr));
		CHECK(hdr.magic == kSnapMagicCuda && hdr.version == 2u);
		CHECK(hdr.kv_type_k == static_cast<uint32_t>(KvCacheType::TQ4));
		CHECK(hdr.kv_type_v == static_cast<uint32_t>(KvCacheType::TQ3));
		CHECK(cu->restore_state_snapshot_slot(1u, snap, 5u, 0u) == 0);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 2. CUDA Graph capture/replay over TQ4/TQ3 KV cache via DualGpuEngine */
	reset_state();
	get_state()->total_vram_bytes = 24ull * 1024ull * 1024ull * 1024ull;
	::unsetenv(kCudaGraphDisableEnv);
	{
		DualGpuEngine eng;
		EngineOptions opts;
		opts.mode               = ExecMode::SingleCuda;
		opts.model_path         = q3_tf.path;
		opts.cuda_lib_path      = mock_path;
		opts.cubin_path         = elf_cubin.path;
		opts.context_len        = 64u;
		opts.max_tokens         = 4u;
		opts.enable_cuda_graph  = true;
		opts.kv_type_k          = KvCacheType::TQ4;
		opts.kv_type_v          = KvCacheType::TQ3;
		std::string err;
		CHECK(eng.init(opts, &err) == 0);
		RunStats st;
		CHECK(eng.generate({1, 2, 3}, 4u, st, nullptr, &err) == 0);
		CHECK(st.generated_tokens == 4u);
		CHECK(get_state()->captures >= 1);
		CHECK(get_state()->graph_launches >= 2);
		CHECK(get_state()->illegal_capture_ops == 0);
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->live_graph_execs == 0);
}

int count_cuda_launches(const mock_cuda_state *s, const char *name)
{
	int n = 0;
	for (int i = 0; i < s->launch_log_count; i++) {
		if (std::strcmp(s->launch_log[i].name, name) == 0)
			n++;
	}
	return n;
}

/* Gemma 2 / Gemma 3 on CudaBackend: vec_scale, geglu_mul and logit_softcap resolve and run through decode + prefill. */
void test_cuda_gemma_2_3_smoke(const std::string &mock_path, mock_cuda_state *(*get_state)(),
                               void (*reset_state)())
{
	TempFile elf_cubin;
	const std::vector<uint8_t> cubin_bytes = make_mock_elf_cubin(2048u);
	CHECK(elf_cubin.write_bytes(cubin_bytes.data(), cubin_bytes.size()));
	::setenv(kCudaGraphDisableEnv, "1", 1);

	for (const bool gemma3 : {false, true}) {
		TempFile tf;
		write_minimal_qwen3_gguf(tf, 16u, 32u, 64u, gemma3 ? 3u : 1u);
		GgufFile gguf;
		ModelConfig cfg;
		CHECK(gguf.open(tf.path) == 0);
		CHECK(gguf.parse_model_config(cfg) == 0);
		cfg.arch = ArchKind::Gemma;
		cfg.embed_scale = std::sqrt(static_cast<float>(cfg.d_model));
		cfg.has_post_norms = true;
		cfg.has_qk_norm = gemma3;
		cfg.ffn_act = FfnActivation::GeGluTanh;
		cfg.rope_neox = true;
		cfg.attn_scale_override = 1.0f / std::sqrt(12.0f);
		cfg.attn_logit_softcap = gemma3 ? 0.0f : 50.0f;
		cfg.final_logit_softcap = gemma3 ? 0.0f : 30.0f;

		reset_state();
		mock_cuda_state *st = get_state();
		{
			auto cu = create_cuda_backend(mock_path, elf_cubin.path);
			CHECK(cu != nullptr);
			CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
			CHECK(cu->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, KvCacheType::F16,
			                                         KvCacheType::F16}) == 0);

			st->launch_log_count = 0;
			const std::vector<int32_t> prompt = {1, 2, 3, 4, 5};
			std::vector<float> logits(cfg.vocab_size, 0.0f);
			CHECK(cu->embed_tokens(prompt.data(), 5u) == 0);
			CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 5u) == 0);
			CHECK(cu->final_norm_and_lm_head(5u, true, logits.data()) == 0);
			const int32_t dec = 6;
			CHECK(cu->embed_tokens(&dec, 1u) == 0);
			CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 5u, 1u) == 0);
			CHECK(cu->final_norm_and_lm_head(1u, true, logits.data()) == 0);
			std::vector<float> hidden(cfg.d_model, 0.0f);
			CHECK(cu->extract_last_hidden(1u, hidden.data()) == 0);

			CHECK(count_cuda_launches(st, "vec_scale") == 2);
			CHECK(count_cuda_launches(st, "geglu_mul") ==
			      2 * static_cast<int>(cfg.n_layers));
			CHECK(count_cuda_launches(st, "swiglu_mul") == 0);
			/* Final soft-cap runs once per lm head (Gemma 2) and never for extract_last_hidden. */
			CHECK(count_cuda_launches(st, "logit_softcap") == (gemma3 ? 0 : 2));
		}
		CHECK(st->active_allocs == 0);
	}
	::unsetenv(kCudaGraphDisableEnv);
}

int count_cuda_graph_nodes(const mock_cuda_state *s, const char *name)
{
	int n = 0;
	for (int i = 0; i < s->graph_node_log_count; i++) {
		if (std::strcmp(s->graph_node_log[i].name, name) == 0)
			n++;
	}
	return n;
}

void write_minimal_phi3_gguf(const TempFile &tf)
{
	cinder::test_synth::MiniGgufWriter w;
	const uint32_t d = 32u, d_ff = 64u, nh = 4u, nkv = 2u, hd = 16u, rdim = 8u;
	const uint32_t vocab = 16u, n_layers = 2u, orig_ctx = 64u, max_seq = 128u;
	const uint32_t q_dim = nh * hd, kv_dim = nkv * hd;

	w.add_str("general.architecture", "phi3");
	w.add_u32("phi3.context_length", max_seq);
	w.add_u32("phi3.embedding_length", d);
	w.add_u32("phi3.block_count", n_layers);
	w.add_u32("phi3.feed_forward_length", d_ff);
	w.add_u32("phi3.attention.head_count", nh);
	w.add_u32("phi3.attention.head_count_kv", nkv);
	w.add_u32("phi3.attention.key_length", hd);
	w.add_u32("phi3.rope.dimension_count", rdim);
	w.add_f32("phi3.attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32("phi3.rope.freq_base", 10000.0f);
	w.add_u32("phi3.rope.scaling.original_context_length", orig_ctx);
	w.add_str("tokenizer.ggml.model", "gpt2");
	std::vector<std::string> toks(vocab);
	for (uint32_t i = 0u; i < vocab; i++)
		toks[i] = "t" + std::to_string(i);
	w.add_str_arr("tokenizer.ggml.tokens", toks);

	std::mt19937 rng(4242u);
	w.add_f32_tensor("token_embd.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, static_cast<size_t>(d) * vocab, 0.2f));
	w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
	w.add_f32_tensor("output.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, static_cast<size_t>(d) * vocab, 0.2f));
	w.add_f32_tensor("rope_factors_short.weight", {rdim / 2u}, {1.0f, 1.5f, 2.0f, 2.5f});
	w.add_f32_tensor("rope_factors_long.weight", {rdim / 2u}, {2.0f, 4.0f, 8.0f, 16.0f});

	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(
			p + "attn_qkv.weight", {d, q_dim + 2u * kv_dim},
			cinder::test_synth::rvec(
				rng, static_cast<size_t>(d) * (q_dim + 2u * kv_dim), 0.1f));
		w.add_f32_tensor(p + "attn_qkv.bias", {q_dim + 2u * kv_dim},
		                 cinder::test_synth::rvec(rng, q_dim + 2u * kv_dim, 0.05f));
		w.add_f32_tensor(
			p + "attn_output.weight", {q_dim, d},
			cinder::test_synth::rvec(rng, static_cast<size_t>(q_dim) * d, 0.1f));
		w.add_f32_tensor(p + "attn_output.bias", {d},
		                 cinder::test_synth::rvec(rng, d, 0.05f));
		w.add_f32_tensor(
			p + "ffn_up.weight", {d, 2u * d_ff},
			cinder::test_synth::rvec(rng, static_cast<size_t>(d) * 2u * d_ff, 0.1f));
		w.add_f32_tensor(
			p + "ffn_down.weight", {d_ff, d},
			cinder::test_synth::rvec(rng, static_cast<size_t>(d_ff) * d, 0.1f));
		w.add_f32_tensor(p + "ffn_down.bias", {d}, cinder::test_synth::rvec(rng, d, 0.05f));
	}
	CHECK(w.write(tf.path));
}

/* Phi-3 / Phi-4 on CudaBackend: fused QKV, fused gate_up, LongRoPE, and CUDA Graph capture/replay. */
void test_cuda_phi3_smoke(const std::string &mock_path, mock_cuda_state *(*get_state)(),
                          void (*reset_state)())
{
	TempFile elf_cubin;
	const std::vector<uint8_t> cubin_bytes = make_mock_elf_cubin(2048u);
	CHECK(elf_cubin.write_bytes(cubin_bytes.data(), cubin_bytes.size()));

	TempFile tf;
	write_minimal_phi3_gguf(tf);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK(gguf.open(tf.path) == 0);
	CHECK(gguf.parse_model_config(cfg) == 0);
	CHECK(cfg.arch == ArchKind::Phi3);
	CHECK(cfg.rope_scaling.type == RopeScalingType::LongRope);

	const int L = static_cast<int>(cfg.n_layers);

	/* 1. Eager prefill + decode + LongRoPE regime re-alloc. */
	::setenv(kCudaGraphDisableEnv, "1", 1);
	reset_state();
	{
		auto cu = create_cuda_backend(mock_path, elf_cubin.path);
		CHECK(cu != nullptr);
		CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(cu->alloc_state_paged(
			      KvPoolConfig{32u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}) == 0);

		mock_cuda_state *st = get_state();
		st->launch_log_count = 0;
		const std::vector<int32_t> prompt = {1, 2, 3, 4};
		std::vector<float> logits(cfg.vocab_size, 0.0f);
		CHECK(cu->embed_tokens(prompt.data(), 4u) == 0);
		CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u) == 0);
		CHECK(cu->final_norm_and_lm_head(4u, true, logits.data()) == 0);
		const int32_t dec = 5;
		CHECK(cu->embed_tokens(&dec, 1u) == 0);
		CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 4u, 1u) == 0);
		CHECK(cu->final_norm_and_lm_head(1u, true, logits.data()) == 0);

		CHECK(count_cuda_launches(st, "split_qkv_rows") == 2 * L);
		CHECK(count_cuda_launches(st, "geglu_mul_rows_f32") == 2 * L);
		CHECK(count_cuda_launches(st, "swiglu_mul") == 0);

		/* Long regime re-allocation (> orig_ctx = 64). */
		CHECK(cu->alloc_state_paged(KvPoolConfig{128u, 2u, 256u, KvCacheType::F16,
		                                         KvCacheType::F16}) == 0);
		st->launch_log_count = 0;
		CHECK(cu->embed_tokens(&dec, 1u) == 0);
		CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0);
		CHECK(count_cuda_launches(st, "split_qkv_rows") == L);
		CHECK(count_cuda_launches(st, "geglu_mul_rows_f32") == L);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 2. CUDA Graph capture and replay. */
	::unsetenv(kCudaGraphDisableEnv);
	reset_state();
	{
		auto cu = create_cuda_backend(mock_path, elf_cubin.path);
		CHECK(cu != nullptr);
		CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(cu->alloc_state_paged(KvPoolConfig{128u, 2u, 256u, KvCacheType::F16,
		                                         KvCacheType::F16}) == 0);
		for (uint32_t pos = 0u; pos < 3u; pos++) {
			const int32_t tok = static_cast<int32_t>(pos + 1u);
			std::vector<float> logits(cfg.vocab_size, 0.0f);
			CHECK(cu->embed_tokens(&tok, 1u) == 0);
			CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) == 0);
			CHECK(cu->final_norm_and_lm_head(1u, true, logits.data()) == 0);
		}
		const mock_cuda_state *st = get_state();
		CHECK(st->captures == 1);
		CHECK(st->graph_launches == 3);
		CHECK(st->illegal_capture_ops == 0);
		CHECK(count_cuda_graph_nodes(st, "split_qkv_rows") == L);
		CHECK(count_cuda_graph_nodes(st, "geglu_mul_rows_f32") == L);
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->live_graphs == 0);
	CHECK(get_state()->live_graph_execs == 0);
}

/* OpenAI gpt-oss on CudaBackend: attention sinks, router bias, GptOssSwiGlu fused/split, and eager graph fallback. */
void test_cuda_gptoss_smoke(const std::string &mock_path, mock_cuda_state *(*get_state)(),
                            void (*reset_state)())
{
	TempFile elf_cubin;
	const std::vector<uint8_t> cubin_bytes = make_mock_elf_cubin(2048u);
	CHECK(elf_cubin.write_bytes(cubin_bytes.data(), cubin_bytes.size()));

	TempFile tf;
	const uint32_t vocab = 32u, n_layers = 2u, d = 64u, d_ff_exp = 64u;
	const uint32_t nh = 4u, nkv = 2u, hd = 64u;
	const uint32_t n_exp = 4u, top_k = 2u;
	const uint32_t q_dim = nh * hd;
	const uint32_t kv_dim = nkv * hd;
	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "gpt-oss");
	w.add_u32("gpt-oss.context_length", 128u);
	w.add_u32("gpt-oss.embedding_length", d);
	w.add_u32("gpt-oss.block_count", n_layers);
	w.add_u32("gpt-oss.feed_forward_length", d_ff_exp);
	w.add_u32("gpt-oss.expert_count", n_exp);
	w.add_u32("gpt-oss.expert_used_count", top_k);
	w.add_u32("gpt-oss.attention.head_count", nh);
	w.add_u32("gpt-oss.attention.head_count_kv", nkv);
	w.add_u32("gpt-oss.attention.key_length", hd);
	w.add_u32("gpt-oss.attention.sliding_window", 16u);
	w.add_f32("gpt-oss.attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32("gpt-oss.rope.freq_base", 150000.0f);
	w.add_f32("gpt-oss.swiglu_limit", 7.0f);
	std::mt19937 rng(7070u);
	w.add_f32_tensor("token_embd.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
	w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
	w.add_f32_tensor("output.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "attn_q.weight", {d, q_dim},
		                 cinder::test_synth::rvec(rng, d * q_dim, 0.1f));
		w.add_f32_tensor(p + "attn_k.weight", {d, kv_dim},
		                 cinder::test_synth::rvec(rng, d * kv_dim, 0.1f));
		w.add_f32_tensor(p + "attn_v.weight", {d, kv_dim},
		                 cinder::test_synth::rvec(rng, d * kv_dim, 0.1f));
		w.add_f32_tensor(p + "attn_output.weight", {q_dim, d},
		                 cinder::test_synth::rvec(rng, q_dim * d, 0.1f));
		w.add_f32_tensor(p + "attn_sinks.weight", {nh},
		                 cinder::test_synth::rvec(rng, nh, 0.5f));
		w.add_f32_tensor(p + "ffn_gate_inp.weight", {d, n_exp},
		                 cinder::test_synth::rvec(rng, d * n_exp, 0.1f));
		w.add_f32_tensor(p + "ffn_gate_inp.bias", {n_exp},
		                 cinder::test_synth::rvec(rng, n_exp, 0.2f));
		w.add_f32_tensor(p + "ffn_gate_up_exps.weight", {d, 2u * d_ff_exp, n_exp},
		                 cinder::test_synth::rvec(rng, n_exp * 2u * d_ff_exp * d, 0.1f));
		w.add_f32_tensor(p + "ffn_gate_up_exps.bias", {2u * d_ff_exp, n_exp},
		                 cinder::test_synth::rvec(rng, n_exp * 2u * d_ff_exp, 0.2f));
		w.add_f32_tensor(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp},
		                 cinder::test_synth::rvec(rng, n_exp * d * d_ff_exp, 0.1f));
		w.add_f32_tensor(p + "ffn_down_exps.bias", {d, n_exp},
		                 cinder::test_synth::rvec(rng, n_exp * d, 0.2f));
	}
	CHECK(w.write(tf.path));

	GgufFile gguf;
	ModelConfig cfg;
	CHECK(gguf.open(tf.path) == 0);
	CHECK(gguf.parse_model_config(cfg) == 0);
	CHECK(cfg.arch == ArchKind::GptOss);

	/* 1. Eager prefill & decode dispatches gpt_oss_swiglu_fused. */
	::setenv(kCudaGraphDisableEnv, "1", 1);
	reset_state();
	{
		auto cu = create_cuda_backend(mock_path, elf_cubin.path);
		CHECK(cu != nullptr);
		CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(cu->alloc_state_paged(KvPoolConfig{128u, 2u, 256u, KvCacheType::F16,
		                                         KvCacheType::F16}) == 0);

		mock_cuda_state *st = get_state();
		st->launch_log_count = 0;
		const std::vector<int32_t> prompt(16u, 2);
		std::vector<float> logits(cfg.vocab_size, 0.0f);
		CHECK(cu->embed_tokens(prompt.data(), 16u) == 0);
		CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 16u) == 0);
		CHECK(cu->final_norm_and_lm_head(16u, true, logits.data()) == 0);
		CHECK(count_cuda_launches(st, "gqa_attention_paged_flash_d64") == 2);
		CHECK(count_cuda_launches(st, "gpt_oss_swiglu_fused") == 2);

		const int32_t dec = 3;
		CHECK(cu->embed_tokens(&dec, 1u) == 0);
		CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 16u, 1u) == 0);
		CHECK(count_cuda_launches(st, "gpt_oss_swiglu_fused") == 4);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 2. With CUDA Graphs enabled, limited MoE falls back to eager cleanly with 0 illegal_capture_ops,
	 *    while non-limited sinks+router captures gqa_attention_paged_ind cleanly. */
	::unsetenv(kCudaGraphDisableEnv);
	reset_state();
	{
		auto cu = create_cuda_backend(mock_path, elf_cubin.path);
		CHECK(cu != nullptr);
		CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(cu->alloc_state_paged(KvPoolConfig{128u, 2u, 256u, KvCacheType::F16,
		                                         KvCacheType::F16}) == 0);
		const int32_t dec = 3;
		CHECK(cu->embed_tokens(&dec, 1u) == 0);
		CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0);
		CHECK(get_state()->captures == 0);
		CHECK(get_state()->illegal_capture_ops == 0);
	}
	CHECK(get_state()->active_allocs == 0);
}

void test_cuda_llama4_smoke(const std::string &mock_path, mock_cuda_state *(*get_state)(),
                            void (*reset_state)())
{
	TempFile elf_cubin;
	std::vector<uint8_t> elf_data(128u, 0u);
	elf_data[0] = 0x7Fu;
	elf_data[1] = 'E';
	elf_data[2] = 'L';
	elf_data[3] = 'F';
	CHECK(elf_cubin.write_bytes(elf_data.data(), elf_data.size()));

	const uint32_t d = 64u, d_ff = 96u, d_ff_exp = 64u, nh = 4u, nkv = 2u, hd = 64u;
	const uint32_t vocab = 32u, n_layers = 4u, n_exp = 4u, top_k = 1u;
	const uint32_t q_dim = nh * hd, kv_dim = nkv * hd;
	TempFile tf;
	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "llama4");
	w.add_u32("llama4.context_length", 16384u);
	w.add_u32("llama4.embedding_length", d);
	w.add_u32("llama4.block_count", n_layers);
	w.add_u32("llama4.feed_forward_length", d_ff);
	w.add_u32("llama4.expert_feed_forward_length", d_ff_exp);
	w.add_u32("llama4.expert_count", n_exp);
	w.add_u32("llama4.expert_used_count", top_k);
	w.add_u32("llama4.attention.head_count", nh);
	w.add_u32("llama4.attention.head_count_kv", nkv);
	w.add_u32("llama4.attention.key_length", hd);
	w.add_u32("llama4.attention.sliding_window", 4u);
	w.add_u32("llama4.no_rope_layer_interval", 4u);
	w.add_u32("llama4.interleave_moe_layer_step", 2u);
	w.add_u32("llama4.use_qk_norm", 1u);
	w.add_f32("llama4.attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32("llama4.rope.freq_base", 500000.0f);
	w.add_f32("llama4.attention.temperature_tuning_scale", 0.1f);
	w.add_f32("llama4.attention.temperature_tuning_floor_scale", 8192.0f);

	std::mt19937 rng(4242u);
	w.add_f32_tensor("token_embd.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
	w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
	w.add_f32_tensor("output.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "attn_q.weight", {d, q_dim},
		                 cinder::test_synth::rvec(rng, d * q_dim, 0.1f));
		w.add_f32_tensor(p + "attn_k.weight", {d, kv_dim},
		                 cinder::test_synth::rvec(rng, d * kv_dim, 0.1f));
		w.add_f32_tensor(p + "attn_v.weight", {d, kv_dim},
		                 cinder::test_synth::rvec(rng, d * kv_dim, 0.1f));
		w.add_f32_tensor(p + "attn_output.weight", {q_dim, d},
		                 cinder::test_synth::rvec(rng, q_dim * d, 0.1f));
		if ((l % 2u) == 1u) {
			w.add_f32_tensor(p + "ffn_gate_inp.weight", {d, n_exp},
			                 cinder::test_synth::rvec(rng, d * n_exp, 0.1f));
			w.add_f32_tensor(
				p + "ffn_gate_up_exps.weight", {d, 2u * d_ff_exp, n_exp},
				cinder::test_synth::rvec(rng, n_exp * 2u * d_ff_exp * d, 0.1f));
			w.add_f32_tensor(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp},
			                 cinder::test_synth::rvec(rng, n_exp * d * d_ff_exp, 0.1f));
		} else {
			w.add_f32_tensor(p + "ffn_gate.weight", {d, d_ff},
			                 cinder::test_synth::rvec(rng, d * d_ff, 0.1f));
			w.add_f32_tensor(p + "ffn_up.weight", {d, d_ff},
			                 cinder::test_synth::rvec(rng, d * d_ff, 0.1f));
			w.add_f32_tensor(p + "ffn_down.weight", {d_ff, d},
			                 cinder::test_synth::rvec(rng, d_ff * d, 0.1f));
		}
	}
	CHECK(w.write(tf.path));

	GgufFile gguf;
	ModelConfig cfg;
	CHECK(gguf.open(tf.path) == 0);
	CHECK(gguf.parse_model_config(cfg) == 0);
	CHECK(cfg.arch == ArchKind::Llama4);

	/* 1. Eager prefill, decode & batched decode. */
	::setenv(kCudaGraphDisableEnv, "1", 1);
	reset_state();
	{
		auto cu = create_cuda_backend(mock_path, elf_cubin.path);
		CHECK(cu != nullptr);
		CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(cu->alloc_state_paged(KvPoolConfig{128u, 2u, 256u, KvCacheType::F16,
		                                         KvCacheType::F16}) == 0);

		mock_cuda_state *st = get_state();
		st->launch_log_count = 0;
		const std::vector<int32_t> prompt(16u, 2);
		CHECK(cu->embed_tokens(prompt.data(), 16u) == 0);
		CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 16u) == 0);
		CHECK(count_cuda_launches(st, "gqa_attention_paged_flash_d64") == 4);
		CHECK(count_cuda_launches(st, "rope_apply") == 6);
		CHECK(count_cuda_launches(st, "q_temp_scale") == 1);
		CHECK(count_cuda_launches(st, "moe_scale_rows") == 2);

		st->launch_log_count = 0;
		const int32_t dec = 3;
		CHECK(cu->embed_tokens(&dec, 1u) == 0);
		CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 16u, 1u) == 0);
		CHECK(count_cuda_launches(st, "gqa_attention_paged") == 4);
		CHECK(count_cuda_launches(st, "rope_apply") == 6);
		CHECK(count_cuda_launches(st, "q_temp_scale") == 1);
		CHECK(count_cuda_launches(st, "moe_scale_x_slots") == 2);

		st->launch_log_count = 0;
		const int32_t btoks[2] = {4, 5};
		const BatchItem bitems[2] = {{0u, 17u}, {1u, 0u}};
		CHECK(cu->reserve_batch_kv_blocks(bitems, 2u) == 0);
		CHECK(cu->embed_tokens(btoks, 2u) == 0);
		CHECK(cu->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0);
		CHECK(count_cuda_launches(st, "rope_apply_batched") == 6);
		CHECK(count_cuda_launches(st, "q_temp_scale") == 1);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 2. CUDA Graph decode capture & replay preserves graph eligibility for Llama 4 and Mistral 3. */
	::unsetenv(kCudaGraphDisableEnv);
	reset_state();
	{
		auto cu = create_cuda_backend(mock_path, elf_cubin.path);
		CHECK(cu != nullptr);
		CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(cu->alloc_state_paged(KvPoolConfig{128u, 1u, 128u, KvCacheType::F16,
		                                         KvCacheType::F16}) == 0);
		for (uint32_t p = 0u; p < 3u; p++) {
			const int32_t dec = static_cast<int32_t>(p + 1u);
			CHECK(cu->embed_tokens(&dec, 1u) == 0);
			CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, p, 1u) == 0);
		}
		mock_cuda_state *st = get_state();
		CHECK(st->captures == 1);
		CHECK(st->graph_launches == 3);
		CHECK(st->illegal_capture_ops == 0);
		CHECK(count_cuda_graph_nodes(st, "rope_apply_ind") == 6);
		CHECK(count_cuda_graph_nodes(st, "q_temp_scale_ind") == 1);
		CHECK(count_cuda_graph_nodes(st, "gqa_attention_paged_ind") == 4);
		CHECK(count_cuda_graph_nodes(st, "moe_scale_x_slots") == 2);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 3. Mistral 3 all-layer temperature scaling (attn_temp_nope_only == false). */
	ModelConfig m3_cfg = cfg;
	m3_cfg.arch = ArchKind::Mistral;
	m3_cfg.layer_use_rope.clear();
	m3_cfg.qk_norm_weightless = false;
	m3_cfg.swa_is_chunked = false;
	m3_cfg.attn_temp_pos_offset = 0.0f;
	m3_cfg.attn_temp_nope_only = false;
	reset_state();
	{
		auto cu = create_cuda_backend(mock_path, elf_cubin.path);
		CHECK(cu != nullptr);
		CHECK(cu->load_model(gguf, m3_cfg, 0u, m3_cfg.n_layers, true, true) == 0);
		CHECK(cu->alloc_state_paged(KvPoolConfig{128u, 1u, 128u, KvCacheType::F16,
		                                         KvCacheType::F16}) == 0);
		const int32_t dec = 2;
		CHECK(cu->embed_tokens(&dec, 1u) == 0);
		CHECK(cu->run_layer_range_slot(0u, m3_cfg.n_layers, 0u, 0u, 1u) == 0);
		mock_cuda_state *st = get_state();
		CHECK(st->captures == 1);
		CHECK(count_cuda_graph_nodes(st, "rope_apply_ind") == 8);
		CHECK(count_cuda_graph_nodes(st, "q_temp_scale_ind") == 4);
	}
	CHECK(get_state()->active_allocs == 0);
}

void test_cuda_gemma4_smoke(const std::string &mock_path, mock_cuda_state *(*get_state)(),
                            void (*reset_state)())
{
	TempFile elf_cubin;
	std::vector<uint8_t> elf_data(128u, 0u);
	elf_data[0] = 0x7Fu;
	elf_data[1] = 'E';
	elf_data[2] = 'L';
	elf_data[3] = 'F';
	CHECK(elf_cubin.write_bytes(elf_data.data(), elf_data.size()));

	/* 1. E2B/E4B: hd=512 global + hd=256 SWA, KV sharing, k_eq_v, token PLE, CUDA Graph capture. */
	{
		const uint32_t d = 128u, nh = 4u, swa_hd = 256u, full_hd = 512u;
		const uint32_t ple_dim = 16u, vocab = 32u, n_layers = 4u;
		TempFile tf;
		cinder::test_synth::MiniGgufWriter w;
		w.add_str("general.architecture", "gemma4");
		w.add_u32("gemma4.context_length", 128u);
		w.add_u32("gemma4.embedding_length", d);
		w.add_u32("gemma4.block_count", n_layers);
		w.add_u32("gemma4.attention.head_count", nh);
		w.add_u32_arr("gemma4.attention.head_count_kv", {2u, 1u, 2u, 1u});
		w.add_u32("gemma4.attention.key_length", full_hd);
		w.add_u32("gemma4.attention.key_length_swa", swa_hd);
		w.add_u32("gemma4.attention.sliding_window", 4u);
		w.add_u32_arr("gemma4.attention.sliding_window_pattern", {1u, 0u, 1u, 0u});
		w.add_u32("gemma4.attention.shared_kv_layers", 2u);
		w.add_u32_arr("gemma4.feed_forward_length", {128u, 128u, 256u, 256u});
		w.add_u32("gemma4.embedding_length_per_layer_input", ple_dim);
		w.add_u32("gemma4.rope.dimension_count", full_hd);
		w.add_f32("gemma4.rope.freq_base", 1000000.0f);
		w.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
		w.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);

		std::mt19937 rng(7070u);
		w.add_f32_tensor("token_embd.weight", {d, vocab},
		                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
		w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor("output.weight", {d, vocab},
		                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
		w.add_f32_tensor("per_layer_token_embd.weight", {n_layers * ple_dim, vocab},
		                 cinder::test_synth::rvec(rng, n_layers * ple_dim * vocab, 0.1f));
		w.add_f32_tensor("per_layer_model_proj.weight", {d, n_layers * ple_dim},
		                 cinder::test_synth::rvec(rng, d * n_layers * ple_dim, 0.1f));
		w.add_f32_tensor("per_layer_proj_norm.weight", {ple_dim},
		                 std::vector<float>(ple_dim, 1.0f));

		for (uint32_t l = 0u; l < n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			const bool is_swa = (l % 2u) == 0u;
			const bool owns_kv = (l < 2u);
			const uint32_t hd = is_swa ? swa_hd : full_hd;
			const uint32_t kvh = is_swa ? 2u : 1u;
			const uint32_t d_ff = (l >= 2u) ? 256u : 128u;
			w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "attn_post_norm.weight", {d},
			                 std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "ffn_norm.weight", {d}, std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "ffn_post_norm.weight", {d},
			                 std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "attn_q.weight", {d, nh * hd},
			                 cinder::test_synth::rvec(rng, d * nh * hd, 0.05f));
			w.add_f32_tensor(p + "attn_q_norm.weight", {hd},
			                 std::vector<float>(hd, 1.0f));
			if (owns_kv) {
				w.add_f32_tensor(
					p + "attn_k.weight", {d, kvh * hd},
					cinder::test_synth::rvec(rng, d * kvh * hd, 0.05f));
				w.add_f32_tensor(p + "attn_k_norm.weight", {hd},
				                 std::vector<float>(hd, 1.0f));
				if (is_swa) {
					w.add_f32_tensor(
						p + "attn_v.weight", {d, kvh * hd},
						cinder::test_synth::rvec(rng, d * kvh * hd, 0.05f));
				}
			}
			w.add_f32_tensor(p + "attn_output.weight", {nh * hd, d},
			                 cinder::test_synth::rvec(rng, nh * hd * d, 0.05f));
			w.add_f32_tensor(p + "ffn_gate.weight", {d, d_ff},
			                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
			w.add_f32_tensor(p + "ffn_up.weight", {d, d_ff},
			                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
			w.add_f32_tensor(p + "ffn_down.weight", {d_ff, d},
			                 cinder::test_synth::rvec(rng, d_ff * d, 0.05f));
			w.add_f32_tensor(p + "inp_gate.weight", {d, ple_dim},
			                 cinder::test_synth::rvec(rng, d * ple_dim, 0.05f));
			w.add_f32_tensor(p + "proj.weight", {ple_dim, d},
			                 cinder::test_synth::rvec(rng, ple_dim * d, 0.05f));
			w.add_f32_tensor(p + "post_norm.weight", {d}, std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "layer_output_scale.weight", {1u},
			                 std::vector<float>(1u, 0.8f));
		}
		CHECK(w.write(tf.path));

		GgufFile gguf;
		ModelConfig cfg;
		CHECK(gguf.open(tf.path) == 0);
		CHECK(gguf.parse_model_config(cfg) == 0);

		reset_state();
		auto cu = create_cuda_backend(mock_path, elf_cubin.path);
		CHECK(cu != nullptr);
		CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(cu->alloc_state_paged(
			      KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}) == 0);

		const int32_t tok = 1;
		CHECK(cu->set_ple_tokens_slot(0u, &tok, 0u, 1u) == 0);
		CHECK(cu->embed_tokens(&tok, 1u) == 0);
		CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0);
		mock_cuda_state *st = get_state();
		CHECK(st->captures == 1);
		CHECK(st->illegal_capture_ops == 0);
		CHECK(count_cuda_graph_nodes(st, "gqa_attention_paged_ind") +
		              count_cuda_graph_nodes(st, "gqa_attention_paged_splitk_ind") >=
		      2);
		CHECK(count_cuda_graph_nodes(st, "gelu_tanh_mul") == 4);
		CHECK(count_cuda_graph_nodes(st, "vec_scale") >= 4);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 2. 26B-A4B MoE: parallel dense + GeGluTanh experts + Gemma4TextRouter. */
	{
		const uint32_t d = 128u, nh = 4u, hd = 256u, d_ff = 128u, d_ff_exp = 64u;
		const uint32_t n_exp = 4u, vocab = 32u;
		TempFile tf;
		cinder::test_synth::MiniGgufWriter w;
		w.add_str("general.architecture", "gemma4");
		w.add_u32("gemma4.context_length", 128u);
		w.add_u32("gemma4.embedding_length", d);
		w.add_u32("gemma4.block_count", 2u);
		w.add_u32("gemma4.attention.head_count", nh);
		w.add_u32_arr("gemma4.attention.head_count_kv", {2u, 1u});
		w.add_u32("gemma4.attention.key_length", hd);
		w.add_u32("gemma4.attention.key_length_swa", hd);
		w.add_u32("gemma4.attention.sliding_window", 4u);
		w.add_u32_arr("gemma4.attention.sliding_window_pattern", {1u, 0u});
		w.add_u32("gemma4.feed_forward_length", d_ff);
		w.add_u32("gemma4.expert_count", n_exp);
		w.add_u32("gemma4.expert_used_count", 2u);
		w.add_u32("gemma4.expert_feed_forward_length", d_ff_exp);
		w.add_u32("gemma4.rope.dimension_count", hd);
		w.add_f32("gemma4.rope.freq_base", 1000000.0f);
		w.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
		w.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);

		std::mt19937 rng(8080u);
		w.add_f32_tensor("token_embd.weight", {d, vocab},
		                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
		w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor("output.weight", {d, vocab},
		                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
		for (uint32_t l = 0u; l < 2u; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			const bool is_swa = (l == 0u);
			const uint32_t kvh = is_swa ? 2u : 1u;
			w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "attn_post_norm.weight", {d},
			                 std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "attn_q_norm.weight", {hd},
			                 std::vector<float>(hd, 1.0f));
			w.add_f32_tensor(p + "attn_k_norm.weight", {hd},
			                 std::vector<float>(hd, 1.0f));
			w.add_f32_tensor(p + "ffn_norm.weight", {d}, std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "ffn_post_norm.weight", {d},
			                 std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "post_ffw_norm_1.weight", {d},
			                 std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "pre_ffw_norm_2.weight", {d},
			                 std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "post_ffw_norm_2.weight", {d},
			                 std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "attn_q.weight", {d, nh * hd},
			                 cinder::test_synth::rvec(rng, d * nh * hd, 0.05f));
			w.add_f32_tensor(p + "attn_k.weight", {d, kvh * hd},
			                 cinder::test_synth::rvec(rng, d * kvh * hd, 0.05f));
			if (is_swa) {
				w.add_f32_tensor(
					p + "attn_v.weight", {d, kvh * hd},
					cinder::test_synth::rvec(rng, d * kvh * hd, 0.05f));
			}
			w.add_f32_tensor(p + "attn_output.weight", {nh * hd, d},
			                 cinder::test_synth::rvec(rng, nh * hd * d, 0.05f));
			w.add_f32_tensor(p + "ffn_gate.weight", {d, d_ff},
			                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
			w.add_f32_tensor(p + "ffn_up.weight", {d, d_ff},
			                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
			w.add_f32_tensor(p + "ffn_down.weight", {d_ff, d},
			                 cinder::test_synth::rvec(rng, d_ff * d, 0.05f));
			w.add_f32_tensor(p + "ffn_gate_inp.weight", {d, n_exp},
			                 cinder::test_synth::rvec(rng, d * n_exp, 0.1f));
			w.add_f32_tensor(p + "ffn_gate_inp.scale", {d},
			                 std::vector<float>(d, 0.5f));
			w.add_f32_tensor(p + "ffn_down_exps.scale", {n_exp},
			                 std::vector<float>(n_exp, 1.25f));
			w.add_f32_tensor(
				p + "ffn_gate_up_exps.weight", {d, 2u * d_ff_exp, n_exp},
				cinder::test_synth::rvec(rng, n_exp * 2u * d_ff_exp * d, 0.05f));
			w.add_f32_tensor(
				p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp},
				cinder::test_synth::rvec(rng, n_exp * d * d_ff_exp, 0.05f));
		}
		CHECK(w.write(tf.path));

		GgufFile gguf;
		ModelConfig cfg;
		CHECK(gguf.open(tf.path) == 0);
		CHECK(gguf.parse_model_config(cfg) == 0);

		reset_state();
		auto cu = create_cuda_backend(mock_path, elf_cubin.path);
		CHECK(cu != nullptr);
		CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(cu->alloc_state_paged(
			      KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}) == 0);

		const int32_t tok = 2;
		CHECK(cu->embed_tokens(&tok, 1u) == 0);
		CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0);
	}
	CHECK(get_state()->active_allocs == 0);
}

void test_cuda_ws1d_smoke(const std::string &mock_path, mock_cuda_state *(*get_state)(),
                          void (*reset_state)())
{
	TempFile elf_cubin;
	std::vector<uint8_t> elf_data(128u, 0u);
	elf_data[0] = 0x7Fu;
	elf_data[1] = 'E';
	elf_data[2] = 'L';
	elf_data[3] = 'F';
	CHECK(elf_cubin.write_bytes(elf_data.data(), elf_data.size()));

	auto first_launch_idx = [](const mock_cuda_state *s, const char *name) -> int {
		for (int i = 0; i < s->launch_log_count; i++) {
			if (std::strcmp(s->launch_log[i].name, name) == 0)
				return i;
		}
		return -1;
	};

	/* 0. Missing required layernorm_heads_2d_f32 kernel unloads module cleanly with zero leaks. */
	reset_state();
	{
		mock_cuda_state *st = get_state();
		std::snprintf(st->fail_get_fn_name, sizeof(st->fail_get_fn_name), "%s",
		              "layernorm_heads_2d_f32");
		st->fail_get_fn_err = -ENOENT;
		CHECK(create_cuda_backend(mock_path, elf_cubin.path) == nullptr);
		CHECK(st->module_unload_count == 1);
		CHECK(st->active_allocs == 0);
	}

	/* 1. MiniMax-M2: full-dim QK RMSNorm, partial NeoX RoPE, noaux_tc MoE, CUDA Graph capture. */
	{
		const uint32_t d = 64u, nh = 4u, nkv = 2u, hd = 16u, rdim = 8u;
		const uint32_t n_exp = 8u, top_k = 2u, d_ff_exp = 32u, vocab = 32u, n_layers = 2u;
		TempFile tf;
		cinder::test_synth::MiniGgufWriter w;
		w.add_str("general.architecture", "minimax-m2");
		w.add_u32("minimax-m2.block_count", n_layers);
		w.add_u32("minimax-m2.context_length", 128u);
		w.add_u32("minimax-m2.embedding_length", d);
		w.add_u32("minimax-m2.attention.head_count", nh);
		w.add_u32("minimax-m2.attention.head_count_kv", nkv);
		w.add_u32("minimax-m2.attention.key_length", hd);
		w.add_u32("minimax-m2.attention.value_length", hd);
		w.add_u32("minimax-m2.rope.dimension_count", rdim);
		w.add_f32("minimax-m2.rope.freq_base", 5000000.0f);
		w.add_f32("minimax-m2.attention.layer_norm_rms_epsilon", 1e-6f);
		w.add_u32("minimax-m2.expert_count", n_exp);
		w.add_u32("minimax-m2.expert_used_count", top_k);
		w.add_u32("minimax-m2.expert_feed_forward_length", d_ff_exp);

		std::mt19937 rng(9101u);
		const uint32_t q_dim = nh * hd;
		const uint32_t kv_dim = nkv * hd;
		w.add_f32_tensor("token_embd.weight", {d, vocab},
		                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
		w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor("output.weight", {d, vocab},
		                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
		for (uint32_t l = 0u; l < n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "ffn_norm.weight", {d}, std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "attn_q.weight", {d, q_dim},
			                 cinder::test_synth::rvec(rng, d * q_dim, 0.05f));
			w.add_f32_tensor(p + "attn_k.weight", {d, kv_dim},
			                 cinder::test_synth::rvec(rng, d * kv_dim, 0.05f));
			w.add_f32_tensor(p + "attn_v.weight", {d, kv_dim},
			                 cinder::test_synth::rvec(rng, d * kv_dim, 0.05f));
			w.add_f32_tensor(p + "attn_output.weight", {q_dim, d},
			                 cinder::test_synth::rvec(rng, q_dim * d, 0.05f));
			w.add_f32_tensor(p + "attn_q_norm.weight", {q_dim},
			                 std::vector<float>(q_dim, 1.0f));
			w.add_f32_tensor(p + "attn_k_norm.weight", {kv_dim},
			                 std::vector<float>(kv_dim, 1.0f));
			w.add_f32_tensor(p + "ffn_gate_inp.weight", {d, n_exp},
			                 cinder::test_synth::rvec(rng, d * n_exp, 0.1f));
			w.add_f32_tensor(p + "exp_probs_b.bias", {n_exp},
			                 cinder::test_synth::rvec(rng, n_exp, 0.2f));
			w.add_f32_tensor(
				p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp},
				cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.05f));
			w.add_f32_tensor(
				p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp},
				cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.05f));
			w.add_f32_tensor(
				p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp},
				cinder::test_synth::rvec(rng, n_exp * d * d_ff_exp, 0.05f));
		}
		CHECK(w.write(tf.path));

		GgufFile gguf;
		ModelConfig cfg;
		CHECK(gguf.open(tf.path) == 0);
		CHECK(gguf.parse_model_config(cfg) == 0);
		CHECK(cfg.arch == ArchKind::MiniMaxM2);
		CHECK(cfg.qk_norm_full_dim && cfg.uses_noaux_tc_router());

		/* Eager prefill + decode + 2-slot batched decode. */
		::setenv(kCudaGraphDisableEnv, "1", 1);
		reset_state();
		{
			auto cu = create_cuda_backend(mock_path, elf_cubin.path);
			CHECK(cu != nullptr);
			CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
			CHECK(cu->alloc_state_paged(KvPoolConfig{128u, 2u, 128u, KvCacheType::F16,
			                                         KvCacheType::F16}) == 0);
			mock_cuda_state *st = get_state();
			st->launch_log_count = 0;
			const int32_t prompt[4] = {1, 2, 3, 4};
			CHECK(cu->embed_tokens(prompt, 4u) == 0);
			CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u) == 0);
			CHECK(count_cuda_launches(st, "moe_router_noaux_tc") == 2);
			CHECK(count_cuda_launches(st, "rmsnorm") == 5);
			CHECK(count_cuda_launches(st, "add_residual_rmsnorm") == 3);

			st->launch_log_count = 0;
			const int32_t btoks[2] = {5, 6};
			const BatchItem bitems[2] = {{0u, 4u}, {1u, 0u}};
			CHECK(cu->reserve_batch_kv_blocks(bitems, 2u) == 0);
			CHECK(cu->embed_tokens(btoks, 2u) == 0);
			CHECK(cu->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0);
			CHECK(count_cuda_launches(st, "moe_router_noaux_tc") == 2);
			CHECK(count_cuda_launches(st, "rope_apply_batched") == 4);
		}
		CHECK(get_state()->active_allocs == 0);

		/* CUDA Graph capture + replay. */
		::unsetenv(kCudaGraphDisableEnv);
		reset_state();
		{
			auto cu = create_cuda_backend(mock_path, elf_cubin.path);
			CHECK(cu != nullptr);
			CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
			CHECK(cu->alloc_state_paged(KvPoolConfig{128u, 1u, 128u, KvCacheType::F16,
			                                         KvCacheType::F16}) == 0);
			for (uint32_t p = 0u; p < 3u; p++) {
				const int32_t tok = static_cast<int32_t>(p + 2u);
				CHECK(cu->embed_tokens(&tok, 1u) == 0);
				CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, p, 1u) == 0);
			}
			mock_cuda_state *st = get_state();
			CHECK(st->captures == 1);
			CHECK(st->graph_launches == 3);
			CHECK(st->illegal_capture_ops == 0);
			CHECK(count_cuda_graph_nodes(st, "moe_router_noaux_tc") == 2);
			CHECK(count_cuda_graph_nodes(st, "rope_apply_ind") == 4);
			CHECK(count_cuda_graph_nodes(st, "rmsnorm") == 5);
			CHECK(count_cuda_graph_nodes(st, "add_residual_rmsnorm") == 3);
		}
		CHECK(get_state()->active_allocs == 0);
		CHECK(get_state()->live_graphs == 0);
		CHECK(get_state()->live_graph_execs == 0);
		CHECK(get_state()->host_malloc_count == get_state()->host_free_count);
	}

	/* 2. Cohere Command-R: no-bias LayerNorm, 2D QK-LN, parallel attn+FFN, logit_scale + softcap. */
	{
		const uint32_t d = 64u, nh = 4u, nkv = 2u, hd = 16u, d_ff = 96u;
		const uint32_t vocab = 64u, n_layers = 2u;
		TempFile tf;
		cinder::test_synth::MiniGgufWriter w;
		w.add_str("general.architecture", "command-r");
		w.add_u32("command-r.block_count", n_layers);
		w.add_u32("command-r.context_length", 128u);
		w.add_u32("command-r.embedding_length", d);
		w.add_u32("command-r.feed_forward_length", d_ff);
		w.add_u32("command-r.attention.head_count", nh);
		w.add_u32("command-r.attention.head_count_kv", nkv);
		w.add_u32("command-r.attention.key_length", hd);
		w.add_u32("command-r.attention.value_length", hd);
		w.add_u32("command-r.rope.dimension_count", hd);
		w.add_f32("command-r.rope.freq_base", 10000.0f);
		w.add_f32("command-r.attention.layer_norm_epsilon", 1e-5f);
		w.add_f32("command-r.logit_scale", 0.0625f);

		std::mt19937 rng(9202u);
		const uint32_t q_dim = nh * hd;
		const uint32_t kv_dim = nkv * hd;
		w.add_f32_tensor("token_embd.weight", {d, vocab},
		                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
		w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
		for (uint32_t l = 0u; l < n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "attn_q.weight", {d, q_dim},
			                 cinder::test_synth::rvec(rng, d * q_dim, 0.05f));
			w.add_f32_tensor(p + "attn_k.weight", {d, kv_dim},
			                 cinder::test_synth::rvec(rng, d * kv_dim, 0.05f));
			w.add_f32_tensor(p + "attn_v.weight", {d, kv_dim},
			                 cinder::test_synth::rvec(rng, d * kv_dim, 0.05f));
			w.add_f32_tensor(p + "attn_output.weight", {q_dim, d},
			                 cinder::test_synth::rvec(rng, q_dim * d, 0.05f));
			w.add_f32_tensor(p + "attn_q_norm.weight", {hd, nh},
			                 std::vector<float>(q_dim, 1.0f));
			w.add_f32_tensor(p + "attn_k_norm.weight", {hd, nkv},
			                 std::vector<float>(kv_dim, 1.0f));
			w.add_f32_tensor(p + "ffn_gate.weight", {d, d_ff},
			                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
			w.add_f32_tensor(p + "ffn_up.weight", {d, d_ff},
			                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
			w.add_f32_tensor(p + "ffn_down.weight", {d_ff, d},
			                 cinder::test_synth::rvec(rng, d_ff * d, 0.05f));
		}
		CHECK(w.write(tf.path));

		GgufFile gguf;
		ModelConfig cfg;
		CHECK(gguf.open(tf.path) == 0);
		CHECK(gguf.parse_model_config(cfg) == 0);
		CHECK(cfg.arch == ArchKind::Cohere);
		CHECK(cfg.use_layer_norm && cfg.parallel_attn_ffn &&
		      cfg.qk_norm_per_head_layernorm);
		cfg.final_logit_softcap = 30.0f;

		/* Eager prefill + batched decode + head paths (logit_scale + softcap). */
		::setenv(kCudaGraphDisableEnv, "1", 1);
		reset_state();
		{
			auto cu = create_cuda_backend(mock_path, elf_cubin.path);
			CHECK(cu != nullptr);
			CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
			CHECK(cu->alloc_state_paged(KvPoolConfig{128u, 2u, 128u, KvCacheType::F16,
			                                         KvCacheType::F16}) == 0);
			mock_cuda_state *st = get_state();
			st->launch_log_count = 0;
			const int32_t prompt[4] = {1, 2, 3, 4};
			CHECK(cu->embed_tokens(prompt, 4u) == 0);
			CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u) == 0);
			CHECK(count_cuda_launches(st, "layernorm_rows_f32") == 2);
			CHECK(count_cuda_launches(st, "layernorm_heads_2d_f32") == 4);
			CHECK(count_cuda_launches(st, "add_residual_rmsnorm") == 0);

			st->launch_log_count = 0;
			const int32_t btoks[2] = {5, 6};
			const BatchItem bitems[2] = {{0u, 4u}, {1u, 0u}};
			CHECK(cu->reserve_batch_kv_blocks(bitems, 2u) == 0);
			CHECK(cu->embed_tokens(btoks, 2u) == 0);
			CHECK(cu->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0);
			CHECK(count_cuda_launches(st, "layernorm_rows_f32") == 2);
			CHECK(count_cuda_launches(st, "layernorm_heads_2d_f32") == 4);
			CHECK(count_cuda_launches(st, "add_residual_rmsnorm") == 0);

			st->launch_log_count = 0;
			std::vector<float> logits(2u * vocab, 0.0f);
			CHECK(cu->final_norm_and_lm_head(2u, false, logits.data()) == 0);
			CHECK(count_cuda_launches(st, "layernorm_rows_f32") == 1);
			CHECK(count_cuda_launches(st, "rmsnorm") == 0);
			CHECK(count_cuda_launches(st, "vec_scale") == 1);
			CHECK(count_cuda_launches(st, "logit_softcap") == 1);
			CHECK(first_launch_idx(st, "vec_scale") >= 0 &&
			      first_launch_idx(st, "logit_softcap") >
			              first_launch_idx(st, "vec_scale"));

			st->launch_log_count = 0;
			std::vector<float> hidden(d, 0.25f);
			std::vector<float> proj_logits(vocab, 0.0f);
			auto *cu_scope = cu->scope_capability();
			CHECK(cu_scope != nullptr &&
			      cu_scope->project_hidden_to_logits(hidden.data(), 1u,
			                                         proj_logits.data()) == 0);
			CHECK(count_cuda_launches(st, "layernorm_rows_f32") == 1);
			CHECK(count_cuda_launches(st, "rmsnorm") == 0);
			CHECK(count_cuda_launches(st, "vec_scale") == 1);
			CHECK(count_cuda_launches(st, "logit_softcap") == 1);
			CHECK(first_launch_idx(st, "vec_scale") >= 0 &&
			      first_launch_idx(st, "logit_softcap") >
			              first_launch_idx(st, "vec_scale"));

			st->launch_log_count = 0;
			std::vector<float> last_h(d, 0.0f);
			CHECK(cu->extract_last_hidden(1u, last_h.data()) == 0);
			CHECK(count_cuda_launches(st, "layernorm_rows_f32") == 1);
			CHECK(count_cuda_launches(st, "rmsnorm") == 0);
			CHECK(count_cuda_launches(st, "vec_scale") == 0);
			CHECK(count_cuda_launches(st, "logit_softcap") == 0);
		}
		CHECK(get_state()->active_allocs == 0);

		/* CUDA Graph capture + replay. */
		::unsetenv(kCudaGraphDisableEnv);
		reset_state();
		{
			auto cu = create_cuda_backend(mock_path, elf_cubin.path);
			CHECK(cu != nullptr);
			CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
			CHECK(cu->alloc_state_paged(KvPoolConfig{128u, 1u, 128u, KvCacheType::F16,
			                                         KvCacheType::F16}) == 0);
			for (uint32_t p = 0u; p < 2u; p++) {
				const int32_t tok = static_cast<int32_t>(p + 2u);
				CHECK(cu->embed_tokens(&tok, 1u) == 0);
				CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, p, 1u) == 0);
			}
			mock_cuda_state *st = get_state();
			CHECK(st->captures == 1);
			CHECK(st->graph_launches == 2);
			CHECK(st->illegal_capture_ops == 0);
			CHECK(count_cuda_graph_nodes(st, "layernorm_rows_f32") == 2);
			CHECK(count_cuda_graph_nodes(st, "layernorm_heads_2d_f32") == 4);
			CHECK(count_cuda_graph_nodes(st, "add_residual_rmsnorm") == 0);
		}
		CHECK(get_state()->active_allocs == 0);
		CHECK(get_state()->live_graphs == 0);
		CHECK(get_state()->live_graph_execs == 0);
		CHECK(get_state()->host_malloc_count == get_state()->host_free_count);
	}

	/* 3. Cohere Command-A (cohere2): SWA+RoPE on layers 0..2, Full+NoPE on layer 3, CUDA Graph. */
	{
		const uint32_t d = 64u, nh = 4u, nkv = 2u, hd = 16u, d_ff = 96u;
		const uint32_t vocab = 64u, n_layers = 4u;
		TempFile tf;
		cinder::test_synth::MiniGgufWriter w;
		w.add_str("general.architecture", "cohere2");
		w.add_u32("cohere2.block_count", n_layers);
		w.add_u32("cohere2.context_length", 128u);
		w.add_u32("cohere2.embedding_length", d);
		w.add_u32("cohere2.feed_forward_length", d_ff);
		w.add_u32("cohere2.attention.head_count", nh);
		w.add_u32("cohere2.attention.head_count_kv", nkv);
		w.add_u32("cohere2.attention.key_length", hd);
		w.add_u32("cohere2.attention.value_length", hd);
		w.add_u32("cohere2.rope.dimension_count", hd);
		w.add_f32("cohere2.rope.freq_base", 10000.0f);
		w.add_f32("cohere2.attention.layer_norm_epsilon", 1e-5f);
		w.add_f32("cohere2.logit_scale", 0.125f);
		w.add_u32("cohere2.attention.sliding_window", 4u);
		w.add_u32("cohere2.attention.sliding_window_pattern", 4u);

		std::mt19937 rng(9303u);
		const uint32_t q_dim = nh * hd;
		const uint32_t kv_dim = nkv * hd;
		w.add_f32_tensor("token_embd.weight", {d, vocab},
		                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
		w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor("output.weight", {d, vocab},
		                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
		for (uint32_t l = 0u; l < n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			w.add_f32_tensor(p + "attn_norm.weight", {d}, std::vector<float>(d, 1.0f));
			w.add_f32_tensor(p + "attn_q.weight", {d, q_dim},
			                 cinder::test_synth::rvec(rng, d * q_dim, 0.05f));
			w.add_f32_tensor(p + "attn_k.weight", {d, kv_dim},
			                 cinder::test_synth::rvec(rng, d * kv_dim, 0.05f));
			w.add_f32_tensor(p + "attn_v.weight", {d, kv_dim},
			                 cinder::test_synth::rvec(rng, d * kv_dim, 0.05f));
			w.add_f32_tensor(p + "attn_output.weight", {q_dim, d},
			                 cinder::test_synth::rvec(rng, q_dim * d, 0.05f));
			w.add_f32_tensor(p + "ffn_gate.weight", {d, d_ff},
			                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
			w.add_f32_tensor(p + "ffn_up.weight", {d, d_ff},
			                 cinder::test_synth::rvec(rng, d * d_ff, 0.05f));
			w.add_f32_tensor(p + "ffn_down.weight", {d_ff, d},
			                 cinder::test_synth::rvec(rng, d_ff * d, 0.05f));
		}
		CHECK(w.write(tf.path));

		GgufFile gguf;
		ModelConfig cfg;
		CHECK(gguf.open(tf.path) == 0);
		CHECK(gguf.parse_model_config(cfg) == 0);
		CHECK(cfg.arch == ArchKind::Cohere);
		CHECK(cfg.is_swa_layer(0u) && cfg.is_swa_layer(2u) && !cfg.is_swa_layer(3u));
		CHECK(cfg.layer_uses_rope(0u) && !cfg.layer_uses_rope(3u));

		::unsetenv(kCudaGraphDisableEnv);
		reset_state();
		{
			auto cu = create_cuda_backend(mock_path, elf_cubin.path);
			CHECK(cu != nullptr);
			CHECK(cu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
			CHECK(cu->alloc_state_paged(KvPoolConfig{128u, 1u, 128u, KvCacheType::F16,
			                                         KvCacheType::F16}) == 0);
			for (uint32_t p = 0u; p < 2u; p++) {
				const int32_t tok = static_cast<int32_t>(p + 3u);
				CHECK(cu->embed_tokens(&tok, 1u) == 0);
				CHECK(cu->run_layer_range_slot(0u, cfg.n_layers, 0u, p, 1u) == 0);
			}
			mock_cuda_state *st = get_state();
			CHECK(st->captures == 1);
			CHECK(st->graph_launches == 2);
			CHECK(st->illegal_capture_ops == 0);
			CHECK(count_cuda_graph_nodes(st, "layernorm_rows_f32") == 4);
			CHECK(count_cuda_graph_nodes(st, "rope_apply_ind") == 6);
			CHECK(count_cuda_graph_nodes(st, "add_residual_rmsnorm") == 0);
		}
		CHECK(get_state()->active_allocs == 0);
		CHECK(get_state()->live_graphs == 0);
		CHECK(get_state()->live_graph_execs == 0);
		CHECK(get_state()->host_malloc_count == get_state()->host_free_count);
	}
}

void run_tests(const std::string &mock_path)
{
	void *dl = dlopen(mock_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(dl != nullptr);
	auto get_state = reinterpret_cast<mock_cuda_state *(*)()>(dlsym(dl, "mock_cuda_get_state"));
	auto reset_state = reinterpret_cast<void (*)()>(dlsym(dl, "mock_cuda_reset_state"));
	CHECK(get_state != nullptr && reset_state != nullptr);

	test_artifact_paths_and_cli();
	test_backend_contracts_and_cubin_len(mock_path, get_state, reset_state);
	test_scheduler_single_cuda_and_graphs(mock_path, get_state, reset_state);
	test_fp8_wmma_f16_fallback(mock_path, get_state, reset_state);
	test_cuda_kv_recurrent_compression(mock_path, get_state, reset_state);
	test_cuda_gemma_2_3_smoke(mock_path, get_state, reset_state);
	test_cuda_phi3_smoke(mock_path, get_state, reset_state);
	test_cuda_gptoss_smoke(mock_path, get_state, reset_state);
	test_cuda_llama4_smoke(mock_path, get_state, reset_state);
	test_cuda_gemma4_smoke(mock_path, get_state, reset_state);
	test_cuda_ws1d_smoke(mock_path, get_state, reset_state);

	if (g_failures == 0) {
		std::printf("[PASS] test_engine_cuda_mock: all CUDA backend, scheduler, graph, FP8 f16 fallback, and dual-GPU rejection checks passed\n");
	}
}

} /* namespace */

int main(int argc, char **argv)
{
	std::string mock_path = (argc > 1) ? argv[1] : "./build/test_mock_cuda.dylib";
	run_tests(mock_path);
	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_cuda_mock: %d FAILED\n", g_failures);
		return 1;
	}
	return 0;
}
