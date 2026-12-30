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
 *   8. Native EXL3 (3-plane trellis + Hadamard) registry: symbol rollback, bundle validation, embedding
 *      rejection, GEMV / WMMA / MoE decode / token-grouped MoE routing, grid geometry and grouped veto
 */
#include "base/artifact_paths.h"
#include "backend/common/backend.h"
#include "fit/cli_options.h"
#include "fit/head_screen.h"
#include <macrdna/metal.h>
#include <macrdna/metal_hip.h>
#include "formats/gguf.h"
#include "backend/hip/hip_graph_cache.h"
#include "backend/hip/quant/hip_quant_awq_gptq.h"
#include "backend/hip/quant/hip_quant_exl3.h"
#include "backend/hip/quant/hip_quant_fitq.h"
#include "backend/hip/quant/hip_quant_fp4.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "base/json.h"
#include "formats/lora.h"
#include "harness/mini_gguf.h"
#include "harness/mock_hip.h"
#include "formats/model_store.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_exl3.h"
#include "quant/quant_fitq.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"
#include "core/rope_math.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/spec/spec_drafter.h"
#include "core/scope_types.h"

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
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <unordered_map>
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

/* Like CHECK, but prints both sides so launch-sequence / grid mismatches are diagnosable. */
#define CHECK_EQ(actual, expected)                                                                   \
	do {                                                                                         \
		const long long a_ = static_cast<long long>(actual);                                 \
		const long long e_ = static_cast<long long>(expected);                               \
		if (a_ != e_) {                                                                      \
			std::fprintf(stderr, "FAIL %s:%d: %s == %s (actual %lld, expected %lld)\n",  \
				     __FILE__, __LINE__, #actual, #expected, a_, e_);                \
			g_failures++;                                                                \
			return;                                                                      \
		}                                                                                    \
	} while (0)

#define CHECK_EQ_STR(actual, expected)                                                               \
	do {                                                                                         \
		const std::string a_ = (actual);                                                     \
		const std::string e_ = (expected);                                                   \
		if (a_ != e_) {                                                                      \
			std::fprintf(stderr, "FAIL %s:%d: %s\n  actual:   %s\n  expected: %s\n",     \
				     __FILE__, __LINE__, #actual, a_.c_str(), e_.c_str());           \
			g_failures++;                                                                \
			return;                                                                      \
		}                                                                                    \
	} while (0)

/*
 * Symbol-table layout of HipQuantRegistry::load_functions: every handler requests its names in
 * order, scalar kernels first, then the matrix-core (WMMA / grouped) ones.
 *   GGML 80 scalar + 78 WMMA + 26 SiTU + 26 grouped SiTU + 9 decode-opt + 1 blocks,
 *   MLX 20 + 18 + 6 + 1, FP8 5 + 6 + 1, EXL3 56 + 3 `_a8`, FP4 8,
 *   FITQ 17 + 3 `_a8`, AWQ/GPTQ 6 = 370 symbols (every `_a8` symbol is mandatory).
 */
constexpr size_t kSymGgmlWmma      = 80u;
constexpr size_t kSymGgmlSitu      = 158u;
constexpr size_t kSymGgmlSituWmma  = 184u;
constexpr size_t kSymGgmlDecodeOpt = 210u;
constexpr size_t kSymMlx           = 220u;
constexpr size_t kSymMlxWmma       = 240u;
constexpr size_t kSymMlxGateUp     = 258u;
constexpr size_t kSymFp8           = 265u;
constexpr size_t kSymFp8Wmma       = 270u;
constexpr size_t kSymExl3          = 277u;
constexpr size_t kSymExl3A8        = 333u; /* EXL3 INT8-activation group (mandatory) */
constexpr size_t kSymFp4           = 336u;
constexpr size_t kSymFitq = 344u;
constexpr size_t kSymFitqA8 = 361u; /* FITQ INT8-activation group (mandatory) */
constexpr size_t kSymAwqGptq = 364u;
constexpr size_t kSymTotal = 370u;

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

/* Minimal valid 2-layer Qwen3 GGUF builder with configurable head_dim for HipBackend tests; dense_type is the
 * GGML type of the attention / FFN projection weights and embd_type that of the token embedding (norms stay F32).
 * Block formats need d and d_ff to be whole multiples of their block (256 for the K-/I-quants). */
void write_minimal_qwen3_gguf(const TempFile &tf, uint32_t hd = 16u,
                              GgmlType dense_type = GgmlType::F32, uint32_t d = 32u,
                              uint32_t d_ff = 64u, GgmlType embd_type = GgmlType::F32,
                              uint32_t vocab = 16u, uint32_t nh = 2u, uint32_t nkv = 2u,
                              uint32_t gemma_norms = 0u)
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
	const uint32_t n_layers = 2;

	struct TSpec {
		std::string name;
		std::vector<uint64_t> dims;
		size_t nbytes;
		GgmlType type;
	};
	std::vector<TSpec> tensors;
	auto add_t = [&](const std::string &name, std::vector<uint64_t> dims, GgmlType type = GgmlType::F32) {
		size_t n = 1;
		for (uint64_t v : dims) n *= static_cast<size_t>(v);
		const size_t nbytes = (n / static_cast<size_t>(dims[0])) * ggml_row_nbytes(type, dims[0]);
		tensors.push_back(TSpec{name, std::move(dims), nbytes, type});
	};
	add_t("token_embd.weight", {d, vocab}, embd_type);
	add_t("output_norm.weight", {d});
	for (uint32_t l = 0; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		add_t(p + "attn_norm.weight", {d});
		add_t(p + "ffn_norm.weight", {d});
		add_t(p + "attn_q.weight", {d, nh * hd}, dense_type);
		add_t(p + "attn_k.weight", {d, nkv * hd}, dense_type);
		add_t(p + "attn_v.weight", {d, nkv * hd}, dense_type);
		add_t(p + "attn_output.weight", {nh * hd, d}, dense_type);
		add_t(p + "ffn_gate.weight", {d, d_ff}, dense_type);
		add_t(p + "ffn_up.weight", {d, d_ff}, dense_type);
		add_t(p + "ffn_down.weight", {d_ff, d}, dense_type);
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
		push_pod(static_cast<uint32_t>(t.type));
		push_pod(static_cast<uint64_t>(rel));
		rel = (rel + t.nbytes + 31u) & ~size_t{31u};
	}
	while ((out.size() % 32u) != 0u)
		out.push_back(0);
	out.resize(out.size() + rel, 0);
	(void)tf.write_bytes(out.data(), out.size());
}

/* Minimal valid 2-layer Qwen3.5 hybrid (1 LinearAttention + 1 FullAttention) GGUF */
void write_minimal_qwen35_gguf(const TempFile &tf, uint32_t hd = 16u, uint32_t kd = 8u, uint32_t vd = 8u)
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

	const uint32_t d = 32, d_ff = 64, nh = 2, nkv = 2, vocab = 16, n_layers = 2;
	const uint32_t kh = 2, vh = 4, conv_k = 4;
	const uint32_t inner = vh * vd;
	const uint32_t qkv_dim = 2u * kh * kd + inner;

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

	/* Layer 0: LinearAttention */
	add_t("blk.0.attn_norm.weight", {d});
	add_t("blk.0.post_attention_norm.weight", {d});
	add_t("blk.0.attn_qkv.weight", {d, qkv_dim});
	add_t("blk.0.attn_gate.weight", {d, inner});
	add_t("blk.0.ssm_alpha.weight", {d, vh});
	add_t("blk.0.ssm_beta.weight", {d, vh});
	add_t("blk.0.ssm_dt.bias", {vh});
	add_t("blk.0.ssm_a", {vh});
	add_t("blk.0.ssm_conv1d.weight", {conv_k, qkv_dim});
	add_t("blk.0.ssm_norm.weight", {vd});
	add_t("blk.0.ssm_out.weight", {inner, d});
	add_t("blk.0.ffn_gate.weight", {d, d_ff});
	add_t("blk.0.ffn_up.weight", {d, d_ff});
	add_t("blk.0.ffn_down.weight", {d_ff, d});

	/* Layer 1: FullAttention */
	add_t("blk.1.attn_norm.weight", {d});
	add_t("blk.1.post_attention_norm.weight", {d});
	add_t("blk.1.attn_q.weight", {d, 2u * nh * hd});
	add_t("blk.1.attn_k.weight", {d, nkv * hd});
	add_t("blk.1.attn_v.weight", {d, nkv * hd});
	add_t("blk.1.attn_output.weight", {nh * hd, d});
	add_t("blk.1.attn_q_norm.weight", {hd});
	add_t("blk.1.attn_k_norm.weight", {hd});
	add_t("blk.1.ffn_gate.weight", {d, d_ff});
	add_t("blk.1.ffn_up.weight", {d, d_ff});
	add_t("blk.1.ffn_down.weight", {d_ff, d});

	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(13u));

	add_kv_str("general.architecture", "qwen35");
	add_kv_u32("qwen35.block_count", n_layers);
	add_kv_u32("qwen35.embedding_length", d);
	add_kv_u32("qwen35.feed_forward_length", d_ff);
	add_kv_u32("qwen35.attention.head_count", nh);
	add_kv_u32("qwen35.attention.head_count_kv", nkv);
	add_kv_u32("qwen35.attention.key_length", hd);
	add_kv_u32("qwen35.full_attention_interval", 2u);
	add_kv_u32("qwen35.ssm.conv_kernel", conv_k);
	add_kv_u32("qwen35.ssm.state_size", kd);
	add_kv_u32("qwen35.ssm.group_count", kh);
	add_kv_u32("qwen35.ssm.time_step_rank", vh);
	add_kv_u32("qwen35.ssm.inner_size", inner);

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

/* Minimal valid 1-layer Qwen3.5 MoE + embedded blk.1.nextn MTP GGUF for Stage 2b.2 mock-HIP tests.
 * n_exp / up_exps_type are test knobs: expert count, and the dtype of ffn_up_exps (F16 makes gate / up types differ). */
void write_minimal_qwen35moe_gguf(const TempFile &tf, uint32_t n_exp = 4u, GgmlType up_exps_type = GgmlType::F32)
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

	const uint32_t d = 32, nh = 2, nkv = 2, hd = 16, vocab = 16;
	const uint32_t n_layers = 1, top_k = 2, d_ff_exp = 32, d_ff_sh = 32;

	struct TSpec {
		std::string name;
		std::vector<uint64_t> dims;
		size_t nbytes;
		GgmlType type;
	};
	std::vector<TSpec> tensors;
	auto add_t = [&](const std::string &name, std::vector<uint64_t> dims, GgmlType type = GgmlType::F32) {
		size_t n = 1;
		for (uint64_t v : dims) n *= static_cast<size_t>(v);
		tensors.push_back(TSpec{name, std::move(dims), n * ggml_type_size(type), type});
	};
	auto add_moe_layer = [&](const std::string &p) {
		add_t(p + "attn_norm.weight", {d});
		add_t(p + "post_attention_norm.weight", {d});
		add_t(p + "attn_q.weight", {d, nh * hd});
		add_t(p + "attn_k.weight", {d, nkv * hd});
		add_t(p + "attn_v.weight", {d, nkv * hd});
		add_t(p + "attn_output.weight", {nh * hd, d});
		add_t(p + "ffn_gate_inp.weight", {d, n_exp});
		add_t(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp});
		add_t(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp}, up_exps_type);
		add_t(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp});
		add_t(p + "ffn_gate_shexp.weight", {d, d_ff_sh});
		add_t(p + "ffn_up_shexp.weight", {d, d_ff_sh});
		add_t(p + "ffn_down_shexp.weight", {d_ff_sh, d});
	};

	add_t("token_embd.weight", {d, vocab});
	add_t("output_norm.weight", {d});
	add_t("output.weight", {d, vocab});
	add_moe_layer("blk.0.");

	/* Embedded MTP at blk.1. */
	add_t("blk.1.nextn.enorm.weight", {d});
	add_t("blk.1.nextn.hnorm.weight", {d});
	add_t("blk.1.nextn.eh_proj.weight", {2u * d, d});
	add_t("blk.1.nextn.shared_head_norm.weight", {d});
	add_moe_layer("blk.1.");

	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(12u));

	add_kv_str("general.architecture", "qwen35moe");
	add_kv_u32("qwen35moe.block_count", n_layers);
	add_kv_u32("qwen35moe.nextn_predict_layers", 1u);
	add_kv_u32("qwen35moe.embedding_length", d);
	add_kv_u32("qwen35moe.attention.head_count", nh);
	add_kv_u32("qwen35moe.attention.head_count_kv", nkv);
	add_kv_u32("qwen35moe.attention.key_length", hd);
	add_kv_u32("qwen35moe.full_attention_interval", 1u);
	add_kv_u32("qwen35moe.expert_count", n_exp);
	add_kv_u32("qwen35moe.expert_used_count", top_k);
	add_kv_u32("qwen35moe.expert_feed_forward_length", d_ff_exp);
	add_kv_u32("qwen35moe.expert_shared_feed_forward_length", d_ff_sh);

	size_t rel = 0;
	for (const auto &t : tensors) {
		push_str(t.name);
		push_pod(static_cast<uint32_t>(t.dims.size()));
		for (uint64_t dim : t.dims) push_pod(dim);
		push_pod(static_cast<uint32_t>(t.type));
		push_pod(static_cast<uint64_t>(rel));
		rel = (rel + t.nbytes + 31u) & ~size_t{31u};
	}
	while ((out.size() % 32u) != 0u)
		out.push_back(0);
	out.resize(out.size() + rel, 0);
	(void)tf.write_bytes(out.data(), out.size());
}

/* Minimal standalone qwen4exp MTP GGUF (optional malformed output_hc_norm or oversized head_dim) */
void write_minimal_qwen4exp_mtp_gguf(const TempFile &tf, bool bad_hc_head_norm, uint32_t hd = 16u)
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

	const uint32_t d = 32, nh = 1, nkv = 1, vocab = 16, hc = 4, d_ff = 64;
	const uint32_t res_d = d * hc;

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
	add_t("output.weight", {d, vocab});
	add_t("output_norm.weight", {d});
	if (bad_hc_head_norm) {
		/* Present complete output_hc_* set with wrong norm length (d instead of res_d) to trigger -EINVAL */
		add_t("output_hc_norm.weight", {d});
		add_t("output_hc_down.weight", {res_d, 4u});
		add_t("output_hc_up.weight", {4u, res_d});
	}
	add_t("blk.0.nextn.enorm.weight", {d});
	add_t("blk.0.nextn.hnorm.weight", {res_d});
	add_t("blk.0.nextn.eh_proj.weight", {d + res_d, d});
	add_t("blk.0.attn_norm.weight", {d});
	add_t("blk.0.post_attention_norm.weight", {d});
	add_t("blk.0.attn_q.weight", {d, nh * hd});
	add_t("blk.0.attn_k.weight", {d, nkv * hd});
	add_t("blk.0.attn_v.weight", {d, nkv * hd});
	add_t("blk.0.attn_output.weight", {nh * hd, d});
	add_t("blk.0.ffn_gate.weight", {d, d_ff});
	add_t("blk.0.ffn_up.weight", {d, d_ff});
	add_t("blk.0.ffn_down.weight", {d_ff, d});

	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(13u));

	add_kv_str("general.architecture", "qwen4exp");
	add_kv_u32("qwen4exp.block_count", 1u);
	add_kv_u32("qwen4exp.nextn_predict_layers", 1u);
	add_kv_u32("qwen4exp.embedding_length", d);
	add_kv_u32("qwen4exp.feed_forward_length", d_ff);
	add_kv_u32("qwen4exp.attention.head_count", nh);
	add_kv_u32("qwen4exp.attention.head_count_kv", nkv);
	add_kv_u32("qwen4exp.attention.key_length", hd);
	add_kv_u32("qwen4exp.full_attention_interval", 1u);
	add_kv_u32("qwen4exp.hyper_connection.count", hc);
	add_kv_u32("qwen4exp.expert_count", 4u);
	add_kv_u32("qwen4exp.expert_used_count", 2u);
	add_kv_u32("qwen4exp.expert_feed_forward_length", 32u);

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

/* Minimal 1-layer qwen4exp GGUF with mHC (hc_mult=2), single-stream PLE conv1d, and QSA indexer */
void write_minimal_qwen4exp_ple_qsa_gguf(const TempFile &tf, uint32_t hd = 16u, uint32_t ple_hd = 16u)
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
	auto add_kv_u32_arr = [&](const std::string &k, const std::vector<uint32_t> &vals) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::Array));
		push_pod(static_cast<uint32_t>(GgufValType::Uint32));
		push_pod(static_cast<uint64_t>(vals.size()));
		for (uint32_t v : vals)
			push_pod(v);
	};
	auto add_kv_u64_arr = [&](const std::string &k, const std::vector<uint64_t> &vals) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::Array));
		push_pod(static_cast<uint32_t>(GgufValType::Uint64));
		push_pod(static_cast<uint64_t>(vals.size()));
		for (uint64_t v : vals)
			push_pod(v);
	};

	const uint32_t d = 32u, nh = 2u, nkv = 2u, vocab = 16u;
	const uint32_t hc = 2u, hc_lr = 16u, hc_dim = d * hc;
	const uint32_t idx_nh = 2u, idx_hd = 16u, idx_topk = 2u, idx_kpool = 2u;
	const uint32_t ple_ng = 3u, ple_hpg = 2u, ple_nh = 4u, ple_in = ple_nh * ple_hd;
	const uint32_t ple_ck = 4u, ple_rows = 128u;
	const uint32_t n_exp = 4u, top_k = 2u, d_ff_exp = 32u, d_ff_sh = 32u;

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
	add_t("output.weight", {d, vocab});
	add_t("output_hc_norm.weight", {hc_dim});
	add_t("output_hc_down.weight", {hc_dim, hc_lr});
	add_t("output_hc_up.weight", {hc_lr, hc_dim});
	add_t("per_layer_token_embd.weight", {ple_hd, ple_rows});

	/* Layer 0: FullAttention + QSA + mHC + single-stream PLE conv1d + MoE */
	const std::string p = "blk.0.";
	add_t(p + "hc_attn_norm.weight", {hc_dim});
	add_t(p + "hc_attn_down.weight", {hc_dim, hc_lr});
	add_t(p + "hc_attn_up.weight", {hc_lr, hc_dim});
	add_t(p + "hc_attn_inject.weight", {hc_dim, hc});
	add_t(p + "hc_ffn_norm.weight", {hc_dim});
	add_t(p + "hc_ffn_down.weight", {hc_dim, hc_lr});
	add_t(p + "hc_ffn_up.weight", {hc_lr, hc_dim});
	add_t(p + "hc_ffn_inject.weight", {hc_dim, hc});
	/* Single-stream PLE conv1d ({ple_ck, d} -> ple_conv_streams=1 with hc_mult=2) */
	add_t(p + "ple_key.weight", {ple_in, hc_dim});
	add_t(p + "ple_value.weight", {ple_in, d});
	add_t(p + "ple_norm_key.weight", {hc_dim});
	add_t(p + "ple_norm_query.weight", {hc_dim});
	add_t(p + "ple_norm_conv.weight", {d});
	add_t(p + "ple_conv1d.weight", {ple_ck, d});
	add_t(p + "attn_q_norm.weight", {hd});
	add_t(p + "attn_k_norm.weight", {hd});
	add_t(p + "attn_q.weight", {d, 2u * nh * hd});
	add_t(p + "attn_k.weight", {d, nkv * hd});
	add_t(p + "attn_v.weight", {d, nkv * hd});
	add_t(p + "attn_output.weight", {nh * hd, d});
	add_t(p + "indexer.q_proj.weight", {d, idx_nh * idx_hd});
	add_t(p + "indexer.k_proj.weight", {d, idx_hd});
	add_t(p + "indexer.q_norm.weight", {idx_hd});
	add_t(p + "indexer.k_norm.weight", {idx_hd});
	add_t(p + "ffn_gate_inp.weight", {d, n_exp});
	add_t(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp});
	add_t(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp});
	add_t(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp});
	add_t(p + "ffn_gate_inp_shexp.weight", {d});
	add_t(p + "ffn_gate_shexp.weight", {d, d_ff_sh});
	add_t(p + "ffn_up_shexp.weight", {d, d_ff_sh});
	add_t(p + "ffn_down_shexp.weight", {d_ff_sh, d});

	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(27u));

	add_kv_str("general.architecture", "qwen4exp");
	add_kv_u32("qwen4exp.block_count", 1u);
	add_kv_u32("qwen4exp.embedding_length", d);
	add_kv_u32("qwen4exp.attention.head_count", nh);
	add_kv_u32("qwen4exp.attention.head_count_kv", nkv);
	add_kv_u32("qwen4exp.attention.key_length", hd);
	add_kv_u32("qwen4exp.full_attention_interval", 1u);
	add_kv_u32("qwen4exp.hyper_connection.count", hc);
	add_kv_u32("qwen4exp.hyper_connection.low_rank", hc_lr);
	add_kv_u32("qwen4exp.expert_count", n_exp);
	add_kv_u32("qwen4exp.expert_used_count", top_k);
	add_kv_u32("qwen4exp.expert_feed_forward_length", d_ff_exp);
	add_kv_u32("qwen4exp.expert_shared_feed_forward_length", d_ff_sh);
	add_kv_u32("qwen4exp.attention.indexer.head_count", idx_nh);
	add_kv_u32("qwen4exp.attention.indexer.key_length", idx_hd);
	add_kv_u32("qwen4exp.attention.indexer.top_k", idx_topk);
	add_kv_u32_arr("qwen4exp.attention.compress_ratios", {idx_kpool});
	add_kv_u32_arr("qwen4exp.ple.layers", {0u});
	add_kv_u32("qwen4exp.ple.ngram_size", ple_ng);
	add_kv_u32("qwen4exp.ple.heads_per_ngram", ple_hpg);
	add_kv_u32("qwen4exp.ple.conv_kernel", ple_ck);
	add_kv_u32("qwen4exp.ple.eos_token_id", 1u);
	add_kv_u32("qwen4exp.ple.image_token_id", 2u);
	add_kv_u32("qwen4exp.embedding_length_per_layer_input", ple_hd);
	add_kv_u64_arr("qwen4exp.ple.layer_multipliers", {23703573157769ull, 20109073645365ull, 8052911324071ull});
	add_kv_u64_arr("qwen4exp.ple.head_offsets", {0ull, 31ull, 61ull, 91ull});
	add_kv_u64_arr("qwen4exp.ple.head_vocab_sizes", {31ull, 29ull, 29ull, 31ull});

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

/*
 * Minimal qwen4exp trunk with mHC (`hc` residual streams): n_layers full-attention layers, each with hyper-connection mixes
 * and a routed + shared MoE FFN, d_model 32, vocabulary 16, no PLE and no QSA indexer.
 */
void write_minimal_qwen4exp_mhc_trunk_gguf(const TempFile &tf, uint32_t hc, uint32_t n_layers)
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

	const uint32_t d = 32u, nh = 2u, nkv = 2u, hd = 16u, vocab = 16u;
	const uint32_t hc_lr = 16u, hc_dim = d * hc;
	const uint32_t n_exp = 4u, top_k = 2u, d_ff_exp = 32u, d_ff_sh = 32u;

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
	add_t("output.weight", {d, vocab});
	add_t("output_hc_norm.weight", {hc_dim});
	add_t("output_hc_down.weight", {hc_dim, hc_lr});
	add_t("output_hc_up.weight", {hc_lr, hc_dim});
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		for (const char *site : {"hc_attn", "hc_ffn"}) {
			const std::string h = p + site;
			add_t(h + "_norm.weight", {hc_dim});
			add_t(h + "_down.weight", {hc_dim, hc_lr});
			add_t(h + "_up.weight", {hc_lr, hc_dim});
			add_t(h + "_inject.weight", {hc_dim, hc});
		}
		add_t(p + "attn_q_norm.weight", {hd});
		add_t(p + "attn_k_norm.weight", {hd});
		add_t(p + "attn_q.weight", {d, 2u * nh * hd});
		add_t(p + "attn_k.weight", {d, nkv * hd});
		add_t(p + "attn_v.weight", {d, nkv * hd});
		add_t(p + "attn_output.weight", {nh * hd, d});
		add_t(p + "ffn_gate_inp.weight", {d, n_exp});
		add_t(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp});
		add_t(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp});
		add_t(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp});
		add_t(p + "ffn_gate_inp_shexp.weight", {d});
		add_t(p + "ffn_gate_shexp.weight", {d, d_ff_sh});
		add_t(p + "ffn_up_shexp.weight", {d, d_ff_sh});
		add_t(p + "ffn_down_shexp.weight", {d_ff_sh, d});
	}

	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(13u));

	add_kv_str("general.architecture", "qwen4exp");
	add_kv_u32("qwen4exp.block_count", n_layers);
	add_kv_u32("qwen4exp.embedding_length", d);
	add_kv_u32("qwen4exp.attention.head_count", nh);
	add_kv_u32("qwen4exp.attention.head_count_kv", nkv);
	add_kv_u32("qwen4exp.attention.key_length", hd);
	add_kv_u32("qwen4exp.full_attention_interval", 1u);
	add_kv_u32("qwen4exp.hyper_connection.count", hc);
	add_kv_u32("qwen4exp.hyper_connection.low_rank", hc_lr);
	add_kv_u32("qwen4exp.expert_count", n_exp);
	add_kv_u32("qwen4exp.expert_used_count", top_k);
	add_kv_u32("qwen4exp.expert_feed_forward_length", d_ff_exp);
	add_kv_u32("qwen4exp.expert_shared_feed_forward_length", d_ff_sh);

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

/* -------------------------------------------------------------------------- */
/* Helpers for synthetic MLX Safetensors checkpoints & HipQuantRegistry tests */
/* -------------------------------------------------------------------------- */

namespace fs = std::filesystem;

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_hip_mlx_") + tag + "_XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		char *d = ::mkdtemp(buf.data());
		if (d)
			path = d;
	}
	~TempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			fs::remove_all(path, ec);
		}
	}
};

uint16_t hip_test_f32_to_bf16(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

uint16_t hip_test_f32_to_f16(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	uint32_t sign = (u >> 16) & 0x8000u;
	int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
	uint32_t mant = (u >> 13) & 0x03FFu;
	if (exp <= 0)
		return static_cast<uint16_t>(sign);
	if (exp >= 31)
		return static_cast<uint16_t>(sign | 0x7C00u);
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

struct MlxSfTensor {
	std::string           name;
	std::string           dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

void write_mlx_safetensors(const fs::path &path, const std::vector<MlxSfTensor> &tensors)
{
	JsonValue hdr = JsonValue::make_object();
	size_t off = 0u;
	for (const auto &t : tensors) {
		JsonValue entry = JsonValue::make_object();
		entry["dtype"] = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(static_cast<int64_t>(d));
		entry["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(off));
		offs.push_back(static_cast<int64_t>(off + t.bytes.size()));
		entry["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(entry);
		off += t.bytes.size();
	}
	std::string hstr = json_stringify(hdr);
	while ((hstr.size() % 8u) != 0u)
		hstr.push_back(' ');

	std::ofstream f(path, std::ios::binary);
	uint64_t hlen = hstr.size();
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
	for (const auto &t : tensors)
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
			static_cast<std::streamsize>(t.bytes.size()));
}

void write_mlx_text(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void add_mlx_float_tensor(std::vector<MlxSfTensor> &list,
			  const std::string &name,
			  const std::vector<uint64_t> &shape,
			  const std::vector<float> &vals,
			  const std::string &dtype = "BF16")
{
	MlxSfTensor t;
	t.name  = name;
	t.dtype = dtype;
	t.shape = shape;
	if (dtype == "F32") {
		t.bytes.resize(vals.size() * 4u);
		std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	} else if (dtype == "F16") {
		t.bytes.resize(vals.size() * 2u);
		for (size_t i = 0; i < vals.size(); i++) {
			uint16_t h = hip_test_f32_to_f16(vals[i]);
			std::memcpy(t.bytes.data() + i * 2u, &h, 2u);
		}
	} else {
		t.bytes.resize(vals.size() * 2u);
		for (size_t i = 0; i < vals.size(); i++) {
			uint16_t h = hip_test_f32_to_bf16(vals[i]);
			std::memcpy(t.bytes.data() + i * 2u, &h, 2u);
		}
	}
	list.push_back(std::move(t));
}

void add_mlx_affine_tensor(std::vector<MlxSfTensor> &list,
			   const std::string &stem,
			   const std::vector<uint64_t> &logical_shape,
			   uint32_t bits,
			   uint32_t group_size,
			   const std::string &scale_dtype,
			   const std::string &bias_dtype,
			   std::mt19937 &rng)
{
	const uint64_t in_dim   = logical_shape.back();
	uint64_t rows = 1u;
	for (size_t i = 0; i + 1u < logical_shape.size(); i++)
		rows *= logical_shape[i];
	const uint64_t w_cols   = (in_dim >> 5) * bits;
	const uint64_t n_groups = in_dim / group_size;
	const uint64_t w_per_g  = (group_size >> 5) * bits;

	std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
	std::vector<uint32_t> w_u32(static_cast<size_t>(rows * w_cols), 0u);
	std::vector<float> scales_f(static_cast<size_t>(rows * n_groups), 0.0f);
	std::vector<float> biases_f(static_cast<size_t>(rows * n_groups), 0.0f);
	const uint32_t qmax = (1u << bits) - 1u;

	for (uint64_t r = 0; r < rows; r++) {
		for (uint64_t g = 0; g < n_groups; g++) {
			float lo = 1e9f, hi = -1e9f;
			std::vector<float> vals(group_size);
			for (uint32_t i = 0; i < group_size; i++) {
				vals[i] = dist(rng);
				lo = std::min(lo, vals[i]);
				hi = std::max(hi, vals[i]);
			}
			const float sc = (hi > lo) ? ((hi - lo) / static_cast<float>(qmax)) : 1e-4f;
			const float bi = lo;
			scales_f[static_cast<size_t>(r * n_groups + g)] = sc;
			biases_f[static_cast<size_t>(r * n_groups + g)] = bi;
			for (uint32_t i = 0; i < group_size; i++) {
				int q = static_cast<int>(std::lround((vals[i] - bi) / sc));
				q = std::max(0, std::min(static_cast<int>(qmax), q));
				const uint64_t bit_off = static_cast<uint64_t>(i) * bits;
				const uint64_t w_off   = r * w_cols + g * w_per_g + (bit_off >> 5);
				const uint32_t shift   = static_cast<uint32_t>(bit_off & 31u);
				w_u32[static_cast<size_t>(w_off)] |= (static_cast<uint32_t>(q) << shift);
				if (shift + bits > 32u)
					w_u32[static_cast<size_t>(w_off + 1u)] |= (static_cast<uint32_t>(q) >> (32u - shift));
			}
		}
	}
	auto w_shape = logical_shape;
	w_shape.back() = w_cols;
	auto s_shape = logical_shape;
	s_shape.back() = n_groups;

	MlxSfTensor wt;
	wt.name  = stem + ".weight";
	wt.dtype = "U32";
	wt.shape = w_shape;
	wt.bytes.resize(w_u32.size() * 4u);
	std::memcpy(wt.bytes.data(), w_u32.data(), wt.bytes.size());
	list.push_back(std::move(wt));

	add_mlx_float_tensor(list, stem + ".scales", s_shape, scales_f, scale_dtype);
	add_mlx_float_tensor(list, stem + ".biases", s_shape, biases_f, bias_dtype);
}

void write_mlx_tiny_tokenizer(const fs::path &dir, uint32_t vocab_size)
{
	JsonValue vocab = JsonValue::make_object();
	for (uint32_t i = 0; i < vocab_size; i++)
		vocab["t" + std::to_string(i)] = static_cast<int64_t>(i);
	JsonValue model = JsonValue::make_object();
	model["type"]   = "BPE";
	model["vocab"]  = std::move(vocab);
	model["merges"] = JsonValue::make_array();
	JsonValue root  = JsonValue::make_object();
	root["model"]   = std::move(model);
	write_mlx_text(dir / "tokenizer.json", json_stringify(root));
}

/* -------------------------------------------------------------------------- */
/* Stage 1A shared helpers: mock launch log + token-grouped MoE sequence check  */
/* -------------------------------------------------------------------------- */

/* Route table (MoeRouteHeader + int32 expert ids + float weights, token-major) at cpu_base + route_off. */
void write_moe_route(void *cpu_base, size_t route_off, uint32_t n_tokens, uint32_t top_k, uint32_t n_exp)
{
	uint8_t *p = static_cast<uint8_t *>(cpu_base) + route_off;
	MoeRouteHeader hdr{};
	hdr.n_tokens        = n_tokens;
	hdr.top_k           = top_k;
	hdr.n_active_remote = n_tokens * top_k;
	std::memcpy(p, &hdr, sizeof(hdr));
	p += sizeof(hdr);
	std::vector<int32_t> ids(static_cast<size_t>(n_tokens) * top_k);
	std::vector<float>   weights(ids.size(), 1.0f / static_cast<float>(top_k));
	for (uint32_t t = 0u; t < n_tokens; t++) {
		for (uint32_t k = 0u; k < top_k; k++)
			ids[static_cast<size_t>(t) * top_k + k] = static_cast<int32_t>((t + 3u * k) % n_exp);
	}
	std::memcpy(p, ids.data(), ids.size() * sizeof(int32_t));
	p += ids.size() * sizeof(int32_t);
	std::memcpy(p, weights.data(), weights.size() * sizeof(float));
}

/* True for the MoE expert-path kernels (router and shared-expert kernels excluded). */
bool wmma_is_moe_expert_kernel(const char *name)
{
	static const char *const kPrefixes[] = {"moe_group", "moe_gather", "moe_ungroup", "moe_gate_up", "moe_down"};
	for (const char *p : kPrefixes) {
		if (std::strncmp(name, p, std::strlen(p)) == 0)
			return true;
	}
	return false;
}

std::vector<mock_hip_launch_record> wmma_moe_launches(const mock_hip_state *st)
{
	std::vector<mock_hip_launch_record> out;
	for (int i = 0; i < st->launch_log_count; i++) {
		if (wmma_is_moe_expert_kernel(st->launch_log[i].name))
			out.push_back(st->launch_log[i]);
	}
	return out;
}

std::string wmma_launch_names(const std::vector<mock_hip_launch_record> &v)
{
	std::string s;
	for (const auto &r : v) {
		if (!s.empty())
			s += ",";
		s += r.name;
	}
	return s;
}

/*
 * The mock log must hold exactly the token-grouped MoE pipeline, in stream order and with the bounded
 * grids: moe_group_tokens (1 workgroup) -> moe_gather_sorted_x (one block per routed slot) ->
 * grouped gate/up (gy = max_tiles) -> grouped down (gy = max_tiles) -> moe_ungroup_weighted_reduce.
 */
bool wmma_grouped_sequence_ok(const mock_hip_state *st,
			      const std::string    &gu_name,
			      const std::string    &dn_name,
			      uint32_t              gu_gx,
			      uint32_t              dn_gx,
			      uint32_t              max_tiles,
			      uint32_t              n_tokens,
			      uint32_t              top_k,
			      uint32_t              d_model)
{
	struct Want {
		std::string  name;
		unsigned int gx, gy, bx;
	};
	const Want want[5] = {
		{"moe_group_tokens",             1u,                  1u,        256u},
		{"moe_gather_sorted_x",          n_tokens * top_k,    1u,        256u},
		{gu_name,                        gu_gx,               max_tiles, 128u},
		{dn_name,                        dn_gx,               max_tiles, 128u},
		{"moe_ungroup_weighted_reduce",  (d_model + 255u) / 256u, n_tokens, 256u},
	};
	const auto v = wmma_moe_launches(st);
	if (v.size() != 5u) {
		std::fprintf(stderr, "  expected 5 MoE expert launches, saw %zu: %s\n", v.size(),
			     wmma_launch_names(v).c_str());
		return false;
	}
	for (size_t i = 0u; i < 5u; i++) {
		const mock_hip_launch_record &r = v[i];
		if (want[i].name != r.name || want[i].gx != r.gx || want[i].gy != r.gy || r.gz != 1u ||
		    want[i].bx != r.bx || r.by != 1u || r.bz != 1u) {
			std::fprintf(stderr,
				     "  MoE launch %zu: expected %s grid (%u,%u,1) block (%u,1,1); "
				     "saw %s grid (%u,%u,%u) block (%u,%u,%u)\n",
				     i, want[i].name.c_str(), want[i].gx, want[i].gy, want[i].bx,
				     r.name, r.gx, r.gy, r.gz, r.bx, r.by, r.bz);
			return false;
		}
	}
	return true;
}

/* Per-token MoE path: exactly the gate/up and down kernels, never a grouped / sort / gather kernel. */
bool wmma_per_token_sequence_ok(const mock_hip_state *st, const std::string &gu_name, const std::string &dn_name)
{
	const std::string got = wmma_launch_names(wmma_moe_launches(st));
	if (got == gu_name + "," + dn_name)
		return true;
	std::fprintf(stderr, "  expected per-token MoE launches %s,%s; saw %s\n", gu_name.c_str(),
		     dn_name.c_str(), got.c_str());
	return false;
}

/* Direct unit tests for HipQuantRegistry vtable, symbol loading, and 3-plane MLX dispatch */
void test_hip_quant_registry()
{
	struct MockLoader {
		std::vector<std::string>                       names;
		std::unordered_map<hipFunction_t, std::string> fn_to_name;
		int                                            fail_at = -1;
	};
	auto mock_get_fn = [](void *ctx, const char *name, hipFunction_t &out) -> int {
		auto &ml = *static_cast<MockLoader *>(ctx);
		const int idx = static_cast<int>(ml.names.size());
		if (ml.fail_at == idx)
			return -ENOENT;
		ml.names.emplace_back(name);
		hipFunction_t handle = reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(idx + 1));
		ml.fn_to_name[handle] = name;
		out = handle;
		return 0;
	};

	struct LaunchCapture {
		const MockLoader *loader = nullptr;
		std::string       fn_name;
		unsigned int      gx = 0u, gy = 0u, gz = 0u;
		unsigned int      bx = 0u, by = 0u, bz = 0u;
		unsigned int      shared_bytes = 0u;
		/* Captured typed copies of param values for the most recent launch */
		std::vector<uintptr_t> ptrs;
		std::vector<uint32_t>  u32s;
		std::vector<uint64_t>  u64s;
		int32_t                single_tok = -1;
		int                    mode = 0; /* 1=mlx_embed, 2=mlx_matmul, 3=mlx_moe_gu, 4=mlx_moe_gu_gen, 5=mlx_moe_dn, 6=mlx_blocks */
	};
	auto capture_launch = [](void *ctx,
				 hipFunction_t fn,
				 unsigned int gx, unsigned int gy, unsigned int gz,
				 unsigned int bx, unsigned int by, unsigned int bz,
				 unsigned int shared_bytes,
				 void **params) -> int {
		auto &cap = *static_cast<LaunchCapture *>(ctx);
		auto it = cap.loader->fn_to_name.find(fn);
		cap.fn_name = (it != cap.loader->fn_to_name.end()) ? it->second : "<unknown>";
		cap.gx = gx; cap.gy = gy; cap.gz = gz;
		cap.bx = bx; cap.by = by; cap.bz = bz;
		cap.shared_bytes = shared_bytes;
		cap.ptrs.clear();
		cap.u32s.clear();
		cap.u64s.clear();
		auto get_ptr = [&](int i) { return reinterpret_cast<uintptr_t>(*static_cast<void *const *>(params[i])); };
		auto get_u32 = [&](int i) { return *static_cast<const uint32_t *>(params[i]); };
		auto get_u64 = [&](int i) { return *static_cast<const uint64_t *>(params[i]); };
		if (cap.mode == 1) { /* embed_lookup_mlx */
			for (int i = 0; i < 5; i++) cap.ptrs.push_back(get_ptr(i));
			for (int i = 5; i < 14; i++) cap.u32s.push_back(get_u32(i));
			cap.single_tok = *static_cast<const int32_t *>(params[14]);
		} else if (cap.mode == 2) { /* matmul_mlx_* */
			for (int i = 0; i < 6; i++) cap.ptrs.push_back(get_ptr(i));
			for (int i = 6; i < 16; i++) cap.u32s.push_back(get_u32(i));
		} else if (cap.mode == 3) { /* moe_gate_up_swiglu_mlx_q* */
			for (int i = 0; i < 9; i++) cap.ptrs.push_back(get_ptr(i));
			for (int i = 9; i < 27; i++) cap.u32s.push_back(get_u32(i));
			for (int i = 27; i < 33; i++) cap.u64s.push_back(get_u64(i));
			cap.u32s.push_back(get_u32(33)); /* up_row_offset */
		} else if (cap.mode == 4) { /* moe_gate_up_swiglu_mlx_generic */
			for (int i = 0; i < 9; i++) cap.ptrs.push_back(get_ptr(i));
			for (int i = 9; i < 29; i++) cap.u32s.push_back(get_u32(i));
			for (int i = 29; i < 35; i++) cap.u64s.push_back(get_u64(i));
			cap.u32s.push_back(get_u32(35)); /* up_row_offset */
		} else if (cap.mode == 5) { /* moe_down_weighted_reduce_mlx_q* */
			for (int i = 0; i < 7; i++) cap.ptrs.push_back(get_ptr(i));
			for (int i = 7; i < 19; i++) cap.u32s.push_back(get_u32(i));
			for (int i = 19; i < 22; i++) cap.u64s.push_back(get_u64(i));
		} else if (cap.mode == 6) { /* matmul_mlx_blocks */
			for (int i = 0; i < 5; i++) cap.ptrs.push_back(get_ptr(i));
			for (int i = 5; i < 17; i++) cap.u32s.push_back(get_u32(i));
			for (int i = 17; i < 20; i++) cap.ptrs.push_back(get_ptr(i));
			for (int i = 20; i < 22; i++) cap.u32s.push_back(get_u32(i));
		}
		return 0;
	};

	HipQuantRegistry reg;
	CHECK(reg.find(WeightFormat::GgmlBlock) != nullptr);
	CHECK(std::strcmp(reg.find(WeightFormat::GgmlBlock)->name, "ggml_block") == 0);
	CHECK(reg.find(WeightFormat::MlxAffine) != nullptr);
	CHECK(std::strcmp(reg.find(WeightFormat::MlxAffine)->name, "mlx_affine") == 0);
	CHECK(reg.find(WeightFormat::Fp8Block2D) != nullptr);
	CHECK(std::strcmp(reg.find(WeightFormat::Fp8Block2D)->name, "fp8_block2d") == 0);
	CHECK(reg.find(WeightFormat::Exl3) != nullptr);
	CHECK(std::strcmp(reg.find(WeightFormat::Exl3)->name, "exl3") == 0);
	CHECK(reg.find(WeightFormat::Unknown) == nullptr);

	/* Mid-load failure must reset all handles cleanly (proving partial GGML handles were cleared) */
	auto fake_ptr = [](uintptr_t v) -> void * { return reinterpret_cast<void *>(v); };
	LaunchCapture cap;
	int dummy_sentinel = 0;
	HipQuantLaunchCtx lc{};
	lc.ctx           = &cap;
	lc.dummy_buf     = &dummy_sentinel;
	lc.launch_kernel = capture_launch;

	MockLoader fail_loader;
	fail_loader.fail_at = static_cast<int>(kSymGgmlWmma + 2u); /* inside the first WMMA kernels of the GGML handler */
	CHECK(reg.load_functions(&fail_loader, mock_get_fn) == -ENOENT);
	cap.loader = &fail_loader;
	{
		HipWeight gg_w{};
		gg_w.format       = WeightFormat::GgmlBlock;
		gg_w.type         = GgmlType::F32;
		gg_w.n_planes     = 1u;
		gg_w.bufs[0]      = fake_ptr(0x100u);
		gg_w.row_bytes[0] = 128u * 4u;
		gg_w.K            = 128u;
		gg_w.R            = 16u;
		CHECK(reg.launch_embed(lc, gg_w, nullptr, fake_ptr(0x200u), 1u, 128u, 0) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(0x200u), 1u, gg_w, nullptr, fake_ptr(0x300u)) == -EINVAL);
	}

	/* Full load resolves 80 + 78 + 26 + 26 + 1 GGML, 20 + 18 + 1 MLX, 5 + 6 + 1 FP8, 31 + 3 EXL3, 7 FP4 and 17 + 3 FITQ = 323 quant symbols */
	MockLoader loader;
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);
	CHECK(loader.names[0] == "embed_lookup");
	CHECK(loader.names[4] == "matmul_q4_0");
	CHECK(loader.names[14] == "matmul_nvfp4");
	/* GGML scalar block: embed, 26 matmul, 26 SwiGLU gate+up, generic, 26 down; followed by WMMA, SiTU, grouped SiTU, blocks. */
	{
		static const char *const kGgmlTags[26] = {
			"f32",   "f16",    "bf16",    "q4_0",   "q4_1",    "q5_0",  "q5_1",
			"q8_0",  "q4_k",   "q5_k",    "q6_k",   "iq4_nl",  "mxfp4", "nvfp4",
			"q2_k",  "q3_k",   "iq2_xxs", "iq2_xs", "iq3_xxs", "iq1_s", "iq3_s",
			"iq2_s", "iq4_xs", "iq1_m",   "tq1_0",  "tq2_0"};
		for (size_t i = 0u; i < 26u; i++) {
			CHECK_EQ_STR(loader.names[1u + i], std::string("matmul_") + kGgmlTags[i]);
			CHECK_EQ_STR(loader.names[27u + i], std::string("moe_gate_up_swiglu_") + kGgmlTags[i]);
			CHECK_EQ_STR(loader.names[54u + i], std::string("moe_down_weighted_reduce_") + kGgmlTags[i]);
			CHECK_EQ_STR(loader.names[kSymGgmlSitu + i], std::string("moe_gate_up_situ_") + kGgmlTags[i]);
			CHECK_EQ_STR(loader.names[kSymGgmlSituWmma + i],
				     std::string("moe_grouped_gate_up_situ_") + kGgmlTags[i] + "_wmma");
		}
		CHECK(loader.names[53] == "moe_gate_up_swiglu_generic");
	}
	CHECK(loader.names[kSymGgmlWmma] == "matmul_f32_wmma");
	CHECK(loader.names[kSymGgmlSitu - 1u] == "moe_grouped_down_tq2_0_wmma");
	CHECK(loader.names[kSymGgmlSitu] == "moe_gate_up_situ_f32");
	CHECK(loader.names[kSymGgmlSituWmma - 1u] == "moe_gate_up_situ_tq2_0");
	CHECK(loader.names[kSymGgmlSituWmma] == "moe_grouped_gate_up_situ_f32_wmma");
	CHECK(loader.names[kSymGgmlDecodeOpt - 1u] == "moe_grouped_gate_up_situ_tq2_0_wmma");
	CHECK(loader.names[kSymGgmlDecodeOpt] == "matmul_f16_narrow");
	CHECK(loader.names[kSymGgmlDecodeOpt + 1u] == "matmul_bf16_narrow");
	CHECK(loader.names[kSymGgmlDecodeOpt + 2u] == "matmul_gate_up_swiglu_f32");
	CHECK(loader.names[kSymMlx - 2u] == "matmul_gate_up_swiglu_q6_k");
	CHECK(loader.names[kSymMlx - 1u] == "matmul_ggml_blocks");
	CHECK(loader.names[kSymMlx] == "embed_lookup_mlx");
	CHECK(loader.names[kSymMlxWmma] == "matmul_mlx_q2_wmma");
	CHECK(loader.names[kSymMlxGateUp] == "matmul_mlx_gate_up_swiglu_q2");
	CHECK(loader.names[kSymFp8 - 2u] == "matmul_mlx_gate_up_swiglu_q8");
	CHECK(loader.names[kSymFp8 - 1u] == "matmul_mlx_blocks");
	CHECK(loader.names[kSymFp8] == "embed_lookup_fp8");
	CHECK(loader.names[kSymFp8 + 2u] == "matmul_fp8_gemm");
	CHECK(loader.names[kSymFp8 + 3u] == "moe_gate_up_swiglu_fp8");
	CHECK(loader.names[kSymFp8 + 4u] == "moe_down_weighted_reduce_fp8");
	CHECK(loader.names[kSymFp8Wmma] == "matmul_fp8_wmma_fp8");
	CHECK(loader.names[kSymExl3 - 2u] == "moe_grouped_down_fp8_wmma_f16");
	CHECK(loader.names[kSymExl3 - 1u] == "matmul_fp8_blocks");
	CHECK(loader.names[kSymExl3] == "matmul_exl3_gemv");
	CHECK(loader.names[kSymExl3 + 1u] == "matmul_exl3_wmma");
	CHECK(loader.names[kSymExl3 + 2u] == "moe_gate_up_swiglu_exl3");
	CHECK(loader.names[kSymExl3 + 3u] == "moe_down_weighted_reduce_exl3");
	CHECK(loader.names[kSymExl3 + 4u] == "moe_grouped_gate_up_swiglu_exl3_wmma");
	CHECK(loader.names[kSymExl3 + 5u] == "moe_grouped_down_exl3_wmma");
	CHECK(loader.names[kSymExl3A8] == "matmul_exl3_wmma_a8");
	CHECK(loader.names[kSymExl3A8 + 1u] == "moe_grouped_gate_up_swiglu_exl3_wmma_a8");
	CHECK(loader.names[kSymExl3A8 + 2u] == "moe_grouped_down_exl3_wmma_a8");
	CHECK(loader.names[kSymFp4] == "embed_lookup_fp4");
	CHECK(loader.names[kSymFp4 + 1u] == "matmul_fp4_gemv");
	CHECK(loader.names[kSymFp4 + 2u] == "matmul_fp4_wmma");
	CHECK(loader.names[kSymFp4 + 3u] == "moe_gate_up_swiglu_fp4");
	CHECK(loader.names[kSymFp4 + 4u] == "moe_down_weighted_reduce_fp4");
	CHECK(loader.names[kSymFp4 + 5u] == "moe_grouped_gate_up_swiglu_fp4_wmma");
	CHECK(loader.names[kSymFp4 + 6u] == "moe_grouped_down_fp4_wmma");
	CHECK(loader.names[kSymFitq - 1u] == "matmul_fp4_blocks");
	CHECK(loader.names[kSymFitq] == "fitq_rotate_in");
	CHECK(loader.names[kSymFitq + 1u] == "fitq_rotate_out");
	CHECK(loader.names[kSymFitq + 2u] == "embed_lookup_fitq_int8row");
	CHECK(loader.names[kSymFitq + 3u] == "embed_lookup_fitq_packedrow");
	CHECK(loader.names[kSymFitq + 4u] == "matmul_fitq_gemv");
	CHECK(loader.names[kSymFitq + 5u] == "matmul_fitq_wmma");
	CHECK(loader.names[kSymFitq + 6u] == "fitq_rotate_in_moe");
	CHECK(loader.names[kSymFitq + 7u] == "moe_gate_up_gemv_fitq");
	CHECK(loader.names[kSymFitq + 8u] == "moe_gate_up_swiglu_fitq");
	CHECK(loader.names[kSymFitq + 9u] == "moe_down_gemv_fitq");
	CHECK(loader.names[kSymFitq + 10u] == "moe_down_weighted_reduce_fitq");
	CHECK(loader.names[kSymFitq + 11u] == "fitq_rotate_in_grouped");
	CHECK(loader.names[kSymFitq + 12u] == "moe_grouped_gate_up_fitq_wmma");
	CHECK(loader.names[kSymFitq + 13u] == "moe_grouped_gate_up_swiglu_epilogue_fitq");
	CHECK(loader.names[kSymFitq + 14u] == "moe_grouped_down_fitq_wmma");
	CHECK(loader.names[kSymFitq + 15u] == "fitq_rotate_out_grouped");
	CHECK(loader.names[kSymFitq + 16u] == "moe_grouped_down_fitq_wmma_acc_i32");
	CHECK(loader.names[kSymFitqA8] == "matmul_fitq_wmma_a8");
	CHECK(loader.names[kSymFitqA8 + 1u] == "moe_grouped_gate_up_fitq_wmma_a8");
	CHECK(loader.names[kSymFitqA8 + 2u] == "moe_grouped_down_fitq_wmma_a8");
	CHECK(loader.names[kSymAwqGptq] == "matmul_awq_gptq_gemv");
	CHECK(loader.names[kSymAwqGptq + 1u] == "matmul_awq_gptq_wmma");
	CHECK(loader.names[kSymAwqGptq + 2u] == "moe_gate_up_swiglu_awq_gptq");
	CHECK(loader.names[kSymAwqGptq + 3u] == "moe_down_weighted_reduce_awq_gptq");
	CHECK(loader.names[kSymAwqGptq + 4u] == "moe_grouped_gate_up_swiglu_awq_gptq_wmma");
	CHECK(loader.names[kSymAwqGptq + 5u] == "moe_grouped_down_awq_gptq_wmma");

	cap.loader = &loader;

	/* 1. embed_lookup_mlx with independent F16 scales & BF16 biases */
	{
		HipWeight emb{};
		emb.format          = WeightFormat::MlxAffine;
		emb.type            = GgmlType::Unknown;
		emb.n_planes        = 3u;
		emb.bits            = 4u;
		emb.group_size      = 64u;
		emb.plane_dtypes[0] = PlaneDtype::U32;
		emb.plane_dtypes[1] = PlaneDtype::F16;
		emb.plane_dtypes[2] = PlaneDtype::BF16;
		emb.bufs[0]         = fake_ptr(0x1000u);
		emb.bufs[1]         = fake_ptr(0x2000u);
		emb.bufs[2]         = fake_ptr(0x3000u);
		emb.row_bytes[0]    = 64u;  /* 128 * 4 / 8 */
		emb.row_bytes[1]    = 4u;   /* 2 * 2B F16 */
		emb.row_bytes[2]    = 4u;   /* 2 * 2B BF16 */
		emb.K               = 128u;
		emb.R               = 64u;

		cap.mode = 1;
		CHECK(reg.launch_embed(lc, emb, nullptr, fake_ptr(0x4000u), 1u, 128u, 7) == 0);
		CHECK(cap.fn_name == "embed_lookup_mlx");
		CHECK(cap.gx == 1u && cap.gy == 1u && cap.bx == 256u);
		CHECK(cap.ptrs[0] == 0x1000u && cap.ptrs[1] == 0x2000u && cap.ptrs[2] == 0x3000u);
		CHECK(cap.ptrs[3] == reinterpret_cast<uintptr_t>(&dummy_sentinel));
		CHECK(cap.ptrs[4] == 0x4000u);
		CHECK(cap.u32s[0] == 1u && cap.u32s[1] == 128u && cap.u32s[2] == 4u && cap.u32s[3] == 64u);
		CHECK(cap.u32s[4] == static_cast<uint32_t>(PlaneDtype::F16));
		CHECK(cap.u32s[5] == static_cast<uint32_t>(PlaneDtype::BF16));
		CHECK(cap.u32s[6] == 64u && cap.u32s[7] == 4u && cap.u32s[8] == 4u);
		CHECK(cap.single_tok == 7);
	}

	/* 2. All 18 (bits, group_size) pairs across embed_lookup_mlx, matmul_mlx_q*, moe_gate_up, moe_down */
	struct VariantSpec {
		uint32_t    bits;
		uint32_t    gs;
		const char *matmul_name;
		const char *moe_gu_name;
		const char *moe_dn_name;
		PlaneDtype  s_dt;
		PlaneDtype  b_dt;
	};
	static const VariantSpec kVariants[18] = {
		{2u,  32u, "matmul_mlx_q2", "moe_gate_up_swiglu_mlx_q2", "moe_down_weighted_reduce_mlx_q2", PlaneDtype::F16,  PlaneDtype::BF16},
		{2u,  64u, "matmul_mlx_q2", "moe_gate_up_swiglu_mlx_q2", "moe_down_weighted_reduce_mlx_q2", PlaneDtype::BF16, PlaneDtype::F32},
		{2u, 128u, "matmul_mlx_q2", "moe_gate_up_swiglu_mlx_q2", "moe_down_weighted_reduce_mlx_q2", PlaneDtype::F32,  PlaneDtype::F16},
		{3u,  32u, "matmul_mlx_q3", "moe_gate_up_swiglu_mlx_q3", "moe_down_weighted_reduce_mlx_q3", PlaneDtype::BF16, PlaneDtype::F16},
		{3u,  64u, "matmul_mlx_q3", "moe_gate_up_swiglu_mlx_q3", "moe_down_weighted_reduce_mlx_q3", PlaneDtype::F16,  PlaneDtype::F32},
		{3u, 128u, "matmul_mlx_q3", "moe_gate_up_swiglu_mlx_q3", "moe_down_weighted_reduce_mlx_q3", PlaneDtype::F32,  PlaneDtype::BF16},
		{4u,  32u, "matmul_mlx_q4", "moe_gate_up_swiglu_mlx_q4", "moe_down_weighted_reduce_mlx_q4", PlaneDtype::F16,  PlaneDtype::BF16},
		{4u,  64u, "matmul_mlx_q4", "moe_gate_up_swiglu_mlx_q4", "moe_down_weighted_reduce_mlx_q4", PlaneDtype::BF16, PlaneDtype::F32},
		{4u, 128u, "matmul_mlx_q4", "moe_gate_up_swiglu_mlx_q4", "moe_down_weighted_reduce_mlx_q4", PlaneDtype::F32,  PlaneDtype::F16},
		{5u,  32u, "matmul_mlx_q5", "moe_gate_up_swiglu_mlx_q5", "moe_down_weighted_reduce_mlx_q5", PlaneDtype::BF16, PlaneDtype::F16},
		{5u,  64u, "matmul_mlx_q5", "moe_gate_up_swiglu_mlx_q5", "moe_down_weighted_reduce_mlx_q5", PlaneDtype::F16,  PlaneDtype::F32},
		{5u, 128u, "matmul_mlx_q5", "moe_gate_up_swiglu_mlx_q5", "moe_down_weighted_reduce_mlx_q5", PlaneDtype::F32,  PlaneDtype::BF16},
		{6u,  32u, "matmul_mlx_q6", "moe_gate_up_swiglu_mlx_q6", "moe_down_weighted_reduce_mlx_q6", PlaneDtype::F16,  PlaneDtype::BF16},
		{6u,  64u, "matmul_mlx_q6", "moe_gate_up_swiglu_mlx_q6", "moe_down_weighted_reduce_mlx_q6", PlaneDtype::BF16, PlaneDtype::F32},
		{6u, 128u, "matmul_mlx_q6", "moe_gate_up_swiglu_mlx_q6", "moe_down_weighted_reduce_mlx_q6", PlaneDtype::F32,  PlaneDtype::F16},
		{8u,  32u, "matmul_mlx_q8", "moe_gate_up_swiglu_mlx_q8", "moe_down_weighted_reduce_mlx_q8", PlaneDtype::BF16, PlaneDtype::F16},
		{8u,  64u, "matmul_mlx_q8", "moe_gate_up_swiglu_mlx_q8", "moe_down_weighted_reduce_mlx_q8", PlaneDtype::F16,  PlaneDtype::F32},
		{8u, 128u, "matmul_mlx_q8", "moe_gate_up_swiglu_mlx_q8", "moe_down_weighted_reduce_mlx_q8", PlaneDtype::F32,  PlaneDtype::BF16},
	};

	for (const auto &vs : kVariants) {
		const uint32_t K = 256u, R = 17u;
		HipWeight w{};
		w.format          = WeightFormat::MlxAffine;
		w.n_planes        = 3u;
		w.bits            = vs.bits;
		w.group_size      = vs.gs;
		w.plane_dtypes[0] = PlaneDtype::U32;
		w.plane_dtypes[1] = vs.s_dt;
		w.plane_dtypes[2] = vs.b_dt;
		w.bufs[0]         = fake_ptr(0x1100u);
		w.bufs[1]         = fake_ptr(0x1200u);
		w.bufs[2]         = fake_ptr(0x1300u);
		w.row_bytes[0]    = (K >> 5) * vs.bits * 4u;
		w.row_bytes[1]    = (K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(vs.s_dt));
		w.row_bytes[2]    = (K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(vs.b_dt));
		w.K               = K;
		w.R               = R;

		cap.mode = 1;
		CHECK(reg.launch_embed(lc, w, fake_ptr(0xA000u), fake_ptr(0xC000u), 2u, K, -1) == 0);
		CHECK(cap.fn_name == "embed_lookup_mlx");
		CHECK(cap.u32s[0] == 2u && cap.u32s[1] == K && cap.u32s[2] == vs.bits && cap.u32s[3] == vs.gs);
		CHECK(cap.u32s[6] == w.row_bytes[0] && cap.u32s[7] == w.row_bytes[1] && cap.u32s[8] == w.row_bytes[2]);
		CHECK(cap.single_tok == -1);

		cap.mode = 2;
		auto matmul_params_ok = [&]() -> bool {
			return cap.ptrs[1] == 0x1100u && cap.ptrs[2] == 0x1200u && cap.ptrs[3] == 0x1300u &&
			       cap.ptrs[4] == 0xB000u && cap.u32s[9] == 1u &&
			       cap.u32s[3] == vs.gs &&
			       cap.u32s[4] == static_cast<uint32_t>(vs.s_dt) &&
			       cap.u32s[5] == static_cast<uint32_t>(vs.b_dt) &&
			       cap.u32s[6] == w.row_bytes[0] && cap.u32s[7] == w.row_bytes[1] &&
			       cap.u32s[8] == w.row_bytes[2];
		};
		/* Prefill nt=10 with bias on the explicit scalar path (nt >= kWmmaMinTokens defaults to *_wmma) */
		HipQuantLaunchCtx lc_scalar = lc;
		lc_scalar.matmul_path       = MatmulPath::Scalar;
		CHECK(reg.launch_matmul(lc_scalar, fake_ptr(0xA000u), 10u, w, fake_ptr(0xB000u), fake_ptr(0xC000u)) == 0);
		CHECK(cap.fn_name == vs.matmul_name);
		CHECK(cap.gx == (R + 3u) / 4u && cap.gy == 2u && cap.bx == 128u);
		CHECK(matmul_params_ok());

		/* The same prefill on the default (Auto) path takes the matrix-core kernel: 64x64 output tiles, same ABI */
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 10u, w, fake_ptr(0xB000u), fake_ptr(0xC000u)) == 0);
		CHECK(cap.fn_name == std::string(vs.matmul_name) + "_wmma");
		CHECK(cap.gx == (R + 63u) / 64u && cap.gy == 1u && cap.gz == 1u && cap.bx == 128u);
		CHECK(matmul_params_ok());

		/* Decode nt=1 without bias -> dummy_buf & has_bias==0 */
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, w, nullptr, fake_ptr(0xC000u)) == 0);
		CHECK(cap.fn_name == vs.matmul_name && cap.gy == 1u);
		CHECK(cap.ptrs[4] == reinterpret_cast<uintptr_t>(&dummy_sentinel) && cap.u32s[9] == 0u &&
		      cap.u32s[3] == vs.gs);

		/* MoE gate+up same-variant (both split and fused_gate_up) */
		HipExpertWeight g{}, u{}, d{};
		g.format = u.format = d.format = WeightFormat::MlxAffine;
		g.n_planes = u.n_planes = d.n_planes = 3u;
		g.bits = u.bits = d.bits = vs.bits;
		g.group_size = u.group_size = d.group_size = vs.gs;
		g.plane_dtypes[0] = u.plane_dtypes[0] = d.plane_dtypes[0] = PlaneDtype::U32;
		g.plane_dtypes[1] = d.plane_dtypes[1] = vs.s_dt;
		g.plane_dtypes[2] = d.plane_dtypes[2] = vs.b_dt;
		u.plane_dtypes[1] = vs.b_dt; /* flipped vs gate to verify independent up dtypes */
		u.plane_dtypes[2] = vs.s_dt;
		g.bufs[0] = fake_ptr(0x2100u); g.bufs[1] = fake_ptr(0x2200u); g.bufs[2] = fake_ptr(0x2300u);
		u.bufs[0] = fake_ptr(0x3100u); u.bufs[1] = fake_ptr(0x3200u); u.bufs[2] = fake_ptr(0x3300u);
		d.bufs[0] = fake_ptr(0x4100u); d.bufs[1] = fake_ptr(0x4200u); d.bufs[2] = fake_ptr(0x4300u);
		for (int p = 0; p < 3; p++) {
			g.row_bytes[p] = w.row_bytes[p];
			d.row_bytes[p] = w.row_bytes[p];
		}
		u.row_bytes[0] = w.row_bytes[0];
		u.row_bytes[1] = (K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(u.plane_dtypes[1]));
		u.row_bytes[2] = (K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(u.plane_dtypes[2]));
		for (int p = 0; p < 3; p++) {
			g.expert_stride[p] = static_cast<uint64_t>(g.row_bytes[p]) * 128u;
			u.expert_stride[p] = static_cast<uint64_t>(u.row_bytes[p]) * 128u;
			d.expert_stride[p] = static_cast<uint64_t>(d.row_bytes[p]) * 256u;
		}
		g.K = u.K = d.K = K;
		g.R = u.R = 128u;
		d.R = 256u;
		g.n_local = u.n_local = d.n_local = 2u;

		cap.mode = 3;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g, u, false,
					     fake_ptr(0x6000u), fake_ptr(0x7000u),
					     2u, K, 128u, 2u, 1u, 3u) == 0);
		CHECK(cap.fn_name == vs.moe_gu_name);
		CHECK(cap.gx == 32u && cap.gy == 4u && cap.bx == 128u);
		CHECK(cap.ptrs[1] == 0x2100u && cap.ptrs[2] == 0x2200u && cap.ptrs[3] == 0x2300u);
		CHECK(cap.ptrs[4] == 0x3100u && cap.ptrs[5] == 0x3200u && cap.ptrs[6] == 0x3300u);
		CHECK(cap.u32s[6] == vs.gs && cap.u32s[7] == vs.gs);
		CHECK(cap.u32s[8] == static_cast<uint32_t>(vs.s_dt));
		CHECK(cap.u32s[9] == static_cast<uint32_t>(vs.b_dt));
		CHECK(cap.u32s[10] == static_cast<uint32_t>(u.plane_dtypes[1]));
		CHECK(cap.u32s[11] == static_cast<uint32_t>(u.plane_dtypes[2]));
		CHECK(cap.u32s.back() == 0u); /* split: up_row_offset == 0 */

		/* Fused gate+up sets up_row_offset == d_ff_exp and requires 2*d_ff_exp expert stride */
		HipExpertWeight g_fused = g;
		g_fused.R = 256u;
		for (int p = 0; p < 3; p++)
			g_fused.expert_stride[p] = static_cast<uint64_t>(g_fused.row_bytes[p]) * 256u;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g_fused, g_fused, true,
					     fake_ptr(0x6000u), fake_ptr(0x7000u),
					     2u, K, 128u, 2u, 1u, 3u) == 0);
		CHECK(cap.fn_name == vs.moe_gu_name);
		CHECK(cap.u32s[6] == vs.gs && cap.u32s[7] == vs.gs);
		CHECK(cap.u32s.back() == 128u);

		/* MoE down */
		cap.mode = 5;
		CHECK(reg.launch_moe_down(lc, fake_ptr(0x7000u), d, fake_ptr(0x6000u),
					  fake_ptr(0x8000u), fake_ptr(0x9000u),
					  2u, 256u, K, 2u, 1u, 3u) == 0);
		CHECK(cap.fn_name == vs.moe_dn_name);
		CHECK(cap.gx == 64u && cap.gy == 2u && cap.bx == 128u);
		CHECK(cap.ptrs[1] == 0x4100u && cap.ptrs[2] == 0x4200u && cap.ptrs[3] == 0x4300u);
		CHECK(cap.u32s[6] == vs.gs);
		CHECK(cap.u32s[7] == static_cast<uint32_t>(vs.s_dt));
		CHECK(cap.u32s[8] == static_cast<uint32_t>(vs.b_dt));
		CHECK(cap.u64s[0] == d.expert_stride[0] &&
		      cap.u64s[1] == d.expert_stride[1] &&
		      cap.u64s[2] == d.expert_stride[2]);
	}

	/* 3. MLX MoE gate+up mixed-precision & matmul_mlx_blocks (3-bit & 6-bit):
	 *    - same bits + differing group_size -> specialized moe_gate_up_swiglu_mlx_q<BITS>
	 *    - differing bits -> moe_gate_up_swiglu_mlx_generic
	 */
	{
		HipExpertWeight g{}, u{};
		g.format = u.format = WeightFormat::MlxAffine;
		g.n_planes = u.n_planes = 3u;
		g.bits = 3u; g.group_size = 32u;
		u.bits = 3u; u.group_size = 128u;
		g.plane_dtypes[0] = u.plane_dtypes[0] = PlaneDtype::U32;
		g.plane_dtypes[1] = PlaneDtype::F16;  g.plane_dtypes[2] = PlaneDtype::BF16;
		u.plane_dtypes[1] = PlaneDtype::BF16; u.plane_dtypes[2] = PlaneDtype::F32;
		g.bufs[0] = fake_ptr(0x5100u); g.bufs[1] = fake_ptr(0x5200u); g.bufs[2] = fake_ptr(0x5300u);
		u.bufs[0] = fake_ptr(0x6100u); u.bufs[1] = fake_ptr(0x6200u); u.bufs[2] = fake_ptr(0x6300u);
		g.row_bytes[0] = (128u >> 5) * 3u * 4u; g.row_bytes[1] = 4u * 2u; g.row_bytes[2] = 4u * 2u;
		u.row_bytes[0] = (128u >> 5) * 3u * 4u; u.row_bytes[1] = 1u * 2u; u.row_bytes[2] = 1u * 4u;
		for (int p = 0; p < 3; p++) {
			g.expert_stride[p] = static_cast<uint64_t>(g.row_bytes[p]) * 64u;
			u.expert_stride[p] = static_cast<uint64_t>(u.row_bytes[p]) * 64u;
		}
		g.K = u.K = 128u; g.R = u.R = 64u; g.n_local = u.n_local = 2u;

		cap.mode = 3;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x10u), g, u, false,
					     fake_ptr(0x20u), fake_ptr(0x30u),
					     1u, 128u, 64u, 2u, 0u, 2u) == 0);
		CHECK(cap.fn_name == "moe_gate_up_swiglu_mlx_q3");
		CHECK(cap.u32s[6] == 32u && cap.u32s[7] == 128u);

		/* Differing bits (Q4_G64 + Q8_G32 and Q3_G32 + Q5_G64) dispatch to generic fallback */
		g.bits = 4u; g.group_size = 64u;
		u.bits = 8u; u.group_size = 32u;
		g.row_bytes[0] = 64u; g.row_bytes[1] = 4u;  g.row_bytes[2] = 4u;
		u.row_bytes[0] = 128u; u.row_bytes[1] = 8u; u.row_bytes[2] = 16u;
		for (int p = 0; p < 3; p++) {
			g.expert_stride[p] = static_cast<uint64_t>(g.row_bytes[p]) * 64u;
			u.expert_stride[p] = static_cast<uint64_t>(u.row_bytes[p]) * 64u;
		}

		cap.mode = 4;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x10u), g, u, false,
					     fake_ptr(0x20u), fake_ptr(0x30u),
					     1u, 128u, 64u, 2u, 0u, 2u) == 0);
		CHECK(cap.fn_name == "moe_gate_up_swiglu_mlx_generic");
		CHECK(cap.u32s[6] == 4u && cap.u32s[7] == 64u && cap.u32s[8] == 8u && cap.u32s[9] == 32u);
		CHECK(cap.u32s[10] == static_cast<uint32_t>(PlaneDtype::F16));
		CHECK(cap.u32s[11] == static_cast<uint32_t>(PlaneDtype::BF16));
		CHECK(cap.u32s[12] == static_cast<uint32_t>(PlaneDtype::BF16));
		CHECK(cap.u32s[13] == static_cast<uint32_t>(PlaneDtype::F32));

		/* matmul_mlx_blocks (HeadScreen) for 3-bit and 6-bit MLX lm_head */
		for (const uint32_t blk_bits : {3u, 6u}) {
			const uint32_t gs = (blk_bits == 3u) ? 32u : 64u;
			HipWeight lm{};
			lm.format          = WeightFormat::MlxAffine;
			lm.n_planes        = 3u;
			lm.bits            = blk_bits;
			lm.group_size      = gs;
			lm.plane_dtypes[0] = PlaneDtype::U32;
			lm.plane_dtypes[1] = PlaneDtype::F16;
			lm.plane_dtypes[2] = PlaneDtype::BF16;
			lm.bufs[0]         = fake_ptr(0x1100u);
			lm.bufs[1]         = fake_ptr(0x1200u);
			lm.bufs[2]         = fake_ptr(0x1300u);
			lm.K               = 256u;
			lm.R               = 512u;
			lm.row_bytes[0]    = (lm.K >> 5) * blk_bits * 4u;
			lm.row_bytes[1]    = (lm.K / gs) * 2u;
			lm.row_bytes[2]    = (lm.K / gs) * 2u;

			cap.mode = 6;
			CHECK(reg.launch_matmul_blocks(lc, fake_ptr(0xA000u), 2u, lm, fake_ptr(0xC000u),
						       2048u, 4u, fake_ptr(0xD100u), fake_ptr(0xD200u),
						       fake_ptr(0xD300u), 16u, true) == 0);
			CHECK(cap.fn_name == "matmul_mlx_blocks");
			CHECK(cap.gx == 16u * 32u && cap.gy == 2u && cap.bx == 128u);
			CHECK(cap.u32s[3] == blk_bits && cap.u32s[4] == gs);
			CHECK(cap.u32s[7] == lm.row_bytes[0]);
			CHECK(cap.u32s[13] == 1u); /* use_ids */
		}

		/* Cross-format (GgmlBlock + MlxAffine) must fail with -ENOTSUP */
		HipExpertWeight gg{};
		gg.format = WeightFormat::GgmlBlock;
		gg.type = GgmlType::Q4_0;
		gg.n_planes = 1u;
		gg.bufs[0] = fake_ptr(0x7100u);
		gg.row_bytes[0] = 72u;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x10u), gg, u, false,
					     fake_ptr(0x20u), fake_ptr(0x30u),
					     1u, 128u, 64u, 2u, 0u, 2u) == -ENOTSUP);
	}

	/* 3b. Fused dense gate+up+SwiGLU for MLX Affine + GGML and narrow-R BF16/F16 dispatch */
	{
		cap.mode = 0;
		static const char *const kMlxGuNames[6] = {
			"matmul_mlx_gate_up_swiglu_q2",
			"matmul_mlx_gate_up_swiglu_q3",
			"matmul_mlx_gate_up_swiglu_q4",
			"matmul_mlx_gate_up_swiglu_q5",
			"matmul_mlx_gate_up_swiglu_q6",
			"matmul_mlx_gate_up_swiglu_q8",
		};
		for (size_t vi = 0u; vi < 18u; vi++) {
			const auto &vs = kVariants[vi];
			const uint32_t K = 256u, R = 17u;
			HipWeight gw{}, uw{};
			gw.format = uw.format = WeightFormat::MlxAffine;
			gw.n_planes = uw.n_planes = 3u;
			gw.bits = uw.bits = vs.bits;
			gw.group_size = uw.group_size = vs.gs;
			gw.plane_dtypes[0] = uw.plane_dtypes[0] = PlaneDtype::U32;
			gw.plane_dtypes[1] = vs.s_dt; gw.plane_dtypes[2] = vs.b_dt;
			uw.plane_dtypes[1] = vs.b_dt; uw.plane_dtypes[2] = vs.s_dt;
			gw.bufs[0] = fake_ptr(0x3100u); gw.bufs[1] = fake_ptr(0x3200u); gw.bufs[2] = fake_ptr(0x3300u);
			uw.bufs[0] = fake_ptr(0x4100u); uw.bufs[1] = fake_ptr(0x4200u); uw.bufs[2] = fake_ptr(0x4300u);
			gw.row_bytes[0] = uw.row_bytes[0] = (K / 32u) * vs.bits * 4u;
			gw.row_bytes[1] = (K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(vs.s_dt));
			gw.row_bytes[2] = (K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(vs.b_dt));
			uw.row_bytes[1] = (K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(vs.b_dt));
			uw.row_bytes[2] = (K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(vs.s_dt));
			gw.K = uw.K = K;
			gw.R = uw.R = R;

			CHECK(reg.launch_gate_up_swiglu(lc, fake_ptr(0xA000u), 1u, gw, uw, fake_ptr(0xC000u)) == 0);
			CHECK_EQ_STR(cap.fn_name, kMlxGuNames[vi / 3u]);
			CHECK(cap.gx == (R + 3u) / 4u && cap.gy == 1u && cap.bx == 128u);

			/* WMMA prefill (nt=8) defers to tensor cores via -ENOTSUP */
			CHECK(reg.launch_gate_up_swiglu(lc, fake_ptr(0xA000u), 8u, gw, uw, fake_ptr(0xC000u)) == -ENOTSUP);
		}

		/* GGML dense gate+up+SwiGLU for supported types + fallbacks */
		const struct { GgmlType t; const char *name; uint32_t rb; } kGgmlGu[] = {
			{GgmlType::F32,  "matmul_gate_up_swiglu_f32",  256u * 4u},
			{GgmlType::F16,  "matmul_gate_up_swiglu_f16",  256u * 2u},
			{GgmlType::BF16, "matmul_gate_up_swiglu_bf16", 256u * 2u},
			{GgmlType::Q4_0, "matmul_gate_up_swiglu_q4_0", 8u * 18u},
			{GgmlType::Q8_0, "matmul_gate_up_swiglu_q8_0", 8u * 34u},
			{GgmlType::Q4_K, "matmul_gate_up_swiglu_q4_k", 144u},
			{GgmlType::Q6_K, "matmul_gate_up_swiglu_q6_k", 210u},
		};
		for (const auto &gs : kGgmlGu) {
			HipWeight gw{}, uw{};
			gw.format = uw.format = WeightFormat::GgmlBlock;
			gw.type = uw.type = gs.t;
			gw.n_planes = uw.n_planes = 1u;
			gw.bufs[0] = fake_ptr(0x5100u);
			uw.bufs[0] = fake_ptr(0x5200u);
			gw.row_bytes[0] = uw.row_bytes[0] = gs.rb;
			gw.K = uw.K = 256u;
			gw.R = uw.R = 64u;
			CHECK(reg.launch_gate_up_swiglu(lc, fake_ptr(0xA000u), 1u, gw, uw, fake_ptr(0xC000u)) == 0);
			CHECK_EQ_STR(cap.fn_name, gs.name);
			CHECK(cap.gx == 16u && cap.gy == 1u && cap.bx == 128u);
			CHECK(reg.launch_gate_up_swiglu(lc, fake_ptr(0xA000u), 8u, gw, uw, fake_ptr(0xC000u)) == -ENOTSUP);
		}
		/* Unsupported GGML type (Q2_K) and mismatched types return -ENOTSUP */
		HipWeight w_q2k{}, w_bf16{};
		w_q2k.format = w_bf16.format = WeightFormat::GgmlBlock;
		w_q2k.type = GgmlType::Q2_K; w_bf16.type = GgmlType::BF16;
		w_q2k.n_planes = w_bf16.n_planes = 1u;
		w_q2k.bufs[0] = fake_ptr(0x5300u); w_bf16.bufs[0] = fake_ptr(0x5400u);
		w_q2k.row_bytes[0] = 84u; w_bf16.row_bytes[0] = 512u;
		w_q2k.K = w_bf16.K = 256u; w_q2k.R = w_bf16.R = 64u;
		CHECK(reg.launch_gate_up_swiglu(lc, fake_ptr(0xA000u), 1u, w_q2k, w_q2k, fake_ptr(0xC000u)) == -ENOTSUP);
		CHECK(reg.launch_gate_up_swiglu(lc, fake_ptr(0xA000u), 1u, w_q2k, w_bf16, fake_ptr(0xC000u)) == -ENOTSUP);

		/* Narrow-R multi-warp BF16/F16 dispatch (nt==1, R<=512, K>=512, K%8==0) */
		for (const auto &ns : std::vector<std::pair<GgmlType, std::pair<const char *, const char *>>>{
			     {GgmlType::BF16, {"matmul_bf16_narrow", "matmul_bf16"}},
			     {GgmlType::F16,  {"matmul_f16_narrow",  "matmul_f16"}}}) {
			HipWeight wn{};
			wn.format = WeightFormat::GgmlBlock;
			wn.type = ns.first;
			wn.n_planes = 1u;
			wn.bufs[0] = fake_ptr(0x6100u);
			wn.K = 2048u;
			wn.R = 32u;
			wn.row_bytes[0] = wn.K * 2u;
			CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, wn, nullptr, fake_ptr(0xC000u)) == 0);
			CHECK_EQ_STR(cap.fn_name, ns.second.first);
			CHECK(cap.gx == 32u && cap.gy == 1u && cap.bx == 128u);

			/* R=512 still qualifies; R=516 falls back to standard 4-row matmul */
			wn.R = 512u;
			CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, wn, nullptr, fake_ptr(0xC000u)) == 0);
			CHECK_EQ_STR(cap.fn_name, ns.second.first);
			CHECK(cap.gx == 512u && cap.gy == 1u);

			wn.R = 516u;
			CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, wn, nullptr, fake_ptr(0xC000u)) == 0);
			CHECK_EQ_STR(cap.fn_name, ns.second.second);
			CHECK(cap.gx == 129u && cap.gy == 1u);

			/* nt=2 falls back to standard matmul */
			wn.R = 32u;
			CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 2u, wn, nullptr, fake_ptr(0xC000u)) == 0);
			CHECK_EQ_STR(cap.fn_name, ns.second.second);
			CHECK(cap.gx == 8u && cap.gy == 1u);
		}
	}

	/* 4. Invalid plane descriptors, dtypes, alignments, minimum widths, null pointers, and validate_bundle */
	{
		cap.mode = 0;
		HipWeight bad{};
		bad.format = WeightFormat::MlxAffine;
		bad.n_planes = 2u; /* must be 3 */
		bad.bits = 4u; bad.group_size = 64u;
		bad.plane_dtypes[0] = PlaneDtype::U32;
		bad.plane_dtypes[1] = PlaneDtype::F16;
		bad.plane_dtypes[2] = PlaneDtype::F16;
		bad.bufs[0] = fake_ptr(1u); bad.bufs[1] = fake_ptr(2u); bad.bufs[2] = fake_ptr(3u);
		bad.row_bytes[0] = 64u; bad.row_bytes[1] = 4u; bad.row_bytes[2] = 4u;
		bad.K = 128u; bad.R = 16u;
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) == -EINVAL);

		bad.n_planes = 3u;
		bad.bufs[2] = nullptr;
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) == -EINVAL);

		bad.bufs[2] = fake_ptr(3u);
		bad.bits = 7u; /* unsupported bit width */
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) == -EINVAL);
		bad.bits = 4u;
		bad.K = 96u; /* not divisible by group_size=64 */
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) == -EINVAL);

		bad.K = 128u;
		bad.row_bytes[0] = 66u; /* not 4-byte aligned */
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) == -EINVAL);

		/* Minimum row byte widths for K=128 (Q4_G64 requires >=64B w, >=4B F16 scales, >=4B F16 biases) */
		bad.row_bytes[0] = 60u;
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) == -EINVAL);
		bad.row_bytes[0] = 64u;
		bad.row_bytes[1] = 2u; /* too short for 2 F16 groups */
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) == -EINVAL);
		bad.row_bytes[1] = 4u;
		bad.row_bytes[2] = 2u; /* too short for 2 F16 groups */
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) == -EINVAL);

		/* Natural element alignment on row_bytes[1..2] */
		bad.plane_dtypes[1] = PlaneDtype::F32;
		bad.row_bytes[1] = 10u; /* >= 8B but not 4-byte aligned for F32 */
		bad.row_bytes[2] = 4u;
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) == -EINVAL);
		bad.plane_dtypes[1] = PlaneDtype::F16;
		bad.row_bytes[1] = 4u;
		bad.row_bytes[2] = 5u; /* >= 4B but not 2-byte aligned for F16 */
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) == -EINVAL);

		/* Natural element alignment and minimum expert_stride on MoE weights */
		HipExpertWeight eb{};
		eb.format = WeightFormat::MlxAffine;
		eb.n_planes = 3u;
		eb.bits = 4u; eb.group_size = 64u;
		eb.plane_dtypes[0] = PlaneDtype::U32;
		eb.plane_dtypes[1] = PlaneDtype::F32;
		eb.plane_dtypes[2] = PlaneDtype::F16;
		eb.bufs[0] = fake_ptr(1u); eb.bufs[1] = fake_ptr(2u); eb.bufs[2] = fake_ptr(3u);
		eb.row_bytes[0] = 64u; eb.row_bytes[1] = 8u; eb.row_bytes[2] = 4u;
		eb.expert_stride[0] = 64u * 16u;
		eb.expert_stride[1] = 8u * 16u + 2u; /* unaligned for F32 */
		eb.expert_stride[2] = 4u * 16u;
		eb.K = 128u; eb.R = 16u; eb.n_local = 2u;
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), eb, fake_ptr(20u), fake_ptr(30u), fake_ptr(40u),
					  1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		eb.expert_stride[1] = 8u * 16u;
		eb.expert_stride[2] = 4u * 16u + 1u; /* unaligned for F16 */
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), eb, fake_ptr(20u), fake_ptr(30u), fake_ptr(40u),
					  1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		eb.expert_stride[2] = 4u * 15u; /* < R * row_bytes[2] */
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), eb, fake_ptr(20u), fake_ptr(30u), fake_ptr(40u),
					  1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		eb.expert_stride[2] = 4u * 16u;
		/* Fused gate+up with only 1*d_ff_exp expert_stride (needs 2*d_ff_exp) fails */
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), eb, eb, true, fake_ptr(20u), fake_ptr(30u),
					     1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);

		/* Null activation / index / weight / output pointer guards (GGML & MLX) */
		bad.row_bytes[2] = 4u; /* now valid MLX weight */
		CHECK(reg.launch_embed(lc, bad, nullptr, fake_ptr(20u), 2u, 128u, -1) == -EINVAL);
		CHECK(reg.launch_embed(lc, bad, fake_ptr(10u), nullptr, 2u, 128u, -1) == -EINVAL);
		CHECK(reg.launch_embed(lc, bad, nullptr, nullptr, 1u, 128u, 0) == -EINVAL);
		CHECK(reg.launch_matmul(lc, nullptr, 1u, bad, nullptr, fake_ptr(20u)) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, nullptr) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, nullptr, eb, eb, false, fake_ptr(20u), fake_ptr(30u),
					     1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), eb, eb, false, nullptr, fake_ptr(30u),
					     1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), eb, eb, false, fake_ptr(20u), nullptr,
					     1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, nullptr, eb, fake_ptr(20u), fake_ptr(30u), fake_ptr(40u),
					  1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), eb, nullptr, fake_ptr(30u), fake_ptr(40u),
					  1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), eb, fake_ptr(20u), nullptr, fake_ptr(40u),
					  1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), eb, fake_ptr(20u), fake_ptr(30u), nullptr,
					  1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);

		HipWeight gg_ok{};
		gg_ok.format = WeightFormat::GgmlBlock;
		gg_ok.type = GgmlType::F32;
		gg_ok.n_planes = 1u;
		gg_ok.bufs[0] = fake_ptr(1u);
		gg_ok.row_bytes[0] = 128u * 4u;
		gg_ok.K = 128u; gg_ok.R = 16u;
		CHECK(reg.launch_embed(lc, gg_ok, nullptr, fake_ptr(20u), 2u, 128u, -1) == -EINVAL);
		CHECK(reg.launch_embed(lc, gg_ok, fake_ptr(10u), nullptr, 2u, 128u, -1) == -EINVAL);
		CHECK(reg.launch_matmul(lc, nullptr, 1u, gg_ok, nullptr, fake_ptr(20u)) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, gg_ok, nullptr, nullptr) == -EINVAL);
		HipExpertWeight gge{};
		gge.format = WeightFormat::GgmlBlock;
		gge.type = GgmlType::F32;
		gge.n_planes = 1u;
		gge.bufs[0] = fake_ptr(1u);
		gge.row_bytes[0] = 128u * 4u;
		gge.expert_stride[0] = 128u * 4u * 16u;
		gge.K = 128u; gge.R = 16u; gge.n_local = 2u;
		CHECK(reg.launch_moe_gate_up(lc, nullptr, gge, gge, false, fake_ptr(20u), fake_ptr(30u),
					     1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), gge, gge, false, nullptr, fake_ptr(30u),
					     1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), gge, gge, false, fake_ptr(20u), nullptr,
					     1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, nullptr, gge, fake_ptr(20u), fake_ptr(30u), fake_ptr(40u),
					  1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), gge, nullptr, fake_ptr(30u), fake_ptr(40u),
					  1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), gge, fake_ptr(20u), nullptr, fake_ptr(40u),
					  1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), gge, fake_ptr(20u), fake_ptr(30u), nullptr,
					  1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);

		/* validate_bundle(): reject unknown GgmlType under GgmlBlock & bad MLX bundles before VRAM upload */
		WeightBundle wb_unknown{};
		wb_unknown.format = WeightFormat::GgmlBlock;
		wb_unknown.ggml_type = GgmlType::Unknown;
		wb_unknown.n_planes = 1u;
		wb_unknown.planes[0].row_bytes = 80u;
		CHECK(reg.validate_bundle(wb_unknown, 128u, 16u, false) == -ENOTSUP);

		WeightBundle wb_gg_ok{};
		wb_gg_ok.format = WeightFormat::GgmlBlock;
		wb_gg_ok.ggml_type = GgmlType::Q4_0;
		wb_gg_ok.n_planes = 1u;
		wb_gg_ok.planes[0].row_bytes = 72u;
		CHECK(reg.validate_bundle(wb_gg_ok, 128u, 16u, false) == 0);
		wb_gg_ok.planes[0].row_bytes = 36u; /* too short for K=128 Q4_0 */
		CHECK(reg.validate_bundle(wb_gg_ok, 128u, 16u, false) == -EINVAL);

		WeightBundle wb_mlx{};
		wb_mlx.format = WeightFormat::MlxAffine;
		wb_mlx.n_planes = 3u;
		wb_mlx.planes[0].dtype = PlaneDtype::U32;
		wb_mlx.planes[1].dtype = PlaneDtype::F32;
		wb_mlx.planes[2].dtype = PlaneDtype::BF16;
		for (uint32_t vb : {2u, 3u, 4u, 5u, 6u, 8u}) {
			for (uint32_t vgs : {32u, 64u, 128u}) {
				wb_mlx.bits = vb;
				wb_mlx.group_size = vgs;
				wb_mlx.planes[0].row_bytes = (128u >> 5) * vb * 4u;
				wb_mlx.planes[1].row_bytes = (128u / vgs) * 4u;
				wb_mlx.planes[2].row_bytes = (128u / vgs) * 2u;
				CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == 0);
				CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, true) == 0); /* 0 expert_stride defaults to R*row_bytes */
			}
		}
		/* Truncated row_bytes[0] must fail with -EINVAL */
		wb_mlx.bits = 3u;
		wb_mlx.group_size = 64u;
		wb_mlx.planes[0].row_bytes = ((128u >> 5) * 3u * 4u) - 4u;
		wb_mlx.planes[1].row_bytes = 8u;
		wb_mlx.planes[2].row_bytes = 4u;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL);
		wb_mlx.planes[0].row_bytes = (128u >> 5) * 3u * 4u;
		wb_mlx.planes[1].row_bytes = 10u; /* F32 unaligned */
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL);
		wb_mlx.planes[1].row_bytes = 8u;
		for (uint32_t bad_bits : {1u, 7u}) {
			wb_mlx.bits = bad_bits;
			CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -ENOTSUP);
		}
		wb_mlx.bits = 4u;
		for (uint32_t bad_gs : {16u, 256u}) {
			wb_mlx.group_size = bad_gs;
			CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -ENOTSUP);
		}
		wb_mlx.group_size = 64u;
		wb_mlx.planes[0].row_bytes = 64u;

		/* Non-RowMajor plane layout rejected by built-in GgmlBlock and MlxAffine validators */
		wb_gg_ok.planes[0].row_bytes = 72u;
		wb_gg_ok.planes[0].layout    = PlaneLayout::Tiled2D;
		CHECK(reg.validate_bundle(wb_gg_ok, 128u, 16u, false) == -EINVAL);
		wb_mlx.bits             = 4u;
		wb_mlx.planes[1].layout = PlaneLayout::InputVec;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL);
		/* Built-in HIP launchers reject non-RowMajor plane layouts and non-zero tile_row_phase */
		HipWeight bad_gg{};
		bad_gg.format           = WeightFormat::GgmlBlock;
		bad_gg.type             = GgmlType::Q4_0;
		bad_gg.n_planes         = 1u;
		bad_gg.plane_layouts[0] = PlaneLayout::Tiled2D;
		bad_gg.bufs[0]          = fake_ptr(0x10u);
		bad_gg.row_bytes[0]     = 72u;
		bad_gg.K                = 128u;
		bad_gg.R                = 16u;
		CHECK(reg.launch_embed(lc, bad_gg, nullptr, fake_ptr(40u), 1u, 128u, 0) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad_gg, nullptr, fake_ptr(20u)) == -EINVAL);
		bad_gg.plane_layouts[0]  = PlaneLayout::RowMajor;
		bad_gg.tile_row_phase[0] = 1u;
		CHECK(reg.launch_embed(lc, bad_gg, nullptr, fake_ptr(40u), 1u, 128u, 0) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad_gg, nullptr, fake_ptr(20u)) == -EINVAL);
		wb_gg_ok.planes[0].layout         = PlaneLayout::RowMajor;
		wb_gg_ok.planes[0].tile_row_phase = 1u;
		CHECK(reg.validate_bundle(wb_gg_ok, 128u, 16u, false) == -EINVAL);
		wb_mlx.planes[1].layout         = PlaneLayout::RowMajor;
		wb_mlx.planes[1].tile_row_phase = 2u;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL);
		bad.tile_row_phase[1] = 1u;
		CHECK(reg.launch_embed(lc, bad, nullptr, fake_ptr(40u), 1u, 128u, 0) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) == -EINVAL);
		bad.tile_row_phase[1] = 0u;
		HipExpertWeight bad_gge = gge;
		bad_gge.plane_layouts[0] = PlaneLayout::Tiled2D;
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), bad_gge, fake_ptr(20u),
					  fake_ptr(30u), fake_ptr(40u), 1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);

		/* Fused MoE gate+up with empty up{} aliases gate cleanly on both GGML and MLX */
		HipExpertWeight empty_up{};
		empty_up.format = WeightFormat::Unknown;
		HipExpertWeight fused_gg = gge;
		fused_gg.R               = 32u;
		fused_gg.expert_stride[0] = 32u * 72u;
		cap.mode = 0;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), fused_gg, empty_up, true,
					     fake_ptr(20u), fake_ptr(30u),
					     1u, 128u, 16u, 2u, 0u, 2u) == 0);

		HipExpertWeight fused_mlx{};
		fused_mlx.format           = WeightFormat::MlxAffine;
		fused_mlx.n_planes         = 3u;
		fused_mlx.bits             = 4u;
		fused_mlx.group_size       = 64u;
		fused_mlx.plane_dtypes[0]  = PlaneDtype::U32;  fused_mlx.row_bytes[0] = 64u; fused_mlx.expert_stride[0] = 32u * 64u;
		fused_mlx.plane_dtypes[1]  = PlaneDtype::F16;  fused_mlx.row_bytes[1] = 4u;  fused_mlx.expert_stride[1] = 32u * 4u;
		fused_mlx.plane_dtypes[2]  = PlaneDtype::BF16; fused_mlx.row_bytes[2] = 4u;  fused_mlx.expert_stride[2] = 32u * 4u;
		fused_mlx.bufs[0]          = fake_ptr(0x100u);
		fused_mlx.bufs[1]          = fake_ptr(0x200u);
		fused_mlx.bufs[2]          = fake_ptr(0x300u);
		fused_mlx.K                = 128u;
		fused_mlx.R                = 32u;
		fused_mlx.n_local          = 2u;
		cap.mode = 3;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), fused_mlx, empty_up, true,
					     fake_ptr(20u), fake_ptr(30u),
					     1u, 128u, 16u, 2u, 0u, 2u) == 0);
		CHECK(cap.fn_name == "moe_gate_up_swiglu_mlx_q4");
		/* Confirm MLX launcher rejects non-RowMajor layout */
		HipExpertWeight bad_mlx = fused_mlx;
		bad_mlx.plane_layouts[1] = PlaneLayout::InputVec;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), bad_mlx, empty_up, true,
					     fake_ptr(20u), fake_ptr(30u),
					     1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);
	}

	/* 6. Custom HipQuantOps registration + HipQuantDeviceOps shared LUT lifecycle + 2D tiled/aux bundle */
	{
		struct FakeDevCtx {
			int   allocs      = 0;
			int   frees       = 0;
			bool  fail_alloc  = false;
			void *last_ptr    = nullptr;
		};
		auto fake_alloc_upload = [](void *raw, const void *src, size_t nbytes, void *&out_dev) -> int {
			auto *c = static_cast<FakeDevCtx *>(raw);
			if (c->fail_alloc || !src || nbytes == 0u)
				return -ENOMEM;
			c->allocs++;
			out_dev = reinterpret_cast<void *>(static_cast<uintptr_t>(0xA0000u + static_cast<uintptr_t>(c->allocs) * 0x100u));
			c->last_ptr = out_dev;
			return 0;
		};
		auto fake_free_dev = [](void *raw, void *ptr) {
			auto *c = static_cast<FakeDevCtx *>(raw);
			if (ptr)
				c->frees++;
		};

		struct CustomTiledState {
			void *lut_dev = nullptr;
			int   loaded  = 0;
		};
		const auto kCustomFmt = static_cast<WeightFormat>(98u);
		CustomTiledState custom_st{};

		HipQuantOps custom_ops{};
		custom_ops.format = kCustomFmt;
		custom_ops.name   = "custom_tiled_aux";
		custom_ops.load_functions = [](void *st_raw, void *, HipQuantGetFn,
					       const HipQuantDeviceOps *dev_ops) -> int {
			auto *st = static_cast<CustomTiledState *>(st_raw);
			static const uint32_t kLut[4] = {1u, 2u, 3u, 4u};
			if (dev_ops && dev_ops->alloc_upload) {
				int rc = dev_ops->alloc_upload(dev_ops->ctx, kLut, sizeof(kLut), st->lut_dev);
				if (rc != 0)
					return rc;
			}
			st->loaded = 1;
			return 0;
		};
		custom_ops.reset = [](void *st_raw, const HipQuantDeviceOps *dev_ops) {
			auto *st = static_cast<CustomTiledState *>(st_raw);
			if (st->lut_dev && dev_ops && dev_ops->free_dev)
				dev_ops->free_dev(dev_ops->ctx, st->lut_dev);
			st->lut_dev = nullptr;
			st->loaded  = 0;
		};
		custom_ops.validate_bundle = [](const WeightBundle &wb, uint32_t K, uint32_t R, bool) -> int {
			if (wb.n_planes != 3u || K == 0u || R == 0u)
				return -EINVAL;
			if (wb.planes[0].layout != PlaneLayout::Tiled2D || wb.planes[0].tile_r != 16u ||
			    wb.planes[1].layout != PlaneLayout::InputVec ||
			    wb.planes[2].layout != PlaneLayout::OutputVec)
				return -EINVAL;
			return 0;
		};
		custom_ops.launch_embed = [](const void *, const HipQuantLaunchCtx &, const HipWeight &,
					     void *, void *, uint32_t, uint32_t, int32_t) { return 0; };
		custom_ops.launch_matmul = [](const void *st_raw, const HipQuantLaunchCtx &, void *,
					      uint32_t, const HipWeight &w, void *, void *) {
			const auto *st = static_cast<const CustomTiledState *>(st_raw);
			return (st->loaded && st->lut_dev &&
				w.plane_layouts[0] == PlaneLayout::Tiled2D &&
				w.plane_layouts[1] == PlaneLayout::InputVec &&
				w.plane_layouts[2] == PlaneLayout::OutputVec &&
				w.format_flags == 0x5u && w.format_meta[0] == 0xCAFEull) ? 0 : -EINVAL;
		};
		custom_ops.launch_moe_gate_up = [](const void *, const HipQuantLaunchCtx &, void *,
						   const HipExpertWeight &, const HipExpertWeight &, bool,
						   void *, void *, uint32_t, uint32_t, uint32_t, uint32_t,
						   uint32_t, uint32_t) { return 0; };
		custom_ops.launch_moe_down = [](const void *, const HipQuantLaunchCtx &, void *,
						const HipExpertWeight &, void *, void *, void *,
						uint32_t, uint32_t, uint32_t, uint32_t,
						uint32_t, uint32_t) { return 0; };

		FakeDevCtx dev_ctx{};
		HipQuantDeviceOps dev_ops{&dev_ctx, fake_alloc_upload, fake_free_dev};
		MockLoader loader2{};

		/* Inner scope guarantees dev_ctx & custom_st outlive HipQuantRegistry for destructor test */
		{
			HipQuantRegistry reg2;
			HipQuantOps bad_ops{};
			CHECK(reg2.register_ops(bad_ops, &custom_st) == -EINVAL);
			CHECK(reg2.register_ops(custom_ops, &custom_st) == 0);
			CHECK(reg2.register_ops(custom_ops, &custom_st) == -EEXIST);

			/* Asymmetric HipQuantDeviceOps (alloc without free or vice-versa) rejected */
			HipQuantDeviceOps asym_a{&dev_ctx, fake_alloc_upload, nullptr};
			HipQuantDeviceOps asym_b{&dev_ctx, nullptr, fake_free_dev};
			CHECK(reg2.load_functions(&loader2, +mock_get_fn, &asym_a) == -EINVAL);
			CHECK(reg2.load_functions(&loader2, +mock_get_fn, &asym_b) == -EINVAL);

			/* Built-in EXL3 pre-allocates 1 bounded scratch buffer + custom_ops allocates 1 LUT (FITQ allocates lazily via prepare_format) */
			CHECK(reg2.load_functions(&loader2, +mock_get_fn, &dev_ops) == 0);
			CHECK(custom_st.loaded == 1 && custom_st.lut_dev != nullptr &&
			      dev_ctx.allocs == 2 && dev_ctx.frees == 0);
			WeightBundle wb_exl{};
			wb_exl.format              = kCustomFmt;
			wb_exl.n_planes            = 3u;
			wb_exl.bits                = 4u;
			wb_exl.format_flags        = 0x5u;
			wb_exl.format_meta[0]      = 0xCAFEull;
			wb_exl.planes[0].layout    = PlaneLayout::Tiled2D;
			wb_exl.planes[0].tile_r    = 16u;
			wb_exl.planes[0].tile_k    = 16u;
			wb_exl.planes[0].row_bytes = 256u;
			wb_exl.planes[1].layout    = PlaneLayout::InputVec;
			wb_exl.planes[2].layout    = PlaneLayout::OutputVec;
			wb_exl.planes[2].row_bytes = 2u;
			CHECK(reg2.validate_bundle(wb_exl, 128u, 64u, false) == 0);

			HipWeight hw{};
			hw.format           = kCustomFmt;
			hw.n_planes         = 3u;
			hw.format_flags     = 0x5u;
			hw.format_meta[0]   = 0xCAFEull;
			hw.plane_layouts[0] = PlaneLayout::Tiled2D;
			hw.plane_layouts[1] = PlaneLayout::InputVec;
			hw.plane_layouts[2] = PlaneLayout::OutputVec;
			hw.bufs[0]          = fake_ptr(0x10u);
			hw.bufs[1]          = fake_ptr(0x20u);
			hw.bufs[2]          = fake_ptr(0x30u);
			CHECK(reg2.launch_matmul(lc, fake_ptr(0x40u), 1u, hw, nullptr, fake_ptr(0x50u)) == 0);

			/* Failure during reload rolls back cleanly with zero leaked LUT allocs */
			dev_ctx.fail_alloc = true;
			CHECK(reg2.load_functions(&loader2, +mock_get_fn, &dev_ops) == -ENOMEM);
			CHECK(custom_st.loaded == 0 && custom_st.lut_dev == nullptr &&
			      dev_ctx.allocs == 2 && dev_ctx.frees == 2);

			/* Double reset() is idempotent */
			reg2.reset();
			reg2.reset();
			CHECK(dev_ctx.allocs == 2 && dev_ctx.frees == 2);

			/* Re-load succeeds; exiting scope exercises ~HipQuantRegistry() cleanup */
			dev_ctx.fail_alloc = false;
			CHECK(reg2.load_functions(&loader2, +mock_get_fn, &dev_ops) == 0);
			CHECK(dev_ctx.allocs == 4 && dev_ctx.frees == 2 && custom_st.lut_dev != nullptr);
		}
		CHECK(dev_ctx.allocs == 4 && dev_ctx.frees == 4 &&
		      custom_st.lut_dev == nullptr && custom_st.loaded == 0);
	}
}

/* End-to-end HipBackend + MlxSafetensorsStore + mock HIP tests (zero-copy 3-plane + rollback) */
void test_hip_mlx_end_to_end(const std::string &mock_lib_path,
			     const std::string &hsaco_path,
			     mock_hip_state *(*get_state)(),
			     void (*reset_state)())
{
	/* 13a. 2D MLX Affine + split-row fused (in_proj_qkvz + in_proj_ba) Qwen3.5 checkpoint */
	{
		const uint32_t V = 64u, D = 128u, FF = 128u, NH = 4u, NKV = 2u, HD = 32u;
		const uint32_t SKH = 2u, SVH = 2u, SKD = 32u, SVD = 32u;
		const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 192 */
		const uint32_t SINN = SVH * SVD;                  /* 64 */

		TempDir td("q35_fused");
		CHECK(!td.path.empty());
		std::mt19937 rng(4321u);

		JsonValue qcfg = JsonValue::make_object();
		qcfg["bits"] = 4; qcfg["group_size"] = 64; qcfg["mode"] = "affine";
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"]              = "qwen3_5";
		cfg["vocab_size"]              = static_cast<int64_t>(V);
		cfg["num_hidden_layers"]       = 1;
		cfg["hidden_size"]             = static_cast<int64_t>(D);
		cfg["intermediate_size"]       = static_cast<int64_t>(FF);
		cfg["num_attention_heads"]     = static_cast<int64_t>(NH);
		cfg["num_key_value_heads"]     = static_cast<int64_t>(NKV);
		cfg["head_dim"]                = static_cast<int64_t>(HD);
		cfg["rms_norm_eps"]            = 1e-6;
		cfg["tie_word_embeddings"]     = true;
		cfg["full_attention_interval"] = 4;
		cfg["linear_conv_kernel_dim"]  = 4;
		cfg["linear_num_key_heads"]    = static_cast<int64_t>(SKH);
		cfg["linear_num_value_heads"]  = static_cast<int64_t>(SVH);
		cfg["linear_key_head_dim"]     = static_cast<int64_t>(SKD);
		cfg["linear_value_head_dim"]   = static_cast<int64_t>(SVD);
		cfg["quantization"]            = std::move(qcfg);
		write_mlx_text(td.path / "config.json", json_stringify(cfg));
		write_mlx_tiny_tokenizer(td.path, V);

		std::vector<MlxSfTensor> ts;
		/* Independent F16 scales + BF16 biases across MLX 2D & fused split-row weights */
		add_mlx_affine_tensor(ts, "model.embed_tokens", {V, D}, 4u, 64u, "F16", "BF16", rng);
		add_mlx_float_tensor(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");
		const std::string p0 = "model.layers.0.";
		add_mlx_float_tensor(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");
		add_mlx_affine_tensor(ts, p0 + "linear_attn.in_proj_qkvz", {SQKV + SINN, D}, 4u, 64u, "F16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "linear_attn.in_proj_ba", {2u * SVH, D}, 4u, 64u, "BF16", "F32", rng);
		add_mlx_affine_tensor(ts, p0 + "linear_attn.out_proj", {D, SINN}, 4u, 64u, "F16", "BF16", rng);
		add_mlx_float_tensor(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u}, std::vector<float>(SQKV * 4u, 0.1f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f), "F32");
		add_mlx_float_tensor(ts, p0 + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 1.0f), "BF16");
		add_mlx_affine_tensor(ts, p0 + "mlp.gate_proj", {FF, D}, 4u, 64u, "F16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "mlp.up_proj", {FF, D}, 4u, 64u, "F16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "mlp.down_proj", {D, FF}, 4u, 64u, "F16", "BF16", rng);
		write_mlx_safetensors(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig mcfg;
		CHECK(store->parse_model_config(mcfg, &err) == 0);

		/* Exact expected 3-plane H2D byte total vs naive F32-repacked bytes */
		auto mlx_bytes = [](uint32_t rows, uint32_t K, uint32_t bits, uint32_t gs,
				    size_t s_elem, size_t b_elem) -> size_t {
			const size_t w_rb = static_cast<size_t>((K >> 5) * bits) * 4u;
			const size_t s_rb = static_cast<size_t>(K / gs) * s_elem;
			const size_t b_rb = static_cast<size_t>(K / gs) * b_elem;
			return static_cast<size_t>(rows) * (w_rb + s_rb + b_rb);
		};
		const size_t expected_mlx_bytes =
			mlx_bytes(V, D, 4u, 64u, 2u, 2u) +            /* embed_tokens */
			mlx_bytes(SQKV + SINN, D, 4u, 64u, 2u, 2u) +  /* in_proj_qkvz (split into 2x3 planes) */
			mlx_bytes(2u * SVH, D, 4u, 64u, 2u, 4u) +     /* in_proj_ba (split into 2x3 planes, BF16+F32) */
			mlx_bytes(D, SINN, 4u, 64u, 2u, 2u) +         /* out_proj */
			mlx_bytes(FF, D, 4u, 64u, 2u, 2u) +           /* gate_proj */
			mlx_bytes(FF, D, 4u, 64u, 2u, 2u) +           /* up_proj */
			mlx_bytes(D, FF, 4u, 64u, 2u, 2u);            /* down_proj */
		const size_t expected_f32_norms_bytes =
			(static_cast<size_t>(D) * 3u + static_cast<size_t>(SQKV) * 4u +
			 static_cast<size_t>(SVH) * 2u + static_cast<size_t>(SVD)) * sizeof(float);
		const size_t expected_total_h2d = expected_mlx_bytes + expected_f32_norms_bytes;
		const size_t naive_f32_mlx_bytes =
			(static_cast<size_t>(V) * D + static_cast<size_t>(SQKV + SINN) * D +
			 static_cast<size_t>(2u * SVH) * D + static_cast<size_t>(D) * SINN +
			 static_cast<size_t>(FF) * D * 2u + static_cast<size_t>(D) * FF) * sizeof(float);
		CHECK(expected_mlx_bytes < naive_f32_mlx_bytes / 4u);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			mock_hip_state *st = get_state();
			const int base_allocs = st->active_allocs;
			const int base_mallocs = st->malloc_count;
			const int base_h2d_cnt = st->h2d_memcpy_count;
			const size_t base_h2d_bytes = st->h2d_memcpy_bytes;

			CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == 0);
			const int load_mallocs = st->malloc_count - base_mallocs;
			const int load_h2d_cnt = st->h2d_memcpy_count - base_h2d_cnt;
			const size_t load_h2d_bytes = st->h2d_memcpy_bytes - base_h2d_bytes;

			/* 5 normal 2D MLX weights (15 planes) + 2 split-row MLX weights (12 planes) + 7 F32 1D weights = 34 allocs */
			CHECK(load_mallocs == 34);
			CHECK(load_h2d_cnt == 34);
			CHECK(load_h2d_bytes == expected_total_h2d);

			/* Exhaustively inject mid-plane hipMalloc & hipMemcpyAsync failures across every plane */
			for (int k = 0; k < load_mallocs; k++) {
				st->free_while_async_pending = 0;
				st->fail_malloc_after = k;
				CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == -ENOMEM);
				st->fail_malloc_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}
			for (int k = 0; k < load_h2d_cnt; k++) {
				st->free_while_async_pending = 0;
				st->fail_memcpy_after = k;
				CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == -EIO);
				st->fail_memcpy_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}

			/* Reload cleanly and run single-token + multi-token embed & forward */
			CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == 0);
			CHECK(hip->alloc_state(32u) == 0);
			const int launches_before = st->launch_count;
			const int32_t single_tok = 3;
			CHECK(hip->embed_tokens(&single_tok, 1u) == 0);
			const int32_t toks[2] = {1, 5};
			CHECK(hip->embed_tokens(toks, 2u) == 0);
			CHECK(hip->run_layer_range(0u, 1u, 0u, 2u) == 0);
			std::vector<float> logits(V, 0.0f);
			CHECK(hip->final_norm_and_lm_head(2u, true, logits.data()) == 0);
			CHECK(st->launch_count > launches_before);
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 13b. 3D switch_mlp (layer 0, Q4_G64) + StackedExperts (layer 1, Q8_G32) Qwen3.5-MoE MLX checkpoint */
	{
		const uint32_t V = 64u, D = 128u, NH = 4u, NKV = 2u, HD = 32u;
		const uint32_t SKH = 2u, SVH = 2u, SKD = 32u, SVD = 32u;
		const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 192 */
		const uint32_t SINN = SVH * SVD;                  /* 64 */
		const uint32_t NE = 4u, NK = 2u, DFF_E = 64u, DFF_S = 64u;

		TempDir td("q35_moe");
		CHECK(!td.path.empty());
		std::mt19937 rng(9876u);

		JsonValue tc = JsonValue::make_object();
		tc["model_type"]                      = "qwen3_5_moe_text";
		tc["vocab_size"]                      = static_cast<int64_t>(V);
		tc["num_hidden_layers"]               = 2;
		tc["hidden_size"]                     = static_cast<int64_t>(D);
		tc["num_attention_heads"]             = static_cast<int64_t>(NH);
		tc["num_key_value_heads"]             = static_cast<int64_t>(NKV);
		tc["head_dim"]                        = static_cast<int64_t>(HD);
		tc["rms_norm_eps"]                    = 1e-6;
		tc["tie_word_embeddings"]             = true;
		tc["attn_output_gate"]                = true;
		tc["full_attention_interval"]         = 2;
		tc["linear_conv_kernel_dim"]          = 4;
		tc["linear_num_key_heads"]            = static_cast<int64_t>(SKH);
		tc["linear_num_value_heads"]          = static_cast<int64_t>(SVH);
		tc["linear_key_head_dim"]             = static_cast<int64_t>(SKD);
		tc["linear_value_head_dim"]           = static_cast<int64_t>(SVD);
		tc["num_experts"]                     = static_cast<int64_t>(NE);
		tc["num_experts_per_tok"]             = static_cast<int64_t>(NK);
		tc["moe_intermediate_size"]           = static_cast<int64_t>(DFF_E);
		tc["shared_expert_intermediate_size"] = static_cast<int64_t>(DFF_S);
		JsonValue lt = JsonValue::make_array();
		lt.push_back("linear_attention");
		lt.push_back("full_attention");
		tc["layer_types"] = std::move(lt);
		JsonValue rp = JsonValue::make_object();
		rp["rope_theta"] = 10000000.0;
		rp["partial_rotary_factor"] = 0.25;
		tc["rope_parameters"] = std::move(rp);

		JsonValue qcfg = JsonValue::make_object();
		qcfg["bits"] = 4; qcfg["group_size"] = 64; qcfg["mode"] = "affine";

		JsonValue root = JsonValue::make_object();
		root["model_type"]   = "qwen3_5_moe";
		root["quantization"] = std::move(qcfg);
		root["text_config"]  = std::move(tc);
		write_mlx_text(td.path / "config.json", json_stringify(root));
		write_mlx_tiny_tokenizer(td.path, V);

		std::vector<MlxSfTensor> ts;
		add_mlx_affine_tensor(ts, "language_model.model.embed_tokens", {V, D}, 4u, 64u, "BF16", "BF16", rng);
		add_mlx_float_tensor(ts, "language_model.model.norm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");

		/* Layer 0: LinearAttention + 3D switch_mlp (Q4_G64, F16 scales + BF16 biases) */
		const std::string p0 = "language_model.model.layers.0.";
		add_mlx_float_tensor(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");
		add_mlx_affine_tensor(ts, p0 + "linear_attn.in_proj_qkv", {SQKV, D}, 4u, 64u, "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "linear_attn.in_proj_z", {SINN, D}, 4u, 64u, "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "linear_attn.in_proj_a", {SVH, D}, 4u, 64u, "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "linear_attn.in_proj_b", {SVH, D}, 4u, 64u, "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "linear_attn.out_proj", {D, SINN}, 4u, 64u, "BF16", "BF16", rng);
		add_mlx_float_tensor(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u}, std::vector<float>(SQKV * 4u, 0.1f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f), "F32");
		add_mlx_float_tensor(ts, p0 + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 1.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "mlp.gate.weight", {NE, D}, std::vector<float>(NE * D, 0.02f), "BF16");
		add_mlx_affine_tensor(ts, p0 + "mlp.switch_mlp.gate_proj", {NE, DFF_E, D}, 4u, 64u, "F16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "mlp.switch_mlp.up_proj", {NE, DFF_E, D}, 4u, 64u, "F16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "mlp.switch_mlp.down_proj", {NE, D, DFF_E}, 4u, 64u, "F16", "BF16", rng);
		add_mlx_float_tensor(ts, p0 + "mlp.shared_expert_gate.weight", {1u, D}, std::vector<float>(D, 0.01f), "BF16");
		add_mlx_affine_tensor(ts, p0 + "mlp.shared_expert.gate_proj", {DFF_S, D}, 4u, 64u, "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "mlp.shared_expert.up_proj", {DFF_S, D}, 4u, 64u, "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p0 + "mlp.shared_expert.down_proj", {D, DFF_S}, 4u, 64u, "BF16", "BF16", rng);

		/* Layer 1: FullAttention + per-expert experts.{e}.* StackedExperts (Q8_G32, BF16 scales + F32 biases) */
		const std::string p1 = "language_model.model.layers.1.";
		add_mlx_float_tensor(ts, p1 + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f), "BF16");
		add_mlx_affine_tensor(ts, p1 + "self_attn.q_proj", {2u * NH * HD, D}, 4u, 64u, "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p1 + "self_attn.k_proj", {NKV * HD, D}, 4u, 64u, "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p1 + "self_attn.v_proj", {NKV * HD, D}, 4u, 64u, "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p1 + "self_attn.o_proj", {D, NH * HD}, 4u, 64u, "BF16", "BF16", rng);
		add_mlx_float_tensor(ts, p1 + "mlp.gate.weight", {NE, D}, std::vector<float>(NE * D, 0.03f), "BF16");
		for (uint32_t e = 0; e < NE; e++) {
			const std::string ep = p1 + "mlp.experts." + std::to_string(e) + ".";
			add_mlx_affine_tensor(ts, ep + "gate_proj", {DFF_E, D}, 8u, 32u, "BF16", "F32", rng);
			add_mlx_affine_tensor(ts, ep + "up_proj", {DFF_E, D}, 8u, 32u, "BF16", "F32", rng);
			add_mlx_affine_tensor(ts, ep + "down_proj", {D, DFF_E}, 8u, 32u, "BF16", "F32", rng);
		}
		add_mlx_float_tensor(ts, p1 + "mlp.shared_expert_gate.weight", {1u, D}, std::vector<float>(D, 0.01f), "BF16");
		add_mlx_affine_tensor(ts, p1 + "mlp.shared_expert.gate_proj", {DFF_S, D}, 4u, 64u, "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p1 + "mlp.shared_expert.up_proj", {DFF_S, D}, 4u, 64u, "BF16", "BF16", rng);
		add_mlx_affine_tensor(ts, p1 + "mlp.shared_expert.down_proj", {D, DFF_S}, 4u, 64u, "BF16", "BF16", rng);

		write_mlx_safetensors(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig mcfg;
		CHECK(store->parse_model_config(mcfg, &err) == 0);
		CHECK(mcfg.arch == ArchKind::Qwen35Moe);

		/* Full model load + forward across both switch_mlp & StackedExperts */
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(*store, mcfg, 0u, 2u, true, true) == 0);
			/* MLX has no fixed grouped-MoE scratch to run out of: the chunk cap stays unbounded. */
			CHECK(hip->moe_cache_capability() != nullptr &&
			      hip->moe_cache_capability()->max_grouped_moe_prefill_tokens() == 0u);
			CHECK(hip->alloc_state(32u) == 0);
			const int32_t toks[4] = {2, 4, 6, 8};
			std::vector<float> logits(V, 0.0f);
			mock_hip_state *st = get_state();
			const int launches_before = st->launch_count;
			st->launch_log_count = 0;
			CHECK(hip->embed_tokens(toks, 4u) == 0);
			CHECK(hip->run_layer_range(0u, 2u, 0u, 4u) == 0);
			auto count_k = [&](const char *name) -> int {
				int n = 0;
				for (int i = 0; i < st->launch_log_count; i++) {
					if (std::strcmp(st->launch_log[i].name, name) == 0)
						n++;
				}
				return n;
			};
			/* 2-layer Qwen3.5 MoE with shared expert fuses pre-FFN residual+norm, inter-layer shexp+res+norm,
			 * and final-layer shexp+res (leaving layer 0 pre-attn rmsnorm + 2 full-attn QK-norm launches). */
			CHECK_EQ(count_k("rmsnorm"), 3);
			CHECK_EQ(count_k("add_residual_rmsnorm"), 2);
			CHECK_EQ(count_k("shared_expert_gate_add_residual_rmsnorm"), 1);
			CHECK_EQ(count_k("shared_expert_gate_add_residual"), 1);
			CHECK_EQ(count_k("shared_expert_gate_add"), 0);
			CHECK_EQ(count_k("add_residual"), 0);
			CHECK(hip->final_norm_and_lm_head(4u, true, logits.data()) == 0);
			CHECK(st->launch_count > launches_before);
		}
		CHECK(get_state()->active_allocs == 0);

		/* Sliced experts_only worker [1, 3): exact 3-plane slice bytes + exhaustive rollback + shared MoE run */
		auto exp_slice_bytes = [](uint32_t n_local, uint32_t R, uint32_t K,
					  uint32_t bits, uint32_t gs,
					  size_t s_elem, size_t b_elem) -> size_t {
			const size_t w_rb = static_cast<size_t>(K / (32u / bits)) * 4u;
			const size_t s_rb = static_cast<size_t>(K / gs) * s_elem;
			const size_t b_rb = static_cast<size_t>(K / gs) * b_elem;
			return static_cast<size_t>(n_local) * static_cast<size_t>(R) * (w_rb + s_rb + b_rb);
		};
		const size_t expected_worker_bytes =
			/* Layer 0 switch_mlp (2 experts, Q4_G64, F16 + BF16) */
			exp_slice_bytes(2u, DFF_E, D, 4u, 64u, 2u, 2u) * 2u +
			exp_slice_bytes(2u, D, DFF_E, 4u, 64u, 2u, 2u) +
			/* Layer 1 StackedExperts (2 experts, Q8_G32, BF16 + F32) */
			exp_slice_bytes(2u, DFF_E, D, 8u, 32u, 2u, 4u) * 2u +
			exp_slice_bytes(2u, D, DFF_E, 8u, 32u, 2u, 4u);

		reset_state();
		{
			auto worker = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(worker != nullptr);
			mock_hip_state *st = get_state();
			const int base_allocs = st->active_allocs;
			const int base_mallocs = st->malloc_count;
			const int base_h2d_cnt = st->h2d_memcpy_count;
			const size_t base_h2d_bytes = st->h2d_memcpy_bytes;

			ExpertSlice es{};
			es.exp_start    = 1u;
			es.exp_end      = 3u;
			es.experts_only = true;
			CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) == 0);
			/* 2 layers * 3 expert weights * 3 planes = 18 allocs / 18 H2D copies */
			CHECK((st->malloc_count - base_mallocs) == 18);
			CHECK((st->h2d_memcpy_count - base_h2d_cnt) == 18);
			CHECK((st->h2d_memcpy_bytes - base_h2d_bytes) == expected_worker_bytes);

			/* Exhaustive mid-plane failure rollback for both switch_mlp and StackedExperts */
			for (int k = 0; k < 18; k++) {
				st->free_while_async_pending = 0;
				st->fail_malloc_after = k;
				CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) == -ENOMEM);
				st->fail_malloc_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}
			for (int k = 0; k < 18; k++) {
				st->free_while_async_pending = 0;
				st->fail_memcpy_after = k;
				CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) == -EIO);
				st->fail_memcpy_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}

			/* Reload cleanly and execute both layer 0 (switch_mlp) & layer 1 (StackedExperts) */
			CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) == 0);
			CHECK(worker->alloc_state(32u) == 0);

			macrdna_metal_ctx_t *mctx = nullptr;
			macrdna_metal_buf_t *shared = nullptr;
			CHECK(macrdna_metal_ctx_create(&mctx) == 0);
			CHECK(macrdna_metal_hip_alloc(mctx, worker->hip_alloc_fns(), 65536u,
						     MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
			struct macrdna_metal_buf_info bi{};
			CHECK(macrdna_metal_buf_get_info(shared, &bi) == 0);
			MoeRouteHeader hdr{};
			hdr.n_tokens = 2u;
			hdr.top_k    = mcfg.n_experts_used;
			std::memcpy(static_cast<uint8_t *>(bi.cpu_ptr) + 4096u, &hdr, sizeof(hdr));

			const int launches_before = st->launch_count;
			CHECK(worker->run_moe_experts_from_shared(0u, 2u, shared, 0u, 4096u, 8192u, true) == 0);
			CHECK(worker->run_moe_experts_from_shared(1u, 2u, shared, 0u, 4096u, 8192u, true) == 0);
			CHECK(st->launch_count > launches_before);

			/* Token-grouped matrix-core MoE: n_tokens = 16 >= kMoeGroupMinTokens on the 2-expert [1, 3) slice
			 * -> max_tiles = min(32, 2) = 2. Layer 0 is switch_mlp Q4_G64, layer 1 StackedExperts Q8_G32. */
			write_moe_route(bi.cpu_ptr, 16384u, 16u, mcfg.n_experts_used, mcfg.n_experts);
			st->launch_log_count = 0;
			CHECK(worker->run_moe_experts_from_shared(0u, 16u, shared, 0u, 16384u, 32768u, true) == 0);
			CHECK(wmma_grouped_sequence_ok(st, "moe_grouped_gate_up_swiglu_mlx_q4_wmma",
						       "moe_grouped_down_mlx_q4_wmma",
						       (DFF_E + 63u) / 64u, (D + 63u) / 64u, 2u, 16u,
						       mcfg.n_experts_used, D));
			st->launch_log_count = 0;
			CHECK(worker->run_moe_experts_from_shared(1u, 16u, shared, 0u, 16384u, 32768u, true) == 0);
			CHECK(wmma_grouped_sequence_ok(st, "moe_grouped_gate_up_swiglu_mlx_q8_wmma",
						       "moe_grouped_down_mlx_q8_wmma",
						       (DFF_E + 63u) / 64u, (D + 63u) / 64u, 2u, 16u,
						       mcfg.n_experts_used, D));

			CHECK(macrdna_metal_buf_destroy(shared) == 0);
			macrdna_metal_ctx_destroy(mctx);
		}
		CHECK(get_state()->active_allocs == 0);

		/* Empty-slice check (exp_start == exp_end == 4, experts_only=true) on 3-plane MLX experts:
		 * must perform zero weight allocations and execute cleanly with zero leaks */
		reset_state();
		{
			auto empty_worker = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(empty_worker != nullptr);
			mock_hip_state *st = get_state();
			const int base_allocs = st->active_allocs;
			const int base_mallocs = st->malloc_count;
			const int base_h2d_cnt = st->h2d_memcpy_count;
			const size_t base_h2d_bytes = st->h2d_memcpy_bytes;

			ExpertSlice empty_es{};
			empty_es.exp_start    = 4u;
			empty_es.exp_end      = 4u;
			empty_es.experts_only = true;
			CHECK(empty_worker->load_model(*store, mcfg, 0u, 2u, false, false, empty_es) == 0);
			CHECK(st->active_allocs == base_allocs);
			CHECK(st->malloc_count == base_mallocs);
			CHECK(st->h2d_memcpy_count == base_h2d_cnt);
			CHECK(st->h2d_memcpy_bytes == base_h2d_bytes);

			CHECK(empty_worker->alloc_state(32u) == 0);
			macrdna_metal_ctx_t *mctx = nullptr;
			macrdna_metal_buf_t *shared = nullptr;
			CHECK(macrdna_metal_ctx_create(&mctx) == 0);
			CHECK(macrdna_metal_hip_alloc(mctx, empty_worker->hip_alloc_fns(), 65536u,
						     MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
			struct macrdna_metal_buf_info bi{};
			CHECK(macrdna_metal_buf_get_info(shared, &bi) == 0);
			MoeRouteHeader hdr{};
			hdr.n_tokens = 2u;
			hdr.top_k    = mcfg.n_experts_used;
			std::memcpy(static_cast<uint8_t *>(bi.cpu_ptr) + 4096u, &hdr, sizeof(hdr));
			CHECK(empty_worker->run_moe_experts_from_shared(0u, 2u, shared, 0u, 4096u, 8192u, true) == 0);
			CHECK(empty_worker->run_moe_experts_from_shared(1u, 2u, shared, 0u, 4096u, 8192u, true) == 0);
			CHECK(macrdna_metal_buf_destroy(shared) == 0);
			macrdna_metal_ctx_destroy(mctx);
		}
		CHECK(get_state()->active_allocs == 0);
	}
}

/* -------------------------------------------------------------------------- */
/* Helpers & tests for native 2-plane FP8 E4M3FN HipQuantOps & HipBackend     */
/* -------------------------------------------------------------------------- */

enum class Fp8TestScaleMode {
	Tiled2D,
	OutputVec,
	InputVecPerExpert,
	InputVecShared,
};

void add_fp8_tensor_2d(std::vector<MlxSfTensor> &list,
		       const std::string &stem,
		       uint32_t R,
		       uint32_t K,
		       Fp8TestScaleMode mode,
		       uint32_t tile_r,
		       uint32_t tile_k,
		       const std::string &scale_dtype,
		       std::mt19937 &rng)
{
	std::uniform_int_distribution<int> byte_dist(0, 126); /* finite positive FP8 E4M3FN */
	MlxSfTensor wt;
	wt.name  = stem + ".weight";
	wt.dtype = "F8_E4M3";
	wt.shape = {R, K};
	wt.bytes.resize(static_cast<size_t>(R) * static_cast<size_t>(K));
	for (auto &b : wt.bytes)
		b = static_cast<uint8_t>(byte_dist(rng));
	list.push_back(std::move(wt));

	if (mode == Fp8TestScaleMode::Tiled2D) {
		const uint32_t sr = (R + tile_r - 1u) / tile_r;
		const uint32_t sk = (K + tile_k - 1u) / tile_k;
		std::vector<float> sc(static_cast<size_t>(sr) * static_cast<size_t>(sk), 0.125f);
		add_mlx_float_tensor(list, stem + ".weight_scale_inv", {sr, sk}, sc, scale_dtype);
	} else if (mode == Fp8TestScaleMode::OutputVec) {
		std::vector<float> sc(R, 0.25f);
		add_mlx_float_tensor(list, stem + ".weight_scale", {R}, sc, scale_dtype);
	} else {
		std::vector<float> sc(1u, 0.5f);
		add_mlx_float_tensor(list, stem + ".weight_scale", {1u}, sc, scale_dtype);
	}
}

void add_fp8_tensor_3d(std::vector<MlxSfTensor> &list,
		       const std::string &stem,
		       uint32_t E,
		       uint32_t R,
		       uint32_t K,
		       Fp8TestScaleMode mode,
		       uint32_t tile_r,
		       uint32_t tile_k,
		       const std::string &scale_dtype,
		       std::mt19937 &rng)
{
	std::uniform_int_distribution<int> byte_dist(0, 126);
	MlxSfTensor wt;
	wt.name  = stem + ".weight";
	wt.dtype = "F8_E4M3";
	wt.shape = {E, R, K};
	wt.bytes.resize(static_cast<size_t>(E) * static_cast<size_t>(R) * static_cast<size_t>(K));
	for (auto &b : wt.bytes)
		b = static_cast<uint8_t>(byte_dist(rng));
	list.push_back(std::move(wt));

	if (mode == Fp8TestScaleMode::Tiled2D) {
		const uint32_t sr = (R + tile_r - 1u) / tile_r;
		const uint32_t sk = (K + tile_k - 1u) / tile_k;
		std::vector<float> sc(static_cast<size_t>(E) * sr * sk, 0.125f);
		add_mlx_float_tensor(list, stem + ".weight_scale_inv", {E, sr, sk}, sc, scale_dtype);
	} else if (mode == Fp8TestScaleMode::OutputVec) {
		std::vector<float> sc(static_cast<size_t>(E) * R, 0.25f);
		add_mlx_float_tensor(list, stem + ".weight_scale", {E, R}, sc, scale_dtype);
	} else if (mode == Fp8TestScaleMode::InputVecPerExpert) {
		std::vector<float> sc(E, 0.5f);
		add_mlx_float_tensor(list, stem + ".weight_scale", {E}, sc, scale_dtype);
	} else {
		std::vector<float> sc(1u, 0.5f);
		add_mlx_float_tensor(list, stem + ".weight_scale", {1u}, sc, scale_dtype);
	}
}

void test_hip_fp8_quant_registry()
{
	struct MockLoader {
		std::vector<std::string>                       names;
		std::unordered_map<hipFunction_t, std::string> fn_to_name;
		int                                            fail_at = -1;
	};
	auto mock_get_fn = [](void *ctx, const char *name, hipFunction_t &out) -> int {
		auto &ml = *static_cast<MockLoader *>(ctx);
		const int idx = static_cast<int>(ml.names.size());
		if (ml.fail_at == idx)
			return -ENOENT;
		ml.names.emplace_back(name);
		hipFunction_t handle = reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(idx + 1));
		ml.fn_to_name[handle] = name;
		out = handle;
		return 0;
	};

	struct Fp8Capture {
		const MockLoader      *loader = nullptr;
		std::string            fn_name;
		unsigned int           gx = 0u, gy = 0u, gz = 0u;
		unsigned int           bx = 0u, by = 0u, bz = 0u;
		unsigned int           shared_bytes = 0u;
		std::vector<uintptr_t> ptrs;
		std::vector<uint32_t>  u32s;
		std::vector<uint64_t>  u64s;
		int32_t                single_tok = -1;
		int                    mode = 0; /* 1=embed, 2=matmul, 3=moe_gu, 4=moe_dn */
	};
	auto capture_launch = [](void *ctx,
				 hipFunction_t fn,
				 unsigned int gx, unsigned int gy, unsigned int gz,
				 unsigned int bx, unsigned int by, unsigned int bz,
				 unsigned int shared_bytes,
				 void **params) -> int {
		auto &cap = *static_cast<Fp8Capture *>(ctx);
		auto it = cap.loader->fn_to_name.find(fn);
		cap.fn_name = (it != cap.loader->fn_to_name.end()) ? it->second : "<unknown>";
		cap.gx = gx; cap.gy = gy; cap.gz = gz;
		cap.bx = bx; cap.by = by; cap.bz = bz;
		cap.shared_bytes = shared_bytes;
		cap.ptrs.clear();
		cap.u32s.clear();
		cap.u64s.clear();
		auto get_ptr = [&](int i) { return reinterpret_cast<uintptr_t>(*static_cast<void *const *>(params[i])); };
		auto get_u32 = [&](int i) { return *static_cast<const uint32_t *>(params[i]); };
		auto get_u64 = [&](int i) { return *static_cast<const uint64_t *>(params[i]); };
		if (cap.mode == 1) { /* embed_lookup_fp8 */
			for (int i = 0; i < 4; i++) cap.ptrs.push_back(get_ptr(i));
			for (int i = 4; i < 13; i++) cap.u32s.push_back(get_u32(i));
			cap.single_tok = *static_cast<const int32_t *>(params[13]);
		} else if (cap.mode == 2) { /* matmul_fp8_{gemv,gemm} */
			for (int i = 0; i < 5; i++) cap.ptrs.push_back(get_ptr(i));
			for (int i = 5; i < 16; i++) cap.u32s.push_back(get_u32(i));
		} else if (cap.mode == 3) { /* moe_gate_up_swiglu_fp8 */
			for (int i = 0; i < 7; i++) cap.ptrs.push_back(get_ptr(i));
			for (int i = 7; i < 26; i++) cap.u32s.push_back(get_u32(i));
			for (int i = 26; i < 30; i++) cap.u64s.push_back(get_u64(i));
		} else if (cap.mode == 4) { /* moe_down_weighted_reduce_fp8 */
			for (int i = 0; i < 6; i++) cap.ptrs.push_back(get_ptr(i));
			for (int i = 6; i < 18; i++) cap.u32s.push_back(get_u32(i));
			for (int i = 18; i < 20; i++) cap.u64s.push_back(get_u64(i));
		}
		return 0;
	};

	auto fake_ptr = [](uintptr_t v) -> void * { return reinterpret_cast<void *>(v); };
	Fp8Capture cap{};
	int dummy_sentinel = 0;
	HipQuantLaunchCtx lc{};
	lc.ctx           = &cap;
	lc.dummy_buf     = &dummy_sentinel;
	lc.launch_kernel = capture_launch;

	HipQuantRegistry reg;

	/* 1. Rollback check for each of the 11 FP8 symbols */
	for (int fail_idx = static_cast<int>(kSymFp8); fail_idx < static_cast<int>(kSymExl3); fail_idx++) {
		MockLoader fl;
		fl.fail_at = fail_idx;
		CHECK(reg.load_functions(&fl, mock_get_fn) == -ENOENT);
		cap.loader = &fl;

		/* Both prior GGML handles and partial FP8 handles must be cleared */
		HipWeight gg{};
		gg.format = WeightFormat::GgmlBlock; gg.type = GgmlType::F32;
		gg.n_planes = 1u; gg.bufs[0] = fake_ptr(0x10u);
		gg.row_bytes[0] = 64u * 4u; gg.K = 64u; gg.R = 8u;
		CHECK(reg.launch_matmul(lc, fake_ptr(0x20u), 1u, gg, nullptr, fake_ptr(0x30u)) == -EINVAL);

		HipWeight fw{};
		fw.format = WeightFormat::Fp8Block2D; fw.type = GgmlType::Unknown;
		fw.n_planes = 2u; fw.bits = 8u;
		fw.plane_dtypes[0] = PlaneDtype::F8E4M3; fw.plane_layouts[0] = PlaneLayout::RowMajor;
		fw.plane_dtypes[1] = PlaneDtype::F32;    fw.plane_layouts[1] = PlaneLayout::InputVec;
		fw.bufs[0] = fake_ptr(0x100u); fw.bufs[1] = fake_ptr(0x200u);
		fw.row_bytes[0] = 64u; fw.row_bytes[1] = 4u;
		fw.K = 64u; fw.R = 8u;
		CHECK(reg.launch_embed(lc, fw, nullptr, fake_ptr(0x300u), 1u, 64u, 0) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(0x20u), 1u, fw, nullptr, fake_ptr(0x30u)) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(0x20u), 4u, fw, nullptr, fake_ptr(0x30u)) == -EINVAL);
	}

	/* Load all 165 symbols cleanly */
	MockLoader loader;
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);
	cap.loader = &loader;

	/* 2. validate_bundle() positive & negative cases (2D + 3D experts) */
	{
		const PlaneDtype float_dts[3] = {PlaneDtype::F32, PlaneDtype::BF16, PlaneDtype::F16};
		for (PlaneDtype sdt : float_dts) {
			const uint32_t se = static_cast<uint32_t>(plane_dtype_bytes(sdt));

			/* Tiled2D non-power-of-two K=195, R=130, tile_r=64, tile_k=64 -> sk=4, sr=3 */
			WeightBundle wb_t2d{};
			wb_t2d.format = WeightFormat::Fp8Block2D;
			wb_t2d.ggml_type = GgmlType::Unknown;
			wb_t2d.n_planes = 2u;
			wb_t2d.bits = 8u;
			wb_t2d.planes[0].dtype = PlaneDtype::F8E4M3;
			wb_t2d.planes[0].layout = PlaneLayout::RowMajor;
			wb_t2d.planes[0].row_bytes = 195u;
			wb_t2d.planes[1].dtype = sdt;
			wb_t2d.planes[1].layout = PlaneLayout::Tiled2D;
			wb_t2d.planes[1].tile_r = 64u;
			wb_t2d.planes[1].tile_k = 64u;
			wb_t2d.planes[1].row_bytes = 4u * se;
			CHECK(reg.validate_bundle(wb_t2d, 195u, 130u, false) == 0);
			CHECK(reg.validate_bundle(wb_t2d, 195u, 130u, true) == 0);

			/* 2D Tiled2D with valid tile_row_phase=19 -> OK on 2D, rejected on 3D expert */
			wb_t2d.planes[1].tile_row_phase = 19u;
			CHECK(reg.validate_bundle(wb_t2d, 195u, 130u, false) == 0);
			CHECK(reg.validate_bundle(wb_t2d, 195u, 130u, true) == -EINVAL);

			/* tile_row_phase >= tile_r rejected */
			wb_t2d.planes[1].tile_row_phase = 64u;
			CHECK(reg.validate_bundle(wb_t2d, 195u, 130u, false) == -EINVAL);
			wb_t2d.planes[1].tile_row_phase = 0u;

			/* OutputVec */
			WeightBundle wb_ov = wb_t2d;
			wb_ov.planes[1].layout = PlaneLayout::OutputVec;
			wb_ov.planes[1].row_bytes = se;
			CHECK(reg.validate_bundle(wb_ov, 195u, 130u, false) == 0);
			CHECK(reg.validate_bundle(wb_ov, 195u, 130u, true) == 0);

			/* InputVec (per-expert & shared expert_stride == 0) */
			WeightBundle wb_iv = wb_t2d;
			wb_iv.planes[1].layout = PlaneLayout::InputVec;
			wb_iv.planes[1].row_bytes = se;
			wb_iv.planes[1].expert_stride = 0u; /* shared across experts */
			CHECK(reg.validate_bundle(wb_iv, 195u, 130u, false) == 0);
			CHECK(reg.validate_bundle(wb_iv, 195u, 130u, true) == 0);
			wb_iv.planes[1].expert_stride = se; /* per-expert */
			CHECK(reg.validate_bundle(wb_iv, 195u, 130u, true) == 0);
		}

		/* PlaneDtype::E8M0 Tiled2D(1, 32) (mxfp8) 2D + 3D expert validation */
		{
			WeightBundle wb_mx8{};
			wb_mx8.format = WeightFormat::Fp8Block2D;
			wb_mx8.ggml_type = GgmlType::Unknown;
			wb_mx8.n_planes = 2u;
			wb_mx8.bits = 8u;
			wb_mx8.planes[0].dtype = PlaneDtype::F8E4M3;
			wb_mx8.planes[0].layout = PlaneLayout::RowMajor;
			wb_mx8.planes[0].row_bytes = 128u;
			wb_mx8.planes[0].nbytes = 64u * 128u;
			wb_mx8.planes[1].dtype = PlaneDtype::E8M0;
			wb_mx8.planes[1].layout = PlaneLayout::Tiled2D;
			wb_mx8.planes[1].tile_r = 1u;
			wb_mx8.planes[1].tile_k = 32u;
			wb_mx8.planes[1].row_bytes = 4u;
			wb_mx8.planes[1].nbytes = 64u * 4u;
			CHECK(reg.validate_bundle(wb_mx8, 128u, 64u, false) == 0);
			CHECK(reg.validate_bundle(wb_mx8, 128u, 64u, true) == 0);

			wb_mx8.planes[1].row_bytes = 2u;
			CHECK(reg.validate_bundle(wb_mx8, 128u, 64u, false) == -EINVAL);
			wb_mx8.planes[1].row_bytes = 4u;
			wb_mx8.planes[1].nbytes = 64u * 4u - 1u;
			CHECK(reg.validate_bundle(wb_mx8, 128u, 64u, false) == -EINVAL);
		}

		/* Negative validate_bundle checks */
		WeightBundle bad{};
		bad.format = WeightFormat::Fp8Block2D;
		bad.ggml_type = GgmlType::Unknown;
		bad.n_planes = 2u;
		bad.bits = 8u;
		bad.planes[0].dtype = PlaneDtype::F8E4M3;
		bad.planes[0].layout = PlaneLayout::RowMajor;
		bad.planes[0].row_bytes = 128u;
		bad.planes[1].dtype = PlaneDtype::F32;
		bad.planes[1].layout = PlaneLayout::Tiled2D;
		bad.planes[1].tile_r = 64u;
		bad.planes[1].tile_k = 64u;
		bad.planes[1].row_bytes = 8u;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == 0);

		/* Wrong GgmlType */
		bad.ggml_type = GgmlType::F16;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.ggml_type = GgmlType::Unknown;

		/* Wrong n_planes & bits */
		bad.n_planes = 1u;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.n_planes = 2u;
		bad.bits = 4u;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.bits = 8u;

		/* Wrong plane 0 dtype / layout / row_bytes / tile_row_phase */
		bad.planes[0].dtype = PlaneDtype::U8;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[0].dtype = PlaneDtype::F8E4M3;
		bad.planes[0].layout = PlaneLayout::Tiled2D;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[0].layout = PlaneLayout::RowMajor;
		bad.planes[0].row_bytes = 120u;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[0].row_bytes = 128u;
		bad.planes[0].tile_row_phase = 1u;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[0].tile_row_phase = 0u;

		/* Bad scale dtype / layout / tile dims / row_bytes / nbytes / expert_stride */
		bad.planes[1].dtype = PlaneDtype::U8;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[1].dtype = PlaneDtype::F32;
		bad.planes[1].layout = PlaneLayout::OpaqueBlob;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[1].layout = PlaneLayout::Tiled2D;
		bad.planes[1].tile_r = 0u;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[1].tile_r = 64u;
		bad.planes[1].tile_k = 0u;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[1].tile_k = 64u;
		bad.planes[1].row_bytes = 12u; /* expected 2 * 4 = 8 */
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[1].row_bytes = 8u;
		bad.planes[1].nbytes = 12u; /* needs 2 * 8 = 16 */
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[1].nbytes = 0u;
		bad.planes[1].expert_stride = 14u; /* misaligned & too small for F32 */
		CHECK(reg.validate_bundle(bad, 128u, 128u, true) == -EINVAL);
		bad.planes[1].expert_stride = 0u;
		bad.planes[1].layout = PlaneLayout::OutputVec;
		bad.planes[1].row_bytes = 4u;
		bad.planes[1].tile_row_phase = 1u; /* OutputVec must have phase == 0 */
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
	}

	/* 3. Direct mock dispatch: launch_embed (Tiled2D single-tok & multi-tok, OutputVec, InputVec) */
	{
		HipWeight emb{};
		emb.format           = WeightFormat::Fp8Block2D;
		emb.type             = GgmlType::Unknown;
		emb.n_planes         = 2u;
		emb.bits             = 8u;
		emb.plane_dtypes[0]  = PlaneDtype::F8E4M3;
		emb.plane_layouts[0] = PlaneLayout::RowMajor;
		emb.plane_dtypes[1]  = PlaneDtype::BF16;
		emb.plane_layouts[1] = PlaneLayout::Tiled2D;
		emb.bufs[0]          = fake_ptr(0x1000u);
		emb.bufs[1]          = fake_ptr(0x2000u);
		emb.row_bytes[0]     = 195u;
		emb.row_bytes[1]     = 8u; /* ceil(195/64)=4 * 2B BF16 */
		emb.tile_r[1]        = 64u;
		emb.tile_k[1]        = 64u;
		emb.tile_row_phase[1]= 3u;
		emb.K                = 195u;
		emb.R                = 128u;

		cap.mode = 1;
		CHECK(reg.launch_embed(lc, emb, nullptr, fake_ptr(0x4000u), 1u, 195u, 7) == 0);
		CHECK(cap.fn_name == "embed_lookup_fp8");
		CHECK(cap.gx == 1u && cap.gy == 1u && cap.bx == 256u);
		CHECK(cap.ptrs[0] == 0x1000u && cap.ptrs[1] == 0x2000u);
		CHECK(cap.ptrs[2] == reinterpret_cast<uintptr_t>(&dummy_sentinel));
		CHECK(cap.ptrs[3] == 0x4000u);
		CHECK(cap.u32s[0] == 1u && cap.u32s[1] == 195u);
		CHECK(cap.u32s[2] == static_cast<uint32_t>(PlaneDtype::BF16));
		CHECK(cap.u32s[3] == 2u); /* Tiled2D */
		CHECK(cap.u32s[4] == 195u && cap.u32s[5] == 64u && cap.u32s[6] == 64u);
		CHECK(cap.u32s[7] == 4u && cap.u32s[8] == 3u);
		CHECK(cap.single_tok == 7);

		/* Multi-token embed with token_ids buffer */
		CHECK(reg.launch_embed(lc, emb, fake_ptr(0x3000u), fake_ptr(0x4000u), 3u, 195u, -1) == 0);
		CHECK(cap.fn_name == "embed_lookup_fp8" && cap.gx == 3u && cap.ptrs[2] == 0x3000u && cap.single_tok == -1);

		/* E8M0 Tiled2D(1, 32) embed lookup (single token + token_ids_buf) */
		HipWeight emb_mx8{};
		emb_mx8.format = WeightFormat::Fp8Block2D;
		emb_mx8.type = GgmlType::Unknown;
		emb_mx8.n_planes = 2u;
		emb_mx8.bits = 8u;
		emb_mx8.plane_dtypes[0] = PlaneDtype::F8E4M3;
		emb_mx8.plane_layouts[0] = PlaneLayout::RowMajor;
		emb_mx8.plane_dtypes[1] = PlaneDtype::E8M0;
		emb_mx8.plane_layouts[1] = PlaneLayout::Tiled2D;
		emb_mx8.bufs[0] = fake_ptr(0x1800u);
		emb_mx8.bufs[1] = fake_ptr(0x2800u);
		emb_mx8.row_bytes[0] = 128u;
		emb_mx8.row_bytes[1] = 4u;
		emb_mx8.tile_r[1] = 1u;
		emb_mx8.tile_k[1] = 32u;
		emb_mx8.K = 128u;
		emb_mx8.R = 64u;
		CHECK(reg.launch_embed(lc, emb_mx8, nullptr, fake_ptr(0x4800u), 1u, 128u, 5) == 0);
		CHECK(cap.fn_name == "embed_lookup_fp8" && cap.gx == 1u && cap.bx == 256u);
		CHECK(cap.ptrs[0] == 0x1800u && cap.ptrs[1] == 0x2800u);
		CHECK(cap.ptrs[2] == reinterpret_cast<uintptr_t>(&dummy_sentinel) &&
		      cap.ptrs[3] == 0x4800u);
		CHECK(cap.u32s[0] == 1u && cap.u32s[1] == 128u);
		CHECK(cap.u32s[2] == static_cast<uint32_t>(PlaneDtype::E8M0));
		CHECK(cap.u32s[3] == 2u && cap.u32s[4] == 128u);
		CHECK(cap.u32s[5] == 1u && cap.u32s[6] == 32u && cap.u32s[7] == 4u &&
		      cap.u32s[8] == 0u);
		CHECK(cap.single_tok == 5);

		CHECK(reg.launch_embed(lc, emb_mx8, fake_ptr(0x3800u), fake_ptr(0x4800u), 4u, 128u,
		                       -1) == 0);
		CHECK(cap.fn_name == "embed_lookup_fp8" && cap.gx == 4u && cap.ptrs[2] == 0x3800u &&
		      cap.u32s[2] == static_cast<uint32_t>(PlaneDtype::E8M0) &&
		      cap.single_tok == -1);

		/* Null-pointer launcher guards on launch_embed */
		CHECK(reg.launch_embed(lc, emb, nullptr, fake_ptr(0x4000u), 2u, 195u, -1) == -EINVAL);
		CHECK(reg.launch_embed(lc, emb, fake_ptr(0x3000u), nullptr, 2u, 195u, -1) == -EINVAL);
		CHECK(reg.launch_embed(lc, emb, nullptr, nullptr, 1u, 195u, 0) == -EINVAL);
	}

	/* 4. Direct mock dispatch: launch_matmul (n_tokens=1 -> GEMV, n_tokens=5 -> GEMM, tile_row_phase>0) */
	{
		HipWeight w{};
		w.format           = WeightFormat::Fp8Block2D;
		w.type             = GgmlType::Unknown;
		w.n_planes         = 2u;
		w.bits             = 8u;
		w.plane_dtypes[0]  = PlaneDtype::F8E4M3;
		w.plane_layouts[0] = PlaneLayout::RowMajor;
		w.plane_dtypes[1]  = PlaneDtype::F32;
		w.plane_layouts[1] = PlaneLayout::Tiled2D;
		w.bufs[0]          = fake_ptr(0x1100u);
		w.bufs[1]          = fake_ptr(0x1200u);
		w.row_bytes[0]     = 195u;
		w.row_bytes[1]     = 16u; /* ceil(195/64)=4 * 4B F32 */
		w.tile_r[1]        = 64u;
		w.tile_k[1]        = 64u;
		w.tile_row_phase[1]= 19u;
		w.K                = 195u;
		w.R                = 130u;

		cap.mode = 2;
		/* Decode n_tokens=1 without bias -> matmul_fp8_gemv */
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, w, nullptr, fake_ptr(0xC000u)) == 0);
		CHECK(cap.fn_name == "matmul_fp8_gemv");
		CHECK(cap.gx == (130u + 3u) / 4u && cap.gy == 1u && cap.bx == 128u);
		CHECK(cap.ptrs[0] == 0xA000u && cap.ptrs[1] == 0x1100u && cap.ptrs[2] == 0x1200u);
		CHECK(cap.ptrs[3] == reinterpret_cast<uintptr_t>(&dummy_sentinel) && cap.ptrs[4] == 0xC000u);
		CHECK(cap.u32s[0] == 1u && cap.u32s[1] == 195u && cap.u32s[2] == 130u);
		CHECK(cap.u32s[3] == static_cast<uint32_t>(PlaneDtype::F32) && cap.u32s[4] == 2u);
		CHECK(cap.u32s[5] == 195u && cap.u32s[6] == 64u && cap.u32s[7] == 64u);
		CHECK(cap.u32s[8] == 4u && cap.u32s[9] == 19u && cap.u32s[10] == 0u);

		/* Prefill n_tokens=5 with bias -> matmul_fp8_gemm, gy = ceil(5/4) = 2 */
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 5u, w, fake_ptr(0xB000u), fake_ptr(0xC000u)) == 0);
		CHECK(cap.fn_name == "matmul_fp8_gemm");
		CHECK(cap.gx == (130u + 3u) / 4u && cap.gy == 2u && cap.bx == 128u);
		CHECK(cap.ptrs[3] == 0xB000u && cap.u32s[0] == 5u && cap.u32s[9] == 19u && cap.u32s[10] == 1u);

		/* Invalid tile_row_phase >= tile_r rejected */
		w.tile_row_phase[1] = 64u;
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, w, nullptr, fake_ptr(0xC000u)) == -EINVAL);
		w.tile_row_phase[1] = 0u;

		/* OutputVec & InputVec dispatch */
		w.plane_layouts[1] = PlaneLayout::OutputVec;
		w.plane_dtypes[1]  = PlaneDtype::F16;
		w.row_bytes[1]     = 2u;
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, w, nullptr, fake_ptr(0xC000u)) == 0);
		CHECK(cap.fn_name == "matmul_fp8_gemv" && cap.u32s[4] == 1u);

		w.plane_layouts[1] = PlaneLayout::InputVec;
		w.plane_dtypes[1]  = PlaneDtype::BF16;
		w.row_bytes[1]     = 2u;
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 2u, w, nullptr, fake_ptr(0xC000u)) == 0);
		CHECK(cap.fn_name == "matmul_fp8_gemm" && cap.gy == 1u && cap.u32s[4] == 0u);

		/* Null-pointer launcher guards on launch_matmul */
		CHECK(reg.launch_matmul(lc, nullptr, 1u, w, nullptr, fake_ptr(0xC000u)) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, w, nullptr, nullptr) == -EINVAL);
	}

	/* 5. Direct mock dispatch: launch_moe_gate_up (separate hetero, fused non-tile-multiple, shared InputVec) & launch_moe_down */
	{
		const uint32_t K = 128u, DFF = 70u;
		HipExpertWeight g{}, u{};
		g.format = u.format = WeightFormat::Fp8Block2D;
		g.type = u.type = GgmlType::Unknown;
		g.n_planes = u.n_planes = 2u;
		g.bits = u.bits = 8u;
		g.plane_dtypes[0] = u.plane_dtypes[0] = PlaneDtype::F8E4M3;
		g.plane_layouts[0] = u.plane_layouts[0] = PlaneLayout::RowMajor;
		g.row_bytes[0] = u.row_bytes[0] = K;
		g.expert_stride[0] = u.expert_stride[0] = static_cast<uint64_t>(DFF) * K;
		g.bufs[0] = fake_ptr(0x2100u); g.bufs[1] = fake_ptr(0x2200u);
		u.bufs[0] = fake_ptr(0x3100u); u.bufs[1] = fake_ptr(0x3200u);
		g.K = u.K = K; g.R = u.R = DFF; g.n_local = u.n_local = 2u;

		/* Gate: Tiled2D F32 (64x64 -> sr=2, sk=2); Up: OutputVec BF16 */
		g.plane_dtypes[1]  = PlaneDtype::F32;
		g.plane_layouts[1] = PlaneLayout::Tiled2D;
		g.tile_r[1] = 64u; g.tile_k[1] = 64u;
		g.row_bytes[1] = 8u;
		g.expert_stride[1] = 2u * 8u;

		u.plane_dtypes[1]  = PlaneDtype::BF16;
		u.plane_layouts[1] = PlaneLayout::OutputVec;
		u.row_bytes[1] = 2u;
		u.expert_stride[1] = static_cast<uint64_t>(DFF) * 2u;

		cap.mode = 3;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g, u, false,
					     fake_ptr(0x6000u), fake_ptr(0x7000u),
					     2u, K, DFF, 2u, 1u, 3u) == 0);
		CHECK(cap.fn_name == "moe_gate_up_swiglu_fp8");
		CHECK(cap.gx == (DFF + 3u) / 4u && cap.gy == 4u && cap.bx == 128u);
		CHECK(cap.ptrs[1] == 0x2100u && cap.ptrs[2] == 0x2200u);
		CHECK(cap.ptrs[3] == 0x3100u && cap.ptrs[4] == 0x3200u);
		CHECK(cap.u32s[6] == 0u); /* fused_gate_up == 0 */
		CHECK(cap.u32s[7] == static_cast<uint32_t>(PlaneDtype::F32) && cap.u32s[8] == 2u);
		CHECK(cap.u32s[13] == static_cast<uint32_t>(PlaneDtype::BF16) && cap.u32s[14] == 1u);
		CHECK(cap.u64s[0] == g.expert_stride[0] && cap.u64s[1] == g.expert_stride[1]);
		CHECK(cap.u64s[2] == u.expert_stride[0] && cap.u64s[3] == u.expert_stride[1]);

		/* Fused gate_up with non-tile-multiple DFF=70 -> req_rows=140 -> sr=ceil(140/64)=3 */
		HipExpertWeight g_fused = g;
		g_fused.R = 2u * DFF;
		g_fused.expert_stride[0] = static_cast<uint64_t>(2u * DFF) * K;
		g_fused.expert_stride[1] = 2u * 8u; /* only 2 tile rows -> must fail! */
		HipExpertWeight empty_up{};
		empty_up.format = WeightFormat::Unknown;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g_fused, empty_up, true,
					     fake_ptr(0x6000u), fake_ptr(0x7000u),
					     2u, K, DFF, 2u, 1u, 3u) == -EINVAL);

		g_fused.expert_stride[1] = 3u * 8u; /* 3 tile rows -> succeeds */
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g_fused, empty_up, true,
					     fake_ptr(0x6000u), fake_ptr(0x7000u),
					     2u, K, DFF, 2u, 1u, 3u) == 0);
		CHECK(cap.fn_name == "moe_gate_up_swiglu_fp8" && cap.u32s[6] == 1u);
		CHECK(cap.ptrs[3] == 0x2100u && cap.ptrs[4] == 0x2200u);

		/* Shared InputVec (expert_stride[1] == 0) */
		HipExpertWeight g_shared = g;
		g_shared.plane_layouts[1] = PlaneLayout::InputVec;
		g_shared.plane_dtypes[1]  = PlaneDtype::F16;
		g_shared.row_bytes[1]     = 2u;
		g_shared.expert_stride[1] = 0u;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g_shared, g_shared, false,
					     fake_ptr(0x6000u), fake_ptr(0x7000u),
					     1u, K, DFF, 2u, 0u, 2u) == 0);
		CHECK(cap.u32s[8] == 0u && cap.u64s[1] == 0ull && cap.u64s[3] == 0ull);

		/* Cross-format (GgmlBlock + Fp8Block2D) rejected with -ENOTSUP */
		HipExpertWeight gg{};
		gg.format = WeightFormat::GgmlBlock; gg.type = GgmlType::F32;
		gg.n_planes = 1u; gg.bufs[0] = fake_ptr(0x8100u); gg.row_bytes[0] = K * 4u;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), gg, u, false,
					     fake_ptr(0x6000u), fake_ptr(0x7000u),
					     1u, K, DFF, 2u, 0u, 2u) == -ENOTSUP);

		/* launch_moe_down with Tiled2D & shared InputVec (s_stride == 0) */
		HipExpertWeight dn{};
		dn.format = WeightFormat::Fp8Block2D;
		dn.type = GgmlType::Unknown;
		dn.n_planes = 2u;
		dn.bits = 8u;
		dn.plane_dtypes[0]  = PlaneDtype::F8E4M3;
		dn.plane_layouts[0] = PlaneLayout::RowMajor;
		dn.row_bytes[0]     = DFF;
		dn.expert_stride[0] = static_cast<uint64_t>(K) * DFF;
		dn.plane_dtypes[1]  = PlaneDtype::F16;
		dn.plane_layouts[1] = PlaneLayout::Tiled2D;
		dn.tile_r[1] = 64u; dn.tile_k[1] = 64u;
		dn.row_bytes[1]     = 4u; /* ceil(70/64)=2 * 2B F16 */
		dn.expert_stride[1] = 2u * 4u; /* ceil(128/64)=2 * 4B */
		dn.bufs[0] = fake_ptr(0x4100u); dn.bufs[1] = fake_ptr(0x4200u);
		dn.K = DFF; dn.R = K; dn.n_local = 2u;

		cap.mode = 4;
		CHECK(reg.launch_moe_down(lc, fake_ptr(0x7000u), dn, fake_ptr(0x6000u),
					  fake_ptr(0x8000u), fake_ptr(0x9000u),
					  3u, K, DFF, 2u, 1u, 3u) == 0);
		CHECK(cap.fn_name == "moe_down_weighted_reduce_fp8");
		CHECK(cap.gx == (K + 3u) / 4u && cap.gy == 3u && cap.bx == 128u);
		CHECK(cap.ptrs[1] == 0x4100u && cap.ptrs[2] == 0x4200u);
		CHECK(cap.u32s[6] == static_cast<uint32_t>(PlaneDtype::F16) && cap.u32s[7] == 2u);
		CHECK(cap.u32s[8] == DFF && cap.u32s[9] == 64u && cap.u32s[10] == 64u && cap.u32s[11] == 2u);
		CHECK(cap.u64s[0] == dn.expert_stride[0] && cap.u64s[1] == dn.expert_stride[1]);

		/* Shared InputVec down expert (s_stride == 0) */
		dn.plane_layouts[1] = PlaneLayout::InputVec;
		dn.plane_dtypes[1]  = PlaneDtype::F32;
		dn.row_bytes[1]     = 4u;
		dn.expert_stride[1] = 0u;
		CHECK(reg.launch_moe_down(lc, fake_ptr(0x7000u), dn, fake_ptr(0x6000u),
					  fake_ptr(0x8000u), fake_ptr(0x9000u),
					  2u, K, DFF, 2u, 0u, 2u) == 0);
		CHECK(cap.u32s[7] == 0u && cap.u64s[1] == 0ull);

		/* Null-pointer & n_tokens*top_k overflow guards on launch_moe_gate_up and launch_moe_down */
		CHECK(reg.launch_moe_gate_up(lc, nullptr, g, u, false, fake_ptr(0x6000u), fake_ptr(0x7000u),
					     1u, K, DFF, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g, u, false, nullptr, fake_ptr(0x7000u),
					     1u, K, DFF, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g, u, false, fake_ptr(0x6000u), nullptr,
					     1u, K, DFF, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g, u, false, fake_ptr(0x6000u), fake_ptr(0x7000u),
					     0x80000000u, K, DFF, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, nullptr, dn, fake_ptr(0x6000u), fake_ptr(0x8000u), fake_ptr(0x9000u),
					  1u, K, DFF, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(0x7000u), dn, nullptr, fake_ptr(0x8000u), fake_ptr(0x9000u),
					  1u, K, DFF, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(0x7000u), dn, fake_ptr(0x6000u), nullptr, fake_ptr(0x9000u),
					  1u, K, DFF, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(0x7000u), dn, fake_ptr(0x6000u), fake_ptr(0x8000u), nullptr,
					  1u, K, DFF, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(0x7000u), dn, fake_ptr(0x6000u), fake_ptr(0x8000u), fake_ptr(0x9000u),
					  0x80000000u, K, DFF, 2u, 0u, 2u) == -EINVAL);
	}
}

/* End-to-end HipBackend + Fp8SafetensorsStore + mock HIP tests (dense unaligned split + MoE) */
void test_hip_fp8_end_to_end(const std::string &mock_lib_path,
			     const std::string &hsaco_path,
			     mock_hip_state *(*get_state)(),
			     void (*reset_state)())
{
	/* 14a. Dense Qwen3.5 FP8 checkpoint with UNALIGNED split-row fused projections
	 *      (in_proj_qkvz split at 144 + 48 with tile_r=64 -> phase_b=16;
	 *       in_proj_ba split at 2 + 2 with tile_r=64 -> phase_b=2) + mixed scale layouts */
	{
		const uint32_t V = 64u, D = 128u, FF = 130u, NH = 2u, NKV = 2u, HD = 32u;
		const uint32_t SKH = 2u, SVH = 2u, SKD = 24u, SVD = 24u;
		const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 144 (unaligned to tile_r=64!) */
		const uint32_t SINN = SVH * SVD;                  /* 48 */
		const uint32_t TR = 64u, TK = 64u;

		TempDir td("fp8_q35_split");
		CHECK(!td.path.empty());
		std::mt19937 rng(2026u);

		JsonValue qcfg = JsonValue::make_object();
		qcfg["quant_method"] = "fp8";
		qcfg["fmt"] = "e4m3";
		qcfg["activation_scheme"] = "dynamic";
		JsonValue wbs = JsonValue::make_array();
		wbs.push_back(static_cast<int64_t>(TR));
		wbs.push_back(static_cast<int64_t>(TK));
		qcfg["weight_block_size"] = std::move(wbs);

		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"]              = "qwen3_5";
		cfg["vocab_size"]              = static_cast<int64_t>(V);
		cfg["num_hidden_layers"]       = 1;
		cfg["hidden_size"]             = static_cast<int64_t>(D);
		cfg["intermediate_size"]       = static_cast<int64_t>(FF);
		cfg["num_attention_heads"]     = static_cast<int64_t>(NH);
		cfg["num_key_value_heads"]     = static_cast<int64_t>(NKV);
		cfg["head_dim"]                = static_cast<int64_t>(HD);
		cfg["rms_norm_eps"]            = 1e-6;
		cfg["tie_word_embeddings"]     = true;
		cfg["full_attention_interval"] = 4;
		cfg["linear_conv_kernel_dim"]  = 4;
		cfg["linear_num_key_heads"]    = static_cast<int64_t>(SKH);
		cfg["linear_num_value_heads"]  = static_cast<int64_t>(SVH);
		cfg["linear_key_head_dim"]     = static_cast<int64_t>(SKD);
		cfg["linear_value_head_dim"]   = static_cast<int64_t>(SVD);
		cfg["quantization_config"]     = std::move(qcfg);
		write_mlx_text(td.path / "config.json", json_stringify(cfg));
		write_mlx_tiny_tokenizer(td.path, V);

		std::vector<MlxSfTensor> ts;
		add_fp8_tensor_2d(ts, "model.embed_tokens", V, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_mlx_float_tensor(ts, "model.norm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		const std::string p0 = "model.layers.0.";
		add_mlx_float_tensor(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		/* Unaligned split-row Tiled2D fused projections */
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_qkvz", SQKV + SINN, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_ba", 2u * SVH, D, Fp8TestScaleMode::Tiled2D, TR, TK, "BF16", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.out_proj", D, SINN, Fp8TestScaleMode::Tiled2D, TR, TK, "F16", rng);
		add_mlx_float_tensor(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u}, std::vector<float>(SQKV * 4u, 0.1f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f), "F32");
		add_mlx_float_tensor(ts, p0 + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 0.0f), "BF16");
		add_fp8_tensor_2d(ts, p0 + "mlp.gate_proj", FF, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "mlp.up_proj", FF, D, Fp8TestScaleMode::Tiled2D, TR, TK, "BF16", rng);
		add_fp8_tensor_2d(ts, p0 + "mlp.down_proj", D, FF, Fp8TestScaleMode::InputVecPerExpert, TR, TK, "F32", rng);
		write_mlx_safetensors(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig mcfg;
		CHECK(store->parse_model_config(mcfg, &err) == 0);

		/* Verify TensorView::total_nbytes() accounts for both FP8 planes */
		const TensorView *gate_tv = store->find_tensor("blk.0.ffn_gate.weight");
		CHECK(gate_tv != nullptr);
		CHECK(gate_tv->format == WeightFormat::Fp8Block2D);
		CHECK(gate_tv->total_nbytes() ==
		      static_cast<uint64_t>(FF) * D + 3u * 2u * sizeof(float));

		auto fp8_t2d_bytes = [&](uint32_t R, uint32_t K, size_t se) -> size_t {
			const size_t sr = (R + TR - 1u) / TR;
			const size_t sk = (K + TK - 1u) / TK;
			return static_cast<size_t>(R) * K + sr * sk * se;
		};
		/* Split-row Tiled2D byte accounting:
		 * in_proj_qkvz [192,128] -> a=[144,128] (3 tile rows) + b=[48,128] phase=16 (1 tile row) = 4 tile rows
		 * in_proj_ba   [4,128]   -> a=[2,128]   (1 tile row)  + b=[2,128]  phase=2  (1 tile row) = 2 tile rows */
		const size_t expected_fp8_h2d =
			fp8_t2d_bytes(V, D, 4u) +                                         /* embed_tokens */
			static_cast<size_t>(SQKV + SINN) * D + (3u + 1u) * 2u * 4u +      /* in_proj_qkvz split */
			static_cast<size_t>(2u * SVH) * D + (1u + 1u) * 2u * 2u +         /* in_proj_ba split */
			fp8_t2d_bytes(D, SINN, 2u) +                                      /* out_proj Tiled2D F16 */
			fp8_t2d_bytes(FF, D, 4u) +                                        /* gate_proj Tiled2D F32 */
			fp8_t2d_bytes(FF, D, 2u) +                                        /* up_proj Tiled2D BF16 */
			static_cast<size_t>(D) * FF + 4u;                                 /* down_proj InputVec F32 */
		const size_t expected_f32_norms =
			(static_cast<size_t>(D) * 3u + static_cast<size_t>(SQKV) * 4u +
			 static_cast<size_t>(SVH) * 2u + static_cast<size_t>(SVD)) * sizeof(float);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			mock_hip_state *st = get_state();
			const int base_allocs = st->active_allocs;
			const int base_mallocs = st->malloc_count;
			const int base_h2d_cnt = st->h2d_memcpy_count;
			const size_t base_h2d_bytes = st->h2d_memcpy_bytes;

			CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == 0);
			/* 5 unsplit 2D FP8 weights (10 planes) + 2 split-row FP8 weights (8 planes) + 7 F32 1D = 25 allocs */
			const int load_mallocs = st->malloc_count - base_mallocs;
			const int load_h2d_cnt = st->h2d_memcpy_count - base_h2d_cnt;
			CHECK(load_mallocs == 25);
			CHECK(load_h2d_cnt == 25);
			CHECK((st->h2d_memcpy_bytes - base_h2d_bytes) == expected_fp8_h2d + expected_f32_norms);

			/* Exhaustive mid-plane OOM & H2D failure rollback */
			for (int k = 0; k < load_mallocs; k++) {
				st->free_while_async_pending = 0;
				st->fail_malloc_after = k;
				CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == -ENOMEM);
				st->fail_malloc_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}
			for (int k = 0; k < load_h2d_cnt; k++) {
				st->free_while_async_pending = 0;
				st->fail_memcpy_after = k;
				CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == -EIO);
				st->fail_memcpy_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}

			/* Reload cleanly and run both decode (n_tokens=1) and prefill (n_tokens=5) */
			CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == 0);
			CHECK(hip->alloc_state(32u) == 0);
			const int32_t t1 = 2;
			const int32_t t5[5] = {1, 2, 3, 4, 5};
			std::vector<float> logits(V, 0.0f);
			const int launches_before = st->launch_count;
			CHECK(hip->embed_tokens(&t1, 1u) == 0);
			CHECK(hip->run_layer_range(0u, 1u, 0u, 1u) == 0);
			CHECK(hip->final_norm_and_lm_head(1u, true, logits.data()) == 0);
			CHECK(hip->embed_tokens(t5, 5u) == 0);
			CHECK(hip->run_layer_range(0u, 1u, 1u, 5u) == 0);
			CHECK(hip->final_norm_and_lm_head(5u, true, logits.data()) == 0);
			CHECK(st->launch_count > launches_before);
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 14b. Qwen3.5-MoE FP8 checkpoint: native 3D switch_mlp (Tiled2D + shared InputVec)
	 *      + StackedExperts (Tiled2D + per-expert InputVec) + experts_only slice [1, 3)
	 *      + empty expert slice [4, 4) */
	{
		const uint32_t V = 64u, D = 128u, NH = 4u, NKV = 2u, HD = 32u;
		const uint32_t SKH = 2u, SVH = 2u, SKD = 32u, SVD = 32u;
		const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 192 */
		const uint32_t SINN = SVH * SVD;                  /* 64 */
		const uint32_t NE = 4u, NK = 2u, DFF_E = 70u, DFF_S = 64u;
		const uint32_t TR = 64u, TK = 64u;

		TempDir td("fp8_q35_moe");
		CHECK(!td.path.empty());
		std::mt19937 rng(7777u);

		JsonValue tc = JsonValue::make_object();
		tc["model_type"]                      = "qwen3_5_moe_text";
		tc["vocab_size"]                      = static_cast<int64_t>(V);
		tc["num_hidden_layers"]               = 2;
		tc["hidden_size"]                     = static_cast<int64_t>(D);
		tc["num_attention_heads"]             = static_cast<int64_t>(NH);
		tc["num_key_value_heads"]             = static_cast<int64_t>(NKV);
		tc["head_dim"]                        = static_cast<int64_t>(HD);
		tc["rms_norm_eps"]                    = 1e-6;
		tc["tie_word_embeddings"]             = true;
		tc["attn_output_gate"]                = true;
		tc["full_attention_interval"]         = 2;
		tc["linear_conv_kernel_dim"]          = 4;
		tc["linear_num_key_heads"]            = static_cast<int64_t>(SKH);
		tc["linear_num_value_heads"]          = static_cast<int64_t>(SVH);
		tc["linear_key_head_dim"]             = static_cast<int64_t>(SKD);
		tc["linear_value_head_dim"]           = static_cast<int64_t>(SVD);
		tc["num_experts"]                     = static_cast<int64_t>(NE);
		tc["num_experts_per_tok"]             = static_cast<int64_t>(NK);
		tc["moe_intermediate_size"]           = static_cast<int64_t>(DFF_E);
		tc["shared_expert_intermediate_size"] = static_cast<int64_t>(DFF_S);
		JsonValue lt = JsonValue::make_array();
		lt.push_back("linear_attention");
		lt.push_back("full_attention");
		tc["layer_types"] = std::move(lt);
		JsonValue rp = JsonValue::make_object();
		rp["rope_theta"] = 10000000.0;
		rp["partial_rotary_factor"] = 0.25;
		tc["rope_parameters"] = std::move(rp);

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
		write_mlx_text(td.path / "config.json", json_stringify(root));
		write_mlx_tiny_tokenizer(td.path, V);

		std::vector<MlxSfTensor> ts;
		add_mlx_float_tensor(ts, "language_model.model.embed_tokens.weight", {V, D}, std::vector<float>(V * D, 0.05f), "BF16");
		add_mlx_float_tensor(ts, "language_model.model.norm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");

		/* Layer 0: LinearAttention + native 3D switch_mlp (Tiled2D F32 gate/up + shared InputVec BF16 down) */
		const std::string p0 = "language_model.model.layers.0.";
		add_mlx_float_tensor(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_qkv", SQKV, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_z", SINN, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_a", SVH, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_b", SVH, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.out_proj", D, SINN, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_mlx_float_tensor(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u}, std::vector<float>(SQKV * 4u, 0.1f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f), "F32");
		add_mlx_float_tensor(ts, p0 + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "mlp.gate.weight", {NE, D}, std::vector<float>(NE * D, 0.02f), "BF16");
		add_fp8_tensor_3d(ts, p0 + "mlp.switch_mlp.gate_proj", NE, DFF_E, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_3d(ts, p0 + "mlp.switch_mlp.up_proj", NE, DFF_E, D, Fp8TestScaleMode::Tiled2D, TR, TK, "BF16", rng);
		add_fp8_tensor_3d(ts, p0 + "mlp.switch_mlp.down_proj", NE, D, DFF_E, Fp8TestScaleMode::InputVecShared, TR, TK, "BF16", rng);
		add_mlx_float_tensor(ts, p0 + "mlp.shared_expert_gate.weight", {1u, D}, std::vector<float>(D, 0.01f), "BF16");
		add_fp8_tensor_2d(ts, p0 + "mlp.shared_expert.gate_proj", DFF_S, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "mlp.shared_expert.up_proj", DFF_S, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "mlp.shared_expert.down_proj", D, DFF_S, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);

		/* Layer 1: FullAttention + per-expert experts.{e}.* StackedExperts (Tiled2D BF16 gate/up + per-expert InputVec F16 down) */
		const std::string p1 = "language_model.model.layers.1.";
		add_mlx_float_tensor(ts, p1 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 0.0f), "BF16");
		add_fp8_tensor_2d(ts, p1 + "self_attn.q_proj", 2u * NH * HD, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p1 + "self_attn.k_proj", NKV * HD, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p1 + "self_attn.v_proj", NKV * HD, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p1 + "self_attn.o_proj", D, NH * HD, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_mlx_float_tensor(ts, p1 + "mlp.gate.weight", {NE, D}, std::vector<float>(NE * D, 0.03f), "BF16");
		for (uint32_t e = 0; e < NE; e++) {
			const std::string ep = p1 + "mlp.experts." + std::to_string(e) + ".";
			add_fp8_tensor_2d(ts, ep + "gate_proj", DFF_E, D, Fp8TestScaleMode::Tiled2D, TR, TK, "BF16", rng);
			add_fp8_tensor_2d(ts, ep + "up_proj", DFF_E, D, Fp8TestScaleMode::Tiled2D, TR, TK, "BF16", rng);
			add_fp8_tensor_2d(ts, ep + "down_proj", D, DFF_E, Fp8TestScaleMode::InputVecPerExpert, TR, TK, "F16", rng);
		}
		add_mlx_float_tensor(ts, p1 + "mlp.shared_expert_gate.weight", {1u, D}, std::vector<float>(D, 0.01f), "BF16");
		add_fp8_tensor_2d(ts, p1 + "mlp.shared_expert.gate_proj", DFF_S, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p1 + "mlp.shared_expert.up_proj", DFF_S, D, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);
		add_fp8_tensor_2d(ts, p1 + "mlp.shared_expert.down_proj", D, DFF_S, Fp8TestScaleMode::Tiled2D, TR, TK, "F32", rng);

		write_mlx_safetensors(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig mcfg;
		CHECK(store->parse_model_config(mcfg, &err) == 0);
		CHECK(mcfg.arch == ArchKind::Qwen35Moe);

		/* Full MoE load + forward */
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(*store, mcfg, 0u, 2u, true, true) == 0);
			CHECK(hip->alloc_state(32u) == 0);
			const int32_t toks[4] = {2, 4, 6, 8};
			std::vector<float> logits(V, 0.0f);
			const int launches_before = get_state()->launch_count;
			CHECK(hip->embed_tokens(toks, 4u) == 0);
			CHECK(hip->run_layer_range(0u, 2u, 0u, 4u) == 0);
			CHECK(hip->final_norm_and_lm_head(4u, true, logits.data()) == 0);
			CHECK(get_state()->launch_count > launches_before);
		}
		CHECK(get_state()->active_allocs == 0);

		/* Sliced experts_only worker [1, 3): verify exact 2-plane bytes (including shared InputVec = 2B!) */
		const size_t expected_worker_bytes =
			/* Layer 0 gate (2 exp, Tiled2D F32: sr=2, sk=2) */
			2u * (static_cast<size_t>(DFF_E) * D + 2u * 2u * 4u) +
			/* Layer 0 up   (2 exp, Tiled2D BF16: sr=2, sk=2) */
			2u * (static_cast<size_t>(DFF_E) * D + 2u * 2u * 2u) +
			/* Layer 0 down (2 exp, shared InputVec BF16: 1 scalar = 2B total!) */
			(2u * static_cast<size_t>(D) * DFF_E + 2u) +
			/* Layer 1 gate + up (2 exp each, Tiled2D BF16: sr=2, sk=2) */
			2u * 2u * (static_cast<size_t>(DFF_E) * D + 2u * 2u * 2u) +
			/* Layer 1 down (2 exp, per-expert InputVec F16: 2B per expert) */
			2u * (static_cast<size_t>(D) * DFF_E + 2u);

		reset_state();
		{
			auto worker = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(worker != nullptr);
			mock_hip_state *st = get_state();
			const int base_allocs = st->active_allocs;
			const int base_mallocs = st->malloc_count;
			const int base_h2d_cnt = st->h2d_memcpy_count;
			const size_t base_h2d_bytes = st->h2d_memcpy_bytes;

			ExpertSlice es{};
			es.exp_start    = 1u;
			es.exp_end      = 3u;
			es.experts_only = true;
			CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) == 0);
			/* 2 layers * 3 expert weights * 2 planes = 12 allocs / 12 H2D copies */
			CHECK((st->malloc_count - base_mallocs) == 12);
			CHECK((st->h2d_memcpy_count - base_h2d_cnt) == 12);
			CHECK((st->h2d_memcpy_bytes - base_h2d_bytes) == expected_worker_bytes);

			for (int k = 0; k < 12; k++) {
				st->free_while_async_pending = 0;
				st->fail_malloc_after = k;
				CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) == -ENOMEM);
				st->fail_malloc_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}
			for (int k = 0; k < 12; k++) {
				st->free_while_async_pending = 0;
				st->fail_memcpy_after = k;
				CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) == -EIO);
				st->fail_memcpy_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}

			CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) == 0);
			CHECK(worker->alloc_state(32u) == 0);
			macrdna_metal_ctx_t *mctx = nullptr;
			macrdna_metal_buf_t *shared = nullptr;
			CHECK(macrdna_metal_ctx_create(&mctx) == 0);
			CHECK(macrdna_metal_hip_alloc(mctx, worker->hip_alloc_fns(), 65536u,
						     MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
			struct macrdna_metal_buf_info bi{};
			CHECK(macrdna_metal_buf_get_info(shared, &bi) == 0);
			MoeRouteHeader hdr{};
			hdr.n_tokens = 2u;
			hdr.top_k    = mcfg.n_experts_used;
			std::memcpy(static_cast<uint8_t *>(bi.cpu_ptr) + 4096u, &hdr, sizeof(hdr));

			const int launches_before = st->launch_count;
			CHECK(worker->run_moe_experts_from_shared(0u, 2u, shared, 0u, 4096u, 8192u, true) == 0);
			CHECK(worker->run_moe_experts_from_shared(1u, 2u, shared, 0u, 4096u, 8192u, true) == 0);
			CHECK(st->launch_count > launches_before);

			/* Token-grouped matrix-core MoE (n_tokens = 16, 2-expert [1, 3) slice -> max_tiles = 2). Every
			 * expert plane here is 64x64 Tiled2D / InputVec scaled, so the native FP8 x FP8 kernels apply. */
			write_moe_route(bi.cpu_ptr, 16384u, 16u, mcfg.n_experts_used, mcfg.n_experts);
			for (uint32_t layer = 0u; layer < 2u; layer++) {
				st->launch_log_count = 0;
				CHECK(worker->run_moe_experts_from_shared(layer, 16u, shared, 0u, 16384u, 32768u, true) == 0);
				CHECK(wmma_grouped_sequence_ok(st, "moe_grouped_gate_up_swiglu_fp8_wmma_fp8",
							       "moe_grouped_down_fp8_wmma_fp8",
							       (DFF_E + 63u) / 64u, (D + 63u) / 64u, 2u, 16u,
							       mcfg.n_experts_used, D));
			}

			CHECK(macrdna_metal_buf_destroy(shared) == 0);
			macrdna_metal_ctx_destroy(mctx);
		}
		CHECK(get_state()->active_allocs == 0);

		/* Empty-slice check (exp_start == exp_end == 4, experts_only=true) on 2-plane FP8 experts:
		 * must perform zero weight allocations and execute cleanly with zero leaks */
		reset_state();
		{
			auto empty_worker = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(empty_worker != nullptr);
			mock_hip_state *st = get_state();
			const int base_allocs = st->active_allocs;
			const int base_mallocs = st->malloc_count;
			const int base_h2d_cnt = st->h2d_memcpy_count;
			const size_t base_h2d_bytes = st->h2d_memcpy_bytes;

			ExpertSlice empty_es{};
			empty_es.exp_start    = NE;
			empty_es.exp_end      = NE;
			empty_es.experts_only = true;
			CHECK(empty_worker->load_model(*store, mcfg, 0u, 2u, false, false, empty_es) == 0);
			CHECK(st->active_allocs == base_allocs);
			CHECK(st->malloc_count == base_mallocs);
			CHECK(st->h2d_memcpy_count == base_h2d_cnt);
			CHECK(st->h2d_memcpy_bytes == base_h2d_bytes);

			CHECK(empty_worker->alloc_state(32u) == 0);
			macrdna_metal_ctx_t *mctx = nullptr;
			macrdna_metal_buf_t *shared = nullptr;
			CHECK(macrdna_metal_ctx_create(&mctx) == 0);
			CHECK(macrdna_metal_hip_alloc(mctx, empty_worker->hip_alloc_fns(), 65536u,
						     MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
			struct macrdna_metal_buf_info bi{};
			CHECK(macrdna_metal_buf_get_info(shared, &bi) == 0);
			MoeRouteHeader hdr{};
			hdr.n_tokens = 2u;
			hdr.top_k    = mcfg.n_experts_used;
			std::memcpy(static_cast<uint8_t *>(bi.cpu_ptr) + 4096u, &hdr, sizeof(hdr));
			CHECK(empty_worker->run_moe_experts_from_shared(0u, 2u, shared, 0u, 4096u, 8192u, true) == 0);
			CHECK(empty_worker->run_moe_experts_from_shared(1u, 2u, shared, 0u, 4096u, 8192u, true) == 0);
			CHECK(macrdna_metal_buf_destroy(shared) == 0);
			macrdna_metal_ctx_destroy(mctx);
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 14c. Channelwise OutputVec FP8 Qwen3.5-MoE checkpoint (no weight_block_size):
	 *      exercises OutputVec on 2D weights, 2D split-row weights, and StackedExperts
	 *      (plus experts_only slice [1, 3) with exact 2-plane byte accounting) */
	{
		const uint32_t V = 32u, D = 64u, NH = 2u, NKV = 2u, HD = 32u;
		const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
		const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 96 */
		const uint32_t SINN = SVH * SVD;                  /* 32 */
		const uint32_t NE = 4u, NK = 2u, DFF_E = 48u, DFF_S = 32u;

		TempDir td("fp8_q35_outputvec");
		CHECK(!td.path.empty());
		std::mt19937 rng(8888u);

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
		tc["full_attention_interval"]         = 2;
		tc["linear_conv_kernel_dim"]          = 4;
		tc["linear_num_key_heads"]            = static_cast<int64_t>(SKH);
		tc["linear_num_value_heads"]          = static_cast<int64_t>(SVH);
		tc["linear_key_head_dim"]             = static_cast<int64_t>(SKD);
		tc["linear_value_head_dim"]           = static_cast<int64_t>(SVD);
		tc["num_experts"]                     = static_cast<int64_t>(NE);
		tc["num_experts_per_tok"]             = static_cast<int64_t>(NK);
		tc["moe_intermediate_size"]           = static_cast<int64_t>(DFF_E);
		tc["shared_expert_intermediate_size"] = static_cast<int64_t>(DFF_S);
		JsonValue lt = JsonValue::make_array();
		lt.push_back("linear_attention");
		tc["layer_types"] = std::move(lt);
		JsonValue rp = JsonValue::make_object();
		rp["rope_theta"] = 10000000.0;
		rp["partial_rotary_factor"] = 0.25;
		tc["rope_parameters"] = std::move(rp);

		JsonValue qcfg = JsonValue::make_object();
		qcfg["quant_method"] = "fp8";
		qcfg["fmt"] = "e4m3";
		/* Omit weight_block_size so channelwise OutputVec scales are allowed */

		JsonValue root = JsonValue::make_object();
		root["model_type"]          = "qwen3_5_moe";
		root["quantization_config"] = std::move(qcfg);
		root["text_config"]         = std::move(tc);
		write_mlx_text(td.path / "config.json", json_stringify(root));
		write_mlx_tiny_tokenizer(td.path, V);

		std::vector<MlxSfTensor> ts;
		add_fp8_tensor_2d(ts, "language_model.model.embed_tokens", V, D, Fp8TestScaleMode::OutputVec, 1u, D, "F32", rng);
		add_mlx_float_tensor(ts, "language_model.model.norm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");

		const std::string p0 = "language_model.model.layers.0.";
		add_mlx_float_tensor(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_qkvz", SQKV + SINN, D, Fp8TestScaleMode::OutputVec, 1u, D, "F16", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.in_proj_ba", 2u * SVH, D, Fp8TestScaleMode::OutputVec, 1u, D, "BF16", rng);
		add_fp8_tensor_2d(ts, p0 + "linear_attn.out_proj", D, SINN, Fp8TestScaleMode::OutputVec, 1u, SINN, "F16", rng);
		add_mlx_float_tensor(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u}, std::vector<float>(SQKV * 4u, 0.1f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f), "F32");
		add_mlx_float_tensor(ts, p0 + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "mlp.gate.weight", {NE, D}, std::vector<float>(NE * D, 0.02f), "BF16");
		for (uint32_t e = 0; e < NE; e++) {
			const std::string ep = p0 + "mlp.experts." + std::to_string(e) + ".";
			add_fp8_tensor_2d(ts, ep + "gate_proj", DFF_E, D, Fp8TestScaleMode::OutputVec, 1u, D, "F32", rng);
			add_fp8_tensor_2d(ts, ep + "up_proj", DFF_E, D, Fp8TestScaleMode::OutputVec, 1u, D, "BF16", rng);
			add_fp8_tensor_2d(ts, ep + "down_proj", D, DFF_E, Fp8TestScaleMode::OutputVec, 1u, DFF_E, "F16", rng);
		}
		add_mlx_float_tensor(ts, p0 + "mlp.shared_expert_gate.weight", {1u, D}, std::vector<float>(D, 0.01f), "BF16");
		add_fp8_tensor_2d(ts, p0 + "mlp.shared_expert.gate_proj", DFF_S, D, Fp8TestScaleMode::OutputVec, 1u, D, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "mlp.shared_expert.up_proj", DFF_S, D, Fp8TestScaleMode::OutputVec, 1u, D, "F32", rng);
		add_fp8_tensor_2d(ts, p0 + "mlp.shared_expert.down_proj", D, DFF_S, Fp8TestScaleMode::OutputVec, 1u, DFF_S, "F32", rng);
		write_mlx_safetensors(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig mcfg;
		CHECK(store->parse_model_config(mcfg, &err) == 0);
		CHECK(mcfg.arch == ArchKind::Qwen35Moe);

		/* Full load + forward */
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == 0);
			CHECK(hip->alloc_state(16u) == 0);
			const int32_t toks[2] = {1, 3};
			std::vector<float> logits(V, 0.0f);
			CHECK(hip->embed_tokens(toks, 2u) == 0);
			CHECK(hip->run_layer_range(0u, 1u, 0u, 2u) == 0);
			CHECK(hip->final_norm_and_lm_head(2u, true, logits.data()) == 0);
		}
		CHECK(get_state()->active_allocs == 0);

		/* Sliced experts_only worker [1, 3) on OutputVec StackedExperts */
		const size_t expected_ov_worker_bytes =
			2u * (static_cast<size_t>(DFF_E) * D + static_cast<size_t>(DFF_E) * 4u) + /* gate F32 */
			2u * (static_cast<size_t>(DFF_E) * D + static_cast<size_t>(DFF_E) * 2u) + /* up BF16 */
			2u * (static_cast<size_t>(D) * DFF_E + static_cast<size_t>(D) * 2u);       /* down F16 */
		reset_state();
		{
			auto worker = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(worker != nullptr);
			mock_hip_state *st = get_state();
			const int base_mallocs = st->malloc_count;
			const size_t base_h2d_bytes = st->h2d_memcpy_bytes;
			ExpertSlice es{};
			es.exp_start    = 1u;
			es.exp_end      = 3u;
			es.experts_only = true;
			CHECK(worker->load_model(*store, mcfg, 0u, 1u, false, false, es) == 0);
			CHECK((st->malloc_count - base_mallocs) == 6);
			CHECK((st->h2d_memcpy_bytes - base_h2d_bytes) == expected_ov_worker_bytes);
		}
		CHECK(get_state()->active_allocs == 0);
	}
}

/* -------------------------------------------------------------------------- */
/* Stage 1A: RDNA 4 (gfx1201) WMMA symbol loading, routing & grouped-MoE ABI    */
/* -------------------------------------------------------------------------- */

/*
 * Kernel argument ABI of every *_wmma kernel (engine/kernels quant_{ggml,mlx,fp8}.hip), one character per
 * hipModuleLaunchKernel parameter: p = device pointer, u = uint32_t, q = uint64_t.
 */
constexpr const char *kSigGgmlDense  = "pppp" "uuuuu";
constexpr const char *kSigGgmlGateUp = "pppppp" "uuuu" "qqq";
constexpr const char *kSigGgmlDown   = "ppppp" "uuu" "q";
constexpr const char *kSigMlxDense   = "pppppp" "uuuuuuuuuu";
constexpr const char *kSigMlxGateUp  = "pppppppppp" "uuuuuuuuuuuuuu" "qqqqqq" "u";
constexpr const char *kSigMlxDown    = "ppppppp" "uuuuuuuu" "qqq";
constexpr const char *kSigFp8Dense   = "ppppp" "uuuuuuuuuuu";
constexpr const char *kSigFp8GateUp  = "pppppppp" "uuuuuuuuuuuuuuu" "qqqq";
constexpr const char *kSigFp8Down    = "pppppp" "uuuuuuuu" "qq";
static_assert(std::char_traits<char>::length(kSigGgmlDense) == 9u &&
	      std::char_traits<char>::length(kSigGgmlGateUp) == 13u &&
	      std::char_traits<char>::length(kSigGgmlDown) == 9u &&
	      std::char_traits<char>::length(kSigMlxDense) == 16u &&
	      std::char_traits<char>::length(kSigMlxGateUp) == 31u &&
	      std::char_traits<char>::length(kSigMlxDown) == 18u &&
	      std::char_traits<char>::length(kSigFp8Dense) == 16u &&
	      std::char_traits<char>::length(kSigFp8GateUp) == 27u &&
	      std::char_traits<char>::length(kSigFp8Down) == 16u,
	      "kernel ABI signatures drifted from the *_wmma kernel parameter lists");

struct WmmaLaunch {
	std::string           name;
	unsigned int          gx = 0u, gy = 0u, gz = 0u, bx = 0u, by = 0u, bz = 0u, shared = 0u;
	std::vector<uint64_t> args;
};

struct WmmaCapture {
	const std::vector<std::string> *names = nullptr; /* loader symbol names; handle value = index + 1 */
	const char                     *sig   = "";      /* per-parameter decode of launch 0 (and subsequent unless sig2 set) */
	const char                     *sig2  = nullptr; /* optional decode of launch 1 in two-pass sequences */
	std::vector<WmmaLaunch>         launches;
};

int wmma_capture_launch(void *ctx,
			hipFunction_t fn,
			unsigned int gx, unsigned int gy, unsigned int gz,
			unsigned int bx, unsigned int by, unsigned int bz,
			unsigned int shared_bytes,
			void **params)
{
	auto     &cap = *static_cast<WmmaCapture *>(ctx);
	WmmaLaunch l;
	const uintptr_t h = reinterpret_cast<uintptr_t>(fn);
	l.name   = (h >= 1u && h <= cap.names->size()) ? (*cap.names)[h - 1u] : std::string("<unknown>");
	l.gx = gx; l.gy = gy; l.gz = gz;
	l.bx = bx; l.by = by; l.bz = bz;
	l.shared = shared_bytes;
	const char *const active_sig = (cap.sig2 && cap.launches.size() == 1u) ? cap.sig2 : cap.sig;
	for (size_t i = 0u; active_sig[i] != '\0'; i++) {
		switch (active_sig[i]) {
		case 'p': l.args.push_back(reinterpret_cast<uintptr_t>(*static_cast<void *const *>(params[i]))); break;
		case 'u': l.args.push_back(*static_cast<const uint32_t *>(params[i])); break;
		default:  l.args.push_back(*static_cast<const uint64_t *>(params[i])); break;
		}
	}
	cap.launches.push_back(std::move(l));
	return 0;
}

/* True when the capture holds exactly one launch of `name` with this grid, a (bx, 1, 1) block and these arguments. */
bool wmma_expect_launch(const WmmaCapture &cap,
			const std::string &name,
			unsigned int       gx,
			unsigned int       gy,
			unsigned int       bx,
			const std::vector<uint64_t> &args)
{
	if (cap.launches.size() != 1u) {
		std::fprintf(stderr, "  expected one launch of %s, saw %zu\n", name.c_str(), cap.launches.size());
		return false;
	}
	const WmmaLaunch &l = cap.launches[0];
	if (l.name != name || l.gx != gx || l.gy != gy || l.gz != 1u || l.bx != bx || l.by != 1u ||
	    l.bz != 1u || l.shared != 0u) {
		std::fprintf(stderr,
			     "  expected %s grid (%u,%u,1) block (%u,1,1); launched %s grid (%u,%u,%u) block (%u,%u,%u) shared %u\n",
			     name.c_str(), gx, gy, bx, l.name.c_str(), l.gx, l.gy, l.gz, l.bx, l.by, l.bz, l.shared);
		return false;
	}
	if (l.args != args) {
		size_t i = 0u;
		while (i < l.args.size() && i < args.size() && l.args[i] == args[i])
			i++;
		const unsigned long long got  = (i < l.args.size()) ? l.args[i] : 0ull;
		const unsigned long long want = (i < args.size()) ? args[i] : 0ull;
		std::fprintf(stderr, "  %s: argument %zu launched 0x%llx (of %zu), expected 0x%llx (of %zu)\n",
			     name.c_str(), i, got, l.args.size(), want, args.size());
		return false;
	}
	return true;
}

struct WmmaGgmlCase {
	GgmlType    type;
	const char *tag;
};
constexpr WmmaGgmlCase kWmmaGgmlCases[26] = {
	{GgmlType::F32, "f32"},         {GgmlType::F16, "f16"},
	{GgmlType::BF16, "bf16"},       {GgmlType::Q4_0, "q4_0"},
	{GgmlType::Q4_1, "q4_1"},       {GgmlType::Q5_0, "q5_0"},
	{GgmlType::Q5_1, "q5_1"},       {GgmlType::Q8_0, "q8_0"},
	{GgmlType::Q4_K, "q4_k"},       {GgmlType::Q5_K, "q5_k"},
	{GgmlType::Q6_K, "q6_k"},       {GgmlType::IQ4_NL, "iq4_nl"},
	{GgmlType::MXFP4, "mxfp4"},     {GgmlType::NVFP4, "nvfp4"},
	{GgmlType::Q2_K, "q2_k"},       {GgmlType::Q3_K, "q3_k"},
	{GgmlType::IQ2_XXS, "iq2_xxs"}, {GgmlType::IQ2_XS, "iq2_xs"},
	{GgmlType::IQ3_XXS, "iq3_xxs"}, {GgmlType::IQ1_S, "iq1_s"},
	{GgmlType::IQ3_S, "iq3_s"},     {GgmlType::IQ2_S, "iq2_s"},
	{GgmlType::IQ4_XS, "iq4_xs"},   {GgmlType::IQ1_M, "iq1_m"},
	{GgmlType::TQ1_0, "tq1_0"},     {GgmlType::TQ2_0, "tq2_0"},
};

struct WmmaMlxCase {
	uint32_t    bits;
	uint32_t    gs;
	const char *tag;
	PlaneDtype  s_dt;
	PlaneDtype  b_dt;
};
constexpr WmmaMlxCase kWmmaMlxCases[6] = {
	{2u,  32u, "mlx_q2", PlaneDtype::F16,  PlaneDtype::BF16},
	{3u,  64u, "mlx_q3", PlaneDtype::BF16, PlaneDtype::F32},
	{4u, 128u, "mlx_q4", PlaneDtype::F32,  PlaneDtype::F16},
	{5u,  32u, "mlx_q5", PlaneDtype::BF16, PlaneDtype::F16},
	{6u,  64u, "mlx_q6", PlaneDtype::F16,  PlaneDtype::F32},
	{8u, 128u, "mlx_q8", PlaneDtype::F32,  PlaneDtype::BF16},
};

void *wmma_ptr(uintptr_t v)
{
	return reinterpret_cast<void *>(v);
}

uint32_t wmma_ggml_row_bytes(GgmlType t, uint32_t K)
{
	return (K / ggml_block_size(t)) * static_cast<uint32_t>(ggml_type_size(t));
}

HipWeight wmma_ggml_weight(GgmlType t, uint32_t K, uint32_t R, uintptr_t buf)
{
	HipWeight w{};
	w.format       = WeightFormat::GgmlBlock;
	w.type         = t;
	w.n_planes     = 1u;
	w.bufs[0]      = wmma_ptr(buf);
	w.row_bytes[0] = wmma_ggml_row_bytes(t, K);
	w.K            = K;
	w.R            = R;
	return w;
}

HipExpertWeight wmma_ggml_expert(GgmlType t, uint32_t K, uint32_t R, uint32_t n_local, uintptr_t buf)
{
	HipExpertWeight e{};
	e.format           = WeightFormat::GgmlBlock;
	e.type             = t;
	e.n_planes         = 1u;
	e.bufs[0]          = wmma_ptr(buf);
	e.row_bytes[0]     = wmma_ggml_row_bytes(t, K);
	e.expert_stride[0] = static_cast<uint64_t>(R) * e.row_bytes[0];
	e.K                = K;
	e.R                = R;
	e.n_local          = n_local;
	return e;
}

/* 3-plane MLX affine: packed words, scales, biases (scale / bias dtypes are independent). */
HipWeight wmma_mlx_weight(const WmmaMlxCase &v, uint32_t K, uint32_t R, uintptr_t base)
{
	HipWeight w{};
	w.format          = WeightFormat::MlxAffine;
	w.n_planes        = 3u;
	w.bits            = v.bits;
	w.group_size      = v.gs;
	w.plane_dtypes[0] = PlaneDtype::U32;
	w.plane_dtypes[1] = v.s_dt;
	w.plane_dtypes[2] = v.b_dt;
	for (uint32_t p = 0u; p < 3u; p++)
		w.bufs[p] = wmma_ptr(base + 0x100u * p);
	w.row_bytes[0] = (K >> 5) * v.bits * 4u;
	w.row_bytes[1] = (K / v.gs) * static_cast<uint32_t>(plane_dtype_bytes(v.s_dt));
	w.row_bytes[2] = (K / v.gs) * static_cast<uint32_t>(plane_dtype_bytes(v.b_dt));
	w.K            = K;
	w.R            = R;
	return w;
}

HipExpertWeight wmma_mlx_expert(const WmmaMlxCase &v, PlaneDtype s_dt, PlaneDtype b_dt,
				uint32_t K, uint32_t R, uint32_t n_local, uintptr_t base)
{
	HipExpertWeight e{};
	e.format          = WeightFormat::MlxAffine;
	e.n_planes        = 3u;
	e.bits            = v.bits;
	e.group_size      = v.gs;
	e.plane_dtypes[0] = PlaneDtype::U32;
	e.plane_dtypes[1] = s_dt;
	e.plane_dtypes[2] = b_dt;
	for (uint32_t p = 0u; p < 3u; p++)
		e.bufs[p] = wmma_ptr(base + 0x100u * p);
	e.row_bytes[0] = (K >> 5) * v.bits * 4u;
	e.row_bytes[1] = (K / v.gs) * static_cast<uint32_t>(plane_dtype_bytes(s_dt));
	e.row_bytes[2] = (K / v.gs) * static_cast<uint32_t>(plane_dtype_bytes(b_dt));
	for (uint32_t p = 0u; p < 3u; p++)
		e.expert_stride[p] = static_cast<uint64_t>(R) * e.row_bytes[p];
	e.K       = K;
	e.R       = R;
	e.n_local = n_local;
	return e;
}

/* 2-plane FP8 E4M3FN: weights + scales (InputVec / OutputVec / Tiled2D with an optional row phase). */
HipWeight wmma_fp8_weight(PlaneLayout scales, PlaneDtype s_dt, uint32_t tile_r, uint32_t tile_k,
			  uint32_t phase, uint32_t K, uint32_t R, uintptr_t base)
{
	const uint32_t s_elem = static_cast<uint32_t>(plane_dtype_bytes(s_dt));
	HipWeight w{};
	w.format           = WeightFormat::Fp8Block2D;
	w.type             = GgmlType::Unknown;
	w.n_planes         = 2u;
	w.bits             = 8u;
	w.plane_dtypes[0]  = PlaneDtype::F8E4M3;
	w.plane_layouts[0] = PlaneLayout::RowMajor;
	w.plane_dtypes[1]  = s_dt;
	w.plane_layouts[1] = scales;
	w.bufs[0]          = wmma_ptr(base);
	w.bufs[1]          = wmma_ptr(base + 0x100u);
	w.row_bytes[0]     = K;
	w.row_bytes[1]     = s_elem;
	if (scales == PlaneLayout::Tiled2D) {
		w.row_bytes[1]      = ((K + tile_k - 1u) / tile_k) * s_elem;
		w.tile_r[1]         = static_cast<uint16_t>(tile_r);
		w.tile_k[1]         = static_cast<uint16_t>(tile_k);
		w.tile_row_phase[1] = static_cast<uint16_t>(phase);
	}
	w.K = K;
	w.R = R;
	return w;
}

/* Expert flavour; InputVec scales are one value shared by every expert (expert_stride[1] == 0). */
HipExpertWeight wmma_fp8_expert(PlaneLayout scales, PlaneDtype s_dt, uint32_t tile_r, uint32_t tile_k,
				uint32_t K, uint32_t R, uint32_t n_local, uintptr_t base)
{
	const uint32_t s_elem = static_cast<uint32_t>(plane_dtype_bytes(s_dt));
	HipExpertWeight e{};
	e.format           = WeightFormat::Fp8Block2D;
	e.type             = GgmlType::Unknown;
	e.n_planes         = 2u;
	e.bits             = 8u;
	e.plane_dtypes[0]  = PlaneDtype::F8E4M3;
	e.plane_layouts[0] = PlaneLayout::RowMajor;
	e.plane_dtypes[1]  = s_dt;
	e.plane_layouts[1] = scales;
	e.bufs[0]          = wmma_ptr(base);
	e.bufs[1]          = wmma_ptr(base + 0x100u);
	e.row_bytes[0]     = K;
	e.expert_stride[0] = static_cast<uint64_t>(R) * K;
	e.row_bytes[1]     = s_elem;
	e.expert_stride[1] = 0u;
	if (scales == PlaneLayout::Tiled2D) {
		e.row_bytes[1]     = ((K + tile_k - 1u) / tile_k) * s_elem;
		e.expert_stride[1] = static_cast<uint64_t>((R + tile_r - 1u) / tile_r) * e.row_bytes[1];
		e.tile_r[1]        = static_cast<uint16_t>(tile_r);
		e.tile_k[1]        = static_cast<uint16_t>(tile_k);
	} else if (scales == PlaneLayout::OutputVec) {
		e.expert_stride[1] = static_cast<uint64_t>(R) * s_elem;
	}
	e.K       = K;
	e.R       = R;
	e.n_local = n_local;
	return e;
}

/* Scale-plane descriptor words the FP8 launchers derive from a weight: layout id, tile_r, tile_k, scale_row_elems. */
struct WmmaFp8Meta {
	uint32_t layout, tile_r, tile_k, row_elems;
};

WmmaFp8Meta wmma_fp8_meta(PlaneLayout scales, uint32_t tile_r, uint32_t tile_k, uint32_t K)
{
	switch (scales) {
	case PlaneLayout::InputVec:  return {0u, 1u, 1u, 1u};
	case PlaneLayout::OutputVec: return {1u, 1u, 1u, 1u};
	default:                     return {2u, tile_r, tile_k, (K + tile_k - 1u) / tile_k};
	}
}

/* -------------------------------------------------------------------------- */
/* Native 3-plane EXL3 (ExLlamaV3 trellis + Hadamard) weights and kernel ABI    */
/* -------------------------------------------------------------------------- */

/* Parameter decode of the EXL3 kernels in quant_exl3.hip: p = pointer, u = u32, q = u64 (byte strides) */
constexpr const char *kSigExl3Dense        = "pppppp" "uuuuuuuuu";
constexpr const char *kSigExl3SplitK       = "pppp"   "uuuuuuu";
constexpr const char *kSigExl3SplitKReduce = "pppp"   "uuuuuu";
constexpr const char *kSigExl3GateUp       = "ppppppppp" "uuuuuuu" "uuuuu" "uuuuu" "qqqqqq";
constexpr const char *kSigExl3GUPartial    = "ppppppp" "uuuuuuu" "uuuu" "uuuuu" "qqqq";
constexpr const char *kSigExl3GUReduce     = "ppppp" "uuuuuuuuu" "qq";
constexpr const char *kSigExl3Down         = "ppppppp" "uuuuuu" "uuuuu" "qqq";
constexpr const char *kSigExl3DownPartial  = "ppppp" "uuuuuuuuuu" "qq";
constexpr const char *kSigExl3DownReduce   = "ppppp" "uuuuuuuu" "q";
constexpr const char *kSigExl3GroupGU      = "pppppppppp" "uuu" "uuuuu" "uuuuu" "qqqqqq";
constexpr const char *kSigExl3GroupDn      = "ppppppp" "uu" "uuuuu" "qqq";
static_assert(std::char_traits<char>::length(kSigExl3Dense) == 15u &&
	      std::char_traits<char>::length(kSigExl3SplitK) == 11u &&
	      std::char_traits<char>::length(kSigExl3SplitKReduce) == 10u &&
	      std::char_traits<char>::length(kSigExl3GateUp) == 32u &&
	      std::char_traits<char>::length(kSigExl3GUPartial) == 27u &&
	      std::char_traits<char>::length(kSigExl3GUReduce) == 16u &&
	      std::char_traits<char>::length(kSigExl3Down) == 21u &&
	      std::char_traits<char>::length(kSigExl3DownPartial) == 17u &&
	      std::char_traits<char>::length(kSigExl3DownReduce) == 14u &&
	      std::char_traits<char>::length(kSigExl3GroupGU) == 29u &&
	      std::char_traits<char>::length(kSigExl3GroupDn) == 17u,
	      "EXL3 kernel ABI signatures drifted from the quant_exl3.hip kernel parameter lists");

struct Exl3Shape {
	uint32_t     halves; /* 2 * bits per weight: 2..8, 10, 12, 14, 16 (3, 5, 7 are the half-bit mul1 widths) */
	Exl3Codebook cb;
	PlaneDtype   suh_dt;
	PlaneDtype   svh_dt;
};

uint32_t exl3_pad128(uint32_t n)
{
	return (n + 127u) / 128u * 128u;
}

/*
 * The planes Exl3SafetensorsStore emits for E experts (E == 1: one matrix) of K inputs and R outputs:
 * I16 trellis OpaqueBlob, suh InputVec (suh_shared: one vector for all experts), svh OutputVec when
 * N_pad == R and Tiled2D(128, 1) when N_pad > R.
 */
WeightBundle exl3_test_bundle(const Exl3Shape &s,
			      uint32_t         K,
			      uint32_t         R,
			      uint32_t         n_pad,
			      uint32_t         E,
			      bool             suh_shared)
{
	const uint64_t suh_eb = plane_dtype_bytes(s.suh_dt);
	const uint64_t svh_eb = plane_dtype_bytes(s.svh_dt);
	const uint64_t tb     = exl3_trellis_nbytes(K, n_pad, s.halves);
	const bool     tiled  = (n_pad != R);

	WeightBundle wb{};
	wb.format         = WeightFormat::Exl3;
	wb.ggml_type      = GgmlType::Unknown;
	wb.n_planes       = 3u;
	wb.bits           = s.halves / 2u;
	wb.group_size     = kExl3HadamardDim;
	wb.format_flags   = static_cast<uint32_t>(s.cb) | ((s.halves & 1u) ? kExl3FlagHalfBit : 0u);
	wb.format_meta[0] = s.halves;
	wb.format_meta[1] = n_pad;

	WeightPlane &tr  = wb.planes[0];
	tr.nbytes        = static_cast<size_t>(E * tb);
	tr.expert_stride = tb;
	tr.dtype         = PlaneDtype::I16;
	tr.layout        = PlaneLayout::OpaqueBlob;
	tr.tile_r        = static_cast<uint16_t>(kExl3TileDim);
	tr.tile_k        = static_cast<uint16_t>(kExl3TileDim);

	WeightPlane &su  = wb.planes[1];
	su.nbytes        = static_cast<size_t>((suh_shared ? 1u : E) * K * suh_eb);
	su.expert_stride = suh_shared ? 0u : K * suh_eb;
	su.dtype         = s.suh_dt;
	su.layout        = PlaneLayout::InputVec;

	WeightPlane &sv  = wb.planes[2];
	sv.nbytes        = static_cast<size_t>(E * n_pad * svh_eb);
	sv.row_bytes     = static_cast<uint32_t>(tiled ? kExl3HadamardDim * svh_eb : svh_eb);
	sv.expert_stride = n_pad * svh_eb;
	sv.dtype         = s.svh_dt;
	sv.layout        = tiled ? PlaneLayout::Tiled2D : PlaneLayout::OutputVec;
	sv.tile_r        = static_cast<uint16_t>(tiled ? kExl3HadamardDim : 1u);
	return wb;
}

/* A dense matrix as HipBackend::upload_matrix_weight leaves it: plane spans from weight_plane_byte_span. */
HipWeight exl3_test_weight(const Exl3Shape &s, uint32_t K, uint32_t R, uintptr_t base)
{
	const WeightBundle wb = exl3_test_bundle(s, K, R, exl3_pad128(R), 1u, false);
	HipWeight          w{};
	w.format         = wb.format;
	w.type           = wb.ggml_type;
	w.n_planes       = wb.n_planes;
	w.bits           = wb.bits;
	w.group_size     = wb.group_size;
	w.format_flags   = wb.format_flags;
	w.format_meta[0] = wb.format_meta[0];
	w.format_meta[1] = wb.format_meta[1];
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl   = wb.planes[p];
		uint64_t           span = 0u;
		(void)weight_plane_byte_span(pl, R, false, span);
		w.plane_dtypes[p]   = pl.dtype;
		w.plane_layouts[p]  = pl.layout;
		w.bufs[p]           = wmma_ptr(base + 0x100u * p);
		w.row_bytes[p]      = pl.row_bytes;
		w.plane_bytes[p]    = static_cast<size_t>(span);
		w.tile_r[p]         = pl.tile_r;
		w.tile_k[p]         = pl.tile_k;
		w.tile_row_phase[p] = pl.tile_row_phase;
	}
	w.K = K;
	w.R = R;
	return w;
}

/* n_local experts as HipBackend::upload_expert_slice leaves them (suh_shared: expert_stride[1] == 0). */
HipExpertWeight exl3_test_expert(const Exl3Shape &s,
				 uint32_t         K,
				 uint32_t         R,
				 uint32_t         n_local,
				 uintptr_t        base,
				 bool             suh_shared = false)
{
	const WeightBundle wb = exl3_test_bundle(s, K, R, exl3_pad128(R), n_local, suh_shared);
	HipExpertWeight    e{};
	e.format         = wb.format;
	e.type           = wb.ggml_type;
	e.n_planes       = wb.n_planes;
	e.bits           = wb.bits;
	e.group_size     = wb.group_size;
	e.format_flags   = wb.format_flags;
	e.format_meta[0] = wb.format_meta[0];
	e.format_meta[1] = wb.format_meta[1];
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl     = wb.planes[p];
		uint64_t           stride = 0u;
		size_t             off    = 0u;
		size_t             len    = 0u;
		(void)weight_plane_expert_slice_span(pl, R, 0u, n_local, stride, off, len);
		e.plane_dtypes[p]  = pl.dtype;
		e.plane_layouts[p] = pl.layout;
		e.bufs[p]          = wmma_ptr(base + 0x100u * p);
		e.row_bytes[p]     = pl.row_bytes;
		e.plane_bytes[p]   = len;
		e.tile_r[p]        = pl.tile_r;
		e.tile_k[p]        = pl.tile_k;
		e.expert_stride[p] = stride;
	}
	e.K       = K;
	e.R       = R;
	e.n_local = n_local;
	return e;
}

uint64_t exl3_addr(const void *p)
{
	return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}

/* {n_pad, halves, codebook, suh dtype, svh dtype} of an operand, in kernel parameter order. */
std::vector<uint64_t> exl3_words(uint64_t n_pad, uint64_t halves, uint32_t flags, PlaneDtype suh_dt, PlaneDtype svh_dt)
{
	return {n_pad, halves, flags & kExl3CodebookMask, static_cast<uint32_t>(suh_dt), static_cast<uint32_t>(svh_dt)};
}

std::vector<uint64_t> exl3_words(const HipExpertWeight &e)
{
	return exl3_words(e.format_meta[1], e.format_meta[0], e.format_flags, e.plane_dtypes[1], e.plane_dtypes[2]);
}

std::vector<uint64_t> exl3_words(const HipWeight &w)
{
	return exl3_words(w.format_meta[1], w.format_meta[0], w.format_flags, w.plane_dtypes[1], w.plane_dtypes[2]);
}

void exl3_append(std::vector<uint64_t> &dst, const std::vector<uint64_t> &src)
{
	dst.insert(dst.end(), src.begin(), src.end());
}

void exl3_append_strides(std::vector<uint64_t> &dst, const HipExpertWeight &e)
{
	dst.push_back(e.expert_stride[0]);
	dst.push_back(e.expert_stride[1]);
	dst.push_back(e.expert_stride[2]);
}

void exl3_append_planes(std::vector<uint64_t> &dst, const HipExpertWeight &e)
{
	dst.push_back(exl3_addr(e.bufs[0]));
	dst.push_back(exl3_addr(e.bufs[1]));
	dst.push_back(exl3_addr(e.bufs[2]));
}

void test_hip_wmma_registry()
{
	struct MockLoader {
		std::vector<std::string> names;
		int                      fail_at = -1;
	};
	auto mock_get_fn = [](void *ctx, const char *name, hipFunction_t &out) -> int {
		auto &ml = *static_cast<MockLoader *>(ctx);
		const int idx = static_cast<int>(ml.names.size());
		if (ml.fail_at == idx)
			return -ENOENT;
		ml.names.emplace_back(name);
		out = reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(idx + 1));
		return 0;
	};

	WmmaCapture       cap;
	int               dummy   = 0;
	const uint64_t    dummy_p = reinterpret_cast<uintptr_t>(&dummy);
	HipQuantLaunchCtx lc{};
	lc.ctx           = &cap;
	lc.dummy_buf     = &dummy;
	lc.launch_kernel = wmma_capture_launch;
	auto with_path = [&](MatmulPath p) {
		HipQuantLaunchCtx c = lc;
		c.matmul_path       = p;
		return c;
	};
	void *const x_ptr = wmma_ptr(0xA000u);
	void *const y_ptr = wmma_ptr(0xC000u);

	/* 1. Symbol table: scalar symbols first, then the WMMA / grouped symbols of each format */
	HipQuantRegistry reg;
	MockLoader       loader;
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);
	cap.names = &loader.names;
	{
		std::vector<std::string> sorted = loader.names;
		std::sort(sorted.begin(), sorted.end());
		CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
	}
	for (size_t i = 0u; i < sizeof(kWmmaGgmlCases) / sizeof(kWmmaGgmlCases[0]); i++) {
		const std::string t = kWmmaGgmlCases[i].tag;
		CHECK_EQ_STR(loader.names[kSymGgmlWmma + 3u * i], "matmul_" + t + "_wmma");
		CHECK_EQ_STR(loader.names[kSymGgmlWmma + 1u + 3u * i], "moe_grouped_gate_up_swiglu_" + t + "_wmma");
		CHECK_EQ_STR(loader.names[kSymGgmlWmma + 2u + 3u * i], "moe_grouped_down_" + t + "_wmma");
	}
	for (size_t i = 0u; i < 6u; i++) {
		const std::string t = kWmmaMlxCases[i].tag;
		CHECK_EQ_STR(loader.names[kSymMlxWmma + 3u * i], "matmul_" + t + "_wmma");
		CHECK_EQ_STR(loader.names[kSymMlxWmma + 1u + 3u * i], "moe_grouped_gate_up_swiglu_" + t + "_wmma");
		CHECK_EQ_STR(loader.names[kSymMlxWmma + 2u + 3u * i], "moe_grouped_down_" + t + "_wmma");
	}
	static const char *const kFp8Wmma[6] = {
		"matmul_fp8_wmma_fp8",
		"matmul_fp8_wmma_f16",
		"moe_grouped_gate_up_swiglu_fp8_wmma_fp8",
		"moe_grouped_gate_up_swiglu_fp8_wmma_f16",
		"moe_grouped_down_fp8_wmma_fp8",
		"moe_grouped_down_fp8_wmma_f16",
	};
	for (size_t i = 0u; i < 6u; i++)
		CHECK_EQ_STR(loader.names[kSymFp8Wmma + i], kFp8Wmma[i]);

	/* A registry whose load failed or was reset holds no stale handle: nothing may launch */
	auto all_unloaded = [&](HipQuantRegistry &r) -> bool {
		cap.launches.clear();
		cap.sig = "";
		const WmmaMlxCase    &mv = kWmmaMlxCases[1];
		const HipWeight       gw = wmma_ggml_weight(GgmlType::F32, 256u, 64u, 0x1000u);
		const HipWeight       mw = wmma_mlx_weight(mv, 256u, 64u, 0x1000u);
		const HipWeight       fw = wmma_fp8_weight(PlaneLayout::OutputVec, PlaneDtype::F32, 1u, 1u, 0u, 256u, 64u, 0x1000u);
		const HipExpertWeight gg = wmma_ggml_expert(GgmlType::F32, 256u, 256u, 4u, 0x2000u);
		const HipExpertWeight mg = wmma_mlx_expert(mv, mv.s_dt, mv.b_dt, 256u, 256u, 4u, 0x2000u);
		const HipExpertWeight fg = wmma_fp8_expert(PlaneLayout::OutputVec, PlaneDtype::F32, 1u, 1u, 256u, 256u, 4u, 0x2000u);
		const Exl3Shape       ex = {4u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::BF16};
		const HipWeight       ew = exl3_test_weight(ex, 256u, 64u, 0x1000u);
		const HipExpertWeight eg = exl3_test_expert(ex, 256u, 256u, 4u, 0x2000u);
		bool ok = true;
		for (uint32_t n : {1u, 64u}) {
			ok = ok && r.launch_matmul(lc, x_ptr, n, gw, nullptr, y_ptr) < 0;
			ok = ok && r.launch_matmul(lc, x_ptr, n, mw, nullptr, y_ptr) < 0;
			ok = ok && r.launch_matmul(lc, x_ptr, n, fw, nullptr, y_ptr) < 0;
			ok = ok && r.launch_matmul(lc, x_ptr, n, ew, nullptr, y_ptr) < 0;
		}
		for (const HipExpertWeight *e : {&gg, &mg, &fg, &eg}) {
			ok = ok && r.launch_moe_grouped_gate_up(lc, wmma_ptr(0x5000u), *e, *e, false, wmma_ptr(0x6000u),
								wmma_ptr(0x7000u), wmma_ptr(0x8000u), 4u, 256u, 256u) < 0;
			ok = ok && r.launch_moe_grouped_down(lc, wmma_ptr(0x8000u), *e, wmma_ptr(0x6000u),
							     wmma_ptr(0x7000u), wmma_ptr(0x9000u), 4u, 256u, 256u) < 0;
		}
		/* The per-layer veto needs loaded kernels too: an unloaded registry accepts no layer */
		ok = ok && !r.supports_grouped_moe_layer(gg, gg, false, gg) &&
		     !r.supports_grouped_moe_layer(mg, mg, false, mg) &&
		     !r.supports_grouped_moe_layer(fg, fg, false, fg) &&
		     !r.supports_grouped_moe_layer(eg, eg, false, eg);
		return ok && cap.launches.empty();
	};

	/* 2. A load failure at ANY of the 102 *_wmma / grouped symbols, 52 SiTU symbols, 15 decode-opt symbols, or 3 block-matmul symbols rolls the whole registry back */
	size_t n_wmma_slots       = 0u;
	size_t n_situ_slots       = 0u;
	size_t n_decode_opt_slots = 0u;
	size_t n_block_slots      = 0u;
	for (size_t slot = 0u; slot < kSymExl3; slot++) {
		const bool is_blocks     = slot == kSymMlx - 1u || slot == kSymFp8 - 1u || slot == kSymExl3 - 1u;
		const bool is_wmma       = !is_blocks && ((slot >= kSymGgmlWmma && slot < kSymGgmlSitu) ||
							  (slot >= kSymMlxWmma && slot < kSymMlxGateUp) || slot >= kSymFp8Wmma);
		const bool is_situ       = !is_blocks && (slot >= kSymGgmlSitu && slot < kSymGgmlDecodeOpt);
		const bool is_decode_opt = !is_blocks && ((slot >= kSymGgmlDecodeOpt && slot < kSymMlx) ||
							  (slot >= kSymMlxGateUp && slot < kSymFp8));
		if (!is_wmma && !is_situ && !is_decode_opt && !is_blocks)
			continue;
		if (is_blocks)
			n_block_slots++;
		else if (is_wmma)
			n_wmma_slots++;
		else if (is_situ)
			n_situ_slots++;
		else
			n_decode_opt_slots++;
		HipQuantRegistry r;
		MockLoader       fl;
		fl.fail_at = static_cast<int>(slot);
		CHECK(r.load_functions(&fl, mock_get_fn) == -ENOENT);
		CHECK(fl.names.size() == slot);
		CHECK(all_unloaded(r));
	}
	CHECK(n_wmma_slots == 102u);
	CHECK(n_situ_slots == 52u);
	CHECK(n_decode_opt_slots == 15u);
	CHECK(n_block_slots == 3u);
	/* reset() drops every handle and a reload restores them */
	reg.reset();
	CHECK(all_unloaded(reg));
	loader.names.clear();
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);

	/* 3. GGML dense routing: n_tokens < 8 stays scalar, n_tokens >= 8 takes the 64x64 WMMA kernel; F32 weights
	 *    (e.g. the MoE router) always keep the exact FP32 scalar kernel */
	{
		const uint32_t K = 256u, R = 130u;
		cap.sig = kSigGgmlDense;
		for (const WmmaGgmlCase &c : kWmmaGgmlCases) {
			const HipWeight   w           = wmma_ggml_weight(c.type, K, R, 0x1000u);
			const uint64_t    rb          = w.row_bytes[0];
			const std::string scalar_name = std::string("matmul_") + c.tag;
			for (uint32_t n : {1u, 7u, 8u, 64u, 65u}) {
				const bool wmma = n >= kWmmaMinTokens && c.type != GgmlType::F32;
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, n, w, wmma_ptr(0xB000u), y_ptr) == 0);
				CHECK(wmma_expect_launch(cap, wmma ? scalar_name + "_wmma" : scalar_name,
							 wmma ? (R + 63u) / 64u : (R + 3u) / 4u,
							 wmma ? (n + 63u) / 64u : (n + 7u) / 8u, 128u,
							 {0xA000u, 0x1000u, 0xB000u, 0xC000u, n, K, R, rb, 1u}));
			}

			/* Scalar pins the GEMV kernels at n = 64; Wmma forces the tiles at n = 8; Mpp (Metal 4 only) is
			 * rejected for matrix-core shapes yet never blocks decode shapes */
			cap.launches.clear();
			CHECK(reg.launch_matmul(with_path(MatmulPath::Scalar), x_ptr, 64u, w, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, scalar_name, (R + 3u) / 4u, 8u, 128u,
						 {0xA000u, 0x1000u, dummy_p, 0xC000u, 64u, K, R, rb, 0u}));
			cap.launches.clear();
			const bool f32 = (c.type == GgmlType::F32);
			CHECK(reg.launch_matmul(with_path(MatmulPath::Wmma), x_ptr, 8u, w, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, f32 ? scalar_name : scalar_name + "_wmma",
						 f32 ? (R + 3u) / 4u : (R + 63u) / 64u, 1u, 128u,
						 {0xA000u, 0x1000u, dummy_p, 0xC000u, 8u, K, R, rb, 0u}));
			cap.launches.clear();
			CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 64u, w, nullptr, y_ptr) == -ENOTSUP);
			CHECK(cap.launches.empty());
			CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 7u, w, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, scalar_name, (R + 3u) / 4u, 1u, 128u,
						 {0xA000u, 0x1000u, dummy_p, 0xC000u, 7u, K, R, rb, 0u}));
		}
	}

	/* 4. MLX dense routing for all 18 (bits, group_size) pairs */
	{
		const uint32_t K = 256u, R = 130u;
		cap.sig = kSigMlxDense;
		for (const WmmaMlxCase &base : kWmmaMlxCases) {
			for (const uint32_t gs : {32u, 64u, 128u}) {
				WmmaMlxCase v = base;
				v.gs = gs;
				const HipWeight   w           = wmma_mlx_weight(v, K, R, 0x1000u);
				const std::string scalar_name = std::string("matmul_") + v.tag;
				const uint64_t    sdt         = static_cast<uint32_t>(v.s_dt);
				const uint64_t    bdt         = static_cast<uint32_t>(v.b_dt);
				for (uint32_t n : {1u, 7u, 8u, 64u}) {
					const bool wmma = n >= kWmmaMinTokens;
					cap.launches.clear();
					CHECK(reg.launch_matmul(lc, x_ptr, n, w, wmma_ptr(0xB000u), y_ptr) == 0);
					CHECK(wmma_expect_launch(cap, wmma ? scalar_name + "_wmma" : scalar_name,
								 wmma ? (R + 63u) / 64u : (R + 3u) / 4u,
								 wmma ? (n + 63u) / 64u : (n + 7u) / 8u, 128u,
								 {0xA000u, 0x1000u, 0x1100u, 0x1200u, 0xB000u, 0xC000u, n, K, R, gs,
								  sdt, bdt, w.row_bytes[0], w.row_bytes[1], w.row_bytes[2], 1u}));
				}
				cap.launches.clear();
				CHECK(reg.launch_matmul(with_path(MatmulPath::Scalar), x_ptr, 64u, w, nullptr, y_ptr) == 0);
				CHECK(wmma_expect_launch(cap, scalar_name, (R + 3u) / 4u, 8u, 128u,
							 {0xA000u, 0x1000u, 0x1100u, 0x1200u, dummy_p, 0xC000u, 64u, K, R, gs,
							  sdt, bdt, w.row_bytes[0], w.row_bytes[1], w.row_bytes[2], 0u}));
				cap.launches.clear();
				CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 64u, w, nullptr, y_ptr) == -ENOTSUP);
				CHECK(cap.launches.empty());
			}
		}
	}

	/* 5. FP8 dense routing: GEMV / GEMM below 8 tokens, native FP8 x FP8 or the f16 fallback above */
	{
		const uint32_t   K = 256u, R = 130u;
		const PlaneDtype s_dt = PlaneDtype::F32;
		struct Fp8Case {
			PlaneLayout layout;
			uint32_t    tile_r, tile_k, phase;
			bool        native;
		};
		static const Fp8Case kCases[] = {
			{PlaneLayout::Tiled2D,   128u, 128u,  0u, true },  /* aligned [128, 128] scale tiles */
			{PlaneLayout::Tiled2D,   128u, 128u, 13u, true },  /* tile_row_phase is resolved per row */
			{PlaneLayout::Tiled2D,    64u,  64u, 16u, true },
			{PlaneLayout::Tiled2D,    64u,  64u, 32u, true },
			{PlaneLayout::Tiled2D,    16u,  16u,  0u, true },
			{PlaneLayout::Tiled2D,    24u,  64u,  0u, true },  /* tile_r need not be a multiple of 16 */
			{PlaneLayout::Tiled2D,    64u,  40u,  0u, false},  /* tile_k not a multiple of 16 */
			{PlaneLayout::OutputVec,   1u,   1u,  0u, true },
			{PlaneLayout::InputVec,    1u,   1u,  0u, true },
		};
		cap.sig = kSigFp8Dense;
		for (const Fp8Case &c : kCases) {
			const HipWeight    w = wmma_fp8_weight(c.layout, s_dt, c.tile_r, c.tile_k, c.phase, K, R, 0x1000u);
			const WmmaFp8Meta  m = wmma_fp8_meta(c.layout, c.tile_r, c.tile_k, K);
			auto args = [&](uint32_t n, bool bias) -> std::vector<uint64_t> {
				return {0xA000u, 0x1000u, 0x1100u, bias ? 0xB000u : dummy_p, 0xC000u, n, K, R,
					static_cast<uint32_t>(s_dt), m.layout, w.row_bytes[0], m.tile_r, m.tile_k,
					m.row_elems, static_cast<uint32_t>(w.tile_row_phase[1]), bias ? 1u : 0u};
			};
			const std::string wmma_name = c.native ? "matmul_fp8_wmma_fp8" : "matmul_fp8_wmma_f16";
			for (uint32_t n : {8u, 64u}) {
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, n, w, wmma_ptr(0xB000u), y_ptr) == 0);
				CHECK(wmma_expect_launch(cap, wmma_name, (R + 63u) / 64u, (n + 63u) / 64u, 128u, args(n, true)));
			}
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, x_ptr, 1u, w, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_fp8_gemv", (R + 3u) / 4u, 1u, 128u, args(1u, false)));
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, x_ptr, 7u, w, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_fp8_gemm", (R + 3u) / 4u, 2u, 128u, args(7u, false)));
			cap.launches.clear();
			CHECK(reg.launch_matmul(with_path(MatmulPath::Scalar), x_ptr, 64u, w, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_fp8_gemm", (R + 3u) / 4u, 16u, 128u, args(64u, false)));
			cap.launches.clear();
			CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 64u, w, nullptr, y_ptr) == -ENOTSUP);
			CHECK(cap.launches.empty());
		}

		/* PlaneDtype::E8M0 Tiled2D(1, 32): GEMV at n=1 and native matmul_fp8_wmma_fp8 at n>=8 */
		{
			const HipWeight w = wmma_fp8_weight(PlaneLayout::Tiled2D, PlaneDtype::E8M0,
			                                    1u, 32u, 0u, K, R, 0x1000u);
			const WmmaFp8Meta m = wmma_fp8_meta(PlaneLayout::Tiled2D, 1u, 32u, K);
			auto args = [&](uint32_t n) -> std::vector<uint64_t> {
				return {0xA000u,
				        0x1000u,
				        0x1100u,
				        dummy_p,
				        0xC000u,
				        n,
				        K,
				        R,
				        static_cast<uint32_t>(PlaneDtype::E8M0),
				        m.layout,
				        w.row_bytes[0],
				        m.tile_r,
				        m.tile_k,
				        m.row_elems,
				        0u,
				        0u};
			};
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, x_ptr, 1u, w, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_fp8_gemv", (R + 3u) / 4u, 1u, 128u,
			                         args(1u)));
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, x_ptr, 16u, w, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_fp8_wmma_fp8", (R + 63u) / 64u, 1u,
			                         128u, args(16u)));
		}
	}

	/* 6. GGML token-grouped MoE: 17 types x (gate/up + down), fused gate+up, guards */
	{
		const uint32_t d_model = 256u, d_ff = 256u, max_tiles = 7u;
		void *const sorted_x = wmma_ptr(0x5000u), *const tile_map = wmma_ptr(0x6000u);
		void *const tile_cnt = wmma_ptr(0x7000u), *const act = wmma_ptr(0x8000u), *const out = wmma_ptr(0x9000u);
		for (const WmmaGgmlCase &c : kWmmaGgmlCases) {
			const HipExpertWeight g = wmma_ggml_expert(c.type, d_model, d_ff, 4u, 0x2000u);
			const HipExpertWeight u = wmma_ggml_expert(c.type, d_model, d_ff, 4u, 0x3000u);
			const HipExpertWeight d = wmma_ggml_expert(c.type, d_ff, d_model, 4u, 0x4000u);
			cap.sig = kSigGgmlGateUp;
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt, act,
							     max_tiles, d_model, d_ff) == 0);
			CHECK(wmma_expect_launch(cap, std::string("moe_grouped_gate_up_swiglu_") + c.tag + "_wmma",
						 (d_ff + 63u) / 64u, max_tiles, 128u,
						 {0x5000u, 0x2000u, 0x3000u, 0x6000u, 0x7000u, 0x8000u, d_model, d_ff,
						  g.row_bytes[0], u.row_bytes[0], g.expert_stride[0], u.expert_stride[0], 0u}));
			cap.sig = kSigGgmlDown;
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out, max_tiles, d_ff, d_model) == 0);
			CHECK(wmma_expect_launch(cap, std::string("moe_grouped_down_") + c.tag + "_wmma",
						 (d_model + 63u) / 64u, max_tiles, 128u,
						 {0x8000u, 0x4000u, 0x6000u, 0x7000u, 0x9000u, d_ff, d_model,
						  d.row_bytes[0], d.expert_stride[0]}));
		}

		/* d_ff = 130 (not a multiple of 64) on F32, split and fused (up half starts at row d_ff) */
		const HipExpertWeight g  = wmma_ggml_expert(GgmlType::F32, d_model, 130u, 4u, 0x2000u);
		const HipExpertWeight u  = wmma_ggml_expert(GgmlType::F32, d_model, 130u, 4u, 0x3000u);
		const HipExpertWeight gf = wmma_ggml_expert(GgmlType::F32, d_model, 260u, 4u, 0x2000u);
		cap.sig = kSigGgmlGateUp;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, gf, gf, true, tile_map, tile_cnt, act,
						     max_tiles, d_model, 130u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_f32_wmma", 3u, max_tiles, 128u,
					 {0x5000u, 0x2000u, 0x2000u, 0x6000u, 0x7000u, 0x8000u, d_model, 130u,
					  gf.row_bytes[0], gf.row_bytes[0], gf.expert_stride[0], gf.expert_stride[0],
					  130ull * gf.row_bytes[0]}));

		/* Guards: zero tiles is a no-op, null buffers, Scalar / Mpp request, mixed or cross-format weights */
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt, act, 0u, d_model, 130u) == 0);
		CHECK(reg.launch_moe_grouped_down(lc, act, g, tile_map, tile_cnt, out, 0u, 130u, d_model) == 0);
		CHECK(cap.launches.empty());
		CHECK(reg.launch_moe_grouped_gate_up(lc, nullptr, g, u, false, tile_map, tile_cnt, act, 2u, d_model, 130u) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, nullptr, tile_cnt, act, 2u, d_model, 130u) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, nullptr, act, 2u, d_model, 130u) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt, nullptr, 2u, d_model, 130u) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, nullptr, g, tile_map, tile_cnt, out, 2u, 130u, d_model) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, g, nullptr, tile_cnt, out, 2u, 130u, d_model) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, g, tile_map, nullptr, out, 2u, 130u, d_model) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, g, tile_map, tile_cnt, nullptr, 2u, 130u, d_model) == -EINVAL);
		for (MatmulPath p : {MatmulPath::Scalar, MatmulPath::Mpp}) {
			CHECK(reg.launch_moe_grouped_gate_up(with_path(p), sorted_x, g, u, false, tile_map, tile_cnt, act,
							     2u, d_model, 130u) == -ENOTSUP);
			CHECK(reg.launch_moe_grouped_down(with_path(p), act, g, tile_map, tile_cnt, out, 2u, 130u, d_model) == -ENOTSUP);
		}
		const HipExpertWeight u16 = wmma_ggml_expert(GgmlType::F16, d_model, 130u, 4u, 0x3000u);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u16, false, tile_map, tile_cnt, act, 2u, d_model, 130u) == -ENOTSUP);
		const WmmaMlxCase &mv = kWmmaMlxCases[1];
		const HipExpertWeight mu = wmma_mlx_expert(mv, mv.s_dt, mv.b_dt, 256u, 130u, 4u, 0x3000u);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, mu, false, tile_map, tile_cnt, act, 2u, d_model, 130u) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	/* 7. MLX token-grouped MoE: all 18 (bits, group_size) pairs + mixed gs + mismatched bits veto */
	{
		const uint32_t d_model = 256u, d_ff = 256u, max_tiles = 5u;
		void *const sorted_x = wmma_ptr(0x5000u), *const tile_map = wmma_ptr(0x6000u);
		void *const tile_cnt = wmma_ptr(0x7000u), *const act = wmma_ptr(0x8000u), *const out = wmma_ptr(0x9000u);
		for (const WmmaMlxCase &base : kWmmaMlxCases) {
			for (const uint32_t gs : {32u, 64u, 128u}) {
				WmmaMlxCase v = base;
				v.gs = gs;
				const HipExpertWeight g = wmma_mlx_expert(v, v.s_dt, v.b_dt, d_model, d_ff, 4u, 0x2000u);
				const HipExpertWeight u = wmma_mlx_expert(v, v.b_dt, v.s_dt, d_model, d_ff, 4u, 0x3000u);
				const HipExpertWeight d = wmma_mlx_expert(v, v.s_dt, v.b_dt, d_ff, d_model, 4u, 0x4000u);
				cap.sig = kSigMlxGateUp;
				cap.launches.clear();
				CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt, act,
								     max_tiles, d_model, d_ff) == 0);
				CHECK(wmma_expect_launch(cap, std::string("moe_grouped_gate_up_swiglu_") + v.tag + "_wmma",
							 (d_ff + 63u) / 64u, max_tiles, 128u,
							 {0x5000u, 0x2000u, 0x2100u, 0x2200u, 0x3000u, 0x3100u, 0x3200u,
							  0x6000u, 0x7000u, 0x8000u, d_model, d_ff, gs, gs,
							  static_cast<uint32_t>(v.s_dt), static_cast<uint32_t>(v.b_dt),
							  static_cast<uint32_t>(v.b_dt), static_cast<uint32_t>(v.s_dt),
							  g.row_bytes[0], g.row_bytes[1], g.row_bytes[2],
							  u.row_bytes[0], u.row_bytes[1], u.row_bytes[2],
							  g.expert_stride[0], g.expert_stride[1], g.expert_stride[2],
							  u.expert_stride[0], u.expert_stride[1], u.expert_stride[2], 0u}));
				cap.sig = kSigMlxDown;
				cap.launches.clear();
				CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out, max_tiles, d_ff, d_model) == 0);
				CHECK(wmma_expect_launch(cap, std::string("moe_grouped_down_") + v.tag + "_wmma",
							 (d_model + 63u) / 64u, max_tiles, 128u,
							 {0x8000u, 0x4000u, 0x4100u, 0x4200u, 0x6000u, 0x7000u, 0x9000u, d_ff, d_model,
							  gs, static_cast<uint32_t>(v.s_dt), static_cast<uint32_t>(v.b_dt),
							  d.row_bytes[0], d.row_bytes[1], d.row_bytes[2],
							  d.expert_stride[0], d.expert_stride[1], d.expert_stride[2]}));
			}
		}

		/* Fused gate+up: one tensor of 2 * d_ff rows, up half at row d_ff */
		const WmmaMlxCase    &v  = kWmmaMlxCases[5]; /* q8, gs=128 */
		const HipExpertWeight gf = wmma_mlx_expert(v, v.s_dt, v.b_dt, d_model, 2u * d_ff, 4u, 0x2000u);
		cap.sig = kSigMlxGateUp;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, gf, gf, true, tile_map, tile_cnt, act,
						     max_tiles, d_model, d_ff) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_mlx_q8_wmma", (d_ff + 63u) / 64u, max_tiles, 128u,
					 {0x5000u, 0x2000u, 0x2100u, 0x2200u, 0x2000u, 0x2100u, 0x2200u,
					  0x6000u, 0x7000u, 0x8000u, d_model, d_ff, v.gs, v.gs,
					  static_cast<uint32_t>(v.s_dt), static_cast<uint32_t>(v.b_dt),
					  static_cast<uint32_t>(v.s_dt), static_cast<uint32_t>(v.b_dt),
					  gf.row_bytes[0], gf.row_bytes[1], gf.row_bytes[2],
					  gf.row_bytes[0], gf.row_bytes[1], gf.row_bytes[2],
					  gf.expert_stride[0], gf.expert_stride[1], gf.expert_stride[2],
					  gf.expert_stride[0], gf.expert_stride[1], gf.expert_stride[2],
					  static_cast<uint64_t>(d_ff)}));

		/* Same bits with differing group_size IS supported on grouped MoE */
		WmmaMlxCase v3_32  = kWmmaMlxCases[1]; v3_32.gs = 32u;
		WmmaMlxCase v3_128 = kWmmaMlxCases[1]; v3_128.gs = 128u;
		const HipExpertWeight g3_32  = wmma_mlx_expert(v3_32, v3_32.s_dt, v3_32.b_dt, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u3_128 = wmma_mlx_expert(v3_128, v3_128.b_dt, v3_128.s_dt, d_model, d_ff, 4u, 0x3000u);
		cap.sig = kSigMlxGateUp;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g3_32, u3_128, false, tile_map, tile_cnt, act,
						     max_tiles, d_model, d_ff) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_mlx_q3_wmma", (d_ff + 63u) / 64u, max_tiles, 128u,
					 {0x5000u, 0x2000u, 0x2100u, 0x2200u, 0x3000u, 0x3100u, 0x3200u,
					  0x6000u, 0x7000u, 0x8000u, d_model, d_ff, 32u, 128u,
					  static_cast<uint32_t>(v3_32.s_dt), static_cast<uint32_t>(v3_32.b_dt),
					  static_cast<uint32_t>(v3_128.b_dt), static_cast<uint32_t>(v3_128.s_dt),
					  g3_32.row_bytes[0], g3_32.row_bytes[1], g3_32.row_bytes[2],
					  u3_128.row_bytes[0], u3_128.row_bytes[1], u3_128.row_bytes[2],
					  g3_32.expert_stride[0], g3_32.expert_stride[1], g3_32.expert_stride[2],
					  u3_128.expert_stride[0], u3_128.expert_stride[1], u3_128.expert_stride[2], 0u}));

		/* Differing bits gate / up have no grouped kernel (the backend falls back to per-token MoE) */
		const HipExpertWeight mg = wmma_mlx_expert(kWmmaMlxCases[1], kWmmaMlxCases[1].s_dt, kWmmaMlxCases[1].b_dt, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight mu = wmma_mlx_expert(kWmmaMlxCases[5], kWmmaMlxCases[5].s_dt, kWmmaMlxCases[5].b_dt, d_model, d_ff, 4u, 0x3000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, mg, mu, false, tile_map, tile_cnt, act,
						     max_tiles, d_model, d_ff) == -ENOTSUP);
		CHECK(reg.launch_moe_grouped_gate_up(with_path(MatmulPath::Scalar), sorted_x, mg, mg, false, tile_map,
						     tile_cnt, act, max_tiles, d_model, d_ff) == -ENOTSUP);
		CHECK(reg.launch_moe_grouped_down(with_path(MatmulPath::Mpp), act, mg, tile_map, tile_cnt, out,
						  max_tiles, d_ff, d_model) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	/* 8. FP8 token-grouped MoE: native FP8 x FP8 vs f16 fallback selection (native needs tile_k % 16 == 0 on Tiled2D) */
	{
		const uint32_t K = 128u, max_tiles = 6u;
		void *const sorted_x = wmma_ptr(0x5000u), *const tile_map = wmma_ptr(0x6000u);
		void *const tile_cnt = wmma_ptr(0x7000u), *const act = wmma_ptr(0x8000u), *const out = wmma_ptr(0x9000u);

		/* gu(): gate / up pair -> launch name + ABI; native = every scale plane takes the FP8 x FP8 kernel */
		auto gu_launch_ok = [&](const HipExpertWeight &g, const HipExpertWeight &u, bool fused, uint32_t dff,
					bool native, uint32_t g_tr, uint32_t g_tk, PlaneLayout g_layout,
					uint32_t u_tr, uint32_t u_tk, PlaneLayout u_layout) -> bool {
			cap.sig = kSigFp8GateUp;
			cap.launches.clear();
			if (reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, fused, tile_map, tile_cnt, act, max_tiles, K, dff) != 0)
				return false;
			const WmmaFp8Meta gm = wmma_fp8_meta(g_layout, g_tr, g_tk, K);
			const WmmaFp8Meta um = wmma_fp8_meta(u_layout, u_tr, u_tk, K);
			const HipExpertWeight &ur = fused ? g : u;
			return wmma_expect_launch(
				cap, native ? "moe_grouped_gate_up_swiglu_fp8_wmma_fp8" : "moe_grouped_gate_up_swiglu_fp8_wmma_f16",
				(dff + 63u) / 64u, max_tiles, 128u,
				{0x5000u, reinterpret_cast<uintptr_t>(g.bufs[0]), reinterpret_cast<uintptr_t>(g.bufs[1]),
				 reinterpret_cast<uintptr_t>(ur.bufs[0]), reinterpret_cast<uintptr_t>(ur.bufs[1]),
				 0x6000u, 0x7000u, 0x8000u, K, dff, fused ? 1u : 0u,
				 static_cast<uint32_t>(g.plane_dtypes[1]), gm.layout, g.row_bytes[0], gm.tile_r, gm.tile_k, gm.row_elems,
				 static_cast<uint32_t>(ur.plane_dtypes[1]), um.layout, ur.row_bytes[0], um.tile_r, um.tile_k, um.row_elems,
				 g.expert_stride[0], g.expert_stride[1], ur.expert_stride[0], ur.expert_stride[1]});
		};

		/* split: Tiled2D F32 gate + OutputVec BF16 up -> native */
		{
			const uint32_t dff = 64u;
			const HipExpertWeight g = wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, K, dff, 4u, 0x2000u);
			const HipExpertWeight u = wmma_fp8_expert(PlaneLayout::OutputVec, PlaneDtype::BF16, 1u, 1u, K, dff, 4u, 0x3000u);
			CHECK(gu_launch_ok(g, u, false, dff, true, 64u, 64u, PlaneLayout::Tiled2D, 1u, 1u, PlaneLayout::OutputVec));
		}
		/* split: a gate scale tile_r that is not a multiple of 16 stays native (scales are resolved per row) */
		{
			const uint32_t dff = 64u;
			const HipExpertWeight g = wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32, 24u, 64u, K, dff, 4u, 0x2000u);
			const HipExpertWeight u = wmma_fp8_expert(PlaneLayout::InputVec, PlaneDtype::F16, 1u, 1u, K, dff, 4u, 0x3000u);
			CHECK(gu_launch_ok(g, u, false, dff, true, 24u, 64u, PlaneLayout::Tiled2D, 1u, 1u, PlaneLayout::InputVec));
		}
		/* split: a gate scale tile_k that is not a multiple of 16 -> f16 fallback */
		{
			const uint32_t dff = 64u;
			const HipExpertWeight g = wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 40u, K, dff, 4u, 0x2000u);
			const HipExpertWeight u = wmma_fp8_expert(PlaneLayout::InputVec, PlaneDtype::F16, 1u, 1u, K, dff, 4u, 0x3000u);
			CHECK(gu_launch_ok(g, u, false, dff, false, 64u, 40u, PlaneLayout::Tiled2D, 1u, 1u, PlaneLayout::InputVec));
		}
		/* split: only the up scale tile_k is misaligned -> f16 fallback for the pair */
		{
			const uint32_t dff = 64u;
			const HipExpertWeight g = wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, K, dff, 4u, 0x2000u);
			const HipExpertWeight u = wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 24u, K, dff, 4u, 0x3000u);
			CHECK(gu_launch_ok(g, u, false, dff, false, 64u, 64u, PlaneLayout::Tiled2D, 64u, 24u, PlaneLayout::Tiled2D));
		}
		/* fused, d_ff = 64: the up half starts at a 16-aligned row -> native */
		{
			const uint32_t dff = 64u;
			const HipExpertWeight gf = wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::BF16, 64u, 64u, K, 2u * dff, 4u, 0x2000u);
			CHECK(gu_launch_ok(gf, gf, true, dff, true, 64u, 64u, PlaneLayout::Tiled2D, 64u, 64u, PlaneLayout::Tiled2D));
		}
		/* fused, d_ff = 70: the up half starts at row 70, which is resolved per row -> still native */
		{
			const uint32_t dff = 70u;
			const HipExpertWeight gf = wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::BF16, 64u, 64u, K, 2u * dff, 4u, 0x2000u);
			CHECK(gu_launch_ok(gf, gf, true, dff, true, 64u, 64u, PlaneLayout::Tiled2D, 64u, 64u, PlaneLayout::Tiled2D));
		}
		/* fused with a shared InputVec scale -> native, even at d_ff = 70 */
		{
			const uint32_t dff = 70u;
			const HipExpertWeight gf = wmma_fp8_expert(PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, K, 2u * dff, 4u, 0x2000u);
			CHECK(gu_launch_ok(gf, gf, true, dff, true, 1u, 1u, PlaneLayout::InputVec, 1u, 1u, PlaneLayout::InputVec));
		}

		/* down: Tiled2D 64x64 and 24x64 -> native, tile_k = 40 -> f16, shared InputVec -> native */
		struct DownCase {
			PlaneLayout layout;
			PlaneDtype  s_dt;
			uint32_t    tile_r, tile_k;
			bool        native;
		};
		static const DownCase kDown[] = {
			{PlaneLayout::Tiled2D,   PlaneDtype::F16,  64u, 64u, true },
			{PlaneLayout::Tiled2D,   PlaneDtype::F16,  24u, 64u, true },
			{PlaneLayout::Tiled2D,   PlaneDtype::F16,  64u, 40u, false},
			{PlaneLayout::InputVec,  PlaneDtype::BF16,  1u,  1u, true },
			{PlaneLayout::OutputVec, PlaneDtype::F32,   1u,  1u, true },
		};
		const uint32_t dff = 64u;
		cap.sig = kSigFp8Down;
		for (const DownCase &c : kDown) {
			const HipExpertWeight d = wmma_fp8_expert(c.layout, c.s_dt, c.tile_r, c.tile_k, dff, K, 4u, 0x4000u);
			const WmmaFp8Meta     m = wmma_fp8_meta(c.layout, c.tile_r, c.tile_k, dff);
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out, max_tiles, dff, K) == 0);
			CHECK(wmma_expect_launch(cap, c.native ? "moe_grouped_down_fp8_wmma_fp8" : "moe_grouped_down_fp8_wmma_f16",
						 (K + 63u) / 64u, max_tiles, 128u,
						 {0x8000u, 0x4000u, 0x4100u, 0x6000u, 0x7000u, 0x9000u, dff, K,
						  static_cast<uint32_t>(c.s_dt), m.layout, d.row_bytes[0], m.tile_r, m.tile_k, m.row_elems,
						  d.expert_stride[0], d.expert_stride[1]}));
		}
		/* PlaneDtype::E8M0 Tiled2D(1, 32) grouped MoE -> native FP8 x FP8 WMMA */
		{
			const HipExpertWeight g_mx8 =
				wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::E8M0, 1u, 32u, K,
			                        dff, 4u, 0x2000u);
			const HipExpertWeight u_mx8 =
				wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::E8M0, 1u, 32u, K,
			                        dff, 4u, 0x3000u);
			const HipExpertWeight d_mx8 =
				wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::E8M0, 1u, 32u,
			                        dff, K, 4u, 0x4000u);
			CHECK(reg.supports_grouped_moe_layer(g_mx8, u_mx8, false, d_mx8));
			CHECK(gu_launch_ok(g_mx8, u_mx8, false, dff, true, 1u, 32u,
			                   PlaneLayout::Tiled2D, 1u, 32u, PlaneLayout::Tiled2D));
			const WmmaFp8Meta dm = wmma_fp8_meta(PlaneLayout::Tiled2D, 1u, 32u, dff);
			cap.sig = kSigFp8Down;
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(lc, act, d_mx8, tile_map, tile_cnt, out,
			                                  max_tiles, dff, K) == 0);
			CHECK(wmma_expect_launch(
				cap, "moe_grouped_down_fp8_wmma_fp8", (K + 63u) / 64u, max_tiles,
				128u,
				{0x8000u, 0x4000u, 0x4100u, 0x6000u, 0x7000u, 0x9000u, dff, K,
			         static_cast<uint32_t>(PlaneDtype::E8M0), dm.layout,
			         d_mx8.row_bytes[0], dm.tile_r, dm.tile_k, dm.row_elems,
			         d_mx8.expert_stride[0], d_mx8.expert_stride[1]}));
		}

		const HipExpertWeight d0 = wmma_fp8_expert(PlaneLayout::InputVec, PlaneDtype::BF16, 1u, 1u, dff, K, 4u, 0x4000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_down(with_path(MatmulPath::Scalar), act, d0, tile_map, tile_cnt, out, max_tiles, dff, K) == -ENOTSUP);
		CHECK(reg.launch_moe_grouped_down(with_path(MatmulPath::Mpp), act, d0, tile_map, tile_cnt, out, max_tiles, dff, K) == -ENOTSUP);
		CHECK(reg.launch_moe_grouped_down(lc, act, d0, tile_map, tile_cnt, nullptr, max_tiles, dff, K) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, d0, tile_map, tile_cnt, out, 0u, dff, K) == 0);
		CHECK(cap.launches.empty());
	}

	/* 8b. Per-layer grouped-MoE veto: exact gate / up / down compatibility, decided before any row is sorted */
	{
		const uint32_t d_model = 256u, d_ff = 128u;

		/* GGML: one pure type for gate / up (down may differ); fused tensors count as both halves */
		const HipExpertWeight gq4 = wmma_ggml_expert(GgmlType::Q4_0, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight uq4 = wmma_ggml_expert(GgmlType::Q4_0, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight dq4 = wmma_ggml_expert(GgmlType::Q4_0, d_ff, d_model, 4u, 0x4000u);
		const HipExpertWeight gf4 = wmma_ggml_expert(GgmlType::Q4_0, d_model, 2u * d_ff, 4u, 0x2000u);
		const HipExpertWeight uq5 = wmma_ggml_expert(GgmlType::Q5_0, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight df16 = wmma_ggml_expert(GgmlType::F16, d_ff, d_model, 4u, 0x4000u);
		CHECK(reg.supports_grouped_moe_layer(gq4, uq4, false, dq4));
		CHECK(reg.supports_grouped_moe_layer(gf4, gf4, true, dq4));
		CHECK(reg.supports_grouped_moe_layer(gq4, uq4, false, df16));
		CHECK(!reg.supports_grouped_moe_layer(gq4, uq5, false, dq4));
		const HipExpertWeight gf32 = wmma_ggml_expert(GgmlType::F32, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight uf16 = wmma_ggml_expert(GgmlType::F16, d_model, d_ff, 4u, 0x3000u);
		CHECK(!reg.supports_grouped_moe_layer(gf32, uf16, false, dq4));
		HipExpertWeight gunk = gq4;
		gunk.type = static_cast<GgmlType>(9u); /* Q8_1: no pure-type kernel */
		CHECK(!reg.supports_grouped_moe_layer(gunk, gunk, false, dq4));
		HipExpertWeight dnull = dq4;
		dnull.bufs[0] = nullptr;
		CHECK(!reg.supports_grouped_moe_layer(gq4, uq4, false, dnull));

		/* Cross-format gate / down, or gate / up, never group */
		const WmmaMlxCase    &mv  = kWmmaMlxCases[1];
		const HipExpertWeight mgu = wmma_mlx_expert(mv, mv.s_dt, mv.b_dt, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight mdn = wmma_mlx_expert(mv, mv.s_dt, mv.b_dt, d_ff, d_model, 4u, 0x4000u);
		CHECK(!reg.supports_grouped_moe_layer(gq4, uq4, false, mdn));
		CHECK(!reg.supports_grouped_moe_layer(gq4, mgu, false, dq4));

		/* MLX: gate / up share one bit width (possibly with differing group_size); down may use another variant */
		const HipExpertWeight mup = wmma_mlx_expert(mv, mv.b_dt, mv.s_dt, d_model, d_ff, 4u, 0x3000u);
		WmmaMlxCase mv_diff_gs = mv;
		mv_diff_gs.gs = (mv.gs == 32u) ? 64u : 32u;
		const HipExpertWeight mup_diff_gs = wmma_mlx_expert(mv_diff_gs, mv.b_dt, mv.s_dt, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight mgf = wmma_mlx_expert(mv, mv.s_dt, mv.b_dt, d_model, 2u * d_ff, 4u, 0x2000u);
		const WmmaMlxCase    &mv8 = kWmmaMlxCases[5];
		const HipExpertWeight mu8 = wmma_mlx_expert(mv8, mv8.s_dt, mv8.b_dt, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight md8 = wmma_mlx_expert(mv8, mv8.s_dt, mv8.b_dt, d_ff, d_model, 4u, 0x4000u);
		CHECK(reg.supports_grouped_moe_layer(mgu, mup, false, mdn));
		CHECK(reg.supports_grouped_moe_layer(mgu, mup_diff_gs, false, mdn));
		CHECK(reg.supports_grouped_moe_layer(mgf, mgf, true, mdn));
		CHECK(reg.supports_grouped_moe_layer(mgu, mup, false, md8));
		CHECK(!reg.supports_grouped_moe_layer(mgu, mu8, false, mdn));
		HipExpertWeight mdbad = mdn;
		mdbad.bufs[2] = nullptr;
		CHECK(!reg.supports_grouped_moe_layer(mgu, mup, false, mdbad));
		/* FP8: valid 2-plane bundles for the pair; scale tiles never veto (a misaligned tile_k uses the f16 kernel) */
		const HipExpertWeight fgu = wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight fup = wmma_fp8_expert(PlaneLayout::OutputVec, PlaneDtype::BF16, 1u, 1u, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight fdn = wmma_fp8_expert(PlaneLayout::InputVec, PlaneDtype::F16, 1u, 1u, d_ff, d_model, 4u, 0x4000u);
		const HipExpertWeight fgf = wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, d_model, 2u * d_ff, 4u, 0x2000u);
		const HipExpertWeight fgu40 = wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 40u, d_model, d_ff, 4u, 0x2000u);
		CHECK(reg.supports_grouped_moe_layer(fgu, fup, false, fdn));
		CHECK(reg.supports_grouped_moe_layer(fgf, fgf, true, fdn));
		CHECK(reg.supports_grouped_moe_layer(fgu40, fup, false, fdn));
		const HipExpertWeight fup_small = wmma_fp8_expert(PlaneLayout::OutputVec, PlaneDtype::BF16, 1u, 1u, d_model, d_ff / 2u, 4u, 0x3000u);
		CHECK(!reg.supports_grouped_moe_layer(fgu, fup_small, false, fdn));
		HipExpertWeight fbad = fdn;
		fbad.plane_dtypes[0] = PlaneDtype::F16; /* weights must be E4M3FN bytes */
		CHECK(!reg.supports_grouped_moe_layer(fgu, fup, false, fbad));
	}

	/* 9. Grouped-MoE capability is per format; a custom handler without grouped slots is rejected cleanly */
	{
		CHECK(reg.supports_grouped_moe(WeightFormat::GgmlBlock));
		CHECK(reg.supports_grouped_moe(WeightFormat::MlxAffine));
		CHECK(reg.supports_grouped_moe(WeightFormat::Fp8Block2D));
		CHECK(reg.supports_grouped_moe(WeightFormat::Exl3));
		CHECK(reg.supports_grouped_moe(WeightFormat::Fp4));
		CHECK(!reg.supports_grouped_moe(WeightFormat::Unknown));

		const auto kCustomFmt = static_cast<WeightFormat>(97u);
		HipQuantOps custom{};
		custom.format          = kCustomFmt;
		custom.name            = "no_grouped";
		custom.load_functions  = [](void *, void *, HipQuantGetFn, const HipQuantDeviceOps *) -> int { return 0; };
		custom.reset           = [](void *, const HipQuantDeviceOps *) {};
		custom.validate_bundle = [](const WeightBundle &, uint32_t, uint32_t, bool) -> int { return 0; };
		custom.launch_embed    = [](const void *, const HipQuantLaunchCtx &, const HipWeight &, void *, void *,
					    uint32_t, uint32_t, int32_t) -> int { return 0; };
		custom.launch_matmul   = [](const void *, const HipQuantLaunchCtx &, void *, uint32_t, const HipWeight &,
					    void *, void *) -> int { return 0; };
		custom.launch_moe_gate_up = [](const void *, const HipQuantLaunchCtx &, void *, const HipExpertWeight &,
					       const HipExpertWeight &, bool, void *, void *, uint32_t, uint32_t,
					       uint32_t, uint32_t, uint32_t, uint32_t) -> int { return 0; };
		custom.launch_moe_down = [](const void *, const HipQuantLaunchCtx &, void *, const HipExpertWeight &, void *,
					    void *, void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
					    uint32_t) -> int { return 0; };
		CHECK(reg.register_ops(custom, nullptr) == 0);
		CHECK(!reg.supports_grouped_moe(kCustomFmt));

		HipExpertWeight ce{};
		ce.format   = kCustomFmt;
		ce.n_planes = 1u;
		ce.bufs[0]  = wmma_ptr(0x2000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, wmma_ptr(0x5000u), ce, ce, false, wmma_ptr(0x6000u), wmma_ptr(0x7000u),
						     wmma_ptr(0x8000u), 4u, 64u, 64u) == -ENOTSUP);
		CHECK(reg.launch_moe_grouped_down(lc, wmma_ptr(0x8000u), ce, wmma_ptr(0x6000u), wmma_ptr(0x7000u),
						  wmma_ptr(0x9000u), 4u, 64u, 64u) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}
}

/*
 * K-quant / I-quant super-block formats (Q2_K, Q3_K, IQ3_XXS, IQ3_S, IQ4_XS) in the GGML HIP registry: whole
 * 256-element block validation, embedding rows under the upstream GGUF type id, per-token SwiGLU gate+up (split,
 * fused and every mixed-type pair through the generic kernel) and weighted down reduce, and -ENOTSUP / -EINVAL for
 * block types without a kernel. The matrix-core routing of these types is covered with the other GGML types by
 * test_hip_wmma_registry (kWmmaGgmlCases).
 */
struct SuperBlockCase {
	GgmlType    type;
	const char *tag;
	uint32_t    id;          /* upstream GGUF type id: what embed_lookup and moe_gate_up_swiglu_generic switch on */
	uint32_t    block_bytes; /* bytes of one 256-element super-block */
};
constexpr SuperBlockCase kSuperBlockCases[5] = {
	{GgmlType::Q2_K,    "q2_k",    10u, 84u},  {GgmlType::Q3_K,  "q3_k",  11u, 110u}, {GgmlType::IQ3_XXS, "iq3_xxs", 18u, 98u},
	{GgmlType::IQ3_S,   "iq3_s",   21u, 110u}, {GgmlType::IQ4_XS, "iq4_xs", 23u, 136u},
};

/* embed_lookup, moe_gate_up_swiglu_<ggml>, moe_gate_up_swiglu_generic and moe_down_weighted_reduce_<ggml> arguments */
constexpr const char *kSigGgmlEmbed    = "ppp" "uuuu" "u";
constexpr const char *kSigGgmlMoeGU    = "ppppp" "uuuuuuuu" "qqq";
constexpr const char *kSigGgmlMoeGUGen = "ppppp" "uuuuuuuuuu" "qqq";
constexpr const char *kSigGgmlMoeDown  = "ppppp" "uuuuuuu" "q";
static_assert(std::char_traits<char>::length(kSigGgmlEmbed) == 8u &&
	      std::char_traits<char>::length(kSigGgmlMoeGU) == 16u &&
	      std::char_traits<char>::length(kSigGgmlMoeGUGen) == 18u &&
	      std::char_traits<char>::length(kSigGgmlMoeDown) == 13u,
	      "kernel ABI signatures drifted from the embed_lookup / moe_* kernel parameter lists");

void test_hip_ggml_superblock_registry()
{
	struct MockLoader {
		std::vector<std::string> names;
	};
	auto mock_get_fn = [](void *ctx, const char *name, hipFunction_t &out) -> int {
		auto &ml = *static_cast<MockLoader *>(ctx);
		ml.names.emplace_back(name);
		out = reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(ml.names.size()));
		return 0;
	};

	WmmaCapture       cap;
	int               dummy   = 0;
	const uint64_t    dummy_p = reinterpret_cast<uintptr_t>(&dummy);
	HipQuantLaunchCtx lc{};
	lc.ctx           = &cap;
	lc.dummy_buf     = &dummy;
	lc.launch_kernel = wmma_capture_launch;

	HipQuantRegistry reg;
	MockLoader       loader;
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	cap.names = &loader.names;

	const uint32_t d_model = 512u, d_ff = 256u, n_tok = 5u, top_k = 2u, exp_start = 1u, exp_end = 3u;
	void *const    x_ptr = wmma_ptr(0x5000u), *const ids_ptr = wmma_ptr(0x6000u), *const act_ptr = wmma_ptr(0x8000u);
	void *const    wt_ptr = wmma_ptr(0x7000u), *const out_ptr = wmma_ptr(0x9000u);

	for (const SuperBlockCase &c : kSuperBlockCases) {
		const std::string tag = c.tag;
		const uint32_t    row_bytes = (d_model / 256u) * c.block_bytes;

		/* Bundle validation accepts whole 256-element super-blocks with a long-enough row only. */
		WeightBundle wb{};
		wb.format              = WeightFormat::GgmlBlock;
		wb.ggml_type           = c.type;
		wb.n_planes            = 1u;
		wb.planes[0].layout    = PlaneLayout::RowMajor;
		wb.planes[0].dtype     = PlaneDtype::RawBlock;
		wb.planes[0].row_bytes = row_bytes;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 8u, false), 0);
		CHECK_EQ(reg.validate_bundle(wb, d_model - 128u, 8u, false), -EINVAL);  /* 384: not a whole number of blocks */
		CHECK_EQ(reg.validate_bundle(wb, d_model + 256u, 8u, false), -EINVAL);  /* row_bytes too small for K */
		wb.planes[0].expert_stride = 8ull * row_bytes;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 8u, true), 0);
		wb.planes[0].expert_stride = 8ull * row_bytes - 1u;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 8u, true), -EINVAL);

		/* Embedding rows decode through embed_lookup with the upstream GGUF type id (decode id, then id buffer). */
		const HipWeight emb = wmma_ggml_weight(c.type, d_model, 70u, 0x1000u);
		CHECK_EQ(emb.row_bytes[0], row_bytes);
		cap.sig = kSigGgmlEmbed;
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb, nullptr, out_ptr, 1u, d_model, 7) == 0);
		CHECK(wmma_expect_launch(cap, "embed_lookup", 1u, 1u, 256u,
					 {0x1000u, dummy_p, 0x9000u, 1u, d_model, row_bytes, c.id, 7u}));
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb, ids_ptr, out_ptr, 4u, d_model, -1) == 0);
		CHECK(wmma_expect_launch(cap, "embed_lookup", 4u, 1u, 256u,
					 {0x1000u, 0x6000u, 0x9000u, 4u, d_model, row_bytes, c.id, 0xFFFFFFFFu}));

		/* Per-token SwiGLU gate+up: split gate / up tensors, then one fused [gate; up] tensor. */
		const HipExpertWeight g  = wmma_ggml_expert(c.type, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u  = wmma_ggml_expert(c.type, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight gf = wmma_ggml_expert(c.type, d_model, 2u * d_ff, 4u, 0x2000u);
		const HipExpertWeight dn = wmma_ggml_expert(c.type, d_ff, d_model, 4u, 0x4000u);
		cap.sig = kSigGgmlMoeGU;
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids_ptr, act_ptr, n_tok, d_model, d_ff, top_k, exp_start,
					     exp_end) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_" + tag, (d_ff + 3u) / 4u, n_tok * top_k, 128u,
					 {0x5000u, 0x2000u, 0x3000u, 0x6000u, 0x8000u, n_tok, d_model, d_ff, top_k, exp_start,
					  exp_end, g.row_bytes[0], u.row_bytes[0], g.expert_stride[0], u.expert_stride[0], 0u}));
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, gf, gf, true, ids_ptr, act_ptr, n_tok, d_model, d_ff, top_k, exp_start,
					     exp_end) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_" + tag, (d_ff + 3u) / 4u, n_tok * top_k, 128u,
					 {0x5000u, 0x2000u, 0x2000u, 0x6000u, 0x8000u, n_tok, d_model, d_ff, top_k, exp_start,
					  exp_end, gf.row_bytes[0], gf.row_bytes[0], gf.expert_stride[0], gf.expert_stride[0],
					  static_cast<uint64_t>(d_ff) * gf.row_bytes[0]}));

		/* Per-token weighted down reduce. */
		cap.sig = kSigGgmlMoeDown;
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, act_ptr, dn, ids_ptr, wt_ptr, out_ptr, n_tok, d_model, d_ff, top_k, exp_start,
					  exp_end) == 0);
		CHECK(wmma_expect_launch(cap, "moe_down_weighted_reduce_" + tag, (d_model + 3u) / 4u, n_tok, 128u,
					 {0x8000u, 0x4000u, 0x6000u, 0x7000u, 0x9000u, n_tok, d_model, d_ff, top_k, exp_start,
					  exp_end, dn.row_bytes[0], dn.expert_stride[0]}));
	}

	/* Mixed gate / up types run the generic kernel, which switches on the two upstream GGUF type ids. */
	cap.sig = kSigGgmlMoeGUGen;
	size_t n_pairs = 0u;
	for (const SuperBlockCase &a : kSuperBlockCases) {
		for (const SuperBlockCase &b : kSuperBlockCases) {
			if (a.id == b.id)
				continue;
			const HipExpertWeight g = wmma_ggml_expert(a.type, d_model, d_ff, 4u, 0x2000u);
			const HipExpertWeight u = wmma_ggml_expert(b.type, d_model, d_ff, 4u, 0x3000u);
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids_ptr, act_ptr, n_tok, d_model, d_ff, top_k,
						     exp_start, exp_end) == 0);
			CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_generic", (d_ff + 3u) / 4u, n_tok * top_k, 128u,
						 {0x5000u, 0x2000u, 0x3000u, 0x6000u, 0x8000u, n_tok, d_model, d_ff, top_k, exp_start,
						  exp_end, a.id, b.id, g.row_bytes[0], u.row_bytes[0], g.expert_stride[0],
						  u.expert_stride[0], 0u}));
			n_pairs++;
		}
	}
	CHECK_EQ(n_pairs, 20u);
	{
		/* A K-quant that predates these formats mixes with an I-quant through the same generic kernel. */
		const HipExpertWeight g = wmma_ggml_expert(GgmlType::Q4_K, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u = wmma_ggml_expert(GgmlType::IQ3_S, d_model, d_ff, 4u, 0x3000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids_ptr, act_ptr, n_tok, d_model, d_ff, top_k, exp_start,
					     exp_end) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_generic", (d_ff + 3u) / 4u, n_tok * top_k, 128u,
					 {0x5000u, 0x2000u, 0x3000u, 0x6000u, 0x8000u, n_tok, d_model, d_ff, top_k, exp_start,
					  exp_end, 12u, 21u, g.row_bytes[0], u.row_bytes[0], g.expert_stride[0], u.expert_stride[0],
					  0u}));
	}

	/* Block types without a kernel (here Q8_K, raw id 15) stay rejected on every entry point, never a wrong kernel. */
	{
		const GgmlType         q8k = static_cast<GgmlType>(15u);
		WeightBundle           wb{};
		wb.format              = WeightFormat::GgmlBlock;
		wb.ggml_type           = q8k;
		wb.n_planes            = 1u;
		wb.planes[0].layout    = PlaneLayout::RowMajor;
		wb.planes[0].dtype     = PlaneDtype::RawBlock;
		wb.planes[0].row_bytes = 292u;
		CHECK_EQ(reg.validate_bundle(wb, 256u, 8u, false), -ENOTSUP);
		HipWeight       w  = wmma_ggml_weight(GgmlType::Q2_K, d_model, 70u, 0x1000u);
		w.type             = q8k;
		HipExpertWeight e  = wmma_ggml_expert(GgmlType::Q2_K, d_model, d_ff, 4u, 0x2000u);
		e.type             = q8k;
		cap.launches.clear();
		CHECK_EQ(reg.launch_embed(lc, w, nullptr, out_ptr, 1u, d_model, 7), -EINVAL);
		CHECK_EQ(reg.launch_matmul(lc, x_ptr, 1u, w, nullptr, out_ptr), -EINVAL);
		CHECK_EQ(reg.launch_matmul(lc, x_ptr, 64u, w, nullptr, out_ptr), -EINVAL);
		CHECK_EQ(reg.launch_moe_gate_up(lc, x_ptr, e, e, false, ids_ptr, act_ptr, n_tok, d_model, d_ff, top_k, exp_start,
						exp_end), -ENOTSUP);
		CHECK_EQ(reg.launch_moe_down(lc, act_ptr, e, ids_ptr, wt_ptr, out_ptr, n_tok, d_model, d_ff, top_k, exp_start,
					     exp_end), -EINVAL);
		CHECK(cap.launches.empty());
	}
	std::printf("  [PASS] K-/I-quant super-block registry: bundle validation, embed ids, per-token MoE, mixed-type pairs\n");

	/* Verify the 9 new GGUF quant types + 2-plane kGgmlFlagHasGlobalScale across all HIP launchers. */
	{
		struct NewGgmlCase {
			GgmlType    type;
			const char *tag;
			uint32_t    id;
		};
		static const NewGgmlCase kNewCases[] = {
			{GgmlType::Q4_1,    "q4_1",    3u},
			{GgmlType::MXFP4,   "mxfp4",   39u},
			{GgmlType::IQ2_XXS, "iq2_xxs", 16u},
			{GgmlType::IQ2_XS,  "iq2_xs",  17u},
			{GgmlType::IQ1_S,   "iq1_s",   19u},
			{GgmlType::IQ2_S,   "iq2_s",   22u},
			{GgmlType::IQ1_M,   "iq1_m",   29u},
			{GgmlType::TQ1_0,   "tq1_0",   34u},
			{GgmlType::TQ2_0,   "tq2_0",   35u},
		};
		static constexpr const char *kSigEmbedGs   = "ppp" "uuuuu" "pu";
		static constexpr const char *kSigDenseGs   = "pppp" "uuuuu" "pu";
		static constexpr const char *kSigMoeGUGs   = "ppppp" "uuuuuuuu" "qqq" "puqpuq";
		static constexpr const char *kSigMoeDnGs   = "ppppp" "uuuuuuu" "q" "puq";
		static constexpr const char *kSigGrpGUGs   = "pppppp" "uuuu" "qqq" "puqpuq";
		static constexpr const char *kSigGrpDnGs   = "ppppp" "uuu" "q" "puq";
		static constexpr const char *kSigBlocksGs  = "ppp" "uuuuuuu" "ppp" "uu" "pu";

		auto make_scaled_w = [&](GgmlType t, uint64_t s_addr) {
			HipWeight w = wmma_ggml_weight(t, d_model, 70u, 0x1000u);
			w.n_planes          = 2u;
			w.format_flags      = kGgmlFlagHasGlobalScale;
			w.bufs[1]           = reinterpret_cast<void *>(s_addr);
			w.plane_dtypes[1]   = PlaneDtype::F32;
			w.plane_layouts[1]  = PlaneLayout::InputVec;
			w.row_bytes[1]      = 0u;
			w.tile_row_phase[1] = 0u;
			return w;
		};
		auto make_scaled_e = [&](GgmlType t, uint64_t base, uint64_t s_addr, uint64_t s_stride) {
			HipExpertWeight e = wmma_ggml_expert(t, d_model, d_ff, 4u, base);
			e.n_planes         = 2u;
			e.format_flags     = kGgmlFlagHasGlobalScale;
			e.bufs[1]          = reinterpret_cast<void *>(s_addr);
			e.plane_dtypes[1]  = PlaneDtype::F32;
			e.plane_layouts[1] = PlaneLayout::InputVec;
			e.row_bytes[1]     = 0u;
			e.expert_stride[1] = s_stride;
			return e;
		};

		/* Validate 2-plane bundle acceptance and malformed rejections. */
		WeightBundle wb{};
		wb.format                 = WeightFormat::GgmlBlock;
		wb.ggml_type              = GgmlType::MXFP4;
		wb.n_planes               = 2u;
		wb.format_flags           = kGgmlFlagHasGlobalScale;
		wb.materialized           = false;
		wb.planes[0].layout       = PlaneLayout::RowMajor;
		wb.planes[0].dtype        = PlaneDtype::RawBlock;
		wb.planes[0].row_bytes    = static_cast<uint32_t>(ggml_row_nbytes(GgmlType::MXFP4, d_model));
		wb.planes[1].layout       = PlaneLayout::InputVec;
		wb.planes[1].dtype        = PlaneDtype::F32;
		wb.planes[1].nbytes       = 4u;
		wb.planes[1].expert_stride = 0u;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, false), 0);
		wb.planes[1].nbytes        = 16u;
		wb.planes[1].expert_stride = 4u;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), 0);
		wb.format_flags = 0u; /* 2 planes without flag */
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), -EINVAL);
		wb.format_flags = kGgmlFlagHasGlobalScale | (1u << 5); /* unknown flag */
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), -EINVAL);
		wb.format_flags = kGgmlFlagHasGlobalScale;
		wb.planes[1].layout = PlaneLayout::RowMajor;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), -EINVAL);
		wb.planes[1].layout        = PlaneLayout::InputVec;
		wb.planes[1].expert_stride = 4u;
		wb.planes[0].nbytes        = static_cast<size_t>(wb.planes[0].row_bytes) * 70u * 4u;
		wb.planes[1].nbytes        = 8u; /* truncated for 4 experts */
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), -EINVAL);
		wb.planes[1].nbytes        = 16u;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), 0);
		wb.materialized            = true;
		wb.planes[1].data          = nullptr;
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), -EINVAL);
		const float ok_sc[4] = {1.0f, 0.5f, 2.0f, 0.25f};
		wb.planes[1].data    = reinterpret_cast<const uint8_t *>(ok_sc);
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), 0);
		const float nan_sc[4] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f, 0.25f};
		wb.planes[1].data     = reinterpret_cast<const uint8_t *>(nan_sc);
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), -EINVAL);
		const float inf_sc[4] = {1.0f, 0.5f, std::numeric_limits<float>::infinity(), 0.25f};
		wb.planes[1].data     = reinterpret_cast<const uint8_t *>(inf_sc);
		CHECK_EQ(reg.validate_bundle(wb, d_model, 70u, true), -EINVAL);

		void *tmap_ptr = reinterpret_cast<void *>(0xA000u);
		void *tcnt_ptr = reinterpret_cast<void *>(0xB000u);
		void *fl_ptr   = reinterpret_cast<void *>(0xC000u);

		for (const NewGgmlCase &c : kNewCases) {
			const std::string tag = c.tag;
			const HipWeight sw = make_scaled_w(c.type, 0xD100u);
			const HipExpertWeight sg = make_scaled_e(c.type, 0x2000u, 0xD200u, 4u);
			const HipExpertWeight su = make_scaled_e(c.type, 0x3000u, 0xD300u, 0u);
			const HipExpertWeight sd = make_scaled_e(c.type, 0x4000u, 0xD400u, 4u);

			/* Scaled embed_lookup */
			cap.sig = kSigEmbedGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_embed(lc, sw, nullptr, out_ptr, 1u, d_model, 5), 0);
			CHECK(wmma_expect_launch(cap, "embed_lookup", 1u, 1u, 256u,
						 {0x1000u, reinterpret_cast<uint64_t>(lc.dummy_buf), 0x9000u,
						  1u, d_model, sw.row_bytes[0], c.id, 5u, 0xD100u, 1u}));

			/* Scaled dense scalar + WMMA matmul */
			cap.sig = kSigDenseGs;
			cap.launches.clear();
			lc.matmul_path = MatmulPath::Scalar;
			CHECK_EQ(reg.launch_matmul(lc, x_ptr, 1u, sw, nullptr, out_ptr), 0);
			CHECK(wmma_expect_launch(cap, "matmul_" + tag, (70u + 3u) / 4u, 1u, 128u,
						 {0x5000u, 0x1000u, reinterpret_cast<uint64_t>(lc.dummy_buf), 0x9000u,
						  1u, d_model, 70u, sw.row_bytes[0], 0u, 0xD100u, 1u}));
			cap.launches.clear();
			lc.matmul_path = MatmulPath::Wmma;
			CHECK_EQ(reg.launch_matmul(lc, x_ptr, 64u, sw, nullptr, out_ptr), 0);
			CHECK(wmma_expect_launch(cap, "matmul_" + tag + "_wmma", 2u, 1u, 128u,
						 {0x5000u, 0x1000u, reinterpret_cast<uint64_t>(lc.dummy_buf), 0x9000u,
						  64u, d_model, 70u, sw.row_bytes[0], 0u, 0xD100u, 1u}));

			/* Scaled MoE decode gate+up and down */
			cap.sig = kSigMoeGUGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_moe_gate_up(lc, x_ptr, sg, su, false, ids_ptr, act_ptr, n_tok,
							d_model, d_ff, top_k, exp_start, exp_end), 0);
			CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_" + tag, (d_ff + 3u) / 4u, n_tok * top_k, 128u,
						 {0x5000u, 0x2000u, 0x3000u, 0x6000u, 0x8000u, n_tok, d_model, d_ff, top_k,
						  exp_start, exp_end, sg.row_bytes[0], su.row_bytes[0], sg.expert_stride[0],
						  su.expert_stride[0], 0u, 0xD200u, 1u, 4u, 0xD300u, 1u, 0u}));

			cap.sig = kSigMoeDnGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_moe_down(lc, act_ptr, sd, ids_ptr, wt_ptr, out_ptr, n_tok,
						     d_model, d_ff, top_k, exp_start, exp_end), 0);
			CHECK(wmma_expect_launch(cap, "moe_down_weighted_reduce_" + tag, (d_model + 3u) / 4u, n_tok, 128u,
						 {0x8000u, 0x4000u, 0x6000u, 0x7000u, 0x9000u, n_tok, d_model, d_ff, top_k,
						  exp_start, exp_end, sd.row_bytes[0], sd.expert_stride[0], 0xD400u, 1u, 4u}));

			/* Scaled grouped WMMA MoE gate+up and down */
			CHECK(reg.supports_grouped_moe_layer(sg, su, false, sd, 64u));
			cap.sig = kSigGrpGUGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_moe_grouped_gate_up(lc, x_ptr, sg, su, false, tmap_ptr, tcnt_ptr,
								act_ptr, 4u, d_model, d_ff, 64u), 0);
			CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_" + tag + "_wmma",
						 (d_ff + 63u) / 64u, 4u, 128u,
						 {0x5000u, 0x2000u, 0x3000u, 0xA000u, 0xB000u, 0x8000u, d_model, d_ff,
						  sg.row_bytes[0], su.row_bytes[0], sg.expert_stride[0], su.expert_stride[0],
						  0u, 0xD200u, 1u, 4u, 0xD300u, 1u, 0u}));

			cap.sig = kSigGrpDnGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_moe_grouped_down(lc, act_ptr, sd, tmap_ptr, tcnt_ptr,
							     out_ptr, 4u, d_ff, d_model, 64u), 0);
			CHECK(wmma_expect_launch(cap, "moe_grouped_down_" + tag + "_wmma",
						 (d_model + 63u) / 64u, 4u, 128u,
						 {0x8000u, 0x4000u, 0xA000u, 0xB000u, 0x9000u, d_ff, d_model,
						  sd.row_bytes[0], sd.expert_stride[0], 0xD400u, 1u, 4u}));

			/* Scaled HeadScreen matmul_ggml_blocks */
			cap.sig = kSigBlocksGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_matmul_blocks(lc, x_ptr, 1u, sw, out_ptr, 128u, 1u,
							  fl_ptr, nullptr, nullptr, 0u, false), 0);
			CHECK(wmma_expect_launch(cap, "matmul_ggml_blocks", 32u, 1u, 128u,
						 {0x5000u, 0x1000u, 0x9000u, 1u, d_model, 70u, c.id, sw.row_bytes[0],
						  128u, 1u, 0xC000u, reinterpret_cast<uint64_t>(lc.dummy_buf),
						  reinterpret_cast<uint64_t>(lc.dummy_buf), 0u, 0u, 0xD100u, 1u}));
		}
		/* Scaled SiTU (decode + grouped WMMA), mixed-type scaled generic MoE, and zero-expert guards */
		{
			static constexpr const char *kSigSituGs    = "ppppp" "uuuuuuu" "qquu" "puq";
			static constexpr const char *kSigGrpSituGs = "pppppp" "uuuu" "qquu" "puq";
			static constexpr const char *kSigGenGUGs   = "ppppp" "uuuuuuuuuu" "qqq" "puqpuq";
			auto f32_bits = [](float v) -> uint64_t {
				uint32_t u = 0u;
				std::memcpy(&u, &v, sizeof(u));
				return u;
			};
			void *es_ptr = reinterpret_cast<void *>(0xE100u);
			HipExpertWeight s_situ = wmma_ggml_expert(GgmlType::Q4_1, d_model, 2u * d_ff, 4u, 0x2200u);
			s_situ.n_planes         = 2u;
			s_situ.format_flags     = kGgmlFlagHasGlobalScale;
			s_situ.bufs[1]          = reinterpret_cast<void *>(0xD500u);
			s_situ.plane_dtypes[1]  = PlaneDtype::F32;
			s_situ.plane_layouts[1] = PlaneLayout::InputVec;
			s_situ.row_bytes[1]     = 0u;
			s_situ.expert_stride[1] = 4u;
			HipExpertWeight s_dn = make_scaled_e(GgmlType::Q4_1, 0x4400u, 0xD600u, 4u);
			CHECK(reg.supports_grouped_moe_situ_layer(s_situ, s_dn));

			cap.sig = kSigSituGs;
			cap.launches.clear();
			const uint64_t uoff_situ = static_cast<uint64_t>(d_ff) * static_cast<uint64_t>(s_situ.row_bytes[0]);
			CHECK_EQ(reg.launch_moe_gate_up_situ(lc, x_ptr, s_situ, ids_ptr, es_ptr, act_ptr, n_tok,
							     d_model, d_ff, top_k, exp_start, exp_end, 4.0f, 25.0f), 0);
			CHECK(wmma_expect_launch(cap, "moe_gate_up_situ_q4_1", (d_ff + 3u) / 4u, n_tok * top_k, 128u,
						 {0x5000u, 0x2200u, 0x6000u, 0xE100u, 0x8000u, n_tok, d_model, d_ff, top_k,
						  exp_start, exp_end, s_situ.row_bytes[0], s_situ.expert_stride[0], uoff_situ,
						  f32_bits(4.0f), f32_bits(25.0f), 0xD500u, 1u, 4u}));

			cap.sig = kSigGrpSituGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_moe_grouped_gate_up_situ(lc, x_ptr, s_situ, es_ptr, tmap_ptr, tcnt_ptr,
								     act_ptr, 4u, d_model, d_ff, exp_start, 4.0f, 25.0f), 0);
			CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_situ_q4_1_wmma", (d_ff + 63u) / 64u, 4u, 128u,
						 {0x5000u, 0x2200u, 0xE100u, 0xA000u, 0xB000u, 0x8000u, d_model, d_ff,
						  exp_start, s_situ.row_bytes[0], s_situ.expert_stride[0], uoff_situ,
						  f32_bits(4.0f), f32_bits(25.0f), 0xD500u, 1u, 4u}));

			/* Mixed-type generic MoE: scaled Q4_1 gate + unscaled MXFP4 up */
			HipExpertWeight g_sc = make_scaled_e(GgmlType::Q4_1, 0x2000u, 0xD200u, 4u);
			HipExpertWeight u_plain = wmma_ggml_expert(GgmlType::MXFP4, d_model, d_ff, 4u, 0x3000u);
			cap.sig = kSigGenGUGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_moe_gate_up(lc, x_ptr, g_sc, u_plain, false, ids_ptr, act_ptr, n_tok,
							d_model, d_ff, top_k, exp_start, exp_end), 0);
			CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_generic", (d_ff + 3u) / 4u, n_tok * top_k, 128u,
						 {0x5000u, 0x2000u, 0x3000u, 0x6000u, 0x8000u, n_tok, d_model, d_ff, top_k,
						  exp_start, exp_end, 3u, 39u, g_sc.row_bytes[0], u_plain.row_bytes[0],
						  g_sc.expert_stride[0], u_plain.expert_stride[0], 0u,
						  0xD200u, 1u, 4u, reinterpret_cast<uint64_t>(lc.dummy_buf), 0u, 0u}));

			/* Zero-expert slice (n_local == 0): valid descriptor, rejected by grouped launches, safe down zeroing */
			HipExpertWeight empty_e = g_sc;
			empty_e.n_local = 0u;
			empty_e.bufs[0] = nullptr;
			empty_e.bufs[1] = nullptr;
			CHECK(reg.supports_grouped_moe_layer(empty_e, empty_e, false, empty_e, 64u));
			CHECK_EQ(reg.launch_moe_grouped_gate_up(lc, x_ptr, empty_e, empty_e, false, tmap_ptr, tcnt_ptr,
								act_ptr, 4u, d_model, d_ff, 64u), -EINVAL);
			CHECK_EQ(reg.launch_moe_grouped_down(lc, act_ptr, empty_e, tmap_ptr, tcnt_ptr,
							     out_ptr, 4u, d_ff, d_model, 64u), -EINVAL);
			cap.sig = kSigMoeDnGs;
			cap.launches.clear();
			CHECK_EQ(reg.launch_moe_down(lc, act_ptr, empty_e, ids_ptr, wt_ptr, out_ptr, n_tok,
						     d_model, d_ff, top_k, 2u, 2u), 0);
			CHECK(wmma_expect_launch(cap, "moe_down_weighted_reduce_q4_1", (d_model + 3u) / 4u, n_tok, 128u,
						 {0x8000u, reinterpret_cast<uint64_t>(lc.dummy_buf), 0x6000u, 0x7000u,
						  0x9000u, n_tok, d_model, d_ff, top_k, 2u, 2u, empty_e.row_bytes[0],
						  empty_e.expert_stride[0], reinterpret_cast<uint64_t>(lc.dummy_buf), 1u, 4u}));
		}
		lc.matmul_path = MatmulPath::Auto;
		std::printf("  [PASS] 9 new GGML quant types + 2-plane global scale across embed/dense/MoE/grouped/HeadScreen\n");
	}
}

/*
 * Native 3-plane EXL3 on the HIP registry: symbol table + rollback, bundle validation, embedding
 * rejection, GEMV / WMMA routing and grid geometry, MoE decode and token-grouped WMMA dispatch,
 * the per-layer grouped veto and the direct handler rollback.
 */
void test_hip_exl3_registry()
{
	struct MockLoader {
		std::vector<std::string> names;
		int                      fail_at = -1;
	};
	auto mock_get_fn = [](void *ctx, const char *name, hipFunction_t &out) -> int {
		auto &ml = *static_cast<MockLoader *>(ctx);
		const int idx = static_cast<int>(ml.names.size());
		if (ml.fail_at == idx)
			return -ENOENT;
		ml.names.emplace_back(name);
		out = reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(idx + 1));
		return 0;
	};

	WmmaCapture       cap;
	int               dummy   = 0;
	const uint64_t    dummy_p = reinterpret_cast<uintptr_t>(&dummy);
	HipQuantLaunchCtx lc{};
	lc.ctx           = &cap;
	lc.dummy_buf     = &dummy;
	lc.launch_kernel = wmma_capture_launch;
	auto with_path = [&](MatmulPath p) {
		HipQuantLaunchCtx c = lc;
		c.matmul_path       = p;
		return c;
	};
	void *const x_ptr = wmma_ptr(0xA000u);
	void *const y_ptr = wmma_ptr(0xC000u);

	/* 1. Built-in registration; the 42 EXL3 symbols follow the GGML / MLX / FP8 ones */
	HipQuantRegistry reg;
	CHECK(reg.find(WeightFormat::Exl3) != nullptr);
	CHECK(std::strcmp(reg.find(WeightFormat::Exl3)->name, "exl3") == 0);
	CHECK(reg.supports_grouped_moe(WeightFormat::Exl3));
	MockLoader loader;
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);
	cap.names = &loader.names;
	static const char *const kExl3Symbols[56] = {
		"matmul_exl3_gemv",
		"matmul_exl3_wmma",
		"moe_gate_up_swiglu_exl3",
		"moe_down_weighted_reduce_exl3",
		"moe_grouped_gate_up_swiglu_exl3_wmma",
		"moe_grouped_down_exl3_wmma",
		"matmul_exl3_gemv_splitk",
		"matmul_exl3_splitk_reduce",
		"moe_gate_up_exl3_partial",
		"moe_gate_up_exl3_reduce_swiglu",
		"moe_down_exl3_partial",
		"moe_down_exl3_reduce",
		"matmul_exl3_gate_up_swiglu",
		"matmul_exl3_gate_up_splitk",
		"matmul_exl3_gate_up_reduce_swiglu",
		"moe_grouped_down_exl3_wmma_acc_i32",
		"matmul_exl3_gemv_h8_mcg",
		"matmul_exl3_gemv_splitk_h8_mcg",
		"matmul_exl3_wmma_h8_mcg",
		"moe_gate_up_swiglu_exl3_h8_mcg",
		"moe_gate_up_exl3_partial_h8_mcg",
		"moe_down_exl3_partial_h8_mcg",
		"matmul_exl3_gate_up_swiglu_h8_mcg",
		"matmul_exl3_gate_up_splitk_h8_mcg",
		"matmul_exl3_gemv_h6_mcg",
		"matmul_exl3_gemv_splitk_h6_mcg",
		"matmul_exl3_wmma_h6_mcg",
		"moe_gate_up_swiglu_exl3_h6_mcg",
		"moe_gate_up_exl3_partial_h6_mcg",
		"moe_down_exl3_partial_h6_mcg",
		"matmul_exl3_gate_up_swiglu_h6_mcg",
		"matmul_exl3_gate_up_splitk_h6_mcg",
		"matmul_exl3_gemv_h5_mul1",
		"matmul_exl3_gemv_splitk_h5_mul1",
		"matmul_exl3_wmma_h5_mul1",
		"moe_gate_up_swiglu_exl3_h5_mul1",
		"moe_gate_up_exl3_partial_h5_mul1",
		"moe_down_exl3_partial_h5_mul1",
		"matmul_exl3_gate_up_swiglu_h5_mul1",
		"matmul_exl3_gate_up_splitk_h5_mul1",
		"matmul_exl3_gemv_h4_mcg",
		"matmul_exl3_gemv_splitk_h4_mcg",
		"matmul_exl3_wmma_h4_mcg",
		"moe_gate_up_swiglu_exl3_h4_mcg",
		"moe_gate_up_exl3_partial_h4_mcg",
		"moe_down_exl3_partial_h4_mcg",
		"matmul_exl3_gate_up_swiglu_h4_mcg",
		"matmul_exl3_gate_up_splitk_h4_mcg",
		"matmul_exl3_gemv_h12_mcg",
		"matmul_exl3_gemv_splitk_h12_mcg",
		"matmul_exl3_wmma_h12_mcg",
		"moe_gate_up_swiglu_exl3_h12_mcg",
		"moe_gate_up_exl3_partial_h12_mcg",
		"moe_down_exl3_partial_h12_mcg",
		"matmul_exl3_gate_up_swiglu_h12_mcg",
		"matmul_exl3_gate_up_splitk_h12_mcg",
	};
	static const char *const kExl3A8Symbols[3] = {
		"matmul_exl3_wmma_a8",
		"moe_grouped_gate_up_swiglu_exl3_wmma_a8",
		"moe_grouped_down_exl3_wmma_a8",
	};
	for (size_t i = 0u; i < 56u; i++)
		CHECK_EQ_STR(loader.names[kSymExl3 + i], kExl3Symbols[i]);
	for (size_t i = 0u; i < 3u; i++)
		CHECK_EQ_STR(loader.names[kSymExl3A8 + i], kExl3A8Symbols[i]);
	{
		std::vector<std::string> sorted = loader.names;
		std::sort(sorted.begin(), sorted.end());
		CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
	}

	static const Exl3Shape kShapes[] = {
		{2u,  Exl3Codebook::Inst3, PlaneDtype::F16,  PlaneDtype::F16},
		{4u,  Exl3Codebook::Mcg,   PlaneDtype::BF16, PlaneDtype::F32},
		{6u,  Exl3Codebook::Mul1,  PlaneDtype::F32,  PlaneDtype::BF16},
		{8u,  Exl3Codebook::Inst3, PlaneDtype::F32,  PlaneDtype::F16},
		{16u, Exl3Codebook::Mcg,   PlaneDtype::F16,  PlaneDtype::F32},
		{3u,  Exl3Codebook::Mul1,  PlaneDtype::BF16, PlaneDtype::BF16}, /* 1.5 bpw */
		{5u,  Exl3Codebook::Mul1,  PlaneDtype::F16,  PlaneDtype::F16},  /* 2.5 bpw */
		{7u,  Exl3Codebook::Mul1,  PlaneDtype::F32,  PlaneDtype::F32},  /* 3.5 bpw */
	};

	/* 2. A load failure at ANY EXL3 symbol rolls the whole registry back; reset() drops the EXL3 handles too */
	const HipWeight       ew = exl3_test_weight(kShapes[1], 256u, 256u, 0x1000u);
	const HipExpertWeight eg = exl3_test_expert(kShapes[1], 256u, 256u, 4u, 0x2000u);
	auto exl3_unloaded = [&](HipQuantRegistry &r) -> bool {
		cap.launches.clear();
		cap.sig = "";
		bool ok = true;
		for (uint32_t n : {1u, 64u})
			ok = ok && r.launch_matmul(lc, x_ptr, n, ew, nullptr, y_ptr) < 0;
		ok = ok && r.launch_moe_gate_up(lc, x_ptr, eg, eg, false, wmma_ptr(0xD000u), wmma_ptr(0xE000u), 2u,
						256u, 256u, 2u, 0u, 4u) < 0;
		ok = ok && r.launch_moe_down(lc, wmma_ptr(0xE000u), eg, wmma_ptr(0xD000u), wmma_ptr(0xF000u),
					     wmma_ptr(0x9000u), 2u, 256u, 256u, 2u, 0u, 4u) < 0;
		ok = ok && r.launch_moe_grouped_gate_up(lc, wmma_ptr(0x5000u), eg, eg, false, wmma_ptr(0x6000u),
							wmma_ptr(0x7000u), wmma_ptr(0x8000u), 4u, 256u, 256u) < 0;
		ok = ok && r.launch_moe_grouped_down(lc, wmma_ptr(0x8000u), eg, wmma_ptr(0x6000u), wmma_ptr(0x7000u),
						     wmma_ptr(0x9000u), 4u, 256u, 256u) < 0;
		ok = ok && !r.supports_grouped_moe_layer(eg, eg, false, eg);
		return ok && cap.launches.empty();
	};
	for (size_t slot = kSymExl3; slot < kSymFp4; slot++) {
		HipQuantRegistry r;
		MockLoader       fl;
		fl.fail_at = static_cast<int>(slot);
		CHECK(r.load_functions(&fl, mock_get_fn) == -ENOENT);
		CHECK(fl.names.size() == slot);
		CHECK(exl3_unloaded(r));
		const HipWeight gw = wmma_ggml_weight(GgmlType::F32, 256u, 64u, 0x1000u);
		CHECK(r.launch_matmul(lc, x_ptr, 1u, gw, nullptr, y_ptr) < 0); /* GGML handles loaded before EXL3 are gone */
	}
	reg.reset();
	CHECK(exl3_unloaded(reg));
	loader.names.clear();
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);

	/* 3. validate_bundle: every valid codebook x width pair, padded N_pad > R, every float dtype pairing */
	{
		const PlaneDtype dts[3] = {PlaneDtype::F32, PlaneDtype::BF16, PlaneDtype::F16};
		size_t           n_valid = 0u;
		for (uint32_t halves : {2u, 3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 14u, 16u}) {
			for (Exl3Codebook cb : {Exl3Codebook::Inst3, Exl3Codebook::Mcg, Exl3Codebook::Mul1}) {
				const Exl3Shape s    = {halves, cb, dts[halves % 3u], dts[(halves + 1u) % 3u]};
				const int       want = ((halves & 1u) != 0u && cb != Exl3Codebook::Mul1) ? -EINVAL : 0;
				CHECK(reg.validate_bundle(exl3_test_bundle(s, 256u, 256u, 256u, 1u, false), 256u, 256u, false) == want);
				CHECK(reg.validate_bundle(exl3_test_bundle(s, 384u, 200u, 256u, 1u, false), 384u, 200u, false) == want);
				CHECK(reg.validate_bundle(exl3_test_bundle(s, 256u, 256u, 256u, 4u, false), 256u, 256u, true) == want);
				CHECK(reg.validate_bundle(exl3_test_bundle(s, 256u, 128u, 128u, 4u, true), 256u, 128u, true) == want);
				if (want == 0)
					n_valid++;
			}
		}
		CHECK(n_valid == 27u); /* 8 even widths x 3 codebooks + 3 half-bit widths x mul1 */

		const Exl3Shape hb_mul1 = {5u, Exl3Codebook::Mul1, PlaneDtype::F16, PlaneDtype::F16};
		const Exl3Shape hb_mcg  = {5u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16};
		const Exl3Shape hb_inst = {5u, Exl3Codebook::Inst3, PlaneDtype::F16, PlaneDtype::F16};
		CHECK(reg.validate_bundle(exl3_test_bundle(hb_mul1, 256u, 256u, 256u, 1u, false), 256u, 256u, false) == 0);
		CHECK(reg.validate_bundle(exl3_test_bundle(hb_mcg, 256u, 256u, 256u, 1u, false), 256u, 256u, false) == -EINVAL);
		CHECK(reg.validate_bundle(exl3_test_bundle(hb_inst, 256u, 256u, 256u, 1u, false), 256u, 256u, false) == -EINVAL);

		const Exl3Shape    base   = {4u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::BF16};
		const WeightBundle dense  = exl3_test_bundle(base, 256u, 256u, 256u, 1u, false);
		const WeightBundle padded = exl3_test_bundle(base, 256u, 200u, 256u, 1u, false);
		const WeightBundle expert = exl3_test_bundle(base, 256u, 256u, 256u, 4u, false);
		CHECK(padded.planes[2].layout == PlaneLayout::Tiled2D && padded.planes[2].tile_r == 128u &&
		      padded.planes[2].tile_k == 1u);
		CHECK(reg.validate_bundle(dense, 256u, 256u, false) == 0);
		CHECK(reg.validate_bundle(padded, 256u, 200u, false) == 0);
		CHECK(reg.validate_bundle(expert, 256u, 256u, true) == 0);
		auto rejects = [&](const WeightBundle &b, uint32_t K, uint32_t R, bool experts) -> bool {
			return reg.validate_bundle(b, K, R, experts) == -EINVAL;
		};
		auto mut = [](WeightBundle b, auto fn) -> WeightBundle {
			fn(b);
			return b;
		};

		/* geometry: K, N_pad and R relations */
		CHECK(rejects(dense, 200u, 256u, false));  /* K is not a multiple of 128 (nor of 16) */
		CHECK(rejects(dense, 192u, 256u, false));  /* K is a multiple of 64 only */
		CHECK(rejects(dense, 256u, 100u, false));  /* N_pad >= R + 128 */
		CHECK(rejects(dense, 256u, 300u, false));  /* N_pad < R */
		CHECK(rejects(dense, 256u, 0u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.format_meta[1] = 192u; }), 256u, 192u, false)); /* N_pad % 128 */
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.format_meta[1] = 0u; }), 256u, 256u, false));
		/* header fields */
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.n_planes = 2u; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.group_size = 64u; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.bits = 3u; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.ggml_type = GgmlType::F16; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.format_flags = 3u; }), 256u, 256u, false));          /* codebook 3 */
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.format_flags |= 0x8u; }), 256u, 256u, false));       /* unknown flag */
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.format_flags |= kExl3FlagHalfBit; }), 256u, 256u, false)); /* half bit, even width */
		CHECK(rejects(mut(exl3_test_bundle(hb_mul1, 256u, 256u, 256u, 1u, false),
				  [](WeightBundle &b) { b.format_flags &= ~kExl3FlagHalfBit; }), 256u, 256u, false));    /* odd width, no half bit */
		for (uint64_t bad_halves : {0u, 1u, 9u, 11u, 17u, 18u})
			CHECK(rejects(mut(dense, [bad_halves](WeightBundle &b) { b.format_meta[0] = bad_halves; }), 256u, 256u, false));
		/* trellis plane */
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[0].dtype = PlaneDtype::U8; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[0].layout = PlaneLayout::RowMajor; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[0].tile_r = 8u; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[0].tile_k = 8u; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[0].row_bytes = 16u; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[0].nbytes -= 2u; }), 256u, 256u, false));
		/* suh plane */
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[1].dtype = PlaneDtype::I16; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[1].layout = PlaneLayout::OutputVec; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[1].nbytes -= 2u; }), 256u, 256u, false));
		/* svh plane: OutputVec iff N_pad == R, Tiled2D(128, 1) iff N_pad > R */
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[2].dtype = PlaneDtype::U8; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[2].nbytes -= 2u; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[2].layout = PlaneLayout::Tiled2D; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[2].row_bytes = 4u; }), 256u, 256u, false));
		CHECK(rejects(mut(padded, [](WeightBundle &b) { b.planes[2].layout = PlaneLayout::OutputVec; }), 256u, 200u, false));
		CHECK(rejects(mut(padded, [](WeightBundle &b) { b.planes[2].tile_r = 64u; }), 256u, 200u, false));
		CHECK(rejects(mut(padded, [](WeightBundle &b) { b.planes[2].tile_k = 2u; }), 256u, 200u, false));
		CHECK(rejects(mut(padded, [](WeightBundle &b) { b.planes[2].row_bytes = 2u; }), 256u, 200u, false));
		CHECK(rejects(mut(padded, [](WeightBundle &b) { b.planes[2].tile_row_phase = 1u; }), 256u, 200u, false));
		/* experts: per-expert strides are mandatory for trellis / svh and 0 (shared) or K * elem for suh */
		CHECK(rejects(mut(expert, [](WeightBundle &b) { b.planes[0].expert_stride = 0u; }), 256u, 256u, true));
		CHECK(rejects(mut(expert, [](WeightBundle &b) { b.planes[0].expert_stride /= 2u; }), 256u, 256u, true));
		CHECK(rejects(mut(expert, [](WeightBundle &b) { b.planes[1].expert_stride = 6u; }), 256u, 256u, true));
		CHECK(rejects(mut(expert, [](WeightBundle &b) { b.planes[2].expert_stride = 0u; }), 256u, 256u, true));
		CHECK(reg.validate_bundle(mut(expert, [](WeightBundle &b) { b.planes[1].expert_stride = 0u; b.planes[1].nbytes = 512u; }),
					  256u, 256u, true) == 0); /* one suh vector shared by every expert */
	}

	/* 4. Embedding lookups stay GgmlBlock: EXL3 launch_embed is -ENOTSUP and never launches */
	{
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, ew, nullptr, wmma_ptr(0x300u), 1u, 256u, 5) == -ENOTSUP);
		CHECK(reg.launch_embed(lc, ew, wmma_ptr(0x400u), wmma_ptr(0x300u), 8u, 256u, -1) == -ENOTSUP);
		CHECK(reg.launch_embed(lc, ew, nullptr, wmma_ptr(0x300u), 0u, 256u, 0) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	/* 5. Dense routing: n_tokens < 8 and Scalar -> GEMV (gx = N_pad / 128, gy = n_tokens); Auto / Wmma from 8
	 *    tokens -> the 64 x 128 WMMA kernel (gy = ceil(n_tokens / 64)); Mpp is rejected for matrix-core shapes */
	{
		const uint32_t K = 256u;
		cap.sig          = kSigExl3Dense;
		auto hot_sfx = [](const Exl3Shape &s) -> std::string {
			if (s.halves == 8u && s.cb == Exl3Codebook::Mcg)  return "_h8_mcg";
			if (s.halves == 6u && s.cb == Exl3Codebook::Mcg)  return "_h6_mcg";
			if (s.halves == 5u && s.cb == Exl3Codebook::Mul1) return "_h5_mul1";
			if (s.halves == 4u && s.cb == Exl3Codebook::Mcg)  return "_h4_mcg";
			return "";
		};
		for (const Exl3Shape &s : kShapes) {
			const std::string sfx = hot_sfx(s);
			for (uint32_t R : {256u, 200u, 384u, 300u}) {
				const uint32_t n_pad = exl3_pad128(R);
				const uint32_t gx    = n_pad / 128u;
				const HipWeight w    = exl3_test_weight(s, K, R, 0x1000u);
				auto args = [&](uint32_t n, bool bias) -> std::vector<uint64_t> {
					std::vector<uint64_t> a = {0xA000u, 0x1000u, 0x1100u, 0x1200u, bias ? 0xB000u : dummy_p,
								   0xC000u, n, K, R};
					exl3_append(a, exl3_words(w));
					a.push_back(bias ? 1u : 0u);
					return a;
				};
				for (uint32_t n : {1u, 4u, 7u}) {
					cap.launches.clear();
					CHECK(reg.launch_matmul(lc, x_ptr, n, w, wmma_ptr(0xB000u), y_ptr) == 0);
					CHECK(wmma_expect_launch(cap, "matmul_exl3_gemv" + sfx, gx, n, 128u, args(n, true)));
				}
				for (uint32_t n : {8u, 16u, 64u, 65u, 129u}) {
					cap.launches.clear();
					CHECK(reg.launch_matmul(lc, x_ptr, n, w, nullptr, y_ptr) == 0);
					CHECK(wmma_expect_launch(cap, "matmul_exl3_wmma" + sfx, gx, (n + 63u) / 64u, 128u, args(n, false)));
				}
			}
		}

		/* Explicit paths on a padded matrix (R = 200, N_pad = 256) */
		const HipWeight w0 = exl3_test_weight(kShapes[2], K, 200u, 0x1000u);
		auto args0 = [&](uint32_t n) -> std::vector<uint64_t> {
			std::vector<uint64_t> a = {0xA000u, 0x1000u, 0x1100u, 0x1200u, dummy_p, 0xC000u, n, K, 200u};
			exl3_append(a, exl3_words(w0));
			a.push_back(0u);
			return a;
		};
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Scalar), x_ptr, 64u, w0, nullptr, y_ptr) == 0);
		CHECK(wmma_expect_launch(cap, "matmul_exl3_gemv", 2u, 64u, 128u, args0(64u)));
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Wmma), x_ptr, 8u, w0, nullptr, y_ptr) == 0);
		CHECK(wmma_expect_launch(cap, "matmul_exl3_wmma", 2u, 1u, 128u, args0(8u)));
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Auto), x_ptr, 16u, w0, nullptr, y_ptr) == 0);
		CHECK(wmma_expect_launch(cap, "matmul_exl3_wmma", 2u, 1u, 128u, args0(16u)));
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 64u, w0, nullptr, y_ptr) == -ENOTSUP);
		CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 8u, w0, nullptr, y_ptr) == -ENOTSUP);
		CHECK(cap.launches.empty());
		CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 7u, w0, nullptr, y_ptr) == 0); /* decode is never blocked */
		CHECK(wmma_expect_launch(cap, "matmul_exl3_gemv", 2u, 7u, 128u, args0(7u)));

		/* --fast-prefill: matrix-core prefill uses the generic INT8 kernel even for a hot (halves, codebook) combo;
		 * decode shapes and an explicit Scalar request keep GEMV */
		{
			const HipWeight w1 = exl3_test_weight(kShapes[1], K, 256u, 0x1000u); /* 4 halves Mcg: h4_mcg */
			auto args1 = [&](uint32_t n) -> std::vector<uint64_t> {
				std::vector<uint64_t> a = {0xA000u, 0x1000u, 0x1100u, 0x1200u, dummy_p, 0xC000u, n, K, 256u};
				exl3_append(a, exl3_words(w1));
				a.push_back(0u);
				return a;
			};
			HipQuantLaunchCtx fp_lc = lc;
			fp_lc.fast_prefill_min_tokens = kFastPrefillMinTokens;
			cap.launches.clear();
			CHECK(reg.launch_matmul(fp_lc, x_ptr, 64u, w1, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_exl3_wmma_a8", 2u, 1u, 128u, args1(64u)));
			cap.launches.clear();
			CHECK(reg.launch_matmul(fp_lc, x_ptr, 7u, w1, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_exl3_gemv_h4_mcg", 2u, 7u, 128u, args1(7u)));
			fp_lc.matmul_path = MatmulPath::Scalar;
			cap.launches.clear();
			CHECK(reg.launch_matmul(fp_lc, x_ptr, 64u, w1, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_exl3_gemv_h4_mcg", 2u, 64u, 128u, args1(64u)));
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, x_ptr, 64u, w1, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_exl3_wmma_h4_mcg", 2u, 1u, 128u, args1(64u)));
		}

		/* Guards: zero rows, null buffers, weights the validator rejects */
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, x_ptr, 0u, w0, nullptr, y_ptr) == 0);
		CHECK(cap.launches.empty());
		CHECK(reg.launch_matmul(lc, nullptr, 4u, w0, nullptr, y_ptr) == -EINVAL);
		CHECK(reg.launch_matmul(lc, x_ptr, 4u, w0, nullptr, nullptr) == -EINVAL);
		auto rejected = [&](auto fn) -> bool {
			HipWeight b = w0;
			fn(b);
			return reg.launch_matmul(lc, x_ptr, 4u, b, nullptr, y_ptr) == -EINVAL &&
			       reg.launch_matmul(lc, x_ptr, 64u, b, nullptr, y_ptr) == -EINVAL;
		};
		CHECK(rejected([](HipWeight &b) { b.bufs[2] = nullptr; }));
		CHECK(rejected([](HipWeight &b) { b.K = 200u; }));
		CHECK(rejected([](HipWeight &b) { b.n_planes = 2u; }));
		CHECK(rejected([](HipWeight &b) { b.bits = 4u; }));
		CHECK(rejected([](HipWeight &b) { b.format_meta[1] = 128u; }));
		CHECK(rejected([](HipWeight &b) { b.plane_bytes[0] -= 2u; }));
		CHECK(rejected([](HipWeight &b) { b.plane_bytes[1] = 0u; }));
		CHECK(rejected([](HipWeight &b) { b.plane_dtypes[0] = PlaneDtype::U8; }));
		CHECK(rejected([](HipWeight &b) { b.plane_layouts[2] = PlaneLayout::OutputVec; })); /* padded svh is Tiled2D */
		CHECK(rejected([](HipWeight &b) { b.row_bytes[2] = 4u; }));
		CHECK(rejected([](HipWeight &b) { b.tile_row_phase[2] = 1u; }));
		CHECK(cap.launches.empty());
	}

	/* 6. MoE decode kernels: gate / up of different widths + codebooks, shared suh, fused gate + up */
	{
		const uint32_t d_model = 256u, d_ff = 256u, top_k = 2u, n_tokens = 3u;
		void *const    ids = wmma_ptr(0xD000u), *const act = wmma_ptr(0xE000u);
		void *const    wts = wmma_ptr(0xF000u), *const out = wmma_ptr(0x9000u);
		const Exl3Shape sg = {6u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::BF16};
		const Exl3Shape su = {8u, Exl3Codebook::Mul1, PlaneDtype::F32, PlaneDtype::F16};
		const Exl3Shape sd = {5u, Exl3Codebook::Mul1, PlaneDtype::BF16, PlaneDtype::F32};
		const HipExpertWeight g = exl3_test_expert(sg, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u = exl3_test_expert(su, d_model, d_ff, 4u, 0x3000u, true);
		const HipExpertWeight d = exl3_test_expert(sd, d_ff, d_model, 4u, 0x4000u);
		CHECK(u.expert_stride[1] == 0u && g.expert_stride[1] != 0u);

		auto gu_args = [&](const HipExpertWeight &ge, const HipExpertWeight &ue, bool fused, uint32_t dff,
				   uint32_t es, uint32_t ee) -> std::vector<uint64_t> {
			std::vector<uint64_t> a = {0xA000u};
			exl3_append_planes(a, ge);
			exl3_append_planes(a, ue);
			for (uint64_t v : std::initializer_list<uint64_t>{0xD000u, 0xE000u, n_tokens, d_model, dff, top_k, es, ee,
									  fused ? 1u : 0u})
				a.push_back(v);
			exl3_append(a, exl3_words(ge));
			exl3_append(a, exl3_words(ue));
			exl3_append_strides(a, ge);
			exl3_append_strides(a, ue);
			return a;
		};
		cap.sig = kSigExl3GateUp;
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, d_model, d_ff, top_k, 0u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_exl3", d_ff / 128u, n_tokens * top_k, 128u,
					 gu_args(g, u, false, d_ff, 0u, 4u)));
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, d_model, d_ff, top_k, 1u, 3u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_exl3", d_ff / 128u, n_tokens * top_k, 128u,
					 gu_args(g, u, false, d_ff, 1u, 3u)));
		/* the Mpp / Scalar request never blocks the per-token kernels */
		for (MatmulPath p : {MatmulPath::Scalar, MatmulPath::Mpp, MatmulPath::Wmma}) {
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(with_path(p), x_ptr, g, u, false, ids, act, n_tokens, d_model, d_ff, top_k,
						     0u, 4u) == 0);
			CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_exl3", d_ff / 128u, n_tokens * top_k, 128u,
						 gu_args(g, u, false, d_ff, 0u, 4u)));
		}

		/* padded d_ff = 200 (N_pad = 256): the grid covers ceil(d_ff / 128) blocks, svh is Tiled2D */
		const HipExpertWeight g200 = exl3_test_expert(sg, d_model, 200u, 4u, 0x2000u);
		const HipExpertWeight u200 = exl3_test_expert(su, d_model, 200u, 4u, 0x3000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g200, u200, false, ids, act, n_tokens, d_model, 200u, top_k, 0u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_exl3", 2u, n_tokens * top_k, 128u,
					 gu_args(g200, u200, false, 200u, 0u, 4u)));

		/* fused gate + up: one tensor of 2 * d_ff rows, the up half starts on the 128-row block d_ff / 128 */
		const HipExpertWeight gf = exl3_test_expert(sg, d_model, 2u * d_ff, 4u, 0x2000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, gf, gf, true, ids, act, n_tokens, d_model, d_ff, top_k, 0u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_exl3_h6_mcg", d_ff / 128u, n_tokens * top_k, 128u,
					 gu_args(gf, gf, true, d_ff, 0u, 4u)));
		/* a fused up half must start on a Hadamard block: d_ff = 192 is -EINVAL even though 2 * d_ff is a block multiple */
		const HipExpertWeight gf192 = exl3_test_expert(sg, d_model, 384u, 4u, 0x2000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, gf192, gf192, true, ids, act, n_tokens, d_model, 192u, top_k, 0u, 4u) == -EINVAL);
		CHECK(cap.launches.empty());

		/* down: gx = ceil(d_model / 128), gy = n_tokens, the top_k slots are walked inside the block */
		auto dn_args = [&](const HipExpertWeight &de, uint32_t dm, uint32_t es, uint32_t ee) -> std::vector<uint64_t> {
			std::vector<uint64_t> a = {0xE000u};
			exl3_append_planes(a, de);
			for (uint64_t v : std::initializer_list<uint64_t>{0xD000u, 0xF000u, 0x9000u, n_tokens, dm, d_ff, top_k, es, ee})
				a.push_back(v);
			exl3_append(a, exl3_words(de));
			exl3_append_strides(a, de);
			return a;
		};
		cap.sig = kSigExl3Down;
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, act, d, ids, wts, out, n_tokens, d_model, d_ff, top_k, 0u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_down_weighted_reduce_exl3", d_model / 128u, n_tokens, 128u,
					 dn_args(d, d_model, 0u, 4u)));
		const HipExpertWeight d384 = exl3_test_expert(sd, d_ff, 384u, 4u, 0x4000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, act, d384, ids, wts, out, n_tokens, 384u, d_ff, top_k, 2u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_down_weighted_reduce_exl3", 3u, n_tokens, 128u, dn_args(d384, 384u, 2u, 4u)));

		/* Guards */
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, 0u, d_model, d_ff, top_k, 0u, 4u) == 0);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, d_model, 0u, top_k, 0u, 4u) == 0);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, d_model, d_ff, 0u, 0u, 4u) == 0);
		CHECK(reg.launch_moe_down(lc, act, d, ids, wts, out, 0u, d_model, d_ff, top_k, 0u, 4u) == 0);
		CHECK(cap.launches.empty());
		CHECK(reg.launch_moe_gate_up(lc, nullptr, g, u, false, ids, act, n_tokens, d_model, d_ff, top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, nullptr, act, n_tokens, d_model, d_ff, top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, nullptr, n_tokens, d_model, d_ff, top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, nullptr, d, ids, wts, out, n_tokens, d_model, d_ff, top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, act, d, nullptr, wts, out, n_tokens, d_model, d_ff, top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, act, d, ids, nullptr, out, n_tokens, d_model, d_ff, top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, act, d, ids, wts, nullptr, n_tokens, d_model, d_ff, top_k, 0u, 4u) == -EINVAL);
		/* n_tokens * top_k must fit the 32-bit grid, the routed window must lie inside the uploaded experts */
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, 0x80000000u, d_model, d_ff, 2u, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, d_model, d_ff, top_k, 0u, 5u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, d_model, d_ff, top_k, 3u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, act, d, ids, wts, out, n_tokens, d_model, d_ff, top_k, 0u, 5u) == -EINVAL);
		/* shape mismatches between the launch and the weights; mixed formats are -ENOTSUP at the registry */
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, 128u, d_ff, top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, d_model, 128u, top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, act, d, ids, wts, out, n_tokens, d_model, 128u, top_k, 0u, 4u) == -EINVAL);
		HipExpertWeight bad = g;
		bad.expert_stride[0] /= 2u;
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, bad, u, false, ids, act, n_tokens, d_model, d_ff, top_k, 0u, 4u) == -EINVAL);
		const HipExpertWeight ggml_up = wmma_ggml_expert(GgmlType::F32, d_model, d_ff, 4u, 0x3000u);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, ggml_up, false, ids, act, n_tokens, d_model, d_ff, top_k, 0u, 4u) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	/* 7. Token-grouped WMMA MoE: gx = ceil(d_ff / 128) or ceil(d_model / 128), gy = max_tiles */
	{
		const uint32_t d_model = 256u, d_ff = 256u, max_tiles = 7u;
		void *const    sorted_x = wmma_ptr(0x5000u), *const tile_map = wmma_ptr(0x6000u);
		void *const    tile_cnt = wmma_ptr(0x7000u), *const act = wmma_ptr(0x8000u), *const out = wmma_ptr(0x9000u);
		const Exl3Shape sg = {4u, Exl3Codebook::Inst3, PlaneDtype::F16, PlaneDtype::F16};
		const Exl3Shape su = {7u, Exl3Codebook::Mul1, PlaneDtype::BF16, PlaneDtype::F32};
		const Exl3Shape sd = {8u, Exl3Codebook::Mcg, PlaneDtype::F32, PlaneDtype::BF16};
		const HipExpertWeight g = exl3_test_expert(sg, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u = exl3_test_expert(su, d_model, d_ff, 4u, 0x3000u, true);
		const HipExpertWeight d = exl3_test_expert(sd, d_ff, d_model, 4u, 0x4000u);

		auto gu_args = [&](const HipExpertWeight &ge, const HipExpertWeight &ue, bool fused, uint32_t dff) -> std::vector<uint64_t> {
			std::vector<uint64_t> a = {0x5000u};
			exl3_append_planes(a, ge);
			exl3_append_planes(a, ue);
			for (uint64_t v : std::initializer_list<uint64_t>{0x6000u, 0x7000u, 0x8000u, d_model, dff, fused ? 1u : 0u})
				a.push_back(v);
			exl3_append(a, exl3_words(ge));
			exl3_append(a, exl3_words(ue));
			exl3_append_strides(a, ge);
			exl3_append_strides(a, ue);
			return a;
		};
		auto dn_args = [&](const HipExpertWeight &de, uint32_t dm) -> std::vector<uint64_t> {
			std::vector<uint64_t> a = {0x8000u};
			exl3_append_planes(a, de);
			for (uint64_t v : std::initializer_list<uint64_t>{0x6000u, 0x7000u, 0x9000u, d_ff, dm})
				a.push_back(v);
			exl3_append(a, exl3_words(de));
			exl3_append_strides(a, de);
			return a;
		};
		cap.sig = kSigExl3GroupGU;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt, act, max_tiles, d_model, d_ff) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_exl3_wmma", d_ff / 128u, max_tiles, 128u,
					 gu_args(g, u, false, d_ff)));
		for (MatmulPath p : {MatmulPath::Auto, MatmulPath::Wmma}) {
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(with_path(p), sorted_x, g, u, false, tile_map, tile_cnt, act, max_tiles,
							     d_model, d_ff) == 0);
			CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_exl3_wmma", d_ff / 128u, max_tiles, 128u,
						 gu_args(g, u, false, d_ff)));
		}
		cap.sig = kSigExl3GroupDn;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out, max_tiles, d_ff, d_model) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_down_exl3_wmma", d_model / 128u, max_tiles, 128u, dn_args(d, d_model)));

		/* L3-pinned device-local VRAM atomic combine: gated strictly on is_device_local_vram */
		{
			HipMoeL3AccCtx l3{};
			l3.acc_i32              = wmma_ptr(0xB000u);
			l3.ovf_log              = wmma_ptr(0xC000u);
			l3.ovf_count            = wmma_ptr(0xD000u);
			l3.sorted_tok_idx       = wmma_ptr(0xE000u);
			l3.sorted_weights       = wmma_ptr(0xF000u);
			l3.n_tokens             = 8u;
			l3.top_k                = 2u;
			l3.is_device_local_vram = false;
			bool consumed = false;
			HipQuantLaunchCtx l3_lc = lc;
			l3_lc.moe_l3_acc          = &l3;
			l3_lc.moe_l3_acc_consumed = &consumed;
			cap.sig = kSigExl3GroupDn;
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(l3_lc, act, d, tile_map, tile_cnt, out, max_tiles, d_ff, d_model) == 0);
			CHECK(!consumed);
			CHECK_EQ(cap.launches.size(), 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_exl3_wmma");

			l3.is_device_local_vram = true;
			consumed = false;
			cap.sig = "pppppppppppuuuuuuuuqqq";
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(l3_lc, act, d, tile_map, tile_cnt, out, max_tiles, d_ff, d_model) == 0);
			CHECK(consumed);
			CHECK_EQ(cap.launches.size(), 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_exl3_wmma_acc_i32");
			CHECK_EQ(cap.launches[0].gx, d_model / 128u);
			CHECK_EQ(cap.launches[0].gy, max_tiles);
		}

		/* --fast-prefill swaps in the INT8-activation kernels (same ABI); without it the FP16 kernels stay */
		{
			HipQuantLaunchCtx fp_lc = lc;
			fp_lc.fast_prefill_min_tokens = kFastPrefillMinTokens;
			fp_lc.forward_tokens    = kFastPrefillMinTokens;
			cap.sig                 = kSigExl3GroupGU;
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(fp_lc, sorted_x, g, u, false, tile_map, tile_cnt, act, max_tiles,
							     d_model, d_ff) == 0);
			CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_exl3_wmma_a8", d_ff / 128u, max_tiles, 128u,
						 gu_args(g, u, false, d_ff)));
			cap.sig = kSigExl3GroupDn;
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(fp_lc, act, d, tile_map, tile_cnt, out, max_tiles, d_ff, d_model) == 0);
			CHECK(wmma_expect_launch(cap, "moe_grouped_down_exl3_wmma_a8", d_model / 128u, max_tiles, 128u,
						 dn_args(d, d_model)));

			HipMoeL3AccCtx l3{};
			l3.acc_i32              = wmma_ptr(0xB000u);
			l3.ovf_log              = wmma_ptr(0xC000u);
			l3.ovf_count            = wmma_ptr(0xD000u);
			l3.sorted_tok_idx       = wmma_ptr(0xE000u);
			l3.sorted_weights       = wmma_ptr(0xF000u);
			l3.n_tokens             = 8u;
			l3.top_k                = 2u;
			l3.is_device_local_vram = true;
			bool consumed           = false;
			fp_lc.moe_l3_acc          = &l3;
			fp_lc.moe_l3_acc_consumed = &consumed;
			cap.sig                   = "pppppppppppuuuuuuuuqqq";
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(fp_lc, act, d, tile_map, tile_cnt, out, max_tiles, d_ff, d_model) == 0);
			CHECK(consumed);
			CHECK_EQ(cap.launches.size(), 1u);
			/* the L3 accumulating down kernel has no INT8 variant: it stays on FP16 under --fast-prefill */
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_exl3_wmma_acc_i32");

			/* A verify- or decode-sized forward stays on FP16 even under --fast-prefill */
			fp_lc.forward_tokens = kFastPrefillMinTokens - 1u;
			cap.sig = kSigExl3GroupGU;
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(fp_lc, sorted_x, g, u, false, tile_map, tile_cnt, act, max_tiles,
							     d_model, d_ff) == 0);
			CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_exl3_wmma", d_ff / 128u, max_tiles, 128u,
						 gu_args(g, u, false, d_ff)));
		}

		/* padded d_ff = 200 (N_pad = 256), then fused gate + up and a 3-block down */
		const HipExpertWeight g200 = exl3_test_expert(sg, d_model, 200u, 4u, 0x2000u);
		const HipExpertWeight u200 = exl3_test_expert(su, d_model, 200u, 4u, 0x3000u);
		cap.sig = kSigExl3GroupGU;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g200, u200, false, tile_map, tile_cnt, act, max_tiles, d_model, 200u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_exl3_wmma", 2u, max_tiles, 128u, gu_args(g200, u200, false, 200u)));
		const HipExpertWeight gf = exl3_test_expert(sg, d_model, 2u * d_ff, 4u, 0x2000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, gf, gf, true, tile_map, tile_cnt, act, max_tiles, d_model, d_ff) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_exl3_wmma", d_ff / 128u, max_tiles, 128u, gu_args(gf, gf, true, d_ff)));
		const HipExpertWeight d384 = exl3_test_expert(sd, d_ff, 384u, 4u, 0x4000u);
		cap.sig = kSigExl3GroupDn;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_down(lc, act, d384, tile_map, tile_cnt, out, max_tiles, d_ff, 384u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_down_exl3_wmma", 3u, max_tiles, 128u, dn_args(d384, 384u)));

		/* Guards: zero tiles, null buffers, Scalar / Mpp, fused alignment, shape mismatch, mixed formats */
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt, act, 0u, d_model, d_ff) == 0);
		CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out, 0u, d_ff, d_model) == 0);
		CHECK(cap.launches.empty());
		CHECK(reg.launch_moe_grouped_gate_up(lc, nullptr, g, u, false, tile_map, tile_cnt, act, 2u, d_model, d_ff) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, nullptr, tile_cnt, act, 2u, d_model, d_ff) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, nullptr, act, 2u, d_model, d_ff) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt, nullptr, 2u, d_model, d_ff) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, nullptr, d, tile_map, tile_cnt, out, 2u, d_ff, d_model) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, d, nullptr, tile_cnt, out, 2u, d_ff, d_model) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, nullptr, out, 2u, d_ff, d_model) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, nullptr, 2u, d_ff, d_model) == -EINVAL);
		for (MatmulPath p : {MatmulPath::Scalar, MatmulPath::Mpp}) {
			CHECK(reg.launch_moe_grouped_gate_up(with_path(p), sorted_x, g, u, false, tile_map, tile_cnt, act, 2u, d_model,
							     d_ff) == -ENOTSUP);
			CHECK(reg.launch_moe_grouped_down(with_path(p), act, d, tile_map, tile_cnt, out, 2u, d_ff, d_model) == -ENOTSUP);
		}
		const HipExpertWeight gf192 = exl3_test_expert(sg, d_model, 384u, 4u, 0x2000u);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, gf192, gf192, true, tile_map, tile_cnt, act, 2u, d_model, 192u) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt, act, 2u, 128u, d_ff) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt, act, 2u, d_model, 128u) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out, 2u, 128u, d_model) == -EINVAL);
		const HipExpertWeight ggml_up = wmma_ggml_expert(GgmlType::F32, d_model, d_ff, 4u, 0x3000u);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, ggml_up, false, tile_map, tile_cnt, act, 2u, d_model, d_ff) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	/* 8. Per-layer grouped-MoE veto: exact gate / up / down compatibility, decided before any row is sorted */
	{
		const uint32_t d_model = 256u, d_ff = 128u;
		const Exl3Shape sg = {4u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16};
		const Exl3Shape su = {6u, Exl3Codebook::Mul1, PlaneDtype::BF16, PlaneDtype::BF16};
		const Exl3Shape sd = {3u, Exl3Codebook::Mul1, PlaneDtype::F32, PlaneDtype::F32};
		const HipExpertWeight g  = exl3_test_expert(sg, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u  = exl3_test_expert(su, d_model, d_ff, 4u, 0x3000u, true);
		const HipExpertWeight d  = exl3_test_expert(sd, d_ff, d_model, 4u, 0x4000u);
		const HipExpertWeight gf = exl3_test_expert(sg, d_model, 2u * d_ff, 4u, 0x2000u);
		CHECK(reg.supports_grouped_moe_layer(g, u, false, d)); /* gate / up / down may differ in width and codebook */
		CHECK(reg.supports_grouped_moe_layer(gf, gf, true, d));

		/* fused: the up half starts at row d_ff, which must be a multiple of 128 */
		const HipExpertWeight gf192 = exl3_test_expert(sg, d_model, 384u, 4u, 0x2000u);
		const HipExpertWeight d192  = exl3_test_expert(sd, 192u, d_model, 4u, 0x4000u);
		CHECK(!reg.supports_grouped_moe_layer(gf192, gf192, true, d192));
		CHECK(!reg.supports_grouped_moe_layer(exl3_test_expert(sg, d_model, 200u, 4u, 0x2000u),
						      exl3_test_expert(su, d_model, 200u, 4u, 0x3000u), false,
						      exl3_test_expert(sd, 200u, d_model, 4u, 0x4000u))); /* down K = 200 is no multiple of 128 */

		/* shape relations between gate / up / down */
		CHECK(!reg.supports_grouped_moe_layer(g, exl3_test_expert(su, d_model, 2u * d_ff, 4u, 0x3000u), false, d));
		CHECK(!reg.supports_grouped_moe_layer(g, exl3_test_expert(su, 128u, d_ff, 4u, 0x3000u), false, d));
		CHECK(!reg.supports_grouped_moe_layer(g, u, false, exl3_test_expert(sd, 256u, d_model, 4u, 0x4000u)));
		CHECK(!reg.supports_grouped_moe_layer(g, u, false, exl3_test_expert(sd, d_ff, 128u, 4u, 0x4000u)));
		/* invalid planes / buffers */
		HipExpertWeight dnull = d;
		dnull.bufs[1] = nullptr;
		CHECK(!reg.supports_grouped_moe_layer(g, u, false, dnull));
		HipExpertWeight gflags = g;
		gflags.format_flags |= kExl3FlagHalfBit; /* even width with the half bit */
		CHECK(!reg.supports_grouped_moe_layer(gflags, u, false, d));
		HipExpertWeight ustride = u;
		ustride.expert_stride[2] = 0u;
		CHECK(!reg.supports_grouped_moe_layer(g, ustride, false, d));
		/* mixed formats never group */
		const HipExpertWeight ggml_gate = wmma_ggml_expert(GgmlType::Q4_0, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight ggml_down = wmma_ggml_expert(GgmlType::Q4_0, d_ff, d_model, 4u, 0x4000u);
		CHECK(!reg.supports_grouped_moe_layer(ggml_gate, u, false, d));
		CHECK(!reg.supports_grouped_moe_layer(g, ggml_gate, false, d));
		CHECK(!reg.supports_grouped_moe_layer(g, u, false, ggml_down));
		/* a registry without loaded kernels accepts no layer */
		HipQuantRegistry fresh;
		CHECK(!fresh.supports_grouped_moe_layer(g, u, false, d));
	}

	/* 9. Direct handler: a partial symbol load leaves no half-populated table and reset() zeroes it */
	{
		const HipQuantOps &ops = exl3_hip_ops();
		CHECK(ops.format == WeightFormat::Exl3);
		CHECK(std::strcmp(ops.name, "exl3") == 0);
		auto empty = [](const Exl3HipState &s) -> bool {
			if (s.fn_gemv || s.fn_wmma || s.fn_moe_gu || s.fn_moe_down || s.fn_moe_grouped_gu_wmma ||
			    s.fn_moe_grouped_down_wmma || s.fn_gemv_splitk || s.fn_splitk_reduce ||
			    s.fn_moe_gu_partial || s.fn_moe_gu_reduce || s.fn_moe_down_partial ||
			    s.fn_moe_down_reduce || s.fn_gate_up_swiglu || s.fn_gate_up_splitk ||
			    s.fn_gate_up_reduce || s.fn_moe_grouped_down_acc_i32 ||
			    s.fn_wmma_a8 || s.fn_moe_grouped_gu_wmma_a8 || s.fn_moe_grouped_down_wmma_a8 ||
			    s.scratch_dev || s.scratch_bytes != 0u)
				return false;
			for (uint32_t i = 0u; i < kExl3HipHotCombos; i++) {
				if (s.spec[i].fn_gemv || s.spec[i].fn_gemv_splitk || s.spec[i].fn_wmma ||
				    s.spec[i].fn_moe_gu || s.spec[i].fn_moe_gu_partial ||
				    s.spec[i].fn_moe_down_partial || s.spec[i].fn_gate_up_swiglu ||
				    s.spec[i].fn_gate_up_splitk)
					return false;
			}
			return true;
		};
		Exl3HipState st{};
		MockLoader   ok;
		CHECK(ops.load_functions(&st, &ok, mock_get_fn, nullptr) == 0);
		CHECK(ok.names.size() == 59u);
		for (size_t i = 0u; i < 56u; i++)
			CHECK_EQ_STR(ok.names[i], kExl3Symbols[i]);
		for (size_t i = 0u; i < 3u; i++)
			CHECK_EQ_STR(ok.names[56u + i], kExl3A8Symbols[i]);
		auto handle = [](uintptr_t i) -> hipFunction_t { return reinterpret_cast<hipFunction_t>(i); };
		CHECK(st.fn_gemv == handle(1u));
		CHECK(st.fn_wmma == handle(2u));
		CHECK(st.fn_moe_gu == handle(3u));
		CHECK(st.fn_moe_down == handle(4u));
		CHECK(st.fn_moe_grouped_gu_wmma == handle(5u));
		CHECK(st.fn_moe_grouped_down_wmma == handle(6u));
		CHECK(st.fn_gemv_splitk == handle(7u));
		CHECK(st.fn_splitk_reduce == handle(8u));
		CHECK(st.fn_moe_gu_partial == handle(9u));
		CHECK(st.fn_moe_gu_reduce == handle(10u));
		CHECK(st.fn_moe_down_partial == handle(11u));
		CHECK(st.fn_moe_down_reduce == handle(12u));
		CHECK(st.fn_gate_up_swiglu == handle(13u));
		CHECK(st.fn_gate_up_splitk == handle(14u));
		CHECK(st.fn_gate_up_reduce == handle(15u));
		CHECK(st.fn_moe_grouped_down_acc_i32 == handle(16u));
		CHECK(st.spec[0].fn_gemv == handle(17u));
		CHECK(st.spec[4].fn_gate_up_splitk == handle(56u));
		CHECK(st.fn_wmma_a8 == handle(57u));
		CHECK(st.fn_moe_grouped_gu_wmma_a8 == handle(58u));
		CHECK(st.fn_moe_grouped_down_wmma_a8 == handle(59u));
		for (int slot = 0; slot < 59; slot++) { /* the 3 `_a8` symbols (56..58) are mandatory like the rest */
			MockLoader   fl;
			Exl3HipState again = st; /* a previously loaded table must not survive a failed reload */
			fl.fail_at         = slot;
			CHECK(ops.load_functions(&again, &fl, mock_get_fn, nullptr) == -ENOENT);
			CHECK(fl.names.size() == static_cast<size_t>(slot));
			CHECK(empty(again));
		}
		/* --fast-prefill takes the INT8 kernel only for prompt-sized batches (the handles index ok.names) */
		{
			HipQuantLaunchCtx fp_lc = lc;
			fp_lc.fast_prefill_min_tokens = kFastPrefillMinTokens;
			cap.names               = &ok.names;
			cap.sig                 = kSigExl3Dense;
			const HipWeight w       = exl3_test_weight(kShapes[2], 256u, 256u, 0x1000u);
			for (uint32_t n : {kFastPrefillMinTokens - 1u, 17u, 8u}) {
				cap.launches.clear();
				CHECK(ops.launch_matmul(&st, fp_lc, x_ptr, n, w, nullptr, y_ptr) == 0);
				CHECK_EQ(cap.launches.size(), 1u);
				CHECK_EQ_STR(cap.launches[0].name, "matmul_exl3_wmma");
			}
			cap.launches.clear();
			CHECK(ops.launch_matmul(&st, fp_lc, x_ptr, kFastPrefillMinTokens, w, nullptr, y_ptr) == 0);
			CHECK_EQ(cap.launches.size(), 1u);
			CHECK_EQ_STR(cap.launches[0].name, "matmul_exl3_wmma_a8");
			cap.names = &loader.names;
		}
		ops.reset(&st, nullptr);
		CHECK(empty(st));
	}

	/* 10. Split-K GEMV, top_k-parallel + Split-K MoE down, and HipQuantDeviceOps scratch lifecycle */
	{
		struct FakeDevCtx {
			int    allocs      = 0;
			int    frees       = 0;
			size_t first_bytes = 0u;
			size_t last_bytes  = 0u;
			bool   fail_alloc  = false;
			void  *next_ptr    = wmma_ptr(0x70000u);
		} fctx;
		auto fake_alloc = [](void *raw, const void *src, size_t nbytes, void *&out_dev) -> int {
			auto &c = *static_cast<FakeDevCtx *>(raw);
			if (c.fail_alloc || !src || nbytes == 0u)
				return -ENOMEM;
			if (c.allocs == 0)
				c.first_bytes = nbytes;
			c.allocs++;
			c.last_bytes = nbytes;
			out_dev      = c.next_ptr;
			c.next_ptr   = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(c.next_ptr) + 0x10000u);
			return 0;
		};
		auto fake_free = [](void *raw, void *ptr) {
			auto &c = *static_cast<FakeDevCtx *>(raw);
			if (ptr)
				c.frees++;
		};
		HipQuantDeviceOps dops{};
		dops.ctx          = &fctx;
		dops.alloc_upload = fake_alloc;
		dops.free_dev     = fake_free;

		HipQuantRegistry reg_sk;
		MockLoader       lsk;
		CHECK(reg_sk.load_functions(&lsk, mock_get_fn, &dops) == 0);
		CHECK(fctx.allocs == 1 && fctx.frees == 0 && fctx.first_bytes == 4u * 1024u * 1024u &&
		      fctx.last_bytes == 4u * 1024u * 1024u);
		cap.names = &lsk.names;
		const uint64_t scratch_p = 0x70000u;

		/* Dense Split-K GEMV: K=4096 (32 chunks), R=4096 (32 blocks), M=1 -> split_k=8 (256 WGs), hot h8_mcg */
		const Exl3Shape s_h8  = {8u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16};
		const HipWeight w_big = exl3_test_weight(s_h8, 4096u, 4096u, 0x1000u);
		cap.sig  = kSigExl3SplitK;
		cap.sig2 = kSigExl3SplitKReduce;
		cap.launches.clear();
		CHECK(reg_sk.launch_matmul(lc, x_ptr, 1u, w_big, wmma_ptr(0xB000u), y_ptr) == 0);
		CHECK(cap.launches.size() == 2u);
		{
			const WmmaLaunch &p1 = cap.launches[0];
			const WmmaLaunch &p2 = cap.launches[1];
			CHECK_EQ_STR(p1.name, "matmul_exl3_gemv_splitk_h8_mcg");
			CHECK(p1.gx == 32u && p1.gy == 1u && p1.gz == 8u && p1.bx == 128u);
			const std::vector<uint64_t> want_p1 = {
				0xA000u, 0x1000u, 0x1100u, scratch_p,
				1u, 4096u, 4096u, 8u, static_cast<uint64_t>(Exl3Codebook::Mcg),
				static_cast<uint64_t>(PlaneDtype::F16), 8u
			};
			CHECK(p1.args == want_p1);
			CHECK_EQ_STR(p2.name, "matmul_exl3_splitk_reduce");
			CHECK(p2.gx == 32u && p2.gy == 1u && p2.gz == 1u && p2.bx == 32u);
			const std::vector<uint64_t> want_p2 = {
				scratch_p, 0x1200u, 0xB000u, 0xC000u,
				1u, 4096u, 4096u, static_cast<uint64_t>(PlaneDtype::F16), 1u, 8u
			};
			CHECK(p2.args == want_p2);
		}

		/* Dense single-pass fallback when K=128 (only 1 Hadamard chunk -> cannot Split-K) */
		const HipWeight w_k128 = exl3_test_weight(s_h8, 128u, 256u, 0x1000u);
		cap.sig  = kSigExl3Dense;
		cap.sig2 = nullptr;
		cap.launches.clear();
		CHECK(reg_sk.launch_matmul(lc, x_ptr, 1u, w_k128, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_exl3_gemv_h8_mcg");

		/* Dense single-pass fallback when base grid already fills >= 256 WGs (R=32768 -> gx=256, M=1) */
		const HipWeight w_wide = exl3_test_weight(s_h8, 4096u, 32768u, 0x1000u);
		cap.launches.clear();
		CHECK(reg_sk.launch_matmul(lc, x_ptr, 1u, w_wide, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_exl3_gemv_h8_mcg");

		/* Dense WMMA route still selected at n_tokens >= 8 even with Split-K scratch present */
		cap.launches.clear();
		CHECK(reg_sk.launch_matmul(lc, x_ptr, 8u, w_big, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_exl3_wmma_h8_mcg");

		/* Non-hot combo (halves=10, Inst3) launches generic matmul_exl3_gemv_splitk + reduce */
		const Exl3Shape s_gen  = {10u, Exl3Codebook::Inst3, PlaneDtype::F32, PlaneDtype::F32};
		const HipWeight w_gen  = exl3_test_weight(s_gen, 2048u, 256u, 0x1000u);
		cap.sig  = kSigExl3SplitK;
		cap.sig2 = kSigExl3SplitKReduce;
		cap.launches.clear();
		CHECK(reg_sk.launch_matmul(lc, x_ptr, 1u, w_gen, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 2u && cap.launches[0].name == "matmul_exl3_gemv_splitk" &&
		      cap.launches[0].gz == 8u && cap.launches[1].name == "matmul_exl3_splitk_reduce");

		/* split_k clamps at K=256 (k_chunks=2 -> sk=2), K=384 (k_chunks=3 -> sk=3), and K=512 (k_chunks/2 -> sk=2) */
		for (auto [k_dim, want_sk] : std::initializer_list<std::pair<uint32_t, unsigned int>>{
			     {256u, 2u}, {384u, 3u}, {512u, 2u}}) {
			const HipWeight wk = exl3_test_weight(s_gen, k_dim, 256u, 0x1000u);
			cap.launches.clear();
			CHECK(reg_sk.launch_matmul(lc, x_ptr, 1u, wk, nullptr, y_ptr) == 0);
			CHECK(cap.launches.size() == 2u && cap.launches[0].name == "matmul_exl3_gemv_splitk" &&
			      cap.launches[0].gz == want_sk && cap.launches[1].args[9] == want_sk);
		}

		/* top_k-parallel + Split-K MoE down: d_model=2048 (16 blocks), d_ff=1024 (8 chunks), top_k=8, M=1 ->
		 * total_slots=8, base_wgs=128, split_k=2 -> 256 WGs; hot h5_mul1 */
		const Exl3Shape       s_h5  = {5u, Exl3Codebook::Mul1, PlaneDtype::BF16, PlaneDtype::F16};
		const HipExpertWeight d_moe = exl3_test_expert(s_h5, 1024u, 2048u, 4u, 0x4000u);
		void *const           ids   = wmma_ptr(0xD000u);
		void *const           act   = wmma_ptr(0xE000u);
		void *const           wts   = wmma_ptr(0xF000u);
		void *const           out   = wmma_ptr(0x9000u);
		cap.sig  = kSigExl3DownPartial;
		cap.sig2 = kSigExl3DownReduce;
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_down(lc, act, d_moe, ids, wts, out, 1u, 2048u, 1024u, 8u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 2u);
		{
			const WmmaLaunch &p1 = cap.launches[0];
			const WmmaLaunch &p2 = cap.launches[1];
			CHECK_EQ_STR(p1.name, "moe_down_exl3_partial_h5_mul1");
			CHECK(p1.gx == 16u && p1.gy == 8u && p1.gz == 2u && p1.bx == 128u);
			const std::vector<uint64_t> want_p1 = {
				0xE000u, 0x4000u, 0x4100u, 0xD000u, scratch_p,
				1u, 1024u, 8u, 0u, 4u, 2048u, 5u, static_cast<uint64_t>(Exl3Codebook::Mul1),
				static_cast<uint64_t>(PlaneDtype::BF16), 2u,
				d_moe.expert_stride[0], d_moe.expert_stride[1]
			};
			CHECK(p1.args == want_p1);
			CHECK_EQ_STR(p2.name, "moe_down_exl3_reduce");
			CHECK(p2.gx == 16u && p2.gy == 1u && p2.gz == 1u && p2.bx == 32u);
			const std::vector<uint64_t> want_p2 = {
				scratch_p, 0x4200u, 0xD000u, 0xF000u, 0x9000u,
				1u, 2048u, 8u, 0u, 4u, 2048u, static_cast<uint64_t>(PlaneDtype::F16), 2u,
				d_moe.expert_stride[2]
			};
			CHECK(p2.args == want_p2);
		}

		/* MoE two-pass with split_k == 1 (gz == 1): d_model=4096 (32 blocks) x top_k=8 -> 256 WGs */
		const HipExpertWeight d_moe_w = exl3_test_expert(s_h5, 1024u, 4096u, 4u, 0x4000u);
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_down(lc, act, d_moe_w, ids, wts, out, 1u, 4096u, 1024u, 8u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 2u && cap.launches[0].name == "moe_down_exl3_partial_h5_mul1" &&
		      cap.launches[0].gx == 32u && cap.launches[0].gy == 8u && cap.launches[0].gz == 1u &&
		      cap.launches[1].name == "moe_down_exl3_reduce" && cap.launches[1].args[12] == 1u);

		/* Non-hot MoE down launches generic moe_down_exl3_partial + moe_down_exl3_reduce */
		const HipExpertWeight d_gen = exl3_test_expert(s_gen, 1024u, 2048u, 4u, 0x4000u);
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_down(lc, act, d_gen, ids, wts, out, 1u, 2048u, 1024u, 8u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 2u && cap.launches[0].name == "moe_down_exl3_partial" &&
		      cap.launches[1].name == "moe_down_exl3_reduce");

		/* MoE down single-pass fallback when per_split exceeds 4 MiB scratch (129 * 4 * 2048 * 4 > 4 MiB) */
		cap.sig  = kSigExl3Down;
		cap.sig2 = nullptr;
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_down(lc, act, d_moe, ids, wts, out, 129u, 2048u, 1024u, 4u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "moe_down_weighted_reduce_exl3");

		/* MoE down single-pass fallback when top_k == 1 */
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_down(lc, act, d_moe, ids, wts, out, 1u, 2048u, 1024u, 1u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "moe_down_weighted_reduce_exl3");
		/* Split-K MoE gate+up: d_model=2048 (16 chunks), d_ff=512 (4 blocks), top_k=8, M=1 ->
		 * total_slots=8, base_wgs=32, split_k=8 -> 256 WGs; hot h6_mcg */
		const Exl3Shape       s_h6  = {6u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::BF16};
		const HipExpertWeight g_moe = exl3_test_expert(s_h6, 2048u, 512u, 4u, 0x5000u);
		const HipExpertWeight u_moe = exl3_test_expert(s_h6, 2048u, 512u, 4u, 0x6000u);
		cap.sig  = kSigExl3GUPartial;
		cap.sig2 = kSigExl3GUReduce;
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_gate_up(lc, x_ptr, g_moe, u_moe, false, ids, act, 1u, 2048u, 512u, 8u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 2u);
		{
			const WmmaLaunch &p1 = cap.launches[0];
			const WmmaLaunch &p2 = cap.launches[1];
			CHECK_EQ_STR(p1.name, "moe_gate_up_exl3_partial_h6_mcg");
			CHECK(p1.gx == 4u && p1.gy == 8u && p1.gz == 8u && p1.bx == 128u);
			const std::vector<uint64_t> want_p1 = {
				0xA000u, 0x5000u, 0x5100u, 0x6000u, 0x6100u, 0xD000u, scratch_p,
				1u, 2048u, 512u, 8u, 0u, 4u, 0u,
				512u, 6u, static_cast<uint64_t>(Exl3Codebook::Mcg), static_cast<uint64_t>(PlaneDtype::F16),
				512u, 6u, static_cast<uint64_t>(Exl3Codebook::Mcg), static_cast<uint64_t>(PlaneDtype::F16),
				8u,
				g_moe.expert_stride[0], g_moe.expert_stride[1],
				u_moe.expert_stride[0], u_moe.expert_stride[1]
			};
			CHECK(p1.args == want_p1);
			CHECK_EQ_STR(p2.name, "moe_gate_up_exl3_reduce_swiglu");
			CHECK(p2.gx == 4u && p2.gy == 8u && p2.gz == 1u && p2.bx == 32u);
			const std::vector<uint64_t> want_p2 = {
				scratch_p, 0x5200u, 0x6200u, 0xD000u, 0xE000u,
				1u, 512u, 8u, 0u, 4u, 0u,
				static_cast<uint64_t>(PlaneDtype::BF16), static_cast<uint64_t>(PlaneDtype::BF16), 8u,
				g_moe.expert_stride[2], u_moe.expert_stride[2]
			};
			CHECK(p2.args == want_p2);
		}

		/* MoE gate+up single-pass fallback when d_model=128 (cannot Split-K) */
		const HipExpertWeight g_k128 = exl3_test_expert(s_h6, 128u, 512u, 4u, 0x5000u);
		cap.sig  = kSigExl3GateUp;
		cap.sig2 = nullptr;
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_gate_up(lc, x_ptr, g_k128, g_k128, false, ids, act, 1u, 128u, 512u, 8u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "moe_gate_up_swiglu_exl3_h6_mcg");

		/* Hot 6.0 bpw (h12_mcg) specialization for wide lm_head (single-pass GEMV) and narrow GEMV (Split-K) */
		const Exl3Shape s_h12     = {12u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16};
		const HipWeight w_lm_head = exl3_test_weight(s_h12, 2048u, 32768u, 0x1000u);
		cap.sig  = kSigExl3Dense;
		cap.sig2 = nullptr;
		cap.launches.clear();
		CHECK(reg_sk.launch_matmul(lc, x_ptr, 1u, w_lm_head, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_exl3_gemv_h12_mcg");

		/* Fused dense EXL3 gate+up+SwiGLU: Split-K 2-pass for K=2048, R=512 (M=1), single-pass for K=128,
		 * -ENOTSUP on WMMA prefill (M=8) and non-EXL3 weights, -EINVAL on shape mismatch */
		{
			constexpr const char *kSigExl3DenseGuSingle = "pppppppp" "uuuuuuuuuuuu";
			constexpr const char *kSigExl3DenseGuSplitK = "pppppp"   "uuuuuuuuuu";
			constexpr const char *kSigExl3DenseGuReduce = "pppp"     "uuuuuu";
			const HipWeight w_gate = exl3_test_weight(s_h6, 2048u, 512u, 0x3000u);
			const HipWeight w_up   = exl3_test_weight(s_h6, 2048u, 512u, 0x4000u);
			cap.sig  = kSigExl3DenseGuSplitK;
			cap.sig2 = kSigExl3DenseGuReduce;
			cap.launches.clear();
			CHECK(reg_sk.launch_gate_up_swiglu(lc, x_ptr, 1u, w_gate, w_up, y_ptr) == 0);
			CHECK(cap.launches.size() == 2u);
			const auto &p1 = cap.launches[0];
			const auto &p2 = cap.launches[1];
			CHECK_EQ_STR(p1.name, "matmul_exl3_gate_up_splitk_h6_mcg");
			CHECK(p1.gx == 4u && p1.gy == 1u && p1.gz == 8u && p1.bx == 128u);
			const std::vector<uint64_t> want_p1 = {
				0xA000u, 0x3000u, 0x3100u, 0x4000u, 0x4100u, scratch_p,
				1u, 2048u, 512u,
				6u, static_cast<uint64_t>(Exl3Codebook::Mcg), static_cast<uint64_t>(PlaneDtype::F16),
				6u, static_cast<uint64_t>(Exl3Codebook::Mcg), static_cast<uint64_t>(PlaneDtype::F16),
				8u
			};
			CHECK(p1.args == want_p1);
			CHECK_EQ_STR(p2.name, "matmul_exl3_gate_up_reduce_swiglu");
			CHECK(p2.gx == 4u && p2.gy == 1u && p2.gz == 1u && p2.bx == 32u);
			const std::vector<uint64_t> want_p2 = {
				scratch_p, 0x3200u, 0x4200u, 0xC000u,
				1u, 512u, 512u,
				static_cast<uint64_t>(PlaneDtype::BF16), static_cast<uint64_t>(PlaneDtype::BF16), 8u
			};
			CHECK(p2.args == want_p2);

			/* Single-pass when K=128 (cannot Split-K) */
			const HipWeight w_gk128 = exl3_test_weight(s_h6, 128u, 512u, 0x3000u);
			const HipWeight w_uk128 = exl3_test_weight(s_h6, 128u, 512u, 0x4000u);
			cap.sig  = kSigExl3DenseGuSingle;
			cap.sig2 = nullptr;
			cap.launches.clear();
			CHECK(reg_sk.launch_gate_up_swiglu(lc, x_ptr, 1u, w_gk128, w_uk128, y_ptr) == 0);
			CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_exl3_gate_up_swiglu_h6_mcg");

			/* WMMA prefill (n_tokens=8) returns -ENOTSUP so callers stay on WMMA tensor cores */
			cap.launches.clear();
			CHECK(reg_sk.launch_gate_up_swiglu(lc, x_ptr, 8u, w_gate, w_up, y_ptr) == -ENOTSUP);
			CHECK(cap.launches.empty());

			/* Unsupported format (FP8 has no fused dense gate+up) returns -ENOTSUP; shape mismatch returns -EINVAL */
			HipWeight w_fp8{};
			w_fp8.format  = WeightFormat::Fp8Block2D;
			w_fp8.K       = 2048u;
			w_fp8.R       = 512u;
			w_fp8.bufs[0] = reinterpret_cast<void *>(static_cast<uintptr_t>(0x9000u));
			CHECK(reg_sk.launch_gate_up_swiglu(lc, x_ptr, 1u, w_fp8, w_fp8, y_ptr) == -ENOTSUP);
			CHECK(reg_sk.launch_gate_up_swiglu(lc, x_ptr, 1u, w_gate, w_uk128, y_ptr) == -EINVAL);
		}

		/* reset() frees the pre-allocated scratch (zero leaks) */
		reg_sk.reset();
		CHECK(fctx.allocs == 1 && fctx.frees == 1);

		/* Symbol-load failure sweep with dev_ops allocates nothing when any EXL3 symbol fails */
		for (int slot = 0; slot < 55; slot++) {
			Exl3HipState bad_st{};
			MockLoader   fl;
			fl.fail_at = slot;
			CHECK(exl3_hip_ops().load_functions(&bad_st, &fl, mock_get_fn, &dops) == -ENOENT);
			CHECK(fctx.allocs == 1 && fctx.frees == 1 && bad_st.scratch_dev == nullptr);
		}
		/* OOM during optional scratch pre-alloc degrades gracefully to single-pass dense & MoE with zero leaks */
		fctx.fail_alloc = true;
		MockLoader loom;
		CHECK(reg_sk.load_functions(&loom, mock_get_fn, &dops) == 0);
		cap.names = &loom.names;
		cap.sig   = kSigExl3Dense;
		cap.sig2  = nullptr;
		cap.launches.clear();
		CHECK(reg_sk.launch_matmul(lc, x_ptr, 1u, w_big, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_exl3_gemv_h8_mcg");
		cap.sig   = "pppppppp" "uuuuuuuuuuuu";
		cap.launches.clear();
		const HipWeight w_gate_oom = exl3_test_weight(s_h6, 2048u, 512u, 0x3000u);
		const HipWeight w_up_oom   = exl3_test_weight(s_h6, 2048u, 512u, 0x4000u);
		CHECK(reg_sk.launch_gate_up_swiglu(lc, x_ptr, 1u, w_gate_oom, w_up_oom, y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_exl3_gate_up_swiglu_h6_mcg");
		cap.sig = kSigExl3Down;
		cap.launches.clear();
		CHECK(reg_sk.launch_moe_down(lc, act, d_moe, ids, wts, out, 1u, 2048u, 1024u, 8u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "moe_down_weighted_reduce_exl3");
		reg_sk.reset();
		CHECK(fctx.allocs == 1 && fctx.frees == 1);
	}
}

/* -------------------------------------------------------------------------- */
/* Native FP4 (NVFP4 block-16 & OCP MXFP4 block-32) HIP registry + E2E tests  */
/* -------------------------------------------------------------------------- */

constexpr const char *kSigFp4Embed = "ppppp"
				     "uuuuuuu";
constexpr const char *kSigFp4Dense   = "pppppp" "uuuuuuu";
constexpr const char *kSigFp4GateUp  = "ppppppppp" "uuuuuuuuuuuuu" "qqqqqq";
constexpr const char *kSigFp4Down    = "ppppppp" "uuuuuuuuu" "qqq";
constexpr const char *kSigFp4GroupGU = "pppppppppp" "uuuuuuuuu" "qqqqqq";
constexpr const char *kSigFp4GroupDn = "ppppppp" "uuuuu" "qqq";
static_assert(std::char_traits<char>::length(kSigFp4Embed) == 12u &&
                      std::char_traits<char>::length(kSigFp4Dense) == 13u &&
                      std::char_traits<char>::length(kSigFp4GateUp) == 28u &&
                      std::char_traits<char>::length(kSigFp4Down) == 19u &&
                      std::char_traits<char>::length(kSigFp4GroupGU) == 25u &&
                      std::char_traits<char>::length(kSigFp4GroupDn) == 15u,
              "FP4 signature string lengths must match quant_fp4.hip parameter lists");

struct Fp4TestSpec {
	bool        is_mxfp4       = false;
	bool        has_global     = false;
	bool        has_input      = false;
	bool        per_exp_scalar = false;
	PlaneLayout scalar_layout  = PlaneLayout::InputVec;
};

uint32_t fp4_test_flags(const Fp4TestSpec &s)
{
	uint32_t f = 0u;
	if (s.is_mxfp4)   f |= kFp4FlagMxfp4;
	if (s.has_global) f |= kFp4FlagHasGlobalScale;
	if (s.has_input)  f |= kFp4FlagHasInputScale;
	return f;
}

WeightBundle fp4_test_bundle(const Fp4TestSpec &s, uint32_t K, uint32_t R, uint32_t n_exp = 1u)
{
	const uint32_t flags = fp4_test_flags(s);
	const uint32_t gs    = fp4_expected_group_size(flags);
	const uint32_t w_rb  = K / 2u;
	const uint32_t s_rb  = K / gs;
	const uint64_t w_exp = static_cast<uint64_t>(R) * static_cast<uint64_t>(w_rb);
	const uint64_t s_exp = static_cast<uint64_t>(R) * static_cast<uint64_t>(s_rb);

	WeightBundle wb{};
	wb.format       = WeightFormat::Fp4;
	wb.ggml_type    = GgmlType::Unknown;
	wb.n_planes     = fp4_expected_n_planes(flags);
	wb.bits         = 4u;
	wb.group_size   = gs;
	wb.format_flags = flags;
	wb.materialized = false;

	wb.planes[0].nbytes        = static_cast<size_t>(w_exp * n_exp);
	wb.planes[0].row_bytes     = w_rb;
	wb.planes[0].expert_stride = (n_exp > 1u) ? w_exp : 0u;
	wb.planes[0].dtype         = PlaneDtype::U8;
	wb.planes[0].layout        = PlaneLayout::RowMajor;
	wb.planes[0].tile_r        = 1u;
	wb.planes[0].tile_k        = 1u;

	wb.planes[1].nbytes        = static_cast<size_t>(s_exp * n_exp);
	wb.planes[1].row_bytes     = s_rb;
	wb.planes[1].expert_stride = (n_exp > 1u) ? s_exp : 0u;
	wb.planes[1].dtype         = s.is_mxfp4 ? PlaneDtype::U8 : PlaneDtype::F8E4M3;
	wb.planes[1].layout        = PlaneLayout::Tiled2D;
	wb.planes[1].tile_r        = 1u;
	wb.planes[1].tile_k        = static_cast<uint16_t>(gs);

	if (s.has_global) {
		const uint32_t gp          = fp4_global_scale_plane(flags);
		const uint64_t sc_cnt      = (n_exp > 1u && s.per_exp_scalar) ? n_exp : 1u;
		wb.planes[gp].nbytes       = static_cast<size_t>(sc_cnt * sizeof(float));
		wb.planes[gp].row_bytes    = sizeof(float);
		wb.planes[gp].expert_stride = (n_exp > 1u && s.per_exp_scalar) ? sizeof(float) : 0u;
		wb.planes[gp].dtype        = PlaneDtype::F32;
		wb.planes[gp].layout       = s.scalar_layout;
		wb.planes[gp].tile_r       = 1u;
		wb.planes[gp].tile_k       = 1u;
	}
	if (s.has_input) {
		const uint32_t ip          = fp4_input_scale_plane(flags);
		const uint64_t sc_cnt      = (n_exp > 1u && s.per_exp_scalar) ? n_exp : 1u;
		wb.planes[ip].nbytes       = static_cast<size_t>(sc_cnt * sizeof(float));
		wb.planes[ip].row_bytes    = sizeof(float);
		wb.planes[ip].expert_stride = (n_exp > 1u && s.per_exp_scalar) ? sizeof(float) : 0u;
		wb.planes[ip].dtype        = PlaneDtype::F32;
		wb.planes[ip].layout       = s.scalar_layout;
		wb.planes[ip].tile_r       = 1u;
		wb.planes[ip].tile_k       = 1u;
	}
	return wb;
}

HipWeight fp4_test_weight(const Fp4TestSpec &s, uint32_t K, uint32_t R, uintptr_t base)
{
	const WeightBundle wb = fp4_test_bundle(s, K, R, 1u);
	HipWeight          w{};
	w.format       = wb.format;
	w.type         = wb.ggml_type;
	w.n_planes     = wb.n_planes;
	w.bits         = wb.bits;
	w.group_size   = wb.group_size;
	w.format_flags = wb.format_flags;
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		w.plane_dtypes[p]   = wb.planes[p].dtype;
		w.plane_layouts[p]  = wb.planes[p].layout;
		w.bufs[p]           = wmma_ptr(base + 0x100u * p);
		w.row_bytes[p]      = wb.planes[p].row_bytes;
		w.plane_bytes[p]    = wb.planes[p].nbytes;
		w.tile_r[p]         = wb.planes[p].tile_r;
		w.tile_k[p]         = wb.planes[p].tile_k;
		w.tile_row_phase[p] = 0u;
	}
	w.K = K;
	w.R = R;
	return w;
}

HipExpertWeight fp4_test_expert(const Fp4TestSpec &s, uint32_t K, uint32_t R, uint32_t n_local, uintptr_t base)
{
	const WeightBundle wb = fp4_test_bundle(s, K, R, n_local);
	HipExpertWeight    e{};
	e.format       = wb.format;
	e.type         = wb.ggml_type;
	e.n_planes     = wb.n_planes;
	e.bits         = wb.bits;
	e.group_size   = wb.group_size;
	e.format_flags = wb.format_flags;
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl = wb.planes[p];
		e.plane_dtypes[p]     = pl.dtype;
		e.plane_layouts[p]    = pl.layout;
		e.bufs[p]             = wmma_ptr(base + 0x100u * p);
		e.row_bytes[p]        = pl.row_bytes;
		e.plane_bytes[p]      = pl.nbytes;
		e.tile_r[p]           = pl.tile_r;
		e.tile_k[p]           = pl.tile_k;
		e.expert_stride[p]    = pl.expert_stride;
	}
	e.K       = K;
	e.R       = R;
	e.n_local = n_local;
	return e;
}

void test_hip_fp4_registry()
{
	struct MockLoader {
		std::vector<std::string> names;
		int                      fail_at = -1;
	};
	auto mock_get_fn = [](void *ctx, const char *name, hipFunction_t &out) -> int {
		auto &ml = *static_cast<MockLoader *>(ctx);
		const int idx = static_cast<int>(ml.names.size());
		if (ml.fail_at == idx)
			return -ENOENT;
		ml.names.emplace_back(name);
		out = reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(idx + 1));
		return 0;
	};

	WmmaCapture       cap;
	int               dummy   = 0;
	const uint64_t    dummy_p = reinterpret_cast<uintptr_t>(&dummy);
	HipQuantLaunchCtx lc{};
	lc.ctx           = &cap;
	lc.dummy_buf     = &dummy;
	lc.launch_kernel = wmma_capture_launch;
	auto with_path = [&](MatmulPath p) {
		HipQuantLaunchCtx c = lc;
		c.matmul_path       = p;
		return c;
	};
	void *const x_ptr = wmma_ptr(0xA000u);
	void *const y_ptr = wmma_ptr(0xC000u);

	/* 1. Built-in registration & exact 8 FP4 symbols */
	HipQuantRegistry reg;
	CHECK(reg.find(WeightFormat::Fp4) != nullptr);
	CHECK(std::strcmp(reg.find(WeightFormat::Fp4)->name, "fp4") == 0);
	CHECK(reg.supports_grouped_moe(WeightFormat::Fp4));
	MockLoader loader;
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);
	cap.names = &loader.names;

	static const char *const kFp4Symbols[8] = {
		"embed_lookup_fp4",
		"matmul_fp4_gemv",
		"matmul_fp4_wmma",
		"moe_gate_up_swiglu_fp4",
		"moe_down_weighted_reduce_fp4",
		"moe_grouped_gate_up_swiglu_fp4_wmma",
		"moe_grouped_down_fp4_wmma",
		"matmul_fp4_blocks",
	};
	for (size_t i = 0u; i < 8u; i++)
		CHECK_EQ_STR(loader.names[kSymFp4 + i], kFp4Symbols[i]);
	{
		std::vector<std::string> sorted = loader.names;
		std::sort(sorted.begin(), sorted.end());
		CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
	}

	/* 2. Partial symbol failure rolls back entire registry; reset() clears FP4 handles */
	const Fp4TestSpec nv4_full{false, true, true, true, PlaneLayout::InputVec};
	const Fp4TestSpec nv4_gsc{false, true, false, false, PlaneLayout::InputVec};
	const Fp4TestSpec nv4_2pl{false, false, false, false, PlaneLayout::InputVec};
	const Fp4TestSpec mx4_2pl{true, false, false, false, PlaneLayout::InputVec};
	const HipWeight       fw = fp4_test_weight(nv4_full, 64u, 80u, 0x1000u);
	const HipExpertWeight fe = fp4_test_expert(nv4_full, 64u, 64u, 4u, 0x2000u);
	auto fp4_unloaded = [&](HipQuantRegistry &r) -> bool {
		cap.launches.clear();
		cap.sig = "";
		bool ok = true;
		ok = ok && r.launch_embed(lc, fw, nullptr, wmma_ptr(0x300u), 1u, 64u, 5) < 0;
		for (uint32_t n : {1u, 16u})
			ok = ok && r.launch_matmul(lc, x_ptr, n, fw, nullptr, y_ptr) < 0;
		ok = ok && r.launch_moe_gate_up(lc, x_ptr, fe, fe, false, wmma_ptr(0xD000u), wmma_ptr(0xE000u), 2u,
						64u, 64u, 2u, 0u, 4u) < 0;
		ok = ok && r.launch_moe_down(lc, wmma_ptr(0xE000u), fe, wmma_ptr(0xD000u), wmma_ptr(0xF000u),
					     wmma_ptr(0x9000u), 2u, 64u, 64u, 2u, 0u, 4u) < 0;
		ok = ok && r.launch_moe_grouped_gate_up(lc, wmma_ptr(0x5000u), fe, fe, false, wmma_ptr(0x6000u),
							wmma_ptr(0x7000u), wmma_ptr(0x8000u), 4u, 64u, 64u) < 0;
		ok = ok && r.launch_moe_grouped_down(lc, wmma_ptr(0x8000u), fe, wmma_ptr(0x6000u), wmma_ptr(0x7000u),
						     wmma_ptr(0x9000u), 4u, 64u, 64u) < 0;
		ok = ok && !r.supports_grouped_moe_layer(fe, fe, false, fe);
		return ok && cap.launches.empty();
	};
	for (size_t slot = kSymFp4; slot < kSymTotal; slot++) {
		HipQuantRegistry r;
		MockLoader       fl;
		fl.fail_at = static_cast<int>(slot);
		CHECK(r.load_functions(&fl, mock_get_fn) == -ENOENT);
		CHECK(fl.names.size() == slot);
		CHECK(fp4_unloaded(r));
	}
	reg.reset();
	CHECK(fp4_unloaded(reg));
	loader.names.clear();
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);

	/* 3. Bundle validation (dense + 3D experts, NVFP4 2/3/4-plane & MXFP4 2-plane + negative cases) */
	{
		for (const Fp4TestSpec &sp : {nv4_2pl, nv4_gsc, nv4_full, mx4_2pl}) {
			CHECK(reg.validate_bundle(fp4_test_bundle(sp, 64u, 48u, 1u), 64u, 48u, false) == 0);
			CHECK(reg.validate_bundle(fp4_test_bundle(sp, 64u, 48u, 4u), 64u, 48u, true) == 0);
		}
		/* NVFP4 K=48 (odd multiple of 16) valid; MXFP4 K=48 (not multiple of 32) rejected */
		CHECK(reg.validate_bundle(fp4_test_bundle(nv4_gsc, 48u, 32u, 1u), 48u, 32u, false) == 0);
		CHECK(reg.validate_bundle(fp4_test_bundle(nv4_gsc, 48u, 32u, 1u), 24u, 32u, false) == -EINVAL);
		{
			WeightBundle bad_mx = fp4_test_bundle(mx4_2pl, 64u, 32u, 1u);
			CHECK(reg.validate_bundle(bad_mx, 48u, 32u, false) == -EINVAL);
			bad_mx.format_flags |= kFp4FlagHasGlobalScale;
			CHECK(reg.validate_bundle(bad_mx, 64u, 32u, false) == -EINVAL);
		}
		/* Materialized MXFP4 with 0xFF E8M0 scale or NVFP4 with non-positive weight_scale_2 rejected */
		{
			std::vector<uint8_t> wbuf(32u * 32u, 0u);
			std::vector<uint8_t> sbuf(32u * 2u, 127u);
			sbuf[5] = 0xFFu;
			WeightBundle mx_mat = fp4_test_bundle(mx4_2pl, 64u, 32u, 1u);
			mx_mat.materialized   = true;
			mx_mat.planes[0].data = wbuf.data();
			mx_mat.planes[1].data = sbuf.data();
			CHECK(reg.validate_bundle(mx_mat, 64u, 32u, false) == -EINVAL);
			sbuf[5] = 127u;
			CHECK(reg.validate_bundle(mx_mat, 64u, 32u, false) == 0);

			std::vector<uint8_t> sbuf_nv(32u * 4u, 0x38u);
			float gval = -1.0f;
			uint8_t gbytes[4];
			std::memcpy(gbytes, &gval, 4u);
			WeightBundle nv_mat = fp4_test_bundle(nv4_gsc, 64u, 32u, 1u);
			nv_mat.materialized   = true;
			nv_mat.planes[0].data = wbuf.data();
			nv_mat.planes[1].data = sbuf_nv.data();
			nv_mat.planes[2].data = gbytes;
			CHECK(reg.validate_bundle(nv_mat, 64u, 32u, false) == -EINVAL);
			gval = 0.5f;
			std::memcpy(gbytes, &gval, 4u);
			CHECK(reg.validate_bundle(nv_mat, 64u, 32u, false) == 0);
		}
	}

	/* 4. launch_embed dispatch: MXFP4 single-tok, NVFP4 2-plane/3-plane/4-plane multi-tok, and guards */
	{
		cap.sig = kSigFp4Embed;
		void *const tok_buf = wmma_ptr(0x400u);
		void *const out_buf = wmma_ptr(0x300u);

		/* Zero-length no-op */
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, fw, nullptr, out_buf, 0u, 64u, 0) == 0);
		CHECK(reg.launch_embed(lc, fw, nullptr, out_buf, 1u, 0u, 0) == 0);
		CHECK(cap.launches.empty());

		/* Single-token MXFP4 (2-plane) */
		const HipWeight emb_mx = fp4_test_weight(mx4_2pl, 64u, 80u, 0x1000u);
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb_mx, nullptr, out_buf, 1u, 64u, 5) == 0);
		CHECK(wmma_expect_launch(cap, "embed_lookup_fp4", 1u, 1u, 256u,
		                         {0x1000u, 0x1100u, dummy_p, dummy_p, 0x300u, 1u, 64u, 80u,
		                          emb_mx.row_bytes[0], emb_mx.row_bytes[1], kFp4FlagMxfp4,
		                          5u}));

		/* Multi-token NVFP4 2-plane (no global scale) */
		const HipWeight emb_nv2 = fp4_test_weight(nv4_2pl, 48u, 80u, 0x1000u);
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb_nv2, tok_buf, out_buf, 8u, 48u, -1) == 0);
		CHECK(wmma_expect_launch(cap, "embed_lookup_fp4", 8u, 1u, 256u,
		                         {0x1000u, 0x1100u, dummy_p, 0x400u, 0x300u, 8u, 48u, 80u,
		                          emb_nv2.row_bytes[0], emb_nv2.row_bytes[1], 0u,
		                          static_cast<uint32_t>(-1)}));

		/* Multi-token NVFP4 3-plane with global scale */
		const HipWeight emb_nv3 = fp4_test_weight(nv4_gsc, 48u, 80u, 0x1000u);
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb_nv3, tok_buf, out_buf, 3u, 48u, -1) == 0);
		CHECK(wmma_expect_launch(cap, "embed_lookup_fp4", 3u, 1u, 256u,
		                         {0x1000u, 0x1100u, 0x1200u, 0x400u, 0x300u, 3u, 48u, 80u,
		                          emb_nv3.row_bytes[0], emb_nv3.row_bytes[1],
		                          kFp4FlagHasGlobalScale, static_cast<uint32_t>(-1)}));

		/* Multi-token NVFP4 4-plane (input_scale flag masked out of kernel flags) */
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, fw, tok_buf, out_buf, 4u, 64u, -1) == 0);
		CHECK(wmma_expect_launch(cap, "embed_lookup_fp4", 4u, 1u, 256u,
		                         {0x1000u, 0x1100u, 0x1200u, 0x400u, 0x300u, 4u, 64u, 80u,
		                          fw.row_bytes[0], fw.row_bytes[1], kFp4FlagHasGlobalScale,
		                          static_cast<uint32_t>(-1)}));

		/* Negative checks: d_model != emb.K, null out_ptr, missing token_ids_buf, invalid weight */
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, fw, tok_buf, out_buf, 2u, 48u, -1) == -EINVAL);
		CHECK(reg.launch_embed(lc, fw, tok_buf, nullptr, 2u, 64u, -1) == -EINVAL);
		CHECK(reg.launch_embed(lc, fw, nullptr, out_buf, 2u, 64u, -1) == -EINVAL);
		HipWeight bad_emb = emb_nv3;
		bad_emb.bufs[2] = nullptr;
		CHECK(reg.launch_embed(lc, bad_emb, tok_buf, out_buf, 2u, 48u, -1) == -EINVAL);
		CHECK(cap.launches.empty());
	}

	/* 5. Dense GEMV & WMMA routing + exact args for NVFP4 (2/3/4-plane) and MXFP4 */
	{
		cap.sig = kSigFp4Dense;
		for (const Fp4TestSpec &sp : {nv4_2pl, nv4_gsc, nv4_full, mx4_2pl}) {
			const uint32_t K = sp.is_mxfp4 ? 64u : 48u; /* exercises odd-16 K for NVFP4 too */
			const uint32_t R = 70u;                     /* unaligned to both 4 and 64 */
			const HipWeight w = fp4_test_weight(sp, K, R, 0x1000u);
			const uint64_t gs_addr = sp.has_global ? (0x1000u + 0x200u) : dummy_p;
			const uint32_t kflags  = w.format_flags & (kFp4FlagMxfp4 | kFp4FlagHasGlobalScale);
			auto args = [&](uint32_t n, bool bias) -> std::vector<uint64_t> {
				return {0xA000u, 0x1000u, 0x1100u, gs_addr, bias ? 0xB000u : dummy_p, 0xC000u,
					n, K, R, w.row_bytes[0], w.row_bytes[1], kflags, bias ? 1u : 0u};
			};
			for (uint32_t n : {1u, 4u, 7u}) {
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, n, w, wmma_ptr(0xB000u), y_ptr) == 0);
				CHECK(wmma_expect_launch(cap, "matmul_fp4_gemv", (R + 3u) / 4u, n, 128u, args(n, true)));
			}
			for (uint32_t n : {8u, 16u, 64u, 65u, 129u}) {
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, n, w, nullptr, y_ptr) == 0);
				CHECK(wmma_expect_launch(cap, "matmul_fp4_wmma", (R + 63u) / 64u, (n + 63u) / 64u, 128u,
							 args(n, false)));
			}
		}

		/* Explicit MatmulPath overrides: Scalar -> GEMV, Wmma -> WMMA, Mpp -> -ENOTSUP for n >= 8 */
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Scalar), x_ptr, 64u, fw, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_fp4_gemv" &&
		      cap.launches[0].gx == (fw.R + 3u) / 4u && cap.launches[0].gy == 64u);
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Wmma), x_ptr, 8u, fw, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_fp4_wmma" &&
		      cap.launches[0].gx == 2u && cap.launches[0].gy == 1u);
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 8u, fw, nullptr, y_ptr) == -ENOTSUP);
		CHECK(cap.launches.empty());
		CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 7u, fw, nullptr, y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_fp4_gemv");

		/* Guards */
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, x_ptr, 0u, fw, nullptr, y_ptr) == 0);
		CHECK(reg.launch_matmul(lc, nullptr, 4u, fw, nullptr, y_ptr) == -EINVAL);
		CHECK(reg.launch_matmul(lc, x_ptr, 4u, fw, nullptr, nullptr) == -EINVAL);
		HipWeight bad_w = fw;
		bad_w.bufs[2] = nullptr;
		CHECK(reg.launch_matmul(lc, x_ptr, 4u, bad_w, nullptr, y_ptr) == -EINVAL);
		CHECK(cap.launches.empty());
	}

	/* 6. MoE decode (separate, fused, shared vs per-expert global scale, mixed NVFP4/MXFP4) */
	{
		const uint32_t d_model = 64u, d_ff = 70u, top_k = 2u, n_tokens = 3u;
		void *const    ids = wmma_ptr(0xD000u), *const act = wmma_ptr(0xE000u);
		void *const    wts = wmma_ptr(0xF000u), *const out = wmma_ptr(0x9000u);
		const HipExpertWeight g_nv = fp4_test_expert(nv4_full, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u_mx = fp4_test_expert(mx4_2pl, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight d_nv = fp4_test_expert(nv4_gsc, 64u, d_model, 4u, 0x4000u);
		const HipExpertWeight d_mx = fp4_test_expert(mx4_2pl, 64u, d_model, 4u, 0x4800u);
		CHECK(g_nv.expert_stride[2] == 4u && d_nv.expert_stride[2] == 0u);

		cap.sig = kSigFp4GateUp;
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g_nv, u_mx, false, ids, act, n_tokens, d_model, d_ff, top_k, 1u, 3u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_fp4", (d_ff + 3u) / 4u, n_tokens * top_k, 128u,
					 {0xA000u, 0x2000u, 0x2100u, 0x2200u, 0x3000u, 0x3100u, dummy_p, 0xD000u, 0xE000u,
					  n_tokens, d_model, d_ff, top_k, 1u, 3u, 0u,
					  g_nv.row_bytes[0], g_nv.row_bytes[1], kFp4FlagHasGlobalScale,
					  u_mx.row_bytes[0], u_mx.row_bytes[1], kFp4FlagMxfp4,
					  g_nv.expert_stride[0], g_nv.expert_stride[1], 4u,
					  u_mx.expert_stride[0], u_mx.expert_stride[1], 0u}));

		/* Fused gate+up MXFP4 */
		const HipExpertWeight gf_mx = fp4_test_expert(mx4_2pl, d_model, 2u * d_ff, 4u, 0x2400u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, gf_mx, gf_mx, true, ids, act, n_tokens, d_model, d_ff, top_k, 0u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_fp4", (d_ff + 3u) / 4u, n_tokens * top_k, 128u,
					 {0xA000u, 0x2400u, 0x2500u, dummy_p, 0x2400u, 0x2500u, dummy_p, 0xD000u, 0xE000u,
					  n_tokens, d_model, d_ff, top_k, 0u, 4u, 1u,
					  gf_mx.row_bytes[0], gf_mx.row_bytes[1], kFp4FlagMxfp4,
					  gf_mx.row_bytes[0], gf_mx.row_bytes[1], kFp4FlagMxfp4,
					  gf_mx.expert_stride[0], gf_mx.expert_stride[1], 0u,
					  gf_mx.expert_stride[0], gf_mx.expert_stride[1], 0u}));

		/* MoE down NVFP4 (shared global scale stride=0) & MXFP4 */
		cap.sig = kSigFp4Down;
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, act, d_nv, ids, wts, out, n_tokens, d_model, 64u, top_k, 0u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_down_weighted_reduce_fp4", (d_model + 3u) / 4u, n_tokens, 128u,
					 {0xE000u, 0x4000u, 0x4100u, 0x4200u, 0xD000u, 0xF000u, 0x9000u,
					  n_tokens, d_model, 64u, top_k, 0u, 4u,
					  d_nv.row_bytes[0], d_nv.row_bytes[1], kFp4FlagHasGlobalScale,
					  d_nv.expert_stride[0], d_nv.expert_stride[1], 0u}));
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, act, d_mx, ids, wts, out, n_tokens, d_model, 64u, top_k, 2u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_down_weighted_reduce_fp4", (d_model + 3u) / 4u, n_tokens, 128u,
					 {0xE000u, 0x4800u, 0x4900u, dummy_p, 0xD000u, 0xF000u, 0x9000u,
					  n_tokens, d_model, 64u, top_k, 2u, 4u,
					  d_mx.row_bytes[0], d_mx.row_bytes[1], kFp4FlagMxfp4,
					  d_mx.expert_stride[0], d_mx.expert_stride[1], 0u}));

		/* Guards */
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g_nv, u_mx, false, ids, act, n_tokens, d_model, d_ff, top_k, 0u, 5u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, act, d_nv, ids, wts, out, n_tokens, d_model, 64u, top_k, 3u, 2u) == -EINVAL);
		const HipExpertWeight ggml_up = wmma_ggml_expert(GgmlType::F32, d_model, d_ff, 4u, 0x3000u);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g_nv, ggml_up, false, ids, act, n_tokens, d_model, d_ff, top_k, 0u, 4u) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	/* 7. Token-grouped MoE prefill WMMA + per-layer grouped veto */
	{
		const uint32_t d_model = 64u, d_ff = 96u, max_tiles = 5u;
		void *const    sorted_x = wmma_ptr(0x5000u), *const tile_map = wmma_ptr(0x6000u);
		void *const    tile_cnt = wmma_ptr(0x7000u), *const act = wmma_ptr(0x8000u), *const out = wmma_ptr(0x9000u);
		const HipExpertWeight g = fp4_test_expert(nv4_full, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u = fp4_test_expert(nv4_gsc, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight d = fp4_test_expert(mx4_2pl, d_ff, d_model, 4u, 0x4000u);
		const HipExpertWeight gf = fp4_test_expert(nv4_full, d_model, 2u * d_ff, 4u, 0x2000u);

		CHECK(reg.supports_grouped_moe_layer(g, u, false, d));
		CHECK(reg.supports_grouped_moe_layer(gf, gf, true, d));
		CHECK(!reg.supports_grouped_moe_layer(g, fp4_test_expert(nv4_gsc, d_model, 64u, 4u, 0x3000u), false, d));
		CHECK(!reg.supports_grouped_moe_layer(g, u, false, fp4_test_expert(mx4_2pl, 64u, d_model, 4u, 0x4000u)));
		{
			HipExpertWeight odd_fused = fp4_test_expert(nv4_gsc, d_model, 65u, 4u, 0x2000u);
			CHECK(!reg.supports_grouped_moe_layer(odd_fused, odd_fused, true, d));
		}

		cap.sig = kSigFp4GroupGU;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt, act, max_tiles, d_model, d_ff) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_fp4_wmma", (d_ff + 63u) / 64u, max_tiles, 128u,
					 {0x5000u, 0x2000u, 0x2100u, 0x2200u, 0x3000u, 0x3100u, 0x3200u,
					  0x6000u, 0x7000u, 0x8000u, d_model, d_ff, 0u,
					  g.row_bytes[0], g.row_bytes[1], kFp4FlagHasGlobalScale,
					  u.row_bytes[0], u.row_bytes[1], kFp4FlagHasGlobalScale,
					  g.expert_stride[0], g.expert_stride[1], 4u,
					  u.expert_stride[0], u.expert_stride[1], 0u}));

		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, gf, gf, true, tile_map, tile_cnt, act, max_tiles, d_model, d_ff) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "moe_grouped_gate_up_swiglu_fp4_wmma" &&
		      cap.launches[0].args[12] == 1u);

		cap.sig = kSigFp4GroupDn;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out, max_tiles, d_ff, d_model) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_down_fp4_wmma", (d_model + 63u) / 64u, max_tiles, 128u,
					 {0x8000u, 0x4000u, 0x4100u, dummy_p, 0x6000u, 0x7000u, 0x9000u,
					  d_ff, d_model, d.row_bytes[0], d.row_bytes[1], kFp4FlagMxfp4,
					  d.expert_stride[0], d.expert_stride[1], 0u}));

		/* Scalar / Mpp rejected for grouped MoE */
		cap.launches.clear();
		for (MatmulPath p : {MatmulPath::Scalar, MatmulPath::Mpp}) {
			CHECK(reg.launch_moe_grouped_gate_up(with_path(p), sorted_x, g, u, false, tile_map, tile_cnt,
							     act, max_tiles, d_model, d_ff) == -ENOTSUP);
			CHECK(reg.launch_moe_grouped_down(with_path(p), act, d, tile_map, tile_cnt,
							  out, max_tiles, d_ff, d_model) == -ENOTSUP);
		}
		CHECK(cap.launches.empty());
	}

	/* 8. Direct hip_fp4_quant_ops() partial load rollback */
	{
		const HipQuantOps &ops = hip_fp4_quant_ops();
		CHECK(ops.format == WeightFormat::Fp4);
		CHECK(std::strcmp(ops.name, "fp4") == 0);
		auto empty = [](const Fp4HipState &s) -> bool {
			return !s.fn_embed && !s.fn_gemv && !s.fn_wmma && !s.fn_moe_gu &&
			       !s.fn_moe_down && !s.fn_moe_grouped_gu_wmma &&
			       !s.fn_moe_grouped_down_wmma && !s.fn_matmul_blocks;
		};
		Fp4HipState st{};
		MockLoader  ok;
		CHECK(ops.load_functions(&st, &ok, mock_get_fn, nullptr) == 0);
		CHECK(ok.names.size() == 8u);
		for (size_t i = 0u; i < 8u; i++)
			CHECK_EQ_STR(ok.names[i], kFp4Symbols[i]);
		for (int slot = 0; slot < 8; slot++) {
			MockLoader  fl;
			Fp4HipState again = st;
			fl.fail_at        = slot;
			CHECK(ops.load_functions(&again, &fl, mock_get_fn, nullptr) == -ENOENT);
			CHECK(empty(again));
		}
		ops.reset(&st, nullptr);
		CHECK(empty(st));
	}
}

/* -------------------------------------------------------------------------- */
/* Native AWQ & GPTQ (AwqGemm, AwqGemv, Gptq 4/8-bit) HIP registry tests      */
/* -------------------------------------------------------------------------- */

constexpr const char *kSigAwqGptqDense = "ppppppp"
					 "uuuuuuuuuuu";
constexpr const char *kSigAwqGptqGateUp = "ppppppppppp"
					  "uuuuuuuuuuuuuuuuuuuuu"
					  "qqqqqqqq";
constexpr const char *kSigAwqGptqDown = "pppppppp"
					"uuuuuuuuuuuuu"
					"qqqq";
constexpr const char *kSigAwqGptqGroupGU = "pppppppppppp"
					   "uuuuuuuuuuuuuuuuu"
					   "qqqqqqqq";
constexpr const char *kSigAwqGptqGroupDn = "pppppppp"
					   "uuuuuuuuu"
					   "qqqq";
static_assert(std::char_traits<char>::length(kSigAwqGptqDense) == 18u &&
                      std::char_traits<char>::length(kSigAwqGptqGateUp) == 40u &&
                      std::char_traits<char>::length(kSigAwqGptqDown) == 25u &&
                      std::char_traits<char>::length(kSigAwqGptqGroupGU) == 37u &&
                      std::char_traits<char>::length(kSigAwqGptqGroupDn) == 21u,
              "AwqGptq signature string lengths must match quant_awq_gptq.hip parameter lists");

struct AwqGptqTestSpec {
	uint32_t kind = kAwqGptqKindAwqGemm;
	uint32_t bits = 4u;
	uint32_t gs = 32u;
	PlaneDtype scale_dt = PlaneDtype::F16;
	bool has_qzeros = true;
	bool zero_plus_one = false;
	bool has_gidx = false;
	bool per_exp_gidx = false;
};

uint32_t awq_gptq_test_flags(const AwqGptqTestSpec &s)
{
	uint32_t f = s.kind & kAwqGptqKindMask;
	if (s.has_qzeros)
		f |= kAwqGptqFlagHasQzeros;
	if (s.zero_plus_one)
		f |= kAwqGptqFlagZeroPlusOne;
	if (s.has_gidx)
		f |= kAwqGptqFlagHasGIdx;
	return f;
}

WeightBundle awq_gptq_test_bundle(const AwqGptqTestSpec &s, uint32_t K, uint32_t R,
                                  uint32_t n_exp = 1u)
{
	const uint32_t flags = awq_gptq_test_flags(s);
	const uint32_t ng = K / s.gs;
	const uint32_t pack = 32u / s.bits;
	const size_t s_elem = plane_dtype_bytes(s.scale_dt);

	WeightBundle wb{};
	wb.format = WeightFormat::AwqGptq;
	wb.ggml_type = GgmlType::Unknown;
	wb.n_planes = awq_gptq_expected_n_planes(flags);
	wb.bits = s.bits;
	wb.group_size = s.gs;
	wb.format_flags = flags;
	wb.format_meta[0] = (s.kind == kAwqGptqKindAwqGemv) ? 0u : R;
	wb.format_meta[1] = 0u;
	wb.materialized = false;

	auto set_plane = [&](uint32_t idx, PlaneDtype dt, PlaneLayout lay, uint32_t rb,
	                     uint64_t per_exp, uint64_t exp_str, size_t nbytes) {
		WeightPlane &pl = wb.planes[idx];
		pl.dtype = dt;
		pl.layout = lay;
		pl.row_bytes = rb;
		pl.tile_r = 1u;
		pl.tile_k = 1u;
		pl.tile_row_phase = 0u;
		pl.expert_stride = exp_str;
		pl.nbytes = (nbytes > 0u) ? nbytes : static_cast<size_t>(per_exp * n_exp);
	};

	if (s.kind == kAwqGptqKindAwqGemm) {
		const uint64_t p0_exp = static_cast<uint64_t>(K) * (R / 8u) * 4u;
		const uint64_t p1_exp = static_cast<uint64_t>(ng) * R * s_elem;
		set_plane(0u, PlaneDtype::I32, PlaneLayout::OpaqueBlob, 0u, p0_exp,
		          (n_exp > 1u) ? p0_exp : 0u, 0u);
		set_plane(1u, s.scale_dt, PlaneLayout::OpaqueBlob, 0u, p1_exp,
		          (n_exp > 1u) ? p1_exp : 0u, 0u);
		if (s.has_qzeros) {
			const uint64_t p2_exp = static_cast<uint64_t>(ng) * (R / 8u) * 4u;
			set_plane(2u, PlaneDtype::I32, PlaneLayout::OpaqueBlob, 0u, p2_exp,
			          (n_exp > 1u) ? p2_exp : 0u, 0u);
		}
	} else if (s.kind == kAwqGptqKindAwqGemv) {
		const uint32_t p0_rb = (K / 8u) * 4u;
		const uint32_t p1_rb = ng * static_cast<uint32_t>(s_elem);
		const uint64_t p0_exp = static_cast<uint64_t>(R) * p0_rb;
		const uint64_t p1_exp = static_cast<uint64_t>(R) * p1_rb;
		set_plane(0u, PlaneDtype::I32, PlaneLayout::RowMajor, p0_rb, p0_exp,
		          (n_exp > 1u) ? p0_exp : 0u, 0u);
		set_plane(1u, s.scale_dt, PlaneLayout::RowMajor, p1_rb, p1_exp,
		          (n_exp > 1u) ? p1_exp : 0u, 0u);
		if (s.has_qzeros) {
			const uint32_t p2_rb = (ng / 8u) * 4u;
			const uint64_t p2_exp = static_cast<uint64_t>(R) * p2_rb;
			set_plane(2u, PlaneDtype::I32, PlaneLayout::RowMajor, p2_rb, p2_exp,
			          (n_exp > 1u) ? p2_exp : 0u, 0u);
		}
	} else {
		const uint64_t p0_exp = static_cast<uint64_t>(K / pack) * R * 4u;
		const uint64_t p1_exp = static_cast<uint64_t>(ng) * R * s_elem;
		set_plane(0u, PlaneDtype::I32, PlaneLayout::OpaqueBlob, 0u, p0_exp,
		          (n_exp > 1u) ? p0_exp : 0u, 0u);
		set_plane(1u, s.scale_dt, PlaneLayout::OpaqueBlob, 0u, p1_exp,
		          (n_exp > 1u) ? p1_exp : 0u, 0u);
		if (s.has_qzeros) {
			const uint64_t p2_exp = static_cast<uint64_t>(ng) * (R / pack) * 4u;
			set_plane(2u, PlaneDtype::I32, PlaneLayout::OpaqueBlob, 0u, p2_exp,
			          (n_exp > 1u) ? p2_exp : 0u, 0u);
		}
		if (s.has_gidx) {
			const uint32_t gp = awq_gptq_g_idx_plane(flags);
			const uint64_t gi_exp = static_cast<uint64_t>(K) * 4u;
			const uint64_t gi_str = (n_exp > 1u && s.per_exp_gidx) ? gi_exp : 0u;
			const size_t gi_len = static_cast<size_t>(
				gi_exp * ((n_exp > 1u && s.per_exp_gidx) ? n_exp : 1u));
			set_plane(gp, PlaneDtype::I32, PlaneLayout::InputVec, 0u, gi_exp, gi_str,
			          gi_len);
		}
	}
	return wb;
}

HipWeight awq_gptq_test_weight(const AwqGptqTestSpec &s, uint32_t K, uint32_t R, uintptr_t base)
{
	const WeightBundle wb = awq_gptq_test_bundle(s, K, R, 1u);
	HipWeight w{};
	w.format = wb.format;
	w.type = wb.ggml_type;
	w.n_planes = wb.n_planes;
	w.bits = wb.bits;
	w.group_size = wb.group_size;
	w.format_flags = wb.format_flags;
	w.format_meta[0] = wb.format_meta[0];
	w.format_meta[1] = wb.format_meta[1];
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		w.plane_dtypes[p] = wb.planes[p].dtype;
		w.plane_layouts[p] = wb.planes[p].layout;
		w.bufs[p] = wmma_ptr(base + 0x100u * p);
		w.row_bytes[p] = wb.planes[p].row_bytes;
		w.plane_bytes[p] = wb.planes[p].nbytes;
		w.tile_r[p] = wb.planes[p].tile_r;
		w.tile_k[p] = wb.planes[p].tile_k;
		w.tile_row_phase[p] = 0u;
	}
	w.K = K;
	w.R = R;
	return w;
}

HipExpertWeight awq_gptq_test_expert(const AwqGptqTestSpec &s, uint32_t K, uint32_t R,
                                     uint32_t n_local, uintptr_t base)
{
	const WeightBundle wb = awq_gptq_test_bundle(s, K, R, n_local);
	HipExpertWeight e{};
	e.format = wb.format;
	e.type = wb.ggml_type;
	e.n_planes = wb.n_planes;
	e.bits = wb.bits;
	e.group_size = wb.group_size;
	e.format_flags = wb.format_flags;
	e.format_meta[0] = wb.format_meta[0];
	e.format_meta[1] = wb.format_meta[1];
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl = wb.planes[p];
		e.plane_dtypes[p] = pl.dtype;
		e.plane_layouts[p] = pl.layout;
		e.bufs[p] = wmma_ptr(base + 0x100u * p);
		e.row_bytes[p] = pl.row_bytes;
		e.plane_bytes[p] = pl.nbytes;
		e.tile_r[p] = pl.tile_r;
		e.tile_k[p] = pl.tile_k;
		e.expert_stride[p] = pl.expert_stride;
	}
	e.K = K;
	e.R = R;
	e.n_local = n_local;
	return e;
}

void test_hip_awq_gptq_registry()
{
	std::printf("[test_hip_awq_gptq_registry]\n");

	struct MockLoader {
		std::vector<std::string> names;
		int fail_at = -1;
	};
	auto mock_get_fn = [](void *ctx, const char *name, hipFunction_t &out) -> int {
		auto &ml = *static_cast<MockLoader *>(ctx);
		const int idx = static_cast<int>(ml.names.size());
		if (ml.fail_at == idx)
			return -ENOENT;
		ml.names.emplace_back(name);
		out = reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(idx + 1));
		return 0;
	};

	WmmaCapture cap;
	int dummy = 0;
	const uint64_t dummy_p = reinterpret_cast<uintptr_t>(&dummy);
	HipQuantLaunchCtx lc{};
	lc.ctx = &cap;
	lc.dummy_buf = &dummy;
	lc.launch_kernel = wmma_capture_launch;
	auto with_path = [&](MatmulPath p) {
		HipQuantLaunchCtx c = lc;
		c.matmul_path = p;
		return c;
	};

	static const char *const kAwqGptqSymbols[6] = {
		"matmul_awq_gptq_gemv",
		"matmul_awq_gptq_wmma",
		"moe_gate_up_swiglu_awq_gptq",
		"moe_down_weighted_reduce_awq_gptq",
		"moe_grouped_gate_up_swiglu_awq_gptq_wmma",
		"moe_grouped_down_awq_gptq_wmma",
	};

	const AwqGptqTestSpec sp_awq_gemm{
		kAwqGptqKindAwqGemm, 4u, 32u, PlaneDtype::F16, true, false, false, false};
	const AwqGptqTestSpec sp_awq_gemv{
		kAwqGptqKindAwqGemv, 4u, 16u, PlaneDtype::BF16, true, false, false, false};
	const AwqGptqTestSpec sp_gptq4_v1_no_gi{
		kAwqGptqKindGptq, 4u, 32u, PlaneDtype::F16, true, true, false, false};
	const AwqGptqTestSpec sp_gptq4_v1_gi{
		kAwqGptqKindGptq, 4u, 32u, PlaneDtype::F32, true, true, true, false};
	const AwqGptqTestSpec sp_gptq4_v2_sym{
		kAwqGptqKindGptq, 4u, 32u, PlaneDtype::BF16, false, false, false, false};
	const AwqGptqTestSpec sp_gptq8_gi{
		kAwqGptqKindGptq, 8u, 32u, PlaneDtype::F16, true, false, true, true};

	/* 1. Registry presence, symbol table order, and capabilities */
	HipQuantRegistry reg;
	MockLoader loader;
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);
	cap.names = &loader.names;

	CHECK(reg.find(WeightFormat::AwqGptq) != nullptr);
	CHECK(std::strcmp(reg.find(WeightFormat::AwqGptq)->name, "awq_gptq") == 0);
	CHECK(reg.supports_grouped_moe(WeightFormat::AwqGptq));
	CHECK(!reg.supports_matmul_blocks(WeightFormat::AwqGptq));
	for (size_t i = 0u; i < 6u; i++)
		CHECK_EQ_STR(loader.names[kSymAwqGptq + i], kAwqGptqSymbols[i]);

	/* 2. Symbol-load rollback across all AwqGptq slots + reset() */
	void *const x_ptr = wmma_ptr(0xA000u);
	void *const y_ptr = wmma_ptr(0xC000u);
	const HipWeight fw = awq_gptq_test_weight(sp_gptq4_v1_gi, 64u, 80u, 0x1000u);
	auto awq_gptq_unloaded = [&](const HipQuantRegistry &r) -> bool {
		cap.launches.clear();
		bool ok = true;
		ok = ok && r.launch_matmul(lc, x_ptr, 1u, fw, nullptr, y_ptr) < 0;
		ok = ok && r.launch_matmul(lc, x_ptr, 8u, fw, nullptr, y_ptr) < 0;
		const HipExpertWeight fe =
			awq_gptq_test_expert(sp_gptq4_v1_gi, 64u, 64u, 4u, 0x2000u);
		ok = ok && r.launch_moe_gate_up(lc, x_ptr, fe, fe, false, wmma_ptr(0xD000u),
		                                wmma_ptr(0xE000u), 2u, 64u, 64u, 2u, 0u, 4u) < 0;
		ok = ok && r.launch_moe_down(lc, wmma_ptr(0xE000u), fe, wmma_ptr(0xD000u),
		                             wmma_ptr(0xF000u), wmma_ptr(0x9000u), 2u, 64u, 64u, 2u,
		                             0u, 4u) < 0;
		ok = ok && r.launch_moe_grouped_gate_up(lc, wmma_ptr(0x5000u), fe, fe, false,
		                                        wmma_ptr(0x6000u), wmma_ptr(0x7000u),
		                                        wmma_ptr(0x8000u), 4u, 64u, 64u) < 0;
		ok = ok && r.launch_moe_grouped_down(lc, wmma_ptr(0x8000u), fe, wmma_ptr(0x6000u),
		                                     wmma_ptr(0x7000u), wmma_ptr(0x9000u), 4u, 64u,
		                                     64u) < 0;
		ok = ok && !r.supports_grouped_moe_layer(fe, fe, false, fe);
		return ok && cap.launches.empty();
	};
	for (size_t slot = kSymAwqGptq; slot < kSymTotal; slot++) {
		HipQuantRegistry r;
		MockLoader fl;
		fl.fail_at = static_cast<int>(slot);
		CHECK(r.load_functions(&fl, mock_get_fn) == -ENOENT);
		CHECK(fl.names.size() == slot);
		CHECK(awq_gptq_unloaded(r));
	}
	reg.reset();
	CHECK(awq_gptq_unloaded(reg));
	loader.names.clear();
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);

	/* 3. Bundle validation (dense + 3D experts + materialized g_idx bounds + negative cases) */
	{
		for (const AwqGptqTestSpec &sp : {sp_awq_gemm, sp_awq_gemv, sp_gptq4_v1_no_gi,
		                                  sp_gptq4_v1_gi, sp_gptq4_v2_sym, sp_gptq8_gi}) {
			const uint32_t K = (sp.kind == kAwqGptqKindAwqGemv) ? 128u : 64u;
			const uint32_t R = 48u;
			CHECK(reg.validate_bundle(awq_gptq_test_bundle(sp, K, R, 1u), K, R,
			                          false) == 0);
			CHECK(reg.validate_bundle(awq_gptq_test_bundle(sp, K, R, 4u), K, R, true) ==
			      0);
		}
		/* Negative geometry / metadata / g_idx checks */
		{
			WeightBundle bad = awq_gptq_test_bundle(sp_awq_gemm, 64u, 48u, 1u);
			bad.format_meta[0] = 40u; /* R mismatch */
			CHECK(reg.validate_bundle(bad, 64u, 48u, false) == -EINVAL);
			bad = awq_gptq_test_bundle(sp_awq_gemv, 128u, 48u, 1u);
			bad.format_meta[0] = 48u; /* AwqGemv requires format_meta[0] == 0 */
			CHECK(reg.validate_bundle(bad, 128u, 48u, false) == -EINVAL);
			bad = awq_gptq_test_bundle(sp_awq_gemm, 64u, 48u, 1u);
			bad.format_meta[1] = 1u; /* reserved meta must be 0 */
			CHECK(reg.validate_bundle(bad, 64u, 48u, false) == -EINVAL);
			bad = awq_gptq_test_bundle(sp_awq_gemm, 64u, 48u, 1u);
			bad.format_flags |= kAwqGptqFlagHasGIdx; /* AwqGemm cannot have g_idx */
			CHECK(reg.validate_bundle(bad, 64u, 48u, false) == -EINVAL);
			bad = awq_gptq_test_bundle(sp_gptq4_v2_sym, 64u, 48u, 1u);
			bad.format_flags |=
				kAwqGptqFlagZeroPlusOne; /* zero_plus_one requires qzeros */
			CHECK(reg.validate_bundle(bad, 64u, 48u, false) == -EINVAL);

			/* Materialized g_idx out-of-range rejected */
			std::vector<int32_t> p0(8u * 48u, 0);
			std::vector<float> p1(2u * 48u, 1.0f);
			std::vector<int32_t> p2(2u * 6u, 0);
			std::vector<int32_t> gi(64u, 0);
			WeightBundle mat = awq_gptq_test_bundle(sp_gptq4_v1_gi, 64u, 48u, 1u);
			mat.materialized = true;
			mat.planes[0].data = reinterpret_cast<const uint8_t *>(p0.data());
			mat.planes[1].data = reinterpret_cast<const uint8_t *>(p1.data());
			mat.planes[2].data = reinterpret_cast<const uint8_t *>(p2.data());
			mat.planes[3].data = reinterpret_cast<const uint8_t *>(gi.data());
			CHECK(reg.validate_bundle(mat, 64u, 48u, false) == 0);
			gi[17] = 2; /* >= ng (64 / 32 = 2) */
			CHECK(reg.validate_bundle(mat, 64u, 48u, false) == -EINVAL);
			gi[17] = -1;
			CHECK(reg.validate_bundle(mat, 64u, 48u, false) == -EINVAL);
		}
	}

	/* 4. launch_embed and launch_matmul_blocks return -ENOTSUP */
	{
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, fw, wmma_ptr(0x400u), wmma_ptr(0x300u), 2u, 64u, -1) ==
		      -ENOTSUP);
		CHECK(reg.launch_matmul_blocks(lc, x_ptr, 1u, fw, y_ptr, 80u, 1u, wmma_ptr(0xD100u),
		                               wmma_ptr(0xD200u), wmma_ptr(0xD300u), 1u,
		                               false) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	/* 5. Dense GEMV & WMMA routing + exact args across all AWQ/GPTQ variants */
	{
		cap.sig = kSigAwqGptqDense;
		for (const AwqGptqTestSpec &sp : {sp_awq_gemm, sp_awq_gemv, sp_gptq4_v1_no_gi,
		                                  sp_gptq4_v1_gi, sp_gptq4_v2_sym, sp_gptq8_gi}) {
			const uint32_t K = (sp.kind == kAwqGptqKindAwqGemv) ? 128u : 64u;
			const uint32_t R = 72u; /* multiple of 8 (AwqGemm/Gptq), unaligned to 64 */
			const HipWeight w = awq_gptq_test_weight(sp, K, R, 0x1000u);
			const uint64_t qz_addr = sp.has_qzeros ? (0x1000u + 0x200u) : dummy_p;
			const uint64_t gi_addr =
				sp.has_gidx
					? (0x1000u + 0x100u * awq_gptq_g_idx_plane(w.format_flags))
					: dummy_p;
			const uint32_t z_rb = sp.has_qzeros ? w.row_bytes[2] : 0u;
			auto args = [&](uint32_t n, bool bias) -> std::vector<uint64_t> {
				return {0xA000u,
				        0x1000u,
				        0x1100u,
				        qz_addr,
				        gi_addr,
				        bias ? 0xB000u : dummy_p,
				        0xC000u,
				        n,
				        K,
				        R,
				        w.bits,
				        w.group_size,
				        static_cast<uint32_t>(w.plane_dtypes[1]),
				        w.format_flags,
				        w.row_bytes[0],
				        w.row_bytes[1],
				        z_rb,
				        bias ? 1u : 0u};
			};
			for (uint32_t n : {1u, 4u, 7u}) {
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, n, w, wmma_ptr(0xB000u),
				                        y_ptr) == 0);
				CHECK(wmma_expect_launch(cap, "matmul_awq_gptq_gemv", (R + 3u) / 4u,
				                         n, 128u, args(n, true)));
			}
			for (uint32_t n : {8u, 16u, 64u, 65u}) {
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, n, w, nullptr, y_ptr) == 0);
				CHECK(wmma_expect_launch(cap, "matmul_awq_gptq_wmma",
				                         (R + 63u) / 64u, (n + 63u) / 64u, 128u,
				                         args(n, false)));
			}
		}

		/* Explicit MatmulPath overrides: Scalar -> GEMV, Wmma -> WMMA, Mpp -> -ENOTSUP for n >= 8 */
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Scalar), x_ptr, 64u, fw, nullptr,
		                        y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_awq_gptq_gemv" &&
		      cap.launches[0].gx == (fw.R + 3u) / 4u && cap.launches[0].gy == 64u);
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Wmma), x_ptr, 8u, fw, nullptr,
		                        y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_awq_gptq_wmma" &&
		      cap.launches[0].gx == 2u && cap.launches[0].gy == 1u);
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 8u, fw, nullptr,
		                        y_ptr) == -ENOTSUP);
		CHECK(cap.launches.empty());
		CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 7u, fw, nullptr,
		                        y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_awq_gptq_gemv");

		/* Guards */
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, x_ptr, 0u, fw, nullptr, y_ptr) == 0);
		CHECK(reg.launch_matmul(lc, nullptr, 4u, fw, nullptr, y_ptr) == -EINVAL);
		CHECK(reg.launch_matmul(lc, x_ptr, 4u, fw, nullptr, nullptr) == -EINVAL);
		HipWeight bad_w = fw;
		bad_w.bufs[3] = nullptr;
		CHECK(reg.launch_matmul(lc, x_ptr, 4u, bad_w, nullptr, y_ptr) == -EINVAL);
		CHECK(cap.launches.empty());

		/* Row-sliced 2D AwqGemv regression (simulates HipBackend::upload_matrix_row_ranges) */
		{
			const uint32_t K = 128u;
			const uint32_t R_parent = 96u;
			WeightBundle parent_wb = awq_gptq_test_bundle(sp_awq_gemv, K, R_parent, 1u);
			CHECK(parent_wb.format_meta[0] == 0u);
			std::vector<uint8_t> p0_buf(parent_wb.planes[0].nbytes, 0u);
			std::vector<uint8_t> p1_buf(parent_wb.planes[1].nbytes, 0u);
			std::vector<uint8_t> p2_buf(parent_wb.planes[2].nbytes, 0u);
			parent_wb.materialized = true;
			parent_wb.planes[0].data = p0_buf.data();
			parent_wb.planes[1].data = p1_buf.data();
			parent_wb.planes[2].data = p2_buf.data();
			CHECK(reg.validate_bundle(parent_wb, K, R_parent, false) == 0);

			const uint32_t slice_rows[2] = {32u, 64u};
			uint64_t row_off = 0u;
			for (uint32_t s = 0u; s < 2u; s++) {
				size_t offs[kMaxWeightPlanes]{};
				size_t bytes[kMaxWeightPlanes]{};
				uint16_t phases[kMaxWeightPlanes]{};
				for (uint32_t p = 0u; p < parent_wb.n_planes; p++) {
					CHECK(weight_plane_row_slice_span(
						      parent_wb.planes[p], R_parent, row_off,
						      slice_rows[s], offs[p], bytes[p],
						      &phases[p]) == 0);
				}
				const WeightBundle wb_slice =
					make_sliced_weight_bundle(parent_wb, offs, bytes, phases);
				CHECK(wb_slice.format_meta[0] == 0u);
				CHECK(reg.validate_bundle(wb_slice, K, slice_rows[s], false) == 0);

				WeightBundle wb_bad = wb_slice;
				wb_bad.format_meta[0] = R_parent;
				CHECK(reg.validate_bundle(wb_bad, K, slice_rows[s], false) ==
				      -EINVAL);
				wb_bad.format_meta[0] = slice_rows[s];
				CHECK(reg.validate_bundle(wb_bad, K, slice_rows[s], false) ==
				      -EINVAL);

				HipWeight hw_slice{};
				hw_slice.format = wb_slice.format;
				hw_slice.type = wb_slice.ggml_type;
				hw_slice.n_planes = wb_slice.n_planes;
				hw_slice.bits = wb_slice.bits;
				hw_slice.group_size = wb_slice.group_size;
				hw_slice.format_flags = wb_slice.format_flags;
				hw_slice.format_meta[0] = wb_slice.format_meta[0];
				hw_slice.format_meta[1] = wb_slice.format_meta[1];
				hw_slice.K = K;
				hw_slice.R = slice_rows[s];
				for (uint32_t p = 0u; p < wb_slice.n_planes; p++) {
					hw_slice.plane_dtypes[p] = wb_slice.planes[p].dtype;
					hw_slice.plane_layouts[p] = wb_slice.planes[p].layout;
					hw_slice.bufs[p] = wmma_ptr(0x2000u + 0x100u * p);
					hw_slice.row_bytes[p] = wb_slice.planes[p].row_bytes;
					hw_slice.plane_bytes[p] = bytes[p];
					hw_slice.tile_r[p] = wb_slice.planes[p].tile_r;
					hw_slice.tile_k[p] = wb_slice.planes[p].tile_k;
					hw_slice.tile_row_phase[p] = phases[p];
				}

				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, 1u, hw_slice, nullptr, y_ptr) ==
				      0);
				CHECK(cap.launches.size() == 1u &&
				      cap.launches[0].name == "matmul_awq_gptq_gemv" &&
				      cap.launches[0].args[9] == slice_rows[s]);
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, 8u, hw_slice, nullptr, y_ptr) ==
				      0);
				CHECK(cap.launches.size() == 1u &&
				      cap.launches[0].name == "matmul_awq_gptq_wmma" &&
				      cap.launches[0].args[9] == slice_rows[s]);

				HipWeight hw_bad = hw_slice;
				hw_bad.format_meta[0] = R_parent;
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, 1u, hw_bad, nullptr, y_ptr) ==
				      -EINVAL);
				hw_bad.format_meta[0] = slice_rows[s];
				CHECK(reg.launch_matmul(lc, x_ptr, 1u, hw_bad, nullptr, y_ptr) ==
				      -EINVAL);
				CHECK(cap.launches.empty());

				row_off += slice_rows[s];
			}
		}
	}

	/* 6. MoE decode (separate mixed variants, fused gate_up, shared vs per-expert g_idx) */
	{
		const uint32_t d_model = 128u, d_ff = 96u, top_k = 2u, n_tokens = 3u;
		void *const ids = wmma_ptr(0xD000u), *const act = wmma_ptr(0xE000u);
		void *const wts = wmma_ptr(0xF000u), *const out = wmma_ptr(0x9000u);
		const HipExpertWeight g_v1 =
			awq_gptq_test_expert(sp_gptq4_v1_gi, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u_gemm =
			awq_gptq_test_expert(sp_awq_gemm, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight d_q8 =
			awq_gptq_test_expert(sp_gptq8_gi, d_ff, d_model, 4u, 0x4000u);
		const HipExpertWeight d_sym =
			awq_gptq_test_expert(sp_gptq4_v2_sym, d_ff, d_model, 4u, 0x4800u);
		CHECK(g_v1.expert_stride[3] == 0u);
		CHECK(d_q8.expert_stride[3] == static_cast<uint64_t>(d_ff) * 4u);

		cap.sig = kSigAwqGptqGateUp;
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g_v1, u_gemm, false, ids, act, n_tokens,
		                             d_model, d_ff, top_k, 1u, 3u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_awq_gptq", (d_ff + 3u) / 4u,
		                         n_tokens * top_k, 128u,
		                         {0xA000u,
		                          0x2000u,
		                          0x2100u,
		                          0x2200u,
		                          0x2300u,
		                          0x3000u,
		                          0x3100u,
		                          0x3200u,
		                          dummy_p,
		                          0xD000u,
		                          0xE000u,
		                          n_tokens,
		                          d_model,
		                          d_ff,
		                          top_k,
		                          1u,
		                          3u,
		                          0u,
		                          g_v1.bits,
		                          g_v1.group_size,
		                          static_cast<uint32_t>(g_v1.plane_dtypes[1]),
		                          g_v1.format_flags,
		                          g_v1.row_bytes[0],
		                          g_v1.row_bytes[1],
		                          g_v1.row_bytes[2],
		                          u_gemm.bits,
		                          u_gemm.group_size,
		                          static_cast<uint32_t>(u_gemm.plane_dtypes[1]),
		                          u_gemm.format_flags,
		                          u_gemm.row_bytes[0],
		                          u_gemm.row_bytes[1],
		                          u_gemm.row_bytes[2],
		                          g_v1.expert_stride[0],
		                          g_v1.expert_stride[1],
		                          g_v1.expert_stride[2],
		                          0u,
		                          u_gemm.expert_stride[0],
		                          u_gemm.expert_stride[1],
		                          u_gemm.expert_stride[2],
		                          0u}));

		/* Fused gate+up AwqGemv */
		const HipExpertWeight gf_gemv =
			awq_gptq_test_expert(sp_awq_gemv, d_model, 2u * d_ff, 4u, 0x2400u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, gf_gemv, gf_gemv, true, ids, act, n_tokens,
		                             d_model, d_ff, top_k, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "moe_gate_up_swiglu_awq_gptq" &&
		      cap.launches[0].args[17] == 1u);

		/* MoE down: GPTQ 8-bit with per-expert g_idx (stride = d_ff * 4) + GPTQ 4-bit v2 symmetric */
		cap.sig = kSigAwqGptqDown;
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, act, d_q8, ids, wts, out, n_tokens, d_model, d_ff,
		                          top_k, 0u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_down_weighted_reduce_awq_gptq",
		                         (d_model + 3u) / 4u, n_tokens, 128u,
		                         {0xE000u,
		                          0x4000u,
		                          0x4100u,
		                          0x4200u,
		                          0x4300u,
		                          0xD000u,
		                          0xF000u,
		                          0x9000u,
		                          n_tokens,
		                          d_model,
		                          d_ff,
		                          top_k,
		                          0u,
		                          4u,
		                          d_q8.bits,
		                          d_q8.group_size,
		                          static_cast<uint32_t>(d_q8.plane_dtypes[1]),
		                          d_q8.format_flags,
		                          d_q8.row_bytes[0],
		                          d_q8.row_bytes[1],
		                          d_q8.row_bytes[2],
		                          d_q8.expert_stride[0],
		                          d_q8.expert_stride[1],
		                          d_q8.expert_stride[2],
		                          d_q8.expert_stride[3]}));

		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, act, d_sym, ids, wts, out, n_tokens, d_model, d_ff,
		                          top_k, 2u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_down_weighted_reduce_awq_gptq",
		                         (d_model + 3u) / 4u, n_tokens, 128u,
		                         {0xE000u,
		                          0x4800u,
		                          0x4900u,
		                          dummy_p,
		                          dummy_p,
		                          0xD000u,
		                          0xF000u,
		                          0x9000u,
		                          n_tokens,
		                          d_model,
		                          d_ff,
		                          top_k,
		                          2u,
		                          4u,
		                          d_sym.bits,
		                          d_sym.group_size,
		                          static_cast<uint32_t>(d_sym.plane_dtypes[1]),
		                          d_sym.format_flags,
		                          d_sym.row_bytes[0],
		                          d_sym.row_bytes[1],
		                          0u,
		                          d_sym.expert_stride[0],
		                          d_sym.expert_stride[1],
		                          0u,
		                          0u}));

		/* Guards */
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g_v1, u_gemm, false, ids, act, n_tokens,
		                             d_model, d_ff, top_k, 0u, 5u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, act, d_q8, ids, wts, out, n_tokens, d_model, d_ff,
		                          top_k, 3u, 2u) == -EINVAL);
		const HipExpertWeight ggml_up =
			wmma_ggml_expert(GgmlType::F32, d_model, d_ff, 4u, 0x3000u);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g_v1, ggml_up, false, ids, act, n_tokens,
		                             d_model, d_ff, top_k, 0u, 4u) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	/* 7. Token-grouped MoE prefill WMMA + per-layer grouped veto */
	{
		const uint32_t d_model = 128u, d_ff = 96u, max_tiles = 5u;
		void *const sorted_x = wmma_ptr(0x5000u), *const tile_map = wmma_ptr(0x6000u);
		void *const tile_cnt = wmma_ptr(0x7000u), *const act = wmma_ptr(0x8000u),
			    *const out = wmma_ptr(0x9000u);
		const HipExpertWeight g =
			awq_gptq_test_expert(sp_gptq4_v1_gi, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u =
			awq_gptq_test_expert(sp_awq_gemv, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight d =
			awq_gptq_test_expert(sp_gptq8_gi, d_ff, d_model, 4u, 0x4000u);
		const HipExpertWeight gf =
			awq_gptq_test_expert(sp_awq_gemm, d_model, 2u * d_ff, 4u, 0x2000u);

		CHECK(reg.supports_grouped_moe_layer(g, u, false, d));
		CHECK(reg.supports_grouped_moe_layer(gf, gf, true, d));
		CHECK(!reg.supports_grouped_moe_layer(
			g, awq_gptq_test_expert(sp_awq_gemv, d_model, 64u, 4u, 0x3000u), false, d));
		CHECK(!reg.supports_grouped_moe_layer(
			g, u, false, awq_gptq_test_expert(sp_gptq8_gi, 64u, d_model, 4u, 0x4000u)));
		{
			HipExpertWeight odd_fused =
				awq_gptq_test_expert(sp_awq_gemv, d_model, 65u, 4u, 0x2000u);
			CHECK(!reg.supports_grouped_moe_layer(odd_fused, odd_fused, true, d));
		}

		cap.sig = kSigAwqGptqGroupGU;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt,
		                                     act, max_tiles, d_model, d_ff) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_awq_gptq_wmma",
		                         (d_ff + 63u) / 64u, max_tiles, 128u,
		                         {0x5000u,
		                          0x2000u,
		                          0x2100u,
		                          0x2200u,
		                          0x2300u,
		                          0x3000u,
		                          0x3100u,
		                          0x3200u,
		                          dummy_p,
		                          0x6000u,
		                          0x7000u,
		                          0x8000u,
		                          d_model,
		                          d_ff,
		                          0u,
		                          g.bits,
		                          g.group_size,
		                          static_cast<uint32_t>(g.plane_dtypes[1]),
		                          g.format_flags,
		                          g.row_bytes[0],
		                          g.row_bytes[1],
		                          g.row_bytes[2],
		                          u.bits,
		                          u.group_size,
		                          static_cast<uint32_t>(u.plane_dtypes[1]),
		                          u.format_flags,
		                          u.row_bytes[0],
		                          u.row_bytes[1],
		                          u.row_bytes[2],
		                          g.expert_stride[0],
		                          g.expert_stride[1],
		                          g.expert_stride[2],
		                          0u,
		                          u.expert_stride[0],
		                          u.expert_stride[1],
		                          u.expert_stride[2],
		                          0u}));

		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, gf, gf, true, tile_map, tile_cnt,
		                                     act, max_tiles, d_model, d_ff) == 0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "moe_grouped_gate_up_swiglu_awq_gptq_wmma" &&
		      cap.launches[0].args[14] == 1u);

		cap.sig = kSigAwqGptqGroupDn;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out, max_tiles,
		                                  d_ff, d_model) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_down_awq_gptq_wmma",
		                         (d_model + 63u) / 64u, max_tiles, 128u,
		                         {0x8000u,
		                          0x4000u,
		                          0x4100u,
		                          0x4200u,
		                          0x4300u,
		                          0x6000u,
		                          0x7000u,
		                          0x9000u,
		                          d_ff,
		                          d_model,
		                          d.bits,
		                          d.group_size,
		                          static_cast<uint32_t>(d.plane_dtypes[1]),
		                          d.format_flags,
		                          d.row_bytes[0],
		                          d.row_bytes[1],
		                          d.row_bytes[2],
		                          d.expert_stride[0],
		                          d.expert_stride[1],
		                          d.expert_stride[2],
		                          d.expert_stride[3]}));

		/* Scalar / Mpp rejected for grouped MoE */
		cap.launches.clear();
		for (MatmulPath p : {MatmulPath::Scalar, MatmulPath::Mpp}) {
			CHECK(reg.launch_moe_grouped_gate_up(with_path(p), sorted_x, g, u, false,
			                                     tile_map, tile_cnt, act, max_tiles,
			                                     d_model, d_ff) == -ENOTSUP);
			CHECK(reg.launch_moe_grouped_down(with_path(p), act, d, tile_map, tile_cnt,
			                                  out, max_tiles, d_ff,
			                                  d_model) == -ENOTSUP);
		}
		CHECK(cap.launches.empty());
	}

	/* 8. Direct hip_awq_gptq_quant_ops() partial load rollback */
	{
		const HipQuantOps &ops = hip_awq_gptq_quant_ops();
		CHECK(ops.format == WeightFormat::AwqGptq);
		CHECK(std::strcmp(ops.name, "awq_gptq") == 0);
		auto empty = [](const AwqGptqHipState &s) -> bool {
			return !s.fn_gemv && !s.fn_wmma && !s.fn_moe_gu && !s.fn_moe_down &&
			       !s.fn_moe_grouped_gu_wmma && !s.fn_moe_grouped_down_wmma;
		};
		AwqGptqHipState st{};
		MockLoader ok;
		CHECK(ops.load_functions(&st, &ok, mock_get_fn, nullptr) == 0);
		CHECK(ok.names.size() == 6u);
		for (size_t i = 0u; i < 6u; i++)
			CHECK_EQ_STR(ok.names[i], kAwqGptqSymbols[i]);
		for (int slot = 0; slot < 6; slot++) {
			MockLoader fl;
			AwqGptqHipState again = st;
			fl.fail_at = slot;
			CHECK(ops.load_functions(&again, &fl, mock_get_fn, nullptr) == -ENOENT);
			CHECK(empty(again));
		}
		ops.reset(&st, nullptr);
		CHECK(empty(st));
	}
}

/* Native FITQ v1.0 (Packed t2..t6, Plain8, Int8Row, PackedRow, uniform & mixed MoE) HIP handler & registry tests */
void test_hip_fitq_registry()
{
	std::printf("[test_hip_fitq_registry]\n");

	static const char *const kFitqSymbols[17] = {
		"fitq_rotate_in",
		"fitq_rotate_out",
		"embed_lookup_fitq_int8row",
		"embed_lookup_fitq_packedrow",
		"matmul_fitq_gemv",
		"matmul_fitq_wmma",
		"fitq_rotate_in_moe",
		"moe_gate_up_gemv_fitq",
		"moe_gate_up_swiglu_fitq",
		"moe_down_gemv_fitq",
		"moe_down_weighted_reduce_fitq",
		"fitq_rotate_in_grouped",
		"moe_grouped_gate_up_fitq_wmma",
		"moe_grouped_gate_up_swiglu_epilogue_fitq",
		"moe_grouped_down_fitq_wmma",
		"fitq_rotate_out_grouped",
		"moe_grouped_down_fitq_wmma_acc_i32",
	};

	/* INT8-activation group (--fast-prefill), requested after the 17 base symbols (mandatory). */
	static const char *const kFitqA8Symbols[3] = {
		"matmul_fitq_wmma_a8",
		"moe_grouped_gate_up_fitq_wmma_a8",
		"moe_grouped_down_fitq_wmma_a8",
	};

	struct MockLoader {
		std::vector<std::string> names;
		int                      fail_at = -1;
	};
	auto mock_get_fn = [](void *ctx, const char *name, hipFunction_t &out) -> int {
		auto *l = static_cast<MockLoader *>(ctx);
		if (l->fail_at >= 0 && static_cast<int>(l->names.size()) == l->fail_at)
			return -ENOENT;
		l->names.emplace_back(name);
		out = reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(l->names.size()));
		return 0;
	};

	struct FakeDevCtx {
		int  allocs     = 0;
		int  dev_allocs = 0;
		int  frees      = 0;
		bool fail_alloc = false;
	};
	auto fake_alloc_upload = [](void *raw, const void *src, size_t nbytes, void *&out_dev) -> int {
		auto *c = static_cast<FakeDevCtx *>(raw);
		if (c->fail_alloc || !src || nbytes == 0u)
			return -ENOMEM;
		c->allocs++;
		out_dev = reinterpret_cast<void *>(
			static_cast<uintptr_t>(0xD00000u + static_cast<uintptr_t>(c->allocs) * 0x1000u));
		return 0;
	};
	auto fake_alloc_dev = [](void *raw, size_t nbytes, void *&out_dev) -> int {
		auto *c = static_cast<FakeDevCtx *>(raw);
		if (c->fail_alloc || nbytes == 0u)
			return -ENOMEM;
		c->allocs++;
		c->dev_allocs++;
		out_dev = reinterpret_cast<void *>(
			static_cast<uintptr_t>(0xE00000u + static_cast<uintptr_t>(c->allocs) * 0x1000u));
		return 0;
	};
	auto fake_free_dev = [](void *raw, void *ptr) {
		auto *c = static_cast<FakeDevCtx *>(raw);
		if (ptr)
			c->frees++;
	};

	struct FitqLaunchRec {
		std::string           name;
		unsigned int          gx = 0u, gy = 0u, gz = 0u;
		unsigned int          bx = 0u, by = 0u, bz = 0u;
		unsigned int          shared = 0u;
		std::vector<uint64_t> args;
	};
	struct FitqCapture {
		const MockLoader          *loader = nullptr;
		std::vector<FitqLaunchRec> launches;
		std::string                fail_name; /* a launch of this kernel fails with -EIO and is not recorded */
	};
	auto fitq_capture_launch = [](void *ctx,
				      hipFunction_t fn,
				      unsigned int gx, unsigned int gy, unsigned int gz,
				      unsigned int bx, unsigned int by, unsigned int bz,
				      unsigned int shared_bytes,
				      void **params) -> int {
		auto           &cap = *static_cast<FitqCapture *>(ctx);
		const uintptr_t h   = reinterpret_cast<uintptr_t>(fn);
		const std::string name =
			(cap.loader && h >= 1u && h <= cap.loader->names.size())
				? cap.loader->names[h - 1u]
				: std::string("<unknown>");
		if (!cap.fail_name.empty() && name == cap.fail_name)
			return -EIO;
		const char *sig = "";
		if (name == "fitq_rotate_in")
			sig = "pppuuuu";
		else if (name == "fitq_rotate_out")
			sig = "pppuuuuu";
		else if (name == "embed_lookup_fitq_int8row")
			sig = "ppppuuuuu";
		else if (name == "embed_lookup_fitq_packedrow")
			sig = "ppppuuuuuuu";
		else if (name == "matmul_fitq_gemv")
			sig = "pppppuuuuuuuuuu";
		else if (name == "matmul_fitq_wmma")
			sig = "pppppuuuuuuuuuu";
		else if (name == "fitq_rotate_in_moe")
			sig = "pppppqq" "uuuuuuuuuu";
		else if (name == "moe_gate_up_gemv_fitq")
			sig = "pppppppqqqq" "uuuuuuuuuuuuuuuuuu";
		else if (name == "moe_gate_up_swiglu_fitq")
			sig = "pppppppqqqq" "uuuuuuuuu";
		else if (name == "moe_down_gemv_fitq")
			sig = "pppppqq" "uuuuuuuuuuuu";
		else if (name == "moe_down_weighted_reduce_fitq")
			sig = "ppppppqq" "uuuuuuu";
		else if (name == "fitq_rotate_in_grouped")
			sig = "ppppppqq" "uuuu";
		else if (name == "moe_grouped_gate_up_fitq_wmma")
			sig = "pppppppppqqqq" "uuuuuuuuuuuu";
		else if (name == "moe_grouped_gate_up_swiglu_epilogue_fitq")
			sig = "ppppppppqqqq" "uuuu";
		else if (name == "moe_grouped_down_fitq_wmma")
			sig = "ppppppqq" "uuuuuu";
		else if (name == "fitq_rotate_out_grouped")
			sig = "pppppqq" "uu";
		else if (name == "moe_grouped_down_fitq_wmma_acc_i32")
			sig = "pppppppppp" "qq" "uuuuuuu";
		else if (name == "matmul_fitq_wmma_a8")
			sig = "pppppuuuuuuuuuu";
		else if (name == "moe_grouped_gate_up_fitq_wmma_a8")
			sig = "pppppppppqqqq" "uuuuuuuuuuuu";
		else if (name == "moe_grouped_down_fitq_wmma_a8")
			sig = "ppppppqq" "uuuuuu";

		FitqLaunchRec rec;
		rec.name   = name;
		rec.gx     = gx;
		rec.gy     = gy;
		rec.gz     = gz;
		rec.bx     = bx;
		rec.by     = by;
		rec.bz     = bz;
		rec.shared = shared_bytes;
		for (size_t i = 0u; sig[i] != '\0'; i++) {
			if (sig[i] == 'p')
				rec.args.push_back(reinterpret_cast<uintptr_t>(*static_cast<void *const *>(params[i])));
			else if (sig[i] == 'u')
				rec.args.push_back(*static_cast<const uint32_t *>(params[i]));
			else
				rec.args.push_back(*static_cast<const uint64_t *>(params[i]));
		}
		cap.launches.push_back(std::move(rec));
		return 0;
	};

	auto fptr = [](uintptr_t v) -> void * { return reinterpret_cast<void *>(v); };
	auto uptr = [](uintptr_t v) -> uint64_t { return static_cast<uint64_t>(v); };
	auto f32_bits = [](float f) -> uint32_t {
		uint32_t u = 0u;
		std::memcpy(&u, &f, sizeof(u));
		return u;
	};

	/* 1. Built-in WeightFormat::Fitq registration + kMaxEntries saturation (7 built-in + 9 custom = 16, 17th => -ENOSPC) */
	{
		HipQuantRegistry r;
		const HipQuantOps *found = r.find(WeightFormat::Fitq);
		CHECK(found != nullptr);
		CHECK_EQ_STR(found->name, "fitq");
		CHECK(r.supports_grouped_moe(WeightFormat::Fitq));

		auto noop_load  = [](void *, void *, HipQuantGetFn, const HipQuantDeviceOps *) { return 0; };
		auto noop_reset = [](void *, const HipQuantDeviceOps *) {};
		auto noop_val   = [](const WeightBundle &, uint32_t, uint32_t, bool) { return 0; };
		auto noop_emb   = [](const void *, const HipQuantLaunchCtx &, const HipWeight &, void *, void *,
				     uint32_t, uint32_t, int32_t) { return 0; };
		auto noop_mm    = [](const void *, const HipQuantLaunchCtx &, void *, uint32_t, const HipWeight &,
				     void *, void *) { return 0; };
		auto noop_gu    = [](const void *, const HipQuantLaunchCtx &, void *, const HipExpertWeight &,
				     const HipExpertWeight &, bool, void *, void *, uint32_t, uint32_t, uint32_t,
				     uint32_t, uint32_t, uint32_t) { return 0; };
		auto noop_dn    = [](const void *, const HipQuantLaunchCtx &, void *, const HipExpertWeight &,
				     void *, void *, void *, uint32_t, uint32_t, uint32_t, uint32_t,
				     uint32_t, uint32_t) { return 0; };
		auto make_custom = [&](WeightFormat fmt, const char *nm) {
			HipQuantOps o{};
			o.format = fmt;
			o.name   = nm;
			o.load_functions     = noop_load;
			o.reset              = noop_reset;
			o.validate_bundle    = noop_val;
			o.launch_embed       = noop_emb;
			o.launch_matmul      = noop_mm;
			o.launch_moe_gate_up = noop_gu;
			o.launch_moe_down    = noop_dn;
			return o;
		};
		int dummy_st = 0;
		for (uint32_t s = 0u; s < 9u; s++) {
			CHECK(r.register_ops(make_custom(static_cast<WeightFormat>(91u + s), "custom_slot"), &dummy_st) == 0);
		}
		CHECK(r.register_ops(make_custom(static_cast<WeightFormat>(110u), "custom_overflow"), &dummy_st) == -ENOSPC);
	}

	/* 2. Symbol order + lazy prepare_format scratch allocation + partial-failure rollback + zero-leak reset() */
	FakeDevCtx        dev_ctx{};
	HipQuantDeviceOps dev_ops{&dev_ctx, fake_alloc_upload, fake_free_dev, fake_alloc_dev};
	FitqCapture       cap{};
	HipQuantRegistry  reg;
	MockLoader        loader;

	CHECK(reg.load_functions(&loader, mock_get_fn, &dev_ops) == 0);
	CHECK(loader.names.size() == kSymTotal);
	/* Only EXL3 pre-allocates at load_functions(); FITQ allocates lazily on prepare_format(Fitq) via alloc_dev */
	CHECK(dev_ctx.allocs == 1 && dev_ctx.dev_allocs == 0 && dev_ctx.frees == 0);
	CHECK(reg.prepare_format(WeightFormat::Fitq) == 0);
	CHECK(dev_ctx.allocs == 2 && dev_ctx.dev_allocs == 1 && dev_ctx.frees == 0);
	/* Second prepare_format is idempotent; Unknown returns -ENOTSUP; GgmlBlock (null hook) returns 0 */
	CHECK(reg.prepare_format(WeightFormat::Fitq) == 0);
	CHECK(reg.prepare_format(WeightFormat::Unknown) == -ENOTSUP);
	CHECK(reg.prepare_format(WeightFormat::GgmlBlock) == 0);
	CHECK(dev_ctx.allocs == 2 && dev_ctx.dev_allocs == 1 && dev_ctx.frees == 0);
	/* HipQuantDeviceOps symmetry checks with alloc_dev */
	{
		HipQuantRegistry  reg_sym;
		MockLoader        lsym;
		FakeDevCtx        sctx{};
		HipQuantDeviceOps bad_dev_only{&sctx, nullptr, nullptr, fake_alloc_dev};
		CHECK(reg_sym.load_functions(&lsym, mock_get_fn, &bad_dev_only) == -EINVAL);
		lsym.names.clear();
		HipQuantDeviceOps ok_dev_only{&sctx, nullptr, fake_free_dev, fake_alloc_dev};
		CHECK(reg_sym.load_functions(&lsym, mock_get_fn, &ok_dev_only) == 0);
		CHECK(sctx.allocs == 0 && sctx.dev_allocs == 0);
		CHECK(reg_sym.prepare_format(WeightFormat::Fitq) == 0);
		CHECK(sctx.allocs == 1 && sctx.dev_allocs == 1);
		reg_sym.reset();
		CHECK(sctx.frees == 1);
	}
	for (size_t i = 0u; i < 16u; i++) {
		CHECK_EQ_STR(loader.names[kSymFitq + i], kFitqSymbols[i]);
		for (size_t j = 0u; j < i; j++)
			CHECK(loader.names[kSymFitq + i] != loader.names[kSymFitq + j]);
	}

	auto make_fitq_packed = [&](uint32_t K, uint32_t R, FitqCode code,
				    uint32_t ri_log2, uint32_t ro_log2,
				    bool has_si, bool has_so) -> HipWeight {
		const FitqCodeSpec *sp = fitq_code_spec(code);
		const uint32_t      W  = sp ? sp->W : 32u;
		HipWeight           w{};
		w.format       = WeightFormat::Fitq;
		w.type         = GgmlType::Unknown;
		w.bits         = sp ? sp->bits_half / 2u : 4u;
		w.format_flags = fitq_pack_flags(FitqKind::Packed, code, ri_log2, ro_log2, has_si, has_so, false);
		w.format_meta[0] = fitq_pack_meta0(f32_bits(0.5f), W);
		w.n_planes     = fitq_expected_n_planes(w.format_flags);
		w.K            = K;
		w.R            = R;
		w.plane_layouts[0] = PlaneLayout::Tiled2D;
		w.plane_dtypes[0]  = PlaneDtype::U32;
		w.tile_r[0]        = 16u;
		w.tile_k[0]        = 16u;
		w.row_bytes[0]     = (K / 16u) * W * 4u;
		w.plane_bytes[0]   = static_cast<size_t>(R / 16u) * w.row_bytes[0];
		w.bufs[0]          = fptr(0x1000u);
		w.plane_layouts[1] = PlaneLayout::OutputVec;
		w.plane_dtypes[1]  = PlaneDtype::F16;
		w.tile_r[1]        = 1u;
		w.tile_k[1]        = 1u;
		w.row_bytes[1]     = 2u;
		w.plane_bytes[1]   = static_cast<size_t>(R) * 2u;
		w.bufs[1]          = fptr(0x2000u);
		const uint32_t si = fitq_sign_in_plane(w.format_flags);
		if (si < kMaxWeightPlanes) {
			w.plane_layouts[si] = PlaneLayout::InputVec;
			w.plane_dtypes[si]  = PlaneDtype::U32;
			w.tile_r[si]        = 1u;
			w.tile_k[si]        = 1u;
			w.plane_bytes[si]   = ((static_cast<size_t>(K) + 31u) / 32u) * 4u;
			w.bufs[si]          = fptr(0x3000u);
		}
		const uint32_t so = fitq_out_signs_plane(w.format_flags);
		if (so < kMaxWeightPlanes) {
			w.plane_layouts[so] = PlaneLayout::Tiled2D;
			w.plane_dtypes[so]  = PlaneDtype::U32;
			w.tile_r[so]        = 32u;
			w.tile_k[so]        = 1u;
			w.row_bytes[so]     = 4u;
			w.plane_bytes[so]   = ((static_cast<size_t>(R) + 31u) / 32u) * 4u;
			w.bufs[so]          = fptr(0x4000u);
		}
		return w;
	};
	auto make_fitq_exp = [&](uint32_t K, uint32_t R, FitqKind kind, FitqCode code,
				 uint32_t ri_log2, uint32_t ro_log2,
				 bool has_si, bool has_so, bool mixed, uint32_t E) -> HipExpertWeight {
		HipExpertWeight ew{};
		ew.format   = WeightFormat::Fitq;
		ew.K        = K;
		ew.R        = R;
		ew.n_local  = E;
		ew.format_flags = fitq_pack_flags(kind, code, ri_log2, ro_log2, has_si, has_so, mixed);
		ew.n_planes = fitq_expected_n_planes(ew.format_flags);
		if (mixed) {
			ew.plane_layouts[0] = PlaneLayout::OpaqueBlob;
			ew.plane_dtypes[0]  = PlaneDtype::U8;
			ew.tile_r[0]        = 1u;
			ew.tile_k[0]        = 1u;
			ew.expert_stride[0] = 64u + ((R / 16u) * (K / 16u) * 48u * 4u);
			ew.plane_bytes[0]   = static_cast<size_t>(ew.expert_stride[0]) * E;
			ew.bufs[0]          = fptr(0x5000u);
		} else if (kind == FitqKind::Packed) {
			const FitqCodeSpec *sp = fitq_code_spec(code);
			const uint32_t      W  = sp ? sp->W : 32u;
			ew.bits             = sp ? sp->bits_half / 2u : 4u;
			ew.format_meta[0]   = fitq_pack_meta0(f32_bits(0.5f), W);
			ew.plane_layouts[0] = PlaneLayout::Tiled2D;
			ew.plane_dtypes[0]  = PlaneDtype::U32;
			ew.tile_r[0]        = 16u;
			ew.tile_k[0]        = 16u;
			ew.row_bytes[0]     = (K / 16u) * W * 4u;
			ew.expert_stride[0] = static_cast<uint64_t>(R / 16u) * ew.row_bytes[0];
			ew.plane_bytes[0]   = static_cast<size_t>(ew.expert_stride[0]) * E;
			ew.bufs[0]          = fptr(0x5000u);
		} else {
			ew.bits             = 8u;
			ew.format_meta[0]   = fitq_pack_meta0(f32_bits(1.0f), 0u);
			ew.plane_layouts[0] = PlaneLayout::RowMajor;
			ew.plane_dtypes[0]  = PlaneDtype::U8;
			ew.tile_r[0]        = 1u;
			ew.tile_k[0]        = 1u;
			ew.row_bytes[0]     = K;
			ew.expert_stride[0] = static_cast<uint64_t>(R) * K;
			ew.plane_bytes[0]   = static_cast<size_t>(ew.expert_stride[0]) * E;
			ew.bufs[0]          = fptr(0x5000u);
		}
		ew.plane_layouts[1] = PlaneLayout::OutputVec;
		ew.plane_dtypes[1]  = PlaneDtype::F16;
		ew.tile_r[1]        = 1u;
		ew.tile_k[1]        = 1u;
		ew.row_bytes[1]     = 2u;
		ew.expert_stride[1] = static_cast<uint64_t>(R) * 2u;
		ew.plane_bytes[1]   = static_cast<size_t>(ew.expert_stride[1]) * E;
		ew.bufs[1]          = fptr(0x6000u);
		const uint32_t si = fitq_sign_in_plane(ew.format_flags);
		if (si < kMaxWeightPlanes) {
			ew.plane_layouts[si] = PlaneLayout::InputVec;
			ew.plane_dtypes[si]  = PlaneDtype::U32;
			ew.tile_r[si]        = 1u;
			ew.tile_k[si]        = 1u;
			ew.expert_stride[si] = ((static_cast<uint64_t>(K) + 31u) / 32u) * 4u;
			ew.plane_bytes[si]   = static_cast<size_t>(ew.expert_stride[si]) * E;
			ew.bufs[si]          = fptr(0x7000u);
		}
		const uint32_t so = fitq_out_signs_plane(ew.format_flags);
		if (so < kMaxWeightPlanes) {
			ew.plane_layouts[so] = PlaneLayout::Tiled2D;
			ew.plane_dtypes[so]  = PlaneDtype::U32;
			ew.tile_r[so]        = 32u;
			ew.tile_k[so]        = 1u;
			ew.row_bytes[so]     = 4u;
			ew.expert_stride[so] = ((static_cast<uint64_t>(R) + 31u) / 32u) * 4u;
			ew.plane_bytes[so]   = static_cast<size_t>(ew.expert_stride[so]) * E;
			ew.bufs[so]          = fptr(0x8000u);
		}
		return ew;
	};

	HipQuantLaunchCtx lc{};
	lc.ctx           = &cap;
	lc.launch_kernel = fitq_capture_launch;
	lc.dummy_buf     = fptr(0xDEAD0000u);
	lc.matmul_path   = MatmulPath::Auto;

	auto fitq_unloaded = [&](HipQuantRegistry &r) -> bool {
		cap.launches.clear();
		HipWeight       w   = make_fitq_packed(64u, 64u, FitqCode::T4, 0u, 0u, false, false);
		HipWeight       emb = make_fitq_packed(64u, 64u, FitqCode::T4, 0u, 0u, false, false);
		emb.format_flags     = fitq_pack_flags(FitqKind::Int8Row, FitqCode::None, 0u, 0u, false, false, false);
		emb.format_meta[0]   = fitq_pack_meta0(f32_bits(1.0f), 0u);
		emb.plane_layouts[0] = PlaneLayout::RowMajor;
		emb.plane_dtypes[0]  = PlaneDtype::U8;
		emb.tile_r[0]        = 1u;
		emb.tile_k[0]        = 1u;
		emb.row_bytes[0]     = 64u;
		emb.plane_bytes[0]   = 64u * 64u;
		HipExpertWeight fe = make_fitq_exp(64u, 64u, FitqKind::Packed, FitqCode::T4, 0u, 0u, false, false, false, 4u);
		bool ok = true;
		ok = ok && r.launch_embed(lc, emb, fptr(0xA000u), fptr(0xB000u), 1u, 64u, -1) < 0;
		ok = ok && r.launch_matmul(lc, fptr(0xA000u), 1u, w, nullptr, fptr(0xB000u)) < 0;
		ok = ok && r.launch_moe_gate_up(lc, fptr(0xA000u), fe, fe, false, fptr(0xC000u), fptr(0xD000u),
						1u, 64u, 64u, 2u, 0u, 4u) < 0;
		ok = ok && r.launch_moe_down(lc, fptr(0xD000u), fe, fptr(0xC000u), fptr(0xE000u), fptr(0xF000u),
					     1u, 64u, 64u, 2u, 0u, 4u) < 0;
		ok = ok && r.launch_moe_grouped_gate_up(lc, fptr(0xA000u), fe, fe, false, fptr(0xC000u),
							fptr(0xD000u), fptr(0xE000u), 8u, 64u, 64u) == -EINVAL;
		ok = ok && r.launch_moe_grouped_down(lc, fptr(0xD000u), fe, fptr(0xC000u), fptr(0xE000u),
						     fptr(0xF000u), 8u, 64u, 64u) == -EINVAL;
		ok = ok && !r.supports_grouped_moe_layer(fe, fe, false, fe);
		return ok && cap.launches.empty();
	};

	for (size_t slot = kSymFitq; slot < kSymTotal; slot++) {
		HipQuantRegistry r;
		MockLoader       fl;
		fl.fail_at = static_cast<int>(slot);
		CHECK(r.load_functions(&fl, mock_get_fn, nullptr) == -ENOENT);
		CHECK(fl.names.size() == slot);
		CHECK(fitq_unloaded(r));
	}

	/* Direct hip_fitq_quant_ops() handler rollback + zero-leak state */
	{
		const HipQuantOps &ops = hip_fitq_quant_ops();
		auto fitq_empty = [](const FitqHipState &s) -> bool {
			return !s.fn_rotate_in && !s.fn_rotate_out && !s.fn_embed_int8row &&
			       !s.fn_embed_packedrow && !s.fn_gemv && !s.fn_wmma &&
			       !s.fn_rotate_in_moe && !s.fn_moe_gu_gemv && !s.fn_moe_gu &&
			       !s.fn_moe_down_gemv && !s.fn_moe_down &&
			       !s.fn_rotate_in_grouped && !s.fn_moe_grouped_gu_wmma &&
			       !s.fn_moe_grouped_gu_epilogue && !s.fn_moe_grouped_down_wmma &&
			       !s.fn_rotate_out_grouped && !s.fn_moe_grouped_down_acc_i32 &&
			       !s.fn_wmma_a8 && !s.fn_moe_grouped_gu_wmma_a8 && !s.fn_moe_grouped_down_wmma_a8 &&
			       !s.scratch_dev && s.scratch_bytes == 0u && !s.has_dev_ops;
		};
		FitqHipState st{};
		MockLoader   ok;
		CHECK(ops.load_functions(&st, &ok, mock_get_fn, nullptr) == 0);
		CHECK(ok.names.size() == 20u);
		for (size_t i = 0u; i < 17u; i++)
			CHECK_EQ_STR(ok.names[i], kFitqSymbols[i]);
		for (size_t i = 0u; i < 3u; i++)
			CHECK_EQ_STR(ok.names[17u + i], kFitqA8Symbols[i]);
		auto handle = [](uintptr_t i) -> hipFunction_t { return reinterpret_cast<hipFunction_t>(i); };
		CHECK(st.fn_wmma_a8 == handle(18u));
		CHECK(st.fn_moe_grouped_gu_wmma_a8 == handle(19u));
		CHECK(st.fn_moe_grouped_down_wmma_a8 == handle(20u));
		for (int slot = 0; slot < 17; slot++) {
			MockLoader fl;
			fl.fail_at = slot;
			CHECK(ops.load_functions(&st, &fl, mock_get_fn, nullptr) == -ENOENT);
			CHECK(fitq_empty(st));
		}
		/* The INT8-activation group is mandatory: a missing `_a8` symbol fails the load like any base symbol */
		for (int slot = 17; slot < 20; slot++) {
			MockLoader   fl;
			FitqHipState again = st;
			fl.fail_at         = slot;
			CHECK(ops.load_functions(&again, &fl, mock_get_fn, nullptr) == -ENOENT);
			CHECK(fl.names.size() == static_cast<size_t>(slot));
			CHECK(fitq_empty(again));
		}
		ops.reset(&st, nullptr);
		CHECK(fitq_empty(st));
	}

	cap.loader = &loader;

	/* 3. validate_bundle coverage (Packed, Plain8, Int8Row, PackedRow, mixed-expert MoE + negative cases) */
	{
		auto make_plane = [](PlaneDtype dt, PlaneLayout lo, uint16_t tr, uint16_t tk,
				     uint32_t rb, uint64_t nb, uint64_t es) -> WeightPlane {
			WeightPlane p{};
			p.dtype         = dt;
			p.layout        = lo;
			p.tile_r        = tr;
			p.tile_k        = tk;
			p.row_bytes     = rb;
			p.nbytes        = static_cast<size_t>(nb);
			p.expert_stride = es;
			return p;
		};
		auto make_wb_packed = [&](uint32_t K, uint32_t R, FitqCode code,
					  uint32_t ri_log2, uint32_t ro_log2,
					  bool has_si, bool has_so, uint32_t E, bool is_exp) -> WeightBundle {
			const FitqCodeSpec *sp = fitq_code_spec(code);
			const uint32_t      W  = sp->W;
			WeightBundle wb{};
			wb.format        = WeightFormat::Fitq;
			wb.ggml_type     = GgmlType::Unknown;
			wb.materialized  = false;
			wb.bits          = sp->bits_half / 2u;
			wb.format_flags  = fitq_pack_flags(FitqKind::Packed, code, ri_log2, ro_log2, has_si, has_so, false);
			wb.format_meta[0] = fitq_pack_meta0(f32_bits(0.5f), W);
			wb.n_planes      = fitq_expected_n_planes(wb.format_flags);
			const uint32_t rb = (K / 16u) * W * 4u;
			const uint64_t p0_exp = static_cast<uint64_t>(R / 16u) * rb;
			wb.planes[0] = make_plane(PlaneDtype::U32, PlaneLayout::Tiled2D, 16u, 16u, rb,
						  p0_exp * (is_exp ? E : 1u), is_exp ? p0_exp : 0u);
			const uint64_t p1_exp = static_cast<uint64_t>(R) * 2u;
			wb.planes[1] = make_plane(PlaneDtype::F16, PlaneLayout::OutputVec, 1u, 1u, 2u,
						  p1_exp * (is_exp ? E : 1u), is_exp ? p1_exp : 0u);
			const uint32_t si = fitq_sign_in_plane(wb.format_flags);
			if (si < kMaxWeightPlanes) {
				const uint64_t sb = ((static_cast<uint64_t>(K) + 31u) / 32u) * 4u;
				wb.planes[si] = make_plane(PlaneDtype::U32, PlaneLayout::InputVec, 1u, 1u, 0u,
							   sb * (is_exp ? E : 1u), is_exp ? sb : 0u);
			}
			const uint32_t so = fitq_out_signs_plane(wb.format_flags);
			if (so < kMaxWeightPlanes) {
				const uint64_t ob = ((static_cast<uint64_t>(R) + 31u) / 32u) * 4u;
				wb.planes[so] = make_plane(PlaneDtype::U32, PlaneLayout::Tiled2D, 32u, 1u, 4u,
							   ob * (is_exp ? E : 1u), is_exp ? ob : 0u);
			}
			return wb;
		};

		/* Valid Packed (both unrotated and fully signed/rotated dense & MoE) */
		CHECK(reg.validate_bundle(make_wb_packed(64u, 32u, FitqCode::T4, 0u, 0u, false, false, 1u, false),
					  64u, 32u, false) == 0);
		CHECK(reg.validate_bundle(make_wb_packed(128u, 64u, FitqCode::T3p5, 7u, 5u, true, true, 4u, true),
					  128u, 64u, true) == 0);

		/* Valid Plain8 (rot_in=64 with sign_in, rot_out=1 without out_signs) */
		{
			WeightBundle pl{};
			pl.format         = WeightFormat::Fitq;
			pl.materialized   = false;
			pl.bits           = 8u;
			pl.format_flags   = fitq_pack_flags(FitqKind::Plain8, FitqCode::None, 6u, 0u, true, false, false);
			pl.format_meta[0] = fitq_pack_meta0(f32_bits(1.0f), 0u);
			pl.n_planes       = 3u;
			pl.planes[0]      = make_plane(PlaneDtype::U8, PlaneLayout::RowMajor, 1u, 1u, 64u, 64u * 32u, 0u);
			pl.planes[1]      = make_plane(PlaneDtype::F16, PlaneLayout::OutputVec, 1u, 1u, 2u, 32u * 2u, 0u);
			pl.planes[2]      = make_plane(PlaneDtype::U32, PlaneLayout::InputVec, 1u, 1u, 0u, 8u, 0u);
			CHECK(reg.validate_bundle(pl, 64u, 32u, false) == 0);
		}

		/* Valid Int8Row & PackedRow (dense only; rejected for is_expert=true) */
		{
			WeightBundle i8{};
			i8.format         = WeightFormat::Fitq;
			i8.materialized   = false;
			i8.bits           = 8u;
			i8.format_flags   = fitq_pack_flags(FitqKind::Int8Row, FitqCode::None, 0u, 0u, false, false, false);
			i8.format_meta[0] = fitq_pack_meta0(f32_bits(1.0f), 0u);
			i8.n_planes       = 2u;
			i8.planes[0]      = make_plane(PlaneDtype::U8, PlaneLayout::RowMajor, 1u, 1u, 96u, 96u * 12u, 0u);
			i8.planes[1]      = make_plane(PlaneDtype::F16, PlaneLayout::OutputVec, 1u, 1u, 2u, 12u * 2u, 0u);
			CHECK(reg.validate_bundle(i8, 96u, 12u, false) == 0);
			CHECK(reg.validate_bundle(i8, 96u, 12u, true) == -EINVAL);

			const FitqCodeSpec *sp = fitq_code_spec(FitqCode::T4);
			const uint32_t      S  = fitq_packedrow_row_words(*sp, 64u);
			WeightBundle        pr{};
			pr.format         = WeightFormat::Fitq;
			pr.materialized   = false;
			pr.bits           = sp->bits_half / 2u;
			pr.format_flags   = fitq_pack_flags(FitqKind::PackedRow, FitqCode::T4, 0u, 0u, false, false, false);
			pr.format_meta[0] = fitq_pack_meta0(f32_bits(0.5f), S);
			pr.n_planes       = 2u;
			pr.planes[0]      = make_plane(PlaneDtype::U32, PlaneLayout::RowMajor, 1u, 1u, S * 4u,
						       static_cast<uint64_t>(S) * 4u * 10u, 0u);
			pr.planes[1]      = make_plane(PlaneDtype::F16, PlaneLayout::OutputVec, 1u, 1u, 2u, 10u * 2u, 0u);
			CHECK(reg.validate_bundle(pr, 64u, 10u, false) == 0);
			CHECK(reg.validate_bundle(pr, 64u, 10u, true) == -EINVAL);
		}

		/* Valid MixedExpert 3D MoE */
		{
			WeightBundle mx{};
			mx.format       = WeightFormat::Fitq;
			mx.materialized = false;
			mx.format_flags = fitq_pack_flags(FitqKind::Packed, FitqCode::None, 0u, 0u, true, true, true);
			mx.n_planes     = 4u;
			const uint64_t exp_stride0 = 64u + 16u * 48u * 4u;
			mx.planes[0] = make_plane(PlaneDtype::U8, PlaneLayout::OpaqueBlob, 1u, 1u, 0u,
						  exp_stride0 * 4u, exp_stride0);
			mx.planes[1] = make_plane(PlaneDtype::F16, PlaneLayout::OutputVec, 1u, 1u, 2u, 64u * 2u * 4u, 128u);
			mx.planes[2] = make_plane(PlaneDtype::U32, PlaneLayout::InputVec, 1u, 1u, 0u, 8u * 4u, 8u);
			mx.planes[3] = make_plane(PlaneDtype::U32, PlaneLayout::Tiled2D, 32u, 1u, 4u, 8u * 4u, 8u);
			CHECK(reg.validate_bundle(mx, 64u, 64u, true) == 0);
			CHECK(reg.validate_bundle(mx, 64u, 64u, false) == -EINVAL);
		}

		/* Invalid geometry, flags, non-zero tile_row_phase */
		WeightBundle bad = make_wb_packed(64u, 32u, FitqCode::T4, 6u, 5u, true, true, 1u, false);
		CHECK(reg.validate_bundle(bad, 48u, 32u, false) == -EINVAL); /* K=48 not divisible by rot_in=64 */
		bad = make_wb_packed(64u, 32u, FitqCode::T4, 0u, 0u, false, false, 1u, false);
		bad.planes[0].tile_row_phase = 1u;
		CHECK(reg.validate_bundle(bad, 64u, 32u, false) == -EINVAL);
		bad.planes[0].tile_row_phase = 0u;
		bad.format_flags |= (1u << 16);
		CHECK(reg.validate_bundle(bad, 64u, 32u, false) == -EINVAL);
	}

	/* 4. Embeddings: Int8Row + PackedRow (token_ids buffer & single_tok_id fast path), -ENOTSUP for Packed/Plain8 */
	{
		HipWeight emb_i8{};
		emb_i8.format         = WeightFormat::Fitq;
		emb_i8.type           = GgmlType::Unknown;
		emb_i8.bits           = 8u;
		emb_i8.format_flags   = fitq_pack_flags(FitqKind::Int8Row, FitqCode::None, 0u, 0u, false, false, false);
		emb_i8.format_meta[0] = fitq_pack_meta0(f32_bits(1.0f), 0u);
		emb_i8.n_planes       = 2u;
		emb_i8.K              = 512u;
		emb_i8.R              = 1000u;
		emb_i8.plane_layouts[0] = PlaneLayout::RowMajor;
		emb_i8.plane_dtypes[0]  = PlaneDtype::U8;
		emb_i8.tile_r[0]        = 1u;
		emb_i8.tile_k[0]        = 1u;
		emb_i8.row_bytes[0]     = 512u;
		emb_i8.plane_bytes[0]   = 512u * 1000u;
		emb_i8.bufs[0]          = fptr(0x11000u);
		emb_i8.plane_layouts[1] = PlaneLayout::OutputVec;
		emb_i8.plane_dtypes[1]  = PlaneDtype::F16;
		emb_i8.tile_r[1]        = 1u;
		emb_i8.tile_k[1]        = 1u;
		emb_i8.row_bytes[1]     = 2u;
		emb_i8.plane_bytes[1]   = 1000u * 2u;
		emb_i8.bufs[1]          = fptr(0x12000u);

		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb_i8, fptr(0xA000u), fptr(0xB000u), 3u, 512u, -1) == 0);
		CHECK(cap.launches.size() == 1u);
		CHECK_EQ_STR(cap.launches[0].name, "embed_lookup_fitq_int8row");
		CHECK(cap.launches[0].gx == 2u && cap.launches[0].gy == 3u && cap.launches[0].bx == 256u);
		CHECK(cap.launches[0].args == std::vector<uint64_t>({
			uptr(0xA000u), uptr(0x11000u), uptr(0x12000u), uptr(0xB000u),
			3u, 512u, 1000u, 512u, static_cast<uint32_t>(-1),
		}));

		/* single_tok_id >= 0 fast path with nullptr token_ids */
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb_i8, nullptr, fptr(0xB000u), 1u, 512u, 42) == 0);
		CHECK(cap.launches.size() == 1u);
		CHECK(cap.launches[0].args[0] == uptr(0xDEAD0000u));
		CHECK(cap.launches[0].args[8] == 42u);

		/* PackedRow */
		const FitqCodeSpec *sp  = fitq_code_spec(FitqCode::T4);
		const uint32_t      S   = fitq_packedrow_row_words(*sp, 256u);
		HipWeight           emb_pr = emb_i8;
		emb_pr.bits             = sp->bits_half / 2u;
		emb_pr.format_flags     = fitq_pack_flags(FitqKind::PackedRow, FitqCode::T4, 0u, 0u, false, false, false);
		emb_pr.format_meta[0]   = fitq_pack_meta0(f32_bits(0.5f), S);
		emb_pr.K                = 256u;
		emb_pr.plane_dtypes[0]  = PlaneDtype::U32;
		emb_pr.row_bytes[0]     = S * 4u;
		emb_pr.plane_bytes[0]   = static_cast<size_t>(S) * 4u * 1000u;

		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb_pr, nullptr, fptr(0xB000u), 1u, 256u, 7) == 0);
		CHECK(cap.launches.size() == 1u);
		CHECK_EQ_STR(cap.launches[0].name, "embed_lookup_fitq_packedrow");
		CHECK(cap.launches[0].gx == 1u && cap.launches[0].gy == 1u && cap.launches[0].bx == 64u);
		CHECK(cap.launches[0].args == std::vector<uint64_t>({
			uptr(0xDEAD0000u), uptr(0x11000u), uptr(0x12000u), uptr(0xB000u),
			1u, 256u, 1000u, S, static_cast<uint32_t>(FitqCode::T4), f32_bits(0.5f), 7u,
		}));

		/* Packed and Plain8 embeddings return -ENOTSUP */
		HipWeight w_pk = make_fitq_packed(64u, 112u, FitqCode::T4, 0u, 0u, false, false);
		HipWeight w_p8 = emb_i8;
		w_p8.K = 64u;
		w_p8.R = 64u;
		w_p8.row_bytes[0]   = 64u;
		w_p8.plane_bytes[0] = 64u * 64u;
		w_p8.plane_bytes[1] = 64u * 2u;
		w_p8.format_flags   = fitq_pack_flags(FitqKind::Plain8, FitqCode::None, 0u, 0u, false, false, false);
		CHECK(reg.launch_embed(lc, w_pk, fptr(0xA000u), fptr(0xB000u), 1u, 64u, -1) == -ENOTSUP);
		CHECK(reg.launch_embed(lc, w_p8, fptr(0xA000u), fptr(0xB000u), 1u, 64u, -1) == -ENOTSUP);
	}

	/* 5. Matmul routing (unrotated, rotated, Scalar/Wmma/Auto/Mpp, phase-16 split, Plain8/Int8Row/PackedRow, fixed scratch & chunking) */
	{
		/* 5a. Unrotated Packed (rot_in=1, rot_out=1): 0 hot-path scratch allocs, direct matmul_fitq_gemv */
		HipWeight w0 = make_fitq_packed(64u, 128u, FitqCode::T4, 0u, 0u, false, false);
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, w0, nullptr, fptr(0x22000u)) == 0);
		CHECK(dev_ctx.allocs == 2 && dev_ctx.frees == 0);
		CHECK(cap.launches.size() == 1u);
		CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_gemv");
		CHECK(cap.launches[0].gx == 8u && cap.launches[0].gy == 1u && cap.launches[0].bx == 128u);
		CHECK(cap.launches[0].args[11] == 1u); /* rot_out = 1 */
		CHECK(cap.launches[0].args[14] == 0u); /* has_bias = 0 */

		/* 5a2. Small-K high-grid Packed (K=64 <= 512, gx=256 >= 256): adaptive 1-wave (bx=32) */
		{
			HipWeight w_hi = make_fitq_packed(64u, 4096u, FitqCode::T4, 0u, 0u, false, false);
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, w_hi, nullptr, fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_gemv");
			CHECK(cap.launches[0].gx == 256u && cap.launches[0].gy == 1u && cap.launches[0].bx == 32u);
		}

		/* 5b. Unrotated n_tokens >= 8 Auto -> matmul_fitq_wmma (no fitq_rotate_out); Mpp -> -ENOTSUP; Scalar -> GEMV */
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, fptr(0x21000u), 8u, w0, fptr(0x23000u), fptr(0x22000u)) == 0);
		CHECK(cap.launches.size() == 1u);
		CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_wmma");
		CHECK(cap.launches[0].gx == 2u && cap.launches[0].gy == 1u && cap.launches[0].bx == 128u);
		CHECK(cap.launches[0].args[3] == uptr(0x23000u)); /* bias */
		CHECK(cap.launches[0].args[14] == 1u);            /* has_bias = 1 */

		HipQuantLaunchCtx lc_mpp = lc;
		lc_mpp.matmul_path = MatmulPath::Mpp;
		CHECK(reg.launch_matmul(lc_mpp, fptr(0x21000u), 8u, w0, nullptr, fptr(0x22000u)) == -ENOTSUP);
		/* Mpp for < kWmmaMinTokens falls through to GEMV */
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc_mpp, fptr(0x21000u), 4u, w0, nullptr, fptr(0x22000u)) == 0);
		CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_gemv");

		HipQuantLaunchCtx lc_scalar = lc;
		lc_scalar.matmul_path = MatmulPath::Scalar;
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc_scalar, fptr(0x21000u), 16u, w0, nullptr, fptr(0x22000u)) == 0);
		CHECK(cap.launches.size() == 1u);
		CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_gemv");
		CHECK(cap.launches[0].gy == 16u);

		/* 5b1. --fast-prefill picks the INT8-activation kernel only for prompt-sized batches (>= kFastPrefillMinTokens
		 *      rows); speculative-verify, batched-decode and decode shapes keep FP16 / GEMV */
		{
			HipQuantLaunchCtx lc_fast = lc;
			lc_fast.fast_prefill_min_tokens = kFastPrefillMinTokens;
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc_fast, fptr(0x21000u), kFastPrefillMinTokens, w0, fptr(0x23000u), fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_wmma_a8");
			CHECK(cap.launches[0].args[3] == uptr(0x23000u) && cap.launches[0].args[14] == 1u);
			for (uint32_t n : {kFastPrefillMinTokens - 1u, 17u, 8u}) {
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc_fast, fptr(0x21000u), n, w0, nullptr, fptr(0x22000u)) == 0);
				CHECK(cap.launches.size() == 1u);
				CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_wmma");
			}
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc_fast, fptr(0x21000u), 4u, w0, nullptr, fptr(0x22000u)) == 0);
			CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_gemv");
		}

		/* 5b2. Plain8, Int8Row, and PackedRow dense matmul dispatch */
		{
			HipWeight wp8{};
			wp8.format         = WeightFormat::Fitq;
			wp8.bits           = 8u;
			wp8.format_flags   = fitq_pack_flags(FitqKind::Plain8, FitqCode::None, 0u, 0u, false, false, false);
			wp8.format_meta[0] = fitq_pack_meta0(f32_bits(1.0f), 0u);
			wp8.n_planes       = 2u;
			wp8.K              = 64u;
			wp8.R              = 32u;
			wp8.plane_layouts[0] = PlaneLayout::RowMajor;
			wp8.plane_dtypes[0]  = PlaneDtype::U8;
			wp8.row_bytes[0]     = 64u;
			wp8.plane_bytes[0]   = 64u * 32u;
			wp8.bufs[0]          = fptr(0x24000u);
			wp8.plane_layouts[1] = PlaneLayout::OutputVec;
			wp8.plane_dtypes[1]  = PlaneDtype::F16;
			wp8.row_bytes[1]     = 2u;
			wp8.plane_bytes[1]   = 32u * 2u;
			wp8.bufs[1]          = fptr(0x25000u);
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, wp8, nullptr, fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_fitq_gemv" &&
			      cap.launches[0].gx == 2u && cap.launches[0].bx == 128u &&
			      cap.launches[0].args[9] == static_cast<uint32_t>(FitqKind::Plain8));

			HipWeight wi8 = wp8;
			wi8.format_flags = fitq_pack_flags(FitqKind::Int8Row, FitqCode::None, 0u, 0u, false, false, false);
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 8u, wi8, nullptr, fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_fitq_wmma" &&
			      cap.launches[0].args[9] == static_cast<uint32_t>(FitqKind::Int8Row));

			const FitqCodeSpec *sp3 = fitq_code_spec(FitqCode::T3p5);
			const uint32_t      S3  = fitq_packedrow_row_words(*sp3, 64u);
			HipWeight           wpr = wp8;
			wpr.bits             = sp3->bits_half / 2u;
			wpr.format_flags     = fitq_pack_flags(FitqKind::PackedRow, FitqCode::T3p5, 0u, 0u, false, false, false);
			wpr.format_meta[0]   = fitq_pack_meta0(f32_bits(0.5f), S3);
			wpr.plane_dtypes[0]  = PlaneDtype::U32;
			wpr.row_bytes[0]     = S3 * 4u;
			wpr.plane_bytes[0]   = static_cast<size_t>(S3) * 4u * 32u;
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, wpr, nullptr, fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 1u && cap.launches[0].args[9] == static_cast<uint32_t>(FitqKind::PackedRow));
		}

		/* 5b3. Dynamic LDS sizing for rot_in=256 and rot_in=4096 + fitq_max_mixed_rot_in() + n_tokens=100 single chunk */
		{
			CHECK(fitq_max_mixed_rot_in(5120u) == 1024u);
			CHECK(fitq_max_mixed_rot_in(640u) == 128u);

			HipWeight w256 = make_fitq_packed(512u, 64u, FitqCode::T4, 8u, 0u, true, false);
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, w256, nullptr, fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 2u && cap.launches[0].name == "fitq_rotate_in");
			CHECK(cap.launches[0].gx == 2u && cap.launches[0].bx == 64u && cap.launches[0].shared == 256u * 4u);

			HipWeight w4096 = make_fitq_packed(4096u, 64u, FitqCode::T4, 12u, 0u, true, false);
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, w4096, nullptr, fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 2u && cap.launches[0].name == "fitq_rotate_in");
			CHECK(cap.launches[0].gx == 1u && cap.launches[0].bx == 256u && cap.launches[0].shared == 4096u * 4u);

			/* n_tokens=100 fits in 16 MiB scratch at K=512 (max_toks=8192) -> single WMMA chunk (no 64+36 split) */
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 100u, w256, nullptr, fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 2u);
			CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in");
			CHECK(cap.launches[0].gy == 100u);
			CHECK_EQ_STR(cap.launches[1].name, "matmul_fitq_wmma");
			CHECK(cap.launches[1].gy == 2u);
		}

		/* 5c. Rotated (rot_in=64, rot_out=32, sign_in + out_signs): uses fixed scratch (0 hot-path allocs/frees) */
		HipWeight wr = make_fitq_packed(128u, 64u, FitqCode::T5, 6u, 5u, true, true);

		/* Without dev_ops or when alloc_upload fails during load_functions: unrotated works, rotated => -ENOMEM */
		{
			const HipQuantOps &ops = hip_fitq_quant_ops();
			FitqHipState       no_dev_st{};
			MockLoader         nl;
			CHECK(ops.load_functions(&no_dev_st, &nl, mock_get_fn, nullptr) == 0);
			CHECK(ops.launch_matmul(&no_dev_st, lc, fptr(0x21000u), 1u, w0, nullptr, fptr(0x22000u)) == 0);
			CHECK(ops.launch_matmul(&no_dev_st, lc, fptr(0x21000u), 1u, wr, nullptr, fptr(0x22000u)) == -ENOMEM);
			ops.reset(&no_dev_st, nullptr);

			FakeDevCtx        fail_ctx{};
			fail_ctx.fail_alloc = true;
			HipQuantDeviceOps fail_ops{&fail_ctx, fake_alloc_upload, fake_free_dev, fake_alloc_dev};
			MockLoader        fl2;
			CHECK(ops.load_functions(&no_dev_st, &fl2, mock_get_fn, &fail_ops) == 0);
			CHECK(ops.prepare_format(&no_dev_st, &fail_ops) == -ENOMEM);
			CHECK(no_dev_st.scratch_dev == nullptr && no_dev_st.scratch_bytes == 0u);
			CHECK(ops.launch_matmul(&no_dev_st, lc, fptr(0x21000u), 1u, w0, nullptr, fptr(0x22000u)) == 0);
			CHECK(ops.launch_matmul(&no_dev_st, lc, fptr(0x21000u), 1u, wr, nullptr, fptr(0x22000u)) == -ENOMEM);
			CHECK(fail_ctx.allocs == 0 && fail_ctx.frees == 0);
			ops.reset(&no_dev_st, &fail_ops);

			/* Fallback to alloc_upload when alloc_dev is null */
			FakeDevCtx        fb_ctx{};
			HipQuantDeviceOps fb_ops{&fb_ctx, fake_alloc_upload, fake_free_dev, nullptr};
			MockLoader        fl3;
			CHECK(ops.load_functions(&no_dev_st, &fl3, mock_get_fn, &fb_ops) == 0);
			CHECK(fb_ctx.allocs == 0);
			CHECK(ops.prepare_format(&no_dev_st, &fb_ops) == 0);
			CHECK(fb_ctx.allocs == 1 && fb_ctx.dev_allocs == 0 && no_dev_st.scratch_dev != nullptr);
			ops.reset(&no_dev_st, &fb_ops);
			CHECK(fb_ctx.frees == 1);
		}

		/* 5c2. Row-split 2D matrix with rot_out=16 and out_signs tile_row_phase=16 (both GEMV and WMMA+rotate_out) */
		{
			HipWeight w_ph = make_fitq_packed(64u, 16u, FitqCode::T4, 6u, 4u, true, true);
			const uint32_t so = fitq_out_signs_plane(w_ph.format_flags);
			w_ph.tile_row_phase[so] = 16u; /* phase=16, R=16 -> ceil((16+16)/32)*4 = 4 bytes */
			w_ph.plane_bytes[so]    = 4u;

			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, w_ph, nullptr, fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 3u);
			CHECK_EQ_STR(cap.launches[1].name, "matmul_fitq_gemv");
			CHECK_EQ_STR(cap.launches[2].name, "fitq_rotate_out");
			CHECK(cap.launches[2].args[7] == 16u); /* out_signs_phase == 16 */

			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 8u, w_ph, fptr(0x23000u), fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 3u);
			CHECK_EQ_STR(cap.launches[2].name, "fitq_rotate_out");
			CHECK(cap.launches[2].args[7] == 16u); /* out_signs_phase == 16 */

			/* Non-zero phase on plane 0 is still rejected by fitq_validate_bundle */
			HipWeight w_bad_ph = w_ph;
			w_bad_ph.tile_row_phase[0] = 1u;
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, w_bad_ph, nullptr, fptr(0x22000u)) == -EINVAL);
		}

		/* Decode (n_tokens=2): fitq_rotate_in -> matmul_fitq_gemv (gx=R/16=4, bx=128) -> fitq_rotate_out */
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, fptr(0x21000u), 2u, wr, nullptr, fptr(0x22000u)) == 0);
		CHECK(dev_ctx.allocs == 2 && dev_ctx.frees == 0); /* fixed scratch reused: 0 hot-path allocs */
		CHECK(cap.launches.size() == 3u);
		CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in");
		CHECK(cap.launches[0].gx == 1u && cap.launches[0].gy == 2u && cap.launches[0].bx == 32u);
		CHECK(cap.launches[0].args[6] == 1u); /* has_sign_in */
		const uint64_t fixed_scratch_ptr = cap.launches[0].args[2];
		CHECK_EQ_STR(cap.launches[1].name, "matmul_fitq_gemv");
		CHECK(cap.launches[1].gx == 4u && cap.launches[1].gy == 2u && cap.launches[1].bx == 128u);
		CHECK(cap.launches[1].args[11] == 32u); /* rot_out */
		CHECK(cap.launches[1].args[14] == 0u);  /* has_bias */
		CHECK_EQ_STR(cap.launches[2].name, "fitq_rotate_out");
		CHECK(cap.launches[2].gx == 1u && cap.launches[2].gy == 2u && cap.launches[2].bx == 32u);
		/* Prefill (n_tokens=16): reuses exact same fixed scratch pointer (HIP Graph pointer invariance) */
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, fptr(0x21000u), 16u, wr, fptr(0x23000u), fptr(0x22000u)) == 0);
		CHECK(dev_ctx.allocs == 2 && dev_ctx.frees == 0);
		CHECK(cap.launches.size() == 3u);
		CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in");
		CHECK(cap.launches[0].args[2] == fixed_scratch_ptr);
		CHECK_EQ_STR(cap.launches[1].name, "matmul_fitq_wmma");
		CHECK(cap.launches[1].args[11] == 32u); /* rot_out=32 tells matmul_fitq_wmma to defer bias */
		CHECK(cap.launches[1].args[14] == 1u);
		CHECK_EQ_STR(cap.launches[2].name, "fitq_rotate_out");
		CHECK(cap.launches[2].gx == 1u && cap.launches[2].gy == 16u && cap.launches[2].bx == 32u);
		CHECK(cap.launches[2].args[2] == uptr(0x23000u)); /* bias applied in rotate_out */
		CHECK(cap.launches[2].args[5] == 32u);            /* rot_out */
		CHECK(cap.launches[2].args[6] == 1u);             /* has_bias */
		CHECK(cap.launches[2].args[7] == 0u);             /* out_signs_phase */

		/* 5d. Token chunking when n_tokens * K * 4 > 16 MiB:
		 * K=16384 => 64 KiB/token => chunk_cap = 256; n_tokens=512 splits into 2 chunks x 3 kernels = 6 launches */
		HipWeight w_big = make_fitq_packed(16384u, 128u, FitqCode::T4, 6u, 5u, true, true);
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, fptr(0x30000000u), 512u, w_big, nullptr, fptr(0x40000000u)) == 0);
		CHECK(dev_ctx.allocs == 2 && dev_ctx.frees == 0); /* zero reallocation during chunking */
		CHECK(cap.launches.size() == 6u);
		CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in");
		CHECK(cap.launches[0].args[2] == fixed_scratch_ptr);
		CHECK_EQ_STR(cap.launches[1].name, "matmul_fitq_wmma");
		CHECK_EQ_STR(cap.launches[2].name, "fitq_rotate_out");
		CHECK_EQ_STR(cap.launches[3].name, "fitq_rotate_in");
		CHECK(cap.launches[3].args[2] == fixed_scratch_ptr);
		CHECK_EQ_STR(cap.launches[4].name, "matmul_fitq_wmma");
		CHECK_EQ_STR(cap.launches[5].name, "fitq_rotate_out");
		/* Chunk 0 starts at X+0, Y+0 with 256 tokens; Chunk 1 offsets X by 256*16384*4 and Y by 256*128*4 */
		CHECK(cap.launches[0].args[0] == uptr(0x30000000u));
		CHECK(cap.launches[0].args[3] == 256u);
		CHECK(cap.launches[3].args[0] == uptr(0x30000000u) + 256ull * 16384ull * 4ull);
		CHECK(cap.launches[3].args[3] == 256u);
		CHECK(cap.launches[5].args[0] == uptr(0x40000000u) + 256ull * 128ull * 4ull);
	}

	/* 6. MoE Gate+Up & Down (uniform unrotated, uniform rotated fused & separate, mixed-expert) */
	{
		/* 6a. Uniform unrotated (rot_in=1): 0 extra rotation launches */
		HipExpertWeight eg = make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::T4, 0u, 0u, false, false, false, 4u);
		HipExpertWeight empty_up{};
		empty_up.format = WeightFormat::Unknown;

		HipExpertWeight eg_fused = make_fitq_exp(128u, 256u, FitqKind::Packed, FitqCode::T4, 0u, 0u, false, false, false, 4u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), eg_fused, empty_up, true,
					     fptr(0x60000u), fptr(0x70000u),
					     2u, 128u, 128u, 2u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 2u);
		CHECK_EQ_STR(cap.launches[0].name, "moe_gate_up_gemv_fitq");
		CHECK(cap.launches[0].gx == 16u && cap.launches[0].gy == 4u && cap.launches[0].bx == 128u);
		CHECK(cap.launches[0].args[18] == 1u); /* fused_gate_up = 1 */
		CHECK(cap.launches[0].args[28] == 1u); /* x_is_per_token = 1 */
		CHECK_EQ_STR(cap.launches[1].name, "moe_gate_up_swiglu_fitq");
		CHECK(cap.launches[1].gx == 1u && cap.launches[1].gy == 4u && cap.launches[1].bx == 32u);
		CHECK(cap.launches[1].args[17] == 1u); /* fused_gate_up = 1 */

		HipExpertWeight ed = make_fitq_exp(128u, 128u, FitqKind::Plain8, FitqCode::None, 0u, 0u, false, false, false, 4u);
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, fptr(0x70000u), ed, fptr(0x60000u), fptr(0x80000u), fptr(0x90000u),
					  2u, 128u, 128u, 2u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 2u);
		CHECK_EQ_STR(cap.launches[0].name, "moe_down_gemv_fitq");
		CHECK(cap.launches[0].gx == 8u && cap.launches[0].gy == 4u && cap.launches[0].bx == 128u);
		CHECK(cap.launches[0].args[18] == 1u); /* act_is_global_tk = 1 */
		CHECK_EQ_STR(cap.launches[1].name, "moe_down_weighted_reduce_fitq");
		CHECK(cap.launches[1].gx == 1u && cap.launches[1].gy == 2u && cap.launches[1].bx == 32u);

		/* 6a2. Small-K high-grid MoE down (K=512 <= 512, gx=128, gy=8 -> 1024 >= 256): adaptive 1-wave (bx=32) */
		{
			HipExpertWeight ed_hi = make_fitq_exp(512u, 2048u, FitqKind::Packed, FitqCode::T4, 0u, 0u, false, false, false, 8u);
			cap.launches.clear();
			CHECK(reg.launch_moe_down(lc, fptr(0x70000u), ed_hi, fptr(0x60000u), fptr(0x80000u), fptr(0x90000u),
						  1u, 2048u, 512u, 8u, 0u, 8u) == 0);
			CHECK(cap.launches.size() == 2u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_down_gemv_fitq");
			CHECK(cap.launches[0].gx == 128u && cap.launches[0].gy == 8u && cap.launches[0].bx == 32u);
		}
		/* 6b. Uniform rotated fused (rot_in=64, rot_out=32): rotate_in_moe -> gemv -> swiglu epilogue */
		HipExpertWeight eg_rot = make_fitq_exp(128u, 256u, FitqKind::Packed, FitqCode::T4, 6u, 5u, true, true, false, 4u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), eg_rot, empty_up, true,
					     fptr(0x60000u), fptr(0x70000u),
					     2u, 128u, 128u, 2u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 3u);
		CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_moe");
		CHECK(cap.launches[0].gx == 1u && cap.launches[0].gy == 4u && cap.launches[0].bx == 32u);
		CHECK(cap.launches[0].args[14] == 0u); /* is_mixed = 0 */
		CHECK_EQ_STR(cap.launches[1].name, "moe_gate_up_gemv_fitq");
		CHECK(cap.launches[1].args[27] == 0u); /* up_x_elem_offset = 0 (shared) */
		CHECK(cap.launches[1].args[28] == 0u); /* x_is_per_token = 0 */
		CHECK_EQ_STR(cap.launches[2].name, "moe_gate_up_swiglu_fitq");
		CHECK(cap.launches[2].args[17] == 1u); /* fused = 1 */

		/* 6c. Separate rotated gate & up with distinct sign_in -> 2 rotate_in_moe + gemv + swiglu */
		HipExpertWeight g_sep = make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::T4, 6u, 0u, true, false, false, 4u);
		HipExpertWeight u_sep = make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::T5, 7u, 0u, true, false, false, 4u);
		u_sep.bufs[2] = fptr(0x7500u); /* different sign_in plane */
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), g_sep, u_sep, false,
					     fptr(0x60000u), fptr(0x70000u),
					     2u, 128u, 128u, 2u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 4u);
		CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_moe");
		CHECK(cap.launches[0].args[16] == 0u);
		CHECK_EQ_STR(cap.launches[1].name, "fitq_rotate_in_moe");
		CHECK(cap.launches[1].args[16] == 2u * 2u * 128u); /* up_x_elem_offset */
		CHECK_EQ_STR(cap.launches[2].name, "moe_gate_up_gemv_fitq");
		CHECK(cap.launches[2].args[18] == 0u); /* fused = 0 */
		CHECK(cap.launches[2].args[27] == 2u * 2u * 128u);
		CHECK_EQ_STR(cap.launches[3].name, "moe_gate_up_swiglu_fitq");
		CHECK(cap.launches[3].args[17] == 0u); /* fused = 0 */

		/* 6c2. Separate rotated gate & up SHARING sign_in (share_rot == true -> 1 rotate launch, up_off == 0) */
		{
			HipExpertWeight u_shared = g_sep; /* identical rot_in, bufs[si], expert_stride[si] */
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), g_sep, u_shared, false,
						     fptr(0x60000u), fptr(0x70000u),
						     2u, 128u, 128u, 2u, 0u, 4u) == 0);
			CHECK(cap.launches.size() == 3u);
			CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_moe");
			CHECK_EQ_STR(cap.launches[1].name, "moe_gate_up_gemv_fitq");
			CHECK(cap.launches[1].args[27] == 0u); /* shared rotated scratch */
			CHECK_EQ_STR(cap.launches[2].name, "moe_gate_up_swiglu_fitq");
		}

		/* 6d. Mixed-expert MoE gate+up & down (rotated + unrotated zero-rotate fast path) */
		HipExpertWeight mx_g = make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::None, 0u, 0u, true, true, true, 4u);
		HipExpertWeight mx_u = make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::None, 0u, 0u, true, true, true, 4u);
		mx_u.bufs[2] = fptr(0x7900u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), mx_g, mx_u, false,
					     fptr(0x60000u), fptr(0x70000u),
					     2u, 128u, 128u, 2u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 4u);
		CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_moe");
		CHECK(cap.launches[0].gx == 1u && cap.launches[0].args[14] == 1u); /* is_mixed = 1, grid_x = 1 */
		CHECK_EQ_STR(cap.launches[1].name, "fitq_rotate_in_moe");
		CHECK(cap.launches[1].gx == 1u && cap.launches[1].args[14] == 1u);
		CHECK_EQ_STR(cap.launches[2].name, "moe_gate_up_gemv_fitq");
		CHECK_EQ_STR(cap.launches[3].name, "moe_gate_up_swiglu_fitq");

		HipExpertWeight mx_d = make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::None, 0u, 0u, true, false, true, 4u);
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, fptr(0x70000u), mx_d, fptr(0x60000u), fptr(0x80000u), fptr(0x90000u),
					  2u, 128u, 128u, 2u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 3u);
		CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_moe");
		CHECK(cap.launches[0].gx == 1u && cap.launches[0].args[14] == 1u); /* is_mixed */
		CHECK(cap.launches[0].args[15] == 1u); /* input_is_per_slot = 1 */
		CHECK_EQ_STR(cap.launches[1].name, "moe_down_gemv_fitq");
		CHECK(cap.launches[1].args[18] == 0u); /* act_is_global_tk = 0 */
		CHECK_EQ_STR(cap.launches[2].name, "moe_down_weighted_reduce_fitq");

		/* Unrotated mixed-expert (has_si == false) bypasses fitq_rotate_in_moe;
		 * mixed-expert K=640 (max_mixed_rot_in=128 -> shared=0) vs K=5120 (max_mixed_rot_in=1024 -> shared=4096). */
		{
			HipExpertWeight mx_k640 =
				make_fitq_exp(640u, 256u, FitqKind::Packed, FitqCode::None, 0u, 0u, true, false, true, 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), mx_k640, empty_up, true,
						     fptr(0x60000u), fptr(0x70000u),
						     1u, 640u, 128u, 2u, 0u, 4u) == 0);
			CHECK(cap.launches[0].name == "fitq_rotate_in_moe" && cap.launches[0].shared == 0u);
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), mx_k640, empty_up, true,
							     fptr(0x60000u), fptr(0x61000u), fptr(0x70000u),
							     2u, 640u, 128u, 16u) == 0);
			CHECK(cap.launches[0].name == "fitq_rotate_in_grouped" && cap.launches[0].shared == 0u);

			HipExpertWeight mx_k5120 =
				make_fitq_exp(5120u, 256u, FitqKind::Packed, FitqCode::None, 0u, 0u, true, false, true, 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), mx_k5120, empty_up, true,
						     fptr(0x60000u), fptr(0x70000u),
						     1u, 5120u, 128u, 2u, 0u, 4u) == 0);
			CHECK(cap.launches[0].name == "fitq_rotate_in_moe" && cap.launches[0].shared == 1024u * 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), mx_k5120, empty_up, true,
							     fptr(0x60000u), fptr(0x61000u), fptr(0x70000u),
							     2u, 5120u, 128u, 16u) == 0);
			CHECK(cap.launches[0].name == "fitq_rotate_in_grouped" && cap.launches[0].shared == 1024u * 4u);
		}
		{
			HipExpertWeight mx_unrot_gu =
				make_fitq_exp(128u, 256u, FitqKind::Packed, FitqCode::None, 0u, 0u, false, true, true, 4u);
			HipExpertWeight mx_unrot_dn =
				make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::None, 0u, 0u, false, true, true, 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), mx_unrot_gu, empty_up, true,
						     fptr(0x60000u), fptr(0x70000u),
						     2u, 128u, 128u, 2u, 0u, 4u) == 0);
			CHECK(cap.launches.size() == 2u && cap.launches[0].name == "moe_gate_up_gemv_fitq" &&
			      cap.launches[0].args[28] == 1u && /* x_is_per_token = 1 */
			      cap.launches[1].name == "moe_gate_up_swiglu_fitq");

			cap.launches.clear();
			CHECK(reg.launch_moe_down(lc, fptr(0x70000u), mx_unrot_dn, fptr(0x60000u), fptr(0x80000u),
						  fptr(0x90000u), 2u, 128u, 128u, 2u, 0u, 4u) == 0);
			CHECK(cap.launches.size() == 2u && cap.launches[0].name == "moe_down_gemv_fitq" &&
			      cap.launches[0].args[18] == 1u && /* act_is_global_tk = 1 */
			      cap.launches[1].name == "moe_down_weighted_reduce_fitq");
		}

		/* 6e. MoE token chunking over fixed 16 MiB scratch + top_k==0 & invalid exp_start/exp_end */
		{
			/* K=4096, R=128, top_k=8, fused (halves=1) => per_tok = 128 KiB rot + 8 KiB raw = 136 KiB
			 * => chunk_cap = (16 MiB - 256 B) / 136 KiB = 120; 160 tokens => 2 chunks x 3 kernels = 6 launches */
			HipExpertWeight eg_big =
				make_fitq_exp(4096u, 256u, FitqKind::Packed, FitqCode::T4, 6u, 5u, true, true, false, 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), eg_big, empty_up, true,
						     fptr(0x60000u), fptr(0x70000u),
						     160u, 4096u, 128u, 8u, 0u, 4u) == 0);
			CHECK(cap.launches.size() == 6u); /* 2 chunks x (rotate_in_moe + gemv + swiglu) */
			CHECK(cap.launches[0].args[7] == 120u && cap.launches[0].args[10] == 0u);   /* chunk=120, tok_off=0 */
			CHECK(cap.launches[3].args[7] == 40u  && cap.launches[3].args[10] == 120u); /* chunk=40, tok_off=120 */

			/* top_k == 0 or exp_start == exp_end on down zeros directly without scratch; bad exp range => -EINVAL */
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), eg_rot, empty_up, true,
						     fptr(0x60000u), fptr(0x70000u),
						     2u, 128u, 128u, 0u, 0u, 4u) == 0);
			CHECK(cap.launches.empty());
			CHECK(reg.launch_moe_down(lc, fptr(0x70000u), mx_d, fptr(0x60000u), fptr(0x80000u),
						  fptr(0x90000u), 2u, 128u, 128u, 0u, 0u, 4u) == 0);
			CHECK(cap.launches.size() == 1u && cap.launches[0].name == "moe_down_weighted_reduce_fitq");
			cap.launches.clear();
			CHECK(reg.launch_moe_down(lc, fptr(0x70000u), mx_d, fptr(0x60000u), fptr(0x80000u),
						  fptr(0x90000u), 2u, 128u, 128u, 2u, 2u, 2u) == 0);
			CHECK(cap.launches.size() == 1u && cap.launches[0].name == "moe_down_weighted_reduce_fitq");
			/* Verify exp_start == exp_end succeeds even without scratch allocation */
			{
				const HipQuantOps &ops = hip_fitq_quant_ops();
				FitqHipState       ns{};
				MockLoader         nl;
				CHECK(ops.load_functions(&ns, &nl, mock_get_fn, nullptr) == 0);
				cap.launches.clear();
				CHECK(ops.launch_moe_down(&ns, lc, fptr(0x70000u), mx_d, fptr(0x60000u),
							  fptr(0x80000u), fptr(0x90000u),
							  2u, 128u, 128u, 2u, 2u, 2u) == 0);
				CHECK(cap.launches.size() == 1u);
				ops.reset(&ns, nullptr);
			}
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), eg_rot, empty_up, true,
						     fptr(0x60000u), fptr(0x70000u),
						     2u, 128u, 128u, 2u, 5u, 4u) == -EINVAL);
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), eg_rot, empty_up, true,
						     fptr(0x60000u), fptr(0x70000u),
						     2u, 128u, 128u, 2u, 0u, 5u) == -EINVAL);
			CHECK(reg.launch_moe_down(lc, fptr(0x70000u), mx_d, fptr(0x60000u), fptr(0x80000u),
						  fptr(0x90000u), 2u, 128u, 128u, 2u, 0u, 5u) == -EINVAL);
		}

		/* 6f. Token-grouped MoE prefill (WMMA): supports_grouped_moe_layer, uniform + mixed dispatch,
		 * fused seam-crossing (R % 256 != 0) & scratch-exceeded -ENOTSUP fallback */
		CHECK(reg.supports_grouped_moe_layer(eg_rot, empty_up, true, mx_d, 64u));
		CHECK(reg.supports_grouped_moe_layer(mx_g, mx_u, false, mx_d, 64u));
		/* Oversized max_sorted_rows vetoed up front by supports_grouped_moe_layer (both gate_up and down scratch) */
		CHECK(!reg.supports_grouped_moe_layer(eg_rot, empty_up, true, mx_d, 65536u));
		CHECK(!reg.supports_grouped_moe_layer(eg, eg, false, mx_d, 65536u));
		/* Separate unrotated gate/up + unrotated down needs zero scratch -> supported even with no scratch */
		{
			const HipQuantOps &ops = hip_fitq_quant_ops();
			FitqHipState       ns{};
			MockLoader         nl;
			CHECK(ops.load_functions(&ns, &nl, mock_get_fn, nullptr) == 0);
			CHECK(ops.supports_grouped_moe_layer(&ns, eg, eg, false, ed, 64u));
			CHECK(!ops.supports_grouped_moe_layer(&ns, eg_rot, empty_up, true, ed, 64u));
			ops.reset(&ns, nullptr);
		}
		{
			HipExpertWeight eg_seam = make_fitq_exp(128u, 96u, FitqKind::Packed, FitqCode::T4, 6u, 5u, true, true, false, 4u);
			HipExpertWeight ed_seam = make_fitq_exp(48u, 128u, FitqKind::Packed, FitqCode::T4, 4u, 5u, true, true, false, 4u);
			CHECK(!reg.supports_grouped_moe_layer(eg_seam, empty_up, true, ed_seam, 64u));
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg_seam, empty_up, true,
							     fptr(0x60000u), fptr(0x61000u), fptr(0x70000u),
							     4u, 128u, 48u, 64u) == -ENOTSUP);

			/* Uniform fused rotated grouped gate_up: rotate_in_grouped (gx=min(max_rows,64)) -> wmma -> swiglu epilogue */
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg_rot, empty_up, true,
							     fptr(0x60000u), fptr(0x61000u), fptr(0x70000u),
							     4u, 128u, 128u, 64u) == 0);
			CHECK(cap.launches.size() == 3u);
			CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_grouped");
			CHECK(cap.launches[0].gx == 64u && cap.launches[0].gy == 4u && cap.launches[0].bx == 32u);
			CHECK(cap.launches[1].gx == 2u && cap.launches[1].gy == 4u && cap.launches[1].bx == 128u);
			CHECK_EQ_STR(cap.launches[2].name, "moe_grouped_gate_up_swiglu_epilogue_fitq");
			CHECK(cap.launches[2].gx == 1u && cap.launches[2].gy == 4u && cap.launches[2].bx == 128u);

			/* Small max_sorted_rows=4 -> rot_gx=4 (not oversized); large max_sorted_rows=200 -> rot_gx capped at 64 */
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg_rot, empty_up, true,
							     fptr(0x60000u), fptr(0x61000u), fptr(0x70000u),
							     2u, 128u, 128u, 4u) == 0);
			CHECK(cap.launches[0].name == "fitq_rotate_in_grouped" && cap.launches[0].gx == 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg_rot, empty_up, true,
							     fptr(0x60000u), fptr(0x61000u), fptr(0x70000u),
							     8u, 128u, 128u, 200u) == 0);
			CHECK(cap.launches[0].name == "fitq_rotate_in_grouped" && cap.launches[0].gx == 64u);

			/* Unrotated uniform grouped gate_up: fused SwiGLU skips rotate_in_grouped & epilogue */
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg, eg, false,
							     fptr(0x60000u), fptr(0x61000u), fptr(0x70000u),
							     4u, 128u, 128u, 64u) == 0);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_gate_up_fitq_wmma");

			/* Rotated-in / unrotated-out uniform fused grouped gate_up: rotate_in_grouped -> fused WMMA SwiGLU */
			HipExpertWeight eg_rin_only = make_fitq_exp(128u, 256u, FitqKind::Packed, FitqCode::T4, 6u, 0u, true, false, false, 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg_rin_only, empty_up, true,
							     fptr(0x60000u), fptr(0x61000u), fptr(0x70000u),
							     4u, 128u, 128u, 64u) == 0);
			CHECK(cap.launches.size() == 2u);
			CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_grouped");
			CHECK_EQ_STR(cap.launches[1].name, "moe_grouped_gate_up_fitq_wmma");

			/* Mixed rotated grouped down: rotate_in_grouped -> wmma -> rotate_out_grouped */
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(lc, fptr(0x70000u), mx_d,
							  fptr(0x60000u), fptr(0x61000u), fptr(0x80000u),
							  4u, 128u, 128u, 64u) == 0);
			CHECK(cap.launches.size() == 3u);
			CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_grouped");
			CHECK(cap.launches[0].gx == 64u);
			CHECK_EQ_STR(cap.launches[1].name, "moe_grouped_down_fitq_wmma");
			CHECK_EQ_STR(cap.launches[2].name, "fitq_rotate_out_grouped");

			/* Separate gate/up with distinct rot_in (!share_rot): two rotate_in_grouped passes + non-zero up_off */
			HipExpertWeight eg_rot1 = make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::T4, 6u, 5u, true, true, false, 4u);
			HipExpertWeight eu_rot2 = make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::T5, 5u, 4u, true, true, false, 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg_rot1, eu_rot2, false,
							     fptr(0x60000u), fptr(0x61000u), fptr(0x70000u),
							     4u, 128u, 128u, 64u) == 0);
			CHECK(cap.launches.size() == 4u);
			CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_grouped");
			CHECK(cap.launches[0].args[11] == 0u);          /* gate out_elem_offset == 0 */
			CHECK_EQ_STR(cap.launches[1].name, "fitq_rotate_in_grouped");
			CHECK(cap.launches[1].args[11] == 64u * 128u);  /* up out_elem_offset == max_rows * K */
			CHECK_EQ_STR(cap.launches[2].name, "moe_grouped_gate_up_fitq_wmma");
			CHECK(cap.launches[2].args[24] == 64u * 128u);  /* up_x_elem_offset == max_rows * K */
			CHECK_EQ_STR(cap.launches[3].name, "moe_grouped_gate_up_swiglu_epilogue_fitq");

			/* Scalar and Mpp paths return -ENOTSUP for grouped WMMA */
			for (MatmulPath bad_path : {MatmulPath::Scalar, MatmulPath::Mpp}) {
				HipQuantLaunchCtx lc_bad = lc;
				lc_bad.matmul_path = bad_path;
				CHECK(reg.launch_moe_grouped_gate_up(lc_bad, fptr(0x50000u), eg_rot, empty_up, true,
								     fptr(0x60000u), fptr(0x61000u), fptr(0x70000u),
								     4u, 128u, 128u, 64u) == -ENOTSUP);
				CHECK(reg.launch_moe_grouped_down(lc_bad, fptr(0x70000u), mx_d,
								  fptr(0x60000u), fptr(0x61000u), fptr(0x80000u),
								  4u, 128u, 128u, 64u) == -ENOTSUP);
			}

			/* Oversized sorted rows exceeding 16 MiB fixed scratch returns -ENOTSUP (per-token fallback) */
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg_rot, empty_up, true,
							     fptr(0x60000u), fptr(0x61000u), fptr(0x70000u),
							     1024u, 128u, 128u, 65536u) == -ENOTSUP);
			CHECK(reg.launch_moe_grouped_down(lc, fptr(0x70000u), mx_d,
							  fptr(0x60000u), fptr(0x61000u), fptr(0x80000u),
							  1024u, 128u, 128u, 65536u) == -ENOTSUP);

			/*
			 * Row bound handed to the scheduler (HipQuantRegistry::max_grouped_moe_rows). eg_rot is fused and
			 * rotated in and out, so SwiGLU cannot fuse: per sorted row one rotated copy plus the raw up
			 * projection, 128 * 4 B each, inside the 16 MiB scratch less its 255 B alignment reserve. mx_d's
			 * rotated down input needs 128 * 4 B per row. The launches take the bound as their explicit
			 * max_sorted_rows and the per-layer veto accepts every row count up to it.
			 */
			constexpr uint32_t kUsableScratch = 16u * 1024u * 1024u - 255u;
			const uint32_t     gu_bound       = reg.max_grouped_moe_rows(eg_rot, empty_up, true, mx_d, 128u, 128u);
			CHECK(gu_bound == kUsableScratch / (2u * 128u * 4u)); /* 16383 */
			CHECK(reg.supports_grouped_moe_layer(eg_rot, empty_up, true, mx_d, gu_bound));
			CHECK(!reg.supports_grouped_moe_layer(eg_rot, empty_up, true, mx_d, 2u * gu_bound));
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg_rot, empty_up, true,
							     fptr(0x60000u), fptr(0x61000u), fptr(0x70000u),
							     4u, 128u, 128u, gu_bound) == 0);
			CHECK(reg.launch_moe_grouped_down(lc, fptr(0x70000u), mx_d,
							  fptr(0x60000u), fptr(0x61000u), fptr(0x80000u),
							  4u, 128u, 128u, gu_bound) == 0);
			CHECK(cap.launches.size() == 6u); /* rotate + wmma + epilogue, then rotate + wmma + rotate_out */
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg_rot, empty_up, true,
							     fptr(0x60000u), fptr(0x61000u), fptr(0x70000u),
							     4u, 128u, 128u, 2u * gu_bound) == -ENOTSUP);

			/* Only the down input rotates here, so the down side sets the bound. */
			const uint32_t dn_bound = reg.max_grouped_moe_rows(eg, eg, false, mx_d, 128u, 128u);
			CHECK(dn_bound == kUsableScratch / (128u * 4u)); /* 32767 */
			CHECK(reg.supports_grouped_moe_layer(eg, eg, false, mx_d, dn_bound));
			CHECK(!reg.supports_grouped_moe_layer(eg, eg, false, mx_d, 2u * dn_bound));
			CHECK(reg.launch_moe_grouped_down(lc, fptr(0x70000u), mx_d,
							  fptr(0x60000u), fptr(0x61000u), fptr(0x80000u),
							  4u, 128u, 128u, dn_bound) == 0);
			CHECK(reg.launch_moe_grouped_down(lc, fptr(0x70000u), mx_d,
							  fptr(0x60000u), fptr(0x61000u), fptr(0x80000u),
							  4u, 128u, 128u, 2u * dn_bound) == -ENOTSUP);

			/* Nothing rotates through scratch and SwiGLU fuses into the GEMM epilogue: unbounded */
			CHECK(reg.max_grouped_moe_rows(eg, eg, false, ed, 128u, 128u) == 0u);
			/* A layer the grouped path vetoes (fused R % 128 != 0) has no bound to report */
			CHECK(reg.max_grouped_moe_rows(eg_seam, empty_up, true, mx_d, 128u, 48u) == 0u);
		}
		CHECK(reg.supports_grouped_moe_layer(eg, eg, false, ed, 64u));

		/*
		 * 6g. L3-pinned deterministic combine offered through HipQuantLaunchCtx::moe_l3_acc (the backend does so for
		 * M <= 32 on device-local VRAM slabs). A FITQ down weight takes it only when nothing rotates its output; the
		 * accumulating kernel writes straight into the slabs (sorted_out is not an argument) and the handler reports
		 * consumption only after a successful launch. Every other case keeps the sorted_out launch sequence.
		 */
		{
			HipMoeL3AccCtx l3{};
			l3.acc_i32              = fptr(0xA0000u);
			l3.ovf_log              = fptr(0xA1000u);
			l3.ovf_count            = fptr(0xA2000u);
			l3.sorted_tok_idx       = fptr(0xA3000u);
			l3.sorted_weights       = fptr(0xA4000u);
			l3.n_tokens             = 4u;
			l3.top_k                = 2u;
			l3.is_device_local_vram = true;

			bool              consumed = false;
			HipQuantLaunchCtx lc_l3    = lc;
			lc_l3.moe_l3_acc_consumed  = &consumed;
			auto grouped_down = [&](const HipExpertWeight &d, const HipMoeL3AccCtx *ctx) -> int {
				consumed         = false;
				lc_l3.moe_l3_acc = ctx;
				cap.launches.clear();
				return reg.launch_moe_grouped_down(lc_l3, fptr(0x70000u), d, fptr(0x60000u), fptr(0x61000u),
								   fptr(0x80000u), 4u, 128u, 128u, 64u);
			};

			/* No context offered: the ordinary launch */
			CHECK(grouped_down(eg, nullptr) == 0);
			CHECK(!consumed);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_fitq_wmma");

			/* Not attested as device-local VRAM (host-mapped memory would need PCIe atomics): never taken */
			l3.is_device_local_vram = false;
			CHECK(grouped_down(eg, &l3) == 0);
			CHECK(!consumed);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_fitq_wmma");
			l3.is_device_local_vram = true;

			/* Unrotated output on device-local VRAM: one accumulating launch. Packed has a centre, Plain8 has none
			 * (the kernel then gets a_sum == nullptr). */
			for (const HipExpertWeight *d : {&eg, &ed}) {
				CHECK(grouped_down(*d, &l3) == 0);
				CHECK(consumed);
				CHECK(cap.launches.size() == 1u);
				const FitqLaunchRec &rec = cap.launches[0];
				CHECK_EQ_STR(rec.name, "moe_grouped_down_fitq_wmma_acc_i32");
				CHECK(rec.gx == 2u && rec.gy == 4u && rec.gz == 1u && rec.bx == 128u);
				CHECK(rec.args.size() == 19u);
				CHECK(rec.args[0] == uptr(0x70000u)); /* act_rot: sorted_act itself, nothing rotates in */
				CHECK(rec.args[3] == uptr(0x60000u) && rec.args[4] == uptr(0x61000u)); /* tile_map, tile_count */
				CHECK(rec.args[5] == uptr(0xA3000u) && rec.args[6] == uptr(0xA4000u)); /* sorted_tok_idx, weights */
				CHECK(rec.args[7] == uptr(0xA0000u) && rec.args[8] == uptr(0xA1000u) &&
				      rec.args[9] == uptr(0xA2000u)); /* acc_i32, ovf_log, ovf_count */
				CHECK(rec.args[12] == 128u && rec.args[13] == 128u && rec.args[14] == 2u); /* K, R, top_k */
				for (uint64_t a : rec.args)
					CHECK(a != uptr(0x80000u)); /* sorted_out is never an argument */
			}

			/* Rotated input, unrotated output: the rotated scratch feeds the accumulating kernel */
			CHECK(grouped_down(g_sep, &l3) == 0);
			CHECK(consumed);
			CHECK(cap.launches.size() == 2u);
			CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_grouped");
			CHECK_EQ_STR(cap.launches[1].name, "moe_grouped_down_fitq_wmma_acc_i32");
			CHECK(cap.launches[1].args[0] == cap.launches[0].args[5] && cap.launches[1].args[0] != uptr(0x70000u));

			/* A rotated output (mixed experts, or a uniform rot_out > 1) still needs sorted_out + rotate_out */
			HipExpertWeight dn_rot =
				make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::T4, 6u, 5u, true, true, false, 4u);
			for (const HipExpertWeight *d : {&mx_d, &dn_rot}) {
				CHECK(grouped_down(*d, &l3) == 0);
				CHECK(!consumed);
				CHECK(cap.launches.size() == 3u);
				CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_grouped");
				CHECK_EQ_STR(cap.launches[1].name, "moe_grouped_down_fitq_wmma");
				CHECK_EQ_STR(cap.launches[2].name, "fitq_rotate_out_grouped");
			}

			/* A missing buffer or top_k == 0 keeps the ordinary launch: the kernel would dereference it */
			for (int field = 0; field < 6; field++) {
				HipMoeL3AccCtx bad = l3;
				switch (field) {
				case 0: bad.acc_i32        = nullptr; break;
				case 1: bad.ovf_log        = nullptr; break;
				case 2: bad.ovf_count      = nullptr; break;
				case 3: bad.sorted_tok_idx = nullptr; break;
				case 4: bad.sorted_weights = nullptr; break;
				default: bad.top_k         = 0u;      break;
				}
				CHECK(grouped_down(eg, &bad) == 0);
				CHECK(!consumed);
				CHECK(cap.launches.size() == 1u);
				CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_fitq_wmma");
			}

			/* A failed accumulating launch is not consumption: the caller must not combine untouched slabs */
			cap.fail_name = "moe_grouped_down_fitq_wmma_acc_i32";
			CHECK(grouped_down(eg, &l3) == -EIO);
			CHECK(!consumed);
			CHECK(cap.launches.empty());
			cap.fail_name.clear();

			/* --fast-prefill selects the INT8-activation kernels for prompt-sized forwards only; the default stays on FP16 */
			lc_l3.fast_prefill_min_tokens = kFastPrefillMinTokens;
			lc_l3.forward_tokens = kFastPrefillMinTokens - 1u;
			CHECK(grouped_down(eg, &l3) == 0);
			CHECK(consumed);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_fitq_wmma_acc_i32");
			CHECK(grouped_down(eg, nullptr) == 0);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_fitq_wmma");
			lc_l3.forward_tokens = kFastPrefillMinTokens;
			CHECK(grouped_down(eg, &l3) == 0);
			CHECK(consumed);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_fitq_wmma_acc_i32"); /* no INT8 accumulating kernel */
			CHECK(grouped_down(eg, nullptr) == 0);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_fitq_wmma_a8");
			lc_l3.fast_prefill_min_tokens = 0u;
			lc_l3.forward_tokens = 0u;
		}
	}

	/* 7. Reloading with live scratch frees existing scratch via its owning dev_ops; final reset leaks zero allocs */
	{
		/* Direct cross-context reload: prior scratch freed via original dev_ops, not new dev_ops */
		const HipQuantOps &ops = hip_fitq_quant_ops();
		FitqHipState       cross_st{};
		FakeDevCtx         ctx_a{}, ctx_b{};
		HipQuantDeviceOps  ops_a{&ctx_a, fake_alloc_upload, fake_free_dev, fake_alloc_dev};
		HipQuantDeviceOps  ops_b{&ctx_b, fake_alloc_upload, fake_free_dev, fake_alloc_dev};
		MockLoader         la, lb;
		CHECK(ops.load_functions(&cross_st, &la, mock_get_fn, &ops_a) == 0);
		CHECK(ctx_a.allocs == 0 && ctx_a.frees == 0);
		CHECK(ops.prepare_format(&cross_st, &ops_a) == 0);
		CHECK(ctx_a.allocs == 1 && ctx_a.dev_allocs == 1 && ctx_a.frees == 0 && ctx_b.allocs == 0);
		CHECK(ops.load_functions(&cross_st, &lb, mock_get_fn, &ops_b) == 0);
		CHECK(ctx_a.allocs == 1 && ctx_a.frees == 1 && ctx_b.allocs == 0 && ctx_b.frees == 0);
		CHECK(ops.prepare_format(&cross_st, &ops_b) == 0);
		CHECK(ctx_b.allocs == 1 && ctx_b.dev_allocs == 1 && ctx_b.frees == 0);
		ops.reset(&cross_st, nullptr);
		CHECK(ctx_b.allocs == 1 && ctx_b.frees == 1);

		loader.names.clear();
		CHECK(reg.load_functions(&loader, mock_get_fn, &dev_ops) == 0);
		CHECK(dev_ctx.allocs == 3 && dev_ctx.frees == 2); /* EXL3 re-allocated; FITQ freed & deferred */
		CHECK(reg.prepare_format(WeightFormat::Fitq) == 0);
		CHECK(dev_ctx.allocs == 4 && dev_ctx.frees == 2);
		reg.reset();
		CHECK(dev_ctx.allocs == 4 && dev_ctx.frees == 4);
		reg.reset();
		CHECK(dev_ctx.allocs == 4 && dev_ctx.frees == 4);
	}
}

void test_hip_fitq_ple_end_to_end(const std::string &mock_lib_path,
				  const std::string &hsaco_path,
				  mock_hip_state *(*get_state)(),
				  void (*reset_state)())
{
	std::printf("[test_hip_fitq_ple_end_to_end]\n");

	/* Build a 1-layer qwen4exp GGUF with ple_hd=32 so PackedRow(T4) (K % 32 == 0) is valid. */
	TempFile base_tf;
	write_minimal_qwen4exp_ple_qsa_gguf(base_tf, 64u, 32u);
	GgufFile base_gguf;
	ModelConfig cfg{};
	CHECK(base_gguf.open(base_tf.path) == 0);
	CHECK(base_gguf.parse_model_config(cfg) == 0);
	CHECK(cfg.ple_head_dim == 32u);

	const uint32_t K = cfg.ple_head_dim;
	const uint32_t R = 128u;
	const FitqCodeSpec *spec = fitq_code_spec(FitqCode::T4);
	CHECK(spec != nullptr);
	const uint32_t S = fitq_packedrow_row_words(*spec, K);
	CHECK(S > 0u);

	/* Construct a valid 2-plane FITQ PackedRow(T4) PLE table + F32 scalar scale = 1.5f. */
	std::vector<uint8_t> ple_words(static_cast<size_t>(R) * S * 4u, 0u);
	std::vector<uint8_t> ple_scales(static_cast<size_t>(R) * 2u, 0u);
	for (uint32_t r = 0u; r < R; r++) {
		for (uint32_t w = 0u; w < S; w++) {
			const uint32_t v = 0x5A3C1973u ^ (r * 0x9E3779B9u + w * 17u);
			std::memcpy(ple_words.data() + (static_cast<size_t>(r) * S + w) * 4u, &v, 4u);
		}
		const uint16_t s16 = hip_test_f32_to_f16(0.25f + 0.01f * static_cast<float>(r & 7u));
		std::memcpy(ple_scales.data() + static_cast<size_t>(r) * 2u, &s16, 2u);
	}
	const float ple_scale_val = 1.5f;
	std::vector<uint8_t> ple_scale_bytes(sizeof(float));
	std::memcpy(ple_scale_bytes.data(), &ple_scale_val, sizeof(float));

	uint32_t unit_bits = 0u;
	const float unit_f = 0.5f;
	std::memcpy(&unit_bits, &unit_f, 4u);

	class FitqPleOverlayStore final : public ModelStore {
	public:
		FitqPleOverlayStore(const GgufFile &base,
				    uint32_t K_in,
				    uint32_t R_in,
				    uint32_t S_in,
				    uint32_t unit_bits_in,
				    const std::vector<uint8_t> &words,
				    const std::vector<uint8_t> &scales,
				    const std::vector<uint8_t> &scalar_scale,
				    bool corrupt_ple,
				    bool corrupt_post_mat = false)
			: base_(base), words_(words), scales_(scales), scalar_scale_(scalar_scale),
			  corrupt_post_mat_(corrupt_post_mat)
		{
			const FitqCodeSpec *sp = fitq_code_spec(FitqCode::T4);
			ple_tv_.name    = "per_layer_token_embd.weight";
			ple_tv_.format  = WeightFormat::Fitq;
			ple_tv_.type    = GgmlType::Unknown;
			ple_tv_.ndims   = 2u;
			ple_tv_.dims[0] = K_in;
			ple_tv_.dims[1] = R_in;
			ple_tv_.dims[2] = 1u;
			ple_tv_.dims[3] = 1u;
			ple_tv_.bundle.format = WeightFormat::Fitq;
			ple_tv_.bundle.ggml_type = GgmlType::Unknown;
			ple_tv_.bundle.bits = sp ? (sp->bits_half / 2u) : 4u;
			ple_tv_.bundle.format_flags = fitq_pack_flags(
				FitqKind::PackedRow, FitqCode::T4, 0u, 0u, false, false, false);
			ple_tv_.bundle.format_meta[0] = fitq_pack_meta0(unit_bits_in, corrupt_ple ? (S_in + 1u) : S_in);
			ple_tv_.bundle.n_planes = 2u;
			ple_tv_.bundle.materialized = false;
			ple_tv_.bundle.planes[0].dtype     = PlaneDtype::U32;
			ple_tv_.bundle.planes[0].layout    = PlaneLayout::RowMajor;
			ple_tv_.bundle.planes[0].tile_r    = 1u;
			ple_tv_.bundle.planes[0].tile_k    = 1u;
			ple_tv_.bundle.planes[0].row_bytes = S_in * 4u;
			ple_tv_.bundle.planes[0].nbytes    = words_.size();
			ple_tv_.bundle.planes[1].dtype     = PlaneDtype::F16;
			ple_tv_.bundle.planes[1].layout    = PlaneLayout::OutputVec;
			ple_tv_.bundle.planes[1].tile_r    = 1u;
			ple_tv_.bundle.planes[1].tile_k    = 1u;
			ple_tv_.bundle.planes[1].row_bytes = 2u;
			ple_tv_.bundle.planes[1].nbytes    = scales_.size();

			scale_tv_.name    = "per_layer_token_embd.scale";
			scale_tv_.format  = WeightFormat::GgmlBlock;
			scale_tv_.type    = GgmlType::F32;
			scale_tv_.ndims   = 1u;
			scale_tv_.dims[0] = 1u;
			scale_tv_.dims[1] = 1u;
			scale_tv_.dims[2] = 1u;
			scale_tv_.dims[3] = 1u;
			scale_tv_.data    = scalar_scale_.data();
			scale_tv_.nbytes  = scalar_scale_.size();
			scale_tv_.bundle.format = WeightFormat::GgmlBlock;
			scale_tv_.bundle.ggml_type = GgmlType::F32;
			scale_tv_.bundle.n_planes = 1u;
			scale_tv_.bundle.materialized = true;
			scale_tv_.bundle.planes[0].data = scalar_scale_.data();
			scale_tv_.bundle.planes[0].nbytes = scalar_scale_.size();
			scale_tv_.bundle.planes[0].dtype = PlaneDtype::F32;
			scale_tv_.bundle.planes[0].layout = PlaneLayout::RowMajor;
			scale_tv_.bundle.planes[0].row_bytes = 4u;
		}

		bool is_open() const override { return base_.is_open(); }
		size_t file_size() const override { return base_.file_size(); }
		size_t shard_count() const override { return base_.shard_count(); }

		const TensorView *find_tensor(const std::string &name) const override
		{
			if (name == "per_layer_token_embd.weight")
				return &ple_tv_;
			if (name == "per_layer_token_embd.scale")
				return &scale_tv_;
			return base_.find_tensor(name);
		}
		void for_each_tensor(
			const std::function<void(const std::string &, const TensorView &)> &fn) const override
		{
			base_.for_each_tensor([&](const std::string &name, const TensorView &tv) {
				if (name == "per_layer_token_embd.weight")
					fn(name, ple_tv_);
				else
					fn(name, tv);
			});
			fn(scale_tv_.name, scale_tv_);
		}
		int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override
		{
			return base_.parse_model_config(out, err);
		}
		int resolve_tokenizer_source(TokenizerSource &tok,
		                             std::string *err = nullptr) const override
		{
			return base_.resolve_tokenizer_source(tok, err);
		}
		int materialize_tensor(const TensorView &tv,
				       std::vector<uint8_t> &scratch,
				       const uint8_t **out_ptr,
				       size_t *out_nbytes,
				       std::string *err = nullptr) const override
		{
			if (tv.name == "per_layer_token_embd.weight")
				return -ENOTSUP;
			if (tv.name == "per_layer_token_embd.scale") {
				*out_ptr = scalar_scale_.data();
				*out_nbytes = scalar_scale_.size();
				return 0;
			}
			return base_.materialize_tensor(tv, scratch, out_ptr, out_nbytes, err);
		}
		int materialize_bundle(const TensorView &tv,
				       std::vector<std::vector<uint8_t>> &plane_scratch,
				       WeightBundle &out,
				       std::string *err = nullptr) const override
		{
			if (tv.name == "per_layer_token_embd.weight") {
				/* Populate plane_scratch to exercise HipBackend::ple_table_scratch_ lifetime. */
				plane_scratch.clear();
				plane_scratch.push_back(words_);
				plane_scratch.push_back(scales_);
				out = ple_tv_.bundle;
				out.materialized = !corrupt_post_mat_;
				out.planes[0].data = plane_scratch[0].data();
				out.planes[1].data = plane_scratch[1].data();
				return 0;
			}
			if (tv.name == "per_layer_token_embd.scale") {
				plane_scratch.clear();
				out = scale_tv_.bundle;
				return 0;
			}
			return base_.materialize_bundle(tv, plane_scratch, out, err);
		}

	private:
		const GgufFile &base_;
		std::vector<uint8_t> words_;
		std::vector<uint8_t> scales_;
		std::vector<uint8_t> scalar_scale_;
		bool corrupt_post_mat_ = false;
		TensorView ple_tv_{};
		TensorView scale_tv_{};
	};

	/* Negative: malformed pre- and post-materialization FITQ PLE bundles are rejected with zero leaks */
	reset_state();
	{
		FitqPleOverlayStore bad_store(base_gguf, K, R, S, unit_bits,
					      ple_words, ple_scales, ple_scale_bytes, /*corrupt_ple=*/true);
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(bad_store, cfg, 0u, 1u, true, true) == -EINVAL);
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->host_malloc_count == get_state()->host_free_count);

	reset_state();
	{
		FitqPleOverlayStore bad_post(base_gguf, K, R, S, unit_bits,
					     ple_words, ple_scales, ple_scale_bytes,
					     /*corrupt_ple=*/false, /*corrupt_post_mat=*/true);
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(bad_post, cfg, 0u, 1u, true, true) == -EINVAL);
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->host_malloc_count == get_state()->host_free_count);

	/* Positive: FITQ PackedRow(T4) PLE table + scale=1.5f loads, runs single-slot & batched, cleans up */
	reset_state();
	{
		FitqPleOverlayStore store(base_gguf, K, R, S, unit_bits,
					  ple_words, ple_scales, ple_scale_bytes, /*corrupt_ple=*/false);
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(store, cfg, 0u, 1u, true, true) == 0);

		KvPoolConfig kv_cfg{64u, 2u, 32u, KvCacheType::F16, KvCacheType::F16};
		CHECK(hip->alloc_state_paged(kv_cfg) == 0);

		mock_hip_state *st = get_state();
		const int32_t prompt[4] = {3, 5, 7, 9};
		const int h2d_before = st->h2d_memcpy_count;
		const size_t h2d_bytes_before = st->h2d_memcpy_bytes;
		CHECK(hip->set_ple_tokens_slot(0u, prompt, 0u, 4u) == 0);
		/* set_ple_tokens_slot() gathers from FITQ PackedRow PLE table and uploads 4 * ple_in * 4 bytes H2D */
		CHECK(st->h2d_memcpy_count > h2d_before);
		CHECK(st->h2d_memcpy_bytes == h2d_bytes_before + 4u * 4u * K * sizeof(float));
		CHECK(hip->embed_tokens(prompt, 4u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, 4u) == 0);

		/* Batched decode step with FITQ PLE table */
		const BatchItem batch[2] = {{0u, 4u}, {1u, 0u}};
		const int32_t btoks[2] = {11, 13};
		CHECK(hip->set_ple_tokens_batched(batch, btoks, 2u) == 0);
		CHECK(hip->embed_tokens(btoks, 2u) == 0);
		CHECK(hip->run_layer_range_batched(0u, 1u, batch, 2u) == 0);
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->host_malloc_count == get_state()->host_free_count);

	/* Sharded FITQ PackedRow PLE (4 shards) + rotated FITQ Packed fused QSA blk.0.indexer.qk_proj.weight */
	{
		class ShardedPleFusedQsaStore final : public ModelStore {
		public:
			ShardedPleFusedQsaStore(const GgufFile &base,
						const ModelConfig &mcfg,
						uint32_t K_in,
						uint32_t S_in,
						uint32_t unit_bits_in,
						const std::vector<uint8_t> &words,
						const std::vector<uint8_t> &scales,
						bool skip_shard_2,
						uint32_t qk_rot_out_log2 = 4u /* rot_out=16 divides 32 and 16 */)
				: base_(base), skip_shard_2_(skip_shard_2)
			{
				const uint32_t shard_rows[4] = {33u, 31u, 35u, 29u};
				const FitqCodeSpec *sp = fitq_code_spec(FitqCode::T4);
				uint32_t r_off = 0u;
				for (uint32_t s = 0u; s < 4u; s++) {
					const uint32_t nr = shard_rows[s];
					const size_t w_off = static_cast<size_t>(r_off) * S_in * 4u;
					const size_t w_len = static_cast<size_t>(nr) * S_in * 4u;
					const size_t s_off = static_cast<size_t>(r_off) * 2u;
					const size_t s_len = static_cast<size_t>(nr) * 2u;
					shard_words_[s].assign(words.begin() + static_cast<ptrdiff_t>(w_off),
							       words.begin() + static_cast<ptrdiff_t>(w_off + w_len));
					shard_scales_[s].assign(scales.begin() + static_cast<ptrdiff_t>(s_off),
								scales.begin() + static_cast<ptrdiff_t>(s_off + s_len));
					TensorView &tv = shard_tv_[s];
					tv.name    = "per_layer_token_embd.shard." + std::to_string(s) + ".weight";
					tv.format  = WeightFormat::Fitq;
					tv.type    = GgmlType::Unknown;
					tv.ndims   = 2u;
					tv.dims[0] = K_in;
					tv.dims[1] = nr;
					tv.dims[2] = 1u;
					tv.dims[3] = 1u;
					tv.bundle.format       = WeightFormat::Fitq;
					tv.bundle.ggml_type    = GgmlType::Unknown;
					tv.bundle.bits         = sp ? (sp->bits_half / 2u) : 4u;
					tv.bundle.format_flags = fitq_pack_flags(
						FitqKind::PackedRow, FitqCode::T4, 0u, 0u, false, false, false);
					tv.bundle.format_meta[0] = fitq_pack_meta0(unit_bits_in, S_in);
					tv.bundle.n_planes       = 2u;
					tv.bundle.materialized   = false;
					tv.bundle.planes[0]      = {nullptr, w_len, S_in * 4u, 0u,
								    PlaneDtype::U32, PlaneLayout::RowMajor, 1u, 1u, 0u};
					tv.bundle.planes[1]      = {nullptr, s_len, 2u, 0u,
								    PlaneDtype::F16, PlaneLayout::OutputVec, 1u, 1u, 0u};
					r_off += nr;
				}
				/* Build 4-plane rotated FITQ Packed T4 fused QSA blk.0.indexer.qk_proj.weight [d=32, R=48] */
				const uint64_t qk_rows = static_cast<uint64_t>(mcfg.indexer_n_heads) * mcfg.indexer_head_dim +
							 mcfg.indexer_head_dim;
				const uint32_t qk_k = mcfg.d_model;
				const uint32_t W = sp ? sp->W : 32u;
				const uint32_t row_bytes0 = (qk_k / 16u) * W * 4u;
				const size_t p0_bytes = static_cast<size_t>(qk_rows / 16u) * row_bytes0;
				const size_t p1_bytes = static_cast<size_t>(qk_rows) * 2u;
				const size_t p2_bytes = static_cast<size_t>((qk_k + 31u) / 32u) * 4u;
				const size_t p3_bytes = static_cast<size_t>((qk_rows + 31u) / 32u) * 4u;
				qk_p0_.assign(p0_bytes, 0x5Au);
				qk_p1_.resize(p1_bytes, 0u);
				for (uint64_t r = 0u; r < qk_rows; r++) {
					const uint16_t s16 = hip_test_f32_to_f16(0.125f);
					std::memcpy(qk_p1_.data() + r * 2u, &s16, 2u);
				}
				qk_p2_.assign(p2_bytes, 0xA5u);
				qk_p3_.assign(p3_bytes, 0x0Fu);
				if ((qk_rows & 31u) != 0u) {
					uint32_t last = 0u;
					std::memcpy(&last, qk_p3_.data() + p3_bytes - 4u, 4u);
					last &= (1u << (qk_rows & 31u)) - 1u;
					std::memcpy(qk_p3_.data() + p3_bytes - 4u, &last, 4u);
				}
				qk_tv_.name    = "blk.0.indexer.qk_proj.weight";
				qk_tv_.format  = WeightFormat::Fitq;
				qk_tv_.type    = GgmlType::Unknown;
				qk_tv_.ndims   = 2u;
				qk_tv_.dims[0] = qk_k;
				qk_tv_.dims[1] = qk_rows;
				qk_tv_.dims[2] = 1u;
				qk_tv_.dims[3] = 1u;
				qk_tv_.bundle.format       = WeightFormat::Fitq;
				qk_tv_.bundle.ggml_type    = GgmlType::Unknown;
				qk_tv_.bundle.bits         = sp ? (sp->bits_half / 2u) : 4u;
				qk_tv_.bundle.format_flags = fitq_pack_flags(
					FitqKind::Packed, FitqCode::T4, 5u /* rot_in=32 */, qk_rot_out_log2,
					true, true, false);
				qk_tv_.bundle.format_meta[0] = fitq_pack_meta0(unit_bits_in, W);
				qk_tv_.bundle.n_planes       = 4u;
				qk_tv_.bundle.materialized   = true;
				qk_tv_.bundle.planes[0]      = {qk_p0_.data(), p0_bytes, row_bytes0, 0u,
								PlaneDtype::U32, PlaneLayout::Tiled2D, 16u, 16u, 0u};
				qk_tv_.bundle.planes[1]      = {qk_p1_.data(), p1_bytes, 2u, 0u,
								PlaneDtype::F16, PlaneLayout::OutputVec, 1u, 1u, 0u};
				qk_tv_.bundle.planes[2]      = {qk_p2_.data(), p2_bytes, 0u, 0u,
								PlaneDtype::U32, PlaneLayout::InputVec, 1u, 1u, 0u};
				qk_tv_.bundle.planes[3]      = {qk_p3_.data(), p3_bytes, 4u, 0u,
								PlaneDtype::U32, PlaneLayout::Tiled2D, 32u, 1u, 0u};
			}

			bool is_open() const override { return base_.is_open(); }
			size_t file_size() const override { return base_.file_size(); }
			size_t shard_count() const override { return base_.shard_count(); }

			const TensorView *find_tensor(const std::string &name) const override
			{
				if (name == "per_layer_token_embd.weight" ||
				    name == "blk.0.indexer.q_proj.weight" ||
				    name == "blk.0.indexer.k_proj.weight")
					return nullptr;
				if (name == qk_tv_.name)
					return &qk_tv_;
				for (uint32_t s = 0u; s < 4u; s++) {
					if (skip_shard_2_ && s == 2u)
						continue;
					if (name == shard_tv_[s].name)
						return &shard_tv_[s];
				}
				return base_.find_tensor(name);
			}
			void for_each_tensor(
				const std::function<void(const std::string &, const TensorView &)> &fn) const override
			{
				base_.for_each_tensor([&](const std::string &name, const TensorView &tv) {
					if (name == "per_layer_token_embd.weight" ||
					    name == "blk.0.indexer.q_proj.weight" ||
					    name == "blk.0.indexer.k_proj.weight")
						return;
					fn(name, tv);
				});
				fn(qk_tv_.name, qk_tv_);
				for (uint32_t s = 0u; s < 4u; s++) {
					if (skip_shard_2_ && s == 2u)
						continue;
					fn(shard_tv_[s].name, shard_tv_[s]);
				}
			}
			int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override
			{
				return base_.parse_model_config(out, err);
			}
			int resolve_tokenizer_source(TokenizerSource &tok,
			                             std::string *err = nullptr) const override
			{
				return base_.resolve_tokenizer_source(tok, err);
			}
			int materialize_tensor(const TensorView &tv,
					       std::vector<uint8_t> &scratch,
					       const uint8_t **out_ptr,
					       size_t *out_nbytes,
					       std::string *err = nullptr) const override
			{
				if (tv.format == WeightFormat::Fitq)
					return -ENOTSUP;
				return base_.materialize_tensor(tv, scratch, out_ptr, out_nbytes, err);
			}
			int materialize_bundle(const TensorView &tv,
					       std::vector<std::vector<uint8_t>> &plane_scratch,
					       WeightBundle &out,
					       std::string *err = nullptr) const override
			{
				for (uint32_t s = 0u; s < 4u; s++) {
					if (tv.name == shard_tv_[s].name) {
						plane_scratch.clear();
						plane_scratch.push_back(shard_words_[s]);
						plane_scratch.push_back(shard_scales_[s]);
						out = shard_tv_[s].bundle;
						out.materialized = true;
						out.planes[0].data = plane_scratch[0].data();
						out.planes[1].data = plane_scratch[1].data();
						return 0;
					}
				}
				if (tv.name == qk_tv_.name) {
					plane_scratch.clear();
					out = qk_tv_.bundle;
					return 0;
				}
				return base_.materialize_bundle(tv, plane_scratch, out, err);
			}

		private:
			const GgufFile &base_;
			bool skip_shard_2_ = false;
			std::vector<uint8_t> shard_words_[4];
			std::vector<uint8_t> shard_scales_[4];
			TensorView shard_tv_[4]{};
			std::vector<uint8_t> qk_p0_;
			std::vector<uint8_t> qk_p1_;
			std::vector<uint8_t> qk_p2_;
			std::vector<uint8_t> qk_p3_;
			TensorView qk_tv_{};
		};

		/* Non-contiguous shard gap (0,1,3 without 2) must fail manifest validation cleanly */
		reset_state();
		{
			ShardedPleFusedQsaStore gap_store(base_gguf, cfg, K, S, unit_bits,
							  ple_words, ple_scales, /*skip_shard_2=*/true);
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(gap_store, cfg, 0u, 1u, true, true) == -EINVAL);
		}
		CHECK(get_state()->active_allocs == 0);
		CHECK(get_state()->host_malloc_count == get_state()->host_free_count);

		/* Rotated FITQ fused QSA with rot_out=32 not dividing idx_k rows (16) must fail cleanly */
		reset_state();
		{
			ShardedPleFusedQsaStore bad_ro(base_gguf, cfg, K, S, unit_bits,
						       ple_words, ple_scales, /*skip_shard_2=*/false,
						       /*qk_rot_out_log2=*/5u /* rot_out=32 */);
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(bad_ro, cfg, 0u, 1u, true, true) == -EINVAL);
		}
		CHECK(get_state()->active_allocs == 0);
		CHECK(get_state()->host_malloc_count == get_state()->host_free_count);

		/* Valid 4-shard FITQ PLE + rotated FITQ Packed fused QSA loads, runs, zero leaks */
		reset_state();
		{
			ShardedPleFusedQsaStore sh_store(base_gguf, cfg, K, S, unit_bits,
							 ple_words, ple_scales, /*skip_shard_2=*/false);
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(sh_store, cfg, 0u, 1u, true, true) == 0);

			KvPoolConfig kv_cfg{64u, 2u, 32u, KvCacheType::F16, KvCacheType::F16};
			CHECK(hip->alloc_state_paged(kv_cfg) == 0);

			mock_hip_state *st = get_state();
			const int32_t prompt[4] = {3, 5, 7, 9};
			const size_t h2d_bytes_before = st->h2d_memcpy_bytes;
			CHECK(hip->set_ple_tokens_slot(0u, prompt, 0u, 4u) == 0);
			CHECK(st->h2d_memcpy_bytes == h2d_bytes_before + 4u * 4u * K * sizeof(float));
			CHECK(hip->embed_tokens(prompt, 4u) == 0);
			CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, 4u) == 0);

			const BatchItem batch[2] = {{0u, 4u}, {1u, 0u}};
			const int32_t btoks[2] = {11, 13};
			CHECK(hip->set_ple_tokens_batched(batch, btoks, 2u) == 0);
			CHECK(hip->embed_tokens(btoks, 2u) == 0);
			CHECK(hip->run_layer_range_batched(0u, 1u, batch, 2u) == 0);
		}
		CHECK(get_state()->active_allocs == 0);
		CHECK(get_state()->host_malloc_count == get_state()->host_free_count);
	}
}

/*
 * HipBackend::max_grouped_moe_prefill_tokens() over a real load_model: the mini qwen4exp MoE (d_model 32, 4 routed
 * experts, top_k 2, d_ff_expert 32) with FITQ Packed(T4) experts and input rotation. Gate and up are separate device
 * tensors, so each sorted row rotates two copies plus a raw up row through the 16 MiB grouped scratch; the down
 * input rotates one copy.
 */
void test_hip_fitq_moe_chunk_cap(const std::string &mock_lib_path,
				 const std::string &hsaco_path,
				 mock_hip_state *(*get_state)(),
				 void (*reset_state)())
{
	std::printf("[test_hip_fitq_moe_chunk_cap]\n");

	TempFile base_tf;
	write_minimal_qwen4exp_ple_qsa_gguf(base_tf);
	GgufFile    base_gguf;
	ModelConfig cfg{};
	CHECK(base_gguf.open(base_tf.path) == 0);
	CHECK(base_gguf.parse_model_config(cfg) == 0);
	CHECK(cfg.d_model == 32u && cfg.n_experts == 4u && cfg.n_experts_used == 2u && cfg.d_ff_expert == 32u);

	constexpr uint32_t  kDim     = 32u;
	constexpr uint32_t  kExperts = 4u;
	const FitqCodeSpec *spec     = fitq_code_spec(FitqCode::T4);
	CHECK(spec != nullptr);
	uint32_t    unit_bits = 0u;
	const float unit      = 0.5f;
	std::memcpy(&unit_bits, &unit, sizeof(unit_bits));
	const uint32_t flags = fitq_pack_flags(FitqKind::Packed, FitqCode::T4, /*rot_in_log2=*/5u,
					       /*rot_out_log2=*/0u, /*has_si=*/true, /*has_so=*/false,
					       /*mixed=*/false);
	const uint32_t si_plane = fitq_sign_in_plane(flags);
	CHECK(si_plane < kMaxWeightPlanes);

	/* One [kDim x kDim x kExperts] FITQ expert tensor: tiled weights, F16 row scales, input sign vector. */
	auto make_view = [&](const std::string &name) {
		TensorView tv;
		tv.name    = name;
		tv.format  = WeightFormat::Fitq;
		tv.type    = GgmlType::Unknown;
		tv.ndims   = 3u;
		tv.dims[0] = kDim;
		tv.dims[1] = kDim;
		tv.dims[2] = kExperts;
		WeightBundle &b  = tv.bundle;
		b.format         = WeightFormat::Fitq;
		b.ggml_type      = GgmlType::Unknown;
		b.bits           = spec->bits_half / 2u;
		b.format_flags   = flags;
		b.format_meta[0] = fitq_pack_meta0(unit_bits, spec->W);
		b.n_planes       = fitq_expected_n_planes(flags);
		b.materialized   = false;
		WeightPlane &w   = b.planes[0];
		w.dtype          = PlaneDtype::U32;
		w.layout         = PlaneLayout::Tiled2D;
		w.tile_r         = 16u;
		w.tile_k         = 16u;
		w.row_bytes      = (kDim / 16u) * spec->W * 4u;
		w.expert_stride  = static_cast<uint64_t>(kDim / 16u) * w.row_bytes;
		w.nbytes         = static_cast<size_t>(w.expert_stride) * kExperts;
		WeightPlane &s   = b.planes[1];
		s.dtype          = PlaneDtype::F16;
		s.layout         = PlaneLayout::OutputVec;
		s.tile_r         = 1u;
		s.tile_k         = 1u;
		s.row_bytes      = 2u;
		s.expert_stride  = static_cast<uint64_t>(kDim) * 2u;
		s.nbytes         = static_cast<size_t>(s.expert_stride) * kExperts;
		WeightPlane &si  = b.planes[si_plane];
		si.dtype         = PlaneDtype::U32;
		si.layout        = PlaneLayout::InputVec;
		si.tile_r        = 1u;
		si.tile_k        = 1u;
		si.expert_stride = ((static_cast<uint64_t>(kDim) + 31u) / 32u) * 4u;
		si.nbytes        = static_cast<size_t>(si.expert_stride) * kExperts;
		return tv;
	};

	class FitqExpertOverlayStore final : public ModelStore {
	public:
		FitqExpertOverlayStore(const GgufFile &base, std::vector<TensorView> views)
			: base_(base), views_(std::move(views))
		{
		}

		bool is_open() const override { return base_.is_open(); }
		size_t file_size() const override { return base_.file_size(); }
		size_t shard_count() const override { return base_.shard_count(); }

		const TensorView *find_tensor(const std::string &name) const override
		{
			if (const TensorView *tv = overlay(name))
				return tv;
			return base_.find_tensor(name);
		}
		void for_each_tensor(
			const std::function<void(const std::string &, const TensorView &)> &fn) const override
		{
			base_.for_each_tensor([&](const std::string &name, const TensorView &tv) {
				const TensorView *o = overlay(name);
				fn(name, o ? *o : tv);
			});
		}
		int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override
		{
			return base_.parse_model_config(out, err);
		}
		int resolve_tokenizer_source(TokenizerSource &tok,
		                             std::string *err = nullptr) const override
		{
			return base_.resolve_tokenizer_source(tok, err);
		}
		int materialize_tensor(const TensorView &tv,
				       std::vector<uint8_t> &scratch,
				       const uint8_t **out_ptr,
				       size_t *out_nbytes,
				       std::string *err = nullptr) const override
		{
			if (overlay(tv.name))
				return -ENOTSUP;
			return base_.materialize_tensor(tv, scratch, out_ptr, out_nbytes, err);
		}
		int materialize_bundle(const TensorView &tv,
				       std::vector<std::vector<uint8_t>> &plane_scratch,
				       WeightBundle &out,
				       std::string *err = nullptr) const override
		{
			const TensorView *o = overlay(tv.name);
			if (!o)
				return base_.materialize_bundle(tv, plane_scratch, out, err);
			plane_scratch.assign(o->bundle.n_planes, std::vector<uint8_t>());
			out              = o->bundle;
			out.materialized = true;
			for (uint32_t p = 0u; p < o->bundle.n_planes; p++) {
				plane_scratch[p].assign(o->bundle.planes[p].nbytes, 0u);
				out.planes[p].data = plane_scratch[p].data();
			}
			return 0;
		}

	private:
		const TensorView *overlay(const std::string &name) const
		{
			for (const TensorView &v : views_) {
				if (v.name == name)
					return &v;
			}
			return nullptr;
		}

		const GgufFile         &base_;
		std::vector<TensorView> views_;
	};

	std::vector<TensorView> views;
	views.push_back(make_view("blk.0.ffn_gate_exps.weight"));
	views.push_back(make_view("blk.0.ffn_up_exps.weight"));
	views.push_back(make_view("blk.0.ffn_down_exps.weight"));

	reset_state();
	{
		FitqExpertOverlayStore store(base_gguf, std::move(views));
		auto                   hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		const auto *hip_mc = hip->moe_cache_capability();
		CHECK(hip_mc != nullptr);
		CHECK(hip_mc->max_grouped_moe_prefill_tokens() ==
		      0u); /* nothing loaded: no grouped MoE layer to bound */
		CHECK(hip->load_model(store, cfg, 0u, 1u, true, true) == 0);

		constexpr uint32_t kUsableScratch = 16u * 1024u * 1024u - 255u;
		const uint32_t     gate_up_row    = 2u * kDim * 4u + kDim * 4u; /* two rotated copies + raw up row */
		const uint32_t     down_row       = kDim * 4u;
		const uint32_t     rows = std::min(kUsableScratch / gate_up_row, kUsableScratch / down_row);
		CHECK(rows == 43690u);
		CHECK(hip_mc->max_grouped_moe_prefill_tokens() ==
		      rows / cfg.n_experts_used); /* 21845 */

		CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
		CHECK(hip_mc->max_grouped_moe_prefill_tokens() ==
		      0u); /* the scalar path never groups: nothing to bound */
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->host_malloc_count == get_state()->host_free_count);
}

void add_hip_test_nvfp4_2d(std::vector<MlxSfTensor> &list,
			   const std::string &stem,
			   uint64_t R,
			   uint64_t K,
			   bool with_global,
			   bool with_input,
			   std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> bdist(0u, 255u);
	std::uniform_int_distribution<uint32_t> sdist(0x08u, 0x3Fu);
	std::vector<uint8_t> w(static_cast<size_t>(R * (K / 2u)));
	std::vector<uint8_t> s(static_cast<size_t>(R * (K / 16u)));
	for (uint8_t &v : w) v = static_cast<uint8_t>(bdist(rng));
	for (uint8_t &v : s) v = static_cast<uint8_t>(sdist(rng));
	list.push_back(MlxSfTensor{stem + ".weight", "U8", {R, K / 2u}, std::move(w)});
	list.push_back(MlxSfTensor{stem + ".weight_scale", "F8_E4M3", {R, K / 16u}, std::move(s)});
	if (with_global)
		add_mlx_float_tensor(list, stem + ".weight_scale_2", {1u}, {0.5f}, "F32");
	if (with_input)
		add_mlx_float_tensor(list, stem + ".input_scale", {1u}, {0.25f}, "F32");
}

void add_hip_test_nvfp4_3d(std::vector<MlxSfTensor> &list,
			   const std::string &stem,
			   uint64_t E,
			   uint64_t R,
			   uint64_t K,
			   bool per_exp_global,
			   bool with_input,
			   std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> bdist(0u, 255u);
	std::uniform_int_distribution<uint32_t> sdist(0x08u, 0x3Fu);
	std::vector<uint8_t> w(static_cast<size_t>(E * R * (K / 2u)));
	std::vector<uint8_t> s(static_cast<size_t>(E * R * (K / 16u)));
	for (uint8_t &v : w) v = static_cast<uint8_t>(bdist(rng));
	for (uint8_t &v : s) v = static_cast<uint8_t>(sdist(rng));
	list.push_back(MlxSfTensor{stem + ".weight", "U8", {E, R, K / 2u}, std::move(w)});
	list.push_back(MlxSfTensor{stem + ".weight_scale", "F8_E4M3", {E, R, K / 16u}, std::move(s)});
	if (per_exp_global)
		add_mlx_float_tensor(list, stem + ".weight_scale_2", {E}, std::vector<float>(static_cast<size_t>(E), 0.5f), "F32");
	else
		add_mlx_float_tensor(list, stem + ".weight_scale_2", {1u}, {0.5f}, "F32");
	if (with_input) {
		if (per_exp_global)
			add_mlx_float_tensor(list, stem + ".input_scale", {E}, std::vector<float>(static_cast<size_t>(E), 0.25f), "F32");
		else
			add_mlx_float_tensor(list, stem + ".input_scale", {1u}, {0.25f}, "F32");
	}
}

void add_hip_test_mxfp4_2d(std::vector<MlxSfTensor> &list,
			   const std::string &stem,
			   uint64_t R,
			   uint64_t K,
			   bool use_blocks_3d,
			   std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> bdist(0u, 255u);
	std::uniform_int_distribution<uint32_t> sdist(120u, 126u);
	std::vector<uint8_t> w(static_cast<size_t>(R * (K / 2u)));
	std::vector<uint8_t> s(static_cast<size_t>(R * (K / 32u)));
	for (uint8_t &v : w) v = static_cast<uint8_t>(bdist(rng));
	for (uint8_t &v : s) v = static_cast<uint8_t>(sdist(rng));
	if (use_blocks_3d) {
		list.push_back(MlxSfTensor{stem + ".blocks", "U8", {R, K / 32u, 16u}, std::move(w)});
		list.push_back(MlxSfTensor{stem + ".scales", "U8", {R, K / 32u}, std::move(s)});
	} else {
		list.push_back(MlxSfTensor{stem + ".weight", "U8", {R, K / 2u}, std::move(w)});
		list.push_back(MlxSfTensor{stem + ".weight_scale", "U8", {R, K / 32u}, std::move(s)});
	}
}

void add_hip_test_mxfp4_3d(std::vector<MlxSfTensor> &list,
			   const std::string &stem,
			   uint64_t E,
			   uint64_t R,
			   uint64_t K,
			   bool use_blocks_4d,
			   std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> bdist(0u, 255u);
	std::uniform_int_distribution<uint32_t> sdist(120u, 126u);
	std::vector<uint8_t> w(static_cast<size_t>(E * R * (K / 2u)));
	std::vector<uint8_t> s(static_cast<size_t>(E * R * (K / 32u)));
	for (uint8_t &v : w) v = static_cast<uint8_t>(bdist(rng));
	for (uint8_t &v : s) v = static_cast<uint8_t>(sdist(rng));
	if (use_blocks_4d) {
		list.push_back(MlxSfTensor{stem + ".blocks", "U8", {E, R, K / 32u, 16u}, std::move(w)});
		list.push_back(MlxSfTensor{stem + ".scales", "U8", {E, R, K / 32u}, std::move(s)});
	} else {
		list.push_back(MlxSfTensor{stem + ".weight", "U8", {E, R, K / 2u}, std::move(w)});
		list.push_back(MlxSfTensor{stem + ".weight_scale", "U8", {E, R, K / 32u}, std::move(s)});
	}
}

bool mock_log_has_kernel(const mock_hip_state *st, const char *name)
{
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0)
			return true;
	}
	return false;
}

void test_hip_fp4_end_to_end(const std::string &mock_lib_path,
			     const std::string &hsaco_path,
			     mock_hip_state *(*get_state)(),
			     void (*reset_state)())
{
	/* 16a. ModelOpt NVFP4 (block-16) Qwen3.5-MoE checkpoint:
	 *      - dense 2/3/4-plane projections, split-row linear projections, native 3D switch_mlp
	 *        (per-expert weight_scale_2 + input_scale and shared scalar weight_scale_2),
	 *      - stacked per-expert experts.{e}.*, multi-plane total_nbytes() H2D upload accounting,
	 *        exhaustive OOM / H2D rollback, decode GEMV + MoE decode + prefill WMMA + grouped MoE WMMA. */
	{
		const uint32_t V = 64u, D = 64u, NH = 2u, NKV = 2u, HD = 32u;
		const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
		const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD; /* 96 */
		const uint32_t SINN = SVH * SVD;                  /* 32 */
		const uint32_t NE = 4u, NK = 2u, DFF_E = 64u, DFF_S = 64u;

		TempDir td("fp4_nvfp4_moe");
		CHECK(!td.path.empty());
		std::mt19937 rng(4242u);

		JsonValue tc = JsonValue::make_object();
		tc["model_type"]                      = "qwen3_5_moe_text";
		tc["vocab_size"]                      = static_cast<int64_t>(V);
		tc["num_hidden_layers"]               = 2;
		tc["hidden_size"]                     = static_cast<int64_t>(D);
		tc["num_attention_heads"]             = static_cast<int64_t>(NH);
		tc["num_key_value_heads"]             = static_cast<int64_t>(NKV);
		tc["head_dim"]                        = static_cast<int64_t>(HD);
		tc["rms_norm_eps"]                    = 1e-6;
		tc["tie_word_embeddings"]             = true;
		tc["attn_output_gate"]                = true;
		tc["full_attention_interval"]         = 2;
		tc["linear_conv_kernel_dim"]          = 4;
		tc["linear_num_key_heads"]            = static_cast<int64_t>(SKH);
		tc["linear_num_value_heads"]          = static_cast<int64_t>(SVH);
		tc["linear_key_head_dim"]             = static_cast<int64_t>(SKD);
		tc["linear_value_head_dim"]           = static_cast<int64_t>(SVD);
		tc["num_experts"]                     = static_cast<int64_t>(NE);
		tc["num_experts_per_tok"]             = static_cast<int64_t>(NK);
		tc["moe_intermediate_size"]           = static_cast<int64_t>(DFF_E);
		tc["shared_expert_intermediate_size"] = static_cast<int64_t>(DFF_S);
		JsonValue lt = JsonValue::make_array();
		lt.push_back("linear_attention");
		lt.push_back("full_attention");
		tc["layer_types"] = std::move(lt);
		JsonValue rp = JsonValue::make_object();
		rp["rope_theta"] = 10000000.0;
		rp["partial_rotary_factor"] = 0.25;
		tc["rope_parameters"] = std::move(rp);

		JsonValue qcfg = JsonValue::make_object();
		qcfg["quant_method"] = "modelopt";
		qcfg["quant_algo"]   = "NVFP4";
		qcfg["group_size"]   = 16;

		JsonValue root = JsonValue::make_object();
		root["model_type"]          = "qwen3_5_moe";
		root["quantization_config"] = std::move(qcfg);
		root["text_config"]         = std::move(tc);
		write_mlx_text(td.path / "config.json", json_stringify(root));
		write_mlx_tiny_tokenizer(td.path, V);

		std::vector<MlxSfTensor> ts;
		add_mlx_float_tensor(ts, "language_model.model.embed_tokens.weight", {V, D}, std::vector<float>(V * D, 0.05f), "BF16");
		add_mlx_float_tensor(ts, "language_model.model.norm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");

		/* Layer 0: LinearAttention + native 3D switch_mlp (4-plane per-expert gate/up, 3-plane shared down) */
		const std::string p0 = "language_model.model.layers.0.";
		add_mlx_float_tensor(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		add_hip_test_nvfp4_2d(ts, p0 + "linear_attn.in_proj_qkvz", SQKV + SINN, D, true, true, rng);
		add_hip_test_nvfp4_2d(ts, p0 + "linear_attn.in_proj_ba", 2u * SVH, D, true, false, rng);
		add_hip_test_nvfp4_2d(ts, p0 + "linear_attn.out_proj", D, SINN, true, true, rng);
		add_mlx_float_tensor(ts, p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u}, std::vector<float>(SQKV * 4u, 0.1f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f), "F32");
		add_mlx_float_tensor(ts, p0 + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f), "BF16");
		add_mlx_float_tensor(ts, p0 + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "mlp.gate.weight", {NE, D}, std::vector<float>(NE * D, 0.02f), "BF16");
		add_hip_test_nvfp4_3d(ts, p0 + "mlp.switch_mlp.gate_proj", NE, DFF_E, D, true, true, rng);
		add_hip_test_nvfp4_3d(ts, p0 + "mlp.switch_mlp.up_proj", NE, DFF_E, D, true, false, rng);
		add_hip_test_nvfp4_3d(ts, p0 + "mlp.switch_mlp.down_proj", NE, D, DFF_E, false, false, rng);
		add_mlx_float_tensor(ts, p0 + "mlp.shared_expert_gate.weight", {1u, D}, std::vector<float>(D, 0.01f), "BF16");
		add_hip_test_nvfp4_2d(ts, p0 + "mlp.shared_expert.gate_proj", DFF_S, D, true, true, rng);
		add_hip_test_nvfp4_2d(ts, p0 + "mlp.shared_expert.up_proj", DFF_S, D, true, false, rng);
		add_hip_test_nvfp4_2d(ts, p0 + "mlp.shared_expert.down_proj", D, DFF_S, false, false, rng);

		/* Layer 1: FullAttention + per-expert experts.{e}.* */
		const std::string p1 = "language_model.model.layers.1.";
		add_mlx_float_tensor(ts, p1 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p1 + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 0.0f), "BF16");
		add_hip_test_nvfp4_2d(ts, p1 + "self_attn.q_proj", 2u * NH * HD, D, true, true, rng);
		add_hip_test_nvfp4_2d(ts, p1 + "self_attn.k_proj", NKV * HD, D, true, false, rng);
		add_hip_test_nvfp4_2d(ts, p1 + "self_attn.v_proj", NKV * HD, D, false, false, rng);
		add_hip_test_nvfp4_2d(ts, p1 + "self_attn.o_proj", D, NH * HD, true, true, rng);
		add_mlx_float_tensor(ts, p1 + "mlp.gate.weight", {NE, D}, std::vector<float>(NE * D, 0.03f), "BF16");
		for (uint32_t e = 0u; e < NE; e++) {
			const std::string ep = p1 + "mlp.experts." + std::to_string(e) + ".";
			add_hip_test_nvfp4_2d(ts, ep + "gate_proj", DFF_E, D, true, true, rng);
			add_hip_test_nvfp4_2d(ts, ep + "up_proj", DFF_E, D, true, false, rng);
			add_hip_test_nvfp4_2d(ts, ep + "down_proj", D, DFF_E, true, false, rng);
		}
		add_mlx_float_tensor(ts, p1 + "mlp.shared_expert_gate.weight", {1u, D}, std::vector<float>(D, 0.01f), "BF16");
		add_hip_test_nvfp4_2d(ts, p1 + "mlp.shared_expert.gate_proj", DFF_S, D, true, true, rng);
		add_hip_test_nvfp4_2d(ts, p1 + "mlp.shared_expert.up_proj", DFF_S, D, true, false, rng);
		add_hip_test_nvfp4_2d(ts, p1 + "mlp.shared_expert.down_proj", D, DFF_S, true, false, rng);
		write_mlx_safetensors(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig mcfg;
		CHECK(store->parse_model_config(mcfg, &err) == 0);
		CHECK(mcfg.arch == ArchKind::Qwen35Moe);

		/* Verify TensorView::total_nbytes() accounts for all 4 NVFP4 planes */
		const TensorView *q1_tv = store->find_tensor("blk.1.attn_q.weight");
		CHECK(q1_tv != nullptr && q1_tv->format == WeightFormat::Fp4 && q1_tv->bundle.n_planes == 4u);
		const uint64_t q1_expected_bytes =
			static_cast<uint64_t>(2u * NH * HD) * (D / 2u) +
			static_cast<uint64_t>(2u * NH * HD) * (D / 16u) +
			sizeof(float) + sizeof(float);
		CHECK(q1_tv->total_nbytes() == q1_expected_bytes);

		/* Verify full model load + decode (GEMV + MoE decode) + prefill (WMMA + grouped MoE WMMA) */
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(*store, mcfg, 0u, 2u, true, true) == 0);
			CHECK(hip->alloc_state(32u) == 0);

			mock_hip_state *st = get_state();
			std::vector<float> logits(V, 0.0f);

			/* Decode (n_tokens = 1): matmul_fp4_gemv + moe_gate_up_swiglu_fp4 + moe_down_weighted_reduce_fp4 */
			const int32_t tok1 = 3;
			st->launch_log_count = 0;
			CHECK(hip->embed_tokens(&tok1, 1u) == 0);
			CHECK(hip->run_layer_range(0u, 2u, 0u, 1u) == 0);
			CHECK(hip->final_norm_and_lm_head(1u, true, logits.data()) == 0);
			CHECK(mock_log_has_kernel(st, "matmul_fp4_gemv"));
			CHECK(mock_log_has_kernel(st, "moe_gate_up_swiglu_fp4"));
			CHECK(mock_log_has_kernel(st, "moe_down_weighted_reduce_fp4"));

			/* Prefill (n_tokens = 8): matmul_fp4_wmma + token-grouped moe_grouped_*_fp4_wmma */
			const int32_t tok8[8] = {1, 2, 3, 4, 5, 6, 7, 8};
			st->launch_log_count = 0;
			CHECK(hip->embed_tokens(tok8, 8u) == 0);
			CHECK(hip->run_layer_range(0u, 2u, 1u, 8u) == 0);
			CHECK(hip->final_norm_and_lm_head(8u, true, logits.data()) == 0);
			CHECK(mock_log_has_kernel(st, "matmul_fp4_wmma"));
			CHECK(mock_log_has_kernel(st, "moe_grouped_gate_up_swiglu_fp4_wmma"));
			CHECK(mock_log_has_kernel(st, "moe_grouped_down_fp4_wmma"));
		}
		CHECK(get_state()->active_allocs == 0);

		/* Sliced experts_only worker [1, 3): verify exact multi-plane byte accounting + OOM/H2D rollback */
		const size_t exp_nv_per_exp = static_cast<size_t>(DFF_E) * (D / 2u) + static_cast<size_t>(DFF_E) * (D / 16u);
		const size_t exp_dn_per_exp = static_cast<size_t>(D) * (DFF_E / 2u) + static_cast<size_t>(D) * (DFF_E / 16u);
		const size_t expected_worker_bytes =
			/* Layer 0 gate: 2 exp * (w+s) + 2*4B gscale + 2*4B iscale (4 planes) */
			2u * exp_nv_per_exp + 2u * 4u + 2u * 4u +
			/* Layer 0 up:   2 exp * (w+s) + 2*4B gscale (3 planes) */
			2u * exp_nv_per_exp + 2u * 4u +
			/* Layer 0 down: 2 exp * (w+s) + 1*4B shared gscale (3 planes!) */
			2u * exp_dn_per_exp + 4u +
			/* Layer 1 gate: 2 exp * (w+s) + 2*4B gscale + 2*4B iscale (4 planes) */
			2u * exp_nv_per_exp + 2u * 4u + 2u * 4u +
			/* Layer 1 up:   2 exp * (w+s) + 2*4B gscale (3 planes) */
			2u * exp_nv_per_exp + 2u * 4u +
			/* Layer 1 down: 2 exp * (w+s) + 2*4B gscale (3 planes) */
			2u * exp_dn_per_exp + 2u * 4u;
		const int expected_worker_planes = 4 + 3 + 3 + 4 + 3 + 3; /* 20 planes total */

		reset_state();
		{
			auto worker = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(worker != nullptr);
			mock_hip_state *st = get_state();
			const int base_allocs = st->active_allocs;
			const int base_mallocs = st->malloc_count;
			const int base_h2d_cnt = st->h2d_memcpy_count;
			const size_t base_h2d_bytes = st->h2d_memcpy_bytes;

			ExpertSlice es{};
			es.exp_start    = 1u;
			es.exp_end      = 3u;
			es.experts_only = true;
			CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) == 0);
			CHECK((st->malloc_count - base_mallocs) == expected_worker_planes);
			CHECK((st->h2d_memcpy_count - base_h2d_cnt) == expected_worker_planes);
			CHECK((st->h2d_memcpy_bytes - base_h2d_bytes) == expected_worker_bytes);

			for (int k = 0; k < expected_worker_planes; k++) {
				st->free_while_async_pending = 0;
				st->fail_malloc_after = k;
				CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) == -ENOMEM);
				st->fail_malloc_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}
			for (int k = 0; k < expected_worker_planes; k++) {
				st->free_while_async_pending = 0;
				st->fail_memcpy_after = k;
				CHECK(worker->load_model(*store, mcfg, 0u, 2u, false, false, es) == -EIO);
				st->fail_memcpy_after = -1;
				CHECK(st->active_allocs == base_allocs);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->pending_async_ops == 0);
			}
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 16b. OCP MXFP4 (block-32 U8 E8M0) Qwen3.5-MoE checkpoint with fused 4D gate_up_proj.blocks/.scales:
	 *      verify multi-plane total_nbytes() upload accounting + decode + prefill WMMA + grouped MoE WMMA. */
	{
		const uint32_t V = 64u, D = 64u, NH = 2u, NKV = 2u, HD = 32u;
		const uint32_t NE = 4u, NK = 2u, DFF_E = 64u, DFF_S = 64u;

		TempDir td("fp4_mxfp4_moe");
		CHECK(!td.path.empty());
		std::mt19937 rng(9191u);

		JsonValue qcfg = JsonValue::make_object();
		qcfg["quant_method"] = "mxfp4";
		qcfg["group_size"]   = 32;

		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"]                      = "qwen3_5_moe";
		cfg["vocab_size"]                      = static_cast<int64_t>(V);
		cfg["num_hidden_layers"]               = 1;
		cfg["hidden_size"]                     = static_cast<int64_t>(D);
		cfg["num_attention_heads"]             = static_cast<int64_t>(NH);
		cfg["num_key_value_heads"]             = static_cast<int64_t>(NKV);
		cfg["head_dim"]                        = static_cast<int64_t>(HD);
		cfg["rms_norm_eps"]                    = 1e-6;
		cfg["tie_word_embeddings"]             = true;
		cfg["attn_output_gate"]                = true;
		cfg["full_attention_interval"]         = 1;
		cfg["num_experts"]                     = static_cast<int64_t>(NE);
		cfg["num_experts_per_tok"]             = static_cast<int64_t>(NK);
		cfg["moe_intermediate_size"]           = static_cast<int64_t>(DFF_E);
		cfg["shared_expert_intermediate_size"] = static_cast<int64_t>(DFF_S);
		cfg["quantization_config"]             = std::move(qcfg);
		write_mlx_text(td.path / "config.json", json_stringify(cfg));
		write_mlx_tiny_tokenizer(td.path, V);

		std::vector<MlxSfTensor> ts;
		add_mlx_float_tensor(ts, "model.embed_tokens.weight", {V, D}, std::vector<float>(V * D, 0.05f), "BF16");
		add_mlx_float_tensor(ts, "model.norm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		const std::string p0 = "model.layers.0.";
		add_mlx_float_tensor(ts, p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 0.0f), "BF16");
		add_mlx_float_tensor(ts, p0 + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 0.0f), "BF16");
		add_hip_test_mxfp4_2d(ts, p0 + "self_attn.q_proj", 2u * NH * HD, D, true, rng);
		add_hip_test_mxfp4_2d(ts, p0 + "self_attn.k_proj", NKV * HD, D, false, rng);
		add_hip_test_mxfp4_2d(ts, p0 + "self_attn.v_proj", NKV * HD, D, true, rng);
		add_hip_test_mxfp4_2d(ts, p0 + "self_attn.o_proj", D, NH * HD, false, rng);
		add_mlx_float_tensor(ts, p0 + "mlp.gate.weight", {NE, D}, std::vector<float>(NE * D, 0.02f), "BF16");
		add_hip_test_mxfp4_3d(ts, p0 + "mlp.experts.gate_up_proj", NE, 2u * DFF_E, D, true, rng);
		add_hip_test_mxfp4_3d(ts, p0 + "mlp.switch_mlp.down_proj", NE, D, DFF_E, false, rng);
		add_mlx_float_tensor(ts, p0 + "mlp.shared_expert_gate.weight", {1u, D}, std::vector<float>(D, 0.01f), "BF16");
		add_hip_test_mxfp4_2d(ts, p0 + "mlp.shared_expert.gate_proj", DFF_S, D, true, rng);
		add_hip_test_mxfp4_2d(ts, p0 + "mlp.shared_expert.up_proj", DFF_S, D, false, rng);
		add_hip_test_mxfp4_2d(ts, p0 + "mlp.shared_expert.down_proj", D, DFF_S, true, rng);
		write_mlx_safetensors(td.path / "model.safetensors", ts);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig mcfg;
		CHECK(store->parse_model_config(mcfg, &err) == 0);

		const TensorView *gu_tv = store->find_tensor("blk.0.ffn_gate_up_exps.weight");
		CHECK(gu_tv != nullptr && gu_tv->format == WeightFormat::Fp4 &&
		      fp4_is_mxfp4(gu_tv->bundle.format_flags) && gu_tv->bundle.n_planes == 2u);
		const uint64_t expected_gu_total =
			static_cast<uint64_t>(NE) * (2u * DFF_E) * (D / 2u + D / 32u);
		CHECK(gu_tv->total_nbytes() == expected_gu_total);

		/* Verify experts_only upload matches exact 2-plane MXFP4 bytes */
		reset_state();
		{
			auto worker = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(worker != nullptr);
			mock_hip_state *st = get_state();
			const int base_mallocs = st->malloc_count;
			const size_t base_h2d_bytes = st->h2d_memcpy_bytes;
			ExpertSlice es{};
			es.exp_start    = 0u;
			es.exp_end      = 2u;
			es.experts_only = true;
			CHECK(worker->load_model(*store, mcfg, 0u, 1u, false, false, es) == 0);
			/* fused gate_up (2 planes) + down (2 planes) = 4 planes */
			CHECK((st->malloc_count - base_mallocs) == 4);
			const size_t exp_bytes =
				2u * static_cast<size_t>(2u * DFF_E) * (D / 2u + D / 32u) +
				2u * static_cast<size_t>(D) * (DFF_E / 2u + DFF_E / 32u);
			CHECK((st->h2d_memcpy_bytes - base_h2d_bytes) == exp_bytes);
		}
		CHECK(get_state()->active_allocs == 0);

		/* Full MXFP4 load + decode + prefill WMMA + grouped MoE WMMA */
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(*store, mcfg, 0u, 1u, true, true) == 0);
			CHECK(hip->alloc_state(32u) == 0);

			mock_hip_state *st = get_state();
			std::vector<float> logits(V, 0.0f);
			const int32_t tok1 = 2;
			st->launch_log_count = 0;
			CHECK(hip->embed_tokens(&tok1, 1u) == 0);
			CHECK(hip->run_layer_range(0u, 1u, 0u, 1u) == 0);
			CHECK(hip->final_norm_and_lm_head(1u, true, logits.data()) == 0);
			CHECK(mock_log_has_kernel(st, "matmul_fp4_gemv"));
			CHECK(mock_log_has_kernel(st, "moe_gate_up_swiglu_fp4"));
			CHECK(mock_log_has_kernel(st, "moe_down_weighted_reduce_fp4"));

			const int32_t tok8[8] = {1, 2, 3, 4, 5, 6, 7, 8};
			st->launch_log_count = 0;
			CHECK(hip->embed_tokens(tok8, 8u) == 0);
			CHECK(hip->run_layer_range(0u, 1u, 1u, 8u) == 0);
			CHECK(hip->final_norm_and_lm_head(8u, true, logits.data()) == 0);
			CHECK(mock_log_has_kernel(st, "matmul_fp4_wmma"));
			CHECK(mock_log_has_kernel(st, "moe_grouped_gate_up_swiglu_fp4_wmma"));
			CHECK(mock_log_has_kernel(st, "moe_grouped_down_fp4_wmma"));
		}
		CHECK(get_state()->active_allocs == 0);
	}
}

/* An experts-only HipBackend over a MoE GGUF plus a CPU-visible zero-copy shared slot (route table + activations). */
struct WmmaMoeWorker {
	std::unique_ptr<ComputeBackend> hip; /* declared first, so it is destroyed after the shared slot */
	macrdna_metal_ctx_t             *mctx   = nullptr;
	macrdna_metal_buf_t             *shared = nullptr;
	void                           *cpu    = nullptr;

	WmmaMoeWorker() = default;
	WmmaMoeWorker(const WmmaMoeWorker &)            = delete;
	WmmaMoeWorker &operator=(const WmmaMoeWorker &) = delete;
	~WmmaMoeWorker()
	{
		if (shared)
			(void)macrdna_metal_buf_destroy(shared);
		if (mctx)
			macrdna_metal_ctx_destroy(mctx);
	}
};

constexpr size_t kWmmaSharedBytes = 262144u;
constexpr size_t kWmmaRouteOff    = 65536u;
constexpr size_t kWmmaOutOff      = 131072u;

bool wmma_open_moe_worker(WmmaMoeWorker &w,
			  const std::string &mock_lib_path,
			  const std::string &hsaco_path,
			  GgufFile          &gguf,
			  ModelConfig       &cfg,
			  uint32_t           exp_start,
			  uint32_t           exp_end,
			  MatmulPath         path = MatmulPath::Auto)
{
	w.hip = create_hip_backend(mock_lib_path, hsaco_path);
	if (!w.hip || w.hip->set_matmul_path(path) != 0)
		return false;
	ExpertSlice sl{};
	sl.exp_start    = exp_start;
	sl.exp_end      = exp_end;
	sl.experts_only = true;
	if (w.hip->load_model(gguf, cfg, 0u, cfg.n_layers, false, false, sl) != 0 || w.hip->alloc_state(32u) != 0)
		return false;
	if (macrdna_metal_ctx_create(&w.mctx) != 0 ||
	    macrdna_metal_hip_alloc(w.mctx, w.hip->hip_alloc_fns(), kWmmaSharedBytes,
				   MACRDNA_METAL_FLAG_ALLOW_STAGED, &w.shared) != 0)
		return false;
	struct macrdna_metal_buf_info bi{};
	if (macrdna_metal_buf_get_info(w.shared, &bi) != 0)
		return false;
	w.cpu = bi.cpu_ptr;
	return w.cpu != nullptr;
}

/* One layer-0 MoE expert pass over n_tokens routed tokens (the route table is rewritten for n_tokens first). */
int wmma_run_moe(WmmaMoeWorker &w, uint32_t n_tokens, uint32_t top_k, uint32_t n_exp)
{
	write_moe_route(w.cpu, kWmmaRouteOff, n_tokens, top_k, n_exp);
	return w.hip->run_moe_experts_from_shared(0u, n_tokens, w.shared, 0u, kWmmaRouteOff, kWmmaOutOff, true);
}

/* hipMalloc calls made by the first MoE pass on a fresh worker (scratch is allocated lazily by that pass). */
int wmma_first_pass_allocs(const std::string &mock_lib_path, const std::string &hsaco_path,
			   mock_hip_state *(*get_state)(), void (*reset_state)(),
			   GgufFile &gguf, ModelConfig &cfg, uint32_t exp_start, uint32_t exp_end,
			   MatmulPath path, uint32_t n_tokens)
{
	reset_state();
	WmmaMoeWorker w;
	if (!wmma_open_moe_worker(w, mock_lib_path, hsaco_path, gguf, cfg, exp_start, exp_end, path))
		return -1;
	const int before = get_state()->malloc_count;
	if (wmma_run_moe(w, n_tokens, cfg.n_experts_used, cfg.n_experts) != 0)
		return -1;
	return get_state()->malloc_count - before;
}

/* Stage 1A HipBackend: matmul path selection, dense prefill routing and token-grouped MoE dispatch */
void test_hip_wmma_backend(const std::string &mock_lib_path,
			   const std::string &hsaco_path,
			   mock_hip_state *(*get_state)(),
			   void (*reset_state)())
{
	/* 1. set_matmul_path: Auto / Scalar / Wmma accepted (Auto resolves to the RDNA 4 matrix cores); Mpp
	 *    (Metal 4 only) is rejected with -ENOTSUP and leaves the previous selection untouched */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->active_matmul_path() == MatmulPath::Wmma);
		CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
		CHECK(hip->active_matmul_path() == MatmulPath::Scalar);
		CHECK(hip->set_matmul_path(MatmulPath::Mpp) == -ENOTSUP);
		CHECK(hip->active_matmul_path() == MatmulPath::Scalar);
		CHECK(hip->set_matmul_path(MatmulPath::Wmma) == 0);
		CHECK(hip->active_matmul_path() == MatmulPath::Wmma);
		CHECK(hip->set_matmul_path(MatmulPath::Mpp) == -ENOTSUP);
		CHECK(hip->active_matmul_path() == MatmulPath::Wmma);
		CHECK(hip->set_matmul_path(MatmulPath::Auto) == 0);
		CHECK(hip->active_matmul_path() == MatmulPath::Wmma);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 2. Every kernel symbol is required: a missing one (any of the 232 quant symbols, including the
	 *    *_wmma / grouped ones, the 34 SiTU ones and the 30 EXL3 ones, or the three MoE grouping kernels) fails creation with the module unloaded */
	reset_state();
	int n_symbols = 0;
	std::vector<std::string> symbol_names;
	{
		void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
		CHECK(mock != nullptr);
		auto function_name = reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
		CHECK(function_name != nullptr);
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		n_symbols = get_state()->get_fn_calls;
		for (int k = 0; k < n_symbols; k++)
			symbol_names.emplace_back(function_name(k));
	}
	CHECK(n_symbols > static_cast<int>(kSymTotal) + 3);
	for (int k = 0; k < n_symbols; k++) {
		reset_state();
		get_state()->fail_get_fn_index = k;
		if (symbol_names[static_cast<size_t>(k)].rfind("dflash2_", 0) == 0) {
			/* The DFlash2 drafter kernels are optional: a missing one only disables the DFlash2 drafter. */
			auto be_no_d2 = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(be_no_d2 != nullptr);
			std::string d2_err;
			CHECK(be_no_d2->sidecar_drafter_host() != nullptr);
			CHECK_EQ(be_no_d2->sidecar_drafter_host()->load(SidecarDrafterKind::DFlash2,
			                                                "/nonexistent", &d2_err),
			         -ENOTSUP);
			CHECK_EQ(be_no_d2->set_hidden_tap_layers({0u}), -ENOTSUP);
			be_no_d2.reset();
			CHECK(get_state()->active_allocs == 0);
			continue;
		}
		CHECK(create_hip_backend(mock_lib_path, hsaco_path) == nullptr);
		CHECK(get_state()->module_load_count == 1);
		CHECK(get_state()->module_unload_count == 1);
		CHECK(get_state()->active_allocs == 0);
	}

	/* 3. Dense prefill (Qwen3, F16 weights): n_tokens < 8 stays on the scalar kernels, n_tokens >= 8 takes the
	 *    matrix-core kernels, and an explicit Scalar selection pins the scalar kernels again */
	TempFile q3_tf;
	write_minimal_qwen3_gguf(q3_tf, 16u, GgmlType::F16);
	GgufFile    q3_gguf;
	ModelConfig q3_cfg;
	CHECK(q3_gguf.open(q3_tf.path) == 0);
	CHECK(q3_gguf.parse_model_config(q3_cfg) == 0);

	/* Missing only a DFlash2-only kernel (dflash2_sw_gqa_attn) keeps tap capture enabled once a model is loaded,
	 * whereas missing dflash2_capture_tap keeps set_hidden_tap_layers returning -ENOTSUP. */
	for (int k = 0; k < n_symbols; k++) {
		const std::string &sym = symbol_names[static_cast<size_t>(k)];
		if (sym != "dflash2_capture_tap" && sym != "dflash2_sw_gqa_attn")
			continue;
		reset_state();
		get_state()->fail_get_fn_index = k;
		auto be_tap = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(be_tap != nullptr);
		CHECK_EQ(be_tap->load_model(q3_gguf, q3_cfg, 0u, q3_cfg.n_layers, true, true), 0);
		std::string d2_err;
		CHECK_EQ(be_tap->sidecar_drafter_host()->load(SidecarDrafterKind::DFlash2,
		                                              "/nonexistent", &d2_err),
		         -ENOTSUP);
		const int expected_tap_rc = (sym == "dflash2_capture_tap") ? -ENOTSUP : 0;
		CHECK_EQ(be_tap->set_hidden_tap_layers({0u}), expected_tap_rc);
		be_tap.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(q3_gguf, q3_cfg, 0u, q3_cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(32u) == 0);
		mock_hip_state *st = get_state();

		std::vector<int32_t> toks(16);
		for (size_t i = 0u; i < toks.size(); i++)
			toks[i] = static_cast<int32_t>(i % q3_cfg.vocab_size);
		auto prefill = [&](uint32_t n) -> int {
			st->launch_log_count = 0;
			int rc = hip->embed_tokens(toks.data(), n);
			if (rc == 0)
				rc = hip->run_layer_range(0u, q3_cfg.n_layers, 0u, n);
			return rc;
		};
		/* matmul_* launches in the mock log, split into WMMA (…_wmma) and scalar / GEMV kernels */
		auto matmuls = [&](bool wmma) -> int {
			int count = 0;
			for (int i = 0; i < st->launch_log_count; i++) {
				const std::string nm = st->launch_log[i].name;
				const bool is_wmma   = nm.size() > 5u && nm.compare(nm.size() - 5u, 5u, "_wmma") == 0;
				if (nm.rfind("matmul_", 0u) == 0 && is_wmma == wmma)
					count++;
			}
			return count;
		};

		CHECK(prefill(7u) == 0);
		CHECK_EQ(matmuls(true), 0);
		CHECK(matmuls(false) > 0);
		auto count_k = [&](const char *name) -> int {
			int count = 0;
			for (int i = 0; i < st->launch_log_count; i++) {
				if (std::strcmp(st->launch_log[i].name, name) == 0)
					count++;
			}
			return count;
		};
		/* 2-layer dense model fuses pre-FFN + inter-layer residual+norm (leaving layer 0 rmsnorm & last add_residual). */
		CHECK_EQ(count_k("rmsnorm"), 1);
		CHECK_EQ(count_k("add_residual_rmsnorm"), static_cast<int>(2u * q3_cfg.n_layers - 1u));
		CHECK_EQ(count_k("add_residual"), 1);
		CHECK(prefill(8u) == 0);
		CHECK(matmuls(true) > 0);
		CHECK_EQ(matmuls(false), 0);
		CHECK(prefill(16u) == 0);
		const int wmma_matmuls_16 = matmuls(true);
		CHECK(wmma_matmuls_16 > 0);

		CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
		CHECK(prefill(16u) == 0);
		CHECK_EQ(matmuls(true), 0);
		CHECK(matmuls(false) > 0);
		CHECK(hip->set_matmul_path(MatmulPath::Wmma) == 0);
		CHECK(prefill(16u) == 0);
		CHECK_EQ(matmuls(true), wmma_matmuls_16);
		CHECK_EQ(matmuls(false), 0);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 3b. F32 projection weights keep the exact FP32 scalar kernels at every batch size and path */
	{
		TempFile q3_f32_tf;
		write_minimal_qwen3_gguf(q3_f32_tf);
		GgufFile    q3f_gguf;
		ModelConfig q3f_cfg;
		CHECK(q3f_gguf.open(q3_f32_tf.path) == 0);
		CHECK(q3f_gguf.parse_model_config(q3f_cfg) == 0);
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(q3f_gguf, q3f_cfg, 0u, q3f_cfg.n_layers, true, true) == 0);
			CHECK(hip->alloc_state(32u) == 0);
			mock_hip_state *st = get_state();
			std::vector<int32_t> toks(16);
			for (size_t i = 0u; i < toks.size(); i++)
				toks[i] = static_cast<int32_t>(i % q3f_cfg.vocab_size);
			for (MatmulPath p : {MatmulPath::Auto, MatmulPath::Wmma}) {
				CHECK(hip->set_matmul_path(p) == 0);
				st->launch_log_count = 0;
				CHECK(hip->embed_tokens(toks.data(), 16u) == 0);
				CHECK(hip->run_layer_range(0u, q3f_cfg.n_layers, 0u, 16u) == 0);
				int scalar = 0, wmma = 0;
				for (int i = 0; i < st->launch_log_count; i++) {
					const std::string nm = st->launch_log[i].name;
					if (nm.rfind("matmul_", 0u) != 0u)
						continue;
					if (nm.size() > 5u && nm.compare(nm.size() - 5u, 5u, "_wmma") == 0)
						wmma++;
					else
						scalar++;
				}
				CHECK_EQ(wmma, 0);
				CHECK(scalar > 0);
			}
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 3c. K-quant / I-quant projections and token embedding end to end (Qwen3, d_model = d_ff = 256, head_dim 128):
	 *     the embedding decodes through embed_lookup, n_tokens < 8 runs matmul_<fmt>, n_tokens >= 8 matmul_<fmt>_wmma,
	 *     and a pinned Scalar path keeps the scalar kernels */
	for (const SuperBlockCase &c : kSuperBlockCases) {
		TempFile sb_tf;
		write_minimal_qwen3_gguf(sb_tf, 128u, c.type, 256u, 256u, c.type);
		GgufFile    sb_gguf;
		ModelConfig sb_cfg;
		CHECK(sb_gguf.open(sb_tf.path) == 0);
		CHECK(sb_gguf.parse_model_config(sb_cfg) == 0);
		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(sb_gguf, sb_cfg, 0u, sb_cfg.n_layers, true, true) == 0);
			CHECK(hip->alloc_state(32u) == 0);
			mock_hip_state *st = get_state();
			std::vector<int32_t> toks(16);
			for (size_t i = 0u; i < toks.size(); i++)
				toks[i] = static_cast<int32_t>(i % sb_cfg.vocab_size);
			const std::string scalar_name = std::string("matmul_") + c.tag;
			const std::string wmma_name   = scalar_name + "_wmma";
			auto launches_of = [&](const std::string &name) -> int {
				int count = 0;
				for (int i = 0; i < st->launch_log_count; i++) {
					if (name == st->launch_log[i].name)
						count++;
				}
				return count;
			};
			auto pass = [&](uint32_t n) -> int {
				st->launch_log_count = 0;
				int rc = hip->embed_tokens(toks.data(), n);
				if (rc == 0)
					rc = hip->run_layer_range(0u, sb_cfg.n_layers, 0u, n);
				return rc;
			};
			CHECK(pass(7u) == 0);
			CHECK_EQ(launches_of("embed_lookup"), 1);
			CHECK(launches_of(scalar_name) > 0);
			CHECK_EQ(launches_of(wmma_name), 0);
			CHECK(pass(8u) == 0);
			CHECK_EQ(launches_of("embed_lookup"), 1);
			CHECK(launches_of(wmma_name) > 0);
			CHECK_EQ(launches_of(scalar_name), 0);
			CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
			CHECK(pass(8u) == 0);
			CHECK(launches_of(scalar_name) > 0);
			CHECK_EQ(launches_of(wmma_name), 0);
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 4. Token-grouped MoE on an experts-only worker (4-expert F32 model, top_k = 2, d_model = d_ff = 32) */
	TempFile moe_tf;
	write_minimal_qwen35moe_gguf(moe_tf);
	GgufFile    moe_gguf;
	ModelConfig moe_cfg;
	CHECK(moe_gguf.open(moe_tf.path) == 0);
	CHECK(moe_gguf.parse_model_config(moe_cfg) == 0);
	const uint32_t top_k = moe_cfg.n_experts_used, d_model = moe_cfg.d_model, d_ff = moe_cfg.d_ff_expert;
	CHECK(top_k == 2u && d_model == 32u && d_ff == 32u && moe_cfg.n_experts == 4u);
	const std::string kGu = "moe_grouped_gate_up_swiglu_f32_wmma", kDn = "moe_grouped_down_f32_wmma";
	const std::string kGuScalar = "moe_gate_up_swiglu_f32", kDnScalar = "moe_down_weighted_reduce_f32";
	const uint32_t    gu_gx = (d_ff + 63u) / 64u, dn_gx = (d_model + 63u) / 64u;

	reset_state();
	{
		WmmaMoeWorker w;
		CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, moe_gguf, moe_cfg, 0u, 2u));
		mock_hip_state *st = get_state();

		/* n_tokens < kMoeGroupMinTokens keeps the per-token kernels: zero decode regression */
		for (uint32_t n : {1u, 7u}) {
			st->launch_log_count = 0;
			CHECK(wmma_run_moe(w, n, top_k, 4u) == 0);
			CHECK(wmma_per_token_sequence_ok(st, kGuScalar, kDnScalar));
		}

		/* n_tokens = 8 / 16 / 100 on 2 local experts: max_tiles = min(T, n_local + T / 64) = 2 / 2 / 5 */
		const struct { uint32_t n, max_tiles; } kGrouped[] = {{8u, 2u}, {16u, 2u}, {100u, 5u}};
		for (const auto &c : kGrouped) {
			st->launch_log_count = 0;
			CHECK(wmma_run_moe(w, c.n, top_k, 4u) == 0);
			CHECK(wmma_grouped_sequence_ok(st, kGu, kDn, gu_gx, dn_gx, c.max_tiles, c.n, top_k, d_model));
		}

		/* 200 tokens exceed the 128-token scratch capacity: scratch (grouped buffers included) is regrown and
		 * the grid bound follows the new batch: T = 400 -> max_tiles = 2 + 6 = 8 */
		st->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 200u, top_k, 4u) == 0);
		CHECK(wmma_grouped_sequence_ok(st, kGu, kDn, gu_gx, dn_gx, 8u, 200u, top_k, d_model));
		/* ...and a smaller batch afterwards reuses the larger scratch with its own (smaller) bound */
		st->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		CHECK(wmma_grouped_sequence_ok(st, kGu, kDn, gu_gx, dn_gx, 2u, 16u, top_k, d_model));

		/* Scalar pins the per-token kernels, Auto / Wmma regroup */
		CHECK(w.hip->set_matmul_path(MatmulPath::Scalar) == 0);
		st->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		CHECK(wmma_per_token_sequence_ok(st, kGuScalar, kDnScalar));
		CHECK(w.hip->set_matmul_path(MatmulPath::Wmma) == 0);
		st->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		CHECK(wmma_grouped_sequence_ok(st, kGu, kDn, gu_gx, dn_gx, 2u, 16u, top_k, d_model));
	}
	CHECK(get_state()->active_allocs == 0);

	/* Full 4-expert range: max_tiles = min(32, 4) = 4 */
	reset_state();
	{
		WmmaMoeWorker w;
		CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, moe_gguf, moe_cfg, 0u, 4u));
		get_state()->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		CHECK(wmma_grouped_sequence_ok(get_state(), kGu, kDn, gu_gx, dn_gx, 4u, 16u, top_k, d_model));
	}
	CHECK(get_state()->active_allocs == 0);

	/* Trunk backend (not experts-only, owns experts [2, 4) + the embedded MTP block): the split-MoE local step
	 * takes the same grouped path */
	reset_state();
	{
		auto trunk = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(trunk != nullptr);
		ExpertSlice sl{};
		sl.exp_start = 2u;
		sl.exp_end   = 4u;
		sl.load_mtp  = true;
		CHECK(trunk->load_model(moe_gguf, moe_cfg, 0u, moe_cfg.n_layers, true, true, sl) == 0);
		CHECK(trunk->alloc_state(32u) == 0);
		std::vector<int32_t> toks(16);
		for (size_t i = 0u; i < toks.size(); i++)
			toks[i] = static_cast<int32_t>(i % moe_cfg.vocab_size);
		CHECK(trunk->embed_tokens(toks.data(), 16u) == 0);
		get_state()->launch_log_count = 0;
		CHECK(trunk->run_layer_split_moe_local(0u, 16u) == 0);
		CHECK(wmma_grouped_sequence_ok(get_state(), kGu, kDn, gu_gx, dn_gx, 2u, 16u, top_k, d_model));
	}
	CHECK(get_state()->active_allocs == 0);

	/* 5. Grouped scratch policy: the Scalar path never provisions it (exactly the 6 grouping buffers
	 *    fewer), and switching to Auto afterwards re-provisions it on the next pass */
	const int allocs_scalar = wmma_first_pass_allocs(mock_lib_path, hsaco_path, get_state, reset_state, moe_gguf,
							 moe_cfg, 0u, 2u, MatmulPath::Scalar, 16u);
	const int allocs_auto   = wmma_first_pass_allocs(mock_lib_path, hsaco_path, get_state, reset_state, moe_gguf,
							 moe_cfg, 0u, 2u, MatmulPath::Auto, 16u);
	CHECK(allocs_scalar > 0);
	CHECK_EQ(allocs_auto - allocs_scalar, 6);
	reset_state();
	{
		WmmaMoeWorker w;
		CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, moe_gguf, moe_cfg, 0u, 2u, MatmulPath::Scalar));
		mock_hip_state *st = get_state();
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		const int base = st->active_allocs;
		CHECK(w.hip->set_matmul_path(MatmulPath::Auto) == 0);
		st->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		CHECK(wmma_grouped_sequence_ok(st, kGu, kDn, gu_gx, dn_gx, 2u, 16u, top_k, d_model));
		CHECK_EQ(st->active_allocs - base, 6);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 6. Rollback: a hipMalloc failure at ANY scratch allocation of the first pass (the 6 grouping buffers
	 *    included) returns -ENOMEM with nothing leaked, and a clean retry then groups normally */
	for (int k = 0; k < allocs_auto; k++) {
		reset_state();
		WmmaMoeWorker w;
		CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, moe_gguf, moe_cfg, 0u, 2u));
		mock_hip_state *st   = get_state();
		const int       base = st->active_allocs;
		st->fail_malloc_after = k;
		const int rc          = wmma_run_moe(w, 16u, top_k, 4u);
		st->fail_malloc_after = -1;
		CHECK_EQ(rc, -ENOMEM);
		CHECK_EQ(st->active_allocs, base);
		CHECK_EQ(st->pending_async_ops, 0);
		st->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		CHECK(wmma_grouped_sequence_ok(st, kGu, kDn, gu_gx, dn_gx, 2u, 16u, top_k, d_model));
		CHECK_EQ(st->active_allocs - base, allocs_auto);
	}

	/* A launch failure at ANY kernel of a grouped pass surfaces as an error with the stream drained and no
	 * leaked allocation; the backend then runs the same pass cleanly */
	reset_state();
	{
		WmmaMoeWorker w;
		CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, moe_gguf, moe_cfg, 0u, 2u));
		mock_hip_state *st = get_state();
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		const int base_allocs = st->active_allocs;
		const int before      = st->launch_count;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		const int n_launches = st->launch_count - before;
		CHECK(n_launches >= 5);
		for (int k = 0; k < n_launches; k++) {
			st->fail_launch_after = k;
			const int rc          = wmma_run_moe(w, 16u, top_k, 4u);
			st->fail_launch_after = -1;
			CHECK(rc != 0);
			CHECK_EQ(st->pending_async_ops, 0);
			CHECK_EQ(st->active_allocs, base_allocs);
		}
		st->launch_log_count = 0;
		CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
		CHECK(wmma_grouped_sequence_ok(st, kGu, kDn, gu_gx, dn_gx, 2u, 16u, top_k, d_model));
	}
	CHECK(get_state()->active_allocs == 0);

	/* 7. Local-expert bound: moe_group_tokens sorts at most 512 local experts in one workgroup. A 512-expert
	 *    slice still groups (max_tiles = min(T, n_local) = 32); a 513-expert slice falls back to the per-token
	 *    kernels and never provisions grouped scratch; a 512-expert slice of a 513-expert model groups again */
	{
		TempFile tf512;
		write_minimal_qwen35moe_gguf(tf512, 512u);
		GgufFile    g512;
		ModelConfig c512;
		CHECK(g512.open(tf512.path) == 0);
		CHECK(g512.parse_model_config(c512) == 0);
		CHECK(c512.n_experts == 512u);
		reset_state();
		{
			WmmaMoeWorker w;
			CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, g512, c512, 0u, 512u));
			get_state()->launch_log_count = 0;
			CHECK(wmma_run_moe(w, 16u, top_k, 512u) == 0);
			CHECK(wmma_grouped_sequence_ok(get_state(), kGu, kDn, gu_gx, dn_gx, 32u, 16u, top_k, d_model));
		}
		CHECK(get_state()->active_allocs == 0);

		TempFile tf513;
		write_minimal_qwen35moe_gguf(tf513, 513u);
		GgufFile    g513;
		ModelConfig c513;
		CHECK(g513.open(tf513.path) == 0);
		CHECK(g513.parse_model_config(c513) == 0);
		CHECK(c513.n_experts == 513u);
		const int allocs_513 = wmma_first_pass_allocs(mock_lib_path, hsaco_path, get_state, reset_state, g513, c513,
							      0u, 513u, MatmulPath::Auto, 16u);
		const int allocs_513_scalar = wmma_first_pass_allocs(mock_lib_path, hsaco_path, get_state, reset_state,
								     g513, c513, 0u, 513u, MatmulPath::Scalar, 16u);
		CHECK(allocs_513 > 0);
		CHECK_EQ(allocs_513, allocs_513_scalar);
		reset_state();
		{
			WmmaMoeWorker w;
			CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, g513, c513, 0u, 513u));
			get_state()->launch_log_count = 0;
			CHECK(wmma_run_moe(w, 16u, top_k, 513u) == 0);
			CHECK(wmma_per_token_sequence_ok(get_state(), kGuScalar, kDnScalar));
		}
		CHECK(get_state()->active_allocs == 0);
		reset_state();
		{
			WmmaMoeWorker w;
			CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, g513, c513, 0u, 512u));
			get_state()->launch_log_count = 0;
			CHECK(wmma_run_moe(w, 16u, top_k, 513u) == 0);
			CHECK(wmma_grouped_sequence_ok(get_state(), kGu, kDn, gu_gx, dn_gx, 32u, 16u, top_k, d_model));
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 8. Gate and up projections of different GGML types have no grouped kernel: the layer veto sends the pass
	 *    straight to the per-token generic gate/up kernel, with no sort or gather launched first, and it completes */
	{
		TempFile mixed_tf;
		write_minimal_qwen35moe_gguf(mixed_tf, 4u, GgmlType::F16);
		GgufFile    gm;
		ModelConfig cm;
		CHECK(gm.open(mixed_tf.path) == 0);
		CHECK(gm.parse_model_config(cm) == 0);
		reset_state();
		{
			WmmaMoeWorker w;
			CHECK(wmma_open_moe_worker(w, mock_lib_path, hsaco_path, gm, cm, 0u, 2u));
			get_state()->launch_log_count = 0;
			CHECK(wmma_run_moe(w, 16u, top_k, 4u) == 0);
			const std::string names = wmma_launch_names(wmma_moe_launches(get_state()));
			CHECK(names.find("moe_group") == std::string::npos); /* moe_group_tokens + moe_grouped_* */
			CHECK(names.find("moe_gather") == std::string::npos);
			CHECK(names.find("moe_ungroup") == std::string::npos);
			const std::string tail = "moe_gate_up_swiglu_generic," + kDnScalar;
			CHECK(names.size() >= tail.size() && names.compare(names.size() - tail.size(), tail.size(), tail) == 0);
		}
		CHECK(get_state()->active_allocs == 0);
	}
}

/* ------------------------------------------------------------------------------------------------ */
/* Stage 1B: tiled paged FlashAttention + Chunked WY DeltaNet prefill dispatch                       */
/* ------------------------------------------------------------------------------------------------ */

int s1b_count(const mock_hip_state *st, const char *name)
{
	int n = 0;
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0)
			n++;
	}
	return n;
}

/* Index of the first launch of `name` in stream order, or -1. */
int s1b_index(const mock_hip_state *st, const char *name)
{
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0)
			return i;
	}
	return -1;
}

bool s1b_geom(const mock_hip_launch_record &r, unsigned gx, unsigned gy, unsigned bx)
{
	if (r.gx == gx && r.gy == gy && r.gz == 1u && r.bx == bx && r.by == 1u && r.bz == 1u && r.shared == 0u)
		return true;
	std::fprintf(stderr,
		     "  %s: expected grid (%u,%u,1) block (%u,1,1) shared 0; launched grid (%u,%u,%u) block (%u,%u,%u) shared %u\n",
		     r.name, gx, gy, bx, r.gx, r.gy, r.gz, r.bx, r.by, r.bz, r.shared);
	return false;
}

/* True when every launch of `name` in the log has the given geometry and there are exactly `count` of them. */
bool s1b_all_launches(const mock_hip_state *st, const char *name, int count,
		      unsigned gx, unsigned gy, unsigned bx)
{
	if (s1b_count(st, name) != count) {
		std::fprintf(stderr, "  expected %d launch(es) of %s, saw %d\n", count, name, s1b_count(st, name));
		return false;
	}
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0 && !s1b_geom(st->launch_log[i], gx, gy, bx))
			return false;
	}
	return true;
}

constexpr const char *kS1bFlashNames[3] = {"gqa_attention_paged_flash_d64", "gqa_attention_paged_flash_d128",
					   "gqa_attention_paged_flash_d256"};

/* Attention launches of one prefill: FlashAttention (matching head_dim, grid (n_heads, ceil(n / 64))) on every
 * full-attention layer, or exactly the scalar gqa_attention_paged kernel on each of them. */
bool s1b_attention_ok(const mock_hip_state *st, uint32_t hd, bool want_flash, int n_full_layers,
		      uint32_t n_heads, uint32_t n_tokens)
{
	int flash_total = 0;
	for (const char *n : kS1bFlashNames)
		flash_total += s1b_count(st, n);
	if (want_flash) {
		const char *want = (hd == 64u) ? kS1bFlashNames[0] : (hd == 128u) ? kS1bFlashNames[1] : kS1bFlashNames[2];
		if (flash_total != n_full_layers || s1b_count(st, "gqa_attention_paged") != 0 ||
		    s1b_count(st, "gqa_attention_paged_splitk") != 0) {
			std::fprintf(stderr, "  expected %d FlashAttention launches only (hd=%u n=%u); flash=%d scalar=%d splitk=%d\n",
				     n_full_layers, hd, n_tokens, flash_total, s1b_count(st, "gqa_attention_paged"),
				     s1b_count(st, "gqa_attention_paged_splitk"));
			return false;
		}
		return s1b_all_launches(st, want, n_full_layers, n_heads, (n_tokens + 63u) / 64u, 128u);
	}
	if (flash_total != 0 || s1b_count(st, "gqa_attention_paged") != n_full_layers) {
		std::fprintf(stderr, "  expected %d scalar gqa_attention_paged launches and no FlashAttention (hd=%u n=%u); flash=%d scalar=%d\n",
			     n_full_layers, hd, n_tokens, flash_total, s1b_count(st, "gqa_attention_paged"));
		return false;
	}
	return true;
}

/* DeltaNet launches of one prefill over `n_lin_layers` linear layers: the 3-kernel Chunked WY pipeline in stream
 * order, or exactly the sequential deltanet_recurrence_norm kernel per layer. */
bool s1b_deltanet_ok(const mock_hip_state *st, bool want_chunk, int n_lin_layers,
		     uint32_t kd, uint32_t vd, uint32_t vh, uint32_t n_tokens)
{
	const char *state_name = (kd == 64u) ? "deltanet_chunk_state_out_k64" : "deltanet_chunk_state_out_k128";
	const char *other_name = (kd == 64u) ? "deltanet_chunk_state_out_k128" : "deltanet_chunk_state_out_k64";
	if (!want_chunk) {
		if (s1b_count(st, "deltanet_recurrence_norm") != n_lin_layers ||
		    s1b_count(st, "deltanet_chunk_wy_prep") != 0 || s1b_count(st, state_name) != 0 ||
		    s1b_count(st, other_name) != 0 || s1b_count(st, "deltanet_rms_norm_gate") != 0) {
			std::fprintf(stderr, "  expected %d sequential deltanet_recurrence_norm launches and no chunk kernels (n=%u)\n",
				     n_lin_layers, n_tokens);
			return false;
		}
		return true;
	}
	if (s1b_count(st, "deltanet_recurrence_norm") != 0 || s1b_count(st, other_name) != 0) {
		std::fprintf(stderr, "  chunk path must not launch deltanet_recurrence_norm / the other state kernel (n=%u)\n", n_tokens);
		return false;
	}
	const unsigned n_chunks = (n_tokens + 31u) / 32u;
	if (!s1b_all_launches(st, "deltanet_chunk_wy_prep", n_lin_layers, vh, n_chunks, 128u) ||
	    !s1b_all_launches(st, state_name, n_lin_layers, vh, vd / 32u, 128u) ||
	    !s1b_all_launches(st, "deltanet_rms_norm_gate", n_lin_layers, vh, n_tokens, 128u))
		return false;
	const int a = s1b_index(st, "deltanet_chunk_wy_prep");
	const int b = s1b_index(st, state_name);
	const int c = s1b_index(st, "deltanet_rms_norm_gate");
	if (!(a >= 0 && a < b && b < c)) {
		std::fprintf(stderr, "  chunk kernels out of stream order: wy_prep=%d state_out=%d rms_norm_gate=%d\n", a, b, c);
		return false;
	}
	return true;
}

void test_hip_stage1b_prefill_dispatch(const std::string &mock_lib_path,
				       const std::string &hsaco_path,
				       mock_hip_state *(*get_state)(),
				       void (*reset_state)())
{
	const MatmulPath paths[3] = {MatmulPath::Auto, MatmulPath::Wmma, MatmulPath::Scalar};

	/* 1. FlashAttention: head_dim 64 / 128 / 256, every matmul path, token counts around the 16-token floor */
	for (const uint32_t hd : {64u, 128u, 256u}) {
		TempFile tf;
		write_minimal_qwen3_gguf(tf, hd);
		GgufFile    g;
		ModelConfig c;
		CHECK(g.open(tf.path) == 0);
		CHECK(g.parse_model_config(c) == 0);
		CHECK_EQ(c.head_dim, hd);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
			mock_hip_state *st = get_state();
			for (const MatmulPath path : paths) {
				CHECK(hip->set_matmul_path(path) == 0);
				for (const uint32_t n : {15u, 16u, 40u, 100u}) {
					CHECK(hip->alloc_state(128u) == 0);
					const std::vector<int32_t> toks(n, 2);
					CHECK(hip->embed_tokens(toks.data(), n) == 0);
					st->launch_log_count = 0;
					CHECK(hip->run_layer_range_slot(0u, c.n_layers, 0u, 0u, n) == 0);
					const bool want_flash = path != MatmulPath::Scalar && n >= 16u;
					if (!s1b_attention_ok(st, hd, want_flash, static_cast<int>(c.n_layers), c.n_heads, n))
						std::fprintf(stderr, "  [hd=%u path=%d n=%u]\n", hd, static_cast<int>(path), n);
					CHECK(s1b_attention_ok(st, hd, want_flash, static_cast<int>(c.n_layers), c.n_heads, n));
				}
			}
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 2. Chunked WY DeltaNet (+ FlashAttention on the hybrid's full-attention layer): k_dim 64 / 128 */
	struct DnCase {
		uint32_t kd, vd;
	};
	const DnCase dn_cases[2] = {{64u, 32u}, {128u, 64u}};
	for (const DnCase &dc : dn_cases) {
		TempFile tf;
		write_minimal_qwen35_gguf(tf, 64u, dc.kd, dc.vd);
		GgufFile    g;
		ModelConfig c;
		CHECK(g.open(tf.path) == 0);
		CHECK(g.parse_model_config(c) == 0);
		CHECK_EQ(c.ssm_key_dim, dc.kd);
		CHECK_EQ(c.ssm_val_dim, dc.vd);
		CHECK_EQ(c.head_dim, 64u);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
			mock_hip_state *st = get_state();
			for (const MatmulPath path : paths) {
				CHECK(hip->set_matmul_path(path) == 0);
				for (const uint32_t n : {31u, 32u, 100u}) {
					for (const bool history : {false, true}) {
						CHECK(hip->alloc_state(128u) == 0);
						CHECK(hip->set_recurrent_history_mode(history, history ? 4u : 0u) == 0);
						const std::vector<int32_t> toks(n, 2);
						CHECK(hip->embed_tokens(toks.data(), n) == 0);
						st->launch_log_count = 0;
						CHECK(hip->run_layer_range_slot(0u, c.n_layers, 0u, 0u, n) == 0);
						const bool want_chunk = path != MatmulPath::Scalar && n >= 32u && !history;
						const bool ok_dn = s1b_deltanet_ok(st, want_chunk, 1, dc.kd, dc.vd,
										   c.ssm_val_heads, n);
						if (!ok_dn)
							std::fprintf(stderr, "  [kd=%u path=%d n=%u history=%d]\n", dc.kd,
								     static_cast<int>(path), n, history ? 1 : 0);
						CHECK(ok_dn);
						CHECK(s1b_attention_ok(st, 64u, path != MatmulPath::Scalar && n >= 16u, 1,
								       c.n_heads, n));
					}
				}
			}
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 3. Batched decode never takes either prefill path, even with >= 16 items */
	{
		TempFile tf;
		write_minimal_qwen35_gguf(tf, 64u, 64u, 32u);
		GgufFile    g;
		ModelConfig c;
		CHECK(g.open(tf.path) == 0);
		CHECK(g.parse_model_config(c) == 0);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
			CHECK(hip->alloc_state_slots(32u, 16u) == 0);
			BatchItem items[16];
			std::vector<int32_t> toks(16u, 2);
			for (uint32_t i = 0u; i < 16u; i++)
				items[i] = BatchItem{i, 0u};
			CHECK(hip->reserve_batch_kv_blocks(items, 16u) == 0);
			CHECK(hip->embed_tokens(toks.data(), 16u) == 0);
			mock_hip_state *st = get_state();
			st->launch_log_count = 0;
			CHECK(hip->run_layer_range_batched(0u, c.n_layers, items, 16u) == 0);
			CHECK(s1b_attention_ok(st, 64u, false, 1, c.n_heads, 16u));
			CHECK_EQ(s1b_count(st, "deltanet_recurrence_norm_batched"), 1);
			CHECK_EQ(s1b_count(st, "deltanet_recurrence_norm"), 0);
			CHECK_EQ(s1b_count(st, "deltanet_chunk_wy_prep"), 0);
			CHECK_EQ(s1b_count(st, "deltanet_rms_norm_gate"), 0);
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 4. Token-scratch OOM at EVERY hipMalloc of the first pass (including the 6 dn_* Chunked DeltaNet buffers,
	 *    the last six allocations of this hybrid model): clean -ENOMEM, zero leaked allocations, and a retry
	 *    rebuilds a complete scratch set that drives the chunked pipeline. */
	{
		TempFile tf;
		write_minimal_qwen35_gguf(tf, 64u, 64u, 32u);
		GgufFile    g;
		ModelConfig c;
		CHECK(g.open(tf.path) == 0);
		CHECK(g.parse_model_config(c) == 0);
		const std::vector<int32_t> toks(40u, 2);

		int sites = 0;
		for (int fail_at = 0; fail_at < 64; fail_at++) {
			reset_state();
			{
				auto hip = create_hip_backend(mock_lib_path, hsaco_path);
				CHECK(hip != nullptr);
				CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
				CHECK(hip->alloc_state(128u) == 0);
				mock_hip_state *st = get_state();
				const int base_allocs = st->active_allocs;
				st->free_while_async_pending = 0;
				st->fail_malloc_after        = fail_at;
				const int rc                 = hip->embed_tokens(toks.data(), 40u);
				st->fail_malloc_after        = -1;
				if (rc == 0) {
					/* Past the last scratch allocation: the pass allocated exactly `fail_at` buffers. */
					CHECK_EQ(st->active_allocs - base_allocs, fail_at);
					sites = fail_at;
					break;
				}
				CHECK_EQ(rc, -ENOMEM);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->active_allocs == base_allocs); /* nothing leaked, including any dn_* buffer */

				CHECK(hip->embed_tokens(toks.data(), 40u) == 0);
				st->launch_log_count = 0;
				CHECK(hip->run_layer_range_slot(0u, c.n_layers, 0u, 0u, 40u) == 0);
				CHECK(s1b_deltanet_ok(st, true, 1, 64u, 32u, c.ssm_val_heads, 40u));
			}
			CHECK(get_state()->active_allocs == 0);
		}
		CHECK(sites >= 6 + 4); /* the 6 dn_* buffers plus the shared prefill scratch were all probed */
	}

	/* 5. dn_* scratch policy: the Scalar path never provisions the 6 Chunked DeltaNet buffers (exactly 6 fewer
	 *    hipMallocs than Wmma on the same first pass); Scalar -> Wmma lazily provisions them on the next pass and
	 *    drives the chunked pipeline; Wmma -> Scalar keeps them but dispatches sequentially; teardown leaks nothing. */
	{
		TempFile tf;
		write_minimal_qwen35_gguf(tf, 64u, 64u, 32u);
		GgufFile    g;
		ModelConfig c;
		CHECK(g.open(tf.path) == 0);
		CHECK(g.parse_model_config(c) == 0);
		CHECK(c.ssm_val_heads > 0u);
		const std::vector<int32_t> toks(40u, 2);

		/* Out-parameter (CHECK returns void); stays -1 if any step fails. */
		auto first_pass_allocs = [&](MatmulPath path, int &out_allocs) {
			out_allocs = -1;
			reset_state();
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
			CHECK(hip->alloc_state(128u) == 0);
			CHECK(hip->set_matmul_path(path) == 0);
			const int before = get_state()->malloc_count;
			CHECK(hip->embed_tokens(toks.data(), 40u) == 0);
			out_allocs = get_state()->malloc_count - before;
		};
		int dn_scalar = -1;
		int dn_wmma   = -1;
		first_pass_allocs(MatmulPath::Scalar, dn_scalar);
		CHECK(get_state()->active_allocs == 0);
		first_pass_allocs(MatmulPath::Wmma, dn_wmma);
		CHECK(get_state()->active_allocs == 0);
		CHECK(dn_scalar > 0);
		CHECK_EQ(dn_wmma - dn_scalar, 6);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
			CHECK(hip->alloc_state(128u) == 0);
			mock_hip_state *st = get_state();
			CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
			CHECK(hip->embed_tokens(toks.data(), 40u) == 0);
			st->launch_log_count = 0;
			CHECK(hip->run_layer_range_slot(0u, c.n_layers, 0u, 0u, 40u) == 0);
			CHECK(s1b_deltanet_ok(st, false, 1, 64u, 32u, c.ssm_val_heads, 40u));
			const int base = st->active_allocs;

			CHECK(hip->set_matmul_path(MatmulPath::Wmma) == 0);
			CHECK(hip->embed_tokens(toks.data(), 40u) == 0);
			CHECK_EQ(st->active_allocs - base, 6);
			st->launch_log_count = 0;
			CHECK(hip->run_layer_range_slot(0u, c.n_layers, 0u, 0u, 40u) == 0);
			CHECK(s1b_deltanet_ok(st, true, 1, 64u, 32u, c.ssm_val_heads, 40u));

			CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
			CHECK(hip->embed_tokens(toks.data(), 40u) == 0);
			CHECK_EQ(st->active_allocs - base, 6); /* already-provisioned scratch is kept, not reallocated */
			st->launch_log_count = 0;
			CHECK(hip->run_layer_range_slot(0u, c.n_layers, 0u, 0u, 40u) == 0);
			CHECK(s1b_deltanet_ok(st, false, 1, 64u, 32u, c.ssm_val_heads, 40u));
		}
		CHECK(get_state()->active_allocs == 0);
	}
	CHECK(get_state()->active_allocs == 0);
}

/* -------------------------------------------------------------------------- */
/* HIP Graph decode capture: API resolution, environment guard and the cache    */
/* -------------------------------------------------------------------------- */

/* Overrides CINDER_NO_HIP_GRAPH for one scope (nullptr unsets it); the previous value is restored on exit. */
struct ScopedGraphEnv {
	std::string saved;
	bool        had = false;

	explicit ScopedGraphEnv(const char *value)
	{
		if (const char *old = std::getenv(kHipGraphDisableEnv)) {
			had   = true;
			saved = old;
		}
		set(value);
	}
	~ScopedGraphEnv() { set(had ? saved.c_str() : nullptr); }
	ScopedGraphEnv(const ScopedGraphEnv &) = delete;
	ScopedGraphEnv &operator=(const ScopedGraphEnv &) = delete;

private:
	static void set(const char *value)
	{
		if (value)
			::setenv(kHipGraphDisableEnv, value, 1);
		else
			::unsetenv(kHipGraphDisableEnv);
	}
};

using HipLaunchFn = int (*)(void *, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
			    unsigned int, unsigned int, void *, void **, void **);
using HipGetFunctionFn = int (*)(void **, void *, const char *);

/* A decode step of n one-block kernels enqueued through the mock runtime (recorded when the stream is capturing). */
struct GraphStepRig {
	HipLaunchFn launch = nullptr;
	void       *fn     = nullptr;
	void       *stream = reinterpret_cast<void *>(0x3000u);
	int         runs   = 0; /* how often a step body ran, captured or eager */

	bool init(void *mock)
	{
		launch      = reinterpret_cast<HipLaunchFn>(dlsym(mock, "hipModuleLaunchKernel"));
		auto get_fn = reinterpret_cast<HipGetFunctionFn>(dlsym(mock, "hipModuleGetFunction"));
		runs        = 0;
		return launch && get_fn && get_fn(&fn, reinterpret_cast<void *>(0x1000u), "graph_step_kernel") == 0;
	}

	std::function<int()> step(int n_kernels, uint64_t *aux = nullptr, uint64_t aux_value = 0u)
	{
		return [this, n_kernels, aux, aux_value]() -> int {
			runs++;
			if (aux)
				*aux = aux_value;
			for (int i = 0; i < n_kernels; i++) {
				if (launch(fn, static_cast<unsigned int>(i) + 1u, 1u, 1u, 64u, 1u, 1u, 0u, stream,
					   nullptr, nullptr) != 0)
					return -EIO;
			}
			return 0;
		};
	}
};

void test_hip_graph_api_and_env(const std::string &mock_lib_path)
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	const HipGraphApi api = load_hip_graph_api(mock);
	CHECK(api.available());

	/* A runtime without graph support (libSystem exports none of the six entry points) resolves to nothing. */
	void *sys = dlopen("/usr/lib/libSystem.B.dylib", RTLD_NOW | RTLD_LOCAL);
	CHECK(sys != nullptr);
	const HipGraphApi none = load_hip_graph_api(sys);
	CHECK(!none.available());
	CHECK(none.stream_begin_capture == nullptr && none.stream_end_capture == nullptr &&
	      none.graph_instantiate == nullptr && none.graph_launch == nullptr &&
	      none.graph_destroy == nullptr && none.graph_exec_destroy == nullptr);
	CHECK(!HipGraphApi{}.available());

	/* A single missing entry point disables graphs: a half-resolved API could capture but never replay or free. */
	for (int missing = 0; missing < 6; missing++) {
		HipGraphApi part = api;
		switch (missing) {
		case 0:  part.stream_begin_capture = nullptr; break;
		case 1:  part.stream_end_capture   = nullptr; break;
		case 2:  part.graph_instantiate    = nullptr; break;
		case 3:  part.graph_launch         = nullptr; break;
		case 4:  part.graph_destroy        = nullptr; break;
		default: part.graph_exec_destroy   = nullptr; break;
		}
		CHECK(!part.available());
	}

	/* CINDER_NO_HIP_GRAPH: unset, empty and "0" leave graphs on, anything else turns them off. */
	ScopedGraphEnv env(nullptr);
	CHECK(!hip_graph_disabled_by_env());
	::setenv(kHipGraphDisableEnv, "", 1);
	CHECK(!hip_graph_disabled_by_env());
	::setenv(kHipGraphDisableEnv, "0", 1);
	CHECK(!hip_graph_disabled_by_env());
	::setenv(kHipGraphDisableEnv, "1", 1);
	CHECK(hip_graph_disabled_by_env());
	::setenv(kHipGraphDisableEnv, "true", 1);
	CHECK(hip_graph_disabled_by_env());
	::unsetenv(kHipGraphDisableEnv);
}

void test_hip_graph_cache(const std::string &mock_lib_path,
			  mock_hip_state *(*get_state)(),
			  void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	const HipGraphApi api = load_hip_graph_api(mock);
	CHECK(api.available());
	GraphStepRig rig;
	mock_hip_state *s = get_state();
	const HipGraphKey key{0u, 4u, 1u, 2u, 7u, 0u};
	constexpr int kKernels = 5;

	/* 1. One capture, then every step replays: a single hipGraphLaunch and no per-kernel launches. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		CHECK(cache.needs_capture(key));
		CHECK(!cache.contains(key));
		for (int i = 0; i < 10; i++) {
			bool     used = false;
			uint64_t aux  = 0u;
			CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels, &aux, 0xC0FFEEu), &used, &aux), 0);
			CHECK(used);
			CHECK_EQ(aux, 0xC0FFEEu); /* recorded once, restored on every replay */
		}
		CHECK_EQ(rig.runs, 1);
		CHECK_EQ(s->capture_begin_calls, 1);
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->graph_instantiates, 1);
		CHECK_EQ(s->graph_launches, 10);
		CHECK_EQ(s->live_graphs, 0); /* the source graph is destroyed right after instantiation */
		CHECK_EQ(s->live_graph_execs, 1);
		CHECK_EQ(s->launch_count, 0); /* the recording executes nothing and replays enqueue no kernel */
		CHECK_EQ(s->captured_kernel_nodes, kKernels);
		CHECK_EQ(s->graph_replayed_nodes, 10 * kKernels);
		CHECK_EQ(s->capture_active, 0);
		CHECK_EQ(s->graph_node_log_count, kKernels);
		for (int i = 0; i < kKernels; i++) {
			CHECK_EQ_STR(s->graph_node_log[i].name, "graph_step_kernel");
			CHECK_EQ(s->graph_node_log[i].gx, static_cast<unsigned int>(i) + 1u);
		}
		CHECK_EQ(cache.size(), 1u);
		CHECK(cache.contains(key));
		CHECK(!cache.needs_capture(key));
		cache.invalidate_all();
		CHECK_EQ(cache.size(), 0u);
		CHECK_EQ(s->live_graph_execs, 0);
		cache.invalidate_all(); /* idempotent */
		CHECK_EQ(s->graph_bad_destroys, 0);
		CHECK(cache.needs_capture(key));
	}
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->graph_bad_destroys, 0);

	/* 2. Every key field selects its own graph; the original key still hits. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		HipGraphKey variants[7] = {key, key, key, key, key, key, key};
		variants[1].v_start++;
		variants[2].v_end++;
		variants[3].slot_id++;
		variants[4].matmul_path++;
		variants[5].kv_gen++;
		variants[6].shape++;
		for (const HipGraphKey &k : variants)
			CHECK_EQ(cache.run_or_capture(k, rig.stream, rig.step(kKernels)), 0);
		CHECK_EQ(s->captures, 7);
		CHECK_EQ(cache.size(), 7u);
		for (const HipGraphKey &k : variants)
			CHECK_EQ(cache.run_or_capture(k, rig.stream, rig.step(kKernels)), 0);
		CHECK_EQ(s->captures, 7); /* all replays */
		CHECK_EQ(s->graph_launches, 14);
		CHECK_EQ(rig.runs, 7);
	}
	CHECK_EQ(s->live_graph_execs, 0);

	/* 3. Beyond kMaxEntries the least recently used graph is evicted and its executable destroyed. */
	reset_state();
	CHECK(rig.init(mock));
	{
		static_assert(HipGraphDecodeCache::kMaxEntries == 8u, "the eviction walk below assumes 8 entries");
		HipGraphDecodeCache cache;
		cache.init(api);
		auto key_n = [&](uint32_t n) {
			HipGraphKey k = key;
			k.shape       = n;
			return k;
		};
		for (uint32_t n = 0u; n < 8u; n++)
			CHECK_EQ(cache.run_or_capture(key_n(n), rig.stream, rig.step(kKernels)), 0);
		CHECK_EQ(cache.size(), 8u);
		CHECK_EQ(s->live_graph_execs, 8);
		CHECK_EQ(cache.run_or_capture(key_n(0u), rig.stream, rig.step(kKernels)), 0); /* touch key 0 */
		CHECK_EQ(s->captures, 8);
		CHECK_EQ(cache.run_or_capture(key_n(8u), rig.stream, rig.step(kKernels)), 0); /* evicts key 1, not key 0 */
		CHECK_EQ(s->captures, 9);
		CHECK_EQ(cache.size(), 8u);
		CHECK_EQ(s->live_graph_execs, 8);
		CHECK(cache.contains(key_n(0u)));
		CHECK(!cache.contains(key_n(1u)));
		CHECK(cache.contains(key_n(2u)) && cache.contains(key_n(8u)));
		CHECK_EQ(cache.run_or_capture(key_n(1u), rig.stream, rig.step(kKernels)), 0); /* re-capture, evicts key 2 */
		CHECK_EQ(s->captures, 10);
		CHECK(!cache.contains(key_n(2u)) && cache.contains(key_n(0u)));
		CHECK_EQ(s->live_graph_execs, 8);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->graph_bad_destroys, 0);
	}
	CHECK_EQ(s->live_graph_execs, 0);

	/* 4a. hipStreamBeginCapture fails: the step runs eagerly, graphs stay off until the cache is invalidated. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		s->fail_capture = 1;
		bool used = true;
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(rig.runs, 1);
		CHECK_EQ(s->launch_count, kKernels); /* the step really ran, kernel by kernel */
		CHECK_EQ(s->captures, 0);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->capture_active, 0);
		CHECK(!cache.needs_capture(key)); /* a failed capture is not retried on every step */
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(s->capture_begin_calls, 1);
		CHECK_EQ(s->launch_count, 2 * kKernels);
		s->fail_capture = 0;
		cache.invalidate_all(); /* re-enables capturing */
		CHECK(cache.needs_capture(key));
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(used);
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->launch_count, 2 * kKernels);
	}
	CHECK_EQ(s->live_graph_execs, 0);

	/* 4b. hipGraphInstantiate fails after a complete capture: the graph is destroyed, the step runs eagerly. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		s->fail_instantiate = 1;
		bool used = true;
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(rig.runs, 2); /* recorded once, then run for real */
		CHECK_EQ(s->captured_kernel_nodes, kKernels);
		CHECK_EQ(s->launch_count, kKernels);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->graph_bad_destroys, 0);
		CHECK_EQ(cache.size(), 0u);
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(s->capture_begin_calls, 1); /* no retry until invalidate_all() */
	}
	CHECK_EQ(s->live_graphs, 0);

	/* 4c. hipStreamEndCapture fails (invalidated capture): nothing leaks and the stream is no longer capturing. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		s->fail_end_capture = 1;
		bool used = true;
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(rig.runs, 2);
		CHECK_EQ(s->captures, 0);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->capture_active, 0);
		CHECK_EQ(s->launch_count, kKernels);
	}

	/* 4d. hipGraphLaunch fails, both right after a capture and on a cached graph: the entry is dropped and the
	 * step runs eagerly. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		s->fail_graph_launch = 1;
		bool used = true;
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->launch_count, kKernels);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(cache.size(), 0u);
		s->fail_graph_launch = 0;
		cache.invalidate_all();
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(used);
		CHECK_EQ(s->live_graph_execs, 1);
		const int launches = s->launch_count;
		s->fail_graph_launch = 1;
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0); /* cached replay fails */
		CHECK(!used);
		CHECK_EQ(s->launch_count, launches + kKernels);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(cache.size(), 0u);
		CHECK_EQ(s->graph_bad_destroys, 0);
	}

	/* 4e. The step itself fails while capturing: the capture is closed without a leaked graph and the error of
	 * the eager retry is returned. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		s->fail_launch_after = 2; /* the third kernel launch (and every later one) fails */
		bool used = true;
		CHECK(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used) != 0);
		CHECK(!used);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->capture_active, 0);
		CHECK_EQ(cache.size(), 0u);
		s->fail_launch_after = -1;
		cache.invalidate_all();
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(used);
	}
	CHECK_EQ(s->live_graph_execs, 0);

	/* 5. Without a usable API (none, or only part of it) and without a stream the step simply runs eagerly. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(HipGraphApi{});
		CHECK(!cache.needs_capture(key));
		bool used = true;
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(rig.runs, 1);
		CHECK_EQ(s->launch_count, kKernels);
		CHECK_EQ(s->capture_begin_calls, 0);

		HipGraphApi part = api;
		part.graph_exec_destroy = nullptr;
		cache.init(part);
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(s->capture_begin_calls, 0);

		cache.init(api);
		CHECK_EQ(cache.run_or_capture(key, nullptr, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(s->capture_begin_calls, 0);
	}

	/* 6. Re-installing the API and destroying the cache drop every executable. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels)), 0);
		CHECK_EQ(s->live_graph_execs, 1);
		cache.init(api);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(cache.size(), 0u);
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels)), 0);
		CHECK_EQ(s->live_graph_execs, 1);
	}
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->graph_bad_destroys, 0);
}

/* -------------------------------------------------------------------------- */
/* HIP Graph decode capture in HipBackend                                       */
/* -------------------------------------------------------------------------- */

struct NodeView {
	std::string        name;
	unsigned int       g[3]   = {0u, 0u, 0u};
	unsigned int       b[3]   = {0u, 0u, 0u};
	int                n_args = 0;
	unsigned long long a[MOCK_HIP_MAX_ARGS] = {};
};

/* Launch or graph-node records as plain values (the logs are overwritten by the next test). */
std::vector<NodeView> view_records(const mock_hip_launch_record *recs, int n)
{
	std::vector<NodeView> out;
	for (int i = 0; i < n; i++) {
		NodeView v;
		v.name   = recs[i].name;
		v.g[0]   = recs[i].gx; v.g[1] = recs[i].gy; v.g[2] = recs[i].gz;
		v.b[0]   = recs[i].bx; v.b[1] = recs[i].by; v.b[2] = recs[i].bz;
		v.n_args = recs[i].n_args;
		for (int k = 0; k < recs[i].n_args; k++)
			v.a[k] = recs[i].args[k];
		out.push_back(std::move(v));
	}
	return out;
}

std::vector<NodeView> host_launches(const mock_hip_state *s)
{
	return view_records(s->launch_log, s->launch_log_count);
}

std::vector<NodeView> graph_nodes(const mock_hip_state *s)
{
	return view_records(s->graph_node_log, s->graph_node_log_count);
}

/* The eager kernel an indirect decode kernel stands in for. */
std::string legacy_kernel_name(const std::string &name)
{
	const std::string suffix = "_ind";
	if (name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
		return name.substr(0, name.size() - suffix.size());
	return name;
}

int count_kernel(const std::vector<NodeView> &v, const char *name)
{
	int n = 0;
	for (const NodeView &k : v) {
		if (k.name == name)
			n++;
	}
	return n;
}

/* The device-side DecodeStepArgs of the last upload (the mock's "device" pointers are host pointers). */
const DecodeStepArgs *uploaded_step_args(const mock_hip_state *s)
{
	for (int i = s->copy_log_count - 1; i >= 0; i--) {
		const mock_hip_copy_record &c = s->copy_log[i];
		if (c.kind == MOCK_HIP_COPY_H2D && c.bytes == sizeof(DecodeStepArgs))
			return static_cast<const DecodeStepArgs *>(c.dst);
	}
	return nullptr;
}

/* A loaded Qwen3 checkpoint plus the helpers every HipBackend graph test needs. */
struct GraphDecodeFixture {
	std::string lib;
	std::string hsaco;
	TempFile    model_file;
	GgufFile    gguf;
	ModelConfig cfg;

	bool open(uint32_t head_dim = 64u, uint32_t nh = 2u, uint32_t nkv = 2u)
	{
		write_minimal_qwen3_gguf(model_file, head_dim, GgmlType::F32, 32u, 64u, GgmlType::F32, 16u, nh, nkv);
		return gguf.open(model_file.path) == 0 && gguf.parse_model_config(cfg) == 0;
	}

	/* Loads the checkpoint and allocates a paged KV pool of max_seq tokens in each of `slots` slots. */
	int attach(ComputeBackend &hip, uint32_t max_seq, uint32_t slots)
	{
		int rc = hip.load_model(gguf, cfg, 0u, cfg.n_layers, true, true);
		if (rc == 0)
			rc = hip.alloc_state_paged(
				KvPoolConfig{max_seq, slots, max_seq * slots, KvCacheType::F16, KvCacheType::F16});
		return rc;
	}

	std::unique_ptr<ComputeBackend> backend(uint32_t max_seq, uint32_t slots)
	{
		auto hip = create_hip_backend(lib, hsaco);
		if (!hip || attach(*hip, max_seq, slots) != 0)
			return nullptr;
		return hip;
	}

	/* One decode step: embedding, layer range, output head. */
	int decode(ComputeBackend &hip, uint32_t slot, uint32_t pos)
	{
		const int32_t      tok = 3;
		std::vector<float> logits(cfg.vocab_size, 0.0f);
		int rc = hip.embed_tokens(&tok, 1u);
		if (rc == 0)
			rc = hip.run_layer_range_slot(0u, cfg.n_layers, slot, pos, 1u);
		if (rc == 0)
			rc = hip.final_norm_and_lm_head(1u, true, logits.data());
		return rc;
	}
};

/* Signatures of the indirect decode kernels: the device pointer of the DecodeStepArgs replaces the pos / slot scalars. */
bool register_graph_signatures(void *mock)
{
	auto set_signature =
		reinterpret_cast<int (*)(const char *, const char *)>(dlsym(mock, "mock_hip_set_signature"));
	return set_signature != nullptr && set_signature("rope_apply_ind", "ppuuuupfu") == 0 &&
	       set_signature("q_temp_scale_ind", "ppuuufff") == 0 &&
	       set_signature("kv_cache_write_paged_ind", "ppppppuuuuuuuuuu") == 0 &&
	       set_signature("gqa_attention_paged_ind", "pppppppuuuuuuuuuuffuupuu") == 0 &&
	       set_signature("gqa_attention_paged_splitk_ind", "pppppppuuuuuuuuuuffuuu") == 0 &&
	       set_signature("gqa_attention_paged_splitk_gqa_ind", "pppppppuuuuuuuuuuffuuu") == 0 &&
	       set_signature("qsa_write_raw_k_ind", "pppuu") == 0 &&
	       set_signature("qsa_pool_keys_ind", "ppppuuuuff") == 0 &&
	       set_signature("qsa_select_blocks_ind", "ppppppuuuuuuuf") == 0 &&
	       set_signature("gqa_attention_sparse_ind", "pppppppppuuuuuuuuuuuuf") == 0 &&
	       set_signature("gqa_attention_sparse_splitk_ind", "pppppppppuuuuuuuuuuuuf") == 0;
}

/* Argument index of d_step_args in the indirect kernels registered above. */
constexpr int kRopeStepArg = 1, kKvWriteStepArg = 5, kAttnStepArg = 6;

/* One decode token is embed, a layer range of kernels, then the output norm and lm head. */
constexpr size_t kEagerHead = 1u, kEagerTail = 2u;

/* The kernels of one decode token with graphs off, in launch order, and the allocations a fresh backend holds. */
struct EagerReference {
	std::vector<NodeView> launches;
	int                   created_allocs = 0;
};

bool eager_reference(GraphDecodeFixture &fx, mock_hip_state *s, void (*reset_state)(), EagerReference &out)
{
	ScopedGraphEnv off("1");
	reset_state();
	auto hip = create_hip_backend(fx.lib, fx.hsaco);
	if (!hip)
		return false;
	out.created_allocs = s->active_allocs;
	if (fx.attach(*hip, 64u, 1u) != 0)
		return false;
	s->launch_log_count = 0;
	if (fx.decode(*hip, 0u, 0u) != 0)
		return false;
	out.launches = host_launches(s);
	return s->capture_begin_calls == 0;
}

void test_hip_graph_decode(const std::string &mock_lib_path,
			   const std::string &hsaco_path,
			   mock_hip_state *(*get_state)(),
			   void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_graph_signatures(mock));
	GraphDecodeFixture fx;
	fx.lib   = mock_lib_path;
	fx.hsaco = hsaco_path;
	CHECK(fx.open());
	mock_hip_state *s = get_state();

	/* 1. The eager reference: one decode token of the 2-layer model with graphs off. */
	EagerReference eager;
	CHECK(eager_reference(fx, s, reset_state, eager));
	const std::vector<NodeView> &ref = eager.launches;
	CHECK(ref.size() > kEagerHead + kEagerTail);
	CHECK_EQ_STR(ref.front().name, "embed_lookup");
	CHECK_EQ_STR(ref[ref.size() - 2u].name, "rmsnorm");
	CHECK(ref.back().name.rfind("matmul_", 0u) == 0u);
	CHECK_EQ(count_kernel(ref, "rope_apply"), 4);
	CHECK_EQ(count_kernel(ref, "kv_cache_write_paged"), 2);
	CHECK_EQ(count_kernel(ref, "gqa_attention_paged"), 2);
	const size_t body = ref.size() - kEagerHead - kEagerTail;

	/* 2. Graphs on: the first decode token captures its layer range once; the rest of the token stays eager. */
	ScopedGraphEnv on(nullptr);
	reset_state();
	auto hip = create_hip_backend(mock_lib_path, hsaco_path);
	CHECK(hip != nullptr);
	CHECK_EQ(s->active_allocs, eager.created_allocs + 1); /* the 64-byte DecodeStepArgs buffer */
	CHECK_EQ(fx.attach(*hip, 768u, 2u), 0);
	s->launch_log_count = 0;
	s->copy_log_count   = 0;
	const int launches0 = s->launch_count;
	CHECK_EQ(fx.decode(*hip, 0u, 0u), 0);
	CHECK_EQ(s->capture_begin_calls, 1);
	CHECK_EQ(s->captures, 1);
	CHECK_EQ(s->graph_instantiates, 1);
	CHECK_EQ(s->graph_launches, 1);
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->live_graph_execs, 1);
	CHECK_EQ(s->capture_active, 0);
	CHECK_EQ(s->illegal_capture_ops, 0); /* no host copy, sync or allocation inside the captured body */
	CHECK_EQ(s->pending_async_ops, 0);
	CHECK_EQ(s->launch_count - launches0, static_cast<int>(kEagerHead + kEagerTail));
	CHECK_EQ(s->captured_kernel_nodes, static_cast<int>(body));
	CHECK_EQ(s->graph_replayed_nodes, static_cast<int>(body));
	{
		/* Same kernels in the same order and geometry as the eager body, the position-dependent ones indirect. */
		const auto nodes = graph_nodes(s);
		CHECK_EQ(nodes.size(), body);
		for (size_t i = 0u; i < body; i++) {
			CHECK_EQ_STR(legacy_kernel_name(nodes[i].name), ref[kEagerHead + i].name);
			for (int k = 0; k < 3; k++) {
				CHECK_EQ(nodes[i].g[k], ref[kEagerHead + i].g[k]);
				CHECK_EQ(nodes[i].b[k], ref[kEagerHead + i].b[k]);
			}
		}
		CHECK_EQ(count_kernel(nodes, "rope_apply_ind"), 4);
		CHECK_EQ(count_kernel(nodes, "kv_cache_write_paged_ind"), 2);
		CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_ind"), 2);
		CHECK_EQ(count_kernel(nodes, "rope_apply") + count_kernel(nodes, "kv_cache_write_paged") +
				 count_kernel(nodes, "gqa_attention_paged") + count_kernel(nodes, "gqa_attention_paged_splitk"),
			 0);
		/* DecodeStepArgs reach the device before the graph, outside the capture, and every indirect kernel reads them. */
		const DecodeStepArgs *dev = uploaded_step_args(s);
		CHECK(dev != nullptr);
		for (const NodeView &n : nodes) {
			if (n.name == "rope_apply_ind")
				CHECK_EQ(n.a[kRopeStepArg], reinterpret_cast<uintptr_t>(dev));
			else if (n.name == "kv_cache_write_paged_ind")
				CHECK_EQ(n.a[kKvWriteStepArg], reinterpret_cast<uintptr_t>(dev));
			else if (n.name == "gqa_attention_paged_ind")
				CHECK_EQ(n.a[kAttnStepArg], reinterpret_cast<uintptr_t>(dev));
		}
		CHECK_EQ(dev->pos, 0u);
		CHECK_EQ(dev->n_kv, 1u);
		CHECK_EQ(dev->slot_id, 0u);
		CHECK_EQ(dev->flags, 0u);
	}

	/* 3. Tokens 1..17 replay it: no recapture (also across the KV block boundary at position 16), one graph launch
	 * per token, only the eager head and tail kernels enqueued, and the step args follow the position. */
	for (uint32_t pos = 1u; pos <= 17u; pos++) {
		s->copy_log_count  = 0;
		const int launches = s->launch_count;
		const int h2d      = s->h2d_memcpy_count;
		CHECK_EQ(fx.decode(*hip, 0u, pos), 0);
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->graph_launches, static_cast<int>(pos) + 1);
		CHECK_EQ(s->launch_count - launches, static_cast<int>(kEagerHead + kEagerTail));
		CHECK_EQ(s->h2d_memcpy_count - h2d, (pos % kKvBlockSize == 0u) ? 2 : 1); /* step args (+ the new block) */
		const DecodeStepArgs *dev = uploaded_step_args(s);
		CHECK(dev != nullptr);
		CHECK_EQ(dev->pos, pos);
		CHECK_EQ(dev->n_kv, pos + 1u);
		CHECK_EQ(dev->slot_id, 0u);
		CHECK_EQ(s->illegal_capture_ops, 0);
		CHECK_EQ(s->pending_async_ops, 0);
	}
	CHECK_EQ(s->graph_node_log_count, static_cast<int>(body)); /* nothing was recorded again */
	CHECK_EQ(s->live_graph_execs, 1);

	/* 4. Another slot has its own state buffers, hence its own graph; the first slot's graph stays valid. */
	s->copy_log_count = 0;
	CHECK_EQ(fx.decode(*hip, 1u, 0u), 0);
	CHECK_EQ(s->captures, 2);
	CHECK_EQ(s->live_graph_execs, 2);
	{
		const DecodeStepArgs *dev = uploaded_step_args(s);
		CHECK(dev != nullptr);
		CHECK_EQ(dev->slot_id, 1u);
		CHECK_EQ(dev->pos, 0u);
	}
	CHECK_EQ(fx.decode(*hip, 0u, 18u), 0);
	CHECK_EQ(fx.decode(*hip, 1u, 1u), 0);
	CHECK_EQ(s->captures, 2);
	CHECK_EQ(s->graph_launches, 18 + 1 + 2);

	/* 5. A prefill chunk (n_tokens > 1) never takes the graph path: it runs the ordinary position-argument kernels. */
	{
		const int captures = s->captures;
		const int begins   = s->capture_begin_calls;
		const std::vector<int32_t> chunk(3u, 2);
		CHECK(hip->embed_tokens(chunk.data(), 3u) == 0);
		s->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, fx.cfg.n_layers, 0u, 100u, 3u) == 0);
		CHECK_EQ(s->capture_begin_calls, begins);
		CHECK_EQ(s->captures, captures);
		const auto launched = host_launches(s);
		CHECK_EQ(count_kernel(launched, "rope_apply"), 4);
		CHECK_EQ(count_kernel(launched, "rope_apply_ind"), 0);
		CHECK(hip->sync() == 0);
	}

	/* 6. A batch of one is a single-token decode too (the engine's decode loop calls the batched entry point): it
	 * replays slot 0's graph, while a batch of two keeps the batched kernels. */
	{
		const int captures = s->captures;
		const int replays  = s->graph_launches;
		const int32_t tok  = 3;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		const BatchItem one[1] = {{0u, 19u}};
		s->launch_log_count = 0;
		s->copy_log_count   = 0;
		CHECK(hip->run_layer_range_batched(0u, fx.cfg.n_layers, one, 1u) == 0);
		CHECK(hip->sync() == 0);
		CHECK_EQ(s->captures, captures);
		CHECK_EQ(s->graph_launches, replays + 1);
		CHECK_EQ(host_launches(s).size(), 0u); /* the layer range is one graph launch, nothing else enqueued */
		const DecodeStepArgs *dev = uploaded_step_args(s);
		CHECK(dev != nullptr);
		CHECK_EQ(dev->pos, 19u);
		CHECK_EQ(dev->slot_id, 0u);

		const std::vector<int32_t> two_tok(2u, 3);
		const BatchItem two[2] = {{0u, 20u}, {1u, 2u}};
		CHECK(hip->embed_tokens(two_tok.data(), 2u) == 0);
		const int begins    = s->capture_begin_calls;
		s->launch_log_count = 0;
		CHECK(hip->run_layer_range_batched(0u, fx.cfg.n_layers, two, 2u) == 0);
		CHECK(hip->sync() == 0);
		CHECK_EQ(s->capture_begin_calls, begins);
		CHECK_EQ(s->graph_launches, replays + 1);
		const auto launched = host_launches(s);
		CHECK_EQ(count_kernel(launched, "rope_apply_batched"), 4);
		CHECK_EQ(count_kernel(launched, "rope_apply_ind"), 0);
	}

	hip.reset();
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->graph_bad_destroys, 0);
	CHECK_EQ(s->active_allocs, 0);
}

/* The attention split count is baked into the recorded grid, so a step with another count records its own graph. */
void test_hip_graph_split_k_shapes(const std::string &mock_lib_path,
				   const std::string &hsaco_path,
				   mock_hip_state *(*get_state)(),
				   void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_graph_signatures(mock));
	GraphDecodeFixture fx;
	fx.lib   = mock_lib_path;
	fx.hsaco = hsaco_path;
	CHECK(fx.open());
	ScopedGraphEnv on(nullptr);
	reset_state();
	mock_hip_state *s = get_state();
	auto hip = fx.backend(1024u, 1u);
	CHECK(hip != nullptr);

	/* Fewer than 512 KV rows: one attention pass. */
	s->graph_node_log_count = 0;
	CHECK_EQ(fx.decode(*hip, 0u, 10u), 0);
	CHECK_EQ(s->captures, 1);
	{
		const auto nodes = graph_nodes(s);
		CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_ind"), 2);
		CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_splitk_ind"), 0);
		CHECK_EQ(count_kernel(nodes, "gqa_splitk_reduce"), 0);
	}

	/* 601 KV rows: two attention splits (grid z) merged by the reduce kernel. */
	s->graph_node_log_count = 0;
	s->copy_log_count       = 0;
	CHECK_EQ(fx.decode(*hip, 0u, 600u), 0);
	CHECK_EQ(s->captures, 2);
	const DecodeStepArgs *dev = uploaded_step_args(s);
	CHECK(dev != nullptr);
	{
		const auto nodes = graph_nodes(s);
		CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_ind"), 0);
		CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_splitk_ind"), 2);
		CHECK_EQ(count_kernel(nodes, "gqa_splitk_reduce"), 2);
		for (const NodeView &n : nodes) {
			if (n.name != "gqa_attention_paged_splitk_ind")
				continue;
			CHECK_EQ(n.g[2], 2u);
			CHECK_EQ(n.a[16], 2u); /* n_splits */
			CHECK_EQ(n.a[kAttnStepArg], reinterpret_cast<uintptr_t>(dev));
		}
	}

	/* Positions with the same split count replay their graph. */
	CHECK_EQ(fx.decode(*hip, 0u, 11u), 0);
	CHECK_EQ(fx.decode(*hip, 0u, 601u), 0);
	CHECK_EQ(s->captures, 2);
	CHECK_EQ(s->graph_launches, 4);
	CHECK_EQ(s->live_graph_execs, 2);

	/* 801 KV rows: three splits. */
	s->graph_node_log_count = 0;
	CHECK_EQ(fx.decode(*hip, 0u, 800u), 0);
	CHECK_EQ(s->captures, 3);
	CHECK_EQ(s->live_graph_execs, 3);
	{
		const auto nodes = graph_nodes(s);
		CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_splitk_ind"), 2);
		for (const NodeView &n : nodes) {
			if (n.name == "gqa_attention_paged_splitk_ind") {
				CHECK_EQ(n.g[2], 3u);
				CHECK_EQ(n.a[16], 3u);
			}
		}
	}
	CHECK_EQ(s->illegal_capture_ops, 0);

	hip.reset();
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->active_allocs, 0);
}

/* GQA-grouped Split-K FlashDecoding: eager & graph dispatch across group sizes / head_dims, 64-split cap, and fallbacks. */
void test_hip_gqa_splitk_grouped(const std::string &mock_lib_path,
				 const std::string &hsaco_path,
				 mock_hip_state *(*get_state)(),
				 void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_graph_signatures(mock));

	auto count_launches = [](const mock_hip_state *s, const char *name) -> int {
		int n = 0;
		for (int i = 0; i < s->launch_log_count; i++) {
			if (std::strcmp(s->launch_log[i].name, name) == 0)
				n++;
		}
		return n;
	};

	/* 1. Eager GQA 4:1 (nh=8, nkv=2, hd=128): grouped Split-K with gx=2, gz=4 at pos=600, capped at 64 at pos=16383. */
	{
		GraphDecodeFixture fx;
		fx.lib   = mock_lib_path;
		fx.hsaco = hsaco_path;
		CHECK(fx.open(128u, 8u, 2u));
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = fx.backend(16384u, 1u);
		CHECK(hip != nullptr);

		s->launch_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u, 510u), 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged"), 2);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk_gqa"), 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk"), 0);

		s->launch_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u, 600u), 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk_gqa"), 2);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk"), 0);
		CHECK_EQ(count_launches(s, "gqa_splitk_reduce"), 2);
		for (int i = 0; i < s->launch_log_count; i++) {
			const auto &r = s->launch_log[i];
			if (std::strcmp(r.name, "gqa_attention_paged_splitk_gqa") == 0) {
				CHECK_EQ(r.gx, 2u);
				CHECK_EQ(r.gy, 1u);
				CHECK_EQ(r.gz, 4u); /* 601 / 128 = 4 */
				CHECK_EQ(r.bx, 128u);
				CHECK_EQ(r.shared, 4u * 128u * sizeof(float));
			} else if (std::strcmp(r.name, "gqa_splitk_reduce") == 0) {
				CHECK_EQ(r.gx, 8u);
				CHECK_EQ(r.gy, 1u);
			}
		}

		s->launch_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u, 16383u), 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk_gqa"), 2);
		for (int i = 0; i < s->launch_log_count; i++) {
			const auto &r = s->launch_log[i];
			if (std::strcmp(r.name, "gqa_attention_paged_splitk_gqa") == 0) {
				CHECK_EQ(r.gx, 2u);
				CHECK_EQ(r.gz, 64u); /* kMaxGqaSplitK */
			}
		}

		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 2. Group-size selection across GQA ratios and head_dims: (nh=16,nkv=2,hd=64 -> gx=4), (nh=6,nkv=1,hd=256 -> gx=2). */
	struct GroupCase { uint32_t hd, nh, nkv, exp_gx; };
	const GroupCase cases[] = {
		{64u,  16u, 2u, 4u}, /* gqa_ratio=8 -> grp_sz=4 -> 4 groups */
		{256u,  6u, 1u, 2u}, /* gqa_ratio=6 -> grp_sz=3 -> 2 groups */
	};
	for (const GroupCase &c : cases) {
		GraphDecodeFixture fx;
		fx.lib   = mock_lib_path;
		fx.hsaco = hsaco_path;
		CHECK(fx.open(c.hd, c.nh, c.nkv));
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = fx.backend(1024u, 1u);
		CHECK(hip != nullptr);

		s->launch_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u, 600u), 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk_gqa"), 2);
		for (int i = 0; i < s->launch_log_count; i++) {
			const auto &r = s->launch_log[i];
			if (std::strcmp(r.name, "gqa_attention_paged_splitk_gqa") == 0) {
				CHECK_EQ(r.gx, c.exp_gx);
				CHECK_EQ(r.shared, 4u * c.hd * sizeof(float));
			}
		}
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 3. Non-standard head_dim=96 with GQA 4:1 falls back to ungrouped gqa_attention_paged_splitk. */
	{
		GraphDecodeFixture fx;
		fx.lib   = mock_lib_path;
		fx.hsaco = hsaco_path;
		CHECK(fx.open(96u, 8u, 2u));
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = fx.backend(1024u, 1u);
		CHECK(hip != nullptr);

		s->launch_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u, 600u), 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk_gqa"), 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk"), 2);
		for (int i = 0; i < s->launch_log_count; i++) {
			const auto &r = s->launch_log[i];
			if (std::strcmp(r.name, "gqa_attention_paged_splitk") == 0) {
				CHECK_EQ(r.gx, 8u);
				CHECK_EQ(r.gz, 2u); /* ungrouped 601 / 256 = 2 */
			}
		}
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 4. HIP Graph capture & replay with gqa_attention_paged_splitk_gqa_ind (nh=8, nkv=2, hd=128). */
	{
		GraphDecodeFixture fx;
		fx.lib   = mock_lib_path;
		fx.hsaco = hsaco_path;
		CHECK(fx.open(128u, 8u, 2u));
		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = fx.backend(1024u, 1u);
		CHECK(hip != nullptr);

		s->graph_node_log_count = 0;
		s->copy_log_count       = 0;
		CHECK_EQ(fx.decode(*hip, 0u, 600u), 0);
		CHECK_EQ(s->captures, 1);
		const DecodeStepArgs *dev = uploaded_step_args(s);
		CHECK(dev != nullptr);
		{
			const auto nodes = graph_nodes(s);
			CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_splitk_gqa_ind"), 2);
			CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_splitk_ind"), 0);
			CHECK_EQ(count_kernel(nodes, "gqa_splitk_reduce"), 2);
			for (const NodeView &n : nodes) {
				if (n.name != "gqa_attention_paged_splitk_gqa_ind")
					continue;
				CHECK_EQ(n.g[0], 2u);
				CHECK_EQ(n.g[2], 4u);
				CHECK_EQ(n.a[16], 4u); /* n_splits */
				CHECK_EQ(n.a[kAttnStepArg], reinterpret_cast<uintptr_t>(dev));
			}
		}

		/* Same split count (602 / 128 = 4) replays cached graph; 769 / 128 = 6 re-captures. */
		CHECK_EQ(fx.decode(*hip, 0u, 601u), 0);
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->graph_launches, 2);

		s->graph_node_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u, 768u), 0);
		CHECK_EQ(s->captures, 2);
		{
			const auto nodes = graph_nodes(s);
			CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_splitk_gqa_ind"), 2);
			for (const NodeView &n : nodes) {
				if (n.name == "gqa_attention_paged_splitk_gqa_ind") {
					CHECK_EQ(n.g[0], 2u);
					CHECK_EQ(n.g[2], 6u);
					CHECK_EQ(n.a[16], 6u);
				}
			}
		}
		CHECK_EQ(s->illegal_capture_ops, 0);

		hip.reset();
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->active_allocs, 0);
	}
}

/* Every event that can change a buffer, weight or kernel choice a graph froze destroys all graphs. */
void test_hip_graph_invalidation(const std::string &mock_lib_path,
				 const std::string &hsaco_path,
				 mock_hip_state *(*get_state)(),
				 void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_graph_signatures(mock));
	GraphDecodeFixture fx;
	fx.lib   = mock_lib_path;
	fx.hsaco = hsaco_path;
	CHECK(fx.open());
	ScopedGraphEnv on(nullptr);
	reset_state();
	mock_hip_state *s = get_state();
	auto hip = fx.backend(256u, 2u);
	CHECK(hip != nullptr);

	int captures = 0;
	/* A decode step on slot `slot` that must (re)capture. */
	auto capture = [&](uint32_t slot) {
		CHECK_EQ(fx.decode(*hip, slot, 0u), 0);
		captures++;
		CHECK_EQ(s->captures, captures);
		CHECK(s->live_graph_execs >= 1);
	};
	auto all_destroyed = [&]() {
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->graph_bad_destroys, 0);
	};

	capture(0u);
	capture(1u);
	CHECK_EQ(s->live_graph_execs, 2);

	hip->reset_slot(1u); /* a slot's state was rewritten: every graph goes, not only its own */
	all_destroyed();
	capture(0u);

	hip->reset_state();
	all_destroyed();
	capture(1u);

	CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0); /* another kernel family */
	all_destroyed();
	capture(0u);

	/* The paged KV state (block table, pools, Split-K scratch) is reallocated. */
	CHECK(hip->alloc_state_paged(KvPoolConfig{128u, 2u, 256u, KvCacheType::F16, KvCacheType::F16}) == 0);
	all_destroyed();
	capture(0u);

	/* The token scratch regrows past its capacity: every scratch pointer a graph froze moved. */
	{
		std::vector<int32_t> big(130u);
		for (size_t i = 0u; i < big.size(); i++)
			big[i] = static_cast<int32_t>(i % fx.cfg.vocab_size);
		CHECK(hip->embed_tokens(big.data(), static_cast<uint32_t>(big.size())) == 0);
		all_destroyed();
		capture(0u);
	}

	/* A new model replaces the weights (and with them the state). */
	CHECK(hip->load_model(fx.gguf, fx.cfg, 0u, fx.cfg.n_layers, true, true) == 0);
	all_destroyed();
	CHECK(hip->alloc_state_paged(KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}) == 0);
	capture(0u);

	hip.reset();
	all_destroyed();
	CHECK_EQ(s->active_allocs, 0);
}

/* A failed capture, instantiate or launch never fails inference: the token runs eagerly and nothing leaks. */
void test_hip_graph_eager_fallback(const std::string &mock_lib_path,
				   const std::string &hsaco_path,
				   mock_hip_state *(*get_state)(),
				   void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_graph_signatures(mock));
	GraphDecodeFixture fx;
	fx.lib   = mock_lib_path;
	fx.hsaco = hsaco_path;
	CHECK(fx.open());
	mock_hip_state *s = get_state();
	EagerReference eager;
	CHECK(eager_reference(fx, s, reset_state, eager));

	struct Case {
		const char *name;
		int mock_hip_state::*knob;
		int                  captures; /* completed captures the injected failure still allows */
	};
	const Case cases[] = {
		{"hipStreamBeginCapture", &mock_hip_state::fail_capture, 0},
		{"hipStreamEndCapture", &mock_hip_state::fail_end_capture, 0},
		{"hipGraphInstantiate", &mock_hip_state::fail_instantiate, 1},
		{"hipGraphLaunch", &mock_hip_state::fail_graph_launch, 1},
	};
	ScopedGraphEnv on(nullptr);
	for (const Case &c : cases) {
		reset_state();
		auto hip = fx.backend(64u, 1u);
		CHECK(hip != nullptr);
		s->*(c.knob)        = 1;
		s->launch_log_count = 0;
		const int launches  = s->launch_count;
		CHECK_EQ(fx.decode(*hip, 0u, 0u), 0);
		CHECK_EQ(s->captures, c.captures);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->capture_active, 0);
		CHECK_EQ(s->graph_bad_destroys, 0);
		/* The whole token ran for real, through the indirect kernels the failed graph would have replayed. */
		CHECK_EQ(static_cast<size_t>(s->launch_count - launches), eager.launches.size());
		CHECK_EQ(count_kernel(host_launches(s), "rope_apply_ind"), 4);
		CHECK_EQ(count_kernel(host_launches(s), "gqa_attention_paged_ind"), 2);
		CHECK_EQ(s->pending_async_ops, 0);

		/* Later tokens do not retry the capture on every step. */
		const int begins = s->capture_begin_calls;
		CHECK_EQ(fx.decode(*hip, 0u, 1u), 0);
		CHECK_EQ(s->capture_begin_calls, begins);
		CHECK_EQ(s->live_graph_execs, 0);

		/* A new request (the slot is reset) tries again, and succeeds once the runtime does. */
		s->*(c.knob) = 0;
		hip->reset_slot(0u);
		const int captures = s->captures;
		CHECK_EQ(fx.decode(*hip, 0u, 0u), 0);
		CHECK_EQ(s->captures, captures + 1);
		CHECK_EQ(s->live_graph_execs, 1);
		CHECK_EQ(s->illegal_capture_ops, 0);
		hip.reset();
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->active_allocs, 0);
	}

	/* A replay that fails to launch drops its graph and runs that token eagerly. */
	reset_state();
	{
		auto hip = fx.backend(64u, 1u);
		CHECK(hip != nullptr);
		CHECK_EQ(fx.decode(*hip, 0u, 0u), 0);
		CHECK_EQ(s->live_graph_execs, 1);
		s->fail_graph_launch = 1;
		s->launch_log_count  = 0;
		const int launches   = s->launch_count;
		CHECK_EQ(fx.decode(*hip, 0u, 1u), 0);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(static_cast<size_t>(s->launch_count - launches), eager.launches.size());
		CHECK_EQ(s->graph_bad_destroys, 0);
	}
	CHECK_EQ(s->active_allocs, 0);
}

/* Graphs stay off when asked to, when the runtime or HSACO lacks what they need, and for steps they cannot freeze. */
void test_hip_graph_disabled_and_ineligible(const std::string &mock_lib_path,
					    const std::string &hsaco_path,
					    mock_hip_state *(*get_state)(),
					    void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_graph_signatures(mock));
	auto function_name = reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	CHECK(function_name != nullptr);
	GraphDecodeFixture fx;
	fx.lib   = mock_lib_path;
	fx.hsaco = hsaco_path;
	CHECK(fx.open());
	mock_hip_state *s = get_state();
	EagerReference eager;
	CHECK(eager_reference(fx, s, reset_state, eager));

	/* Decodes one token and checks it ran the ordinary eager kernels, with no capture attempt. */
	auto expect_eager_token = [&](ComputeBackend &hip, uint32_t pos) {
		s->launch_log_count = 0;
		const int begins    = s->capture_begin_calls;
		CHECK_EQ(fx.decode(hip, 0u, pos), 0);
		CHECK_EQ(s->capture_begin_calls, begins);
		CHECK_EQ(s->live_graph_execs, 0);
		const auto launched = host_launches(s);
		CHECK_EQ(launched.size(), eager.launches.size());
		for (size_t i = 0u; i < launched.size(); i++)
			CHECK_EQ_STR(launched[i].name, eager.launches[i].name);
	};

	/* 1. CINDER_NO_HIP_GRAPH=1 keeps the eager launches and the step buffer away. */
	{
		ScopedGraphEnv off("1");
		reset_state();
		auto hip = fx.backend(64u, 1u);
		CHECK(hip != nullptr);
		expect_eager_token(*hip, 0u);
		expect_eager_token(*hip, 1u);
		CHECK_EQ(s->captures, 0);
		CHECK_EQ(s->graph_launches, 0);
	}
	CHECK_EQ(s->active_allocs, 0);
	{
		ScopedGraphEnv zero("0"); /* "0" does not disable */
		reset_state();
		auto hip = fx.backend(64u, 1u);
		CHECK(hip != nullptr);
		CHECK_EQ(fx.decode(*hip, 0u, 0u), 0);
		CHECK_EQ(s->captures, 1);
	}

	ScopedGraphEnv on(nullptr);

	/* 2. An HSACO without the indirect decode kernels: graphs are off, inference runs on the eager kernels. */
	reset_state();
	std::vector<int> core_ind_slots;
	std::vector<int> qsa_ind_slots;
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		for (int i = 0; i < s->get_fn_calls; i++) {
			const std::string nm = function_name(i);
			if (legacy_kernel_name(nm) != nm) {
				if (nm.rfind("qsa_", 0) == 0 || nm.rfind("gqa_attention_sparse", 0) == 0)
					qsa_ind_slots.push_back(i);
				else
					core_ind_slots.push_back(i);
			}
		}
	}
	CHECK_EQ(
		core_ind_slots.size(),
		6u); /* rope, q_temp_scale, KV write, attention, Split-K attention, GQA Split-K attention */
	CHECK_EQ(qsa_ind_slots.size(), 5u);  /* qsa write/pool/select, sparse attn, sparse Split-K attn */
	for (int slot : core_ind_slots) {
		reset_state();
		s->fail_get_fn_index = slot;
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK_EQ(fx.attach(*hip, 64u, 1u), 0);
		expect_eager_token(*hip, 0u);
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 3. The step buffer is the last allocation of backend creation: when it fails, graphs are off, nothing leaks. */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
	}
	const int creation_mallocs = s->malloc_count;
	reset_state();
	s->fail_malloc_after = creation_mallocs - 1;
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		s->fail_malloc_after = -1;
		CHECK_EQ(s->active_allocs, eager.created_allocs);
		CHECK_EQ(fx.attach(*hip, 64u, 1u), 0);
		expect_eager_token(*hip, 0u);
	}
	CHECK_EQ(s->active_allocs, 0);

	/* 4. Recurrent history rings advance a cursor kernel argument on the host every step: no graphs while recording. */
	reset_state();
	{
		auto hip = fx.backend(64u, 1u);
		CHECK(hip != nullptr);
		CHECK(hip->set_recurrent_history_mode(true, 2u) == 0);
		expect_eager_token(*hip, 0u);
		CHECK(hip->set_recurrent_history_mode(false, 0u) == 0);
		CHECK_EQ(fx.decode(*hip, 0u, 1u), 0);
		CHECK_EQ(s->captures, 1);
	}

	/*
	 * 5. QSA + PLE layers capture via indirect QSA decode kernels: dense steps (pos + 1 <= indexer_top_k)
	 *    share one captured graph, crossing indexer_top_k captures a sparse-mode graph that replays on
	 *    subsequent tokens, and missing any indirect QSA kernel falls back to eager decode cleanly.
	 */
	TempFile qsa_tf;
	write_minimal_qwen4exp_ple_qsa_gguf(qsa_tf, 64u);
	GgufFile    qsa_gguf;
	ModelConfig qsa_cfg;
	CHECK(qsa_gguf.open(qsa_tf.path) == 0);
	CHECK(qsa_gguf.parse_model_config(qsa_cfg) == 0);
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(qsa_gguf, qsa_cfg, 0u, 1u, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}) == 0);
		const int32_t tok = 5;
		/* pos = 0, 1: end_pos <= indexer_top_k (2) -> dense QSA graph (capture once, replay once). */
		for (uint32_t pos = 0u; pos < 2u; pos++) {
			s->launch_log_count = 0;
			s->graph_node_log_count = 0;
			CHECK(hip->set_ple_tokens_slot(0u, &tok, pos, 1u) == 0);
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_slot(0u, 1u, 0u, pos, 1u) == 0);
			CHECK_EQ(s->captures, 1);
			CHECK_EQ(s->graph_launches, static_cast<int>(pos + 1u));
			if (pos == 0u) {
				const auto nodes = graph_nodes(s);
				CHECK_EQ(count_kernel(nodes, "qsa_write_raw_k_ind"), 1);
				CHECK_EQ(count_kernel(nodes, "qsa_pool_keys_ind"), 1);
				CHECK_EQ(count_kernel(nodes, "qsa_select_blocks_ind"), 0);
				CHECK_EQ(count_kernel(nodes, "rope_apply_ind"), 2);
			} else {
				CHECK_EQ(count_kernel(host_launches(s), "qsa_write_raw_k"), 0);
			}
		}
		/* pos = 2, 3: end_pos > indexer_top_k (2) -> sparse QSA graph (capture once, replay once). */
		for (uint32_t pos = 2u; pos < 4u; pos++) {
			s->launch_log_count = 0;
			s->graph_node_log_count = 0;
			CHECK(hip->set_ple_tokens_slot(0u, &tok, pos, 1u) == 0);
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_slot(0u, 1u, 0u, pos, 1u) == 0);
			CHECK_EQ(s->captures, 2);
			CHECK_EQ(s->graph_launches, static_cast<int>(pos + 1u));
			if (pos == 2u) {
				const auto nodes = graph_nodes(s);
				CHECK_EQ(count_kernel(nodes, "qsa_write_raw_k_ind"), 1);
				CHECK_EQ(count_kernel(nodes, "qsa_pool_keys_ind"), 1);
				CHECK_EQ(count_kernel(nodes, "qsa_select_blocks_ind"), 1);
				CHECK_EQ(count_kernel(nodes, "rope_apply_ind"), 3);
				CHECK_EQ(count_kernel(nodes, "gqa_attention_sparse_ind") +
					 count_kernel(nodes, "gqa_attention_sparse_splitk_ind"), 1);
			}
		}
		/* Scope disable_lookup disables HIP Graph capture for both slot and 1-item batched decode. */
		{
			cinder::scope::ScopePlan no_lookup{};
			no_lookup.disable_lookup = true;
			const int prev_captures = s->captures;
			const int prev_launches = s->graph_launches;

			auto *hip_scope = hip->scope_capability();
			CHECK(hip_scope != nullptr);
			hip_scope->set_scope_context(&no_lookup, nullptr);
			s->launch_log_count = 0;
			CHECK(hip->set_ple_tokens_slot(0u, &tok, 4u, 1u) == 0);
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 4u, 1u) == 0);
			CHECK_EQ(s->captures, prev_captures);
			CHECK_EQ(s->graph_launches, prev_launches);
			CHECK_EQ(count_kernel(host_launches(s), "qsa_write_raw_k"), 1);

			hip_scope->set_scope_context(nullptr, nullptr);
			const cinder::scope::ScopePlan *bplans[1] = {&no_lookup};
			cinder::scope::ScopeStepCapture *bcaps[1] = {nullptr};
			hip_scope->set_scope_context_batched(bplans, bcaps, 1u);
			const BatchItem item{0u, 5u};
			s->launch_log_count = 0;
			CHECK(hip->set_ple_tokens_batched(&item, &tok, 1u) == 0);
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_batched(0u, 1u, &item, 1u) == 0);
			CHECK_EQ(s->captures, prev_captures);
			CHECK_EQ(s->graph_launches, prev_launches);
			CHECK_EQ(count_kernel(host_launches(s), "qsa_write_raw_k"), 1);

			hip_scope->set_scope_context_batched(nullptr, nullptr, 0u);
			const BatchItem item_ok{0u, 6u};
			s->launch_log_count = 0;
			CHECK(hip->set_ple_tokens_batched(&item_ok, &tok, 1u) == 0);
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_batched(0u, 1u, &item_ok, 1u) == 0);
			CHECK_EQ(s->captures, prev_captures);
			CHECK_EQ(s->graph_launches, prev_launches + 1);
		}
		CHECK(hip->sync() == 0);
	}
	CHECK_EQ(s->active_allocs, 0);

	/* Missing any indirect QSA kernel leaves QSA layers eager while keeping non-QSA graphs working. */
	for (int slot : qsa_ind_slots) {
		reset_state();
		s->fail_get_fn_index = slot;
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(qsa_gguf, qsa_cfg, 0u, 1u, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}) == 0);
		const int32_t tok = 5;
		s->launch_log_count = 0;
		CHECK(hip->set_ple_tokens_slot(0u, &tok, 0u, 1u) == 0);
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, 1u) == 0);
		CHECK_EQ(s->capture_begin_calls, 0);
		CHECK_EQ(count_kernel(host_launches(s), "qsa_write_raw_k"), 1);
		CHECK_EQ(count_kernel(host_launches(s), "rope_apply_ind"), 0);
		CHECK(hip->sync() == 0);
	}
	CHECK_EQ(s->active_allocs, 0);
}

/*
 * EngineOptions::enable_hip_graph reaches every HIP backend through ComputeBackend::set_hip_graph_enabled: the
 * switch belongs to one backend, never to the process, and never goes through CINDER_NO_HIP_GRAPH.
 */
void test_hip_graph_per_backend_option(const std::string &mock_lib_path,
				       const std::string &hsaco_path,
				       mock_hip_state *(*get_state)(),
				       void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_graph_signatures(mock));
	GraphDecodeFixture fx;
	fx.lib   = mock_lib_path;
	fx.hsaco = hsaco_path;
	CHECK(fx.open());
	mock_hip_state *s = get_state();
	EagerReference eager;
	CHECK(eager_reference(fx, s, reset_state, eager));

	ScopedGraphEnv on(nullptr);
	/* Decodes one token and checks it ran the ordinary eager kernels, with no capture attempt. */
	auto expect_eager_token = [&](ComputeBackend &hip, uint32_t pos) {
		s->launch_log_count = 0;
		const int begins    = s->capture_begin_calls;
		CHECK_EQ(fx.decode(hip, 0u, pos), 0);
		CHECK_EQ(s->capture_begin_calls, begins);
		const auto launched = host_launches(s);
		CHECK_EQ(launched.size(), eager.launches.size());
		for (size_t i = 0u; i < launched.size(); i++)
			CHECK_EQ_STR(launched[i].name, eager.launches[i].name);
	};

	/* 1. A backend switched off before its first token never records, and the switch leaves the environment alone. */
	reset_state();
	auto off = fx.backend(64u, 1u);
	CHECK(off != nullptr);
	off->set_hip_graph_enabled(false);
	CHECK(std::getenv(kHipGraphDisableEnv) == nullptr);
	CHECK(!hip_graph_disabled_by_env());
	expect_eager_token(*off, 0u);
	expect_eager_token(*off, 1u);
	CHECK_EQ(s->captures, 0);
	CHECK_EQ(s->graph_launches, 0);

	/* 2. Another backend of the same process still records and replays: the switch is per backend. */
	auto live = fx.backend(64u, 1u);
	CHECK(live != nullptr);
	CHECK_EQ(fx.decode(*live, 0u, 0u), 0);
	CHECK_EQ(s->captures, 1);
	CHECK_EQ(s->live_graph_execs, 1);
	CHECK_EQ(fx.decode(*live, 0u, 1u), 0);
	CHECK_EQ(s->captures, 1);
	CHECK_EQ(s->graph_launches, 2);
	expect_eager_token(*off, 2u); /* the switched-off backend stays eager while the other one replays */
	CHECK_EQ(s->captures, 1);
	CHECK_EQ(s->graph_launches, 2);

	/* 3. Switching a backend off while it holds graphs destroys them and returns it to the eager kernels. */
	live->set_hip_graph_enabled(false);
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->graph_bad_destroys, 0);
	expect_eager_token(*live, 2u);
	CHECK_EQ(s->captures, 1);

	/* 4. Switching a backend back on records again, without touching the other backend. */
	off->set_hip_graph_enabled(true);
	CHECK_EQ(fx.decode(*off, 0u, 3u), 0);
	CHECK_EQ(s->captures, 2);
	CHECK_EQ(s->live_graph_execs, 1);
	CHECK_EQ(fx.decode(*off, 0u, 4u), 0);
	CHECK_EQ(s->captures, 2);
	expect_eager_token(*live, 3u);
	CHECK(std::getenv(kHipGraphDisableEnv) == nullptr);

	live.reset();
	off.reset();
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->graph_bad_destroys, 0);
	CHECK_EQ(s->active_allocs, 0);
}

/* -------------------------------------------------------------------------- */
/* DeepSeek-family MLA (ArchKind::DeepSeekMla)                                  */
/* -------------------------------------------------------------------------- */

struct MlaGgufSpec {
	bool     mtp = false;
	uint32_t D = 64u, H = 4u, nope = 16u, rope = 16u, v = 16u, kvl = 48u, qlora = 32u;
	uint32_t vocab = 16u, dense_ff = 64u, n_exp = 4u, top_k = 2u, d_ff_exp = 32u;
};

template <typename T>
void mla_put(std::vector<uint8_t> &b, T v)
{
	uint8_t raw[sizeof(T)];
	std::memcpy(raw, &v, sizeof(T));
	b.insert(b.end(), raw, raw + sizeof(T));
}

void mla_put_str(std::vector<uint8_t> &b, const std::string &s)
{
	mla_put<uint64_t>(b, s.size());
	b.insert(b.end(), s.begin(), s.end());
}

/* Synthetic F32 `deepseek2` checkpoint: layer 0 dense, layer 1 MoE + shared expert + score-correction bias, and an
 * optional embedded MTP block (blk.2). The weights are zero: the mock never executes a kernel. */
void write_minimal_deepseek2_gguf(const TempFile &tf, const MlaGgufSpec &s)
{
	std::vector<uint8_t> kv;
	uint64_t n_kv = 0u;
	auto key = [&](const std::string &k, uint32_t type) {
		mla_put_str(kv, k);
		mla_put<uint32_t>(kv, type);
		n_kv++;
	};
	auto k_u32  = [&](const std::string &k, uint32_t v) { key(k, 4u); mla_put<uint32_t>(kv, v); };
	auto k_f32  = [&](const std::string &k, float v) { key(k, 6u); mla_put<float>(kv, v); };
	auto k_bool = [&](const std::string &k, bool v) { key(k, 7u); mla_put<uint8_t>(kv, v ? 1u : 0u); };
	auto k_str  = [&](const std::string &k, const std::string &v) { key(k, 8u); mla_put_str(kv, v); };

	const uint32_t    dq = s.nope + s.rope;
	const std::string a  = "deepseek2.";
	k_str("general.architecture", "deepseek2");
	k_u32(a + "block_count", 2u + (s.mtp ? 1u : 0u));
	k_u32(a + "context_length", 256u);
	k_u32(a + "embedding_length", s.D);
	k_u32(a + "feed_forward_length", s.dense_ff);
	k_u32(a + "attention.head_count", s.H);
	k_u32(a + "attention.head_count_kv", 1u);
	k_f32(a + "attention.layer_norm_rms_epsilon", 1e-5f);
	k_f32(a + "rope.freq_base", 10000.0f);
	k_u32(a + "leading_dense_block_count", 1u);
	k_u32(a + "attention.q_lora_rank", s.qlora);
	k_u32(a + "attention.kv_lora_rank", s.kvl);
	k_u32(a + "attention.key_length", s.kvl + s.rope);
	k_u32(a + "attention.value_length", s.kvl);
	k_u32(a + "attention.key_length_mla", dq);
	k_u32(a + "attention.value_length_mla", s.v);
	k_u32(a + "rope.dimension_count", s.rope);
	k_u32(a + "expert_feed_forward_length", s.d_ff_exp);
	k_u32(a + "expert_count", s.n_exp);
	k_u32(a + "expert_used_count", s.top_k);
	k_u32(a + "expert_shared_count", 1u);
	k_f32(a + "expert_weights_scale", 1.5f);
	k_bool(a + "expert_weights_norm", true);
	k_u32(a + "expert_gating_func", 2u);
	if (s.mtp)
		k_u32(a + "nextn_predict_layers", 1u);

	struct TInfo {
		std::string           name;
		std::vector<uint64_t> dims;
	};
	std::vector<TInfo> ts;
	auto t = [&](const std::string &name, std::vector<uint64_t> dims) { ts.push_back(TInfo{name, std::move(dims)}); };
	auto add_layer = [&](const std::string &p, bool moe) {
		const uint64_t d_sh = static_cast<uint64_t>(s.d_ff_exp);
		t(p + "attn_norm.weight", {s.D});
		t(p + "attn_q_a.weight", {s.D, s.qlora});
		t(p + "attn_q_a_norm.weight", {s.qlora});
		t(p + "attn_q_b.weight", {s.qlora, static_cast<uint64_t>(s.H) * dq});
		t(p + "attn_kv_a_mqa.weight", {s.D, static_cast<uint64_t>(s.kvl) + s.rope});
		t(p + "attn_kv_a_norm.weight", {s.kvl});
		t(p + "attn_kv_b.weight", {s.kvl, static_cast<uint64_t>(s.H) * (s.nope + s.v)});
		t(p + "attn_output.weight", {static_cast<uint64_t>(s.H) * s.v, s.D});
		t(p + "ffn_norm.weight", {s.D});
		if (!moe) {
			t(p + "ffn_gate.weight", {s.D, s.dense_ff});
			t(p + "ffn_up.weight", {s.D, s.dense_ff});
			t(p + "ffn_down.weight", {s.dense_ff, s.D});
			return;
		}
		t(p + "ffn_gate_inp.weight", {s.D, s.n_exp});
		t(p + "exp_probs_b.bias", {s.n_exp});
		t(p + "ffn_gate_exps.weight", {s.D, s.d_ff_exp, s.n_exp});
		t(p + "ffn_up_exps.weight", {s.D, s.d_ff_exp, s.n_exp});
		t(p + "ffn_down_exps.weight", {s.d_ff_exp, s.D, s.n_exp});
		t(p + "ffn_gate_shexp.weight", {s.D, d_sh});
		t(p + "ffn_up_shexp.weight", {s.D, d_sh});
		t(p + "ffn_down_shexp.weight", {d_sh, s.D});
	};
	t("token_embd.weight", {s.D, s.vocab});
	t("output_norm.weight", {s.D});
	t("output.weight", {s.D, s.vocab});
	add_layer("blk.0.", false);
	add_layer("blk.1.", true);
	if (s.mtp) {
		add_layer("blk.2.", true);
		t("blk.2.nextn.eh_proj.weight", {2u * s.D, s.D});
		t("blk.2.nextn.enorm.weight", {s.D});
		t("blk.2.nextn.hnorm.weight", {s.D});
		t("blk.2.nextn.shared_head_norm.weight", {s.D});
	}

	std::vector<uint8_t> out;
	mla_put<uint32_t>(out, 0x46554747u);
	mla_put<uint32_t>(out, 3u);
	mla_put<uint64_t>(out, ts.size());
	mla_put<uint64_t>(out, n_kv);
	out.insert(out.end(), kv.begin(), kv.end());
	size_t rel = 0u;
	for (const auto &ti : ts) {
		mla_put_str(out, ti.name);
		mla_put<uint32_t>(out, static_cast<uint32_t>(ti.dims.size()));
		size_t n = 1u;
		for (uint64_t d : ti.dims) {
			mla_put<uint64_t>(out, d);
			n *= static_cast<size_t>(d);
		}
		mla_put<uint32_t>(out, static_cast<uint32_t>(GgmlType::F32));
		mla_put<uint64_t>(out, rel);
		rel = (rel + n * sizeof(float) + 31u) & ~size_t{31u};
	}
	while ((out.size() % 32u) != 0u)
		out.push_back(0u);
	out.resize(out.size() + rel, 0u);
	(void)tf.write_bytes(out.data(), out.size());
}

const mock_hip_launch_record *mla_find(const mock_hip_state *st, const char *name, int nth = 0)
{
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0 && nth-- == 0)
			return &st->launch_log[i];
	}
	return nullptr;
}

uint32_t mla_f32_bits(float f)
{
	uint32_t b = 0u;
	std::memcpy(&b, &f, sizeof(b));
	return b;
}

/*
 * HipBackend DeepSeek-family MLA on the mock runtime: the ENOTSUP guard is gone, the ten MLA kernel symbols are
 * required, weight upload / state / scratch allocation roll back without leaks, and the launch structure of
 * decompressed prefill, absorbed decode, Scalar-path chunked prefill, batched slots, expert-split, embedded MTP,
 * snapshots, prefix sharing and the HIP Graph eager fallback is the one the kernels' contract expects.
 */
void test_hip_mla(const std::string &mock_lib_path,
		  const std::string &hsaco_path,
		  mock_hip_state *(*get_state)(),
		  void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	auto function_name = reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	auto set_sig       = reinterpret_cast<int (*)(const char *, const char *)>(dlsym(mock, "mock_hip_set_signature"));
	CHECK(function_name != nullptr && set_sig != nullptr);
	/* Launch-argument layouts asserted below: p pointer, u uint32_t, f float. */
	CHECK(set_sig("moe_router_noaux_tc", (std::string(4u, 'p') + std::string(8u, 'u') + "f").c_str()) == 0);
	CHECK(set_sig("mla_kv_commit", (std::string(6u, 'p') + std::string(11u, 'u') + "f").c_str()) == 0);
	CHECK(set_sig("mla_decode_splitk_p1", (std::string(8u, 'p') + std::string(14u, 'u') + "f").c_str()) == 0);
	CHECK(set_sig("glm5_moe_gather_rows", "pppuu") == 0);

	MlaGgufSpec spec;
	TempFile    tf;
	write_minimal_deepseek2_gguf(tf, spec);
	GgufFile    gguf;
	ModelConfig cfg;
	CHECK(gguf.open(tf.path) == 0);
	CHECK(gguf.parse_model_config(cfg) == 0);
	CHECK(cfg.is_deepseek_mla());
	CHECK_EQ(cfg.n_layers, 2);
	const unsigned H = cfg.n_heads;
	std::vector<int32_t> toks(64u);
	for (size_t i = 0u; i < toks.size(); i++)
		toks[i] = static_cast<int32_t>(i % cfg.vocab_size);

	/* 1. The MLA kernel symbols are required: each missing one fails creation with the module unloaded. */
	static const char *const kMlaKernels[] = {
		"mla_rope_interleaved", "mla_kv_commit",    "mla_gather_latent", "mla_absorb_q_proj",
		"mla_absorb_o_proj",    "mla_decode_splitk_p1", "mla_decode_splitk_p2", "mla_prefill_flash",
		"moe_router_noaux_tc",  "mla_swiglu_limit",
	};
	reset_state();
	std::vector<int> mla_slots;
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		for (const char *want : kMlaKernels) {
			int found = -1;
			for (int i = 0; i < get_state()->get_fn_calls; i++) {
				if (std::strcmp(function_name(i), want) == 0)
					found = i;
			}
			CHECK(found >= 0);
			mla_slots.push_back(found);
		}
	}
	for (int slot : mla_slots) {
		reset_state();
		get_state()->fail_get_fn_index = slot;
		CHECK(create_hip_backend(mock_lib_path, hsaco_path) == nullptr);
		CHECK_EQ(get_state()->module_unload_count, 1);
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 2. Load (RoPE, q_lora, dense layer 0, MoE layer 1 with shared expert + router bias), then the dispatch of
	 *    decompressed prefill / absorbed decode / Scalar-path chunks / batched slots / snapshots / prefix sharing. */
	reset_state();
	int total_mallocs = 0;
	int total_h2d     = 0;
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_slots(64u, 4u) == 0);
		mock_hip_state *st = get_state();

		/* 16 tokens: decompressed prefill (gather -> kv_b matmul -> flash) on both layers, noaux_tc on the MoE one */
		CHECK(hip->embed_tokens(toks.data(), 16u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 16u) == 0);
		CHECK_EQ(s1b_count(st, "mla_rope_interleaved"), 4);
		CHECK(s1b_all_launches(st, "mla_kv_commit", 2, 16u, 1u, 256u));
		CHECK(s1b_all_launches(st, "mla_gather_latent", 2, 16u, 1u, 256u));
		CHECK(s1b_all_launches(st, "mla_prefill_flash", 2, H, 1u, 128u));
		CHECK_EQ(s1b_count(st, "mla_absorb_q_proj"), 0);
		CHECK_EQ(s1b_count(st, "mla_decode_splitk_p1"), 0);
		CHECK_EQ(s1b_count(st, "gqa_attention_paged"), 0);
		CHECK_EQ(s1b_count(st, "moe_router_topk"), 0);
		CHECK_EQ(s1b_count(st, "mla_swiglu_limit"), 0);
		CHECK(s1b_all_launches(st, "moe_router_noaux_tc", 1, 16u, 1u, 128u));
		const mock_hip_launch_record *router = mla_find(st, "moe_router_noaux_tc");
		CHECK(router != nullptr);
		CHECK_EQ(router->n_args, 13);
		CHECK_EQ(router->args[4], 16);
		CHECK_EQ(router->args[5], cfg.n_experts);
		CHECK_EQ(router->args[6], cfg.n_experts_used);
		CHECK_EQ(router->args[7], cfg.n_group);
		CHECK_EQ(router->args[8], cfg.topk_group);
		CHECK_EQ(router->args[9], cfg.norm_topk_prob ? 1 : 0);
		CHECK_EQ(router->args[10], cfg.moe_router_sigmoid ? 1 : 0);
		CHECK_EQ(router->args[11], 1); /* the checkpoint carries exp_probs_b.bias */
		CHECK_EQ(router->args[12] & 0xffffffffull, mla_f32_bits(cfg.routed_scaling_factor));
		const mock_hip_launch_record *commit = mla_find(st, "mla_kv_commit");
		CHECK(commit != nullptr);
		CHECK_EQ(commit->n_args, 18);
		CHECK_EQ(commit->args[6], 16);                                   /* n_tokens */
		CHECK_EQ(commit->args[7], cfg.mla.kv_lora_rank);                 /* kv_lora */
		CHECK_EQ(commit->args[8], cfg.mla.rope_dim());                   /* rope_dim */
		CHECK_EQ(commit->args[9], cfg.mla.kv_row_elems());               /* raw_stride */
		CHECK_EQ(commit->args[10], 0);                                   /* slot_id */
		CHECK_EQ(commit->args[11], 0);                                   /* pos_base */
		CHECK_EQ(commit->args[13], static_cast<uint32_t>(KvCacheType::F16));
		CHECK_EQ(commit->args[14], cfg.mla.kv_row_elems() * 2u);         /* one F16 row */
		CHECK_EQ(commit->args[15], 0);                                   /* not batched */
		CHECK_EQ(commit->args[16], 0);                                   /* paged, not contiguous */

		/* decode at pos 16: absorbed (q projection -> Split-K p1 -> p2 -> o projection), no gather / flash */
		const int32_t one = 3;
		CHECK(hip->embed_tokens(&one, 1u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 16u, 1u) == 0);
		CHECK(s1b_all_launches(st, "mla_absorb_q_proj", 2, H, 1u, 128u));
		CHECK(s1b_all_launches(st, "mla_decode_splitk_p1", 2, H, 1u, 128u));
		CHECK(s1b_all_launches(st, "mla_decode_splitk_p2", 2, H, 1u, 128u));
		CHECK(s1b_all_launches(st, "mla_absorb_o_proj", 2, H, 1u, 128u));
		CHECK_EQ(s1b_count(st, "mla_gather_latent"), 0);
		CHECK_EQ(s1b_count(st, "mla_prefill_flash"), 0);
		const mock_hip_launch_record *p1 = mla_find(st, "mla_decode_splitk_p1");
		CHECK(p1 != nullptr);
		CHECK_EQ(p1->n_args, 23);
		CHECK_EQ(p1->args[8], 1);                      /* n_items */
		CHECK_EQ(p1->args[10], cfg.mla.kv_lora_rank);
		CHECK_EQ(p1->args[15], 16);                    /* pos_base */
		CHECK_EQ(p1->args[19], 0);                     /* not batched */
		CHECK_EQ(p1->args[20], 0);                     /* paged cache */
		CHECK_EQ(p1->args[21], 1);                     /* one split below the Split-K threshold */

		/* Scalar path: 20 tokens of a fresh slot attend absorbed in sub-chunks of 16 + 4 items, never decompressed */
		CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
		CHECK(hip->embed_tokens(toks.data(), 20u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 20u) == 0);
		CHECK_EQ(s1b_count(st, "mla_absorb_q_proj"), 4);
		CHECK_EQ(s1b_count(st, "mla_prefill_flash"), 0);
		CHECK_EQ(s1b_count(st, "mla_gather_latent"), 0);
		CHECK_EQ(mla_find(st, "mla_absorb_q_proj", 0)->gy, 16u);
		CHECK_EQ(mla_find(st, "mla_absorb_q_proj", 1)->gy, 4u);
		CHECK(hip->set_matmul_path(MatmulPath::Auto) == 0);

		/* batched decode of slots 0 (pos 17) and 1 (pos 20): one launch per kernel covers both items */
		const BatchItem items[2] = {{0u, 17u}, {1u, 20u}};
		const int32_t   btoks[2] = {4, 5};
		CHECK(hip->embed_tokens(btoks, 2u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0);
		CHECK(s1b_all_launches(st, "mla_absorb_q_proj", 2, H, 2u, 128u));
		CHECK(s1b_all_launches(st, "mla_kv_commit", 2, 2u, 1u, 256u));
		CHECK_EQ(s1b_count(st, "mla_prefill_flash"), 0);
		const mock_hip_launch_record *bp1 = mla_find(st, "mla_decode_splitk_p1");
		CHECK(bp1 != nullptr);
		CHECK_EQ(bp1->args[8], 2);  /* n_items */
		CHECK_EQ(bp1->args[19], 1); /* batched */
		const mock_hip_launch_record *bcommit = mla_find(st, "mla_kv_commit");
		CHECK(bcommit != nullptr);
		CHECK_EQ(bcommit->args[15], 1);

		/* snapshot of slot 0 (17 tokens): the latent K plane only, no V plane; restores into another slot */
		StateSnapshot snap;
		CHECK(hip->capture_state_snapshot_slot(0u, 17u, 0u, snap) == 0);
		CHECK_EQ(snap.seq_len, 17);
		CHECK_EQ(snap.payload.size(), sizeof(StateSnapshotHeader) + 2u * 17u * cfg.mla.kv_row_elems() * 2u);
		CHECK(hip->restore_state_snapshot_slot(2u, snap, 0u, 0u) == 0);

		/* prefix sharing: slot 3 pins slot 1's first full block; a write inside that sealed shared block is refused
		 * (-EINVAL, no kernel launched), the first token after the pinned prefix decodes normally */
		CHECK(hip->commit_full_kv_blocks(1u, toks.data(), 0u, 20u) == 0);
		uint32_t matched = 0u;
		CHECK(hip->match_and_pin_prefix_blocks(3u, toks.data(), 20u, matched) == 0);
		CHECK_EQ(matched, 16);
		CHECK(hip->embed_tokens(&one, 1u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 3u, 8u, 1u) == -EINVAL);
		CHECK_EQ(s1b_count(st, "mla_kv_commit"), 0);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 3u, 16u, 1u) == 0);
		CHECK_EQ(s1b_count(st, "mla_kv_commit"), 2);
		CHECK(hip->sync() == 0);
		total_mallocs = st->malloc_count;
		total_h2d     = st->memcpy_count;
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 3. A hipMalloc / hipMemcpyAsync failure at ANY step of load + state + first prefill leaks nothing. */
	CHECK(total_mallocs > 20);
	for (int mode = 0; mode < 2; mode++) {
		const int limit = mode == 0 ? total_mallocs : total_h2d;
		for (int k = 0; k < limit; k++) {
			reset_state();
			if (mode == 0)
				get_state()->fail_malloc_after = k;
			else
				get_state()->fail_memcpy_after = k;
			{
				auto hip = create_hip_backend(mock_lib_path, hsaco_path);
				if (hip) {
					int rc = hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true);
					if (rc == 0)
						rc = hip->alloc_state_slots(64u, 4u);
					if (rc == 0)
						rc = hip->embed_tokens(toks.data(), 16u);
					if (rc == 0)
						rc = hip->run_layer_range(0u, cfg.n_layers, 0u, 16u);
					if (rc != 0)
						CHECK(rc < 0);
					(void)hip->sync();
				}
			}
			CHECK_EQ(get_state()->active_allocs, 0);
		}
	}

	/* 4. HIP Graph decode stays eager for MLA: no capture is attempted even with graphs enabled. */
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(64u) == 0);
		mock_hip_state *st = get_state();
		for (uint32_t pos = 0u; pos < 3u; pos++) {
			const int32_t tok = static_cast<int32_t>(pos + 1u);
			st->launch_log_count = 0;
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) == 0);
			CHECK(s1b_count(st, "mla_absorb_q_proj") == 2);
		}
		CHECK_EQ(st->capture_begin_calls, 0);
		CHECK_EQ(st->captures, 0);
		CHECK_EQ(st->graph_launches, 0);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 5. Models the kernels cannot serve fail with -ENOTSUP before any device state changes. */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		mock_hip_state *st = get_state();
		const int mallocs = st->malloc_count;
		const int copies  = st->memcpy_count;
		ModelConfig many_groups = cfg;
		many_groups.n_group     = 129u;
		many_groups.topk_group  = 1u;
		CHECK(hip->load_model(gguf, many_groups, 0u, many_groups.n_layers, true, true) == -ENOTSUP);
		CHECK_EQ(st->malloc_count, mallocs);
		CHECK_EQ(st->memcpy_count, copies);
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 5b. A routed-expert swiglu_limit runs the clamped per-expert path: the 16 tokens' top-k rows are gathered by expert,
	 *     activated by the clamp kernel and scattered back (the dense / shared FFNs clamp too). */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		ModelConfig limited  = cfg;
		limited.swiglu_limit = 4.0f;
		CHECK(hip->load_model(gguf, limited, 0u, limited.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_slots(64u, 4u) == 0);
		mock_hip_state *st = get_state();
		CHECK(hip->embed_tokens(toks.data(), 16u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, limited.n_layers, 0u, 16u) == 0);
		const int gathers = s1b_count(st, "glm5_moe_gather_rows");
		CHECK(gathers >= 1);
		CHECK_EQ(s1b_count(st, "glm5_moe_scatter_add"), gathers);
		uint64_t rows = 0u;
		for (int i = 0; i < gathers; i++)
			rows += mla_find(st, "glm5_moe_gather_rows", i)->args[3] & 0xffffffffull;
		CHECK_EQ(rows, 16u * limited.n_experts_used); /* the mock router leaves every id at expert 0 */
		CHECK(s1b_count(st, "mla_swiglu_limit") + s1b_count(st, "glm5_swiglu_limit_fused") >= gathers + 1);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 5c. Multi-slot verify_batched with n_items > mla_abs_items() (16) offsets batch_slots_buf_ and
	 *     batch_positions_buf_ across sub-chunks (16 + 16 + 3) in mla_attend_absorbed(). */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_slots(64u, 4u) == 0);
		mock_hip_state *st = get_state();

		std::vector<BatchItem> vitems;
		for (uint32_t s = 0u; s < 3u; s++) {
			for (uint32_t p = 0u; p < 10u; p++)
				vitems.push_back({s, p});
		}
		for (uint32_t p = 0u; p < 5u; p++)
			vitems.push_back({3u, p});
		std::vector<int32_t> vtoks(35u);
		for (size_t i = 0u; i < vtoks.size(); i++)
			vtoks[i] = static_cast<int32_t>(i % cfg.vocab_size);

		CHECK(hip->embed_tokens(vtoks.data(), 35u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_verify_batched(0u, cfg.n_layers, vitems.data(), 35u) == 0);
		CHECK_EQ(s1b_count(st, "mla_decode_splitk_p1"), 6);
		const mock_hip_launch_record *c0 = mla_find(st, "mla_decode_splitk_p1", 0);
		const mock_hip_launch_record *c1 = mla_find(st, "mla_decode_splitk_p1", 1);
		const mock_hip_launch_record *c2 = mla_find(st, "mla_decode_splitk_p1", 2);
		CHECK(c0 != nullptr && c1 != nullptr && c2 != nullptr);
		CHECK_EQ(c0->gy, 16u);
		CHECK_EQ(c0->args[8], 16u);
		CHECK_EQ(c0->args[19], 1u);
		CHECK_EQ(c1->gy, 16u);
		CHECK_EQ(c1->args[8], 16u);
		CHECK_EQ(c1->args[19], 1u);
		CHECK_EQ(c1->args[6], c0->args[6] + 16ull * sizeof(uint32_t));
		CHECK_EQ(c1->args[7], c0->args[7] + 16ull * sizeof(uint32_t));
		CHECK_EQ(c2->gy, 3u);
		CHECK_EQ(c2->args[8], 3u);
		CHECK_EQ(c2->args[19], 1u);
		CHECK_EQ(c2->args[6], c0->args[6] + 32ull * sizeof(uint32_t));
		CHECK_EQ(c2->args[7], c0->args[7] + 32ull * sizeof(uint32_t));
		CHECK(hip->sync() == 0);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 6. Expert-split + embedded MTP: the experts-only worker skips the leading dense layer, the trunk routes with
	 *    noaux_tc through the split path, and the MTP block commits its latent row into the contiguous F16 cache. */
	MlaGgufSpec mtp_spec;
	mtp_spec.mtp = true;
	TempFile mtp_tf;
	write_minimal_deepseek2_gguf(mtp_tf, mtp_spec);
	GgufFile    mtp_gguf;
	ModelConfig mtp_cfg;
	CHECK(mtp_gguf.open(mtp_tf.path) == 0);
	CHECK(mtp_gguf.parse_model_config(mtp_cfg) == 0);
	reset_state();
	{
		auto trunk  = create_hip_backend(mock_lib_path, hsaco_path);
		auto worker = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(trunk != nullptr && worker != nullptr);
		ExpertSlice trunk_sl{};
		trunk_sl.exp_start = 2u;
		trunk_sl.exp_end   = mtp_cfg.n_experts;
		trunk_sl.load_mtp  = true;
		CHECK(trunk->load_model(mtp_gguf, mtp_cfg, 0u, mtp_cfg.n_layers, true, true, trunk_sl) == 0);
		CHECK(trunk->alloc_state(64u) == 0);
		ExpertSlice worker_sl{};
		worker_sl.exp_start    = 0u;
		worker_sl.exp_end      = 2u;
		worker_sl.experts_only = true;
		CHECK(worker->load_model(mtp_gguf, mtp_cfg, 0u, mtp_cfg.n_layers, false, false, worker_sl) == 0);
		CHECK(worker->alloc_state(64u) == 0);

		macrdna_metal_ctx_t *mctx   = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, trunk->hip_alloc_fns(), 65536u, MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		mock_hip_state *st = get_state();

		const int32_t toks2[2] = {1, 2};
		CHECK(trunk->embed_tokens(toks2, 2u) == 0);
		CHECK(trunk->run_layer_range(0u, 1u, 0u, 2u) == 0); /* dense layer 0 */
		uint32_t remote_active = 0u;
		st->launch_log_count   = 0;
		CHECK(trunk->run_layer_split_moe_begin(1u, 0u, 2u, 0u, 2u, shared, 0u, 4096u, true, &remote_active) == 0);
		CHECK(s1b_all_launches(st, "moe_router_noaux_tc", 1, 2u, 1u, 128u));
		CHECK_EQ(s1b_count(st, "mla_absorb_q_proj"), 1);
		CHECK(trunk->run_layer_split_moe_local(1u, 2u) == 0);
		CHECK(trunk->run_layer_split_moe_finish(1u, 2u, shared, 8192u, false, true) == 0);

		struct macrdna_metal_buf_info bi{};
		CHECK(macrdna_metal_buf_get_info(shared, &bi) == 0);
		MoeRouteHeader hdr{};
		hdr.n_tokens = 2u;
		hdr.top_k    = mtp_cfg.n_experts_used;
		std::memcpy(static_cast<uint8_t *>(bi.cpu_ptr) + 4096u, &hdr, sizeof(hdr));
		CHECK(worker->run_moe_experts_from_shared(1u, 2u, shared, 0u, 4096u, 8192u, true) == 0);

		CHECK(trunk->export_mtp_hidden(shared, 0u, 2u, true) == 0);
		st->launch_log_count = 0;
		CHECK(trunk->run_mtp_step(toks2, 0u, 2u, shared, 0u, true, nullptr) == 0);
		const mock_hip_launch_record *mc = mla_find(st, "mla_kv_commit");
		CHECK(mc != nullptr);
		CHECK_EQ(mc->args[16], 1); /* contiguous FP16 MTP cache, not the paged pool */
		CHECK_EQ(mc->args[13], static_cast<uint32_t>(KvCacheType::F16));

		StateSnapshot msnap;
		const int     snap_rc = trunk->capture_state_snapshot_slot(0u, 2u, 2u, msnap);
		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
		CHECK(snap_rc == 0);
		/* K plane only (no V plane): 2 trunk layers x 2 tokens + 1 MTP layer x 2 tokens, one latent F16 row each */
		CHECK_EQ(msnap.payload.size(),
			 sizeof(StateSnapshotHeader) + (2u * 2u + 2u) * mtp_cfg.mla.kv_row_elems() * sizeof(uint16_t));
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 7. A standalone MLA MTP block (no trunk layers, hence no paged KV pool) decodes one token through its own
	 *    Split-K scratch: the absorbed kernels launch with valid partial buffers on the contiguous latent cache. */
	reset_state();
	{
		auto mtp_only = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(mtp_only != nullptr);
		ExpertSlice mtp_sl{};
		mtp_sl.load_mtp = true;
		CHECK(mtp_only->load_model(mtp_gguf, mtp_cfg, 0u, 0u, true, true, mtp_sl) == 0);
		CHECK(mtp_only->alloc_state(64u) == 0);

		macrdna_metal_ctx_t *mctx   = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, mtp_only->hip_alloc_fns(), 65536u, MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		mock_hip_state *st = get_state();
		const int32_t   tok = 3;
		std::vector<float> logits(mtp_cfg.vocab_size, 0.0f);
		st->launch_log_count = 0;
		const int step_rc = mtp_only->run_mtp_step(&tok, 0u, 1u, shared, 0u, true, logits.data());
		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
		CHECK_EQ(step_rc, 0);
		CHECK(s1b_all_launches(st, "mla_absorb_q_proj", 1, H, 1u, 128u));
		CHECK_EQ(s1b_count(st, "mla_decode_splitk_p2"), 1);
		const mock_hip_launch_record *sp1 = mla_find(st, "mla_decode_splitk_p1");
		CHECK(sp1 != nullptr);
		CHECK(sp1->args[4] != 0u && sp1->args[5] != 0u); /* splitk_o / splitk_ml scratch */
		CHECK_EQ(sp1->args[20], 1);                      /* contiguous latent cache */
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 8. A routed-expert swiglu_limit with only the MTP block holding routed experts (empty trunk slice) loads and
	 *    serves its MTP token through the clamped per-expert path: every routed row is gathered and scattered once. */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		ExpertSlice empty_trunk{};
		empty_trunk.exp_start = 0u;
		empty_trunk.exp_end   = 0u;
		empty_trunk.load_mtp  = true;
		ModelConfig limited   = mtp_cfg;
		limited.swiglu_limit  = 4.0f;
		CHECK(hip->load_model(mtp_gguf, limited, 0u, 0u, true, true, empty_trunk) == 0);
		CHECK(hip->alloc_state(64u) == 0);

		macrdna_metal_ctx_t *mctx   = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u, MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		mock_hip_state *   st  = get_state();
		const int32_t      tok = 3;
		std::vector<float> logits(mtp_cfg.vocab_size, 0.0f);
		st->launch_log_count = 0;
		const int step_rc = hip->run_mtp_step(&tok, 0u, 1u, shared, 0u, true, logits.data());
		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
		CHECK_EQ(step_rc, 0);
		const int gathers = s1b_count(st, "glm5_moe_gather_rows");
		CHECK(gathers >= 1);
		CHECK_EQ(s1b_count(st, "glm5_moe_scatter_add"), gathers);
		uint64_t rows = 0u;
		for (int i = 0; i < gathers; i++)
			rows += mla_find(st, "glm5_moe_gather_rows", i)->args[3] & 0xffffffffull;
		CHECK_EQ(rows, mtp_cfg.n_experts_used); /* the one token routed to its top-k experts */
		CHECK(s1b_count(st, "mla_swiglu_limit") >= gathers);
	}
	CHECK_EQ(get_state()->active_allocs, 0);
}

/* ------------------------------------------------------------------------- */
/* GLM-5.3-Flash (Glm5Next): generalized mHC, Kimi Delta Attention layers and DeepSeek Sparse Attention layers */
/* ------------------------------------------------------------------------- */

/* Geometry of the synthetic checkpoint: layers 0 / 2 are KDA, layers 1 / 3 are DSA; layers 2 / 3 route experts. */
struct Glm5HipSpec {
	uint32_t D = 64u, vocab = 48u, layers = 4u, first_dense = 2u, hc = 4u, sinkhorn = 6u;
	uint32_t kh = 2u, kd = 32u, conv = 4u;
	uint32_t H = 4u, nope = 32u, v = 32u, kvl = 32u, qlora = 32u, rope = 0u;
	uint32_t ih = 4u, id = 32u, kpool = 2u, topk = 64u;
	uint32_t dense_ff = 64u, n_exp = 8u, top_k = 2u, d_ff_exp = 32u, n_shared = 1u;
	float    swiglu_limit = 2.0f;
	bool     compress     = true;

	bool     is_dsa(uint32_t l) const { return (l & 1u) != 0u; }
	uint32_t kw() const { return kh * kd; }
	uint32_t dq() const { return nope + rope; }
	uint32_t row() const { return kvl + rope; }
};

JsonValue glm5_hip_config_json(const Glm5HipSpec &s)
{
	JsonValue t = JsonValue::make_object();
	t["model_type"]            = "glm5_next_text";
	t["vocab_size"]            = static_cast<int64_t>(s.vocab);
	t["hidden_size"]           = static_cast<int64_t>(s.D);
	t["intermediate_size"]     = static_cast<int64_t>(s.dense_ff);
	t["moe_intermediate_size"] = static_cast<int64_t>(s.d_ff_exp);
	t["num_hidden_layers"]     = static_cast<int64_t>(s.layers);
	t["num_attention_heads"]   = static_cast<int64_t>(s.H);
	t["num_key_value_heads"]   = static_cast<int64_t>(s.H);
	t["head_dim"]              = 0;
	t["n_routed_experts"]      = static_cast<int64_t>(s.n_exp);
	t["n_shared_experts"]      = static_cast<int64_t>(s.n_shared);
	t["num_experts_per_tok"]   = static_cast<int64_t>(s.top_k);
	t["first_k_dense_replace"] = static_cast<int64_t>(s.first_dense);
	t["n_group"]               = 1;
	t["topk_group"]            = 1;
	t["routed_scaling_factor"] = 1.7;
	t["norm_topk_prob"]        = true;
	t["scoring_func"]          = "sigmoid";
	t["topk_method"]           = "noaux_tc";
	t["swiglu_limit"]          = static_cast<double>(s.swiglu_limit);
	t["q_lora_rank"]           = static_cast<int64_t>(s.qlora);
	t["kv_lora_rank"]          = static_cast<int64_t>(s.kvl);
	t["qk_nope_head_dim"]      = static_cast<int64_t>(s.nope);
	t["v_head_dim"]            = static_cast<int64_t>(s.v);
	t["qk_rope_head_dim"]      = static_cast<int64_t>(s.rope);
	if (s.rope == 0u)
		t["mla_use_nope"] = true;
	t["rope_theta"]                       = 10000.0;
	t["index_n_heads"]                    = static_cast<int64_t>(s.ih);
	t["index_head_dim"]                   = static_cast<int64_t>(s.id);
	t["index_topk"]                       = static_cast<int64_t>(s.topk);
	t["index_kpool"]                      = static_cast<int64_t>(s.kpool);
	t["index_kpool_compress"]             = s.compress;
	t["index_kpool_always_select_tail"]   = true;
	t["index_share_for_mtp_iteration"]    = true;
	t["indexer_rope_interleave"]          = true;
	t["mhc"]                              = true;
	t["hc_mult"]                          = static_cast<int64_t>(s.hc);
	t["hc_eps"]                           = 1e-6;
	t["hc_sinkhorn_iters"]                = static_cast<int64_t>(s.sinkhorn);
	t["rms_norm_eps"]                     = 1e-6;
	t["max_position_embeddings"]          = 256;
	t["tie_word_embeddings"]              = false;
	t["num_nextn_predict_layers"]         = 1;

	JsonValue lac = JsonValue::make_object();
	lac["num_heads"]             = static_cast<int64_t>(s.kh);
	lac["head_dim"]              = static_cast<int64_t>(s.kd);
	lac["short_conv_kernel_size"] = static_cast<int64_t>(s.conv);
	lac["gate_lower_bound"]      = -5.0;
	JsonValue full = JsonValue::make_array(), kda = JsonValue::make_array();
	JsonValue types = JsonValue::make_array(), mlp = JsonValue::make_array(), indexer = JsonValue::make_array();
	for (uint32_t l = 0u; l < s.layers; l++) {
		(s.is_dsa(l) ? full : kda).push_back(static_cast<int64_t>(l));
		types.push_back(s.is_dsa(l) ? "deepseek_sparse_attention" : "linear_attention");
		mlp.push_back(l < s.first_dense ? "dense" : "sparse");
		indexer.push_back("full");
	}
	lac["full_attn_layers"] = std::move(full);
	lac["kda_layers"]       = std::move(kda);
	t["linear_attn_config"] = std::move(lac);
	t["layer_types"]        = std::move(types);
	t["mlp_layer_types"]    = std::move(mlp);
	t["indexer_types"]      = std::move(indexer);
	return t;
}

/* The HF-layout checkpoint of the spec: BF16 matrices with deterministic pseudo-random values (kernels never run). */
void write_glm5_hip_checkpoint(const fs::path &dir, const Glm5HipSpec &s)
{
	std::mt19937                          rng(20260511u);
	std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
	std::vector<MlxSfTensor>              ts;
	auto tensor = [&](const std::string &name, const std::vector<uint64_t> &shape, float amp, float base, const char *dtype) {
		size_t n = 1u;
		for (uint64_t d : shape)
			n *= static_cast<size_t>(d);
		std::vector<float> vals(n);
		for (float &x : vals)
			x = base + amp * uni(rng);
		add_mlx_float_tensor(ts, name, shape, vals, dtype);
	};
	auto mat = [&](const std::string &stem, uint64_t rows, uint64_t cols) {
		tensor(stem + ".weight", {rows, cols}, 1.7f / std::sqrt(static_cast<float>(cols)), 0.0f, "BF16");
	};
	auto vec = [&](const std::string &name, uint64_t n, float amp, float base) { tensor(name, {n}, amp, base, "BF16"); };

	const uint64_t    D    = s.D;
	const std::string root = "model.language_model.";
	auto hc_params = [&](const std::string &p, const char *site) {
		const uint64_t    rows = static_cast<uint64_t>(2u + s.hc) * s.hc;
		const std::string b    = p + "hc_" + site + "_";
		tensor(b + "fn", {rows, static_cast<uint64_t>(s.hc) * D}, 1.0f / 16.0f, 0.0f, "BF16");
		vec(b + "base", rows, 1.0f, 0.0f);
		tensor(b + "scale", {3u}, 0.4f, 0.8f, "BF16");
	};
	auto attn_kda = [&](const std::string &a) {
		const uint64_t W = s.kw();
		mat(a + "q_proj", W, D);
		mat(a + "k_proj", W, D);
		mat(a + "v_proj", W, D);
		mat(a + "o_proj", D, W);
		mat(a + "g_a_proj", s.kd, D);
		mat(a + "g_b_proj", W, s.kd);
		mat(a + "b_proj", s.kh, D);
		vec(a + "o_norm.weight", s.kd, 0.2f, 1.0f);
		mat(a + "f_a_proj", s.kd, D);
		mat(a + "f_b_proj", W, s.kd);
		tensor(a + "A_log", {1u, 1u, static_cast<uint64_t>(s.kh), 1u}, 0.7f, 0.0f, "F32");
		vec(a + "dt_bias", W, 1.0f, 0.0f);
		for (const char *conv : {"q_conv1d", "k_conv1d", "v_conv1d"})
			tensor(a + conv + ".weight", {W, 1u, static_cast<uint64_t>(s.conv)}, 0.8f, 0.0f, "BF16");
	};
	auto attn_dsa = [&](const std::string &a) {
		mat(a + "q_a_proj", s.qlora, D);
		vec(a + "q_a_layernorm.weight", s.qlora, 0.2f, 1.0f);
		mat(a + "q_b_proj", static_cast<uint64_t>(s.H) * s.dq(), s.qlora);
		mat(a + "kv_a_proj_with_mqa", s.row(), D);
		vec(a + "kv_a_layernorm.weight", s.kvl, 0.2f, 1.0f);
		mat(a + "kv_b_proj", static_cast<uint64_t>(s.H) * (s.nope + s.v), s.kvl);
		mat(a + "o_proj", D, static_cast<uint64_t>(s.H) * s.v);
		const std::string ix = a + "indexer.";
		mat(ix + "wq_b", static_cast<uint64_t>(s.ih) * s.id, s.qlora);
		mat(ix + "wk", s.id, D);
		mat(ix + "weights_proj", s.ih, D);
		vec(ix + "k_norm.weight", s.id, 0.2f, 1.0f);
		vec(ix + "k_norm.bias", s.id, 0.3f, 0.0f);
		tensor(ix + "index_kpool_compress_ape", {static_cast<uint64_t>(s.kpool), static_cast<uint64_t>(s.id)}, 1.0f, 0.0f, "BF16");
		tensor(ix + "index_kpool_compress_gate", {static_cast<uint64_t>(s.id), D}, 0.3f, 0.0f, "BF16");
	};
	auto ffn = [&](const std::string &p, bool moe) {
		if (!moe) {
			mat(p + "mlp.gate_proj", s.dense_ff, D);
			mat(p + "mlp.up_proj", s.dense_ff, D);
			mat(p + "mlp.down_proj", D, s.dense_ff);
			return;
		}
		mat(p + "mlp.gate", s.n_exp, D);
		vec(p + "mlp.gate.e_score_correction_bias", s.n_exp, 0.4f, 0.0f);
		for (uint32_t e = 0u; e < s.n_exp; e++) {
			const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
			mat(ep + "gate_proj", s.d_ff_exp, D);
			mat(ep + "up_proj", s.d_ff_exp, D);
			mat(ep + "down_proj", D, s.d_ff_exp);
		}
		const uint64_t sh = static_cast<uint64_t>(s.d_ff_exp) * s.n_shared;
		mat(p + "mlp.shared_experts.gate_proj", sh, D);
		mat(p + "mlp.shared_experts.up_proj", sh, D);
		mat(p + "mlp.shared_experts.down_proj", D, sh);
	};

	mat(root + "embed_tokens", s.vocab, D);
	vec(root + "norm.weight", D, 0.2f, 1.0f);
	mat("lm_head", s.vocab, D);
	for (uint32_t l = 0u; l < s.layers; l++) {
		const std::string p = root + "layers." + std::to_string(l) + ".";
		vec(p + "input_layernorm.weight", D, 0.2f, 1.0f);
		vec(p + "post_attention_layernorm.weight", D, 0.2f, 1.0f);
		hc_params(p, "attn");
		hc_params(p, "ffn");
		if (s.is_dsa(l))
			attn_dsa(p + "self_attn.");
		else
			attn_kda(p + "self_attn.");
		ffn(p, l >= s.first_dense);
	}
	/* the multi-token-prediction block follows the trunk: a DSA + MoE layer without hyper-connections */
	const std::string mp = root + "layers." + std::to_string(s.layers) + ".";
	vec(mp + "input_layernorm.weight", D, 0.2f, 1.0f);
	vec(mp + "post_attention_layernorm.weight", D, 0.2f, 1.0f);
	attn_dsa(mp + "self_attn.");
	ffn(mp, true);
	mat(mp + "eh_proj", D, 2u * D);
	vec(mp + "enorm.weight", D, 0.2f, 1.0f);
	vec(mp + "hnorm.weight", D, 0.2f, 1.0f);
	vec(mp + "shared_head.norm.weight", D, 0.2f, 1.0f);
	mat(mp + "embed_tokens", s.vocab, D);
	mat(mp + "shared_head.head", s.vocab, D);

	write_mlx_safetensors(dir / "model.safetensors", ts);
	write_mlx_text(dir / "config.json", json_stringify(glm5_hip_config_json(s)));
}

/*
 * Glm5Next on the mock device. Kernels never execute, so the assertions pin the dispatch: which kernels launch with which
 * geometry and arguments for prefill / decode / batched decode / history / snapshots / MTP, the clamped per-expert MoE
 * grouping (the router outputs are poked into the mock device memory), state sizing and allocation-failure rollback.
 */
void test_hip_glm5(const std::string &mock_lib_path,
		   const std::string &hsaco_path,
		   mock_hip_state *(*get_state)(),
		   void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	auto function_name = reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	auto set_sig       = reinterpret_cast<int (*)(const char *, const char *)>(dlsym(mock, "mock_hip_set_signature"));
	CHECK(function_name != nullptr && set_sig != nullptr);
	/* Launch-argument layouts asserted below: p pointer, u uint32_t, f float, in kernel parameter order. */
	static const struct {
		const char *name;
		const char *sig;
	} kSigs[] = {
		{"moe_router_noaux_tc", "ppppuuuuuuuuf"},
		{"mla_kv_commit", "ppppppuuuuuuuuuuuf"},
		{"mla_decode_splitk_p1", "ppppppppuuuuuuuuuuuuuuf"},
		{"mla_swiglu_limit", "pppuf"},
		{"glm5_hc_mix_dot", "ppppuuu"},
		{"glm5_hc_pre", "ppppppppuuuuff"},
		{"glm5_hc_post", "pppuuu"},
		{"kda_decay_gate", "ppppuuuf"},
		{"kda_conv_silu", "ppppppuuuuuuuuu"},
		{"kda_decode_step", "pppppppppuuuuuuuuffu"},
		{"kda_chunk_wy_prep", "pppppppppppuuuuff"},
		{"kda_chunk_wy_state", "ppppppppuuuuuu"},
		{"kda_o_norm_gate", "pppuuuf"},
		{"dsa_k_norm_rope_commit", "ppppppppuuuuuuuuuuf"},
		{"dsa_kpool_compress", "pppuuuu"},
		{"dsa_index_score", "ppppppuuuuuuuuuuf"},
		{"dsa_topk_select", "ppppuuuuuu"},
		{"mla_decode_sparse_splitk_p1", "ppppppppppuuuuuuuuuuuuuuuuf"},
		{"mla_decode_sparse_splitk_p2", "pppuuuuu"},
		{"glm5_moe_gather_rows", "pppuu"},
		{"glm5_moe_scatter_add", "ppppuu"},
		{"glm5_swiglu_limit_fused", "ppuuf"},
	};
	for (const auto &e : kSigs)
		CHECK(set_sig(e.name, e.sig) == 0);

	const Glm5HipSpec spec;
	TempDir           td("glm5");
	CHECK(!td.path.empty());
	write_glm5_hip_checkpoint(td.path, spec);
	std::unique_ptr<ModelStore> store;
	std::string                 err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0);
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0);
	CHECK(cfg.is_glm5());
	CHECK_EQ(cfg.n_layers, 4);
	const unsigned       H = cfg.n_heads;
	std::vector<int32_t> toks(128u);
	for (size_t i = 0u; i < toks.size(); i++)
		toks[i] = static_cast<int32_t>((i * 7u + 1u) % spec.vocab);
	ExpertSlice mtp_slice{};
	mtp_slice.load_mtp = true;
	const size_t   kv_row_bytes  = static_cast<size_t>(cfg.mla.kv_row_elems()) * sizeof(uint16_t);
	const size_t   idx_row_bytes = static_cast<size_t>(2u) * cfg.glm5.dsa.head_dim * sizeof(float);
	const size_t   kda_bytes     = (cfg.glm5.kda.conv_state_elems() + cfg.glm5.kda.delta_state_elems()) * sizeof(float);

	/* 1. Every Glm5Next kernel symbol is required: a missing one fails creation with the module unloaded. */
	static const char *const kGlm5Kernels[] = {
		"glm5_hc_mix_dot",         "glm5_hc_pre",           "glm5_hc_post",         "kda_decay_gate",
		"kda_conv_silu",           "kda_decode_step",       "kda_chunk_wy_prep",    "kda_chunk_wy_state",
		"kda_o_norm_gate",         "dsa_k_norm_rope_commit", "dsa_kpool_compress",   "dsa_index_score",
		"dsa_topk_select",         "mla_decode_sparse_splitk_p1", "mla_decode_sparse_splitk_p2",
		"glm5_moe_gather_rows",    "glm5_moe_scatter_add",  "glm5_swiglu_limit_fused",
	};
	reset_state();
	std::vector<int> fn_slots;
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		for (const char *want : kGlm5Kernels) {
			int found = -1;
			for (int i = 0; i < get_state()->get_fn_calls; i++) {
				if (std::strcmp(function_name(i), want) == 0)
					found = i;
			}
			CHECK(found >= 0);
			fn_slots.push_back(found);
		}
	}
	for (int slot : fn_slots) {
		reset_state();
		get_state()->fail_get_fn_index = slot;
		CHECK(create_hip_backend(mock_lib_path, hsaco_path) == nullptr);
		CHECK_EQ(get_state()->module_unload_count, 1);
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 2. Dispatch of the three layer kinds, the clamped experts, batched decode, snapshots and snapshot restore. */
	reset_state();
	int total_mallocs = 0;
	int total_h2d     = 0;
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_slots(128u, 4u) == 0);
		/* DFlash2 taps are only defined for plain trunks and the Qwen4Exp mHC variant: a GLM-5 mHC trunk is refused. */
		CHECK(hip->set_hidden_tap_layers({0u, 1u}) == -ENOTSUP);
		mock_hip_state *st = get_state();

		/* 80-token prefill of slot 0: mHC around all 8 sublayers; chunked WY KDA; DSA with the first 65 tokens dense
		 * (every block selected) and the 15 later ones through the indexer / top-k / sparse Split-K attention. */
		CHECK(hip->embed_tokens(toks.data(), 80u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 80u) == 0);
		CHECK(s1b_all_launches(st, "glm5_hc_mix_dot", 8, 24u, 80u, 256u));
		CHECK_EQ(s1b_count(st, "glm5_hc_pre"), 8);
		CHECK_EQ(s1b_count(st, "glm5_hc_post"), 8);
		CHECK(s1b_all_launches(st, "kda_chunk_wy_prep", 2, 3u, spec.kh, 256u));
		CHECK(s1b_all_launches(st, "kda_chunk_wy_state", 2, spec.kh, (spec.kd + 15u) / 16u, 128u));
		CHECK_EQ(s1b_count(st, "kda_decode_step"), 0);
		CHECK_EQ(s1b_count(st, "kda_decay_gate"), 2);
		CHECK_EQ(s1b_count(st, "kda_conv_silu"), 2);
		CHECK_EQ(s1b_count(st, "kda_o_norm_gate"), 2);
		CHECK(s1b_all_launches(st, "dsa_k_norm_rope_commit", 2, 80u, 1u, 256u));
		CHECK(s1b_all_launches(st, "dsa_kpool_compress", 2, 40u, 1u, 256u));
		CHECK_EQ(s1b_count(st, "mla_prefill_flash"), 2);
		CHECK(s1b_all_launches(st, "dsa_index_score", 2, 1u, 15u, 256u));
		CHECK(s1b_all_launches(st, "dsa_topk_select", 2, 15u, 1u, 256u));
		CHECK(s1b_all_launches(st, "mla_decode_sparse_splitk_p2", 2, H, 15u, 128u));
		CHECK(s1b_all_launches(st, "moe_router_noaux_tc", 2, 80u, 1u, 128u));
		const mock_hip_launch_record *ck = mla_find(st, "dsa_k_norm_rope_commit");
		CHECK(ck != nullptr);
		CHECK_EQ(ck->args[16], 1); /* compressed indexer: the key-pool gate half is committed */
		const mock_hip_launch_record *cp = mla_find(st, "dsa_kpool_compress");
		CHECK(cp != nullptr);
		CHECK_EQ(cp->args[3], 0); /* first block */
		CHECK_EQ(cp->args[4], spec.kpool);
		CHECK_EQ(cp->args[5], spec.id);
		CHECK_EQ(cp->args[6], 1); /* gated pooling */

		/* Router outputs are poked into the mock device memory (no kernel runs): token t picks experts t % 8 and
		 * (t + 3) % 8 with weights 0.25 / 0.5, so each of the 8 experts of the two MoE layers serves exactly 20 rows. */
		const mock_hip_launch_record *router = mla_find(st, "moe_router_noaux_tc");
		CHECK(router != nullptr);
		uint32_t *ids_dev = reinterpret_cast<uint32_t *>(static_cast<uintptr_t>(router->args[2]));
		float    *w_dev   = reinterpret_cast<float *>(static_cast<uintptr_t>(router->args[3]));
		for (uint32_t t = 0u; t < 80u; t++) {
			for (uint32_t k = 0u; k < spec.top_k; k++) {
				ids_dev[t * spec.top_k + k] = (t + 3u * k) % spec.n_exp;
				w_dev[t * spec.top_k + k]   = 0.25f * static_cast<float>(k + 1u);
			}
		}
		CHECK(hip->embed_tokens(toks.data(), 80u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 80u) == 0);
		CHECK(s1b_all_launches(st, "glm5_moe_gather_rows", 16, 1u, 20u, 256u));
		CHECK(s1b_all_launches(st, "glm5_moe_scatter_add", 16, 1u, 20u, 256u));
		/* dense FFN of layers 0 / 1 + shared expert of layers 2 / 3 + 16 routed (expert, layer) pairs */
		CHECK_EQ(s1b_count(st, "mla_swiglu_limit") + s1b_count(st, "glm5_swiglu_limit_fused"), 2 + 2 + 16);
		const mock_hip_launch_record *g0 = mla_find(st, "glm5_moe_gather_rows");
		const mock_hip_launch_record *s0 = mla_find(st, "glm5_moe_scatter_add");
		CHECK(g0 != nullptr && s0 != nullptr);
		CHECK_EQ(g0->args[4], cfg.d_model);
		const uint32_t *rows0 = reinterpret_cast<const uint32_t *>(static_cast<uintptr_t>(g0->args[1]));
		const float    *wts0  = reinterpret_cast<const float *>(static_cast<uintptr_t>(s0->args[2]));
		static const uint32_t kExpert0Rows[4] = {0u, 5u, 8u, 13u}; /* tokens routing to expert 0, ascending */
		for (int i = 0; i < 4; i++) {
			CHECK_EQ(rows0[i], kExpert0Rows[i]);
			CHECK(wts0[i] == ((i & 1) ? 0.5f : 0.25f));
		}

		/* decode of slot 0 at position 80: 40 pooled blocks exceed the 32 selectable, so it is sparse; block 40 is not
		 * complete yet (no pooling); the KDA layers step the recurrence once */
		const int32_t one = 3;
		CHECK(hip->embed_tokens(&one, 1u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 80u, 1u) == 0);
		CHECK(s1b_all_launches(st, "kda_decode_step", 2, spec.kh, 1u, 128u));
		CHECK_EQ(s1b_count(st, "kda_chunk_wy_prep"), 0);
		CHECK_EQ(s1b_count(st, "dsa_kpool_compress"), 0);
		CHECK(s1b_all_launches(st, "dsa_index_score", 2, 1u, 1u, 256u));
		CHECK(s1b_all_launches(st, "dsa_topk_select", 2, 1u, 1u, 256u));
		CHECK(s1b_all_launches(st, "mla_decode_sparse_splitk_p2", 2, H, 1u, 128u));
		CHECK_EQ(s1b_count(st, "mla_prefill_flash"), 0);
		CHECK_EQ(s1b_count(st, "mla_decode_splitk_p1"), 0);
		const mock_hip_launch_record *sp1 = mla_find(st, "mla_decode_sparse_splitk_p1");
		CHECK(sp1 != nullptr);
		CHECK(sp1->args[4] != 0u && sp1->args[5] != 0u); /* block selection / count */
		CHECK(sp1->args[6] != 0u && sp1->args[7] != 0u); /* Split-K partials */
		CHECK_EQ(sp1->args[22], 0);                      /* paged cache */
		CHECK_EQ(sp1->args[24], spec.kpool);
		CHECK_EQ(sp1->args[25], spec.topk / spec.kpool);
		/* position 81 completes block 40: one block is pooled per DSA layer */
		CHECK(hip->embed_tokens(&one, 1u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 81u, 1u) == 0);
		CHECK(s1b_all_launches(st, "dsa_kpool_compress", 2, 1u, 1u, 256u));
		CHECK_EQ(mla_find(st, "dsa_kpool_compress")->args[3], 40);

		/* batched decode of slots 0 (position 82) and 1 (position 80): one launch per kernel covers both items */
		const BatchItem items[2] = {{0u, 82u}, {1u, 80u}};
		const int32_t   btoks[2] = {4, 5};
		CHECK(hip->embed_tokens(btoks, 2u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0);
		CHECK(s1b_all_launches(st, "kda_decode_step", 2, spec.kh, 2u, 128u));
		CHECK(s1b_all_launches(st, "dsa_k_norm_rope_commit", 2, 2u, 1u, 256u));
		CHECK(s1b_all_launches(st, "dsa_index_score", 2, 1u, 2u, 256u));
		CHECK(s1b_all_launches(st, "mla_decode_sparse_splitk_p2", 2, H, 2u, 128u));
		CHECK_EQ(s1b_count(st, "dsa_kpool_compress"), 0);
		CHECK_EQ(mla_find(st, "kda_decode_step")->args[13], 1); /* batched */

		/* snapshots: the K plane and the indexer rows scale with the sequence, the KDA state does not */
		StateSnapshot snap80, snap40;
		CHECK(hip->capture_state_snapshot_slot(1u, 80u, 0u, snap80) == 0);
		CHECK(hip->capture_state_snapshot_slot(1u, 40u, 0u, snap40) == 0);
		CHECK_EQ(snap80.payload.size() - snap40.payload.size(), 40u * 2u * (kv_row_bytes + idx_row_bytes));
		CHECK_EQ(snap80.payload.size(),
			 sizeof(StateSnapshotHeader) + 2u * 80u * (kv_row_bytes + idx_row_bytes) + 2u * kda_bytes);
		/* a restored slot re-pools every complete block from the restored indexer rows */
		CHECK(hip->restore_state_snapshot_slot(2u, snap80, 0u, 0u) == 0);
		CHECK(hip->embed_tokens(&one, 1u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 2u, 80u, 1u) == 0);
		CHECK(s1b_all_launches(st, "dsa_kpool_compress", 2, 40u, 1u, 256u));
		CHECK_EQ(mla_find(st, "dsa_kpool_compress")->args[3], 0);
		CHECK(hip->sync() == 0);
		total_mallocs = st->malloc_count;
		total_h2d     = st->memcpy_count;
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 3. A hipMalloc / hipMemcpyAsync failure at any step of load + state + prefill leaks nothing (strided sweep). */
	CHECK(total_mallocs > 40);
	for (int mode = 0; mode < 2; mode++) {
		const int limit  = mode == 0 ? total_mallocs : total_h2d;
		const int stride = std::max(1, limit / 150);
		for (int k = 0; k < limit; k += stride) {
			reset_state();
			if (mode == 0)
				get_state()->fail_malloc_after = k;
			else
				get_state()->fail_memcpy_after = k;
			{
				auto hip = create_hip_backend(mock_lib_path, hsaco_path);
				if (hip) {
					int rc = hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true);
					if (rc == 0)
						rc = hip->alloc_state_slots(128u, 4u);
					if (rc == 0)
						rc = hip->embed_tokens(toks.data(), 16u);
					if (rc == 0)
						rc = hip->run_layer_range(0u, cfg.n_layers, 0u, 16u);
					if (rc != 0)
						CHECK(rc < 0);
					(void)hip->sync();
				}
			}
			CHECK_EQ(get_state()->active_allocs, 0);
		}
	}

	/* 4. Recurrent-history mode: slot 0's KDA layers step token by token and record each step's state. */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_slots(128u, 4u) == 0);
		CHECK(hip->set_recurrent_history_mode(true, 4u) == 0);
		mock_hip_state *st = get_state();
		CHECK(hip->embed_tokens(toks.data(), 16u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 16u) == 0);
		CHECK_EQ(s1b_count(st, "kda_chunk_wy_prep"), 0);
		CHECK(s1b_all_launches(st, "kda_decode_step", 2, spec.kh, 1u, 128u));
		const mock_hip_launch_record *rec = mla_find(st, "kda_decode_step");
		CHECK(rec != nullptr);
		CHECK_EQ(rec->args[9], 16);  /* the 16 tokens step inside one launch */
		CHECK_EQ(rec->args[14], 1);  /* record_history */
		CHECK_EQ(rec->args[15], 4);  /* history slots */
		/* the other slots are not recorded: they take the chunked form */
		CHECK(hip->embed_tokens(toks.data(), 16u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 16u) == 0);
		CHECK_EQ(s1b_count(st, "kda_chunk_wy_prep"), 2);
		CHECK_EQ(s1b_count(st, "kda_decode_step"), 0);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 5. HIP Graph decode stays eager for Glm5Next: no capture is attempted even with graphs enabled. */
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(128u) == 0);
		mock_hip_state *st = get_state();
		for (uint32_t pos = 0u; pos < 3u; pos++) {
			const int32_t tok = static_cast<int32_t>(pos + 1u);
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) == 0);
		}
		CHECK_EQ(st->capture_begin_calls, 0);
		CHECK_EQ(st->captures, 0);
		CHECK_EQ(st->graph_launches, 0);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 6. Geometry the kernels cannot serve (KDA head_dim above one wave's registers, more indexer heads than the score
	 *    kernel stages) fails with -ENOTSUP before any device state changes; the supported checkpoint still loads. */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		mock_hip_state *st      = get_state();
		const int       mallocs = st->malloc_count;
		const int       copies  = st->memcpy_count;
		for (int which = 0; which < 2; which++) {
			Glm5HipSpec over = spec;
			if (which == 0)
				over.kd = 160u;
			else
				over.ih = 72u;
			TempDir td_o("glm5o");
			CHECK(!td_o.path.empty());
			write_glm5_hip_checkpoint(td_o.path, over);
			std::unique_ptr<ModelStore> store_o;
			CHECK(open_model_store(td_o.path.string(), store_o, &err) == 0);
			ModelConfig cfg_o;
			CHECK(store_o->parse_model_config(cfg_o, &err) == 0);
			CHECK(hip->load_model(*store_o, cfg_o, 0u, cfg_o.n_layers, true, true) == -ENOTSUP);
		}
		CHECK_EQ(st->malloc_count, mallocs);
		CHECK_EQ(st->memcpy_count, copies);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 7. Embedded MTP block: it commits into its own contiguous F16 cache, reaches the sparse path past 65 tokens, and
	 *    its K plane and indexer rows join the snapshot. */
	reset_state();
	{
		auto trunk = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(trunk != nullptr);
		CHECK(trunk->load_model(*store, cfg, 0u, cfg.n_layers, true, true, mtp_slice) == 0);
		CHECK(trunk->alloc_state(128u) == 0);
		macrdna_metal_ctx_t *mctx   = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, trunk->hip_alloc_fns(), 65536u, MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		mock_hip_state *st = get_state();
		CHECK(trunk->embed_tokens(toks.data(), 70u) == 0);
		CHECK(trunk->run_layer_range(0u, cfg.n_layers, 0u, 70u) == 0);
		CHECK(trunk->export_mtp_hidden(shared, 0u, 70u, true) == 0);
		st->launch_log_count = 0;
		const int step_rc = trunk->run_mtp_step(toks.data(), 0u, 70u, shared, 0u, true, nullptr);
		StateSnapshot msnap;
		const int     snap_rc = trunk->capture_state_snapshot_slot(0u, 70u, 70u, msnap);
		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
		CHECK_EQ(step_rc, 0);
		CHECK_EQ(s1b_count(st, "glm5_hc_pre"), 0); /* the MTP block has no hyper-connections */
		const mock_hip_launch_record *mc = mla_find(st, "mla_kv_commit");
		CHECK(mc != nullptr);
		CHECK_EQ(mc->args[16], 1); /* contiguous FP16 MTP cache, not the paged pool */
		CHECK_EQ(s1b_count(st, "dsa_index_score"), 1);
		const mock_hip_launch_record *msp = mla_find(st, "mla_decode_sparse_splitk_p1");
		CHECK(msp != nullptr);
		CHECK_EQ(msp->args[22], 1);
		CHECK(snap_rc == 0);
		CHECK_EQ(msnap.payload.size(),
			 sizeof(StateSnapshotHeader) + 3u * 70u * (kv_row_bytes + idx_row_bytes) + 2u * kda_bytes);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 8. A standalone MTP block ([0, 0) trunk range, no paged KV pool) still owns its Split-K / DSA scratch. */
	reset_state();
	{
		auto mtp_only = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(mtp_only != nullptr);
		CHECK(mtp_only->load_model(*store, cfg, 0u, 0u, true, true, mtp_slice) == 0);
		CHECK(mtp_only->alloc_state(128u) == 0);
		macrdna_metal_ctx_t *mctx   = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, mtp_only->hip_alloc_fns(), 65536u, MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		mock_hip_state *   st = get_state();
		std::vector<float> logits(static_cast<size_t>(70u) * cfg.vocab_size, 0.0f); /* [n_tokens][vocab] */
		st->launch_log_count = 0;
		const int short_rc = mtp_only->run_mtp_step(toks.data(), 0u, 1u, shared, 0u, true, logits.data());
		CHECK_EQ(short_rc, 0);
		const mock_hip_launch_record *dp1 = mla_find(st, "mla_decode_splitk_p1");
		CHECK(dp1 != nullptr);
		CHECK(dp1->args[4] != 0u && dp1->args[5] != 0u); /* splitk_o / splitk_ml scratch */
		CHECK_EQ(dp1->args[20], 1);                      /* contiguous latent cache */
		CHECK_EQ(s1b_count(st, "dsa_index_score"), 0);
		st->launch_log_count = 0;
		const int long_rc = mtp_only->run_mtp_step(toks.data(), 0u, 70u, shared, 0u, true, logits.data());
		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
		CHECK_EQ(long_rc, 0);
		CHECK_EQ(s1b_count(st, "dsa_index_score"), 1);
		const mock_hip_launch_record *sp1 = mla_find(st, "mla_decode_sparse_splitk_p1");
		CHECK(sp1 != nullptr);
		CHECK(sp1->args[4] != 0u && sp1->args[5] != 0u && sp1->args[6] != 0u && sp1->args[7] != 0u);
		CHECK_EQ(sp1->args[22], 1);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 9. An uncompressed indexer (kpool == 1): the block is its own pooled key; no gate half is committed or pooled. */
	{
		Glm5HipSpec uncompressed = spec;
		uncompressed.kpool       = 1u;
		uncompressed.compress    = false;
		TempDir td_u("glm5u");
		CHECK(!td_u.path.empty());
		write_glm5_hip_checkpoint(td_u.path, uncompressed);
		std::unique_ptr<ModelStore> store_u;
		CHECK(open_model_store(td_u.path.string(), store_u, &err) == 0);
		ModelConfig cfg_u;
		CHECK(store_u->parse_model_config(cfg_u, &err) == 0);
		CHECK_EQ(cfg_u.glm5.dsa.kpool, 1);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store_u, cfg_u, 0u, cfg_u.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_slots(128u, 4u) == 0);
		mock_hip_state *st = get_state();
		CHECK(hip->embed_tokens(toks.data(), 70u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg_u.n_layers, 0u, 70u) == 0);
		const mock_hip_launch_record *ck = mla_find(st, "dsa_k_norm_rope_commit");
		CHECK(ck != nullptr);
		CHECK_EQ(ck->args[16], 0); /* no gate half */
		CHECK(s1b_all_launches(st, "dsa_kpool_compress", 2, 70u, 1u, 256u));
		const mock_hip_launch_record *cp = mla_find(st, "dsa_kpool_compress");
		CHECK(cp != nullptr);
		CHECK_EQ(cp->args[4], 1);
		CHECK_EQ(cp->args[6], 0); /* pooled key = the key itself */
		/* limit seq = 64: the first 64 tokens are dense, the last 6 sparse over 70 single-token blocks (2 score tiles) */
		CHECK(s1b_all_launches(st, "dsa_index_score", 2, 2u, 6u, 256u));
		CHECK(s1b_all_launches(st, "dsa_topk_select", 2, 6u, 1u, 256u));
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 10. A one-tap KDA convolution (short_conv_kernel_size == 1) keeps no convolution history: its layers hold no
	 *     conv_state and no conv history ring, yet prefill, decode and history recording still run, the delta-rule
	 *     state is still recorded and rolled back, and the convolution kernel still receives a valid state pointer. */
	{
		Glm5HipSpec one_tap = spec;
		one_tap.conv        = 1u;
		TempDir td_c("glm5c");
		CHECK(!td_c.path.empty());
		write_glm5_hip_checkpoint(td_c.path, one_tap);
		std::unique_ptr<ModelStore> store_c;
		CHECK(open_model_store(td_c.path.string(), store_c, &err) == 0);
		ModelConfig cfg_c;
		CHECK(store_c->parse_model_config(cfg_c, &err) == 0);
		CHECK_EQ(cfg_c.glm5.kda.conv_kernel, 1);
		CHECK_EQ(cfg_c.glm5.kda.conv_state_elems(), 0);
		const size_t s_bytes = cfg_c.glm5.kda.delta_state_elems() * sizeof(float);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store_c, cfg_c, 0u, cfg_c.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_slots(128u, 4u) == 0);
		mock_hip_state *st = get_state();

		/* chunked prefill and per-token decode: every convolution launch carries one tap and a non-null state pointer */
		CHECK(hip->embed_tokens(toks.data(), 16u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg_c.n_layers, 0u, 16u) == 0);
		CHECK(s1b_all_launches(st, "kda_conv_silu", 2, 1u, 3u, 256u));
		CHECK_EQ(s1b_count(st, "kda_chunk_wy_prep"), 2);
		for (int i = 0; i < 2; i++) {
			const mock_hip_launch_record *cv = mla_find(st, "kda_conv_silu", i);
			CHECK(cv != nullptr);
			CHECK(cv->args[2] != 0u); /* conv_state: a valid scratch pointer although no history is kept */
			CHECK_EQ(cv->args[8], 1); /* one tap */
			CHECK_EQ(cv->args[12], 0);
		}
		const int32_t one = 3;
		CHECK(hip->embed_tokens(&one, 1u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg_c.n_layers, 16u, 1u) == 0);
		CHECK(s1b_all_launches(st, "kda_decode_step", 2, spec.kh, 1u, 128u));
		CHECK_EQ(mla_find(st, "kda_decode_step")->args[14], 0); /* history off */

		/* history mode: each step's delta-rule state is recorded although there is no convolution history, and the
		 * rollback restores it from the ring */
		CHECK(hip->set_recurrent_history_mode(true, 4u) == 0);
		CHECK(hip->embed_tokens(toks.data(), 4u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg_c.n_layers, 0u, 4u) == 0);
		CHECK_EQ(s1b_count(st, "kda_chunk_wy_prep"), 0);
		CHECK(s1b_all_launches(st, "kda_decode_step", 2, spec.kh, 1u, 128u));
		uint64_t state_ptr[2] = {0u, 0u};
		uint64_t ring_ptr[2]  = {0u, 0u};
		for (int i = 0; i < 2; i++) {
			const mock_hip_launch_record *cv = mla_find(st, "kda_conv_silu", i);
			const mock_hip_launch_record *ds = mla_find(st, "kda_decode_step", i);
			CHECK(cv != nullptr && ds != nullptr);
			CHECK(cv->args[2] != 0u);
			CHECK_EQ(cv->args[12], 1); /* recording (a zero-length ring: nothing is written) */
			CHECK_EQ(ds->args[14], 1); /* the delta state is recorded */
			CHECK_EQ(ds->args[15], 4);
			CHECK(ds->args[7] != 0u);
			state_ptr[i] = ds->args[5];
			ring_ptr[i]  = ds->args[7];
		}
		st->copy_log_count = 0;
		CHECK(hip->commit_recurrent_slot(2u) == 0);
		for (int i = 0; i < 2; i++) {
			/* ring entry 2 of the layer's history copies back over its slot-0 state; no convolution copy exists */
			int hits = 0;
			for (int k = 0; k < st->copy_log_count; k++) {
				const mock_hip_copy_record &c = st->copy_log[k];
				if (c.kind == MOCK_HIP_COPY_D2D && c.bytes == s_bytes &&
				    reinterpret_cast<uintptr_t>(c.dst) == state_ptr[i] &&
				    reinterpret_cast<uintptr_t>(c.src) == ring_ptr[i] + 2u * s_bytes)
					hits++;
			}
			CHECK_EQ(hits, 1);
		}
		CHECK_EQ(st->copy_log_count, 2);

		/* snapshot round trip: the absent convolution state contributes nothing to the payload and breaks nothing */
		StateSnapshot snap_c;
		CHECK(hip->capture_state_snapshot_slot(0u, 17u, 0u, snap_c) == 0);
		CHECK_EQ(snap_c.payload.size(),
			 sizeof(StateSnapshotHeader) + 2u * 17u * (kv_row_bytes + idx_row_bytes) + 2u * s_bytes);
		CHECK(hip->restore_state_snapshot_slot(2u, snap_c, 0u, 0u) == 0);
	}
	CHECK_EQ(get_state()->active_allocs, 0);
}

/* ------------------------------------------------------------------------------------------------
 * Executable-relative artifact resolution (engine/artifact_paths.h)
 * ---------------------------------------------------------------------------------------------- */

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
	const std::string kBuild     = "/tmp/myrepo/build";
	const std::string kAsan      = "/tmp/myrepo/build/asan";
	const std::string kOther     = "/custom/dir";

	CHECK(engine::classify_exe_dir(kInstalled) == ExeLayout::Installed);
	CHECK(engine::classify_exe_dir(kBuild) == ExeLayout::InTreeBuild);
	CHECK(engine::classify_exe_dir(kAsan) == ExeLayout::InTreeBuildSubdir);
	CHECK(engine::classify_exe_dir(kOther) == ExeLayout::Other);
	CHECK(engine::classify_exe_dir(kInstalled + "/") == ExeLayout::Installed);
	CHECK(engine::classify_exe_dir(kBuild + "///") == ExeLayout::InTreeBuild);
	CHECK(engine::classify_exe_dir(kAsan + "/") == ExeLayout::InTreeBuildSubdir);
	CHECK_EQ_STR(join_paths(engine::hip_lib_candidates(kBuild + "/")),
		     join_paths(engine::hip_lib_candidates(kBuild)));
	CHECK_EQ_STR(join_paths(engine::metallib_candidates(kInstalled + "/", "metal_ops.metallib")),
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
	CHECK_EQ_STR(join_paths(engine::macrdna_prefix_candidates("/custom/macrdna/", "/Users/tester/")),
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
			     kOther + "/" + n + "\n" + kOther + "/../share/cinder/" + n + "\n" + kOther +
				     "/engine/" + n + "\n");
	}

	/* No candidate probes the working directory or escapes its layout root (e.g. build/../../lib -> /tmp/lib). */
	struct Case { const std::string *dir; std::string root; };
	const Case cases[] = {
		{&kInstalled, "/opt/homebrew/Cellar/cinder/0.1.0/"},
		{&kBuild, "/tmp/myrepo/"},
		{&kAsan, "/tmp/myrepo/"},
		{&kOther, "/custom/"},
	};
	for (const Case &c : cases) {
		CHECK(candidates_confined(engine::hip_lib_candidates(*c.dir), *c.dir, c.root));
		CHECK(candidates_confined(engine::hsaco_candidates(*c.dir), *c.dir, c.root));
		CHECK(candidates_confined(engine::metallib_candidates(*c.dir, "metal_ops.metallib"), *c.dir,
					  c.root));
		CHECK(candidates_confined(engine::metallib_candidates(*c.dir, "metal4_ops.metallib"), *c.dir,
					  c.root));
	}
	for (const auto &p : engine::hip_lib_candidates(kBuild))
		CHECK(std::filesystem::path(p).lexically_normal().string().compare(0, 8u, "/tmp/lib") != 0);
	for (const auto &p : engine::hip_lib_candidates(kAsan))
		CHECK(std::filesystem::path(p).lexically_normal().string().compare(0, 8u, "/tmp/lib") != 0);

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
	const uint8_t *host          = nullptr;
	size_t         bytes         = 0u;
	void          *dev           = nullptr;
	int            rc            = 1;
	int            log_first     = 0;  /* [log_first, log_last): the copy log entries of the upload */
	int            log_last      = 0;
	int            copies_before = 0;  /* hipMemcpyAsync calls issued before the upload */
	int            mallocs       = 0;  /* device allocations made by the upload */
	int            syncs         = 0;  /* event synchronizations inside the upload */
	int            pending       = -1; /* asynchronous operations still in flight when the upload returned */
	int            live_before   = -1; /* device allocations alive before the upload ... */
	int            live_after    = -1; /* ... and the moment it returned, before any backend teardown */
};

mock_hip_state *g_big_upload_mock_state = nullptr;

HipQuantOps big_upload_ops()
{
	HipQuantOps ops{};
	ops.format         = static_cast<WeightFormat>(98u);
	ops.name           = "big_upload_handler";
	ops.load_functions = [](void *state, void *, HipQuantGetFn, const HipQuantDeviceOps *dev_ops) -> int {
		auto *u = static_cast<BigUploadState *>(state);
		if (!dev_ops || !dev_ops->alloc_upload)
			return -EINVAL;
		const mock_hip_state *s = g_big_upload_mock_state;
		u->log_first            = s->copy_log_count;
		u->copies_before        = s->memcpy_count;
		const int mallocs       = s->malloc_count;
		const int syncs         = s->event_sync_count;
		u->live_before          = s->active_allocs;
		u->rc                   = dev_ops->alloc_upload(dev_ops->ctx, u->host, u->bytes, u->dev);
		u->log_last             = s->copy_log_count;
		u->pending              = s->pending_async_ops;
		u->live_after           = s->active_allocs;
		u->mallocs              = s->malloc_count - mallocs;
		u->syncs                = s->event_sync_count - syncs;
		return u->rc;
	};
	ops.reset = [](void *state, const HipQuantDeviceOps *dev_ops) {
		auto *u = static_cast<BigUploadState *>(state);
		if (u->dev && dev_ops && dev_ops->free_dev)
			dev_ops->free_dev(dev_ops->ctx, u->dev);
		u->dev = nullptr;
	};
	ops.validate_bundle = [](const WeightBundle &, uint32_t, uint32_t, bool) -> int { return 0; };
	ops.launch_embed    = [](const void *, const HipQuantLaunchCtx &, const HipWeight &, void *, void *,
				 uint32_t, uint32_t, int32_t) -> int { return 0; };
	ops.launch_matmul   = [](const void *, const HipQuantLaunchCtx &, void *, uint32_t, const HipWeight &,
				 void *, void *) -> int { return 0; };
	ops.launch_moe_gate_up = [](const void *, const HipQuantLaunchCtx &, void *, const HipExpertWeight &,
				    const HipExpertWeight &, bool, void *, void *, uint32_t, uint32_t, uint32_t,
				    uint32_t, uint32_t, uint32_t) -> int { return 0; };
	ops.launch_moe_down    = [](const void *, const HipQuantLaunchCtx &, void *, const HipExpertWeight &, void *,
				    void *, void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
				    uint32_t) -> int { return 0; };
	return ops;
}

void test_hip_chunked_h2d_upload(const std::string &mock_lib_path,
				 const std::string &hsaco_path,
				 mock_hip_state *(*get_state)(),
				 void (*reset_state)())
{
	constexpr size_t kChunk    = 128u * 1024u * 1024u;
	constexpr size_t kBigPlane = kChunk + kChunk / 2u + 4097u; /* 192 MiB + 4097 B: two chunks, the second short */
	g_big_upload_mock_state    = get_state();
	/* Never read: with copy_skip_h2d_data the mock logs host-to-device copies without moving bytes, so no
	 * page of this buffer or of the mock's device allocation is ever touched. */
	std::unique_ptr<uint8_t[]> host(new uint8_t[kBigPlane]);

	struct Case {
		size_t bytes;
		size_t chunks;
	};
	const Case cases[] = {
		{64u, 1u},                /* a small tensor is one copy */
		{kChunk - 1u, 1u},
		{kChunk, 1u},             /* exactly one full chunk */
		{kChunk + 1u, 2u},        /* one byte more: a second, one-byte chunk */
		{kBigPlane, 2u},
	};
	int copies_before_upload = -1;
	for (const Case &c : cases) {
		reset_state();
		get_state()->copy_skip_h2d_data = 1;
		BigUploadState u;
		u.host  = host.get();
		u.bytes = c.bytes;
		HipQuantOps ops = big_upload_ops();
		{
			auto be = create_hip_backend(mock_lib_path, hsaco_path, &ops, &u);
			CHECK(be != nullptr);
			CHECK_EQ(u.rc, 0);
			CHECK(u.dev != nullptr);
			CHECK_EQ(u.mallocs, 1); /* one device allocation holds the whole plane */
			CHECK_EQ(u.log_last - u.log_first, static_cast<int>(c.chunks));
			CHECK_EQ(u.syncs, static_cast<int>(c.chunks)); /* every chunk is synchronized before the next */
			size_t copied = 0u;
			for (size_t k = 0u; k < c.chunks; k++) {
				const mock_hip_copy_record &r = get_state()->copy_log[u.log_first + static_cast<int>(k)];
				const size_t want = std::min(kChunk, c.bytes - k * kChunk);
				CHECK_EQ(r.kind, MOCK_HIP_COPY_H2D);
				CHECK(r.dst == static_cast<uint8_t *>(u.dev) + k * kChunk); /* consecutive destination offsets */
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
		st->fail_memcpy_after  = copies_before_upload + fail_chunk;
		BigUploadState u;
		u.host  = host.get();
		u.bytes = kBigPlane;
		HipQuantOps ops = big_upload_ops();
		CHECK(create_hip_backend(mock_lib_path, hsaco_path, &ops, &u) == nullptr);
		CHECK_EQ(u.rc, -EIO);
		CHECK(u.dev == nullptr);
		CHECK_EQ(u.mallocs, 1);
		CHECK_EQ(u.live_after, u.live_before); /* the failed plane is freed on return, not at backend teardown */
		CHECK_EQ(u.log_last - u.log_first, fail_chunk); /* the chunks before the failing one went through */
		CHECK_EQ(st->active_allocs, 0);
		CHECK_EQ(st->free_while_async_pending, 0);
		CHECK_EQ(st->pending_async_ops, 0);
	}
	std::printf("  [PASS] HipBackend weight planes upload in <= 128 MiB synchronized chunks\n");
}

void test_hip_head_screen(const std::string &mock_lib_path,
			  const std::string &hsaco_path,
			  mock_hip_state *(*get_state)(),
			  void (*reset_state)())
{
	/* 1. Registry supports_matmul_blocks & launch_matmul_blocks validation/dispatch */
	{
		struct MockLoader { std::vector<std::string> names; } loader;
		auto mock_get_fn = [](void *ctx, const char *name, hipFunction_t &out) -> int {
			auto *l = static_cast<MockLoader *>(ctx);
			l->names.emplace_back(name);
			out = reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(l->names.size()));
			return 0;
		};
		HipQuantRegistry reg;
		CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
		CHECK(reg.supports_matmul_blocks(WeightFormat::GgmlBlock));
		CHECK(reg.supports_matmul_blocks(WeightFormat::MlxAffine));
		CHECK(reg.supports_matmul_blocks(WeightFormat::Fp8Block2D));
		CHECK(reg.supports_matmul_blocks(WeightFormat::Fp4));
		CHECK(!reg.supports_matmul_blocks(WeightFormat::Exl3));
		CHECK(!reg.supports_matmul_blocks(WeightFormat::Fitq));
		CHECK(!reg.supports_matmul_blocks(WeightFormat::AwqGptq));

		struct Cap {
			struct Rec { hipFunction_t fn; unsigned int gx, gy, bx; } last{};
			int count = 0;
		} cap;
		HipQuantLaunchCtx lc{};
		lc.ctx       = &cap;
		lc.dummy_buf = reinterpret_cast<void *>(0xD000u);
		lc.launch_kernel = [](void *ctx, hipFunction_t fn,
				      unsigned int gx, unsigned int gy, unsigned int /*gz*/,
				      unsigned int bx, unsigned int /*by*/, unsigned int /*bz*/,
				      unsigned int /*shmem*/, void ** /*params*/) -> int {
			auto *c = static_cast<Cap *>(ctx);
			c->last = Cap::Rec{fn, gx, gy, bx};
			c->count++;
			return 0;
		};

		HipWeight gw{};
		gw.format       = WeightFormat::GgmlBlock;
		gw.type         = GgmlType::F16;
		gw.n_planes     = 1u;
		gw.K            = 128u;
		gw.R            = 512u;
		gw.bufs[0]      = reinterpret_cast<void *>(0x10000u);
		gw.row_bytes[0] = 256u;
		gw.plane_layouts[0] = PlaneLayout::RowMajor;
		gw.plane_dtypes[0]  = PlaneDtype::F16;

		void *x_p   = reinterpret_cast<void *>(0x20000u);
		void *y_p   = reinterpret_cast<void *>(0x30000u);
		void *flg_p = reinterpret_cast<void *>(0x40000u);
		void *ids_p = reinterpret_cast<void *>(0x50000u);
		void *cnt_p = reinterpret_cast<void *>(0x60000u);
		CHECK(reg.launch_matmul_blocks(lc, x_p, 2u, gw, y_p, 2048u, 4u, flg_p, ids_p, cnt_p, 16u, true) == 0);
		CHECK(cap.count == 1);
		CHECK(cap.last.gx == 16u * 32u);
		CHECK(cap.last.gy == 2u);
		CHECK(cap.last.bx == 128u);

		CHECK(reg.launch_matmul_blocks(lc, x_p, 3u, gw, y_p, 512u, 4u, flg_p, ids_p, cnt_p, 16u, false) == 0);
		CHECK(cap.count == 2);
		CHECK(cap.last.gx == 4u * 32u);
		CHECK(cap.last.gy == 3u);
		CHECK(cap.last.bx == 128u);

		CHECK(reg.launch_matmul_blocks(lc, x_p, 1u, gw, y_p, 512u, 4u, flg_p, nullptr, cnt_p, 16u, true) == -EINVAL);
		CHECK(reg.launch_matmul_blocks(lc, x_p, 1u, gw, y_p, 512u, 4u, nullptr, ids_p, cnt_p, 16u, false) == -EINVAL);

		HipWeight exl = gw;
		exl.format = WeightFormat::Exl3;
		CHECK(reg.launch_matmul_blocks(lc, x_p, 1u, exl, y_p, 512u, 4u, flg_p, ids_p, cnt_p, 16u, false) == -ENOTSUP);
	}

	/* 2. Small-vocab model skips HeadScreen and returns -ENOTSUP */
	{
		reset_state();
		get_state()->total_vram_bytes = 512ULL << 20;
		TempFile small_tf;
		write_minimal_qwen3_gguf(small_tf, 16u, GgmlType::F16, 128u, 256u, GgmlType::F16, 16u);
		GgufFile small_gguf;
		ModelConfig small_cfg;
		CHECK(small_gguf.open(small_tf.path) == 0);
		CHECK(small_gguf.parse_model_config(small_cfg) == 0);

		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_head_screen_mode(HeadScreenMode::Auto);
		CHECK(hip->load_model(small_gguf, small_cfg, 0u, small_cfg.n_layers, true, true) == 0);
		hip->prepare_head_screen(0u);
		CHECK(hip->alloc_state(8u) == 0);
		int32_t tok = 1;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, small_cfg.n_layers, 0u, 1u) == 0);
		CompactLogitRow row{};
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 1u, &row) == -ENOTSUP);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 3. Large-vocab (V=65536, K=128) uploads index, runs 2-stage kernels & copies only CompactLogitRow */
	TempFile big_tf;
	write_minimal_qwen3_gguf(big_tf, 64u, GgmlType::F16, 128u, 256u, GgmlType::F16, 65536u);
	GgufFile big_gguf;
	ModelConfig big_cfg;
	CHECK(big_gguf.open(big_tf.path) == 0);
	CHECK(big_gguf.parse_model_config(big_cfg) == 0);
	CHECK(big_cfg.vocab_size == 65536u);

	{
		reset_state();
		mock_hip_state *st = get_state();
		st->total_vram_bytes   = 512ULL << 20;
		st->copy_skip_h2d_data = 1;
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_head_screen_mode(HeadScreenMode::Auto);
		CHECK(hip->load_model(big_gguf, big_cfg, 0u, big_cfg.n_layers, true, true) == 0);
		/* load_model only stages the index; nothing is uploaded until the engine calls prepare_head_screen. */
		const int h2d_after_load = st->h2d_memcpy_count;
		hip->prepare_head_screen(0u);
		/* 6 uploaded HeadScreen device buffers (codes4, scales4, enorm4, codes2, scales2, enorm6). */
		CHECK(st->h2d_memcpy_count >= h2d_after_load + 6);
		/* A second call is a no-op: the staged index is consumed once. */
		const int h2d_after_build = st->h2d_memcpy_count;
		hip->prepare_head_screen(0u);
		CHECK(st->h2d_memcpy_count == h2d_after_build);
		CHECK(hip->alloc_state(8u) == 0);

		int32_t tok = 3;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, big_cfg.n_layers, 0u, 1u) == 0);
		st->launch_log_count = 0;
		st->copy_log_count   = 0;
		CompactLogitRow row{};
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 1u, &row) == 0);

		/* Assert exact 2-stage kernel pipeline: rmsnorm -> 4b -> mark_topk -> matmul_blocks(ids)
		 * -> refine_2b -> matmul_blocks(flags) -> gather_topk. */
		CHECK(st->launch_log_count == 7);
		CHECK(std::string(st->launch_log[0].name) == "rmsnorm");
		CHECK(std::string(st->launch_log[1].name) == "head_screen_4b");
		CHECK(st->launch_log[1].gx == 512u);
		CHECK(st->launch_log[1].gy == 1u);
		CHECK(st->launch_log[1].bx == 128u);
		CHECK(std::string(st->launch_log[2].name) == "head_screen_mark_topk");
		CHECK(st->launch_log[2].gx == 1u);
		CHECK(st->launch_log[2].bx == 256u);
		CHECK(std::string(st->launch_log[3].name) == "matmul_ggml_blocks");
		CHECK(st->launch_log[3].gx == 16u * 32u);
		CHECK(st->launch_log[3].gy == 1u);
		CHECK(st->launch_log[3].bx == 128u);
		CHECK(std::string(st->launch_log[4].name) == "head_screen_refine_2b");
		CHECK(st->launch_log[4].gx == 512u);
		CHECK(st->launch_log[4].gy == 1u);
		CHECK(std::string(st->launch_log[5].name) == "matmul_ggml_blocks");
		CHECK(st->launch_log[5].gx == 512u * 32u);
		CHECK(st->launch_log[5].gy == 1u);
		CHECK(std::string(st->launch_log[6].name) == "head_screen_gather_topk");
		CHECK(st->launch_log[6].gx == 1u);
		CHECK(st->launch_log[6].bx == 256u);

		/* Assert ONLY 1 D2H copy of sizeof(CompactLogitRow) bytes occurred (not 65536*4). */
		int d2h_cnt = 0;
		size_t d2h_bytes = 0u;
		for (int c = 0; c < st->copy_log_count; c++) {
			if (st->copy_log[c].kind == MOCK_HIP_COPY_D2H) {
				d2h_cnt++;
				d2h_bytes += st->copy_log[c].bytes;
			}
		}
		CHECK(d2h_cnt == 1);
		CHECK(d2h_bytes == sizeof(CompactLogitRow));

		/* Multi-token verify path (n_tokens=2, last_token_only=false, top_k=40). */
		int32_t toks2[2] = {4, 5};
		CHECK(hip->embed_tokens(toks2, 2u) == 0);
		CHECK(hip->run_layer_range(0u, big_cfg.n_layers, 1u, 2u) == 0);
		st->launch_log_count = 0;
		st->copy_log_count   = 0;
		CompactLogitRow rows2[2]{};
		CHECK(hip->final_norm_and_lm_head_topk(2u, false, 40u, rows2) == 0);
		CHECK(st->launch_log_count == 7);
		CHECK(st->launch_log[1].gy == 2u);
		CHECK(st->launch_log[2].gx == 2u);
		CHECK(st->launch_log[6].gx == 2u);
		d2h_cnt   = 0;
		d2h_bytes = 0u;
		for (int c = 0; c < st->copy_log_count; c++) {
			if (st->copy_log[c].kind == MOCK_HIP_COPY_D2H) {
				d2h_cnt++;
				d2h_bytes += st->copy_log[c].bytes;
			}
		}
		CHECK(d2h_cnt == 1);
		CHECK(d2h_bytes == 2u * sizeof(CompactLogitRow));

		/* Invalid top_k & runtime disable fallbacks. */
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 0u, &row) == -ENOTSUP);
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, kCompactLogitMaxK + 1u, &row) == -ENOTSUP);
		hip->set_head_screen_mode(HeadScreenMode::Off);
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 1u, &row) == -ENOTSUP);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 3b. A failing HeadScreen launch disables the index and reports -ENOTSUP so the dense head runs instead */
	{
		reset_state();
		mock_hip_state *st = get_state();
		st->total_vram_bytes   = 512ULL << 20;
		st->copy_skip_h2d_data = 1;
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_head_screen_mode(HeadScreenMode::Auto);
		CHECK(hip->load_model(big_gguf, big_cfg, 0u, big_cfg.n_layers, true, true) == 0);
		hip->prepare_head_screen(0u);
		CHECK(hip->alloc_state(8u) == 0);
		int32_t tok = 3;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, big_cfg.n_layers, 0u, 1u) == 0);
		st->fail_launch_after = 2; /* rmsnorm and head_screen_4b launch, head_screen_mark_topk fails */
		CompactLogitRow row{};
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 1u, &row) == -ENOTSUP);
		st->fail_launch_after = -1;
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 1u, &row) == -ENOTSUP); /* stays disabled */
		std::vector<float> full_logits(big_cfg.vocab_size, 0.0f);
		CHECK(hip->final_norm_and_lm_head(1u, true, full_logits.data()) == 0);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 4. Disabled before load_model skips upload and falls back cleanly */
	{
		reset_state();
		mock_hip_state *st = get_state();
		st->total_vram_bytes   = 512ULL << 20;
		st->copy_skip_h2d_data = 1;
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_head_screen_mode(HeadScreenMode::Off);
		CHECK(hip->load_model(big_gguf, big_cfg, 0u, big_cfg.n_layers, true, true) == 0);
		hip->prepare_head_screen(0u);
		CHECK(hip->alloc_state(8u) == 0);
		int32_t tok = 1;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, big_cfg.n_layers, 0u, 1u) == 0);
		CompactLogitRow row{};
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 1u, &row) == -ENOTSUP);
		std::vector<float> full_logits(big_cfg.vocab_size, 0.0f);
		CHECK(hip->final_norm_and_lm_head(1u, true, full_logits.data()) == 0);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 5. Insufficient VRAM headroom skips HeadScreen without failing load_model */
	{
		reset_state();
		mock_hip_state *st = get_state();
		st->total_vram_bytes   = 8ULL << 20; /* < est (~6.75 MiB) + reserve (2 MiB) */
		st->copy_skip_h2d_data = 1;
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		hip->set_head_screen_mode(HeadScreenMode::On);
		CHECK(hip->load_model(big_gguf, big_cfg, 0u, big_cfg.n_layers, true, true) == 0);
		hip->prepare_head_screen(0u);
		CHECK(hip->alloc_state(8u) == 0);
		int32_t tok = 1;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, big_cfg.n_layers, 0u, 1u) == 0);
		CompactLogitRow row{};
		CHECK(hip->final_norm_and_lm_head_topk(1u, true, 1u, &row) == -ENOTSUP);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 5b. HeadScreenMode::On builds and uses the index below the 64k auto threshold; Auto skips it */
	{
		TempFile small_tf;
		write_minimal_qwen3_gguf(small_tf, 16u, GgmlType::F16, 128u, 256u, GgmlType::F16, 16u);
		GgufFile small_gguf;
		ModelConfig small_cfg;
		CHECK(small_gguf.open(small_tf.path) == 0);
		CHECK(small_gguf.parse_model_config(small_cfg) == 0);

		int h2d_by_mode[3] = {0, 0, 0};
		const HeadScreenMode modes[3] = {HeadScreenMode::Auto, HeadScreenMode::Off, HeadScreenMode::On};
		for (int mi = 0; mi < 3; mi++) {
			reset_state();
			mock_hip_state *st = get_state();
			st->total_vram_bytes   = 512ULL << 20;
			st->copy_skip_h2d_data = 1;
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			hip->set_head_screen_mode(modes[mi]);
			CHECK(hip->load_model(small_gguf, small_cfg, 0u, small_cfg.n_layers, true, true) == 0);
			hip->prepare_head_screen(0u);
			h2d_by_mode[mi] = st->h2d_memcpy_count;
			CHECK(hip->alloc_state(8u) == 0);
			int32_t tok = 1;
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range(0u, small_cfg.n_layers, 0u, 1u) == 0);
			CompactLogitRow row{};
			const int       rc = hip->final_norm_and_lm_head_topk(1u, true, 1u, &row);
			if (modes[mi] == HeadScreenMode::On)
				CHECK(rc == 0);
			else
				CHECK(rc == -ENOTSUP);
		}
		CHECK(h2d_by_mode[0] == h2d_by_mode[1]);        /* Auto == Off below 64k: no HeadScreen upload */
		CHECK(h2d_by_mode[2] >= h2d_by_mode[1] + 6);    /* On uploads the six HeadScreen buffers */
	}
	CHECK(get_state()->active_allocs == 0);

	/* 5c. An MTP-only drafter backend (no trunk layers) never uploads a HeadScreen index, even with mode On */
	{
		MlaGgufSpec mtp_spec;
		mtp_spec.mtp = true;
		mtp_spec.D   = 128u; /* HeadScreen needs d_model % 128 == 0 */
		TempFile mtp_tf;
		write_minimal_deepseek2_gguf(mtp_tf, mtp_spec);
		GgufFile    mtp_gguf;
		ModelConfig mtp_cfg;
		CHECK(mtp_gguf.open(mtp_tf.path) == 0);
		CHECK(mtp_gguf.parse_model_config(mtp_cfg) == 0);
		CHECK(mtp_cfg.d_model == 128u);

		auto h2d_count = [&](HeadScreenMode mode, uint32_t layer_end, int &out) -> bool {
			reset_state();
			mock_hip_state *st = get_state();
			st->total_vram_bytes   = 512ULL << 20;
			st->copy_skip_h2d_data = 1;
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			if (!hip)
				return false;
			hip->set_head_screen_mode(mode);
			ExpertSlice sl{};
			sl.load_mtp = true;
			if (hip->load_model(mtp_gguf, mtp_cfg, 0u, layer_end, true, true, sl) != 0)
				return false;
			hip->prepare_head_screen(0u);
			out = st->h2d_memcpy_count;
			return true;
		};
		int trunk_on = 0, trunk_off = 0, mtp_on = 0, mtp_off = 0;
		CHECK(h2d_count(HeadScreenMode::On, mtp_cfg.n_layers, trunk_on));
		CHECK(h2d_count(HeadScreenMode::Off, mtp_cfg.n_layers, trunk_off));
		CHECK(h2d_count(HeadScreenMode::On, 0u, mtp_on));
		CHECK(h2d_count(HeadScreenMode::Off, 0u, mtp_off));
		CHECK(trunk_on >= trunk_off + 6); /* control: the trunk backend does upload the index */
		CHECK(mtp_on == mtp_off);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 6. CLI flag parsing for --head-screen auto|on|off */
	{
		EngineOptions opts;
		CHECK(opts.head_screen == HeadScreenMode::Auto);
		cli::EngineCliState cli_st;
		const char *argv_on[]   = {"prog", "--head-screen", "on"};
		const char *argv_off[]  = {"prog", "--head-screen", "off"};
		const char *argv_auto[] = {"prog", "--head-screen", "auto"};
		const char *argv_bad[]  = {"prog", "--head-screen", "bogus"};
		int idx = 1;
		CHECK(cli::try_parse_engine_flag(3, const_cast<char **>(argv_on), idx, opts, cli_st) == 1);
		CHECK(opts.head_screen == HeadScreenMode::On);
		idx = 1;
		CHECK(cli::try_parse_engine_flag(3, const_cast<char **>(argv_off), idx, opts, cli_st) == 1);
		CHECK(opts.head_screen == HeadScreenMode::Off);
		idx = 1;
		CHECK(cli::try_parse_engine_flag(3, const_cast<char **>(argv_auto), idx, opts, cli_st) == 1);
		CHECK(opts.head_screen == HeadScreenMode::Auto);
		idx = 1;
		CHECK(cli::try_parse_engine_flag(3, const_cast<char **>(argv_bad), idx, opts, cli_st) == -1);
	}
}

/* Variations of the synthetic DFlash2DraftModel checkpoint written below. */
struct Dflash2CkptSpec {
	std::string prefix    = "model."; /* of the backbone tensors; "" = the bare names of the published checkpoint */
	bool        is_causal = false;    /* top-level "is_causal" of config.json */
	bool        sidecar   = false;    /* no embed_tokens, lm_head or candidate_selector: the target's embedding and head draft */
	std::string omit;                 /* one tensor (by its full name) left out of the file */
};

/*
 * Synthetic DFlash2DraftModel checkpoint in the layout of RadixArk/Qwen4-35B-A3B-Dflash2: 2 layers, hidden 32, block 8,
 * sliding window 8, a linear two-sided DFlashGroupedConv around every attention and MLP (attention_conv / mlp_conv:
 * base_kernel [2, taps, H] + kernel_projection [2 * taps * groups, H], BF16), a rank-16 candidate_selector and mask token
 * 15, cut for a target of residual width `target_d` and vocabulary `vocab` (>= 16) that taps `layer_ids` (`n_taps` of them).
 */
void write_dflash2_checkpoint(const fs::path &dir,
			      uint32_t target_d,
			      uint32_t vocab,
			      const std::string &layer_ids,
			      uint32_t n_taps,
			      const Dflash2CkptSpec &spec = Dflash2CkptSpec{})
{
	const uint32_t H = 32u, I = 64u, L = 2u, n_heads = 4u, n_kv = 2u, hd = 8u;
	const uint32_t conv_k = 2u, conv_g = 8u, sel_r = 16u, sel_k = 4u, B = 8u, sw = 8u;
	const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd, cg = H / conv_g;
	write_mlx_text(dir / "config.json",
		       "{\n"
		       "  \"architectures\": [\"DFlash2DraftModel\"],\n"
		       "  \"model_type\": \"dflash2\",\n" +
		       std::string(spec.is_causal ? "  \"is_causal\": true,\n" : "") +
		       (spec.sidecar ? std::string() : "  \"vocab_size\": " + std::to_string(vocab) + ",\n") +
		       "  \"hidden_size\": " + std::to_string(H) + ",\n"
		       "  \"intermediate_size\": " + std::to_string(I) + ",\n"
		       "  \"num_hidden_layers\": " + std::to_string(L) + ",\n"
		       "  \"num_attention_heads\": " + std::to_string(n_heads) + ",\n"
		       "  \"num_key_value_heads\": " + std::to_string(n_kv) + ",\n"
		       "  \"head_dim\": " + std::to_string(hd) + ",\n"
		       "  \"sliding_window\": " + std::to_string(sw) + ",\n"
		       "  \"block_size\": " + std::to_string(B) + ",\n"
		       "  \"rms_norm_eps\": 1e-6,\n"
		       "  \"rope_theta\": 10000.0,\n"
		       "  \"dflash_config\": {\n"
		       "    \"target_layer_ids\": " + layer_ids + ",\n"
		       "    \"target_hidden_size\": " + std::to_string(target_d) + ",\n"
		       "    \"mask_token_id\": 15,\n"
		       "    \"conv_kernel_size\": " + std::to_string(conv_k) + ",\n"
		       "    \"conv_group_size\": " + std::to_string(conv_g) + ",\n"
		       "    \"selector_rank\": " + std::to_string(sel_r) + ",\n"
		       "    \"selector_top_k\": " + std::to_string(sel_k) + "\n"
		       "  }\n"
		       "}\n");

	auto det = [](size_t n, uint32_t seed, float scale) {
		std::vector<float> out(n);
		uint64_t s = 0x9E3779B97F4A7C15ull ^ seed;
		for (size_t i = 0u; i < n; i++) {
			s = s * 6364136223846793005ull + 1442695040888963407ull;
			out[i] = static_cast<float>(static_cast<int32_t>((s >> 40) & 0xFFu) - 128) * (scale / 128.0f);
		}
		return out;
	};
	std::vector<MlxSfTensor> ts;
	/* `bare` names a tensor the published checkpoint stores without the "model." prefix (lm_head, candidate_selector). */
	auto add = [&](const std::string &stem, std::vector<uint64_t> shape, const std::vector<float> &v,
		       const std::string &dtype = "F32", bool bare = false) {
		const std::string name = (bare ? std::string() : spec.prefix) + stem;
		if (name != spec.omit)
			add_mlx_float_tensor(ts, name, shape, v, dtype);
	};
	add("fc.weight", {H, static_cast<uint64_t>(n_taps) * target_d},
	    det(static_cast<size_t>(H) * n_taps * target_d, 1u, 0.2f), "BF16");
	add("hidden_norm.weight", {H}, std::vector<float>(H, 1.0f));
	add("norm.weight", {H}, std::vector<float>(H, 1.0f));
	if (!spec.sidecar) {
		add("embed_tokens.weight", {vocab, H}, det(static_cast<size_t>(vocab) * H, 2u, 0.4f));
		add("lm_head.weight", {vocab, H}, det(static_cast<size_t>(vocab) * H, 3u, 0.3f), "F32", true);
	}
	for (uint32_t l = 0u; l < L; l++) {
		const std::string pfx  = "layers." + std::to_string(l) + ".";
		const uint32_t    base = 100u * (l + 1u);
		add(pfx + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
		add(pfx + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
		add(pfx + "self_attn.q_proj.weight", {q_dim, H}, det(static_cast<size_t>(q_dim) * H, base + 1u, 0.2f));
		add(pfx + "self_attn.k_proj.weight", {kv_dim, H}, det(static_cast<size_t>(kv_dim) * H, base + 2u, 0.2f));
		add(pfx + "self_attn.v_proj.weight", {kv_dim, H}, det(static_cast<size_t>(kv_dim) * H, base + 3u, 0.2f));
		add(pfx + "self_attn.o_proj.weight", {H, q_dim}, det(static_cast<size_t>(H) * q_dim, base + 4u, 0.2f));
		add(pfx + "self_attn.q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		add(pfx + "self_attn.k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		add(pfx + "mlp.gate_proj.weight", {I, H}, det(static_cast<size_t>(I) * H, base + 6u, 0.2f));
		add(pfx + "mlp.up_proj.weight", {I, H}, det(static_cast<size_t>(I) * H, base + 7u, 0.2f));
		add(pfx + "mlp.down_proj.weight", {H, I}, det(static_cast<size_t>(H) * I, base + 8u, 0.2f));
		for (const char *conv : {"attention_conv", "mlp_conv"}) {
			const bool         attn = (conv[0] == 'a');
			std::vector<float> base_kernel =
				det(static_cast<size_t>(2u) * conv_k * H, base + (attn ? 10u : 11u), 0.2f);
			for (uint32_t side = 0u; side < 2u; side++) {
				for (uint32_t c = 0u; c < H; c++)
					base_kernel[(static_cast<size_t>(side) * conv_k) * H + c] += 1.0f; /* identity at tap 0 */
			}
			add(pfx + conv + ".base_kernel", {2u, conv_k, H}, base_kernel, "BF16");
			add(pfx + conv + ".kernel_projection.weight", {static_cast<uint64_t>(2u) * conv_k * cg, H},
			    det(static_cast<size_t>(2u) * conv_k * cg * H, base + (attn ? 5u : 9u), 0.2f), "BF16");
		}
	}
	if (!spec.sidecar) {
		add("candidate_selector.hidden_projection.weight", {sel_r, H},
		    det(static_cast<size_t>(sel_r) * H, 501u, 0.2f), "BF16", true);
		add("candidate_selector.predecessor_codebook", {vocab, sel_r},
		    det(static_cast<size_t>(vocab) * sel_r, 502u, 0.3f), "BF16", true);
		add("candidate_selector.successor_codebook", {vocab, sel_r},
		    det(static_cast<size_t>(vocab) * sel_r, 503u, 0.3f), "BF16", true);
	}
	write_mlx_safetensors(dir / "model.safetensors", ts);
}

/* Parameter lists of the seven DFlash2 kernels, in order: p pointer, u uint32_t, i int32_t, f float. */
struct Dflash2KernelSig {
	const char *name;
	const char *sig;
};
const Dflash2KernelSig kDflash2Sigs[] = {
	/* hidden, taps, n_tokens, d_model, row_stride, col_offset */
	{"dflash2_capture_tap", "ppuuuu"},
	/* x, norm_w, n_heads, head_dim, eps, pos0, rope_theta */
	{"dflash2_head_norm_rope", "ppuufuf"},
	/* k_src, v_src, ring_k, ring_v, n_rows, kv_dim, first_pos, kv_cap */
	{"dflash2_ring_store", "ppppuuuu"},
	/* src, coeffs, base, out, hidden, group_size, taps, side */
	{"dflash2_causal_conv", "ppppuuuu"},
	/* q, k_blk, v_blk, ring_k, ring_v, out, block_rows, n_head, n_kv, head_dim, win_start, win_len, kv_cap, sliding_window, is_causal */
	{"dflash2_sw_gqa_attn", "ppppppuuuuuuuuu"},
	/* logits, topk_ids, topk_unary, out_tokens, V, K */
	{"dflash2_selector_topk", "ppppuu"},
	/* topk_ids, topk_unary, proj_h, pred_cb, succ_cb, out_tokens, anchor_token, n_draft, K, R */
	{"dflash2_selector_greedy", "ppppppiuuu"},
};

/* Registers all seven signatures: every DFlash2 launch of the mock log then decodes its arguments. */
bool register_dflash2_signatures(int (*set_sig)(const char *, const char *))
{
	for (const Dflash2KernelSig &k : kDflash2Sigs) {
		if (set_sig(k.name, k.sig) != 0)
			return false;
	}
	return true;
}

/* True when the log holds DFlash2 launches and every one of them decoded through its registered signature. */
bool dflash2_launches_decode(const mock_hip_state *st)
{
	int seen = 0;
	for (int i = 0; i < st->launch_log_count; i++) {
		const mock_hip_launch_record &r = st->launch_log[i];
		if (std::strncmp(r.name, "dflash2_", 8u) != 0)
			continue;
		int want = -1;
		for (const Dflash2KernelSig &k : kDflash2Sigs) {
			if (std::strcmp(k.name, r.name) == 0)
				want = static_cast<int>(std::strlen(k.sig));
		}
		if (want < 0 || r.n_args != want)
			return false;
		seen++;
	}
	return seen > 0;
}

/* Launch records of one kernel, in launch order. */
std::vector<mock_hip_launch_record> launches_of(const mock_hip_state *st, const char *name)
{
	std::vector<mock_hip_launch_record> out;
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0)
			out.push_back(st->launch_log[i]);
	}
	return out;
}

/* Index of the first launch named `name` in the log, -1 when there is none. */
int first_launch(const mock_hip_state *st, const char *name)
{
	for (int i = 0; i < st->launch_log_count; i++) {
		if (std::strcmp(st->launch_log[i].name, name) == 0)
			return i;
	}
	return -1;
}

/* Requested size of the newest device allocation at `ptr` (a pointer launch argument), 0 when the log has none. */
size_t alloc_bytes_of(const mock_hip_state *st, unsigned long long ptr)
{
	for (int i = st->alloc_log_count - 1; i >= 0; i--) {
		if (reinterpret_cast<uintptr_t>(st->alloc_log[i].ptr) == static_cast<uintptr_t>(ptr))
			return st->alloc_log[i].bytes;
	}
	return 0u;
}

/* The bit pattern the mock records for a float launch argument. */
unsigned long long f32_arg_bits(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, sizeof(u));
	return u;
}

/*
 * HipBackend DFlash2 drafter: checkpoints that do not fit the target (or ship half a conv or selector) are refused before any
 * device allocation, a drafter that runs out of device memory part-way through the upload rolls every buffer back (and a
 * failed reload keeps the loaded drafter), tap capture launches one capture kernel per tap layer into the right column block
 * of a slot-0 forward that spans all of them, commit ingests the staged rows without leaving the device (fc over the raw
 * residual taps through the FP32 kernel), the draft pass launches the seven DFlash2 kernels with the arguments they expect
 * (the two sides of the linear conv, the block mask, the anchor-seeded greedy walk) and only the (B - 1) int32 draft token
 * IDs come back to the host.
 */
void test_hip_dflash2(const std::string &mock_lib_path,
		      const std::string &hsaco_path,
		      mock_hip_state *(*get_state)(),
		      void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	auto set_sig = reinterpret_cast<int (*)(const char *, const char *)>(dlsym(mock, "mock_hip_set_signature"));
	CHECK(set_sig != nullptr);
	CHECK(register_dflash2_signatures(set_sig));

	TempFile tf;
	write_minimal_qwen3_gguf(tf, 16u, GgmlType::F32, 32u, 64u, GgmlType::F32, 16u);
	GgufFile    gguf;
	ModelConfig cfg;
	CHECK(gguf.open(tf.path) == 0);
	CHECK(gguf.parse_model_config(cfg) == 0);
	CHECK_EQ(cfg.n_layers, 2);
	CHECK_EQ(cfg.d_model, 32);
	CHECK_EQ(cfg.vocab_size, 16);

	Dflash2CkptSpec published, causal_spec, half_conv_spec, half_selector_spec;
	published.prefix        = "";
	causal_spec.is_causal   = true;
	half_conv_spec.omit     = "model.layers.1.mlp_conv.base_kernel";
	half_selector_spec.omit = "candidate_selector.successor_codebook";

	Dflash2CkptSpec sidecar_spec;
	sidecar_spec.sidecar = true;
	TempDir ckpt("d2_ok"), causal("d2_causal"), sidecar("d2_sidecar"), wide("d2_wide"),
		bad_layer("d2_layer"), big_vocab("d2_vocab"), half_conv("d2_half_conv"),
		half_selector("d2_half_sel");
	write_dflash2_checkpoint(ckpt.path, 32u, 16u, "[0, 1]", 2u, published);
	write_dflash2_checkpoint(causal.path, 32u, 16u, "[0, 1]", 2u, causal_spec);
	write_dflash2_checkpoint(sidecar.path, 32u, 16u, "[0, 1]", 2u, sidecar_spec);
	write_dflash2_checkpoint(wide.path, 24u, 16u, "[0, 1]", 2u);
	write_dflash2_checkpoint(bad_layer.path, 32u, 16u, "[0, 5]", 2u);
	write_dflash2_checkpoint(big_vocab.path, 32u, 32u, "[0, 1]", 2u);
	write_dflash2_checkpoint(half_conv.path, 32u, 16u, "[0, 1]", 2u, half_conv_spec);
	write_dflash2_checkpoint(half_selector.path, 32u, 16u, "[0, 1]", 2u, half_selector_spec);

	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(32u) == 0);
		mock_hip_state *st = get_state();

		SidecarDrafterHost *host = hip->sidecar_drafter_host();
		CHECK(host != nullptr);
		std::string err;
		SidecarDraftResult res;
		CHECK_EQ(host->block_size(), 0);
		CHECK(host->propose(1, 0u, 3u, res, false, &err) == -ENOTSUP);

		/* A checkpoint that does not fit the target, or ships half a conv or selector, is refused before any device allocation. */
		const int base_allocs  = st->active_allocs;
		const int base_mallocs = st->malloc_count;
		CHECK(host->load(SidecarDrafterKind::DFlash2, wide.path.string(), &err) ==
		              -EINVAL &&
		      err.find("target_hidden_size") != std::string::npos);
		CHECK(host->load(SidecarDrafterKind::DFlash2, bad_layer.path.string(), &err) ==
		              -EINVAL &&
		      err.find("layer") != std::string::npos);
		CHECK(host->load(SidecarDrafterKind::DFlash2, big_vocab.path.string(), &err) ==
		              -EINVAL &&
		      err.find("vocab_size") != std::string::npos);
		CHECK(host->load(SidecarDrafterKind::DFlash2, half_conv.path.string(), &err) ==
		              -EINVAL &&
		      err.find("conv") != std::string::npos);
		CHECK(host->load(SidecarDrafterKind::DFlash2, half_selector.path.string(), &err) ==
		              -EINVAL &&
		      err.find("selector") != std::string::npos);
		CHECK(host->load(SidecarDrafterKind::DFlash2, "/nonexistent/dflash2", &err) != 0);
		CHECK_EQ(st->malloc_count, base_mallocs);
		CHECK_EQ(host->block_size(), 0);

		/* Device memory runs out after n successful allocations: every n rolls back to the pre-load state. */
		int ok_after = -1;
		for (int n = 0; n < 2048; n++) {
			st->fail_malloc_after = n;
			const int rc =
				host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err);
			st->fail_malloc_after = -1;
			if (rc == 0) {
				ok_after = n;
				break;
			}
			CHECK_EQ(rc, -ENOMEM);
			CHECK_EQ(st->active_allocs, base_allocs);
			CHECK_EQ(host->block_size(), 0);
		}
		CHECK(ok_after > 40); /* weights, rings and scratch of both layers, convs, selector, embedding and head */
		CHECK_EQ(host->block_size(), 8);
		const int with_drafter = st->active_allocs;
		CHECK(with_drafter > base_allocs);

		/* Reloading replaces the drafter; a reload that runs out of memory keeps the loaded one. */
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) == 0);
		CHECK_EQ(st->active_allocs, with_drafter);
		st->fail_malloc_after = 3;
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) == -ENOMEM);
		st->fail_malloc_after = -1;
		CHECK_EQ(st->active_allocs, with_drafter);
		CHECK_EQ(host->block_size(), 8);

		CHECK(hip->set_hidden_tap_layers({0u, 7u}) == -EINVAL);
		CHECK(hip->set_hidden_tap_layers({1u, 1u}) == -EINVAL);
		CHECK(hip->set_hidden_tap_layers({0u}) == -EINVAL);
		CHECK(hip->set_hidden_tap_layers({0u, 1u}) == 0);

		auto count_launches = [&](const char *name) {
			int n = 0;
			for (int i = 0; i < st->launch_log_count; i++) {
				if (std::strcmp(st->launch_log[i].name, name) == 0)
					n++;
			}
			return n;
		};

		/* A slot-0 forward over both tap layers: one capture kernel per tap into its own column block. */
		const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6};
		st->launch_log_count = 0;
		st->alloc_log_count  = 0;
		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK(hip->sync() == 0);
		int taps = 0;
		for (int i = 0; i < st->launch_log_count; i++) {
			const mock_hip_launch_record &r = st->launch_log[i];
			if (std::strcmp(r.name, "dflash2_capture_tap") != 0)
				continue;
			CHECK_EQ(r.n_args, 6);
			CHECK(r.args[0] != 0u && r.args[1] != 0u && r.args[0] != r.args[1]);
			CHECK_EQ(r.args[2], 6);              /* rows */
			CHECK_EQ(r.args[3], 32);             /* d_model */
			CHECK_EQ(r.args[4], 64);             /* row stride: n_taps * d_model */
			CHECK_EQ(r.args[5], taps * 32);      /* column block of tap k */
			CHECK_EQ(alloc_bytes_of(st, r.args[1]), 6 * 2 * 32 * 4); /* staging: [rows, n_taps * d_model] floats */
			taps++;
		}
		CHECK_EQ(taps, 2);
		CHECK(dflash2_launches_decode(st));

		/* Commit ingests the staged rows on the device: one ring store per layer, no host transfer. */
		CHECK(host->commit_taps(nullptr, 7u) == -EINVAL);
		st->launch_log_count = 0;
		st->copy_log_count   = 0;
		CHECK(host->commit_taps(nullptr, 6u) == 0);
		CHECK_EQ(count_launches("dflash2_ring_store"), 2);
		CHECK_EQ(st->copy_log_count, 0);
		CHECK(dflash2_launches_decode(st));
		for (const mock_hip_launch_record &r : launches_of(st, "dflash2_ring_store")) {
			CHECK_EQ(r.n_args, 8);
			CHECK_EQ(r.args[4], 6);              /* rows */
			CHECK_EQ(r.args[5], 16);             /* kv_dim: n_kv * head_dim */
			CHECK_EQ(r.args[6], 0);              /* first absolute position */
			CHECK_EQ(r.args[7], 40);             /* ring capacity: sliding_window + max(block_size, 32) */
		}
		const std::vector<mock_hip_launch_record> ctx_rope = launches_of(st, "dflash2_head_norm_rope");
		CHECK_EQ(ctx_rope.size(), 2);            /* K of the context rows, one per layer */
		for (const mock_hip_launch_record &r : ctx_rope) {
			CHECK_EQ(r.n_args, 7);
			CHECK_EQ(r.gx, 2);                   /* n_kv heads */
			CHECK_EQ(r.gy, 6);                   /* context rows */
			CHECK_EQ(r.args[2], 2);              /* n_heads */
			CHECK_EQ(r.args[3], 8);              /* head_dim */
			CHECK_EQ(r.args[4], f32_arg_bits(1e-6f));
			CHECK_EQ(r.args[5], 0);              /* absolute position of the first context row */
			CHECK_EQ(r.args[6], f32_arg_bits(10000.0f));
		}
		CHECK(host->commit_taps(nullptr, 1u) ==
		      -EINVAL); /* a commit consumes the staging area */

		/* The draft pass: only the (B - 1) token IDs travel back (plus the logits when asked for). */
		st->launch_log_count = 0;
		st->copy_log_count   = 0;
		CHECK(host->propose(3, 6u, 5u, res, false, &err) == 0);
		CHECK_EQ(res.tokens.size(), 5);
		int    d2h_copies = 0;
		size_t d2h_bytes  = 0u;
		for (int i = 0; i < st->copy_log_count; i++) {
			if (st->copy_log[i].kind == MOCK_HIP_COPY_D2H) {
				d2h_copies++;
				d2h_bytes += st->copy_log[i].bytes;
			}
		}
		CHECK_EQ(d2h_copies, 1);
		CHECK_EQ(d2h_bytes, 7u * sizeof(int32_t));
		CHECK_EQ(count_launches("dflash2_sw_gqa_attn"), 2);
		CHECK_EQ(count_launches("dflash2_selector_topk"), 1);
		CHECK_EQ(count_launches("dflash2_selector_greedy"), 1);
		CHECK_EQ(count_launches("dflash2_selector_viterbi"), 0);
		CHECK(dflash2_launches_decode(st));

		/* Linear two-sided DFlashGroupedConv: attention and MLP of each layer filter their input (side 0), then their output (side 1). */
		const std::vector<mock_hip_launch_record> convs = launches_of(st, "dflash2_causal_conv");
		CHECK_EQ(convs.size(), 8);
		for (size_t i = 0u; i < convs.size(); i++) {
			CHECK_EQ(convs[i].n_args, 8);
			CHECK_EQ(convs[i].gx, 1);            /* ceil(hidden / 256) */
			CHECK_EQ(convs[i].gy, 8);            /* one row per block position */
			CHECK(convs[i].args[0] != convs[i].args[3]); /* out of place */
			CHECK_EQ(convs[i].args[1], convs[0].args[1]); /* every launch reads the same kernel-delta projection */
			CHECK_EQ(convs[i].args[4], 32);      /* hidden */
			CHECK_EQ(convs[i].args[5], 8);       /* group_size */
			CHECK_EQ(convs[i].args[6], 2);       /* taps */
			CHECK_EQ(convs[i].args[7], i % 2u);  /* side */
		}
		CHECK_EQ(convs[0].args[2], convs[1].args[2]); /* both sides of one sublayer share its base kernel */
		CHECK_EQ(convs[2].args[2], convs[3].args[2]);
		CHECK(convs[0].args[2] != convs[2].args[2]);  /* attention_conv and mlp_conv have their own */
		CHECK(convs[0].args[2] != convs[4].args[2]);  /* and so does every layer */

		const std::vector<mock_hip_launch_record> ropes = launches_of(st, "dflash2_head_norm_rope");
		CHECK_EQ(ropes.size(), 4);               /* Q and K of the block rows, per layer */
		for (size_t i = 0u; i < ropes.size(); i++) {
			CHECK_EQ(ropes[i].n_args, 7);
			CHECK_EQ(ropes[i].gx, (i % 2u == 0u) ? 4 : 2); /* Q heads, then K heads */
			CHECK_EQ(ropes[i].gy, 8);
			CHECK_EQ(ropes[i].args[3], 8);
			CHECK_EQ(ropes[i].args[5], 6);       /* the block starts at the draft position */
		}

		/* Block mask: bidirectional (is_causal 0) here; the window is the whole committed context (6 rows). */
		const std::vector<mock_hip_launch_record> attn = launches_of(st, "dflash2_sw_gqa_attn");
		for (const mock_hip_launch_record &r : attn) {
			CHECK_EQ(r.n_args, 15);
			CHECK_EQ(r.gx, 4);                   /* head */
			CHECK_EQ(r.gy, 8);                   /* block row */
			CHECK_EQ(r.shared, (6u + 8u) * sizeof(float));
			CHECK_EQ(r.args[6], 8);              /* block_rows */
			CHECK_EQ(r.args[7], 4);              /* n_head */
			CHECK_EQ(r.args[8], 2);              /* n_kv */
			CHECK_EQ(r.args[9], 8);              /* head_dim */
			CHECK_EQ(r.args[10], 0);             /* win_start */
			CHECK_EQ(r.args[11], 6);             /* win_len */
			CHECK_EQ(r.args[12], 40);            /* kv_cap */
			CHECK_EQ(r.args[13], 8);             /* sliding_window */
			CHECK_EQ(r.args[14], 0);             /* is_causal */
		}

		/* Raw backbone logits -> top-K per position -> the walk seeded with the anchor token. */
		const std::vector<mock_hip_launch_record> topk   = launches_of(st, "dflash2_selector_topk");
		const std::vector<mock_hip_launch_record> greedy = launches_of(st, "dflash2_selector_greedy");
		CHECK_EQ(topk.size(), 1);
		CHECK_EQ(greedy.size(), 1);
		CHECK(first_launch(st, "dflash2_selector_topk") < first_launch(st, "dflash2_selector_greedy"));
		CHECK_EQ(topk[0].n_args, 6);
		CHECK_EQ(topk[0].gx, 7);                 /* one workgroup per drafted position */
		CHECK_EQ(topk[0].args[4], 16);           /* V */
		CHECK_EQ(topk[0].args[5], 4);            /* K = selector_top_k */
		CHECK_EQ(greedy[0].n_args, 10);
		CHECK_EQ(greedy[0].gx, 1);               /* one workgroup walks the positions in order */
		CHECK_EQ(greedy[0].args[0], topk[0].args[1]); /* the walk reads the ids and the unary scores top-K wrote */
		CHECK_EQ(greedy[0].args[1], topk[0].args[2]);
		CHECK_EQ(greedy[0].args[5], topk[0].args[3]); /* and overwrites the unary-argmax drafts in place */
		CHECK_EQ(greedy[0].args[6], 3);          /* anchor_token */
		CHECK_EQ(greedy[0].args[7], 7);          /* n_draft = block_size - 1 */
		CHECK_EQ(greedy[0].args[8], 4);          /* K */
		CHECK_EQ(greedy[0].args[9], 16);         /* selector_rank */

		st->copy_log_count = 0;
		CHECK(host->propose(3, 6u, 5u, res, true, &err) == 0);
		CHECK_EQ(res.logits.size(), 5u * 16u);
		d2h_copies = 0;
		d2h_bytes  = 0u;
		for (int i = 0; i < st->copy_log_count; i++) {
			if (st->copy_log[i].kind == MOCK_HIP_COPY_D2H) {
				d2h_copies++;
				d2h_bytes += st->copy_log[i].bytes;
			}
		}
		CHECK_EQ(d2h_copies, 2);
		CHECK_EQ(d2h_bytes, 7u * sizeof(int32_t) + 7u * 16u * sizeof(float));
		CHECK(host->propose(16, 6u, 5u, res, false, &err) ==
		      -EINVAL); /* anchor outside the vocabulary */

		/* Rewinding past the committed end is refused, rewinding inside it is not. */
		CHECK(host->rollback_kv(10u, &err) == -ERANGE);
		CHECK(host->rollback_kv(4u, &err) == 0);
		CHECK(host->reset_state() == 0);

		/* A forward that does not span every tap layer stages nothing. */
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, 6u) == 0);
		CHECK_EQ(count_launches("dflash2_capture_tap"), 0);
		CHECK(host->commit_taps(nullptr, 1u) == -EINVAL);

		/* Out of device memory while growing the staging area fails the forward and leaves the backend usable. */
		const std::vector<int32_t> longer = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
		CHECK(hip->embed_tokens(longer.data(), 15u) == 0);
		st->fail_malloc_after = 0;
		CHECK_EQ(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 15u), -ENOMEM);
		st->fail_malloc_after = -1;
		CHECK(hip->embed_tokens(longer.data(), 15u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 15u) == 0);

		/*
		 * fc projects the raw target residuals, which can exceed the FP16 range: it takes the FP32 scalar kernel even
		 * when 15 rows would send a projection to the FP16 matrix cores (the K / V projections of the same rows do).
		 */
		st->launch_log_count = 0;
		CHECK(host->commit_taps(nullptr, 15u) == 0);
		std::string first_matmul;
		bool        wmma_projection = false;
		for (int i = 0; i < st->launch_log_count; i++) {
			const std::string nm = st->launch_log[i].name;
			if (nm.rfind("matmul_", 0u) != 0u)
				continue;
			if (first_matmul.empty())
				first_matmul = nm;
			wmma_projection = wmma_projection || nm == "matmul_f16_wmma";
		}
		CHECK_EQ_STR(first_matmul, "matmul_f16");
		CHECK(wmma_projection);

		/* Capture off keeps the drafter resident but stages nothing. */
		CHECK(hip->set_hidden_tap_layers({}) == 0);
		st->launch_log_count = 0;
		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK_EQ(count_launches("dflash2_capture_tap"), 0);
		CHECK(host->commit_taps(nullptr, 1u) == -EINVAL);
		CHECK_EQ(host->block_size(), 8);

		/* A causal checkpoint (is_causal in config.json) reaches the attention kernel as is_causal = 1. */
		CHECK(host->load(SidecarDrafterKind::DFlash2, causal.path.string(), &err) == 0);
		CHECK(hip->set_hidden_tap_layers({0u, 1u}) == 0);
		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK(host->commit_taps(nullptr, 6u) == 0);
		st->launch_log_count = 0;
		CHECK(host->propose(3, 6u, 5u, res, false, &err) == 0);
		const std::vector<mock_hip_launch_record> causal_attn = launches_of(st, "dflash2_sw_gqa_attn");
		CHECK_EQ(causal_attn.size(), 2);
		for (const mock_hip_launch_record &r : causal_attn) {
			CHECK_EQ(r.n_args, 15);
			CHECK_EQ(r.shared, (6u + 8u) * sizeof(float));
			CHECK_EQ(r.args[13], 8);
			CHECK_EQ(r.args[14], 1);
		}

		/*
		 * Tap-stage invalidation per spec_drafter.h: early-return forward paths and failed
		 * drafter loads invalidate uncommitted staged taps.
		 */
		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 0u, 0u, 0u, 1u) == 0); /* empty layer range */
		CHECK(host->commit_taps(nullptr, 1u) == -EINVAL);

		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK(hip->run_layer_range_batched(0u, 2u, nullptr, 0u) == 0); /* empty batch */
		CHECK(host->commit_taps(nullptr, 1u) == -EINVAL);

		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 99u, 0u, 1u) == -EINVAL); /* invalid slot */
		CHECK(host->commit_taps(nullptr, 1u) == -EINVAL);

		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK(host->load(SidecarDrafterKind::DFlash2, "/nonexistent/dflash2", &err) != 0);
		CHECK(host->commit_taps(nullptr, 1u) == -EINVAL);
		CHECK_EQ(host->block_size(), 8);

		/*
		 * Target output-head LoRA applies ONLY when DFlash2 projects through the borrowed
		 * target lm_head_ (!own_head), never when the drafter owns its own lm_head.weight.
		 */
		CHECK(set_sig("lora_project_a_f16", "pppuiu") == 0);
		CHECK(set_sig("lora_project_b_add_f16", "pppuuuuuf") == 0);
		LoraAdapter head_lora;
		head_lora.name = "head_only";
		{
			LoraTensor lt;
			lt.key = LoraSlotKey{-1, LoraTarget::LmHead};
			lt.canonical_name = "output.weight";
			lt.in_dim = 32u;
			lt.out_dim = 16u;
			lt.rank = 4u;
			lt.base_scale = 1.0f;
			lt.a_f16.assign(4u * 32u, 0x3C00u);
			lt.b_f16.assign(16u * 4u, 0x3800u);
			head_lora.tensors.push_back(std::move(lt));
		}
		CHECK(hip->lora_capability() != nullptr);
		CHECK(hip->lora_capability()->load_lora_adapter(1u, head_lora, &err) == 0);
		const ActiveLoraBinding head_bind{1u, 1.0f};
		CHECK(hip->lora_capability()->set_active_loras(&head_bind, 1u) == 0);

		/* Owned lm_head (causal): zero target LoRA launches. */
		hip->set_head_screen_mode(HeadScreenMode::Off);
		st->launch_log_count = 0;
		CHECK(host->propose(3, 6u, 5u, res, false, &err) == 0);
		CHECK_EQ(count_launches("lora_project_a_f16"), 0);
		CHECK_EQ(count_launches("lora_project_b_add_f16"), 0);

		/* Borrowed target lm_head (sidecar): active target LmHead LoRA applies. */
		CHECK(host->load(SidecarDrafterKind::DFlash2, sidecar.path.string(), &err) == 0);
		CHECK(hip->set_hidden_tap_layers({0u, 1u}) == 0);
		CHECK(hip->embed_tokens(prompt.data(), 6u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 0u, 6u) == 0);
		CHECK(host->commit_taps(nullptr, 6u) == 0);
		st->launch_log_count = 0;
		CHECK(host->propose(3, 6u, 5u, res, false, &err) == 0);
		CHECK_EQ(count_launches("lora_project_a_f16"), 1);
		CHECK_EQ(count_launches("lora_project_b_add_f16"), 1);
		CHECK(hip->lora_capability()->set_active_loras(nullptr, 0u) == 0);
		hip->lora_capability()->unload_lora_adapter(1u);

		/*
		 * Upload error-path stream drain: failing copy_h2d_chunked's event sync during
		 * drafter weight upload drains the stream before freeing host staging or device
		 * buffers (zero pending async ops, zero frees while pending, prior drafter intact).
		 */
		CHECK(hip->sync() == 0);
		const int allocs_before_sync_fail = st->active_allocs;
		st->free_while_async_pending = 0;
		st->fail_event_sync_after = 0;
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) != 0);
		CHECK_EQ(st->pending_async_ops, 0);
		CHECK_EQ(st->free_while_async_pending, 0);
		CHECK_EQ(st->active_allocs, allocs_before_sync_fail);
		CHECK_EQ(host->block_size(), 8);
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->free_while_async_pending == 0);
}

/*
 * DFlash2 on an mHC (Qwen4Exp, hc_mult = 4) target: tap L is the d_model-wide hc_attn readout (mixed_out) at the entry of
 * layer L + 1, as upstream SGLang captures it. The capture kernel therefore reads the buffer the attention-stage pre-mix of
 * layer L + 1 just wrote, before that layer's FFN-stage mix: the multi-launch pre-mix ending in mhc_mix_gated. The last
 * layer cannot be tapped; a checkpoint cut for the stream-concatenated residual is refused; the draft pass never touches
 * the hyper-connection kernels; and a sidecar checkpoint drafts through the target's d_model-wide embedding and lm_head.
 */
void test_hip_dflash2_mhc_target(const std::string &mock_lib_path,
				 const std::string &hsaco_path,
				 mock_hip_state *(*get_state)(),
				 void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	auto set_sig = reinterpret_cast<int (*)(const char *, const char *)>(dlsym(mock, "mock_hip_set_signature"));
	CHECK(set_sig != nullptr);
	CHECK(register_dflash2_signatures(set_sig));
	/* xn, gate, mixed_out, n_tokens, hc_mult, d_model */
	CHECK(set_sig("mhc_mix_gated", "pppuuu") == 0);

	TempFile tf;
	write_minimal_qwen4exp_mhc_trunk_gguf(tf, 4u, 3u);
	GgufFile    gguf;
	ModelConfig cfg;
	CHECK(gguf.open(tf.path) == 0);
	CHECK(gguf.parse_model_config(cfg) == 0);
	CHECK_EQ(cfg.hc_mult, 4);
	CHECK_EQ(cfg.n_layers, 3);
	CHECK_EQ(cfg.d_model, 32);
	CHECK_EQ(cfg.vocab_size, 16);

	Dflash2CkptSpec sidecar_spec;
	sidecar_spec.sidecar = true;
	TempDir ckpt("d2_mhc_ok"), sidecar("d2_mhc_side"), stream_wide("d2_mhc_wide");
	write_dflash2_checkpoint(ckpt.path, 32u, 16u, "[0, 1]", 2u);
	write_dflash2_checkpoint(sidecar.path, 32u, 16u, "[0, 1]", 2u, sidecar_spec);
	write_dflash2_checkpoint(stream_wide.path, 128u, 16u, "[0, 1]", 2u); /* the 4 * d_model stream concatenation */

	/*
	 * A slot-0 forward of `rows` prompt tokens over all three four-stream layers with both taps armed: one capture per tap
	 * layer, of the hc_attn readout. The pre-mix's last launch, mhc_mix_gated, writes the readout (argument 2), and the
	 * capture kernel reads that very buffer right after the attention-stage pre-mix of layer L + 1.
	 */
	auto check_tapped_forward = [&](ComputeBackend &hip, mock_hip_state *st, uint32_t rows) {
		const char *mix       = "mhc_mix_gated";
		const int   mix_args  = 6;
		const int   out_arg   = 2;
		std::vector<int32_t> prompt(rows);
		for (uint32_t i = 0u; i < rows; i++)
			prompt[i] = static_cast<int32_t>(1u + i % 15u);
		st->launch_log_count = 0;
		CHECK(hip.embed_tokens(prompt.data(), rows) == 0);
		CHECK(hip.run_layer_range_slot(0u, 3u, 0u, 0u, rows) == 0);
		CHECK(hip.sync() == 0);
		int      taps         = 0;
		int      mixes        = 0; /* pre-mix launches so far: [attn0, ffn0, attn1, ffn1, attn2, ffn2] */
		uint64_t last_mix_out = 0u;
		for (int i = 0; i < st->launch_log_count; i++) {
			const mock_hip_launch_record &r = st->launch_log[i];
			if (std::strcmp(r.name, mix) == 0) {
				CHECK_EQ(r.n_args, mix_args);
				last_mix_out = r.args[out_arg];
				mixes++;
				continue;
			}
			if (std::strcmp(r.name, "dflash2_capture_tap") != 0)
				continue;
			CHECK_EQ(r.n_args, 6);
			CHECK_EQ(mixes, 2 * (taps + 1) + 1); /* right after the hc_attn mix of layer L + 1 (L = taps) */
			CHECK(last_mix_out != 0u && r.args[0] == last_mix_out); /* the readout buffer itself, not the stream residual */
			CHECK_EQ(r.gx, (rows * 32u + 255u) / 256u); /* one thread per tap element: rows * 32 */
			CHECK_EQ(r.args[2], rows);       /* rows */
			CHECK_EQ(r.args[3], 32);         /* d_model: a tap is one plain residual wide */
			CHECK_EQ(r.args[4], 64);         /* row stride: n_taps * d_model */
			CHECK_EQ(r.args[5], taps * 32);  /* column block of tap k */
			CHECK_EQ(alloc_bytes_of(st, r.args[1]), rows * 2 * 32 * 4); /* staging: d_model wide, not hc_mult * d_model */
			taps++;
		}
		CHECK_EQ(mixes, 6);
		CHECK_EQ(taps, 2);
		CHECK(dflash2_launches_decode(st));
	};

	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(32u) == 0);
		mock_hip_state *st = get_state();

		SidecarDrafterHost *host = hip->sidecar_drafter_host();
		CHECK(host != nullptr);
		std::string err;
		SidecarDraftResult res;
		CHECK(host->load(SidecarDrafterKind::DFlash2, stream_wide.path.string(), &err) ==
		              -EINVAL &&
		      err.find("target_hidden_size") != std::string::npos);
		CHECK_EQ(host->block_size(), 0);

		auto count_launches = [&](const char *name) {
			int n = 0;
			for (int i = 0; i < st->launch_log_count; i++) {
				if (std::strcmp(st->launch_log[i].name, name) == 0)
					n++;
			}
			return n;
		};

		const std::string          dirs[] = {ckpt.path.string(), sidecar.path.string()};
		for (int variant = 0; variant < 2; variant++) {
			CHECK(host->load(SidecarDrafterKind::DFlash2, dirs[variant], &err) == 0);
			CHECK_EQ(host->block_size(), 8);
			CHECK(hip->set_hidden_tap_layers({0u, 2u}) == -ENOTSUP); /* layer 2 is the last: no layer 3 readout */
			CHECK(hip->set_hidden_tap_layers({0u, 7u}) == -EINVAL);
			CHECK(hip->set_hidden_tap_layers({0u, 1u}) == 0);

			/* The slot-0 forward over the four-stream target: one capture per tap layer, of the hc_attn readout. */
			check_tapped_forward(*hip, st, 6u);
			CHECK(host->commit_taps(nullptr, 6u) == 0);

			/* The draft pass runs the drafter's own plain-residual layers: no hyper-connection kernel, one D2H copy of tokens. */
			st->launch_log_count = 0;
			st->copy_log_count   = 0;
			CHECK(host->propose(3, 6u, 5u, res, false, &err) == 0);
			CHECK_EQ(res.tokens.size(), 5);
			CHECK(dflash2_launches_decode(st));
			for (int i = 0; i < st->launch_log_count; i++) {
				const std::string nm = st->launch_log[i].name;
				CHECK(nm.rfind("mhc_", 0u) != 0u);
				CHECK(nm.rfind("glm5_hc_", 0u) != 0u);
			}
			int    d2h_copies = 0;
			size_t d2h_bytes  = 0u;
			for (int i = 0; i < st->copy_log_count; i++) {
				if (st->copy_log[i].kind == MOCK_HIP_COPY_D2H) {
					d2h_copies++;
					d2h_bytes += st->copy_log[i].bytes;
				}
			}
			CHECK_EQ(d2h_copies, 1);
			CHECK_EQ(d2h_bytes, 7u * sizeof(int32_t));
			CHECK_EQ(count_launches("dflash2_causal_conv"), 8);
			CHECK_EQ(count_launches("dflash2_sw_gqa_attn"), 2);
			CHECK_EQ(count_launches("dflash2_selector_topk"), 1);
			const std::vector<mock_hip_launch_record> topk = launches_of(st, "dflash2_selector_topk");
			if (variant == 0) {
				CHECK_EQ(count_launches("dflash2_selector_greedy"), 1);
				CHECK_EQ(topk[0].args[5], 4);    /* K = selector_top_k */
			} else {
				CHECK_EQ(count_launches("dflash2_selector_greedy"), 0); /* no selector: the unary argmax drafts */
				CHECK_EQ(topk[0].args[5], 1);    /* K = 1 */
			}
		}
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->free_while_async_pending == 0);

	/* A prefill-sized chunk (more than 16 rows) taps the same mhc_mix_gated readout. */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(32u) == 0);
		SidecarDrafterHost *host = hip->sidecar_drafter_host();
		CHECK(host != nullptr);
		std::string err;
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) == 0);
		CHECK(hip->set_hidden_tap_layers({0u, 1u}) == 0);
		check_tapped_forward(*hip, get_state(), 20u);
	}
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->free_while_async_pending == 0);
}

/*
 * Speculative MTP with draft_gpu == target_gpu == HIP and no separate MTP checkpoint: the embedded MTP block loads next to the
 * trunk on ONE HipBackend (one HSACO module, no second upload of the trunk, embedding and head) and the engine serves a
 * request through it. A separate MTP checkpoint keeps two backends and uploads more.
 */
void test_hip_same_gpu_mtp_engine(const std::string &mock_lib_path,
				  const std::string &hsaco_path,
				  mock_hip_state *(*get_state)(),
				  void (*reset_state)())
{
	struct Unlink {
		std::string path;
		~Unlink() { ::unlink(path.c_str()); }
	} model{cinder::test_synth::write_cycle_model(971u, 8u, /*with_mtp=*/true, "hip_mock_mtp")};

	EngineOptions o{};
	o.mode               = ExecMode::Speculative;
	o.draft_mode         = DraftMode::Mtp;
	o.model_path         = model.path;
	o.target_gpu         = GpuChoice::Hip;
	o.draft_gpu          = GpuChoice::Hip;
	o.hip_lib_path       = mock_lib_path;
	o.hsaco_path         = hsaco_path;
	o.draft_tokens       = 2u;
	o.context_len        = 64u;
	o.prefill_chunk      = 8u;
	o.wire_f32           = true;
	o.max_batch_size     = 1u;
	o.prefix_cache_slots = 0u;
	o.matmul_path        = MatmulPath::Scalar;

	std::string err;
	size_t      one_backend_h2d     = 0u;
	int         one_backend_mallocs = 0;
	int one_backend_get_fn = 0;
	reset_state();
	{
		DualGpuEngine eng;
		CHECK(eng.init(o, &err) == 0);
		mock_hip_state *st = get_state();
		CHECK_EQ(st->module_load_count, 1);
		CHECK(st->active_allocs > 0);
		one_backend_h2d     = st->h2d_memcpy_bytes;
		one_backend_mallocs = st->malloc_count;
		one_backend_get_fn = st->get_fn_calls;

		std::vector<int32_t> prompt;
		for (int32_t t = 5; t < 13; t++)
			prompt.push_back(t);
		RunStats stats{};
		CHECK(eng.generate(prompt, 6u, stats, nullptr, &err) == 0);
		CHECK(stats.generated_tokens == 6u && stats.spec_rounds > 0u);
		CHECK_EQ(st->module_load_count, 1);
	}
	CHECK_EQ(get_state()->active_allocs, 0);
	CHECK_EQ(get_state()->module_unload_count, 1);
	CHECK_EQ(get_state()->free_while_async_pending, 0);

	reset_state();
	{
		EngineOptions sep = o;
		sep.mtp_model_path = model.path;
		DualGpuEngine eng;
		CHECK(eng.init(sep, &err) == 0);
		mock_hip_state *st = get_state();
		CHECK_EQ(st->module_load_count, 1);
		CHECK(st->get_fn_calls > one_backend_get_fn);
		CHECK(st->h2d_memcpy_bytes > one_backend_h2d);
		CHECK(st->malloc_count > one_backend_mallocs);
	}
	CHECK_EQ(get_state()->active_allocs, 0);
	CHECK_EQ(get_state()->module_unload_count, 1);
}

/*
 * Edge cases for HIP DFlash2: ring wrap & skip (> kv_cap), chunked ingest (> 128 rows), position-gap restart,
 * rollback at/below ring watermark, upload/ingest/draft fault injection with stream drain & zero leaks, eager
 * (non-captured) tapped 1-token forward under HIP Graph mode, and DualGpuEngine DraftMode::DFlash2 on HIP.
 */
void test_hip_dflash2_edge_cases_and_engine(const std::string &mock_lib_path,
					    const std::string &hsaco_path,
					    mock_hip_state *(*get_state)(),
					    void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	auto set_sig = reinterpret_cast<int (*)(const char *, const char *)>(dlsym(mock, "mock_hip_set_signature"));
	CHECK(set_sig != nullptr);

	TempFile q3_tf;
	write_minimal_qwen3_gguf(q3_tf, 16u, GgmlType::F16);
	GgufFile    q3_gguf;
	ModelConfig q3_cfg;
	CHECK(q3_gguf.open(q3_tf.path) == 0);
	CHECK(q3_gguf.parse_model_config(q3_cfg) == 0);

	TempDir ckpt("dflash2_edge");
	write_dflash2_checkpoint(ckpt.path, q3_cfg.d_model, q3_cfg.vocab_size, "[0, 1]", 2u);

	/* 1. Upload memcpy failure cleans up every allocation cleanly. */
	reset_state();
	CHECK(register_dflash2_signatures(set_sig));
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(q3_gguf, q3_cfg, 0u, q3_cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(256u) == 0);
		mock_hip_state *st = get_state();
		auto *host = hip->sidecar_drafter_host();
		CHECK(host != nullptr);
		st->fail_memcpy_after = 2;
		std::string err;
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) != 0);
		st->fail_memcpy_after = -1;
		CHECK_EQ(host->block_size(), 0u);
		/* Subsequent clean load succeeds on the same backend. */
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) == 0);
		CHECK_EQ(host->block_size(), 8u);
	}
	CHECK_EQ(get_state()->active_allocs, 0);
	CHECK_EQ(get_state()->free_while_async_pending, 0);

	/* 2. Ring wrap, win_start > 0, commit > kv_cap (skip path), chunked ingest (>128), restart, rollback & faults. */
	reset_state();
	CHECK(register_dflash2_signatures(set_sig));
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(q3_gguf, q3_cfg, 0u, q3_cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(256u) == 0);
		std::string err;
		auto *host = hip->sidecar_drafter_host();
		CHECK(host != nullptr);
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) == 0);
		CHECK(hip->set_hidden_tap_layers({0u, 1u}) == 0);
		mock_hip_state *st = get_state();

		/* Ingest 140 rows (> kv_cap=40 and > 128-row chunk size) in one commit -> skip path + win_start > 0. */
		std::vector<int32_t> long_prompt(140u, 1);
		CHECK(hip->embed_tokens(long_prompt.data(), 140u) == 0);
		CHECK(hip->run_layer_range_slot(0u, q3_cfg.n_layers, 0u, 0u, 140u) == 0);
		CHECK(hip->sync() == 0);
		CHECK(host->commit_taps(nullptr, 140u) == 0);

		SidecarDraftResult res;
		st->launch_log_count = 0;
		CHECK(host->propose(2, 140u, 4u, res, false, &err) == 0);
		CHECK_EQ(res.tokens.size(), 4u);
		const auto attn = launches_of(st, "dflash2_sw_gqa_attn");
		CHECK_EQ(attn.size(), 2u);
		for (const auto &r : attn) {
			CHECK_EQ(r.args[10], 132); /* win_start = 140 - 8 */
			CHECK_EQ(r.args[11], 8);   /* win_len = sliding_window */
			CHECK_EQ(r.shared, (8u + 8u) * sizeof(float));
		}

		/* Rollback below ring_lo (100) restarts context cleanly; next draft sees win_len = 0. */
		CHECK(host->rollback_kv(50u, &err) == 0);
		st->launch_log_count = 0;
		CHECK(host->propose(2, 50u, 4u, res, false, &err) == 0);
		const auto attn_rb = launches_of(st, "dflash2_sw_gqa_attn");
		CHECK_EQ(attn_rb.size(), 2u);
		CHECK_EQ(attn_rb[0].args[10], 50);
		CHECK_EQ(attn_rb[0].args[11], 0);
		CHECK_EQ(attn_rb[0].shared, 8u * sizeof(float));

		/* Position-gap restart: draft at pos=90 after committed pos=50 restarts context to win_len = 0. */
		st->launch_log_count = 0;
		CHECK(host->propose(2, 90u, 4u, res, false, &err) == 0);
		const auto attn_gap = launches_of(st, "dflash2_sw_gqa_attn");
		CHECK_EQ(attn_gap.size(), 2u);
		CHECK_EQ(attn_gap[0].args[10], 90);
		CHECK_EQ(attn_gap[0].args[11], 0);

		/* Fault injection: ingest launch failure restarts ring, then next draft recovers cleanly. */
		std::vector<int32_t> chunk4 = {1, 2, 3, 4};
		CHECK(hip->embed_tokens(chunk4.data(), 4u) == 0);
		CHECK(hip->run_layer_range_slot(0u, q3_cfg.n_layers, 0u, 90u, 4u) == 0);
		CHECK(hip->sync() == 0);
		st->fail_launch_after = 1;
		CHECK(host->commit_taps(nullptr, 4u) != 0);
		st->fail_launch_after = -1;
		CHECK_EQ(st->pending_async_ops, 0);

		/* Fault injection: mid-queue draft failure drains stream, leaves res.tokens empty, and next draft succeeds. */
		st->fail_launch_after = 3;
		CHECK(host->propose(2, 94u, 4u, res, false, &err) != 0);
		CHECK(res.tokens.empty());
		CHECK_EQ(st->pending_async_ops, 0);
		st->fail_launch_after = -1;
		CHECK(host->propose(2, 94u, 4u, res, false, &err) == 0);
		CHECK_EQ(res.tokens.size(), 4u);
	}
	CHECK_EQ(get_state()->active_allocs, 0);
	CHECK_EQ(get_state()->free_while_async_pending, 0);

	/* 3. Tapped 1-token slot-0 forward stays eager (zero HIP Graph captures) even when graph capture is enabled. */
	::unsetenv(kHipGraphDisableEnv);
	reset_state();
	CHECK(register_dflash2_signatures(set_sig));
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(q3_gguf, q3_cfg, 0u, q3_cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(32u) == 0);
		std::string err;
		auto *host = hip->sidecar_drafter_host();
		CHECK(host != nullptr);
		CHECK(host->load(SidecarDrafterKind::DFlash2, ckpt.path.string(), &err) == 0);
		CHECK(hip->set_hidden_tap_layers({0u, 1u}) == 0);
		const int32_t tok = 3;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range_slot(0u, q3_cfg.n_layers, 0u, 0u, 1u) == 0);
		CHECK(hip->sync() == 0);
		CHECK_EQ(get_state()->captures, 0);
		CHECK_EQ(get_state()->illegal_capture_ops, 0);
		CHECK(host->commit_taps(nullptr, 1u) == 0);
	}
	::setenv(kHipGraphDisableEnv, "1", 1);
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 4. Engine-level DualGpuEngine run with DraftMode::DFlash2 on GpuChoice::Hip. */
	struct Unlink {
		std::string path;
		~Unlink() { ::unlink(path.c_str()); }
	} model{cinder::test_synth::write_cycle_model(973u, 8u, /*with_mtp=*/false, "hip_mock_d2_eng")};
	GgufFile    eng_gguf;
	ModelConfig eng_cfg;
	CHECK(eng_gguf.open(model.path) == 0 && eng_gguf.parse_model_config(eng_cfg) == 0);
	TempDir eng_ckpt("dflash2_hip_eng");
	write_dflash2_checkpoint(eng_ckpt.path, eng_cfg.d_model, eng_cfg.vocab_size, "[0, 1]", 2u);

	EngineOptions o{};
	o.mode               = ExecMode::Speculative;
	o.draft_mode         = DraftMode::DFlash2;
	o.model_path         = model.path;
	o.dflash2_model_path = eng_ckpt.path.string();
	o.target_gpu         = GpuChoice::Hip;
	o.draft_gpu          = GpuChoice::Hip;
	o.hip_lib_path       = mock_lib_path;
	o.hsaco_path         = hsaco_path;
	o.context_len        = 64u;
	o.prefill_chunk      = 8u;
	o.max_batch_size     = 2u; /* exercises resolve_auto_kv_pool_tokens with DFlash2 HIP VRAM estimate */
	o.prefix_cache_slots = 0u;
	o.matmul_path        = MatmulPath::Scalar;

	reset_state();
	CHECK(register_dflash2_signatures(set_sig));
	{
		std::string   err;
		DualGpuEngine eng;
		CHECK(eng.init(o, &err) == 0);
		mock_hip_state *st = get_state();
		CHECK_EQ(st->module_load_count, 1);
		std::vector<int32_t> prompt = {5, 6, 7, 8, 9, 10};
		RunStats stats{};
		CHECK(eng.generate(prompt, 6u, stats, nullptr, &err) == 0);
		CHECK(stats.generated_tokens == 6u && stats.spec_rounds > 0u);
		CHECK_EQ(st->module_load_count, 1);
	}
	CHECK_EQ(get_state()->active_allocs, 0);
	CHECK_EQ(get_state()->module_unload_count, 1);
	CHECK_EQ(get_state()->free_while_async_pending, 0);

	dlclose(mock);
}

void test_hip_kv_recurrent_compression(const std::string &mock_lib_path,
				       const std::string &hsaco_path,
				       mock_hip_state *(*get_state)(),
				       void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	auto set_sig = reinterpret_cast<int (*)(const char *, const char *)>(dlsym(mock, "mock_hip_set_signature"));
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
		GgufFile    g48;
		ModelConfig c48;
		CHECK(g48.open(tf48.path) == 0);
		CHECK(g48.parse_model_config(c48) == 0);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(g48, c48, 0u, c48.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, KvCacheType::TQ4, KvCacheType::F16}) == -EINVAL);
		CHECK(hip->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, KvCacheType::F16, KvCacheType::TQ3}) == -EINVAL);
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
		GgufFile    g64;
		ModelConfig c64;
		CHECK(g64.open(tf64.path) == 0);
		CHECK(g64.parse_model_config(c64) == 0);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(g64, c64, 0u, c64.n_layers, true, true) == 0);
		const KvCacheType all7[7] = {
			KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0,
			KvCacheType::BF16, KvCacheType::F8_E4M3, KvCacheType::TQ4, KvCacheType::TQ3,
		};
		for (KvCacheType kt : all7) {
			CHECK(hip->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, kt, kt}) == 0);
			const KvPoolStats ks = hip->kv_pool_stats();
			CHECK(ks.kv_type_k == kt && ks.kv_type_v == kt);
			CHECK(hip->layer_state_bytes(0u, 8u) == 8u * c64.n_kv_heads * 2u * kv_row_bytes(kt, 64u));
		}
		CHECK(hip->alloc_state_paged(KvPoolConfig{768u, 1u, 768u, KvCacheType::TQ4, KvCacheType::TQ3}) == 0);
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
		TempFile    tf_bad;
		write_minimal_deepseek2_gguf(tf_bad, bad_spec);
		GgufFile    g_bad;
		ModelConfig c_bad;
		CHECK(g_bad.open(tf_bad.path) == 0);
		CHECK(g_bad.parse_model_config(c_bad) == 0);
		reset_state();
		{
			auto hip_bad = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip_bad != nullptr);
			CHECK(hip_bad->load_model(g_bad, c_bad, 0u, c_bad.n_layers, true, true) == 0);
			CHECK(hip_bad->alloc_state_paged(KvPoolConfig{
				      64u, 2u, 64u, KvCacheType::TQ4, KvCacheType::TQ4}) ==
			      -ENOTSUP);
			CHECK(hip_bad->alloc_state_paged(KvPoolConfig{
				      64u, 2u, 64u, KvCacheType::TQ3, KvCacheType::TQ3}) ==
			      -ENOTSUP);
		}

		MlaGgufSpec spec;
		spec.kvl  = 64u;
		spec.rope = 32u;
		TempFile    tf;
		write_minimal_deepseek2_gguf(tf, spec);
		GgufFile    g;
		ModelConfig c;
		CHECK(g.open(tf.path) == 0);
		CHECK(g.parse_model_config(c) == 0);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
		for (KvCacheType kt : {KvCacheType::BF16, KvCacheType::F8_E4M3, KvCacheType::TQ4, KvCacheType::TQ3}) {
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
		GgufFile    g;
		ModelConfig c;
		CHECK(g.open(tf.path) == 0);
		CHECK(g.parse_model_config(c) == 0);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
		mock_hip_state *st = get_state();

		const KvPoolConfig bf16_cfg{
			128u, 2u, 256u, KvCacheType::TQ4, KvCacheType::TQ3,
			RecurrentStateFormat::Bf16, RecurrentStateFormat::Q8_0,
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
		const int32_t   btoks[2] = {4, 5};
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
		StateSnapshotHeader      hdr{};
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
		TempDir           td("glm5_kvrec");
		CHECK(!td.path.empty());
		write_glm5_hip_checkpoint(td.path, spec);
		std::unique_ptr<ModelStore> store;
		std::string                 err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig cfg;
		CHECK(store->parse_model_config(cfg, &err) == 0);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{
			128u, 2u, 256u, KvCacheType::F8_E4M3, KvCacheType::F8_E4M3,
			RecurrentStateFormat::Bf16, RecurrentStateFormat::Bf16,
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
		CHECK(sp2 != nullptr && sp2->n_args == 8 && sp2->args[7] == static_cast<unsigned>(KvCacheType::F8_E4M3));
	}
	CHECK(get_state()->active_allocs == 0);
	dlclose(mock);
	std::printf("  [PASS] Tier 1D KV (7 formats) & live BF16 GDN/KDA recurrent state launch/snapshot checks\n");
}

/* -------------------------------------------------------------------------- */
/* Generalized SWA ring storage + RoPE inverse-frequency tables               */
/* -------------------------------------------------------------------------- */

namespace swa_mock
{

/* Kernel argument slots of the launch signatures registered by register_swa_signatures(). */
constexpr int kKvWriteRing = 19, kAttnSliding = 23, kAttnRing = 24, kFlashSliding = 19,
	      kFlashRing = 20;
constexpr int kKvWriteIndRing = 15, kAttnIndSliding = 19, kAttnIndRing = 20;
constexpr int kRopeInvFreq = 6, kRopeMscale = 7, kRopeIndInvFreq = 6, kRopeIndMscale = 7;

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

/* -------------------------------------------------------------------------- */
/* Gemma 1 / 2 / 3 launch structure                                           */
/* -------------------------------------------------------------------------- */

namespace gemma_mock
{

enum class Gen { Gemma1, Gemma2, Gemma3 };

/* A two-layer checkpoint whose ModelConfig carries the Gemma generation's contract. */
struct Fixture {
	std::string lib;
	std::string hsaco;
	TempFile model_file;
	GgufFile gguf;
	ModelConfig cfg;
	Gen gen = Gen::Gemma1;

	bool open(Gen g, uint32_t hd = 16u)
	{
		gen = g;
		const uint32_t norms = (g == Gen::Gemma1) ? 0u : (g == Gen::Gemma2 ? 1u : 3u);
		write_minimal_qwen3_gguf(model_file, hd, GgmlType::F32, 32u, 64u, GgmlType::F32,
		                         16u, 2u, 2u, norms);
		if (gguf.open(model_file.path) != 0 || gguf.parse_model_config(cfg) != 0)
			return false;
		cfg.arch = ArchKind::Gemma;
		cfg.embed_scale = std::sqrt(static_cast<float>(cfg.d_model));
		cfg.ffn_act = FfnActivation::GeGluTanh;
		cfg.rope_neox = true;
		cfg.has_post_norms = (g != Gen::Gemma1);
		cfg.has_qk_norm = (g == Gen::Gemma3);
		if (g == Gen::Gemma2) {
			cfg.attn_scale_override = 1.0f / std::sqrt(12.0f);
			cfg.attn_logit_softcap = 50.0f;
			cfg.final_logit_softcap = 30.0f;
			cfg.layer_sliding_windows = {32u, 0u};
		} else if (g == Gen::Gemma3) {
			cfg.attn_scale_override = 1.0f / std::sqrt(24.0f);
			cfg.rope_theta_local = 10000.0f;
			cfg.rope_theta = 1000000.0f;
			cfg.layer_sliding_windows = {32u, 0u};
			cfg.rope_scaling.type = RopeScalingType::Linear;
			cfg.rope_scaling.factor = 8.0f;
		}
		return true;
	}

	std::unique_ptr<ComputeBackend> backend(uint32_t max_seq = 256u, uint32_t slots = 2u,
	                                        uint32_t chunk = 32u)
	{
		auto hip = create_hip_backend(lib, hsaco);
		if (!hip || hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) != 0)
			return nullptr;
		KvPoolConfig pc{};
		pc.max_seq_len = max_seq;
		pc.max_slots = slots;
		pc.kv_pool_tokens = max_seq * slots;
		pc.prefill_chunk = chunk;
		return hip->alloc_state_paged(pc) == 0 ? std::move(hip) : nullptr;
	}

	int prefill(ComputeBackend &hip, uint32_t n)
	{
		const std::vector<int32_t> toks(n, 2);
		int rc = hip.embed_tokens(toks.data(), n);
		return rc != 0 ? rc : hip.run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, n);
	}

	int decode(ComputeBackend &hip, uint32_t pos)
	{
		const int32_t tok = 3;
		std::vector<float> logits(cfg.vocab_size, 0.0f);
		int rc = hip.embed_tokens(&tok, 1u);
		if (rc == 0)
			rc = hip.run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u);
		if (rc == 0)
			rc = hip.final_norm_and_lm_head(1u, true, logits.data());
		return rc;
	}
};

bool register_signatures(void *mock)
{
	auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	return set_signature != nullptr && swa_mock::register_swa_signatures(mock) &&
	       set_signature("vec_scale", "pQf") == 0 &&
	       set_signature("logit_softcap", "pQf") == 0 &&
	       set_signature("geglu_mul", "pppu") == 0;
}

int norm_launches(const mock_hip_state *s)
{
	int n = 0;
	for (int i = 0; i < s->launch_log_count; i++) {
		if (std::strcmp(s->launch_log[i].name, "rmsnorm") == 0 ||
		    std::strcmp(s->launch_log[i].name, "add_residual_rmsnorm") == 0)
			n++;
	}
	return n;
}

int count_by_name(const mock_hip_state *s, const char *name)
{
	return static_cast<int>(swa_mock::launches_of(s, name).size());
}

/* Position of the first launch called `name` after launch index `from`, or -1. */
int index_of(const mock_hip_state *s, const char *name, int from = 0)
{
	for (int i = from; i < s->launch_log_count; i++) {
		if (std::strcmp(s->launch_log[i].name, name) == 0)
			return i;
	}
	return -1;
}

float expect_cap(float cap, float x)
{
	return cap * std::tanh(x / cap);
}

/* Gemma 1: embedding scale, GeGLU instead of SwiGLU, two norms per layer, no soft-cap. */
void test_gemma1(const std::string &lib, const std::string &hsaco, mock_hip_state *(*get_state)(),
                 void (*reset_state)())
{
	ScopedGraphEnv off("1");
	reset_state();
	mock_hip_state *s = get_state();
	Fixture fx;
	fx.lib = lib;
	fx.hsaco = hsaco;
	CHECK(fx.open(Gen::Gemma1));
	auto hip = fx.backend();
	CHECK(hip != nullptr);

	const uint32_t L = fx.cfg.n_layers;
	s->launch_log_count = 0;
	CHECK_EQ(fx.decode(*hip, 0u), 0);
	CHECK_EQ(s->launch_vec_scale, 1);
	CHECK_EQ(s->launch_geglu_mul, static_cast<int>(L));
	CHECK_EQ(count_by_name(s, "swiglu_mul"), 0);
	CHECK_EQ(s->launch_logit_softcap, 0);
	/* attn_norm + ffn_norm per layer, plus the output norm. */
	CHECK_EQ(norm_launches(s), 2 * static_cast<int>(L) + 1);

	/* vec_scale runs right after the embedding gather with count = n * d_model and scale = embed_scale. */
	const int embed_i = index_of(s, "embed_lookup");
	const int scale_i = index_of(s, "vec_scale");
	CHECK(embed_i >= 0 && scale_i == embed_i + 1);
	CHECK_EQ(s->launch_log[scale_i].args[1], fx.cfg.d_model);
	CHECK(swa_mock::arg_f32(s->launch_log[scale_i].args[2]) == fx.cfg.embed_scale);

	/* A 5-token prefill scales all rows; attention gets the default scale and no soft-cap. */
	s->launch_log_count = 0;
	CHECK_EQ(fx.prefill(*hip, 5u), 0);
	const auto vs = swa_mock::launches_of(s, "vec_scale");
	CHECK_EQ(vs.size(), 1u);
	CHECK_EQ(vs[0]->args[1], 5u * fx.cfg.d_model);
	const auto attn = swa_mock::launches_of(s, "gqa_attention_paged");
	CHECK_EQ(attn.size(), static_cast<size_t>(L));
	CHECK(swa_mock::arg_f32(attn[0]->args[21]) == fx.cfg.effective_attn_scale());
	CHECK(swa_mock::arg_f32(attn[0]->args[22]) == 0.0f);

	hip.reset();
	CHECK_EQ(s->active_allocs, 0);
}

/* Gemma 2: post-norms, attention + final soft-cap, custom scale, eager and HIP Graph decode, HeadScreen top-k. */
void test_gemma2(const std::string &lib, const std::string &hsaco, mock_hip_state *(*get_state)(),
                 void (*reset_state)())
{
	Fixture fx;
	fx.lib = lib;
	fx.hsaco = hsaco;
	CHECK(fx.open(Gen::Gemma2));
	const uint32_t L = fx.cfg.n_layers;

	/* Eager decode. */
	{
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = fx.backend();
		CHECK(hip != nullptr);
		s->launch_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u), 0);
		CHECK_EQ(s->launch_vec_scale, 1);
		CHECK_EQ(s->launch_geglu_mul, static_cast<int>(L));
		/* attn_norm, post-attn norm, ffn_norm and post-ffn norm per layer, plus the output norm. */
		CHECK_EQ(norm_launches(s), 4 * static_cast<int>(L) + 1);
		/* The final soft-cap runs once, after the lm head matmul, over vocab logits. */
		CHECK_EQ(s->launch_logit_softcap, 1);
		const int cap_i = index_of(s, "logit_softcap");
		CHECK(cap_i > 0);
		CHECK(std::strncmp(s->launch_log[cap_i - 1].name, "matmul_", 7) == 0);
		CHECK_EQ(s->launch_log[cap_i].args[1], fx.cfg.vocab_size);
		CHECK(swa_mock::arg_f32(s->launch_log[cap_i].args[2]) == 30.0f);
		/* Attention carries the 1/sqrt(144)-style scale and the attention soft-cap in both layers. */
		const auto attn = swa_mock::launches_of(s, "gqa_attention_paged");
		CHECK_EQ(attn.size(), static_cast<size_t>(L));
		for (const auto *r : attn) {
			CHECK(swa_mock::arg_f32(r->args[21]) == 1.0f / std::sqrt(12.0f));
			CHECK(swa_mock::arg_f32(r->args[22]) == 50.0f);
		}

		/* extract_last_hidden returns the pre-cap normalized hidden state: it never soft-caps. */
		s->launch_log_count = 0;
		std::vector<float> hidden(fx.cfg.d_model, 0.0f);
		CHECK_EQ(hip->extract_last_hidden(1u, hidden.data()), 0);
		CHECK_EQ(count_by_name(s, "logit_softcap"), 0);
		CHECK_EQ(count_by_name(s, "rmsnorm"), 1);

		/* project_hidden_to_logits applies the cap too. */
		s->launch_log_count = 0;
		std::vector<float> logits(fx.cfg.vocab_size, 0.0f);
		CHECK(hip->scope_capability() != nullptr);
		CHECK_EQ(hip->scope_capability()->project_hidden_to_logits(hidden.data(), 1u,
		                                                           logits.data()),
		         0);
		CHECK_EQ(count_by_name(s, "logit_softcap"), 1);

		/* A prefill chunk of 20 tokens (FlashAttention when eligible, scalar otherwise) carries the soft-cap too. */
		s->launch_log_count = 0;
		CHECK_EQ(fx.prefill(*hip, 20u), 0);
		const auto fl = swa_mock::launches_of(s, "gqa_attention_paged_flash_d64");
		const auto sc = swa_mock::launches_of(s, "gqa_attention_paged");
		CHECK_EQ(fl.size() + sc.size(), static_cast<size_t>(L));
		for (const auto *r : fl) {
			CHECK(swa_mock::arg_f32(r->args[17]) == 1.0f / std::sqrt(12.0f));
			CHECK(swa_mock::arg_f32(r->args[18]) == 50.0f);
		}
		for (const auto *r : sc) {
			CHECK(swa_mock::arg_f32(r->args[21]) == 1.0f / std::sqrt(12.0f));
			CHECK(swa_mock::arg_f32(r->args[22]) == 50.0f);
		}
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* HIP Graph capture and replay: the indirect attention kernels carry scale and soft-cap; the soft-cap
	 * stays in the eager tail after the lm head and is never part of the captured body. */
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = fx.backend();
		CHECK(hip != nullptr);
		s->launch_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u), 0);
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->illegal_capture_ops, 0);
		{
			const auto nodes = graph_nodes(s);
			CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_ind"),
			         static_cast<int>(L));
			CHECK_EQ(count_kernel(nodes, "geglu_mul"), static_cast<int>(L));
			CHECK_EQ(count_kernel(nodes, "rmsnorm") +
			                 count_kernel(nodes, "add_residual_rmsnorm"),
			         4 * static_cast<int>(
					     L)); /* only the output norm stays in the eager tail */
			CHECK_EQ(count_kernel(nodes, "logit_softcap"), 0);
			CHECK_EQ(count_kernel(nodes, "vec_scale"), 0);
			for (const NodeView &n : nodes) {
				if (n.name != "gqa_attention_paged_ind")
					continue;
				CHECK(swa_mock::arg_f32(n.a[17]) == 1.0f / std::sqrt(12.0f));
				CHECK(swa_mock::arg_f32(n.a[18]) == 50.0f);
			}
		}
		CHECK_EQ(s->launch_logit_softcap, 1);
		for (uint32_t pos = 1u; pos <= 3u; pos++) {
			CHECK_EQ(fx.decode(*hip, pos), 0);
			CHECK_EQ(s->captures, 1);
			CHECK_EQ(s->graph_launches, static_cast<int>(pos) + 1);
			CHECK_EQ(s->launch_logit_softcap, static_cast<int>(pos) + 1);
		}
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}
}

/* HeadScreen top-k: the device ranks raw logits (tanh is monotonic), the host caps the gathered top-k. */
void test_gemma2_head_screen_topk(const std::string &lib, const std::string &hsaco,
                                  mock_hip_state *(*get_state)(), void (*reset_state)())
{
	ScopedGraphEnv off("1");
	reset_state();
	mock_hip_state *st = get_state();
	st->total_vram_bytes = 512ULL << 20;
	st->copy_skip_h2d_data = 1;

	TempFile model;
	write_minimal_qwen3_gguf(model, 64u, GgmlType::F16, 128u, 256u, GgmlType::F16, 65536u);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK(gguf.open(model.path) == 0);
	CHECK(gguf.parse_model_config(cfg) == 0);
	cfg.final_logit_softcap = 30.0f;

	auto hip = create_hip_backend(lib, hsaco);
	CHECK(hip != nullptr);
	hip->set_head_screen_mode(HeadScreenMode::Auto);
	CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0);
	hip->prepare_head_screen(0u);
	CHECK(hip->alloc_state(8u) == 0);
	int32_t tok = 3;
	CHECK(hip->embed_tokens(&tok, 1u) == 0);
	CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 1u) == 0);

	st->copy_log_count = 0;
	CompactLogitRow row{};
	CHECK(hip->final_norm_and_lm_head_topk(1u, true, 2u, &row) == 0);
	/* No dense logit soft-cap kernel: only the gathered rows are capped, on the host. */
	CHECK_EQ(st->launch_logit_softcap, 0);
	void *compact_dev = nullptr;
	for (int c = 0; c < st->copy_log_count; c++) {
		if (st->copy_log[c].kind == MOCK_HIP_COPY_D2H &&
		    st->copy_log[c].bytes == sizeof(CompactLogitRow))
			compact_dev = const_cast<void *>(st->copy_log[c].src);
	}
	CHECK(compact_dev != nullptr);

	/* The mock's gather kernel writes nothing: plant a device-side compact row, then fetch it again. */
	CompactLogitRow planted{};
	planted.count = 3u;
	planted.ids[0] = 11;
	planted.ids[1] = 7;
	planted.ids[2] = 5;
	planted.logits[0] = 100.0f;
	planted.logits[1] = 12.5f;
	planted.logits[2] = -40.0f;
	std::memcpy(compact_dev, &planted, sizeof(planted));
	CompactLogitRow out{};
	CHECK(hip->final_norm_and_lm_head_topk(1u, true, 3u, &out) == 0);
	CHECK_EQ(out.count, 3u);
	CHECK_EQ(out.ids[0], 11);
	CHECK_EQ(out.ids[2], 5);
	for (uint32_t i = 0u; i < 3u; i++)
		CHECK(std::fabs(out.logits[i] - expect_cap(30.0f, planted.logits[i])) < 1e-5f);
	CHECK(out.logits[0] < 30.0f && out.logits[2] > -30.0f);
	/* Entries past `count` are untouched. */
	CHECK(out.logits[3] == 0.0f);

	hip.reset();
	CHECK_EQ(st->active_allocs, 0);
}

/* Gemma 3: QK-norm, 5:1-style SWA ring (window 32 on layer 0), dual local / global RoPE tables, Linear scaling; no soft-cap. */
void test_gemma3(const std::string &lib, const std::string &hsaco, mock_hip_state *(*get_state)(),
                 void (*reset_state)())
{
	ScopedGraphEnv off("1");
	reset_state();
	mock_hip_state *s = get_state();
	Fixture fx;
	fx.lib = lib;
	fx.hsaco = hsaco;
	CHECK(fx.open(Gen::Gemma3));
	const uint32_t L = fx.cfg.n_layers;
	auto hip = fx.backend();
	CHECK(hip != nullptr);

	s->launch_log_count = 0;
	CHECK_EQ(fx.decode(*hip, 0u), 0);
	CHECK_EQ(s->launch_logit_softcap, 0);
	CHECK_EQ(s->launch_vec_scale, 1);
	CHECK_EQ(s->launch_geglu_mul, static_cast<int>(L));
	/* 4 norms per layer, Q-norm and K-norm per layer, plus the output norm. */
	CHECK_EQ(norm_launches(s), 6 * static_cast<int>(L) + 1);

	const auto attn = swa_mock::launches_of(s, "gqa_attention_paged");
	CHECK_EQ(attn.size(), static_cast<size_t>(L));
	CHECK(swa_mock::arg_f32(attn[0]->args[21]) == 1.0f / std::sqrt(24.0f));
	CHECK(swa_mock::arg_f32(attn[0]->args[22]) == 0.0f);
	/* Layer 0 is the sliding-window ring layer, layer 1 the full-attention layer. */
	CHECK_EQ(attn[0]->args[swa_mock::kAttnSliding], 32u);
	CHECK(attn[0]->args[swa_mock::kAttnRing] > 0u);
	CHECK_EQ(attn[1]->args[swa_mock::kAttnSliding], 0u);
	CHECK_EQ(attn[1]->args[swa_mock::kAttnRing], 0u);

	/* Local layers use the local theta table, global layers the Linear-scaled global one. */
	const auto ropes = swa_mock::launches_of(s, "rope_apply");
	CHECK_EQ(ropes.size(), 2u * L);
	CHECK_EQ(ropes[0]->args[swa_mock::kRopeInvFreq], ropes[1]->args[swa_mock::kRopeInvFreq]);
	CHECK_EQ(ropes[2]->args[swa_mock::kRopeInvFreq], ropes[3]->args[swa_mock::kRopeInvFreq]);
	CHECK(ropes[0]->args[swa_mock::kRopeInvFreq] != ropes[2]->args[swa_mock::kRopeInvFreq]);

	hip.reset();
	CHECK_EQ(s->active_allocs, 0);
}

} /* namespace gemma_mock */

void test_hip_mock_gemma_1_2_3(const std::string &lib, const std::string &hsaco,
                               mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(gemma_mock::register_signatures(mock));
	gemma_mock::test_gemma1(lib, hsaco, get_state, reset_state);
	gemma_mock::test_gemma2(lib, hsaco, get_state, reset_state);
	gemma_mock::test_gemma2_head_screen_topk(lib, hsaco, get_state, reset_state);
	gemma_mock::test_gemma3(lib, hsaco, get_state, reset_state);
}

/* -------------------------------------------------------------------------- */
/* Phi-3 / Phi-4 (fused QKV, fused gate_up, partial RoPE, LongRoPE, graphs)  */
/* -------------------------------------------------------------------------- */

namespace phi3_mock
{

void write_phi3_gguf(const std::string &path)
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
	CHECK(w.write(path));
}

bool register_signatures(void *mock)
{
	auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	return set_signature != nullptr && swa_mock::register_swa_signatures(mock) &&
	       set_signature("split_qkv_rows", "ppppuuu") == 0 &&
	       set_signature("geglu_mul_rows_f32", "pppuuuu") == 0;
}

bool check_last_rope_table_h2d(const mock_hip_state *s, const std::vector<float> &expected)
{
	const size_t want_bytes = expected.size() * sizeof(float);
	for (int i = s->copy_log_count - 1; i >= 0; i--) {
		const auto &rec = s->copy_log[i];
		if (rec.kind == MOCK_HIP_COPY_H2D && rec.bytes == want_bytes &&
		    rec.dst != nullptr) {
			const float *got = static_cast<const float *>(rec.dst);
			for (size_t j = 0u; j < expected.size(); j++) {
				if (std::fabs(got[j] - expected[j]) > 1e-6f)
					return false;
			}
			return true;
		}
	}
	return false;
}

} /* namespace phi3_mock */

void test_hip_mock_phi3(const std::string &lib, const std::string &hsaco,
                        mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(phi3_mock::register_signatures(mock));

	TempFile model_tf;
	phi3_mock::write_phi3_gguf(model_tf.path);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(model_tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);
	CHECK(cfg.arch == ArchKind::Phi3);
	CHECK_EQ(cfg.rotary_dim, 8u);
	CHECK(cfg.rope_scaling.type == RopeScalingType::LongRope);
	CHECK_EQ(cfg.rope_scaling.orig_ctx, 64u);

	const uint32_t L = cfg.n_layers;
	const uint32_t q_dim = cfg.n_heads * cfg.head_dim;
	const uint32_t kv_dim = cfg.n_kv_heads * cfg.head_dim;

	std::vector<float> expect_short, expect_long;
	float ms_short = 1.0f, ms_long = 1.0f;
	CHECK_EQ(compute_rope_inv_freq(cfg.rotary_dim, cfg.rope_theta, cfg.rope_scaling,
	                               expect_short, ms_short, 32u),
	         0);
	CHECK_EQ(compute_rope_inv_freq(cfg.rotary_dim, cfg.rope_theta, cfg.rope_scaling,
	                               expect_long, ms_long, 128u),
	         0);

	/* 1. Eager execution: fused QKV, fused gate_up, partial RoPE, LongRoPE short/long switching, batched decode. */
	{
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(gguf, cfg, 0u, L, true, true), 0);

		/* Short regime (max_seq_len = 32 <= orig_ctx = 64). */
		s->copy_log_count = 0;
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{32u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		CHECK(phi3_mock::check_last_rope_table_h2d(s, expect_short));

		s->launch_log_count = 0;
		const std::vector<int32_t> prompt = {1, 2, 3, 4};
		CHECK_EQ(hip->embed_tokens(prompt.data(), 4u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, L, 0u, 0u, 4u), 0);
		const int32_t dec_tok = 5;
		std::vector<float> logits(cfg.vocab_size, 0.0f);
		CHECK_EQ(hip->embed_tokens(&dec_tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, L, 0u, 4u, 1u), 0);
		CHECK_EQ(hip->final_norm_and_lm_head(1u, true, logits.data()), 0);

		CHECK_EQ(s->launch_split_qkv, 2 * static_cast<int>(L));
		CHECK_EQ(swa_mock::launches_of(s, "swiglu_mul").size(), 0u);
		CHECK_EQ(swa_mock::launches_of(s, "geglu_mul").size(), 0u);

		const auto splits = swa_mock::launches_of(s, "split_qkv_rows");
		CHECK_EQ(splits.size(), static_cast<size_t>(2u * L));
		CHECK_EQ(splits[0]->args[4], 4u);
		CHECK_EQ(splits[0]->args[5], q_dim);
		CHECK_EQ(splits[0]->args[6], kv_dim);
		CHECK_EQ(splits[L]->args[4], 1u);

		const auto geglus = swa_mock::launches_of(s, "geglu_mul_rows_f32");
		CHECK_EQ(geglus.size(), static_cast<size_t>(2u * L));
		CHECK_EQ(geglus[0]->args[3], 4u);
		CHECK_EQ(geglus[0]->args[4], cfg.d_ff);
		CHECK_EQ(geglus[0]->args[5], 1u); /* fused = 1 */
		CHECK_EQ(geglus[0]->args[6], 2u); /* mode = 2 (SiLU) */
		CHECK_EQ(geglus[L]->args[3], 1u);

		const auto ropes = swa_mock::launches_of(s, "rope_apply");
		CHECK_EQ(ropes.size(), static_cast<size_t>(4u * L));
		CHECK_EQ(ropes[0]->args[4], cfg.rotary_dim);
		CHECK(std::fabs(swa_mock::arg_f32(ropes[0]->args[swa_mock::kRopeMscale]) -
		                ms_short) < 1e-6f);

		/* Long regime (max_seq_len = 128 > orig_ctx = 64): re-uploads long inv_freq table. */
		s->copy_log_count = 0;
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{128u, 2u, 256u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		CHECK(phi3_mock::check_last_rope_table_h2d(s, expect_long));

		s->launch_log_count = 0;
		const int32_t btoks[2] = {6, 7};
		const BatchItem bitems[2] = {{0u, 0u}, {1u, 0u}};
		CHECK_EQ(hip->reserve_batch_kv_blocks(bitems, 2u), 0);
		CHECK_EQ(hip->embed_tokens(btoks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_batched(0u, L, bitems, 2u), 0);
		CHECK_EQ(swa_mock::launches_of(s, "split_qkv_rows").size(), static_cast<size_t>(L));
		CHECK_EQ(swa_mock::launches_of(s, "geglu_mul_rows_f32").size(),
		         static_cast<size_t>(L));
		CHECK_EQ(swa_mock::launches_of(s, "rope_apply_batched").size(),
		         static_cast<size_t>(2u * L));

		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 2. HIP Graph capture & replay: fused QKV + fused gate_up stay capture-safe, and
	 *    short -> long alloc_state_paged() invalidates & re-captures with ms_long. */
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(gguf, cfg, 0u, L, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{32u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);

		for (uint32_t pos = 0u; pos < 4u; pos++) {
			const int32_t tok = static_cast<int32_t>(pos + 1u);
			std::vector<float> logits(cfg.vocab_size, 0.0f);
			CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, L, 0u, pos, 1u), 0);
			CHECK_EQ(hip->final_norm_and_lm_head(1u, true, logits.data()), 0);
		}
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->graph_launches, 4);
		CHECK_EQ(s->illegal_capture_ops, 0);

		const auto nodes = graph_nodes(s);
		CHECK_EQ(count_kernel(nodes, "split_qkv_rows"), static_cast<int>(L));
		CHECK_EQ(count_kernel(nodes, "geglu_mul_rows_f32"), static_cast<int>(L));
		CHECK_EQ(count_kernel(nodes, "rope_apply_ind"), static_cast<int>(2u * L));
		for (const NodeView &n : nodes) {
			if (n.name == "split_qkv_rows") {
				CHECK_EQ(n.a[4], 1u);
				CHECK_EQ(n.a[5], q_dim);
				CHECK_EQ(n.a[6], kv_dim);
			} else if (n.name == "geglu_mul_rows_f32") {
				CHECK_EQ(n.a[3], 1u);
				CHECK_EQ(n.a[4], cfg.d_ff);
				CHECK_EQ(n.a[5], 1u);
				CHECK_EQ(n.a[6], 2u);
			} else if (n.name == "rope_apply_ind") {
				CHECK_EQ(n.a[4], cfg.head_dim);
				CHECK_EQ(n.a[5], cfg.rotary_dim);
				CHECK(std::fabs(swa_mock::arg_f32(n.a[swa_mock::kRopeIndMscale]) -
				                ms_short) < 1e-6f);
			}
		}

		/* Transition short -> long regime and verify graph invalidation + re-capture with ms_long. */
		s->graph_node_log_count = 0;
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{128u, 2u, 256u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		for (uint32_t pos = 0u; pos < 2u; pos++) {
			const int32_t tok = static_cast<int32_t>(pos + 10u);
			std::vector<float> logits(cfg.vocab_size, 0.0f);
			CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, L, 0u, pos, 1u), 0);
			CHECK_EQ(hip->final_norm_and_lm_head(1u, true, logits.data()), 0);
		}
		CHECK_EQ(s->captures, 2);
		CHECK_EQ(s->graph_launches, 6);
		CHECK_EQ(s->illegal_capture_ops, 0);

		const auto long_nodes = graph_nodes(s);
		CHECK_EQ(count_kernel(long_nodes, "rope_apply_ind"), static_cast<int>(2u * L));
		for (const NodeView &n : long_nodes) {
			if (n.name == "rope_apply_ind") {
				const float *dev = reinterpret_cast<const float *>(
					static_cast<uintptr_t>(n.a[swa_mock::kRopeIndInvFreq]));
				CHECK(dev != nullptr &&
				      std::memcmp(dev, expect_long.data(),
				                  expect_long.size() * sizeof(float)) == 0);
				CHECK(std::fabs(swa_mock::arg_f32(n.a[swa_mock::kRopeIndMscale]) -
				                ms_long) < 1e-6f);
			}
		}

		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
	}
}

namespace gptoss_mock
{

void write_gptoss_gguf(const std::string &path, bool fused_interleaved, bool include_biases)
{
	const uint32_t vocab = 32u, n_layers = 2u, d = 64u, d_ff_exp = 64u;
	const uint32_t nh = 4u, nkv = 2u, hd = 64u;
	const uint32_t n_exp = 4u, top_k = 2u, sw = 16u;
	const uint32_t q_dim = nh * hd;
	const uint32_t kv_dim = nkv * hd;

	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "gpt-oss");
	w.add_u32("gpt-oss.context_length", 1024u);
	w.add_u32("gpt-oss.embedding_length", d);
	w.add_u32("gpt-oss.block_count", n_layers);
	w.add_u32("gpt-oss.feed_forward_length", d_ff_exp);
	w.add_u32("gpt-oss.expert_count", n_exp);
	w.add_u32("gpt-oss.expert_used_count", top_k);
	w.add_u32("gpt-oss.attention.head_count", nh);
	w.add_u32("gpt-oss.attention.head_count_kv", nkv);
	w.add_u32("gpt-oss.attention.key_length", hd);
	w.add_u32("gpt-oss.attention.sliding_window", sw);
	w.add_f32("gpt-oss.attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32("gpt-oss.rope.freq_base", 150000.0f);
	w.add_f32("gpt-oss.swiglu_limit", 7.0f);

	std::mt19937 rng(2026u);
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
		std::vector<float> sinks(nh);
		for (uint32_t h = 0u; h < nh; h++)
			sinks[h] = -0.25f + 0.5f * static_cast<float>(h);
		w.add_f32_tensor(p + "attn_sinks.weight", {nh}, sinks);

		w.add_f32_tensor(p + "ffn_gate_inp.weight", {d, n_exp},
		                 cinder::test_synth::rvec(rng, d * n_exp, 0.1f));
		if (include_biases) {
			w.add_f32_tensor(p + "ffn_gate_inp.bias", {n_exp},
			                 cinder::test_synth::rvec(rng, n_exp, 0.2f));
		}
		if (fused_interleaved) {
			w.add_f32_tensor(
				p + "ffn_gate_up_exps.weight", {d, 2u * d_ff_exp, n_exp},
				cinder::test_synth::rvec(rng, n_exp * 2u * d_ff_exp * d, 0.1f));
			if (include_biases) {
				w.add_f32_tensor(
					p + "ffn_gate_up_exps.bias", {2u * d_ff_exp, n_exp},
					cinder::test_synth::rvec(rng, n_exp * 2u * d_ff_exp, 0.2f));
			}
		} else {
			w.add_f32_tensor(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp},
			                 cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.1f));
			w.add_f32_tensor(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp},
			                 cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.1f));
			if (include_biases) {
				w.add_f32_tensor(
					p + "ffn_gate_exps.bias", {d_ff_exp, n_exp},
					cinder::test_synth::rvec(rng, n_exp * d_ff_exp, 0.2f));
				w.add_f32_tensor(
					p + "ffn_up_exps.bias", {d_ff_exp, n_exp},
					cinder::test_synth::rvec(rng, n_exp * d_ff_exp, 0.2f));
			}
		}
		w.add_f32_tensor(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp},
		                 cinder::test_synth::rvec(rng, n_exp * d * d_ff_exp, 0.1f));
		if (include_biases) {
			w.add_f32_tensor(p + "ffn_down_exps.bias", {d, n_exp},
			                 cinder::test_synth::rvec(rng, n_exp * d, 0.2f));
		}
	}
	CHECK(w.write(path));
}

bool register_signatures(void *mock)
{
	auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	return set_signature != nullptr && swa_mock::register_swa_signatures(mock) &&
	       set_signature("gqa_splitk_reduce", "ppppuuuuuupu") == 0 &&
	       set_signature("moe_router_topk", "pppuuuufuup") == 0 &&
	       set_signature("matmul_f32", "ppppuuuuupu") == 0 &&
	       set_signature("gpt_oss_swiglu", "pppufff") == 0 &&
	       set_signature("gpt_oss_swiglu_fused", "ppuufffu") == 0 &&
	       set_signature("glm5_moe_gather_rows", "pppuu") == 0 &&
	       set_signature("glm5_moe_scatter_add", "ppppuu") == 0;
}

} /* namespace gptoss_mock */

void test_hip_mock_gptoss(const std::string &lib, const std::string &hsaco,
                          mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(gptoss_mock::register_signatures(mock));
	auto function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	CHECK(function_name != nullptr);

	/* 1. gpt_oss_swiglu & gpt_oss_swiglu_fused are required symbols: missing one fails creation cleanly. */
	static const char *const kGptOssKernels[] = {
		"gpt_oss_swiglu",
		"gpt_oss_swiglu_fused",
	};
	reset_state();
	std::vector<int> slots;
	{
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		for (const char *want : kGptOssKernels) {
			int found = -1;
			for (int i = 0; i < get_state()->get_fn_calls; i++) {
				if (std::strcmp(function_name(i), want) == 0)
					found = i;
			}
			CHECK(found >= 0);
			slots.push_back(found);
		}
	}
	for (int slot : slots) {
		reset_state();
		get_state()->fail_get_fn_index = slot;
		CHECK(create_hip_backend(lib, hsaco) == nullptr);
		CHECK_EQ(get_state()->module_unload_count, 1);
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 2. Fused interleaved gpt-oss: FlashAttention prefill, paged decode, Split-K reduce, batched decode,
	 *    router pre-gate bias, softmax-after-top-K, GptOssSwiGlu fused interleaved, and down_exps_bias. */
	TempFile fused_tf;
	gptoss_mock::write_gptoss_gguf(fused_tf.path, /*fused_interleaved=*/true,
	                               /*include_biases=*/true);
	GgufFile fused_gguf;
	ModelConfig fused_cfg;
	CHECK_EQ(fused_gguf.open(fused_tf.path), 0);
	CHECK_EQ(fused_gguf.parse_model_config(fused_cfg), 0);
	CHECK(fused_cfg.arch == ArchKind::GptOss);
	CHECK(fused_cfg.has_attn_sinks);
	CHECK(fused_cfg.moe_softmax_after_topk);
	CHECK(fused_cfg.moe_router_bias_pre_gate);
	CHECK(fused_cfg.moe_gate_up_interleaved);
	CHECK(fused_cfg.ffn_act == FfnActivation::GptOssSwiGlu);

	{
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(fused_gguf, fused_cfg, 0u, fused_cfg.n_layers, true, true),
		         0);
		CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{1024u, 2u, 2048u, KvCacheType::F16,
		                                             KvCacheType::F16}),
		         0);

		/* 2a. 16-token prefill -> FlashAttention d64 with sinks. */
		s->launch_log_count = 0;
		s->launch_gpt_oss_swiglu_fused = 0;
		const std::vector<int32_t> prompt(16u, 2);
		CHECK_EQ(hip->embed_tokens(prompt.data(), 16u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, fused_cfg.n_layers, 0u, 0u, 16u), 0);
		const auto flash_launches =
			swa_mock::launches_of(s, "gqa_attention_paged_flash_d64");
		CHECK_EQ(flash_launches.size(), 2u);
		for (const auto *rec : flash_launches) {
			CHECK(rec->args[21] != 0u);
			CHECK_EQ(rec->args[22], 1u); /* has_sinks */
		}
		CHECK(flash_launches[0]->args[21] !=
		      flash_launches[1]->args[21]); /* per-layer sinks */
		CHECK_EQ(s->launch_gpt_oss_swiglu_fused, 2);

		/* Verify router pre-gate bias, softmax_after_topk, fused interleaved args, and down bias. */
		const auto routers = swa_mock::launches_of(s, "moe_router_topk");
		CHECK_EQ(routers.size(), 2u);
		CHECK_EQ(routers[0]->args[8], 1u); /* softmax_after_topk */
		const auto fused_act = swa_mock::launches_of(s, "gpt_oss_swiglu_fused");
		CHECK_EQ(fused_act.size(), 2u);
		CHECK(std::fabs(swa_mock::arg_f32(fused_act[0]->args[4]) - 7.0f) < 1e-6f);
		CHECK(std::fabs(swa_mock::arg_f32(fused_act[0]->args[5]) - 1.702f) < 1e-5f);
		CHECK(std::fabs(swa_mock::arg_f32(fused_act[0]->args[6]) - 1.0f) < 1e-6f);
		CHECK_EQ(fused_act[0]->args[7], 1u); /* interleaved */

		const auto matmuls = swa_mock::launches_of(s, "matmul_f32");
		int biased_router = 0, biased_gu = 0, biased_down = 0;
		for (const auto *m : matmuls) {
			if (m->args[4] == 16u && m->args[6] == fused_cfg.n_experts &&
			    m->args[8] == 1u)
				biased_router++;
			if (m->args[5] == fused_cfg.d_model &&
			    m->args[6] == 2u * fused_cfg.d_ff_expert && m->args[8] == 1u)
				biased_gu++;
			if (m->args[5] == fused_cfg.d_ff_expert &&
			    m->args[6] == fused_cfg.d_model && m->args[8] == 1u)
				biased_down++;
		}
		CHECK_EQ(biased_router, 2);
		CHECK_EQ(biased_gu, 2);
		CHECK_EQ(biased_down, 2);

		/* 2b. Single-token decode at pos=600 -> layer 0 (SWA=16) single-pass paged, layer 1 (full) Split-K. */
		s->launch_log_count = 0;
		const int32_t tok = 3;
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, fused_cfg.n_layers, 0u, 600u, 1u), 0);
		const auto paged = swa_mock::launches_of(s, "gqa_attention_paged");
		const auto splitk_red = swa_mock::launches_of(s, "gqa_splitk_reduce");
		CHECK_EQ(paged.size(), 1u);
		CHECK_EQ(paged[0]->args[26], 1u); /* has_sinks */
		CHECK_EQ(splitk_red.size(), 1u);
		CHECK_EQ(splitk_red[0]->args[11], 1u); /* has_sinks */
		CHECK(paged[0]->args[25] != splitk_red[0]->args[10]);

		/* 2c. Batched decode -> gqa_attention_paged batched with sinks. */
		s->launch_log_count = 0;
		const int32_t btoks[2] = {4, 5};
		const BatchItem bitems[2] = {{0u, 601u}, {1u, 0u}};
		CHECK_EQ(hip->reserve_batch_kv_blocks(bitems, 2u), 0);
		CHECK_EQ(hip->embed_tokens(btoks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_batched(0u, fused_cfg.n_layers, bitems, 2u), 0);
		const auto b_paged = swa_mock::launches_of(s, "gqa_attention_paged");
		CHECK(!b_paged.empty());
		for (const auto *rec : b_paged)
			CHECK_EQ(rec->args[26], 1u);

		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 3. Split gate/up gpt-oss + ExpertSplit primary/worker with sliced expert biases. */
	TempFile split_tf;
	gptoss_mock::write_gptoss_gguf(split_tf.path, /*fused_interleaved=*/false,
	                               /*include_biases=*/true);
	GgufFile split_gguf;
	ModelConfig split_cfg;
	CHECK_EQ(split_gguf.open(split_tf.path), 0);
	CHECK_EQ(split_gguf.parse_model_config(split_cfg), 0);
	CHECK(!split_cfg.moe_gate_up_interleaved);
	{
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto prim = create_hip_backend(lib, hsaco);
		auto work = create_hip_backend(lib, hsaco);
		CHECK(prim != nullptr && work != nullptr);

		const ExpertSlice ps{0u, 2u, false, false};
		const ExpertSlice ws{2u, 4u, true, false};
		CHECK_EQ(prim->load_model(split_gguf, split_cfg, 0u, split_cfg.n_layers, true, true,
		                          ps),
		         0);
		CHECK_EQ(work->load_model(split_gguf, split_cfg, 0u, split_cfg.n_layers, false,
		                          false, ws),
		         0);
		CHECK_EQ(prim->alloc_state_paged(
				 KvPoolConfig{64u, 2u, 128u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		CHECK_EQ(work->alloc_state(16u), 0);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK_EQ(macrdna_metal_ctx_create(&mctx), 0);
		CHECK_EQ(macrdna_metal_hip_alloc(mctx, work->hip_alloc_fns(), 65536u,
		                                 MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared),
		         0);
		macrdna_metal_buf_info bi{};
		CHECK_EQ(macrdna_metal_buf_get_info(shared, &bi), 0);

		const int32_t tok = 2;
		CHECK_EQ(prim->embed_tokens(&tok, 1u), 0);
		s->launch_log_count = 0;
		s->launch_gpt_oss_swiglu = 0;
		uint32_t remote_active = 0u;
		CHECK_EQ(prim->run_layer_split_moe_begin_slot(0u, 0u, 0u, 1u, 2u, 4u, shared, 0u,
		                                              4096u, true, &remote_active),
		         0);
		CHECK_EQ(prim->run_layer_split_moe_local(0u, 1u), 0);
		CHECK_EQ(s->launch_gpt_oss_swiglu, 1);

		/* Populate route header with local worker expert 3 so worker exercises bias slicing [2,4). */
		MoeRouteHeader hdr{};
		hdr.n_tokens = 1u;
		hdr.top_k = split_cfg.n_experts_used;
		std::memcpy(static_cast<uint8_t *>(bi.cpu_ptr) + 4096u, &hdr, sizeof(hdr));
		int32_t *rids = reinterpret_cast<int32_t *>(static_cast<uint8_t *>(bi.cpu_ptr) +
		                                            4096u + sizeof(hdr));
		float *rwts = reinterpret_cast<float *>(rids + split_cfg.n_experts_used);
		rids[0] = 0;
		rids[1] = 3;
		rwts[0] = 0.4f;
		rwts[1] = 0.6f;

		s->launch_log_count = 0;
		s->launch_gpt_oss_swiglu = 0;
		CHECK_EQ(work->run_moe_experts_from_shared(0u, 1u, shared, 0u, 4096u, 8192u, true),
		         0);
		CHECK_EQ(s->launch_gpt_oss_swiglu, 1);
		const auto split_act = swa_mock::launches_of(s, "gpt_oss_swiglu");
		CHECK_EQ(split_act.size(), 1u);
		CHECK(std::fabs(swa_mock::arg_f32(split_act[0]->args[4]) - 7.0f) < 1e-6f);
		CHECK(std::fabs(swa_mock::arg_f32(split_act[0]->args[5]) - 1.702f) < 1e-5f);
		CHECK(std::fabs(swa_mock::arg_f32(split_act[0]->args[6]) - 1.0f) < 1e-6f);
		CHECK_EQ(prim->run_layer_split_moe_finish(0u, 1u, shared, 8192u, true, true), 0);

		CHECK_EQ(macrdna_metal_buf_destroy(shared), 0);
		macrdna_metal_ctx_destroy(mctx);
		prim.reset();
		work.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 4. HIP Graph behavior:
	 *    4a. Full gpt-oss MoE (limited path) falls back to eager cleanly with 0 illegal_capture_ops.
	 *    4b. Graph-eligible model with has_attn_sinks=true + moe_router_bias_pre_gate + moe_softmax_after_topk
	 *        captures & replays gqa_attention_paged_ind and gqa_splitk_reduce with sinks! */
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(fused_gguf, fused_cfg, 0u, fused_cfg.n_layers, true, true),
		         0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		const int32_t tok = 2;
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, fused_cfg.n_layers, 0u, 0u, 1u), 0);
		CHECK_EQ(s->captures, 0);
		CHECK_EQ(s->illegal_capture_ops, 0);
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}
	{
		ScopedGraphEnv on(nullptr);
		TempFile sink_tf;
		gptoss_mock::write_gptoss_gguf(sink_tf.path, /*fused_interleaved=*/false,
		                               /*include_biases=*/false);
		GgufFile sink_gguf;
		ModelConfig sink_cfg;
		CHECK_EQ(sink_gguf.open(sink_tf.path), 0);
		CHECK_EQ(sink_gguf.parse_model_config(sink_cfg), 0);
		/* Keep has_attn_sinks + moe_softmax_after_topk, use standard SwiGLU without biases/limit
		 * so the MoE layers stay graph-eligible and capture gqa_attention_paged_ind with sinks. */
		sink_cfg.ffn_act = FfnActivation::SwiGlu;
		sink_cfg.swiglu_limit = 0.0f;
		sink_cfg.moe_router_bias_pre_gate = false;
		sink_cfg.moe_gate_up_interleaved = false;

		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(sink_gguf, sink_cfg, 0u, sink_cfg.n_layers, true, true),
		         0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		for (uint32_t p = 0u; p < 3u; p++) {
			const int32_t tok = static_cast<int32_t>(p + 1u);
			CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, sink_cfg.n_layers, 0u, p, 1u), 0);
		}
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->graph_launches, 3);
		CHECK_EQ(s->illegal_capture_ops, 0);
		const auto nodes = graph_nodes(s);
		int ind_sinks = 0, rtr_satk = 0;
		for (const auto &n : nodes) {
			if (n.name == "gqa_attention_paged_ind") {
				CHECK(n.a[21] != 0u);
				CHECK_EQ(n.a[22], 1u); /* has_sinks */
				ind_sinks++;
			} else if (n.name == "moe_router_topk") {
				CHECK_EQ(n.a[8], 1u); /* softmax_after_topk */
				rtr_satk++;
			}
		}
		CHECK_EQ(ind_sinks, 2);
		CHECK_EQ(rtr_satk, 2);
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
	}

	/* 5. Injection OOM during gpt-oss load leaves zero leaks. */
	reset_state();
	int load_mallocs = 0;
	{
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		const int base_m = get_state()->malloc_count;
		CHECK_EQ(hip->load_model(fused_gguf, fused_cfg, 0u, fused_cfg.n_layers, true, true),
		         0);
		load_mallocs = get_state()->malloc_count - base_m;
	}
	CHECK(load_mallocs > 10);
	for (int k = 0; k < load_mallocs; k += std::max(1, load_mallocs / 8)) {
		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		get_state()->fail_malloc_after = k;
		CHECK(hip->load_model(fused_gguf, fused_cfg, 0u, fused_cfg.n_layers, true, true) !=
		      0);
		get_state()->fail_malloc_after = -1;
		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}
}

namespace llama4_mock
{

void write_llama4_gguf(const std::string &path, uint32_t top_k = 1u, bool fused_exps = true,
                       bool with_swiglu_limit = false)
{
	const uint32_t vocab = 32u, n_layers = 4u, d = 64u, d_ff = 96u, d_ff_exp = 64u;
	const uint32_t nh = 4u, nkv = 2u, hd = 64u;
	const uint32_t n_exp = 4u, chunk_w = 4u;
	const uint32_t q_dim = nh * hd;
	const uint32_t kv_dim = nkv * hd;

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
	w.add_u32("llama4.attention.sliding_window", chunk_w);
	w.add_u32("llama4.no_rope_layer_interval", 4u);
	w.add_u32("llama4.interleave_moe_layer_step", 2u);
	w.add_u32("llama4.use_qk_norm", 1u);
	w.add_f32("llama4.attention.layer_norm_rms_epsilon", 1e-5f);
	w.add_f32("llama4.rope.freq_base", 500000.0f);
	w.add_f32("llama4.attention.temperature_tuning_scale", 0.1f);
	w.add_f32("llama4.attention.temperature_tuning_floor_scale", 8192.0f);
	if (with_swiglu_limit)
		w.add_f32("llama4.swiglu_limit", 6.0f);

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
			if (fused_exps) {
				w.add_f32_tensor(p + "ffn_gate_up_exps.weight",
				                 {d, 2u * d_ff_exp, n_exp},
				                 cinder::test_synth::rvec(
							 rng, n_exp * 2u * d_ff_exp * d, 0.1f));
			} else {
				w.add_f32_tensor(
					p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp},
					cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.1f));
				w.add_f32_tensor(
					p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp},
					cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.1f));
			}
			w.add_f32_tensor(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp},
			                 cinder::test_synth::rvec(rng, n_exp * d * d_ff_exp, 0.1f));
			w.add_f32_tensor(p + "ffn_gate_shexp.weight", {d, d_ff_exp},
			                 cinder::test_synth::rvec(rng, d * d_ff_exp, 0.1f));
			w.add_f32_tensor(p + "ffn_up_shexp.weight", {d, d_ff_exp},
			                 cinder::test_synth::rvec(rng, d * d_ff_exp, 0.1f));
			w.add_f32_tensor(p + "ffn_down_shexp.weight", {d_ff_exp, d},
			                 cinder::test_synth::rvec(rng, d_ff_exp * d, 0.1f));
		} else {
			w.add_f32_tensor(p + "ffn_gate.weight", {d, d_ff},
			                 cinder::test_synth::rvec(rng, d * d_ff, 0.1f));
			w.add_f32_tensor(p + "ffn_up.weight", {d, d_ff},
			                 cinder::test_synth::rvec(rng, d * d_ff, 0.1f));
			w.add_f32_tensor(p + "ffn_down.weight", {d_ff, d},
			                 cinder::test_synth::rvec(rng, d_ff * d, 0.1f));
		}
	}
	CHECK(w.write(path));
}

bool register_signatures(void *mock)
{
	auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	return set_signature != nullptr && gptoss_mock::register_signatures(mock) &&
	       set_signature("rmsnorm", "pppuufu") == 0 &&
	       set_signature("q_temp_scale", "ppuuuuufff") == 0 &&
	       set_signature("moe_scale_x_slots", "pppuuu") == 0 &&
	       set_signature("moe_sum_slots", "ppuuu") == 0 &&
	       set_signature("moe_scale_rows", "pppuuu") == 0;
}

} /* namespace llama4_mock */

void test_hip_mock_llama4(const std::string &lib, const std::string &hsaco,
                          mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(llama4_mock::register_signatures(mock));
	auto function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	CHECK(function_name != nullptr);

	/* 1. New required kernels fail backend creation cleanly when absent from HSACO. */
	static const char *const kRequiredKernels[] = {
		"q_temp_scale",
		"moe_scale_x_slots",
		"moe_sum_slots",
		"moe_scale_rows",
	};
	reset_state();
	std::vector<int> slots;
	{
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		for (const char *want : kRequiredKernels) {
			int found = -1;
			for (int i = 0; i < get_state()->get_fn_calls; i++) {
				if (std::strcmp(function_name(i), want) == 0)
					found = i;
			}
			CHECK(found >= 0);
			slots.push_back(found);
		}
	}
	for (int slot : slots) {
		reset_state();
		get_state()->fail_get_fn_index = slot;
		CHECK(create_hip_backend(lib, hsaco) == nullptr);
		CHECK_EQ(get_state()->module_unload_count, 1);
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 2. Llama 4 4-layer interleaved Maverick-style model (top_k=1, fused experts):
	 *    L0: RoPE + chunked(4) + dense FFN
	 *    L1: RoPE + chunked(4) + MoE (sigmoid + moe_scale_input) + shexp
	 *    L2: RoPE + chunked(4) + dense FFN
	 *    L3: NoPE + full + temp_scale + MoE (sigmoid + moe_scale_input) + shexp */
	TempFile l4_tf;
	llama4_mock::write_llama4_gguf(l4_tf.path, /*top_k=*/1u, /*fused_exps=*/true,
	                               /*with_swiglu_limit=*/false);
	GgufFile l4_gguf;
	ModelConfig l4_cfg;
	CHECK_EQ(l4_gguf.open(l4_tf.path), 0);
	CHECK_EQ(l4_gguf.parse_model_config(l4_cfg), 0);
	CHECK(l4_cfg.arch == ArchKind::Llama4);
	CHECK(l4_cfg.swa_is_chunked);
	CHECK(l4_cfg.qk_norm_weightless);
	CHECK(l4_cfg.moe_router_sigmoid);
	CHECK(l4_cfg.moe_scale_input);
	CHECK(l4_cfg.attn_temp_nope_only);
	CHECK_EQ(l4_cfg.moe_layer_count(), 2u);
	CHECK(l4_cfg.has_any_dense_ffn_layer());

	{
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(l4_gguf, l4_cfg, 0u, l4_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{16384u, 2u, 32768u, KvCacheType::F16,
		                                             KvCacheType::F16}),
		         0);

		/* 2a. 16-token prefill: iRoPE (6 rope_apply), post-RoPE unit QK-norm (6 weightless rmsnorm
		 *     after rope_apply), Q temp scaling on NoPE layer 3 only, chunked FlashAttention,
		 *     sigmoid moe_router_topk, and grouped moe_scale_rows. */
		s->launch_log_count = 0;
		s->launch_q_temp_scale = 0;
		s->launch_moe_scale_rows = 0;
		const std::vector<int32_t> prompt(16u, 2);
		CHECK_EQ(hip->embed_tokens(prompt.data(), 16u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, l4_cfg.n_layers, 0u, 0u, 16u), 0);

		const auto ropes = swa_mock::launches_of(s, "rope_apply");
		CHECK_EQ(ropes.size(), 6u); /* Q & K on layers 0, 1, 2; skipped on layer 3 (NoPE) */

		/* Post-RoPE weightless QK-norm: 6 rmsnorm launches with w == 0, each strictly after its rope_apply. */
		std::vector<int> rope_idx, unit_qk_idx;
		for (int i = 0; i < s->launch_log_count; i++) {
			const auto &rec = s->launch_log[i];
			if (std::strcmp(rec.name, "rope_apply") == 0)
				rope_idx.push_back(i);
			else if (std::strcmp(rec.name, "rmsnorm") == 0 && rec.args[1] == 0u)
				unit_qk_idx.push_back(i);
		}
		CHECK_EQ(rope_idx.size(), 6u);
		CHECK_EQ(unit_qk_idx.size(), 6u);
		for (size_t i = 0u; i < 6u; i++)
			CHECK(unit_qk_idx[i] > rope_idx[i]);

		CHECK_EQ(s->launch_q_temp_scale, 1);
		const auto qtemps = swa_mock::launches_of(s, "q_temp_scale");
		CHECK_EQ(qtemps.size(), 1u);
		CHECK_EQ(qtemps[0]->args[2], 16u); /* n_tokens */
		CHECK_EQ(qtemps[0]->args[5], 0u);  /* pos_base */
		CHECK_EQ(qtemps[0]->args[6], 0u);  /* is_batched */
		CHECK(std::fabs(swa_mock::arg_f32(qtemps[0]->args[7]) - 0.1f) < 1e-6f);
		CHECK(std::fabs(swa_mock::arg_f32(qtemps[0]->args[8]) - 8192.0f) < 1e-3f);

		const auto flash = swa_mock::launches_of(s, "gqa_attention_paged_flash_d64");
		CHECK_EQ(flash.size(), 4u);
		for (size_t l = 0u; l < 4u; l++) {
			CHECK_EQ(flash[l]->args[19], (l < 3u) ? 4u : 0u); /* sliding_window */
			CHECK_EQ(flash[l]->args[23], 1u);                 /* swa_is_chunked */
		}

		const auto routers = swa_mock::launches_of(s, "moe_router_topk");
		CHECK_EQ(routers.size(), 2u);
		for (const auto *r : routers)
			CHECK_EQ(r->args[9], 1u); /* sigmoid == 1 */
		CHECK_EQ(s->launch_moe_scale_rows,
		         2); /* grouped prefill scales sorted_x on both MoE layers */

		/* 2b. Single-token eager decode at pos = 8192 (chunked single-pass on L0..L2, Split-K on L3)
		 *     exercises eager moe_scale_x_slots + swa_is_chunked on paged & splitk + q_temp_scale. */
		s->launch_log_count = 0;
		s->launch_q_temp_scale = 0;
		s->launch_moe_scale_x_slots = 0;
		const int32_t tok = 3;
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, l4_cfg.n_layers, 0u, 8192u, 1u), 0);
		CHECK_EQ(swa_mock::launches_of(s, "rope_apply").size(), 6u);
		CHECK_EQ(s->launch_q_temp_scale, 1);
		const auto d_qtemp = swa_mock::launches_of(s, "q_temp_scale");
		CHECK_EQ(d_qtemp[0]->args[5], 8192u); /* pos_base */
		CHECK_EQ(s->launch_moe_scale_x_slots, 2);
		const auto d_paged = swa_mock::launches_of(s, "gqa_attention_paged");
		CHECK_EQ(d_paged.size(), 3u);
		for (const auto *p : d_paged)
			CHECK_EQ(p->args[27], 1u); /* swa_is_chunked */
		const auto d_splitk_gqa =
			swa_mock::launches_of(s, "gqa_attention_paged_splitk_gqa");
		const auto d_splitk = swa_mock::launches_of(s, "gqa_attention_paged_splitk");
		CHECK(d_splitk_gqa.size() + d_splitk.size() >= 1u);
		for (const auto *sk : d_splitk_gqa)
			CHECK_EQ(sk->args[25], 1u); /* swa_is_chunked */
		for (const auto *sk : d_splitk)
			CHECK_EQ(sk->args[25], 1u); /* swa_is_chunked */

		/* 2c. Batched decode: rope_apply_batched skipped on L3, weightless QK-norm on L0..L2,
		 *     q_temp_scale batched on L3 with batch_positions_buf_, swa_is_chunked on paged. */
		s->launch_log_count = 0;
		s->launch_q_temp_scale = 0;
		const int32_t btoks[2] = {4, 5};
		const BatchItem bitems[2] = {{0u, 8193u}, {1u, 0u}};
		CHECK_EQ(hip->reserve_batch_kv_blocks(bitems, 2u), 0);
		CHECK_EQ(hip->embed_tokens(btoks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_batched(0u, l4_cfg.n_layers, bitems, 2u), 0);
		CHECK_EQ(swa_mock::launches_of(s, "rope_apply_batched").size(), 6u);
		CHECK_EQ(s->launch_q_temp_scale, 1);
		const auto b_qtemp = swa_mock::launches_of(s, "q_temp_scale");
		CHECK_EQ(b_qtemp[0]->args[6], 1u); /* is_batched */
		CHECK(b_qtemp[0]->args[1] != 0u);  /* batch_positions_buf_ */
		const auto b_paged = swa_mock::launches_of(s, "gqa_attention_paged");
		CHECK(!b_paged.empty());
		for (const auto *p : b_paged)
			CHECK_EQ(p->args[27], 1u);

		/* 2d. Scope capture with interleaved dense/MoE: n_moe_layers == 2 (not 3),
		 *     layer 1 writes moe_idx=0 and layer 3 writes moe_idx=1. */
		scope::ScopePlan sp{};
		sp.flags = scope::kScopeCaptureRouting;
		scope::ScopeStepCapture sc{};
		CHECK(hip->scope_capability() != nullptr);
		hip->scope_capability()->set_scope_context(&sp, &sc);
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, l4_cfg.n_layers, 0u, 8194u, 1u), 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(sc.n_moe_layers, 2u);
		CHECK_EQ(sc.expert_k, 1u);
		CHECK_EQ(sc.expert_ids.size(), 2u);

		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 3. HIP Graph capture & replay for Llama 4:
	 *    Stays graph-eligible (captures == 1, graph_launches == 3, illegal_capture_ops == 0),
	 *    skips rope_apply_ind on NoPE L3, captures weightless QK-norm after rope_apply_ind on L0..L2,
	 *    captures q_temp_scale_ind on L3, gqa_attention_paged_ind with swa_is_chunked=1,
	 *    moe_router_topk with sigmoid=1, and moe_scale_x_slots. */
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(l4_gguf, l4_cfg, 0u, l4_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		for (uint32_t p = 0u; p < 3u; p++) {
			const int32_t tok = static_cast<int32_t>(p + 1u);
			CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, l4_cfg.n_layers, 0u, p, 1u), 0);
		}
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->graph_launches, 3);
		CHECK_EQ(s->illegal_capture_ops, 0);
		const auto nodes = graph_nodes(s);
		int rope_ind = 0, unit_qk = 0, qtemp_ind = 0, paged_ind = 0, rtr_sig = 0,
		    scale_slots = 0;
		for (const auto &n : nodes) {
			if (n.name == "rope_apply_ind") {
				rope_ind++;
			} else if (n.name == "rmsnorm" && n.a[1] == 0u) {
				unit_qk++;
			} else if (n.name == "q_temp_scale_ind") {
				qtemp_ind++;
				CHECK(n.a[1] != 0u); /* d_step_args_ */
			} else if (n.name == "gqa_attention_paged_ind") {
				paged_ind++;
				CHECK_EQ(n.a[23], 1u); /* swa_is_chunked */
			} else if (n.name == "moe_router_topk") {
				CHECK_EQ(n.a[9], 1u); /* sigmoid */
				rtr_sig++;
			} else if (n.name == "moe_scale_x_slots") {
				scale_slots++;
			}
		}
		CHECK_EQ(rope_ind, 6);
		CHECK_EQ(unit_qk, 6);
		CHECK_EQ(qtemp_ind, 1);
		CHECK_EQ(paged_ind, 4);
		CHECK_EQ(rtr_sig, 2);
		CHECK_EQ(scale_slots, 2);
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
	}

	/* 4. Mistral 3 all-layer temperature scaling (attn_temp_nope_only == false):
	 *    RoPE + q_temp_scale (eager & _ind) run on ALL 4 layers. */
	{
		ModelConfig m3_cfg = l4_cfg;
		m3_cfg.arch = ArchKind::Mistral;
		m3_cfg.layer_use_rope.clear();
		m3_cfg.qk_norm_weightless = false;
		m3_cfg.swa_is_chunked = false;
		m3_cfg.attn_temp_pos_offset = 0.0f;
		m3_cfg.attn_temp_nope_only = false;

		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(l4_gguf, m3_cfg, 0u, m3_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		const int32_t tok = 2;
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, m3_cfg.n_layers, 0u, 0u, 1u), 0);
		CHECK_EQ(s->captures, 1);
		const auto nodes = graph_nodes(s);
		int rope_ind = 0, qtemp_ind = 0;
		for (const auto &n : nodes) {
			if (n.name == "rope_apply_ind")
				rope_ind++;
			else if (n.name == "q_temp_scale_ind")
				qtemp_ind++;
		}
		CHECK_EQ(rope_ind, 8);  /* Q & K on all 4 layers */
		CHECK_EQ(qtemp_ind, 4); /* Q temp scale on all 4 layers */
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 5. top_k > 1 + split gate/up + limited path (swiglu_limit > 0) + ExpertSplit on interleaved dense/MoE. */
	TempFile split_tf;
	llama4_mock::write_llama4_gguf(split_tf.path, /*top_k=*/2u, /*fused_exps=*/false,
	                               /*with_swiglu_limit=*/true);
	GgufFile split_gguf;
	ModelConfig split_cfg;
	CHECK_EQ(split_gguf.open(split_tf.path), 0);
	CHECK_EQ(split_gguf.parse_model_config(split_cfg), 0);
	split_cfg.swiglu_limit = 7.0f;
	CHECK(split_cfg.moe_scale_input);
	CHECK(split_cfg.swiglu_limit > 0.0f);

	{
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto prim = create_hip_backend(lib, hsaco);
		auto work = create_hip_backend(lib, hsaco);
		CHECK(prim != nullptr && work != nullptr);

		const ExpertSlice ps{0u, 2u, false, false};
		const ExpertSlice ws{2u, 4u, true, false};
		CHECK_EQ(prim->load_model(split_gguf, split_cfg, 0u, split_cfg.n_layers, true, true,
		                          ps),
		         0);
		CHECK_EQ(work->load_model(split_gguf, split_cfg, 0u, split_cfg.n_layers, false,
		                          false, ws),
		         0);
		CHECK_EQ(prim->alloc_state_paged(
				 KvPoolConfig{64u, 2u, 128u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		CHECK_EQ(work->alloc_state(16u), 0);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK_EQ(macrdna_metal_ctx_create(&mctx), 0);
		CHECK_EQ(macrdna_metal_hip_alloc(mctx, work->hip_alloc_fns(), 65536u,
		                                 MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared),
		         0);
		macrdna_metal_buf_info bi{};
		CHECK_EQ(macrdna_metal_buf_get_info(shared, &bi), 0);

		/* Dense layer 0: remote_active == 0, local runs dense FFN, worker refuses dense layer. */
		const int32_t tok = 2;
		CHECK_EQ(prim->embed_tokens(&tok, 1u), 0);
		uint32_t remote_active = 99u;
		CHECK_EQ(prim->run_layer_split_moe_begin_slot(0u, 0u, 0u, 1u, 2u, 4u, shared, 0u,
		                                              4096u, true, &remote_active),
		         0);
		CHECK_EQ(remote_active, 0u);
		CHECK_EQ(prim->run_layer_split_moe_local(0u, 1u), 0);
		CHECK_EQ(prim->run_layer_split_moe_finish(0u, 1u, shared, 8192u, false, true), 0);
		CHECK_EQ(work->run_moe_experts_from_shared(0u, 1u, shared, 0u, 4096u, 8192u, true),
		         -EINVAL);

		/* MoE layer 1 (limited path due to swiglu_limit > 0): primary + worker both invoke moe_scale_rows. */
		CHECK_EQ(prim->run_layer_split_moe_begin_slot(1u, 0u, 0u, 1u, 2u, 4u, shared, 0u,
		                                              4096u, true, &remote_active),
		         0);
		MoeRouteHeader hdr{};
		hdr.n_tokens = 1u;
		hdr.top_k = split_cfg.n_experts_used;
		std::memcpy(static_cast<uint8_t *>(bi.cpu_ptr) + 4096u, &hdr, sizeof(hdr));
		int32_t *rids = reinterpret_cast<int32_t *>(static_cast<uint8_t *>(bi.cpu_ptr) +
		                                            4096u + sizeof(hdr));
		float *rwts = reinterpret_cast<float *>(rids + split_cfg.n_experts_used);
		rids[0] = 0;
		rids[1] = 3;
		rwts[0] = 0.4f;
		rwts[1] = 0.6f;

		s->launch_moe_scale_rows = 0;
		CHECK_EQ(work->run_moe_experts_from_shared(1u, 1u, shared, 0u, 4096u, 8192u, true),
		         0);
		CHECK_EQ(s->launch_moe_scale_rows, 1); /* pre-scaled gathered input once */
		CHECK_EQ(prim->run_layer_split_moe_finish(1u, 1u, shared, 8192u, true, true), 0);

		CHECK_EQ(macrdna_metal_buf_destroy(shared), 0);
		macrdna_metal_ctx_destroy(mctx);
		prim.reset();
		work.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 6. top_k=2 eager non-limited (moe_scale_x_slots + moe_sum_slots) + OOM zero-leak teardown. */
	{
		ModelConfig tk2_cfg = split_cfg;
		tk2_cfg.swiglu_limit = 0.0f;
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(split_gguf, tk2_cfg, 0u, tk2_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		const int32_t tok = 2;
		s->launch_moe_scale_x_slots = 0;
		s->launch_moe_sum_slots = 0;
		CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, tk2_cfg.n_layers, 0u, 0u, 1u), 0);
		CHECK_EQ(s->launch_moe_scale_x_slots, 2);
		CHECK_EQ(s->launch_moe_sum_slots, 2);
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* OOM during Llama 4 load_model and ensure_scratch (moe_scale_input buffers) leaves zero leaks. */
	reset_state();
	int load_mallocs = 0;
	{
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		const int base_m = get_state()->malloc_count;
		CHECK_EQ(hip->load_model(l4_gguf, l4_cfg, 0u, l4_cfg.n_layers, true, true), 0);
		load_mallocs = get_state()->malloc_count - base_m;
	}
	CHECK(load_mallocs > 10);
	for (int k = 0; k < load_mallocs; k += std::max(1, load_mallocs / 8)) {
		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		get_state()->fail_malloc_after = k;
		CHECK(hip->load_model(l4_gguf, l4_cfg, 0u, l4_cfg.n_layers, true, true) != 0);
		get_state()->fail_malloc_after = -1;
		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}
	{
		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(l4_gguf, l4_cfg, 0u, l4_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		const int32_t tok = 1;
		get_state()->fail_malloc_after = 12; /* mid-way through ensure_scratch */
		CHECK_EQ(hip->embed_tokens(&tok, 1u), -ENOMEM);
		get_state()->fail_malloc_after = -1;
		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}
}

namespace gemma4_mock
{

bool register_signatures(void *mock)
{
	auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	return set_signature != nullptr && gptoss_mock::register_signatures(mock) &&
	       set_signature("rmsnorm_unit_scale", "pppuuff") == 0 &&
	       set_signature("gelu_tanh_mul", "ppuuuu") == 0 &&
	       set_signature("geglu_mul", "pppu") == 0 && set_signature("vec_scale", "pQf") == 0;
}

void write_e2b_gguf(const std::string &path, bool ple_3d = false)
{
	/*
	 * 4-layer Gemma 4 E2B/E4B-style model:
	 *   L0: SWA (hd=256, n_kv_heads=2, d_ff=128)
	 *   L1: Full global (hd=512, n_kv_heads=1, d_ff=128, k_eq_v=true)
	 *   L2: SWA shared KV from L0 (hd=256, n_kv_heads=2, double-wide d_ff=256)
	 *   L3: Full shared KV from L1 (hd=512, n_kv_heads=1, double-wide d_ff=256, k_eq_v=true)
	 *   + weightless v_norm, proportional global RoPE, layer_output_scale, stateless token PLE
	 */
	const uint32_t d = 128u;
	const uint32_t nh = 4u;
	const uint32_t swa_hd = 256u;
	const uint32_t full_hd = 512u;
	const uint32_t ple_dim = 16u;
	const uint32_t vocab = 32u;
	const uint32_t ple_vocab = 24u;
	const uint32_t n_layers = 4u;
	std::mt19937 rng(4242u);

	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "gemma4");
	w.add_u32("gemma4.block_count", n_layers);
	w.add_u32("gemma4.context_length", 128u);
	w.add_u32("gemma4.embedding_length", d);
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
	w.add_f32("gemma4.final_logit_softcapping", 30.0f);

	w.add_f32_tensor("token_embd.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));
	w.add_f32_tensor("output_norm.weight", {d}, std::vector<float>(d, 1.0f));
	w.add_f32_tensor("output.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, d * vocab, 0.1f));

	/* Proportional RoPE frequencies: partial_rotary_factor=0.25 on full_hd=512 (half=256). */
	std::vector<float> rf(full_hd / 2u, 0.0f);
	const uint32_t rot_pairs = (full_hd / 2u) / 4u;
	for (uint32_t i = 0u; i < rot_pairs; i++)
		rf[i] = std::pow(1000000.0f, static_cast<float>(i) / static_cast<float>(rot_pairs));
	w.add_f32_tensor("rope_freqs.weight", {full_hd / 2u}, rf);

	if (ple_3d) {
		w.add_f32_tensor(
			"per_layer_token_embd.weight", {ple_dim, n_layers, ple_vocab},
			cinder::test_synth::rvec(rng, n_layers * ple_dim * ple_vocab, 0.1f));
		w.add_f32_tensor("per_layer_model_proj.weight", {d, ple_dim, n_layers},
		                 cinder::test_synth::rvec(rng, d * n_layers * ple_dim, 0.1f));
	} else {
		w.add_f32_tensor(
			"per_layer_token_embd.weight", {n_layers * ple_dim, ple_vocab},
			cinder::test_synth::rvec(rng, n_layers * ple_dim * ple_vocab, 0.1f));
		w.add_f32_tensor("per_layer_model_proj.weight", {d, n_layers * ple_dim},
		                 cinder::test_synth::rvec(rng, d * n_layers * ple_dim, 0.1f));
	}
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
		w.add_f32_tensor(p + "attn_post_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_post_norm.weight", {d}, std::vector<float>(d, 1.0f));

		w.add_f32_tensor(p + "attn_q.weight", {d, nh * hd},
		                 cinder::test_synth::rvec(rng, d * nh * hd, 0.05f));
		w.add_f32_tensor(p + "attn_q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		if (owns_kv) {
			w.add_f32_tensor(p + "attn_k.weight", {d, kvh * hd},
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
		                 std::vector<float>(1u, 0.75f));
	}
	CHECK(w.write(path));
}

void write_26b_moe_gguf(const std::string &path, bool fused_exps)
{
	/* 2-layer Gemma 4 26B-A4B MoE + parallel dense GeGLU:
	 *   L0: SWA (hd=256, n_kv_heads=2)
	 *   L1: Full (hd=256, n_kv_heads=1, k_eq_v=true) */
	const uint32_t d = 128u;
	const uint32_t nh = 4u;
	const uint32_t hd = 256u;
	const uint32_t d_ff = 128u;
	const uint32_t d_ff_exp = 64u;
	const uint32_t n_exp = 4u;
	const uint32_t vocab = 32u;
	std::mt19937 rng(4343u);

	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "gemma4");
	w.add_u32("gemma4.block_count", 2u);
	w.add_u32("gemma4.context_length", 128u);
	w.add_u32("gemma4.embedding_length", d);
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
		w.add_f32_tensor(p + "attn_post_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "ffn_post_norm.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "post_ffw_norm_1.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "pre_ffw_norm_2.weight", {d}, std::vector<float>(d, 1.0f));
		w.add_f32_tensor(p + "post_ffw_norm_2.weight", {d}, std::vector<float>(d, 1.0f));

		w.add_f32_tensor(p + "attn_q.weight", {d, nh * hd},
		                 cinder::test_synth::rvec(rng, d * nh * hd, 0.05f));
		w.add_f32_tensor(p + "attn_q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		w.add_f32_tensor(p + "attn_k.weight", {d, kvh * hd},
		                 cinder::test_synth::rvec(rng, d * kvh * hd, 0.05f));
		w.add_f32_tensor(p + "attn_k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		if (is_swa) {
			w.add_f32_tensor(p + "attn_v.weight", {d, kvh * hd},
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
		w.add_f32_tensor(p + "ffn_gate_inp.scale", {d}, std::vector<float>(d, 0.5f));
		w.add_f32_tensor(p + "ffn_down_exps.scale", {n_exp},
		                 std::vector<float>(n_exp, 1.25f));
		if (fused_exps) {
			w.add_f32_tensor(
				p + "ffn_gate_up_exps.weight", {d, 2u * d_ff_exp, n_exp},
				cinder::test_synth::rvec(rng, n_exp * 2u * d_ff_exp * d, 0.05f));
		} else {
			w.add_f32_tensor(
				p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp},
				cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.05f));
			w.add_f32_tensor(
				p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp},
				cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.05f));
		}
		w.add_f32_tensor(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp},
		                 cinder::test_synth::rvec(rng, n_exp * d * d_ff_exp, 0.05f));
		w.add_f32_tensor(p + "layer_output_scale.weight", {1u},
		                 std::vector<float>(1u, 0.5f));
	}
	CHECK(w.write(path));
}

} /* namespace gemma4_mock */

void test_hip_mock_gemma4(const std::string &lib, const std::string &hsaco,
                          mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(gemma4_mock::register_signatures(mock));
	auto function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	CHECK(function_name != nullptr);

	/* 1. Missing required Gemma 4 kernels fail cleanly with zero leaks. */
	static const char *const kRequiredKernels[] = {
		"rmsnorm_unit_scale",
		"gelu_tanh_mul",
	};
	reset_state();
	std::vector<int> slots;
	{
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		for (const char *want : kRequiredKernels) {
			int found = -1;
			for (int i = 0; i < get_state()->get_fn_calls; i++) {
				if (std::strcmp(function_name(i), want) == 0)
					found = i;
			}
			CHECK(found >= 0);
			slots.push_back(found);
		}
	}
	for (int slot : slots) {
		reset_state();
		get_state()->fail_get_fn_index = slot;
		CHECK(create_hip_backend(lib, hsaco) == nullptr);
		CHECK_EQ(get_state()->module_unload_count, 1);
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 2. E2B/E4B synthetic test: hd=512 (non-flash paged GQA), KV sharing, k_eq_v, token PLE, Graph capture. */
	TempFile e2b_tf;
	gemma4_mock::write_e2b_gguf(e2b_tf.path);
	GgufFile e2b_gguf;
	ModelConfig e2b_cfg;
	CHECK_EQ(e2b_gguf.open(e2b_tf.path), 0);
	CHECK_EQ(e2b_gguf.parse_model_config(e2b_cfg), 0);
	CHECK(e2b_cfg.arch == ArchKind::Gemma4);
	CHECK_EQ(e2b_cfg.max_head_dim(), 512u);
	CHECK(e2b_cfg.attention_k_eq_v);
	CHECK(e2b_cfg.has_v_norm_weightless);
	CHECK(e2b_cfg.has_gemma4_ple());
	CHECK(e2b_cfg.has_layer_scalar);
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(e2b_gguf, e2b_cfg, 0u, e2b_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);

		/* Missing set_ple_tokens must be rejected. */
		const int32_t prefill_toks[3] = {1, 2, 3};
		CHECK_EQ(hip->embed_tokens(prefill_toks, 3u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, e2b_cfg.n_layers, 0u, 0u, 3u), -EINVAL);

		/* Prefill with PLE tokens. */
		get_state()->launch_gqa_paged = 0;
		get_state()->launch_gqa_paged_splitk = 0;
		get_state()->launch_gelu_tanh_mul = 0;
		get_state()->launch_geglu_mul = 0;
		get_state()->launch_vec_scale = 0;
		CHECK_EQ(hip->set_ple_tokens_slot(0u, prefill_toks, 0u, 3u), 0);
		CHECK_EQ(hip->embed_tokens(prefill_toks, 3u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, e2b_cfg.n_layers, 0u, 0u, 3u), 0);
		std::vector<float> logits(e2b_cfg.vocab_size, 0.0f);
		CHECK_EQ(hip->final_norm_and_lm_head(3u, true, logits.data()), 0);
		CHECK(get_state()->launch_gqa_paged + get_state()->launch_gqa_paged_splitk > 0);
		CHECK_EQ(get_state()->launch_gelu_tanh_mul, 4);
		CHECK(get_state()->launch_geglu_mul >= 4);
		CHECK(get_state()->launch_vec_scale >= 4);

		/* Single-token decode triggers HIP Graph capture + replay cleanly (H2D PLE uploaded before graph). */
		get_state()->captures = 0;
		get_state()->graph_launches = 0;
		get_state()->illegal_capture_ops = 0;
		for (uint32_t step = 0u; step < 2u; step++) {
			const int32_t dec_tok = static_cast<int32_t>(4u + step);
			CHECK_EQ(hip->set_ple_tokens_slot(0u, &dec_tok, 3u + step, 1u), 0);
			CHECK_EQ(hip->embed_tokens(&dec_tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, e2b_cfg.n_layers, 0u, 3u + step, 1u),
			         0);
			CHECK_EQ(hip->final_norm_and_lm_head(1u, true, logits.data()), 0);
		}
		CHECK(get_state()->captures >= 1);
		CHECK(get_state()->graph_launches >= 1);
		CHECK_EQ(get_state()->illegal_capture_ops, 0);

		/* Batched decode with n_items=2 + set_ple_tokens_batched. */
		const BatchItem items[2] = {{0u, 5u}, {1u, 0u}};
		const int32_t batch_toks[2] = {6, 7};
		CHECK_EQ(hip->set_ple_tokens_batched(items, batch_toks, 2u), 0);
		CHECK_EQ(hip->embed_tokens(batch_toks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_batched(0u, e2b_cfg.n_layers, items, 2u), 0);

		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 3. 26B-A4B MoE synthetic test: fused & split GeGluTanh experts + parallel dense + Gemma4TextRouter + ExpertSplit. */
	for (bool fused : {true, false}) {
		TempFile moe_tf;
		gemma4_mock::write_26b_moe_gguf(moe_tf.path, fused);
		GgufFile moe_gguf;
		ModelConfig moe_cfg;
		CHECK_EQ(moe_gguf.open(moe_tf.path), 0);
		CHECK_EQ(moe_gguf.parse_model_config(moe_cfg), 0);
		CHECK(moe_cfg.moe_parallel_dense);
		CHECK(moe_cfg.moe_router_rms_scale);
		CHECK(moe_cfg.moe_ffn_act == FfnActivation::GeGluTanh);

		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(moe_gguf, moe_cfg, 0u, moe_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);

		const int32_t toks[2] = {1, 2};
		CHECK_EQ(hip->embed_tokens(toks, 2u), 0);
		get_state()->launch_rmsnorm_unit_scale = 0;
		get_state()->launch_log_count = 0;
		get_state()->launch_geglu_mul = 0;
		get_state()->launch_geglu_mul_rows_f32 = 0;
		CHECK_EQ(hip->run_layer_range_slot(0u, moe_cfg.n_layers, 0u, 0u, 2u), 0);
		CHECK(get_state()->launch_rmsnorm_unit_scale >= 2);
		CHECK(swa_mock::launches_of(get_state(), "moe_router_topk").size() >= 2u);
		if (fused) {
			CHECK(get_state()->launch_geglu_mul >= 2);
			CHECK(get_state()->launch_geglu_mul_rows_f32 > 0);
		} else {
			CHECK(get_state()->launch_geglu_mul > 2);
			CHECK_EQ(get_state()->launch_geglu_mul_rows_f32, 0);
		}

		const int32_t dec_tok = 3;
		CHECK_EQ(hip->embed_tokens(&dec_tok, 1u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, moe_cfg.n_layers, 0u, 2u, 1u), 0);

		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 4. ExpertSplit primary worker split MoE execution on Gemma 4 26B-A4B. */
	{
		TempFile split_tf;
		gemma4_mock::write_26b_moe_gguf(split_tf.path, /*fused_exps=*/true);
		GgufFile split_gguf;
		ModelConfig split_cfg;
		CHECK_EQ(split_gguf.open(split_tf.path), 0);
		CHECK_EQ(split_gguf.parse_model_config(split_cfg), 0);

		ScopedGraphEnv off("1");
		reset_state();
		auto pri = create_hip_backend(lib, hsaco);
		auto wrk = create_hip_backend(lib, hsaco);
		CHECK(pri != nullptr && wrk != nullptr);
		const ExpertSlice ps{0u, 2u, false, false};
		const ExpertSlice ws{2u, 4u, true, false};
		CHECK_EQ(pri->load_model(split_gguf, split_cfg, 0u, split_cfg.n_layers, true, true,
		                         ps),
		         0);
		CHECK_EQ(wrk->load_model(split_gguf, split_cfg, 0u, split_cfg.n_layers, false,
		                         false, ws),
		         0);
		CHECK_EQ(pri->alloc_state_paged(
				 KvPoolConfig{64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		CHECK_EQ(wrk->alloc_state(16u), 0);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK_EQ(macrdna_metal_ctx_create(&mctx), 0);
		CHECK_EQ(macrdna_metal_hip_alloc(mctx, wrk->hip_alloc_fns(), 65536u,
		                                 MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared),
		         0);
		macrdna_metal_buf_info bi{};
		CHECK_EQ(macrdna_metal_buf_get_info(shared, &bi), 0);

		const int32_t tok = 5;
		CHECK_EQ(pri->embed_tokens(&tok, 1u), 0);
		uint32_t remote_active = 0u;
		CHECK_EQ(pri->run_layer_split_moe_begin_slot(0u, 0u, 0u, 1u, 2u, 4u, shared, 0u,
		                                             4096u, true, &remote_active),
		         0);
		CHECK_EQ(pri->run_layer_split_moe_local(0u, 1u), 0);

		MoeRouteHeader hdr{};
		hdr.n_tokens = 1u;
		hdr.top_k = split_cfg.n_experts_used;
		std::memcpy(static_cast<uint8_t *>(bi.cpu_ptr) + 4096u, &hdr, sizeof(hdr));
		int32_t *rids = reinterpret_cast<int32_t *>(static_cast<uint8_t *>(bi.cpu_ptr) +
		                                            4096u + sizeof(hdr));
		float *rwts = reinterpret_cast<float *>(rids + split_cfg.n_experts_used);
		rids[0] = 0;
		rids[1] = 3;
		rwts[0] = 0.4f;
		rwts[1] = 0.6f;

		get_state()->launch_geglu_mul_rows_f32 = 0;
		CHECK_EQ(wrk->run_moe_experts_from_shared(0u, 1u, shared, 0u, 4096u, 8192u, true),
		         0);
		CHECK(get_state()->launch_geglu_mul_rows_f32 > 0);
		CHECK_EQ(pri->run_layer_split_moe_finish(0u, 1u, shared, 8192u, true, true), 0);

		macrdna_metal_buf_destroy(shared);
		macrdna_metal_ctx_destroy(mctx);
		wrk.reset();
		pri.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 5. OOM during Gemma 4 E2B load_model and ensure_scratch leaves zero leaks. */
	reset_state();
	int load_mallocs = 0;
	{
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		const int base_m = get_state()->malloc_count;
		CHECK_EQ(hip->load_model(e2b_gguf, e2b_cfg, 0u, e2b_cfg.n_layers, true, true), 0);
		load_mallocs = get_state()->malloc_count - base_m;
	}
	CHECK(load_mallocs > 10);
	for (int k = 0; k < load_mallocs; k += std::max(1, load_mallocs / 6)) {
		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		get_state()->fail_malloc_after = k;
		CHECK(hip->load_model(e2b_gguf, e2b_cfg, 0u, e2b_cfg.n_layers, true, true) != 0);
		get_state()->fail_malloc_after = -1;
		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}
	{
		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(e2b_gguf, e2b_cfg, 0u, e2b_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		const int32_t tok = 1;
		get_state()->fail_malloc_after = 2;
		CHECK(hip->set_ple_tokens_slot(0u, &tok, 0u, 1u) == -ENOMEM);
		get_state()->fail_malloc_after = -1;
		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 6. 3D per_layer_token_embd + 3D per_layer_model_proj + ScopePlan::disable_lookup ablation
	 *    (fresh solo, disarm after early return, mixed bind-after batch, and ExpertSplit guard). */
	{
		TempFile e2b3d_tf;
		gemma4_mock::write_e2b_gguf(e2b3d_tf.path, /*ple_3d=*/true);
		GgufFile e2b3d_gguf;
		ModelConfig e2b3d_cfg;
		CHECK_EQ(e2b3d_gguf.open(e2b3d_tf.path), 0);
		CHECK_EQ(e2b3d_gguf.parse_model_config(e2b3d_cfg), 0);

		ScopedGraphEnv off("1");
		reset_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(e2b3d_gguf, e2b3d_cfg, 0u, e2b3d_cfg.n_layers, true, true),
		         0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);

		const int32_t toks[2] = {1, 2};
		cinder::scope::ScopePlan off_plan{};
		off_plan.disable_lookup = true;

		auto *hip_scope = hip->scope_capability();
		CHECK(hip_scope != nullptr);

		/* Fresh solo disable_lookup=true without set_ple_tokens_slot succeeds and skips gelu_tanh_mul. */
		hip_scope->set_scope_context(&off_plan, nullptr);
		get_state()->launch_gelu_tanh_mul = 0;
		CHECK_EQ(hip->embed_tokens(toks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, e2b3d_cfg.n_layers, 0u, 0u, 2u), 0);
		CHECK_EQ(get_state()->launch_gelu_tanh_mul, 0);

		/* Enabled 3D PLE runs gelu_tanh_mul on all 4 layers. */
		hip_scope->set_scope_context(nullptr, nullptr);
		get_state()->launch_gelu_tanh_mul = 0;
		CHECK_EQ(hip->set_ple_tokens_slot(0u, toks, 2u, 2u), 0);
		CHECK_EQ(hip->embed_tokens(toks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, e2b3d_cfg.n_layers, 0u, 2u, 2u), 0);
		CHECK_EQ(get_state()->launch_gelu_tanh_mul, 4);

		/* Calling set_ple_tokens_slot under disable_lookup disarms gemma4_ple_tokens_ so a
		 * subsequent opt_on step without set_ple_tokens_slot fails with -EINVAL. */
		hip_scope->set_scope_context(&off_plan, nullptr);
		CHECK_EQ(hip->set_ple_tokens_slot(0u, toks, 4u, 2u), 0);
		hip_scope->set_scope_context(nullptr, nullptr);
		CHECK_EQ(hip->embed_tokens(toks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_slot(0u, e2b3d_cfg.n_layers, 0u, 4u, 2u), -EINVAL);

		/* Mixed 2-slot batch with bind-after set_scope_context_batched: only enabled item
		 * launches gelu_tanh_mul (1 slice per layer = 4 launches). */
		const BatchItem mitems[2] = {{0u, 4u}, {1u, 0u}};
		const cinder::scope::ScopePlan *mplans[2] = {&off_plan, nullptr};
		CHECK_EQ(hip->set_ple_tokens_batched(mitems, toks, 2u), 0);
		hip_scope->set_scope_context_batched(mplans, nullptr, 2u);
		get_state()->launch_gelu_tanh_mul = 0;
		CHECK_EQ(hip->embed_tokens(toks, 2u), 0);
		CHECK_EQ(hip->run_layer_range_batched(0u, e2b3d_cfg.n_layers, mitems, 2u), 0);
		CHECK_EQ(get_state()->launch_gelu_tanh_mul, 4);
		hip_scope->set_scope_context_batched(nullptr, nullptr, 0u);

		/* ExpertSplit guard: missing set_ple_tokens_slot rejected with -EINVAL in begin. */
		hip_scope->set_scope_context(&off_plan, nullptr);
		CHECK_EQ(hip->set_ple_tokens_slot(0u, toks, 5u, 1u),
		         0); /* disarms gemma4_ple_tokens_ */
		hip_scope->set_scope_context(nullptr, nullptr);
		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK_EQ(macrdna_metal_ctx_create(&mctx), 0);
		CHECK_EQ(macrdna_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
		                                 MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared),
		         0);
		uint32_t remote_active = 0u;
		CHECK_EQ(hip->embed_tokens(toks, 1u), 0);
		CHECK_EQ(hip->run_layer_split_moe_begin_slot(0u, 0u, 5u, 1u, 0u, 1u, shared, 0u,
		                                             4096u, true, &remote_active),
		         -EINVAL);
		CHECK_EQ(macrdna_metal_buf_destroy(shared), 0);
		macrdna_metal_ctx_destroy(mctx);

		hip.reset();
		CHECK_EQ(get_state()->active_allocs, 0);
	}
}

namespace ws1d_mock
{

bool register_signatures(void *mock)
{
	auto set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	return set_signature != nullptr && set_signature("layernorm_rows_f32", "ppppuuf") == 0 &&
	       set_signature("layernorm_heads_2d_f32", "ppuuuf") == 0 &&
	       set_signature("rmsnorm", "pppuufu") == 0 &&
	       set_signature("moe_router_noaux_tc", "ppppuuuuuuuuf") == 0 &&
	       set_signature("vec_scale", "pQf") == 0 &&
	       set_signature("logit_softcap", "pQf") == 0 &&
	       set_signature("add_residual_rmsnorm", "ppppuuf") == 0 &&
	       set_signature("matmul_f32", "ppppuuuuupu") == 0 &&
	       set_signature("matmul_gate_up_swiglu_f32", "ppppuuuuu") == 0;
}

void write_minimax_gguf(const std::string &path, uint32_t d = 64u, uint32_t nh = 4u,
                        uint32_t nkv = 2u, uint32_t hd = 16u, uint32_t rdim = 8u,
                        uint32_t n_exp = 8u, uint32_t top_k = 2u, uint32_t d_ff_exp = 32u,
                        uint32_t vocab = 32u, uint32_t n_layers = 2u)
{
	std::mt19937 rng(5151u);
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
		w.add_f32_tensor(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp},
		                 cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.05f));
		w.add_f32_tensor(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp},
		                 cinder::test_synth::rvec(rng, n_exp * d_ff_exp * d, 0.05f));
		w.add_f32_tensor(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp},
		                 cinder::test_synth::rvec(rng, n_exp * d * d_ff_exp, 0.05f));
	}
	CHECK(w.write(path));
}

void write_command_r_gguf(const std::string &path, uint32_t d = 128u, uint32_t nh = 4u,
                          uint32_t nkv = 2u, uint32_t hd = 32u, uint32_t d_ff = 192u,
                          uint32_t vocab = 4096u, uint32_t n_layers = 2u,
                          float logit_scale = 0.0625f)
{
	std::mt19937 rng(6161u);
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
	w.add_f32("command-r.logit_scale", logit_scale);

	const uint32_t q_dim = nh * hd;
	const uint32_t kv_dim = nkv * hd;
	w.add_f32_tensor("token_embd.weight", {d, vocab},
	                 cinder::test_synth::rvec(rng, static_cast<size_t>(d) * vocab, 0.1f));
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
	CHECK(w.write(path));
}

void write_command_a_gguf(const std::string &path, uint32_t d = 64u, uint32_t nh = 4u,
                          uint32_t nkv = 2u, uint32_t hd = 16u, uint32_t d_ff = 96u,
                          uint32_t vocab = 32u, uint32_t n_layers = 4u,
                          uint32_t sliding_window = 4u, uint32_t swa_pattern = 4u,
                          float logit_scale = 0.125f)
{
	std::mt19937 rng(7171u);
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
	w.add_f32("cohere2.logit_scale", logit_scale);
	w.add_u32("cohere2.attention.sliding_window", sliding_window);
	w.add_u32("cohere2.attention.sliding_window_pattern", swa_pattern);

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
	CHECK(w.write(path));
}

int count_log(const mock_hip_launch_record *log, int n, const char *name)
{
	int c = 0;
	for (int i = 0; i < n; i++) {
		if (std::strcmp(log[i].name, name) == 0)
			c++;
	}
	return c;
}

int first_log_index(const mock_hip_launch_record *log, int n, const char *name)
{
	for (int i = 0; i < n; i++) {
		if (std::strcmp(log[i].name, name) == 0)
			return i;
	}
	return -1;
}

} /* namespace ws1d_mock */

void test_hip_mock_ws1d(const std::string &lib, const std::string &hsaco,
                        mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(ws1d_mock::register_signatures(mock));
	auto function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	CHECK(function_name != nullptr);

	/* 1. Required layernorm_heads_2d_f32 kernel lookup + missing-symbol rollback. */
	reset_state();
	int ln2d_slot = -1;
	{
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		for (int i = 0; i < get_state()->get_fn_calls; i++) {
			if (std::strcmp(function_name(i), "layernorm_heads_2d_f32") == 0)
				ln2d_slot = i;
		}
		CHECK(ln2d_slot >= 0);
	}
	reset_state();
	get_state()->fail_get_fn_index = ln2d_slot;
	CHECK(create_hip_backend(lib, hsaco) == nullptr);
	CHECK_EQ(get_state()->module_unload_count, 1);
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 2. MiniMax-M2: full-dim QK rmsnorm, moe_router_noaux_tc, validate_mla_support bounds,
	 *    batched decode, HIP Graph capture/replay, and zero-leak teardown. */
	{
		const uint32_t d = 64u, nh = 4u, nkv = 2u, hd = 16u, rdim = 8u;
		const uint32_t n_exp = 8u, top_k = 2u, d_ff_exp = 32u, vocab = 32u;
		const uint32_t q_dim = nh * hd, kv_dim = nkv * hd;
		TempFile mm_tf;
		ws1d_mock::write_minimax_gguf(mm_tf.path, d, nh, nkv, hd, rdim, n_exp, top_k,
		                              d_ff_exp, vocab, 2u);
		GgufFile mm_gguf;
		ModelConfig mm_cfg;
		CHECK_EQ(mm_gguf.open(mm_tf.path), 0);
		CHECK_EQ(mm_gguf.parse_model_config(mm_cfg), 0);
		CHECK(mm_cfg.arch == ArchKind::MiniMaxM2);
		CHECK(mm_cfg.qk_norm_full_dim);
		CHECK(mm_cfg.uses_noaux_tc_router());
		CHECK(!mm_cfg.uses_mla());

		/* 2a. validate_mla_support rejects out-of-bounds noaux_tc configs even without MLA
		 *     before touching device state (kMlaRouterMaxTopK=64, kMlaRouterMaxGroups=128). */
		{
			TempFile mm65_tf;
			ws1d_mock::write_minimax_gguf(mm65_tf.path, 16u, 2u, 2u, 8u, 4u, 65u, 2u,
			                              8u, 16u, 1u);
			GgufFile mm65_gguf;
			ModelConfig mm65_cfg;
			CHECK_EQ(mm65_gguf.open(mm65_tf.path), 0);
			CHECK_EQ(mm65_gguf.parse_model_config(mm65_cfg), 0);
			for (int kind = 0; kind < 2; kind++) {
				ModelConfig bad = mm65_cfg;
				if (kind == 0)
					bad.n_experts_used = 65u; /* > kMlaRouterMaxTopK (64) */
				else
					bad.n_group = 129u; /* > kMlaRouterMaxGroups (128) */
				reset_state();
				auto hip = create_hip_backend(lib, hsaco);
				CHECK(hip != nullptr);
				const int mallocs = get_state()->malloc_count;
				const int copies = get_state()->memcpy_count;
				CHECK_EQ(hip->load_model(mm65_gguf, bad, 0u, bad.n_layers, true,
				                         true),
				         -ENOTSUP);
				CHECK_EQ(get_state()->malloc_count, mallocs);
				CHECK_EQ(get_state()->memcpy_count, copies);
				hip.reset();
				CHECK_EQ(get_state()->active_allocs, 0);
			}
		}

		/* 2b. Eager prefill (n_tokens=3), single-slot decode, and 2-slot batched decode. */
		{
			ScopedGraphEnv off("1");
			reset_state();
			auto hip = create_hip_backend(lib, hsaco);
			CHECK(hip != nullptr);
			CHECK_EQ(hip->load_model(mm_gguf, mm_cfg, 0u, mm_cfg.n_layers, true, true),
			         0);
			CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, KvCacheType::F16,
			                                             KvCacheType::F16}),
			         0);

			auto verify_minimax_step = [&](const mock_hip_launch_record *log, int n,
			                               uint32_t expected_toks) {
				int q_norm_hits = 0, k_norm_hits = 0, noaux_hits = 0;
				for (int i = 0; i < n; i++) {
					const auto &r = log[i];
					if (std::strcmp(r.name, "rmsnorm") == 0) {
						CHECK(r.n_args >= 5);
						const uint32_t n_rows =
							static_cast<uint32_t>(r.args[3]);
						const uint32_t dim =
							static_cast<uint32_t>(r.args[4]);
						/* Full-dim QK norm uses n_rows==expected_toks,
						 * never per-head dim==hd. */
						CHECK(dim != hd);
						if (n_rows == expected_toks && dim == q_dim &&
						    r.args[0] == r.args[2])
							q_norm_hits++;
						if (n_rows == expected_toks && dim == kv_dim &&
						    r.args[0] == r.args[2])
							k_norm_hits++;
					} else if (std::strcmp(r.name, "moe_router_noaux_tc") ==
					           0) {
						CHECK(r.n_args >= 12);
						CHECK_EQ(r.args[4], expected_toks);
						CHECK_EQ(r.args[5], n_exp);
						CHECK_EQ(r.args[6], top_k);
						CHECK_EQ(r.args[10], 1u); /* use_sigmoid */
						CHECK_EQ(r.args[11], 1u); /* has_bias */
						noaux_hits++;
					}
				}
				CHECK_EQ(q_norm_hits, 2);
				CHECK_EQ(k_norm_hits, 2);
				CHECK_EQ(noaux_hits, 2);
				CHECK_EQ(ws1d_mock::count_log(log, n, "moe_router_topk"), 0);
			};

			const int32_t prefill_toks[3] = {1, 2, 3};
			get_state()->launch_log_count = 0;
			CHECK_EQ(hip->embed_tokens(prefill_toks, 3u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, mm_cfg.n_layers, 0u, 0u, 3u), 0);
			verify_minimax_step(get_state()->launch_log, get_state()->launch_log_count,
			                    3u);

			const int32_t dec_tok = 4;
			get_state()->launch_log_count = 0;
			CHECK_EQ(hip->embed_tokens(&dec_tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, mm_cfg.n_layers, 0u, 3u, 1u), 0);
			verify_minimax_step(get_state()->launch_log, get_state()->launch_log_count,
			                    1u);

			const BatchItem bitems[2] = {{0u, 4u}, {1u, 0u}};
			const int32_t btoks[2] = {5, 6};
			get_state()->launch_log_count = 0;
			CHECK_EQ(hip->embed_tokens(btoks, 2u), 0);
			CHECK_EQ(hip->run_layer_range_batched(0u, mm_cfg.n_layers, bitems, 2u), 0);
			verify_minimax_step(get_state()->launch_log, get_state()->launch_log_count,
			                    2u);

			hip.reset();
			CHECK_EQ(get_state()->active_allocs, 0);
		}

		/* 2c. MiniMax-M2 HIP Graph capture + replay. */
		{
			ScopedGraphEnv on(nullptr);
			reset_state();
			auto hip = create_hip_backend(lib, hsaco);
			CHECK(hip != nullptr);
			CHECK_EQ(hip->load_model(mm_gguf, mm_cfg, 0u, mm_cfg.n_layers, true, true),
			         0);
			CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{64u, 1u, 64u, KvCacheType::F16,
			                                             KvCacheType::F16}),
			         0);
			for (uint32_t step = 0u; step < 2u; step++) {
				const int32_t tok = static_cast<int32_t>(1u + step);
				CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
				CHECK_EQ(hip->run_layer_range_slot(0u, mm_cfg.n_layers, 0u, step,
				                                   1u),
				         0);
			}
			mock_hip_state *st = get_state();
			CHECK_EQ(st->captures, 1);
			CHECK(st->graph_launches >= 1);
			CHECK_EQ(st->illegal_capture_ops, 0);
			CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
			                              "moe_router_noaux_tc"),
			         2);
			/* Layer 0 attn_norm + 2*(Q,K full-dim norms) = 5 rmsnorm; remaining norms fuse into add_residual_rmsnorm. */
			CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
			                              "rmsnorm"),
			         5);
			CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
			                              "add_residual_rmsnorm"),
			         3);
			hip.reset();
			CHECK_EQ(get_state()->active_allocs, 0);
		}
	}

	/* 3. Cohere Command-R: layernorm_rows_f32, layernorm_heads_2d_f32, par_norm_buf_ forwarding
	 *    (single-slot & batched), add_residual_rmsnorm suppression, vec_scale before
	 *    logit_softcap across head paths, HeadScreen host-side scale->softcap order,
	 *    par_norm_buf_ OOM rollback, and HIP Graph capture. */
	{
		const uint32_t d = 128u, nh = 4u, nkv = 2u, hd = 32u, d_ff = 192u, vocab = 4096u;
		const float logit_scale = 0.0625f;
		const float softcap = 30.0f;
		TempFile cr_tf;
		ws1d_mock::write_command_r_gguf(cr_tf.path, d, nh, nkv, hd, d_ff, vocab, 2u,
		                                logit_scale);
		GgufFile cr_gguf;
		ModelConfig cr_cfg;
		CHECK_EQ(cr_gguf.open(cr_tf.path), 0);
		CHECK_EQ(cr_gguf.parse_model_config(cr_cfg), 0);
		CHECK(cr_cfg.arch == ArchKind::Cohere);
		CHECK(cr_cfg.use_layer_norm);
		CHECK(cr_cfg.qk_norm_per_head_layernorm);
		CHECK(cr_cfg.parallel_attn_ffn);
		CHECK(cr_cfg.has_logit_scale());
		/* Exercise logit_scale strictly before final_logit_softcap on all head paths. */
		ModelConfig cr_cap_cfg = cr_cfg;
		cr_cap_cfg.final_logit_softcap = softcap;

		/* 3a. Eager single-slot + batched par_norm_buf_ forwarding, suppression, head paths. */
		{
			ScopedGraphEnv off("1");
			reset_state();
			mock_hip_state *st = get_state();
			st->total_vram_bytes = 512ULL << 20;
			st->copy_skip_h2d_data = 1;
			auto hip = create_hip_backend(lib, hsaco);
			CHECK(hip != nullptr);
			hip->set_head_screen_mode(HeadScreenMode::On);
			CHECK_EQ(hip->load_model(cr_gguf, cr_cap_cfg, 0u, cr_cap_cfg.n_layers, true,
			                         true),
			         0);
			hip->prepare_head_screen(0u);
			CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, KvCacheType::F16,
			                                             KvCacheType::F16}),
			         0);

			auto verify_cohere_layer_range = [&](uint32_t expected_toks) {
				const mock_hip_launch_record *log = st->launch_log;
				const int n = st->launch_log_count;
				CHECK_EQ(ws1d_mock::count_log(log, n, "add_residual_rmsnorm"), 0);
				CHECK_EQ(ws1d_mock::count_log(log, n, "layernorm_rows_f32"), 2);
				CHECK_EQ(ws1d_mock::count_log(log, n, "layernorm_heads_2d_f32"), 4);

				int ln2d_q = 0, ln2d_k = 0;
				unsigned long long par_norm_ptr = 0u;
				int matmuls_using_par_norm = 0;
				int ffn_gate_up_using_par_norm = 0;
				for (int i = 0; i < n; i++) {
					const auto &r = log[i];
					if (std::strcmp(r.name, "layernorm_rows_f32") == 0) {
						CHECK(r.n_args >= 6);
						CHECK_EQ(r.args[2], 0u); /* no bias */
						CHECK_EQ(r.args[4], expected_toks);
						CHECK_EQ(r.args[5], d);
						if (par_norm_ptr == 0u)
							par_norm_ptr = r.args[3];
						else
							CHECK_EQ(r.args[3], par_norm_ptr);
					} else if (std::strcmp(r.name, "layernorm_heads_2d_f32") ==
					           0) {
						CHECK(r.n_args >= 5);
						CHECK_EQ(r.args[2], expected_toks);
						CHECK_EQ(r.args[4], hd);
						if (r.args[3] == nh) {
							CHECK_EQ(r.gx, expected_toks * nh);
							ln2d_q++;
						} else if (r.args[3] == nkv) {
							CHECK_EQ(r.gx, expected_toks * nkv);
							ln2d_k++;
						}
					} else if (std::strcmp(r.name, "matmul_f32") == 0) {
						if (par_norm_ptr != 0u && r.args[0] == par_norm_ptr)
							matmuls_using_par_norm++;
					} else if (std::strcmp(r.name,
					                       "matmul_gate_up_swiglu_f32") == 0) {
						CHECK(par_norm_ptr != 0u);
						CHECK_EQ(r.args[0], par_norm_ptr);
						ffn_gate_up_using_par_norm++;
					}
				}
				CHECK(par_norm_ptr != 0u);
				CHECK_EQ(ln2d_q, 2);
				CHECK_EQ(ln2d_k, 2);
				/* Per layer: Q, K, V matmuls (3 * 2 layers = 6) + fused or unfused
				 * FFN gate/up read par_norm_buf_ directly. */
				CHECK(matmuls_using_par_norm >= 6);
				CHECK(ffn_gate_up_using_par_norm == 2 ||
				      matmuls_using_par_norm >= 10);
			};

			/* Prefill (n_tokens=3) */
			const int32_t prefill_toks[3] = {1, 2, 3};
			st->launch_log_count = 0;
			CHECK_EQ(hip->embed_tokens(prefill_toks, 3u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, cr_cap_cfg.n_layers, 0u, 0u, 3u), 0);
			verify_cohere_layer_range(3u);

			/* Single-slot decode (n_tokens=1) */
			const int32_t dec_tok = 4;
			st->launch_log_count = 0;
			CHECK_EQ(hip->embed_tokens(&dec_tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, cr_cap_cfg.n_layers, 0u, 3u, 1u), 0);
			verify_cohere_layer_range(1u);

			/* 2-slot batched decode (n_items=2): verifies par_norm_buf_ forwarding
			 * into run_full_attention_batched AND FFN. */
			const BatchItem bitems[2] = {{0u, 4u}, {1u, 0u}};
			const int32_t btoks[2] = {5, 6};
			st->launch_log_count = 0;
			CHECK_EQ(hip->embed_tokens(btoks, 2u), 0);
			CHECK_EQ(hip->run_layer_range_batched(0u, cr_cap_cfg.n_layers, bitems, 2u),
			         0);
			verify_cohere_layer_range(2u);

			/* Head path 1: final_norm_and_lm_head -> layernorm_rows_f32, matmul_f32,
			 * vec_scale BEFORE logit_softcap. */
			uint32_t expected_scale_bits = 0u;
			std::memcpy(&expected_scale_bits, &logit_scale,
			            sizeof(expected_scale_bits));
			std::vector<float> logits(vocab, 0.0f);
			st->launch_log_count = 0;
			CHECK_EQ(hip->final_norm_and_lm_head(1u, true, logits.data()), 0);
			CHECK_EQ(ws1d_mock::count_log(st->launch_log, st->launch_log_count,
			                              "layernorm_rows_f32"),
			         1);
			CHECK_EQ(ws1d_mock::count_log(st->launch_log, st->launch_log_count,
			                              "rmsnorm"),
			         0);
			const int idx_scale_lm = ws1d_mock::first_log_index(
				st->launch_log, st->launch_log_count, "vec_scale");
			const int idx_cap_lm = ws1d_mock::first_log_index(
				st->launch_log, st->launch_log_count, "logit_softcap");
			CHECK(idx_scale_lm >= 0 && idx_cap_lm > idx_scale_lm);
			CHECK_EQ(st->launch_log[idx_scale_lm].args[1], vocab);
			CHECK_EQ(static_cast<uint32_t>(st->launch_log[idx_scale_lm].args[2]),
			         expected_scale_bits);

			/* Head path 2: project_hidden_to_logits (2 rows) -> layernorm_rows_f32,
			 * vec_scale BEFORE logit_softcap. */
			std::vector<float> probe_h(2u * d, 0.25f);
			std::vector<float> proj_logits(2u * vocab, 0.0f);
			st->launch_log_count = 0;
			CHECK(hip->scope_capability() != nullptr);
			CHECK_EQ(hip->scope_capability()->project_hidden_to_logits(
					 probe_h.data(), 2u, proj_logits.data()),
			         0);
			CHECK_EQ(ws1d_mock::count_log(st->launch_log, st->launch_log_count,
			                              "layernorm_rows_f32"),
			         1);
			CHECK_EQ(ws1d_mock::count_log(st->launch_log, st->launch_log_count,
			                              "rmsnorm"),
			         0);
			const int idx_scale_proj = ws1d_mock::first_log_index(
				st->launch_log, st->launch_log_count, "vec_scale");
			const int idx_cap_proj = ws1d_mock::first_log_index(
				st->launch_log, st->launch_log_count, "logit_softcap");
			CHECK(idx_scale_proj >= 0 && idx_cap_proj > idx_scale_proj);
			CHECK_EQ(st->launch_log[idx_scale_proj].args[1], 2u * vocab);
			CHECK_EQ(static_cast<uint32_t>(st->launch_log[idx_scale_proj].args[2]),
			         expected_scale_bits);

			/* Head path 3: extract_last_hidden uses layernorm_rows_f32, never rmsnorm. */
			std::vector<float> hidden_out(d, 0.0f);
			st->launch_log_count = 0;
			CHECK_EQ(hip->extract_last_hidden(1u, hidden_out.data()), 0);
			CHECK_EQ(ws1d_mock::count_log(st->launch_log, st->launch_log_count,
			                              "layernorm_rows_f32"),
			         1);
			CHECK_EQ(ws1d_mock::count_log(st->launch_log, st->launch_log_count,
			                              "rmsnorm"),
			         0);

			/* Head path 4: head_screen_topk uses layernorm_rows_f32 and applies
			 * logit_scale strictly BEFORE final_logit_softcap on gathered rows. */
			st->launch_log_count = 0;
			st->copy_log_count = 0;
			CompactLogitRow hs_row{};
			CHECK_EQ(hip->final_norm_and_lm_head_topk(1u, true, 4u, &hs_row), 0);
			CHECK(st->launch_log_count >= 1);
			CHECK_EQ_STR(st->launch_log[0].name, "layernorm_rows_f32");
			const void *hs_dev_rows = nullptr;
			for (int c = 0; c < st->copy_log_count; c++) {
				if (st->copy_log[c].kind == MOCK_HIP_COPY_D2H &&
				    st->copy_log[c].bytes == sizeof(CompactLogitRow))
					hs_dev_rows = st->copy_log[c].src;
			}
			CHECK(hs_dev_rows != nullptr);
			/* Plant known raw logits into the mock device row buffer and re-run to
			 * confirm scale-before-softcap math: cap * tanh((x * sc) / cap). */
			CompactLogitRow seeded{};
			seeded.count = 2u;
			seeded.ids[0] = 10;
			seeded.ids[1] = 20;
			seeded.logits[0] = 400.0f;
			seeded.logits[1] = -600.0f;
			std::memcpy(const_cast<void *>(hs_dev_rows), &seeded, sizeof(seeded));
			CompactLogitRow hs_row2{};
			CHECK_EQ(hip->final_norm_and_lm_head_topk(1u, true, 4u, &hs_row2), 0);
			CHECK_EQ(hs_row2.count, 2u);
			const float exp0 = softcap * std::tanh((400.0f * logit_scale) / softcap);
			const float exp1 = softcap * std::tanh((-600.0f * logit_scale) / softcap);
			CHECK(std::fabs(hs_row2.logits[0] - exp0) < 1e-4f);
			CHECK(std::fabs(hs_row2.logits[1] - exp1) < 1e-4f);

			hip.reset();
			CHECK_EQ(get_state()->active_allocs, 0);
		}

		/* 3b. par_norm_buf_ OOM rollback: sweep every allocation inside ensure_scratch(). */
		{
			reset_state();
			mock_hip_state *st = get_state();
			st->copy_skip_h2d_data = 1;
			auto hip = create_hip_backend(lib, hsaco);
			CHECK(hip != nullptr);
			CHECK_EQ(hip->load_model(cr_gguf, cr_cfg, 0u, cr_cfg.n_layers, true, true),
			         0);
			CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, KvCacheType::F16,
			                                             KvCacheType::F16}),
			         0);
			const int mallocs_before = st->malloc_count;
			const int32_t tok = 1;
			CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
			const int scratch_mallocs = st->malloc_count - mallocs_before;
			CHECK(scratch_mallocs >= 10);
			hip.reset();
			CHECK_EQ(st->active_allocs, 0);

			/* Fail the last several allocations of ensure_scratch() (including
			 * par_norm_buf_ near the end) plus the first allocation. */
			std::vector<int> fail_indices = {0};
			for (int k = std::max(1, scratch_mallocs - 6); k < scratch_mallocs; k++)
				fail_indices.push_back(k);
			for (int k : fail_indices) {
				reset_state();
				st = get_state();
				st->copy_skip_h2d_data = 1;
				auto h = create_hip_backend(lib, hsaco);
				CHECK(h != nullptr);
				CHECK_EQ(h->load_model(cr_gguf, cr_cfg, 0u, cr_cfg.n_layers, true,
				                       true),
				         0);
				CHECK_EQ(h->alloc_state_paged(KvPoolConfig{
						 64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
				         0);
				st->fail_malloc_after = k;
				CHECK_EQ(h->embed_tokens(&tok, 1u), -ENOMEM);
				st->fail_malloc_after = -1;
				h.reset();
				CHECK_EQ(st->active_allocs, 0);
				CHECK_EQ(st->free_while_async_pending, 0);
			}
		}

		/* 3c. Cohere Command-R HIP Graph capture + replay. */
		{
			ScopedGraphEnv on(nullptr);
			reset_state();
			mock_hip_state *st = get_state();
			st->copy_skip_h2d_data = 1;
			auto hip = create_hip_backend(lib, hsaco);
			CHECK(hip != nullptr);
			CHECK_EQ(hip->load_model(cr_gguf, cr_cfg, 0u, cr_cfg.n_layers, true, true),
			         0);
			CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{64u, 1u, 64u, KvCacheType::F16,
			                                             KvCacheType::F16}),
			         0);
			for (uint32_t step = 0u; step < 2u; step++) {
				const int32_t tok = static_cast<int32_t>(2u + step);
				CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
				CHECK_EQ(hip->run_layer_range_slot(0u, cr_cfg.n_layers, 0u, step,
				                                   1u),
				         0);
			}
			CHECK_EQ(st->captures, 1);
			CHECK(st->graph_launches >= 1);
			CHECK_EQ(st->illegal_capture_ops, 0);
			CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
			                              "layernorm_rows_f32"),
			         2);
			CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
			                              "layernorm_heads_2d_f32"),
			         4);
			CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
			                              "add_residual_rmsnorm"),
			         0);
			hip.reset();
			CHECK_EQ(st->active_allocs, 0);
		}
	}

	/* 4. Cohere Command-A (cohere2): SWA+RoPE on layers 0..2, Full+NoPE on layer 3,
	 *    HIP Graph capture + replay, zero-leak teardown. */
	{
		TempFile ca_tf;
		ws1d_mock::write_command_a_gguf(ca_tf.path);
		GgufFile ca_gguf;
		ModelConfig ca_cfg;
		CHECK_EQ(ca_gguf.open(ca_tf.path), 0);
		CHECK_EQ(ca_gguf.parse_model_config(ca_cfg), 0);
		CHECK(ca_cfg.arch == ArchKind::Cohere);
		CHECK(ca_cfg.is_swa_layer(0u) && ca_cfg.is_swa_layer(2u) &&
		      !ca_cfg.is_swa_layer(3u));
		CHECK(ca_cfg.layer_uses_rope(0u) && !ca_cfg.layer_uses_rope(3u));

		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *st = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(ca_gguf, ca_cfg, 0u, ca_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		for (uint32_t step = 0u; step < 2u; step++) {
			const int32_t tok = static_cast<int32_t>(3u + step);
			CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, ca_cfg.n_layers, 0u, step, 1u), 0);
		}
		CHECK_EQ(st->captures, 1);
		CHECK(st->graph_launches >= 1);
		CHECK_EQ(st->illegal_capture_ops, 0);
		CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
		                              "layernorm_rows_f32"),
		         4);
		CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
		                              "rope_apply_ind"),
		         6);
		CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
		                              "add_residual_rmsnorm"),
		         0);
		hip.reset();
		CHECK_EQ(st->active_allocs, 0);
	}
}

void run_tests(const std::string &mock_lib_path)
{
	test_artifact_path_layouts();
	/* Load mock dylib in test harness so we can inspect/control mock state */
	void *dl = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(dl != nullptr);
	auto get_state   = reinterpret_cast<mock_hip_state *(*)()>(dlsym(dl, "mock_hip_get_state"));
	auto reset_state = reinterpret_cast<void (*)()>(dlsym(dl, "mock_hip_reset_state"));
	CHECK(get_state != nullptr && reset_state != nullptr);

	/* Prepare HSACO files: garbage, truncated ELF, truncated CCOB, valid ELF, Clang Offload Bundle, CCOB */
	TempFile bad_hsaco;
	const char bad_data[64] = "NOT_AN_ELF_OR_BUNDLE";
	CHECK(bad_hsaco.write_bytes(bad_data, sizeof(bad_data)));

	TempFile short_elf_hsaco;
	std::vector<uint8_t> short_elf(32, 0);
	short_elf[0] = 0x7Fu; short_elf[1] = 'E'; short_elf[2] = 'L'; short_elf[3] = 'F';
	CHECK(short_elf_hsaco.write_bytes(short_elf.data(), short_elf.size()));

	TempFile short_ccob_hsaco;
	std::vector<uint8_t> short_ccob(16, 0);
	std::memcpy(short_ccob.data(), "CCOB", 4u);
	CHECK(short_ccob_hsaco.write_bytes(short_ccob.data(), short_ccob.size()));

	TempFile elf_hsaco;
	std::vector<uint8_t> elf_data(128, 0);
	elf_data[0] = 0x7Fu; elf_data[1] = 'E'; elf_data[2] = 'L'; elf_data[3] = 'F';
	CHECK(elf_hsaco.write_bytes(elf_data.data(), elf_data.size()));

	TempFile bundle_hsaco;
	std::vector<uint8_t> bundle_data(128, 0);
	std::memcpy(bundle_data.data(), "__CLANG_OFFLOAD_BUNDLE__", 24u);
	CHECK(bundle_hsaco.write_bytes(bundle_data.data(), bundle_data.size()));

	TempFile ccob_hsaco;
	std::vector<uint8_t> ccob_data(64, 0);
	std::memcpy(ccob_data.data(), "CCOB", 4u);
	CHECK(ccob_hsaco.write_bytes(ccob_data.data(), ccob_data.size()));

	/* 1. Nonexistent dylib path fails cleanly (must NOT fall back to ./build/hip/libamdhip64.dylib) */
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

	/* 4. Now let HIP init succeed and test HSACO validation + explicit non-fallback + missing kernel rollback */
	reset_state();
	CHECK(create_hip_backend(mock_lib_path, "/tmp/nonexistent_cinder_hsaco_12345.hsaco") == nullptr);
	CHECK(get_state()->module_load_count == 0);

	reset_state();
	CHECK(create_hip_backend(mock_lib_path, bad_hsaco.path) == nullptr);
	CHECK(get_state()->module_load_count == 0); /* rejected BEFORE hipModuleLoadData! */

	reset_state();
	CHECK(create_hip_backend(mock_lib_path, short_elf_hsaco.path) == nullptr);
	CHECK(get_state()->module_load_count == 0);

	reset_state();
	CHECK(create_hip_backend(mock_lib_path, short_ccob_hsaco.path) == nullptr);
	CHECK(get_state()->module_load_count == 0);

	/* Valid CCOB header accepted and stream/event flags verified */
	reset_state();
	{
		auto hip_ccob = create_hip_backend(mock_lib_path, ccob_hsaco.path);
		CHECK(hip_ccob != nullptr);
		CHECK(get_state()->module_load_count == 1);
		CHECK(get_state()->last_stream_flags == 0x01u); /* hipStreamNonBlocking */
		CHECK(get_state()->last_event_flags == 0x02u);  /* hipEventDisableTiming */
	}
	CHECK(get_state()->module_unload_count == 1);

	reset_state();
	get_state()->fail_get_fn_index = 5;
	CHECK(create_hip_backend(mock_lib_path, elf_hsaco.path) == nullptr);
	CHECK(get_state()->module_load_count == 1);
	CHECK(get_state()->module_unload_count == 1); /* cleanly unloaded in ~HipBackend */

	/* Reported device memory and device-name fallback (hipMemGetInfo / hipDeviceGetName) */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, bundle_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->total_vram_bytes() == 0u); /* mock hipMemGetInfo fails until configured */
	}
	reset_state();
	{
		constexpr unsigned long long kSixteenGiB = 16ull * 1024ull * 1024ull * 1024ull;
		get_state()->total_vram_bytes = kSixteenGiB;
		auto hip = create_hip_backend(mock_lib_path, bundle_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->total_vram_bytes() == kSixteenGiB);
		CHECK(hip->device_name() == "Mock R9700 (gfx1201)");
	}
	reset_state();
	{
		get_state()->device_name_empty = 1;
		auto hip = create_hip_backend(mock_lib_path, bundle_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->device_name() == "AMD GPU (HIP)"); /* generic label, not a specific card */
		CHECK(hip->total_vram_bytes() == 0u);
	}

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
		mock_hip_state *st = get_state();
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

		/* 7. Multi-token embed_tokens + full forward + zero-copy shared buffer + layer state transfer */
		const int32_t multi_toks[2] = {3, 5};
		const int memcpy_before_embed = st->memcpy_count;
		CHECK(hip->embed_tokens(multi_toks, 2u) == 0);
		CHECK(st->memcpy_count > memcpy_before_embed); /* uploaded host_token_ids_ */
		CHECK(hip->embed_tokens(multi_toks, 2u) == 0); /* drains token_ids_pending_ cleanly */

		const int32_t tok = 3;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 1u) == 0);
		std::vector<float> logits(cfg.vocab_size, 1.0f);
		CHECK(hip->final_norm_and_lm_head(1u, true, logits.data()) == 0);
		/* Calling sync() immediately after final_norm_and_lm_head must be a no-op! */
		const int syncs_after_lm = st->event_sync_count;
		CHECK(hip->sync() == 0);
		CHECK(st->event_sync_count == syncs_after_lm);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
					     MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		CHECK(hip->write_hidden_to_shared(shared, 0u, 1u, false) == 0);
		CHECK(hip->read_hidden_from_shared(shared, 0u, 1u, false) == 0);
		CHECK(hip->export_layer_state(0u, 0u, 1u, shared, 0u) == 0);
		CHECK(hip->import_layer_state(0u, 0u, 1u, shared, 0u) == 0);

		/* Test transfer_layer_state partial copy failure drains async op cleanly */
		st->fail_memcpy_after = 1; /* k_cache succeeds, v_cache fails */
		CHECK(hip->export_layer_state(0u, 0u, 1u, shared, 0u) == -EIO);
		CHECK(st->pending_async_ops == 0); /* synced before returning! */
		st->fail_memcpy_after = -1;

		/* 8. Host-only fallback (r9700_gpuva == 0): write/read + unpack failure drains H2D DMA */
		void *host_raw = nullptr;
		CHECK(posix_memalign(&host_raw, 16384u, 65536u) == 0 && host_raw != nullptr);
		std::memset(host_raw, 0, 65536u);
		macrdna_metal_buf_t *host_shared = nullptr;
		CHECK(macrdna_metal_buf_wrap(mctx, host_raw, 0u, 65536u,
					    MACRDNA_METAL_FLAG_ALLOW_STAGED,
					    nullptr, nullptr, &host_shared) == 0);
		CHECK(hip->write_hidden_to_shared(host_shared, 0u, 1u, false) == 0);
		CHECK(hip->read_hidden_from_shared(host_shared, 0u, 1u, false) == 0);

		/* Fail launch_unpack_f16 right after H2D memcpy_async succeeds -> must sync()! */
		st->fail_launch_after = 0;
		CHECK(hip->read_hidden_from_shared(host_shared, 0u, 1u, false) != 0);
		CHECK(st->pending_async_ops == 0);
		st->fail_launch_after = -1;

		CHECK(macrdna_metal_buf_destroy(host_shared) == 0);
		std::free(host_raw);
		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
	}

	/* 9. Qwen3.5 LinearAttention (alloc OOM, snapshot/rollback, linear state transfer, LDS guard) */
	{
		TempFile q35_tf;
		write_minimal_qwen35_gguf(q35_tf);
		GgufFile q35_gguf;
		ModelConfig q35_cfg;
		CHECK(q35_gguf.open(q35_tf.path) == 0);
		CHECK(q35_gguf.parse_model_config(q35_cfg) == 0);

		auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(q35_gguf, q35_cfg, 0u, q35_cfg.n_layers, true, true) == 0);

		/* Force OOM after conv_state & snap_conv_state allocate + memset_async -> sync before free */
		mock_hip_state *st = get_state();
		st->free_while_async_pending = 0;
		st->fail_malloc_after = 2;
		CHECK(hip->alloc_state(32u) == -ENOMEM);
		CHECK(st->free_while_async_pending == 0);
		st->fail_malloc_after = -1;

		CHECK(hip->alloc_state(32u) == 0);
		const int32_t tok = 2;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range(0u, q35_cfg.n_layers, 0u, 1u) == 0);
		CHECK(hip->snapshot_recurrent_state() == 0);
		CHECK(hip->rollback_recurrent_state() == 0);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
					     MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		CHECK(hip->export_layer_state(0u, 0u, 1u, shared, 0u) == 0);
		CHECK(hip->import_layer_state(0u, 0u, 1u, shared, 0u) == 0);
		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);

		/* LDS guard rejects oversized FullAttention head_dim and LinearAttention dims > 64 KiB */
		ModelConfig bad_lds_cfg = cfg;
		bad_lds_cfg.head_dim = 4100u; /* 4 * 4100 * 4 + 64 > 64 KiB */
		CHECK(hip->load_model(gguf, bad_lds_cfg, 0u, 1u, false, false) == -EINVAL);
		ModelConfig bad_dn_cfg = q35_cfg;
		bad_dn_cfg.ssm_key_dim = 8192u; /* (2*8192 + 8) * 4 + 256 > 64 KiB */
		CHECK(hip->load_model(q35_gguf, bad_dn_cfg, 0u, 1u, false, false) == -EINVAL);
	}

	/* 10. Stage 2b.2 MoE expert-split, history ring, native MTP, 4-byte wire_f32 guard, & standalone qwen4exp MTP */
	{
		TempFile moe_tf;
		write_minimal_qwen35moe_gguf(moe_tf);
		GgufFile moe_gguf;
		ModelConfig moe_cfg;
		CHECK(moe_gguf.open(moe_tf.path) == 0);
		CHECK(moe_gguf.parse_model_config(moe_cfg) == 0);

		auto hip_trunk  = create_hip_backend(mock_lib_path, elf_hsaco.path);
		auto hip_worker = create_hip_backend(mock_lib_path, elf_hsaco.path);
		CHECK(hip_trunk != nullptr && hip_worker != nullptr);

		ExpertSlice trunk_sl{};
		trunk_sl.exp_start = 2u;
		trunk_sl.exp_end   = moe_cfg.n_experts;
		trunk_sl.load_mtp  = true;
		CHECK(hip_trunk->load_model(moe_gguf, moe_cfg, 0u, moe_cfg.n_layers, true, true, trunk_sl) == 0);
		CHECK(hip_trunk->alloc_state(32u) == 0);

		ExpertSlice worker_sl{};
		worker_sl.exp_start    = 0u;
		worker_sl.exp_end      = 2u;
		worker_sl.experts_only = true;
		CHECK(hip_worker->load_model(moe_gguf, moe_cfg, 0u, moe_cfg.n_layers, false, false, worker_sl) == 0);
		CHECK(hip_worker->alloc_state(32u) == 0);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, hip_trunk->hip_alloc_fns(), 65536u,
					     MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);

		/* 4-byte wire_f32 alignment check rejects unaligned byte offsets */
		const int32_t toks[2] = {1, 2};
		CHECK(hip_trunk->embed_tokens(toks, 2u) == 0);
		uint32_t remote_active = 0u;
		CHECK(hip_trunk->run_layer_split_moe_begin(0u, 0u, 2u, 0u, 2u, shared, 2u, 4096u, true, &remote_active) == -EINVAL);
		CHECK(hip_trunk->run_layer_split_moe_begin(0u, 0u, 2u, 0u, 2u, shared, 0u, 4096u, true, &remote_active) == 0);
		CHECK(hip_trunk->run_layer_split_moe_local(0u, 2u) == 0);
		CHECK(hip_trunk->run_layer_split_moe_finish(0u, 2u, shared, 2u, true, true) == -EINVAL);
		CHECK(hip_trunk->run_layer_split_moe_finish(0u, 2u, shared, 8192u, false, true) == 0);

		/* Worker unaligned wire_f32 rejected; valid route header executes cleanly */
		struct macrdna_metal_buf_info bi{};
		CHECK(macrdna_metal_buf_get_info(shared, &bi) == 0);
		MoeRouteHeader hdr{};
		hdr.n_tokens = 2u;
		hdr.top_k    = moe_cfg.n_experts_used;
		std::memcpy(static_cast<uint8_t *>(bi.cpu_ptr) + 4096u, &hdr, sizeof(hdr));
		CHECK(hip_worker->run_moe_experts_from_shared(0u, 2u, shared, 2u, 4096u, 8192u, true) == -EINVAL);
		CHECK(hip_worker->run_moe_experts_from_shared(0u, 2u, shared, 0u, 4096u, 8192u, true) == 0);

		/* History mode & MTP export/step (batched -> chained) */
		CHECK(hip_trunk->set_recurrent_history_mode(true, 4u) == 0);
		CHECK(hip_trunk->commit_recurrent_slot(0u) == 0);
		CHECK(hip_trunk->set_recurrent_history_mode(false, 0u) == 0);

		CHECK(hip_trunk->export_mtp_hidden(shared, 2u, 1u, true) == -EINVAL);
		CHECK(hip_trunk->export_mtp_hidden(shared, 0u, 2u, true) == 0);
		CHECK(hip_trunk->run_mtp_step(toks, 0u, 2u, shared, 0u, true, nullptr) == 0);
		std::vector<float> logits(moe_cfg.vocab_size, 0.0f);
		const int32_t dec_tok = 3;
		CHECK(hip_trunk->run_mtp_step(&dec_tok, 2u, 1u, nullptr, 0u, true, logits.data()) == 0);

		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);

		/* Standalone qwen4exp MTP: output_norm fallback succeeds; malformed output_hc_norm returns -EINVAL;
		 * oversized standalone MTP head_dim rejected by post-load LDS check */
		TempFile q4_ok_tf;
		write_minimal_qwen4exp_mtp_gguf(q4_ok_tf, /*bad_hc_head_norm=*/false);
		GgufFile q4_ok_gguf;
		ModelConfig q4_ok_cfg;
		CHECK(q4_ok_gguf.open(q4_ok_tf.path) == 0);
		CHECK(q4_ok_gguf.parse_model_config(q4_ok_cfg) == 0);
		ExpertSlice mtp_only{};
		mtp_only.load_mtp = true;
		CHECK(hip_trunk->load_model(q4_ok_gguf, q4_ok_cfg, 0u, 0u, true, true, mtp_only) == 0);

		TempFile q4_bad_hc_tf;
		write_minimal_qwen4exp_mtp_gguf(q4_bad_hc_tf, /*bad_hc_head_norm=*/true);
		GgufFile q4_bad_hc_gguf;
		ModelConfig q4_bad_hc_cfg;
		CHECK(q4_bad_hc_gguf.open(q4_bad_hc_tf.path) == 0);
		CHECK(q4_bad_hc_gguf.parse_model_config(q4_bad_hc_cfg) == 0);
		CHECK(hip_trunk->load_model(q4_bad_hc_gguf, q4_bad_hc_cfg, 0u, 0u, true, true, mtp_only) == -EINVAL);

		TempFile q4_lds_tf;
		write_minimal_qwen4exp_mtp_gguf(q4_lds_tf, /*bad_hc_head_norm=*/false, /*hd=*/4100u);
		GgufFile q4_lds_gguf;
		ModelConfig q4_lds_cfg;
		CHECK(q4_lds_gguf.open(q4_lds_tf.path) == 0);
		CHECK(q4_lds_gguf.parse_model_config(q4_lds_cfg) == 0);
		CHECK(hip_trunk->load_model(q4_lds_gguf, q4_lds_cfg, 0u, 0u, true, true, mtp_only) == -EINVAL);
	}

	/* 11. Stage 2b.3b multi-slot state, batched decode, upload_batch_meta caching/partial-fail, & slot snapshots */
	{
		/* 11a. init() OOM on dummy_buf_ (alloc #1, after EXL3 optional scratch #0),
		 *      batch_slots_buf_ (alloc #2), and batch_positions_buf_ (alloc #3) */
		for (int fail_idx : {1, 2, 3}) {
			reset_state();
			get_state()->fail_malloc_after = fail_idx;
			CHECK(create_hip_backend(mock_lib_path, elf_hsaco.path) == nullptr);
			CHECK(get_state()->active_allocs == 0);
		}
		get_state()->fail_malloc_after = -1;
		/* 11b. Qwen3.5 hybrid (LinearAttention + FullAttention): alloc_state_slots, batch_meta, snapshots */
		TempFile q35_tf;
		write_minimal_qwen35_gguf(q35_tf);
		GgufFile q35_gguf;
		ModelConfig q35_cfg;
		CHECK(q35_gguf.open(q35_tf.path) == 0);
		CHECK(q35_gguf.parse_model_config(q35_cfg) == 0);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
			CHECK(hip != nullptr);
			CHECK(hip->max_slots() == 1u); /* contract: >= 1 before alloc_state_slots */

			CHECK(hip->load_model(q35_gguf, q35_cfg, 0u, q35_cfg.n_layers, true, true) == 0);
			CHECK(hip->max_slots() == 1u);

			/* Validation of alloc_state_slots() bounds */
			CHECK(hip->alloc_state_slots(0u, 4u) == -EINVAL);
			CHECK(hip->alloc_state_slots(32u, 0u) == -EINVAL);
			CHECK(hip->alloc_state_slots(32u, kMaxBatchSlots + 1u) == -EINVAL);

			/* Mid-way OOM during multi-slot alloc_state_slots() drains async memsets before hipFree */
			mock_hip_state *st = get_state();
			st->free_while_async_pending = 0;
			st->fail_malloc_after = 2;
			CHECK(hip->alloc_state_slots(32u, 4u) == -ENOMEM);
			CHECK(st->free_while_async_pending == 0);
			CHECK(hip->max_slots() == 1u); /* rolled back cleanly */
			st->fail_malloc_after = -1;

			/* Allocate 4 slots cleanly */
			CHECK(hip->alloc_state_slots(32u, 4u) == 0);
			CHECK(hip->max_slots() == 4u);

			/* Contract checks: set_ple_tokens_* on non-PLE model still validate null/zero */
			const int32_t ple_toks[2] = {1, 2};
			const BatchItem ple_items[2] = {{0u, 0u}, {2u, 0u}};
			CHECK(hip->set_ple_tokens_slot(0u, nullptr, 0u, 0u) == 0);
			CHECK(hip->set_ple_tokens_slot(0u, nullptr, 0u, 1u) == -EINVAL);
			CHECK(hip->set_ple_tokens_slot(0u, ple_toks, 0u, 2u) == 0);
			CHECK(hip->set_ple_tokens_batched(nullptr, nullptr, 0u) == 0);
			CHECK(hip->set_ple_tokens_batched(nullptr, ple_toks, 1u) == -EINVAL);
			CHECK(hip->set_ple_tokens_batched(ple_items, nullptr, 1u) == -EINVAL);
			CHECK(hip->set_ple_tokens_batched(ple_items, ple_toks, 2u) == 0);

			/* Single-slot run_layer_range_slot() across LinearAttention + FullAttention */
			const int32_t toks2[2] = {1, 2};
			CHECK(hip->embed_tokens(toks2, 2u) == 0);
			CHECK(hip->run_layer_range_slot(0u, q35_cfg.n_layers, 0u, 0u, 2u) == 0);
			CHECK(hip->run_layer_range_slot(0u, q35_cfg.n_layers, 2u, 0u, 2u) == 0);
			CHECK(hip->run_layer_range_slot(0u, q35_cfg.n_layers, 4u, 0u, 2u) == -EINVAL);

			/* Batched negative & edge contract checks */
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, nullptr, 0u) == 0);
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, nullptr, 1u) == -EINVAL);
			const BatchItem dup_items[2] = {{1u, 0u}, {1u, 1u}};
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, dup_items, 2u) == -EINVAL);
			const BatchItem oob_slot_items[2] = {{0u, 0u}, {4u, 0u}};
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, oob_slot_items, 2u) == -EINVAL);
			const BatchItem oob_pos_items[2] = {{0u, 0u}, {2u, 32u}};
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, oob_pos_items, 2u) == -EINVAL);

			/* Back-to-back run_layer_range_batched():
			 * 1) First call uploads batch_slots + batch_positions (2 memcpys).
			 * 2) Identical metadata on next layer range hits cache (0 extra memcpys, 0 extra syncs).
			 * 3) Changed metadata drains batch_meta_pending_ via sync() before mutating host_batch_*! */
			const BatchItem items_a[2] = {{0u, 2u}, {2u, 2u}};
			const int mc_before_a0 = st->memcpy_count;
			CHECK(hip->run_layer_range_batched(0u, 1u, items_a, 2u) == 0);
			CHECK(st->memcpy_count == mc_before_a0 + 2);

			const int mc_before_a1   = st->memcpy_count;
			const int sync_before_a1 = st->event_sync_count;
			CHECK(hip->run_layer_range_batched(1u, 2u, items_a, 2u) == 0);
			CHECK(st->memcpy_count == mc_before_a1);
			CHECK(st->event_sync_count == sync_before_a1);

			const BatchItem items_b[2] = {{0u, 3u}, {2u, 3u}};
			const int mc_before_b   = st->memcpy_count;
			const int sync_before_b = st->event_sync_count;
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, items_b, 2u) == 0);
			CHECK(st->event_sync_count == sync_before_b + 1); /* drained batch_meta_pending_ */
			CHECK(st->memcpy_count == mc_before_b + 2);

			/* Failure on 1st memcpy_async inside upload_batch_meta() (fail_memcpy_after = 0)
			 * drains any prior pending batch metadata and leaves pending_async_ops == 0 */
			const BatchItem items_c0[2] = {{1u, 1u}, {3u, 0u}};
			st->fail_memcpy_after = 0; /* slots H2D fails immediately */
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, items_c0, 2u) == -EIO);
			CHECK(st->pending_async_ops == 0);
			st->fail_memcpy_after = -1;

			/* Cache was invalidated so retry uploads both batch-meta buffers (2 H2D) plus
			 * dirty block-table entries for newly allocated slots 1 & 3 (2 H2D) */
			const int mc_before_retry0 = st->memcpy_count;
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, items_c0, 2u) == 0);
			CHECK(st->memcpy_count == mc_before_retry0 + 4);

			/* Partial failure inside upload_batch_meta(): 1st memcpy_async succeeds,
			 * 2nd memcpy_async fails -> MUST sync() before returning so pending_async_ops == 0! */
			const BatchItem items_c[2] = {{1u, 0u}, {3u, 1u}};
			CHECK(hip->sync() == 0);
			st->fail_memcpy_after = 1; /* slots H2D succeeds, positions H2D fails */
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, items_c, 2u) == -EIO);
			CHECK(st->pending_async_ops == 0); /* drained before returning! */
			st->fail_memcpy_after = -1;

			/* Cache was invalidated on partial failure so retry uploads both buffers and succeeds */
			const int mc_before_retry = st->memcpy_count;
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, items_c, 2u) == 0);
			CHECK(st->memcpy_count == mc_before_retry + 2);

			/* Dense-layer (!lw.is_moe) split-MoE begin returns 0 and zeros out_remote_active */
			{
				macrdna_metal_ctx_t *dmctx = nullptr;
				macrdna_metal_buf_t *dshared = nullptr;
				CHECK(macrdna_metal_ctx_create(&dmctx) == 0);
				CHECK(macrdna_metal_hip_alloc(dmctx, hip->hip_alloc_fns(), 65536u,
							     MACRDNA_METAL_FLAG_ALLOW_STAGED, &dshared) == 0);

				uint32_t dense_remote = 77u;
				CHECK(hip->run_layer_split_moe_begin_slot(
					      0u, 2u, 2u, 2u, 0u, 2u, dshared, 0u, 4096u, true, &dense_remote) == 0);
				CHECK(dense_remote == 0u);

				dense_remote = 88u;
				const BatchItem dense_split_items[2] = {{0u, 4u}, {2u, 4u}};
				CHECK(hip->run_layer_split_moe_begin_batched(
					      1u, dense_split_items, 2u, 0u, 2u, dshared, 0u, 4096u, true, &dense_remote) == 0);
				CHECK(dense_remote == 0u);

				CHECK(macrdna_metal_buf_destroy(dshared) == 0);
				macrdna_metal_ctx_destroy(dmctx);
			}

			/* Slot-specific capture & restore on slot 0 and slot 2 (Linear + FullAttention) */
			StateSnapshot snap0, snap2;
			CHECK(hip->capture_state_snapshot_slot(4u, 2u, 0u, snap0) == -EINVAL);
			CHECK(hip->capture_state_snapshot_slot(0u, 2u, 0u, snap0) == 0);
			CHECK(!snap0.empty());
			CHECK(hip->capture_state_snapshot_slot(2u, 2u, 0u, snap2) == 0);
			CHECK(!snap2.empty());

			CHECK(hip->restore_state_snapshot_slot(4u, snap0) == -EINVAL);
			CHECK(hip->restore_state_snapshot_slot(0u, snap0) == 0);
			CHECK(hip->restore_state_snapshot_slot(2u, snap2) == 0);

			/* Truncated snapshot payload must fail BEFORE reset_slot() (zero memsets/memcpys) */
			StateSnapshot trunc_snap2 = snap2;
			trunc_snap2.payload.pop_back();
			const int memset_before_trunc = st->memset_count;
			const int memcpy_before_trunc = st->memcpy_count;
			CHECK(hip->restore_state_snapshot_slot(2u, trunc_snap2) == -EINVAL);
			CHECK(st->memset_count == memset_before_trunc);
			CHECK(st->memcpy_count == memcpy_before_trunc);

			/* Partial copy failure during capture_state_snapshot_slot drains async ops */
			StateSnapshot bad_snap;
			st->fail_memcpy_after = 1;
			CHECK(hip->capture_state_snapshot_slot(2u, 2u, 0u, bad_snap) == -EIO);
			CHECK(bad_snap.empty());
			CHECK(st->pending_async_ops == 0);
			st->fail_memcpy_after = -1;

			/* Partial copy failure during restore_state_snapshot_slot drains async ops */
			st->fail_memcpy_after = 1;
			CHECK(hip->restore_state_snapshot_slot(2u, snap2) == -EIO);
			CHECK(st->pending_async_ops == 0);
			st->fail_memcpy_after = -1;

			/* Recurrent history mode enabled before load_model() is reset on reload,
			 * while enabling before alloc_state_slots() preserves & allocates buffers */
			CHECK(hip->set_recurrent_history_mode(true, 4u) == 0);
			CHECK(hip->commit_recurrent_slot(0u) == 0);
			CHECK(hip->load_model(q35_gguf, q35_cfg, 0u, q35_cfg.n_layers, true, true) == 0);
			CHECK(hip->commit_recurrent_slot(0u) == -EINVAL);
			CHECK(hip->set_recurrent_history_mode(true, 4u) == 0);
			CHECK(hip->alloc_state_slots(32u, 4u) == 0);
			CHECK(hip->commit_recurrent_slot(0u) == 0);
		}
		CHECK(get_state()->active_allocs == 0);

		/* 11c. MoE split-begin batched + reset_slot(0) vs reset_slot(2) vs OOB + mtp_h_tokens_ clearing */
		TempFile moe_tf;
		write_minimal_qwen35moe_gguf(moe_tf);
		GgufFile moe_gguf;
		ModelConfig moe_cfg;
		CHECK(moe_gguf.open(moe_tf.path) == 0);
		CHECK(moe_gguf.parse_model_config(moe_cfg) == 0);

		reset_state();
		{
			auto hip_trunk  = create_hip_backend(mock_lib_path, elf_hsaco.path);
			auto hip_worker = create_hip_backend(mock_lib_path, elf_hsaco.path);
			CHECK(hip_trunk != nullptr && hip_worker != nullptr);

			ExpertSlice trunk_sl{};
			trunk_sl.exp_start = 2u;
			trunk_sl.exp_end   = moe_cfg.n_experts;
			trunk_sl.load_mtp  = true;
			CHECK(hip_trunk->load_model(moe_gguf, moe_cfg, 0u, moe_cfg.n_layers, true, true, trunk_sl) == 0);
			CHECK(hip_trunk->alloc_state_slots(32u, 4u) == 0);
			CHECK(hip_trunk->max_slots() == 4u);

			ExpertSlice worker_sl{};
			worker_sl.exp_start    = 0u;
			worker_sl.exp_end      = 2u;
			worker_sl.experts_only = true;
			CHECK(hip_worker->load_model(moe_gguf, moe_cfg, 0u, moe_cfg.n_layers, false, false, worker_sl) == 0);
			CHECK(hip_worker->alloc_state_slots(32u, 4u) == 0);
			CHECK(hip_worker->max_slots() == 4u);

			/* Experts-only snapshot capture/restore on non-zero slot */
			StateSnapshot wsnap;
			CHECK(hip_worker->capture_state_snapshot_slot(2u, 2u, 0u, wsnap) == 0);
			CHECK(hip_worker->restore_state_snapshot_slot(2u, wsnap) == 0);

			macrdna_metal_ctx_t *mctx = nullptr;
			macrdna_metal_buf_t *shared = nullptr;
			CHECK(macrdna_metal_ctx_create(&mctx) == 0);
			CHECK(macrdna_metal_hip_alloc(mctx, hip_trunk->hip_alloc_fns(), 65536u,
						     MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);

			const int32_t toks[2] = {1, 2};
			CHECK(hip_trunk->embed_tokens(toks, 2u) == 0);

			/* run_layer_split_moe_begin_batched: n_items == 0 no-op zeros out_remote_active */
			uint32_t remote_active = 99u;
			CHECK(hip_trunk->run_layer_split_moe_begin_batched(
				      0u, nullptr, 0u, 0u, 2u, shared, 0u, 4096u, true, &remote_active) == 0);
			CHECK(remote_active == 0u);

			/* Rejects duplicate slot_id and OOB slot/pos */
			const BatchItem dup_moe[2] = {{2u, 0u}, {2u, 1u}};
			const BatchItem oob_moe[2] = {{0u, 0u}, {4u, 0u}};
			const BatchItem pos_moe[2] = {{0u, 0u}, {2u, 32u}};
			CHECK(hip_trunk->run_layer_split_moe_begin_batched(
				      0u, dup_moe, 2u, 0u, 2u, shared, 0u, 4096u, true, &remote_active) == -EINVAL);
			CHECK(hip_trunk->run_layer_split_moe_begin_batched(
				      0u, oob_moe, 2u, 0u, 2u, shared, 0u, 4096u, true, &remote_active) == -EINVAL);
			CHECK(hip_trunk->run_layer_split_moe_begin_batched(
				      0u, pos_moe, 2u, 0u, 2u, shared, 0u, 4096u, true, &remote_active) == -EINVAL);

			/* Valid split-MoE single-slot (slot 2) and batched (slots 0 & 2) */
			CHECK(hip_trunk->run_layer_split_moe_begin_slot(
				      0u, 2u, 0u, 2u, 0u, 2u, shared, 0u, 4096u, true, &remote_active) == 0);
			CHECK(hip_trunk->run_layer_split_moe_local(0u, 2u) == 0);
			CHECK(hip_trunk->run_layer_split_moe_finish(0u, 2u, shared, 8192u, false, true) == 0);

			const BatchItem moe_batch[2] = {{0u, 0u}, {2u, 2u}};
			CHECK(hip_trunk->run_layer_split_moe_begin_batched(
				      0u, moe_batch, 2u, 0u, 2u, shared, 0u, 4096u, true, &remote_active) == 0);
			CHECK(hip_trunk->run_layer_split_moe_local(0u, 2u) == 0);
			CHECK(hip_trunk->run_layer_split_moe_finish(0u, 2u, shared, 8192u, false, true) == 0);

			/* reset_slot(2u) and OOB reset_slot(99u) must NOT clear slot-0 MTP state,
			 * while reset_slot(0u) MUST clear mtp_h_tokens_ so chained run_mtp_step fails */
			CHECK(hip_trunk->export_mtp_hidden(shared, 0u, 2u, true) == 0);
			CHECK(hip_trunk->run_mtp_step(toks, 0u, 2u, shared, 0u, true, nullptr) == 0);
			std::vector<float> logits(moe_cfg.vocab_size, 0.0f);
			const int32_t dec_tok = 3;

			hip_trunk->reset_slot(2u);
			hip_trunk->reset_slot(99u); /* OOB no-op */
			CHECK(hip_trunk->run_mtp_step(&dec_tok, 2u, 1u, nullptr, 0u, true, logits.data()) == 0);

			/* Truncated slot-0 snapshot must NOT reset slot 0 or clear active mtp_h_tokens_ */
			StateSnapshot moe_snap0;
			CHECK(hip_trunk->capture_state_snapshot_slot(0u, 2u, 2u, moe_snap0) == 0);
			CHECK(moe_snap0.mtp_seq_len == 2u);
			StateSnapshot trunc_moe_snap0 = moe_snap0;
			trunc_moe_snap0.payload.pop_back();
			mock_hip_state *mst = get_state();
			const int memset_before_moe_trunc = mst->memset_count;
			const int memcpy_before_moe_trunc = mst->memcpy_count;
			CHECK(hip_trunk->restore_state_snapshot_slot(0u, trunc_moe_snap0) == -EINVAL);
			CHECK(mst->memset_count == memset_before_moe_trunc);
			CHECK(mst->memcpy_count == memcpy_before_moe_trunc);
			CHECK(hip_trunk->run_mtp_step(&dec_tok, 3u, 1u, nullptr, 0u, true, logits.data()) == 0);

			/* Cross-slot restore: restoring slot-0 snapshot (with mtp_seq_len > 0) into slot 2
			 * skips MTP KV bytes (only 2 main-layer KV memcpys) and preserves slot-0 mtp_h_tokens_ */
			const int memcpy_before_xslot = mst->memcpy_count;
			CHECK(hip_trunk->restore_state_snapshot_slot(2u, moe_snap0) == 0);
			CHECK(mst->memcpy_count == memcpy_before_xslot + 2);
			CHECK(hip_trunk->run_mtp_step(&dec_tok, 4u, 1u, nullptr, 0u, true, logits.data()) == 0);

			hip_trunk->reset_slot(0u);
			CHECK(hip_trunk->run_mtp_step(&dec_tok, 5u, 1u, nullptr, 0u, true, logits.data()) == -EINVAL);

			CHECK(macrdna_metal_buf_destroy(shared) == 0);
			macrdna_metal_ctx_destroy(mctx);
		}
		CHECK(get_state()->active_allocs == 0);

		/* 11d. Batched PLE (mHC + single-stream conv1d) + QSA (dense & mixed dense/sparse) mock dispatch */
		TempFile q4_ple_tf;
		write_minimal_qwen4exp_ple_qsa_gguf(q4_ple_tf);
		GgufFile q4_ple_gguf;
		ModelConfig q4_ple_cfg;
		CHECK(q4_ple_gguf.open(q4_ple_tf.path) == 0);
		CHECK(q4_ple_gguf.parse_model_config(q4_ple_cfg) == 0);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(q4_ple_gguf, q4_ple_cfg, 0u, q4_ple_cfg.n_layers, true, true) == 0);
			CHECK(hip->alloc_state_slots(32u, 4u) == 0);

			const int32_t ple_toks[2] = {4, 7};
			const BatchItem bad_ple[2] = {{0u, 0u}, {4u, 0u}};
			CHECK(hip->set_ple_tokens_batched(bad_ple, ple_toks, 2u) == -EINVAL);
			CHECK(hip->set_ple_tokens_slot(0u, ple_toks, 0u, 2u) == 0);
			CHECK(hip->set_ple_tokens_slot(2u, ple_toks, 0u, 2u) == 0);

			/* Dense-only QSA batch (pos <= indexer_top_k=2) + single-stream PLE mhc_mean_collapse */
			const BatchItem dense_batch[2] = {{0u, 0u}, {2u, 1u}};
			CHECK(hip->set_ple_tokens_batched(dense_batch, ple_toks, 2u) == 0);
			CHECK(hip->embed_tokens(ple_toks, 2u) == 0);
			CHECK(hip->run_layer_range_batched(0u, q4_ple_cfg.n_layers, dense_batch, 2u) == 0);

			/* Mixed dense + sparse QSA batch (slot 0 pos=1 -> dense, slot 2 pos=4 -> sparse > top_k=2) */
			const BatchItem mixed_batch[2] = {{0u, 1u}, {2u, 4u}};
			CHECK(hip->set_ple_tokens_batched(mixed_batch, ple_toks, 2u) == 0);
			CHECK(hip->embed_tokens(ple_toks, 2u) == 0);
			CHECK(hip->run_layer_range_batched(0u, q4_ple_cfg.n_layers, mixed_batch, 2u) == 0);

			/* PLE + QSA cross-slot snapshot capture, restore (re-pools QSA), & truncated non-corruption */
			StateSnapshot q4_snap2;
			CHECK(hip->capture_state_snapshot_slot(2u, 4u, 0u, q4_snap2) == 0);
			CHECK(!q4_snap2.empty());
			CHECK(q4_snap2.ple_tail_tokens.size() == 4u);
			CHECK(hip->restore_state_snapshot_slot(2u, q4_snap2) == 0);

			StateSnapshot q4_trunc = q4_snap2;
			q4_trunc.payload.pop_back();
			mock_hip_state *qst = get_state();
			const int memset_before_q4 = qst->memset_count;
			const int memcpy_before_q4 = qst->memcpy_count;
			CHECK(hip->restore_state_snapshot_slot(2u, q4_trunc) == -EINVAL);
			CHECK(qst->memset_count == memset_before_q4);
			CHECK(qst->memcpy_count == memcpy_before_q4);

			/* Kernel launch failure inside run_qsa_pool_range() during restore drains async ops */
			qst->fail_launch_after = 0;
			CHECK(hip->restore_state_snapshot_slot(2u, q4_snap2) == -EIO);
			CHECK(qst->pending_async_ops == 0);
			qst->fail_launch_after = -1;
		}
	}

	/* 12. Stage 2b.4: Paged KV (F16/Q8_0/Q4_0), Split-K FlashDecoding, Dirty Block-Table Sync,
	 *     Exhaustive OOM Rollback, -ENOSPC Atomicity, CoW Sharing + skip_kv_blocks, & Paged Export/Import */
	{
		/* 12a. head_dim = 48 (not multiple of 32): F16 succeeds, Q8_0 / Q4_0 rejected with -EINVAL */
		TempFile q3_hd48_tf;
		write_minimal_qwen3_gguf(q3_hd48_tf, 48u);
		GgufFile q3_hd48_gguf;
		ModelConfig q3_hd48_cfg;
		CHECK(q3_hd48_gguf.open(q3_hd48_tf.path) == 0);
		CHECK(q3_hd48_gguf.parse_model_config(q3_hd48_cfg) == 0);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(q3_hd48_gguf, q3_hd48_cfg, 0u, q3_hd48_cfg.n_layers, true, true) == 0);

			KvPoolConfig bad_q8{64u, 2u, 64u, KvCacheType::Q8_0, KvCacheType::F16};
			KvPoolConfig bad_q4{64u, 2u, 64u, KvCacheType::F16, KvCacheType::Q4_0};
			CHECK(hip->alloc_state_paged(bad_q8) == -EINVAL);
			CHECK(hip->alloc_state_paged(bad_q4) == -EINVAL);

			KvPoolConfig ok_f16{64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16};
			CHECK(hip->alloc_state_paged(ok_f16) == 0);
			const KvPoolStats ks = hip->kv_pool_stats();
			CHECK(ks.block_size == kKvBlockSize);
			CHECK(ks.total_blocks == 4u);
			CHECK(ks.free_blocks == 4u);
			CHECK(ks.kv_type_k == KvCacheType::F16);
			CHECK(ks.kv_type_v == KvCacheType::F16);

			/* Exercises use_group32 == 0 fallback path in kv_cache_write_paged */
			const int32_t tok = 1;
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_slot(0u, q3_hd48_cfg.n_layers, 0u, 0u, 1u) == 0);
			CHECK(get_state()->launch_kv_write_paged == 2);
			CHECK(get_state()->launch_gqa_paged == 2);
		}
		CHECK(get_state()->active_allocs == 0);

		/* 12b. head_dim = 64: F16 / Q8_0 / Q4_0 / mixed + Exhaustive OOM injection across EVERY hipMalloc */
		TempFile q3_hd64_tf;
		write_minimal_qwen3_gguf(q3_hd64_tf, 64u);
		GgufFile q3_hd64_gguf;
		ModelConfig q3_hd64_cfg;
		CHECK(q3_hd64_gguf.open(q3_hd64_tf.path) == 0);
		CHECK(q3_hd64_gguf.parse_model_config(q3_hd64_cfg) == 0);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(q3_hd64_gguf, q3_hd64_cfg, 0u, q3_hd64_cfg.n_layers, true, true) == 0);

			mock_hip_state *st = get_state();
			const int base_allocs = st->active_allocs;

			/* Probe every hipMalloc site inside alloc_state_paged (block_table_buf_, splitk_o_buf_,
			 * splitk_ml_buf_, layer 0 k_pool/v_pool, layer 1 k_pool/v_pool) */
			const KvPoolConfig q8_cfg{128u, 2u, 128u, KvCacheType::Q8_0, KvCacheType::Q4_0};
			int oom_sites = 0;
			for (int fail_at = 0; fail_at < 12; fail_at++) {
				st->free_while_async_pending = 0;
				st->fail_malloc_after = fail_at;
				const int rc = hip->alloc_state_paged(q8_cfg);
				st->fail_malloc_after = -1;
				if (rc == -ENOMEM) {
					oom_sites++;
					CHECK(st->free_while_async_pending == 0);
					CHECK(st->active_allocs == base_allocs); /* 0 leaked allocations! */
					CHECK(hip->kv_pool_stats().total_blocks == 0u);
				} else {
					CHECK(rc == 0);
					break;
				}
			}
			/* Expect 7 hipMalloc sites: block_table + splitk_o + splitk_ml + 2 layers * (k_pool + v_pool) */
			CHECK(oom_sites == 7);

			/* Invalid KvCacheType enum value rejected with -EINVAL */
			KvPoolConfig bad_enum{64u, 2u, 64u, static_cast<KvCacheType>(99), KvCacheType::F16};
			CHECK(hip->alloc_state_paged(bad_enum) == -EINVAL);

			/* Initial block_table_buf_ H2D upload failure inside alloc_state_paged drains cleanly with 0 leaks */
			st->free_while_async_pending = 0;
			st->fail_memcpy_after = 0;
			CHECK(hip->alloc_state_paged(q8_cfg) == -EIO);
			st->fail_memcpy_after = -1;
			CHECK(st->free_while_async_pending == 0);
			CHECK(st->pending_async_ops == 0);
			CHECK(st->active_allocs == base_allocs);
			CHECK(hip->kv_pool_stats().total_blocks == 0u);

			/* Default pool sizing on alloc_state_slots(20, 4) (max_seq_len % 16 != 0):
			 * must allocate max_slots * ceil(20 / 16) = 4 * 2 = 8 blocks (NOT ceil(80 / 16) = 5)
			 * so all 4 concurrent slots can advance to pos=19 without hitting -ENOSPC. */
			CHECK(hip->alloc_state_slots(20u, 4u) == 0);
			CHECK(hip->kv_pool_stats().total_blocks == 8u);
			CHECK(hip->kv_pool_stats().free_blocks == 8u);
			{
				const std::vector<int32_t> tok20_slot(20u, 1);
				CHECK(hip->embed_tokens(tok20_slot.data(), 20u) == 0);
				for (uint32_t s = 0u; s < 4u; s++)
					CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, s, 0u, 20u) == 0);
				CHECK(hip->kv_pool_stats().used_blocks == 8u);
				CHECK(hip->kv_pool_stats().free_blocks == 0u);
			}

			/* Verify all 3 quant formats succeed cleanly and report exact row sizes */
			const KvCacheType types[3] = {KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0};
			for (KvCacheType kt : types) {
				KvPoolConfig pcfg{64u, 2u, 64u, kt, kt};
				CHECK(hip->alloc_state_paged(pcfg) == 0);
				const KvPoolStats ks = hip->kv_pool_stats();
				CHECK(ks.kv_type_k == kt && ks.kv_type_v == kt);
				CHECK(ks.total_blocks == 4u && ks.free_blocks == 4u);
				const size_t exp_bytes = 10u * q3_hd64_cfg.n_kv_heads * 2u * kv_row_bytes(kt, 64u);
				CHECK(hip->layer_state_bytes(0u, 10u) == exp_bytes);
			}

			/* 12c. Dirty block-table H2D sync ONLY on block boundaries + Adaptive Split-K (< 512 vs >= 512) */
			KvPoolConfig long_cfg{768u, 2u, 1536u, KvCacheType::Q8_0, KvCacheType::Q8_0};
			CHECK(hip->alloc_state_paged(long_cfg) == 0);

			const int32_t tok = 2;
			CHECK(hip->embed_tokens(&tok, 1u) == 0);

			/* Step pos=0: allocates block 0 -> 1 block-table H2D (4 bytes), short seq -> gqa_attention_paged */
			st->h2d_memcpy_count = 0;
			st->launch_kv_write_paged = 0;
			st->launch_gqa_paged = 0;
			st->launch_gqa_paged_splitk = 0;
			st->launch_gqa_splitk_reduce = 0;
			CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, 0u, 1u) == 0);
			CHECK(st->h2d_memcpy_count == 1);
			CHECK(st->last_h2d_bytes == sizeof(uint32_t));
			CHECK(st->launch_kv_write_paged == 2);
			CHECK(st->launch_gqa_paged == 2);
			CHECK(st->launch_gqa_paged_splitk == 0);
			CHECK(st->launch_gqa_splitk_reduce == 0);

			/* Steps pos=1..15 (same 16-token block 0): ZERO H2D block-table copies! */
			const int h2d_after_blk0 = st->h2d_memcpy_count;
			for (uint32_t p = 1u; p < kKvBlockSize; p++) {
				CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, p, 1u) == 0);
			}
			CHECK(st->h2d_memcpy_count == h2d_after_blk0); /* 0 block-table H2D copies on steps 1..15! */
			CHECK(st->launch_gqa_paged_splitk == 0);

			/* Step pos=16 (crosses into block 1): exactly 1 dirty H2D copy of 4 bytes,
			 * and drains prior block_table_pending_ cleanly if another boundary follows immediately! */
			CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, 16u, 1u) == 0);
			CHECK(st->h2d_memcpy_count == h2d_after_blk0 + 1);
			CHECK(st->last_h2d_bytes == sizeof(uint32_t));

			/* Step pos=32 without intervening sync() exercises drain-before-overwrite on block_table_pending_ */
			const int syncs_before_blk2 = st->event_sync_count;
			CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, 32u, 1u) == 0);
			CHECK(st->event_sync_count == syncs_before_blk2 + 1);
			CHECK(st->h2d_memcpy_count == h2d_after_blk0 + 2);

			/* Partial failure inside sync_block_tables(): slot 0 & slot 1 both dirty,
			 * fail 2nd H2D -> drains pending async ops, keeps dirty flags, retry succeeds */
			CHECK(hip->sync() == 0);
			const BatchItem grow_both[2] = {{0u, 48u}, {1u, 0u}};
			CHECK(hip->reserve_batch_kv_blocks(grow_both, 2u) == 0);
			/* Upload batch meta once via clean call or trigger fail on 4th memcpy (2 batch meta + 1st bt ok, 2nd bt fail) */
			const int32_t toks2[2] = {2, 3};
			CHECK(hip->embed_tokens(toks2, 2u) == 0);
			CHECK(hip->sync() == 0);
			st->fail_memcpy_after = 3; /* batch_slots ok, batch_pos ok, slot0 bt ok, slot1 bt FAILS */
			CHECK(hip->run_layer_range_batched(0u, q3_hd64_cfg.n_layers, grow_both, 2u) == -EIO);
			CHECK(st->pending_async_ops == 0);
			st->fail_memcpy_after = -1;
			CHECK(hip->run_layer_range_batched(0u, q3_hd64_cfg.n_layers, grow_both, 2u) == 0);

			/* Boundary check: pos=510 (seq_len=511 < 512) stays single-pass gqa_attention_paged */
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			st->launch_gqa_paged = 0;
			st->launch_gqa_paged_splitk = 0;
			st->launch_gqa_splitk_reduce = 0;
			CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, 510u, 1u) == 0);
			CHECK(st->launch_gqa_paged == 2);
			CHECK(st->launch_gqa_paged_splitk == 0);
			CHECK(st->launch_gqa_splitk_reduce == 0);

			/* Long sequence pos=600 (seq_len=601 >= 512): dispatches gqa_attention_paged_splitk + gqa_splitk_reduce! */
			st->launch_gqa_paged = 0;
			st->launch_gqa_paged_splitk = 0;
			st->launch_gqa_splitk_reduce = 0;
			st->last_splitk_gz = 0u;
			CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, 600u, 1u) == 0);
			CHECK(st->launch_gqa_paged == 0);
			CHECK(st->launch_gqa_paged_splitk == 2);
			CHECK(st->launch_gqa_splitk_reduce == 2);
			CHECK(st->last_splitk_gz >= 2u);

			/* Batched long sequence (slot 0 @ 600, slot 1 @ 600): also dispatches Split-K */
			CHECK(hip->embed_tokens(toks2, 2u) == 0);
			st->launch_gqa_paged = 0;
			st->launch_gqa_paged_splitk = 0;
			st->launch_gqa_splitk_reduce = 0;
			const BatchItem long_batch[2] = {{0u, 600u}, {1u, 600u}};
			CHECK(hip->run_layer_range_batched(0u, q3_hd64_cfg.n_layers, long_batch, 2u) == 0);
			CHECK(st->launch_gqa_paged == 0);
			CHECK(st->launch_gqa_paged_splitk == 2);
			CHECK(st->launch_gqa_splitk_reduce == 2);
			CHECK(st->last_splitk_gz >= 2u);

			/* splitk_max_items_ prefill fallback: n_tokens (4) > max_slots (2) at pos=512 (seq_len=516 >= 512)
			 * must fall back to single-pass gqa_attention_paged without overrunning Split-K scratch! */
			const int32_t toks4[4] = {2, 3, 4, 5};
			CHECK(hip->embed_tokens(toks4, 4u) == 0);
			st->launch_gqa_paged = 0;
			st->launch_gqa_paged_splitk = 0;
			st->launch_gqa_splitk_reduce = 0;
			CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, 512u, 4u) == 0);
			CHECK(st->launch_gqa_paged == 2);
			CHECK(st->launch_gqa_paged_splitk == 0);
			CHECK(st->launch_gqa_splitk_reduce == 0);

			/* 12d. reserve_batch_kv_blocks & forward -ENOSPC atomicity on tight pool */
			KvPoolConfig tight_cfg{64u, 4u, 48u, KvCacheType::Q8_0, KvCacheType::Q8_0}; /* 3 blocks total */
			CHECK(hip->alloc_state_paged(tight_cfg) == 0);
			CHECK(hip->kv_pool_stats().total_blocks == 3u);
			CHECK(hip->kv_pool_stats().free_blocks == 3u);

			const std::vector<int32_t> tok20(20u, 1);
			CHECK(hip->embed_tokens(tok20.data(), 20u) == 0);
			CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, 0u, 20u) == 0);
			CHECK(hip->kv_pool_stats().used_blocks == 2u);
			CHECK(hip->kv_pool_stats().free_blocks == 1u);

			/* Needs 2 blocks across slots 1 & 2 when only 1 block is free -> atomic -ENOSPC */
			const BatchItem oom_batch[2] = {{1u, 0u}, {2u, 0u}};
			CHECK(!hip->can_reserve_batch_kv_blocks(oom_batch, 2u));
			CHECK(hip->kv_pool_stats().used_blocks == 2u);
			CHECK(hip->kv_pool_stats().free_blocks == 1u);
			const BatchItem ok_batch[1] = {{1u, 0u}};
			CHECK(hip->can_reserve_batch_kv_blocks(ok_batch, 1u));
			CHECK(hip->kv_pool_stats().used_blocks == 2u);
			CHECK(hip->kv_pool_stats().free_blocks == 1u);
			CHECK(hip->reserve_batch_kv_blocks(oom_batch, 2u) == -ENOSPC);
			CHECK(hip->kv_pool_stats().used_blocks == 2u);
			CHECK(hip->kv_pool_stats().free_blocks == 1u);
			CHECK(hip->run_layer_range_batched(0u, q3_hd64_cfg.n_layers, oom_batch, 2u) == -ENOSPC);
			CHECK(hip->kv_pool_stats().used_blocks == 2u);
			CHECK(hip->kv_pool_stats().free_blocks == 1u);

			/* Single-slot prefill exceeding remaining capacity -> -ENOSPC without mutation */
			CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 1u, 0u, 20u) == -ENOSPC);
			CHECK(hip->kv_pool_stats().used_blocks == 2u);
			CHECK(hip->kv_pool_stats().free_blocks == 1u);

			/* 12f. Paged PrefillDecode export_layer_state / import_layer_state across 2 blocks + partial slice */
			KvPoolConfig xfer_cfg{64u, 2u, 64u, KvCacheType::Q8_0, KvCacheType::Q4_0};
			CHECK(hip->alloc_state_paged(xfer_cfg) == 0);
			macrdna_metal_ctx_t *mctx = nullptr;
			macrdna_metal_buf_t *shared = nullptr;
			CHECK(macrdna_metal_ctx_create(&mctx) == 0);
			CHECK(macrdna_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
						     MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
			struct macrdna_metal_buf_info bi{};
			CHECK(macrdna_metal_buf_get_info(shared, &bi) == 0);

			/* Exporting unallocated blocks fails with -EINVAL */
			CHECK(hip->export_layer_state(0u, 0u, 20u, shared, 0u) == -EINVAL);

			/* Write distinctive byte pattern across 20 tokens (2 blocks) via import, then export & verify exact bytes */
			const size_t bytes_20 = hip->layer_state_bytes(0u, 20u);
			std::vector<uint8_t> pattern20(bytes_20);
			for (size_t i = 0; i < bytes_20; i++)
				pattern20[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
			std::memcpy(bi.cpu_ptr, pattern20.data(), bytes_20);
			CHECK(hip->import_layer_state(0u, 0u, 20u, shared, 0u) == 0);
			CHECK(hip->kv_pool_stats().used_blocks == 2u);

			std::memset(bi.cpu_ptr, 0, bytes_20);
			CHECK(hip->export_layer_state(0u, 0u, 20u, shared, 0u) == 0);
			CHECK(std::memcmp(bi.cpu_ptr, pattern20.data(), bytes_20) == 0);

			/* Unaligned partial-block import [5..20) must preserve tokens [0..5) in block 0! */
			const size_t bytes_15 = hip->layer_state_bytes(0u, 15u);
			std::vector<uint8_t> patch15(bytes_15, 0xA5u);
			std::memcpy(bi.cpu_ptr, patch15.data(), bytes_15);
			CHECK(hip->import_layer_state(0u, 5u, 15u, shared, 0u) == 0);

			std::memset(bi.cpu_ptr, 0, bytes_20);
			CHECK(hip->export_layer_state(0u, 0u, 20u, shared, 0u) == 0);
			const size_t k_tok_bytes = q3_hd64_cfg.n_kv_heads * kv_row_bytes(KvCacheType::Q8_0, 64u);
			const size_t v_tok_bytes = q3_hd64_cfg.n_kv_heads * kv_row_bytes(KvCacheType::Q4_0, 64u);
			const auto *exp_ptr = static_cast<const uint8_t *>(bi.cpu_ptr);
			/* Tokens 0..4 preserved identically; tokens 5..19 updated to 0xA5 */
			CHECK(std::memcmp(exp_ptr, pattern20.data(), 5u * k_tok_bytes) == 0);
			for (size_t i = 5u * k_tok_bytes; i < 20u * k_tok_bytes; i++)
				CHECK(exp_ptr[i] == 0xA5u);
			const uint8_t *exp_v = exp_ptr + 20u * k_tok_bytes;
			const uint8_t *pat_v = pattern20.data() + 20u * k_tok_bytes;
			CHECK(std::memcmp(exp_v, pat_v, 5u * v_tok_bytes) == 0);
			for (size_t i = 5u * v_tok_bytes; i < 20u * v_tok_bytes; i++)
				CHECK(exp_v[i] == 0xA5u);

			/* Mid-transfer fail_memcpy_after inside import_layer_state drains pending async ops cleanly
			 * on both full-block [0..20) and unaligned partial-block scatter [5..20) paths */
			std::memcpy(bi.cpu_ptr, pattern20.data(), bytes_20);
			st->fail_memcpy_after = 1; /* block 0 K succeeds, block 0 V fails */
			CHECK(hip->import_layer_state(0u, 0u, 20u, shared, 0u) == -EIO);
			st->fail_memcpy_after = -1;
			CHECK(st->pending_async_ops == 0);

			std::memcpy(bi.cpu_ptr, patch15.data(), bytes_15);
			st->fail_memcpy_after = 1; /* partial block head 0 K succeeds, head 0 V fails */
			CHECK(hip->import_layer_state(0u, 5u, 15u, shared, 0u) == -EIO);
			st->fail_memcpy_after = -1;
			CHECK(st->pending_async_ops == 0);

			/* CoW write-guard on import_layer_state: committed block 0 cannot be overwritten */
			std::vector<int32_t> commit16(16u, 7);
			CHECK(hip->commit_full_kv_blocks(0u, commit16.data(), 0u, 16u) == 0);
			CHECK(hip->import_layer_state(0u, 0u, 16u, shared, 0u) == -EINVAL);
			CHECK(hip->import_layer_state(0u, 5u, 15u, shared, 0u) == -EINVAL);
			/* Uncommitted block 1 [16..20) remains writable */
			CHECK(hip->import_layer_state(0u, 16u, 4u, shared, 0u) == 0);

			CHECK(macrdna_metal_buf_destroy(shared) == 0);
			macrdna_metal_ctx_destroy(mctx);
		}
		CHECK(get_state()->active_allocs == 0);

		/* 12e. CoW prefix sharing + restore_state_snapshot_slot(..., skip_kv_blocks) on hybrid Qwen3.5 */
		TempFile q35_hd64_tf;
		write_minimal_qwen35_gguf(q35_hd64_tf, 64u);
		GgufFile q35_hd64_gguf;
		ModelConfig q35_hd64_cfg;
		CHECK(q35_hd64_gguf.open(q35_hd64_tf.path) == 0);
		CHECK(q35_hd64_gguf.parse_model_config(q35_hd64_cfg) == 0);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(q35_hd64_gguf, q35_hd64_cfg, 0u, q35_hd64_cfg.n_layers, true, true) == 0);

			KvPoolConfig hyb_cfg{64u, 4u, 128u, KvCacheType::Q8_0, KvCacheType::Q4_0};
			CHECK(hip->alloc_state_paged(hyb_cfg) == 0);

			std::vector<int32_t> prompt37(37u);
			for (uint32_t i = 0u; i < 37u; i++)
				prompt37[i] = static_cast<int32_t>((i % 15u) + 1u);
			CHECK(hip->embed_tokens(prompt37.data(), 37u) == 0);
			CHECK(hip->run_layer_range_slot(0u, q35_hd64_cfg.n_layers, 0u, 0u, 37u) == 0);
			CHECK(hip->commit_full_kv_blocks(0u, prompt37.data(), 0u, 37u) == 0);
			CHECK(hip->kv_pool_stats().used_blocks == 3u); /* 2 full sealed + 1 partial trailing */

			StateSnapshot snap37;
			CHECK(hip->capture_state_snapshot_slot(0u, 37u, 0u, snap37) == 0);
			CHECK(snap37.payload.size() >= sizeof(StateSnapshotHeader));
			StateSnapshotHeader hdr37{};
			std::memcpy(&hdr37, snap37.payload.data(), sizeof(hdr37));
			CHECK(hdr37.magic == kSnapMagicHip && hdr37.version == 2u);
			CHECK(hdr37.kv_type_k == static_cast<uint32_t>(KvCacheType::Q8_0));
			CHECK(hdr37.kv_type_v == static_cast<uint32_t>(KvCacheType::Q4_0));

			/* Read-only count_matching_prefix_blocks does not mutate stats or refcounts */
			CHECK(hip->count_matching_prefix_blocks(prompt37.data(), 37u) == 2u);
			CHECK(hip->kv_pool_stats().shared_block_hits == 0u);
			CHECK(hip->kv_pool_stats().used_blocks == 3u);

			/* CoW write-guards reject overwriting committed blocks 0..1 on slot 0 */
			{
				const int32_t tok1 = 1;
				CHECK(hip->embed_tokens(&tok1, 1u) == 0);
				CHECK(hip->run_layer_range_slot(0u, q35_hd64_cfg.n_layers, 0u, 16u, 1u) == -EINVAL);
				const int32_t toks2[2] = {1, 2};
				CHECK(hip->embed_tokens(toks2, 2u) == 0);
				const BatchItem cow_bad[2] = {{2u, 0u}, {0u, 16u}};
				CHECK(hip->run_layer_range_batched(0u, q35_hd64_cfg.n_layers, cow_bad, 2u) == -EINVAL);
				CHECK(hip->kv_pool_stats().used_blocks == 3u); /* slot 2 was NOT mutated */
			}

			/* Pin 2 full blocks (32 tokens) on slot 1 via CoW prefix sharing */
			uint32_t matched = 0u;
			CHECK(hip->match_and_pin_prefix_blocks(1u, prompt37.data(), 32u, matched) == 0);
			CHECK(matched == 32u);
			CHECK(hip->kv_pool_stats().shared_block_hits == 2u);
			CHECK(hip->kv_pool_stats().used_blocks == 3u); /* blocks 0 & 1 shared! */

			/* Invalid skip_kv_blocks > pinned rejected without mutating slot 1 */
			CHECK(hip->restore_state_snapshot_slot(1u, snap37, 37u, 3u) == -EINVAL);
			CHECK(hip->kv_pool_stats().used_blocks == 3u);

			/* Restore with skip_kv_blocks=2 skips pinned blocks 0 & 1:
			 * copies ONLY block 2 (1 K + 1 V) + 2 linear recurrent buffers = 4 H2D memcpys! */
			mock_hip_state *st = get_state();
			const int h2d_before_skip = st->h2d_memcpy_count;
			CHECK(hip->restore_state_snapshot_slot(1u, snap37, 37u, 2u) == 0);
			CHECK(st->h2d_memcpy_count == h2d_before_skip + 4);
			CHECK(hip->kv_pool_stats().used_blocks == 4u); /* 2 shared + 2 private trailing */

			/* Compare against full restore (skip_kv_blocks=0) on slot 2:
			 * copies all 3 blocks (3 K + 3 V) + 2 linear recurrent buffers = 8 H2D memcpys! */
			const int h2d_before_full = st->h2d_memcpy_count;
			CHECK(hip->restore_state_snapshot_slot(2u, snap37, 37u, 0u) == 0);
			CHECK(st->h2d_memcpy_count == h2d_before_full + 8);
			CHECK(hip->kv_pool_stats().used_blocks == 7u);

			/* Truncating slot 1 releases its private trailing block and decrements shared refcount */
			hip->truncate_slot_kv_blocks(1u, 1u);
			CHECK(hip->kv_pool_stats().used_blocks == 6u);

			/* match_and_pin_prefix_blocks with n_tokens == 0 clears prior blocks on slot 2 */
			uint32_t matched_zero = 99u;
			CHECK(hip->match_and_pin_prefix_blocks(2u, nullptr, 0u, matched_zero) == 0);
			CHECK(matched_zero == 0u);
			CHECK(hip->kv_pool_stats().used_blocks == 3u);

			/* Mid-transfer fail_memcpy_after on capture_state_snapshot_slot & restore_state_snapshot_slot
			 * drains all pending async ops before freeing outer-scope staging vectors */
			{
				StateSnapshot snap_fail;
				st->fail_memcpy_after = 1; /* block 0 K D2H succeeds, block 0 V D2H fails */
				CHECK(hip->capture_state_snapshot_slot(0u, 37u, 0u, snap_fail) == -EIO);
				st->fail_memcpy_after = -1;
				CHECK(st->pending_async_ops == 0);
				CHECK(snap_fail.empty());

				st->fail_memcpy_after = 1; /* block 0 K H2D succeeds, block 0 V H2D fails */
				CHECK(hip->restore_state_snapshot_slot(2u, snap37, 37u, 0u) == -EIO);
				st->fail_memcpy_after = -1;
				CHECK(st->pending_async_ops == 0);
				hip->reset_slot(2u);
			}

			/* [C1] Regression: restore_state_snapshot_slot(..., skip_kv_blocks) when
			 * 0 < skip_kv_blocks < cur_blks MUST release shared logical block [skip_kv_blocks]
			 * and allocate a fresh private block rather than overwriting peer slot 0's shared block! */
			{
				CHECK(hip->alloc_state_paged(hyb_cfg) == 0); /* fresh 8-block pool */
				std::vector<int32_t> prompt48(48u);
				for (uint32_t i = 0u; i < 48u; i++)
					prompt48[i] = static_cast<int32_t>((i % 13u) + 1u);
				CHECK(hip->embed_tokens(prompt48.data(), 48u) == 0);
				CHECK(hip->run_layer_range_slot(0u, q35_hd64_cfg.n_layers, 0u, 0u, 48u) == 0);
				StateSnapshot snap48_pat;
				CHECK(hip->capture_state_snapshot_slot(0u, 48u, 0u, snap48_pat) == 0);
				/* Paint distinctive non-zero bytes after header so in-place clobber is unmistakable */
				for (size_t i = sizeof(StateSnapshotHeader); i < snap48_pat.payload.size(); i++)
					snap48_pat.payload[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
				CHECK(hip->restore_state_snapshot_slot(0u, snap48_pat, 48u, 0u) == 0);
				CHECK(hip->commit_full_kv_blocks(0u, prompt48.data(), 0u, 48u) == 0);
				CHECK(hip->kv_pool_stats().used_blocks == 3u);

				StateSnapshot snap48_before;
				CHECK(hip->capture_state_snapshot_slot(0u, 48u, 0u, snap48_before) == 0);
				CHECK(snap48_before.payload == snap48_pat.payload);

				/* Pin ALL 3 blocks (cur_blks = 3, sharing physical block 2 with slot 0!) on slot 1 */
				uint32_t m48 = 0u;
				CHECK(hip->match_and_pin_prefix_blocks(1u, prompt48.data(), 48u, m48) == 0);
				CHECK(m48 == 48u);
				CHECK(hip->kv_pool_stats().used_blocks == 3u);

				/* Build alternate 37-token snapshot filled with 0xA7 after header */
				StateSnapshot snap37_alt = snap37;
				for (size_t i = sizeof(StateSnapshotHeader); i < snap37_alt.payload.size(); i++)
					snap37_alt.payload[i] = 0xA7u;

				/* Restore slot 1 with skip_kv_blocks=2 (< cur_blks=3) and copy_seq=37 (need_blks=3):
				 * MUST release shared block 2 and allocate a fresh private block 2! */
				CHECK(hip->restore_state_snapshot_slot(1u, snap37_alt, 37u, 2u) == 0);
				CHECK(hip->kv_pool_stats().used_blocks == 4u);

				/* Slot 0's shared block 2 MUST remain byte-for-byte identical! */
				StateSnapshot snap48_after;
				CHECK(hip->capture_state_snapshot_slot(0u, 48u, 0u, snap48_after) == 0);
				CHECK(snap48_after.payload == snap48_before.payload);

				/* Slot 1's snapshot must carry Slot 0's bytes on blocks 0..1 and 0xA7 on tokens 32..36 */
				StateSnapshot snap37_slot1;
				CHECK(hip->capture_state_snapshot_slot(1u, 37u, 0u, snap37_slot1) == 0);
				const size_t rec_bytes = snap48_before.payload.size() - sizeof(StateSnapshotHeader) -
							 48u * q35_hd64_cfg.n_kv_heads *
								 (kv_row_bytes(KvCacheType::Q8_0, 64u) +
								  kv_row_bytes(KvCacheType::Q4_0, 64u));
				const size_t k_off_s1 = sizeof(StateSnapshotHeader) + rec_bytes;
				const size_t k_tok_b  = q35_hd64_cfg.n_kv_heads * kv_row_bytes(KvCacheType::Q8_0, 64u);
				/* Layer 0 recurrent bytes updated to 0xA7 */
				for (size_t i = sizeof(StateSnapshotHeader); i < k_off_s1; i++)
					CHECK(snap37_slot1.payload[i] == 0xA7u);
				/* Layer 1 K tokens 0..31 match pinned Slot 0 bytes; tokens 32..36 match 0xA7 */
				CHECK(std::memcmp(snap37_slot1.payload.data() + k_off_s1,
						  snap48_before.payload.data() + k_off_s1,
						  32u * k_tok_b) == 0);
				for (size_t i = 32u * k_tok_b; i < 37u * k_tok_b; i++)
					CHECK(snap37_slot1.payload[k_off_s1 + i] == 0xA7u);

				/* [C1] -ENOSPC atomicity for BOTH skip_kv_blocks > 0 AND skip_kv_blocks == 0:
				 * Tight 4-block pool: Slot 0 owns 3 sealed blocks, Slot 1 shares all 3, Slot 2 owns 1 -> 0 free */
				KvPoolConfig tight4{64u, 4u, 64u, KvCacheType::Q8_0, KvCacheType::Q4_0};
				CHECK(hip->alloc_state_paged(tight4) == 0);
				CHECK(hip->kv_pool_stats().total_blocks == 4u);
				CHECK(hip->restore_state_snapshot_slot(0u, snap48_pat, 48u, 0u) == 0);
				CHECK(hip->commit_full_kv_blocks(0u, prompt48.data(), 0u, 48u) == 0);
				CHECK(hip->match_and_pin_prefix_blocks(1u, prompt48.data(), 48u, m48) == 0);
				CHECK(m48 == 48u);

				/* Populate slot 2 with 1 block (16 tokens) + distinctive recurrent bytes */
				const std::vector<int32_t> tok16(16u, 3);
				CHECK(hip->embed_tokens(tok16.data(), 16u) == 0);
				CHECK(hip->run_layer_range_slot(0u, q35_hd64_cfg.n_layers, 2u, 0u, 16u) == 0);
				StateSnapshot snap16_s2;
				CHECK(hip->capture_state_snapshot_slot(2u, 16u, 0u, snap16_s2) == 0);
				for (size_t i = sizeof(StateSnapshotHeader); i < snap16_s2.payload.size(); i++)
					snap16_s2.payload[i] = 0x5Du;
				CHECK(hip->restore_state_snapshot_slot(2u, snap16_s2, 16u, 0u) == 0);
				CHECK(hip->kv_pool_stats().used_blocks == 4u);
				CHECK(hip->kv_pool_stats().free_blocks == 0u);

				/* Case A: skip_kv_blocks > 0 on full pool (slot 1's block 2 is shared, so reclaimable == 0)
				 * -> -ENOSPC with ZERO mutation to slot 1 */
				CHECK(hip->restore_state_snapshot_slot(1u, snap37_alt, 37u, 2u) == -ENOSPC);
				CHECK(hip->kv_pool_stats().used_blocks == 4u);
				CHECK(hip->kv_pool_stats().free_blocks == 0u);
				StateSnapshot check_s1;
				CHECK(hip->capture_state_snapshot_slot(1u, 48u, 0u, check_s1) == 0);

				/* Case B: skip_kv_blocks == 0 on full pool (slot 2 has 1 exclusive block, needs 3 -> short by 2)
				 * -> -ENOSPC with ZERO mutation to slot 2's KV AND recurrent state! */
				CHECK(hip->restore_state_snapshot_slot(2u, snap48_pat, 48u, 0u) == -ENOSPC);
				CHECK(hip->kv_pool_stats().used_blocks == 4u);
				CHECK(hip->kv_pool_stats().free_blocks == 0u);
				StateSnapshot snap16_s2_after;
				CHECK(hip->capture_state_snapshot_slot(2u, 16u, 0u, snap16_s2_after) == 0);
				CHECK(snap16_s2_after.payload == snap16_s2.payload);

				/* ExpertSplit begin on hybrid layer 0 (LinearAttention) with has_paged_kv_ == true:
				 * MUST reject -ENOSPC and CoW -EINVAL BEFORE launching any LinearAttention kernels! */
				macrdna_metal_ctx_t *hmctx = nullptr;
				macrdna_metal_buf_t *hshared = nullptr;
				CHECK(macrdna_metal_ctx_create(&hmctx) == 0);
				CHECK(macrdna_metal_hip_alloc(hmctx, hip->hip_alloc_fns(), 65536u,
							     MACRDNA_METAL_FLAG_ALLOW_STAGED, &hshared) == 0);
				uint32_t rem_act = 99u;
				const int launches_before = st->launch_count;
				const int32_t t1 = 1;
				CHECK(hip->embed_tokens(&t1, 1u) == 0);
				/* Slot 3 needs 1 block on full pool -> -ENOSPC before LinearAttention runs */
				CHECK(hip->run_layer_split_moe_begin_slot(0u, 3u, 0u, 1u, 0u, 2u,
									  hshared, 0u, 4096u, true, &rem_act) == -ENOSPC);
				CHECK(st->launch_count == launches_before + 1); /* only embed_tokens launched */
				/* Batched on layer 0 with slot 3 needing a block -> -ENOSPC before LinearAttention runs */
				const BatchItem split_oom[2] = {{2u, 0u}, {3u, 0u}};
				const int32_t t2[2] = {1, 2};
				CHECK(hip->embed_tokens(t2, 2u) == 0);
				const int launches_b2 = st->launch_count;
				CHECK(hip->run_layer_split_moe_begin_batched(0u, split_oom, 2u, 0u, 2u,
									     hshared, 0u, 4096u, true, &rem_act) == -ENOSPC);
				CHECK(st->launch_count == launches_b2);
				/* CoW write-guard on layer 0 targeting slot 0's committed block 1 -> -EINVAL */
				CHECK(hip->run_layer_split_moe_begin_slot(0u, 0u, 16u, 1u, 0u, 2u,
									  hshared, 0u, 4096u, true, &rem_act) == -EINVAL);
				CHECK(st->launch_count == launches_b2);
				CHECK(macrdna_metal_buf_destroy(hshared) == 0);
				macrdna_metal_ctx_destroy(hmctx);
			}

			/* Mismatched KV type snapshot rejected cleanly with -EINVAL */
			KvPoolConfig f16_cfg{64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16};
			CHECK(hip->alloc_state_paged(f16_cfg) == 0);
			CHECK(hip->restore_state_snapshot_slot(0u, snap37, 37u, 0u) == -EINVAL);
		}
		CHECK(get_state()->active_allocs == 0);

		/* 12g. Paged QSA (launch_gqa_sparse > 0 with Q8_0/Q4_0 @ hd=64) & ExpertSplit MoE -ENOSPC atomicity */
		TempFile q4_qsa64_tf;
		write_minimal_qwen4exp_ple_qsa_gguf(q4_qsa64_tf, 64u);
		GgufFile q4_qsa64_gguf;
		ModelConfig q4_qsa64_cfg;
		CHECK(q4_qsa64_gguf.open(q4_qsa64_tf.path) == 0);
		CHECK(q4_qsa64_gguf.parse_model_config(q4_qsa64_cfg) == 0);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
			CHECK(hip != nullptr);
			ExpertSlice trunk_slice{};
			trunk_slice.exp_start = 2u;
			trunk_slice.exp_end   = 4u;
			CHECK(hip->load_model(q4_qsa64_gguf, q4_qsa64_cfg, 0u, 1u, true, true, trunk_slice) == 0);

			/* Tight 2-block pool with Q8_0 K / Q4_0 V at head_dim = 64 */
			KvPoolConfig qsa_cfg{64u, 3u, 32u, KvCacheType::Q8_0, KvCacheType::Q4_0};
			CHECK(hip->alloc_state_paged(qsa_cfg) == 0);
			CHECK(hip->kv_pool_stats().total_blocks == 2u);

			mock_hip_state *qst = get_state();
			const std::vector<int32_t> tok4(4u, 2);
			qst->launch_gqa_sparse = 0;
			qst->launch_kv_write_paged = 0;
			CHECK(hip->set_ple_tokens_slot(0u, tok4.data(), 0u, 4u) == 0);
			CHECK(hip->embed_tokens(tok4.data(), 4u) == 0);
			CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, 4u) == 0);
			CHECK(qst->launch_kv_write_paged == 1);
			CHECK(qst->launch_gqa_sparse == 1);
			CHECK(hip->kv_pool_stats().used_blocks == 1u);

			/* Batched QSA decode across slots 0 (@pos=4, sparse) & 1 (@pos=0, dense) exercises mixed dispatch */
			const BatchItem qsa_batch[2] = {{0u, 4u}, {1u, 0u}};
			const int32_t btoks[2] = {3, 4};
			qst->launch_gqa_sparse = 0;
			qst->launch_gqa_paged = 0;
			qst->launch_kv_write_paged = 0;
			CHECK(hip->set_ple_tokens_batched(qsa_batch, btoks, 2u) == 0);
			CHECK(hip->embed_tokens(btoks, 2u) == 0);
			CHECK(hip->run_layer_range_batched(0u, 1u, qsa_batch, 2u) == 0);
			CHECK(qst->launch_kv_write_paged == 1);
			CHECK(qst->launch_gqa_sparse == 1); /* slot 0 sparse */
			CHECK(qst->launch_gqa_paged == 1);  /* slot 1 dense */
			CHECK(hip->kv_pool_stats().used_blocks == 2u);
			CHECK(hip->kv_pool_stats().free_blocks == 0u);

			/* ExpertSplit MoE begin_slot & begin_batched on full pool -> atomic -ENOSPC BEFORE PLE/attention! */
			macrdna_metal_ctx_t *qmctx = nullptr;
			macrdna_metal_buf_t *qshared = nullptr;
			CHECK(macrdna_metal_ctx_create(&qmctx) == 0);
			CHECK(macrdna_metal_hip_alloc(qmctx, hip->hip_alloc_fns(), 65536u,
						     MACRDNA_METAL_FLAG_ALLOW_STAGED, &qshared) == 0);
			uint32_t remote_active = 99u;
			const int32_t one_tok = 5;
			CHECK(hip->set_ple_tokens_slot(2u, &one_tok, 0u, 1u) == 0);
			CHECK(hip->embed_tokens(&one_tok, 1u) == 0);
			const int launches_before_slot = qst->launch_count;
			CHECK(hip->run_layer_split_moe_begin_slot(0u, 2u, 0u, 1u, 0u, 2u,
								  qshared, 0u, 4096u, true, &remote_active) == -ENOSPC);
			CHECK(qst->launch_count == launches_before_slot);
			CHECK(hip->kv_pool_stats().used_blocks == 2u);

			const BatchItem moe_oom[2] = {{0u, 5u}, {2u, 0u}};
			CHECK(hip->set_ple_tokens_batched(moe_oom, btoks, 2u) == 0);
			CHECK(hip->embed_tokens(btoks, 2u) == 0);
			const int launches_before_batch = qst->launch_count;
			CHECK(hip->run_layer_split_moe_begin_batched(0u, moe_oom, 2u, 0u, 2u,
								     qshared, 0u, 4096u, true, &remote_active) == -ENOSPC);
			CHECK(qst->launch_count == launches_before_batch);
			CHECK(hip->kv_pool_stats().used_blocks == 2u);

			/* Existing slots 0 & 1 within their already-allocated blocks still succeed cleanly */
			const BatchItem moe_ok[2] = {{0u, 5u}, {1u, 5u}};
			CHECK(hip->set_ple_tokens_batched(moe_ok, btoks, 2u) == 0);
			CHECK(hip->embed_tokens(btoks, 2u) == 0);
			qst->launch_gqa_sparse = 0;
			CHECK(hip->run_layer_split_moe_begin_batched(0u, moe_ok, 2u, 0u, 2u,
								     qshared, 0u, 4096u, true, &remote_active) == 0);
			CHECK(qst->launch_gqa_sparse == 2);

			CHECK(macrdna_metal_buf_destroy(qshared) == 0);
			macrdna_metal_ctx_destroy(qmctx);
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 13. Direct HipQuantRegistry vtable/dispatch + native 3-plane MLX Affine HipBackend tests */
	test_hip_quant_registry();
	test_hip_mlx_end_to_end(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_chunked_h2d_upload(mock_lib_path, elf_hsaco.path, get_state, reset_state);

	/* 14. Direct FP8 HipQuantRegistry vtable/dispatch + native 2-plane FP8 HipBackend tests */
	test_hip_fp8_quant_registry();
	test_hip_fp8_end_to_end(mock_lib_path, elf_hsaco.path, get_state, reset_state);

	/* 15. Stage 1A RDNA 4 WMMA: symbol loading / rollback, matrix-core routing, grouped-MoE kernel ABI and
	 *     HipBackend path selection + token-grouped MoE dispatch with rollback */
	test_hip_wmma_registry();

	/* 15-ggml. K-quant / I-quant super-block formats in the GGML registry: validation, embed ids and per-token MoE */
	test_hip_ggml_superblock_registry();

	/* 15a. Native 3-plane EXL3: symbol rollback, bundle validation, GEMV / WMMA / MoE routing and grouped veto */
	test_hip_exl3_registry();
	test_hip_wmma_backend(mock_lib_path, elf_hsaco.path, get_state, reset_state);

	/* 15b. Stage 1B: tiled paged FlashAttention + Chunked WY DeltaNet prefill dispatch and scratch rollback */
	test_hip_stage1b_prefill_dispatch(mock_lib_path, elf_hsaco.path, get_state, reset_state);

	/* 15c. HIP Graph decode capture: API resolution, environment guard, cache, capture / replay of a decode
	 *      token, invalidation, eager fallback and the configurations that must not capture */
	test_hip_graph_api_and_env(mock_lib_path);
	test_hip_graph_cache(mock_lib_path, get_state, reset_state);
	test_hip_graph_decode(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_graph_split_k_shapes(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_swa_ring_and_rope(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_mock_gemma_1_2_3(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_mock_phi3(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_mock_gptoss(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_mock_llama4(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_mock_gemma4(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_mock_ws1d(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_gqa_splitk_grouped(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_graph_invalidation(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_graph_eager_fallback(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_graph_disabled_and_ineligible(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_graph_per_backend_option(mock_lib_path, elf_hsaco.path, get_state, reset_state);

	/* 16. Native FP4 (NVFP4 block-16 & OCP MXFP4 block-32) registry, multi-plane accounting, GEMV/WMMA & MoE */
	test_hip_fp4_registry();
	test_hip_fp4_end_to_end(mock_lib_path, elf_hsaco.path, get_state, reset_state);

	/* 16b. Native AWQ & GPTQ (AwqGemm, AwqGemv, Gptq 4/8-bit) HIP registry, validation & MoE */
	test_hip_awq_gptq_registry();

	/* 17. Native FITQ v1.0 (t2..t6, plain8, int8row, packedrow, rotated & mixed-expert MoE) HIP registry & PLE E2E */
	test_hip_fitq_registry();
	test_hip_fitq_ple_end_to_end(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_fitq_moe_chunk_cap(mock_lib_path, elf_hsaco.path, get_state, reset_state);

	/* 17. DeepSeek-family MLA: compressed latent KV, absorbed / decompressed attention, noaux_tc routing, MTP */
	test_hip_mla(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_glm5(mock_lib_path, elf_hsaco.path, get_state, reset_state);

	/* 19. L3-pinned device-local atomic MoE combine (M <= 32, d_model >= 512) vs M > 32 fallback */
	{
		/* Construct a 1-layer MoE GGUF with d_model=512, d_ff_exp=128, overlaid with EXL3 experts. */
		TempFile l3_tf;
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
			const uint32_t d = 512u, nh = 8u, nkv = 2u, hd = 64u, vocab = 16u;
			const uint32_t n_layers = 1u, n_exp = 4u, top_k = 2u, d_ff_exp = 128u, d_ff_sh = 128u;
			struct TSpec {
				std::string           name;
				std::vector<uint64_t> dims;
				size_t                nbytes;
				GgmlType              type;
			};
			std::vector<TSpec> tensors;
			auto add_t = [&](const std::string &name, std::vector<uint64_t> dims,
					 GgmlType type = GgmlType::F32) {
				size_t n = 1u;
				for (uint64_t v : dims)
					n *= static_cast<size_t>(v);
				tensors.push_back(TSpec{name, std::move(dims), n * ggml_type_size(type), type});
			};
			add_t("token_embd.weight", {d, vocab});
			add_t("output_norm.weight", {d});
			add_t("output.weight", {d, vocab});
			add_t("blk.0.attn_norm.weight", {d});
			add_t("blk.0.post_attention_norm.weight", {d});
			add_t("blk.0.attn_q.weight", {d, nh * hd});
			add_t("blk.0.attn_k.weight", {d, nkv * hd});
			add_t("blk.0.attn_v.weight", {d, nkv * hd});
			add_t("blk.0.attn_output.weight", {nh * hd, d});
			add_t("blk.0.ffn_gate_inp.weight", {d, n_exp});
			add_t("blk.0.ffn_gate_exps.weight", {d, d_ff_exp, n_exp});
			add_t("blk.0.ffn_up_exps.weight", {d, d_ff_exp, n_exp});
			add_t("blk.0.ffn_down_exps.weight", {d_ff_exp, d, n_exp});
			add_t("blk.0.ffn_gate_shexp.weight", {d, d_ff_sh});
			add_t("blk.0.ffn_up_shexp.weight", {d, d_ff_sh});
			add_t("blk.0.ffn_down_shexp.weight", {d_ff_sh, d});

			push_pod(static_cast<uint32_t>(0x46554747u));
			push_pod(static_cast<uint32_t>(3u));
			push_pod(static_cast<uint64_t>(tensors.size()));
			push_pod(static_cast<uint64_t>(12u));
			add_kv_str("general.architecture", "qwen35moe");
			add_kv_u32("qwen35moe.block_count", n_layers);
			add_kv_u32("qwen35moe.embedding_length", d);
			add_kv_u32("qwen35moe.attention.head_count", nh);
			add_kv_u32("qwen35moe.attention.head_count_kv", nkv);
			add_kv_u32("qwen35moe.attention.key_length", hd);
			add_kv_u32("qwen35moe.full_attention_interval", 1u);
			add_kv_u32("qwen35moe.context_length", 128u);
			add_kv_u32("qwen35moe.expert_count", n_exp);
			add_kv_u32("qwen35moe.expert_used_count", top_k);
			add_kv_u32("qwen35moe.expert_feed_forward_length", d_ff_exp);
			add_kv_u32("qwen35moe.expert_shared_feed_forward_length", d_ff_sh);
			uint64_t off = 0u;
			for (const auto &ts : tensors) {
				push_str(ts.name);
				push_pod(static_cast<uint32_t>(ts.dims.size()));
				for (uint64_t dv : ts.dims)
					push_pod(dv);
				push_pod(static_cast<uint32_t>(ts.type));
				push_pod(off);
				off = (off + ts.nbytes + 31u) & ~uint64_t(31u);
			}
			while (out.size() % 32u != 0u)
				out.push_back(0u);
			out.resize(out.size() + static_cast<size_t>(off), 0u);
			FILE *f = std::fopen(l3_tf.path.c_str(), "wb");
			CHECK(f != nullptr);
			CHECK(std::fwrite(out.data(), 1u, out.size(), f) == out.size());
			std::fclose(f);
		}
		GgufFile l3_gguf;
		ModelConfig l3_cfg{};
		CHECK(l3_gguf.open(l3_tf.path) == 0);
		CHECK(l3_gguf.parse_model_config(l3_cfg) == 0);
		CHECK_EQ(l3_cfg.d_model, 512u);

		class Exl3MoeOverlayStore final : public ModelStore {
		public:
			explicit Exl3MoeOverlayStore(const GgufFile &base) : base_(base)
			{
				make_exl3_exp("blk.0.ffn_gate_exps.weight", 512u, 128u, 4u, gate_tv_, gate_p0_, gate_p1_, gate_p2_);
				make_exl3_exp("blk.0.ffn_up_exps.weight",   512u, 128u, 4u, up_tv_,   up_p0_,   up_p1_,   up_p2_);
				make_exl3_exp("blk.0.ffn_down_exps.weight", 128u, 512u, 4u, down_tv_, down_p0_, down_p1_, down_p2_);
			}
			bool   is_open() const override { return base_.is_open(); }
			size_t file_size() const override { return base_.file_size(); }
			size_t shard_count() const override { return base_.shard_count(); }
			const TensorView *find_tensor(const std::string &name) const override
			{
				if (name == gate_tv_.name) return &gate_tv_;
				if (name == up_tv_.name)   return &up_tv_;
				if (name == down_tv_.name) return &down_tv_;
				return base_.find_tensor(name);
			}
			void for_each_tensor(
				const std::function<void(const std::string &, const TensorView &)> &fn) const override
			{
				base_.for_each_tensor([&](const std::string &name, const TensorView &tv) {
					if (name == gate_tv_.name) fn(name, gate_tv_);
					else if (name == up_tv_.name) fn(name, up_tv_);
					else if (name == down_tv_.name) fn(name, down_tv_);
					else fn(name, tv);
				});
			}
			int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override
			{
				return base_.parse_model_config(out, err);
			}
			int resolve_tokenizer_source(TokenizerSource &tok,
			                             std::string *err = nullptr) const override
			{
				return base_.resolve_tokenizer_source(tok, err);
			}
			int materialize_tensor(const TensorView &tv,
					       std::vector<uint8_t> &scratch,
					       const uint8_t **out_ptr,
					       size_t *out_nbytes,
					       std::string *err = nullptr) const override
			{
				if (&tv == &gate_tv_ || &tv == &up_tv_ || &tv == &down_tv_)
					return -ENOTSUP;
				return base_.materialize_tensor(tv, scratch, out_ptr, out_nbytes, err);
			}
			int materialize_bundle(const TensorView &tv,
					       std::vector<std::vector<uint8_t>> &plane_scratch,
					       WeightBundle &out,
					       std::string *err = nullptr) const override
			{
				if (&tv == &gate_tv_ || &tv == &up_tv_ || &tv == &down_tv_) {
					plane_scratch.clear();
					out = tv.bundle;
					out.materialized = true;
					return 0;
				}
				return base_.materialize_bundle(tv, plane_scratch, out, err);
			}
		private:
			static void make_exl3_exp(const char *name, uint32_t K, uint32_t R, uint32_t E,
						  TensorView &tv,
						  std::vector<uint8_t> &p0,
						  std::vector<uint8_t> &p1,
						  std::vector<uint8_t> &p2)
			{
				const Exl3Shape sh{8u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16};
				WeightBundle wb = exl3_test_bundle(sh, K, R, exl3_pad128(R), E, false);
				p0.assign(wb.planes[0].nbytes, 0u);
				p1.assign(wb.planes[1].nbytes, 0u);
				p2.assign(wb.planes[2].nbytes, 0u);
				wb.planes[0].data = p0.data();
				wb.planes[1].data = p1.data();
				wb.planes[2].data = p2.data();
				wb.materialized   = true;
				tv.name           = name;
				tv.format         = WeightFormat::Exl3;
				tv.type           = GgmlType::Unknown;
				tv.ndims          = 3u;
				tv.dims[0]        = K;
				tv.dims[1]        = R;
				tv.dims[2]        = E;
				tv.dims[3]        = 1u;
				tv.bundle         = wb;
			}
			const GgufFile      &base_;
			TensorView           gate_tv_{}, up_tv_{}, down_tv_{};
			std::vector<uint8_t> gate_p0_, gate_p1_, gate_p2_;
			std::vector<uint8_t> up_p0_,   up_p1_,   up_p2_;
			std::vector<uint8_t> down_p0_, down_p1_, down_p2_;
		};

		Exl3MoeOverlayStore l3_store(l3_gguf);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(l3_store, l3_cfg, 0u, 1u, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{128u, 1u, 128u, KvCacheType::F16, KvCacheType::F16}) == 0);
		auto *s = get_state();

		/* M=8 and M=16 (<= 32): use L3-pinned device-local atomic combine path */
		for (uint32_t m : {8u, 16u}) {
			std::vector<int32_t> toks(m, 3);
			s->launch_log_count = 0;
			CHECK(hip->embed_tokens(toks.data(), m) == 0);
			CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, m) == 0);
			const auto launches = host_launches(s);
			CHECK_EQ(count_kernel(launches, "moe_scatter_sorted_weights"), 1);
			CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma_acc_i32"), 1);
			CHECK_EQ(count_kernel(launches, "moe_combine_i32_to_f32"), 1);
			CHECK_EQ(count_kernel(launches, "moe_reset_ovf_count"), 1);
			CHECK_EQ(count_kernel(launches, "moe_ungroup_weighted_reduce"), 0);
		}

		/* M=64 (> 32): falls back to standard sorted_out + moe_ungroup_weighted_reduce */
		{
			std::vector<int32_t> toks(64u, 3);
			s->launch_log_count = 0;
			CHECK(hip->embed_tokens(toks.data(), 64u) == 0);
			CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, 64u) == 0);
			const auto launches = host_launches(s);
			CHECK_EQ(count_kernel(launches, "moe_scatter_sorted_weights"), 0);
			CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma_acc_i32"), 0);
			CHECK_EQ(count_kernel(launches, "moe_combine_i32_to_f32"), 0);
			CHECK_EQ(count_kernel(launches, "moe_reset_ovf_count"), 0);
			CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma"), 1);
			CHECK_EQ(count_kernel(launches, "moe_ungroup_weighted_reduce"), 1);
		}

		/*
		 * --fast-prefill reaches the handlers through HipBackend::set_fast_prefill: the INT8-activation grouped
		 * kernels run only from the backend's token threshold up (token rows, not routed rows); verify and
		 * batched-decode widths below it and the default (threshold 0) stay on the FP16 kernels.
		 */
		{
			std::vector<NodeView> launches;
			auto run_forward = [&](uint32_t m) {
				std::vector<int32_t> toks(m, 3);
				s->launch_log_count = 0;
				CHECK(hip->embed_tokens(toks.data(), m) == 0);
				CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, m) == 0);
				launches = host_launches(s);
			};
			auto expect_a8 = [&](bool a8) {
				CHECK_EQ(count_kernel(launches, "moe_grouped_gate_up_swiglu_exl3_wmma_a8"), a8 ? 1 : 0);
				CHECK_EQ(count_kernel(launches, "moe_grouped_gate_up_swiglu_exl3_wmma"), a8 ? 0 : 1);
				CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma_a8"), a8 ? 1 : 0);
			};
			hip->set_fast_prefill(kFastPrefillMinTokens);
			for (uint32_t m : {kWmmaMinTokens, 16u, 17u, kFastPrefillMinTokens - 1u}) {
				run_forward(m);
				expect_a8(false);
				CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma") +
						 count_kernel(launches, "moe_grouped_down_exl3_wmma_acc_i32"), 1);
			}
			run_forward(kFastPrefillMinTokens);
			expect_a8(true);
			CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma"), 0);
			/* A scheduler with a wide verify window raises the threshold: 64 rows stay FP16, 100 rows take INT8 */
			hip->set_fast_prefill(100u);
			run_forward(kFastPrefillMinTokens);
			expect_a8(false);
			CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma"), 1);
			run_forward(100u);
			expect_a8(true);
			CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma"), 0);
			hip->set_fast_prefill(0u);
			run_forward(100u);
			expect_a8(false);
			CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma"), 1);
		}

		/*
		 * Failure paths of the L3 slabs. The mock never runs a kernel, so the dirty-slab scenarios plant the partial
		 * sums a failed combine would leave behind. Every scenario runs on a fresh backend over a freshly reset mock.
		 */
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
		auto set_signature =
			reinterpret_cast<int (*)(const char *, const char *)>(dlsym(dl, "mock_hip_set_signature"));
		CHECK(set_signature != nullptr);
		/* moe_combine_i32_to_f32(acc, ovf_log, ovf_count, out, n_tokens, d_model) exposes the slab pointers */
		CHECK(set_signature("moe_combine_i32_to_f32", "ppppuu") == 0);

		const std::vector<int32_t> toks8(8u, 3);
		auto make_l3_backend = [&]() -> std::unique_ptr<ComputeBackend> {
			reset_state();
			auto b = create_hip_backend(mock_lib_path, elf_hsaco.path);
			if (b && (b->load_model(l3_store, l3_cfg, 0u, 1u, true, true) != 0 ||
				  b->alloc_state_paged(KvPoolConfig{128u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}) != 0))
				b.reset();
			return b;
		};

		/* Calibration: the first scratch growth allocates the sorted weights, the int32 accumulator, the 4 MiB
		 * overflow log and the overflow count back to back, and zeroes only the accumulator and the count. */
		int i_ovf = -1;
		{
			auto cal = make_l3_backend();
			CHECK(cal != nullptr);
			s->alloc_log_count = 0;
			s->memset_count    = 0;
			CHECK(cal->embed_tokens(toks8.data(), 8u) == 0);
			for (int i = 0; i < s->alloc_log_count; i++) {
				if (s->alloc_log[i].bytes == 4194304u)
					i_ovf = i;
			}
			CHECK(i_ovf >= 3 && i_ovf + 1 < s->alloc_log_count);
			CHECK_EQ(s->alloc_log[i_ovf - 2].bytes, 128u * 2u * sizeof(float));    /* cap * top_k weights */
			CHECK_EQ(s->alloc_log[i_ovf - 1].bytes, 32u * 512u * sizeof(int32_t)); /* 32 tokens x d_model */
			CHECK_EQ(s->alloc_log[i_ovf + 1].bytes, sizeof(uint32_t));
			CHECK_EQ(s->memset_count, 2);
		}
		CHECK_EQ(s->active_allocs, 0);

		/* An allocation failure at every point around the slabs fails the scratch growth cleanly: the slab zeroing
		 * memsets are drained before any slab is freed, and nothing leaks. */
		for (int k = i_ovf - 3; k <= i_ovf + 3; k++) {
			{
				auto b = make_l3_backend();
				CHECK(b != nullptr);
				s->free_while_async_pending = 0;
				s->fail_malloc_after        = k;
				const int rc                = b->embed_tokens(toks8.data(), 8u);
				s->fail_malloc_after        = -1;
				CHECK_EQ(rc, -ENOMEM);
				CHECK_EQ(s->free_while_async_pending, 0);
				CHECK(b->sync() == 0);
				CHECK_EQ(s->pending_async_ops, 0);
			}
			CHECK_EQ(s->active_allocs, 0);
		}

		/* A failed zeroing memset disables the optional slabs (none is freed while a memset on it is in flight) and
		 * grouped MoE keeps the sorted_out path. f = 0 fails the accumulator memset, f = 1 the count memset that
		 * follows the accumulator's. */
		for (int f : {0, 1}) {
			{
				auto b = make_l3_backend();
				CHECK(b != nullptr);
				s->free_while_async_pending = 0;
				s->fail_memset_after        = f;
				CHECK(b->embed_tokens(toks8.data(), 8u) == 0);
				s->fail_memset_after        = -1;
				CHECK_EQ(s->free_while_async_pending, 0);
				s->launch_log_count = 0;
				CHECK(b->run_layer_range_slot(0u, 1u, 0u, 0u, 8u) == 0);
				const auto launches = host_launches(s);
				CHECK_EQ(count_kernel(launches, "moe_scatter_sorted_weights"), 0);
				CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma_acc_i32"), 0);
				CHECK_EQ(count_kernel(launches, "moe_combine_i32_to_f32"), 0);
				CHECK_EQ(count_kernel(launches, "moe_grouped_down_exl3_wmma"), 1);
				CHECK_EQ(count_kernel(launches, "moe_ungroup_weighted_reduce"), 1);
				CHECK(b->sync() == 0);
			}
			CHECK_EQ(s->active_allocs, 0);
		}

		/* A combine or reset launch that fails after the down kernel accumulated leaves stale partial sums in the
		 * slabs. The next grouped MoE call zeroes the accumulator and the count before accumulating again; a clean
		 * call issues no such memsets. */
		{
			auto b = make_l3_backend();
			CHECK(b != nullptr);
			/* embed + one MoE layer of 8 tokens; the mock failures are armed for the layer only */
			auto run8 = [&](int fail_launch_at, int fail_memset_at) -> int {
				int rc = b->embed_tokens(toks8.data(), 8u);
				if (rc != 0)
					return rc;
				s->launch_log_count  = 0;
				s->fail_launch_after = fail_launch_at;
				s->fail_memset_after = fail_memset_at;
				rc                   = b->run_layer_range_slot(0u, 1u, 0u, 0u, 8u);
				s->fail_launch_after = -1;
				s->fail_memset_after = -1;
				return rc;
			};

			CHECK(run8(-1, -1) == 0); /* warm-up: later runs repeat the steady-state launch sequence */
			CHECK(run8(-1, -1) == 0);
			const auto ref = host_launches(s);
			int        i_comb = -1;
			for (size_t i = 0u; i < ref.size(); i++) {
				if (ref[i].name == "moe_combine_i32_to_f32")
					i_comb = static_cast<int>(i);
			}
			CHECK(i_comb >= 0 && static_cast<size_t>(i_comb) + 1u < ref.size());
			CHECK_EQ_STR(ref[i_comb + 1].name, "moe_reset_ovf_count");
			CHECK_EQ(ref[i_comb].n_args, 6);
			auto *acc = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(ref[i_comb].a[0]));
			auto *cnt = reinterpret_cast<uint32_t *>(static_cast<uintptr_t>(ref[i_comb].a[2]));
			constexpr size_t kAccBytes = 32u * 512u * sizeof(int32_t);
			auto slabs_zero = [&]() -> bool {
				for (size_t i = 0u; i < kAccBytes; i++) {
					if (acc[i] != 0u)
						return false;
				}
				return *cnt == 0u;
			};
			auto plant_partial_sums = [&]() {
				std::memset(acc, 0x5A, kAccBytes);
				*cnt = 7u;
			};

			/* A clean call re-zeroes nothing: combine and reset leave the slabs clean on their own */
			int before = s->memset_count;
			CHECK(run8(-1, -1) == 0);
			const int clean_memsets = s->memset_count - before;
			CHECK_EQ(host_launches(s).size(), ref.size());
			CHECK(slabs_zero());

			/* The combine launch fails: the down kernel already accumulated */
			CHECK(run8(i_comb, -1) != 0);
			plant_partial_sums();
			before = s->memset_count;
			CHECK(run8(-1, -1) == 0);
			CHECK_EQ(s->memset_count - before, clean_memsets + 2); /* accumulator and count, once */
			CHECK(slabs_zero());

			/* Recovered: the dirty flag is cleared, so the next call issues no recovery memsets */
			plant_partial_sums();
			before = s->memset_count;
			CHECK(run8(-1, -1) == 0);
			CHECK_EQ(s->memset_count - before, clean_memsets);
			CHECK(!slabs_zero());
			std::memset(acc, 0, kAccBytes);
			*cnt = 0u;

			/* The reset launch fails after a successful combine: the count is stale, and the call zeroes both */
			CHECK(run8(i_comb + 1, -1) != 0);
			plant_partial_sums();
			before = s->memset_count;
			CHECK(run8(-1, -1) == 0);
			CHECK_EQ(s->memset_count - before, clean_memsets + 2);
			CHECK(slabs_zero());

			/* A failing recovery memset fails the call instead of accumulating onto stale sums, and the slabs stay
			 * dirty until a later call zeroes them */
			CHECK(run8(i_comb, -1) != 0);
			plant_partial_sums();
			CHECK(run8(-1, 0) != 0);
			CHECK(!slabs_zero());
			before = s->memset_count;
			CHECK(run8(-1, -1) == 0);
			CHECK_EQ(s->memset_count - before, clean_memsets + 2);
			CHECK(slabs_zero());
		}
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 20. HeadScreen 2-stage exact LM head pruning & compact top-k handoff */
	test_hip_head_screen(mock_lib_path, elf_hsaco.path, get_state, reset_state);

	/* 19. DFlash2 drafter on the HipBackend and same-GPU speculative MTP through DualGpuEngine */
	test_hip_dflash2(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_dflash2_mhc_target(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_dflash2_edge_cases_and_engine(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_same_gpu_mtp_engine(mock_lib_path, elf_hsaco.path, get_state, reset_state);
	test_hip_kv_recurrent_compression(mock_lib_path, elf_hsaco.path, get_state, reset_state);

	/* 21. Overlapped PrefillDecode primary worker failure propagates non-zero error (never as cancellation) */
	{
		reset_state();
		struct Unlink {
			std::string path;
			~Unlink()
			{
				::unlink(path.c_str());
			}
		} pd_model{cinder::test_synth::write_cycle_model(7712u, 8u, /*with_mtp=*/false,
		                                                 "hip_mock_pd_err")};
		EngineOptions o{};
		o.mode = ExecMode::PrefillDecode;
		o.model_path = pd_model.path;
		o.prefill_gpu = GpuChoice::Hip;
		o.decode_gpu = GpuChoice::Cpu;
		o.hip_lib_path = mock_lib_path;
		o.hsaco_path = elf_hsaco.path;
		o.context_len = 64u;
		o.prefill_chunk = 16u;
		o.max_batch_size = 4u;
		o.prefix_cache_slots = 0u;
		o.pd_min_prompt_tokens = 0u;
		o.force_staged = true;
		o.matmul_path = MatmulPath::Scalar;
		std::string err;
		DualGpuEngine eng;
		CHECK(eng.init(o, &err) == 0);
		std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
		RunStats st_fail{};
		get_state()->fail_launch_after =
			0; /* force primary prefill worker kernel failure */
		int rc_fail = eng.generate(prompt, 4u, st_fail, nullptr, &err);
		get_state()->fail_launch_after = -1;
		CHECK(rc_fail != 0);
		CHECK(!st_fail.cancelled);
		CHECK(!err.empty());

		/* Follow-up request succeeds cleanly once fault injection is cleared */
		RunStats st_ok{};
		err.clear();
		CHECK(eng.generate(prompt, 2u, st_ok, nullptr, &err) == 0);
		CHECK(!st_ok.cancelled && st_ok.generated_tokens == 2u);
	}

	/* 22. PrefillAccel auto-chunk ([0, K) headroom + post-load MoE clamp) & Hip+Hip shared budget */
	{
		reset_state();
		struct Unlink {
			std::string path;
			~Unlink()
			{
				::unlink(path.c_str());
			}
		} pa_model{cinder::test_synth::write_cycle_model(7713u, 8u, /*with_mtp=*/false,
		                                                 "hip_mock_pa_sizing")};

		/*
		 * 22a. Auto-chunk scales above 128 on PrefillAccel(Hip+Cpu) with K=1 (out of 2 layers)
		 * and post-load grouped-MoE clamp runs after primary_->load_model().
		 */
		EngineOptions o{};
		o.mode = ExecMode::PrefillAccel;
		o.model_path = pa_model.path;
		o.prefill_gpu = GpuChoice::Hip;
		o.decode_gpu = GpuChoice::Cpu;
		o.hip_lib_path = mock_lib_path;
		o.hsaco_path = elf_hsaco.path;
		o.context_len = 64u;
		o.prefill_chunk = kDefaultPrefillChunk;
		o.prefill_chunk_explicit = false;
		o.split_layer = 1u;
		o.max_batch_size = 2u;
		o.prefix_cache_slots = 0u;
		o.pd_min_prompt_tokens = 0u;
		o.force_staged = true;
		o.matmul_path = MatmulPath::Auto;
		o.hip_vram_budget_gb = 2.0f;
		std::string err;
		DualGpuEngine eng;
		CHECK(eng.init(o, &err) == 0);
		CHECK(eng.options().prefill_chunk > kDefaultPrefillChunk);
		/*
		 * 22b. Same-device Hip+Hip PrefillAccel rejects with a non-empty error when the decode
		 * side already exhausts the shared HIP VRAM budget (16M KV tokens * 64 B/tok = 1 GiB > 0.9 GB).
		 */
		EngineOptions tight = o;
		tight.decode_gpu = GpuChoice::Hip;
		tight.split_layer = 0u;
		tight.kv_pool_tokens = 16000000u;
		tight.hip_vram_budget_gb = 1.0f;
		err.clear();
		DualGpuEngine eng_tight;
		CHECK(eng_tight.init(tight, &err) == -ENOMEM);
		CHECK(!err.empty());
		CHECK(err.find("shared HIP VRAM budget") != std::string::npos);
	}

	/* 23. probe_hip_device_vram online/offline & upload_raw_dev_rc drain on failed H2D sync */
	{
		reset_state();
		uint64_t total_b = 123u;
		uint64_t free_b = 456u;
		CHECK(probe_hip_device_vram(mock_lib_path, total_b, free_b));
		CHECK_EQ(total_b, 0u);
		CHECK_EQ(free_b, 0u);

		constexpr uint64_t kTestVramBytes = 8ull * 1024ull * 1024ull * 1024ull;
		get_state()->total_vram_bytes = kTestVramBytes;
		CHECK(probe_hip_device_vram(mock_lib_path, total_b, free_b));
		CHECK_EQ(total_b, kTestVramBytes);

		get_state()->device_count = 0;
		CHECK(!probe_hip_device_vram(mock_lib_path, total_b, free_b));
		CHECK_EQ(total_b, 0u);
		CHECK_EQ(free_b, 0u);

		reset_state();
		auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
		CHECK(hip != nullptr);
		mock_hip_state *st = get_state();
		CHECK(hip->sync() == 0); /* stream_dirty_ is false on entry */
		const int allocs_before = st->active_allocs;
		const int syncs_before = st->event_sync_count;
		st->free_while_async_pending = 0;
		st->fail_event_sync_after = 0; /* fail copy_h2d_chunked's sync once */
		CHECK(hip->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) != 0);
		CHECK_EQ(st->event_sync_count, syncs_before + 2);
		CHECK_EQ(st->free_while_async_pending, 0);
		CHECK_EQ(st->pending_async_ops, 0);
		CHECK_EQ(st->active_allocs, allocs_before);
		hip.reset();
		CHECK_EQ(st->active_allocs, 0);
	}
	/* Verify zero VRAM and host leaks on teardown */
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->host_malloc_count == get_state()->host_free_count);
	std::printf("[PASS] test_engine_hip_mock: all error/rollback/sync-elision/linear/multi-slot/paged-kv/mlx-3plane/fp8-2plane/fp4/exl3-3plane/zero-leak checks passed\n");
}

} /* namespace */

int main(int argc, char **argv)
{
	std::string mock_path = (argc > 1) ? argv[1] : "./build/test_mock_hip.dylib";
	/* The suites below assert the eager launch structure kernel by kernel, so they run with HIP Graph capture
	 * off; the HIP Graph suites switch it back on for the backends they create. */
	::setenv(kHipGraphDisableEnv, "1", 1);
	run_tests(mock_path);
	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_hip_mock: %d FAILED\n", g_failures);
		return 1;
	}
	return 0;
}
