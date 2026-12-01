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
#include "mock_hip.h"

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

/* Minimal valid 2-layer Qwen3 GGUF builder with configurable head_dim for HipBackend tests */
void write_minimal_qwen3_gguf(const TempFile &tf, uint32_t hd = 16u)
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

/* Minimal valid 2-layer Qwen3.5 hybrid (1 LinearAttention + 1 FullAttention) GGUF */
void write_minimal_qwen35_gguf(const TempFile &tf, uint32_t hd = 16u)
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
	const uint32_t kh = 2, vh = 4, kd = 8, vd = 8, conv_k = 4;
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

/* Minimal valid 1-layer Qwen3.5 MoE + embedded blk.1.nextn MTP GGUF for Stage 2b.2 mock-HIP tests */
void write_minimal_qwen35moe_gguf(const TempFile &tf)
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
	const uint32_t n_layers = 1, n_exp = 4, top_k = 2, d_ff_exp = 32, d_ff_sh = 32;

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
	auto add_moe_layer = [&](const std::string &p) {
		add_t(p + "attn_norm.weight", {d});
		add_t(p + "post_attention_norm.weight", {d});
		add_t(p + "attn_q.weight", {d, nh * hd});
		add_t(p + "attn_k.weight", {d, nkv * hd});
		add_t(p + "attn_v.weight", {d, nkv * hd});
		add_t(p + "attn_output.weight", {nh * hd, d});
		add_t(p + "ffn_gate_inp.weight", {d, n_exp});
		add_t(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp});
		add_t(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp});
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
		push_pod(static_cast<uint32_t>(GgmlType::F32));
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
void write_minimal_qwen4exp_ple_qsa_gguf(const TempFile &tf, uint32_t hd = 16u)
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
	const uint32_t ple_ng = 3u, ple_hpg = 2u, ple_nh = 4u, ple_hd = 16u, ple_in = ple_nh * ple_hd;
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

void run_tests(const std::string &mock_lib_path)
{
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

		/* 8. Host-only fallback (r9700_gpuva == 0): write/read + unpack failure drains H2D DMA */
		void *host_raw = nullptr;
		CHECK(posix_memalign(&host_raw, 16384u, 65536u) == 0 && host_raw != nullptr);
		std::memset(host_raw, 0, 65536u);
		cinder_metal_buf_t *host_shared = nullptr;
		CHECK(cinder_metal_buf_wrap(mctx, host_raw, 0u, 65536u,
					    CINDER_METAL_FLAG_ALLOW_STAGED,
					    nullptr, nullptr, &host_shared) == 0);
		CHECK(hip->write_hidden_to_shared(host_shared, 0u, 1u, false) == 0);
		CHECK(hip->read_hidden_from_shared(host_shared, 0u, 1u, false) == 0);

		/* Fail launch_unpack_f16 right after H2D memcpy_async succeeds -> must sync()! */
		st->fail_launch_after = 0;
		CHECK(hip->read_hidden_from_shared(host_shared, 0u, 1u, false) != 0);
		CHECK(st->pending_async_ops == 0);
		st->fail_launch_after = -1;

		CHECK(cinder_metal_buf_destroy(host_shared) == 0);
		std::free(host_raw);
		CHECK(cinder_metal_buf_destroy(shared) == 0);
		cinder_metal_ctx_destroy(mctx);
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

		cinder_metal_ctx_t *mctx = nullptr;
		cinder_metal_buf_t *shared = nullptr;
		CHECK(cinder_metal_ctx_create(&mctx) == 0);
		CHECK(cinder_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
					     CINDER_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		CHECK(hip->export_layer_state(0u, 0u, 1u, shared, 0u) == 0);
		CHECK(hip->import_layer_state(0u, 0u, 1u, shared, 0u) == 0);
		CHECK(cinder_metal_buf_destroy(shared) == 0);
		cinder_metal_ctx_destroy(mctx);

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

		cinder_metal_ctx_t *mctx = nullptr;
		cinder_metal_buf_t *shared = nullptr;
		CHECK(cinder_metal_ctx_create(&mctx) == 0);
		CHECK(cinder_metal_hip_alloc(mctx, hip_trunk->hip_alloc_fns(), 65536u,
					     CINDER_METAL_FLAG_ALLOW_STAGED, &shared) == 0);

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
		struct cinder_metal_buf_info bi{};
		CHECK(cinder_metal_buf_get_info(shared, &bi) == 0);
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

		CHECK(cinder_metal_buf_destroy(shared) == 0);
		cinder_metal_ctx_destroy(mctx);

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
		/* 11a. init() OOM on batch_slots_buf_ (2nd alloc) and batch_positions_buf_ (3rd alloc) */
		reset_state();
		get_state()->fail_malloc_after = 1;
		CHECK(create_hip_backend(mock_lib_path, elf_hsaco.path) == nullptr);
		CHECK(get_state()->active_allocs == 0);

		reset_state();
		get_state()->fail_malloc_after = 2;
		CHECK(create_hip_backend(mock_lib_path, elf_hsaco.path) == nullptr);
		CHECK(get_state()->active_allocs == 0);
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
				cinder_metal_ctx_t *dmctx = nullptr;
				cinder_metal_buf_t *dshared = nullptr;
				CHECK(cinder_metal_ctx_create(&dmctx) == 0);
				CHECK(cinder_metal_hip_alloc(dmctx, hip->hip_alloc_fns(), 65536u,
							     CINDER_METAL_FLAG_ALLOW_STAGED, &dshared) == 0);

				uint32_t dense_remote = 77u;
				CHECK(hip->run_layer_split_moe_begin_slot(
					      0u, 2u, 2u, 2u, 0u, 2u, dshared, 0u, 4096u, true, &dense_remote) == 0);
				CHECK(dense_remote == 0u);

				dense_remote = 88u;
				const BatchItem dense_split_items[2] = {{0u, 4u}, {2u, 4u}};
				CHECK(hip->run_layer_split_moe_begin_batched(
					      1u, dense_split_items, 2u, 0u, 2u, dshared, 0u, 4096u, true, &dense_remote) == 0);
				CHECK(dense_remote == 0u);

				CHECK(cinder_metal_buf_destroy(dshared) == 0);
				cinder_metal_ctx_destroy(dmctx);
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

			cinder_metal_ctx_t *mctx = nullptr;
			cinder_metal_buf_t *shared = nullptr;
			CHECK(cinder_metal_ctx_create(&mctx) == 0);
			CHECK(cinder_metal_hip_alloc(mctx, hip_trunk->hip_alloc_fns(), 65536u,
						     CINDER_METAL_FLAG_ALLOW_STAGED, &shared) == 0);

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

			CHECK(cinder_metal_buf_destroy(shared) == 0);
			cinder_metal_ctx_destroy(mctx);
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
			cinder_metal_ctx_t *mctx = nullptr;
			cinder_metal_buf_t *shared = nullptr;
			CHECK(cinder_metal_ctx_create(&mctx) == 0);
			CHECK(cinder_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
						     CINDER_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
			struct cinder_metal_buf_info bi{};
			CHECK(cinder_metal_buf_get_info(shared, &bi) == 0);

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

			CHECK(cinder_metal_buf_destroy(shared) == 0);
			cinder_metal_ctx_destroy(mctx);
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
				cinder_metal_ctx_t *hmctx = nullptr;
				cinder_metal_buf_t *hshared = nullptr;
				CHECK(cinder_metal_ctx_create(&hmctx) == 0);
				CHECK(cinder_metal_hip_alloc(hmctx, hip->hip_alloc_fns(), 65536u,
							     CINDER_METAL_FLAG_ALLOW_STAGED, &hshared) == 0);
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
				CHECK(cinder_metal_buf_destroy(hshared) == 0);
				cinder_metal_ctx_destroy(hmctx);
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
			cinder_metal_ctx_t *qmctx = nullptr;
			cinder_metal_buf_t *qshared = nullptr;
			CHECK(cinder_metal_ctx_create(&qmctx) == 0);
			CHECK(cinder_metal_hip_alloc(qmctx, hip->hip_alloc_fns(), 65536u,
						     CINDER_METAL_FLAG_ALLOW_STAGED, &qshared) == 0);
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

			CHECK(cinder_metal_buf_destroy(qshared) == 0);
			cinder_metal_ctx_destroy(qmctx);
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* Verify zero VRAM and host leaks on teardown */
	CHECK(get_state()->active_allocs == 0);
	CHECK(get_state()->host_malloc_count == get_state()->host_free_count);
	std::printf("[PASS] test_engine_hip_mock: all error/rollback/sync-elision/linear/multi-slot/paged-kv/zero-leak checks passed\n");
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
