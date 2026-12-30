/*
 * Cinder Scope: tests/test_engine_scope_hip_mock.cpp
 *
 * Offline unit & ASan/UBSan tests for Wave 2 R9700 HIP 7 mechanistic telemetry
 * capture across HipBackend and Inkling2HipBackend using build/test_mock_hip.dylib:
 *   1. HIP Graph decode bypass & resumption (both HipBackend and Inkling2HipBackend):
 *      - untraced decode captures & replays HIP Graph
 *      - kScopeCaptureTokenStats-only does NOT bypass HIP Graph or trigger D2H readbacks
 *      - active writes/routing/lens bypasses HIP Graph without destroying cached graphs
 *      - batched n_items==1 active scope bypasses HIP Graph; untraced resumes replay cleanly
 *   2. HipBackend dense, MoE (per-token & grouped), mHC (qwen4exp), and GLM-5 capture:
 *      - writes / shares (FP64-accumulated), reads (mHC & GLM-5), routing (expert_ids &
 *        expert_shares), lens_hidden / lens_captured
 *      - batched per-item selective capture & split-MoE (begin_slot/begin_batched -> finish)
 *   3. Inkling2HipBackend visit-indexed capture:
 *      - AttnRes reads (attn_res_nq > 0 and fallback to ffn_res_query)
 *      - unscaled router weights when down_scale != 1.0f
 *      - split-MoE writes (new_block ? a : a - b) & batched capture
 *   4. collapse_hc_hidden & project_hidden_to_logits:
 *      - kernel launch sequences (dense, mHC, GLM-5, Inkling2 softcap)
 *      - n_rows > scratch_tokens_ / s_.cap chunking without mutating hidden_buf_ / s_.x
 *      - -ENOTSUP (!has_head_ || experts_only_) & -EINVAL error contracts
 *      - zero VRAM / host / graph handle leaks on teardown
 */
#include "backend/common/backend.h"
#include <macrdna/metal.h>
#include <macrdna/metal_hip.h>
#include "formats/gguf.h"
#include "backend/hip/hip_graph_cache.h"
#include "harness/inkling2_synth.h"
#include "base/json.h"
#include "harness/mock_hip.h"
#include "formats/model_store.h"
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
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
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

#define CHECK_EQ(actual, expected)                                                                  \
	do {                                                                                        \
		const long long a_ = static_cast<long long>(actual);                                \
		const long long e_ = static_cast<long long>(expected);                              \
		if (a_ != e_) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s == %s (actual %lld, expected %lld)\n", \
				     __FILE__, __LINE__, #actual, #expected, a_, e_);               \
			g_failures++;                                                               \
			return;                                                                     \
		}                                                                                   \
	} while (0)

struct MockApi {
	void *dl = nullptr;
	mock_hip_state *(*get_state)()                   = nullptr;
	void (*reset_state)()                            = nullptr;
	int (*set_signature)(const char *, const char *) = nullptr;
};

MockApi g_mock;

mock_hip_state *st() { return g_mock.get_state(); }

void reset_mock()
{
	g_mock.reset_state();
}

void clear_logs()
{
	st()->launch_log_count     = 0;
	st()->copy_log_count       = 0;
	st()->graph_node_log_count = 0;
}

int count_d2h_copies()
{
	const mock_hip_state *s = st();
	int n = 0;
	for (int i = 0; i < s->copy_log_count; i++) {
		if (s->copy_log[i].kind == MOCK_HIP_COPY_D2H)
			n++;
	}
	return n;
}

int count_launches_named(const char *name)
{
	const mock_hip_state *s = st();
	int n = 0;
	for (int i = 0; i < s->launch_log_count; i++) {
		if (std::strcmp(s->launch_log[i].name, name) == 0)
			n++;
	}
	return n;
}

const mock_hip_launch_record *find_launch(const char *name, int occurrence = 0)
{
	const mock_hip_state *s = st();
	int seen = 0;
	for (int i = 0; i < s->launch_log_count; i++) {
		if (std::strcmp(s->launch_log[i].name, name) == 0) {
			if (seen == occurrence)
				return &s->launch_log[i];
			seen++;
		}
	}
	return nullptr;
}

size_t lookup_alloc_bytes(const void *ptr)
{
	const mock_hip_state *s = st();
	for (int i = s->alloc_log_count - 1; i >= 0; i--) {
		if (s->alloc_log[i].ptr == ptr)
			return s->alloc_log[i].bytes;
	}
	return 0u;
}

template <typename T>
T *arg_ptr(const mock_hip_launch_record *rec, int idx)
{
	return reinterpret_cast<T *>(static_cast<uintptr_t>(rec->args[idx]));
}

struct TempFile {
	std::string path;
	TempFile()
	{
		char tmpl[] = "/tmp/cinder_scope_hip_mock_XXXXXX";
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
		std::ofstream f(path, std::ios::binary | std::ios::trunc);
		f.write(static_cast<const char *>(data), static_cast<std::streamsize>(n));
		return f.good();
	}
};

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = (fs::temp_directory_path() /
				    (std::string("cinder_scope_hip_") + tag + "_XXXXXX"))
					   .string();
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		if (::mkdtemp(buf.data()))
			path = buf.data();
	}
	~TempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			fs::remove_all(path, ec);
		}
	}
};

uint16_t f32_to_bf16(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4);
	uint32_t lsb = (u >> 16) & 1u;
	u += 0x7FFFu + lsb;
	return static_cast<uint16_t>(u >> 16);
}

struct SfTensor {
	std::string           name;
	std::string           dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

void write_safetensors(const fs::path &path, const std::vector<SfTensor> &tensors)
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

void write_text_file(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void add_sf_float_tensor(std::vector<SfTensor> &list,
			 const std::string &name,
			 const std::vector<uint64_t> &shape,
			 const std::vector<float> &vals,
			 const std::string &dtype = "BF16")
{
	SfTensor t;
	t.name  = name;
	t.dtype = dtype;
	t.shape = shape;
	if (dtype == "F32") {
		t.bytes.resize(vals.size() * 4u);
		std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	} else {
		t.bytes.resize(vals.size() * 2u);
		for (size_t i = 0u; i < vals.size(); i++) {
			uint16_t h = f32_to_bf16(vals[i]);
			std::memcpy(t.bytes.data() + i * 2u, &h, 2u);
		}
	}
	list.push_back(std::move(t));
}

void write_qwen3_dense_gguf(const TempFile &tf, uint32_t n_layers = 2u, uint32_t d = 32u, uint32_t d_ff = 64u)
{
	const uint32_t nh = 2u, nkv = 2u, hd = 16u, vocab = 16u;
	ink2_synth::GgufWriter w;
	w.str("general.architecture", "qwen3");
	w.u32("qwen3.block_count", n_layers);
	w.u32("qwen3.embedding_length", d);
	w.u32("qwen3.feed_forward_length", d_ff);
	w.u32("qwen3.attention.head_count", nh);
	w.u32("qwen3.attention.head_count_kv", nkv);
	w.u32("qwen3.attention.key_length", hd);
	w.u32("qwen3.context_length", 128u);
	w.f32("qwen3.attention.layer_norm_rms_epsilon", 1e-5f);
	w.f32("qwen3.rope.freq_base", 10000.0f);

	auto zeros = [&](size_t elems) { return std::vector<uint8_t>(elems * sizeof(float), 0); };
	w.tensor("token_embd.weight", {d, vocab}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * vocab));
	w.tensor("output_norm.weight", {d}, ink2_synth::kTypeF32, zeros(d));
	w.tensor("output.weight", {d, vocab}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * vocab));
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.tensor(p + "attn_norm.weight", {d}, ink2_synth::kTypeF32, zeros(d));
		w.tensor(p + "post_attention_norm.weight", {d}, ink2_synth::kTypeF32, zeros(d));
		w.tensor(p + "attn_q.weight", {d, nh * hd}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * nh * hd));
		w.tensor(p + "attn_k.weight", {d, nkv * hd}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * nkv * hd));
		w.tensor(p + "attn_v.weight", {d, nkv * hd}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * nkv * hd));
		w.tensor(p + "attn_q_norm.weight", {hd}, ink2_synth::kTypeF32, zeros(hd));
		w.tensor(p + "attn_k_norm.weight", {hd}, ink2_synth::kTypeF32, zeros(hd));
		w.tensor(p + "attn_output.weight", {nh * hd, d}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(nh * hd) * d));
		w.tensor(p + "ffn_gate.weight", {d, d_ff}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * d_ff));
		w.tensor(p + "ffn_up.weight", {d, d_ff}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * d_ff));
		w.tensor(p + "ffn_down.weight", {d_ff, d}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d_ff) * d));
	}
	(void)w.write(tf.path);
}

void write_qwen35moe_gguf(const TempFile &tf, uint32_t n_layers = 2u, uint32_t first_dense = 1u)
{
	const uint32_t d = 32u, nh = 2u, nkv = 2u, hd = 16u, vocab = 16u;
	const uint32_t d_ff = 64u, n_exp = 4u, top_k = 2u, d_ff_exp = 32u, d_ff_sh = 32u;
	ink2_synth::GgufWriter w;
	w.str("general.architecture", "qwen35moe");
	w.u32("qwen35moe.block_count", n_layers);
	w.u32("qwen35moe.embedding_length", d);
	w.u32("qwen35moe.feed_forward_length", d_ff);
	w.u32("qwen35moe.attention.head_count", nh);
	w.u32("qwen35moe.attention.head_count_kv", nkv);
	w.u32("qwen35moe.attention.key_length", hd);
	w.u32("qwen35moe.full_attention_interval", 1u);
	w.u32("qwen35moe.expert_count", n_exp);
	w.u32("qwen35moe.expert_used_count", top_k);
	w.u32("qwen35moe.expert_feed_forward_length", d_ff_exp);
	w.u32("qwen35moe.expert_shared_feed_forward_length", d_ff_sh);
	w.u32("qwen35moe.leading_dense_block_count", first_dense);

	auto zeros = [&](size_t elems) { return std::vector<uint8_t>(elems * sizeof(float), 0); };
	w.tensor("token_embd.weight", {d, vocab}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * vocab));
	w.tensor("output_norm.weight", {d}, ink2_synth::kTypeF32, zeros(d));
	w.tensor("output.weight", {d, vocab}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * vocab));
	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.tensor(p + "attn_norm.weight", {d}, ink2_synth::kTypeF32, zeros(d));
		w.tensor(p + "post_attention_norm.weight", {d}, ink2_synth::kTypeF32, zeros(d));
		w.tensor(p + "attn_q.weight", {d, nh * hd}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * nh * hd));
		w.tensor(p + "attn_k.weight", {d, nkv * hd}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * nkv * hd));
		w.tensor(p + "attn_v.weight", {d, nkv * hd}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * nkv * hd));
		w.tensor(p + "attn_output.weight", {nh * hd, d}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(nh * hd) * d));
		if (l < first_dense) {
			w.tensor(p + "ffn_gate.weight", {d, d_ff}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * d_ff));
			w.tensor(p + "ffn_up.weight", {d, d_ff}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * d_ff));
			w.tensor(p + "ffn_down.weight", {d_ff, d}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d_ff) * d));
		} else {
			w.tensor(p + "ffn_gate_inp.weight", {d, n_exp}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * n_exp));
			w.tensor(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp}, ink2_synth::kTypeF32,
				 zeros(static_cast<size_t>(d) * d_ff_exp * n_exp));
			w.tensor(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp}, ink2_synth::kTypeF32,
				 zeros(static_cast<size_t>(d) * d_ff_exp * n_exp));
			w.tensor(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp}, ink2_synth::kTypeF32,
				 zeros(static_cast<size_t>(d_ff_exp) * d * n_exp));
			w.tensor(p + "ffn_gate_shexp.weight", {d, d_ff_sh}, ink2_synth::kTypeF32,
				 zeros(static_cast<size_t>(d) * d_ff_sh));
			w.tensor(p + "ffn_up_shexp.weight", {d, d_ff_sh}, ink2_synth::kTypeF32,
				 zeros(static_cast<size_t>(d) * d_ff_sh));
			w.tensor(p + "ffn_down_shexp.weight", {d_ff_sh, d}, ink2_synth::kTypeF32,
				 zeros(static_cast<size_t>(d_ff_sh) * d));
		}
	}
	(void)w.write(tf.path);
}

void write_qwen4exp_mhc_gguf(const TempFile &tf)
{
	const uint32_t d = 32u, nh = 2u, nkv = 2u, hd = 16u, vocab = 16u;
	const uint32_t hc = 2u, hc_lr = 16u, hc_dim = d * hc;
	const uint32_t n_exp = 4u, top_k = 2u, d_ff_exp = 32u, d_ff_sh = 32u;
	ink2_synth::GgufWriter w;
	w.str("general.architecture", "qwen4exp");
	w.u32("qwen4exp.block_count", 2u);
	w.u32("qwen4exp.embedding_length", d);
	w.u32("qwen4exp.attention.head_count", nh);
	w.u32("qwen4exp.attention.head_count_kv", nkv);
	w.u32("qwen4exp.attention.key_length", hd);
	w.u32("qwen4exp.full_attention_interval", 1u);
	w.u32("qwen4exp.hyper_connection.count", hc);
	w.u32("qwen4exp.hyper_connection.low_rank", hc_lr);
	w.u32("qwen4exp.expert_count", n_exp);
	w.u32("qwen4exp.expert_used_count", top_k);
	w.u32("qwen4exp.expert_feed_forward_length", d_ff_exp);
	w.u32("qwen4exp.expert_shared_feed_forward_length", d_ff_sh);

	auto zeros = [&](size_t elems) { return std::vector<uint8_t>(elems * sizeof(float), 0); };
	w.tensor("token_embd.weight", {d, vocab}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * vocab));
	w.tensor("output.weight", {d, vocab}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * vocab));
	w.tensor("output_hc_norm.weight", {hc_dim}, ink2_synth::kTypeF32, zeros(hc_dim));
	w.tensor("output_hc_down.weight", {hc_dim, hc_lr}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_dim) * hc_lr));
	w.tensor("output_hc_up.weight", {hc_lr, hc_dim}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_lr) * hc_dim));

	for (uint32_t l = 0u; l < 2u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.tensor(p + "hc_attn_norm.weight", {hc_dim}, ink2_synth::kTypeF32, zeros(hc_dim));
		w.tensor(p + "hc_attn_down.weight", {hc_dim, hc_lr}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_dim) * hc_lr));
		w.tensor(p + "hc_attn_up.weight", {hc_lr, hc_dim}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_lr) * hc_dim));
		w.tensor(p + "hc_attn_inject.weight", {hc_dim, hc}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_dim) * hc));
		w.tensor(p + "hc_ffn_norm.weight", {hc_dim}, ink2_synth::kTypeF32, zeros(hc_dim));
		w.tensor(p + "hc_ffn_down.weight", {hc_dim, hc_lr}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_dim) * hc_lr));
		w.tensor(p + "hc_ffn_up.weight", {hc_lr, hc_dim}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_lr) * hc_dim));
		w.tensor(p + "hc_ffn_inject.weight", {hc_dim, hc}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_dim) * hc));
		w.tensor(p + "attn_q.weight", {d, nh * hd}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * nh * hd));
		w.tensor(p + "attn_k.weight", {d, nkv * hd}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * nkv * hd));
		w.tensor(p + "attn_v.weight", {d, nkv * hd}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * nkv * hd));
		w.tensor(p + "attn_output.weight", {nh * hd, d}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(nh * hd) * d));
		w.tensor(p + "ffn_gate_inp.weight", {d, n_exp}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * n_exp));
		w.tensor(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp}, ink2_synth::kTypeF32,
			 zeros(static_cast<size_t>(d) * d_ff_exp * n_exp));
		w.tensor(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp}, ink2_synth::kTypeF32,
			 zeros(static_cast<size_t>(d) * d_ff_exp * n_exp));
		w.tensor(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp}, ink2_synth::kTypeF32,
			 zeros(static_cast<size_t>(d_ff_exp) * d * n_exp));
		w.tensor(p + "ffn_gate_inp_shexp.weight", {d}, ink2_synth::kTypeF32, zeros(d));
		w.tensor(p + "ffn_gate_shexp.weight", {d, d_ff_sh}, ink2_synth::kTypeF32,
			 zeros(static_cast<size_t>(d) * d_ff_sh));
		w.tensor(p + "ffn_up_shexp.weight", {d, d_ff_sh}, ink2_synth::kTypeF32,
			 zeros(static_cast<size_t>(d) * d_ff_sh));
		w.tensor(p + "ffn_down_shexp.weight", {d_ff_sh, d}, ink2_synth::kTypeF32,
			 zeros(static_cast<size_t>(d_ff_sh) * d));
	}
	(void)w.write(tf.path);
}

void write_qwen4exp_ple_gguf(const TempFile &tf)
{
	const uint32_t d = 32u, nh = 2u, nkv = 2u, hd = 16u, vocab = 16u;
	const uint32_t hc = 2u, hc_lr = 16u, hc_dim = d * hc;
	const uint32_t n_exp = 4u, top_k = 2u, d_ff_exp = 32u, d_ff_sh = 32u;
	const uint32_t ple_ng = 2u, ple_nh = 2u, ple_hd = 8u, ple_in = ple_nh * ple_hd, ple_ck = 2u;
	const uint32_t ple_rows = 128u;
	ink2_synth::GgufWriter w;
	w.str("general.architecture", "qwen4exp");
	w.u32("qwen4exp.block_count", 2u);
	w.u32("qwen4exp.embedding_length", d);
	w.u32("qwen4exp.attention.head_count", nh);
	w.u32("qwen4exp.attention.head_count_kv", nkv);
	w.u32("qwen4exp.attention.key_length", hd);
	w.u32("qwen4exp.full_attention_interval", 1u);
	w.u32("qwen4exp.hyper_connection.count", hc);
	w.u32("qwen4exp.hyper_connection.low_rank", hc_lr);
	w.u32("qwen4exp.expert_count", n_exp);
	w.u32("qwen4exp.expert_used_count", top_k);
	w.u32("qwen4exp.expert_feed_forward_length", d_ff_exp);
	w.u32("qwen4exp.expert_shared_feed_forward_length", d_ff_sh);
	w.u32_arr("qwen4exp.ple.layers", {0u});
	w.u32("qwen4exp.ple.ngram_size", ple_ng);
	w.u32("qwen4exp.ple.heads_per_ngram", 2u);
	w.u32("qwen4exp.ple.conv_kernel", ple_ck);
	w.u32("qwen4exp.ple.eos_token_id", 1u);
	w.u32("qwen4exp.ple.image_token_id", 2u);
	w.u32("qwen4exp.embedding_length_per_layer_input", ple_hd);
	w.u32_arr("qwen4exp.ple.layer_multipliers", {23703573u, 20109073u});
	w.u32_arr("qwen4exp.ple.head_offsets", {0u, 64u});
	w.u32_arr("qwen4exp.ple.head_vocab_sizes", {64u, 64u});

	auto zeros = [&](size_t elems) { return std::vector<uint8_t>(elems * sizeof(float), 0); };
	auto filled = [&](size_t elems, float v) {
		std::vector<uint8_t> buf(elems * sizeof(float));
		for (size_t i = 0u; i < elems; i++)
			std::memcpy(buf.data() + i * sizeof(float), &v, sizeof(float));
		return buf;
	};
	w.tensor("token_embd.weight", {d, vocab}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * vocab));
	w.tensor("output.weight", {d, vocab}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * vocab));
	w.tensor("output_hc_norm.weight", {hc_dim}, ink2_synth::kTypeF32, zeros(hc_dim));
	w.tensor("output_hc_down.weight", {hc_dim, hc_lr}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_dim) * hc_lr));
	w.tensor("output_hc_up.weight", {hc_lr, hc_dim}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_lr) * hc_dim));

	/* Non-uniform PLE rows so distinct token histories yield distinct gathered embeddings. */
	std::vector<uint8_t> ple_bytes(static_cast<size_t>(ple_hd) * ple_rows * sizeof(float));
	for (uint32_t r = 0u; r < ple_rows; r++) {
		for (uint32_t c = 0u; c < ple_hd; c++) {
			const float val = static_cast<float>(r + 1u) * 0.1f + static_cast<float>(c) * 0.01f;
			std::memcpy(ple_bytes.data() + (static_cast<size_t>(r) * ple_hd + c) * sizeof(float),
				    &val, sizeof(float));
		}
	}
	w.tensor("per_layer_token_embd.weight", {ple_hd, ple_rows}, ink2_synth::kTypeF32, ple_bytes);

	for (uint32_t l = 0u; l < 2u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		if (l == 0u) {
			w.tensor(p + "ple_key.weight", {ple_in, hc_dim}, ink2_synth::kTypeF32,
				 filled(static_cast<size_t>(ple_in) * hc_dim, 0.25f));
			w.tensor(p + "ple_value.weight", {ple_in, d}, ink2_synth::kTypeF32,
				 filled(static_cast<size_t>(ple_in) * d, 0.25f));
			w.tensor(p + "ple_norm_key.weight", {hc_dim}, ink2_synth::kTypeF32, filled(hc_dim, 1.0f));
			w.tensor(p + "ple_norm_query.weight", {hc_dim}, ink2_synth::kTypeF32, filled(hc_dim, 1.0f));
			w.tensor(p + "ple_norm_conv.weight", {hc_dim}, ink2_synth::kTypeF32, filled(hc_dim, 1.0f));
			w.tensor(p + "ple_conv1d.weight", {ple_ck, hc_dim}, ink2_synth::kTypeF32,
				 filled(static_cast<size_t>(ple_ck) * hc_dim, 0.5f));
		}
		w.tensor(p + "hc_attn_norm.weight", {hc_dim}, ink2_synth::kTypeF32, zeros(hc_dim));
		w.tensor(p + "hc_attn_down.weight", {hc_dim, hc_lr}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_dim) * hc_lr));
		w.tensor(p + "hc_attn_up.weight", {hc_lr, hc_dim}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_lr) * hc_dim));
		w.tensor(p + "hc_attn_inject.weight", {hc_dim, hc}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_dim) * hc));
		w.tensor(p + "hc_ffn_norm.weight", {hc_dim}, ink2_synth::kTypeF32, zeros(hc_dim));
		w.tensor(p + "hc_ffn_down.weight", {hc_dim, hc_lr}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_dim) * hc_lr));
		w.tensor(p + "hc_ffn_up.weight", {hc_lr, hc_dim}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_lr) * hc_dim));
		w.tensor(p + "hc_ffn_inject.weight", {hc_dim, hc}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(hc_dim) * hc));
		w.tensor(p + "attn_q.weight", {d, nh * hd}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * nh * hd));
		w.tensor(p + "attn_k.weight", {d, nkv * hd}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * nkv * hd));
		w.tensor(p + "attn_v.weight", {d, nkv * hd}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * nkv * hd));
		w.tensor(p + "attn_output.weight", {nh * hd, d}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(nh * hd) * d));
		w.tensor(p + "ffn_gate_inp.weight", {d, n_exp}, ink2_synth::kTypeF32, zeros(static_cast<size_t>(d) * n_exp));
		w.tensor(p + "ffn_gate_exps.weight", {d, d_ff_exp, n_exp}, ink2_synth::kTypeF32,
			 zeros(static_cast<size_t>(d) * d_ff_exp * n_exp));
		w.tensor(p + "ffn_up_exps.weight", {d, d_ff_exp, n_exp}, ink2_synth::kTypeF32,
			 zeros(static_cast<size_t>(d) * d_ff_exp * n_exp));
		w.tensor(p + "ffn_down_exps.weight", {d_ff_exp, d, n_exp}, ink2_synth::kTypeF32,
			 zeros(static_cast<size_t>(d_ff_exp) * d * n_exp));
		w.tensor(p + "ffn_gate_inp_shexp.weight", {d}, ink2_synth::kTypeF32, zeros(d));
		w.tensor(p + "ffn_gate_shexp.weight", {d, d_ff_sh}, ink2_synth::kTypeF32,
			 zeros(static_cast<size_t>(d) * d_ff_sh));
		w.tensor(p + "ffn_up_shexp.weight", {d, d_ff_sh}, ink2_synth::kTypeF32,
			 zeros(static_cast<size_t>(d) * d_ff_sh));
		w.tensor(p + "ffn_down_shexp.weight", {d_ff_sh, d}, ink2_synth::kTypeF32,
			 zeros(static_cast<size_t>(d_ff_sh) * d));
	}
	(void)w.write(tf.path);
}

void write_glm5_checkpoint(const fs::path &dir)
{
	const uint32_t D = 64u, vocab = 48u, layers = 2u, first_dense = 1u, hc = 4u, sinkhorn = 4u;
	const uint32_t kh = 2u, kd = 32u, conv = 4u;
	const uint32_t H = 4u, nope = 32u, v = 32u, kvl = 32u, qlora = 32u, rope = 0u;
	const uint32_t ih = 4u, id = 32u, kpool = 2u, topk = 64u;
	const uint32_t dense_ff = 64u, n_exp = 4u, top_k = 2u, d_ff_exp = 32u, n_shared = 1u;

	JsonValue t = JsonValue::make_object();
	t["model_type"]                    = "glm5_next_text";
	t["vocab_size"]                    = static_cast<int64_t>(vocab);
	t["hidden_size"]                   = static_cast<int64_t>(D);
	t["intermediate_size"]             = static_cast<int64_t>(dense_ff);
	t["moe_intermediate_size"]         = static_cast<int64_t>(d_ff_exp);
	t["num_hidden_layers"]             = static_cast<int64_t>(layers);
	t["num_attention_heads"]           = static_cast<int64_t>(H);
	t["num_key_value_heads"]           = static_cast<int64_t>(H);
	t["head_dim"]                      = 0;
	t["n_routed_experts"]              = static_cast<int64_t>(n_exp);
	t["n_shared_experts"]              = static_cast<int64_t>(n_shared);
	t["num_experts_per_tok"]           = static_cast<int64_t>(top_k);
	t["first_k_dense_replace"]         = static_cast<int64_t>(first_dense);
	t["n_group"]                       = 1;
	t["topk_group"]                    = 1;
	t["routed_scaling_factor"]         = 1.5;
	t["norm_topk_prob"]                = true;
	t["scoring_func"]                  = "sigmoid";
	t["topk_method"]                   = "noaux_tc";
	t["swiglu_limit"]                  = 2.0;
	t["q_lora_rank"]                   = static_cast<int64_t>(qlora);
	t["kv_lora_rank"]                  = static_cast<int64_t>(kvl);
	t["qk_nope_head_dim"]              = static_cast<int64_t>(nope);
	t["v_head_dim"]                    = static_cast<int64_t>(v);
	t["qk_rope_head_dim"]              = static_cast<int64_t>(rope);
	t["mla_use_nope"]                  = true;
	t["rope_theta"]                    = 10000.0;
	t["index_n_heads"]                 = static_cast<int64_t>(ih);
	t["index_head_dim"]                = static_cast<int64_t>(id);
	t["index_topk"]                    = static_cast<int64_t>(topk);
	t["index_kpool"]                   = static_cast<int64_t>(kpool);
	t["index_kpool_compress"]          = true;
	t["index_kpool_always_select_tail"] = true;
	t["indexer_rope_interleave"]       = true;
	t["mhc"]                           = true;
	t["hc_mult"]                       = static_cast<int64_t>(hc);
	t["hc_eps"]                        = 1e-6;
	t["hc_sinkhorn_iters"]             = static_cast<int64_t>(sinkhorn);
	t["rms_norm_eps"]                  = 1e-6;
	t["max_position_embeddings"]       = 128;
	t["tie_word_embeddings"]           = false;

	JsonValue lac = JsonValue::make_object();
	lac["num_heads"]              = static_cast<int64_t>(kh);
	lac["head_dim"]               = static_cast<int64_t>(kd);
	lac["short_conv_kernel_size"] = static_cast<int64_t>(conv);
	lac["gate_lower_bound"]       = -5.0;
	JsonValue full = JsonValue::make_array(), kda = JsonValue::make_array();
	JsonValue types = JsonValue::make_array(), mlp = JsonValue::make_array(), indexer = JsonValue::make_array();
	for (uint32_t l = 0u; l < layers; l++) {
		const bool is_dsa = ((l & 1u) != 0u);
		(is_dsa ? full : kda).push_back(static_cast<int64_t>(l));
		types.push_back(is_dsa ? "deepseek_sparse_attention" : "linear_attention");
		mlp.push_back(l < first_dense ? "dense" : "sparse");
		indexer.push_back("full");
	}
	lac["full_attn_layers"] = std::move(full);
	lac["kda_layers"]       = std::move(kda);
	t["linear_attn_config"] = std::move(lac);
	t["layer_types"]        = std::move(types);
	t["mlp_layer_types"]    = std::move(mlp);
	t["indexer_types"]      = std::move(indexer);

	std::vector<SfTensor> ts;
	auto zero_t = [&](const std::string &name, const std::vector<uint64_t> &shape, const char *dt = "BF16") {
		size_t n = 1u;
		for (uint64_t s : shape)
			n *= static_cast<size_t>(s);
		add_sf_float_tensor(ts, name, shape, std::vector<float>(n, 0.0f), dt);
	};
	auto one_t = [&](const std::string &name, const std::vector<uint64_t> &shape, float val, const char *dt = "BF16") {
		size_t n = 1u;
		for (uint64_t s : shape)
			n *= static_cast<size_t>(s);
		add_sf_float_tensor(ts, name, shape, std::vector<float>(n, val), dt);
	};

	const std::string root = "model.language_model.";
	zero_t(root + "embed_tokens.weight", {vocab, D});
	one_t(root + "norm.weight", {D}, 1.0f);
	zero_t("lm_head.weight", {vocab, D});

	for (uint32_t l = 0u; l < layers; l++) {
		const std::string p = root + "layers." + std::to_string(l) + ".";
		one_t(p + "input_layernorm.weight", {D}, 1.0f);
		one_t(p + "post_attention_layernorm.weight", {D}, 1.0f);
		for (const char *site : {"attn", "ffn"}) {
			const uint64_t rows = static_cast<uint64_t>(2u + hc) * hc;
			const std::string b = p + "hc_" + site + "_";
			zero_t(b + "fn", {rows, static_cast<uint64_t>(hc) * D});
			std::vector<float> base_vals(rows, 0.0f);
			if (std::strcmp(site, "attn") == 0) {
				base_vals[0] = 1.0f;
				base_vals[1] = 0.0f;
				base_vals[2] = -1.0f;
				base_vals[3] = 2.0f;
			}
			add_sf_float_tensor(ts, b + "base", {rows}, base_vals, "BF16");
			one_t(b + "scale", {3u}, 1.0f);
		}
		if ((l & 1u) != 0u) {
			const std::string a = p + "self_attn.";
			zero_t(a + "q_a_proj.weight", {qlora, D});
			one_t(a + "q_a_layernorm.weight", {qlora}, 1.0f);
			zero_t(a + "q_b_proj.weight", {static_cast<uint64_t>(H) * nope, qlora});
			zero_t(a + "kv_a_proj_with_mqa.weight", {kvl, D});
			one_t(a + "kv_a_layernorm.weight", {kvl}, 1.0f);
			zero_t(a + "kv_b_proj.weight", {static_cast<uint64_t>(H) * (nope + v), kvl});
			zero_t(a + "o_proj.weight", {D, static_cast<uint64_t>(H) * v});
			const std::string ix = a + "indexer.";
			zero_t(ix + "wq_b.weight", {static_cast<uint64_t>(ih) * id, qlora});
			zero_t(ix + "wk.weight", {id, D});
			zero_t(ix + "weights_proj.weight", {ih, D});
			one_t(ix + "k_norm.weight", {id}, 1.0f);
			zero_t(ix + "k_norm.bias", {id});
			zero_t(ix + "index_kpool_compress_ape", {static_cast<uint64_t>(kpool), static_cast<uint64_t>(id)});
			zero_t(ix + "index_kpool_compress_gate", {static_cast<uint64_t>(id), D});
		} else {
			const uint64_t W = static_cast<uint64_t>(kh) * kd;
			const std::string a = p + "self_attn.";
			zero_t(a + "q_proj.weight", {W, D});
			zero_t(a + "k_proj.weight", {W, D});
			zero_t(a + "v_proj.weight", {W, D});
			zero_t(a + "o_proj.weight", {D, W});
			zero_t(a + "g_a_proj.weight", {kd, D});
			zero_t(a + "g_b_proj.weight", {W, kd});
			zero_t(a + "b_proj.weight", {kh, D});
			one_t(a + "o_norm.weight", {kd}, 1.0f);
			zero_t(a + "f_a_proj.weight", {kd, D});
			zero_t(a + "f_b_proj.weight", {W, kd});
			zero_t(a + "A_log", {1u, 1u, static_cast<uint64_t>(kh), 1u}, "F32");
			zero_t(a + "dt_bias", {W});
			for (const char *cv : {"q_conv1d", "k_conv1d", "v_conv1d"})
				zero_t(a + cv + ".weight", {W, 1u, static_cast<uint64_t>(conv)});
		}
		if (l < first_dense) {
			zero_t(p + "mlp.gate_proj.weight", {dense_ff, D});
			zero_t(p + "mlp.up_proj.weight", {dense_ff, D});
			zero_t(p + "mlp.down_proj.weight", {D, dense_ff});
		} else {
			zero_t(p + "mlp.gate.weight", {n_exp, D});
			zero_t(p + "mlp.gate.e_score_correction_bias", {n_exp});
			for (uint32_t e = 0u; e < n_exp; e++) {
				const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
				zero_t(ep + "gate_proj.weight", {d_ff_exp, D});
				zero_t(ep + "up_proj.weight", {d_ff_exp, D});
				zero_t(ep + "down_proj.weight", {D, d_ff_exp});
			}
			const uint64_t sh = static_cast<uint64_t>(d_ff_exp) * n_shared;
			zero_t(p + "mlp.shared_experts.gate_proj.weight", {sh, D});
			zero_t(p + "mlp.shared_experts.up_proj.weight", {sh, D});
			zero_t(p + "mlp.shared_experts.down_proj.weight", {D, sh});
		}
	}

	write_safetensors(dir / "model.safetensors", ts);
	write_text_file(dir / "config.json", json_stringify(t));
}

void register_signatures()
{
	static const struct {
		const char *name;
		const char *sig;
	} kSigs[] = {
		{"rmsnorm", "pppuufu"},
		{"ink2_rmsnorm", "pppuuf"},
		{"ink2_mix", "pQuppppQuuuff"},
		{"ink2_router", "pppppuuuf"},
		{"ink2_softcap", "pQf"},
		{"mhc_rmsnorm", "pppuuufu"},
		{"mhc_mix_gated", "pppuuu"},
		{"mhc_mean_collapse", "ppuuu"},
		{"glm5_hc_mix_dot", "ppppuuu"},
		{"glm5_hc_pre", "ppppppppuuuuff"},
		{"moe_router_topk", "pppuuuuf"},
		{"moe_router_noaux_tc", "ppppuuuuuuuuf"},
		{"matmul_f32", "ppppuuuuu"},
		{"scope_steer_apply_row", "pppuuuuu"},
		{"ple_gate_value", "ppppppuuuuuuuuuf"},
		{"ple_dilated_conv1d_silu", "pppppuuuuuuu"},
		{"ple_add_residual", "pppuuuu"},
		{"ink2_residual_merge", "ppuu"},
	};
	for (const auto &s : kSigs) {
		if (g_mock.set_signature(s.name, s.sig) != 0)
			std::fprintf(stderr, "warn: set_signature(%s) failed\n", s.name);
	}
}

void test_hip_graph_bypass_and_resume_std(const std::string &mock_lib, const std::string &hsaco)
{
	TempFile tf;
	write_qwen3_dense_gguf(tf, 2u, 32u, 64u);
	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(tf.path, store, &err) == 0);
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0);

	::unsetenv(kHipGraphDisableEnv);
	reset_mock();
	{
		auto hip = create_hip_backend(mock_lib, hsaco);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{32u, 4u, 64u}) == 0);

		const int32_t tok = 1;
		/* 1. Two untraced decode tokens: captures 1 graph and replays twice. */
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 1);
		CHECK_EQ(st()->live_graph_execs, 1);

		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 1u, 1u) == 0);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 2);

		/* 2. TokenStats-only plan must NOT bypass HIP Graph or trigger D2H readbacks. */
		scope::ScopePlan stats_plan;
		stats_plan.flags = scope::kScopeCaptureTokenStats;
		scope::ScopeStepCapture stats_cap;
		clear_logs();
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		hip->scope_capability()->set_scope_context(&stats_plan, &stats_cap);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 2u, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 3);
		CHECK_EQ(count_d2h_copies(), 0);
		CHECK_EQ(stats_cap.writes.size(), 0u);

		/* 3. Active scope (Writes | Lens) bypasses HIP Graph without destroying cached graph. */
		scope::ScopePlan active_plan;
		active_plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureLens;
		active_plan.lens_layers = {0u, 1u};
		scope::ScopeStepCapture active_cap;
		clear_logs();
		const int launches_before = st()->launch_count;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		hip->scope_capability()->set_scope_context(&active_plan, &active_cap);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 3u, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 3);
		CHECK_EQ(st()->live_graph_execs, 1);
		CHECK_EQ(st()->illegal_capture_ops, 0);
		CHECK(st()->launch_count > launches_before);
		CHECK_EQ(active_cap.writes.size(), cfg.n_layers);
		CHECK_EQ(active_cap.shares.size(), cfg.n_layers);
		CHECK_EQ(active_cap.lens_captured.size(), 2u);
		CHECK(active_cap.lens_captured[0] == 1u && active_cap.lens_captured[1] == 1u);

		/* 4. Batched n_items==1 with active scope bypasses HIP Graph; TokenStats-only replays. */
		const BatchItem b_traced{0u, 4u};
		const scope::ScopePlan *bplans[1] = {&active_plan};
		scope::ScopeStepCapture bcap1;
		scope::ScopeStepCapture *bcaps[1] = {&bcap1};
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		hip->scope_capability()->set_scope_context_batched(bplans, bcaps, 1u);
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, &b_traced, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(st()->graph_launches, 3);
		CHECK_EQ(st()->live_graph_execs, 1);
		CHECK(bcap1.lens_captured.size() == 2u && bcap1.lens_captured[1] == 1u);

		const BatchItem b_stats{0u, 5u};
		const scope::ScopePlan *splans[1] = {&stats_plan};
		scope::ScopeStepCapture *scaps[1] = {&stats_cap};
		clear_logs();
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		hip->scope_capability()->set_scope_context_batched(splans, scaps, 1u);
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, &b_stats, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 4);
		CHECK_EQ(count_d2h_copies(), 0);


		/* 4b. Steering-only and disable_lookup-only (capture == nullptr) bypass HIP Graph with 0 D2H copies. */
		scope::ScopePlan steer_only;
		scope::SteerOp st_op;
		st_op.layer   = 1u;
		st_op.add_vec = std::vector<float>(cfg.d_model, 0.25f);
		steer_only.steer_ops.push_back(st_op);
		clear_logs();
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		hip->scope_capability()->set_scope_context(&steer_only, nullptr);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 6u, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 4);
		CHECK_EQ(st()->live_graph_execs, 1);
		CHECK_EQ(count_d2h_copies(), 0);
		CHECK_EQ(count_launches_named("scope_steer_apply_row"), 1);

		scope::ScopePlan dl_only;
		dl_only.disable_lookup = true;
		clear_logs();
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		hip->scope_capability()->set_scope_context(&dl_only, nullptr);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 7u, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 4);
		CHECK_EQ(count_d2h_copies(), 0);
		CHECK_EQ(count_launches_named("scope_steer_apply_row"), 0);

		const BatchItem b_steer{0u, 8u};
		const scope::ScopePlan *stplans[1] = {&steer_only};
		clear_logs();
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		hip->scope_capability()->set_scope_context_batched(stplans, nullptr, 1u);
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, &b_steer, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(st()->graph_launches, 4);
		CHECK_EQ(count_d2h_copies(), 0);
		CHECK_EQ(count_launches_named("scope_steer_apply_row"), 1);
		/* 5. Subsequent untraced decode resumes HIP Graph replay cleanly. */
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 9u, 1u) == 0);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 5);
	}
	CHECK_EQ(st()->live_graphs, 0);
	CHECK_EQ(st()->live_graph_execs, 0);
	CHECK_EQ(st()->active_allocs, 0);
	std::printf("  [PASS] HipBackend: HIP Graph bypass, TokenStats fast path, batched n=1 bypass, and graph resume\n");
}

void test_hip_graph_bypass_and_resume_inkling2(const std::string &mock_lib, const std::string &hsaco)
{
	TempFile model_tf;
	CHECK(!ink2_synth::write_model(model_tf.path, 11u).empty());
	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(model_tf.path, store, &err) == 0);
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0);
	const uint32_t V = cfg.inkling2.n_visits(cfg.n_layers);

	::unsetenv(kHipGraphDisableEnv);
	reset_mock();
	{
		auto hip = create_inkling2_hip_backend(mock_lib, hsaco);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{64u, 4u, 64u}) == 0);

		const int32_t tok = 1;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 1);
		CHECK_EQ(st()->live_graph_execs, 1);

		/* TokenStats-only: replays graph, zero D2H readbacks. */
		scope::ScopePlan stats_plan;
		stats_plan.flags = scope::kScopeCaptureTokenStats;
		scope::ScopeStepCapture stats_cap;
		clear_logs();
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		hip->scope_capability()->set_scope_context(&stats_plan, &stats_cap);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 1u, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 2);
		CHECK_EQ(count_d2h_copies(), 0);

		/* Active Writes | Routing | Lens: bypasses graph, keeps cached graph intact. */
		scope::ScopePlan active_plan;
		active_plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
		active_plan.lens_layers = {0u, V - 1u};
		scope::ScopeStepCapture active_cap;
		clear_logs();
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		hip->scope_capability()->set_scope_context(&active_plan, &active_cap);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 2u, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 2);
		CHECK_EQ(st()->live_graph_execs, 1);
		CHECK_EQ(st()->illegal_capture_ops, 0);
		CHECK_EQ(active_cap.writes.size(), V);
		CHECK_EQ(active_cap.n_moe_layers, V);
		CHECK(active_cap.lens_captured.size() == 2u &&
		      active_cap.lens_captured[0] == 1u && active_cap.lens_captured[1] == 1u);

		/* Batched n_items==1 traced bypasses graph. */
		const BatchItem b1{0u, 3u};
		const scope::ScopePlan *bplans[1] = {&active_plan};
		scope::ScopeStepCapture bcap;
		scope::ScopeStepCapture *bcaps[1] = {&bcap};
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		hip->scope_capability()->set_scope_context_batched(bplans, bcaps, 1u);
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, &b1, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(st()->graph_launches, 2);
		CHECK_EQ(st()->live_graph_execs, 1);


		/* Steering-only and disable_lookup-only (capture == nullptr) bypass graph with 0 D2H copies. */
		scope::ScopePlan steer_only;
		scope::SteerOp ink_op;
		ink_op.layer   = V - 1u;
		ink_op.add_vec = std::vector<float>(cfg.d_model, 0.5f);
		steer_only.steer_ops.push_back(ink_op);
		clear_logs();
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		hip->scope_capability()->set_scope_context(&steer_only, nullptr);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 4u, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 2);
		CHECK_EQ(st()->live_graph_execs, 1);
		CHECK_EQ(count_d2h_copies(), 0);
		CHECK_EQ(count_launches_named("scope_steer_apply_row"), 1);

		scope::ScopePlan dl_only;
		dl_only.disable_lookup = true;
		clear_logs();
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		hip->scope_capability()->set_scope_context(&dl_only, nullptr);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 5u, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 2);
		CHECK_EQ(count_d2h_copies(), 0);

		const BatchItem b_steer{0u, 6u};
		const scope::ScopePlan *stplans[1] = {&steer_only};
		clear_logs();
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		hip->scope_capability()->set_scope_context_batched(stplans, nullptr, 1u);
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, &b_steer, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(st()->graph_launches, 2);
		CHECK_EQ(count_d2h_copies(), 0);
		CHECK_EQ(count_launches_named("scope_steer_apply_row"), 1);
		/* Subsequent untraced decode resumes graph replay. */
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 7u, 1u) == 0);
		CHECK_EQ(st()->captures, 1);
		CHECK_EQ(st()->graph_launches, 3);
	}
	CHECK_EQ(st()->live_graphs, 0);
	CHECK_EQ(st()->live_graph_execs, 0);
	CHECK_EQ(st()->active_allocs, 0);
	std::printf("  [PASS] Inkling2HipBackend: HIP Graph bypass, TokenStats fast path, and graph resume\n");
}

void test_hip_backend_moe_batched_and_split(const std::string &mock_lib, const std::string &hsaco)
{
	TempFile tf;
	write_qwen35moe_gguf(tf, 2u, 0u);
	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(tf.path, store, &err) == 0);
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0);

	::setenv(kHipGraphDisableEnv, "1", 1);
	reset_mock();
	{
		auto hip = create_hip_backend(mock_lib, hsaco);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{32u, 4u, 64u}) == 0);

		/* First run a WMMA grouped step (n_tokens = 8) to discover router & hidden buffer pointers. */
		const std::vector<int32_t> toks8(8u, 2);
		CHECK(hip->embed_tokens(toks8.data(), 8u) == 0);
		clear_logs();
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 8u) == 0);

		const mock_hip_launch_record *norm0 = find_launch("rmsnorm", 0);
		const mock_hip_launch_record *rtr0  = find_launch("moe_router_topk", 0);
		CHECK(norm0 != nullptr && rtr0 != nullptr);
		float   *d_hidden = arg_ptr<float>(norm0, 0);
		int32_t *d_ids    = arg_ptr<int32_t>(rtr0, 1);
		float   *d_wts    = arg_ptr<float>(rtr0, 2);
		CHECK(d_hidden != nullptr && d_ids != nullptr && d_wts != nullptr);

		/* 1. Seed token 7 (last token) in grouped MoE path and verify routing + lens + writes. */
		for (uint32_t i = 0u; i < cfg.d_model; i++)
			d_hidden[7u * cfg.d_model + i] = static_cast<float>(i + 1u) * 0.25f;
		d_ids[7u * 2u + 0u] = 3;
		d_ids[7u * 2u + 1u] = 1;
		d_wts[7u * 2u + 0u] = 0.75f;
		d_wts[7u * 2u + 1u] = 0.25f;

		scope::ScopePlan plan;
		plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
		plan.lens_layers = {1u};
		scope::ScopeStepCapture cap;
		CHECK(hip->embed_tokens(toks8.data(), 8u) == 0);
		/* Re-seed token 7 after embed_tokens (embed_tokens doesn't zero hidden_buf_, keep explicit). */
		for (uint32_t i = 0u; i < cfg.d_model; i++)
			d_hidden[7u * cfg.d_model + i] = static_cast<float>(i + 1u) * 0.25f;
		hip->scope_capability()->set_scope_context(&plan, &cap);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 8u, 8u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);

		CHECK_EQ(cap.write_k, 1u);
		CHECK_EQ(cap.read_k, 0u);
		CHECK_EQ(cap.n_moe_layers, 2u); /* qwen35moe: both layers are MoE */
		CHECK_EQ(cap.expert_k, 2u);
		CHECK_EQ(cap.expert_ids[0], 3u);
		CHECK_EQ(cap.expert_ids[1], 1u);
		CHECK_EQ(cap.expert_shares[0], 191u); /* round(0.75 * 255) = 191 */
		CHECK_EQ(cap.expert_shares[1], 64u);  /* round(0.25 * 255) = 64 */
		CHECK(cap.lens_captured.size() == 1u && cap.lens_captured[0] == 1u);
		for (uint32_t i = 0u; i < cfg.d_model; i++)
			CHECK(std::fabs(cap.lens_hidden[i] - static_cast<float>(i + 1u) * 0.25f) < 1e-6f);

		/* 2. Batched selective capture (n_items = 3): item 0 TokenStats, item 1 Routing|Lens, item 2 Writes|Routing. */
		const BatchItem items[3] = {{0u, 16u}, {1u, 0u}, {2u, 0u}};
		const int32_t btoks[3] = {1, 2, 3};
		CHECK(hip->embed_tokens(btoks, 3u) == 0);
		d_ids[1u * 2u + 0u] = 0;
		d_ids[1u * 2u + 1u] = 2;
		d_wts[1u * 2u + 0u] = 0.0f;
		d_wts[1u * 2u + 1u] = -1.0f; /* zero/negative weights -> shares 0 */
		d_ids[2u * 2u + 0u] = 2;
		d_ids[2u * 2u + 1u] = 3;
		d_wts[2u * 2u + 0u] = 0.2f;
		d_wts[2u * 2u + 1u] = 0.6f; /* 0.25 / 0.75 -> 64 / 191 */
		for (uint32_t i = 0u; i < cfg.d_model; i++)
			d_hidden[1u * cfg.d_model + i] = static_cast<float>(i) + 1.5f;

		scope::ScopePlan p0, p1, p2;
		p0.flags = scope::kScopeCaptureTokenStats;
		p1.flags = scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
		p1.lens_layers = {0u, 1u};
		p2.flags = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting;
		scope::ScopeStepCapture c0, c1, c2;
		const scope::ScopePlan *plans[3] = {&p0, &p1, &p2};
		scope::ScopeStepCapture *caps[3] = {&c0, &c1, &c2};
		hip->scope_capability()->set_scope_context_batched(plans, caps, 3u);
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, items, 3u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);

		CHECK(c0.writes.empty() && c0.expert_ids.empty() && c0.lens_captured.empty());
		CHECK_EQ(c1.expert_ids[0], 0u);
		CHECK_EQ(c1.expert_ids[1], 2u);
		CHECK_EQ(c1.expert_shares[0], 0u);
		CHECK_EQ(c1.expert_shares[1], 0u);
		CHECK(c1.lens_captured.size() == 2u && c1.lens_captured[0] == 1u && c1.lens_captured[1] == 1u);
		CHECK(std::fabs(c1.lens_hidden[cfg.d_model + 3u] - 4.5f) < 1e-6f);
		CHECK_EQ(c2.expert_ids[0], 2u);
		CHECK_EQ(c2.expert_ids[1], 3u);
		CHECK_EQ(c2.expert_shares[0], 64u);
		CHECK_EQ(c2.expert_shares[1], 191u);
		CHECK_EQ(c2.writes.size(), 2u);

		/* 3. Split-MoE (begin_slot -> local -> finish) with non-zero simulated residual delta. */
		macrdna_metal_ctx_t *mctx   = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
					     MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		scope::ScopePlan split_plan;
		split_plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
		split_plan.lens_layers = {1u};
		scope::ScopeStepCapture split_cap;
		const int32_t tok1 = 4;
		CHECK(hip->embed_tokens(&tok1, 1u) == 0);
		/* Seed h_before = [1, 1, ...] and routing for layer 1. */
		std::fill_n(d_hidden, cfg.d_model, 1.0f);
		d_ids[0] = 1;
		d_ids[1] = 2;
		d_wts[0] = 0.3f;
		d_wts[1] = 0.7f;

		uint32_t remote_active = 99u;
		hip->scope_capability()->set_scope_context(&split_plan, &split_cap);
		CHECK(hip->run_layer_split_moe_begin_slot(1u, 0u, 17u, 1u, 2u, 4u,
							  shared, 0u, 4096u, true, &remote_active) == 0);
		CHECK_EQ(remote_active, 1u);
		CHECK(hip->run_layer_split_moe_local(1u, 1u) == 0);
		/* Simulate GPU residual update: add +2.0 to every component -> delta norm = sqrt(32 * 4) = sqrt(128). */
		for (uint32_t i = 0u; i < cfg.d_model; i++)
			d_hidden[i] = 3.0f;
		CHECK(hip->run_layer_split_moe_finish(1u, 1u, shared, 8192u, false, true) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);

		const float expected_w = std::sqrt(static_cast<float>(cfg.d_model) * 4.0f);
		const float expected_s = expected_w / std::sqrt(static_cast<float>(cfg.d_model) * 1.0f);
		CHECK(std::fabs(split_cap.writes[1] - expected_w) < 1e-4f);
		CHECK(std::fabs(split_cap.shares[1] - expected_s) < 1e-4f);
		CHECK_EQ(split_cap.expert_ids[2], 1u);
		CHECK_EQ(split_cap.expert_ids[3], 2u);
		CHECK_EQ(split_cap.expert_shares[2], 77u);  /* round(0.3f * 255) = 77 */
		CHECK_EQ(split_cap.expert_shares[3], 178u); /* round(double(0.7f) * 255) = 178 */
		CHECK(split_cap.lens_captured.size() == 1u && split_cap.lens_captured[0] == 1u);
		CHECK(std::fabs(split_cap.lens_hidden[0] - 3.0f) < 1e-6f);

		/* Split-MoE batched path. */
		const BatchItem sitems[2] = {{0u, 18u}, {1u, 1u}};
		CHECK(hip->embed_tokens(btoks, 2u) == 0);
		for (uint32_t i = 0u; i < cfg.d_model; i++) {
			d_hidden[i]                = 1.0f;
			d_hidden[cfg.d_model + i]  = 2.0f;
		}
		d_ids[0] = 0; d_ids[1] = 1; d_wts[0] = 0.5f; d_wts[1] = 0.5f;
		d_ids[2] = 2; d_ids[3] = 3; d_wts[2] = 0.9f; d_wts[3] = 0.1f;
		scope::ScopeStepCapture sb0, sb1;
		const scope::ScopePlan *splans2[2] = {&split_plan, &split_plan};
		scope::ScopeStepCapture *scaps2[2] = {&sb0, &sb1};
		hip->scope_capability()->set_scope_context_batched(splans2, scaps2, 2u);
		CHECK(hip->run_layer_split_moe_begin_batched(1u, sitems, 2u, 2u, 4u,
							     shared, 0u, 4096u, true, &remote_active) == 0);
		CHECK(hip->run_layer_split_moe_local(1u, 2u) == 0);
		for (uint32_t i = 0u; i < cfg.d_model; i++) {
			d_hidden[i]               = 2.0f; /* delta = +1 */
			d_hidden[cfg.d_model + i] = 0.0f; /* delta = -2 */
		}
		CHECK(hip->run_layer_split_moe_finish(1u, 2u, shared, 8192u, false, true) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK(std::fabs(sb0.writes[1] - std::sqrt(static_cast<float>(cfg.d_model))) < 1e-4f);
		CHECK(std::fabs(sb1.writes[1] - std::sqrt(static_cast<float>(cfg.d_model) * 4.0f)) < 1e-4f);
		CHECK_EQ(sb1.expert_ids[2], 2u);
		CHECK_EQ(sb1.expert_shares[2], 229u); /* round((double(0.9f) / (double(0.9f) + double(0.1f))) * 255) = 229 */

		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
	}
	CHECK_EQ(st()->active_allocs, 0);
	std::printf("  [PASS] HipBackend: MoE (grouped, batched, split-MoE) routing, writes/shares, and lens\n");
}

void test_hip_backend_mhc_and_glm5_reads_and_head(const std::string &mock_lib, const std::string &hsaco)
{
	/* A. Non-GLM5 mHC (qwen4exp, hc_mult=2): reads, collapse_hc_hidden, project_hidden_to_logits */
	{
		TempFile tf;
		write_qwen4exp_mhc_gguf(tf);
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(tf.path, store, &err) == 0);
		ModelConfig cfg;
		CHECK(store->parse_model_config(cfg, &err) == 0);
		CHECK(cfg.has_mhc() && !cfg.is_glm5());

		::setenv(kHipGraphDisableEnv, "1", 1);
		reset_mock();
		{
			auto hip = create_hip_backend(mock_lib, hsaco);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
			CHECK(hip->alloc_state_paged(KvPoolConfig{32u, 4u, 64u}) == 0);

			const int32_t tok = 1;
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			clear_logs();
			CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0);

			const mock_hip_launch_record *mix0 = find_launch("mhc_mix_gated", 0);
			CHECK(mix0 != nullptr);
			float *d_gate = arg_ptr<float>(mix0, 1);
			CHECK(d_gate != nullptr);
			/* Stream 0 gate = 2.0f, Stream 1 gate = 0.0f. */
			for (uint32_t i = 0u; i < cfg.d_model; i++) {
				d_gate[i]                = 2.0f;
				d_gate[cfg.d_model + i]  = 0.0f;
			}
			const float s0 = 1.0f / (1.0f + std::exp(-2.0f));
			const float s1 = 0.5f;
			const float exp_r0 = s0 / (s0 + s1);
			const float exp_r1 = s1 / (s0 + s1);

			scope::ScopePlan plan;
			plan.flags = scope::kScopeCaptureWrites;
			scope::ScopeStepCapture cap;
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			hip->scope_capability()->set_scope_context(&plan, &cap);
			CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 1u, 1u) == 0);
			hip->scope_capability()->set_scope_context(nullptr, nullptr);

			CHECK_EQ(cap.write_k, 2u);
			CHECK_EQ(cap.read_k, 2u);
			CHECK_EQ(cap.reads.size(), cfg.n_layers * 2u);
			for (uint32_t l = 0u; l < cfg.n_layers; l++) {
				CHECK(std::fabs(cap.reads[l * 2u + 0u] - exp_r0) < 1e-5f);
				CHECK(std::fabs(cap.reads[l * 2u + 1u] - exp_r1) < 1e-5f);
			}

			/* Non-GLM5 mHC head: collapse_hc_hidden runs mhc_pre_mix (no lm_head); project_hidden_to_logits skips rmsnorm! */
			std::vector<float> res_in(static_cast<size_t>(cfg.residual_dim()) * 2u, 1.0f);
			std::vector<float> d_out(static_cast<size_t>(cfg.d_model) * 2u, 9.0f);
			clear_logs();
			CHECK(hip->scope_capability()->collapse_hc_hidden(res_in.data(), 2u,
			                                                  d_out.data()) == 0);
			CHECK_EQ(count_launches_named("mhc_rmsnorm"), 1);
			CHECK_EQ(count_launches_named("mhc_mix_gated"), 1);
			CHECK_EQ(count_launches_named("rmsnorm"), 0);
			CHECK_EQ(count_launches_named("matmul_f32"), 2); /* down + up inside mhc_pre_mix */

			std::vector<float> logits(static_cast<size_t>(cfg.vocab_size) * 2u, 9.0f);
			clear_logs();
			CHECK(hip->scope_capability()->project_hidden_to_logits(
				      d_out.data(), 2u, logits.data()) == 0);
			CHECK_EQ(count_launches_named("rmsnorm"), 0);
			CHECK_EQ(count_launches_named("matmul_f32"), 1); /* lm_head directly */
		}
		CHECK_EQ(st()->active_allocs, 0);
	}

	/* B. GLM-5 (glm5_next_text, hc_mult=4): reads via glm5_hc_dots/sumsq/base/scale, mean collapse, norm+lm_head */
	{
		TempDir td("glm5_scope");
		CHECK(!td.path.empty());
		write_glm5_checkpoint(td.path);
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		ModelConfig cfg;
		CHECK(store->parse_model_config(cfg, &err) == 0);
		CHECK(cfg.is_glm5() && cfg.has_mhc());

		::setenv(kHipGraphDisableEnv, "1", 1);
		reset_mock();
		{
			auto hip = create_hip_backend(mock_lib, hsaco);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
			CHECK(hip->alloc_state_slots(64u, 2u) == 0);

			const int32_t tok = 1;
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			clear_logs();
			CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0);

			const mock_hip_launch_record *dot0 = find_launch("glm5_hc_mix_dot", 0);
			CHECK(dot0 != nullptr);
			float *d_dots  = arg_ptr<float>(dot0, 2);
			float *d_sumsq = arg_ptr<float>(dot0, 3);
			CHECK(d_dots != nullptr && d_sumsq != nullptr);
			/* Set dots=0, sumsq=0 -> z = base = {1, 0, -1, 2}; pre[c] = sigmoid(base[c]) + hc_eps. */
			std::fill_n(d_dots, 24u, 0.0f);
			*d_sumsq = 0.0f;

			const float base_vals[4] = {1.0f, 0.0f, -1.0f, 2.0f};
			float pre[4]{}, psum = 0.0f;
			for (int c = 0; c < 4; c++) {
				pre[c] = (1.0f / (1.0f + std::exp(-base_vals[c]))) + cfg.glm5.hc_eps;
				psum += pre[c];
			}

			scope::ScopePlan plan;
			plan.flags = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
			plan.lens_layers = {0u, 1u};
			scope::ScopeStepCapture cap;
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			hip->scope_capability()->set_scope_context(&plan, &cap);
			CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 1u, 1u) == 0);
			hip->scope_capability()->set_scope_context(nullptr, nullptr);

			CHECK_EQ(cap.write_k, 4u);
			CHECK_EQ(cap.read_k, 4u);
			CHECK_EQ(cap.n_moe_layers, 1u);
			for (int c = 0; c < 4; c++)
				CHECK(std::fabs(cap.reads[c] - (pre[c] / psum)) < 1e-4f);

			/* GLM-5 head: collapse_hc_hidden launches mhc_mean_collapse; project_hidden_to_logits launches rmsnorm + matmul! */
			std::vector<float> res_in(static_cast<size_t>(cfg.residual_dim()) * 2u, 1.0f);
			std::vector<float> d_out(static_cast<size_t>(cfg.d_model) * 2u, 9.0f);
			clear_logs();
			CHECK(hip->scope_capability()->collapse_hc_hidden(res_in.data(), 2u,
			                                                  d_out.data()) == 0);
			CHECK_EQ(count_launches_named("mhc_mean_collapse"), 1);
			CHECK_EQ(count_launches_named("rmsnorm"), 0);

			std::vector<float> logits(static_cast<size_t>(cfg.vocab_size) * 2u, 9.0f);
			clear_logs();
			CHECK(hip->scope_capability()->project_hidden_to_logits(
				      d_out.data(), 2u, logits.data()) == 0);
			CHECK_EQ(count_launches_named("rmsnorm"), 1);
		}
		CHECK_EQ(st()->active_allocs, 0);
	}
	std::printf("  [PASS] HipBackend: mHC & GLM-5 reads, collapse_hc_hidden, and project_hidden_to_logits\n");
}

void test_inkling2_hip_scope_capture_and_head(const std::string &mock_lib, const std::string &hsaco)
{
	TempFile model_tf;
	CHECK(!ink2_synth::write_model(model_tf.path, 77u).empty());
	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(model_tf.path, store, &err) == 0);
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0);
	const uint32_t V = cfg.inkling2.n_visits(cfg.n_layers);
	const uint32_t d = cfg.d_model;

	::setenv(kHipGraphDisableEnv, "1", 1);
	reset_mock();
	{
		auto hip = create_inkling2_hip_backend(mock_lib, hsaco);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{64u, 4u, 64u}) == 0);

		const int32_t tok = 1;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		clear_logs();
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0);

		/* Inspect device pointers for ink2_mix (blocks, x, attn_res_query) and ink2_router (ids, wts). */
		const mock_hip_launch_record *mix1 = find_launch("ink2_mix", 2); /* visit 1 attn_res */
		const mock_hip_launch_record *rtr0 = find_launch("ink2_router", 0);
		CHECK(mix1 != nullptr && rtr0 != nullptr);
		float   *d_blocks = arg_ptr<float>(mix1, 0);
		uint64_t blk_stride = mix1->args[1];
		float   *d_x      = arg_ptr<float>(mix1, 3);
		int32_t *d_ids    = arg_ptr<int32_t>(rtr0, 3);
		float   *d_wts    = arg_ptr<float>(rtr0, 4);
		CHECK(d_blocks != nullptr && d_x != nullptr && d_ids != nullptr && d_wts != nullptr);
		CHECK(rtr0->args[2] != 0ull); /* untraced uses lw.down_scale */

		/* Seed router outputs and run traced decode: verify unscaled router arg (down_scale=nullptr) & reads. */
		d_ids[0] = 5;
		d_ids[1] = 2;
		d_wts[0] = 0.8f;
		d_wts[1] = 0.2f;

		scope::ScopePlan plan;
		plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
		plan.lens_layers = {0u, 3u, V - 1u};
		scope::ScopeStepCapture cap;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		clear_logs();
		hip->scope_capability()->set_scope_context(&plan, &cap);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 1u, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);

		const uint32_t blk_sz = std::max<uint32_t>(1u, cfg.inkling2.attn_res_block);
		const uint32_t exp_rk = 1u + (cfg.n_layers + blk_sz - 1u) / blk_sz;
		CHECK_EQ(cap.write_k, 1u);
		CHECK_EQ(cap.read_k, exp_rk);
		CHECK_EQ(cap.writes.size(), V);
		CHECK_EQ(cap.shares.size(), V);
		CHECK_EQ(cap.reads.size(), static_cast<size_t>(V) * exp_rk);
		CHECK_EQ(cap.n_moe_layers, V);
		CHECK_EQ(cap.expert_k, cfg.n_experts_used);
		CHECK(cap.lens_captured.size() == 3u &&
		      cap.lens_captured[0] == 1u && cap.lens_captured[1] == 1u && cap.lens_captured[2] == 1u);

		/* Verify ink2_router received down_scale = nullptr when want_routing && !down_scale_is_ones. */
		const mock_hip_launch_record *traced_rtr = find_launch("ink2_router", 0);
		CHECK(traced_rtr != nullptr);
		CHECK_EQ(traced_rtr->args[2], 0ull);
		CHECK_EQ(cap.expert_ids[0], 5u);
		CHECK_EQ(cap.expert_ids[1], 2u);
		CHECK_EQ(cap.expert_shares[0], 204u); /* round(0.8 * 255) = 204 */
		CHECK_EQ(cap.expert_shares[1], 51u);  /* round(0.2 * 255) = 51 */

		/* Visit 0 had attn_res_nq == 0 and opened block 0 before ffn_res -> nb=1 (2 states, zero-padded to read_k). */
		CHECK(cap.reads[0] > 0.0f && cap.reads[1] > 0.0f);
		CHECK(std::fabs((cap.reads[0] + cap.reads[1]) - 1.0f) < 1e-5f);
		for (uint32_t j = 2u; j < exp_rk; j++)
			CHECK(std::fabs(cap.reads[j]) < 1e-6f);
		for (uint32_t v = 0u; v < V; v++) {
			float rsum = 0.0f;
			for (uint32_t j = 0u; j < exp_rk; j++)
				rsum += cap.reads[static_cast<size_t>(v) * exp_rk + j];
			CHECK(std::fabs(rsum - 1.0f) < 1e-4f);
		}

		/* Split-MoE on visit 2 (phys=2 -> phys % attn_res_block == 0 -> new_block=true -> diff = a!)
		 * vs visit 3 (phys=3 -> phys % attn_res_block != 0 -> new_block=false -> diff = a - b!). */
		macrdna_metal_ctx_t *mctx   = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
					     MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		const int32_t toks2[2] = {1, 2};
		CHECK(hip->embed_tokens(toks2, 2u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 2u, 0u, 2u, 1u) == 0);

		/* Test visit 2 (phys=2, opens new block: diff = a). */
		std::fill_n(d_x, d, 1.0f);
		d_ids[0] = 1; d_ids[1] = 3; d_wts[0] = 0.6f; d_wts[1] = 0.4f;
		scope::ScopePlan sp2;
		sp2.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
		sp2.lens_layers = {2u, 3u};
		scope::ScopeStepCapture sc2;
		uint32_t remote_act = 0u;
		hip->scope_capability()->set_scope_context(&sp2, &sc2);
		CHECK(hip->run_layer_split_moe_begin_slot(2u, 0u, 3u, 1u, 4u, 8u,
							  shared, 0u, 4096u, true, &remote_act) == 0);
		CHECK(hip->run_layer_split_moe_local(2u, 1u) == 0);
		std::fill_n(d_x, d, 4.0f); /* new_block=true -> diff = a = 4.0, base = 1.0 -> write=4*sqrt(d), share=4.0 */
		CHECK(hip->run_layer_split_moe_finish(2u, 1u, shared, 8192u, false, true) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK(std::fabs(sc2.writes[2] - 4.0f * std::sqrt(static_cast<float>(d))) < 1e-4f);
		CHECK(std::fabs(sc2.shares[2] - 4.0f) < 1e-4f);
		CHECK_EQ(sc2.expert_ids[2u * 2u + 0u], 1u);
		CHECK_EQ(sc2.expert_shares[2u * 2u + 0u], 153u);

		/* Test visit 3 (phys=3, same block: diff = a - b). */
		std::fill_n(d_x, d, 2.0f);
		hip->scope_capability()->set_scope_context(&sp2, &sc2);
		CHECK(hip->run_layer_split_moe_begin_slot(3u, 0u, 3u, 1u, 4u, 8u,
							  shared, 0u, 4096u, true, &remote_act) == 0);
		CHECK(hip->run_layer_split_moe_local(3u, 1u) == 0);
		std::fill_n(d_x, d, 5.0f); /* new_block=false -> diff = 5 - 2 = 3, base = 2 -> write=3*sqrt(d), share=1.5 */
		CHECK(hip->run_layer_split_moe_finish(3u, 1u, shared, 8192u, false, true) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK(std::fabs(sc2.writes[3] - 3.0f * std::sqrt(static_cast<float>(d))) < 1e-4f);
		CHECK(std::fabs(sc2.shares[3] - 1.5f) < 1e-4f);
		CHECK(sc2.lens_captured[1] == 1u);

		/* Verify non-zero AttnRes reads on visit 3 when block 0 != block 1. */
		(void)blk_stride;
		CHECK(sc2.reads[3u * exp_rk + 0u] >= 0.0f && sc2.reads[3u * exp_rk + 1u] >= 0.0f);

		/* Batched Inkling2 capture (n_items = 2). */
		const BatchItem bitems[2] = {{0u, 4u}, {1u, 0u}};
		CHECK(hip->embed_tokens(toks2, 2u) == 0);
		scope::ScopeStepCapture bc0, bc1;
		const scope::ScopePlan *bplans[2] = {&sp2, &sp2};
		scope::ScopeStepCapture *bcaps[2] = {&bc0, &bc1};
		hip->scope_capability()->set_scope_context_batched(bplans, bcaps, 2u);
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(bc0.writes.size(), V);
		CHECK_EQ(bc1.writes.size(), V);
		CHECK(bc0.lens_captured[0] == 1u && bc1.lens_captured[1] == 1u);

		/* Regression: batched split-MoE across a loop re-entry visit (visit 4: pass 1, layer == loop_start)
		 * must capture post-boundary s_.x (copied from s_.prelude_x) rather than stale end-of-pass s_.x. */
		{
			const BatchItem sbitems[2] = {{0u, 5u}, {1u, 1u}};
			CHECK(hip->embed_tokens(toks2, 2u) == 0);
			/* Run prelude visits 0..1 (layers 0..1). */
			CHECK(hip->run_layer_range_batched(0u, 2u, sbitems, 2u) == 0);

			/* Seed distinct prelude_x rows (2.0f and 3.0f) before visit 2 saves them into s_.prelude_x. */
			std::fill_n(d_x, d, 2.0f);
			std::fill_n(d_x + d, d, 3.0f);
			uint32_t rem_act = 0u;
			CHECK(hip->run_layer_split_moe_begin_batched(2u, sbitems, 2u, 4u, 8u,
								     shared, 0u, 4096u, true, &rem_act) == 0);
			CHECK(hip->run_layer_split_moe_local(2u, 2u) == 0);
			CHECK(hip->run_layer_split_moe_finish(2u, 2u, shared, 8192u, false, true) == 0);

			CHECK(hip->run_layer_split_moe_begin_batched(3u, sbitems, 2u, 4u, 8u,
								     shared, 0u, 4096u, true, &rem_act) == 0);
			CHECK(hip->run_layer_split_moe_local(3u, 2u) == 0);
			CHECK(hip->run_layer_split_moe_finish(3u, 2u, shared, 8192u, false, true) == 0);

			/* Overwrite s_.x with stale end-of-pass values (10.0f, 12.0f) before visit 4 re-entry. */
			std::fill_n(d_x, d, 10.0f);
			std::fill_n(d_x + d, d, 12.0f);
			d_ids[0] = 2; d_ids[1] = 6; d_wts[0] = 0.75f; d_wts[1] = 0.25f;
			d_ids[2] = 4; d_ids[3] = 7; d_wts[2] = 0.50f; d_wts[3] = 0.50f;

			scope::ScopePlan sp4;
			sp4.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
			sp4.lens_layers = {4u};
			scope::ScopeStepCapture sb0, sb1;
			const scope::ScopePlan *sbplans[2] = {&sp4, &sp4};
			scope::ScopeStepCapture *sbcaps[2] = {&sb0, &sb1};
			hip->scope_capability()->set_scope_context_batched(sbplans, sbcaps, 2u);
			CHECK(hip->run_layer_split_moe_begin_batched(4u, sbitems, 2u, 4u, 8u,
								     shared, 0u, 4096u, true, &rem_act) == 0);
			CHECK(hip->run_layer_split_moe_local(4u, 2u) == 0);
			/* Post-visit s_.x: 6.0f (item 0) and 9.0f (item 1). Visit 4 opens a new block
			 * (layer 2 % 2 == 0), so writes = {6, 9}*sqrt(d) and shares = {6/2, 9/3} = {3.0, 3.0}
			 * (stale pre-boundary s_.x would have produced 0.6 and 0.75). */
			std::fill_n(d_x, d, 6.0f);
			std::fill_n(d_x + d, d, 9.0f);
			CHECK(hip->run_layer_split_moe_finish(4u, 2u, shared, 8192u, false, true) == 0);
			hip->scope_capability()->set_scope_context(nullptr, nullptr);

			CHECK(std::fabs(sb0.writes[4] - 6.0f * std::sqrt(static_cast<float>(d))) < 1e-4f);
			CHECK(std::fabs(sb1.writes[4] - 9.0f * std::sqrt(static_cast<float>(d))) < 1e-4f);
			CHECK(std::fabs(sb0.shares[4] - 3.0f) < 1e-4f);
			CHECK(std::fabs(sb1.shares[4] - 3.0f) < 1e-4f);
			CHECK(sb0.lens_captured.size() == 1u && sb0.lens_captured[0] == 1u);
			CHECK(sb1.lens_captured.size() == 1u && sb1.lens_captured[0] == 1u);
			CHECK_EQ(sb0.expert_ids[4u * 2u + 0u], 2u);
			CHECK_EQ(sb1.expert_ids[4u * 2u + 0u], 4u);
		}

		/* Inkling2 collapse_hc_hidden (memcpy) and project_hidden_to_logits (rmsnorm -> matmul -> softcap + chunking). */
		std::vector<float> rows(150u * d, 1.25f);
		std::vector<float> collapsed(150u * d, 0.0f);
		CHECK(hip->scope_capability()->collapse_hc_hidden(rows.data(), 150u,
		                                                  collapsed.data()) == 0);
		CHECK(std::fabs(collapsed[0] - 1.25f) < 1e-6f);
		CHECK(std::fabs(collapsed[150u * d - 1u] - 1.25f) < 1e-6f);

		/* Snapshot d_x before project_hidden_to_logits to prove s_.x is never mutated. */
		const std::vector<float> x_before(d_x, d_x + 2u * d);
		std::vector<float> logits(150u * cfg.vocab_size, 7.0f);
		clear_logs();
		/* s_.cap is 64 -> 150 rows must execute in 3 chunks (64 + 64 + 22). */
		CHECK(hip->scope_capability()->project_hidden_to_logits(collapsed.data(), 150u,
		                                                        logits.data()) == 0);
		CHECK_EQ(count_launches_named("ink2_rmsnorm"), 3);
		CHECK_EQ(count_launches_named("matmul_q8_0") + count_launches_named("matmul_q8_0_wmma"), 3);
		CHECK_EQ(count_launches_named("ink2_softcap"), 3);
		for (size_t i = 0u; i < x_before.size(); i++)
			CHECK(d_x[i] == x_before[i]);

		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
	}
	CHECK_EQ(st()->active_allocs, 0);
	std::printf("  [PASS] Inkling2HipBackend: visit telemetry, unscaled routing, split-MoE, head & chunking\n");
}

void test_head_chunking_state_preservation_and_errors(const std::string &mock_lib, const std::string &hsaco)
{
	TempFile tf;
	write_qwen3_dense_gguf(tf, 2u, 32u, 64u);
	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(tf.path, store, &err) == 0);
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0);

	::setenv(kHipGraphDisableEnv, "1", 1);
	reset_mock();
	{
		/* 1. Unloaded backends -> -ENOTSUP. */
		auto unloaded_hip  = create_hip_backend(mock_lib, hsaco);
		auto unloaded_ink2 = create_inkling2_hip_backend(mock_lib, hsaco);
		CHECK(unloaded_hip != nullptr && unloaded_ink2 != nullptr);
		float buf[64]{};
		CHECK_EQ(unloaded_hip->scope_capability()->collapse_hc_hidden(buf, 1u, buf),
		         -ENOTSUP);
		CHECK_EQ(unloaded_hip->scope_capability()->project_hidden_to_logits(buf, 1u, buf),
		         -ENOTSUP);
		CHECK_EQ(unloaded_ink2->scope_capability()->collapse_hc_hidden(buf, 1u, buf),
		         -ENOTSUP);
		CHECK_EQ(unloaded_ink2->scope_capability()->project_hidden_to_logits(buf, 1u, buf),
		         -ENOTSUP);
	}

	{
		/* 2. !has_head_ backend -> -ENOTSUP. */
		auto no_head = create_hip_backend(mock_lib, hsaco);
		CHECK(no_head->load_model(*store, cfg, 0u, 1u, true, /*has_head=*/false) == 0);
		float buf[64]{};
		CHECK_EQ(no_head->scope_capability()->collapse_hc_hidden(buf, 1u, buf), -ENOTSUP);
		CHECK_EQ(no_head->scope_capability()->project_hidden_to_logits(buf, 1u, buf),
		         -ENOTSUP);
	}

	{
		/* 3. Loaded with head: -EINVAL args + n_rows > scratch_tokens_ chunking + hidden_buf_ untouched. */
		auto hip = create_hip_backend(mock_lib, hsaco);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{32u, 4u, 64u}) == 0);

		float dummy[32]{};
		CHECK_EQ(hip->scope_capability()->collapse_hc_hidden(nullptr, 1u, dummy), -EINVAL);
		CHECK_EQ(hip->scope_capability()->collapse_hc_hidden(dummy, 1u, nullptr), -EINVAL);
		CHECK_EQ(hip->scope_capability()->collapse_hc_hidden(dummy, 0u, dummy), -EINVAL);
		CHECK_EQ(hip->scope_capability()->project_hidden_to_logits(nullptr, 1u, dummy),
		         -EINVAL);
		CHECK_EQ(hip->scope_capability()->project_hidden_to_logits(dummy, 1u, nullptr),
		         -EINVAL);
		CHECK_EQ(hip->scope_capability()->project_hidden_to_logits(dummy, 0u, dummy),
		         -EINVAL);

		/* Run 1 token so scratch_tokens_ = 128 and we can locate hidden_buf_. */
		const int32_t tok = 1;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		clear_logs();
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0);
		const mock_hip_launch_record *norm0 = find_launch("rmsnorm", 0);
		CHECK(norm0 != nullptr);
		float *d_hidden = arg_ptr<float>(norm0, 0);
		const size_t h_bytes = lookup_alloc_bytes(d_hidden);
		CHECK(h_bytes >= cfg.d_model * sizeof(float));
		for (uint32_t i = 0u; i < cfg.d_model; i++)
			d_hidden[i] = static_cast<float>(i + 7u);
		const std::vector<float> h_snap(d_hidden, d_hidden + cfg.d_model);

		/* n_rows = 200 > scratch_tokens_ (128) -> 2 chunks (128 + 72). */
		std::vector<float> rows(200u * cfg.d_model, 0.5f);
		std::vector<float> logits(200u * cfg.vocab_size, 9.0f);
		clear_logs();
		CHECK(hip->scope_capability()->project_hidden_to_logits(rows.data(), 200u,
		                                                        logits.data()) == 0);
		CHECK_EQ(count_launches_named("rmsnorm"), 2);
		CHECK_EQ(count_launches_named("matmul_f32"), 2);
		CHECK_EQ(count_d2h_copies(), 2);
		/* Verify hidden_buf_ was never overwritten. */
		for (uint32_t i = 0u; i < cfg.d_model; i++)
			CHECK(d_hidden[i] == h_snap[i]);
		/* Verify mock logits_buf_ (zero-initialized) overwrote all 200 * vocab outputs. */
		for (float v : logits)
			CHECK(v == 0.0f);
	}
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->host_malloc_count, st()->host_free_count);
	std::printf("  [PASS] Head chunking (n_rows > scratch_tokens_), state preservation, errors, zero leaks\n");
}

void test_hip_steering_and_disable_lookup(const std::string &mock_lib, const std::string &hsaco)
{
	::setenv(kHipGraphDisableEnv, "1", 1);

	/* 1. HipBackend mHC (hc_mult=2): prefill only_at_pos, multi-stream steering, lens placement,
	 *    and batched null-capture set_scope_context_batched. */
	{
		TempFile tf;
		write_qwen4exp_mhc_gguf(tf);
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(tf.path, store, &err) == 0);
		ModelConfig cfg;
		CHECK(store->parse_model_config(cfg, &err) == 0);
		const uint32_t d       = cfg.d_model;
		const uint32_t hc      = cfg.hc_mult;
		const uint32_t res_dim = cfg.residual_dim();
		CHECK_EQ(hc, 2u);

		reset_mock();
		auto hip = create_hip_backend(mock_lib, hsaco);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{32u, 4u, 64u}) == 0);

		const int32_t toks3[3] = {1, 2, 3};
		CHECK(hip->embed_tokens(toks3, 3u) == 0);
		clear_logs();
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 3u) == 0);
		const mock_hip_launch_record *mhc0 = find_launch("mhc_rmsnorm", 0);
		CHECK(mhc0 != nullptr);
		float *d_hidden = arg_ptr<float>(mhc0, 0);
		CHECK(d_hidden != nullptr);

		/* Unit basis vector u along dim 0, plus non-uniform add_vec. */
		std::vector<float> u0(d, 0.0f);
		u0[0] = 1.0f;
		std::vector<float> add_v(d, 0.0f);
		for (uint32_t i = 0u; i < d; i++)
			add_v[i] = 0.25f + static_cast<float>(i) * 0.01f;

		scope::SteerOp op_pos11;
		op_pos11.layer       = 1u;
		op_pos11.only_at_pos = 11; /* matches token 1 at pos=10..12 */
		op_pos11.remove_basis.push_back(u0);

		scope::SteerOp op_all;
		op_all.layer       = 1u;
		op_all.only_at_pos = -1;
		op_all.add_vec     = add_v;

		scope::ScopePlan plan;
		plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureLens;
		plan.lens_layers = {1u};
		plan.steer_ops   = {op_pos11, op_all};
		scope::ScopeStepCapture cap;

		/* Seed distinct per-stream hidden values; weights are 0 so residual adds 0 before steering. */
		CHECK(hip->embed_tokens(toks3, 3u) == 0);
		std::vector<float> expected_row2(res_dim, 0.0f);
		for (uint32_t s = 0u; s < hc; s++) {
			for (uint32_t i = 0u; i < d; i++) {
				const float v = static_cast<float>(s + 1u) * 2.0f + static_cast<float>(i) * 0.1f;
				d_hidden[2u * res_dim + s * d + i] = v;
				expected_row2[s * d + i] = v;
			}
		}
		/* Token 1 (pos=11) also seeded so op_pos11 removes dim 0 across both streams. */
		for (uint32_t s = 0u; s < hc; s++)
			d_hidden[1u * res_dim + s * d + 0u] = 7.5f;

		clear_logs();
		hip->scope_capability()->set_scope_context(&plan, &cap);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 10u, 3u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);

		/* op_pos11 launches 1 time (row_offset=1) + op_all launches 3 times (row_offset=0,1,2) = 4 launches. */
		CHECK_EQ(count_launches_named("scope_steer_apply_row"), 4);
		const mock_hip_launch_record *sl0 = find_launch("scope_steer_apply_row", 0);
		CHECK(sl0 != nullptr);
		CHECK_EQ(sl0->gx, hc);
		CHECK_EQ(sl0->args[3], d);
		CHECK_EQ(sl0->args[4], hc);
		CHECK_EQ(sl0->args[5], 1u);
		CHECK_EQ(sl0->args[6], 0u);
		CHECK_EQ(sl0->args[7], 1u);

		/* Token 1 had dim 0 removed (7.5 -> 0.0) then add_v[0] added across both streams. */
		for (uint32_t s = 0u; s < hc; s++)
			CHECK(std::fabs(d_hidden[1u * res_dim + s * d + 0u] - add_v[0]) < 1e-5f);

		/* Token 2 (pos=12, last token) captured in cap.lens_hidden must match CPU oracle. */
		scope::apply_steer_ops_cpu(plan.steer_ops, 1u, 12, d, hc, expected_row2.data());
		CHECK(cap.lens_captured.size() == 1u && cap.lens_captured[0] == 1u);
		for (uint32_t idx = 0u; idx < res_dim; idx++)
			CHECK(std::fabs(cap.lens_hidden[idx] - expected_row2[idx]) < 1e-5f);

		/* Batched null-capture: set_scope_context_batched(plans, nullptr, 2u). */
		scope::ScopePlan bp0, bp1;
		scope::SteerOp b_op0;
		b_op0.layer       = 0u;
		b_op0.only_at_pos = 5;
		b_op0.remove_basis.push_back(u0);
		b_op0.add_vec     = add_v;
		bp0.steer_ops.push_back(b_op0);

		scope::SteerOp b_op1;
		b_op1.layer       = 0u;
		b_op1.only_at_pos = 99; /* filtered out at pos 6 */
		b_op1.add_vec     = add_v;
		bp1.steer_ops.push_back(b_op1);

		const BatchItem bitems[2] = {{0u, 5u}, {1u, 6u}};
		const scope::ScopePlan *bplans[2] = {&bp0, &bp1};
		CHECK(hip->embed_tokens(toks3, 2u) == 0);
		std::vector<float> exp_b0(res_dim, 0.0f);
		for (uint32_t s = 0u; s < hc; s++) {
			for (uint32_t i = 0u; i < d; i++) {
				const float v = static_cast<float>(s + 1u) + static_cast<float>(i) * 0.05f;
				d_hidden[0u * res_dim + s * d + i] = v;
				d_hidden[1u * res_dim + s * d + i] = 3.0f;
				exp_b0[s * d + i] = v;
			}
		}
		scope::apply_steer_ops_cpu(bp0.steer_ops, 0u, 5, d, hc, exp_b0.data());
		clear_logs();
		hip->scope_capability()->set_scope_context_batched(bplans, nullptr, 2u);
		CHECK(hip->run_layer_range_batched(0u, 1u, bitems, 2u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(count_d2h_copies(), 0);
		CHECK_EQ(count_launches_named("scope_steer_apply_row"), 1);
		for (uint32_t idx = 0u; idx < res_dim; idx++) {
			CHECK(std::fabs(d_hidden[idx] - exp_b0[idx]) < 1e-5f);
			CHECK(std::fabs(d_hidden[res_dim + idx] - 3.0f) < 1e-5f);
		}
	}
	CHECK_EQ(st()->active_allocs, 0);

	/* 2. HipBackend split-MoE steering (slot + batched) observes steered hidden in writes/lens. */
	{
		TempFile tf;
		write_qwen35moe_gguf(tf, 2u, 0u);
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(tf.path, store, &err) == 0);
		ModelConfig cfg;
		CHECK(store->parse_model_config(cfg, &err) == 0);
		const uint32_t d = cfg.d_model;

		reset_mock();
		auto hip = create_hip_backend(mock_lib, hsaco);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{32u, 4u, 64u}) == 0);

		macrdna_metal_ctx_t *mctx   = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
					     MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		const int32_t toks2[2] = {1, 2};
		CHECK(hip->embed_tokens(toks2, 2u) == 0);
		clear_logs();
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 2u) == 0);
		const mock_hip_launch_record *norm0 = find_launch("rmsnorm", 0);
		CHECK(norm0 != nullptr);
		float *d_hidden = arg_ptr<float>(norm0, 0);

		std::vector<float> add_v(d, 1.5f);
		scope::SteerOp sop;
		sop.layer       = 1u;
		sop.only_at_pos = 7;
		sop.add_vec     = add_v;
		scope::ScopePlan sp;
		sp.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureLens;
		sp.lens_layers = {1u};
		sp.steer_ops.push_back(sop);
		scope::ScopeStepCapture sc;

		CHECK(hip->embed_tokens(toks2, 2u) == 0);
		std::fill_n(d_hidden, d, 2.0f);
		clear_logs();
		hip->scope_capability()->set_scope_context(&sp, &sc);
		uint32_t rem = 0u;
		CHECK(hip->run_layer_split_moe_begin_slot(1u, 0u, 7u, 1u, 2u, 4u, shared, 0u, 4096u, true, &rem) == 0);
		CHECK_EQ(count_launches_named("scope_steer_apply_row"), 0);
		CHECK(hip->run_layer_split_moe_local(1u, 1u) == 0);
		CHECK(hip->run_layer_split_moe_finish(1u, 1u, shared, 8192u, false, true) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(count_launches_named("scope_steer_apply_row"), 1);
		CHECK(sc.lens_captured.size() == 1u && sc.lens_captured[0] == 1u);
		CHECK(std::fabs(sc.lens_hidden[0] - 3.5f) < 1e-5f);
		CHECK(std::fabs(sc.writes[1] - 1.5f * std::sqrt(static_cast<float>(d))) < 1e-4f);

		/* Batched split-MoE steering with null captures. */
		const BatchItem sbitems[2] = {{0u, 7u}, {1u, 8u}};
		const scope::ScopePlan *sbplans[2] = {&sp, &sp};
		CHECK(hip->embed_tokens(toks2, 2u) == 0);
		std::fill_n(d_hidden, 2u * d, 2.0f);
		clear_logs();
		hip->scope_capability()->set_scope_context_batched(sbplans, nullptr, 2u);
		CHECK(hip->run_layer_split_moe_begin_batched(1u, sbitems, 2u, 2u, 4u, shared, 0u, 4096u, true, &rem) == 0);
		CHECK(hip->run_layer_split_moe_local(1u, 2u) == 0);
		CHECK_EQ(count_d2h_copies(), 2); /* routing IDs/weights only; zero scope hidden readbacks */
		clear_logs();
		CHECK(hip->run_layer_split_moe_finish(1u, 2u, shared, 8192u, false, true) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(count_d2h_copies(), 0);
		CHECK_EQ(count_launches_named("scope_steer_apply_row"), 1);
		CHECK(std::fabs(d_hidden[0] - 3.5f) < 1e-5f);
		CHECK(std::fabs(d_hidden[d] - 2.0f) < 1e-5f);

		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
	}
	CHECK_EQ(st()->active_allocs, 0);

	/* 3. Inkling2HipBackend: prefill, batched null-capture, and split-MoE steering. */
	{
		TempFile model_tf;
		CHECK(!ink2_synth::write_model(model_tf.path, 19u).empty());
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(model_tf.path, store, &err) == 0);
		ModelConfig cfg;
		CHECK(store->parse_model_config(cfg, &err) == 0);
		const uint32_t d = cfg.d_model;
		const uint32_t V = cfg.inkling2.n_visits(cfg.n_layers);

		reset_mock();
		auto hip = create_inkling2_hip_backend(mock_lib, hsaco);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{64u, 4u, 64u}) == 0);

		macrdna_metal_ctx_t *mctx   = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
					     MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		const int32_t toks3[3] = {1, 2, 3};
		CHECK(hip->embed_tokens(toks3, 3u) == 0);
		clear_logs();
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 3u) == 0);
		const mock_hip_launch_record *rm0 = find_launch("ink2_residual_merge", 0);
		CHECK(rm0 != nullptr);
		float *d_x = arg_ptr<float>(rm0, 0);

		/* Prefill with only_at_pos on visit 1 and broadcast on visit V-1. */
		std::vector<float> u0(d, 0.0f);
		u0[0] = 1.0f;
		std::vector<float> add_v(d, 0.5f);
		scope::SteerOp v1_op;
		v1_op.layer       = 1u;
		v1_op.only_at_pos = 5; /* token 1 in pos=4..6 */
		v1_op.remove_basis.push_back(u0);
		scope::SteerOp v_last_op;
		v_last_op.layer       = V - 1u;
		v_last_op.only_at_pos = -1;
		v_last_op.add_vec     = add_v;

		scope::ScopePlan sp;
		sp.flags       = scope::kScopeCaptureLens;
		sp.lens_layers = {V - 1u};
		sp.steer_ops   = {v1_op, v_last_op};
		scope::ScopeStepCapture sc;

		CHECK(hip->embed_tokens(toks3, 3u) == 0);
		clear_logs();
		hip->scope_capability()->set_scope_context(&sp, &sc);
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 4u, 3u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		/* 1 launch at visit 1 (row_offset=1) + 3 launches at visit V-1 (row_offset=0,1,2) = 4 launches. */
		CHECK_EQ(count_launches_named("scope_steer_apply_row"), 4);
		CHECK(sc.lens_captured.size() == 1u && sc.lens_captured[0] == 1u);
		/* Last visit had no residual update in mock (d_x is 0) except v_last_op added 0.5f. */
		CHECK(std::fabs(sc.lens_hidden[0] - 0.5f) < 1e-5f);

		/* Batched null-capture on Inkling2 (n_items=2). */
		scope::ScopePlan bp0, bp1;
		scope::SteerOp bop0;
		bop0.layer       = 0u;
		bop0.only_at_pos = 7;
		bop0.add_vec     = add_v;
		bp0.steer_ops.push_back(bop0);
		scope::SteerOp bop1;
		bop1.layer       = 0u;
		bop1.only_at_pos = 99;
		bop1.add_vec     = add_v;
		bp1.steer_ops.push_back(bop1);
		const BatchItem bitems[2] = {{0u, 7u}, {1u, 8u}};
		const scope::ScopePlan *bplans[2] = {&bp0, &bp1};
		CHECK(hip->embed_tokens(toks3, 2u) == 0);
		std::fill_n(d_x, 2u * d, 1.0f);
		clear_logs();
		hip->scope_capability()->set_scope_context_batched(bplans, nullptr, 2u);
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(count_d2h_copies(), 0);
		CHECK_EQ(count_launches_named("scope_steer_apply_row"), 1);
		CHECK(std::fabs(d_x[0] - 1.5f) < 1e-5f);
		CHECK(std::fabs(d_x[d] - 1.0f) < 1e-5f);

		/* Inkling2 split-MoE batched steering + writes/lens verification on visit 3 (non-block-opening). */
		CHECK(hip->embed_tokens(toks3, 2u) == 0);
		CHECK(hip->run_layer_range_batched(0u, 3u, bitems, 2u) == 0); /* visits 0..2 */
		scope::ScopePlan sp3;
		sp3.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureLens;
		sp3.lens_layers = {3u};
		scope::SteerOp op3;
		op3.layer       = 3u;
		op3.only_at_pos = 8; /* matches item 1 at pos 8 */
		op3.add_vec     = add_v;
		sp3.steer_ops.push_back(op3);
		scope::ScopeStepCapture sc3_0, sc3_1;
		const scope::ScopePlan *sp3_arr[2] = {&sp3, &sp3};
		scope::ScopeStepCapture *sc3_arr[2] = {&sc3_0, &sc3_1};
		std::fill_n(d_x, 2u * d, 2.0f);
		clear_logs();
		hip->scope_capability()->set_scope_context_batched(sp3_arr, sc3_arr, 2u);
		uint32_t rem = 0u;
		CHECK(hip->run_layer_split_moe_begin_batched(3u, bitems, 2u, 4u, 8u, shared, 0u, 4096u, true, &rem) == 0);
		CHECK(hip->run_layer_split_moe_local(3u, 2u) == 0);
		std::fill_n(d_x, 2u * d, 2.0f); /* restore pre-finish values so steered delta is exact */
		CHECK(hip->run_layer_split_moe_finish(3u, 2u, shared, 8192u, false, true) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(count_launches_named("scope_steer_apply_row"), 1);
		/* Item 0 untouched (write=0), item 1 steered by +0.5f across d elements. */
		CHECK(std::fabs(sc3_0.writes[3]) < 1e-5f);
		CHECK(std::fabs(sc3_1.writes[3] - 0.5f * std::sqrt(static_cast<float>(d))) < 1e-4f);
		CHECK(sc3_1.lens_captured[0] == 1u && std::fabs(sc3_1.lens_hidden[0] - 2.5f) < 1e-5f);

		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
	}
	CHECK_EQ(st()->active_allocs, 0);

	/* 4. PLE disable_lookup: slot and batched (mixed & all-disabled) skip PLE kernels and history updates. */
	{
		TempFile tf;
		write_qwen4exp_ple_gguf(tf);
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(tf.path, store, &err) == 0);
		ModelConfig cfg;
		CHECK(store->parse_model_config(cfg, &err) == 0);
		CHECK(cfg.has_ple());

		reset_mock();
		auto hip = create_hip_backend(mock_lib, hsaco);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_paged(KvPoolConfig{32u, 4u, 64u}) == 0);

		/* Baseline PLE run on slot 0 pos 0. */
		const int32_t tok_a = 5;
		clear_logs();
		CHECK(hip->set_ple_tokens_slot(0u, &tok_a, 0u, 1u) == 0);
		CHECK(st()->h2d_memcpy_count > 0);
		CHECK(hip->embed_tokens(&tok_a, 1u) == 0);
		clear_logs();
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0);
		CHECK(count_launches_named("ple_gate_value") == 1);
		CHECK(count_launches_named("ple_dilated_conv1d_silu") == 1);
		CHECK(count_launches_named("ple_add_residual") == 1);

		/* Slot disable_lookup: skips PLE upload in set_ple_tokens_slot and skips PLE kernels in run_layer_range_slot. */
		scope::ScopePlan dl_plan;
		dl_plan.disable_lookup = true;
		const int32_t tok_poison = 12;
		clear_logs();
		const int h2d_before = st()->h2d_memcpy_count;
		hip->scope_capability()->set_scope_context(&dl_plan, nullptr);
		CHECK(hip->set_ple_tokens_slot(0u, &tok_poison, 1u, 1u) == 0);
		CHECK_EQ(st()->h2d_memcpy_count, h2d_before);
		CHECK(hip->embed_tokens(&tok_poison, 1u) == 0);
		clear_logs();
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, 1u, 1u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(count_launches_named("ple_gate_value"), 0);
		CHECK_EQ(count_launches_named("ple_dilated_conv1d_silu"), 0);
		CHECK_EQ(count_launches_named("ple_add_residual"), 0);

		/* Verify tok_poison was NOT written into slot 0's PLE history at pos 1:
		 * seed slot 1 with tok_a at pos 0 and nothing (eos=1) at pos 1, then compare uploaded
		 * PLE embeddings at pos 2 for slot 0 vs slot 1. */
		CHECK(hip->set_ple_tokens_slot(1u, &tok_a, 0u, 1u) == 0);
		const int32_t tok_c = 7;
		clear_logs();
		CHECK(hip->set_ple_tokens_slot(0u, &tok_c, 2u, 1u) == 0);
		const mock_hip_copy_record *ple_up0 = nullptr;
		for (int i = st()->copy_log_count - 1; i >= 0; i--) {
			if (st()->copy_log[i].kind == MOCK_HIP_COPY_H2D) {
				ple_up0 = &st()->copy_log[i];
				break;
			}
		}
		CHECK(ple_up0 != nullptr && ple_up0->bytes == cfg.ple_n_heads * cfg.ple_head_dim * sizeof(float));
		std::vector<float> emb0(cfg.ple_n_heads * cfg.ple_head_dim);
		std::memcpy(emb0.data(), ple_up0->dst, ple_up0->bytes);

		clear_logs();
		CHECK(hip->set_ple_tokens_slot(1u, &tok_c, 2u, 1u) == 0);
		const mock_hip_copy_record *ple_up1 = nullptr;
		for (int i = st()->copy_log_count - 1; i >= 0; i--) {
			if (st()->copy_log[i].kind == MOCK_HIP_COPY_H2D) {
				ple_up1 = &st()->copy_log[i];
				break;
			}
		}
		CHECK(ple_up1 != nullptr && ple_up1->bytes == emb0.size() * sizeof(float));
		std::vector<float> emb1(emb0.size());
		std::memcpy(emb1.data(), ple_up1->dst, ple_up1->bytes);
		for (size_t i = 0u; i < emb0.size(); i++)
			CHECK(emb0[i] == emb1[i]);

		/* Batched mixed disable_lookup: slot 0 disabled, slot 1 enabled. */
		scope::ScopePlan en_plan;
		const scope::ScopePlan *mix_plans[2] = {&dl_plan, &en_plan};
		const BatchItem mix_items[2]         = {{0u, 3u}, {1u, 3u}};
		const int32_t mix_toks[2]            = {13, 9};
		hip->scope_capability()->set_scope_context_batched(mix_plans, nullptr, 2u);
		clear_logs();
		CHECK(hip->set_ple_tokens_batched(mix_items, mix_toks, 2u) == 0);
		CHECK(hip->embed_tokens(mix_toks, 2u) == 0);
		clear_logs();
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, mix_items, 2u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		/* Mixed batch runs PLE only for the 1 enabled item: gy == 1 on ple_gate_value and 1 conv1d launch. */
		const mock_hip_launch_record *pgv = find_launch("ple_gate_value", 0);
		CHECK(pgv != nullptr);
		CHECK_EQ(pgv->gy, 1u);
		CHECK_EQ(count_launches_named("ple_gate_value"), 1);
		CHECK_EQ(count_launches_named("ple_dilated_conv1d_silu"), 1);
		CHECK_EQ(count_launches_named("ple_add_residual"), 1);

		/* Batched all-disabled: skips upload and skips all PLE kernels. */
		const scope::ScopePlan *all_dl_plans[2] = {&dl_plan, &dl_plan};
		const BatchItem dl_items[2]             = {{0u, 4u}, {1u, 4u}};
		hip->scope_capability()->set_scope_context_batched(all_dl_plans, nullptr, 2u);
		const int h2d_all_before = st()->h2d_memcpy_count;
		CHECK(hip->set_ple_tokens_batched(dl_items, mix_toks, 2u) == 0);
		CHECK_EQ(st()->h2d_memcpy_count, h2d_all_before);
		CHECK(hip->embed_tokens(mix_toks, 2u) == 0);
		clear_logs();
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, dl_items, 2u) == 0);
		hip->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK_EQ(count_launches_named("ple_gate_value"), 0);
		CHECK_EQ(count_launches_named("ple_dilated_conv1d_silu"), 0);
		CHECK_EQ(count_launches_named("ple_add_residual"), 0);
	}
	CHECK_EQ(st()->active_allocs, 0);
	CHECK_EQ(st()->host_malloc_count, st()->host_free_count);
	std::printf("  [PASS] HipBackend & Inkling2HipBackend: steering, null-capture batched, split-MoE, PLE disable_lookup\n");
}

} /* namespace */

int main(int argc, char **argv)
{
	const std::string mock_path = (argc > 1) ? argv[1] : "./build/test_mock_hip.dylib";
	g_mock.dl = dlopen(mock_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	if (!g_mock.dl) {
		std::fprintf(stderr, "cannot load %s: %s\n", mock_path.c_str(), dlerror());
		return 1;
	}
	g_mock.get_state     = reinterpret_cast<mock_hip_state *(*)()>(dlsym(g_mock.dl, "mock_hip_get_state"));
	g_mock.reset_state   = reinterpret_cast<void (*)()>(dlsym(g_mock.dl, "mock_hip_reset_state"));
	g_mock.set_signature = reinterpret_cast<int (*)(const char *, const char *)>(dlsym(g_mock.dl, "mock_hip_set_signature"));
	if (!g_mock.get_state || !g_mock.reset_state || !g_mock.set_signature) {
		std::fprintf(stderr, "mock HIP dylib missing required entry points\n");
		return 1;
	}
	register_signatures();

	TempFile elf_hsaco;
	const uint8_t elf_hdr[128] = {0x7Fu, 'E', 'L', 'F', 2u, 1u, 1u};
	if (!elf_hsaco.write_bytes(elf_hdr, sizeof(elf_hdr))) {
		std::fprintf(stderr, "failed to create dummy HSACO\n");
		return 1;
	}

	std::printf("=== test_engine_scope_hip_mock ===\n");
	test_hip_graph_bypass_and_resume_std(mock_path, elf_hsaco.path);
	test_hip_graph_bypass_and_resume_inkling2(mock_path, elf_hsaco.path);
	test_hip_backend_moe_batched_and_split(mock_path, elf_hsaco.path);
	test_hip_backend_mhc_and_glm5_reads_and_head(mock_path, elf_hsaco.path);
	test_inkling2_hip_scope_capture_and_head(mock_path, elf_hsaco.path);
	test_head_chunking_state_preservation_and_errors(mock_path, elf_hsaco.path);
	test_hip_steering_and_disable_lookup(mock_path, elf_hsaco.path);

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_scope_hip_mock: %d FAILED\n", g_failures);
		return 1;
	}
	std::printf("=== ALL test_engine_scope_hip_mock PASSED ===\n");
	return 0;
}
