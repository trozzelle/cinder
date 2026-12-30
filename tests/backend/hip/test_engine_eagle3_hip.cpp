/*
 * Cinder: tests/test_engine_eagle3_hip.cpp
 *
 * Offline unit & ASan/UBSan tests for HipBackend / CudaBackend EAGLE-3
 * speculative drafter using test_mock_hip.dylib and test_mock_cuda.dylib:
 *   1. Kernel resolution & -ENOTSUP when any EAGLE-3 (or tap) kernel is absent
 *   2. Checkpoint validation, mid-load OOM rollback, reload & zero-leak teardown
 *   3. Mutual exclusion (-EBUSY) with DFlash2 + set_hidden_tap_layers validation
 *   4. Tap capture, commit_eagle3_taps (single-row seed vs multi-row + chunked >128),
 *      run_eagle3_draft_chain (single sync(), on-device argmax/d2t, out_logits
 *      expansion, temporary KV preservation, own vs shared tables & 2-bit head)
 *   5. rollback_eagle3_kv (-ERANGE, rewind, 0 clearing seed_hidden) & reset_eagle3_state
 */

#include "backend/common/backend.h"
#include "formats/eagle3_model.h"
#include "quant/ggml_dequant.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "backend/hip/hip_runtime.h"
#include "formats/lora.h"
#include "harness/mini_gguf.h"
#include "harness/mock_cuda.h"
#include "harness/mock_hip.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "backend/hip/sidecar_hip.h"
#include "runtime/spec/spec_drafter.h"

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
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace {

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
	void       *dl      = nullptr;
	bool        is_cuda = false;

	mock_hip_state *(*hip_get_state)()                   = nullptr;
	void (*hip_reset_state)()                            = nullptr;
	int (*hip_set_signature)(const char *, const char *) = nullptr;
	const char *(*hip_function_name)(int) = nullptr;

	mock_cuda_state *(*cuda_get_state)() = nullptr;
	void (*cuda_reset_state)()           = nullptr;

	mock_hip_state  *hst() const { return hip_get_state ? hip_get_state() : nullptr; }
	mock_cuda_state *cst() const { return cuda_get_state ? cuda_get_state() : nullptr; }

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
			cst()->launch_log_count     = 0;
			cst()->graph_node_log_count = 0;
		} else {
			hst()->launch_log_count     = 0;
			hst()->copy_log_count       = 0;
			hst()->graph_node_log_count = 0;
		}
	}

	int active_allocs() const { return is_cuda ? cst()->active_allocs : hst()->active_allocs; }
	int malloc_count() const { return is_cuda ? cst()->malloc_count : hst()->malloc_count; }
	int free_count() const { return is_cuda ? cst()->free_count : hst()->free_count; }
	int host_malloc_count() const { return is_cuda ? cst()->host_malloc_count : hst()->host_malloc_count; }
	int host_free_count() const { return is_cuda ? cst()->host_free_count : hst()->host_free_count; }
	int event_sync_count() const { return is_cuda ? cst()->event_sync_count : hst()->event_sync_count; }
	int free_while_async_pending() const { return is_cuda ? 0 : hst()->free_while_async_pending; }

	int count_launches(const char *name) const
	{
		int n = 0;
		if (is_cuda) {
			const mock_cuda_state *s = cst();
			for (int i = 0; i < s->launch_log_count; i++) {
				if (std::strcmp(s->launch_log[i].name, name) == 0)
					n++;
			}
		} else {
			const mock_hip_state *s = hst();
			for (int i = 0; i < s->launch_log_count; i++) {
				if (std::strcmp(s->launch_log[i].name, name) == 0)
					n++;
			}
		}
		return n;
	}

	std::unique_ptr<ComputeBackend> create_backend(const std::string &code_path) const
	{
		return is_cuda ? create_cuda_backend(path, code_path)
			       : create_hip_backend(path, code_path);
	}
};

MockEnv g_mock;

void register_hip_signatures()
{
	if (!g_mock.hip_set_signature)
		return;
	g_mock.hip_set_signature("dflash2_capture_tap", "ppuuuu");
	g_mock.hip_set_signature("dflash2_head_norm_rope", "ppuufuf");
	g_mock.hip_set_signature("eagle3_concat_norm", "pppppuuf");
	g_mock.hip_set_signature("eagle3_kv_append", "ppppuuu");
	g_mock.hip_set_signature("eagle3_causal_gqa", "ppppuuuuu");
	g_mock.hip_set_signature("eagle3_argmax_d2t", "ppppuu");
	g_mock.hip_set_signature("head_screen_draft_2b", "ppppuu");
}

struct TempFile {
	std::string path;
	TempFile()
	{
		char tmpl[] = "/tmp/cinder_eagle3_hip_XXXXXX";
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

struct TempDir {
	std::filesystem::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_e3hip_") + tag + "_XXXXXX";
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

struct RawStTensor {
	std::string           name;
	std::string           dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

bool write_safetensors_file(const std::filesystem::path &path, const std::vector<RawStTensor> &tensors)
{
	std::string hdr = "{";
	uint64_t    off = 0u;
	for (size_t i = 0u; i < tensors.size(); i++) {
		const auto &t = tensors[i];
		if (i > 0u)
			hdr += ",";
		hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
		for (size_t s = 0u; s < t.shape.size(); s++) {
			if (s > 0u)
				hdr += ",";
			hdr += std::to_string(t.shape[s]);
		}
		const uint64_t end = off + t.bytes.size();
		hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
		off = end;
	}
	hdr += "}";

	std::ofstream ofs(path, std::ios::out | std::ios::binary | std::ios::trunc);
	if (!ofs)
		return false;
	const uint64_t hdr_len = hdr.size();
	ofs.write(reinterpret_cast<const char *>(&hdr_len), 8);
	ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
	for (const auto &t : tensors) {
		if (!t.bytes.empty()) {
			ofs.write(reinterpret_cast<const char *>(t.bytes.data()),
				  static_cast<std::streamsize>(t.bytes.size()));
		}
	}
	return static_cast<bool>(ofs);
}

RawStTensor make_f32_st(const std::string &name,
			const std::vector<uint64_t> &shape,
			const std::vector<float> &vals)
{
	RawStTensor t;
	t.name  = name;
	t.dtype = "F32";
	t.shape = shape;
	t.bytes.resize(vals.size() * sizeof(float));
	if (!vals.empty())
		std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	return t;
}

RawStTensor make_i64_st(const std::string &name, const std::vector<int64_t> &vals)
{
	RawStTensor t;
	t.name  = name;
	t.dtype = "I64";
	t.shape = {vals.size()};
	t.bytes.resize(vals.size() * sizeof(int64_t));
	if (!vals.empty())
		std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	return t;
}

RawStTensor make_bool_st(const std::string &name, const std::vector<uint8_t> &vals)
{
	RawStTensor t;
	t.name  = name;
	t.dtype = "BOOL";
	t.shape = {vals.size()};
	t.bytes = vals;
	return t;
}

void write_qwen3_test_gguf(const TempFile &tf,
			   uint32_t n_layers = 2u,
			   uint32_t d = 32u,
			   uint32_t d_ff = 64u,
			   uint32_t nh = 2u,
			   uint32_t nkv = 2u,
			   uint32_t hd = 16u,
			   uint32_t vocab = 48u,
			   uint32_t max_seq = 256u)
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

	const uint32_t qd  = nh * hd;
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

void write_eagle3_ckpt(const std::filesystem::path &dir,
		       uint32_t H,
		       uint32_t target_H,
		       uint32_t I,
		       uint32_t L,
		       uint32_t NH,
		       uint32_t NKV,
		       uint32_t V,
		       uint32_t DV,
		       const std::vector<uint32_t> &tap_ids,
		       bool include_embed,
		       bool include_head,
		       uint32_t max_pos = 32768u)
{
	std::string taps_json = "[";
	for (size_t i = 0u; i < tap_ids.size(); i++) {
		if (i > 0u)
			taps_json += ",";
		taps_json += std::to_string(tap_ids[i]);
	}
	taps_json += "]";

	const std::string cfg_json =
		"{\n"
		"  \"hidden_size\": " + std::to_string(H) + ",\n"
		"  \"target_hidden_size\": " + std::to_string(target_H) + ",\n"
		"  \"intermediate_size\": " + std::to_string(I) + ",\n"
		"  \"num_hidden_layers\": " + std::to_string(L) + ",\n"
		"  \"num_attention_heads\": " + std::to_string(NH) + ",\n"
		"  \"num_key_value_heads\": " + std::to_string(NKV) + ",\n"
		"  \"vocab_size\": " + std::to_string(V) + ",\n"
		"  \"draft_vocab_size\": " + std::to_string(DV) + ",\n"
		"  \"max_position_embeddings\": " + std::to_string(max_pos) + ",\n"
		"  \"rms_norm_eps\": 1e-6,\n"
		"  \"rope_theta\": 10000.0,\n"
		"  \"eagle_config\": {\n"
		"    \"aux_hidden_state_layer_ids\": " + taps_json + "\n"
		"  }\n"
		"}\n";
	{
		std::ofstream ofs(dir / "config.json", std::ios::out | std::ios::trunc);
		ofs << cfg_json;
	}

	std::mt19937 rng(777u);
	const uint32_t HD    = H / NH;
	const uint32_t ntaps = static_cast<uint32_t>(tap_ids.size());
	std::vector<RawStTensor> st;
	st.push_back(make_f32_st("fc.weight", {H, ntaps * target_H},
				 test_synth::rvec(rng, static_cast<size_t>(H) * ntaps * target_H, 0.05f)));
	st.push_back(make_f32_st("norm.weight", {H}, std::vector<float>(H, 1.0f)));

	for (uint32_t l = 0u; l < L; l++) {
		const std::string p = (L == 1u) ? "midlayer." : ("layers." + std::to_string(l) + ".");
		const uint32_t in_d = (l == 0u) ? (2u * H) : H;
		st.push_back(make_f32_st(p + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f)));
		if (l == 0u)
			st.push_back(make_f32_st(p + "hidden_norm.weight", {H}, std::vector<float>(H, 1.0f)));
		st.push_back(make_f32_st(p + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f)));
		st.push_back(make_f32_st(p + "self_attn.q_proj.weight", {NH * HD, in_d},
					 test_synth::rvec(rng, static_cast<size_t>(NH) * HD * in_d, 0.05f)));
		st.push_back(make_f32_st(p + "self_attn.k_proj.weight", {NKV * HD, in_d},
					 test_synth::rvec(rng, static_cast<size_t>(NKV) * HD * in_d, 0.05f)));
		st.push_back(make_f32_st(p + "self_attn.v_proj.weight", {NKV * HD, in_d},
					 test_synth::rvec(rng, static_cast<size_t>(NKV) * HD * in_d, 0.05f)));
		st.push_back(make_f32_st(p + "self_attn.o_proj.weight", {H, NH * HD},
					 test_synth::rvec(rng, static_cast<size_t>(H) * NH * HD, 0.05f)));
		st.push_back(make_f32_st(p + "mlp.gate_proj.weight", {I, H},
					 test_synth::rvec(rng, static_cast<size_t>(I) * H, 0.05f)));
		st.push_back(make_f32_st(p + "mlp.up_proj.weight", {I, H},
					 test_synth::rvec(rng, static_cast<size_t>(I) * H, 0.05f)));
		st.push_back(make_f32_st(p + "mlp.down_proj.weight", {H, I},
					 test_synth::rvec(rng, static_cast<size_t>(H) * I, 0.05f)));
	}
	if (include_embed) {
		st.push_back(make_f32_st("embed_tokens.weight", {V, H},
					 test_synth::rvec(rng, static_cast<size_t>(V) * H, 0.05f)));
	}
	if (include_head) {
		st.push_back(make_f32_st("lm_head.weight", {DV, H},
					 test_synth::rvec(rng, static_cast<size_t>(DV) * H, 0.05f)));
	}
	if (DV < V) {
		std::vector<int64_t> d2t(DV);
		std::vector<uint8_t> t2d(V, 0u);
		for (uint32_t i = 0u; i < DV; i++) {
			const uint32_t tid = (2u * i + 1u) % V;
			d2t[i]   = static_cast<int64_t>(tid) - static_cast<int64_t>(i);
			t2d[tid] = 1u;
		}
		st.push_back(make_i64_st("d2t", d2t));
		st.push_back(make_bool_st("t2d", t2d));
	}
	if (!write_safetensors_file(dir / "model.safetensors", st))
		std::abort();
}

void write_dflash2_ckpt(const std::filesystem::path &dir,
			uint32_t target_H,
			uint32_t V,
			const std::string &taps_json)
{
	const uint32_t H = 32u, I = 64u, NH = 2u, NKV = 2u, HD = 16u;
	const std::string cfg_json =
		"{\n"
		"  \"architectures\": [\"DFlash2DraftModel\"],\n"
		"  \"model_type\": \"dflash2\",\n"
		"  \"hidden_size\": " + std::to_string(H) + ",\n"
		"  \"target_hidden_size\": " + std::to_string(target_H) + ",\n"
		"  \"intermediate_size\": " + std::to_string(I) + ",\n"
		"  \"num_hidden_layers\": 1,\n"
		"  \"num_attention_heads\": " + std::to_string(NH) + ",\n"
		"  \"num_key_value_heads\": " + std::to_string(NKV) + ",\n"
		"  \"head_dim\": " + std::to_string(HD) + ",\n"
		"  \"sliding_window\": 16,\n"
		"  \"block_size\": 4,\n"
		"  \"mask_token_id\": 0,\n"
		"  \"rms_norm_eps\": 1e-6,\n"
		"  \"rope_theta\": 10000.0,\n"
		"  \"vocab_size\": " + std::to_string(V) + ",\n"
		"  \"dflash_config\": {\n"
		"    \"target_layer_ids\": " + taps_json + "\n"
		"  }\n"
		"}\n";
	{
		std::ofstream ofs(dir / "config.json", std::ios::out | std::ios::trunc);
		ofs << cfg_json;
	}
	std::mt19937 rng(888u);
	std::vector<RawStTensor> st;
	st.push_back(make_f32_st("fc.weight", {H, 2u * target_H},
				 test_synth::rvec(rng, static_cast<size_t>(H) * 2u * target_H, 0.05f)));
	st.push_back(make_f32_st("hidden_norm.weight", {H}, std::vector<float>(H, 1.0f)));
	st.push_back(make_f32_st("norm.weight", {H}, std::vector<float>(H, 1.0f)));
	st.push_back(make_f32_st("layers.0.input_layernorm.weight", {H}, std::vector<float>(H, 1.0f)));
	st.push_back(make_f32_st("layers.0.post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f)));
	st.push_back(make_f32_st("layers.0.self_attn.q_proj.weight", {NH * HD, H},
				 test_synth::rvec(rng, static_cast<size_t>(NH) * HD * H, 0.05f)));
	st.push_back(make_f32_st("layers.0.self_attn.k_proj.weight", {NKV * HD, H},
				 test_synth::rvec(rng, static_cast<size_t>(NKV) * HD * H, 0.05f)));
	st.push_back(make_f32_st("layers.0.self_attn.v_proj.weight", {NKV * HD, H},
				 test_synth::rvec(rng, static_cast<size_t>(NKV) * HD * H, 0.05f)));
	st.push_back(make_f32_st("layers.0.self_attn.o_proj.weight", {H, NH * HD},
				 test_synth::rvec(rng, static_cast<size_t>(H) * NH * HD, 0.05f)));
	st.push_back(make_f32_st("layers.0.mlp.gate_proj.weight", {I, H},
				 test_synth::rvec(rng, static_cast<size_t>(I) * H, 0.05f)));
	st.push_back(make_f32_st("layers.0.mlp.up_proj.weight", {I, H},
				 test_synth::rvec(rng, static_cast<size_t>(I) * H, 0.05f)));
	st.push_back(make_f32_st("layers.0.mlp.down_proj.weight", {H, I},
				 test_synth::rvec(rng, static_cast<size_t>(H) * I, 0.05f)));
	if (!write_safetensors_file(dir / "model.safetensors", st))
		std::abort();
}

void test_missing_kernels_enotsup(const std::string &code_path)
{
	TempFile tf;
	write_qwen3_test_gguf(tf);
	GgufFile    gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);

	TempDir ckpt("missing_kern");
	write_eagle3_ckpt(ckpt.path, 32u, 32u, 64u, 1u, 2u, 1u, 48u, 16u, {0u, 1u}, true, true);

	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
		CHECK_EQ(be->alloc_state(64u), 0);

		const int allocs_before = g_mock.active_allocs();
		std::string err;

		static constexpr const char *kSyms[] = {
			"eagle3_concat_norm",
			"eagle3_kv_append",
			"eagle3_causal_gqa",
			"eagle3_argmax_d2t",
		};
		SidecarDrafterHost *host = be->sidecar_drafter_host();
		CHECK(host != nullptr);
		if (g_mock.is_cuda) {
			for (const char *sym : kSyms) {
				std::strncpy(g_mock.cst()->fail_get_fn_name, sym, MOCK_CUDA_LAUNCH_NAME_MAX - 1);
				g_mock.cst()->fail_get_fn_err = 500;
				err.clear();
				CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, ckpt.path.string(),
				                    &err),
				         -ENOTSUP);
				CHECK(err.find(sym) != std::string::npos);
				CHECK(!host->has_loaded(SidecarDrafterKind::Eagle3));
				CHECK_EQ(g_mock.active_allocs(), allocs_before);
			}
			g_mock.cst()->fail_get_fn_name[0] = '\0';
			g_mock.cst()->fail_get_fn_err     = 0;
		} else {
			/* dflash2_capture_tap and dflash2_head_norm_rope are already cached during init,
			 * so each attempt resolves the 4 eagle3_* kernels starting at current get_fn_calls. */
			for (int k = 0; k < 4; k++) {
				const int base_idx = g_mock.hst()->get_fn_calls;
				g_mock.hst()->fail_get_fn_index = base_idx + k;
				err.clear();
				CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, ckpt.path.string(),
				                    &err),
				         -ENOTSUP);
				CHECK(err.find(kSyms[k]) != std::string::npos);
				CHECK(!host->has_loaded(SidecarDrafterKind::Eagle3));
				CHECK_EQ(g_mock.active_allocs(), allocs_before);
			}
			g_mock.hst()->fail_get_fn_index = -1;
		}

		/* Now all symbols resolve -> succeeds */
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, ckpt.path.string(), &err), 0);
		CHECK(host->has_loaded(SidecarDrafterKind::Eagle3));
	}
	CHECK_EQ(g_mock.active_allocs(), 0);
	CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
	CHECK_EQ(g_mock.host_malloc_count(), g_mock.host_free_count());
	CHECK_EQ(g_mock.free_while_async_pending(), 0);

	/* Also verify missing dflash2_capture_tap disables EAGLE-3 with -ENOTSUP */
	if (g_mock.is_cuda) {
		g_mock.reset();
		std::strncpy(g_mock.cst()->fail_get_fn_name, "dflash2_capture_tap",
			     MOCK_CUDA_LAUNCH_NAME_MAX - 1);
		g_mock.cst()->fail_get_fn_err = 500;
		{
			auto be = g_mock.create_backend(code_path);
			CHECK(be != nullptr);
			CHECK_EQ(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
			SidecarDrafterHost *host = be->sidecar_drafter_host();
			CHECK(host != nullptr);
			std::string err;
			CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, ckpt.path.string(), &err),
			         -ENOTSUP);
			CHECK_EQ(be->set_hidden_tap_layers({0u}), -ENOTSUP);
		}
		CHECK_EQ(g_mock.active_allocs(), 0);
	}

	/* Missing only DFlash2-only kernel (dflash2_sw_gqa_attn): DFlash2 is disabled, while
	 * dflash2_capture_tap remains intact so EAGLE-3 loads, captures taps, commits, and proposes. */
	{
		int sw_gqa_idx = -1;
		if (!g_mock.is_cuda) {
			g_mock.reset();
			{
				auto probe = g_mock.create_backend(code_path);
				CHECK(probe != nullptr);
				const int total = g_mock.hst()->get_fn_calls;
				for (int k = 0; k < total; k++) {
					if (std::strcmp(g_mock.hip_function_name(k),
					                "dflash2_sw_gqa_attn") == 0) {
						sw_gqa_idx = k;
						break;
					}
				}
			}
			CHECK(sw_gqa_idx >= 0);
		}

		TempDir d2_ckpt("no_d2_attn");
		write_dflash2_ckpt(d2_ckpt.path, 32u, 48u, "[0, 1]");

		g_mock.reset();
		if (g_mock.is_cuda) {
			std::strncpy(g_mock.cst()->fail_get_fn_name, "dflash2_sw_gqa_attn",
			             MOCK_CUDA_LAUNCH_NAME_MAX - 1);
			g_mock.cst()->fail_get_fn_err = 500;
		} else {
			g_mock.hst()->fail_get_fn_index = sw_gqa_idx;
		}
		{
			auto be = g_mock.create_backend(code_path);
			CHECK(be != nullptr);
			CHECK_EQ(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
			CHECK_EQ(be->alloc_state(64u), 0);
			SidecarDrafterHost *host = be->sidecar_drafter_host();
			CHECK(host != nullptr);

			std::string err;
			CHECK_EQ(host->load(SidecarDrafterKind::DFlash2, d2_ckpt.path.string(),
			                    &err),
			         -ENOTSUP);
			CHECK(!host->has_loaded(SidecarDrafterKind::DFlash2));

			CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, ckpt.path.string(), &err),
			         0);
			CHECK(host->has_loaded(SidecarDrafterKind::Eagle3));
			CHECK_EQ(be->set_hidden_tap_layers({0u, 1u}), 0);

			const std::vector<int32_t> prompt = {1, 2, 3, 4};
			g_mock.clear_logs();
			CHECK_EQ(be->embed_tokens(prompt.data(), 4u), 0);
			CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 0u, 4u), 0);
			CHECK_EQ(be->sync(), 0);
			CHECK_EQ(g_mock.count_launches("dflash2_capture_tap"), 2);

			CHECK_EQ(host->commit_taps(prompt.data(), 4u), 0);
			SidecarDraftResult res;
			CHECK_EQ(host->propose(5, 4u, 3u, res, false, &err), 0);
			CHECK_EQ(res.tokens.size(), 3u);
		}
		if (g_mock.is_cuda) {
			g_mock.cst()->fail_get_fn_name[0] = '\0';
			g_mock.cst()->fail_get_fn_err = 0;
		} else {
			g_mock.hst()->fail_get_fn_index = -1;
		}
		CHECK_EQ(g_mock.active_allocs(), 0);
		CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
		CHECK_EQ(g_mock.host_malloc_count(), g_mock.host_free_count());
		CHECK_EQ(g_mock.free_while_async_pending(), 0);
	}
	std::printf("  [PASS] %s missing EAGLE-3 / tap kernels return -ENOTSUP with zero leaks\n",
		    g_mock.is_cuda ? "mock-CUDA" : "mock-HIP");
}

void test_validation_oom_and_mutual_exclusion(const std::string &code_path)
{
	TempFile tf;
	write_qwen3_test_gguf(tf);
	GgufFile    gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);

	TempDir ok_ckpt("ok"), bad_h("bad_h"), bad_layer("bad_layer"), bad_comp_head("bad_comp");
	TempDir d2_ckpt("d2");
	write_eagle3_ckpt(ok_ckpt.path, 32u, 32u, 64u, 1u, 2u, 1u, 48u, 16u, {0u, 1u}, true, true);
	write_eagle3_ckpt(bad_h.path, 32u, 24u, 64u, 1u, 2u, 1u, 48u, 16u, {0u, 1u}, true, true);
	write_eagle3_ckpt(bad_layer.path, 32u, 32u, 64u, 1u, 2u, 1u, 48u, 16u, {0u, 5u}, true, true);
	write_eagle3_ckpt(bad_comp_head.path, 32u, 32u, 64u, 1u, 2u, 1u, 48u, 16u, {0u, 1u}, false, false);
	write_dflash2_ckpt(d2_ckpt.path, 32u, 48u, "[0, 1]");

	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
		CHECK_EQ(be->alloc_state(64u), 0);

		SidecarDrafterHost *host = be->sidecar_drafter_host();
		CHECK(host != nullptr);
		std::string err;
		SidecarDraftResult res;
		CHECK(!host->has_loaded(SidecarDrafterKind::Eagle3));
		CHECK_EQ(host->propose(1, 0u, 2u, res, false, &err), -ENOTSUP);

		const int base_allocs  = g_mock.active_allocs();
		const int base_mallocs = g_mock.malloc_count();
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, bad_h.path.string(), &err),
		         -EINVAL);
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, bad_layer.path.string(), &err),
		         -EINVAL);
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, bad_comp_head.path.string(), &err),
		         -EINVAL);
		CHECK(host->load(SidecarDrafterKind::Eagle3, "/nonexistent/eagle3", &err) != 0);
		CHECK_EQ(g_mock.malloc_count(), base_mallocs);
		CHECK(!host->has_loaded(SidecarDrafterKind::Eagle3));

		if (!g_mock.is_cuda) {
			/* Mid-load OOM rollback across every allocation index */
			int ok_after = -1;
			for (int n = 0; n < 512; n++) {
				g_mock.hst()->fail_malloc_after = n;
				const int rc = host->load(SidecarDrafterKind::Eagle3,
				                          ok_ckpt.path.string(), &err);
				g_mock.hst()->fail_malloc_after = -1;
				if (rc == 0) {
					ok_after = n;
					break;
				}
				CHECK_EQ(rc, -ENOMEM);
				CHECK_EQ(g_mock.active_allocs(), base_allocs);
				CHECK(!host->has_loaded(SidecarDrafterKind::Eagle3));
			}
			CHECK(ok_after > 25);
		} else {
			CHECK_EQ(
				host->load(SidecarDrafterKind::Eagle3, ok_ckpt.path.string(), &err),
				0);
		}
		CHECK(host->has_loaded(SidecarDrafterKind::Eagle3));
		const int with_e3 = g_mock.active_allocs();
		CHECK(with_e3 > base_allocs);

		/* Reload replaces cleanly; mid-reload OOM keeps old drafter */
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, ok_ckpt.path.string(), &err), 0);
		CHECK_EQ(g_mock.active_allocs(), with_e3);
		if (!g_mock.is_cuda) {
			g_mock.hst()->fail_malloc_after = 3;
			CHECK_EQ(
				host->load(SidecarDrafterKind::Eagle3, ok_ckpt.path.string(), &err),
				-ENOMEM);
			g_mock.hst()->fail_malloc_after = -1;
			CHECK_EQ(g_mock.active_allocs(), with_e3);
			CHECK(host->has_loaded(SidecarDrafterKind::Eagle3));
		}

		/* Mutual exclusion with DFlash2 */
		CHECK_EQ(host->load(SidecarDrafterKind::DFlash2, d2_ckpt.path.string(), &err),
		         -EBUSY);
		CHECK(host->has_loaded(SidecarDrafterKind::Eagle3));
		CHECK_EQ(host->block_size(), 0u);

		/* Tap layer validation against loaded EAGLE-3 */
		CHECK_EQ(be->set_hidden_tap_layers({0u, 7u}), -EINVAL);
		CHECK_EQ(be->set_hidden_tap_layers({1u, 1u}), -EINVAL);
		CHECK_EQ(be->set_hidden_tap_layers({0u}), -EINVAL);
		CHECK_EQ(be->set_hidden_tap_layers({}), 0);
		CHECK_EQ(be->set_hidden_tap_layers({0u, 1u}), 0);
	}
	CHECK_EQ(g_mock.active_allocs(), 0);
	CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
	CHECK_EQ(g_mock.free_while_async_pending(), 0);

	/* Also verify DFlash2 loaded first blocks load(Eagle3) with -EBUSY */
	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
		CHECK_EQ(be->alloc_state(64u), 0);
		SidecarDrafterHost *host = be->sidecar_drafter_host();
		CHECK(host != nullptr);
		std::string err;
		CHECK_EQ(host->load(SidecarDrafterKind::DFlash2, d2_ckpt.path.string(), &err), 0);
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, ok_ckpt.path.string(), &err),
		         -EBUSY);
		CHECK(!host->has_loaded(SidecarDrafterKind::Eagle3));
		CHECK_EQ(host->block_size(), 4u);
	}
	CHECK_EQ(g_mock.active_allocs(), 0);
	CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
	CHECK_EQ(g_mock.free_while_async_pending(), 0);

	std::printf("  [PASS] %s validation, OOM rollback, and DFlash2/EAGLE-3 -EBUSY\n",
		    g_mock.is_cuda ? "mock-CUDA" : "mock-HIP");
}

void test_commit_draft_rollback_and_reset(const std::string &code_path)
{
	TempFile tf;
	write_qwen3_test_gguf(tf, 2u, 32u, 64u, 2u, 2u, 16u, 48u, 256u);
	GgufFile    gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);

	TempDir ckpt("chain"), multi_ckpt("multi");
	/* Compressed draft_vocab_size = 16 < 48 with own embed + head */
	write_eagle3_ckpt(ckpt.path, 32u, 32u, 64u, 1u, 2u, 1u, 48u, 16u, {0u, 1u}, true, true, 512u);
	/* 2-layer EAGLE-3 with shared target embed + shared target lm_head (DV == V) */
	write_eagle3_ckpt(multi_ckpt.path, 32u, 32u, 64u, 2u, 2u, 1u, 48u, 48u, {0u, 1u}, false, false, 512u);

	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
		CHECK_EQ(be->alloc_state(256u), 0);
		SidecarDrafterHost *host = be->sidecar_drafter_host();
		CHECK(host != nullptr);
		std::string err;
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, ckpt.path.string(), &err), 0);

		/* 1. Tap capture during slot-0 target forward */
		const std::vector<int32_t> prompt = {1, 2, 3, 4};
		g_mock.clear_logs();
		CHECK_EQ(be->embed_tokens(prompt.data(), 4u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 0u, 4u), 0);
		CHECK_EQ(be->sync(), 0);
		CHECK_EQ(g_mock.count_launches("dflash2_capture_tap"), 2);

		/* Draft before commit fails with -EINVAL (no seed_hidden) */
		SidecarDraftResult res;
		CHECK_EQ(host->propose(5, 4u, 3u, res, false, &err), -EINVAL);

		/* Exceeding staged rows fails */
		CHECK_EQ(host->commit_taps(prompt.data(), 5u), -EINVAL);

		/* Commit 4 accepted tokens at pos=0 -> advances KV by 3, sets seed_hidden */
		g_mock.clear_logs();
		CHECK_EQ(host->commit_taps(prompt.data(), 4u), 0);
		CHECK_EQ(g_mock.count_launches("eagle3_concat_norm"), 1);
		CHECK_EQ(g_mock.count_launches("dflash2_head_norm_rope"), 2);
		CHECK_EQ(g_mock.count_launches("eagle3_kv_append"), 1);
		CHECK_EQ(g_mock.count_launches("eagle3_causal_gqa"), 1);
		if (!g_mock.is_cuda) {
			/* Commit keeps fused taps on device: only 1 H2D for 3 adv tokens and 0 D2H transfers */
			int h2d = 0, d2h = 0;
			for (int i = 0; i < g_mock.hst()->copy_log_count; i++) {
				if (g_mock.hst()->copy_log[i].kind == MOCK_HIP_COPY_H2D)
					h2d++;
				else if (g_mock.hst()->copy_log[i].kind == MOCK_HIP_COPY_D2H)
					d2h++;
			}
			CHECK_EQ(h2d, 1);
			CHECK_EQ(d2h, 0);
		}
		CHECK_EQ(host->commit_taps(prompt.data(), 1u), -EINVAL);

		/* 2. Run 4-step draft chain with SINGLE sync() at the end */
		g_mock.clear_logs();
		const int sync_before = g_mock.event_sync_count();
		CHECK_EQ(host->propose(5, 4u, 4u, res, true, &err), 0);
		CHECK_EQ(g_mock.event_sync_count() - sync_before, 1);
		CHECK_EQ(res.tokens.size(), 4u);
		CHECK_EQ(res.logits.size(), 4u * 48u);
		CHECK_EQ(g_mock.count_launches("eagle3_concat_norm"), 4);
		CHECK_EQ(g_mock.count_launches("eagle3_kv_append"), 4);
		CHECK_EQ(g_mock.count_launches("eagle3_causal_gqa"), 4);
		CHECK_EQ(g_mock.count_launches("eagle3_argmax_d2t"), 4);
		/* Verify unmapped target token IDs in compressed vocab logits are -INFINITY */
		CHECK(std::isinf(res.logits[0]) && res.logits[0] < 0.0f);

		/* 3. Verify temporary draft KV was not committed (subsequent draft chain uses kv_start=3) */
		if (!g_mock.is_cuda) {
			g_mock.clear_logs();
			CHECK_EQ(host->propose(5, 4u, 2u, res, false, &err), 0);
			int kv_starts[2] = {-1, -1};
			int ki           = 0;
			for (int i = 0; i < g_mock.hst()->launch_log_count && ki < 2; i++) {
				const mock_hip_launch_record &r = g_mock.hst()->launch_log[i];
				if (std::strcmp(r.name, "eagle3_kv_append") == 0)
					kv_starts[ki++] = static_cast<int>(r.args[6]);
			}
			CHECK_EQ(ki, 2);
			CHECK_EQ(kv_starts[0], 3);
			CHECK_EQ(kv_starts[1], 4);
			/* Only 1 D2H copy for 2 tokens when out_logits == nullptr */
			int d2h = 0;
			size_t d2h_bytes = 0u;
			for (int i = 0; i < g_mock.hst()->copy_log_count; i++) {
				if (g_mock.hst()->copy_log[i].kind == MOCK_HIP_COPY_D2H) {
					d2h++;
					d2h_bytes += g_mock.hst()->copy_log[i].bytes;
				}
			}
			CHECK_EQ(d2h, 1);
			CHECK_EQ(d2h_bytes, 2u * sizeof(int32_t));
		}

		/* 4. Rollback beyond kv_len (3) fails with -ERANGE; partial rollback invalidates stale seed_hidden
		 * without wiping retained KV slot 0 when draft_chain rejects for missing seed_hidden. */
		CHECK_EQ(host->rollback_kv(4u, &err), -ERANGE);
		CHECK_EQ(host->rollback_kv(1u, &err), 0);
		CHECK_EQ(host->propose(5, 4u, 1u, res, false, &err), -EINVAL);

		/* Resuming commit at rewound pos=1 retains KV slot 0 (kv_start=1, no wipe). */
		const std::vector<int32_t> tail = {2, 3, 4};
		CHECK_EQ(be->embed_tokens(tail.data(), 3u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 1u, 3u), 0);
		g_mock.clear_logs();
		CHECK_EQ(host->commit_taps(tail.data(), 3u), 0);
		CHECK_EQ(g_mock.count_launches("eagle3_kv_append"), 1);
		if (!g_mock.is_cuda) {
			int commit_kv_rows  = -1;
			int commit_kv_start = -1;
			for (int i = 0; i < g_mock.hst()->launch_log_count; i++) {
				const mock_hip_launch_record &r = g_mock.hst()->launch_log[i];
				if (std::strcmp(r.name, "eagle3_kv_append") == 0) {
					commit_kv_rows  = static_cast<int>(r.args[4]);
					commit_kv_start = static_cast<int>(r.args[6]);
					break;
				}
			}
			CHECK_EQ(commit_kv_rows, 2);
			CHECK_EQ(commit_kv_start, 1);
		}
		g_mock.clear_logs();
		CHECK_EQ(host->propose(5, 4u, 2u, res, false, &err), 0);
		if (!g_mock.is_cuda) {
			int kv_starts[2] = {-1, -1};
			int ki           = 0;
			for (int i = 0; i < g_mock.hst()->launch_log_count && ki < 2; i++) {
				const mock_hip_launch_record &r = g_mock.hst()->launch_log[i];
				if (std::strcmp(r.name, "eagle3_kv_append") == 0)
					kv_starts[ki++] = static_cast<int>(r.args[6]);
			}
			CHECK_EQ(ki, 2);
			CHECK_EQ(kv_starts[0], 3);
			CHECK_EQ(kv_starts[1], 4);
		}

		/* Discontinuous commit at pos=10 sets origin=10; partial rollback(1) rewinds next_pos=11
		 * so resumed commit at pos=11 preserves KV slot 0 (kv_start=1). */
		CHECK_EQ(be->embed_tokens(prompt.data(), 4u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 10u, 4u), 0);
		CHECK_EQ(host->commit_taps(prompt.data(), 4u), 0);
		CHECK_EQ(host->rollback_kv(1u, &err), 0);
		CHECK_EQ(be->embed_tokens(tail.data(), 3u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 11u, 3u), 0);
		g_mock.clear_logs();
		CHECK_EQ(host->commit_taps(tail.data(), 3u), 0);
		if (!g_mock.is_cuda) {
			int commit_kv_start = -1;
			for (int i = 0; i < g_mock.hst()->launch_log_count; i++) {
				const mock_hip_launch_record &r = g_mock.hst()->launch_log[i];
				if (std::strcmp(r.name, "eagle3_kv_append") == 0) {
					commit_kv_start = static_cast<int>(r.args[6]);
					break;
				}
			}
			CHECK_EQ(commit_kv_start, 1);
		}
		CHECK_EQ(host->propose(5, 14u, 2u, res, false, &err), 0);

		/* Rollback to 0 clears seed_hidden and resets continuity */
		CHECK_EQ(host->rollback_kv(0u, &err), 0);
		CHECK_EQ(host->propose(5, 0u, 1u, res, false, &err), -EINVAL);

		/* 5. Commit 130 tokens (> kEagle3IngestChunk=128) tests chunking + KV growth */
		std::vector<int32_t> long_prompt(130u, 2);
		CHECK_EQ(be->embed_tokens(long_prompt.data(), 130u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 0u, 130u), 0);
		CHECK_EQ(host->commit_taps(long_prompt.data(), 130u), 0);
		CHECK_EQ(host->propose(5, 130u, 2u, res, false, &err), 0);
		CHECK_EQ(res.tokens.size(), 2u);

		/* 6. Reset keeps drafter loaded but clears state */
		CHECK_EQ(host->reset_state(), 0);
		CHECK(host->has_loaded(SidecarDrafterKind::Eagle3));
		CHECK_EQ(host->propose(5, 0u, 1u, res, false, &err), -EINVAL);

		/* 7. Reload 2-layer EAGLE-3 with shared target embed + shared lm_head */
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, multi_ckpt.path.string(), &err), 0);
		CHECK(host->has_loaded(SidecarDrafterKind::Eagle3));
		CHECK_EQ(be->embed_tokens(prompt.data(), 4u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 0u, 4u), 0);
		CHECK_EQ(host->commit_taps(prompt.data(), 4u), 0);
		g_mock.clear_logs();
		CHECK_EQ(host->propose(5, 4u, 2u, res, true, &err), 0);
		CHECK_EQ(res.tokens.size(), 2u);
		CHECK_EQ(res.logits.size(), 2u * 48u);
		/* Layer 0 uses eagle3_concat_norm; layer 1 uses rmsnorm; 2 layers => 4 kv_append/causal_gqa */
		CHECK_EQ(g_mock.count_launches("eagle3_concat_norm"), 2);
		CHECK_EQ(g_mock.count_launches("eagle3_kv_append"), 4);
		CHECK_EQ(g_mock.count_launches("eagle3_causal_gqa"), 4);
		CHECK_EQ(g_mock.count_launches("eagle3_argmax_d2t"), 2);
	}
	CHECK_EQ(g_mock.active_allocs(), 0);
	CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
	CHECK_EQ(g_mock.host_malloc_count(), g_mock.host_free_count());
	CHECK_EQ(g_mock.free_while_async_pending(), 0);

	std::printf("  [PASS] %s commit/draft/rollback/reset, single-sync chain, chunked commit & 2-layer shared tables\n",
		    g_mock.is_cuda ? "mock-CUDA" : "mock-HIP");
}

void test_commit_strong_error_safety(const std::string &code_path)
{
	TempFile tf;
	write_qwen3_test_gguf(tf, 2u, 32u, 64u, 2u, 2u, 16u, 48u, 512u);
	GgufFile    gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);

	TempDir small_ckpt("err_small"), cap_ckpt("err_cap");
	write_eagle3_ckpt(small_ckpt.path, 32u, 32u, 64u, 1u, 2u, 1u, 48u, 16u, {0u, 1u}, true, true, 8u);
	write_eagle3_ckpt(cap_ckpt.path, 32u, 32u, 64u, 1u, 2u, 1u, 48u, 16u, {0u, 1u}, true, true, 512u);

	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
		CHECK_EQ(be->alloc_state(512u), 0);
		SidecarDrafterHost *host = be->sidecar_drafter_host();
		CHECK(host != nullptr);
		std::string err;
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, small_ckpt.path.string(), &err), 0);

		const std::vector<int32_t> prompt = {1, 2, 3, 4};
		CHECK_EQ(be->embed_tokens(prompt.data(), 4u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 0u, 4u), 0);
		CHECK_EQ(host->commit_taps(prompt.data(), 4u), 0);

		auto verify_prior_state_intact = [&]() {
			SidecarDraftResult res;
			g_mock.clear_logs();
			CHECK_EQ(host->propose(5, 4u, 2u, res, false, &err), 0);
			CHECK_EQ(res.tokens.size(), 2u);
			if (!g_mock.is_cuda) {
				int kv_starts[2] = {-1, -1};
				int ki           = 0;
				for (int i = 0; i < g_mock.hst()->launch_log_count && ki < 2; i++) {
					const mock_hip_launch_record &r = g_mock.hst()->launch_log[i];
					if (std::strcmp(r.name, "eagle3_kv_append") == 0)
						kv_starts[ki++] = static_cast<int>(r.args[6]);
				}
				CHECK_EQ(ki, 2);
				CHECK_EQ(kv_starts[0], 3);
				CHECK_EQ(kv_starts[1], 4);
			}
		};

		/* 1. Token ID validation failure on discontinuous commit preserves prior state */
		const std::vector<int32_t> bad_toks = {48, 2};
		CHECK_EQ(be->embed_tokens(prompt.data(), 2u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 10u, 2u), 0);
		CHECK_EQ(host->commit_taps(bad_toks.data(), 2u), -EINVAL);
		verify_prior_state_intact();

		/* 2. max_position_embeddings (-ERANGE) on discontinuous commit preserves prior state */
		const std::vector<int32_t> too_many(10u, 2);
		CHECK_EQ(be->embed_tokens(too_many.data(), 10u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 20u, 10u), 0);
		CHECK_EQ(host->commit_taps(too_many.data(), 10u), -ERANGE);
		verify_prior_state_intact();

	}

	if (!g_mock.is_cuda) {
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
		SidecarDrafterHost *host = be->sidecar_drafter_host();
		CHECK(host != nullptr);
		std::string err;
		/* Load drafter before alloc_state(512u) so initial kv_cap is 256u while target supports 512 */
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, cap_ckpt.path.string(), &err), 0);
		CHECK_EQ(be->alloc_state(512u), 0);

		const std::vector<int32_t> prompt = {1, 2, 3, 4};
		CHECK_EQ(be->embed_tokens(prompt.data(), 4u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 0u, 4u), 0);
		g_mock.clear_logs();
		CHECK_EQ(host->commit_taps(prompt.data(), 4u), 0);
		int kv_append_idx = -1;
		for (int i = 0; i < g_mock.hst()->launch_log_count; i++) {
			if (std::strcmp(g_mock.hst()->launch_log[i].name, "eagle3_kv_append") == 0) {
				kv_append_idx = i;
				break;
			}
		}
		CHECK(kv_append_idx >= 0);

		auto verify_prior_state_intact = [&]() {
			SidecarDraftResult res;
			g_mock.clear_logs();
			CHECK_EQ(host->propose(5, 4u, 2u, res, false, &err), 0);
			CHECK_EQ(res.tokens.size(), 2u);
			int kv_starts[2] = {-1, -1};
			int ki           = 0;
			for (int i = 0; i < g_mock.hst()->launch_log_count && ki < 2; i++) {
				const mock_hip_launch_record &r = g_mock.hst()->launch_log[i];
				if (std::strcmp(r.name, "eagle3_kv_append") == 0)
					kv_starts[ki++] = static_cast<int>(r.args[6]);
			}
			CHECK_EQ(ki, 2);
			CHECK_EQ(kv_starts[0], 3);
			CHECK_EQ(kv_starts[1], 4);
		};

		/* 3. ensure_eagle3_kv_cap (-ENOMEM) on discontinuous commit preserves prior state */
		const std::vector<int32_t> grow_toks(260u, 2);
		CHECK_EQ(be->embed_tokens(grow_toks.data(), 260u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 10u, 260u), 0);
		g_mock.hst()->fail_malloc_after = 0;
		CHECK_EQ(host->commit_taps(grow_toks.data(), 260u), -ENOMEM);
		g_mock.hst()->fail_malloc_after = -1;
		verify_prior_state_intact();

		/* 4. Mid-stream launch failure BEFORE eagle3_kv_append preserves prior state */
		CHECK_EQ(be->embed_tokens(prompt.data(), 2u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 10u, 2u), 0);
		g_mock.hst()->fail_launch_after = 0;
		CHECK(host->commit_taps(prompt.data(), 2u) != 0);
		g_mock.hst()->fail_launch_after = -1;
		verify_prior_state_intact();

		/* 5. Mid-stream launch failure AFTER eagle3_kv_append on discontinuous commit resets EAGLE-3 state */
		CHECK_EQ(be->embed_tokens(prompt.data(), 2u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 10u, 2u), 0);
		g_mock.clear_logs();
		g_mock.hst()->fail_launch_after = kv_append_idx + 1;
		CHECK(host->commit_taps(prompt.data(), 2u) != 0);
		g_mock.hst()->fail_launch_after = -1;
		CHECK(g_mock.count_launches("eagle3_kv_append") >= 1);

		/* Prior KV was overwritten, so drafter is unseeded and must reject propose */
		{
			SidecarDraftResult res;
			CHECK_EQ(host->propose(5, 4u, 2u, res, false, &err), -EINVAL);
			CHECK_EQ(host->propose(5, 1u, 2u, res, false, &err), -EINVAL);
		}

		/* A fresh commit at pos = 0 starts from kv_start = 0 */
		CHECK_EQ(be->embed_tokens(prompt.data(), 4u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 0u, 4u), 0);
		g_mock.clear_logs();
		CHECK_EQ(host->commit_taps(prompt.data(), 4u), 0);
		int fresh_kv_start = -1;
		for (int i = 0; i < g_mock.hst()->launch_log_count; i++) {
			const mock_hip_launch_record &r = g_mock.hst()->launch_log[i];
			if (std::strcmp(r.name, "eagle3_kv_append") == 0) {
				fresh_kv_start = static_cast<int>(r.args[6]);
				break;
			}
		}
		CHECK_EQ(fresh_kv_start, 0);
		verify_prior_state_intact();
	}
	CHECK_EQ(g_mock.active_allocs(), 0);
	CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
	CHECK_EQ(g_mock.host_malloc_count(), g_mock.host_free_count());
	CHECK_EQ(g_mock.free_while_async_pending(), 0);

	std::printf("  [PASS] %s commit_eagle3_taps strong error safety on pre-launch and mid-stream failures\n",
		    g_mock.is_cuda ? "mock-CUDA" : "mock-HIP");
}

void test_head_screen_2b_own_head(const std::string &code_path)
{
	/* H = 128 satisfies kHeadScreenGroupSize (128), enabling head_screen_draft_2b when HeadScreenMode::On */
	TempFile tf;
	write_qwen3_test_gguf(tf, 2u, 128u, 256u, 4u, 2u, 32u, 64u, 64u);
	GgufFile    gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);

	TempDir ckpt("hs2b");
	write_eagle3_ckpt(ckpt.path, 128u, 128u, 256u, 1u, 4u, 2u, 64u, 32u, {0u, 1u}, true, true, 128u);

	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
		CHECK_EQ(be->alloc_state(64u), 0);
		be->set_head_screen_mode(HeadScreenMode::On);

		SidecarDrafterHost *host = be->sidecar_drafter_host();
		CHECK(host != nullptr);
		std::string err;
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, ckpt.path.string(), &err), 0);

		const std::vector<int32_t> prompt = {1, 2};
		CHECK_EQ(be->embed_tokens(prompt.data(), 2u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 0u, 2u), 0);
		CHECK_EQ(host->commit_taps(prompt.data(), 2u), 0);

		g_mock.clear_logs();
		SidecarDraftResult res;
		CHECK_EQ(host->propose(3, 2u, 3u, res, false, &err), 0);
		CHECK_EQ(res.tokens.size(), 3u);
		CHECK_EQ(g_mock.count_launches("head_screen_draft_2b"), 3);
	}
	CHECK_EQ(g_mock.active_allocs(), 0);
	CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
	CHECK_EQ(g_mock.free_while_async_pending(), 0);

	std::printf("  [PASS] %s own lm_head uses head_screen_draft_2b when applicable\n",
		    g_mock.is_cuda ? "mock-CUDA" : "mock-HIP");
}

void test_shared_head_lora_and_tap_invalidation(const std::string &code_path)
{
	TempFile tf;
	write_qwen3_test_gguf(tf, 2u, 32u, 64u, 2u, 2u, 16u, 48u, 256u);
	GgufFile gguf;
	ModelConfig cfg;
	CHECK_EQ(gguf.open(tf.path), 0);
	CHECK_EQ(gguf.parse_model_config(cfg), 0);

	TempDir own_ckpt("e3_own_head"), shared_ckpt("e3_shared_head");
	write_eagle3_ckpt(own_ckpt.path, 32u, 32u, 64u, 1u, 2u, 1u, 48u, 48u, {0u, 1u}, true, true,
	                  256u);
	write_eagle3_ckpt(shared_ckpt.path, 32u, 32u, 64u, 1u, 2u, 1u, 48u, 48u, {0u, 1u}, false,
	                  false, 256u);

	g_mock.reset();
	{
		auto be = g_mock.create_backend(code_path);
		CHECK(be != nullptr);
		CHECK_EQ(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true), 0);
		CHECK_EQ(be->alloc_state(256u), 0);
		be->set_head_screen_mode(HeadScreenMode::Off);

		LoraAdapter ad;
		ad.name = "e3_head_lora";
		{
			LoraTensor lt;
			lt.key = LoraSlotKey{-1, LoraTarget::LmHead};
			lt.canonical_name = "output.weight";
			lt.in_dim = 32u;
			lt.out_dim = 48u;
			lt.rank = 4u;
			lt.base_scale = 1.0f;
			lt.a_f16.assign(4u * 32u, 0x3C00u);
			lt.b_f16.assign(48u * 4u, 0x3800u);
			ad.tensors.push_back(std::move(lt));
		}
		std::string err;
		CHECK(be->lora_capability() != nullptr);
		CHECK_EQ(be->lora_capability()->load_lora_adapter(1u, ad, &err), 0);
		const ActiveLoraBinding bind{1u, 1.0f};
		CHECK_EQ(be->lora_capability()->set_active_loras(&bind, 1u), 0);

		SidecarDrafterHost *host = be->sidecar_drafter_host();
		CHECK(host != nullptr);
		const std::vector<int32_t> prompt = {1, 2, 3, 4};

		/* 1. Owned drafter lm_head does NOT apply target LmHead LoRA. */
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, own_ckpt.path.string(), &err), 0);
		CHECK_EQ(be->embed_tokens(prompt.data(), 4u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 0u, 4u), 0);
		CHECK_EQ(host->commit_taps(prompt.data(), 4u), 0);
		g_mock.clear_logs();
		SidecarDraftResult res;
		CHECK_EQ(host->propose(5, 4u, 3u, res, false, &err), 0);
		CHECK_EQ(res.tokens.size(), 3u);
		CHECK_EQ(g_mock.count_launches("lora_project_a_f16"), 0);
		CHECK_EQ(g_mock.count_launches("lora_project_b_add_f16"), 0);

		/* 2. Borrowed target lm_head applies active target LmHead LoRA on each draft step. */
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, shared_ckpt.path.string(), &err),
		         0);
		CHECK_EQ(be->embed_tokens(prompt.data(), 4u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 0u, 4u), 0);
		CHECK_EQ(host->commit_taps(prompt.data(), 4u), 0);
		g_mock.clear_logs();
		CHECK_EQ(host->propose(5, 4u, 3u, res, false, &err), 0);
		CHECK_EQ(res.tokens.size(), 3u);
		CHECK_EQ(g_mock.count_launches("lora_project_a_f16"), 3);
		CHECK_EQ(g_mock.count_launches("lora_project_b_add_f16"), 3);

		/* 3. Tap invalidation on early-return forward, failed load, and rejected commit. */
		CHECK_EQ(be->embed_tokens(prompt.data(), 4u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 0u, 4u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 0u, 0u, 0u, 1u), 0);
		CHECK_EQ(host->commit_taps(prompt.data(), 1u), -EINVAL);

		CHECK_EQ(be->embed_tokens(prompt.data(), 4u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 0u, 4u), 0);
		CHECK_EQ(be->run_layer_range_batched(0u, 2u, nullptr, 0u), 0);
		CHECK_EQ(host->commit_taps(prompt.data(), 1u), -EINVAL);

		CHECK_EQ(be->embed_tokens(prompt.data(), 4u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 0u, 4u), 0);
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, "/nonexistent/eagle3", &err),
		         -ENOENT);
		CHECK_EQ(host->commit_taps(prompt.data(), 1u), -EINVAL);

		const std::vector<int32_t> bad_toks = {48, 2};
		CHECK_EQ(be->embed_tokens(prompt.data(), 2u), 0);
		CHECK_EQ(be->run_layer_range_slot(0u, 2u, 0u, 4u, 2u), 0);
		CHECK_EQ(host->commit_taps(bad_toks.data(), 2u), -EINVAL);
		/* Rejected commit with n_accepted <= tap_stage_rows consumed staged taps. */
		CHECK_EQ(host->commit_taps(prompt.data(), 2u), -EINVAL);

		CHECK_EQ(be->lora_capability()->set_active_loras(nullptr, 0u), 0);
		be->lora_capability()->unload_lora_adapter(1u);
	}
	CHECK_EQ(g_mock.active_allocs(), 0);
	CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
	CHECK_EQ(g_mock.free_while_async_pending(), 0);

	std::printf("  [PASS] %s shared output-head LoRA & tap-stage invalidation\n",
	            g_mock.is_cuda ? "mock-CUDA" : "mock-HIP");
}

void test_standalone_factory_host(const std::string &code_path)
{
	TempDir d2_ckpt("standalone_d2"), e3_ckpt("standalone_e3");
	write_dflash2_ckpt(d2_ckpt.path, 32u, 48u, "[0, 1]");
	write_eagle3_ckpt(e3_ckpt.path, 32u, 32u, 64u, 1u, 2u, 1u, 48u, 16u, {0u, 1u}, true, true,
	                  64u);

	struct StandaloneCtx {
		ModelConfig cfg{};
		HipWeight embed{};
		HipWeight head{};
		void *tap_stage = nullptr;
		uint32_t tap_rows = 0u;
		uint32_t tap_pos = 0u;
	};

	auto setup_ctx = [&](HipRuntime &rt, StandaloneCtx &ctx) {
		ctx.cfg.n_layers = 2u;
		ctx.cfg.d_model = 32u;
		ctx.cfg.vocab_size = 48u;
		auto make_dense_f16 = [&](HipWeight &w, uint32_t K, uint32_t R) {
			const size_t bytes = static_cast<size_t>(R) * K * sizeof(uint16_t);
			void *dev = nullptr;
			CHECK_EQ(rt.malloc_device(&dev, bytes), 0);
			std::vector<uint16_t> zeros(static_cast<size_t>(R) * K, 0x3C00u);
			CHECK_EQ(rt.copy_h2d_chunked(dev, zeros.data(), bytes), 0);
			w.type = GgmlType::F16;
			w.n_planes = 1u;
			w.K = K;
			w.R = R;
			w.plane_dtypes[0] = PlaneDtype::RawBlock;
			w.plane_layouts[0] = PlaneLayout::RowMajor;
			w.row_bytes[0] = static_cast<uint32_t>(K * sizeof(uint16_t));
			w.plane_bytes[0] = bytes;
			w.bufs[0] = dev;
		};
		make_dense_f16(ctx.embed, 32u, 48u);
		make_dense_f16(ctx.head, 32u, 48u);
		const size_t tap_bytes = 4u * 2u * 32u * sizeof(float);
		CHECK_EQ(rt.malloc_device(&ctx.tap_stage, tap_bytes), 0);
		std::vector<float> tap_zeros(4u * 2u * 32u, 0.0f);
		CHECK_EQ(rt.copy_h2d_chunked(ctx.tap_stage, tap_zeros.data(), tap_bytes), 0);
	};

	auto make_bridge = [](StandaloneCtx &ctx) {
		HipSidecarTargetBridge b{};
		b.ctx = &ctx;
		b.snapshot_bridge =
			[](void *c, SidecarTargetBridge &out_bridge,
		           HipSidecarCoreKernels &out_kernels, void *&out_dummy_buf,
		           MatmulPath &out_matmul_path, uint32_t &out_fast_prefill_min_tokens,
		           HeadScreenMode &out_head_screen_mode, bool &out_tap_capture_ready) {
				const auto *sc = static_cast<const StandaloneCtx *>(c);
				out_bridge = SidecarTargetBridge{};
				out_bridge.target_cfg = &sc->cfg;
				out_bridge.layer_start = 0u;
				out_bridge.layer_end = 2u;
				out_bridge.max_seq_len = 64u;
				out_bridge.has_trunk_layers = true;
				out_bridge.embed_tokens_weight = &sc->embed;
				out_bridge.lm_head_weight = &sc->head;
				out_bridge.tap_stage_view = sc->tap_stage;
				out_bridge.tap_stage_rows = sc->tap_rows;
				out_bridge.tap_stage_pos = sc->tap_pos;
				out_kernels = HipSidecarCoreKernels{};
				out_dummy_buf = nullptr;
				out_matmul_path = MatmulPath::Scalar;
				out_fast_prefill_min_tokens = 0u;
				out_head_screen_mode = HeadScreenMode::Off;
				out_tap_capture_ready = false;
			};
		b.clear_tap_stage_rows = [](void *c) {
			static_cast<StandaloneCtx *>(c)->tap_rows = 0u;
		};
		return b;
	};

	auto load_qreg = [&](HipRuntime &rt, HipQuantRegistry &qreg) -> int {
		HipQuantDeviceOps dev_ops{};
		dev_ops.ctx = &rt;
		dev_ops.alloc_dev = [](void *c, size_t nbytes, void *&out_dev) -> int {
			return static_cast<HipRuntime *>(c)->malloc_device(&out_dev, nbytes);
		};
		dev_ops.free_dev = [](void *c, void *dev_ptr) {
			static_cast<HipRuntime *>(c)->free_device(dev_ptr);
		};
		dev_ops.alloc_upload = [](void *c, const void *src, size_t nbytes,
		                          void *&out_dev) -> int {
			auto *r = static_cast<HipRuntime *>(c);
			void *p = nullptr;
			int rc = r->malloc_device(&p, nbytes);
			if (rc != 0)
				return rc;
			rc = r->copy_h2d_chunked(p, src, nbytes);
			if (rc != 0) {
				r->free_device(p);
				return rc;
			}
			out_dev = p;
			return 0;
		};
		dev_ops.get_optional_fn = [](void *c, const char *name, hipFunction_t &out) -> int {
			auto *r = static_cast<HipRuntime *>(c);
			if (r->get_function(name, &out) == 0 && out)
				return 0;
			out = nullptr;
			return (r->flavor() == GpuRuntimeFlavor::Cuda) ? -ENOTSUP : -EINVAL;
		};
		auto get_fn = [](void *c, const char *name, hipFunction_t &out) -> int {
			return static_cast<HipRuntime *>(c)->get_function(name, &out);
		};
		return qreg.load_functions(&rt, get_fn, &dev_ops);
	};

	/* 1. Missing kernel rejection on standalone make_hip_sidecar_drafter_host(). */
	g_mock.reset();
	{
		HipRuntimeConfig rcfg{};
		rcfg.flavor = g_mock.is_cuda ? GpuRuntimeFlavor::Cuda : GpuRuntimeFlavor::Hip;
		rcfg.lib_path = g_mock.path;
		rcfg.module_path = code_path;
		rcfg.require_memset = true;
		rcfg.require_host_alloc = !g_mock.is_cuda;
		rcfg.load_module = true;

		HipRuntime rt;
		std::string err;
		CHECK_EQ(rt.init(rcfg, &err), 0);
		HipQuantRegistry qreg;
		CHECK_EQ(load_qreg(rt, qreg), 0);
		StandaloneCtx ctx;
		setup_ctx(rt, ctx);
		auto host = make_hip_sidecar_drafter_host(rt, qreg, make_bridge(ctx));
		CHECK(host != nullptr);

		/* Omit dflash2_sw_gqa_attn -> load(DFlash2) returns -ENOTSUP with zero leaks. */
		const int allocs_before = g_mock.active_allocs();
		if (g_mock.is_cuda) {
			std::strncpy(g_mock.cst()->fail_get_fn_name, "dflash2_sw_gqa_attn",
			             MOCK_CUDA_LAUNCH_NAME_MAX - 1);
			g_mock.cst()->fail_get_fn_err = 500;
		} else {
			/* core(3 + 1 opt) + tap(1) + d2(3 prior: rope, ring, conv) = index + 8 */
			g_mock.hst()->fail_get_fn_index = g_mock.hst()->get_fn_calls + 8;
		}
		err.clear();
		CHECK_EQ(host->load(SidecarDrafterKind::DFlash2, d2_ckpt.path.string(), &err),
		         -ENOTSUP);
		CHECK(err.find("dflash2_sw_gqa_attn") != std::string::npos);
		CHECK(!host->has_loaded(SidecarDrafterKind::DFlash2));
		CHECK_EQ(g_mock.active_allocs(), allocs_before);

		/* Omit eagle3_causal_gqa -> load(Eagle3) returns -ENOTSUP with zero leaks. */
		if (g_mock.is_cuda) {
			std::strncpy(g_mock.cst()->fail_get_fn_name, "eagle3_causal_gqa",
			             MOCK_CUDA_LAUNCH_NAME_MAX - 1);
			g_mock.cst()->fail_get_fn_err = 500;
		} else {
			/* core, tap & shared rope cached, 2 prior eagle3 kernels = index + 2 */
			g_mock.hst()->fail_get_fn_index = g_mock.hst()->get_fn_calls + 2;
		}
		err.clear();
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, e3_ckpt.path.string(), &err),
		         -ENOTSUP);
		CHECK(err.find("eagle3_causal_gqa") != std::string::npos);
		CHECK(!host->has_loaded(SidecarDrafterKind::Eagle3));
		CHECK_EQ(g_mock.active_allocs(), allocs_before);

		if (g_mock.is_cuda) {
			g_mock.cst()->fail_get_fn_name[0] = '\0';
			g_mock.cst()->fail_get_fn_err = 0;
		} else {
			g_mock.hst()->fail_get_fn_index = -1;
		}

		/* Earlier failed DFlash2 load must not clobber shared dflash2_head_norm_rope or tap kernel. */
		CHECK_EQ(host->load(SidecarDrafterKind::Eagle3, e3_ckpt.path.string(), &err), 0);
		CHECK(host->has_loaded(SidecarDrafterKind::Eagle3));
		ctx.tap_rows = 2u;
		ctx.tap_pos = 0u;
		const int32_t toks_ok[2] = {1, 2};
		CHECK_EQ(host->commit_taps(toks_ok, 2u), 0);
		SidecarDraftResult ok_res;
		CHECK_EQ(host->propose(3, 2u, 2u, ok_res, false, &err), 0);
		CHECK_EQ(ok_res.tokens.size(), 2u);

		host.reset();
		rt.free_device(ctx.embed.bufs[0]);
		rt.free_device(ctx.head.bufs[0]);
		rt.free_device(ctx.tap_stage);
		qreg.reset();
		rt.shutdown();
	}
	CHECK_EQ(g_mock.active_allocs(), 0);
	CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
	CHECK_EQ(g_mock.free_while_async_pending(), 0);

	/* 2. Fresh standalone host resolves & runs DFlash2 and EAGLE-3 directly. */
	g_mock.reset();
	{
		HipRuntimeConfig rcfg{};
		rcfg.flavor = g_mock.is_cuda ? GpuRuntimeFlavor::Cuda : GpuRuntimeFlavor::Hip;
		rcfg.lib_path = g_mock.path;
		rcfg.module_path = code_path;
		rcfg.require_memset = true;
		rcfg.require_host_alloc = !g_mock.is_cuda;
		rcfg.load_module = true;

		HipRuntime rt;
		std::string err;
		CHECK_EQ(rt.init(rcfg, &err), 0);
		HipQuantRegistry qreg;
		CHECK_EQ(load_qreg(rt, qreg), 0);
		StandaloneCtx ctx;
		setup_ctx(rt, ctx);
		auto host = make_hip_sidecar_drafter_host(rt, qreg, make_bridge(ctx));
		CHECK(host != nullptr);

		/* Load and run DFlash2 without HipBackend. */
		CHECK_EQ(host->load(SidecarDrafterKind::DFlash2, d2_ckpt.path.string(), &err), 0);
		CHECK(host->has_loaded(SidecarDrafterKind::DFlash2));
		ctx.tap_rows = 2u;
		ctx.tap_pos = 0u;
		CHECK_EQ(host->commit_taps(nullptr, 2u), 0);
		CHECK_EQ(ctx.tap_rows, 0u);
		SidecarDraftResult res;
		CHECK_EQ(host->propose(1, 2u, 3u, res, false, &err), 0);
		CHECK_EQ(res.tokens.size(), 3u);

		/* Replace with EAGLE-3 on a fresh standalone host (no prior DFlash2 resolution). */
		auto e3_host = make_hip_sidecar_drafter_host(rt, qreg, make_bridge(ctx));
		CHECK(e3_host != nullptr);
		CHECK_EQ(e3_host->load(SidecarDrafterKind::Eagle3, e3_ckpt.path.string(), &err), 0);
		CHECK(e3_host->has_loaded(SidecarDrafterKind::Eagle3));
		ctx.tap_rows = 2u;
		ctx.tap_pos = 0u;
		const int32_t toks[2] = {1, 2};
		CHECK_EQ(e3_host->commit_taps(toks, 2u), 0);
		CHECK_EQ(ctx.tap_rows, 0u);
		CHECK_EQ(e3_host->propose(3, 2u, 2u, res, false, &err), 0);
		CHECK_EQ(res.tokens.size(), 2u);

		/* Attempted DFlash2 load (including with missing DFlash2-only symbol) while EAGLE-3 is
		 * loaded must fail with -EBUSY before probing kernels and leave EAGLE-3 proposing cleanly. */
		const int fn_calls_before = g_mock.is_cuda ? 0 : g_mock.hst()->get_fn_calls;
		if (g_mock.is_cuda) {
			std::strncpy(g_mock.cst()->fail_get_fn_name, "dflash2_sw_gqa_attn",
			             MOCK_CUDA_LAUNCH_NAME_MAX - 1);
			g_mock.cst()->fail_get_fn_err = 500;
		} else {
			g_mock.hst()->fail_get_fn_index = fn_calls_before;
		}
		err.clear();
		CHECK_EQ(e3_host->load(SidecarDrafterKind::DFlash2, d2_ckpt.path.string(), &err),
		         -EBUSY);
		CHECK(e3_host->has_loaded(SidecarDrafterKind::Eagle3));
		CHECK(!e3_host->has_loaded(SidecarDrafterKind::DFlash2));
		if (g_mock.is_cuda) {
			g_mock.cst()->fail_get_fn_name[0] = '\0';
			g_mock.cst()->fail_get_fn_err = 0;
		} else {
			CHECK_EQ(g_mock.hst()->get_fn_calls, fn_calls_before);
			g_mock.hst()->fail_get_fn_index = -1;
		}
		CHECK_EQ(e3_host->propose(3, 2u, 2u, res, false, &err), 0);
		CHECK_EQ(res.tokens.size(), 2u);

		e3_host.reset();
		host.reset();
		rt.free_device(ctx.embed.bufs[0]);
		rt.free_device(ctx.head.bufs[0]);
		rt.free_device(ctx.tap_stage);
		qreg.reset();
		rt.shutdown();
	}
	CHECK_EQ(g_mock.active_allocs(), 0);
	CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
	CHECK_EQ(g_mock.free_while_async_pending(), 0);

	/* 3. ensure_dummy_buf() sync failure drains the pending memset before freeing. */
	if (!g_mock.is_cuda) {
		g_mock.reset();
		{
			HipRuntimeConfig rcfg{};
			rcfg.flavor = GpuRuntimeFlavor::Hip;
			rcfg.lib_path = g_mock.path;
			rcfg.module_path = code_path;
			rcfg.require_memset = true;
			rcfg.require_host_alloc = true;
			rcfg.load_module = true;

			HipRuntime rt;
			std::string err;
			CHECK_EQ(rt.init(rcfg, &err), 0);
			HipQuantRegistry qreg;
			CHECK_EQ(load_qreg(rt, qreg), 0);
			StandaloneCtx ctx;
			setup_ctx(rt, ctx);
			auto host = make_hip_sidecar_drafter_host(rt, qreg, make_bridge(ctx));
			CHECK(host != nullptr);

			const int allocs_before = g_mock.active_allocs();
			g_mock.hst()->fail_event_sync_after = 0;
			CHECK_EQ(
				host->load(SidecarDrafterKind::Eagle3, e3_ckpt.path.string(), &err),
				-EIO);
			g_mock.hst()->fail_event_sync_after = -1;
			CHECK(!host->has_loaded(SidecarDrafterKind::Eagle3));
			CHECK_EQ(g_mock.hst()->pending_async_ops, 0);
			CHECK_EQ(g_mock.free_while_async_pending(), 0);
			CHECK_EQ(g_mock.active_allocs(), allocs_before);

			/* Subsequent load succeeds cleanly once sync recovers. */
			CHECK_EQ(
				host->load(SidecarDrafterKind::Eagle3, e3_ckpt.path.string(), &err),
				0);
			CHECK(host->has_loaded(SidecarDrafterKind::Eagle3));

			host.reset();
			rt.free_device(ctx.embed.bufs[0]);
			rt.free_device(ctx.head.bufs[0]);
			rt.free_device(ctx.tap_stage);
			qreg.reset();
			rt.shutdown();
		}
		CHECK_EQ(g_mock.active_allocs(), 0);
		CHECK_EQ(g_mock.malloc_count(), g_mock.free_count());
		CHECK_EQ(g_mock.free_while_async_pending(), 0);
	}

	std::printf("  [PASS] %s standalone make_hip_sidecar_drafter_host() DFlash2/EAGLE-3 & "
	            "missing-kernel checks\n",
	            g_mock.is_cuda ? "mock-CUDA" : "mock-HIP");
}

} /* namespace */

int run_suite_for_mock(const std::string &mock_path, const std::string &elf_path)
{
	g_mock      = MockEnv{};
	g_mock.path = mock_path;
	g_mock.dl   = dlopen(mock_path.c_str(), RTLD_NOW | RTLD_LOCAL);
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
		g_mock.hip_set_signature = reinterpret_cast<int (*)(const char *, const char *)>(
			dlsym(g_mock.dl, "mock_hip_set_signature"));
		g_mock.hip_function_name = reinterpret_cast<const char *(*)(int)>(
			dlsym(g_mock.dl, "mock_hip_function_name"));
		if (!g_mock.hip_reset_state || !g_mock.hip_set_signature ||
		    !g_mock.hip_function_name) {
			std::fprintf(stderr, "mock HIP dylib missing required entry points\n");
			return 1;
		}
		register_hip_signatures();
	} else if (g_mock.cuda_get_state) {
		g_mock.is_cuda = true;
		g_mock.cuda_reset_state =
			reinterpret_cast<void (*)()>(dlsym(g_mock.dl, "mock_cuda_reset_state"));
		if (!g_mock.cuda_reset_state) {
			std::fprintf(stderr, "mock CUDA dylib missing required entry points\n");
			return 1;
		}
	} else {
		std::fprintf(stderr, "%s is neither mock_hip nor mock_cuda\n", mock_path.c_str());
		return 1;
	}

	const int fail_before = g_failures;
	std::printf("=== test_engine_eagle3_hip (%s) ===\n", g_mock.is_cuda ? "mock-CUDA" : "mock-HIP");
	test_missing_kernels_enotsup(elf_path);
	test_validation_oom_and_mutual_exclusion(elf_path);
	test_commit_draft_rollback_and_reset(elf_path);
	test_commit_strong_error_safety(elf_path);
	test_head_screen_2b_own_head(elf_path);
	test_shared_head_lora_and_tap_invalidation(elf_path);
	test_standalone_factory_host(elf_path);
	if (g_failures == fail_before) {
		std::printf("=== ALL test_engine_eagle3_hip (%s) PASSED ===\n",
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
