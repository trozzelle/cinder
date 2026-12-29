/*
 * Cinder: tests/test_engine_gemma4_metal.mm
 *
 * MetalBackend vs CpuRefBackend parity for Google Gemma 4 text (ArchKind::Gemma4):
 *   - Synthetic E2B/E4B (both small hd=8/16 and full-head-dim hd=256 SWA + hd=512
 *     global): SWA + global proportional RoPE, k_eq_v + weightless v_norm,
 *     KV sharing, double-wide MLP, GeGLU tanh, host-mmap token PLE,
 *     layer_output_scale (1-D GGUF / 1-D & 0-D HF), final_logit_softcapping, and
 *     stripped multimodal vision/audio tensors
 *   - Synthetic 26B-A4B (hd=256 SWA + hd=512 global): parallel dense GeGLU +
 *     routed MoE (Gemma4TextRouter rms_norm_unit/sqrt(d)*scale, per_expert_scale,
 *     GeGLU tanh experts, pre_ffw_norm_2, post_ffw_norm_{1,2})
 *   - Execution paths: Auto (FlashAttention d256 prefill + paged d512 + grouped MoE),
 *     Scalar (paged GQA + per-token MoE), Scalar -> Auto in-place switch,
 *     Split-K decode (seq_len = 560 across both global hd=512 and SWA hd=256),
 *     2-slot batched decode, all 7 KV dtypes (F16..TQ3), and Scope routing capture
 *   - DualGpuEngine modes: SingleMetal, LayerSplit (valid and -EINVAL across KV
 *     sharing boundary), ExpertSplit, PrefillDecode (both directions), PrefillAccel,
 *     and RAM + .cpx SSD PrefixCache
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "base/json.h"
#include "backend/common/kv_block_pool.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "runtime/scheduler/scheduler.h"
#include "core/scope_types.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;
namespace fs = std::filesystem;

namespace
{

int g_fails = 0;
double g_worst = 0.0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,             \
			             std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

const KvCacheType kAllKvTypes[] = {
	KvCacheType::F16,  KvCacheType::BF16, KvCacheType::F8_E4M3, KvCacheType::Q8_0,
	KvCacheType::Q4_0, KvCacheType::TQ4,  KvCacheType::TQ3,
};

double kv_tol(KvCacheType kt)
{
	switch (kt) {
	case KvCacheType::F16:
	case KvCacheType::BF16:
		return 3e-3;
	case KvCacheType::F8_E4M3:
	case KvCacheType::Q8_0:
		return 1.5e-2;
	default:
		return 8e-2;
	}
}

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.10f)
{
	std::vector<float> v(n);
	uint32_t x = seed ? seed : 1u;
	for (size_t i = 0u; i < n; i++) {
		x ^= x << 13;
		x ^= x >> 17;
		x ^= x << 5;
		const float f =
			static_cast<float>(static_cast<int32_t>(x & 0xFFFFu) - 32768) / 32768.0f;
		v[i] = f * scale;
	}
	return v;
}

std::vector<float> det_pos_weights(size_t n, uint32_t seed, float lo = 0.7f, float hi = 1.3f)
{
	std::vector<float> v = det_weights(n, seed, 0.5f);
	for (float &x : v)
		x = lo + (hi - lo) * (0.5f + x);
	return v;
}

double max_abs(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return INFINITY;
	double m = 0.0;
	for (size_t i = 0u; i < a.size(); i++) {
		if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
			return INFINITY;
		m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
	}
	return m;
}

double ref_peak(const std::vector<float> &r)
{
	double m = 0.0;
	for (float v : r)
		m = std::max(m, static_cast<double>(std::fabs(v)));
	return m;
}

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		static uint64_t seq = 0u;
		path = fs::temp_directory_path() /
		       ("cinder_gemma4_metal_" + tag + "_" + std::to_string(getpid()) + "_" +
		        std::to_string(seq++));
		std::error_code ec;
		fs::remove_all(path, ec);
		fs::create_directories(path, ec);
	}
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

struct GgufWriter {
	std::vector<uint8_t> kv, ti, data;
	uint64_t n_kv = 0u, n_t = 0u;
	static void u32(std::vector<uint8_t> &b, uint32_t v)
	{
		for (int i = 0; i < 4; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void u64(std::vector<uint8_t> &b, uint64_t v)
	{
		for (int i = 0; i < 8; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void f32(std::vector<uint8_t> &b, float v)
	{
		uint32_t u = 0u;
		std::memcpy(&u, &v, 4u);
		u32(b, u);
	}
	static void str(std::vector<uint8_t> &b, const std::string &s)
	{
		u64(b, s.size());
		b.insert(b.end(), s.begin(), s.end());
	}
	void kv_str(const std::string &k, const std::string &v)
	{
		str(kv, k);
		u32(kv, 8u);
		str(kv, v);
		n_kv++;
	}
	void kv_u32(const std::string &k, uint32_t v)
	{
		str(kv, k);
		u32(kv, 4u);
		u32(kv, v);
		n_kv++;
	}
	void kv_f32(const std::string &k, float v)
	{
		str(kv, k);
		u32(kv, 6u);
		f32(kv, v);
		n_kv++;
	}
	void kv_u32_arr(const std::string &k, const std::vector<uint32_t> &arr)
	{
		str(kv, k);
		u32(kv, 9u);
		u32(kv, 4u);
		u64(kv, arr.size());
		for (uint32_t v : arr)
			u32(kv, v);
		n_kv++;
	}
	void kv_bool_arr(const std::string &k, const std::vector<bool> &arr)
	{
		str(kv, k);
		u32(kv, 9u);
		u32(kv, 7u);
		u64(kv, arr.size());
		for (bool v : arr)
			kv.push_back(v ? 1u : 0u);
		n_kv++;
	}
	void kv_str_arr(const std::string &k, const std::vector<std::string> &arr)
	{
		str(kv, k);
		u32(kv, 9u);
		u32(kv, 8u);
		u64(kv, arr.size());
		for (const auto &s : arr)
			str(kv, s);
		n_kv++;
	}
	void add_f32(const std::string &name, const std::vector<uint64_t> &dims,
	             const std::vector<float> &vals)
	{
		while ((data.size() % 32u) != 0u)
			data.push_back(0u);
		const uint64_t off = data.size();
		str(ti, name);
		u32(ti, static_cast<uint32_t>(dims.size()));
		for (uint64_t d : dims)
			u64(ti, d);
		u32(ti, 0u); /* GGML_TYPE_F32 */
		u64(ti, off);
		const auto *raw = reinterpret_cast<const uint8_t *>(vals.data());
		data.insert(data.end(), raw, raw + vals.size() * sizeof(float));
		n_t++;
	}
	bool write(const fs::path &path) const
	{
		std::vector<uint8_t> out;
		out.insert(out.end(), {'G', 'G', 'U', 'F'});
		u32(out, 3u);
		u64(out, n_t);
		u64(out, n_kv);
		out.insert(out.end(), kv.begin(), kv.end());
		out.insert(out.end(), ti.begin(), ti.end());
		while ((out.size() % 32u) != 0u)
			out.push_back(0u);
		out.insert(out.end(), data.begin(), data.end());
		std::ofstream f(path, std::ios::binary);
		if (!f)
			return false;
		f.write(reinterpret_cast<const char *>(out.data()),
		        static_cast<std::streamsize>(out.size()));
		return static_cast<bool>(f);
	}
};

struct SfTensor {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void sf_add_f32(std::vector<SfTensor> &v, const std::string &name,
                const std::vector<uint64_t> &shape, const std::vector<float> &vals)
{
	SfTensor t{name, "F32", shape, std::vector<uint8_t>(vals.size() * sizeof(float))};
	std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	v.push_back(std::move(t));
}

bool write_safetensors(const fs::path &path, const std::vector<SfTensor> &ts)
{
	JsonValue hdr = JsonValue::make_object();
	uint64_t off = 0u;
	for (const auto &t : ts) {
		JsonValue e = JsonValue::make_object();
		e["dtype"] = t.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(static_cast<int64_t>(d));
		e["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(off));
		offs.push_back(static_cast<int64_t>(off + t.bytes.size()));
		e["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(e);
		off += t.bytes.size();
	}
	std::string hs = json_stringify(hdr);
	while ((hs.size() % 8u) != 0u)
		hs.push_back(' ');
	std::ofstream f(path, std::ios::binary);
	if (!f)
		return false;
	const uint64_t hlen = hs.size();
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
	for (const auto &t : ts)
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
		        static_cast<std::streamsize>(t.bytes.size()));
	return static_cast<bool>(f);
}

bool write_text(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	if (!f)
		return false;
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
	return static_cast<bool>(f);
}

void write_gemma4_tokenizer_json(const fs::path &dir, uint32_t vocab_size)
{
	JsonValue tok_json = JsonValue::make_object();
	JsonValue model = JsonValue::make_object();
	model["type"] = "BPE";
	JsonValue vocab = JsonValue::make_object();
	vocab["<bos>"] = 0;
	vocab["<eos>"] = 1;
	vocab["<|turn>"] = 2;
	vocab["<turn|>"] = 3;
	for (uint32_t i = 4u; i < vocab_size; i++)
		vocab["t" + std::to_string(i)] = static_cast<int64_t>(i);
	model["vocab"] = std::move(vocab);
	model["merges"] = JsonValue::make_array();
	tok_json["model"] = std::move(model);
	JsonValue added = JsonValue::make_array();
	auto add_sp = [&](int id, const char *s) {
		JsonValue a = JsonValue::make_object();
		a["id"] = id;
		a["content"] = s;
		a["special"] = true;
		added.push_back(std::move(a));
	};
	add_sp(0, "<bos>");
	add_sp(1, "<eos>");
	add_sp(2, "<|turn>");
	add_sp(3, "<turn|>");
	tok_json["added_tokens"] = std::move(added);
	write_text(dir / "tokenizer.json", json_stringify(tok_json));
}

struct E2bSpec {
	uint32_t vocab = 32u;
	uint32_t d = 16u;
	uint32_t n_layers = 6u;
	uint32_t n_heads = 4u;
	uint32_t swa_kvh = 2u;
	uint32_t global_kvh = 1u;
	uint32_t swa_hd = 8u;
	uint32_t global_hd = 16u;
	uint32_t d_ff = 12u;
	uint32_t swa_win = 4u;
	uint32_t shared_kv = 2u;
	uint32_t ple_dim = 8u;
	uint32_t max_seq = 1024u;
	float partial_rotary = 0.25f;
	float softcap = 30.0f;
	float weight_scale = 0.08f;
};

void build_synthetic_e2b(const E2bSpec &s, const fs::path &gguf_path, const fs::path &hf_dir,
                         bool tok_ple_3d = false)
{
	fs::create_directories(hf_dir);
	GgufWriter g;
	std::vector<SfTensor> sf;

	const std::vector<bool> swa_pat = {true, true, false, true, true, false};
	const std::vector<uint32_t> kvh_arr = {s.swa_kvh, s.swa_kvh, s.global_kvh,
	                                       s.swa_kvh, s.swa_kvh, s.global_kvh};
	const std::vector<uint32_t> dff_arr = {s.d_ff, s.d_ff,      s.d_ff,
	                                       s.d_ff, 2u * s.d_ff, 2u * s.d_ff};

	g.kv_str("general.architecture", "gemma4");
	g.kv_u32("gemma4.block_count", s.n_layers);
	g.kv_u32("gemma4.embedding_length", s.d);
	g.kv_u32_arr("gemma4.feed_forward_length", dff_arr);
	g.kv_u32("gemma4.attention.head_count", s.n_heads);
	g.kv_u32_arr("gemma4.attention.head_count_kv", kvh_arr);
	g.kv_u32("gemma4.attention.key_length", s.global_hd);
	g.kv_u32("gemma4.attention.value_length", s.global_hd);
	g.kv_u32("gemma4.attention.key_length_swa", s.swa_hd);
	g.kv_u32("gemma4.attention.value_length_swa", s.swa_hd);
	g.kv_u32("gemma4.attention.sliding_window", s.swa_win);
	g.kv_bool_arr("gemma4.attention.sliding_window_pattern", swa_pat);
	g.kv_u32("gemma4.attention.shared_kv_layers", s.shared_kv);
	g.kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
	g.kv_f32("gemma4.rope.freq_base", 1000000.0f);
	g.kv_f32("gemma4.rope.freq_base_swa", 10000.0f);
	g.kv_u32("gemma4.rope.dimension_count", s.global_hd);
	g.kv_u32("gemma4.context_length", s.max_seq);
	g.kv_u32("gemma4.embedding_length_per_layer_input", s.ple_dim);
	g.kv_f32("gemma4.final_logit_softcapping", s.softcap);

	std::vector<std::string> toks = {"<bos>", "<eos>", "<|turn>", "<turn|>"};
	for (uint32_t i = 4u; i < s.vocab; i++)
		toks.push_back("t" + std::to_string(i));
	g.kv_str("tokenizer.ggml.model", "gpt2");
	g.kv_str_arr("tokenizer.ggml.tokens", toks);
	g.kv_u32("tokenizer.ggml.bos_token_id", 0u);
	g.kv_u32("tokenizer.ggml.eos_token_id", 1u);

	const uint32_t n_pairs = s.global_hd / 2u;
	const uint32_t rot_pairs =
		std::max(1u, static_cast<uint32_t>(
				     std::lround(static_cast<double>(n_pairs) * s.partial_rotary)));
	std::vector<float> rf(n_pairs, std::numeric_limits<float>::infinity());
	for (uint32_t i = 0u; i < rot_pairs; i++)
		rf[i] = 1.0f;
	g.add_f32("rope_freqs.weight", {n_pairs}, rf);

	uint32_t seed = 100u;
	auto add_mat = [&](const std::string &gguf_name, const std::string &hf_name,
	                   uint64_t in_dim, uint64_t out_dim, float scale,
	                   bool zero_eog_rows = false) {
		auto w = det_weights(static_cast<size_t>(in_dim * out_dim), seed++, scale);
		if (zero_eog_rows) {
			/* Keep EOG token rows (0..3) at 0 so greedy decoding runs full token budgets. */
			for (uint32_t eid = 0u; eid < 4u && eid < out_dim; eid++) {
				std::fill(w.begin() + static_cast<size_t>(eid * in_dim),
				          w.begin() + static_cast<size_t>((eid + 1u) * in_dim),
				          0.0f);
			}
		}
		g.add_f32(gguf_name, {in_dim, out_dim}, w);
		sf_add_f32(sf, hf_name, {out_dim, in_dim}, w);
	};
	auto add_vec = [&](const std::string &gguf_name, const std::string &hf_name, uint64_t len,
	                   bool positive = true) {
		auto w = positive ? det_pos_weights(static_cast<size_t>(len), seed++)
		                  : det_weights(static_cast<size_t>(len), seed++, 0.10f);
		g.add_f32(gguf_name, {len}, w);
		sf_add_f32(sf, hf_name, {len}, w);
	};

	add_mat("token_embd.weight", "model.language_model.embed_tokens.weight", s.d, s.vocab,
	        0.16f, true);
	add_vec("output_norm.weight", "model.language_model.norm.weight", s.d);

	const uint64_t ple_total = static_cast<uint64_t>(s.n_layers) * s.ple_dim;
	{
		auto w = det_weights(static_cast<size_t>(ple_total * s.vocab), seed++,
		                     s.weight_scale);
		if (tok_ple_3d) {
			g.add_f32("per_layer_token_embd.weight", {s.ple_dim, s.n_layers, s.vocab},
			          w);
			sf_add_f32(sf, "model.language_model.embed_tokens_per_layer.weight",
			           {s.vocab, s.n_layers, s.ple_dim}, w);
		} else {
			g.add_f32("per_layer_token_embd.weight", {ple_total, s.vocab}, w);
			sf_add_f32(sf, "model.language_model.embed_tokens_per_layer.weight",
			           {s.vocab, ple_total}, w);
		}
	}
	add_mat("per_layer_model_proj.weight",
	        "model.language_model.per_layer_model_projection.weight", s.d, ple_total,
	        s.weight_scale);
	add_vec("per_layer_proj_norm.weight",
	        "model.language_model.per_layer_projection_norm.weight", s.ple_dim);

	for (uint32_t l = 0u; l < s.n_layers; l++) {
		const bool is_swa = swa_pat[l];
		const bool owns_kv = (l < s.n_layers - s.shared_kv);
		const bool k_eq_v = owns_kv && !is_swa;
		const uint32_t hd = is_swa ? s.swa_hd : s.global_hd;
		const uint32_t kvh = kvh_arr[l];
		const uint32_t dff = dff_arr[l];
		const std::string gp = "blk." + std::to_string(l) + ".";
		const std::string hp = "model.language_model.layers." + std::to_string(l) + ".";

		add_vec(gp + "attn_norm.weight", hp + "input_layernorm.weight", s.d);
		add_vec(gp + "attn_post_norm.weight", hp + "post_attention_layernorm.weight", s.d);
		add_vec(gp + "ffn_norm.weight", hp + "pre_feedforward_layernorm.weight", s.d);
		add_vec(gp + "ffn_post_norm.weight", hp + "post_feedforward_layernorm.weight", s.d);

		const float qk_scale = 1.0f / std::sqrt(std::sqrt(static_cast<float>(hd)));
		auto add_qk_norm = [&](const std::string &gguf_name, const std::string &hf_name) {
			auto w = det_pos_weights(hd, seed++, 0.7f * qk_scale, 1.3f * qk_scale);
			g.add_f32(gguf_name, {hd}, w);
			sf_add_f32(sf, hf_name, {hd}, w);
		};
		add_mat(gp + "attn_q.weight", hp + "self_attn.q_proj.weight", s.d,
		        static_cast<uint64_t>(s.n_heads) * hd, s.weight_scale);
		add_qk_norm(gp + "attn_q_norm.weight", hp + "self_attn.q_norm.weight");
		if (owns_kv) {
			add_mat(gp + "attn_k.weight", hp + "self_attn.k_proj.weight", s.d,
			        static_cast<uint64_t>(kvh) * hd, s.weight_scale);
			add_qk_norm(gp + "attn_k_norm.weight", hp + "self_attn.k_norm.weight");
			if (!k_eq_v) {
				add_mat(gp + "attn_v.weight", hp + "self_attn.v_proj.weight", s.d,
				        static_cast<uint64_t>(kvh) * hd, s.weight_scale);
			}
		}
		add_mat(gp + "attn_output.weight", hp + "self_attn.o_proj.weight",
		        static_cast<uint64_t>(s.n_heads) * hd, s.d, s.weight_scale);

		add_mat(gp + "ffn_gate.weight", hp + "mlp.gate_proj.weight", s.d, dff,
		        s.weight_scale);
		add_mat(gp + "ffn_up.weight", hp + "mlp.up_proj.weight", s.d, dff, s.weight_scale);
		add_mat(gp + "ffn_down.weight", hp + "mlp.down_proj.weight", dff, s.d,
		        s.weight_scale);

		add_mat(gp + "inp_gate.weight", hp + "per_layer_input_gate.weight", s.d, s.ple_dim,
		        s.weight_scale);
		add_mat(gp + "proj.weight", hp + "per_layer_projection.weight", s.ple_dim, s.d,
		        s.weight_scale);
		add_vec(gp + "post_norm.weight", hp + "post_per_layer_input_norm.weight", s.d);

		const std::vector<float> ls = {0.85f + 0.04f * static_cast<float>(l)};
		g.add_f32(gp + "layer_output_scale.weight", {1u}, ls);
		sf_add_f32(sf, hp + "layer_scalar", {1u}, ls);
	}

	/* Multimodal vision & audio tensors in HF safetensors to verify clean stripping. */
	sf_add_f32(sf, "model.vision_tower.patch_emb.weight", {4u, 4u}, det_weights(16u, 9001u));
	sf_add_f32(sf, "model.audio_tower.layers.0.self_attn.q_proj.weight", {4u, 4u},
	           det_weights(16u, 9002u));
	sf_add_f32(sf, "model.embed_vision.embedding_projection.weight", {4u, 4u},
	           det_weights(16u, 9003u));
	sf_add_f32(sf, "model.embed_audio.embedding_projection.weight", {4u, 4u},
	           det_weights(16u, 9004u));
	sf_add_f32(sf, "model.multi_modal_projector.linear_1.weight", {4u, 4u},
	           det_weights(16u, 9005u));

	CHECK(g.write(gguf_path), "write synthetic E2B GGUF");
	CHECK(write_safetensors(hf_dir / "model.safetensors", sf),
	      "write synthetic E2B safetensors");

	JsonValue lt = JsonValue::make_array();
	for (bool swa : swa_pat)
		lt.push_back(swa ? "sliding_attention" : "full_attention");

	JsonValue rp_swa = JsonValue::make_object();
	rp_swa["rope_type"] = "default";
	rp_swa["rope_theta"] = 10000.0;
	JsonValue rp_full = JsonValue::make_object();
	rp_full["rope_type"] = "proportional";
	rp_full["rope_theta"] = 1000000.0;
	rp_full["partial_rotary_factor"] = static_cast<double>(s.partial_rotary);
	JsonValue rp = JsonValue::make_object();
	rp["sliding_attention"] = std::move(rp_swa);
	rp["full_attention"] = std::move(rp_full);

	JsonValue tc = JsonValue::make_object();
	tc["model_type"] = "gemma4_text";
	tc["vocab_size"] = static_cast<int64_t>(s.vocab);
	tc["hidden_size"] = static_cast<int64_t>(s.d);
	tc["intermediate_size"] = static_cast<int64_t>(s.d_ff);
	tc["num_hidden_layers"] = static_cast<int64_t>(s.n_layers);
	tc["num_attention_heads"] = static_cast<int64_t>(s.n_heads);
	tc["num_key_value_heads"] = static_cast<int64_t>(s.swa_kvh);
	tc["num_global_key_value_heads"] = static_cast<int64_t>(s.global_kvh);
	tc["head_dim"] = static_cast<int64_t>(s.swa_hd);
	tc["global_head_dim"] = static_cast<int64_t>(s.global_hd);
	tc["sliding_window"] = static_cast<int64_t>(s.swa_win);
	tc["layer_types"] = std::move(lt);
	tc["attention_k_eq_v"] = true;
	tc["num_kv_shared_layers"] = static_cast<int64_t>(s.shared_kv);
	tc["use_double_wide_mlp"] = true;
	tc["hidden_size_per_layer_input"] = static_cast<int64_t>(s.ple_dim);
	tc["vocab_size_per_layer_input"] = static_cast<int64_t>(s.vocab);
	tc["final_logit_softcapping"] = static_cast<double>(s.softcap);
	tc["max_position_embeddings"] = static_cast<int64_t>(s.max_seq);
	tc["rms_norm_eps"] = 1e-6;
	tc["tie_word_embeddings"] = true;
	tc["rope_parameters"] = std::move(rp);

	JsonValue root = JsonValue::make_object();
	root["model_type"] = "gemma4";
	root["text_config"] = std::move(tc);
	CHECK(write_text(hf_dir / "config.json", json_stringify(root)), "write E2B config.json");
	write_gemma4_tokenizer_json(hf_dir, s.vocab);
}

struct Moe26bSpec {
	uint32_t vocab = 32u;
	uint32_t d = 64u;
	uint32_t n_layers = 4u;
	uint32_t n_heads = 2u;
	uint32_t swa_kvh = 2u;
	uint32_t global_kvh = 1u;
	uint32_t swa_hd = 256u;
	uint32_t global_hd = 512u;
	uint32_t d_ff = 64u;
	uint32_t n_experts = 4u;
	uint32_t top_k = 2u;
	uint32_t d_ff_exp = 32u;
	uint32_t swa_win = 4u;
	uint32_t max_seq = 1024u;
	float partial_rotary = 0.25f;
	float softcap = 30.0f;
	float weight_scale = 0.08f;
};

void build_synthetic_26b(const Moe26bSpec &s, const fs::path &gguf_path, const fs::path &hf_dir)
{
	fs::create_directories(hf_dir);
	GgufWriter g;
	std::vector<SfTensor> sf;

	const std::vector<bool> swa_pat = {true, true, true, false};
	const std::vector<uint32_t> kvh_arr = {s.swa_kvh, s.swa_kvh, s.swa_kvh, s.global_kvh};

	g.kv_str("general.architecture", "gemma4");
	g.kv_u32("gemma4.block_count", s.n_layers);
	g.kv_u32("gemma4.embedding_length", s.d);
	g.kv_u32("gemma4.feed_forward_length", s.d_ff);
	g.kv_u32("gemma4.expert_count", s.n_experts);
	g.kv_u32("gemma4.expert_used_count", s.top_k);
	g.kv_u32("gemma4.expert_feed_forward_length", s.d_ff_exp);
	g.kv_u32("gemma4.attention.head_count", s.n_heads);
	g.kv_u32_arr("gemma4.attention.head_count_kv", kvh_arr);
	g.kv_u32("gemma4.attention.key_length", s.global_hd);
	g.kv_u32("gemma4.attention.value_length", s.global_hd);
	g.kv_u32("gemma4.attention.key_length_swa", s.swa_hd);
	g.kv_u32("gemma4.attention.value_length_swa", s.swa_hd);
	g.kv_u32("gemma4.attention.sliding_window", s.swa_win);
	g.kv_bool_arr("gemma4.attention.sliding_window_pattern", swa_pat);
	g.kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
	g.kv_f32("gemma4.rope.freq_base", 1000000.0f);
	g.kv_f32("gemma4.rope.freq_base_swa", 10000.0f);
	g.kv_u32("gemma4.rope.dimension_count", s.global_hd);
	g.kv_u32("gemma4.context_length", s.max_seq);
	g.kv_f32("gemma4.final_logit_softcapping", s.softcap);

	std::vector<std::string> toks = {"<bos>", "<eos>", "<|turn>", "<turn|>"};
	for (uint32_t i = 4u; i < s.vocab; i++)
		toks.push_back("t" + std::to_string(i));
	g.kv_str("tokenizer.ggml.model", "gpt2");
	g.kv_str_arr("tokenizer.ggml.tokens", toks);
	g.kv_u32("tokenizer.ggml.bos_token_id", 0u);
	g.kv_u32("tokenizer.ggml.eos_token_id", 1u);

	const uint32_t n_pairs = s.global_hd / 2u;
	const uint32_t rot_pairs =
		std::max(1u, static_cast<uint32_t>(
				     std::lround(static_cast<double>(n_pairs) * s.partial_rotary)));
	std::vector<float> rf(n_pairs, std::numeric_limits<float>::infinity());
	for (uint32_t i = 0u; i < rot_pairs; i++)
		rf[i] = 1.0f;
	g.add_f32("rope_freqs.weight", {n_pairs}, rf);

	uint32_t seed = 500u;
	auto add_mat = [&](const std::string &gguf_name, const std::string &hf_name,
	                   uint64_t in_dim, uint64_t out_dim, float scale,
	                   bool zero_eog_rows = false) {
		auto w = det_weights(static_cast<size_t>(in_dim * out_dim), seed++, scale);
		if (zero_eog_rows) {
			for (uint32_t eid = 0u; eid < 4u && eid < out_dim; eid++) {
				std::fill(w.begin() + static_cast<size_t>(eid * in_dim),
				          w.begin() + static_cast<size_t>((eid + 1u) * in_dim),
				          0.0f);
			}
		}
		g.add_f32(gguf_name, {in_dim, out_dim}, w);
		sf_add_f32(sf, hf_name, {out_dim, in_dim}, w);
	};
	auto add_exp = [&](const std::string &gguf_name, const std::string &hf_name,
	                   uint64_t in_dim, uint64_t out_dim, uint64_t n_exp) {
		auto w = det_weights(static_cast<size_t>(n_exp * out_dim * in_dim), seed++,
		                     s.weight_scale);
		g.add_f32(gguf_name, {in_dim, out_dim, n_exp}, w);
		sf_add_f32(sf, hf_name, {n_exp, out_dim, in_dim}, w);
	};
	auto add_vec = [&](const std::string &gguf_name, const std::string &hf_name, uint64_t len,
	                   bool positive = true) {
		auto w = positive ? det_pos_weights(static_cast<size_t>(len), seed++)
		                  : det_weights(static_cast<size_t>(len), seed++, 0.12f);
		g.add_f32(gguf_name, {len}, w);
		sf_add_f32(sf, hf_name, {len}, w);
	};

	add_mat("token_embd.weight", "model.language_model.embed_tokens.weight", s.d, s.vocab,
	        0.16f, true);
	add_vec("output_norm.weight", "model.language_model.norm.weight", s.d);

	for (uint32_t l = 0u; l < s.n_layers; l++) {
		const bool is_swa = swa_pat[l];
		const bool k_eq_v = !is_swa;
		const uint32_t hd = is_swa ? s.swa_hd : s.global_hd;
		const uint32_t kvh = kvh_arr[l];
		const std::string gp = "blk." + std::to_string(l) + ".";
		const std::string hp = "model.language_model.layers." + std::to_string(l) + ".";

		add_vec(gp + "attn_norm.weight", hp + "input_layernorm.weight", s.d);
		add_vec(gp + "attn_post_norm.weight", hp + "post_attention_layernorm.weight", s.d);
		add_vec(gp + "ffn_norm.weight", hp + "pre_feedforward_layernorm.weight", s.d);
		add_vec(gp + "ffn_post_norm.weight", hp + "post_feedforward_layernorm.weight", s.d);
		add_vec(gp + "pre_ffw_norm_2.weight", hp + "pre_feedforward_layernorm_2.weight",
		        s.d);
		add_vec(gp + "post_ffw_norm_1.weight", hp + "post_feedforward_layernorm_1.weight",
		        s.d);
		add_vec(gp + "post_ffw_norm_2.weight", hp + "post_feedforward_layernorm_2.weight",
		        s.d);

		add_mat(gp + "attn_q.weight", hp + "self_attn.q_proj.weight", s.d,
		        static_cast<uint64_t>(s.n_heads) * hd, s.weight_scale);
		add_mat(gp + "attn_k.weight", hp + "self_attn.k_proj.weight", s.d,
		        static_cast<uint64_t>(kvh) * hd, s.weight_scale);
		if (!k_eq_v) {
			add_mat(gp + "attn_v.weight", hp + "self_attn.v_proj.weight", s.d,
			        static_cast<uint64_t>(kvh) * hd, s.weight_scale);
		}
		const float qk_scale = 1.0f / std::sqrt(std::sqrt(static_cast<float>(hd)));
		auto add_qk_norm = [&](const std::string &gguf_name, const std::string &hf_name) {
			auto w = det_pos_weights(hd, seed++, 0.7f * qk_scale, 1.3f * qk_scale);
			g.add_f32(gguf_name, {hd}, w);
			sf_add_f32(sf, hf_name, {hd}, w);
		};
		add_mat(gp + "attn_output.weight", hp + "self_attn.o_proj.weight",
		        static_cast<uint64_t>(s.n_heads) * hd, s.d, s.weight_scale);
		add_qk_norm(gp + "attn_q_norm.weight", hp + "self_attn.q_norm.weight");
		add_qk_norm(gp + "attn_k_norm.weight", hp + "self_attn.k_norm.weight");

		add_mat(gp + "ffn_gate.weight", hp + "mlp.gate_proj.weight", s.d, s.d_ff,
		        s.weight_scale);
		add_mat(gp + "ffn_up.weight", hp + "mlp.up_proj.weight", s.d, s.d_ff,
		        s.weight_scale);
		add_mat(gp + "ffn_down.weight", hp + "mlp.down_proj.weight", s.d_ff, s.d,
		        s.weight_scale);

		add_mat(gp + "ffn_gate_inp.weight", hp + "router.proj.weight", s.d, s.n_experts,
		        0.35f);
		add_vec(gp + "ffn_gate_inp.scale", hp + "router.scale", s.d, true);
		add_vec(gp + "ffn_down_exps.scale", hp + "router.per_expert_scale", s.n_experts,
		        true);
		add_exp(gp + "ffn_gate_up_exps.weight", hp + "experts.gate_up_proj", s.d,
		        2u * s.d_ff_exp, s.n_experts);
		add_exp(gp + "ffn_down_exps.weight", hp + "experts.down_proj", s.d_ff_exp, s.d,
		        s.n_experts);

		const std::vector<float> ls = {0.9f + 0.04f * static_cast<float>(l)};
		g.add_f32(gp + "layer_output_scale.weight", {1u}, ls);
		sf_add_f32(sf, hp + "layer_scalar", {}, ls); /* 0-D scalar in HF */
	}

	sf_add_f32(sf, "model.vision_tower.weight", {4u, 4u}, det_weights(16u, 9100u));

	CHECK(g.write(gguf_path), "write synthetic 26B GGUF");
	CHECK(write_safetensors(hf_dir / "model.safetensors", sf),
	      "write synthetic 26B safetensors");

	JsonValue lt = JsonValue::make_array();
	for (bool swa : swa_pat)
		lt.push_back(swa ? "sliding_attention" : "full_attention");

	JsonValue rp_swa = JsonValue::make_object();
	rp_swa["rope_type"] = "default";
	rp_swa["rope_theta"] = 10000.0;
	JsonValue rp_full = JsonValue::make_object();
	rp_full["rope_type"] = "proportional";
	rp_full["rope_theta"] = 1000000.0;
	rp_full["partial_rotary_factor"] = static_cast<double>(s.partial_rotary);
	JsonValue rp = JsonValue::make_object();
	rp["sliding_attention"] = std::move(rp_swa);
	rp["full_attention"] = std::move(rp_full);

	JsonValue tc = JsonValue::make_object();
	tc["model_type"] = "gemma4_text";
	tc["vocab_size"] = static_cast<int64_t>(s.vocab);
	tc["hidden_size"] = static_cast<int64_t>(s.d);
	tc["intermediate_size"] = static_cast<int64_t>(s.d_ff);
	tc["num_hidden_layers"] = static_cast<int64_t>(s.n_layers);
	tc["num_attention_heads"] = static_cast<int64_t>(s.n_heads);
	tc["num_key_value_heads"] = static_cast<int64_t>(s.swa_kvh);
	tc["num_global_key_value_heads"] = static_cast<int64_t>(s.global_kvh);
	tc["head_dim"] = static_cast<int64_t>(s.swa_hd);
	tc["global_head_dim"] = static_cast<int64_t>(s.global_hd);
	tc["sliding_window"] = static_cast<int64_t>(s.swa_win);
	tc["layer_types"] = std::move(lt);
	tc["attention_k_eq_v"] = true;
	tc["enable_moe_block"] = true;
	tc["num_experts"] = static_cast<int64_t>(s.n_experts);
	tc["top_k_experts"] = static_cast<int64_t>(s.top_k);
	tc["moe_intermediate_size"] = static_cast<int64_t>(s.d_ff_exp);
	tc["final_logit_softcapping"] = static_cast<double>(s.softcap);
	tc["max_position_embeddings"] = static_cast<int64_t>(s.max_seq);
	tc["rms_norm_eps"] = 1e-6;
	tc["tie_word_embeddings"] = true;
	tc["rope_parameters"] = std::move(rp);

	JsonValue root = JsonValue::make_object();
	root["model_type"] = "gemma4";
	root["text_config"] = std::move(tc);
	CHECK(write_text(hf_dir / "config.json", json_stringify(root)), "write 26B config.json");
	write_gemma4_tokenizer_json(hf_dir, s.vocab);
}

struct Scenario {
	uint32_t max_seq = 128u;
	uint32_t max_slots = 1u;
	uint32_t prefill_chunk = 16u;
	uint32_t seq_len = 20u;
	uint32_t n_decode = 2u;
	bool batched_tail = false;
	KvCacheType kv_type = KvCacheType::F16;
	MatmulPath path = MatmulPath::Auto;
};

bool run_loaded_scenario_body(ComputeBackend &be, const ModelConfig &cfg, const Scenario &sc,
                              std::vector<float> &out,
                              const std::vector<int32_t> *custom_toks = nullptr)
{
	out.clear();
	const uint32_t V = cfg.vocab_size;
	std::vector<float> row(V);
	std::vector<uint32_t> lens(sc.max_slots);
	for (uint32_t slot = 0u; slot < sc.max_slots; slot++) {
		const uint32_t len = (custom_toks && slot == 0u)
		                             ? static_cast<uint32_t>(custom_toks->size())
		                             : (sc.seq_len + 5u * slot);
		lens[slot] = len;
		std::vector<int32_t> toks(len);
		if (custom_toks && slot == 0u) {
			toks = *custom_toks;
		} else {
			for (uint32_t i = 0u; i < len; i++)
				toks[i] = static_cast<int32_t>(4u + (i * 11u + 3u + slot * 5u) %
				                                            (V - 4u));
		}
		uint32_t pos = 0u, last_n = 1u;
		while (pos < len) {
			const uint32_t n = std::min(sc.prefill_chunk, len - pos);
			for (uint32_t t = 0u; t < n; t++) {
				BatchItem b{slot, pos + t};
				if (be.reserve_batch_kv_blocks(&b, 1u) != 0)
					return false;
			}
			if (be.set_ple_tokens_slot(slot, toks.data() + pos, pos, n) != 0 ||
			    be.embed_tokens(toks.data() + pos, n) != 0 ||
			    be.run_layer_range_slot(0u, cfg.n_layers, slot, pos, n) != 0)
				return false;
			pos += n;
			last_n = n;
		}
		if (be.final_norm_and_lm_head(last_n, true, row.data()) != 0)
			return false;
		out.insert(out.end(), row.begin(), row.end());
	}
	for (uint32_t step = 0u; step < sc.n_decode; step++) {
		const int32_t tok = static_cast<int32_t>(4u + (step * 7u + 13u) % (V - 4u));
		const uint32_t pos = lens[0] + step;
		BatchItem b{0u, pos};
		if (be.reserve_batch_kv_blocks(&b, 1u) != 0 ||
		    be.set_ple_tokens_slot(0u, &tok, pos, 1u) != 0 ||
		    be.embed_tokens(&tok, 1u) != 0 ||
		    be.run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) != 0 ||
		    be.final_norm_and_lm_head(1u, true, row.data()) != 0)
			return false;
		out.insert(out.end(), row.begin(), row.end());
	}
	if (sc.batched_tail) {
		BatchItem items[kMaxBatchSlots]{};
		int32_t toks[kMaxBatchSlots]{};
		for (uint32_t s = 0u; s < sc.max_slots; s++) {
			items[s] = BatchItem{s, lens[s] + (s == 0u ? sc.n_decode : 0u)};
			toks[s] = static_cast<int32_t>(4u + (s * 3u + 5u) % (V - 4u));
		}
		std::vector<float> bl(static_cast<size_t>(sc.max_slots) * V);
		if (be.reserve_batch_kv_blocks(items, sc.max_slots) != 0 ||
		    be.set_ple_tokens_batched(items, toks, sc.max_slots) != 0 ||
		    be.embed_tokens(toks, sc.max_slots) != 0 ||
		    be.run_layer_range_batched(0u, cfg.n_layers, items, sc.max_slots) != 0 ||
		    be.final_norm_and_lm_head(sc.max_slots, false, bl.data()) != 0)
			return false;
		out.insert(out.end(), bl.begin(), bl.end());
	}
	return true;
}

bool run_scenario(ComputeBackend &be, const ModelStore &store, const ModelConfig &cfg,
                  const Scenario &sc, std::vector<float> &out,
                  const std::vector<int32_t> *custom_toks = nullptr)
{
	out.clear();
	if (be.load_model(store, cfg, 0u, cfg.n_layers, true, true) != 0)
		return false;
	if (be.kind() == BackendKind::Metal && be.set_matmul_path(sc.path) != 0)
		return false;
	KvPoolConfig kv{};
	kv.max_seq_len = sc.max_seq;
	kv.max_slots = sc.max_slots;
	kv.kv_type_k = sc.kv_type;
	kv.kv_type_v = sc.kv_type;
	kv.prefill_chunk = sc.prefill_chunk;
	if (be.alloc_state_paged(kv) != 0)
		return false;
	return run_loaded_scenario_body(be, cfg, sc, out, custom_toks);
}

void expect_parity(const char *label, const ModelStore &store, const ModelConfig &cfg,
                   const Scenario &sc, double tol)
{
	auto cpu = create_cpu_backend();
	auto metal = create_metal_backend(nullptr);
	CHECK(cpu && metal, std::string(label) + ": create backends");
	std::vector<float> ref, got;
	CHECK(run_scenario(*cpu, store, cfg, sc, ref), std::string(label) + ": cpu run");
	CHECK(run_scenario(*metal, store, cfg, sc, got), std::string(label) + ": metal run");
	const double peak = std::max(1.0, ref_peak(ref));
	const double diff = max_abs(ref, got) / peak;
	g_worst = std::max(g_worst, diff);
	std::printf("  %-48s norm_diff=%.3e (tol=%.1e)\n", label, diff, tol);
	CHECK(diff <= tol, std::string(label) + ": diff exceeded tol");
}

void open_gemma4(const fs::path &path, std::unique_ptr<ModelStore> &store, ModelConfig &cfg)
{
	std::string err;
	CHECK(open_model_store(path.string(), store, &err) == 0 && store != nullptr,
	      "open_model_store(" + path.string() + "): " + err);
	CHECK(store->parse_model_config(cfg, &err) == 0,
	      "parse_model_config(" + path.string() + "): " + err);
	CHECK(cfg.arch == ArchKind::Gemma4, "parsed ArchKind::Gemma4");
}

void test_gemma4_e2b_metal_small_and_large()
{
	TempDir td("e2b");

	/* 1. Small synthetic E2B (hd=8 SWA + hd=16 global, GGUF + HF parity) */
	{
		E2bSpec spec;
		const fs::path gguf_path = td.path / "e2b_small.gguf";
		const fs::path hf_dir = td.path / "e2b_small_hf";
		build_synthetic_e2b(spec, gguf_path, hf_dir);
		if (g_fails != 0)
			return;

		std::unique_ptr<ModelStore> sg, sh;
		ModelConfig cg, ch;
		open_gemma4(gguf_path, sg, cg);
		open_gemma4(hf_dir, sh, ch);
		if (g_fails != 0)
			return;

		Scenario sc;
		sc.max_seq = 128u;
		sc.prefill_chunk = 8u;
		sc.seq_len = 16u;
		sc.n_decode = 2u;
		sc.path = MatmulPath::Scalar;
		expect_parity("e2b hd=8/16 gguf scalar", *sg, cg, sc, 1e-3);
		expect_parity("e2b hd=8/16 hf scalar", *sh, ch, sc, 1e-3);
		sc.path = MatmulPath::Auto;
		expect_parity("e2b hd=8/16 gguf auto", *sg, cg, sc, 2e-3);
	}

	/* 2. Full head_dim E2B (hd=256 SWA FlashAttn d256 + hd=512 global paged/Split-K) */
	E2bSpec large;
	large.d = 64u;
	large.n_heads = 2u;
	large.swa_kvh = 2u;
	large.global_kvh = 1u;
	large.swa_hd = 256u;
	large.global_hd = 512u;
	large.d_ff = 64u;
	large.swa_win = 4u;
	large.shared_kv = 2u;
	large.ple_dim = 16u;
	large.max_seq = 1024u;
	large.weight_scale = 0.06f;

	const fs::path gguf_lg = td.path / "e2b_large.gguf";
	const fs::path hf_lg = td.path / "e2b_large_hf";
	build_synthetic_e2b(large, gguf_lg, hf_lg);
	if (g_fails != 0)
		return;

	std::unique_ptr<ModelStore> sg, sh;
	ModelConfig cg, ch;
	open_gemma4(gguf_lg, sg, cg);
	open_gemma4(hf_lg, sh, ch);
	if (g_fails != 0)
		return;

	/* Auto (FlashAttention d256 SWA prefill >= 16 + hd=512 global), Scalar, Scalar->Auto */
	{
		Scenario sc;
		sc.max_seq = 128u;
		sc.prefill_chunk = 20u;
		sc.seq_len = 24u;
		sc.n_decode = 2u;
		sc.path = MatmulPath::Auto;
		expect_parity("e2b hd=256/512 gguf auto", *sg, cg, sc, 2e-3);
		expect_parity("e2b hd=256/512 hf auto", *sh, ch, sc, 2e-3);

		sc.path = MatmulPath::Scalar;
		expect_parity("e2b hd=256/512 gguf scalar", *sg, cg, sc, 1e-3);
		expect_parity("e2b hd=256/512 hf scalar", *sh, ch, sc, 1e-3);

		auto m_g = create_metal_backend(nullptr);
		auto m_h = create_metal_backend(nullptr);
		CHECK(m_g && m_h, "create Metal backends for E2B Scalar->Auto switch");
		std::vector<float> out_g, out_h;
		CHECK(run_scenario(*m_g, *sg, cg, sc, out_g) &&
		              run_scenario(*m_h, *sh, ch, sc, out_h),
		      "run E2B Scalar baselines");
		const double cross_diff = max_abs(out_g, out_h) / std::max(1.0, ref_peak(out_g));
		std::printf("  %-48s norm_diff=%.3e\n", "e2b hd=256/512 metal gguf vs hf",
		            cross_diff);
		CHECK(cross_diff <= 1e-4, "E2B Metal GGUF matches HF");

		for (int kind = 0; kind < 2; kind++) {
			ComputeBackend *be = (kind == 0) ? m_g.get() : m_h.get();
			const ModelConfig &cfg = (kind == 0) ? cg : ch;
			const std::vector<float> &ref = (kind == 0) ? out_g : out_h;
			CHECK(be->set_matmul_path(MatmulPath::Auto) == 0,
			      "E2B Scalar -> Auto switch");
			be->reset_slot(0u);
			std::vector<float> out_sw;
			CHECK(run_loaded_scenario_body(*be, cfg, sc, out_sw),
			      "E2B post Scalar->Auto run");
			const double sw_diff = max_abs(ref, out_sw) / std::max(1.0, ref_peak(ref));
			std::printf("  %-48s norm_diff=%.3e\n",
			            kind == 0 ? "e2b gguf Scalar->Auto switch"
			                      : "e2b hf Scalar->Auto switch",
			            sw_diff);
			CHECK(sw_diff <= 2e-3, "E2B Scalar->Auto matches Scalar");
		}
	}

	/* All 7 KV cache dtypes (hd=256/512 exercises group-32 Q8_0/Q4_0/TQ4/TQ3 as well) */
	for (KvCacheType kt : kAllKvTypes) {
		Scenario sc;
		sc.max_seq = 128u;
		sc.prefill_chunk = 20u;
		sc.seq_len = 24u;
		sc.n_decode = 2u;
		sc.kv_type = kt;
		sc.path = MatmulPath::Auto;
		expect_parity(("e2b hd=256/512 kv" + std::to_string(static_cast<int>(kt))).c_str(),
		              *sg, cg, sc, kv_tol(kt));
	}

	/* Split-K decode (seq_len = 560) across global hd=512 and wide-window SWA hd=256 */
	{
		Scenario sc;
		sc.max_seq = 1024u;
		sc.prefill_chunk = 64u;
		sc.seq_len = 560u;
		sc.n_decode = 2u;
		sc.path = MatmulPath::Auto;
		expect_parity("e2b hd=256/512 gguf splitk seq560", *sg, cg, sc, 3e-3);
		expect_parity("e2b hd=256/512 hf splitk seq560", *sh, ch, sc, 3e-3);

		ModelConfig c_win528 = cg;
		c_win528.sliding_window = 528u;
		c_win528.layer_sliding_windows = {528u, 528u, 0u, 528u, 528u, 0u};
		expect_parity("e2b hd=256/512 swa_win=528 splitk seq560", *sg, c_win528, sc, 3e-3);
	}

	/* 2-slot batched decode (tests set_ple_tokens_batched + KV sharing + k_eq_v) */
	{
		Scenario sc;
		sc.max_seq = 128u;
		sc.max_slots = 2u;
		sc.prefill_chunk = 16u;
		sc.seq_len = 20u;
		sc.n_decode = 2u;
		sc.batched_tail = true;
		sc.path = MatmulPath::Auto;
		expect_parity("e2b hd=256/512 gguf batched2 decode", *sg, cg, sc, 3e-3);
		expect_parity("e2b hd=256/512 hf batched2 decode", *sh, ch, sc, 3e-3);
	}

	/* 3D per_layer_token_embd.weight parity on Metal (GGUF + HF) */
	{
		E2bSpec spec3d{};
		const fs::path g3d_path = td.path / "e2b_3d.gguf";
		const fs::path h3d_dir = td.path / "e2b_3d_hf";
		build_synthetic_e2b(spec3d, g3d_path, h3d_dir, /*tok_ple_3d=*/true);
		std::unique_ptr<ModelStore> sg3d, sh3d;
		ModelConfig cg3d, ch3d;
		open_gemma4(g3d_path, sg3d, cg3d);
		open_gemma4(h3d_dir, sh3d, ch3d);
		if (sg3d && sh3d) {
			Scenario sc;
			sc.max_seq = 64u;
			sc.prefill_chunk = 8u;
			sc.seq_len = 8u;
			sc.n_decode = 2u;
			sc.path = MatmulPath::Auto;
			expect_parity("e2b 3d-ple gguf auto", *sg3d, cg3d, sc, 2e-3);
			expect_parity("e2b 3d-ple hf auto", *sh3d, ch3d, sc, 2e-3);
		}
	}

	/* ScopePlan::disable_lookup on Metal: fresh solo, post-opt_on stale isolation,
	 * and mixed 2-slot batch (both before and after set_ple_tokens_batched). */
	{
		const std::vector<int32_t> prompt = {4, 7, 11, 15, 19, 23};
		auto cpu = create_cpu_backend();
		auto met = create_metal_backend(nullptr);
		CHECK(cpu && met, "create CPU & Metal backends for disable_lookup");
		CHECK(cpu->load_model(*sg, cg, 0u, cg.n_layers, true, true) == 0 &&
		              met->load_model(*sg, cg, 0u, cg.n_layers, true, true) == 0,
		      "load E2B for disable_lookup");
		KvPoolConfig kvc{};
		kvc.max_slots = 2u;
		kvc.max_seq_len = 64u;
		kvc.kv_type_k = KvCacheType::F16;
		kvc.kv_type_v = KvCacheType::F16;
		kvc.prefill_chunk = 16u;
		CHECK(cpu->alloc_state_paged(kvc) == 0 && met->alloc_state_paged(kvc) == 0,
		      "alloc paged state for disable_lookup");

		scope::ScopePlan off_plan{};
		off_plan.disable_lookup = true;

		/* 1. Fresh solo run with disable_lookup=true and NO set_ple_tokens_slot call. */
		auto run_solo = [&](ComputeBackend &be, const scope::ScopePlan *plan, bool call_ple,
		                    std::vector<float> &out) {
			CHECK(be.scope_capability() != nullptr, "ScopeCapability expected");
			be.scope_capability()->set_scope_context(plan, nullptr);
			be.reset_slot(0u);
			BatchItem bi{0u, static_cast<uint32_t>(prompt.size() - 1u)};
			CHECK(be.reserve_batch_kv_blocks(&bi, 1u) == 0, "dl solo reserve");
			if (call_ple) {
				CHECK(be.set_ple_tokens_slot(
					      0u, prompt.data(), 0u,
					      static_cast<uint32_t>(prompt.size())) == 0,
				      "dl solo set_ple");
			}
			CHECK(be.embed_tokens(prompt.data(),
			                      static_cast<uint32_t>(prompt.size())) == 0,
			      "dl solo embed");
			CHECK(be.run_layer_range_slot(0u, cg.n_layers, 0u, 0u,
			                              static_cast<uint32_t>(prompt.size())) == 0,
			      "dl solo run");
			out.resize(cg.vocab_size);
			CHECK(be.final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true,
			                                out.data()) == 0,
			      "dl solo head");
		};

		std::vector<float> cpu_off, met_off_fresh, cpu_on, met_on, met_off_after;
		run_solo(*cpu, &off_plan, false, cpu_off);
		run_solo(*met, &off_plan, false, met_off_fresh);
		const double fresh_diff =
			max_abs(cpu_off, met_off_fresh) / std::max(1.0, ref_peak(cpu_off));
		std::printf("  %-48s norm_diff=%.3e\n", "e2b metal disable_lookup fresh solo",
		            fresh_diff);
		CHECK(fresh_diff <= 2e-3, "Metal fresh disable_lookup matches CPU");

		/* 2. Run opt_on, then opt_off (both without set_ple and with set_ple under off_plan). */
		run_solo(*cpu, nullptr, true, cpu_on);
		run_solo(*met, nullptr, true, met_on);
		CHECK(max_abs(cpu_on, cpu_off) > 1e-3,
		      "E2B disable_lookup meaningfully ablates PLE");
		run_solo(*met, &off_plan, false, met_off_after);
		const double stale_diff =
			max_abs(met_off_fresh, met_off_after) / std::max(1.0, ref_peak(cpu_off));
		CHECK(stale_diff <= 1e-5, "Metal opt_off after opt_on does not reuse stale PLE");
		run_solo(*met, &off_plan, true, met_off_after);
		const double set_off_diff =
			max_abs(met_off_fresh, met_off_after) / std::max(1.0, ref_peak(cpu_off));
		CHECK(set_off_diff <= 1e-5,
		      "Metal set_ple_tokens_slot under disable_lookup resets armed state");
		/* Confirm stale state was disarmed: running opt_on without set_ple must fail -EINVAL. */
		auto *met_scope = met->scope_capability();
		CHECK(met_scope != nullptr, "ScopeCapability expected");
		met_scope->set_scope_context(nullptr, nullptr);
		met->reset_slot(0u);
		BatchItem bi_chk{0u, static_cast<uint32_t>(prompt.size() - 1u)};
		CHECK(met->reserve_batch_kv_blocks(&bi_chk, 1u) == 0 &&
		              met->embed_tokens(prompt.data(),
		                                static_cast<uint32_t>(prompt.size())) == 0,
		      "dl disarm setup");
		CHECK(met->run_layer_range_slot(0u, cg.n_layers, 0u, 0u,
		                                static_cast<uint32_t>(prompt.size())) == -EINVAL,
		      "Metal opt_on after disable_lookup early return rejects stale PLE");

		/* 3. Mixed 2-slot decode batch: test BOTH scope bound BEFORE and AFTER set_ple_tokens_batched. */
		for (int bind_after : {0, 1}) {
			met_scope->set_scope_context(nullptr, nullptr);
			met->reset_slot(0u);
			met->reset_slot(1u);
			BatchItem p0{0u, 4u}, p1{1u, 4u};
			CHECK(met->reserve_batch_kv_blocks(&p0, 1u) == 0 &&
			              met->reserve_batch_kv_blocks(&p1, 1u) == 0,
			      "dl mixed reserve");
			met_scope->set_scope_context(&off_plan, nullptr);
			CHECK(met->embed_tokens(prompt.data(), 5u) == 0 &&
			              met->run_layer_range_slot(0u, cg.n_layers, 0u, 0u, 5u) == 0,
			      "dl mixed slot0 prefill off");
			met_scope->set_scope_context(nullptr, nullptr);
			CHECK(met->set_ple_tokens_slot(1u, prompt.data(), 0u, 5u) == 0 &&
			              met->embed_tokens(prompt.data(), 5u) == 0 &&
			              met->run_layer_range_slot(0u, cg.n_layers, 1u, 0u, 5u) == 0,
			      "dl mixed slot1 prefill on");
			const BatchItem mitems[2] = {{0u, 5u}, {1u, 5u}};
			const int32_t mtoks[2] = {prompt[5], prompt[5]};
			const scope::ScopePlan *mplans[2] = {&off_plan, nullptr};
			CHECK(met->reserve_batch_kv_blocks(mitems, 2u) == 0,
			      "dl mixed step reserve");
			if (!bind_after)
				met_scope->set_scope_context_batched(mplans, nullptr, 2u);
			CHECK(met->set_ple_tokens_batched(mitems, mtoks, 2u) == 0,
			      "dl mixed set_ple_tokens_batched");
			if (bind_after)
				met_scope->set_scope_context_batched(mplans, nullptr, 2u);
			CHECK(met->embed_tokens(mtoks, 2u) == 0, "dl mixed embed");
			CHECK(met->run_layer_range_batched(0u, cg.n_layers, mitems, 2u) == 0,
			      "dl mixed run_layer_range_batched");
			std::vector<float> mlogits(2u * cg.vocab_size);
			CHECK(met->final_norm_and_lm_head(2u, false, mlogits.data()) == 0,
			      "dl mixed head");
			std::vector<float> m0(mlogits.begin(), mlogits.begin() + cg.vocab_size);
			std::vector<float> m1(mlogits.begin() + cg.vocab_size, mlogits.end());
			const double d0 = max_abs(cpu_off, m0) / std::max(1.0, ref_peak(cpu_off));
			const double d1 = max_abs(cpu_on, m1) / std::max(1.0, ref_peak(cpu_on));
			std::printf("  %-48s off=%.3e on=%.3e\n",
			            bind_after ? "e2b metal mixed disable_lookup (bind-after)"
			                       : "e2b metal mixed disable_lookup (bind-before)",
			            d0, d1);
			CHECK(d0 <= 2e-3, "Metal mixed batch item0 (disable_lookup) matches CPU");
			CHECK(d1 <= 2e-3, "Metal mixed batch item1 (enabled) matches CPU");
			met_scope->set_scope_context_batched(nullptr, nullptr, 0u);
		}
	}

	/* DualGpuEngine: SingleMetal, LayerSplit valid/invalid, PrefillDecode, PrefillAccel, PrefixCache */
	std::vector<int32_t> p1(24u), p2(24u), p3(24u);
	for (size_t i = 0u; i < 24u; i++)
		p1[i] = static_cast<int32_t>(4u + (i * 5u + 1u) % (large.vocab - 4u));
	p2 = p1;
	p3 = p1;
	for (size_t i = 16u; i < 24u; i++) {
		p2[i] = static_cast<int32_t>(4u + (i * 7u + 2u) % (large.vocab - 4u));
		p3[i] = static_cast<int32_t>(4u + (i * 11u + 5u) % (large.vocab - 4u));
	}

	auto check_e2b_modes = [&](const char *tag, const fs::path &model_path) {
		EngineOptions base{};
		base.model_path = model_path.string();
		base.mode = ExecMode::SingleCpu;
		base.context_len = 128u;
		base.prefill_chunk = 16u;
		base.prefix_cache_slots = 0u;
		base.temperature = 0.0f;
		base.matmul_path = MatmulPath::Auto;

		std::string err;
		RunStats ref1, ref2, ref3;
		{
			DualGpuEngine eng;
			CHECK(eng.init(base, &err) == 0 &&
			              eng.generate(p1, 5u, ref1, nullptr, &err) == 0 &&
			              eng.generate(p2, 5u, ref2, nullptr, &err) == 0 &&
			              eng.generate(p3, 5u, ref3, nullptr, &err) == 0,
			      std::string(tag) + " SingleCpu: " + err);
			CHECK(ref1.generated_ids.size() == 5u, "E2B SingleCpu generated 5 tokens");
		}
		{
			EngineOptions sm = base;
			sm.mode = ExecMode::SingleMetal;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(sm, &err) == 0 &&
			              eng.generate(p1, 5u, st, nullptr, &err) == 0,
			      std::string(tag) + " SingleMetal: " + err);
			CHECK(st.generated_ids == ref1.generated_ids,
			      std::string(tag) + " SingleMetal matches SingleCpu");
		}
		{
			/* Invalid LayerSplit crossing KV-sharing boundary (split=3 > producer=2). */
			EngineOptions bad_ls = base;
			bad_ls.mode = ExecMode::LayerSplit;
			bad_ls.first_gpu = GpuChoice::Metal;
			bad_ls.second_gpu = GpuChoice::Cpu;
			bad_ls.split_layer = 3u;
			DualGpuEngine eng;
			CHECK(eng.init(bad_ls, &err) == -EINVAL,
			      std::string(tag) +
			              " invalid LayerSplit crossing KV sharing returns -EINVAL");
		}
		{
			/* Valid LayerSplit at split=2 (producers 2..3 and shared 4..5 all stay on Cpu). */
			EngineOptions ls = base;
			ls.mode = ExecMode::LayerSplit;
			ls.first_gpu = GpuChoice::Metal;
			ls.second_gpu = GpuChoice::Cpu;
			ls.split_layer = 2u;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(ls, &err) == 0 &&
			              eng.generate(p1, 5u, st, nullptr, &err) == 0,
			      std::string(tag) + " LayerSplit (Metal+Cpu, split=2): " + err);
			CHECK(st.generated_ids == ref1.generated_ids,
			      std::string(tag) + " LayerSplit matches SingleCpu");
		}
		for (int dir = 0; dir < 2; dir++) {
			EngineOptions pd = base;
			pd.mode = ExecMode::PrefillDecode;
			pd.prefill_gpu = (dir == 0) ? GpuChoice::Metal : GpuChoice::Cpu;
			pd.decode_gpu = (dir == 0) ? GpuChoice::Cpu : GpuChoice::Metal;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(pd, &err) == 0 &&
			              eng.generate(p1, 5u, st, nullptr, &err) == 0,
			      std::string(tag) + " PrefillDecode (dir=" + std::to_string(dir) +
			              "): " + err);
			CHECK(st.generated_ids == ref1.generated_ids,
			      std::string(tag) + " PrefillDecode matches SingleCpu");
		}
		{
			EngineOptions pa = base;
			pa.mode = ExecMode::PrefillAccel;
			pa.prefill_gpu = GpuChoice::Metal;
			pa.decode_gpu = GpuChoice::Cpu;
			pa.split_layer = 2u;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(pa, &err) == 0 &&
			              eng.generate(p1, 5u, st, nullptr, &err) == 0,
			      std::string(tag) + " PrefillAccel (Metal->Cpu): " + err);
			CHECK(st.generated_ids == ref1.generated_ids,
			      std::string(tag) + " PrefillAccel matches SingleCpu");
		}
		/* RAM + .cpx SSD PrefixCache with shared KV layers and host token PLE. */
		const fs::path cache_dir = td.path / (std::string("cpx_") + tag);
		EngineOptions cached = base;
		cached.mode = ExecMode::SingleMetal;
		cached.prefix_cache_slots = 4u;
		cached.prefix_cache_dir = cache_dir.string();
		cached.prefix_cache_disk_mb = 32u;
		{
			DualGpuEngine eng;
			GenerateRequest req1{};
			req1.prompt_ids = p1;
			req1.max_tokens = 5u;
			req1.prefix_checkpoint_pos = 16u;
			RunStats st1, st2;
			CHECK(eng.init(cached, &err) == 0 &&
			              eng.generate(req1, st1, nullptr, &err) == 0 &&
			              eng.generate(p2, 5u, st2, nullptr, &err) == 0,
			      std::string(tag) + " SingleMetal RAM PrefixCache: " + err);
			CHECK(st1.generated_ids == ref1.generated_ids,
			      std::string(tag) + " SingleMetal cached prompt matches SingleCpu");
			CHECK(st2.prefix_cache_hit && st2.cached_prompt_tokens == 16u,
			      std::string(tag) + " SingleMetal RAM PrefixCache hit == 16");
			CHECK(st2.generated_ids == ref2.generated_ids,
			      std::string(tag) +
			              " SingleMetal RAM PrefixCache p2 matches SingleCpu");
			eng.shutdown();
		}
		{
			DualGpuEngine eng2;
			RunStats st3;
			CHECK(eng2.init(cached, &err) == 0 &&
			              eng2.generate(p3, 5u, st3, nullptr, &err) == 0,
			      std::string(tag) + " SingleMetal .cpx SSD PrefixCache: " + err);
			CHECK(st3.prefix_cache_hit && st3.cached_prompt_tokens == 16u,
			      std::string(tag) + " SingleMetal .cpx SSD PrefixCache hit == 16");
			CHECK(eng2.prefix_cache_stats().disk_hits > 0u,
			      std::string(tag) + " SingleMetal .cpx disk_hits > 0");
			CHECK(st3.generated_ids == ref3.generated_ids,
			      std::string(tag) +
			              " SingleMetal .cpx SSD PrefixCache p3 matches SingleCpu");
		}
		std::printf("  %-48s greedy match (SingleMetal/LayerSplit/PrefillDecode/"
		            "PrefillAccel/PrefixCache)\n",
		            tag);
	};

	check_e2b_modes("e2b-gguf", gguf_lg);
	check_e2b_modes("e2b-hf", hf_lg);
}

void test_gemma4_26b_moe_metal()
{
	TempDir td("26b");
	Moe26bSpec spec;
	const fs::path gguf_path = td.path / "gemma4_26b.gguf";
	const fs::path hf_dir = td.path / "gemma4_26b_hf";
	build_synthetic_26b(spec, gguf_path, hf_dir);
	if (g_fails != 0)
		return;

	std::unique_ptr<ModelStore> sg, sh;
	ModelConfig cg, ch;
	open_gemma4(gguf_path, sg, cg);
	open_gemma4(hf_dir, sh, ch);
	if (g_fails != 0)
		return;

	/* Auto, Scalar, cross-format, and Scalar->Auto switch */
	{
		Scenario sc;
		sc.max_seq = 128u;
		sc.prefill_chunk = 20u;
		sc.seq_len = 24u;
		sc.n_decode = 2u;
		sc.path = MatmulPath::Auto;
		expect_parity("26b hd=256/512 gguf auto", *sg, cg, sc, 2e-3);
		expect_parity("26b hd=256/512 hf auto", *sh, ch, sc, 2e-3);

		sc.path = MatmulPath::Scalar;
		expect_parity("26b hd=256/512 gguf scalar", *sg, cg, sc, 1e-3);
		expect_parity("26b hd=256/512 hf scalar", *sh, ch, sc, 1e-3);

		auto m_g = create_metal_backend(nullptr);
		auto m_h = create_metal_backend(nullptr);
		CHECK(m_g && m_h, "create Metal backends for 26B Scalar->Auto switch");
		std::vector<float> out_g, out_h;
		CHECK(run_scenario(*m_g, *sg, cg, sc, out_g) &&
		              run_scenario(*m_h, *sh, ch, sc, out_h),
		      "run 26B Scalar baselines");
		const double cross_diff = max_abs(out_g, out_h) / std::max(1.0, ref_peak(out_g));
		std::printf("  %-48s norm_diff=%.3e\n", "26b hd=256/512 metal gguf vs hf",
		            cross_diff);
		CHECK(cross_diff <= 1e-4, "26B Metal GGUF matches HF");

		for (int kind = 0; kind < 2; kind++) {
			ComputeBackend *be = (kind == 0) ? m_g.get() : m_h.get();
			const ModelConfig &cfg = (kind == 0) ? cg : ch;
			const std::vector<float> &ref = (kind == 0) ? out_g : out_h;
			CHECK(be->set_matmul_path(MatmulPath::Auto) == 0,
			      "26B Scalar -> Auto switch");
			be->reset_slot(0u);
			std::vector<float> out_sw;
			CHECK(run_loaded_scenario_body(*be, cfg, sc, out_sw),
			      "26B post Scalar->Auto run");
			const double sw_diff = max_abs(ref, out_sw) / std::max(1.0, ref_peak(ref));
			std::printf("  %-48s norm_diff=%.3e\n",
			            kind == 0 ? "26b gguf Scalar->Auto switch"
			                      : "26b hf Scalar->Auto switch",
			            sw_diff);
			CHECK(sw_diff <= 2e-3, "26B Scalar->Auto matches Scalar");
		}
	}

	/* Split-K decode (seq_len = 560) */
	{
		Scenario sc;
		sc.max_seq = 1024u;
		sc.prefill_chunk = 64u;
		sc.seq_len = 560u;
		sc.n_decode = 2u;
		sc.path = MatmulPath::Auto;
		expect_parity("26b hd=256/512 gguf splitk seq560", *sg, cg, sc, 3e-3);
		expect_parity("26b hd=256/512 hf splitk seq560", *sh, ch, sc, 3e-3);
	}

	/* 2-slot batched decode */
	{
		Scenario sc;
		sc.max_seq = 128u;
		sc.max_slots = 2u;
		sc.prefill_chunk = 16u;
		sc.seq_len = 20u;
		sc.n_decode = 2u;
		sc.batched_tail = true;
		sc.path = MatmulPath::Auto;
		expect_parity("26b hd=256/512 gguf batched2 decode", *sg, cg, sc, 3e-3);
		expect_parity("26b hd=256/512 hf batched2 decode", *sh, ch, sc, 3e-3);
	}

	/* Scope routing capture parity */
	{
		auto cpu = create_cpu_backend();
		auto metal = create_metal_backend(nullptr);
		CHECK(cpu && metal, "create backends for 26B Scope routing");
		scope::ScopePlan plan{};
		plan.flags = scope::kScopeCaptureRouting;
		scope::ScopeStepCapture cap_cpu{}, cap_mtl{};

		Scenario sc;
		sc.max_seq = 64u;
		sc.prefill_chunk = 8u;
		sc.seq_len = 8u;
		sc.n_decode = 1u;
		sc.path = MatmulPath::Auto;

		CHECK(cpu->scope_capability() != nullptr && metal->scope_capability() != nullptr,
		      "ScopeCapability expected");
		cpu->scope_capability()->set_scope_context(&plan, &cap_cpu);
		metal->scope_capability()->set_scope_context(&plan, &cap_mtl);
		std::vector<float> o_cpu, o_mtl;
		CHECK(run_scenario(*cpu, *sh, ch, sc, o_cpu) &&
		              run_scenario(*metal, *sh, ch, sc, o_mtl),
		      "run 26B Scope routing capture");
		CHECK(cap_cpu.n_moe_layers == spec.n_layers &&
		              cap_mtl.n_moe_layers == spec.n_layers,
		      "26B Scope n_moe_layers == 4");
		CHECK(cap_cpu.expert_k == spec.top_k && cap_mtl.expert_k == spec.top_k,
		      "26B Scope expert_k == 2");
		CHECK(cap_cpu.expert_ids == cap_mtl.expert_ids,
		      "26B Scope Metal expert_ids match CPU");
		CHECK(cap_cpu.expert_shares == cap_mtl.expert_shares,
		      "26B Scope Metal expert_shares match CPU");
		std::printf("  %-48s n_moe=%u k=%u matched CPU\n", "26b scope parallel-moe routing",
		            cap_mtl.n_moe_layers, cap_mtl.expert_k);
	}

	/* DualGpuEngine modes on 26B-A4B (GGUF & HF) */
	std::vector<int32_t> prompt(24u);
	for (size_t i = 0u; i < prompt.size(); i++)
		prompt[i] = static_cast<int32_t>(4u + (i * 5u + 1u) % (spec.vocab - 4u));

	auto check_26b_modes = [&](const char *tag, const fs::path &model_path) {
		EngineOptions base{};
		base.model_path = model_path.string();
		base.mode = ExecMode::SingleCpu;
		base.context_len = 128u;
		base.prefill_chunk = 16u;
		base.prefix_cache_slots = 0u;
		base.temperature = 0.0f;
		base.matmul_path = MatmulPath::Auto;

		std::string err;
		RunStats ref;
		{
			DualGpuEngine eng;
			CHECK(eng.init(base, &err) == 0 &&
			              eng.generate(prompt, 5u, ref, nullptr, &err) == 0,
			      std::string(tag) + " SingleCpu: " + err);
			CHECK(ref.generated_ids.size() == 5u, "26B SingleCpu generated 5 tokens");
		}
		{
			EngineOptions sm = base;
			sm.mode = ExecMode::SingleMetal;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(sm, &err) == 0 &&
			              eng.generate(prompt, 5u, st, nullptr, &err) == 0,
			      std::string(tag) + " SingleMetal: " + err);
			CHECK(st.generated_ids == ref.generated_ids,
			      std::string(tag) + " SingleMetal matches SingleCpu");
		}
		{
			EngineOptions ls = base;
			ls.mode = ExecMode::LayerSplit;
			ls.first_gpu = GpuChoice::Metal;
			ls.second_gpu = GpuChoice::Cpu;
			ls.split_layer = 2u;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(ls, &err) == 0 &&
			              eng.generate(prompt, 5u, st, nullptr, &err) == 0,
			      std::string(tag) + " LayerSplit (Metal+Cpu): " + err);
			CHECK(st.generated_ids == ref.generated_ids,
			      std::string(tag) + " LayerSplit matches SingleCpu");
		}
		{
			EngineOptions es = base;
			es.mode = ExecMode::ExpertSplit;
			es.first_gpu = GpuChoice::Metal;
			es.second_gpu = GpuChoice::Cpu;
			es.expert_ratio = 0.5f;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(es, &err) == 0 &&
			              eng.generate(prompt, 5u, st, nullptr, &err) == 0,
			      std::string(tag) + " ExpertSplit (Metal+Cpu, ratio=0.5): " + err);
			CHECK(st.generated_ids == ref.generated_ids,
			      std::string(tag) + " ExpertSplit matches SingleCpu");
		}
		for (int dir = 0; dir < 2; dir++) {
			EngineOptions pd = base;
			pd.mode = ExecMode::PrefillDecode;
			pd.prefill_gpu = (dir == 0) ? GpuChoice::Metal : GpuChoice::Cpu;
			pd.decode_gpu = (dir == 0) ? GpuChoice::Cpu : GpuChoice::Metal;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(pd, &err) == 0 &&
			              eng.generate(prompt, 5u, st, nullptr, &err) == 0,
			      std::string(tag) + " PrefillDecode (dir=" + std::to_string(dir) +
			              "): " + err);
			CHECK(st.generated_ids == ref.generated_ids,
			      std::string(tag) + " PrefillDecode matches SingleCpu");
		}
		{
			EngineOptions pa = base;
			pa.mode = ExecMode::PrefillAccel;
			pa.prefill_gpu = GpuChoice::Metal;
			pa.decode_gpu = GpuChoice::Cpu;
			pa.split_layer = 2u;
			DualGpuEngine eng;
			RunStats st;
			CHECK(eng.init(pa, &err) == 0 &&
			              eng.generate(prompt, 5u, st, nullptr, &err) == 0,
			      std::string(tag) + " PrefillAccel (Metal->Cpu): " + err);
			CHECK(st.generated_ids == ref.generated_ids,
			      std::string(tag) + " PrefillAccel matches SingleCpu");
		}
		std::printf("  %-48s greedy match (SingleMetal/LayerSplit/ExpertSplit/"
		            "PrefillDecode/PrefillAccel)\n",
		            tag);
	};

	check_26b_modes("26b-gguf", gguf_path);
	check_26b_modes("26b-hf", hf_dir);
}

} /* namespace */

int main()
{
	@autoreleasepool {
		test_gemma4_e2b_metal_small_and_large();
		test_gemma4_26b_moe_metal();
	}
	std::printf("worst normalized diff: %.3e\n", g_worst);
	if (g_fails != 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_gemma4_metal\n");
	return 0;
}
