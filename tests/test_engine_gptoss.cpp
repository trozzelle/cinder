/*
 * Cinder: tests/test_engine_gptoss.cpp
 *
 * Unit & CPU reference oracle tests for OpenAI gpt-oss (ArchKind::GptOss):
 *   - GptOssSwiGlu math (upper-only gate clamp, symmetric up clamp, alpha=1.702, up_bias=1.0)
 *   - Virtual attention sink online softmax oracle
 *   - HF & GGUF config/tensor loaders, manifest validation (including negative error paths)
 *   - Harmony tokenizer EOG (<|return|> without hijacking <|end|>) & chat fallback
 *   - model_fit bounded alternating-SWA + routed expert-bias VRAM accounting
 *   - CpuRefBackend exactness across GGUF fused-interleaved, GGUF split, HF safetensors,
 *     and official HF 4D MXFP4 (*_blocks / *_scales) safetensors, plus DualGpuEngine
 *     SingleCpu / LayerSplit / ExpertSplit / PrefillDecode / PrefillAccel / PrefixCache.
 */
#include "backend.h"
#include "gguf.h"
#include "hf_config.h"
#include "json.h"
#include "kv_block_pool.h"
#include "model_config.h"
#include "model_fit.h"
#include "model_store.h"
#include "model_weight_manifest.h"
#include "quant_format.h"
#include "rope_math.h"
#include "scheduler.h"
#include "tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;
namespace fs = std::filesystem;

namespace
{

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,             \
			             std::string(msg).c_str());                                    \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() /
		       ("cinder_gptoss_" + tag + "_" + std::to_string(::getpid()));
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

struct MiniGgufWriter {
	std::vector<uint8_t> kv_buf;
	std::vector<uint8_t> ti_buf;
	std::vector<uint8_t> data_buf;
	uint64_t n_kv = 0u;
	uint64_t n_tensors = 0u;

	static void push_u32(std::vector<uint8_t> &b, uint32_t v)
	{
		for (int i = 0; i < 4; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void push_u64(std::vector<uint8_t> &b, uint64_t v)
	{
		for (int i = 0; i < 8; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void push_f32(std::vector<uint8_t> &b, float v)
	{
		uint32_t u = 0u;
		std::memcpy(&u, &v, 4u);
		push_u32(b, u);
	}
	static void push_str(std::vector<uint8_t> &b, const std::string &s)
	{
		push_u64(b, s.size());
		b.insert(b.end(), s.begin(), s.end());
	}

	void add_str(const std::string &k, const std::string &v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 8u);
		push_str(kv_buf, v);
		n_kv++;
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 4u);
		push_u32(kv_buf, v);
		n_kv++;
	}
	void add_f32(const std::string &k, float v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 6u);
		push_f32(kv_buf, v);
		n_kv++;
	}
	void add_str_arr(const std::string &k, const std::vector<std::string> &arr)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 9u);
		push_u32(kv_buf, 8u);
		push_u64(kv_buf, arr.size());
		for (const auto &s : arr)
			push_str(kv_buf, s);
		n_kv++;
	}
	void add_f32_tensor(const std::string &name, const std::vector<uint64_t> &dims,
	                    const std::vector<float> &vals)
	{
		while ((data_buf.size() % 32u) != 0u)
			data_buf.push_back(0u);
		const uint64_t off = data_buf.size();
		push_str(ti_buf, name);
		push_u32(ti_buf, static_cast<uint32_t>(dims.size()));
		for (uint64_t d : dims)
			push_u64(ti_buf, d);
		push_u32(ti_buf, 0u); /* GGML_TYPE_F32 */
		push_u64(ti_buf, off);
		const auto *raw = reinterpret_cast<const uint8_t *>(vals.data());
		data_buf.insert(data_buf.end(), raw, raw + vals.size() * sizeof(float));
		n_tensors++;
	}
	bool write(const fs::path &path) const
	{
		std::vector<uint8_t> out;
		out.insert(out.end(), {'G', 'G', 'U', 'F'});
		push_u32(out, 3u);
		push_u64(out, n_tensors);
		push_u64(out, n_kv);
		out.insert(out.end(), kv_buf.begin(), kv_buf.end());
		out.insert(out.end(), ti_buf.begin(), ti_buf.end());
		while ((out.size() % 32u) != 0u)
			out.push_back(0u);
		out.insert(out.end(), data_buf.begin(), data_buf.end());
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

void sf_add_u8(std::vector<SfTensor> &v, const std::string &name,
               const std::vector<uint64_t> &shape, const std::vector<uint8_t> &vals)
{
	SfTensor t{name, "U8", shape, vals};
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

void write_text_file(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

std::vector<float> det_vec(size_t n, uint32_t seed, float scale = 0.12f)
{
	std::vector<float> v(n);
	uint32_t s = seed ? seed : 1u;
	for (size_t i = 0u; i < n; i++) {
		s ^= s << 13;
		s ^= s >> 17;
		s ^= s << 5;
		v[i] = (static_cast<float>(s & 0xFFFFu) / 32768.0f - 1.0f) * scale;
	}
	return v;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 1e9f;
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

/* Quantize [E, R, K] floats to OCP MXFP4: 4D blocks [E, R, K/32, 16] U8 + 3D scales [E, R, K/32] U8. */
void quantize_mxfp4_3d(const std::vector<float> &src, uint32_t E, uint32_t R, uint32_t K,
                       std::vector<uint8_t> &blocks_out, std::vector<uint8_t> &scales_out)
{
	static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
	const uint32_t G = K / 32u;
	blocks_out.assign(static_cast<size_t>(E) * R * G * 16u, 0u);
	scales_out.assign(static_cast<size_t>(E) * R * G, 127u);

	auto encode_nibble = [](float v) -> uint8_t {
		const uint8_t sign = (v < 0.0f) ? 8u : 0u;
		const float av = std::fabs(v);
		uint8_t best = 0u;
		float best_err = std::fabs(av - kE2M1[0]);
		for (uint8_t i = 1u; i < 8u; i++) {
			const float err = std::fabs(av - kE2M1[i]);
			if (err < best_err) {
				best_err = err;
				best = i;
			}
		}
		return static_cast<uint8_t>(sign | best);
	};

	for (uint32_t e = 0u; e < E; e++) {
		for (uint32_t r = 0u; r < R; r++) {
			const float *row = src.data() + (static_cast<size_t>(e) * R + r) * K;
			for (uint32_t g = 0u; g < G; g++) {
				const float *blk = row + static_cast<size_t>(g) * 32u;
				float amax = 0.0f;
				for (uint32_t i = 0u; i < 32u; i++)
					amax = std::max(amax, std::fabs(blk[i]));
				int exp2_i = 0;
				if (amax > 0.0f)
					exp2_i =
						static_cast<int>(std::ceil(std::log2(amax / 6.0f)));
				const int e8m0_i = std::clamp(exp2_i + 127, 1, 254);
				const uint8_t e8m0 = static_cast<uint8_t>(e8m0_i);
				const float scale = std::ldexp(1.0f, e8m0_i - 127);
				const float inv_s = 1.0f / scale;
				const size_t s_idx = (static_cast<size_t>(e) * R + r) * G + g;
				scales_out[s_idx] = e8m0;
				uint8_t *dst = blocks_out.data() + s_idx * 16u;
				for (uint32_t j = 0u; j < 16u; j++) {
					const uint8_t lo = encode_nibble(blk[2u * j] * inv_s);
					const uint8_t hi = encode_nibble(blk[2u * j + 1u] * inv_s);
					dst[j] = static_cast<uint8_t>((lo & 0x0Fu) |
					                              ((hi & 0x0Fu) << 4));
				}
			}
		}
	}
}

void test_gptoss_math()
{
	/* 1. GptOssSwiGlu: gate clamped from above only, up clamped symmetrically [-L, L]. */
	{
		const float L = 7.0f, alpha = 1.702f, ub = 1.0f;
		/* Large positive gate & up: both clamped to +7 */
		const float y_pos = gpt_oss_swiglu_f32(20.0f, 20.0f, L, alpha, ub);
		const float ref_pos = (7.0f / (1.0f + std::exp(-alpha * 7.0f))) * (7.0f + 1.0f);
		CHECK(std::fabs(y_pos - ref_pos) < 1e-6f, "gpt_oss_swiglu_f32 upper clamp");

		/* Large negative gate is NOT clamped; large negative up IS clamped to -7 */
		const float y_neg = gpt_oss_swiglu_f32(-12.0f, -20.0f, L, alpha, ub);
		const float ref_neg =
			(-12.0f / (1.0f + std::exp(-alpha * (-12.0f)))) * (-7.0f + 1.0f);
		const float wrong_clamped =
			(-7.0f / (1.0f + std::exp(-alpha * (-7.0f)))) * (-7.0f + 1.0f);
		CHECK(std::fabs(y_neg - ref_neg) < 1e-6f,
		      "gpt_oss_swiglu_f32 leaves negative gate unclamped");
		CHECK(std::fabs(y_neg - wrong_clamped) > 1e-5f,
		      "gpt_oss_swiglu_f32 differs from symmetric gate clamp");

		/* limit == 0 disables clamping */
		const float y_nolim = gpt_oss_swiglu_f32(10.0f, 10.0f, 0.0f, alpha, ub);
		const float ref_nolim =
			(10.0f / (1.0f + std::exp(-alpha * 10.0f))) * (10.0f + 1.0f);
		CHECK(std::fabs(y_nolim - ref_nolim) < 1e-5f, "gpt_oss_swiglu_f32 limit==0");
	}

	/* 2. Attention sink online softmax matches explicit virtual key (score=s_h, V=0). */
	{
		const float scores[4] = {-1.2f, 0.4f, 2.1f, -0.3f};
		const float vals[4] = {1.5f, -0.7f, 3.2f, 0.9f};
		for (float s_h : {-50.0f, 0.0f, 2.5f, 40.0f}) {
			/* Full softmax with virtual 5th key (score=s_h, value=0) */
			float m_full = s_h;
			for (float sc : scores)
				m_full = std::max(m_full, sc);
			float l_full = std::exp(s_h - m_full);
			float o_full = 0.0f;
			for (int i = 0; i < 4; i++) {
				const float e = std::exp(scores[i] - m_full);
				l_full += e;
				o_full += e * vals[i];
			}
			o_full /= l_full;

			/* Online softmax folding sink once at the end */
			float m = -1e30f, l = 0.0f, o = 0.0f;
			for (int i = 0; i < 4; i++) {
				const float m_new = std::max(m, scores[i]);
				const float a = std::exp(m - m_new);
				const float e = std::exp(scores[i] - m_new);
				o = o * a + e * vals[i];
				l = l * a + e;
				m = m_new;
			}
			const float m_new = std::max(m, s_h);
			const float a = std::exp(m - m_new);
			o = (o * a) / (l * a + std::exp(s_h - m_new));
			CHECK(std::fabs(o - o_full) < 1e-6f,
			      "online attention sink matches virtual key");
		}
	}
}

void test_gptoss_loaders_manifest_tokenizer_fit()
{
	/* 1. HF config.json parsing (gpt_oss, alternating SWA default & explicit layer_types) */
	{
		JsonValue j = JsonValue::make_object();
		j["model_type"] = "gpt_oss";
		j["vocab_size"] = 201088;
		j["num_hidden_layers"] = 24;
		j["hidden_size"] = 2880;
		j["intermediate_size"] = 2880;
		j["num_attention_heads"] = 64;
		j["num_key_value_heads"] = 8;
		j["head_dim"] = 64;
		j["max_position_embeddings"] = 131072;
		j["rms_norm_eps"] = 1e-5;
		j["rope_theta"] = 150000.0;
		j["sliding_window"] = 128;
		j["num_local_experts"] = 32;
		j["experts_per_token"] = 4;
		j["swiglu_limit"] = 7.0;
		JsonValue rs = JsonValue::make_object();
		rs["rope_type"] = "yarn";
		rs["factor"] = 32.0;
		rs["original_max_position_embeddings"] = 4096;
		rs["beta_fast"] = 32.0;
		rs["beta_slow"] = 1.0;
		j["rope_scaling"] = std::move(rs);

		ModelConfig cfg{};
		std::string err;
		CHECK(hf_parse_model_config_json(j, cfg, &err) == 0,
		      "hf_parse gpt_oss config: " + err);
		CHECK(cfg.arch == ArchKind::GptOss, "arch == GptOss");
		CHECK(cfg.rope_neox, "gpt_oss uses NeoX RoPE");
		CHECK(cfg.has_attn_sinks, "gpt_oss sets has_attn_sinks");
		CHECK(cfg.moe_softmax_after_topk, "gpt_oss sets moe_softmax_after_topk");
		CHECK(cfg.moe_router_bias_pre_gate, "gpt_oss sets moe_router_bias_pre_gate");
		CHECK(cfg.ffn_act == FfnActivation::GptOssSwiGlu, "gpt_oss sets GptOssSwiGlu");
		CHECK(std::fabs(cfg.swiglu_limit - 7.0f) < 1e-6f, "swiglu_limit == 7.0");
		CHECK(std::fabs(cfg.swiglu_alpha - 1.702f) < 1e-6f, "swiglu_alpha == 1.702");
		CHECK(std::fabs(cfg.swiglu_up_bias - 1.0f) < 1e-6f, "swiglu_up_bias == 1.0");
		CHECK(cfg.n_experts == 32u && cfg.n_experts_used == 4u && cfg.d_ff_expert == 2880u,
		      "gpt_oss MoE counts");
		CHECK(cfg.rope_scaling.type == RopeScalingType::Yarn, "gpt_oss YaRN scaling");
		CHECK(cfg.layer_sliding_windows.size() == 24u, "default alternating SWA length");
		for (uint32_t l = 0u; l < 24u; l++) {
			CHECK(cfg.layer_sliding_window(l) == ((l & 1u) == 0u ? 128u : 0u),
			      "default alternating SWA pattern even=128 odd=0");
		}

		/* Negative swiglu_limit rejected */
		j["swiglu_limit"] = -1.0;
		ModelConfig bad_cfg{};
		CHECK(hf_parse_model_config_json(j, bad_cfg, &err) == -EINVAL,
		      "negative swiglu_limit rejected");

		/* model_fit checks */
		CHECK(std::string(fit_arch_name(ArchKind::GptOss)) == "gpt-oss",
		      "fit_arch_name(GptOss)");

		class DummyGptOssStore : public ModelStore
		{
		public:
			TensorView fake_bias{};
			DummyGptOssStore()
			{
				fake_bias.name = "blk.0.ffn_gate_up_exps.bias";
				fake_bias.type = GgmlType::F32;
				fake_bias.ndims = 2u;
				fake_bias.dims[0] = 5760u;
				fake_bias.dims[1] = 32u;
				fake_bias.nbytes = 5760u * 32u * 4u;
				fake_bias.bundle = weight_bundle_from_tensor_view(fake_bias);
			}
			bool is_open() const override
			{
				return true;
			}
			size_t file_size() const override
			{
				return fake_bias.nbytes;
			}
			size_t shard_count() const override
			{
				return 1u;
			}
			int parse_model_config(ModelConfig &, std::string *) const override
			{
				return -ENOTSUP;
			}
			int resolve_tokenizer_source(TokenizerSource &, std::string *) const override
			{
				return -ENOTSUP;
			}
			const TensorView *find_tensor(const std::string &n) const override
			{
				return (n == fake_bias.name) ? &fake_bias : nullptr;
			}
			void for_each_tensor(
				const std::function<void(const std::string &, const TensorView &)>
					&fn) const override
			{
				fn(fake_bias.name, fake_bias);
			}
			int materialize_tensor(const TensorView &, std::vector<uint8_t> &,
			                       const uint8_t **, size_t *,
			                       std::string *) const override
			{
				return -ENOTSUP;
			}
		};
		DummyGptOssStore ds;
		ModelFootprint fp{};
		CHECK(inspect_model_footprint_store(ds, cfg, KvCacheType::F16, KvCacheType::F16,
		                                    fp) == 0,
		      "model_fit gpt-oss-20b footprint");
		const uint64_t row_b = 8ull * (128ull + 128ull);
		CHECK(fp.kv_bytes_per_token == 12ull * row_b,
		      "gpt-oss-20b charges kv_bytes_per_token only for 12 full layers");
		const uint64_t rblks =
			KvBlockPool::swa_ring_blocks_for(128u, 131072u, kDefaultPrefillChunk);
		CHECK(fp.recurrent_state_per_slot == 12ull * rblks * kKvBlockSize * row_b,
		      "gpt-oss-20b bounds 12 SWA layers in recurrent_state_per_slot");
		CHECK(fp.routed_expert_bytes == ds.fake_bias.nbytes,
		      "expert biases counted inside routed_expert_bytes");
	}

	/* 2. hf_map_to_canonical tensor name mappings */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::GptOss;
		std::string canon;
		CHECK(hf_map_to_canonical("layers.0.self_attn.sinks", cfg, canon) &&
		              canon == "blk.0.attn_sinks.weight",
		      "map self_attn.sinks");
		CHECK(hf_map_to_canonical("layers.2.mlp.router.weight", cfg, canon) &&
		              canon == "blk.2.ffn_gate_inp.weight",
		      "map mlp.router.weight");
		CHECK(hf_map_to_canonical("layers.2.mlp.router.bias", cfg, canon) &&
		              canon == "blk.2.ffn_gate_inp.bias",
		      "map mlp.router.bias");
		CHECK(hf_map_to_canonical("layers.1.mlp.experts.gate_up_proj.weight", cfg, canon) &&
		              canon == "blk.1.ffn_gate_up_exps.weight",
		      "map mlp.experts.gate_up_proj.weight");
		CHECK(hf_map_to_canonical("layers.1.mlp.experts.gate_up_proj_bias", cfg, canon) &&
		              canon == "blk.1.ffn_gate_up_exps.bias",
		      "map mlp.experts.gate_up_proj_bias");
		CHECK(hf_map_to_canonical("layers.1.mlp.experts.down_proj_bias", cfg, canon) &&
		              canon == "blk.1.ffn_down_exps.bias",
		      "map mlp.experts.down_proj_bias");
		CHECK(hf_map_to_canonical("layers.1.mlp.switch_mlp.gate_proj.bias", cfg, canon) &&
		              canon == "blk.1.ffn_gate_exps.bias",
		      "map mlp.switch_mlp.gate_proj.bias");
		CHECK(hf_map_to_canonical("layers.1.mlp.switch_mlp.up_proj.bias", cfg, canon) &&
		              canon == "blk.1.ffn_up_exps.bias",
		      "map mlp.switch_mlp.up_proj.bias");
		CHECK(hf_map_to_canonical("layers.1.mlp.switch_mlp.down_proj.bias", cfg, canon) &&
		              canon == "blk.1.ffn_down_exps.bias",
		      "map mlp.switch_mlp.down_proj.bias");
		int32_t exp_idx = -1;
		std::string exp_kind;
		uint32_t exp_layer = 99u;
		CHECK(hf_map_to_canonical("layers.1.mlp.experts.3.gate_up_proj.weight", cfg, canon,
		                          &exp_idx, &exp_kind, &exp_layer) &&
		              canon == "blk.1.ffn_gate_up_exps.weight" && exp_idx == 3 &&
		              exp_kind == "gate_up" && exp_layer == 1u,
		      "map per-expert mlp.experts.{e}.gate_up_proj.weight");

		/* Reject experts_per_token > num_local_experts in config.json */
		JsonValue bad_moe;
		std::string bad_moe_err;
		CHECK(json_parse(R"({
			"model_type": "gpt_oss",
			"vocab_size": 201088,
			"hidden_size": 2880,
			"intermediate_size": 2880,
			"num_hidden_layers": 2,
			"num_attention_heads": 64,
			"num_key_value_heads": 8,
			"head_dim": 64,
			"num_local_experts": 4,
			"experts_per_token": 8
		})",
		                 bad_moe, &bad_moe_err) == 0,
		      "parse bad_moe json");
		ModelConfig bad_moe_cfg;
		CHECK(hf_parse_model_config_json(bad_moe, bad_moe_cfg, &bad_moe_err) == -EINVAL,
		      "reject experts_per_token > num_local_experts");

		/* Leading dense layer (blk.0 dense, blk.1 fused MoE) must preserve interleaved=true */
		TensorView dummy_gu{};
		dummy_gu.name = "blk.1.ffn_gate_up_exps.weight";
		ModelConfig lead_cfg = cfg;
		lead_cfg.n_layers = 2u;
		lead_cfg.moe_gate_up_interleaved = false;
		hf_reconcile_gptoss_moe_layout(
			[&](const std::string &name) -> const TensorView * {
				return (name == "blk.1.ffn_gate_up_exps.weight") ? &dummy_gu
			                                                         : nullptr;
			},
			lead_cfg);
		CHECK(lead_cfg.moe_gate_up_interleaved, "leading dense layer + blk.1 fused gate_up "
		                                        "preserves moe_gate_up_interleaved");

		/* Split MoE on blk.1 clears moe_gate_up_interleaved */
		TensorView dummy_g{};
		dummy_g.name = "blk.1.ffn_gate_exps.weight";
		hf_reconcile_gptoss_moe_layout(
			[&](const std::string &name) -> const TensorView * {
				return (name == "blk.1.ffn_gate_exps.weight") ? &dummy_g : nullptr;
			},
			lead_cfg);
		CHECK(!lead_cfg.moe_gate_up_interleaved,
		      "leading dense layer + blk.1 split gate clears moe_gate_up_interleaved");
	}

	/* 3. Harmony tokenizer EOG (<|return|> stops, <|end|> is NOT EOG) & chat fallback */
	{
		TempDir td("tok");
		JsonValue tok_json = JsonValue::make_object();
		JsonValue model = JsonValue::make_object();
		model["type"] = "BPE";
		JsonValue vocab = JsonValue::make_object();
		vocab["hello"] = 0;
		vocab["world"] = 1;
		vocab["<|endoftext|>"] = 2;
		vocab["<|return|>"] = 3;
		vocab["<|end|>"] = 4;
		vocab["<|start|>"] = 5;
		vocab["<|message|>"] = 6;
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
		add_sp(2, "<|endoftext|>");
		add_sp(3, "<|return|>");
		add_sp(4, "<|end|>");
		add_sp(5, "<|start|>");
		add_sp(6, "<|message|>");
		tok_json["added_tokens"] = std::move(added);
		write_text_file(td.path / "tokenizer.json", json_stringify(tok_json));

		Tokenizer tok;
		std::string err;
		CHECK(tok.load_from_hf_json(td.path.string(), &err) == 0,
		      "load Harmony tokenizer: " + err);
		CHECK(tok.is_eos(2), "<|endoftext|> is EOG");
		CHECK(tok.is_eos(3), "<|return|> is EOG");
		CHECK(!tok.is_eos(4),
		      "<|end|> is NOT auto-registered as EOG when Harmony <|return|> is present");

		const std::string prompt =
			tok.format_chat_prompt(ArchKind::GptOss, "hello", "be concise");
		CHECK(prompt == "<|start|>system<|message|>be concise<|end|>"
		                "<|start|>user<|message|>hello<|end|><|start|>assistant",
		      "Harmony single-turn fallback: " + prompt);
	}
}

struct SynthGptOss {
	uint32_t n_layers = 2u;
	uint32_t d_model = 64u;
	uint32_t d_ff_exp = 32u;
	uint32_t n_heads = 4u;
	uint32_t n_kv_heads = 2u;
	uint32_t head_dim = 32u;
	uint32_t n_experts = 4u;
	uint32_t n_experts_used = 2u;
	uint32_t vocab = 32u;
	uint32_t sliding_window = 4u;
	uint32_t max_seq = 128u;
	float swiglu_limit = 7.0f;

	std::vector<float> emb, out_norm, lm_head;
	struct Layer {
		std::vector<float> attn_norm, ffn_norm;
		std::vector<float> wq, wk, wv, wo;
		std::vector<float> bq, bk, bv, bo;
		std::vector<float> sinks;
		std::vector<float> router_w, router_b;
		/* [E, d_ff_exp, d_model] and biases [E, d_ff_exp] */
		std::vector<float> gate_w, up_w, down_w;
		std::vector<float> gate_b, up_b, down_b;
	};
	std::vector<Layer> layers;

	explicit SynthGptOss(uint32_t seed = 3100u)
	{
		emb = det_vec(static_cast<size_t>(vocab) * d_model, seed + 1u, 0.20f);
		out_norm.assign(d_model, 1.0f);
		lm_head = det_vec(static_cast<size_t>(vocab) * d_model, seed + 2u, 0.20f);
		/* Neutralize EOG rows (1=<|endoftext|>, 2=<|return|>) so greedy runs all steps. */
		for (uint32_t eid : {1u, 2u}) {
			std::fill(lm_head.begin() + static_cast<size_t>(eid) * d_model,
			          lm_head.begin() + static_cast<size_t>(eid + 1u) * d_model, 0.0f);
		}
		const uint32_t qdim = n_heads * head_dim;
		const uint32_t kvdim = n_kv_heads * head_dim;
		layers.resize(n_layers);
		for (uint32_t l = 0u; l < n_layers; l++) {
			Layer &lw = layers[l];
			const uint32_t b = seed + 100u * (l + 1u);
			lw.attn_norm.assign(d_model, 1.0f);
			lw.ffn_norm.assign(d_model, 1.0f);
			lw.wq = det_vec(static_cast<size_t>(qdim) * d_model, b + 1u);
			lw.wk = det_vec(static_cast<size_t>(kvdim) * d_model, b + 2u);
			lw.wv = det_vec(static_cast<size_t>(kvdim) * d_model, b + 3u);
			lw.wo = det_vec(static_cast<size_t>(d_model) * qdim, b + 4u);
			lw.bq = det_vec(qdim, b + 5u, 0.05f);
			lw.bk = det_vec(kvdim, b + 6u, 0.05f);
			lw.bv = det_vec(kvdim, b + 7u, 0.05f);
			lw.bo = det_vec(d_model, b + 8u, 0.05f);
			lw.sinks.resize(n_heads);
			for (uint32_t h = 0u; h < n_heads; h++)
				lw.sinks[h] = -0.5f + 0.9f * static_cast<float>(h) +
				              0.3f * static_cast<float>(l);
			lw.router_w =
				det_vec(static_cast<size_t>(n_experts) * d_model, b + 9u, 0.25f);
			lw.router_b = det_vec(n_experts, b + 10u, 0.35f);
			lw.gate_w = det_vec(static_cast<size_t>(n_experts) * d_ff_exp * d_model,
			                    b + 11u, 0.25f);
			lw.up_w = det_vec(static_cast<size_t>(n_experts) * d_ff_exp * d_model,
			                  b + 12u, 0.25f);
			lw.down_w = det_vec(static_cast<size_t>(n_experts) * d_model * d_ff_exp,
			                    b + 13u, 0.25f);
			lw.gate_b =
				det_vec(static_cast<size_t>(n_experts) * d_ff_exp, b + 14u, 0.30f);
			lw.up_b =
				det_vec(static_cast<size_t>(n_experts) * d_ff_exp, b + 15u, 0.30f);
			lw.down_b =
				det_vec(static_cast<size_t>(n_experts) * d_model, b + 16u, 0.20f);
		}
	}

	std::vector<float> make_interleaved_gate_up_w(const Layer &lw) const
	{
		std::vector<float> out(static_cast<size_t>(n_experts) * 2u * d_ff_exp * d_model);
		for (uint32_t e = 0u; e < n_experts; e++) {
			for (uint32_t j = 0u; j < d_ff_exp; j++) {
				const float *gr = lw.gate_w.data() +
				                  (static_cast<size_t>(e) * d_ff_exp + j) * d_model;
				const float *ur = lw.up_w.data() +
				                  (static_cast<size_t>(e) * d_ff_exp + j) * d_model;
				float *dg =
					out.data() +
					(static_cast<size_t>(e) * 2u * d_ff_exp + 2u * j) * d_model;
				float *du = out.data() +
				            (static_cast<size_t>(e) * 2u * d_ff_exp + 2u * j + 1u) *
				                    d_model;
				std::memcpy(dg, gr, d_model * sizeof(float));
				std::memcpy(du, ur, d_model * sizeof(float));
			}
		}
		return out;
	}

	std::vector<float> make_interleaved_gate_up_b(const Layer &lw) const
	{
		std::vector<float> out(static_cast<size_t>(n_experts) * 2u * d_ff_exp);
		for (uint32_t e = 0u; e < n_experts; e++) {
			for (uint32_t j = 0u; j < d_ff_exp; j++) {
				out[static_cast<size_t>(e) * 2u * d_ff_exp + 2u * j] =
					lw.gate_b[static_cast<size_t>(e) * d_ff_exp + j];
				out[static_cast<size_t>(e) * 2u * d_ff_exp + 2u * j + 1u] =
					lw.up_b[static_cast<size_t>(e) * d_ff_exp + j];
			}
		}
		return out;
	}

	bool write_gguf(const fs::path &path, bool fused_interleaved, bool omit_sinks = false,
	                bool bad_exp_bias_shape = false) const
	{
		MiniGgufWriter g;
		g.add_str("general.architecture", "gpt-oss");
		g.add_u32("gpt-oss.context_length", max_seq);
		g.add_u32("gpt-oss.embedding_length", d_model);
		g.add_u32("gpt-oss.block_count", n_layers);
		g.add_u32("gpt-oss.feed_forward_length", d_ff_exp);
		g.add_u32("gpt-oss.expert_count", n_experts);
		g.add_u32("gpt-oss.expert_used_count", n_experts_used);
		g.add_u32("gpt-oss.attention.head_count", n_heads);
		g.add_u32("gpt-oss.attention.head_count_kv", n_kv_heads);
		g.add_u32("gpt-oss.attention.key_length", head_dim);
		g.add_u32("gpt-oss.attention.sliding_window", sliding_window);
		g.add_f32("gpt-oss.attention.layer_norm_rms_epsilon", 1e-5f);
		g.add_f32("gpt-oss.rope.freq_base", 150000.0f);
		g.add_f32("gpt-oss.swiglu_limit", swiglu_limit);
		g.add_str("gpt-oss.rope.scaling.type", "yarn");
		g.add_f32("gpt-oss.rope.scaling.factor", 4.0f);
		g.add_u32("gpt-oss.rope.scaling.original_context_length", 32u);
		g.add_str("tokenizer.ggml.model", "gpt2");
		std::vector<std::string> toks(vocab);
		for (uint32_t i = 0u; i < vocab; i++)
			toks[i] = "t" + std::to_string(i);
		toks[1] = "<|endoftext|>";
		toks[2] = "<|return|>";
		toks[3] = "<|end|>";
		g.add_str_arr("tokenizer.ggml.tokens", toks);
		g.add_u32("tokenizer.ggml.eos_token_id", 1u);

		g.add_f32_tensor("token_embd.weight", {d_model, vocab}, emb);
		g.add_f32_tensor("output_norm.weight", {d_model}, out_norm);
		g.add_f32_tensor("output.weight", {d_model, vocab}, lm_head);

		const uint32_t qdim = n_heads * head_dim;
		const uint32_t kvdim = n_kv_heads * head_dim;
		for (uint32_t l = 0u; l < n_layers; l++) {
			const Layer &lw = layers[l];
			const std::string p = "blk." + std::to_string(l) + ".";
			g.add_f32_tensor(p + "attn_norm.weight", {d_model}, lw.attn_norm);
			g.add_f32_tensor(p + "ffn_norm.weight", {d_model}, lw.ffn_norm);
			g.add_f32_tensor(p + "attn_q.weight", {d_model, qdim}, lw.wq);
			g.add_f32_tensor(p + "attn_k.weight", {d_model, kvdim}, lw.wk);
			g.add_f32_tensor(p + "attn_v.weight", {d_model, kvdim}, lw.wv);
			g.add_f32_tensor(p + "attn_output.weight", {qdim, d_model}, lw.wo);
			g.add_f32_tensor(p + "attn_q.bias", {qdim}, lw.bq);
			g.add_f32_tensor(p + "attn_k.bias", {kvdim}, lw.bk);
			g.add_f32_tensor(p + "attn_v.bias", {kvdim}, lw.bv);
			g.add_f32_tensor(p + "attn_output.bias", {d_model}, lw.bo);
			if (!omit_sinks)
				g.add_f32_tensor(p + "attn_sinks.weight", {n_heads}, lw.sinks);
			g.add_f32_tensor(p + "ffn_gate_inp.weight", {d_model, n_experts},
			                 lw.router_w);
			g.add_f32_tensor(p + "ffn_gate_inp.bias", {n_experts}, lw.router_b);
			if (fused_interleaved) {
				g.add_f32_tensor(p + "ffn_gate_up_exps.weight",
				                 {d_model, 2u * d_ff_exp, n_experts},
				                 make_interleaved_gate_up_w(lw));
				if (bad_exp_bias_shape && l == 0u) {
					std::vector<float> bad_b(static_cast<size_t>(n_experts) *
					                                 (2u * d_ff_exp + 1u),
					                         0.0f);
					g.add_f32_tensor(p + "ffn_gate_up_exps.bias",
					                 {2u * d_ff_exp + 1u, n_experts}, bad_b);
				} else {
					g.add_f32_tensor(p + "ffn_gate_up_exps.bias",
					                 {2u * d_ff_exp, n_experts},
					                 make_interleaved_gate_up_b(lw));
				}
			} else {
				g.add_f32_tensor(p + "ffn_gate_exps.weight",
				                 {d_model, d_ff_exp, n_experts}, lw.gate_w);
				g.add_f32_tensor(p + "ffn_up_exps.weight",
				                 {d_model, d_ff_exp, n_experts}, lw.up_w);
				g.add_f32_tensor(p + "ffn_gate_exps.bias", {d_ff_exp, n_experts},
				                 lw.gate_b);
				g.add_f32_tensor(p + "ffn_up_exps.bias", {d_ff_exp, n_experts},
				                 lw.up_b);
			}
			g.add_f32_tensor(p + "ffn_down_exps.weight", {d_ff_exp, d_model, n_experts},
			                 lw.down_w);
			g.add_f32_tensor(p + "ffn_down_exps.bias", {d_model, n_experts}, lw.down_b);
		}
		return g.write(path);
	}

	bool write_hf_dir(const fs::path &dir, bool mxfp4_experts) const
	{
		std::error_code ec;
		fs::create_directories(dir, ec);

		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = "gpt_oss";
		cfg["vocab_size"] = static_cast<int64_t>(vocab);
		cfg["num_hidden_layers"] = static_cast<int64_t>(n_layers);
		cfg["hidden_size"] = static_cast<int64_t>(d_model);
		cfg["intermediate_size"] = static_cast<int64_t>(d_ff_exp);
		cfg["num_attention_heads"] = static_cast<int64_t>(n_heads);
		cfg["num_key_value_heads"] = static_cast<int64_t>(n_kv_heads);
		cfg["head_dim"] = static_cast<int64_t>(head_dim);
		cfg["max_position_embeddings"] = static_cast<int64_t>(max_seq);
		cfg["rms_norm_eps"] = 1e-5;
		cfg["rope_theta"] = 150000.0;
		cfg["sliding_window"] = static_cast<int64_t>(sliding_window);
		cfg["num_local_experts"] = static_cast<int64_t>(n_experts);
		cfg["experts_per_token"] = static_cast<int64_t>(n_experts_used);
		cfg["swiglu_limit"] = static_cast<double>(swiglu_limit);
		JsonValue lt = JsonValue::make_array();
		lt.push_back("sliding_attention");
		lt.push_back("full_attention");
		cfg["layer_types"] = std::move(lt);
		JsonValue rs = JsonValue::make_object();
		rs["rope_type"] = "yarn";
		rs["factor"] = 4.0;
		rs["original_max_position_embeddings"] = 32;
		cfg["rope_scaling"] = std::move(rs);
		if (mxfp4_experts) {
			JsonValue qc = JsonValue::make_object();
			qc["quant_method"] = "mxfp4";
			cfg["quantization_config"] = std::move(qc);
		}
		write_text_file(dir / "config.json", json_stringify(cfg));

		JsonValue tok_json = JsonValue::make_object();
		JsonValue tm = JsonValue::make_object();
		tm["type"] = "BPE";
		JsonValue tv = JsonValue::make_object();
		for (uint32_t i = 0u; i < vocab; i++)
			tv["t" + std::to_string(i)] = static_cast<int64_t>(i);
		tm["vocab"] = std::move(tv);
		tm["merges"] = JsonValue::make_array();
		tok_json["model"] = std::move(tm);
		write_text_file(dir / "tokenizer.json", json_stringify(tok_json));

		std::vector<SfTensor> ts;
		sf_add_f32(ts, "model.embed_tokens.weight", {vocab, d_model}, emb);
		sf_add_f32(ts, "model.norm.weight", {d_model}, out_norm);
		sf_add_f32(ts, "lm_head.weight", {vocab, d_model}, lm_head);

		const uint32_t qdim = n_heads * head_dim;
		const uint32_t kvdim = n_kv_heads * head_dim;
		for (uint32_t l = 0u; l < n_layers; l++) {
			const Layer &lw = layers[l];
			const std::string p = "model.layers." + std::to_string(l) + ".";
			sf_add_f32(ts, p + "input_layernorm.weight", {d_model}, lw.attn_norm);
			sf_add_f32(ts, p + "post_attention_layernorm.weight", {d_model},
			           lw.ffn_norm);
			sf_add_f32(ts, p + "self_attn.q_proj.weight", {qdim, d_model}, lw.wq);
			sf_add_f32(ts, p + "self_attn.k_proj.weight", {kvdim, d_model}, lw.wk);
			sf_add_f32(ts, p + "self_attn.v_proj.weight", {kvdim, d_model}, lw.wv);
			sf_add_f32(ts, p + "self_attn.o_proj.weight", {d_model, qdim}, lw.wo);
			sf_add_f32(ts, p + "self_attn.q_proj.bias", {qdim}, lw.bq);
			sf_add_f32(ts, p + "self_attn.k_proj.bias", {kvdim}, lw.bk);
			sf_add_f32(ts, p + "self_attn.v_proj.bias", {kvdim}, lw.bv);
			sf_add_f32(ts, p + "self_attn.o_proj.bias", {d_model}, lw.bo);
			sf_add_f32(ts, p + "self_attn.sinks", {n_heads}, lw.sinks);
			sf_add_f32(ts, p + "mlp.router.weight", {n_experts, d_model}, lw.router_w);
			sf_add_f32(ts, p + "mlp.router.bias", {n_experts}, lw.router_b);

			const auto gu_w = make_interleaved_gate_up_w(lw);
			const auto gu_b = make_interleaved_gate_up_b(lw);
			if (mxfp4_experts) {
				std::vector<uint8_t> gu_blk, gu_sc, dn_blk, dn_sc;
				quantize_mxfp4_3d(gu_w, n_experts, 2u * d_ff_exp, d_model, gu_blk,
				                  gu_sc);
				quantize_mxfp4_3d(lw.down_w, n_experts, d_model, d_ff_exp, dn_blk,
				                  dn_sc);
				sf_add_u8(ts, p + "mlp.experts.gate_up_proj_blocks",
				          {n_experts, 2u * d_ff_exp, d_model / 32u, 16u}, gu_blk);
				sf_add_u8(ts, p + "mlp.experts.gate_up_proj_scales",
				          {n_experts, 2u * d_ff_exp, d_model / 32u}, gu_sc);
				sf_add_u8(ts, p + "mlp.experts.down_proj_blocks",
				          {n_experts, d_model, d_ff_exp / 32u, 16u}, dn_blk);
				sf_add_u8(ts, p + "mlp.experts.down_proj_scales",
				          {n_experts, d_model, d_ff_exp / 32u}, dn_sc);
			} else {
				sf_add_f32(ts, p + "mlp.experts.gate_up_proj.weight",
				           {n_experts, 2u * d_ff_exp, d_model}, gu_w);
				sf_add_f32(ts, p + "mlp.experts.down_proj.weight",
				           {n_experts, d_model, d_ff_exp}, lw.down_w);
			}
			sf_add_f32(ts, p + "mlp.experts.gate_up_proj_bias",
			           {n_experts, 2u * d_ff_exp}, gu_b);
			sf_add_f32(ts, p + "mlp.experts.down_proj_bias", {n_experts, d_model},
			           lw.down_b);
		}
		return write_safetensors(dir / "model.safetensors", ts);
	}
};

std::vector<float> run_cpu_logits(const fs::path &model_path, const std::vector<int32_t> &prompt,
                                  bool step_by_step)
{
	std::unique_ptr<ModelStore> store;
	std::string err;
	if (open_model_store(model_path.string(), store, &err) != 0) {
		std::fprintf(stderr, "open_model_store failed: %s\n", err.c_str());
		return {};
	}
	ModelConfig cfg{};
	if (store->parse_model_config(cfg, &err) != 0) {
		std::fprintf(stderr, "parse_model_config failed: %s\n", err.c_str());
		return {};
	}
	auto cpu = create_cpu_backend();
	if (cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) != 0)
		return {};
	KvPoolConfig kv{64u,
	                1u,
	                0u,
	                KvCacheType::F16,
	                KvCacheType::F16,
	                RecurrentStateFormat::Fp32,
	                RecurrentStateFormat::Fp32,
	                16u};
	if (cpu->alloc_state_paged(kv) != 0)
		return {};

	if (step_by_step) {
		for (uint32_t p = 0u; p < prompt.size(); p++) {
			BatchItem b{0u, p};
			if (cpu->reserve_batch_kv_blocks(&b, 1u) != 0)
				return {};
			if (cpu->embed_tokens(&prompt[p], 1u) != 0)
				return {};
			if (cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, p, 1u) != 0)
				return {};
		}
	} else {
		for (uint32_t p = 0u; p < prompt.size(); p++) {
			BatchItem b{0u, p};
			if (cpu->reserve_batch_kv_blocks(&b, 1u) != 0)
				return {};
		}
		if (cpu->embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) != 0)
			return {};
		if (cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u,
		                              static_cast<uint32_t>(prompt.size())) != 0)
			return {};
	}
	std::vector<float> logits(cfg.vocab_size);
	const uint32_t last_n = step_by_step ? 1u : static_cast<uint32_t>(prompt.size());
	if (cpu->final_norm_and_lm_head(last_n, true, logits.data()) != 0)
		return {};
	return logits;
}

void test_gptoss_cpu_oracle_formats_and_modes()
{
	TempDir td("oracle");
	SynthGptOss w(3100u);
	const fs::path gguf_fused = td.path / "gptoss_fused.gguf";
	const fs::path gguf_split = td.path / "gptoss_split.gguf";
	const fs::path gguf_nosink = td.path / "gptoss_nosink.gguf";
	const fs::path gguf_badbias = td.path / "gptoss_badbias.gguf";
	const fs::path hf_f32 = td.path / "hf_f32";
	const fs::path hf_mxfp4 = td.path / "hf_mxfp4";

	CHECK(w.write_gguf(gguf_fused, /*fused_interleaved=*/true), "write fused GGUF");
	CHECK(w.write_gguf(gguf_split, /*fused_interleaved=*/false), "write split GGUF");
	CHECK(w.write_gguf(gguf_nosink, true, /*omit_sinks=*/true), "write nosink GGUF");
	CHECK(w.write_gguf(gguf_badbias, true, false, /*bad_exp_bias_shape=*/true),
	      "write badbias GGUF");
	CHECK(w.write_hf_dir(hf_f32, /*mxfp4_experts=*/false), "write HF F32 dir");
	CHECK(w.write_hf_dir(hf_mxfp4, /*mxfp4_experts=*/true), "write HF MXFP4 4D dir");

	/* Negative manifest checks */
	{
		std::unique_ptr<ModelStore> s1, s2;
		std::string err;
		ModelConfig c1{}, c2{};
		CHECK(open_model_store(gguf_nosink.string(), s1, &err) == 0 &&
		              s1->parse_model_config(c1, &err) == 0,
		      "open nosink GGUF");
		ModelWeightManifest m1{};
		const WeightLoadPlan plan1{0u, c1.n_layers, true, true, ExpertSlice{}};
		CHECK(resolve_model_weights(*s1, c1, plan1, m1) == -ENOENT,
		      "missing attn_sinks.weight rejected with -ENOENT");

		CHECK(open_model_store(gguf_badbias.string(), s2, &err) == 0 &&
		              s2->parse_model_config(c2, &err) == 0,
		      "open badbias GGUF");
		ModelWeightManifest m2{};
		const WeightLoadPlan plan2{0u, c2.n_layers, true, true, ExpertSlice{}};
		CHECK(resolve_model_weights(*s2, c2, plan2, m2) == -EINVAL,
		      "bad 2D expert bias shape rejected with -EINVAL");
	}

	/* Prompt > 2*W (10 tokens, W=4 on layer 0) exercises SWA wrap + full layer 1. */
	const std::vector<int32_t> prompt = {4, 7, 11, 15, 6, 19, 23, 9, 13, 27};

	const auto l_fused = run_cpu_logits(gguf_fused, prompt, false);
	const auto l_fused_step = run_cpu_logits(gguf_fused, prompt, true);
	const auto l_split = run_cpu_logits(gguf_split, prompt, false);
	const auto l_hf_f32 = run_cpu_logits(hf_f32, prompt, false);
	const auto l_mxfp4 = run_cpu_logits(hf_mxfp4, prompt, false);
	const auto l_mxfp4_step = run_cpu_logits(hf_mxfp4, prompt, true);

	CHECK(!l_fused.empty() && !l_split.empty() && !l_hf_f32.empty() && !l_mxfp4.empty(),
	      "all gpt-oss CPU runs produced logits");
	CHECK(max_abs_diff(l_fused, l_split) < 1e-5f,
	      "fused interleaved GGUF == split GGUF on CPU");
	CHECK(max_abs_diff(l_fused, l_hf_f32) < 1e-5f,
	      "fused interleaved GGUF == HF safetensors on CPU");
	CHECK(max_abs_diff(l_fused, l_fused_step) < 1e-4f,
	      "GGUF prefill == step-by-step decode past 2*W");
	CHECK(max_abs_diff(l_mxfp4, l_mxfp4_step) < 1e-4f,
	      "HF MXFP4 4D prefill == step-by-step decode past 2*W");
	/* MXFP4 dequantized logits should track F32 reference within quantization noise. */
	CHECK(max_abs_diff(l_fused, l_mxfp4) < 0.35f, "HF MXFP4 4D logits track F32 reference");

	/* Changing attn_sinks must meaningfully shift output logits. */
	{
		SynthGptOss w2 = w;
		for (auto &lw : w2.layers)
			for (float &sv : lw.sinks)
				sv += 4.0f;
		const fs::path gguf_shifted = td.path / "gptoss_shifted_sinks.gguf";
		CHECK(w2.write_gguf(gguf_shifted, true), "write shifted-sink GGUF");
		const auto l_shifted = run_cpu_logits(gguf_shifted, prompt, false);
		CHECK(max_abs_diff(l_fused, l_shifted) > 1e-3f,
		      "perturbing attn_sinks measurably changes output logits");
	}

	/* DualGpuEngine: SingleCpu == LayerSplit == ExpertSplit == PrefillDecode == PrefillAccel
	 * + RAM & .cpx SSD PrefixCache round-trip past 2*W. */
	const fs::path cache_dir = td.path / "cpx_cache";
	std::vector<int32_t> p1(24u), p2(24u), p3(24u);
	for (size_t i = 0u; i < 16u; i++) {
		const int32_t tok = static_cast<int32_t>(4u + (i * 5u) % (w.vocab - 4u));
		p1[i] = tok;
		p2[i] = tok;
		p3[i] = tok;
	}
	for (size_t i = 16u; i < 24u; i++) {
		p1[i] = static_cast<int32_t>(4u + (i * 3u + 1u) % (w.vocab - 4u));
		p2[i] = static_cast<int32_t>(4u + (i * 7u + 2u) % (w.vocab - 4u));
		p3[i] = static_cast<int32_t>(4u + (i * 11u + 3u) % (w.vocab - 4u));
	}

	EngineOptions base{};
	base.model_path = gguf_fused.string();
	base.mode = ExecMode::SingleCpu;
	base.context_len = 64u;
	base.prefill_chunk = 16u;
	base.prefix_cache_slots = 0u;
	base.temperature = 0.0f;
	base.matmul_path = MatmulPath::Scalar;

	std::string err;
	RunStats ref_p2, ref_p3;
	{
		DualGpuEngine eng;
		CHECK(eng.init(base, &err) == 0 && eng.generate(p2, 5u, ref_p2, nullptr, &err) == 0,
		      "gpt-oss SingleCpu p2: " + err);
		CHECK(ref_p2.generated_ids.size() == 5u, "gpt-oss SingleCpu p2 generated 5 tokens");
		CHECK(eng.generate(p3, 5u, ref_p3, nullptr, &err) == 0,
		      "gpt-oss SingleCpu p3: " + err);
		CHECK(ref_p3.generated_ids.size() == 5u, "gpt-oss SingleCpu p3 generated 5 tokens");
	}
	{
		EngineOptions ls = base;
		ls.mode = ExecMode::LayerSplit;
		ls.first_gpu = GpuChoice::Cpu;
		ls.second_gpu = GpuChoice::Cpu;
		ls.split_layer = 1u;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(ls, &err) == 0 && eng.generate(p2, 5u, st, nullptr, &err) == 0,
		      "gpt-oss LayerSplit: " + err);
		CHECK(st.generated_ids == ref_p2.generated_ids,
		      "gpt-oss LayerSplit matches SingleCpu");
	}
	{
		EngineOptions es = base;
		es.mode = ExecMode::ExpertSplit;
		es.first_gpu = GpuChoice::Cpu;
		es.second_gpu = GpuChoice::Cpu;
		es.expert_ratio = 0.5f;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(es, &err) == 0 && eng.generate(p2, 5u, st, nullptr, &err) == 0,
		      "gpt-oss ExpertSplit: " + err);
		CHECK(st.generated_ids == ref_p2.generated_ids,
		      "gpt-oss ExpertSplit matches SingleCpu");
	}
	{
		EngineOptions pd = base;
		pd.mode = ExecMode::PrefillDecode;
		pd.prefill_gpu = GpuChoice::Cpu;
		pd.decode_gpu = GpuChoice::Cpu;
		pd.pd_min_prompt_tokens = 0u;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(pd, &err) == 0 && eng.generate(p2, 5u, st, nullptr, &err) == 0,
		      "gpt-oss PrefillDecode: " + err);
		CHECK(st.generated_ids == ref_p2.generated_ids,
		      "gpt-oss PrefillDecode matches SingleCpu");
	}
	{
		EngineOptions pa = base;
		pa.mode = ExecMode::PrefillAccel;
		pa.prefill_gpu = GpuChoice::Cpu;
		pa.decode_gpu = GpuChoice::Cpu;
		pa.split_layer = 1u;
		pa.pd_min_prompt_tokens = 0u;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(pa, &err) == 0 && eng.generate(p2, 5u, st, nullptr, &err) == 0,
		      "gpt-oss PrefillAccel: " + err);
		CHECK(st.generated_ids == ref_p2.generated_ids,
		      "gpt-oss PrefillAccel matches SingleCpu");
	}

	EngineOptions cached = base;
	cached.prefix_cache_slots = 4u;
	cached.prefix_cache_disk_mb = 32u;
	cached.prefix_cache_dir = cache_dir.string();
	{
		DualGpuEngine eng1;
		CHECK(eng1.init(cached, &err) == 0, "gpt-oss PrefixCache eng1 init: " + err);
		GenerateRequest req1{};
		req1.prompt_ids = p1;
		req1.max_tokens = 2u;
		req1.prefix_checkpoint_pos = 16u;
		RunStats st1;
		CHECK(eng1.generate(req1, st1, nullptr, &err) == 0, "gpt-oss cold p1");
		RunStats st_ram;
		CHECK(eng1.generate(p2, 5u, st_ram, nullptr, &err) == 0, "gpt-oss RAM hit p2");
		CHECK(st_ram.prefix_cache_hit && st_ram.cached_prompt_tokens == 16u,
		      "gpt-oss RAM prefix cache hit 16 tokens");
		CHECK(st_ram.generated_ids == ref_p2.generated_ids,
		      "gpt-oss RAM prefix cache matches SingleCpu");
		eng1.shutdown();
	}
	{
		DualGpuEngine eng2;
		CHECK(eng2.init(cached, &err) == 0, "gpt-oss PrefixCache eng2 init: " + err);
		RunStats st_ssd;
		CHECK(eng2.generate(p3, 5u, st_ssd, nullptr, &err) == 0, "gpt-oss SSD hit p3");
		CHECK(st_ssd.prefix_cache_hit && st_ssd.cached_prompt_tokens == 16u,
		      "gpt-oss .cpx SSD prefix cache hit 16 tokens");
		CHECK(eng2.prefix_cache_stats().disk_hits > 0u, "gpt-oss .cpx disk_hits > 0");
		CHECK(st_ssd.generated_ids == ref_p3.generated_ids,
		      "gpt-oss .cpx SSD prefix cache matches SingleCpu");
	}
}

} /* namespace */

int main()
{
	test_gptoss_math();
	test_gptoss_loaders_manifest_tokenizer_fit();
	test_gptoss_cpu_oracle_formats_and_modes();
	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_gptoss: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_gptoss: ALL PASS\n");
	return 0;
}
