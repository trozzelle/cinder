/*
 * Cinder: tests/test_engine_compressed_tensors.cpp
 *
 * Offline unit test suite for the zero-copy `compressed-tensors` safetensors
 * loader (vLLM / llm-compressor checkpoints):
 *   - FP8 `float-quantized` (tensor / channel / block strategies) mapped onto
 *     WeightFormat::Fp8Block2D with mmap-aliased planes,
 *   - NVFP4 `nvfp4-pack-quantized` mapped onto WeightFormat::Fp4 with the
 *     reciprocal `weight_global_scale` normalized into an owned scalar plane
 *     while the packed weights and block scales stay zero-copy,
 *   - `ignore` patterns, `config_groups` target resolution, open_model_store()
 *     routing, and materialize_tensor() == -ENOTSUP for multi-plane weights,
 *   - unsupported-scheme (-ENOTSUP) and malformed-checkpoint (-EINVAL)
 *     rejections, and
 *   - end-to-end CpuRefBackend prefill + decode parity against equivalent
 *     dequantized F32 reference models.
 */
#include "backend.h"
#include "ggml_dequant.h"
#include "json.h"
#include "model_config.h"
#include "model_store.h"
#include "quant_format.h"
#include "quant_fp4.h"
#include "safetensors_hf.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, (msg));                  \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

/* -------------------------------------------------------------------------- */
/* Checkpoint writers                                                          */
/* -------------------------------------------------------------------------- */

struct SfTensor {
	std::string           name;
	std::string           dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

/* Byte offset of every tensor inside its shard's data segment, keyed by name. */
using OffsetMap = std::map<std::string, size_t>;

OffsetMap write_safetensors_file(const fs::path &path, const std::vector<SfTensor> &tensors)
{
	OffsetMap offsets;
	JsonValue hdr = JsonValue::make_object();
	size_t off = 0u;
	for (const auto &t : tensors) {
		offsets[t.name] = off;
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
	for (const auto &t : tensors) {
		f.write(reinterpret_cast<const char *>(t.bytes.data()),
			static_cast<std::streamsize>(t.bytes.size()));
	}
	return offsets;
}

void write_text(const fs::path &path, const std::string &s)
{
	std::ofstream f(path, std::ios::binary);
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

/* Splits tensors across two shards plus a model.safetensors.index.json weight_map. */
void write_multishard_checkpoint(const fs::path &dir, const std::vector<SfTensor> &all_tensors)
{
	std::vector<SfTensor> shard0, shard1;
	for (size_t i = 0u; i < all_tensors.size(); i++) {
		if ((i & 1u) == 0u)
			shard0.push_back(all_tensors[i]);
		else
			shard1.push_back(all_tensors[i]);
	}
	const std::string f0 = "model-00001-of-00002.safetensors";
	const std::string f1 = "model-00002-of-00002.safetensors";
	write_safetensors_file(dir / f0, shard0);
	write_safetensors_file(dir / f1, shard1);

	JsonValue wmap = JsonValue::make_object();
	for (const auto &t : shard0)
		wmap[t.name] = f0;
	for (const auto &t : shard1)
		wmap[t.name] = f1;
	JsonValue idx = JsonValue::make_object();
	idx["weight_map"] = std::move(wmap);
	write_text(dir / "model.safetensors.index.json", json_stringify(idx));
}

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() /
		       ("cinder_ct_test_" + tag + "_" + std::to_string(getpid()));
		std::error_code ec;
		fs::remove_all(path, ec);
		fs::create_directories(path);
	}
	TempDir(const TempDir &) = delete;
	TempDir &operator=(const TempDir &) = delete;
	TempDir(TempDir &&) = delete;
	TempDir &operator=(TempDir &&) = delete;
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

/* -------------------------------------------------------------------------- */
/* Scalar encoders                                                             */
/* -------------------------------------------------------------------------- */

uint16_t f32_to_bf16(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

uint16_t f32_to_f16(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	const uint32_t sign = (u >> 16) & 0x8000u;
	const int32_t  exp  = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
	const uint32_t mant = (u >> 13) & 0x03FFu;
	if (exp <= 0)
		return static_cast<uint16_t>(sign);
	if (exp >= 31)
		return static_cast<uint16_t>(sign | 0x7C00u);
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

const char *plane_dtype_sf_str(PlaneDtype dt)
{
	if (dt == PlaneDtype::F32)
		return "F32";
	if (dt == PlaneDtype::F16)
		return "F16";
	return "BF16";
}

std::vector<uint8_t> encode_f32(const std::vector<float> &vals)
{
	std::vector<uint8_t> out(vals.size() * sizeof(float));
	if (!out.empty())
		std::memcpy(out.data(), vals.data(), out.size());
	return out;
}

/* Encodes `vals` as F32/BF16/F16 bytes; `roundtrip` receives the exact decoded values. */
std::vector<uint8_t> encode_scales(const std::vector<float> &vals, PlaneDtype dt,
				   std::vector<float> &roundtrip)
{
	std::vector<uint8_t> out;
	roundtrip.resize(vals.size());
	if (dt == PlaneDtype::F32) {
		out = encode_f32(vals);
		roundtrip = vals;
	} else if (dt == PlaneDtype::BF16) {
		out.resize(vals.size() * 2u);
		for (size_t i = 0u; i < vals.size(); i++) {
			const uint16_t h = f32_to_bf16(vals[i]);
			std::memcpy(out.data() + i * 2u, &h, 2u);
			roundtrip[i] = bf16_to_f32(h);
		}
	} else {
		out.resize(vals.size() * 2u);
		for (size_t i = 0u; i < vals.size(); i++) {
			const uint16_t h = f32_to_f16(vals[i]);
			std::memcpy(out.data() + i * 2u, &h, 2u);
			roundtrip[i] = f16_to_f32(h);
		}
	}
	return out;
}

void add_float_sf_tensor(std::vector<SfTensor> &list,
			 const std::string &name,
			 const std::vector<uint64_t> &shape,
			 const std::vector<float> &vals,
			 const std::string &dtype = "BF16")
{
	SfTensor t;
	t.name  = name;
	t.dtype = dtype;
	t.shape = shape;
	PlaneDtype dt = PlaneDtype::BF16;
	if (dtype == "F32")
		dt = PlaneDtype::F32;
	else if (dtype == "F16")
		dt = PlaneDtype::F16;
	std::vector<float> rt;
	t.bytes = encode_scales(vals, dt, rt);
	list.push_back(std::move(t));
}

float read_f32(const uint8_t *p)
{
	float v = 0.0f;
	std::memcpy(&v, p, sizeof(v));
	return v;
}

uint64_t ceil_div(uint64_t n, uint64_t d)
{
	return (n + d - 1u) / d;
}

SfTensor *find_sf(std::vector<SfTensor> &list, const std::string &name)
{
	for (auto &t : list) {
		if (t.name == name)
			return &t;
	}
	return nullptr;
}

/* Decodes an F32 reference tensor (as produced by the add_ct_* helpers) back into floats. */
std::vector<float> ref_f32(std::vector<SfTensor> &list, const std::string &name)
{
	std::vector<float> out;
	SfTensor *t = find_sf(list, name);
	if (!t)
		return out;
	out.resize(t->bytes.size() / sizeof(float));
	if (!out.empty())
		std::memcpy(out.data(), t->bytes.data(), t->bytes.size());
	return out;
}

/*
 * True when `p` lies at the offset where tensor `name` was written, relative to
 * `anchor` (the address of tensor `anchor_name` in the same mmap'd shard). An
 * owned or copied buffer cannot satisfy this for unrelated heap addresses.
 */
bool same_mapping(const OffsetMap &offs,
		  const std::string &anchor_name,
		  const uint8_t *anchor,
		  const std::string &name,
		  const uint8_t *p)
{
	const auto d_ptr = static_cast<std::ptrdiff_t>(reinterpret_cast<uintptr_t>(p) -
						       reinterpret_cast<uintptr_t>(anchor));
	const auto d_off = static_cast<std::ptrdiff_t>(offs.at(name)) -
			   static_cast<std::ptrdiff_t>(offs.at(anchor_name));
	return d_ptr == d_off;
}

bool is_16_aligned(const void *p)
{
	return (reinterpret_cast<uintptr_t>(p) % 16u) == 0u;
}

bool close_rel(float got, float want, float rel)
{
	return std::fabs(got - want) <= rel * std::fabs(want) + 1e-30f;
}

/* -------------------------------------------------------------------------- */
/* compressed-tensors config.json builders                                     */
/* -------------------------------------------------------------------------- */

JsonValue parse_json_or_die(const std::string &text)
{
	JsonValue v;
	std::string err;
	if (json_parse(text, v, &err) != 0) {
		std::fprintf(stderr, "[FATAL] test JSON failed to parse: %s\n%s\n", err.c_str(), text.c_str());
		std::abort();
	}
	return v;
}

std::string fp8_weights_args(const std::string &strategy,
			     const std::string &block_structure_json = "null")
{
	return R"({"actorder":null,"block_structure":)" + block_structure_json +
	       R"(,"dynamic":false,"group_size":null,"num_bits":8,"observer":"minmax","observer_kwargs":{},"strategy":")" +
	       strategy + R"(","symmetric":true,"type":"float"})";
}

std::string nvfp4_weights_args()
{
	return R"({"actorder":null,"block_structure":null,"dynamic":false,"group_size":16,"num_bits":4,"observer":"static_minmax","observer_kwargs":{},"strategy":"tensor_group","symmetric":true,"type":"float"})";
}

std::string ct_group(const std::string &weights_json,
		     const std::string &targets_json,
		     const std::string &group_format = "")
{
	std::string g = R"({"input_activations":null,"output_activations":null,"targets":)" +
			targets_json + R"(,"weights":)" + weights_json;
	if (!group_format.empty())
		g += R"(,"format":")" + group_format + "\"";
	return g + "}";
}

std::string ct_qcfg(const std::vector<std::string> &group_jsons,
		    const std::string &format,
		    const std::string &ignore_json,
		    const std::string &extra_members = "")
{
	std::string s = R"({"config_groups":{)";
	for (size_t i = 0u; i < group_jsons.size(); i++) {
		if (i != 0u)
			s += ",";
		s += "\"group_" + std::to_string(i) + "\":" + group_jsons[i];
	}
	s += "}";
	if (!format.empty())
		s += R"(,"format":")" + format + "\"";
	s += R"(,"global_compression_ratio":1.5,"ignore":)" + ignore_json +
	     R"(,"kv_cache_scheme":null,"quant_method":"compressed-tensors","quantization_status":"compressed")";
	if (!extra_members.empty())
		s += "," + extra_members;
	return s + "}";
}

struct ModelDims {
	uint32_t V, L, D, FF, NH, NKV, HD;
};

JsonValue qwen3_model_fields(const ModelDims &d)
{
	JsonValue m = JsonValue::make_object();
	m["model_type"]          = "qwen3";
	m["vocab_size"]          = static_cast<int64_t>(d.V);
	m["num_hidden_layers"]   = static_cast<int64_t>(d.L);
	m["hidden_size"]         = static_cast<int64_t>(d.D);
	m["intermediate_size"]   = static_cast<int64_t>(d.FF);
	m["num_attention_heads"] = static_cast<int64_t>(d.NH);
	m["num_key_value_heads"] = static_cast<int64_t>(d.NKV);
	m["head_dim"]            = static_cast<int64_t>(d.HD);
	m["rms_norm_eps"]        = 1e-6;
	m["rope_theta"]          = 10000.0;
	m["tie_word_embeddings"] = false;
	return m;
}

/* Dense Qwen3 config.json; qcfg_json == "" omits quantization_config entirely. */
std::string qwen3_config_json(const ModelDims &d,
			      const std::string &qcfg_json,
			      bool nest_in_text_config = false)
{
	JsonValue fields = qwen3_model_fields(d);
	if (!qcfg_json.empty())
		fields["quantization_config"] = parse_json_or_die(qcfg_json);
	if (!nest_in_text_config)
		return json_stringify(fields);
	JsonValue root = JsonValue::make_object();
	root["model_type"] = "qwen3";
	root["text_config"] = std::move(fields);
	return json_stringify(root);
}

struct MoeDims {
	uint32_t V, L, D, NH, NKV, HD, NE, NK, DFF_E, DFF_S;
};

/* Qwen3.5 MoE (full-attention layers only) config.json for tensor-level unit tests. */
std::string qwen35_moe_config_json(const MoeDims &d, const std::string &qcfg_json)
{
	JsonValue m = JsonValue::make_object();
	m["model_type"]                      = "qwen3_5_moe";
	m["vocab_size"]                      = static_cast<int64_t>(d.V);
	m["num_hidden_layers"]               = static_cast<int64_t>(d.L);
	m["hidden_size"]                     = static_cast<int64_t>(d.D);
	m["intermediate_size"]               = static_cast<int64_t>(d.D);
	m["moe_intermediate_size"]           = static_cast<int64_t>(d.DFF_E);
	m["shared_expert_intermediate_size"] = static_cast<int64_t>(d.DFF_S);
	m["num_experts"]                     = static_cast<int64_t>(d.NE);
	m["num_experts_per_tok"]             = static_cast<int64_t>(d.NK);
	m["num_attention_heads"]             = static_cast<int64_t>(d.NH);
	m["num_key_value_heads"]             = static_cast<int64_t>(d.NKV);
	m["head_dim"]                        = static_cast<int64_t>(d.HD);
	m["full_attention_interval"]         = 1;
	if (!qcfg_json.empty())
		m["quantization_config"] = parse_json_or_die(qcfg_json);
	return json_stringify(m);
}

/* -------------------------------------------------------------------------- */
/* FP8 (float-quantized) tensor builders                                       */
/* -------------------------------------------------------------------------- */

enum class Fp8Strategy { Tensor, Channel, Block };

/* Modest finite E4M3FN byte (|w| <= 3.75, never the 0x7F / 0xFF NaN encodings). */
uint8_t random_small_fp8(std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> mag(0u, 0x4Fu);
	std::uniform_int_distribution<uint32_t> sgn(0u, 1u);
	return static_cast<uint8_t>(mag(rng) | (sgn(rng) << 7));
}

/*
 * Appends `<stem>.weight` (F8_E4M3 [R, K]) + `<stem>.weight_scale` using the
 * compressed-tensors shape convention of `st` (tensor [1], channel [R, 1], block
 * [ceil(R/br), ceil(K/bc)]) and the exact dequantized F32 `<stem>.weight` into `ref`.
 */
void add_ct_fp8_2d(std::vector<SfTensor> &ct,
		   std::vector<SfTensor> *ref,
		   const std::string &stem,
		   uint64_t R,
		   uint64_t K,
		   Fp8Strategy st,
		   uint16_t br,
		   uint16_t bc,
		   PlaneDtype sdt,
		   std::mt19937 &rng,
		   const std::vector<uint64_t> *shape_override = nullptr)
{
	std::vector<uint8_t> w(static_cast<size_t>(R * K));
	for (uint8_t &b : w)
		b = random_small_fp8(rng);

	uint64_t sr = 1u, sk = 1u;
	std::vector<uint64_t> shape = {1u};
	if (st == Fp8Strategy::Channel) {
		sr    = R;
		shape = {R, 1u};
	} else if (st == Fp8Strategy::Block) {
		sr    = ceil_div(R, br);
		sk    = ceil_div(K, bc);
		shape = {sr, sk};
	}
	if (shape_override)
		shape = *shape_override;

	std::uniform_real_distribution<float> sdist(0.01f, 0.08f);
	std::vector<float> raw(static_cast<size_t>(sr * sk));
	for (float &v : raw)
		v = sdist(rng);
	std::vector<float> s_rt;
	std::vector<uint8_t> s_bytes = encode_scales(raw, sdt, s_rt);

	ct.push_back(SfTensor{stem + ".weight", "F8_E4M3", {R, K}, w});
	ct.push_back(SfTensor{stem + ".weight_scale", plane_dtype_sf_str(sdt), shape, std::move(s_bytes)});

	if (ref) {
		std::vector<float> deq(static_cast<size_t>(R * K));
		for (uint64_t r = 0u; r < R; r++) {
			for (uint64_t k = 0u; k < K; k++) {
				float s = s_rt[0];
				if (st == Fp8Strategy::Channel)
					s = s_rt[static_cast<size_t>(r)];
				else if (st == Fp8Strategy::Block)
					s = s_rt[static_cast<size_t>((r / br) * sk + (k / bc))];
				deq[static_cast<size_t>(r * K + k)] =
					fp8_e4m3fn_to_f32(w[static_cast<size_t>(r * K + k)]) * s;
			}
		}
		add_float_sf_tensor(*ref, stem + ".weight", {R, K}, deq, "F32");
	}
}

/*
 * 3D variant ([E, R, K]); `shape` is the explicit scale shape and `shared_scalar`
 * selects one shared tensor-strategy scale instead of one per expert.
 */
void add_ct_fp8_3d(std::vector<SfTensor> &ct,
		   std::vector<SfTensor> *ref,
		   const std::string &stem,
		   uint64_t E,
		   uint64_t R,
		   uint64_t K,
		   Fp8Strategy st,
		   uint16_t br,
		   uint16_t bc,
		   PlaneDtype sdt,
		   std::mt19937 &rng,
		   const std::vector<uint64_t> &shape,
		   bool shared_scalar)
{
	std::vector<uint8_t> w(static_cast<size_t>(E * R * K));
	for (uint8_t &b : w)
		b = random_small_fp8(rng);

	uint64_t sr = 1u, sk = 1u, n_s = shared_scalar ? 1u : E;
	if (st == Fp8Strategy::Channel) {
		sr  = R;
		n_s = E * R;
	} else if (st == Fp8Strategy::Block) {
		sr  = ceil_div(R, br);
		sk  = ceil_div(K, bc);
		n_s = E * sr * sk;
	}

	std::uniform_real_distribution<float> sdist(0.01f, 0.08f);
	std::vector<float> raw(static_cast<size_t>(n_s));
	for (float &v : raw)
		v = sdist(rng);
	std::vector<float> s_rt;
	std::vector<uint8_t> s_bytes = encode_scales(raw, sdt, s_rt);

	ct.push_back(SfTensor{stem + ".weight", "F8_E4M3", {E, R, K}, w});
	ct.push_back(SfTensor{stem + ".weight_scale", plane_dtype_sf_str(sdt), shape, std::move(s_bytes)});

	if (ref) {
		std::vector<float> deq(static_cast<size_t>(E * R * K));
		for (uint64_t e = 0u; e < E; e++) {
			for (uint64_t r = 0u; r < R; r++) {
				for (uint64_t k = 0u; k < K; k++) {
					float s = shared_scalar ? s_rt[0] : s_rt[static_cast<size_t>(e)];
					if (st == Fp8Strategy::Channel)
						s = s_rt[static_cast<size_t>(e * R + r)];
					else if (st == Fp8Strategy::Block)
						s = s_rt[static_cast<size_t>((e * sr + (r / br)) * sk + (k / bc))];
					const size_t idx = static_cast<size_t>((e * R + r) * K + k);
					deq[idx] = fp8_e4m3fn_to_f32(w[idx]) * s;
				}
			}
		}
		add_float_sf_tensor(*ref, stem + ".weight", {E, R, K}, deq, "F32");
	}
}

/* -------------------------------------------------------------------------- */
/* NVFP4 (nvfp4-pack-quantized) tensor builders                                */
/* -------------------------------------------------------------------------- */

/* Random modest positive finite FP8 E4M3FN block scale (0.0156 .. 1.875). */
uint8_t random_nvfp4_scale(std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> dist(0x08u, 0x3Fu);
	return static_cast<uint8_t>(dist(rng));
}

uint8_t random_fp4_byte(std::mt19937 &rng)
{
	std::uniform_int_distribution<uint32_t> dist(0u, 255u);
	return static_cast<uint8_t>(dist(rng));
}

/* compressed-tensors dequantization: W = e2m1 * block_scale / weight_global_scale. */
float nvfp4_ref_elem(const std::vector<uint8_t> &w,
		     const std::vector<uint8_t> &s,
		     uint64_t K,
		     uint64_t row,
		     uint64_t k,
		     float global_scale)
{
	const uint64_t K_half = K / 2u;
	const uint8_t  byte   = w[static_cast<size_t>(row * K_half + k / 2u)];
	const uint8_t  nib    = ((k & 1u) == 0u) ? (byte & 0x0Fu) : (byte >> 4);
	const uint8_t  sb     = s[static_cast<size_t>(row * (K / 16u) + k / 16u)];
	return static_cast<float>(static_cast<double>(fp4_e2m1_decode(nib)) *
				  static_cast<double>(fp4_f8e4m3_to_f32(sb)) /
				  static_cast<double>(global_scale));
}

/*
 * Appends `<stem>.weight_packed` (U8 [R, K/2]), `.weight_scale` (F8_E4M3 [R, K/16]),
 * `.weight_global_scale` (F32 [1]) and, when `input_scale` is non-null, `.input_global_scale`
 * (F32 [1]); `ref` receives the dequantized F32 `<stem>.weight`.
 */
void add_ct_nvfp4_2d(std::vector<SfTensor> &ct,
		     std::vector<SfTensor> *ref,
		     const std::string &stem,
		     uint64_t R,
		     uint64_t K,
		     float global_scale,
		     const float *input_scale,
		     std::mt19937 &rng)
{
	const uint64_t K_half = K / 2u;
	const uint64_t Sk     = K / 16u;
	std::vector<uint8_t> w(static_cast<size_t>(R * K_half));
	std::vector<uint8_t> s(static_cast<size_t>(R * Sk));
	for (uint8_t &b : w)
		b = random_fp4_byte(rng);
	for (uint8_t &b : s)
		b = random_nvfp4_scale(rng);

	ct.push_back(SfTensor{stem + ".weight_packed", "U8", {R, K_half}, w});
	ct.push_back(SfTensor{stem + ".weight_scale", "F8_E4M3", {R, Sk}, s});
	ct.push_back(SfTensor{stem + ".weight_global_scale", "F32", {1u}, encode_f32({global_scale})});
	if (input_scale)
		ct.push_back(SfTensor{stem + ".input_global_scale", "F32", {1u}, encode_f32({*input_scale})});

	if (ref) {
		std::vector<float> deq(static_cast<size_t>(R * K));
		for (uint64_t r = 0u; r < R; r++) {
			for (uint64_t k = 0u; k < K; k++)
				deq[static_cast<size_t>(r * K + k)] = nvfp4_ref_elem(w, s, K, r, k, global_scale);
		}
		add_float_sf_tensor(*ref, stem + ".weight", {R, K}, deq, "F32");
	}
}

/* 3D variant ([E, R, K/2]); `gs` holds one shared or E per-expert global scales, `gs_shape` their shape. */
void add_ct_nvfp4_3d(std::vector<SfTensor> &ct,
		     std::vector<SfTensor> *ref,
		     const std::string &stem,
		     uint64_t E,
		     uint64_t R,
		     uint64_t K,
		     const std::vector<float> &gs,
		     const std::vector<uint64_t> &gs_shape,
		     const std::vector<float> *input_scales,
		     const std::vector<uint64_t> *is_shape,
		     std::mt19937 &rng)
{
	const uint64_t K_half = K / 2u;
	const uint64_t Sk     = K / 16u;
	std::vector<uint8_t> w(static_cast<size_t>(E * R * K_half));
	std::vector<uint8_t> s(static_cast<size_t>(E * R * Sk));
	for (uint8_t &b : w)
		b = random_fp4_byte(rng);
	for (uint8_t &b : s)
		b = random_nvfp4_scale(rng);

	ct.push_back(SfTensor{stem + ".weight_packed", "U8", {E, R, K_half}, w});
	ct.push_back(SfTensor{stem + ".weight_scale", "F8_E4M3", {E, R, Sk}, s});
	ct.push_back(SfTensor{stem + ".weight_global_scale", "F32", gs_shape, encode_f32(gs)});
	if (input_scales)
		ct.push_back(SfTensor{stem + ".input_global_scale", "F32", *is_shape, encode_f32(*input_scales)});

	if (ref) {
		std::vector<float> deq(static_cast<size_t>(E * R * K));
		for (uint64_t e = 0u; e < E; e++) {
			const float g = (gs.size() == 1u) ? gs[0] : gs[static_cast<size_t>(e)];
			for (uint64_t r = 0u; r < R; r++) {
				for (uint64_t k = 0u; k < K; k++)
					deq[static_cast<size_t>((e * R + r) * K + k)] =
						nvfp4_ref_elem(w, s, K, e * R + r, k, g);
			}
		}
		add_float_sf_tensor(*ref, stem + ".weight", {E, R, K}, deq, "F32");
	}
}

/* -------------------------------------------------------------------------- */
/* Shared assertions                                                           */
/* -------------------------------------------------------------------------- */

struct OpenOutcome {
	int         rc = 0;
	std::string err;
};

/* Writes a one-shard checkpoint into a fresh temp dir and runs open_model_store(). */
OpenOutcome open_checkpoint(const std::string &tag,
			    const std::string &config_json,
			    const std::vector<SfTensor> &ts)
{
	TempDir td("open_" + tag);
	write_text(td.path / "config.json", config_json);
	write_safetensors_file(td.path / "model.safetensors", ts);
	std::unique_ptr<ModelStore> store;
	OpenOutcome out;
	out.rc = open_model_store(td.path.string(), store, &out.err);
	return out;
}

/* `materialize_tensor()` on a multi-plane weight must fail fast without touching scratch. */
bool materialize_tensor_rejects_multi_plane(const ModelStore &store, const TensorView &tv)
{
	std::vector<uint8_t> scratch;
	const uint8_t *ptr = nullptr;
	size_t nb = 0u;
	std::string err;
	const int rc = store.materialize_tensor(tv, scratch, &ptr, &nb, &err);
	return rc == -ENOTSUP && scratch.empty() && scratch.capacity() == 0u;
}

/* -------------------------------------------------------------------------- */
/* FP8: strategies, zero-copy planes, ignore patterns                          */
/* -------------------------------------------------------------------------- */

void test_ct_fp8_strategies_zero_copy_and_ignore()
{
	const ModelDims d{32u, 1u, 256u, 320u, 2u, 1u, 128u};
	struct Linear {
		const char *name;
		uint64_t    R;
		uint64_t    K;
		const char *canon;
	};
	const Linear lins[] = {
		{"self_attn.q_proj", d.NH * d.HD, d.D, "attn_q"},
		{"self_attn.k_proj", d.NKV * d.HD, d.D, "attn_k"},
		{"self_attn.v_proj", d.NKV * d.HD, d.D, "attn_v"},
		{"self_attn.o_proj", d.D, d.NH * d.HD, "attn_output"},
		{"mlp.gate_proj", d.FF, d.D, "ffn_gate"},
		{"mlp.up_proj", d.FF, d.D, "ffn_up"},
		{"mlp.down_proj", d.D, d.FF, "ffn_down"},
	};
	const PlaneDtype dts[3] = {PlaneDtype::F32, PlaneDtype::BF16, PlaneDtype::F16};

	struct Case {
		Fp8Strategy st;
		const char *tag;
		const char *strategy;
		const char *block_structure;
	};
	const Case cases[] = {
		{Fp8Strategy::Tensor, "tensor", "tensor", "null"},
		{Fp8Strategy::Channel, "channel", "channel", "null"},
		{Fp8Strategy::Block, "block", "block", "[128,128]"},
	};

	for (const Case &c : cases) {
		std::mt19937 rng(9100u + static_cast<uint32_t>(c.st));
		TempDir td(std::string("fp8_strategy_") + c.tag);
		const std::string qcfg = ct_qcfg(
			{ct_group(fp8_weights_args(c.strategy, c.block_structure), R"(["Linear"])")},
			"float-quantized", R"(["lm_head","re:.*mlp.gate$"])");
		write_text(td.path / "config.json", qwen3_config_json(d, qcfg));

		std::vector<SfTensor> ct, ref;
		add_float_sf_tensor(ct, "model.embed_tokens.weight", {d.V, d.D},
				    std::vector<float>(d.V * d.D, 0.25f), "BF16");
		add_float_sf_tensor(ct, "model.norm.weight", {d.D}, std::vector<float>(d.D, 1.0f), "BF16");
		/* `ignore`d modules stay plain BF16 even though `targets: ["Linear"]` covers them. */
		add_float_sf_tensor(ct, "lm_head.weight", {d.V, d.D}, std::vector<float>(d.V * d.D, -0.125f), "BF16");
		add_float_sf_tensor(ct, "model.layers.0.mlp.gate.weight", {4u, d.D},
				    std::vector<float>(4u * d.D, 0.5f), "BF16");
		for (size_t i = 0u; i < sizeof(lins) / sizeof(lins[0]); i++) {
			add_ct_fp8_2d(ct, &ref, std::string("model.layers.0.") + lins[i].name,
				      lins[i].R, lins[i].K, c.st, 128u, 128u, dts[i % 3], rng);
		}
		const OffsetMap offs = write_safetensors_file(td.path / "model.safetensors", ct);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
		CHECK(store && store->is_open(), "compressed-tensors FP8 store must open");

		for (size_t i = 0u; i < sizeof(lins) / sizeof(lins[0]); i++) {
			const std::string raw   = std::string("model.layers.0.") + lins[i].name;
			const std::string canon = std::string("blk.0.") + lins[i].canon + ".weight";
			const uint64_t R = lins[i].R, K = lins[i].K;
			const uint64_t elem = plane_dtype_bytes(dts[i % 3]);

			const TensorView *tv = store->find_tensor(canon);
			CHECK(tv != nullptr, "FP8 canonical tensor must exist");
			CHECK(tv->format == WeightFormat::Fp8Block2D && tv->type == GgmlType::Unknown &&
			      tv->ndims == 2u && tv->dims[0] == K && tv->dims[1] == R,
			      "FP8 tensor must be Fp8Block2D with GGML-order dims [K, R]");
			CHECK(validate_weight_matrix(tv, K, R) == 0, "FP8 tensor must pass validate_weight_matrix");

			const WeightBundle &wb = tv->bundle;
			CHECK(wb.format == WeightFormat::Fp8Block2D && wb.ggml_type == GgmlType::Unknown &&
			      wb.n_planes == 2u && wb.bits == 8u && wb.materialized,
			      "FP8 bundle must be a materialized 2-plane Fp8Block2D bundle");
			CHECK(wb.planes[0].dtype == PlaneDtype::F8E4M3 && wb.planes[0].layout == PlaneLayout::RowMajor &&
			      wb.planes[0].row_bytes == K && wb.planes[0].nbytes == R * K,
			      "FP8 plane 0 must be RowMajor F8E4M3 [R, K]");
			const WeightPlane &p1 = wb.planes[1];
			CHECK(p1.dtype == dts[i % 3], "FP8 scale plane must keep the checkpoint scale dtype");
			if (c.st == Fp8Strategy::Tensor) {
				CHECK(p1.layout == PlaneLayout::InputVec && p1.nbytes == elem &&
				      p1.row_bytes == elem && p1.expert_stride == 0u && wb.group_size == 0u,
				      "strategy=tensor must map to a broadcast InputVec scale");
			} else if (c.st == Fp8Strategy::Channel) {
				CHECK(p1.layout == PlaneLayout::OutputVec && p1.nbytes == R * elem &&
				      p1.row_bytes == elem && wb.group_size == 0u,
				      "strategy=channel must map to an OutputVec scale");
			} else {
				CHECK(p1.layout == PlaneLayout::Tiled2D && p1.tile_r == 128u && p1.tile_k == 128u &&
				      p1.row_bytes == ceil_div(K, 128u) * elem &&
				      p1.nbytes == ceil_div(R, 128u) * ceil_div(K, 128u) * elem &&
				      wb.group_size == 128u,
				      "strategy=block must map to a Tiled2D scale with block_structure tiles");
			}

			/* Zero-copy: both planes alias the mmap'd shard at their on-disk offsets. */
			const SfTensor *wt = find_sf(ct, raw + ".weight");
			const SfTensor *st = find_sf(ct, raw + ".weight_scale");
			CHECK(wt && st, "synthetic FP8 tensors present");
			CHECK(tv->data == wb.planes[0].data && tv->nbytes == wb.planes[0].nbytes,
			      "TensorView data must alias plane 0");
			CHECK(std::memcmp(wb.planes[0].data, wt->bytes.data(), wt->bytes.size()) == 0 &&
			      std::memcmp(p1.data, st->bytes.data(), st->bytes.size()) == 0,
			      "FP8 planes must expose the checkpoint bytes verbatim");
			CHECK(same_mapping(offs, raw + ".weight", wb.planes[0].data, raw + ".weight_scale", p1.data),
			      "FP8 scale plane must alias the mmap'd scale tensor (zero-copy)");

			std::vector<std::vector<uint8_t>> pscratch;
			WeightBundle mb{};
			CHECK(store->materialize_bundle(*tv, pscratch, mb, &err) == 0, err.c_str());
			CHECK(pscratch.empty() && mb.planes[0].data == wb.planes[0].data &&
			      mb.planes[1].data == p1.data,
			      "FP8 materialize_bundle must be zero-copy");
			CHECK(materialize_tensor_rejects_multi_plane(*store, *tv),
			      "materialize_tensor on Fp8Block2D must return -ENOTSUP before touching scratch");

			std::vector<float> got;
			CHECK(load_weight_f32(tv, got) == 0, "load_weight_f32 on FP8 tensor");
			CHECK(got == ref_f32(ref, raw + ".weight"),
			      "FP8 dequantization must match the reference bit-for-bit");
		}

		/* Ignored modules: plain BF16 GgmlBlock tensors served straight from the mmap. */
		const TensorView *head = store->find_tensor("output.weight");
		CHECK(head && head->format == WeightFormat::GgmlBlock && head->type == GgmlType::BF16 &&
		      head->dims[0] == d.D && head->dims[1] == d.V,
		      "ignored lm_head must stay an unquantized BF16 tensor");
		const TensorView *router = store->find_tensor("blk.0.ffn_gate_inp.weight");
		CHECK(router && router->format == WeightFormat::GgmlBlock && router->type == GgmlType::BF16,
		      "re:.*mlp.gate$ must leave the router gate unquantized");
		for (const TensorView *plain : {head, router}) {
			std::vector<uint8_t> scratch;
			const uint8_t *ptr = nullptr;
			size_t nb = 0u;
			CHECK(store->materialize_tensor(*plain, scratch, &ptr, &nb, &err) == 0 &&
			      ptr == plain->data && nb == plain->nbytes && scratch.empty(),
			      "unquantized tensors must materialize zero-copy");
		}
		CHECK(same_mapping(offs, "lm_head.weight", head->data,
				   "model.layers.0.mlp.gate.weight", router->data),
		      "unquantized tensors must alias the mmap'd shard");
	}

	std::printf("[PASS] ct_fp8_strategies_zero_copy_and_ignore\n");
}

/* -------------------------------------------------------------------------- */
/* FP8: config_groups target resolution, config lookup, scale shape variants   */
/* -------------------------------------------------------------------------- */

void test_ct_fp8_group_resolution_and_config_lookup()
{
	const ModelDims d{32u, 1u, 128u, 192u, 2u, 1u, 64u};
	std::mt19937 rng(9200u);

	/* 1. Two groups pick their strategy by `targets`: attention channel, MLP block "64x64" (string form). */
	{
		TempDir td("fp8_groups");
		const std::string qcfg = ct_qcfg(
			{ct_group(fp8_weights_args("channel"), R"(["re:.*self_attn.*"])"),
			 ct_group(fp8_weights_args("block", R"("64x64")"), R"(["re:.*mlp.*"])")},
			"float-quantized", R"(["lm_head"])");
		write_text(td.path / "config.json", qwen3_config_json(d, qcfg));

		std::vector<SfTensor> ct, ref;
		add_ct_fp8_2d(ct, &ref, "model.layers.0.self_attn.q_proj", 128u, 128u, Fp8Strategy::Channel, 1u, 1u,
			      PlaneDtype::BF16, rng);
		add_ct_fp8_2d(ct, &ref, "model.layers.0.self_attn.k_proj", 64u, 128u, Fp8Strategy::Channel, 1u, 1u,
			      PlaneDtype::F32, rng);
		add_ct_fp8_2d(ct, &ref, "model.layers.0.mlp.gate_proj", 192u, 128u, Fp8Strategy::Block, 64u, 64u,
			      PlaneDtype::F16, rng);
		add_ct_fp8_2d(ct, &ref, "model.layers.0.mlp.down_proj", 128u, 192u, Fp8Strategy::Block, 64u, 64u,
			      PlaneDtype::BF16, rng);
		write_safetensors_file(td.path / "model.safetensors", ct);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
		const TensorView *q = store->find_tensor("blk.0.attn_q.weight");
		const TensorView *g = store->find_tensor("blk.0.ffn_gate.weight");
		const TensorView *dn = store->find_tensor("blk.0.ffn_down.weight");
		CHECK(q && q->bundle.planes[1].layout == PlaneLayout::OutputVec,
		      "group targeting self_attn must apply the channel strategy");
		CHECK(g && g->bundle.planes[1].layout == PlaneLayout::Tiled2D &&
		      g->bundle.planes[1].tile_r == 64u && g->bundle.planes[1].tile_k == 64u &&
		      g->bundle.group_size == 64u,
		      "group targeting mlp must apply the block strategy (string block_structure '64x64')");
		CHECK(dn && dn->bundle.planes[1].layout == PlaneLayout::Tiled2D &&
		      dn->bundle.planes[1].nbytes == 2u * 3u * 2u,
		      "tail-padded block grid [ceil(128/64), ceil(192/64)] BF16");
		for (const char *name : {"blk.0.attn_q.weight", "blk.0.attn_k.weight",
					 "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight"}) {
			std::vector<float> got;
			const TensorView *tv = store->find_tensor(name);
			CHECK(tv && load_weight_f32(tv, got) == 0, "load_weight_f32 for grouped FP8 tensor");
			const std::string raw = (std::string(name) == "blk.0.attn_q.weight")  ? "model.layers.0.self_attn.q_proj"
					      : (std::string(name) == "blk.0.attn_k.weight")  ? "model.layers.0.self_attn.k_proj"
					      : (std::string(name) == "blk.0.ffn_gate.weight") ? "model.layers.0.mlp.gate_proj"
											      : "model.layers.0.mlp.down_proj";
			CHECK(got == ref_f32(ref, raw + ".weight"), "grouped FP8 dequant must match reference");
		}
	}

	/* 2. Exact-name target, overlapping groups with identical schemes are accepted. */
	{
		TempDir td("fp8_exact_target");
		const std::string qcfg = ct_qcfg(
			{ct_group(fp8_weights_args("channel"), R"(["model.layers.0.self_attn.q_proj"])"),
			 ct_group(fp8_weights_args("channel"), R"(["Linear"])")},
			"float-quantized", "[]");
		write_text(td.path / "config.json", qwen3_config_json(d, qcfg));
		std::vector<SfTensor> ct;
		add_ct_fp8_2d(ct, nullptr, "model.layers.0.self_attn.q_proj", 128u, 128u, Fp8Strategy::Channel, 1u, 1u,
			      PlaneDtype::F32, rng);
		add_ct_fp8_2d(ct, nullptr, "model.layers.0.self_attn.o_proj", 128u, 128u, Fp8Strategy::Channel, 1u, 1u,
			      PlaneDtype::F32, rng);
		write_safetensors_file(td.path / "model.safetensors", ct);
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
		const TensorView *q = store->find_tensor("blk.0.attn_q.weight");
		const TensorView *o = store->find_tensor("blk.0.attn_output.weight");
		CHECK(q && o && q->bundle.planes[1].layout == PlaneLayout::OutputVec &&
		      o->bundle.planes[1].layout == PlaneLayout::OutputVec,
		      "overlapping identical groups must not conflict");
	}

	/* 3. Scale shape spellings: tensor {}, [1], [1,1]; channel [R], [R,1]. */
	{
		TempDir td("fp8_scale_shapes");
		const std::string qcfg = ct_qcfg(
			{ct_group(fp8_weights_args("tensor"), R"(["re:.*self_attn.q_proj","re:.*self_attn.k_proj","re:.*self_attn.v_proj"])"),
			 ct_group(fp8_weights_args("channel"), R"(["re:.*self_attn.o_proj","re:.*mlp.gate_proj"])")},
			"float-quantized", "[]");
		write_text(td.path / "config.json", qwen3_config_json(d, qcfg));
		std::vector<SfTensor> ct, ref;
		const std::vector<uint64_t> s0 = {}, s1 = {1u}, s11 = {1u, 1u}, sR = {128u}, sR1 = {128u, 1u};
		add_ct_fp8_2d(ct, &ref, "model.layers.0.self_attn.q_proj", 128u, 128u, Fp8Strategy::Tensor, 1u, 1u,
			      PlaneDtype::F32, rng, &s0);
		add_ct_fp8_2d(ct, &ref, "model.layers.0.self_attn.k_proj", 64u, 128u, Fp8Strategy::Tensor, 1u, 1u,
			      PlaneDtype::BF16, rng, &s1);
		add_ct_fp8_2d(ct, &ref, "model.layers.0.self_attn.v_proj", 64u, 128u, Fp8Strategy::Tensor, 1u, 1u,
			      PlaneDtype::F16, rng, &s11);
		add_ct_fp8_2d(ct, &ref, "model.layers.0.self_attn.o_proj", 128u, 128u, Fp8Strategy::Channel, 1u, 1u,
			      PlaneDtype::F32, rng, &sR);
		add_ct_fp8_2d(ct, &ref, "model.layers.0.mlp.gate_proj", 128u, 128u, Fp8Strategy::Channel, 1u, 1u,
			      PlaneDtype::BF16, rng, &sR1);
		write_safetensors_file(td.path / "model.safetensors", ct);
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
		const char *canon[5] = {"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
					"blk.0.attn_output.weight", "blk.0.ffn_gate.weight"};
		const char *raws[5] = {"model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj",
				       "model.layers.0.self_attn.v_proj", "model.layers.0.self_attn.o_proj",
				       "model.layers.0.mlp.gate_proj"};
		const PlaneLayout lay[5] = {PlaneLayout::InputVec, PlaneLayout::InputVec, PlaneLayout::InputVec,
					    PlaneLayout::OutputVec, PlaneLayout::OutputVec};
		for (int i = 0; i < 5; i++) {
			const TensorView *tv = store->find_tensor(canon[i]);
			CHECK(tv && tv->bundle.planes[1].layout == lay[i], "scale shape spelling -> expected layout");
			std::vector<float> got;
			CHECK(load_weight_f32(tv, got) == 0 && got == ref_f32(ref, std::string(raws[i]) + ".weight"),
			      "scale shape spelling dequant must match reference");
		}
	}

	/* 4. quantization_config nested in text_config; direct .safetensors path; standalone quantization_config.json. */
	{
		const std::string qcfg = ct_qcfg({ct_group(fp8_weights_args("channel"), R"(["Linear"])")},
						 "float-quantized", R"(["lm_head"])");
		std::vector<SfTensor> ct;
		add_ct_fp8_2d(ct, nullptr, "model.layers.0.self_attn.q_proj", 128u, 128u, Fp8Strategy::Channel, 1u, 1u,
			      PlaneDtype::BF16, rng);

		for (int variant = 0; variant < 3; variant++) {
			TempDir td("fp8_lookup_" + std::to_string(variant));
			std::string open_path = td.path.string();
			if (variant == 0) {
				write_text(td.path / "config.json", qwen3_config_json(d, qcfg, /*nest_in_text_config=*/true));
			} else if (variant == 1) {
				write_text(td.path / "config.json", qwen3_config_json(d, qcfg));
				open_path = (td.path / "model.safetensors").string();
			} else {
				write_text(td.path / "config.json", qwen3_config_json(d, ""));
				write_text(td.path / "quantization_config.json", qcfg);
			}
			write_safetensors_file(td.path / "model.safetensors", ct);
			std::unique_ptr<ModelStore> store;
			std::string err;
			CHECK(open_model_store(open_path, store, &err) == 0, err.c_str());
			const TensorView *q = store->find_tensor("blk.0.attn_q.weight");
			CHECK(q && q->format == WeightFormat::Fp8Block2D &&
			      q->bundle.planes[1].layout == PlaneLayout::OutputVec,
			      "config discovered via text_config / file path / standalone quantization_config.json");
		}
	}

	std::printf("[PASS] ct_fp8_group_resolution_and_config_lookup\n");
}

/* -------------------------------------------------------------------------- */
/* FP8: MoE native 3D experts and stacked per-expert 2D experts                */
/* -------------------------------------------------------------------------- */

void test_ct_fp8_moe_native_and_stacked()
{
	const MoeDims d{32u, 2u, 64u, 2u, 1u, 32u, 3u, 2u, 48u, 32u};
	std::mt19937 rng(9300u);

	/* Per-projection strategies selected by `targets`: gate=block[16,32], up=channel, down=tensor. */
	const std::string qcfg = ct_qcfg(
		{ct_group(fp8_weights_args("block", "[16,32]"), R"(["re:.*gate_proj"])"),
		 ct_group(fp8_weights_args("channel"), R"(["re:.*up_proj"])"),
		 ct_group(fp8_weights_args("tensor"), R"(["re:.*down_proj"])")},
		"float-quantized", R"(["re:.*mlp.gate$"])");
	TempDir td("fp8_moe");
	write_text(td.path / "config.json", qwen35_moe_config_json(d, qcfg));

	std::vector<SfTensor> ct, ref;
	add_float_sf_tensor(ct, "model.layers.0.mlp.gate.weight", {d.NE, d.D},
			    std::vector<float>(d.NE * d.D, 0.1f), "BF16");

	/* Layer 0: native 3D switch_mlp experts (block [E,Sr,Sk], channel [E,R,1], shared tensor [1]). */
	add_ct_fp8_3d(ct, &ref, "model.layers.0.mlp.switch_mlp.gate_proj", 3u, 48u, 64u, Fp8Strategy::Block, 16u, 32u,
		      PlaneDtype::F32, rng, {3u, 3u, 2u}, false);
	add_ct_fp8_3d(ct, &ref, "model.layers.0.mlp.switch_mlp.up_proj", 3u, 48u, 64u, Fp8Strategy::Channel, 1u, 1u,
		      PlaneDtype::BF16, rng, {3u, 48u, 1u}, false);
	add_ct_fp8_3d(ct, &ref, "model.layers.0.mlp.switch_mlp.down_proj", 3u, 64u, 48u, Fp8Strategy::Tensor, 1u, 1u,
		      PlaneDtype::F16, rng, {1u}, true);

	/* Layer 1: per-expert experts.{e}.* stacked into 3D. */
	std::vector<std::vector<float>> exp_ref[3];
	for (auto &v : exp_ref)
		v.resize(3u);
	for (uint32_t e = 0u; e < 3u; e++) {
		const std::string ep = "model.layers.1.mlp.experts." + std::to_string(e) + ".";
		std::vector<SfTensor> tmp;
		add_ct_fp8_2d(ct, &tmp, ep + "gate_proj", 48u, 64u, Fp8Strategy::Block, 16u, 32u, PlaneDtype::BF16, rng);
		add_ct_fp8_2d(ct, &tmp, ep + "up_proj", 48u, 64u, Fp8Strategy::Channel, 1u, 1u, PlaneDtype::F32, rng);
		add_ct_fp8_2d(ct, &tmp, ep + "down_proj", 64u, 48u, Fp8Strategy::Tensor, 1u, 1u, PlaneDtype::F16, rng);
		exp_ref[0][e] = ref_f32(tmp, ep + "gate_proj.weight");
		exp_ref[1][e] = ref_f32(tmp, ep + "up_proj.weight");
		exp_ref[2][e] = ref_f32(tmp, ep + "down_proj.weight");
	}
	write_safetensors_file(td.path / "model.safetensors", ct);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());

	/* Native 3D: zero-copy bundles, bit-exact dequant, ENOTSUP materialize_tensor. */
	const char *l0_names[3] = {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"};
	const char *l0_raw[3] = {"model.layers.0.mlp.switch_mlp.gate_proj", "model.layers.0.mlp.switch_mlp.up_proj",
				 "model.layers.0.mlp.switch_mlp.down_proj"};
	const uint64_t l0_k[3] = {64u, 64u, 48u}, l0_r[3] = {48u, 48u, 64u};
	const PlaneLayout l0_lay[3] = {PlaneLayout::Tiled2D, PlaneLayout::OutputVec, PlaneLayout::InputVec};
	for (int i = 0; i < 3; i++) {
		const TensorView *tv = store->find_tensor(l0_names[i]);
		CHECK(tv && tv->format == WeightFormat::Fp8Block2D && tv->ndims == 3u &&
		      validate_weight_expert(tv, l0_k[i], l0_r[i], 3u) == 0,
		      "native 3D FP8 experts must validate");
		CHECK(tv->bundle.planes[1].layout == l0_lay[i], "native 3D FP8 scale layout");
		if (i == 0) {
			CHECK(tv->bundle.planes[1].tile_r == 16u && tv->bundle.planes[1].tile_k == 32u &&
			      tv->bundle.planes[1].expert_stride == 3u * 2u * 4u,
			      "native 3D block scale expert stride");
		} else if (i == 1) {
			CHECK(tv->bundle.planes[1].expert_stride == 48u * 2u, "native 3D channel scale expert stride");
		} else {
			CHECK(tv->bundle.planes[1].expert_stride == 0u && tv->bundle.planes[1].nbytes == 2u,
			      "shared tensor-strategy scale broadcast across experts");
		}
		std::vector<std::vector<uint8_t>> psc;
		WeightBundle mb{};
		CHECK(store->materialize_bundle(*tv, psc, mb, &err) == 0 && psc.empty() &&
		      mb.planes[0].data == tv->bundle.planes[0].data,
		      "native 3D materialize_bundle must be zero-copy");
		CHECK(materialize_tensor_rejects_multi_plane(*store, *tv), "native 3D materialize_tensor -> -ENOTSUP");
		std::vector<float> got;
		CHECK(load_weight_f32(tv, got) == 0 && got == ref_f32(ref, std::string(l0_raw[i]) + ".weight"),
		      "native 3D FP8 dequant must match reference bit-for-bit");
	}

	/* Stacked per-expert 2D: unmaterialized descriptor, ENOTSUP, materialized planes per expert. */
	const char *l1_names[3] = {"blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight"};
	const uint64_t l1_k[3] = {64u, 64u, 48u}, l1_r[3] = {48u, 48u, 64u};
	for (int i = 0; i < 3; i++) {
		const TensorView *tv = store->find_tensor(l1_names[i]);
		CHECK(tv && !tv->bundle.materialized && tv->data == nullptr &&
		      validate_weight_expert(tv, l1_k[i], l1_r[i], 3u) == 0,
		      "stacked FP8 experts are a valid unmaterialized descriptor");
		CHECK(materialize_tensor_rejects_multi_plane(*store, *tv),
		      "materialize_tensor on stacked FP8 experts -> -ENOTSUP before scratch");

		std::vector<std::vector<uint8_t>> psc;
		WeightBundle mb{};
		CHECK(store->materialize_bundle(*tv, psc, mb, &err) == 0, err.c_str());
		CHECK(psc.size() == 2u && mb.materialized && mb.n_planes == 2u,
		      "stacked FP8 materialize_bundle produces 2 contiguous planes");
		TensorView mt = *tv;
		mt.bundle = mb;
		mt.data   = mb.planes[0].data;
		mt.nbytes = mb.planes[0].nbytes;
		CHECK(validate_weight_expert(&mt, l1_k[i], l1_r[i], 3u) == 0, "materialized stacked experts validate");
		std::vector<float> got;
		CHECK(load_weight_f32(&mt, got) == 0, "load_weight_f32 on stacked FP8 experts");
		const size_t per_e = static_cast<size_t>(l1_r[i] * l1_k[i]);
		for (uint32_t e = 0u; e < 3u; e++) {
			CHECK(std::equal(exp_ref[i][e].begin(), exp_ref[i][e].end(), got.begin() + e * per_e),
			      "stacked expert dequant must match per-expert reference bit-for-bit");
		}
	}

	/* Per-expert tensor scales: native [E] and [E,1,1] spellings. */
	{
		TempDir td_pe("fp8_moe_per_expert_scale");
		const std::string qcfg_t = ct_qcfg({ct_group(fp8_weights_args("tensor"), R"(["Linear"])")},
						   "float-quantized", "[]");
		write_text(td_pe.path / "config.json", qwen35_moe_config_json(MoeDims{32u, 1u, 32u, 2u, 1u, 16u, 3u, 1u, 16u, 0u}, qcfg_t));
		std::vector<SfTensor> pe, pe_ref;
		add_ct_fp8_3d(pe, &pe_ref, "model.layers.0.mlp.switch_mlp.gate_proj", 3u, 16u, 32u, Fp8Strategy::Tensor, 1u, 1u,
			      PlaneDtype::F32, rng, {3u}, false);
		add_ct_fp8_3d(pe, &pe_ref, "model.layers.0.mlp.switch_mlp.up_proj", 3u, 16u, 32u, Fp8Strategy::Tensor, 1u, 1u,
			      PlaneDtype::BF16, rng, {3u, 1u, 1u}, false);
		write_safetensors_file(td_pe.path / "model.safetensors", pe);
		std::unique_ptr<ModelStore> s_pe;
		CHECK(open_model_store(td_pe.path.string(), s_pe, &err) == 0, err.c_str());
		const TensorView *pg = s_pe->find_tensor("blk.0.ffn_gate_exps.weight");
		const TensorView *pu = s_pe->find_tensor("blk.0.ffn_up_exps.weight");
		CHECK(pg && validate_weight_expert(pg, 32u, 16u, 3u) == 0 &&
		      pg->bundle.planes[1].layout == PlaneLayout::InputVec && pg->bundle.planes[1].expert_stride == 4u,
		      "per-expert [E] tensor scale stride == 4");
		CHECK(pu && validate_weight_expert(pu, 32u, 16u, 3u) == 0 &&
		      pu->bundle.planes[1].layout == PlaneLayout::InputVec && pu->bundle.planes[1].expert_stride == 2u,
		      "per-expert [E,1,1] tensor scale stride == 2");
		std::vector<float> got_g, got_u;
		CHECK(load_weight_f32(pg, got_g) == 0 && load_weight_f32(pu, got_u) == 0 &&
		      got_g == ref_f32(pe_ref, "model.layers.0.mlp.switch_mlp.gate_proj.weight") &&
		      got_u == ref_f32(pe_ref, "model.layers.0.mlp.switch_mlp.up_proj.weight"),
		      "per-expert tensor-scale dequant must match reference");
	}

	std::printf("[PASS] ct_fp8_moe_native_and_stacked\n");
}

/* -------------------------------------------------------------------------- */
/* NVFP4: reciprocal global scale, zero-copy planes 0/1, dense                 */
/* -------------------------------------------------------------------------- */

void test_ct_nvfp4_dense_reciprocal_and_zero_copy()
{
	const ModelDims d{32u, 1u, 128u, 192u, 2u, 1u, 64u};
	std::mt19937 rng(9400u);
	TempDir td("nvfp4_dense");
	const std::string qcfg = ct_qcfg({ct_group(nvfp4_weights_args(), R"(["Linear"])")},
					 "nvfp4-pack-quantized", R"(["lm_head"])");
	write_text(td.path / "config.json", qwen3_config_json(d, qcfg));

	struct Lin {
		const char *name;
		uint64_t    R;
		uint64_t    K;
		const char *canon;
		float       gs;
		bool        has_input;
		bool        pow2;
	};
	/* Power-of-two global scales make 1/gs exact (bit-exact dequant); others exercise rounding. */
	const Lin lins[] = {
		{"self_attn.q_proj", 128u, 128u, "attn_q", 8.0f, true, true},
		{"self_attn.k_proj", 64u, 128u, "attn_k", 3.0f, false, false},
		{"self_attn.v_proj", 64u, 128u, "attn_v", 26880.0f, true, false},
		{"self_attn.o_proj", 128u, 128u, "attn_output", 0.5f, false, true},
		{"mlp.gate_proj", 192u, 128u, "ffn_gate", 700.0f, true, false},
		{"mlp.down_proj", 128u, 192u, "ffn_down", 2.0f, false, true},
	};
	const float input_scale = 41.5f;

	std::vector<SfTensor> ct, ref;
	add_float_sf_tensor(ct, "model.embed_tokens.weight", {d.V, d.D}, std::vector<float>(d.V * d.D, 0.25f), "BF16");
	add_float_sf_tensor(ct, "lm_head.weight", {d.V, d.D}, std::vector<float>(d.V * d.D, -0.5f), "BF16");
	for (const Lin &l : lins) {
		/* A 3-byte unmapped tensor forces the F32 scalar tensors that follow onto unaligned file offsets. */
		ct.push_back(SfTensor{"model.layers.0.unmapped_pad_" + std::string(l.canon), "U8", {3u}, {1u, 2u, 3u}});
		add_ct_nvfp4_2d(ct, &ref, std::string("model.layers.0.") + l.name, l.R, l.K, l.gs,
				l.has_input ? &input_scale : nullptr, rng);
	}
	const OffsetMap offs = write_safetensors_file(td.path / "model.safetensors", ct);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());

	for (const Lin &l : lins) {
		const std::string raw   = std::string("model.layers.0.") + l.name;
		const std::string canon = std::string("blk.0.") + l.canon + ".weight";
		const TensorView *tv = store->find_tensor(canon);
		CHECK(tv != nullptr, "NVFP4 canonical tensor must exist");
		CHECK(tv->format == WeightFormat::Fp4 && tv->type == GgmlType::Unknown && tv->ndims == 2u &&
		      tv->dims[0] == l.K && tv->dims[1] == l.R,
		      "NVFP4 tensor must be WeightFormat::Fp4 with dims [K, R]");
		CHECK(validate_weight_matrix(tv, l.K, l.R) == 0, "NVFP4 tensor must pass validate_weight_matrix");

		const WeightBundle &wb = tv->bundle;
		const uint32_t flags = kFp4FlagHasGlobalScale | (l.has_input ? kFp4FlagHasInputScale : 0u);
		CHECK(wb.format == WeightFormat::Fp4 && wb.ggml_type == GgmlType::Unknown && wb.bits == 4u &&
		      wb.group_size == 16u && wb.format_flags == flags &&
		      wb.n_planes == (l.has_input ? 4u : 3u) && wb.materialized,
		      "NVFP4 bundle must carry global-scale (+ input-scale) planes");
		CHECK(wb.planes[0].dtype == PlaneDtype::U8 && wb.planes[0].layout == PlaneLayout::RowMajor &&
		      wb.planes[0].row_bytes == l.K / 2u && wb.planes[0].nbytes == l.R * l.K / 2u,
		      "NVFP4 plane 0 must be the packed U8 E2M1 nibbles");
		CHECK(wb.planes[1].dtype == PlaneDtype::F8E4M3 && wb.planes[1].layout == PlaneLayout::Tiled2D &&
		      wb.planes[1].tile_r == 1u && wb.planes[1].tile_k == 16u &&
		      wb.planes[1].row_bytes == l.K / 16u && wb.planes[1].nbytes == l.R * l.K / 16u,
		      "NVFP4 plane 1 must be Tiled2D F8E4M3 block-16 scales");

		/* Planes 0 and 1 are zero-copy views of the mmap'd shard. */
		const SfTensor *wt = find_sf(ct, raw + ".weight_packed");
		const SfTensor *st = find_sf(ct, raw + ".weight_scale");
		CHECK(wt && st, "synthetic NVFP4 tensors present");
		CHECK(std::memcmp(wb.planes[0].data, wt->bytes.data(), wt->bytes.size()) == 0 &&
		      std::memcmp(wb.planes[1].data, st->bytes.data(), st->bytes.size()) == 0,
		      "NVFP4 planes 0/1 must expose the checkpoint bytes verbatim");
		CHECK(same_mapping(offs, raw + ".weight_packed", wb.planes[0].data,
				   raw + ".weight_scale", wb.planes[1].data),
		      "NVFP4 block scales must alias the mmap'd tensor (zero-copy)");
		CHECK(tv->data == wb.planes[0].data && tv->nbytes == wb.planes[0].nbytes,
		      "TensorView data must alias plane 0");

		/* Plane 2: owned, 16-byte aligned reciprocal `weight_scale_2 = 1 / weight_global_scale`. */
		const uint32_t gp = fp4_global_scale_plane(flags);
		const WeightPlane &pg = wb.planes[gp];
		CHECK(pg.dtype == PlaneDtype::F32 && pg.layout == PlaneLayout::InputVec && pg.row_bytes == 4u &&
		      pg.nbytes == 4u && pg.expert_stride == 0u && pg.data != nullptr,
		      "global-scale plane must be a 4-byte InputVec F32 scalar");
		CHECK(is_16_aligned(pg.data), "owned global-scale plane must be 16-byte aligned");
		CHECK(read_f32(pg.data) == 1.0f / l.gs,
		      "plane 2 must hold the reciprocal 1.0f / weight_global_scale");
		CHECK(!same_mapping(offs, raw + ".weight_packed", wb.planes[0].data,
				    raw + ".weight_global_scale", pg.data),
		      "reciprocal global scale must live in an owned buffer, not the mmap");

		if (l.has_input) {
			const uint32_t ip = fp4_input_scale_plane(flags);
			const WeightPlane &pi = wb.planes[ip];
			CHECK(pi.dtype == PlaneDtype::F32 && pi.layout == PlaneLayout::InputVec && pi.nbytes == 4u &&
			      read_f32(pi.data) == input_scale,
			      "input_global_scale plane is carried verbatim");
			CHECK(same_mapping(offs, raw + ".weight_packed", wb.planes[0].data,
					   raw + ".input_global_scale", pi.data),
			      "input_global_scale plane stays zero-copy");
		}

		std::vector<std::vector<uint8_t>> pscratch;
		WeightBundle mb{};
		CHECK(store->materialize_bundle(*tv, pscratch, mb, &err) == 0, err.c_str());
		CHECK(pscratch.empty() && mb.n_planes == wb.n_planes, "NVFP4 materialize_bundle must be zero-copy");
		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			CHECK(mb.planes[p].data == wb.planes[p].data && mb.planes[p].nbytes == wb.planes[p].nbytes,
			      "materialize_bundle must hand back the same planes");
		}
		CHECK(materialize_tensor_rejects_multi_plane(*store, *tv),
		      "materialize_tensor on Fp4 must return -ENOTSUP before touching scratch");

		/* W = e2m1 * block_scale / weight_global_scale. */
		std::vector<float> got;
		CHECK(load_weight_f32(tv, got) == 0, "load_weight_f32 on NVFP4 tensor");
		const std::vector<float> want = ref_f32(ref, raw + ".weight");
		CHECK(got.size() == want.size(), "NVFP4 dequant element count");
		for (size_t j = 0u; j < got.size(); j++) {
			if (l.pow2)
				CHECK(got[j] == want[j], "power-of-two global scale must dequantize bit-exactly");
			else
				CHECK(close_rel(got[j], want[j], 4e-7f),
				      "NVFP4 dequant must match e2m1 * block_scale / weight_global_scale");
		}
	}

	/* Ignored lm_head is a plain BF16 tensor. */
	const TensorView *head = store->find_tensor("output.weight");
	CHECK(head && head->format == WeightFormat::GgmlBlock && head->type == GgmlType::BF16,
	      "ignored lm_head must stay unquantized");

	/* Companion tensors (.weight_packed / .weight_scale / .weight_global_scale / .input_global_scale)
	 * and unmapped tensors are consumed or skipped, never exposed as tensors of their own. */
	size_t n_fp4 = 0u;
	bool   leaked = false;
	store->for_each_tensor([&](const std::string &name, const TensorView &tv) {
		if (tv.format == WeightFormat::Fp4)
			n_fp4++;
		if (name.find("scale") != std::string::npos || name.find("packed") != std::string::npos ||
		    name.find("unmapped") != std::string::npos)
			leaked = true;
	});
	CHECK(n_fp4 == sizeof(lins) / sizeof(lins[0]) && !leaked,
	      "only canonical weight tensors may be exposed by for_each_tensor");

	std::printf("[PASS] ct_nvfp4_dense_reciprocal_and_zero_copy\n");
}

/* -------------------------------------------------------------------------- */
/* NVFP4: MoE native 3D experts and stacked per-expert 2D experts              */
/* -------------------------------------------------------------------------- */

void test_ct_nvfp4_moe_native_and_stacked()
{
	const MoeDims d{32u, 2u, 64u, 2u, 1u, 32u, 3u, 2u, 48u, 32u};
	std::mt19937 rng(9500u);
	TempDir td("nvfp4_moe");
	const std::string qcfg = ct_qcfg({ct_group(nvfp4_weights_args(), R"(["Linear"])")},
					 "nvfp4-pack-quantized", R"(["re:.*mlp.gate$"])");
	write_text(td.path / "config.json", qwen35_moe_config_json(d, qcfg));

	std::vector<SfTensor> ct, ref;
	add_float_sf_tensor(ct, "model.layers.0.mlp.gate.weight", {d.NE, d.D},
			    std::vector<float>(d.NE * d.D, 0.1f), "BF16");

	/* Layer 0: native 3D with per-expert [E] gs + per-expert input, shared [1] gs, and [E,1,1] gs + shared [1,1,1] input. */
	const std::vector<float> gs_e = {2.0f, 4.0f, 8.0f};
	const std::vector<float> is_e = {10.0f, 20.0f, 30.0f};
	const std::vector<float> gs_one = {16.0f};
	const std::vector<float> gs_e3 = {3.0f, 5.0f, 7.0f};
	const std::vector<float> is_one = {12.0f};
	const std::vector<uint64_t> sh_e = {3u}, sh_1 = {1u}, sh_e11 = {3u, 1u, 1u}, sh_111 = {1u, 1u, 1u};
	add_ct_nvfp4_3d(ct, &ref, "model.layers.0.mlp.switch_mlp.gate_proj", 3u, 48u, 64u, gs_e, sh_e, &is_e, &sh_e, rng);
	add_ct_nvfp4_3d(ct, &ref, "model.layers.0.mlp.switch_mlp.up_proj", 3u, 48u, 64u, gs_one, sh_1, nullptr, nullptr, rng);
	add_ct_nvfp4_3d(ct, &ref, "model.layers.0.mlp.switch_mlp.down_proj", 3u, 64u, 48u, gs_e3, sh_e11, &is_one, &sh_111, rng);

	/* Layer 1: per-expert 2D experts.{e}.* with per-expert gs (+ input on gate/down). */
	std::vector<float> exp_gs[3];
	std::vector<std::vector<float>> exp_ref[3];
	for (uint32_t i = 0u; i < 3u; i++) {
		exp_gs[i].resize(3u);
		exp_ref[i].resize(3u);
	}
	const float exp_is = 33.0f;
	for (uint32_t e = 0u; e < 3u; e++) {
		const std::string ep = "model.layers.1.mlp.experts." + std::to_string(e) + ".";
		std::vector<SfTensor> tmp;
		exp_gs[0][e] = 4.0f + static_cast<float>(e);
		exp_gs[1][e] = 2.0f * static_cast<float>(e + 1u);
		exp_gs[2][e] = 6.5f + static_cast<float>(e);
		add_ct_nvfp4_2d(ct, &tmp, ep + "gate_proj", 48u, 64u, exp_gs[0][e], &exp_is, rng);
		add_ct_nvfp4_2d(ct, &tmp, ep + "up_proj", 48u, 64u, exp_gs[1][e], nullptr, rng);
		add_ct_nvfp4_2d(ct, &tmp, ep + "down_proj", 64u, 48u, exp_gs[2][e], &exp_is, rng);
		exp_ref[0][e] = ref_f32(tmp, ep + "gate_proj.weight");
		exp_ref[1][e] = ref_f32(tmp, ep + "up_proj.weight");
		exp_ref[2][e] = ref_f32(tmp, ep + "down_proj.weight");
	}
	const OffsetMap offs = write_safetensors_file(td.path / "model.safetensors", ct);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());

	/* Native 3D experts. */
	const char *l0_names[3] = {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"};
	const char *l0_raw[3] = {"model.layers.0.mlp.switch_mlp.gate_proj", "model.layers.0.mlp.switch_mlp.up_proj",
				 "model.layers.0.mlp.switch_mlp.down_proj"};
	const uint64_t l0_k[3] = {64u, 64u, 48u}, l0_r[3] = {48u, 48u, 64u};
	const std::vector<float> *l0_gs[3] = {&gs_e, &gs_one, &gs_e3};
	const bool l0_input[3] = {true, false, true};
	for (int i = 0; i < 3; i++) {
		const TensorView *tv = store->find_tensor(l0_names[i]);
		CHECK(tv && tv->format == WeightFormat::Fp4 && tv->ndims == 3u &&
		      validate_weight_expert(tv, l0_k[i], l0_r[i], 3u) == 0,
		      "native 3D NVFP4 experts must validate");
		const WeightBundle &wb = tv->bundle;
		const uint32_t flags = kFp4FlagHasGlobalScale | (l0_input[i] ? kFp4FlagHasInputScale : 0u);
		CHECK(wb.format_flags == flags && wb.n_planes == (l0_input[i] ? 4u : 3u) && wb.group_size == 16u,
		      "native 3D NVFP4 flags / plane count");
		CHECK(wb.planes[0].expert_stride == l0_r[i] * l0_k[i] / 2u &&
		      wb.planes[1].expert_stride == l0_r[i] * l0_k[i] / 16u,
		      "native 3D NVFP4 per-expert strides");
		const std::string raw = l0_raw[i];
		CHECK(same_mapping(offs, raw + ".weight_packed", wb.planes[0].data,
				   raw + ".weight_scale", wb.planes[1].data),
		      "native 3D NVFP4 planes 0/1 are zero-copy");

		const WeightPlane &pg = wb.planes[fp4_global_scale_plane(flags)];
		const std::vector<float> &gsv = *l0_gs[i];
		const bool per_expert = gsv.size() > 1u;
		CHECK(pg.dtype == PlaneDtype::F32 && pg.layout == PlaneLayout::InputVec &&
		      pg.nbytes == gsv.size() * 4u && pg.expert_stride == (per_expert ? 4u : 0u),
		      "global-scale plane covers one scale per expert (or one shared scale)");
		CHECK(is_16_aligned(pg.data), "owned reciprocal plane is 16-byte aligned");
		for (size_t e = 0u; e < gsv.size(); e++) {
			CHECK(read_f32(pg.data + e * 4u) == 1.0f / gsv[e], "per-expert reciprocal global scale");
		}
		if (l0_input[i]) {
			CHECK(same_mapping(offs, raw + ".weight_packed", wb.planes[0].data,
					   raw + ".input_global_scale", wb.planes[fp4_input_scale_plane(flags)].data),
			      "native 3D input_global_scale stays zero-copy");
		}

		std::vector<std::vector<uint8_t>> psc;
		WeightBundle mb{};
		CHECK(store->materialize_bundle(*tv, psc, mb, &err) == 0 && psc.empty(),
		      "native 3D NVFP4 materialize_bundle must be zero-copy");
		CHECK(materialize_tensor_rejects_multi_plane(*store, *tv), "native 3D NVFP4 materialize_tensor -> -ENOTSUP");
		std::vector<float> got;
		CHECK(load_weight_f32(tv, got) == 0, "load_weight_f32 on native 3D NVFP4");
		const std::vector<float> want = ref_f32(ref, raw + ".weight");
		CHECK(got.size() == want.size(), "native 3D NVFP4 element count");
		for (size_t j = 0u; j < got.size(); j++) {
			CHECK(close_rel(got[j], want[j], 4e-7f), "native 3D NVFP4 dequant must match reference");
		}
	}

	/* Stacked per-expert 2D experts. */
	const char *l1_names[3] = {"blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight"};
	const uint64_t l1_k[3] = {64u, 64u, 48u}, l1_r[3] = {48u, 48u, 64u};
	const bool l1_input[3] = {true, false, true};
	for (int i = 0; i < 3; i++) {
		const TensorView *tv = store->find_tensor(l1_names[i]);
		CHECK(tv && !tv->bundle.materialized && tv->data == nullptr &&
		      validate_weight_expert(tv, l1_k[i], l1_r[i], 3u) == 0,
		      "stacked NVFP4 experts are a valid unmaterialized descriptor");
		CHECK(materialize_tensor_rejects_multi_plane(*store, *tv),
		      "materialize_tensor on stacked NVFP4 experts -> -ENOTSUP before scratch");

		std::vector<std::vector<uint8_t>> psc;
		WeightBundle mb{};
		CHECK(store->materialize_bundle(*tv, psc, mb, &err) == 0, err.c_str());
		const uint32_t np = l1_input[i] ? 4u : 3u;
		CHECK(psc.size() == np && mb.materialized && mb.n_planes == np,
		      "stacked NVFP4 materialize_bundle produces one contiguous plane per bundle plane");
		const uint32_t flags = kFp4FlagHasGlobalScale | (l1_input[i] ? kFp4FlagHasInputScale : 0u);
		const WeightPlane &pg = mb.planes[fp4_global_scale_plane(flags)];
		CHECK(pg.nbytes == 3u * 4u && pg.expert_stride == 4u, "stacked global-scale plane holds E scalars");
		for (uint32_t e = 0u; e < 3u; e++) {
			CHECK(read_f32(pg.data + e * 4u) == 1.0f / exp_gs[i][e],
			      "stacked expert e must carry 1 / weight_global_scale[e]");
		}
		if (l1_input[i]) {
			const WeightPlane &pi = mb.planes[fp4_input_scale_plane(flags)];
			for (uint32_t e = 0u; e < 3u; e++)
				CHECK(read_f32(pi.data + e * 4u) == exp_is, "stacked input_global_scale per expert");
		}
		TensorView mt = *tv;
		mt.bundle = mb;
		mt.data   = mb.planes[0].data;
		mt.nbytes = mb.planes[0].nbytes;
		CHECK(validate_weight_expert(&mt, l1_k[i], l1_r[i], 3u) == 0, "materialized stacked NVFP4 experts validate");
		std::vector<float> got;
		CHECK(load_weight_f32(&mt, got) == 0, "load_weight_f32 on stacked NVFP4 experts");
		const size_t per_e = static_cast<size_t>(l1_r[i] * l1_k[i]);
		for (uint32_t e = 0u; e < 3u; e++) {
			for (size_t j = 0u; j < per_e; j++) {
				CHECK(close_rel(got[e * per_e + j], exp_ref[i][e][j], 4e-7f),
				      "stacked expert dequant must match per-expert reference");
			}
		}
	}

	std::printf("[PASS] ct_nvfp4_moe_native_and_stacked\n");
}

/* -------------------------------------------------------------------------- */
/* Mixed FP8 + NVFP4 groups in one checkpoint                                   */
/* -------------------------------------------------------------------------- */

void test_ct_mixed_fp8_nvfp4_groups()
{
	const ModelDims d{32u, 1u, 128u, 192u, 2u, 1u, 64u};
	std::mt19937 rng(9600u);
	TempDir td("mixed_groups");
	const std::string qcfg = ct_qcfg(
		{ct_group(fp8_weights_args("channel"), R"(["re:.*self_attn.*"])", "float-quantized"),
		 ct_group(nvfp4_weights_args(), R"(["re:.*mlp.*"])", "nvfp4-pack-quantized")},
		"mixed-precision", R"(["lm_head"])");
	write_text(td.path / "config.json", qwen3_config_json(d, qcfg));

	std::vector<SfTensor> ct, ref;
	add_ct_fp8_2d(ct, &ref, "model.layers.0.self_attn.q_proj", 128u, 128u, Fp8Strategy::Channel, 1u, 1u,
		      PlaneDtype::BF16, rng);
	add_ct_nvfp4_2d(ct, &ref, "model.layers.0.mlp.up_proj", 192u, 128u, 4.0f, nullptr, rng);
	write_safetensors_file(td.path / "model.safetensors", ct);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	const TensorView *q = store->find_tensor("blk.0.attn_q.weight");
	const TensorView *u = store->find_tensor("blk.0.ffn_up.weight");
	CHECK(q && q->format == WeightFormat::Fp8Block2D && validate_weight_matrix(q, 128u, 128u) == 0,
	      "self_attn group resolves to FP8");
	CHECK(u && u->format == WeightFormat::Fp4 && validate_weight_matrix(u, 128u, 192u) == 0,
	      "mlp group resolves to NVFP4");
	std::vector<float> gq, gu;
	CHECK(load_weight_f32(q, gq) == 0 && gq == ref_f32(ref, "model.layers.0.self_attn.q_proj.weight"),
	      "mixed-checkpoint FP8 dequant");
	CHECK(load_weight_f32(u, gu) == 0, "mixed-checkpoint NVFP4 load");
	const std::vector<float> want = ref_f32(ref, "model.layers.0.mlp.up_proj.weight");
	for (size_t j = 0u; j < gu.size(); j++)
		CHECK(gu[j] == want[j], "mixed-checkpoint NVFP4 dequant (power-of-two global scale is exact)");

	std::printf("[PASS] ct_mixed_fp8_nvfp4_groups\n");
}

/* -------------------------------------------------------------------------- */
/* Activation-side / KV-cache tensors next to quantized weights are ignored      */
/* -------------------------------------------------------------------------- */

void test_ct_activation_and_kv_cache_tensors_are_ignored()
{
	const ModelDims d{32u, 1u, 128u, 192u, 2u, 1u, 64u};
	std::mt19937 rng(9650u);
	TempDir td("aux_tensors");
	std::string qcfg = ct_qcfg({ct_group(fp8_weights_args("tensor"), R"(["Linear"])")},
				   "float-quantized", R"(["lm_head"])");
	const std::string null_kv = R"("kv_cache_scheme":null)";
	const size_t pos = qcfg.find(null_kv);
	CHECK(pos != std::string::npos, "ct_qcfg must emit kv_cache_scheme");
	qcfg.replace(pos, null_kv.size(),
		     R"("kv_cache_scheme":{"num_bits":8,"type":"float","strategy":"tensor","symmetric":true,"dynamic":false})");
	write_text(td.path / "config.json", qwen3_config_json(d, qcfg));

	std::vector<SfTensor> ct, ref;
	add_ct_fp8_2d(ct, &ref, "model.layers.0.self_attn.q_proj", 128u, 128u, Fp8Strategy::Tensor, 1u, 1u,
		      PlaneDtype::BF16, rng);
	add_ct_fp8_2d(ct, &ref, "model.layers.0.self_attn.k_proj", 64u, 128u, Fp8Strategy::Tensor, 1u, 1u,
		      PlaneDtype::F32, rng);
	/* Static activation scale plus KV-cache / output scales only matter for activation-side quantization. */
	add_float_sf_tensor(ct, "model.layers.0.self_attn.q_proj.input_scale", {1u}, {0.5f}, "F32");
	add_float_sf_tensor(ct, "model.layers.0.self_attn.k_proj.output_scale", {1u}, {0.25f}, "F32");
	add_float_sf_tensor(ct, "model.layers.0.self_attn.k_scale", {1u}, {0.125f}, "F32");
	add_float_sf_tensor(ct, "model.layers.0.self_attn.v_scale", {1u}, {0.0625f}, "F32");
	write_safetensors_file(td.path / "model.safetensors", ct);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	std::vector<std::string> names;
	store->for_each_tensor([&](const std::string &name, const TensorView &) { names.push_back(name); });
	std::sort(names.begin(), names.end());
	CHECK(names == std::vector<std::string>({"blk.0.attn_k.weight", "blk.0.attn_q.weight"}),
	      "activation / KV-cache scale tensors must not surface as weights");
	const char *canon[2] = {"blk.0.attn_q.weight", "blk.0.attn_k.weight"};
	const char *raws[2] = {"model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"};
	for (int i = 0; i < 2; i++) {
		const TensorView *tv = store->find_tensor(canon[i]);
		std::vector<float> got;
		CHECK(tv && tv->format == WeightFormat::Fp8Block2D && load_weight_f32(tv, got) == 0 &&
		      got == ref_f32(ref, std::string(raws[i]) + ".weight"),
		      "FP8 weights next to activation / KV-cache scales must dequantize exactly");
	}

	std::printf("[PASS] ct_activation_and_kv_cache_tensors_are_ignored\n");
}

/* -------------------------------------------------------------------------- */
/* Unsupported schemes -> -ENOTSUP                                              */
/* -------------------------------------------------------------------------- */

void test_ct_unsupported_schemes_enotsup()
{
	const ModelDims d{32u, 1u, 64u, 64u, 2u, 1u, 32u};
	std::mt19937 rng(9700u);

	std::vector<SfTensor> fp8_ct;
	add_ct_fp8_2d(fp8_ct, nullptr, "model.layers.0.self_attn.q_proj", 64u, 64u, Fp8Strategy::Channel, 1u, 1u,
		      PlaneDtype::BF16, rng);
	std::vector<SfTensor> norm_only;
	add_float_sf_tensor(norm_only, "model.norm.weight", {64u}, std::vector<float>(64u, 1.0f), "BF16");

	auto weights_args = [](const std::string &type, int num_bits, const std::string &strategy,
			       const std::string &group_size = "null", bool symmetric = true,
			       const std::string &dynamic = "false") {
		return std::string(R"({"actorder":null,"block_structure":null,"dynamic":)") + dynamic +
		       R"(,"group_size":)" + group_size + R"(,"num_bits":)" + std::to_string(num_bits) +
		       R"(,"observer":"minmax","observer_kwargs":{},"strategy":")" + strategy +
		       R"(","symmetric":)" + (symmetric ? "true" : "false") + R"(,"type":")" + type + R"("})";
	};

	struct Case {
		const char *tag;
		std::string qcfg;
		bool        with_fp8_tensors;
		const char *err_substr;
	};
	const std::string linear = R"(["Linear"])";
	const std::vector<Case> cases = {
		{"empty_config",
		 R"({"quant_method":"compressed-tensors"})", false, "config_groups"},
		{"kv_cache_scheme_only",
		 R"({"config_groups":{},"kv_cache_scheme":{"num_bits":8,"type":"float","strategy":"tensor","symmetric":true,"dynamic":false},"quant_method":"compressed-tensors"})",
		 false, "config_groups"},
		{"activation_only_group",
		 ct_qcfg({R"({"input_activations":{"num_bits":8,"type":"float","strategy":"token","dynamic":true,"symmetric":true},"output_activations":null,"targets":["Linear"],"weights":null})"},
			 "float-quantized", "[]"),
		 false, "config_groups"},
		{"int4_w4a16_pack_quantized",
		 ct_qcfg({ct_group(weights_args("int", 4, "group", "128"), linear)}, "pack-quantized", R"(["lm_head"])"),
		 false, "group_0"},
		{"int8_w8a8",
		 ct_qcfg({ct_group(weights_args("int", 8, "channel"), linear)}, "int-quantized", "[]"),
		 false, "int"},
		{"missing_type_defaults_to_int",
		 ct_qcfg({ct_group(R"({"num_bits":8,"strategy":"channel","symmetric":true})", linear)},
			 "float-quantized", "[]"),
		 false, "int"},
		{"asymmetric_fp8",
		 ct_qcfg({ct_group(weights_args("float", 8, "channel", "null", /*symmetric=*/false), linear)},
			 "float-quantized", "[]"),
		 false, "asymmetric"},
		{"num_bits_6",
		 ct_qcfg({ct_group(weights_args("float", 6, "channel"), linear)}, "float-quantized", "[]"),
		 false, "num_bits"},
		{"num_bits_16",
		 ct_qcfg({ct_group(weights_args("float", 16, "channel"), linear)}, "float-quantized", "[]"),
		 false, "num_bits"},
		{"fp8_strategy_group",
		 ct_qcfg({ct_group(weights_args("float", 8, "group", "128"), linear)}, "float-quantized", "[]"),
		 false, "group"},
		{"fp8_strategy_token",
		 ct_qcfg({ct_group(weights_args("float", 8, "token"), linear)}, "float-quantized", "[]"),
		 false, "token"},
		{"nvfp4_group_size_32",
		 ct_qcfg({ct_group(weights_args("float", 4, "tensor_group", "32"), linear)}, "nvfp4-pack-quantized", "[]"),
		 false, "group_size"},
		{"nvfp4_strategy_group",
		 ct_qcfg({ct_group(weights_args("float", 4, "group", "16"), linear)}, "nvfp4-pack-quantized", "[]"),
		 false, "group"},
		{"dynamic_weights",
		 ct_qcfg({ct_group(weights_args("float", 8, "channel", "null", true, "true"), linear)},
			 "float-quantized", "[]"),
		 false, "dynamic"},
		{"unknown_format",
		 ct_qcfg({ct_group(fp8_weights_args("channel"), linear)}, "mystery-quantized", "[]"),
		 false, "format"},
		{"mxfp4_pack_quantized_format",
		 ct_qcfg({ct_group(nvfp4_weights_args(), linear)}, "mxfp4-pack-quantized", "[]"),
		 false, "format"},
		{"fp8_group_with_nvfp4_format",
		 ct_qcfg({ct_group(fp8_weights_args("channel"), linear)}, "nvfp4-pack-quantized", "[]"),
		 false, "format"},
		{"nvfp4_group_with_float_quantized_format",
		 ct_qcfg({ct_group(nvfp4_weights_args(), linear, "float-quantized")}, "mixed-precision", "[]"),
		 false, "format"},
		{"sparse_bitmask",
		 ct_qcfg({ct_group(fp8_weights_args("channel"), linear)}, "float-quantized", "[]",
			 R"("sparsity_config":{"format":"sparse-bitmask"})"),
		 false, "sparsity"},
		{"supported_plus_unsupported_group",
		 ct_qcfg({ct_group(fp8_weights_args("channel"), R"(["re:.*self_attn.*"])"),
			  ct_group(weights_args("int", 4, "group", "128"), R"(["re:.*mlp.*"])")},
			 "mixed-precision", "[]"),
		 true, "group_1"},
	};

	for (const Case &c : cases) {
		const OpenOutcome o = open_checkpoint(std::string("enotsup_") + c.tag, qwen3_config_json(d, c.qcfg),
						      c.with_fp8_tensors ? fp8_ct : norm_only);
		CHECK(o.rc == -ENOTSUP, (std::string("expected -ENOTSUP for ") + c.tag + ": " + o.err).c_str());
		CHECK(o.err.find(c.err_substr) != std::string::npos,
		      (std::string("error for ") + c.tag + " must mention '" + c.err_substr + "': " + o.err).c_str());
	}

	/* Scheme errors name the offending group so the failure is actionable. */
	{
		const OpenOutcome o = open_checkpoint(
			"enotsup_names_group",
			qwen3_config_json(d, ct_qcfg({ct_group(weights_args("int", 4, "group", "128"), linear)},
						     "pack-quantized", "[]")),
			norm_only);
		CHECK(o.rc == -ENOTSUP && o.err.find("group_0") != std::string::npos &&
		      o.err.find("num_bits=4") != std::string::npos,
		      "INT4 error must name the group and scheme");
	}

	/* Data-level: a `.weight_zero_point` companion means asymmetric quantization -> -ENOTSUP. */
	{
		std::vector<SfTensor> ts = fp8_ct;
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.weight_zero_point", "I8", {64u, 1u},
				      std::vector<uint8_t>(64u, 0u)});
		const OpenOutcome o = open_checkpoint(
			"enotsup_zero_point",
			qwen3_config_json(d, ct_qcfg({ct_group(fp8_weights_args("channel"), linear)},
						     "float-quantized", "[]")),
			ts);
		CHECK(o.rc == -ENOTSUP && o.err.find("zero") != std::string::npos,
		      "weight_zero_point companion must be rejected with -ENOTSUP");
	}

	/* An unquantized dtype the loader cannot serve (INT8 weights) is rejected, not misread. */
	{
		std::vector<SfTensor> ts = norm_only;
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.weight", "I8", {64u, 64u},
				      std::vector<uint8_t>(64u * 64u, 1u)});
		const OpenOutcome o = open_checkpoint(
			"enotsup_int8_data",
			qwen3_config_json(d, ct_qcfg({ct_group(fp8_weights_args("channel"), linear)},
						     "float-quantized", "[]")),
			ts);
		CHECK(o.rc == -ENOTSUP, "I8 weight tensor must be rejected with -ENOTSUP");
	}

	std::printf("[PASS] ct_unsupported_schemes_enotsup\n");
}

/* -------------------------------------------------------------------------- */
/* Malformed configs / checkpoints -> -EINVAL                                   */
/* -------------------------------------------------------------------------- */

void test_ct_malformed_configs_einval()
{
	const ModelDims d{32u, 1u, 64u, 64u, 2u, 1u, 32u};
	std::mt19937 rng(9800u);
	std::vector<SfTensor> norm_only;
	add_float_sf_tensor(norm_only, "model.norm.weight", {64u}, std::vector<float>(64u, 1.0f), "BF16");
	const std::string linear = R"(["Linear"])";

	struct Case {
		const char *tag;
		std::string qcfg;
	};
	const std::vector<Case> cases = {
		{"config_groups_not_object",
		 R"({"config_groups":[],"format":"float-quantized","quant_method":"compressed-tensors"})"},
		{"group_not_object",
		 R"({"config_groups":{"group_0":"FP8"},"format":"float-quantized","quant_method":"compressed-tensors"})"},
		{"targets_missing",
		 R"({"config_groups":{"group_0":{"weights":)" + fp8_weights_args("channel") +
			 R"(}},"format":"float-quantized","quant_method":"compressed-tensors"})"},
		{"targets_empty",
		 ct_qcfg({ct_group(fp8_weights_args("channel"), "[]")}, "float-quantized", "[]")},
		{"target_not_string",
		 ct_qcfg({ct_group(fp8_weights_args("channel"), "[7]")}, "float-quantized", "[]")},
		{"block_without_block_structure",
		 ct_qcfg({ct_group(fp8_weights_args("block", "null"), linear)}, "float-quantized", "[]")},
		{"block_structure_zero",
		 ct_qcfg({ct_group(fp8_weights_args("block", "[0,128]"), linear)}, "float-quantized", "[]")},
		{"block_structure_one_element",
		 ct_qcfg({ct_group(fp8_weights_args("block", "[128]"), linear)}, "float-quantized", "[]")},
		{"block_structure_too_large",
		 ct_qcfg({ct_group(fp8_weights_args("block", "[65536,128]"), linear)}, "float-quantized", "[]")},
		{"block_structure_non_int",
		 ct_qcfg({ct_group(fp8_weights_args("block", R"(["128",128])"), linear)}, "float-quantized", "[]")},
		{"block_structure_bad_string",
		 ct_qcfg({ct_group(fp8_weights_args("block", R"("128x")"), linear)}, "float-quantized", "[]")},
		{"nvfp4_group_size_missing",
		 ct_qcfg({ct_group(R"({"num_bits":4,"type":"float","strategy":"tensor_group","symmetric":true,"dynamic":false})",
				   linear)},
			 "nvfp4-pack-quantized", "[]")},
		{"ignore_not_array",
		 ct_qcfg({ct_group(fp8_weights_args("channel"), linear)}, "float-quantized", R"("lm_head")")},
		{"ignore_non_string_entry",
		 ct_qcfg({ct_group(fp8_weights_args("channel"), linear)}, "float-quantized", R"(["lm_head",3])")},
		{"ignore_bad_regex",
		 ct_qcfg({ct_group(fp8_weights_args("channel"), linear)}, "float-quantized", R"(["re:(unclosed"])")},
		{"format_not_string",
		 R"({"config_groups":{"group_0":)" + ct_group(fp8_weights_args("channel"), linear) +
			 R"(},"format":7,"quant_method":"compressed-tensors"})"},
		{"num_bits_not_int",
		 ct_qcfg({ct_group(R"({"num_bits":"8","type":"float","strategy":"channel","symmetric":true})", linear)},
			 "float-quantized", "[]")},
		{"symmetric_not_bool",
		 ct_qcfg({ct_group(R"({"num_bits":8,"type":"float","strategy":"channel","symmetric":"yes"})", linear)},
			 "float-quantized", "[]")},
	};
	for (const Case &c : cases) {
		const OpenOutcome o = open_checkpoint(std::string("einval_cfg_") + c.tag,
						      qwen3_config_json(d, c.qcfg), norm_only);
		CHECK(o.rc == -EINVAL, (std::string("expected -EINVAL for ") + c.tag + ": " + o.err).c_str());
	}

	/* Groups whose `targets` overlap on one module with different schemes are ambiguous. */
	{
		std::vector<SfTensor> ts;
		add_ct_fp8_2d(ts, nullptr, "model.layers.0.self_attn.q_proj", 64u, 64u, Fp8Strategy::Channel, 1u, 1u,
			      PlaneDtype::F32, rng);
		const OpenOutcome o = open_checkpoint(
			"einval_overlapping_groups",
			qwen3_config_json(d, ct_qcfg({ct_group(fp8_weights_args("channel"), linear),
						      ct_group(fp8_weights_args("tensor"), R"(["re:.*q_proj"])")},
						     "float-quantized", "[]")),
			ts);
		CHECK(o.rc == -EINVAL && o.err.find("group") != std::string::npos,
		      "overlapping groups with different strategies must be rejected");
	}

	std::printf("[PASS] ct_malformed_configs_einval\n");
}

void test_ct_malformed_fp8_checkpoints_einval()
{
	const ModelDims d{32u, 1u, 64u, 64u, 2u, 1u, 32u};
	std::mt19937 rng(9900u);
	const std::string linear = R"(["Linear"])";
	const std::string stem = "model.layers.0.self_attn.q_proj";
	const std::string chan_cfg = qwen3_config_json(
		d, ct_qcfg({ct_group(fp8_weights_args("channel"), linear)}, "float-quantized", R"(["lm_head"])"));

	auto base = [&](Fp8Strategy st = Fp8Strategy::Channel) {
		std::vector<SfTensor> ts;
		add_ct_fp8_2d(ts, nullptr, stem, 64u, 64u, st, 64u, 64u, PlaneDtype::F32, rng);
		return ts;
	};

	/* Missing / ill-typed companion scale tensors. */
	{
		std::vector<SfTensor> ts = base();
		ts.pop_back();
		const OpenOutcome o = open_checkpoint("fp8_missing_scale", chan_cfg, ts);
		CHECK(o.rc == -EINVAL && o.err.find("weight_scale") != std::string::npos,
		      "missing .weight_scale must be -EINVAL");
	}
	{
		std::vector<SfTensor> ts = base();
		SfTensor *sc = find_sf(ts, stem + ".weight_scale");
		sc->dtype = "U8";
		sc->bytes.assign(64u, 1u);
		sc->shape = {64u, 1u};
		CHECK(open_checkpoint("fp8_scale_dtype", chan_cfg, ts).rc == -EINVAL,
		      "non-float scale dtype must be -EINVAL");
	}

	/* Scale shape that contradicts the configured strategy. */
	{
		std::vector<SfTensor> ts = base();
		SfTensor *sc = find_sf(ts, stem + ".weight_scale");
		sc->shape = {63u, 1u};
		sc->bytes.resize(63u * 4u);
		CHECK(open_checkpoint("fp8_channel_wrong_rows", chan_cfg, ts).rc == -EINVAL,
		      "channel scale with wrong row count must be -EINVAL");
	}
	{
		std::vector<SfTensor> ts = base(Fp8Strategy::Block);  /* [1, 1] block grid on a channel config */
		CHECK(open_checkpoint("fp8_block_data_channel_cfg", chan_cfg, ts).rc == -EINVAL,
		      "block-shaped scale under strategy=channel must be -EINVAL");
	}
	{
		std::vector<SfTensor> ts = base(Fp8Strategy::Channel);
		const std::string tensor_cfg = qwen3_config_json(
			d, ct_qcfg({ct_group(fp8_weights_args("tensor"), linear)}, "float-quantized", "[]"));
		CHECK(open_checkpoint("fp8_channel_data_tensor_cfg", tensor_cfg, ts).rc == -EINVAL,
		      "[R,1] scale under strategy=tensor must be -EINVAL");
	}
	{
		/* 128x128 weight with configured [64,64] blocks needs a [2,2] grid; [3,2] and [1,2] are wrong. */
		const std::string block_cfg = qwen3_config_json(
			d, ct_qcfg({ct_group(fp8_weights_args("block", "[64,64]"), linear)}, "float-quantized", "[]"));
		for (const std::vector<uint64_t> &bad : {std::vector<uint64_t>{3u, 2u}, std::vector<uint64_t>{1u, 2u},
							  std::vector<uint64_t>{2u, 2u, 1u}}) {
			std::vector<SfTensor> ts;
			ts.push_back(SfTensor{stem + ".weight", "F8_E4M3", {128u, 128u}, std::vector<uint8_t>(128u * 128u, 0x30u)});
			size_t n = 1u;
			for (uint64_t v : bad)
				n *= static_cast<size_t>(v);
			ts.push_back(SfTensor{stem + ".weight_scale", "F32", bad, std::vector<uint8_t>(n * 4u, 0u)});
			CHECK(open_checkpoint("fp8_block_grid", block_cfg, ts).rc == -EINVAL,
			      "block scale grid that does not match ceil(R/br) x ceil(K/bc) must be -EINVAL");
		}
	}

	/* Malformed FP8 weight tensors. */
	{
		std::vector<SfTensor> ts = base();
		ts.push_back(SfTensor{"model.layers.0.self_attn.q_proj.bias", "F8_E4M3", {64u}, std::vector<uint8_t>(64u, 0x30u)});
		CHECK(open_checkpoint("fp8_non_weight", chan_cfg, ts).rc == -EINVAL,
		      "F8_E4M3 tensor without a .weight suffix must be -EINVAL");
	}
	{
		std::vector<SfTensor> ts;
		ts.push_back(SfTensor{stem + ".weight", "F8_E4M3", {64u}, std::vector<uint8_t>(64u, 0x30u)});
		ts.push_back(SfTensor{stem + ".weight_scale", "F32", {1u}, encode_f32({0.5f})});
		CHECK(open_checkpoint("fp8_rank1", chan_cfg, ts).rc == -EINVAL, "rank-1 FP8 weight must be -EINVAL");
	}

	/* `ignore` semantics: exact names and Python re.match-style (prefix-anchored) regexes. */
	{
		const std::string gate = "model.layers.0.mlp.gate";
		auto gate_ts = [&](const std::string &name) {
			std::vector<SfTensor> ts;
			add_ct_fp8_2d(ts, nullptr, name, 64u, 64u, Fp8Strategy::Channel, 1u, 1u, PlaneDtype::F32, rng);
			return ts;
		};
		auto cfg_with_ignore = [&](const std::string &ignore_json) {
			return qwen3_config_json(d, ct_qcfg({ct_group(fp8_weights_args("channel"), linear)},
							    "float-quantized", ignore_json));
		};
		/* A quantized payload inside an ignored module contradicts the checkpoint's own config. */
		const OpenOutcome exact = open_checkpoint("fp8_ignored_exact", cfg_with_ignore(R"(["model.layers.0.mlp.gate"])"),
							  gate_ts(gate));
		CHECK(exact.rc == -EINVAL && exact.err.find("ignore") != std::string::npos,
		      "quantized tensor in an exact-name ignored module must be -EINVAL");
		CHECK(open_checkpoint("fp8_ignored_regex", cfg_with_ignore(R"(["re:.*mlp.gate$"])"), gate_ts(gate)).rc == -EINVAL,
		      "quantized tensor in a regex-ignored module must be -EINVAL");
		/* `mlp.gate_proj` is neither the exact name nor matched by the `$`-anchored regex. */
		CHECK(open_checkpoint("fp8_not_ignored_exact", cfg_with_ignore(R"(["model.layers.0.mlp.gate"])"),
				      gate_ts(gate + "_proj")).rc == 0,
		      "exact ignore entries must not prefix-match sibling modules");
		CHECK(open_checkpoint("fp8_not_ignored_anchored", cfg_with_ignore(R"(["re:.*mlp.gate$"])"),
				      gate_ts(gate + "_proj")).rc == 0,
		      "'$'-anchored ignore regex must not match mlp.gate_proj");
		/* re: patterns use re.match semantics: anchored at the start, free at the end. */
		CHECK(open_checkpoint("fp8_ignored_prefix", cfg_with_ignore(R"(["re:model.layers.0.mlp.gate"])"),
				      gate_ts(gate + "_proj")).rc == -EINVAL,
		      "unanchored re: ignore patterns match as a prefix (Python re.match)");
		CHECK(open_checkpoint("fp8_ignored_lm_head", cfg_with_ignore(R"(["lm_head"])"), gate_ts("lm_head")).rc == -EINVAL,
		      "quantized lm_head listed in ignore must be -EINVAL");
	}

	/* A quantized tensor needs a config group of the matching scheme that targets it. */
	{
		const std::string only_attn = qwen3_config_json(
			d, ct_qcfg({ct_group(fp8_weights_args("channel"), R"(["re:.*self_attn.*"])")}, "float-quantized", "[]"));
		std::vector<SfTensor> ts;
		add_ct_fp8_2d(ts, nullptr, "model.layers.0.mlp.up_proj", 64u, 64u, Fp8Strategy::Channel, 1u, 1u,
			      PlaneDtype::F32, rng);
		const OpenOutcome o = open_checkpoint("fp8_no_matching_target", only_attn, ts);
		CHECK(o.rc == -EINVAL && o.err.find("up_proj") != std::string::npos,
		      "FP8 tensor outside every group's targets must be -EINVAL");

		const std::string only_nvfp4 = qwen3_config_json(
			d, ct_qcfg({ct_group(nvfp4_weights_args(), linear)}, "nvfp4-pack-quantized", "[]"));
		CHECK(open_checkpoint("fp8_data_nvfp4_cfg", only_nvfp4, base()).rc == -EINVAL,
		      "FP8 tensor under an NVFP4-only config must be -EINVAL");

		/* An exact-name target covers only that module: no prefix matching, no wildcard. */
		const std::string only_q = qwen3_config_json(
			d, ct_qcfg({ct_group(fp8_weights_args("channel"), R"(["model.layers.0.self_attn.q_proj"])")},
				   "float-quantized", "[]"));
		std::vector<SfTensor> two;
		add_ct_fp8_2d(two, nullptr, "model.layers.0.self_attn.q_proj", 64u, 64u, Fp8Strategy::Channel, 1u, 1u,
			      PlaneDtype::F32, rng);
		CHECK(open_checkpoint("fp8_exact_target_hit", only_q, two).rc == 0,
		      "an exact-name target must cover its module");
		add_ct_fp8_2d(two, nullptr, "model.layers.0.self_attn.o_proj", 64u, 64u, Fp8Strategy::Channel, 1u, 1u,
			      PlaneDtype::F32, rng);
		const OpenOutcome o2 = open_checkpoint("fp8_exact_target_miss", only_q, two);
		CHECK(o2.rc == -EINVAL && o2.err.find("o_proj") != std::string::npos,
		      "an exact-name target must not cover sibling modules");
	}

	/* Stacked experts must agree on layout / dtype / count. */
	{
		const MoeDims md{32u, 1u, 64u, 2u, 1u, 32u, 3u, 1u, 32u, 0u};
		const std::string moe_cfg = qwen35_moe_config_json(
			md, ct_qcfg({ct_group(fp8_weights_args("channel"), linear)}, "float-quantized", "[]"));
		auto expert_name = [](uint32_t e) { return "model.layers.0.mlp.experts." + std::to_string(e) + ".gate_proj"; };

		std::vector<SfTensor> hetero;
		add_ct_fp8_2d(hetero, nullptr, expert_name(0u), 32u, 64u, Fp8Strategy::Channel, 1u, 1u, PlaneDtype::F32, rng);
		add_ct_fp8_2d(hetero, nullptr, expert_name(1u), 32u, 64u, Fp8Strategy::Channel, 1u, 1u, PlaneDtype::BF16, rng);
		CHECK(open_checkpoint("fp8_hetero_experts", moe_cfg, hetero).rc == -EINVAL,
		      "heterogeneous per-expert scale dtypes must be -EINVAL");

		std::vector<SfTensor> gap;
		add_ct_fp8_2d(gap, nullptr, expert_name(0u), 32u, 64u, Fp8Strategy::Channel, 1u, 1u, PlaneDtype::F32, rng);
		add_ct_fp8_2d(gap, nullptr, expert_name(2u), 32u, 64u, Fp8Strategy::Channel, 1u, 1u, PlaneDtype::F32, rng);
		CHECK(open_checkpoint("fp8_expert_gap", moe_cfg, gap).rc == -EINVAL,
		      "non-contiguous expert indices must be -EINVAL");

		std::vector<SfTensor> dup;
		add_ct_fp8_2d(dup, nullptr, expert_name(0u), 32u, 64u, Fp8Strategy::Channel, 1u, 1u, PlaneDtype::F32, rng);
		add_ct_fp8_2d(dup, nullptr, "language_model." + expert_name(0u), 32u, 64u, Fp8Strategy::Channel, 1u, 1u,
			      PlaneDtype::F32, rng);
		CHECK(open_checkpoint("fp8_expert_dup", moe_cfg, dup).rc == -EINVAL,
		      "duplicate expert index must be -EINVAL");

		std::vector<SfTensor> conflict;
		add_ct_fp8_3d(conflict, nullptr, "model.layers.0.mlp.switch_mlp.gate_proj", 2u, 32u, 64u, Fp8Strategy::Channel,
			      1u, 1u, PlaneDtype::F32, rng, {2u, 32u}, false);
		add_ct_fp8_2d(conflict, nullptr, expert_name(0u), 32u, 64u, Fp8Strategy::Channel, 1u, 1u, PlaneDtype::F32, rng);
		CHECK(open_checkpoint("fp8_3d_and_per_expert", moe_cfg, conflict).rc == -EINVAL,
		      "native 3D tensor plus per-expert 2D tensors must be -EINVAL");
	}

	/* Duplicate canonical tensor via two raw prefixes. */
	{
		std::vector<SfTensor> ts = base();
		add_ct_fp8_2d(ts, nullptr, "language_model." + stem, 64u, 64u, Fp8Strategy::Channel, 1u, 1u, PlaneDtype::F32, rng);
		CHECK(open_checkpoint("fp8_dup_canonical", chan_cfg, ts).rc == -EINVAL,
		      "duplicate canonical tensor must be -EINVAL");
	}

	std::printf("[PASS] ct_malformed_fp8_checkpoints_einval\n");
}

void test_ct_malformed_nvfp4_checkpoints_einval()
{
	const ModelDims d{32u, 1u, 64u, 64u, 2u, 1u, 32u};
	std::mt19937 rng(10000u);
	const std::string stem = "model.layers.0.self_attn.q_proj";
	const std::string cfg = qwen3_config_json(
		d, ct_qcfg({ct_group(nvfp4_weights_args(), R"(["Linear"])")}, "nvfp4-pack-quantized", R"(["lm_head"])"));

	const float input_scale = 17.0f;
	auto base = [&](bool with_input = true) {
		std::vector<SfTensor> ts;
		add_ct_nvfp4_2d(ts, nullptr, stem, 32u, 64u, 8.0f, with_input ? &input_scale : nullptr, rng);
		return ts;
	};

	/* Sanity: the unmodified base checkpoint is valid. */
	CHECK(open_checkpoint("nvfp4_base_valid", cfg, base()).rc == 0, "unmodified NVFP4 base checkpoint must open");

	/* Missing / ill-typed / ill-shaped companions. */
	{
		std::vector<SfTensor> ts = base();
		ts.erase(std::remove_if(ts.begin(), ts.end(), [&](const SfTensor &t) { return t.name == stem + ".weight_scale"; }),
			 ts.end());
		const OpenOutcome o = open_checkpoint("nvfp4_missing_scale", cfg, ts);
		CHECK(o.rc == -EINVAL && o.err.find("weight_scale") != std::string::npos,
		      "missing .weight_scale must be -EINVAL");
	}
	{
		std::vector<SfTensor> ts = base();
		ts.erase(std::remove_if(ts.begin(), ts.end(),
					[&](const SfTensor &t) { return t.name == stem + ".weight_global_scale"; }),
			 ts.end());
		const OpenOutcome o = open_checkpoint("nvfp4_missing_global_scale", cfg, ts);
		CHECK(o.rc == -EINVAL && o.err.find("weight_global_scale") != std::string::npos,
		      "missing .weight_global_scale must be -EINVAL");
	}
	{
		std::vector<SfTensor> ts = base();
		SfTensor *sc = find_sf(ts, stem + ".weight_scale");
		sc->dtype = "BF16";
		sc->bytes.assign(sc->bytes.size() * 2u, 0u);
		CHECK(open_checkpoint("nvfp4_scale_dtype", cfg, ts).rc == -EINVAL,
		      "non-F8_E4M3 weight_scale must be -EINVAL");
	}
	for (const uint64_t cols : {3u, 5u}) {  /* K/16 == 4 expected */
		std::vector<SfTensor> ts = base();
		SfTensor *sc = find_sf(ts, stem + ".weight_scale");
		sc->shape = {32u, cols};
		sc->bytes.assign(32u * cols, 0x30u);
		CHECK(open_checkpoint("nvfp4_scale_shape_" + std::to_string(cols), cfg, ts).rc == -EINVAL,
		      "weight_scale shape not [R, K/16] must be -EINVAL");
	}
	for (const uint8_t nan_byte : {static_cast<uint8_t>(0x7Fu), static_cast<uint8_t>(0xFFu)}) {
		std::vector<SfTensor> ts = base();
		find_sf(ts, stem + ".weight_scale")->bytes[5] = nan_byte;
		CHECK(open_checkpoint("nvfp4_scale_nan_" + std::to_string(nan_byte), cfg, ts).rc == -EINVAL,
		      "FP8 E4M3FN NaN block scale must be -EINVAL");
	}

	/* Malformed packed weights. */
	{
		std::vector<SfTensor> ts = base();
		SfTensor *w = find_sf(ts, stem + ".weight_packed");
		w->dtype = "I32";
		w->bytes.assign(32u * 8u * 4u, 0u);
		w->shape = {32u, 8u};
		CHECK(open_checkpoint("nvfp4_packed_i32", cfg, ts).rc == -EINVAL,
		      "weight_packed must be U8 (I32 packed ints are not NVFP4)");
	}
	{
		std::vector<SfTensor> ts = base();
		SfTensor *w = find_sf(ts, stem + ".weight_packed");
		w->shape = {32u * 32u};
		CHECK(open_checkpoint("nvfp4_packed_rank1", cfg, ts).rc == -EINVAL, "rank-1 weight_packed must be -EINVAL");
	}
	{
		std::vector<SfTensor> ts;
		const uint64_t R = 8u, K_half = 7u;  /* K = 14, not a multiple of 16 */
		ts.push_back(SfTensor{stem + ".weight_packed", "U8", {R, K_half}, std::vector<uint8_t>(R * K_half, 0x11u)});
		ts.push_back(SfTensor{stem + ".weight_scale", "F8_E4M3", {R, 1u}, std::vector<uint8_t>(R, 0x30u)});
		ts.push_back(SfTensor{stem + ".weight_global_scale", "F32", {1u}, encode_f32({8.0f})});
		CHECK(open_checkpoint("nvfp4_k_not_multiple_of_16", cfg, ts).rc == -EINVAL,
		      "K not divisible by 16 must be -EINVAL");
	}
	{
		std::vector<SfTensor> ts = base();
		ts.push_back(SfTensor{stem + ".weight", "BF16", {32u, 64u}, std::vector<uint8_t>(32u * 64u * 2u, 0u)});
		CHECK(open_checkpoint("nvfp4_weight_and_packed", cfg, ts).rc == -EINVAL,
		      "both .weight and .weight_packed present must be -EINVAL");
	}

	/* weight_global_scale / input_global_scale values: must be finite and strictly positive,
	 * and the reciprocal must stay finite. */
	const float inf = std::numeric_limits<float>::infinity();
	const float nan = std::numeric_limits<float>::quiet_NaN();
	const float denorm = std::numeric_limits<float>::denorm_min();  /* 1 / denorm_min overflows to +inf */
	struct BadScale {
		const char *tag;
		float       v;
	};
	const BadScale bad[] = {
		{"zero", 0.0f}, {"neg_zero", -0.0f}, {"negative", -3.0f}, {"nan", nan},
		{"pos_inf", inf}, {"neg_inf", -inf}, {"denormal_reciprocal_overflow", denorm},
	};
	for (const BadScale &b : bad) {
		std::vector<SfTensor> ts = base();
		find_sf(ts, stem + ".weight_global_scale")->bytes = encode_f32({b.v});
		const OpenOutcome o = open_checkpoint(std::string("nvfp4_gs_") + b.tag, cfg, ts);
		CHECK(o.rc == -EINVAL && o.err.find("weight_global_scale") != std::string::npos,
		      (std::string("weight_global_scale=") + b.tag + " must be -EINVAL: " + o.err).c_str());
	}
	for (const BadScale &b : bad) {
		if (b.v == denorm)
			continue;  /* input_global_scale is not inverted, so only non-positive / non-finite values are invalid */
		std::vector<SfTensor> ts = base();
		find_sf(ts, stem + ".input_global_scale")->bytes = encode_f32({b.v});
		const OpenOutcome o = open_checkpoint(std::string("nvfp4_is_") + b.tag, cfg, ts);
		CHECK(o.rc == -EINVAL && o.err.find("input_global_scale") != std::string::npos,
		      (std::string("input_global_scale=") + b.tag + " must be -EINVAL: " + o.err).c_str());
	}
	{
		std::vector<SfTensor> ts = base();
		SfTensor *g = find_sf(ts, stem + ".weight_global_scale");
		g->dtype = "BF16";
		g->bytes.assign(2u, 0u);
		CHECK(open_checkpoint("nvfp4_gs_dtype", cfg, ts).rc == -EINVAL, "weight_global_scale must be F32");
	}
	{
		std::vector<SfTensor> ts = base();
		SfTensor *g = find_sf(ts, stem + ".weight_global_scale");
		g->shape = {2u};
		g->bytes = encode_f32({8.0f, 8.0f});
		CHECK(open_checkpoint("nvfp4_gs_shape_2d", cfg, ts).rc == -EINVAL,
		      "2D weight_global_scale must be a single scalar");
	}
	{
		std::vector<SfTensor> ts = base();
		SfTensor *g = find_sf(ts, stem + ".input_global_scale");
		g->dtype = "BF16";
		g->bytes.assign(2u, 0u);
		CHECK(open_checkpoint("nvfp4_is_dtype", cfg, ts).rc == -EINVAL, "input_global_scale must be F32");
	}

	/* 3D experts: shape / value validation of per-expert scales, and group coverage. */
	{
		const MoeDims md{32u, 1u, 64u, 2u, 1u, 32u, 3u, 1u, 32u, 0u};
		const std::string moe_cfg = qwen35_moe_config_json(
			md, ct_qcfg({ct_group(nvfp4_weights_args(), R"(["Linear"])")}, "nvfp4-pack-quantized", "[]"));
		const std::string e_stem = "model.layers.0.mlp.switch_mlp.gate_proj";
		auto moe_base = [&](const std::vector<float> &gs, const std::vector<uint64_t> &gs_shape) {
			std::vector<SfTensor> ts;
			add_ct_nvfp4_3d(ts, nullptr, e_stem, 3u, 32u, 64u, gs, gs_shape, nullptr, nullptr, rng);
			return ts;
		};
		CHECK(open_checkpoint("nvfp4_moe_valid", moe_cfg, moe_base({2.0f, 4.0f, 8.0f}, {3u})).rc == 0,
		      "valid per-expert 3D NVFP4 checkpoint must open");
		CHECK(open_checkpoint("nvfp4_moe_gs_wrong_count", moe_cfg, moe_base({2.0f, 4.0f, 8.0f, 16.0f}, {4u})).rc == -EINVAL,
		      "per-expert global scale count != E must be -EINVAL");
		CHECK(open_checkpoint("nvfp4_moe_gs_middle_zero", moe_cfg, moe_base({2.0f, 0.0f, 8.0f}, {3u})).rc == -EINVAL,
		      "a zero entry in a per-expert global scale must be -EINVAL");
		CHECK(open_checkpoint("nvfp4_moe_gs_middle_nan", moe_cfg, moe_base({2.0f, 4.0f, nan}, {3u})).rc == -EINVAL,
		      "a NaN entry in a per-expert global scale must be -EINVAL");
		CHECK(open_checkpoint("nvfp4_moe_gs_denorm", moe_cfg, moe_base({2.0f, denorm, 8.0f}, {3u})).rc == -EINVAL,
		      "a per-expert global scale whose reciprocal overflows must be -EINVAL");

		/* Stacked per-expert: experts disagreeing on the optional input scale are heterogeneous. */
		std::vector<SfTensor> hetero;
		const float is = 5.0f;
		add_ct_nvfp4_2d(hetero, nullptr, "model.layers.0.mlp.experts.0.gate_proj", 32u, 64u, 4.0f, &is, rng);
		add_ct_nvfp4_2d(hetero, nullptr, "model.layers.0.mlp.experts.1.gate_proj", 32u, 64u, 4.0f, nullptr, rng);
		CHECK(open_checkpoint("nvfp4_hetero_input_scale", moe_cfg, hetero).rc == -EINVAL,
		      "stacked experts that disagree on input_global_scale presence must be -EINVAL");
	}

	/* An NVFP4 tensor under an FP8-only config has no matching group. */
	{
		const std::string fp8_only = qwen3_config_json(
			d, ct_qcfg({ct_group(fp8_weights_args("channel"), R"(["Linear"])")}, "float-quantized", "[]"));
		CHECK(open_checkpoint("nvfp4_data_fp8_cfg", fp8_only, base()).rc == -EINVAL,
		      "weight_packed under an FP8-only config must be -EINVAL");
	}

	std::printf("[PASS] ct_malformed_nvfp4_checkpoints_einval\n");
}

void test_ct_enoent_for_unknown_tensor()
{
	const ModelDims d{32u, 1u, 64u, 64u, 2u, 1u, 32u};
	TempDir td("enoent");
	write_text(td.path / "config.json",
		   qwen3_config_json(d, ct_qcfg({ct_group(fp8_weights_args("channel"), R"(["Linear"])")},
						"float-quantized", "[]")));
	std::mt19937 rng(10100u);
	std::vector<SfTensor> ct;
	add_ct_fp8_2d(ct, nullptr, "model.layers.0.self_attn.q_proj", 64u, 64u, Fp8Strategy::Channel, 1u, 1u,
		      PlaneDtype::F32, rng);
	add_float_sf_tensor(ct, "model.norm.weight", {64u}, std::vector<float>(64u, 1.0f), "BF16");
	write_safetensors_file(td.path / "model.safetensors", ct);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());

	TensorView missing{};
	missing.name   = "blk.99.does_not_exist.weight";
	missing.format = WeightFormat::GgmlBlock;
	missing.type   = GgmlType::BF16;
	std::vector<std::vector<uint8_t>> psc;
	WeightBundle wb{};
	CHECK(store->materialize_bundle(missing, psc, wb, &err) == -ENOENT,
	      "materialize_bundle on an unknown tensor must return -ENOENT");
	std::vector<uint8_t> scratch;
	const uint8_t *ptr = nullptr;
	size_t nb = 0u;
	CHECK(store->materialize_tensor(missing, scratch, &ptr, &nb, &err) == -ENOENT,
	      "materialize_tensor on an unknown tensor must return -ENOENT");

	/* A caller-supplied multi-plane descriptor is refused before any lookup or scratch use. */
	TensorView bogus_fp8 = missing;
	bogus_fp8.format = WeightFormat::Fp8Block2D;
	CHECK(materialize_tensor_rejects_multi_plane(*store, bogus_fp8),
	      "Fp8Block2D descriptors must fail fast with -ENOTSUP regardless of name");
	TensorView bogus_fp4 = missing;
	bogus_fp4.format = WeightFormat::Fp4;
	CHECK(materialize_tensor_rejects_multi_plane(*store, bogus_fp4),
	      "Fp4 descriptors must fail fast with -ENOTSUP regardless of name");

	std::printf("[PASS] ct_enoent_for_unknown_tensor\n");
}

/* -------------------------------------------------------------------------- */
/* End-to-end CPU parity vs dequantized F32 reference                           */
/* -------------------------------------------------------------------------- */

/* (ct checkpoint tensors, f32 reference tensors, canonical linear stem, R, K, running slot index). */
using LinearAdder = std::function<void(std::vector<SfTensor> &, std::vector<SfTensor> &,
				       const std::string &, uint64_t, uint64_t, uint32_t)>;

struct ParityResult {
	float prefill = 0.0f;
	float decode  = 0.0f;
};

/* Runs a 4-token prefill and a 1-token decode on both checkpoints; returns "" or a failure message. */
std::string run_cpu_parity(const std::string &ct_dir,
			   const std::string &ref_dir,
			   uint32_t n_layers,
			   uint32_t vocab,
			   const int32_t prefill_toks[4],
			   int32_t decode_tok,
			   ParityResult &out)
{
	std::unique_ptr<ModelStore> s_ct, s_ref;
	std::string err;
	if (open_model_store(ct_dir, s_ct, &err) != 0)
		return "open compressed-tensors store: " + err;
	if (open_model_store(ref_dir, s_ref, &err) != 0)
		return "open reference store: " + err;
	ModelConfig cfg_ct, cfg_ref;
	if (s_ct->parse_model_config(cfg_ct, &err) != 0 || s_ref->parse_model_config(cfg_ref, &err) != 0)
		return "parse_model_config: " + err;

	auto cpu_ct  = create_cpu_backend();
	auto cpu_ref = create_cpu_backend();
	if (cpu_ct->load_model(*s_ct, cfg_ct, 0u, n_layers, true, true) != 0)
		return "load_model (compressed-tensors)";
	if (cpu_ref->load_model(*s_ref, cfg_ref, 0u, n_layers, true, true) != 0)
		return "load_model (reference)";
	if (cpu_ct->alloc_state(32u) != 0 || cpu_ref->alloc_state(32u) != 0)
		return "alloc_state";

	std::vector<float> l_ct(vocab, 0.0f), l_ref(vocab, 0.0f);
	auto diff = [&](const char *what, float &max_diff) -> std::string {
		for (uint32_t i = 0u; i < vocab; i++) {
			if (!std::isfinite(l_ct[i]) || !std::isfinite(l_ref[i]))
				return std::string("non-finite ") + what + " logits";
			max_diff = std::max(max_diff, std::fabs(l_ct[i] - l_ref[i]));
		}
		return {};
	};

	if (cpu_ct->embed_tokens(prefill_toks, 4u) != 0 ||
	    cpu_ct->run_layer_range(0u, n_layers, 0u, 4u) != 0 ||
	    cpu_ct->final_norm_and_lm_head(4u, true, l_ct.data()) != 0)
		return "compressed-tensors prefill";
	if (cpu_ref->embed_tokens(prefill_toks, 4u) != 0 ||
	    cpu_ref->run_layer_range(0u, n_layers, 0u, 4u) != 0 ||
	    cpu_ref->final_norm_and_lm_head(4u, true, l_ref.data()) != 0)
		return "reference prefill";
	if (std::string m = diff("prefill", out.prefill); !m.empty())
		return m;

	if (cpu_ct->embed_tokens(&decode_tok, 1u) != 0 ||
	    cpu_ct->run_layer_range(0u, n_layers, 4u, 1u) != 0 ||
	    cpu_ct->final_norm_and_lm_head(1u, true, l_ct.data()) != 0)
		return "compressed-tensors decode";
	if (cpu_ref->embed_tokens(&decode_tok, 1u) != 0 ||
	    cpu_ref->run_layer_range(0u, n_layers, 4u, 1u) != 0 ||
	    cpu_ref->final_norm_and_lm_head(1u, true, l_ref.data()) != 0)
		return "reference decode";
	return diff("decode", out.decode);
}

/* Dense 2-layer Qwen3: plain embeddings / norms / lm_head, linears supplied by `add_lin`. */
void build_dense_e2e_checkpoint(const fs::path &dir_ct,
				const fs::path &dir_ref,
				const ModelDims &d,
				const std::string &qcfg_json,
				std::mt19937 &rng,
				const LinearAdder &add_lin)
{
	write_text(dir_ct / "config.json", qwen3_config_json(d, qcfg_json));
	write_text(dir_ref / "config.json", qwen3_config_json(d, ""));

	std::vector<SfTensor> ct, ref;
	auto add_shared = [&](const std::string &name, const std::vector<uint64_t> &shape, const std::vector<float> &vals) {
		add_float_sf_tensor(ct, name, shape, vals, "BF16");
		add_float_sf_tensor(ref, name, shape, vals, "BF16");
	};
	std::uniform_real_distribution<float> edist(-0.2f, 0.2f);
	std::vector<float> emb(d.V * d.D), head(d.V * d.D);
	for (float &v : emb)
		v = edist(rng);
	for (float &v : head)
		v = edist(rng);
	add_shared("model.embed_tokens.weight", {d.V, d.D}, emb);
	add_shared("model.norm.weight", {d.D}, std::vector<float>(d.D, 1.0f));
	add_shared("lm_head.weight", {d.V, d.D}, head);

	uint32_t slot = 0u;
	for (uint32_t l = 0u; l < d.L; l++) {
		const std::string p = "model.layers." + std::to_string(l) + ".";
		add_shared(p + "input_layernorm.weight", {d.D}, std::vector<float>(d.D, 1.0f));
		add_shared(p + "post_attention_layernorm.weight", {d.D}, std::vector<float>(d.D, 1.0f));
		add_shared(p + "self_attn.q_norm.weight", {d.HD}, std::vector<float>(d.HD, 1.0f));
		add_shared(p + "self_attn.k_norm.weight", {d.HD}, std::vector<float>(d.HD, 1.0f));
		add_lin(ct, ref, p + "self_attn.q_proj", d.NH * d.HD, d.D, slot++);
		add_lin(ct, ref, p + "self_attn.k_proj", d.NKV * d.HD, d.D, slot++);
		add_lin(ct, ref, p + "self_attn.v_proj", d.NKV * d.HD, d.D, slot++);
		add_lin(ct, ref, p + "self_attn.o_proj", d.D, d.NH * d.HD, slot++);
		add_lin(ct, ref, p + "mlp.gate_proj", d.FF, d.D, slot++);
		add_lin(ct, ref, p + "mlp.up_proj", d.FF, d.D, slot++);
		add_lin(ct, ref, p + "mlp.down_proj", d.D, d.FF, slot++);
	}
	write_safetensors_file(dir_ct / "model.safetensors", ct);
	write_safetensors_file(dir_ref / "model.safetensors", ref);
}

/*
 * Qwen3.5 MoE (1 LinearAttention layer, per-expert experts.{e}.*, shared expert,
 * zero-centered norms) sized for NVFP4 (K multiples of 16) or FP8 block-32 tails.
 */
void build_qwen35_moe_e2e_checkpoint(const fs::path &dir_ct,
				     const fs::path &dir_ref,
				     const std::string &qcfg_json,
				     uint32_t dff_e,
				     uint32_t dff_s,
				     bool multishard,
				     std::mt19937 &rng,
				     const LinearAdder &add_lin)
{
	const uint32_t V = 64u, D = 64u, NH = 4u, NKV = 2u, HD = 16u;
	const uint32_t SKH = 2u, SVH = 2u, SKD = 16u, SVD = 16u;
	const uint32_t SQKV = 2u * SKH * SKD + SVH * SVD;
	const uint32_t SINN = SVH * SVD;
	const uint32_t NE = 4u, NK = 2u;

	auto make_cfg = [&](bool with_q) {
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
		tc["full_attention_interval"]         = 4;
		tc["linear_conv_kernel_dim"]          = 4;
		tc["linear_num_key_heads"]            = static_cast<int64_t>(SKH);
		tc["linear_num_value_heads"]          = static_cast<int64_t>(SVH);
		tc["linear_key_head_dim"]             = static_cast<int64_t>(SKD);
		tc["linear_value_head_dim"]           = static_cast<int64_t>(SVD);
		tc["num_experts"]                     = static_cast<int64_t>(NE);
		tc["num_experts_per_tok"]             = static_cast<int64_t>(NK);
		tc["moe_intermediate_size"]           = static_cast<int64_t>(dff_e);
		tc["shared_expert_intermediate_size"] = static_cast<int64_t>(dff_s);
		JsonValue lt = JsonValue::make_array();
		lt.push_back("linear_attention");
		tc["layer_types"] = std::move(lt);
		JsonValue root = JsonValue::make_object();
		root["model_type"]  = "qwen3_5_moe";
		root["text_config"] = std::move(tc);
		if (with_q)
			root["quantization_config"] = parse_json_or_die(qcfg_json);
		return json_stringify(root);
	};
	write_text(dir_ct / "config.json", make_cfg(true));
	write_text(dir_ref / "config.json", make_cfg(false));

	std::vector<SfTensor> ct, ref;
	auto add_shared = [&](const std::string &name, const std::vector<uint64_t> &shape,
			      const std::vector<float> &vals, const std::string &dt = "BF16") {
		add_float_sf_tensor(ct, name, shape, vals, dt);
		add_float_sf_tensor(ref, name, shape, vals, dt);
	};
	std::uniform_real_distribution<float> edist(-0.2f, 0.2f);
	std::vector<float> emb(V * D);
	for (float &v : emb)
		v = edist(rng);
	add_shared("language_model.model.embed_tokens.weight", {V, D}, emb);
	add_shared("language_model.model.norm.weight", {D}, std::vector<float>(D, 0.1f));

	const std::string p0 = "language_model.model.layers.0.";
	add_shared(p0 + "input_layernorm.weight", {D}, std::vector<float>(D, 0.05f));
	add_shared(p0 + "post_attention_layernorm.weight", {D}, std::vector<float>(D, -0.05f));

	uint32_t slot = 0u;
	add_lin(ct, ref, p0 + "linear_attn.in_proj_qkv", SQKV, D, slot++);
	add_lin(ct, ref, p0 + "linear_attn.in_proj_z", SINN, D, slot++);
	add_lin(ct, ref, p0 + "linear_attn.in_proj_a", SVH, D, slot++);
	add_lin(ct, ref, p0 + "linear_attn.in_proj_b", SVH, D, slot++);
	add_lin(ct, ref, p0 + "linear_attn.out_proj", D, SINN, slot++);
	add_shared(p0 + "linear_attn.conv1d.weight", {SQKV, 4u, 1u}, std::vector<float>(SQKV * 4u, 0.1f));
	add_shared(p0 + "linear_attn.A_log", {SVH}, std::vector<float>(SVH, -1.0f), "F32");
	add_shared(p0 + "linear_attn.dt_bias", {SVH}, std::vector<float>(SVH, 0.05f));
	add_shared(p0 + "linear_attn.norm.weight", {SVD}, std::vector<float>(SVD, 1.0f));

	std::vector<float> gate_w(NE * D);
	for (float &v : gate_w)
		v = edist(rng);
	add_shared(p0 + "mlp.gate.weight", {NE, D}, gate_w);
	for (uint32_t e = 0u; e < NE; e++) {
		const std::string ep = p0 + "mlp.experts." + std::to_string(e) + ".";
		add_lin(ct, ref, ep + "gate_proj", dff_e, D, slot++);
		add_lin(ct, ref, ep + "up_proj", dff_e, D, slot++);
		add_lin(ct, ref, ep + "down_proj", D, dff_e, slot++);
	}
	add_shared(p0 + "mlp.shared_expert_gate.weight", {1u, D}, std::vector<float>(D, 0.02f));
	add_lin(ct, ref, p0 + "mlp.shared_expert.gate_proj", dff_s, D, slot++);
	add_lin(ct, ref, p0 + "mlp.shared_expert.up_proj", dff_s, D, slot++);
	add_lin(ct, ref, p0 + "mlp.shared_expert.down_proj", D, dff_s, slot++);

	if (multishard)
		write_multishard_checkpoint(dir_ct, ct);
	else
		write_safetensors_file(dir_ct / "model.safetensors", ct);
	write_safetensors_file(dir_ref / "model.safetensors", ref);
}

void test_ct_cpu_e2e_fp8_dense_parity()
{
	/* attention: channel scales; MLP: [64,64] block scales with tail tiles (FF = 96); lm_head ignored. */
	const ModelDims d{64u, 2u, 64u, 96u, 4u, 2u, 16u};
	TempDir td_ct("e2e_fp8_dense"), td_ref("e2e_fp8_dense_ref");
	std::mt19937 rng(20260601u);
	const std::string qcfg = ct_qcfg(
		{ct_group(fp8_weights_args("channel"), R"(["re:.*self_attn.*"])"),
		 ct_group(fp8_weights_args("block", "[64,64]"), R"(["re:.*mlp.*"])")},
		"float-quantized", R"(["lm_head"])");
	const PlaneDtype dts[3] = {PlaneDtype::F32, PlaneDtype::BF16, PlaneDtype::F16};
	build_dense_e2e_checkpoint(td_ct.path, td_ref.path, d, qcfg, rng,
		[&](std::vector<SfTensor> &ct, std::vector<SfTensor> &ref, const std::string &stem,
		    uint64_t R, uint64_t K, uint32_t slot) {
			const bool attn = stem.find("self_attn") != std::string::npos;
			add_ct_fp8_2d(ct, &ref, stem, R, K, attn ? Fp8Strategy::Channel : Fp8Strategy::Block, 64u, 64u,
				      dts[slot % 3u], rng);
		});

	std::unique_ptr<ModelStore> probe;
	std::string err;
	CHECK(open_model_store(td_ct.path.string(), probe, &err) == 0, err.c_str());
	const TensorView *up = probe->find_tensor("blk.1.ffn_up.weight");
	const TensorView *q  = probe->find_tensor("blk.0.attn_q.weight");
	CHECK(up && up->format == WeightFormat::Fp8Block2D && up->bundle.planes[1].layout == PlaneLayout::Tiled2D &&
	      q && q->format == WeightFormat::Fp8Block2D && q->bundle.planes[1].layout == PlaneLayout::OutputVec,
	      "e2e checkpoint must be served through native Fp8Block2D bundles");
	probe.reset();

	const int32_t toks[4] = {1, 7, 13, 29};
	ParityResult r;
	const std::string msg = run_cpu_parity(td_ct.path.string(), td_ref.path.string(), d.L, d.V, toks, 5, r);
	CHECK(msg.empty(), msg.c_str());
	CHECK(r.prefill < 1e-4f, "FP8 dense prefill logit diff must be < 1e-4");
	CHECK(r.decode < 1e-4f, "FP8 dense decode logit diff must be < 1e-4");
	std::printf("[PASS] ct_cpu_e2e_fp8_dense_parity (prefill=%.3e, decode=%.3e)\n", r.prefill, r.decode);
}

void test_ct_cpu_e2e_nvfp4_dense_parity()
{
	const ModelDims d{64u, 2u, 64u, 96u, 4u, 2u, 16u};
	TempDir td_ct("e2e_nvfp4_dense"), td_ref("e2e_nvfp4_dense_ref");
	std::mt19937 rng(20260602u);
	const std::string qcfg = ct_qcfg({ct_group(nvfp4_weights_args(), R"(["Linear"])")},
					 "nvfp4-pack-quantized", R"(["lm_head"])");
	std::uniform_real_distribution<float> gdist(4.0f, 20.0f);
	build_dense_e2e_checkpoint(td_ct.path, td_ref.path, d, qcfg, rng,
		[&](std::vector<SfTensor> &ct, std::vector<SfTensor> &ref, const std::string &stem,
		    uint64_t R, uint64_t K, uint32_t slot) {
			const float gs = gdist(rng);
			const float is = gdist(rng);
			add_ct_nvfp4_2d(ct, &ref, stem, R, K, gs, (slot % 2u == 0u) ? &is : nullptr, rng);
		});

	std::unique_ptr<ModelStore> probe;
	std::string err;
	CHECK(open_model_store(td_ct.path.string(), probe, &err) == 0, err.c_str());
	const TensorView *g = probe->find_tensor("blk.1.ffn_gate.weight");
	CHECK(g && g->format == WeightFormat::Fp4 && g->bundle.n_planes >= 3u,
	      "e2e checkpoint must be served through native Fp4 bundles");
	probe.reset();

	const int32_t toks[4] = {1, 7, 13, 29};
	ParityResult r;
	const std::string msg = run_cpu_parity(td_ct.path.string(), td_ref.path.string(), d.L, d.V, toks, 5, r);
	CHECK(msg.empty(), msg.c_str());
	CHECK(r.prefill < 1e-4f, "NVFP4 dense prefill logit diff must be < 1e-4");
	CHECK(r.decode < 1e-4f, "NVFP4 dense decode logit diff must be < 1e-4");
	std::printf("[PASS] ct_cpu_e2e_nvfp4_dense_parity (prefill=%.3e, decode=%.3e)\n", r.prefill, r.decode);
}

void test_ct_cpu_e2e_fp8_qwen35_moe_parity()
{
	TempDir td_ct("e2e_fp8_moe"), td_ref("e2e_fp8_moe_ref");
	std::mt19937 rng(20260603u);
	/* linear attention: tensor scales; routed experts: [32,32] block scales (tail tiles at 48); shared expert: channel. */
	const std::string qcfg = ct_qcfg(
		{ct_group(fp8_weights_args("tensor"), R"(["re:.*linear_attn.*"])"),
		 ct_group(fp8_weights_args("block", "[32,32]"), R"(["re:.*mlp[.]experts[.].*"])"),
		 ct_group(fp8_weights_args("channel"), R"(["re:.*shared_expert[.].*"])")},
		"float-quantized", R"(["re:.*mlp.gate$","re:.*shared_expert_gate$"])");
	const PlaneDtype dts[3] = {PlaneDtype::F32, PlaneDtype::BF16, PlaneDtype::F16};
	build_qwen35_moe_e2e_checkpoint(td_ct.path, td_ref.path, qcfg, 48u, 48u, /*multishard=*/false, rng,
		[&](std::vector<SfTensor> &ct, std::vector<SfTensor> &ref, const std::string &stem,
		    uint64_t R, uint64_t K, uint32_t slot) {
			Fp8Strategy st = Fp8Strategy::Channel;
			if (stem.find("linear_attn") != std::string::npos)
				st = Fp8Strategy::Tensor;
			else if (stem.find("mlp.experts.") != std::string::npos)
				st = Fp8Strategy::Block;
			add_ct_fp8_2d(ct, &ref, stem, R, K, st, 32u, 32u, dts[slot % 3u], rng);
		});

	std::unique_ptr<ModelStore> probe;
	std::string err;
	CHECK(open_model_store(td_ct.path.string(), probe, &err) == 0, err.c_str());
	const TensorView *ge = probe->find_tensor("blk.0.ffn_gate_exps.weight");
	CHECK(ge && ge->format == WeightFormat::Fp8Block2D && ge->ndims == 3u && ge->dims[2] == 4u,
	      "per-expert FP8 weights must stack into a native 3D Fp8Block2D tensor");
	probe.reset();

	const int32_t toks[4] = {2, 6, 10, 14};
	ParityResult r;
	const std::string msg = run_cpu_parity(td_ct.path.string(), td_ref.path.string(), 1u, 64u, toks, 9, r);
	CHECK(msg.empty(), msg.c_str());
	CHECK(r.prefill < 1e-4f, "Qwen3.5 MoE FP8 prefill logit diff must be < 1e-4");
	CHECK(r.decode < 1e-4f, "Qwen3.5 MoE FP8 decode logit diff must be < 1e-4");
	std::printf("[PASS] ct_cpu_e2e_fp8_qwen35_moe_parity (prefill=%.3e, decode=%.3e)\n", r.prefill, r.decode);
}

void test_ct_cpu_e2e_nvfp4_qwen35_moe_parity()
{
	TempDir td_ct("e2e_nvfp4_moe"), td_ref("e2e_nvfp4_moe_ref");
	std::mt19937 rng(20260604u);
	const std::string qcfg = ct_qcfg({ct_group(nvfp4_weights_args(), R"(["Linear"])")},
					 "nvfp4-pack-quantized",
					 R"(["re:.*mlp.gate$","re:.*shared_expert_gate$"])");
	std::uniform_real_distribution<float> gdist(4.0f, 20.0f);
	build_qwen35_moe_e2e_checkpoint(td_ct.path, td_ref.path, qcfg, 64u, 64u, /*multishard=*/true, rng,
		[&](std::vector<SfTensor> &ct, std::vector<SfTensor> &ref, const std::string &stem,
		    uint64_t R, uint64_t K, uint32_t slot) {
			const float gs = gdist(rng);
			const float is = gdist(rng);
			add_ct_nvfp4_2d(ct, &ref, stem, R, K, gs, (slot % 3u != 0u) ? &is : nullptr, rng);
		});

	std::unique_ptr<ModelStore> probe;
	std::string err;
	CHECK(open_model_store(td_ct.path.string(), probe, &err) == 0, err.c_str());
	const TensorView *de = probe->find_tensor("blk.0.ffn_down_exps.weight");
	CHECK(de && de->format == WeightFormat::Fp4 && de->ndims == 3u && de->dims[2] == 4u,
	      "per-expert NVFP4 weights must stack into a native 3D Fp4 tensor");
	probe.reset();

	const int32_t toks[4] = {2, 6, 10, 14};
	ParityResult r;
	const std::string msg = run_cpu_parity(td_ct.path.string(), td_ref.path.string(), 1u, 64u, toks, 9, r);
	CHECK(msg.empty(), msg.c_str());
	CHECK(r.prefill < 1e-4f, "Qwen3.5 MoE NVFP4 prefill logit diff must be < 1e-4");
	CHECK(r.decode < 1e-4f, "Qwen3.5 MoE NVFP4 decode logit diff must be < 1e-4");
	std::printf("[PASS] ct_cpu_e2e_nvfp4_qwen35_moe_parity (prefill=%.3e, decode=%.3e)\n", r.prefill, r.decode);
}

} /* namespace */

int main()
{
	test_ct_fp8_strategies_zero_copy_and_ignore();
	test_ct_fp8_group_resolution_and_config_lookup();
	test_ct_fp8_moe_native_and_stacked();
	test_ct_nvfp4_dense_reciprocal_and_zero_copy();
	test_ct_nvfp4_moe_native_and_stacked();
	test_ct_mixed_fp8_nvfp4_groups();
	test_ct_activation_and_kv_cache_tensors_are_ignored();
	test_ct_unsupported_schemes_enotsup();
	test_ct_malformed_configs_einval();
	test_ct_malformed_fp8_checkpoints_einval();
	test_ct_malformed_nvfp4_checkpoints_einval();
	test_ct_enoent_for_unknown_tensor();
	test_ct_cpu_e2e_fp8_dense_parity();
	test_ct_cpu_e2e_nvfp4_dense_parity();
	test_ct_cpu_e2e_fp8_qwen35_moe_parity();
	test_ct_cpu_e2e_nvfp4_qwen35_moe_parity();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_compressed_tensors: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_compressed_tensors: ALL TESTS PASSED\n");
	return 0;
}
