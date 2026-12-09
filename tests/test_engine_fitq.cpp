/*
 * Cinder: tests/test_engine_fitq.cpp
 *
 * Offline unit test suite for native FITQ v1.0 (WeightFormat::Fitq):
 *   1. All 19 normative test vectors from FORMAT.md §6.8 (t2, t2p5, t3, t3p5,
 *      t4, t5, t6 on 256-value tiles + ring-160 and ring-32 short rings),
 *      all-zero invariant across all 7 codes, and tail pad-bit rejections.
 *   2. Exact fp64 original-basis Hadamard rotation conformance (FORMAT.md §7.4)
 *      across rot_in in {1, 16, 128, 512, 4096} and rot_out in {1, 16, 128},
 *      plus row dequant, dot product, and row slicing.
 *   3. FitqStore & open_model_store() container conformance: folder + direct
 *      file open, standalone meta.model.config open, zero-copy materialize_bundle,
 *      materialize_tensor -ENOTSUP fast-fail, total_nbytes, and comprehensive
 *      FORMAT.md §11.1 fault-injection refusals.
 *   4. End-to-end CpuRefBackend forward-pass parity on synthetic 1-layer dense
 *      Qwen3 (int8row + packedrow embeddings, t2..t6 projections, plain8 head)
 *      and 1-layer Qwen35Moe with heterogeneous mixed-code routed experts
 *      (t2p5, t3p5, t4, plain8) vs F32 reference.
 */
#include "backend.h"
#include "ggml_dequant.h"
#include "hf_config.h"
#include "json.h"
#include "model_store.h"
#include "model_weight_manifest.h"
#include "quant_fitq.h"
#include "quant_format.h"
#include "tokenizer.h"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <unordered_map>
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

struct TempDir {
	fs::path path;
	explicit TempDir(const std::string &tag)
	{
		path = fs::temp_directory_path() /
		       ("cinder_fitq_test_" + tag + "_" + std::to_string(getpid()));
		std::error_code ec;
		fs::remove_all(path, ec);
		fs::create_directories(path);
	}
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

uint32_t f32_bits(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, sizeof(u));
	return u;
}

uint16_t f32_to_f16_bits(float f)
{
	const uint32_t b = f32_bits(f);
	const uint32_t sign = (b >> 16) & 0x8000u;
	const int32_t  exp  = static_cast<int32_t>((b >> 23) & 0xFFu) - 127 + 15;
	uint32_t mant = b & 0x7FFFFFu;
	if (exp <= 0)
		return static_cast<uint16_t>(sign);
	if (exp >= 31)
		return static_cast<uint16_t>(sign | 0x7C00u);
	uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
	const uint32_t rem = mant & 0x1FFFu;
	if (rem > 0x1000u || (rem == 0x1000u && (h & 1u)))
		h++;
	return static_cast<uint16_t>(sign | h);
}

std::vector<uint32_t> xorshift32_words(size_t count)
{
	std::vector<uint32_t> out(count);
	uint32_t x = 0x12345678u;
	for (size_t i = 0u; i < count; i++) {
		x ^= x << 13;
		x ^= x >> 17;
		x ^= x << 5;
		out[i] = x;
	}
	return out;
}

std::string sha256_hex(const uint8_t *data, size_t len)
{
	unsigned char d[CC_SHA256_DIGEST_LENGTH];
	CC_SHA256(data, static_cast<CC_LONG>(len), d);
	static constexpr char kHex[] = "0123456789abcdef";
	std::string out(64u, '0');
	for (size_t i = 0u; i < CC_SHA256_DIGEST_LENGTH; i++) {
		out[2u * i]     = kHex[d[i] >> 4];
		out[2u * i + 1] = kHex[d[i] & 0xFu];
	}
	return out;
}

void write_bytes(const fs::path &p, const void *data, size_t n)
{
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(n));
}

void write_text(const fs::path &p, const std::string &s)
{
	write_bytes(p, s.data(), s.size());
}

uint32_t argmax_f32(const std::vector<float> &v)
{
	uint32_t best = 0u;
	for (uint32_t i = 1u; i < v.size(); i++) {
		if (v[i] > v[best])
			best = i;
	}
	return best;
}

/* -------------------------------------------------------------------------- */
/* Canonical FITQ v1.0 test file builder                                      */
/* -------------------------------------------------------------------------- */

struct FitqRecSpec {
	std::string kind;
	std::string role;
	std::vector<uint64_t> shape;
	std::map<std::string, std::vector<uint8_t>> parts;
	/* Optional extra fields serialized into the record JSON object */
	std::map<std::string, JsonValue> extra;
};

struct FitqBuilder {
	std::map<std::string, FitqRecSpec> records;
	std::string layers_pfx = "model.layers.";
	std::string experts_pfx = "mlp.experts";
	std::string embed_name = "model.embed_tokens.weight";
	std::string head_name  = "lm_head.weight";
	std::string config_json_str; /* optional; embedded in meta.model.config */
	std::map<std::string, std::string> sidecar_files; /* filename -> content */
	bool include_source_files = true;

	static std::string canonical_json(const JsonValue &v)
	{
		switch (v.type()) {
		case JsonValue::Type::Null:   return "null";
		case JsonValue::Type::Bool:   return v.as_bool() ? "true" : "false";
		case JsonValue::Type::Int:    return std::to_string(v.as_int());
		case JsonValue::Type::Number: {
			char buf[64];
			const double d = v.as_double();
			std::snprintf(buf, sizeof(buf), "%.17g", d);
			std::string s(buf);
			if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
			    s.find('E') == std::string::npos)
				s += ".0";
			return s;
		}
		case JsonValue::Type::String: {
			std::string s;
			json_append_escaped(s, v.as_string());
			return s;
		}
		case JsonValue::Type::Array: {
			std::string s = "[";
			const auto &a = v.as_array();
			for (size_t i = 0u; i < a.size(); i++) {
				if (i > 0u) s.push_back(',');
				s += canonical_json(a[i]);
			}
			s.push_back(']');
			return s;
		}
		case JsonValue::Type::Object: {
			std::string s = "{";
			bool first = true;
			for (const auto &kv : v.as_object()) {
				if (!first) s.push_back(',');
				first = false;
				json_append_escaped(s, kv.first);
				s.push_back(':');
				s += canonical_json(kv.second);
			}
			s.push_back('}');
			return s;
		}
		}
		return "null";
	}

	void add_signs(const std::string &name, uint32_t n, uint32_t block, std::mt19937 &rng)
	{
		const size_t nw = (n + 31u) / 32u;
		std::vector<uint8_t> bits(nw * 4u, 0u);
		for (size_t i = 0u; i < nw; i++) {
			uint32_t w = rng();
			if (i + 1u == nw && (n & 31u) != 0u)
				w &= (1u << (n & 31u)) - 1u;
			std::memcpy(bits.data() + i * 4u, &w, 4u);
		}
		FitqRecSpec r{};
		r.kind  = "signs";
		r.role  = "signs";
		r.shape = {n};
		r.parts["bits"] = std::move(bits);
		r.extra["n"]     = JsonValue(static_cast<int64_t>(n));
		r.extra["block"] = JsonValue(static_cast<int64_t>(block));
		records[name] = std::move(r);
	}

	void add_exact_f32(const std::string &name, const std::string &role,
			   const std::vector<uint64_t> &shape, const std::vector<float> &vals)
	{
		std::vector<uint8_t> bytes(vals.size() * 4u);
		std::memcpy(bytes.data(), vals.data(), bytes.size());
		FitqRecSpec r{};
		r.kind  = "exact";
		r.role  = role;
		r.shape = shape;
		r.parts["data"] = std::move(bytes);
		r.extra["dtype"] = JsonValue("F32");
		records[name] = std::move(r);
	}

	void add_exact_i64(const std::string &name, const std::string &role,
			   const std::vector<uint64_t> &shape, const std::vector<int64_t> &vals)
	{
		std::vector<uint8_t> bytes(vals.size() * 8u);
		std::memcpy(bytes.data(), vals.data(), bytes.size());
		FitqRecSpec r{};
		r.kind  = "exact";
		r.role  = role;
		r.shape = shape;
		r.parts["data"] = std::move(bytes);
		r.extra["dtype"] = JsonValue("I64");
		records[name] = std::move(r);
	}

	void add_int8row(const std::string &name, const std::string &role,
			 uint32_t R, uint32_t d, std::mt19937 &rng, float scale_base = 0.01f)
	{
		std::vector<uint8_t> u8(static_cast<size_t>(R) * d);
		std::vector<uint8_t> sc(static_cast<size_t>(R) * 2u);
		for (uint8_t &b : u8) b = static_cast<uint8_t>(rng() & 0xFFu);
		for (uint32_t r = 0u; r < R; r++) {
			uint16_t h = f32_to_f16_bits(scale_base * (0.8f + 0.03f * (r % 9u)));
			std::memcpy(sc.data() + r * 2u, &h, 2u);
		}
		FitqRecSpec r{};
		r.kind  = "int8row";
		r.role  = role;
		r.shape = {R, d};
		r.parts["scale"] = std::move(sc);
		r.parts["u8"]    = std::move(u8);
		records[name] = std::move(r);
	}

	void add_packedrow(const std::string &name, const std::string &role,
			   const char *code_name, uint32_t R, uint32_t d,
			   std::mt19937 &rng, float scale_base = 0.05f)
	{
		const FitqCodeSpec *sp = fitq_code_spec_by_name(code_name);
		const uint32_t S = fitq_packedrow_row_words(*sp, d);
		std::vector<uint8_t> st(static_cast<size_t>(R) * S * 4u, 0u);
		std::vector<uint8_t> sc(static_cast<size_t>(R) * 2u);
		const uint32_t rem = d & 255u;
		const uint32_t full_w = (d / 256u) * sp->W;
		for (uint32_t r = 0u; r < R; r++) {
			uint16_t h = f32_to_f16_bits(scale_base * (0.8f + 0.02f * (r % 11u)));
			std::memcpy(sc.data() + r * 2u, &h, 2u);
			for (uint32_t w = 0u; w < S; w++) {
				uint32_t v = rng();
				std::memcpy(st.data() + (static_cast<size_t>(r) * S + w) * 4u, &v, 4u);
			}
			/* Clear mandatory tail pad bits */
			if (rem > 0u) {
				const uint32_t n_steps = rem / 4u;
				if (sp->f_bits != 0u) {
					const uint32_t B_c = n_steps * sp->kS_c;
					const uint32_t W_c = (B_c + 31u) / 32u;
					const uint32_t cpad = 32u * W_c - B_c;
					if (cpad > 0u) {
						size_t off = (static_cast<size_t>(r) * S + full_w + W_c - 1u) * 4u;
						uint32_t v = read_u32_le(st.data() + off) & ~((1u << cpad) - 1u);
						std::memcpy(st.data() + off, &v, 4u);
					}
				} else {
					const uint32_t B = n_steps * sp->kS;
					const uint32_t nw = (B + 31u) / 32u;
					const uint32_t pad = 32u * nw - B;
					if (pad > 0u) {
						size_t off = (static_cast<size_t>(r) * S + full_w + nw - 1u) * 4u;
						uint32_t v = read_u32_le(st.data() + off) & ~((1u << pad) - 1u);
						std::memcpy(st.data() + off, &v, 4u);
					}
				}
			}
		}
		const float unit_f = 0.05f;
		FitqRecSpec r{};
		r.kind  = "packedrow";
		r.role  = role;
		r.shape = {R, d};
		r.parts["scale"]   = std::move(sc);
		r.parts["streams"] = std::move(st);
		r.extra["code"]   = JsonValue(code_name);
		r.extra["effort"] = JsonValue("1x");
		r.extra["unit"]   = JsonValue(static_cast<double>(unit_f));
		r.extra["centre"] = JsonValue(static_cast<double>(sp->centre256) / 256.0);
		r.extra["L"]      = JsonValue(static_cast<int64_t>(sp->L));
		r.extra["kS"]     = JsonValue(static_cast<int64_t>(sp->kS));
		r.extra["V"]      = JsonValue(static_cast<int64_t>(4));
		records[name] = std::move(r);
	}

	void add_plain8(const std::string &name, const std::string &role,
			uint32_t N, uint32_t K, uint32_t rot_in, uint32_t rot_out,
			const std::string &sign_in_name, std::mt19937 &rng, float scale_base = 0.005f)
	{
		std::vector<uint8_t> u8(static_cast<size_t>(N) * K);
		std::vector<uint8_t> sr(static_cast<size_t>(N) * 2u);
		for (uint8_t &b : u8) b = static_cast<uint8_t>(rng() & 0xFFu);
		for (uint32_t r = 0u; r < N; r++) {
			uint16_t h = f32_to_f16_bits(scale_base * (0.8f + 0.02f * (r % 9u)));
			std::memcpy(sr.data() + r * 2u, &h, 2u);
		}
		FitqRecSpec r{};
		r.kind  = "plain8";
		r.role  = role;
		r.shape = {N, K};
		r.parts["s_row"] = std::move(sr);
		r.parts["u8"]    = std::move(u8);
		if (rot_out > 1u) {
			const size_t nw = (N + 31u) / 32u;
			std::vector<uint8_t> os(nw * 4u, 0u);
			for (size_t i = 0u; i < nw; i++) {
				uint32_t w = rng();
				if (i + 1u == nw && (N & 31u) != 0u) w &= (1u << (N & 31u)) - 1u;
				std::memcpy(os.data() + i * 4u, &w, 4u);
			}
			r.parts["out_signs"] = std::move(os);
		}
		r.extra["rot_in"]  = JsonValue(static_cast<int64_t>(rot_in));
		r.extra["rot_out"] = JsonValue(static_cast<int64_t>(rot_out));
		r.extra["sign_in"] = (rot_in > 1u) ? JsonValue(sign_in_name) : JsonValue(nullptr);
		records[name] = std::move(r);
	}

	void add_packed(const std::string &name, const std::string &role,
			const char *code_name, uint32_t N, uint32_t K,
			uint32_t rot_in, uint32_t rot_out,
			const std::string &sign_in_name, std::mt19937 &rng, float scale_base = 0.05f)
	{
		const FitqCodeSpec *sp = fitq_code_spec_by_name(code_name);
		const size_t n_tiles = (N / 16u) * (K / 16u);
		std::vector<uint8_t> st(n_tiles * sp->W * 4u);
		for (size_t i = 0u; i < st.size(); i += 4u) {
			uint32_t w = rng();
			std::memcpy(st.data() + i, &w, 4u);
		}
		std::vector<uint8_t> sr(static_cast<size_t>(N) * 2u);
		for (uint32_t r = 0u; r < N; r++) {
			uint16_t h = f32_to_f16_bits(scale_base * (0.8f + 0.02f * (r % 13u)));
			std::memcpy(sr.data() + r * 2u, &h, 2u);
		}
		const float unit_f = 0.0625f; /* exact fp32 */
		FitqRecSpec r{};
		r.kind  = "packed";
		r.role  = role;
		r.shape = {N, K};
		r.parts["s_row"]   = std::move(sr);
		r.parts["streams"] = std::move(st);
		if (rot_out > 1u) {
			const size_t nw = (N + 31u) / 32u;
			std::vector<uint8_t> os(nw * 4u, 0u);
			for (size_t i = 0u; i < nw; i++) {
				uint32_t w = rng();
				if (i + 1u == nw && (N & 31u) != 0u) w &= (1u << (N & 31u)) - 1u;
				std::memcpy(os.data() + i * 4u, &w, 4u);
			}
			r.parts["out_signs"] = std::move(os);
		}
		r.extra["code"]    = JsonValue(code_name);
		r.extra["effort"]  = JsonValue("1x");
		r.extra["unit"]    = JsonValue(static_cast<double>(unit_f));
		r.extra["centre"]  = JsonValue(static_cast<double>(sp->centre256) / 256.0);
		r.extra["L"]       = JsonValue(static_cast<int64_t>(sp->L));
		r.extra["kS"]      = JsonValue(static_cast<int64_t>(sp->kS));
		r.extra["V"]       = JsonValue(static_cast<int64_t>(4));
		r.extra["rot_in"]  = JsonValue(static_cast<int64_t>(rot_in));
		r.extra["rot_out"] = JsonValue(static_cast<int64_t>(rot_out));
		r.extra["sign_in"] = (rot_in > 1u) ? JsonValue(sign_in_name) : JsonValue(nullptr);
		records[name] = std::move(r);
	}

	std::vector<uint8_t> build_bytes(const fs::path *write_sidecars_dir = nullptr,
					 const std::function<void(JsonValue &meta)> &meta_hook = {}) const
	{
		std::vector<uint8_t> payload;
		JsonValue tensors = JsonValue::make_object();
		JsonValue tsha    = JsonValue::make_object();

		for (const auto &rkv : records) {
			const FitqRecSpec &rec = rkv.second;
			JsonValue rj = JsonValue::make_object();
			rj["kind"] = JsonValue(rec.kind);
			rj["role"] = JsonValue(rec.role);
			JsonValue sh = JsonValue::make_array();
			for (uint64_t d : rec.shape)
				sh.push_back(JsonValue(static_cast<int64_t>(d)));
			rj["shape"] = std::move(sh);
			for (const auto &ek : rec.extra)
				rj[ek.first] = ek.second;

			JsonValue pj = JsonValue::make_object();
			std::vector<uint8_t> concat;
			for (const auto &pkv : rec.parts) {
				if (!payload.empty()) {
					const size_t aligned = (payload.size() + 63u) & ~size_t{63u};
					payload.resize(aligned, 0u);
				}
				const uint64_t off = payload.size();
				const uint64_t len = pkv.second.size();
				payload.insert(payload.end(), pkv.second.begin(), pkv.second.end());
				concat.insert(concat.end(), pkv.second.begin(), pkv.second.end());
				JsonValue range = JsonValue::make_array();
				range.push_back(JsonValue(static_cast<int64_t>(off)));
				range.push_back(JsonValue(static_cast<int64_t>(len)));
				pj[pkv.first] = std::move(range);
			}
			rj["parts"] = std::move(pj);
			tensors[rkv.first] = std::move(rj);
			tsha[rkv.first]    = JsonValue(sha256_hex(concat.data(), concat.size()));
		}

		JsonValue names = JsonValue::make_object();
		names["embedding"] = JsonValue(embed_name);
		names["experts"]   = JsonValue(experts_pfx);
		names["head"]      = JsonValue(head_name);
		names["layers"]    = JsonValue(layers_pfx);

		JsonValue meta = JsonValue::make_object();
		meta["names"]          = std::move(names);
		meta["partial"]        = JsonValue(nullptr);
		meta["snapshot"]       = JsonValue("1.0");
		meta["tensor_sha256"]  = tsha;

		if (!config_json_str.empty()) {
			JsonValue parsed_cfg;
			if (json_parse(config_json_str, parsed_cfg) == 0) {
				JsonValue m = JsonValue::make_object();
				m["config"] = std::move(parsed_cfg);
				meta["model"] = std::move(m);
			}
		}

		if (include_source_files && !sidecar_files.empty()) {
			JsonValue sf = JsonValue::make_object();
			for (const auto &kv : sidecar_files) {
				if (write_sidecars_dir)
					write_text(*write_sidecars_dir / kv.first, kv.second);
				JsonValue e = JsonValue::make_object();
				e["bytes"]  = JsonValue(static_cast<int64_t>(kv.second.size()));
				e["sha256"] = JsonValue(sha256_hex(
					reinterpret_cast<const uint8_t *>(kv.second.data()), kv.second.size()));
				sf[kv.first] = std::move(e);
			}
			meta["source_files"] = std::move(sf);
		} else if (write_sidecars_dir) {
			for (const auto &kv : sidecar_files)
				write_text(*write_sidecars_dir / kv.first, kv.second);
		}

		const std::string T = canonical_json(tsha);
		const std::string R = canonical_json(tensors);
		const std::string w_in = "{\"tensor_sha256\":" + T + ",\"tensors\":" + R + "}";
		meta["weights_sha256"] = JsonValue(sha256_hex(
			reinterpret_cast<const uint8_t *>(w_in.data()), w_in.size()));
		meta["signature"] = JsonValue(std::string(64u, '0'));

		if (meta_hook)
			meta_hook(meta);

		JsonValue root = JsonValue::make_object();
		root["format"]  = JsonValue("FITQ");
		root["meta"]    = std::move(meta);
		root["tensors"] = std::move(tensors);
		root["version"] = JsonValue(static_cast<int64_t>(1));

		std::string hdr = canonical_json(root);
		const std::string zero_sig = "\"signature\":\"" + std::string(64u, '0') + "\"";
		const size_t zpos = hdr.rfind(zero_sig);
		if (zpos != std::string::npos) {
			const std::string sig = sha256_hex(
				reinterpret_cast<const uint8_t *>(hdr.data()), hdr.size());
			hdr.replace(zpos + 13u, 64u, sig);
		}

		const size_t total_hdr = ((16u + hdr.size() + 63u) & ~size_t{63u}) - 16u;
		hdr.append(total_hdr - hdr.size(), ' ');

		std::vector<uint8_t> file;
		file.reserve(16u + hdr.size() + payload.size());
		file.insert(file.end(), {'F', 'I', 'T', 'Q'});
		const uint32_t ver = 1u;
		const uint64_t H   = hdr.size();
		const uint8_t *vp  = reinterpret_cast<const uint8_t *>(&ver);
		const uint8_t *hp  = reinterpret_cast<const uint8_t *>(&H);
		file.insert(file.end(), vp, vp + 4u);
		file.insert(file.end(), hp, hp + 8u);
		file.insert(file.end(), hdr.begin(), hdr.end());
		file.insert(file.end(), payload.begin(), payload.end());
		return file;
	}
};

/* In-memory F32 ModelStore mirror built by dequantizing every tensor of a FitqStore */
class F32MirrorStore final : public ModelStore {
public:
	int build_from(const ModelStore &src, const ModelConfig &cfg)
	{
		cfg_ = cfg;
		int fail_rc = 0;
		src.for_each_tensor([&](const std::string &name, const TensorView &tv) {
			if (fail_rc != 0)
				return;
			std::vector<std::vector<uint8_t>> psc;
			WeightBundle wb{};
			if (src.materialize_bundle(tv, psc, wb) != 0) {
				fail_rc = -EINVAL;
				return;
			}
			TensorView mat = tv;
			mat.bundle = wb;
			if (wb.n_planes > 0u) {
				mat.data   = wb.planes[0].data;
				mat.nbytes = wb.planes[0].nbytes;
			}

			std::vector<float> f32;
			if (load_weight_f32(&mat, f32) != 0) {
				fail_rc = -EINVAL;
				return;
			}

			auto buf = std::make_unique<std::vector<uint8_t>>(f32.size() * sizeof(float));
			std::memcpy(buf->data(), f32.data(), buf->size());
			TensorView out_tv = tv;
			out_tv.format = WeightFormat::GgmlBlock;
			out_tv.type   = GgmlType::F32;
			out_tv.data   = buf->data();
			out_tv.nbytes = buf->size();
			out_tv.bundle = WeightBundle{};
			storage_.push_back(std::move(buf));
			views_.emplace(name, std::move(out_tv));
		});
		return fail_rc;
	}

	bool   is_open() const override { return true; }
	size_t file_size() const override { return 0u; }
	size_t shard_count() const override { return 1u; }
	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = views_.find(name);
		return (it == views_.end()) ? nullptr : &it->second;
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn) const override
	{
		for (const auto &kv : views_)
			fn(kv.first, kv.second);
	}
	int parse_model_config(ModelConfig &out, std::string *) const override { out = cfg_; return 0; }
	int load_tokenizer(Tokenizer &, std::string *) const override { return -ENOTSUP; }
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &,
			       const uint8_t **out_ptr, size_t *out_nbytes, std::string *) const override
	{
		*out_ptr    = tv.data;
		*out_nbytes = tv.nbytes;
		return 0;
	}

private:
	ModelConfig                                   cfg_;
	std::vector<std::unique_ptr<std::vector<uint8_t>>> storage_;
	std::unordered_map<std::string, TensorView>   views_;
};

/* -------------------------------------------------------------------------- */
/* Test 1: All 19 normative vectors from FORMAT.md §6.8 + invariants          */
/* -------------------------------------------------------------------------- */

struct NormVector {
	const char *code_name;
	uint32_t    nvals;
	uint32_t    unit_bits;
	uint16_t    srow_f16;
	std::vector<uint32_t> custom_words;
	uint32_t    expected_sum;
	uint32_t    expected_check;
	std::array<uint8_t, 8>  q_head;
	std::array<uint32_t, 8> w_head;
	bool        check_w;
};

void test_fitq_normative_19_vectors()
{
	const std::vector<NormVector> vectors = {
		{"t2", 256u, 0x3C99E99Bu, 0x3555u, {}, 32953u, 0x0043D88Eu,
		 {18, 167, 117, 147, 24, 207, 108, 84},
		 {0xBF2DADD8u, 0x3E824B99u, 0xBD6FEDC0u, 0x3E045C8Cu,
		  0xBF240FD8u, 0x3F014321u, 0xBDEB5EDDu, 0xBE87C7B6u}, true},

		{"t2p5", 256u, 0x3CA84241u, 0x3555u, {}, 31815u, 0x003F11F1u,
		 {148, 86, 115, 106, 90, 81, 219, 165},
		 {0x3E17B545u, 0xBE8D6D5Du, 0xBD9F2EBEu, 0xBE0EAC46u,
		  0xBE7ED16Fu, 0xBE9EF32Bu, 0x3F22568Au, 0x3E876E60u}, true},
		{"t2p5", 160u, 0u, 0u,
		 {0xF41BFF65u, 0xF514495Eu, 0xFBC95F61u, 0xD487F913u,
		  0x5F1414E1u, 0x6C831E85u, 0xE5249CACu, 0xA095D974u,
		  0x6CD1C189u, 0xC8F9B4D9u, 0x323F96E8u, 0xDCBC25B9u, 0x596E0000u},
		 20388u, 0x00199276u, {48, 91, 215, 128, 182, 173, 77, 129}, {}, false},
		{"t2p5", 32u, 0u, 0u,
		 {0x87985AA5u, 0x155B24A3u, 0x48200000u},
		 3584u, 0x0000DE96u, {148, 166, 115, 121, 90, 81, 155, 79}, {}, false},

		{"t3", 256u, 0x3CAB35F1u, 0x3555u, {}, 33981u, 0x0040FF36u,
		 {246, 172, 230, 149, 124, 140, 148, 104},
		 {0x3F5553CDu, 0x3EA2C4EEu, 0x3F38CC96u, 0x3E21806Du,
		  0xBC8664F3u, 0x3DC2A06Bu, 0x3E1A5E9Fu, 0xBE1F70A7u}, true},
		{"t3", 160u, 0u, 0u,
		 {0xECDB3505u, 0xC501D738u, 0x0333B1ABu, 0xD5DB8E28u,
		  0x27C558C7u, 0x17622B89u, 0x10777280u, 0x3AC6BFF3u,
		  0x4A2D848Fu, 0xAD3F23F1u, 0x6165CD71u, 0xC1BBA394u,
		  0x0CE65770u, 0x070EBAF4u, 0xDA5A095Cu},
		 20040u, 0x0018BCCDu, {62, 137, 138, 56, 138, 92, 110, 153}, {}, false},
		{"t3", 32u, 0u, 0u,
		 {0x87985AA5u, 0x155B24A3u, 0x4820F4C4u},
		 4353u, 0x00011CC9u, {246, 124, 135, 107, 124, 140, 148, 190}, {}, false},

		{"t3p5", 256u, 0x3E14F4B8u, 0x3555u, {}, 5395u, 0x000A6906u,
		 {6, 14, 24, 21, 13, 13, 39, 31},
		 {0xBF3A2642u, 0xBEADBD4Fu, 0x3E14EB69u, 0x00000000u,
		  0xBEC68F36u, 0xBEC68F36u, 0x3F5F611Du, 0x3EF83304u}, true},
		{"t3p5", 160u, 0u, 0u,
		 {0x87985AA5u, 0x155B24A3u, 0x4820F4C4u, 0x81B3AC98u,
		  0x703A0788u, 0x29A8E24Du, 0x89CA4F1Du, 0xC5180000u,
		  0xD37862A7u, 0x3AB14B11u, 0x69BF3DF8u, 0x4E0F25F8u,
		  0xFCBE64A0u, 0x3565EA15u, 0x8CC6CEC6u, 0xF6DAAD69u,
		  0xCD8C4692u, 0xEE9AA39Du},
		 3394u, 0x00042672u, {18, 27, 15, 23, 17, 9, 14, 2}, {}, false},
		{"t3p5", 32u, 0u, 0u,
		 {0x87985AA5u, 0x155B0000u, 0x4820F4C4u, 0x81B3AC98u},
		 633u, 0x00002C29u, {10, 14, 5, 20, 17, 14, 4, 33}, {}, false},

		{"t4", 256u, 0x3DF62ACFu, 0x3555u, {}, 7444u, 0x000E8E63u,
		 {32, 31, 20, 36, 16, 31, 45, 43},
		 {0x3E0F8FFFu, 0x3DCD16DAu, 0xBEAE536Du, 0x3E99D124u,
		  0xBF002E49u, 0x3DCD16DAu, 0x3F2932DAu, 0x3F14B092u}, true},
		{"t4", 160u, 0u, 0u, {}, 4656u, 0x0005B47Du,
		 {24, 19, 34, 17, 24, 39, 41, 35}, {}, false},
		{"t4", 32u, 0u, 0u, {}, 879u, 0x000039F6u,
		 {24, 12, 13, 37, 20, 31, 35, 26}, {}, false},

		{"t5", 256u, 0x3D073D59u, 0x3555u, {}, 29464u, 0x00395CEAu,
		 {110, 134, 108, 163, 78, 108, 139, 131},
		 {0xBD4ACF58u, 0x3E5BB5F4u, 0xBD92794Eu, 0x3F089D72u,
		  0xBECDA073u, 0xBD92794Eu, 0x3E8A05FFu, 0x3E39E8BBu}, true},
		{"t5", 160u, 0u, 0u, {}, 18894u, 0x00173B1Bu,
		 {96, 95, 137, 59, 113, 157, 165, 143}, {}, false},
		{"t5", 32u, 0u, 0u, {}, 3459u, 0x0000DCD3u,
		 {124, 76, 52, 148, 64, 150, 168, 79}, {}, false},

		{"t6", 256u, 0x3D16A4F8u, 0x3555u, {}, 29236u, 0x0038D490u,
		 {102, 110, 116, 167, 91, 120, 156, 160},
		 {0xBE03C81Cu, 0xBCFB0341u, 0x3D2FB57Bu, 0x3F2B009Eu,
		  0xBE86EB59u, 0x3DBC4270u, 0x3F087CF8u, 0x3F1509EFu}, true},
		{"t6", 160u, 0u, 0u, {}, 18658u, 0x0016F249u,
		 {120, 99, 133, 79, 109, 117, 149, 126}, {}, false},
		{"t6", 32u, 0u, 0u, {}, 3540u, 0x0000E2CDu,
		 {108, 60, 52, 172, 100, 153, 146, 84}, {}, false},
	};
	CHECK(vectors.size() == 19u, "expected exactly 19 normative test vectors");

	for (const NormVector &v : vectors) {
		const FitqCodeSpec *spec = fitq_code_spec_by_name(v.code_name);
		CHECK(spec != nullptr, "code spec lookup failed");
		const uint32_t nw = fitq_packedrow_row_words(*spec, v.nvals);
		std::vector<uint32_t> words = v.custom_words.empty() ? xorshift32_words(nw) : v.custom_words;
		CHECK(words.size() == nw, "word count mismatch for vector");
		CHECK(fitq_check_pad_bits(*spec, words.data(), v.nvals) == 0, "pad bits check failed");

		std::vector<uint8_t> q(v.nvals, 0u);
		fitq_decode_ring(*spec, words.data(), v.nvals, q.data());

		uint32_t sum = 0u, check = 0u;
		for (uint32_t i = 0u; i < v.nvals; i++) {
			sum += q[i];
			check += (i + 1u) * static_cast<uint32_t>(q[i]);
		}
		CHECK(sum == v.expected_sum, "sum mismatch");
		CHECK(check == v.expected_check, "check mismatch");
		for (uint32_t i = 0u; i < 8u; i++)
			CHECK(q[i] == v.q_head[i], "q[0:8] mismatch");

		if (v.check_w) {
			const float centre = static_cast<float>(spec->centre256) * (1.0f / 256.0f);
			const float unit   = fitq_unit_from_bits(v.unit_bits);
			const float srow   = f16_to_f32(v.srow_f16);
			for (uint32_t i = 0u; i < 8u; i++) {
				const float wf = ((static_cast<float>(q[i]) - centre) * unit) * srow;
				CHECK(f32_bits(wf) == v.w_head[i], "w[0:8] fp32 bit mismatch");
			}
		}
	}

	const char *all_codes[7] = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"};
	for (const char *cn : all_codes) {
		const FitqCodeSpec *spec = fitq_code_spec_by_name(cn);
		std::vector<uint32_t> zeros(spec->W, 0u);
		uint8_t q[256];
		std::memset(q, 0xFF, sizeof(q));
		fitq_decode_tile(*spec, zeros.data(), q);
		for (uint32_t i = 0u; i < 256u; i++)
			CHECK(q[i] == 0u, "all-zero invariant violated");
	}
	{
		const FitqCodeSpec *t2p5 = fitq_code_spec_by_name("t2p5");
		uint32_t bad_t2p5_32[3] = {0u, 0u, 0x00000001u};
		CHECK(fitq_check_pad_bits(*t2p5, bad_t2p5_32, 32u) != 0, "t2p5 ring32 pad bit must fail");
		const FitqCodeSpec *t3p5 = fitq_code_spec_by_name("t3p5");
		uint32_t bad_t3p5_32[4] = {0u, 0x00000001u, 0u, 0u};
		CHECK(fitq_check_pad_bits(*t3p5, bad_t3p5_32, 32u) != 0, "t3p5 ring32 coarse pad bit must fail");
	}
	std::printf("[PASS] fitq_normative_19_vectors (all 19 FORMAT.md §6.8 vectors + all-zero + pad-bit faults)\n");
}

/* -------------------------------------------------------------------------- */
/* Test 2: Original-basis fp64 rotation conformance (§7.4) + dot + slicing    */
/* -------------------------------------------------------------------------- */

void test_fitq_rotation_and_cpu_ops()
{
	const QuantCpuOps *ops = find_quant_cpu_ops(WeightFormat::Fitq);
	CHECK(ops != nullptr, "WeightFormat::Fitq must be registered in QuantCpuOps");
	CHECK(register_quant_cpu_ops(ops) == -EEXIST, "duplicate Fitq registration must return -EEXIST");

	struct Case {
		FitqKind kind;
		FitqCode code;
		uint32_t K;
		uint32_t R;
		uint32_t rot_in_log2;
		uint32_t rot_out_log2;
	};
	const Case cases[] = {
		{FitqKind::Packed, FitqCode::T2,   64u,   32u,  0u, 0u},
		{FitqKind::Packed, FitqCode::T3p5, 128u, 128u,  7u, 7u},
		{FitqKind::Packed, FitqCode::T4,   4096u, 16u, 12u, 4u},
		{FitqKind::Packed, FitqCode::T6,   64u,   64u,  4u, 5u},
		{FitqKind::Plain8, FitqCode::None, 128u,  64u,  7u, 0u},
		{FitqKind::Plain8, FitqCode::None, 64u,   64u,  6u, 6u},
	};

	std::mt19937 rng(42u);
	for (const Case &tc : cases) {
		const uint32_t ri = 1u << tc.rot_in_log2;
		const uint32_t ro = 1u << tc.rot_out_log2;
		const bool has_si = (ri > 1u), has_so = (ro > 1u);

		std::vector<uint8_t> p0;
		std::vector<uint16_t> srow(tc.R);
		std::vector<uint32_t> sign_in((tc.K + 31u) / 32u, 0u);
		std::vector<uint32_t> out_signs((tc.R + 31u) / 32u, 0u);
		for (uint32_t r = 0u; r < tc.R; r++)
			srow[r] = f32_to_f16_bits(0.25f + 0.01f * static_cast<float>(r % 17u));
		for (uint32_t &w : sign_in) w = rng();
		for (uint32_t &w : out_signs) w = rng();
		if (tc.K % 32u != 0u) sign_in.back() &= (1u << (tc.K % 32u)) - 1u;
		if (tc.R % 32u != 0u) out_signs.back() &= (1u << (tc.R % 32u)) - 1u;

		const uint32_t unit_bits = (tc.kind == FitqKind::Packed) ? 0x3DF62ACFu : 0x3F800000u;
		const FitqCodeSpec *spec = (tc.kind == FitqKind::Packed) ? fitq_code_spec(tc.code) : nullptr;
		const uint32_t W = spec ? spec->W : 0u;

		if (tc.kind == FitqKind::Packed) {
			p0.resize((tc.R / 16u) * (tc.K / 16u) * W * 4u);
			for (size_t i = 0u; i < p0.size(); i += 4u) {
				uint32_t w = rng();
				std::memcpy(p0.data() + i, &w, 4u);
			}
		} else {
			p0.resize(static_cast<size_t>(tc.R) * tc.K);
			for (uint8_t &b : p0) b = static_cast<uint8_t>(rng() & 0xFFu);
		}

		TensorView tv{};
		tv.name = "test.weight"; tv.format = WeightFormat::Fitq; tv.type = GgmlType::Unknown;
		tv.ndims = 2u; tv.dims[0] = tc.K; tv.dims[1] = tc.R;
		tv.data = p0.data(); tv.nbytes = p0.size();

		WeightBundle &wb = tv.bundle;
		wb.format = WeightFormat::Fitq; wb.ggml_type = GgmlType::Unknown;
		wb.format_flags = fitq_pack_flags(tc.kind, tc.code, tc.rot_in_log2, tc.rot_out_log2, has_si, has_so, false);
		wb.format_meta[0] = fitq_pack_meta0(unit_bits, W);
		wb.n_planes = fitq_expected_n_planes(wb.format_flags);
		wb.bits = (tc.kind == FitqKind::Packed) ? (spec->bits_half / 2u) : 8u;
		wb.materialized = true;

		wb.planes[0].data = p0.data(); wb.planes[0].nbytes = p0.size();
		if (tc.kind == FitqKind::Packed) {
			wb.planes[0].dtype = PlaneDtype::U32; wb.planes[0].layout = PlaneLayout::Tiled2D;
			wb.planes[0].tile_r = 16u; wb.planes[0].tile_k = 16u;
			wb.planes[0].row_bytes = (tc.K / 16u) * W * 4u;
		} else {
			wb.planes[0].dtype = PlaneDtype::U8; wb.planes[0].layout = PlaneLayout::RowMajor;
			wb.planes[0].row_bytes = tc.K;
		}
		wb.planes[1].data = reinterpret_cast<const uint8_t *>(srow.data());
		wb.planes[1].nbytes = srow.size() * 2u; wb.planes[1].dtype = PlaneDtype::F16;
		wb.planes[1].layout = PlaneLayout::OutputVec; wb.planes[1].row_bytes = 2u;
		if (has_si) {
			const uint32_t idx = fitq_sign_in_plane(wb.format_flags);
			wb.planes[idx].data = reinterpret_cast<const uint8_t *>(sign_in.data());
			wb.planes[idx].nbytes = sign_in.size() * 4u;
			wb.planes[idx].dtype = PlaneDtype::U32; wb.planes[idx].layout = PlaneLayout::InputVec;
		}
		if (has_so) {
			const uint32_t idx = fitq_out_signs_plane(wb.format_flags);
			wb.planes[idx].data = reinterpret_cast<const uint8_t *>(out_signs.data());
			wb.planes[idx].nbytes = out_signs.size() * 4u;
			wb.planes[idx].dtype = PlaneDtype::U32;
			wb.planes[idx].layout = PlaneLayout::Tiled2D;
			wb.planes[idx].tile_r = 32u;
			wb.planes[idx].tile_k = 1u;
			wb.planes[idx].row_bytes = 4u;
		}

		CHECK(validate_weight_matrix(&tv, tc.K, tc.R) == 0, "validate_weight_matrix failed");

		std::vector<double> Wref(static_cast<size_t>(tc.R) * tc.K, 0.0);
		for (uint32_t r = 0u; r < tc.R; r++) {
			const float sr = f16_to_f32(srow[r]);
			if (tc.kind == FitqKind::Plain8) {
				for (uint32_t c = 0u; c < tc.K; c++)
					Wref[r * tc.K + c] = static_cast<double>(sr * static_cast<float>(static_cast<int32_t>(p0[r * tc.K + c]) - 128));
			} else {
				const float centre = static_cast<float>(spec->centre256) * (1.0f / 256.0f);
				const float unit   = fitq_unit_from_bits(unit_bits);
				const uint32_t tr = r / 16u, lr = r % 16u;
				for (uint32_t jt = 0u; jt < tc.K / 16u; jt++) {
					const uint8_t *tp = p0.data() + (tr * (tc.K / 16u) + jt) * W * 4u;
					uint32_t wbuf[48];
					for (uint32_t i = 0u; i < W; i++) wbuf[i] = read_u32_le(tp + i * 4u);
					uint8_t q[256];
					fitq_decode_tile(*spec, wbuf, q);
					for (uint32_t lc = 0u; lc < 16u; lc++) {
						const float wt = ((static_cast<float>(q[lr * 16u + lc]) - centre) * unit) * sr;
						Wref[r * tc.K + jt * 16u + lc] = static_cast<double>(wt);
					}
				}
			}
		}
		if (ro > 1u) {
			std::vector<double> col(tc.R);
			for (uint32_t c = 0u; c < tc.K; c++) {
				for (uint32_t r = 0u; r < tc.R; r++) col[r] = Wref[r * tc.K + c];
				fitq_fwht_f64(col.data(), tc.R, ro);
				fitq_apply_signs_f64(col.data(), out_signs.data(), tc.R);
				for (uint32_t r = 0u; r < tc.R; r++) Wref[r * tc.K + c] = col[r];
			}
		}
		if (ri > 1u) {
			for (uint32_t r = 0u; r < tc.R; r++) {
				fitq_fwht_f64(&Wref[r * tc.K], tc.K, ri);
				fitq_apply_signs_f64(&Wref[r * tc.K], sign_in.data(), tc.K);
			}
		}

		std::vector<float> x(tc.K);
		for (uint32_t c = 0u; c < tc.K; c++)
			x[c] = (static_cast<float>(rng() & 1023u) - 512.0f) * 0.01f;

		std::vector<float> row_out(tc.K);
		const uint32_t check_rows[3] = {0u, tc.R / 2u, tc.R - 1u};
		for (uint32_t r : check_rows) {
			dequant_weight_row(wb, r, tc.K, row_out.data());
			double max_ref = 0.0, max_err = 0.0, dot_ref = 0.0;
			for (uint32_t c = 0u; c < tc.K; c++) {
				const double ref_f = static_cast<double>(static_cast<float>(Wref[r * tc.K + c]));
				max_ref = std::max(max_ref, std::fabs(ref_f));
				max_err = std::max(max_err, std::fabs(static_cast<double>(row_out[c]) - ref_f));
				dot_ref += ref_f * static_cast<double>(x[c]);
			}
			CHECK(max_err <= std::ldexp(1.0, -22) * std::max(max_ref, 1e-12), "§7.4 tolerance exceeded");
			const float got_dot = dot_weight_row(wb, r, x.data(), tc.K);
			CHECK(std::fabs(static_cast<double>(got_dot) - dot_ref) <= 1e-4 * std::max(1.0, std::fabs(dot_ref)),
			      "dot_weight_row mismatch");
		}

		const uint32_t step = std::max<uint32_t>(16u, ro);
		if (tc.R >= 2u * step && (tc.R % step) == 0u) {
			TensorView half{};
			CHECK(slice_weight_rows(tv, step, step, half) == 0, "slice_weight_rows failed");
			CHECK(validate_weight_matrix(&half, tc.K, step) == 0, "sliced matrix failed validation");
			dequant_weight_row(half.bundle, 0u, tc.K, row_out.data());
			std::vector<float> orig_row(tc.K);
			dequant_weight_row(wb, step, tc.K, orig_row.data());
			for (uint32_t c = 0u; c < tc.K; c++)
				CHECK(row_out[c] == orig_row[c], "sliced row differs");
		}
	}

	/* Regression: 16-row split with rot_out=16 (tile_row_phase == 16) + unaligned sign_in + 3D load_weight_f32 */
	{
		const uint32_t K = 64u, R = 48u;
		const FitqCodeSpec *t4 = fitq_code_spec(FitqCode::T4);
		CHECK(t4 != nullptr, "t4 spec missing");
		std::vector<uint8_t> p0((R / 16u) * (K / 16u) * t4->W * 4u);
		for (size_t i = 0u; i < p0.size(); i += 4u) {
			uint32_t w = rng();
			std::memcpy(p0.data() + i, &w, 4u);
		}
		std::vector<uint16_t> srow(R);
		for (uint32_t r = 0u; r < R; r++)
			srow[r] = f32_to_f16_bits(0.25f + 0.01f * static_cast<float>(r));
		/* Put sign_in at a +1 byte unaligned address to verify UBSan-clean byte-safe reads */
		std::vector<uint8_t> sign_in_unaligned(1u + (K / 32u) * 4u, 0u);
		for (size_t i = 1u; i < sign_in_unaligned.size(); i++)
			sign_in_unaligned[i] = static_cast<uint8_t>(rng() & 0xFFu);
		std::vector<uint32_t> out_signs(2u, 0u);
		out_signs[0] = rng();
		out_signs[1] = rng() & 0xFFFFu; /* 16 rows in second word */

		TensorView tv{};
		tv.name = "split16.weight"; tv.format = WeightFormat::Fitq; tv.type = GgmlType::Unknown;
		tv.ndims = 2u; tv.dims[0] = K; tv.dims[1] = R;
		tv.data = p0.data(); tv.nbytes = p0.size();
		WeightBundle &wb = tv.bundle;
		wb.format = WeightFormat::Fitq; wb.ggml_type = GgmlType::Unknown;
		wb.format_flags = fitq_pack_flags(FitqKind::Packed, FitqCode::T4, 6u, 4u, true, true, false);
		wb.format_meta[0] = fitq_pack_meta0(0x3DF62ACFu, t4->W);
		wb.n_planes = 4u; wb.bits = 4u; wb.materialized = true;
		wb.planes[0] = {p0.data(), p0.size(), (K / 16u) * t4->W * 4u, 0u, PlaneDtype::U32, PlaneLayout::Tiled2D, 16u, 16u, 0u};
		wb.planes[1] = {reinterpret_cast<const uint8_t *>(srow.data()), srow.size() * 2u, 2u, 0u, PlaneDtype::F16, PlaneLayout::OutputVec, 0u, 0u, 0u};
		wb.planes[2] = {sign_in_unaligned.data() + 1u, (K / 32u) * 4u, 0u, 0u, PlaneDtype::U32, PlaneLayout::InputVec, 0u, 0u, 0u};
		wb.planes[3] = {reinterpret_cast<const uint8_t *>(out_signs.data()), out_signs.size() * 4u, 4u, 0u, PlaneDtype::U32, PlaneLayout::Tiled2D, 32u, 1u, 0u};
		CHECK(validate_weight_matrix(&tv, K, R) == 0, "R=48 rot_out=16 matrix failed validation");

		TensorView mid{};
		CHECK(slice_weight_rows(tv, 16u, 16u, mid) == 0, "16-row phase-16 slice_weight_rows failed");
		CHECK(mid.bundle.planes[3].tile_row_phase == 16u, "expected tile_row_phase == 16 on sliced out_signs");
		CHECK(validate_weight_matrix(&mid, K, 16u) == 0, "phase-16 sliced matrix failed validation");

		std::vector<float> x(K);
		for (uint32_t c = 0u; c < K; c++) x[c] = (static_cast<float>(rng() & 1023u) - 512.0f) * 0.01f;
		std::vector<float> r_orig(K), r_mid(K);
		for (uint32_t lr = 0u; lr < 16u; lr++) {
			dequant_weight_row(wb, 16u + lr, K, r_orig.data());
			dequant_weight_row(mid.bundle, lr, K, r_mid.data());
			for (uint32_t c = 0u; c < K; c++)
				CHECK(r_orig[c] == r_mid[c], "phase-16 sliced row dequant differs");
			const float d_orig = dot_weight_row(wb, 16u + lr, x.data(), K);
			const float d_mid  = dot_weight_row(mid.bundle, lr, x.data(), K);
			CHECK(std::fabs(d_orig - d_mid) <= 1e-6f * std::max(1.0f, std::fabs(d_orig)),
			      "phase-16 sliced row dot differs");
		}

		/* Direct 3D uniform FITQ load_weight_f32 (R=48, rot_out=16, E=2) */
		std::vector<uint8_t> p0_e2(p0.size() * 2u);
		std::memcpy(p0_e2.data(), p0.data(), p0.size());
		std::memcpy(p0_e2.data() + p0.size(), p0.data(), p0.size());
		std::vector<uint16_t> srow_e2(R * 2u);
		std::memcpy(srow_e2.data(), srow.data(), R * 2u);
		std::memcpy(srow_e2.data() + R, srow.data(), R * 2u);
		std::vector<uint32_t> so_e2(4u);
		so_e2[0] = out_signs[0]; so_e2[1] = out_signs[1];
		so_e2[2] = out_signs[0]; so_e2[3] = out_signs[1];
		TensorView tv3 = tv;
		tv3.ndims = 3u; tv3.dims[2] = 2u;
		tv3.data = p0_e2.data(); tv3.nbytes = p0_e2.size();
		tv3.bundle.planes[0].data = p0_e2.data(); tv3.bundle.planes[0].nbytes = p0_e2.size();
		tv3.bundle.planes[0].expert_stride = p0.size();
		tv3.bundle.planes[1].data = reinterpret_cast<const uint8_t *>(srow_e2.data());
		tv3.bundle.planes[1].nbytes = srow_e2.size() * 2u; tv3.bundle.planes[1].expert_stride = R * 2u;
		tv3.bundle.planes[2].expert_stride = 0u; /* shared sign_in */
		tv3.bundle.planes[3].data = reinterpret_cast<const uint8_t *>(so_e2.data());
		tv3.bundle.planes[3].nbytes = so_e2.size() * 4u; tv3.bundle.planes[3].expert_stride = 8u;
		std::vector<float> flat3;
		CHECK(load_weight_f32(&tv3, flat3) == 0 && flat3.size() == 2u * R * K,
		      "3D uniform FITQ load_weight_f32 failed");
		for (uint32_t c = 0u; c < K; c++)
			CHECK(flat3[31u * K + c] == r_orig[c] && flat3[(R + 31u) * K + c] == r_orig[c],
			      "3D uniform FITQ load_weight_f32 value mismatch");

		/* Direct validate_mixed_expert_planes truncation checks on planes 1..3 for n_exp == 2 */
		const size_t w_stride = sizeof(FitqExpertMeta) + p0.size();
		std::vector<uint8_t> mx0(w_stride * 2u, 0u);
		FitqExpertMeta em{};
		em.flags         = wb.format_flags;
		em.unit_f32_bits = 0x3DF62ACFu;
		em.payload_bytes = static_cast<uint32_t>(p0.size());
		em.w_words       = t4->W;
		for (uint32_t e = 0u; e < 2u; e++) {
			std::memcpy(mx0.data() + e * w_stride, &em, sizeof(em));
			std::memcpy(mx0.data() + e * w_stride + sizeof(em), p0.data(), p0.size());
		}
		WeightBundle mxb{};
		mxb.format = WeightFormat::Fitq; mxb.ggml_type = GgmlType::Unknown;
		mxb.n_planes = 4u; mxb.bits = 0u; mxb.materialized = true;
		mxb.format_flags = fitq_pack_flags(FitqKind::Packed, FitqCode::None, 0u, 0u, true, true, true);
		mxb.planes[0] = {mx0.data(), mx0.size(), 0u, w_stride, PlaneDtype::U8, PlaneLayout::OpaqueBlob, 0u, 0u, 0u};
		mxb.planes[1] = {reinterpret_cast<const uint8_t *>(srow_e2.data()), srow_e2.size() * 2u, 2u, R * 2u, PlaneDtype::F16, PlaneLayout::OutputVec, 0u, 0u, 0u};
		mxb.planes[2] = {sign_in_unaligned.data() + 1u, (K / 32u) * 4u, 0u, 0u, PlaneDtype::U32, PlaneLayout::InputVec, 0u, 0u, 0u};
		mxb.planes[3] = {reinterpret_cast<const uint8_t *>(so_e2.data()), so_e2.size() * 4u, 4u, 8u, PlaneDtype::U32, PlaneLayout::Tiled2D, 32u, 1u, 0u};
		CHECK(fitq_validate_bundle(mxb, K, R, true) == 0, "valid 2-expert mixed bundle must pass");
		{
			WeightBundle bad = mxb;
			bad.planes[1].nbytes = R * 2u; /* only 1 expert of s_row */
			CHECK(fitq_validate_bundle(bad, K, R, true) == -EINVAL,
			      "mixed bundle with truncated plane 1 must fail");
		}
		{
			WeightBundle bad = mxb;
			bad.planes[2].expert_stride = (K / 32u) * 4u; /* per-expert sign_in with only 1 expert's bytes */
			CHECK(fitq_validate_bundle(bad, K, R, true) == -EINVAL,
			      "mixed bundle with truncated plane 2 must fail");
		}
		{
			WeightBundle bad = mxb;
			bad.planes[3].nbytes = 8u; /* only 1 expert of out_signs */
			CHECK(fitq_validate_bundle(bad, K, R, true) == -EINVAL,
			      "mixed bundle with truncated plane 3 must fail");
		}
	}
	std::printf("[PASS] fitq_rotation_and_cpu_ops (rot_in 1..4096, rot_out 1..128, §7.4 fp64 conformance + phase-16 slicing + 3D)\n");
}

/* -------------------------------------------------------------------------- */
/* Test 3: FitqStore detection, zero-copy bundle, and §11.1 refusals          */
/* -------------------------------------------------------------------------- */

void test_fitq_store_conformance_and_refusals()
{
	std::mt19937 rng(777u);
	const std::string cfg_str =
		R"({"model_type":"qwen3","vocab_size":64,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":false})";

	FitqBuilder base;
	base.config_json_str = cfg_str;
	base.sidecar_files["config.json"] = cfg_str;
	base.add_signs("HEAD.in.lm_head", 64u, 64u, rng);
	base.add_int8row("model.embed_tokens.weight", "embedding", 64u, 64u, rng);
	base.add_plain8("lm_head.weight", "head", 64u, 64u, 64u, 1u, "HEAD.in.lm_head", rng);
	base.add_exact_f32("model.norm.weight", "norms", {64u}, std::vector<float>(64u, 1.0f));
	/* Also add an unneeded unknown-kind record: reader MUST skip it (FORMAT.md §11.1) */
	{
		FitqRecSpec unk{};
		unk.kind = "future_custom_kind";
		unk.role = "custom_extra";
		unk.shape = {4u};
		unk.parts["blob"] = {1u, 2u, 3u, 4u};
		base.records["zz.unneeded.extra"] = std::move(unk);
	}

	/* 3a. Valid folder & direct file open + zero-copy + materialize_tensor -ENOTSUP */
	{
		TempDir td("valid_folder");
		auto bytes = base.build_bytes(&td.path);
		const fs::path fq = td.path / "Qwen3-Test-FITQ-4.0bpw.fitq";
		write_bytes(fq, bytes.data(), bytes.size());

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
		CHECK(store && store->is_open() && store->shard_count() == 1u, "FitqStore open state");

		const TensorView *head = store->find_tensor("output.weight");
		CHECK(head != nullptr && head->format == WeightFormat::Fitq && head->type == GgmlType::Unknown,
		      "output.weight must be WeightFormat::Fitq");
		CHECK(head->total_nbytes() == (64u * 64u + 64u * 2u + 8u), "total_nbytes must sum all 3 planes");

		/* ADR 0002 Invariant 3: materialize_tensor fails fast before allocating scratch */
		std::vector<uint8_t> scratch;
		const uint8_t *p = nullptr;
		size_t nb = 0u;
		CHECK(store->materialize_tensor(*head, scratch, &p, &nb, &err) == -ENOTSUP,
		      "materialize_tensor on multi-plane FITQ must return -ENOTSUP");
		CHECK(scratch.empty(), "materialize_tensor must not allocate scratch on -ENOTSUP");

		/* Zero-copy materialize_bundle */
		std::vector<std::vector<uint8_t>> psc;
		WeightBundle wb{};
		CHECK(store->materialize_bundle(*head, psc, wb, &err) == 0, err.c_str());
		CHECK(psc.empty() && wb.materialized && wb.n_planes == 3u, "dense FITQ bundle must be zero-copy");

		/* Direct file path open */
		std::unique_ptr<ModelStore> store2;
		CHECK(open_model_store(fq.string(), store2, &err) == 0, err.c_str());

		/* Folder with 2 .fitq files MUST be refused (§2, §11.1) */
		write_bytes(td.path / "second.fitq", bytes.data(), bytes.size());
		std::unique_ptr<ModelStore> store_ambig;
		CHECK(open_model_store(td.path.string(), store_ambig, &err) == -EINVAL,
		      "folder with 2 .fitq files must be refused");
	}

	/* 3b. Standalone test file (no source_files, uses embedded meta.model.config) */
	{
		TempDir td("standalone");
		FitqBuilder sb = base;
		sb.include_source_files = false;
		sb.sidecar_files.clear();
		auto bytes = sb.build_bytes(nullptr);
		const fs::path fq = td.path / "standalone.fitq";
		write_bytes(fq, bytes.data(), bytes.size());
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(fq.string(), store, &err) == 0, err.c_str());
	}

	/* 3c. §11.1 fault-injection refusals */
	auto expect_fail = [&](const std::string &tag, std::vector<uint8_t> bad_bytes,
			       const std::string &override_cfg = "") {
		TempDir td("bad_" + tag);
		write_text(td.path / "config.json", override_cfg.empty() ? cfg_str : override_cfg);
		const fs::path fq = td.path / "bad.fitq";
		write_bytes(fq, bad_bytes.data(), bad_bytes.size());
		std::unique_ptr<ModelStore> store;
		std::string err;
		const int rc = open_model_store(fq.string(), store, &err);
		if (rc == 0) {
			std::fprintf(stderr, "[FAIL] expected refusal for fault '%s', but open succeeded\n",
				     tag.c_str());
			g_fails++;
		}
	};

	const auto good = base.build_bytes(nullptr);
	{ auto b = good; b[0] = 'X'; expect_fail("bad_magic", std::move(b)); }
	{ auto b = good; b[4] = 2u; expect_fail("bad_version", std::move(b)); }
	{ auto b = good; b.push_back(0u); expect_fail("trailing_byte", std::move(b)); }
	{
		/* Corrupt a payload byte -> tensor_sha256 mismatch */
		auto b = good;
		b.back() ^= 0xFFu;
		expect_fail("bad_tensor_sha256", std::move(b));
	}
	{
		/* Corrupt a gap byte between parts (first part is 64B? embed u8 is 4096B, scale is 128B, norm is 256B, blob is 4B -> signs is 8B followed by 56B gap!) */
		auto b = good;
		uint64_t H = 0u;
		std::memcpy(&H, b.data() + 8u, 8u);
		b[16u + H + 8u] = 0x01u; /* gap right after 8-byte HEAD.in.lm_head */
		expect_fail("nonzero_gap_byte", std::move(b));
	}
	{
		/* Tamper config.json against meta.source_files */
		expect_fail("tampered_source_file", good, cfg_str + " ");
	}
	{
		/* meta.sizes forbidden in 1.0 */
		auto b = base.build_bytes(nullptr, [](JsonValue &m) { m["sizes"] = JsonValue::make_object(); });
		expect_fail("forbidden_meta_sizes", std::move(b));
	}
	{
		/* meta.partial != null refused */
		auto b = base.build_bytes(nullptr, [](JsonValue &m) {
			JsonValue p = JsonValue::make_object();
			p["layers"] = JsonValue::make_array();
			m["partial"] = std::move(p);
		});
		expect_fail("non_null_partial", std::move(b));
	}
	{
		/* Bad signature */
		auto b = base.build_bytes(nullptr, [](JsonValue &m) {
			m["signature"] = JsonValue(std::string(64u, 'a'));
		});
		expect_fail("bad_signature", std::move(b));
	}
	{
		/* Bad weights_sha256 */
		auto b = base.build_bytes(nullptr, [](JsonValue &m) {
			m["weights_sha256"] = JsonValue(std::string(64u, 'b'));
		});
		expect_fail("bad_weights_sha256", std::move(b));
	}
	{
		/* Non-zero packedrow tail pad bit refused */
		FitqBuilder pb = base;
		pb.records.erase("model.embed_tokens.weight");
		pb.add_packedrow("model.embed_tokens.weight", "embedding", "t3p5", 64u, 32u, rng);
		/* Set lowest coarse pad bit in word 1 of row 0 */
		pb.records["model.embed_tokens.weight"].parts["streams"][4u] |= 0x01u;
		expect_fail("nonzero_packedrow_pad_bit", pb.build_bytes(nullptr));
	}
	{
		/* Zero s_row scale refused */
		FitqBuilder zb = base;
		zb.records["lm_head.weight"].parts["s_row"][0] = 0u;
		zb.records["lm_head.weight"].parts["s_row"][1] = 0u;
		expect_fail("zero_s_row_scale", zb.build_bytes(nullptr));
	}
	{
		/* Non-zero unused sign bit refused */
		FitqBuilder sb = base;
		sb.add_signs("BAD.signs", 16u, 16u, rng);
		sb.records["BAD.signs"].parts["bits"][3u] |= 0x80u; /* bit 31 unused for n=16 */
		expect_fail("nonzero_unused_sign_bit", sb.build_bytes(nullptr));
	}
	{
		/* Duplicate JSON key refused via json_parse(reject_duplicate_keys=true) */
		JsonValue tmp;
		std::string err;
		JsonParseOptions opts{};
		opts.reject_duplicate_keys = true;
		CHECK(json_parse(R"({"a":1,"a":2})", tmp, &err, opts) == -EINVAL,
		      "duplicate JSON key must fail when reject_duplicate_keys=true");
	}
	{
		/* Unbounded num_hidden_layers OOM DoS & 32-bit SSM overflow refused */
		auto parse_bad_cfg = [&](const char *js) -> int {
			JsonValue jv;
			std::string err;
			if (json_parse(js, jv, &err) != 0)
				return -EIO;
			ModelConfig bad_cfg{};
			return hf_parse_model_config_json(jv, bad_cfg, &err);
		};
		CHECK(parse_bad_cfg(
			R"({"model_type":"qwen3","vocab_size":64,"num_hidden_layers":4294967295,"hidden_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16})") == -EINVAL,
		      "huge num_hidden_layers must be rejected");
		CHECK(parse_bad_cfg(
			R"({"model_type":"qwen3","vocab_size":64,"num_hidden_layers":4097,"hidden_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16})") == -EINVAL,
		      "num_hidden_layers > 4096 must be rejected");
		CHECK(parse_bad_cfg(
			R"({"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text","vocab_size":64,"num_hidden_layers":1,"hidden_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"linear_num_value_heads":100000,"linear_value_head_dim":100000,"linear_num_key_heads":4,"linear_key_head_dim":16,"full_attention_interval":1}})") == -EINVAL,
		      "ssm_inner_dim 32-bit overflow must be rejected");
	}
	{
		/* Structural meta.signature masking tolerates nested "signature" key inside meta.model.config */
		TempDir td("nested_sig_key");
		FitqBuilder nb = base;
		nb.include_source_files = false;
		nb.sidecar_files.clear();
		nb.config_json_str =
			R"({"model_type":"qwen3","signature":"not-the-container-sig","vocab_size":64,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":false})";
		auto bytes = nb.build_bytes(nullptr);
		const fs::path fq = td.path / "nested.fitq";
		write_bytes(fq, bytes.data(), bytes.size());
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(fq.string(), store, &err) == 0, err.c_str());
	}
	{
		/* Post-indexing ModelConfig reconciliation: tied_embeddings (when omitted in config) + has_qk_norm */
		TempDir td("reconcile_cfg");
		FitqBuilder rb;
		rb.include_source_files = false;
		rb.config_json_str =
			R"({"model_type":"llama","vocab_size":64,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"rms_norm_eps":1e-6,"rope_theta":10000.0})";
		rb.head_name = rb.embed_name; /* tied */
		rb.add_int8row(rb.embed_name, "embedding", 64u, 64u, rng);
		rb.add_exact_f32("model.layers.0.self_attn.q_norm.weight", "norms", {16u}, std::vector<float>(16u, 1.0f));
		rb.add_exact_f32("model.layers.0.self_attn.k_norm.weight", "norms", {16u}, std::vector<float>(16u, 1.0f));
		rb.add_exact_f32("model.norm.weight", "norms", {64u}, std::vector<float>(64u, 1.0f));
		auto bytes = rb.build_bytes(nullptr);
		const fs::path fq = td.path / "reconcile.fitq";
		write_bytes(fq, bytes.data(), bytes.size());
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(fq.string(), store, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());
		CHECK(cfg.tied_embeddings, "tied_embeddings must be reconciled when head == embedding");
		CHECK(cfg.has_qk_norm, "has_qk_norm must be reconciled when q_norm & k_norm exist");
	}
	{
		/* Sidecar integrity on load_tokenizer(): tampered chat_template.jinja & unlisted sidecar refused */
		const std::string min_tok_json =
			R"({"model":{"type":"BPE","vocab":{"<unk>":0,"a":1},"merges":[]},"added_tokens":[]})";
		const std::string min_tok_cfg =
			R"({"bos_token":"<unk>","eos_token":"<unk>"})";
		const std::string min_chat_tmpl = "{{ messages[0]['content'] }}";
		{
			TempDir td("tok_tampered_jinja");
			FitqBuilder tb = base;
			tb.sidecar_files["tokenizer.json"] = min_tok_json;
			tb.sidecar_files["tokenizer_config.json"] = min_tok_cfg;
			tb.sidecar_files["chat_template.jinja"] = min_chat_tmpl;
			auto bytes = tb.build_bytes(&td.path);
			write_bytes(td.path / "tok.fitq", bytes.data(), bytes.size());
			std::unique_ptr<ModelStore> store;
			std::string err;
			CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
			/* Tamper chat_template.jinja after open and verify load_tokenizer refuses it */
			write_text(td.path / "chat_template.jinja", "{{ 'tampered' }}");
			Tokenizer tok;
			CHECK(store->load_tokenizer(tok, &err) == -EINVAL,
			      "tampered chat_template.jinja must be rejected by load_tokenizer");
		}
		{
			TempDir td("tok_unlisted_jinja");
			FitqBuilder tb = base;
			tb.sidecar_files["tokenizer.json"] = min_tok_json;
			tb.sidecar_files["tokenizer_config.json"] = min_tok_cfg;
			auto bytes = tb.build_bytes(&td.path);
			write_bytes(td.path / "tok.fitq", bytes.data(), bytes.size());
			std::unique_ptr<ModelStore> store;
			std::string err;
			CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
			/* Drop an unlisted chat_template.jinja on disk when source_files manifest is active */
			write_text(td.path / "chat_template.jinja", min_chat_tmpl);
			Tokenizer tok;
			CHECK(store->load_tokenizer(tok, &err) == -EINVAL,
			      "unlisted chat_template.jinja on disk must be rejected when source_files is present");
		}
	}
	{
		/* Non-singleton 3D ssm_conv1d.weight must be refused instead of silently truncated */
		FitqBuilder cb = base;
		cb.add_exact_f32("model.layers.0.linear_attn.conv1d.weight", "ssm",
				 {16u, 2u, 4u}, std::vector<float>(16u * 2u * 4u, 0.1f));
		expect_fail("non_singleton_3d_ssm_conv1d", cb.build_bytes(nullptr));
	}

	std::printf("[PASS] fitq_store_conformance_and_refusals (folder/direct/standalone/zero-copy + 21 §11.1/security faults)\n");
}

/* -------------------------------------------------------------------------- */
/* Test 4: E2E CpuRefBackend dense Qwen3 parity (all 7 codes + int8row/packedrow) */
/* -------------------------------------------------------------------------- */

void run_dense_qwen3_e2e(bool packedrow_embed)
{
	const uint32_t V = 64u, D = 64u, FF = 128u, NH = 4u, NKV = 2u, HD = 16u;
	TempDir td(packedrow_embed ? "e2e_dense_packedrow" : "e2e_dense_int8row");
	std::mt19937 rng(packedrow_embed ? 9001u : 9002u);

	const std::string cfg_str =
		R"({"model_type":"qwen3","vocab_size":64,"num_hidden_layers":1,"hidden_size":64,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":false})";

	FitqBuilder fb;
	fb.config_json_str = cfg_str;
	fb.sidecar_files["config.json"] = cfg_str;

	fb.add_signs("L0.in.attn", D, 64u, rng);
	fb.add_signs("L0.in.o_proj", NH * HD, 64u, rng);
	fb.add_signs("L0.in.mlp", D, 64u, rng);
	fb.add_signs("L0.in.down", FF, 128u, rng);
	fb.add_signs("HEAD.in.lm_head", D, 64u, rng);

	if (packedrow_embed)
		fb.add_packedrow("model.embed_tokens.weight", "embedding", "t3p5", V, D, rng, 0.04f);
	else
		fb.add_int8row("model.embed_tokens.weight", "embedding", V, D, rng, 0.008f);

	fb.add_exact_f32("model.layers.0.input_layernorm.weight", "norms", {D}, std::vector<float>(D, 1.0f));
	fb.add_exact_f32("model.layers.0.post_attention_layernorm.weight", "norms", {D}, std::vector<float>(D, 1.0f));
	fb.add_exact_f32("model.layers.0.self_attn.q_norm.weight", "norms", {HD}, std::vector<float>(HD, 1.0f));
	fb.add_exact_f32("model.layers.0.self_attn.k_norm.weight", "norms", {HD}, std::vector<float>(HD, 1.0f));
	fb.add_exact_f32("model.norm.weight", "norms", {D}, std::vector<float>(D, 1.0f));

	/* Exercise ALL 7 FITQ code types across the 7 linear projections + plain8 head */
	fb.add_packed("model.layers.0.self_attn.q_proj.weight", "attn", "t2",   NH * HD,  D, 64u, 32u, "L0.in.attn", rng, 0.03f);
	fb.add_packed("model.layers.0.self_attn.k_proj.weight", "attn", "t2p5", NKV * HD, D, 64u, 32u, "L0.in.attn", rng, 0.03f);
	fb.add_packed("model.layers.0.self_attn.v_proj.weight", "attn", "t3",   NKV * HD, D, 64u, 16u, "L0.in.attn", rng, 0.03f);
	fb.add_packed("model.layers.0.self_attn.o_proj.weight", "attn", "t3p5", D, NH * HD,  64u, 64u, "L0.in.o_proj", rng, 0.03f);
	fb.add_packed("model.layers.0.mlp.gate_proj.weight",    "mlp",  "t4",   FF, D,       64u, 128u,"L0.in.mlp", rng, 0.03f);
	fb.add_packed("model.layers.0.mlp.up_proj.weight",      "mlp",  "t5",   FF, D,       64u, 64u, "L0.in.mlp", rng, 0.03f);
	fb.add_packed("model.layers.0.mlp.down_proj.weight",    "mlp",  "t6",   D, FF,      128u, 32u, "L0.in.down", rng, 0.03f);
	fb.add_plain8("lm_head.weight",                         "head",         V, D,        64u,  1u, "HEAD.in.lm_head", rng, 0.004f);

	auto bytes = fb.build_bytes(&td.path);
	write_bytes(td.path / "model.fitq", bytes.data(), bytes.size());

	std::unique_ptr<ModelStore> s_fitq;
	std::string err;
	CHECK(open_model_store(td.path.string(), s_fitq, &err) == 0, err.c_str());

	ModelConfig cfg{};
	CHECK(s_fitq->parse_model_config(cfg, &err) == 0, err.c_str());

	F32MirrorStore s_ref;
	CHECK(s_ref.build_from(*s_fitq, cfg) == 0, "F32MirrorStore build_from failed");

	auto cpu_fq  = create_cpu_backend();
	auto cpu_ref = create_cpu_backend();
	CHECK(cpu_fq->load_model(*s_fitq, cfg, 0u, 1u, true, true) == 0, "cpu_fq load_model");
	CHECK(cpu_ref->load_model(s_ref, cfg, 0u, 1u, true, true) == 0, "cpu_ref load_model");
	CHECK(cpu_fq->alloc_state(32u) == 0 && cpu_ref->alloc_state(32u) == 0, "alloc_state");

	const int32_t prefill_toks[4] = {1, 9, 27, 55};
	std::vector<float> l_fq(V, 0.0f), l_ref(V, 0.0f);
	CHECK(cpu_fq->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_fq->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_fq->final_norm_and_lm_head(4u, true, l_fq.data()) == 0, "fq prefill");
	CHECK(cpu_ref->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(4u, true, l_ref.data()) == 0, "ref prefill");

	float max_pre = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(l_fq[i]) && std::isfinite(l_ref[i]), "non-finite prefill logit");
		max_pre = std::max(max_pre, std::fabs(l_fq[i] - l_ref[i]));
	}
	CHECK(max_pre < 1e-4f, "dense FITQ prefill max_abs >= 1e-4");
	CHECK(argmax_f32(l_fq) == argmax_f32(l_ref), "dense FITQ prefill argmax mismatch");

	const int32_t dec_tok = 13;
	CHECK(cpu_fq->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_fq->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_fq->final_norm_and_lm_head(1u, true, l_fq.data()) == 0, "fq decode");
	CHECK(cpu_ref->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(1u, true, l_ref.data()) == 0, "ref decode");

	float max_dec = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(l_fq[i]) && std::isfinite(l_ref[i]), "non-finite decode logit");
		max_dec = std::max(max_dec, std::fabs(l_fq[i] - l_ref[i]));
	}
	CHECK(max_dec < 1e-4f, "dense FITQ decode max_abs >= 1e-4");
	CHECK(argmax_f32(l_fq) == argmax_f32(l_ref), "dense FITQ decode argmax mismatch");

	std::printf("[PASS] fitq_cpu_e2e_dense_%s (all 7 codes + plain8, prefill=%.3e, decode=%.3e)\n",
		    packedrow_embed ? "packedrow" : "int8row", max_pre, max_dec);
}

/* -------------------------------------------------------------------------- */
/* Test 5: E2E CpuRefBackend Qwen35Moe parity with HETEROGENEOUS experts (§8.2) */
/* -------------------------------------------------------------------------- */

void test_fitq_cpu_e2e_qwen35_moe_mixed_experts_parity()
{
	const uint32_t V = 64u, D = 64u, NH = 4u, NKV = 2u, HD = 16u;
	const uint32_t NE = 4u, DFF_E = 64u, DFF_S = 64u;
	TempDir td("e2e_q35moe_mixed");
	std::mt19937 rng(505059u);

	const std::string cfg_str =
		R"({"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text","vocab_size":64,"num_hidden_layers":1,"hidden_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":false,"full_attention_interval":1,"num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":64,"shared_expert_intermediate_size":64,"layer_types":["full_attention"]}})";

	FitqBuilder fb;
	fb.layers_pfx  = "model.language_model.layers.";
	fb.experts_pfx = "mlp.experts";
	fb.embed_name  = "model.language_model.embed_tokens.weight";
	fb.head_name   = "lm_head.weight";
	fb.config_json_str = cfg_str;
	fb.sidecar_files["config.json"] = cfg_str;

	fb.add_signs("L0.in.attn", D, 64u, rng);
	fb.add_signs("L0.in.o_proj", NH * HD, 64u, rng);
	fb.add_signs("L0.in.moe_in", D, 64u, rng);
	fb.add_signs("L0.in.shared_down", DFF_S, 64u, rng);
	fb.add_signs("HEAD.in.lm_head", D, 64u, rng);

	fb.add_int8row(fb.embed_name, "embedding", V, D, rng, 0.008f);
	fb.add_plain8(fb.head_name, "head", V, D, 64u, 1u, "HEAD.in.lm_head", rng, 0.004f);

	const std::string lp = fb.layers_pfx + "0.";
	fb.add_exact_f32(lp + "input_layernorm.weight", "norms", {D}, std::vector<float>(D, 0.0f));
	fb.add_exact_f32(lp + "post_attention_layernorm.weight", "norms", {D}, std::vector<float>(D, 0.0f));
	fb.add_exact_f32(lp + "self_attn.q_norm.weight", "norms", {HD}, std::vector<float>(HD, 0.0f));
	fb.add_exact_f32(lp + "self_attn.k_norm.weight", "norms", {HD}, std::vector<float>(HD, 0.0f));
	fb.add_exact_f32("model.language_model.norm.weight", "norms", {D}, std::vector<float>(D, 0.0f));

	/* Qwen3.5 FullAttention has attn_output_gate=true => q_proj has 2 * NH * HD rows */
	fb.add_packed(lp + "self_attn.q_proj.weight", "attn", "t4", 2u * NH * HD, D, 64u, 64u, "L0.in.attn", rng, 0.02f);
	fb.add_packed(lp + "self_attn.k_proj.weight", "attn", "t4", NKV * HD,     D, 64u, 32u, "L0.in.attn", rng, 0.02f);
	fb.add_packed(lp + "self_attn.v_proj.weight", "attn", "t4", NKV * HD,     D, 64u, 32u, "L0.in.attn", rng, 0.02f);
	fb.add_packed(lp + "self_attn.o_proj.weight", "attn", "t4", D,      NH * HD, 64u, 64u, "L0.in.o_proj", rng, 0.02f);

	/* Router + shared expert gate (exact) */
	std::vector<float> router_w(NE * D);
	for (float &v : router_w) v = (static_cast<float>(rng() & 1023u) - 512.0f) * 0.002f;
	fb.add_exact_f32(lp + "mlp.gate.weight", "router", {NE, D}, router_w);
	std::vector<float> sgate_w(D);
	for (float &v : sgate_w) v = (static_cast<float>(rng() & 1023u) - 512.0f) * 0.002f;
	fb.add_exact_f32(lp + "mlp.shared_expert_gate.weight", "router", {1u, D}, sgate_w);

	/* Shared expert shares L0.in.moe_in */
	fb.add_packed(lp + "mlp.shared_expert.gate_proj.weight", "shared", "t4", DFF_S, D, 64u, 64u, "L0.in.moe_in", rng, 0.02f);
	fb.add_packed(lp + "mlp.shared_expert.up_proj.weight",   "shared", "t4", DFF_S, D, 64u, 64u, "L0.in.moe_in", rng, 0.02f);
	fb.add_packed(lp + "mlp.shared_expert.down_proj.weight", "shared", "t4", D, DFF_S, 64u, 64u, "L0.in.shared_down", rng, 0.02f);

	/* Routed experts: MIXED codes/kinds across the 4 experts (t2p5, t3p5, t4, plain8)! */
	for (uint32_t e = 0u; e < NE; e++) {
		const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
		const std::string ds = "L0.in.experts." + std::to_string(e) + ".down";
		fb.add_signs(ds, DFF_E, 64u, rng);
		if (e == 0u) {
			fb.add_packed(ep + "gate_up", "experts", "t2p5", 2u * DFF_E, D, 64u, 64u, "L0.in.moe_in", rng, 0.02f);
			fb.add_packed(ep + "down",    "experts", "t3",   D, DFF_E,      64u, 64u, ds, rng, 0.02f);
		} else if (e == 1u) {
			fb.add_packed(ep + "gate_up", "experts", "t3p5", 2u * DFF_E, D, 64u, 32u, "L0.in.moe_in", rng, 0.02f);
			fb.add_packed(ep + "down",    "experts", "t4",   D, DFF_E,      64u, 32u, ds, rng, 0.02f);
		} else if (e == 2u) {
			fb.add_packed(ep + "gate_up", "experts", "t4",   2u * DFF_E, D, 64u, 64u, "L0.in.moe_in", rng, 0.02f);
			fb.add_packed(ep + "down",    "experts", "t5",   D, DFF_E,      64u, 1u,  ds, rng, 0.02f);
		} else {
			fb.add_plain8(ep + "gate_up", "experts",         2u * DFF_E, D, 64u, 64u, "L0.in.moe_in", rng, 0.004f);
			fb.add_plain8(ep + "down",    "experts",         D, DFF_E,      64u, 64u, ds, rng, 0.004f);
		}
	}

	auto bytes = fb.build_bytes(&td.path);
	write_bytes(td.path / "qwen35moe_mixed.fitq", bytes.data(), bytes.size());

	std::unique_ptr<ModelStore> s_fitq;
	std::string err;
	CHECK(open_model_store(td.path.string(), s_fitq, &err) == 0, err.c_str());

	ModelConfig cfg{};
	CHECK(s_fitq->parse_model_config(cfg, &err) == 0, err.c_str());

	/* Verify mixed expert bundle flags, shared sign_in stride=0 on gate_up, and per-expert down */
	const TensorView *gu_tv = s_fitq->find_tensor("blk.0.ffn_gate_up_exps.weight");
	const TensorView *dn_tv = s_fitq->find_tensor("blk.0.ffn_down_exps.weight");
	CHECK(gu_tv != nullptr && dn_tv != nullptr, "expected fused gate_up and down expert tensors");
	CHECK(fitq_is_mixed_expert(gu_tv->bundle.format_flags), "gate_up must be mixed expert");
	CHECK(fitq_is_mixed_expert(dn_tv->bundle.format_flags), "down must be mixed expert");
	const uint32_t gu_si = fitq_sign_in_plane(gu_tv->bundle.format_flags);
	const uint32_t dn_si = fitq_sign_in_plane(dn_tv->bundle.format_flags);
	CHECK(gu_si < kMaxWeightPlanes && gu_tv->bundle.planes[gu_si].expert_stride == 0u,
	      "gate_up shared sign_in must have expert_stride == 0");
	CHECK(dn_si < kMaxWeightPlanes && dn_tv->bundle.planes[dn_si].expert_stride == 8u,
	      "down per-expert sign_in must have expert_stride == 8");

	F32MirrorStore s_ref;
	CHECK(s_ref.build_from(*s_fitq, cfg) == 0, "F32MirrorStore MoE build_from failed");

	auto cpu_fq  = create_cpu_backend();
	auto cpu_ref = create_cpu_backend();
	CHECK(cpu_fq->load_model(*s_fitq, cfg, 0u, 1u, true, true) == 0, "cpu_fq MoE load_model");
	CHECK(cpu_ref->load_model(s_ref, cfg, 0u, 1u, true, true) == 0, "cpu_ref MoE load_model");
	CHECK(cpu_fq->alloc_state(32u) == 0 && cpu_ref->alloc_state(32u) == 0, "MoE alloc_state");

	const int32_t prefill_toks[4] = {2, 11, 23, 41};
	std::vector<float> l_fq(V, 0.0f), l_ref(V, 0.0f);
	CHECK(cpu_fq->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_fq->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_fq->final_norm_and_lm_head(4u, true, l_fq.data()) == 0, "MoE fq prefill");
	CHECK(cpu_ref->embed_tokens(prefill_toks, 4u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(4u, true, l_ref.data()) == 0, "MoE ref prefill");

	float max_pre = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(l_fq[i]) && std::isfinite(l_ref[i]), "non-finite MoE prefill logit");
		max_pre = std::max(max_pre, std::fabs(l_fq[i] - l_ref[i]));
	}
	CHECK(max_pre < 1e-4f, "MoE FITQ prefill max_abs >= 1e-4");
	CHECK(argmax_f32(l_fq) == argmax_f32(l_ref), "MoE FITQ prefill argmax mismatch");

	const int32_t dec_tok = 7;
	CHECK(cpu_fq->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_fq->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_fq->final_norm_and_lm_head(1u, true, l_fq.data()) == 0, "MoE fq decode");
	CHECK(cpu_ref->embed_tokens(&dec_tok, 1u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(1u, true, l_ref.data()) == 0, "MoE ref decode");

	float max_dec = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(l_fq[i]) && std::isfinite(l_ref[i]), "non-finite MoE decode logit");
		max_dec = std::max(max_dec, std::fabs(l_fq[i] - l_ref[i]));
	}
	CHECK(max_dec < 1e-4f, "MoE FITQ decode max_abs >= 1e-4");
	CHECK(argmax_f32(l_fq) == argmax_f32(l_ref), "MoE FITQ decode argmax mismatch");

	std::printf("[PASS] fitq_cpu_e2e_qwen35_moe_mixed_experts (t2p5+t3p5+t4+plain8, prefill=%.3e, decode=%.3e)\n",
		    max_pre, max_dec);
}

/* -------------------------------------------------------------------------- */
/* Test 6: Format-agnostic PLE n-gram gather & Qwen4Exp FITQ PLE manifest/E2E */
/* -------------------------------------------------------------------------- */

void test_fitq_ple_ngram_gather_and_manifest()
{
	std::mt19937 rng(606061u);
	const uint32_t ple_ng = 3u, ple_hpg = 2u, ple_nh = 4u, ple_hd = 32u, ple_rows = 64u;
	const float ple_scale = 1.75f;

	ModelConfig pcfg{};
	pcfg.ple_ngram_size      = ple_ng;
	pcfg.ple_heads_per_ngram = ple_hpg;
	pcfg.ple_n_heads         = ple_nh;
	pcfg.ple_head_dim        = ple_hd;
	pcfg.ple_layers          = {0u, 1u};
	pcfg.ple_eos_token_id    = 2;
	pcfg.ple_image_token_id  = 3;
	pcfg.ple_layer_multipliers.resize(2u * ple_nh * ple_ng);
	for (size_t i = 0u; i < pcfg.ple_layer_multipliers.size(); i++)
		pcfg.ple_layer_multipliers[i] = 1315423911ULL + i * 2654435761ULL;
	pcfg.ple_head_vocab_sizes.assign(2u * ple_nh, 16u);
	pcfg.ple_head_offsets.resize(2u * ple_nh);
	for (size_t i = 0u; i < pcfg.ple_head_offsets.size(); i++)
		pcfg.ple_head_offsets[i] = static_cast<uint32_t>((i % ple_nh) * 16u);

	/* Build both Int8Row and PackedRow(T4) FITQ PLE tables and compare vs F32 GgmlBlock reference */
	const std::vector<int32_t> tok_hist = {5, 11, 2, 7, 19, 3, 23, 29};
	for (bool packedrow : {false, true}) {
		std::vector<uint8_t> p0;
		std::vector<uint16_t> srow(ple_rows);
		for (uint32_t r = 0u; r < ple_rows; r++)
			srow[r] = f32_to_f16_bits(0.15f + 0.005f * static_cast<float>(r % 19u));

		TensorView tv{};
		tv.name = "per_layer_token_embd.weight";
		tv.format = WeightFormat::Fitq;
		tv.type = GgmlType::Unknown;
		tv.ndims = 2u;
		tv.dims[0] = ple_hd;
		tv.dims[1] = ple_rows;

		WeightBundle &wb = tv.bundle;
		wb.format = WeightFormat::Fitq;
		wb.ggml_type = GgmlType::Unknown;
		wb.n_planes = 2u;
		wb.materialized = true;
		if (!packedrow) {
			p0.resize(static_cast<size_t>(ple_rows) * ple_hd);
			for (uint8_t &b : p0) b = static_cast<uint8_t>(rng() & 0xFFu);
			wb.bits = 8u;
			wb.format_flags = fitq_pack_flags(FitqKind::Int8Row, FitqCode::None, 0u, 0u, false, false, false);
			wb.format_meta[0] = fitq_pack_meta0(0x3F800000u, 0u);
			wb.planes[0] = {p0.data(), p0.size(), ple_hd, 0u, PlaneDtype::U8, PlaneLayout::RowMajor, 0u, 0u, 0u};
		} else {
			const FitqCodeSpec *t4 = fitq_code_spec(FitqCode::T4);
			CHECK(t4 != nullptr, "t4 spec missing");
			const uint32_t S = fitq_packedrow_row_words(*t4, ple_hd);
			p0.resize(static_cast<size_t>(ple_rows) * S * 4u, 0u);
			for (uint32_t r = 0u; r < ple_rows; r++) {
				for (uint32_t w = 0u; w < S; w++) {
					uint32_t v = rng();
					std::memcpy(p0.data() + (static_cast<size_t>(r) * S + w) * 4u, &v, 4u);
				}
			}
			wb.bits = t4->bits_half / 2u;
			wb.format_flags = fitq_pack_flags(FitqKind::PackedRow, FitqCode::T4, 0u, 0u, false, false, false);
			wb.format_meta[0] = fitq_pack_meta0(0x3DF62ACFu, S);
			wb.planes[0] = {p0.data(), p0.size(), S * 4u, 0u, PlaneDtype::U32, PlaneLayout::RowMajor, 0u, 0u, 0u};
		}
		wb.planes[1] = {reinterpret_cast<const uint8_t *>(srow.data()), srow.size() * 2u, 2u, 0u,
				PlaneDtype::F16, PlaneLayout::OutputVec, 0u, 0u, 0u};
		tv.data = p0.data();
		tv.nbytes = p0.size();
		CHECK(validate_weight_matrix(&tv, ple_hd, ple_rows) == 0, "FITQ PLE table validation failed");

		std::vector<float> f32_tbl;
		CHECK(load_weight_f32(&tv, f32_tbl) == 0, "FITQ PLE table load_weight_f32 failed");

		const uint32_t emb_dim = ple_nh * ple_hd;
		for (size_t pl = 0u; pl < 2u; pl++) {
			std::vector<float> got(tok_hist.size() * emb_dim, 0.0f);
			std::vector<float> ref(tok_hist.size() * emb_dim, 0.0f);
			CHECK(gather_ple_ngram_embeddings_bundle(pcfg, tok_hist, 0u,
								 static_cast<uint32_t>(tok_hist.size()),
								 pl, wb, ple_rows, ple_scale, got.data()) == 0,
			      "gather_ple_ngram_embeddings_bundle failed");
			CHECK(gather_ple_ngram_embeddings(pcfg, tok_hist, 0u,
							  static_cast<uint32_t>(tok_hist.size()),
							  pl, GgmlType::F32,
							  reinterpret_cast<const uint8_t *>(f32_tbl.data()),
							  ple_rows, static_cast<size_t>(ple_hd) * sizeof(float),
							  ple_scale, ref.data()) == 0,
			      "gather_ple_ngram_embeddings F32 reference failed");
			for (size_t i = 0u; i < got.size(); i++)
				CHECK(got[i] == ref[i], "FITQ PLE gather value mismatch vs F32 reference");
		}

		/* Negative checks: unmaterialized, null plane, bad metadata, OOB ple_layer_idx, overflow, OOB row, bad pos */
		std::vector<float> tmp(emb_dim, 0.0f);
		{
			WeightBundle bad = wb;
			bad.materialized = false;
			CHECK(gather_ple_ngram_embeddings_bundle(pcfg, tok_hist, 0u, 1u, 0u,
								 bad, ple_rows, 1.0f, tmp.data()) == -EINVAL,
			      "unmaterialized bundle must fail");
		}
		{
			WeightBundle bad = wb;
			bad.planes[1].data = nullptr;
			CHECK(gather_ple_ngram_embeddings_bundle(pcfg, tok_hist, 0u, 1u, 0u,
								 bad, ple_rows, 1.0f, tmp.data()) == -EINVAL,
			      "null plane pointer must fail");
		}
		{
			WeightBundle bad = wb;
			bad.format_meta[0] = fitq_pack_meta0(
				fitq_meta0_unit_bits(wb.format_meta[0]),
				fitq_meta0_words(wb.format_meta[0]) + 1u);
			CHECK(gather_ple_ngram_embeddings_bundle(pcfg, tok_hist, 0u, 1u, 0u,
								 bad, ple_rows, 1.0f, tmp.data()) == -EINVAL,
			      "corrupt FITQ bundle metadata must fail");
		}
		{
			WeightBundle bad = wb;
			bad.planes[0].nbytes = 4u;
			CHECK(gather_ple_ngram_embeddings_bundle(pcfg, tok_hist, 0u, 1u, 0u,
								 bad, ple_rows, 1.0f, tmp.data()) == -EINVAL,
			      "truncated plane 0 nbytes must fail");
		}
		CHECK(gather_ple_ngram_embeddings_bundle(pcfg, tok_hist, 0u, 1u, 2u,
							 wb, ple_rows, 1.0f, tmp.data()) == -EINVAL,
		      "OOB ple_layer_idx >= ple_layers.size() must fail");
		{
			ModelConfig empty_pl = pcfg;
			empty_pl.ple_layers.clear();
			CHECK(gather_ple_ngram_embeddings_bundle(empty_pl, tok_hist, 0u, 1u, 1u,
								 wb, ple_rows, 1.0f, tmp.data()) == -EINVAL,
			      "OOB ple_layer_idx >= 1 when ple_layers empty must fail");
		}
		{
			ModelConfig ovf_cfg = pcfg;
			ovf_cfg.ple_n_heads  = 0xFFFFFFFFu;
			ovf_cfg.ple_head_dim = 0xFFFFFFFFu;
			CHECK(gather_ple_ngram_embeddings_bundle(ovf_cfg, tok_hist, 0u, 4u, 0u,
								 wb, ple_rows, 1.0f, tmp.data()) == -EINVAL,
			      "overflowing output byte count must fail");
		}
		{
			/* Large ngram/h_per_n where (n - 2) * h_per_n would wrap 32-bit must break cleanly. */
			ModelConfig wrap_cfg = pcfg;
			wrap_cfg.ple_ngram_size      = 65538u;
			wrap_cfg.ple_heads_per_ngram = 65536u;
			wrap_cfg.ple_n_heads         = ple_nh;
			CHECK(gather_ple_ngram_embeddings_bundle(wrap_cfg, tok_hist, 0u, 1u, 0u,
								 wb, ple_rows, 1.0f, tmp.data()) == 0,
			      "large ngram*h_per_n must break cleanly without 32-bit wrap");
		}
		CHECK(gather_ple_ngram_embeddings_bundle(pcfg, tok_hist, 0u, 1u, 0u,
							 wb, 8u, 1.0f, tmp.data()) == -EINVAL,
		      "OOB table_rows must fail");
		CHECK(gather_ple_ngram_embeddings_bundle(pcfg, tok_hist, 99u, 1u, 0u,
							 wb, ple_rows, 1.0f, tmp.data()) == -EINVAL,
		      "OOB pos must fail");
	}

	/* Canonical HF pass-through mapping for all 4 PLE tensor names (bare & prefixed). */
	{
		const char *const kPleAliases[4] = {
			"per_layer_token_embd.weight",
			"per_layer_token_embd.scale",
			"per_layer_tok_embd.weight",
			"per_layer_tok_embd.scale",
		};
		const char *const kPrefixes[3] = {"", "model.", "model.language_model."};
		for (const char *alias : kPleAliases) {
			for (const char *pfx : kPrefixes) {
				const std::string raw = std::string(pfx) + alias;
				const std::string stripped = hf_strip_prefix(raw);
				std::string canon;
				CHECK(hf_map_to_canonical(stripped, pcfg, canon) && canon == alias,
				      "hf_map_to_canonical PLE pass-through alias mismatch");
			}
		}
	}

	/* End-to-end manifest + CpuRefBackend Qwen4Exp PLE parity with FITQ PackedRow per_layer_token_embd.weight */
	class MemPleStore final : public ModelStore {
	public:
		ModelConfig cfg;
		bool        return_unmaterialized_ple = false;
		std::vector<std::unique_ptr<std::vector<uint8_t>>> blobs;
		std::unordered_map<std::string, TensorView> views;

		void add_f32(const std::string &name, std::vector<uint64_t> dims, std::vector<float> vals)
		{
			auto b = std::make_unique<std::vector<uint8_t>>(vals.size() * sizeof(float));
			std::memcpy(b->data(), vals.data(), b->size());
			TensorView tv{};
			tv.name = name; tv.format = WeightFormat::GgmlBlock; tv.type = GgmlType::F32;
			tv.ndims = static_cast<uint32_t>(dims.size());
			for (size_t i = 0u; i < dims.size(); i++) tv.dims[i] = dims[i];
			for (size_t i = dims.size(); i < 4u; i++) tv.dims[i] = 1u;
			tv.data = b->data(); tv.nbytes = b->size();
			blobs.push_back(std::move(b));
			views.emplace(name, std::move(tv));
		}
		void add_fitq_packedrow(const std::string &name, uint32_t K, uint32_t R, std::mt19937 &rgen)
		{
			const FitqCodeSpec *t4 = fitq_code_spec(FitqCode::T4);
			const uint32_t S = fitq_packedrow_row_words(*t4, K);
			auto b0 = std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(R) * S * 4u, 0u);
			for (size_t i = 0u; i < b0->size(); i += 4u) {
				uint32_t v = rgen();
				std::memcpy(b0->data() + i, &v, 4u);
			}
			auto b1 = std::make_unique<std::vector<uint8_t>>(static_cast<size_t>(R) * 2u, 0u);
			for (uint32_t r = 0u; r < R; r++) {
				uint16_t h = f32_to_f16_bits(0.08f + 0.004f * static_cast<float>(r % 13u));
				std::memcpy(b1->data() + r * 2u, &h, 2u);
			}
			TensorView tv{};
			tv.name = name; tv.format = WeightFormat::Fitq; tv.type = GgmlType::Unknown;
			tv.ndims = 2u; tv.dims[0] = K; tv.dims[1] = R; tv.dims[2] = 1u; tv.dims[3] = 1u;
			tv.data = b0->data(); tv.nbytes = b0->size();
			WeightBundle &wb = tv.bundle;
			wb.format = WeightFormat::Fitq; wb.ggml_type = GgmlType::Unknown;
			wb.n_planes = 2u; wb.bits = t4->bits_half / 2u; wb.materialized = true;
			wb.format_flags = fitq_pack_flags(FitqKind::PackedRow, FitqCode::T4, 0u, 0u, false, false, false);
			wb.format_meta[0] = fitq_pack_meta0(0x3DF62ACFu, S);
			wb.planes[0] = {b0->data(), b0->size(), S * 4u, 0u, PlaneDtype::U32, PlaneLayout::RowMajor, 0u, 0u, 0u};
			wb.planes[1] = {b1->data(), b1->size(), 2u, 0u, PlaneDtype::F16, PlaneLayout::OutputVec, 0u, 0u, 0u};
			blobs.push_back(std::move(b0));
			blobs.push_back(std::move(b1));
			views.emplace(name, std::move(tv));
		}

		bool is_open() const override { return true; }
		size_t file_size() const override { return 0u; }
		size_t shard_count() const override { return 1u; }
		const TensorView *find_tensor(const std::string &name) const override
		{
			auto it = views.find(name);
			return it == views.end() ? nullptr : &it->second;
		}
		void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn) const override
		{
			for (const auto &kv : views) fn(kv.first, kv.second);
		}
		int parse_model_config(ModelConfig &out, std::string *) const override { out = cfg; return 0; }
		int load_tokenizer(Tokenizer &, std::string *) const override { return -ENOTSUP; }
		int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &,
				       const uint8_t **out_ptr, size_t *out_nbytes, std::string *) const override
		{
			if (tv.format == WeightFormat::Fitq)
				return -ENOTSUP;
			*out_ptr = tv.data; *out_nbytes = tv.nbytes;
			return 0;
		}
		int materialize_bundle(const TensorView &tv,
				       std::vector<std::vector<uint8_t>> &psc,
				       WeightBundle &out,
				       std::string *err) const override
		{
			if (tv.format == WeightFormat::Fitq) {
				psc.clear();
				out = tv.bundle;
				if (return_unmaterialized_ple && tv.name == "per_layer_token_embd.weight")
					out.materialized = false;
				return 0;
			}
			return ModelStore::materialize_bundle(tv, psc, out, err);
		}
	};

	const uint32_t V = 32u, D = 32u, NH = 2u, NKV = 2u, HD = 16u;
	const uint32_t HC = 2u, HC_LR = 16u, HC_DIM = D * HC;
	const uint32_t PLE_IN = ple_nh * ple_hd, PLE_CK = 4u;
	const uint32_t NE = 4u, TK = 2u, DFF_E = 32u, DFF_S = 32u;

	auto rand_vec = [&](size_t n, float s) {
		std::vector<float> v(n);
		for (float &x : v) x = (static_cast<float>(rng() & 1023u) - 512.0f) * s;
		return v;
	};

	MemPleStore st;
	st.cfg.arch = ArchKind::Qwen4Exp;
	st.cfg.arch_name = "qwen4exp";
	st.cfg.vocab_size = V; st.cfg.n_layers = 1u; st.cfg.d_model = D;
	st.cfg.n_heads = NH; st.cfg.n_kv_heads = NKV; st.cfg.head_dim = HD;
	st.cfg.rotary_dim = HD; st.cfg.max_seq_len = 64u; st.cfg.rms_eps = 1e-6f;
	st.cfg.rope_theta = 10000.0f; st.cfg.rope_neox = true;
	st.cfg.has_qk_norm = true; st.cfg.has_attn_output_gate = true;
	st.cfg.full_attention_interval = 1u;
	st.cfg.layer_kinds = {LayerKind::FullAttention};
	st.cfg.hc_mult = HC; st.cfg.hc_low_rank = HC_LR;
	st.cfg.n_experts = NE; st.cfg.n_experts_used = TK;
	st.cfg.d_ff_expert = DFF_E; st.cfg.d_ff_shared = DFF_S;
	st.cfg.has_shared_expert = true;
	st.cfg.ple_layers = {0u};
	st.cfg.ple_ngram_size = ple_ng; st.cfg.ple_heads_per_ngram = ple_hpg;
	st.cfg.ple_n_heads = ple_nh; st.cfg.ple_head_dim = ple_hd;
	st.cfg.ple_conv_kernel = PLE_CK;
	st.cfg.ple_eos_token_id = 2; st.cfg.ple_image_token_id = 3;
	st.cfg.ple_layer_multipliers.assign(pcfg.ple_layer_multipliers.begin(),
					    pcfg.ple_layer_multipliers.begin() + ple_nh * ple_ng);
	st.cfg.ple_head_vocab_sizes.assign(ple_nh, 16u);
	st.cfg.ple_head_offsets = {0u, 16u, 32u, 48u};

	st.add_fitq_packedrow("token_embd.weight", D, V, rng);
	st.add_f32("output.weight", {D, V}, rand_vec(D * V, 0.0004f));
	st.add_f32("output_hc_norm.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
	st.add_f32("output_hc_down.weight", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0004f));
	st.add_f32("output_hc_up.weight", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0004f));
	st.add_fitq_packedrow("per_layer_token_embd.weight", ple_hd, ple_rows, rng);
	st.add_f32("per_layer_token_embd.scale", {1u}, {ple_scale});

	const std::string p = "blk.0.";
	st.add_f32(p + "hc_attn_norm.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
	st.add_f32(p + "hc_attn_down.weight", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0004f));
	st.add_f32(p + "hc_attn_up.weight", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0004f));
	st.add_f32(p + "hc_attn_inject.weight", {HC_DIM, HC}, rand_vec(HC_DIM * HC, 0.0004f));
	st.add_f32(p + "hc_ffn_norm.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
	st.add_f32(p + "hc_ffn_down.weight", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0004f));
	st.add_f32(p + "hc_ffn_up.weight", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0004f));
	st.add_f32(p + "hc_ffn_inject.weight", {HC_DIM, HC}, rand_vec(HC_DIM * HC, 0.0004f));
	st.add_f32(p + "ple_key.weight", {PLE_IN, HC_DIM}, rand_vec(PLE_IN * HC_DIM, 0.0004f));
	st.add_f32(p + "ple_value.weight", {PLE_IN, D}, rand_vec(PLE_IN * D, 0.0004f));
	st.add_f32(p + "ple_norm_key.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
	st.add_f32(p + "ple_norm_query.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
	st.add_f32(p + "ple_norm_conv.weight", {HC_DIM}, std::vector<float>(HC_DIM, 1.0f));
	st.add_f32(p + "ple_conv1d.weight", {PLE_CK, HC_DIM}, rand_vec(PLE_CK * HC_DIM, 0.0004f));
	st.add_f32(p + "attn_q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
	st.add_f32(p + "attn_k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
	st.add_f32(p + "attn_q.weight", {D, 2u * NH * HD}, rand_vec(D * 2u * NH * HD, 0.0004f));
	st.add_f32(p + "attn_k.weight", {D, NKV * HD}, rand_vec(D * NKV * HD, 0.0004f));
	st.add_f32(p + "attn_v.weight", {D, NKV * HD}, rand_vec(D * NKV * HD, 0.0004f));
	st.add_f32(p + "attn_output.weight", {NH * HD, D}, rand_vec(NH * HD * D, 0.0004f));
	st.add_f32(p + "ffn_gate_inp.weight", {D, NE}, rand_vec(D * NE, 0.0004f));
	st.add_f32(p + "ffn_gate_exps.weight", {D, DFF_E, NE}, rand_vec(D * DFF_E * NE, 0.0004f));
	st.add_f32(p + "ffn_up_exps.weight", {D, DFF_E, NE}, rand_vec(D * DFF_E * NE, 0.0004f));
	st.add_f32(p + "ffn_down_exps.weight", {DFF_E, D, NE}, rand_vec(DFF_E * D * NE, 0.0004f));
	st.add_f32(p + "ffn_gate_inp_shexp.weight", {D}, rand_vec(D, 0.0004f));
	st.add_f32(p + "ffn_gate_shexp.weight", {D, DFF_S}, rand_vec(D * DFF_S, 0.0004f));
	st.add_f32(p + "ffn_up_shexp.weight", {D, DFF_S}, rand_vec(D * DFF_S, 0.0004f));
	st.add_f32(p + "ffn_down_shexp.weight", {DFF_S, D}, rand_vec(DFF_S * D, 0.0004f));

	ModelWeightManifest mf;
	CHECK(resolve_model_weights(st, st.cfg, WeightLoadPlan{0u, 1u, true, true, {}}, mf) == 0,
	      "resolve_model_weights must accept FITQ PackedRow PLE table");
	CHECK(mf.has_ple_table && mf.ple_table != nullptr &&
	      std::fabs(mf.ple_table_scale - ple_scale) < 1e-6f,
	      "manifest PLE table metadata mismatch");

	/* Post-materialization refusal: store passes manifest validation but returns !materialized bundle. */
	{
		st.return_unmaterialized_ple = true;
		auto cpu_bad = create_cpu_backend();
		CHECK(cpu_bad->load_model(st, st.cfg, 0u, 1u, true, true) == -EINVAL,
		      "CpuRefBackend must reject post-materialization unmaterialized PLE bundle");
		st.return_unmaterialized_ple = false;
	}

	F32MirrorStore ref_st;
	CHECK(ref_st.build_from(st, st.cfg) == 0, "F32MirrorStore build_from PLE store failed");

	auto cpu_fq  = create_cpu_backend();
	auto cpu_ref = create_cpu_backend();
	CHECK(cpu_fq->load_model(st, st.cfg, 0u, 1u, true, true) == 0 &&
	      cpu_ref->load_model(ref_st, st.cfg, 0u, 1u, true, true) == 0, "PLE load_model");
	CHECK(cpu_fq->alloc_state(32u) == 0 && cpu_ref->alloc_state(32u) == 0, "PLE alloc_state");

	const int32_t toks[4] = {1, 5, 11, 17};
	std::vector<float> l_fq(V, 0.0f), l_ref(V, 0.0f);
	CHECK(cpu_fq->set_ple_tokens(toks, 0u, 4u) == 0 &&
	      cpu_fq->embed_tokens(toks, 4u) == 0 &&
	      cpu_fq->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_fq->final_norm_and_lm_head(4u, true, l_fq.data()) == 0, "PLE fq prefill");
	CHECK(cpu_ref->set_ple_tokens(toks, 0u, 4u) == 0 &&
	      cpu_ref->embed_tokens(toks, 4u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(4u, true, l_ref.data()) == 0, "PLE ref prefill");

	float worst = 0.0f;
	for (uint32_t i = 0u; i < V; i++)
		worst = std::max(worst, std::fabs(l_fq[i] - l_ref[i]));
	CHECK(worst < 1e-5f && argmax_f32(l_fq) == argmax_f32(l_ref), "PLE FITQ CPU prefill mismatch");

	const int32_t dec = 9;
	CHECK(cpu_fq->set_ple_tokens(&dec, 4u, 1u) == 0 &&
	      cpu_fq->embed_tokens(&dec, 1u) == 0 &&
	      cpu_fq->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_fq->final_norm_and_lm_head(1u, true, l_fq.data()) == 0, "PLE fq decode");
	CHECK(cpu_ref->set_ple_tokens(&dec, 4u, 1u) == 0 &&
	      cpu_ref->embed_tokens(&dec, 1u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(1u, true, l_ref.data()) == 0, "PLE ref decode");
	for (uint32_t i = 0u; i < V; i++)
		worst = std::max(worst, std::fabs(l_fq[i] - l_ref[i]));
	CHECK(worst < 1e-5f && argmax_f32(l_fq) == argmax_f32(l_ref), "PLE FITQ CPU decode mismatch");

	std::printf("[PASS] fitq_ple_ngram_gather_and_manifest (int8row + packedrow gather + Qwen4Exp CPU E2E, worst=%.3e)\n",
		    worst);
}

/* -------------------------------------------------------------------------- */
/* Test 7: HF qwen4_moe config/aliases/norms, FITQ I64 table_const, sharded   */
/*         PLE gather, fused QSA indexer.qk_proj, and CPU E2E parity          */
/* -------------------------------------------------------------------------- */

void test_fitq_qwen4_hf_loader_and_sharded_ple_qsa()
{
	/* 1. HF qwen4_moe / qwen4_moe_text config parsing & validation */
	{
		const std::string cfg_str = R"({
			"model_type": "qwen4_moe",
			"image_token_id": 248056,
			"text_config": {
				"model_type": "qwen4_moe_text",
				"vocab_size": 128,
				"num_hidden_layers": 2,
				"hidden_size": 64,
				"num_attention_heads": 4,
				"num_key_value_heads": 2,
				"head_dim": 16,
				"partial_rotary_factor": 0.5,
				"rope_theta": 10000000.0,
				"rms_norm_eps": 1e-6,
				"hc_count": 4,
				"hc_lowrank": 32,
				"num_experts": 4,
				"num_experts_per_tok": 2,
				"moe_intermediate_size": 64,
				"shared_expert_intermediate_size": 64,
				"layer_types": ["linear_attention", "full_attention"],
				"linear_num_key_heads": 2,
				"linear_key_head_dim": 16,
				"linear_num_value_heads": 4,
				"linear_value_head_dim": 16,
				"linear_conv_kernel_dim": 4,
				"indexer_n_heads": 2,
				"indexer_head_dim": 32,
				"indexer_budget": 512,
				"indexer_compress_ratio": 4,
				"ple_layer_ids": [2],
				"ngram_size": 3,
				"heads_per_ngram": 2,
				"ple_embed_dim": 128,
				"ple_conv_kernel_size": 4,
				"eos_token_id": 2
			}
		})";
		auto parse_cfg = [&](const std::string &s, ModelConfig &out, std::string *e) -> int {
			JsonValue jv;
			int prc = json_parse(s, jv, e);
			if (prc != 0)
				return prc;
			return hf_parse_model_config_json(jv, out, e);
		};
		ModelConfig cfg{};
		std::string err;
		CHECK(parse_cfg(cfg_str, cfg, &err) == 0, err.c_str());
		CHECK(cfg.arch == ArchKind::Qwen4Exp, "qwen4_moe_text must map to ArchKind::Qwen4Exp");
		CHECK(cfg.hc_mult == 4u && cfg.hc_low_rank == 32u, "hc_count/hc_lowrank mismatch");
		CHECK(cfg.indexer_n_heads == 2u && cfg.indexer_head_dim == 32u &&
		      cfg.indexer_top_k == 512u && cfg.indexer_kpool == 4u,
		      "QSA indexer fields mismatch");
		CHECK(cfg.compress_ratios.size() == 2u &&
		      cfg.compress_ratios[0] == 0u && cfg.compress_ratios[1] == 4u,
		      "QSA compress_ratios must apply to full_attention layers");
		CHECK(cfg.ple_layers.size() == 1u && cfg.ple_layers[0] == 1u,
		      "1-based ple_layer_ids=[2] must map to 0-based layer 1");
		CHECK(cfg.ple_ngram_size == 3u && cfg.ple_heads_per_ngram == 2u &&
		      cfg.ple_n_heads == 4u && cfg.ple_head_dim == 32u &&
		      cfg.ple_conv_kernel == 4u,
		      "PLE config fields mismatch");
		CHECK(cfg.ple_eos_token_id == 2 && cfg.ple_image_token_id == 248056,
		      "PLE special token IDs mismatch");

		/* 0-based ple_layers fallback */
		ModelConfig cfg0{};
		const std::string cfg0_str = R"({
			"model_type": "qwen4_moe_text",
			"vocab_size": 64, "num_hidden_layers": 2, "hidden_size": 64,
			"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
			"ple_layers": [0], "ngram_size": 3, "heads_per_ngram": 2, "ple_embed_dim": 128
		})";
		CHECK(parse_cfg(cfg0_str, cfg0, &err) == 0, err.c_str());
		CHECK(cfg0.ple_layers.size() == 1u && cfg0.ple_layers[0] == 0u,
		      "0-based ple_layers fallback mismatch");

		/* Invalid 1-based ple_layer_ids (0 or > n_layers) rejected */
		ModelConfig bad_cfg{};
		const std::string bad_str = R"({
			"model_type": "qwen4_moe_text",
			"vocab_size": 64, "num_hidden_layers": 2, "hidden_size": 64,
			"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
			"ple_layer_ids": [0]
		})";
		CHECK(parse_cfg(bad_str, bad_cfg, &err) == -EINVAL,
		      "ple_layer_ids=[0] must be rejected");

		/* Duplicate ple_layer_ids / ple_layers rejected */
		CHECK(parse_cfg(R"({
			"model_type": "qwen4_moe_text",
			"vocab_size": 64, "num_hidden_layers": 2, "hidden_size": 64,
			"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
			"ple_layer_ids": [1, 1]
		})", bad_cfg, &err) == -EINVAL, "duplicate ple_layer_ids must be rejected");
		CHECK(parse_cfg(R"({
			"model_type": "qwen4_moe_text",
			"vocab_size": 64, "num_hidden_layers": 2, "hidden_size": 64,
			"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
			"ple_layers": [0, 0]
		})", bad_cfg, &err) == -EINVAL, "duplicate ple_layers must be rejected");

		/* Array-valued eos_token_id parsed as first non-negative int32 */
		ModelConfig cfg_arr_eos{};
		CHECK(parse_cfg(R"({
			"model_type": "qwen4_moe_text",
			"vocab_size": 64, "num_hidden_layers": 2, "hidden_size": 64,
			"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
			"ple_layer_ids": [2], "ngram_size": 3, "heads_per_ngram": 2, "ple_embed_dim": 128,
			"eos_token_id": [248046, 248044]
		})", cfg_arr_eos, &err) == 0, err.c_str());
		CHECK(cfg_arr_eos.ple_eos_token_id == 248046,
		      "array eos_token_id must set ple_eos_token_id to first valid ID");

		/* Non-divisible or zero ple_embed_dim rejected */
		CHECK(parse_cfg(R"({
			"model_type": "qwen4_moe_text",
			"vocab_size": 64, "num_hidden_layers": 2, "hidden_size": 64,
			"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
			"ple_layer_ids": [1], "ngram_size": 3, "heads_per_ngram": 2, "ple_embed_dim": 130
		})", bad_cfg, &err) == -EINVAL, "non-divisible ple_embed_dim must be rejected");
		CHECK(parse_cfg(R"({
			"model_type": "qwen4_moe_text",
			"vocab_size": 64, "num_hidden_layers": 2, "hidden_size": 64,
			"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
			"ple_layer_ids": [1], "ngram_size": 3, "heads_per_ngram": 2, "ple_embed_dim": 0
		})", bad_cfg, &err) == -EINVAL, "zero ple_embed_dim must be rejected");

		/* Leading-zero shard name rejected by hf_map_to_canonical */
		{
			std::string bad_c;
			CHECK(!hf_map_to_canonical("layers.1.ple.ple_embedding.ngram_embedding.shard_00.weight", cfg, bad_c),
			      "leading-zero shard_00 must be rejected");
		}

		/* Expected in_dim coverage for new Qwen4 canonical names */
		CHECK(hf_expected_in_dim_for_canonical("output_hc_down.weight", cfg) == 256u &&
		      hf_expected_in_dim_for_canonical("output_hc_up.weight", cfg) == 32u &&
		      hf_expected_in_dim_for_canonical("blk.1.hc_attn_down.weight", cfg) == 256u &&
		      hf_expected_in_dim_for_canonical("blk.1.hc_ffn_up.weight", cfg) == 32u &&
		      hf_expected_in_dim_for_canonical("blk.1.hc_attn_inject.weight", cfg) == 256u &&
		      hf_expected_in_dim_for_canonical("blk.2.nextn.hc_head_down.weight", cfg) == 256u &&
		      hf_expected_in_dim_for_canonical("blk.2.nextn.hc_head_up.weight", cfg) == 32u &&
		      hf_expected_in_dim_for_canonical("blk.1.indexer.qk_proj.weight", cfg) == 64u &&
		      hf_expected_in_dim_for_canonical("blk.1.ple_key.weight", cfg) == 128u &&
		      hf_expected_in_dim_for_canonical("blk.1.ple_value.weight", cfg) == 128u,
		      "hf_expected_in_dim_for_canonical mismatch for Qwen4 names");

		/* Canonical tensor-name mapping & zero-centered norm rules for Qwen4Exp */
		const std::pair<const char *, const char *> kAliases[] = {
			{"hyper_connection_mixer.hc_norm.weight", "output_hc_norm.weight"},
			{"hyper_connection_mixer.input_mix_weight_down.weight", "output_hc_down.weight"},
			{"hyper_connection_mixer.input_mix_weight_up.weight", "output_hc_up.weight"},
			{"mtp.hyper_connection_mixer.hc_norm.weight", "blk.2.nextn.hc_head_norm.weight"},
			{"mtp.hyper_connection_mixer.input_mix_weight_down.weight", "blk.2.nextn.hc_head_down.weight"},
			{"mtp.hyper_connection_mixer.input_mix_weight_up.weight", "blk.2.nextn.hc_head_up.weight"},
			{"layers.1.attn_hyper_connection.hc_norm.weight", "blk.1.hc_attn_norm.weight"},
			{"layers.1.attn_hyper_connection.input_mix_weight_down.weight", "blk.1.hc_attn_down.weight"},
			{"layers.1.attn_hyper_connection.input_mix_weight_up.weight", "blk.1.hc_attn_up.weight"},
			{"layers.1.attn_hyper_connection.block_inject_weight.weight", "blk.1.hc_attn_inject.weight"},
			{"layers.1.mlp_hyper_connection.hc_norm.weight", "blk.1.hc_ffn_norm.weight"},
			{"layers.1.mlp_hyper_connection.input_mix_weight_down.weight", "blk.1.hc_ffn_down.weight"},
			{"layers.1.mlp_hyper_connection.input_mix_weight_up.weight", "blk.1.hc_ffn_up.weight"},
			{"layers.1.mlp_hyper_connection.block_inject_weight.weight", "blk.1.hc_ffn_inject.weight"},
			{"layers.1.self_attn.indexer.index_qk_proj.weight", "blk.1.indexer.qk_proj.weight"},
			{"layers.1.self_attn.indexer.q_layernorm.weight", "blk.1.indexer.q_norm.weight"},
			{"layers.1.self_attn.indexer.k_layernorm.weight", "blk.1.indexer.k_norm.weight"},
			{"layers.1.ple.key_proj.weight", "blk.1.ple_key.weight"},
			{"layers.1.ple.value_proj.weight", "blk.1.ple_value.weight"},
			{"layers.1.ple.conv1d.weight", "blk.1.ple_conv1d.weight"},
			{"layers.1.ple.norm_key.weight", "blk.1.ple_norm_key.weight"},
			{"layers.1.ple.norm_query.weight", "blk.1.ple_norm_query.weight"},
			{"layers.1.ple.norm_conv.weight", "blk.1.ple_norm_conv.weight"},
			{"layers.1.ple.ple_embedding.layer_multipliers", "blk.1.ple_layer_multipliers"},
			{"layers.1.ple.ple_embedding.ngram_heads_offsets", "blk.1.ple_head_offsets"},
			{"layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", "blk.1.ple_head_vocab_sizes"},
			{"layers.1.ple.ple_embedding.ngram_embedding.shard_7.weight", "per_layer_token_embd.shard.7.weight"},
		};
		for (const auto &kv : kAliases) {
			std::string canon;
			CHECK(hf_map_to_canonical(kv.first, cfg, canon) && canon == kv.second,
			      "Qwen4Exp hf_map_to_canonical mismatch");
		}
		{
			std::string canon, ekind;
			int32_t eidx = -1;
			uint32_t elayer = 0u;
			CHECK(hf_map_to_canonical("mtp.mlp.experts.3.gate_up", cfg, canon, &eidx, &ekind, &elayer) &&
			      canon == "blk.2.ffn_gate_up_exps.weight" && eidx == 3 && ekind == "gate_up" && elayer == 2u,
			      "MTP gate_up expert mapping mismatch");
			CHECK(hf_map_to_canonical("mtp.mlp.experts.3.down", cfg, canon, &eidx, &ekind, &elayer) &&
			      canon == "blk.2.ffn_down_exps.weight" && eidx == 3 && ekind == "down" && elayer == 2u,
			      "MTP down expert mapping mismatch");
		}

		const char *const kZeroNorms[] = {
			"output_hc_norm.weight", "blk.1.hc_attn_norm.weight", "blk.1.hc_ffn_norm.weight",
			"blk.2.nextn.hc_head_norm.weight", "blk.1.ple_norm_key.weight",
			"blk.1.ple_norm_query.weight", "blk.1.ple_norm_conv.weight",
			"blk.1.indexer.q_norm.weight", "blk.1.indexer.k_norm.weight",
			"blk.1.attn_q_norm.weight", "blk.1.attn_k_norm.weight",
		};
		for (const char *nm : kZeroNorms)
			CHECK(hf_is_zero_centered_norm(ArchKind::Qwen4Exp, nm), "expected Qwen4Exp zero-centered norm");
		CHECK(!hf_is_zero_centered_norm(ArchKind::Qwen4Exp, "blk.0.ssm_norm.weight"),
		      "linear_attn.norm (ssm_norm) must remain unit-centered");
		CHECK(!hf_is_zero_centered_norm(ArchKind::Qwen3, "blk.1.hc_attn_norm.weight"),
		      "non-Qwen4Exp norm must not be zero-centered");
	}

	/* 2. Real FitqStore Qwen4Exp container: I64 table_const, 3D ple_conv1d, 4 packedrow PLE shards,
	 *    fused Packed indexer.index_qk_proj.weight, sharded gather parity + CPU E2E parity */
	const uint32_t V = 64u, D = 64u, NH = 4u, NKV = 2u, HD = 16u;
	const uint32_t HC = 2u, HC_LR = 16u, HC_DIM = D * HC;
	const uint32_t IDX_NH = 2u, IDX_HD = 32u, IDX_Q_OUT = IDX_NH * IDX_HD;
	const uint32_t PLE_NH = 4u, PLE_HD = 32u;
	const uint32_t PLE_IN = PLE_NH * PLE_HD, PLE_CK = 4u;
	const uint32_t SHARD_ROWS[4] = {17u, 15u, 19u, 13u}; /* uneven shard sizes, total = 64 rows */
	const uint32_t NE = 4u, DFF_E = 64u, DFF_S = 64u;
	TempDir td("qwen4_hf_fitq");
	std::mt19937 rng(707071u);

	const std::string cfg_str = R"({
		"model_type": "qwen4_moe",
		"image_token_id": 3,
		"text_config": {
			"model_type": "qwen4_moe_text",
			"vocab_size": 64,
			"num_hidden_layers": 1,
			"hidden_size": 64,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"head_dim": 16,
			"rms_norm_eps": 1e-6,
			"rope_theta": 10000.0,
			"tie_word_embeddings": false,
			"hc_count": 2,
			"hc_lowrank": 16,
			"num_experts": 4,
			"num_experts_per_tok": 2,
			"moe_intermediate_size": 64,
			"shared_expert_intermediate_size": 64,
			"layer_types": ["full_attention"],
			"indexer_n_heads": 2,
			"indexer_head_dim": 32,
			"indexer_budget": 16,
			"indexer_compress_ratio": 2,
			"ple_layer_ids": [1],
			"ngram_size": 3,
			"heads_per_ngram": 2,
			"ple_embed_dim": 128,
			"ple_conv_kernel_size": 4,
			"eos_token_id": 2
		}
	})";

	auto rand_vec = [&](size_t n, float s) {
		std::vector<float> v(n);
		for (float &x : v) x = (static_cast<float>(rng() & 1023u) - 512.0f) * s;
		return v;
	};

	FitqBuilder fb;
	fb.config_json_str = cfg_str;
	fb.sidecar_files["config.json"] = cfg_str;
	fb.add_packedrow("model.embed_tokens.weight", "embedding", "t4", V, D, rng, 0.02f);
	fb.add_signs("s_head", D, 64u, rng);
	fb.add_plain8("lm_head.weight", "head", V, D, 64u, 1u, "s_head", rng, 0.005f);

	/* Final mHC head (zero-centered norm = 0.0 -> 1.0 after +1) */
	fb.add_exact_f32("model.hyper_connection_mixer.hc_norm.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	fb.add_exact_f32("model.hyper_connection_mixer.input_mix_weight_down.weight", "mhc", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0005f));
	fb.add_exact_f32("model.hyper_connection_mixer.input_mix_weight_up.weight", "mhc", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0005f));

	const std::string lp = "model.layers.0.";
	/* Layer 0 mHC attn & ffn */
	fb.add_exact_f32(lp + "attn_hyper_connection.hc_norm.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	fb.add_exact_f32(lp + "attn_hyper_connection.input_mix_weight_down.weight", "mhc", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0005f));
	fb.add_exact_f32(lp + "attn_hyper_connection.input_mix_weight_up.weight", "mhc", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0005f));
	fb.add_exact_f32(lp + "attn_hyper_connection.block_inject_weight.weight", "mhc", {HC, HC_DIM}, rand_vec(HC * HC_DIM, 0.0005f));
	fb.add_exact_f32(lp + "mlp_hyper_connection.hc_norm.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	fb.add_exact_f32(lp + "mlp_hyper_connection.input_mix_weight_down.weight", "mhc", {HC_LR, HC_DIM}, rand_vec(HC_LR * HC_DIM, 0.0005f));
	fb.add_exact_f32(lp + "mlp_hyper_connection.input_mix_weight_up.weight", "mhc", {HC_DIM, HC_LR}, rand_vec(HC_DIM * HC_LR, 0.0005f));
	fb.add_exact_f32(lp + "mlp_hyper_connection.block_inject_weight.weight", "mhc", {HC, HC_DIM}, rand_vec(HC * HC_DIM, 0.0005f));

	/* Layer 0 PLE: I64 table_const metadata (ngram_size=3 multipliers, 4 heads) + 3D conv1d + 4 packedrow shards */
	const std::vector<int64_t> mults = {1315423911LL, 2654435761LL, 975312468LL};
	const std::vector<int64_t> offs  = {0LL, 16LL, 32LL, 48LL};
	const std::vector<int64_t> vocs  = {16LL, 16LL, 16LL, 16LL};
	fb.add_exact_i64(lp + "ple.ple_embedding.layer_multipliers", "table_const", {3u}, mults);
	fb.add_exact_i64(lp + "ple.ple_embedding.ngram_heads_offsets", "table_const", {4u}, offs);
	fb.add_exact_i64(lp + "ple.ple_embedding.ngram_heads_vocab_sizes", "table_const", {4u}, vocs);
	for (uint32_t s = 0u; s < 4u; s++) {
		fb.add_packedrow(lp + "ple.ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight",
				 "table", "t4", SHARD_ROWS[s], PLE_HD, rng, 0.04f);
	}
	fb.add_exact_f32(lp + "ple.key_proj.weight", "linear", {HC_DIM, PLE_IN}, rand_vec(HC_DIM * PLE_IN, 0.0005f));
	fb.add_exact_f32(lp + "ple.value_proj.weight", "linear", {D, PLE_IN}, rand_vec(D * PLE_IN, 0.0005f));
	fb.add_exact_f32(lp + "ple.norm_key.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	fb.add_exact_f32(lp + "ple.norm_query.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	fb.add_exact_f32(lp + "ple.norm_conv.weight", "norm", {HC_DIM}, std::vector<float>(HC_DIM, 0.0f));
	fb.add_exact_f32(lp + "ple.conv1d.weight", "conv", {HC_DIM, 1u, PLE_CK}, rand_vec(HC_DIM * PLE_CK, 0.0005f));

	/* Layer 0 FullAttention + QSA fused indexer.index_qk_proj.weight (Packed FITQ!) */
	fb.add_exact_f32(lp + "self_attn.q_norm.weight", "norm", {HD}, std::vector<float>(HD, 0.0f));
	fb.add_exact_f32(lp + "self_attn.k_norm.weight", "norm", {HD}, std::vector<float>(HD, 0.0f));
	fb.add_exact_f32(lp + "self_attn.indexer.q_layernorm.weight", "norm", {IDX_HD}, std::vector<float>(IDX_HD, 0.0f));
	fb.add_exact_f32(lp + "self_attn.indexer.k_layernorm.weight", "norm", {IDX_HD}, std::vector<float>(IDX_HD, 0.0f));
	fb.add_signs("s_attn", D, 64u, rng);
	fb.add_signs("s_o", NH * HD, 64u, rng);
	fb.add_packed(lp + "self_attn.q_proj.weight", "linear", "t4", 2u * NH * HD, D, 64u, 16u, "s_attn", rng, 0.02f);
	fb.add_packed(lp + "self_attn.k_proj.weight", "linear", "t4", NKV * HD, D, 64u, 16u, "s_attn", rng, 0.02f);
	fb.add_packed(lp + "self_attn.v_proj.weight", "linear", "t4", NKV * HD, D, 64u, 16u, "s_attn", rng, 0.02f);
	fb.add_packed(lp + "self_attn.o_proj.weight", "linear", "t4", D, NH * HD, 64u, 16u, "s_o", rng, 0.02f);
	/* Fused QSA qk_proj: [IDX_Q_OUT + IDX_HD, D] = [96, 64] with rot_out=32 (divides both 64 and 32!) */
	fb.add_packed(lp + "self_attn.indexer.index_qk_proj.weight", "linear", "t4",
		      IDX_Q_OUT + IDX_HD, D, 64u, 32u, "s_attn", rng, 0.02f);

	/* Layer 0 MoE + shared expert */
	fb.add_exact_f32(lp + "mlp.gate.weight", "router", {NE, D}, rand_vec(NE * D, 0.002f));
	fb.add_exact_f32(lp + "mlp.shared_expert_gate.weight", "router", {1u, D}, std::vector<float>(D, 0.05f));
	fb.add_signs("s_moe", D, 64u, rng);
	fb.add_signs("s_sh_dn", DFF_S, 64u, rng);
	fb.add_packed(lp + "mlp.shared_expert.gate_proj.weight", "shared", "t4", DFF_S, D, 64u, 16u, "s_moe", rng, 0.02f);
	fb.add_packed(lp + "mlp.shared_expert.up_proj.weight",   "shared", "t4", DFF_S, D, 64u, 16u, "s_moe", rng, 0.02f);
	fb.add_packed(lp + "mlp.shared_expert.down_proj.weight", "shared", "t4", D, DFF_S, 64u, 16u, "s_sh_dn", rng, 0.02f);
	for (uint32_t e = 0u; e < NE; e++) {
		const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
		const std::string ds = "s_dn_" + std::to_string(e);
		fb.add_signs(ds, DFF_E, 64u, rng);
		fb.add_packed(ep + "gate_up", "experts", (e == 0u ? "t3" : "t4"), 2u * DFF_E, D, 64u, 32u, "s_moe", rng, 0.02f);
		fb.add_packed(ep + "down",    "experts", "t4", D, DFF_E, 64u, 16u, ds, rng, 0.02f);
	}

	auto bytes = fb.build_bytes(&td.path);
	write_bytes(td.path / "model.fitq", bytes.data(), bytes.size());

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());

	ModelConfig cfg{};
	CHECK(store->parse_model_config(cfg, &err) == 0, err.c_str());
	CHECK(cfg.arch == ArchKind::Qwen4Exp, "loaded arch must be Qwen4Exp");
	CHECK(cfg.ple_layers.size() == 1u && cfg.ple_layers[0] == 0u, "ple_layers mismatch");
	CHECK(cfg.ple_layer_multipliers.size() == 3u &&
	      cfg.ple_layer_multipliers[0] == 1315423911ULL &&
	      cfg.ple_layer_multipliers[2] == 975312468ULL,
	      "I64 table_const layer_multipliers mismatch");
	CHECK(cfg.ple_head_offsets.size() == 4u && cfg.ple_head_offsets[2] == 32u,
	      "I64 table_const head_offsets mismatch");
	CHECK(cfg.ple_head_vocab_sizes.size() == 4u && cfg.ple_head_vocab_sizes[1] == 16u,
	      "I64 table_const head_vocab_sizes mismatch");

	/* Manifest resolution: 4 sharded PLE tables + fused QSA idx_qk */
	ModelWeightManifest mf;
	CHECK(resolve_model_weights(*store, cfg, WeightLoadPlan{0u, 1u, true, true, {}}, mf) == 0,
	      "resolve_model_weights failed for Qwen4Exp HF FITQ");
	CHECK(mf.has_ple_table && mf.ple_table_shards.size() == 4u,
	      "manifest must resolve 4 PLE shards");
	CHECK(mf.layers.size() == 1u && mf.layers[0].full_attn.qsa.present &&
	      mf.layers[0].full_attn.qsa.fused_qk && mf.layers[0].full_attn.qsa.idx_qk != nullptr,
	      "manifest must resolve fused QSA idx_qk");

	/* Sharded PLE gather bit-exact parity vs concatenated F32 table + negative error paths */
	{
		std::vector<WeightBundle> shards(4u);
		std::vector<uint64_t> srows(4u, 0u);
		std::vector<std::vector<std::vector<uint8_t>>> sscratch(4u);
		std::vector<float> concat_f32;
		for (size_t s = 0u; s < 4u; s++) {
			const TensorView *stv = mf.ple_table_shards[s];
			CHECK(store->materialize_bundle(*stv, sscratch[s], shards[s], &err) == 0, err.c_str());
			srows[s] = stv->dims[1];
			std::vector<float> sf;
			CHECK(load_weight_f32(stv, sf) == 0, "load_weight_f32 on PLE shard failed");
			concat_f32.insert(concat_f32.end(), sf.begin(), sf.end());
		}
		const std::vector<int32_t> hist = {5, 11, 2, 17, 23, 3, 29, 37};
		std::vector<float> got(hist.size() * PLE_IN, 0.0f);
		std::vector<float> ref(hist.size() * PLE_IN, 0.0f);
		CHECK(gather_ple_ngram_embeddings_sharded(cfg, hist, 0u, static_cast<uint32_t>(hist.size()),
							  0u, shards.data(), srows.data(), 4u, 1.25f, got.data()) == 0,
		      "gather_ple_ngram_embeddings_sharded failed");
		CHECK(gather_ple_ngram_embeddings(cfg, hist, 0u, static_cast<uint32_t>(hist.size()),
						  0u, GgmlType::F32,
						  reinterpret_cast<const uint8_t *>(concat_f32.data()),
						  64u, static_cast<size_t>(PLE_HD) * sizeof(float),
						  1.25f, ref.data()) == 0,
		      "contiguous F32 PLE gather failed");
		for (size_t i = 0u; i < got.size(); i++)
			CHECK(got[i] == ref[i], "sharded FITQ PLE gather mismatch vs contiguous reference");

		/* Negative checks for sharded gather */
		std::vector<float> tmp(PLE_IN, 0.0f);
		CHECK(gather_ple_ngram_embeddings_sharded(cfg, hist, 0u, 1u, 0u,
							  shards.data(), srows.data(), 0u, 1.0f, tmp.data()) == -EINVAL,
		      "0 shards must fail");
		CHECK(gather_ple_ngram_embeddings_sharded(cfg, hist, 0u, 1u, 0u,
							  nullptr, srows.data(), 4u, 1.0f, tmp.data()) == -EINVAL,
		      "null shards ptr must fail");
		{
			std::vector<WeightBundle> bad = shards;
			bad[2].materialized = false;
			CHECK(gather_ple_ngram_embeddings_sharded(cfg, hist, 0u, 1u, 0u,
								  bad.data(), srows.data(), 4u, 1.0f, tmp.data()) == -EINVAL,
			      "unmaterialized shard must fail");
		}
		{
			std::vector<uint64_t> bad_rows = {10u, 10u, 10u, 10u};
			CHECK(gather_ple_ngram_embeddings_sharded(cfg, hist, 0u, 1u, 0u,
								  shards.data(), bad_rows.data(), 4u, 1.0f, tmp.data()) == -EINVAL,
			      "insufficient total shard rows must fail");
		}
		{
			std::vector<uint64_t> ovf_rows = {UINT64_MAX - 1u, 4u};
			CHECK(gather_ple_ngram_embeddings_sharded(cfg, hist, 0u, 1u, 0u,
								  shards.data(), ovf_rows.data(), 2u, 1.0f, tmp.data()) == -EINVAL,
			      "overflowing shard row sum must fail");
		}
	}

	/* End-to-end CPU parity: FITQ Qwen4Exp (sharded PLE + fused QSA) vs F32MirrorStore */
	F32MirrorStore ref_st;
	CHECK(ref_st.build_from(*store, cfg) == 0, "F32MirrorStore Qwen4Exp build_from failed");

	auto cpu_fq  = create_cpu_backend();
	auto cpu_ref = create_cpu_backend();
	CHECK(cpu_fq->load_model(*store, cfg, 0u, 1u, true, true) == 0 &&
	      cpu_ref->load_model(ref_st, cfg, 0u, 1u, true, true) == 0, "Qwen4Exp CPU load_model");
	CHECK(cpu_fq->alloc_state(32u) == 0 && cpu_ref->alloc_state(32u) == 0, "Qwen4Exp CPU alloc_state");

	const int32_t prefill[4] = {1, 5, 11, 17};
	std::vector<float> l_fq(V, 0.0f), l_ref(V, 0.0f);
	CHECK(cpu_fq->set_ple_tokens(prefill, 0u, 4u) == 0 &&
	      cpu_fq->embed_tokens(prefill, 4u) == 0 &&
	      cpu_fq->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_fq->final_norm_and_lm_head(4u, true, l_fq.data()) == 0, "Qwen4Exp fq prefill");
	CHECK(cpu_ref->set_ple_tokens(prefill, 0u, 4u) == 0 &&
	      cpu_ref->embed_tokens(prefill, 4u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 0u, 4u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(4u, true, l_ref.data()) == 0, "Qwen4Exp ref prefill");

	float worst = 0.0f;
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(l_fq[i]) && std::isfinite(l_ref[i]), "non-finite Qwen4Exp prefill logit");
		worst = std::max(worst, std::fabs(l_fq[i] - l_ref[i]));
	}
	CHECK(worst < 1e-4f && argmax_f32(l_fq) == argmax_f32(l_ref), "Qwen4Exp FITQ CPU prefill mismatch");

	const int32_t dec = 9;
	CHECK(cpu_fq->set_ple_tokens(&dec, 4u, 1u) == 0 &&
	      cpu_fq->embed_tokens(&dec, 1u) == 0 &&
	      cpu_fq->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_fq->final_norm_and_lm_head(1u, true, l_fq.data()) == 0, "Qwen4Exp fq decode");
	CHECK(cpu_ref->set_ple_tokens(&dec, 4u, 1u) == 0 &&
	      cpu_ref->embed_tokens(&dec, 1u) == 0 &&
	      cpu_ref->run_layer_range(0u, 1u, 4u, 1u) == 0 &&
	      cpu_ref->final_norm_and_lm_head(1u, true, l_ref.data()) == 0, "Qwen4Exp ref decode");
	for (uint32_t i = 0u; i < V; i++) {
		CHECK(std::isfinite(l_fq[i]) && std::isfinite(l_ref[i]), "non-finite Qwen4Exp decode logit");
		worst = std::max(worst, std::fabs(l_fq[i] - l_ref[i]));
	}
	CHECK(worst < 1e-4f && argmax_f32(l_fq) == argmax_f32(l_ref), "Qwen4Exp FITQ CPU decode mismatch");

	std::printf("[PASS] fitq_qwen4_hf_loader_and_sharded_ple_qsa (I64 table_const + 4 PLE shards + fused QSA, worst=%.3e)\n",
		    worst);

	/* 3. Negative FitqStore table_const & manifest sharded-PLE refusals */
	{
		/* Duplicate/out-of-range/negative table_const rejected by FitqStore */
		{
			FitqBuilder bad_fb = fb;
			bad_fb.add_exact_i64("model.layers.5.ple.ple_embedding.layer_multipliers",
					     "table_const", {3u}, mults);
			TempDir td_bad("qwen4_bad_tc_layer");
			auto bb = bad_fb.build_bytes(&td_bad.path);
			write_bytes(td_bad.path / "model.fitq", bb.data(), bb.size());
			std::unique_ptr<ModelStore> bs;
			CHECK(open_model_store(td_bad.path.string(), bs, &err) == -EINVAL,
			      "out-of-range table_const layer must be rejected");
		}
		{
			FitqBuilder bad_fb = fb;
			bad_fb.add_exact_i64(lp + "ple.ple_embedding.layer_multipliers",
					     "table_const", {3u}, {-1LL, 2LL, 3LL});
			TempDir td_bad("qwen4_bad_tc_neg");
			auto bb = bad_fb.build_bytes(&td_bad.path);
			write_bytes(td_bad.path / "model.fitq", bb.data(), bb.size());
			std::unique_ptr<ModelStore> bs;
			CHECK(open_model_store(td_bad.path.string(), bs, &err) == -EINVAL,
			      "negative I64 table_const multiplier must be rejected");
		}
		{
			FitqBuilder bad_fb = fb;
			bad_fb.add_exact_i64(lp + "ple.ple_embedding.ngram_heads_vocab_sizes",
					     "table_const", {4u}, {16LL, 0LL, 16LL, 16LL});
			TempDir td_bad("qwen4_bad_tc_vsz0");
			auto bb = bad_fb.build_bytes(&td_bad.path);
			write_bytes(td_bad.path / "model.fitq", bb.data(), bb.size());
			std::unique_ptr<ModelStore> bs;
			CHECK(open_model_store(td_bad.path.string(), bs, &err) == -EINVAL,
			      "zero PLE head vocab_size must be rejected");
		}
		/* Duplicate-layer table_const (via distinct raw keys mapping to same blk.0) rejected */
		{
			FitqBuilder bad_fb = fb;
			bad_fb.add_exact_i64("layers.0.ple.ple_embedding.layer_multipliers",
					     "table_const", {3u}, mults);
			TempDir td_bad("qwen4_bad_tc_dup");
			auto bb = bad_fb.build_bytes(&td_bad.path);
			write_bytes(td_bad.path / "model.fitq", bb.data(), bb.size());
			std::unique_ptr<ModelStore> bs;
			CHECK(open_model_store(td_bad.path.string(), bs, &err) == -EINVAL,
			      "duplicate PLE layer table_const must be rejected");
		}
		/* Multi-layer (2 PLE layers) table_const sorted concatenation & inconsistent-length refusal */
		{
			const std::string cfg2_str = R"({
				"model_type": "qwen4_moe_text",
				"vocab_size": 64, "num_hidden_layers": 2, "hidden_size": 64,
				"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
				"hc_count": 2, "hc_lowrank": 16,
				"ple_layer_ids": [1, 2], "ngram_size": 3, "heads_per_ngram": 2,
				"ple_embed_dim": 128, "ple_conv_kernel_size": 4,
				"eos_token_id": [2, 3]
			})";
			FitqBuilder fb2;
			fb2.config_json_str = cfg2_str;
			fb2.sidecar_files["config.json"] = cfg2_str;
			fb2.add_packedrow("model.embed_tokens.weight", "embedding", "t4", V, D, rng, 0.02f);
			fb2.add_exact_f32("model.layers.0.ple.key_proj.weight", "linear", {HC_DIM, PLE_IN}, rand_vec(HC_DIM * PLE_IN, 0.001f));
			fb2.add_exact_f32("model.layers.1.ple.key_proj.weight", "linear", {HC_DIM, PLE_IN}, rand_vec(HC_DIM * PLE_IN, 0.001f));
			fb2.add_exact_i64("model.layers.1.ple.ple_embedding.layer_multipliers", "table_const", {3u}, {21LL, 22LL, 23LL});
			fb2.add_exact_i64("model.layers.0.ple.ple_embedding.layer_multipliers", "table_const", {3u}, {11LL, 12LL, 13LL});
			fb2.add_exact_i64("model.layers.1.ple.ple_embedding.ngram_heads_offsets", "table_const", {4u}, {64LL, 80LL, 96LL, 112LL});
			fb2.add_exact_i64("model.layers.0.ple.ple_embedding.ngram_heads_offsets", "table_const", {4u}, {0LL, 16LL, 32LL, 48LL});
			fb2.add_exact_i64("model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", "table_const", {4u}, {16LL, 16LL, 16LL, 16LL});
			fb2.add_exact_i64("model.layers.0.ple.ple_embedding.ngram_heads_vocab_sizes", "table_const", {4u}, {16LL, 16LL, 16LL, 16LL});
			TempDir td2("qwen4_tc_2layer");
			auto b2 = fb2.build_bytes(&td2.path);
			write_bytes(td2.path / "model.fitq", b2.data(), b2.size());
			std::unique_ptr<ModelStore> s2;
			CHECK(open_model_store(td2.path.string(), s2, &err) == 0, err.c_str());
			ModelConfig c2{};
			CHECK(s2->parse_model_config(c2, &err) == 0, err.c_str());
			CHECK(c2.ple_layers.size() == 2u && c2.ple_layers[0] == 0u && c2.ple_layers[1] == 1u &&
			      c2.ple_layer_multipliers.size() == 6u &&
			      c2.ple_layer_multipliers[0] == 11ULL && c2.ple_layer_multipliers[3] == 21ULL &&
			      c2.ple_head_offsets.size() == 8u &&
			      c2.ple_head_offsets[0] == 0u && c2.ple_head_offsets[4] == 64u &&
			      c2.ple_eos_token_id == 2,
			      "multi-layer table_const sorted concatenation mismatch");

			/* Inconsistent per-layer length rejected */
			fb2.add_exact_i64("model.layers.1.ple.ple_embedding.layer_multipliers", "table_const", {2u}, {21LL, 22LL});
			TempDir td2_bad("qwen4_tc_2layer_badlen");
			auto b2b = fb2.build_bytes(&td2_bad.path);
			write_bytes(td2_bad.path / "model.fitq", b2b.data(), b2b.size());
			std::unique_ptr<ModelStore> s2b;
			CHECK(open_model_store(td2_bad.path.string(), s2b, &err) == -EINVAL,
			      "inconsistent per-layer table_const length must be rejected");
		}
		/* Manifest rejects ple_head_offsets + ple_head_vocab_sizes > total_ple_rows */
		{
			ModelConfig oob_cfg = cfg;
			oob_cfg.ple_head_offsets[3] = 56u;
			oob_cfg.ple_head_vocab_sizes[3] = 16u; /* 56 + 16 = 72 > 64 total shard rows */
			ModelWeightManifest bad_mf;
			CHECK(resolve_model_weights(*store, oob_cfg, WeightLoadPlan{0u, 1u, true, true, {}}, bad_mf) == -EINVAL,
			      "manifest must reject PLE head offset+vocab exceeding total_ple_rows");
		}
		/* Manifest rejects mixed single + sharded PLE table and leading-zero shard names */
		{
			class OverlayStore final : public ModelStore {
			public:
				const ModelStore &base;
				TensorView extra;
				OverlayStore(const ModelStore &b, TensorView e) : base(b), extra(std::move(e)) {}
				bool is_open() const override { return true; }
				size_t file_size() const override { return base.file_size(); }
				size_t shard_count() const override { return base.shard_count(); }
				const TensorView *find_tensor(const std::string &n) const override
				{
					return (n == extra.name) ? &extra : base.find_tensor(n);
				}
				void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn) const override
				{
					base.for_each_tensor(fn);
					fn(extra.name, extra);
				}
				int parse_model_config(ModelConfig &o, std::string *e) const override { return base.parse_model_config(o, e); }
				int load_tokenizer(Tokenizer &t, std::string *e) const override { return base.load_tokenizer(t, e); }
				int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &s,
						       const uint8_t **p, size_t *nb, std::string *e) const override
				{
					return base.materialize_tensor(tv, s, p, nb, e);
				}
				int materialize_bundle(const TensorView &tv, std::vector<std::vector<uint8_t>> &ps,
						       WeightBundle &o, std::string *e) const override
				{
					return base.materialize_bundle(tv, ps, o, e);
				}
			};
			TensorView single_tv = *mf.ple_table_shards[0];
			single_tv.name = "per_layer_token_embd.weight";
			OverlayStore mixed_st(*store, single_tv);
			ModelWeightManifest bad_mf;
			CHECK(resolve_model_weights(mixed_st, cfg, WeightLoadPlan{0u, 1u, true, true, {}}, bad_mf) == -EINVAL,
			      "manifest must reject ambiguous single + sharded PLE checkpoint");

			TensorView lz_tv = *mf.ple_table_shards[0];
			lz_tv.name = "per_layer_token_embd.shard.00.weight";
			OverlayStore lz_st(*store, lz_tv);
			CHECK(resolve_model_weights(lz_st, cfg, WeightLoadPlan{0u, 1u, true, true, {}}, bad_mf) == -EINVAL,
			      "manifest must reject leading-zero PLE shard name");
		}
	}
}

} /* namespace */

int main()
{
	test_fitq_normative_19_vectors();
	test_fitq_rotation_and_cpu_ops();
	test_fitq_store_conformance_and_refusals();
	run_dense_qwen3_e2e(false);
	run_dense_qwen3_e2e(true);
	test_fitq_cpu_e2e_qwen35_moe_mixed_experts_parity();
	test_fitq_ple_ngram_gather_and_manifest();
	test_fitq_qwen4_hf_loader_and_sharded_ple_qsa();
	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_fitq: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("test_engine_fitq: ALL TESTS PASSED\n");
	return 0;
}
