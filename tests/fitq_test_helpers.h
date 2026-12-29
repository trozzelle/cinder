/*
 * Cinder: tests/fitq_test_helpers.h
 *
 * Shared FITQ v1.0 test helpers, deterministic builders, and filesystem
 * fixtures reused across CPU (test_engine_fitq.cpp) and Metal
 * (test_engine_fitq_metal.mm) parity/conformance suites.
 */
#ifndef CINDER_TESTS_FITQ_TEST_HELPERS_H
#define CINDER_TESTS_FITQ_TEST_HELPERS_H

#include "quant/ggml_dequant.h"
#include "base/json.h"
#include "quant/quant_fitq.h"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace cinder::fitq_test {

struct TempDir {
	std::filesystem::path path;
	explicit TempDir(const std::string &tag, const std::string &prefix = "cinder_fitq_test_")
	{
		path = std::filesystem::temp_directory_path() /
		       (prefix + tag + "_" + std::to_string(getpid()));
		std::error_code ec;
		std::filesystem::remove_all(path, ec);
		ec.clear();
		if (!std::filesystem::create_directories(path, ec) && ec) {
			std::fprintf(stderr, "TempDir: failed creating %s: %s\n",
				     path.c_str(), ec.message().c_str());
			std::abort();
		}
	}
	TempDir(const TempDir &)            = delete;
	TempDir &operator=(const TempDir &) = delete;
	~TempDir()
	{
		std::error_code ec;
		std::filesystem::remove_all(path, ec);
	}
};

inline uint32_t f32_bits(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, sizeof(u));
	return u;
}

inline uint16_t f32_to_f16_bits(float f)
{
	return f32_to_f16(f);
}

inline void fill_random_signs(std::vector<uint8_t> &dst, uint32_t n, std::mt19937 &rng)
{
	const size_t nw = (static_cast<size_t>(n) + 31u) / 32u;
	dst.assign(nw * 4u, 0u);
	for (size_t i = 0u; i < nw; i++) {
		uint32_t w = rng();
		if (i + 1u == nw && (n & 31u) != 0u)
			w &= (1u << (n & 31u)) - 1u;
		std::memcpy(dst.data() + i * 4u, &w, 4u);
	}
}

inline void clear_packedrow_tail_pad(const FitqCodeSpec &sp, uint32_t d, uint8_t *row_ptr, uint32_t S)
{
	const uint32_t rem = d & 255u;
	if (rem == 0u)
		return;
	const uint32_t full_w  = (d / 256u) * sp.W;
	const uint32_t n_steps = rem / 4u;
	if (sp.f_bits != 0u) {
		const uint32_t B_c  = n_steps * sp.kS_c;
		const uint32_t W_c  = (B_c + 31u) / 32u;
		const uint32_t cpad = 32u * W_c - B_c;
		if (cpad > 0u && full_w + W_c <= S) {
			uint8_t *p = row_ptr + static_cast<size_t>(full_w + W_c - 1u) * 4u;
			uint32_t v = read_u32_le(p) & ~((1u << cpad) - 1u);
			std::memcpy(p, &v, 4u);
		}
	} else {
		const uint32_t B   = n_steps * sp.kS;
		const uint32_t nw  = (B + 31u) / 32u;
		const uint32_t pad = 32u * nw - B;
		if (pad > 0u && full_w + nw <= S) {
			uint8_t *p = row_ptr + static_cast<size_t>(full_w + nw - 1u) * 4u;
			uint32_t v = read_u32_le(p) & ~((1u << pad) - 1u);
			std::memcpy(p, &v, 4u);
		}
	}
}

inline std::string sha256_hex(const uint8_t *data, size_t len)
{
	unsigned char digest[CC_SHA256_DIGEST_LENGTH];
	CC_SHA256_CTX ctx;
	CC_SHA256_Init(&ctx);
	size_t off = 0u;
	while (off < len) {
		const CC_LONG chunk = static_cast<CC_LONG>(std::min<size_t>(len - off, 0x40000000u));
		CC_SHA256_Update(&ctx, data + off, chunk);
		off += chunk;
	}
	CC_SHA256_Final(digest, &ctx);
	static constexpr char kHex[] = "0123456789abcdef";
	std::string out(64u, '0');
	for (size_t i = 0u; i < CC_SHA256_DIGEST_LENGTH; i++) {
		out[2u * i]     = kHex[digest[i] >> 4];
		out[2u * i + 1] = kHex[digest[i] & 0xFu];
	}
	return out;
}

inline void write_bytes(const std::filesystem::path &p, const void *data, size_t n)
{
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(n));
}

inline void write_bytes(const std::filesystem::path &p, const std::vector<uint8_t> &b)
{
	write_bytes(p, b.data(), b.size());
}

inline void write_text(const std::filesystem::path &p, const std::string &s)
{
	write_bytes(p, s.data(), s.size());
}

inline uint32_t argmax_f32(const std::vector<float> &v)
{
	uint32_t best = 0u;
	for (uint32_t i = 1u; i < v.size(); i++) {
		if (v[i] > v[best])
			best = i;
	}
	return best;
}

struct FitqRecSpec {
	std::string                                 kind;
	std::string                                 role;
	std::vector<uint64_t>                       shape;
	std::map<std::string, std::vector<uint8_t>> parts;
	std::map<std::string, JsonValue>            extra;
};

struct FitqBuilder {
	std::map<std::string, FitqRecSpec> records;
	std::string                        layers_pfx  = "model.layers.";
	std::string                        experts_pfx = "mlp.experts";
	std::string                        embed_name  = "model.embed_tokens.weight";
	std::string                        head_name   = "lm_head.weight";
	std::string                        config_json_str; /* optional; embedded in meta.model.config */
	std::map<std::string, std::string> sidecar_files;   /* filename -> content */
	bool                               include_source_files = true;

	static std::string canonical_json(const JsonValue &v)
	{
		switch (v.type()) {
		case JsonValue::Type::Null: return "null";
		case JsonValue::Type::Bool: return v.as_bool() ? "true" : "false";
		case JsonValue::Type::Int:  return std::to_string(v.as_int());
		case JsonValue::Type::Number: {
			char buf[64];
			std::snprintf(buf, sizeof(buf), "%.17g", v.as_double());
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
		std::vector<uint8_t> bits;
		fill_random_signs(bits, n, rng);
		FitqRecSpec r{};
		r.kind           = "signs";
		r.role           = "signs";
		r.shape          = {n};
		r.parts["bits"]  = std::move(bits);
		r.extra["n"]     = JsonValue(static_cast<int64_t>(n));
		r.extra["block"] = JsonValue(static_cast<int64_t>(block));
		records[name]    = std::move(r);
	}

	void add_exact_f32(const std::string &name, const std::string &role,
			   const std::vector<uint64_t> &shape, const std::vector<float> &vals)
	{
		std::vector<uint8_t> bytes(vals.size() * 4u);
		std::memcpy(bytes.data(), vals.data(), bytes.size());
		FitqRecSpec r{};
		r.kind           = "exact";
		r.role           = role;
		r.shape          = shape;
		r.parts["data"]  = std::move(bytes);
		r.extra["dtype"] = JsonValue("F32");
		records[name]    = std::move(r);
	}

	void add_exact_i64(const std::string &name, const std::string &role,
			   const std::vector<uint64_t> &shape, const std::vector<int64_t> &vals)
	{
		std::vector<uint8_t> bytes(vals.size() * 8u);
		std::memcpy(bytes.data(), vals.data(), bytes.size());
		FitqRecSpec r{};
		r.kind           = "exact";
		r.role           = role;
		r.shape          = shape;
		r.parts["data"]  = std::move(bytes);
		r.extra["dtype"] = JsonValue("I64");
		records[name]    = std::move(r);
	}

	void add_int8row(const std::string &name, const std::string &role,
			 uint32_t R, uint32_t d, std::mt19937 &rng, float scale_base = 0.01f)
	{
		std::vector<uint8_t> u8(static_cast<size_t>(R) * d);
		std::vector<uint8_t> sc(static_cast<size_t>(R) * 2u);
		for (uint8_t &b : u8) b = static_cast<uint8_t>(rng() & 0xFFu);
		for (uint32_t r = 0u; r < R; r++) {
			const uint16_t h = f32_to_f16_bits(scale_base * (0.8f + 0.03f * (r % 9u)));
			std::memcpy(sc.data() + static_cast<size_t>(r) * 2u, &h, 2u);
		}
		FitqRecSpec r{};
		r.kind           = "int8row";
		r.role           = role;
		r.shape          = {R, d};
		r.parts["scale"] = std::move(sc);
		r.parts["u8"]    = std::move(u8);
		records[name]    = std::move(r);
	}

	void add_packedrow(const std::string &name, const std::string &role,
			   const char *code_name, uint32_t R, uint32_t d,
			   std::mt19937 &rng, float scale_base = 0.02f, float unit_f = 0.05f)
	{
		const FitqCodeSpec *sp = fitq_code_spec_by_name(code_name);
		const uint32_t      S  = fitq_packedrow_row_words(*sp, d);
		std::vector<uint8_t> st(static_cast<size_t>(R) * S * 4u, 0u);
		std::vector<uint8_t> sc(static_cast<size_t>(R) * 2u);
		for (uint32_t r = 0u; r < R; r++) {
			const uint16_t h = f32_to_f16_bits(scale_base * (0.8f + 0.02f * (r % 11u)));
			std::memcpy(sc.data() + static_cast<size_t>(r) * 2u, &h, 2u);
			for (uint32_t w = 0u; w < S; w++) {
				const uint32_t v = rng();
				std::memcpy(st.data() + (static_cast<size_t>(r) * S + w) * 4u, &v, 4u);
			}
			clear_packedrow_tail_pad(*sp, d, st.data() + static_cast<size_t>(r) * S * 4u, S);
		}
		FitqRecSpec r{};
		r.kind             = "packedrow";
		r.role             = role;
		r.shape            = {R, d};
		r.parts["scale"]   = std::move(sc);
		r.parts["streams"] = std::move(st);
		r.extra["code"]    = JsonValue(code_name);
		r.extra["effort"]  = JsonValue("1x");
		r.extra["unit"]    = JsonValue(static_cast<double>(unit_f));
		r.extra["centre"]  = JsonValue(static_cast<double>(sp->centre256) / 256.0);
		r.extra["L"]       = JsonValue(static_cast<int64_t>(sp->L));
		r.extra["kS"]      = JsonValue(static_cast<int64_t>(sp->kS));
		r.extra["V"]       = JsonValue(static_cast<int64_t>(4));
		records[name]      = std::move(r);
	}

	void add_plain8(const std::string &name, const std::string &role,
			uint32_t N, uint32_t K, uint32_t rot_in, uint32_t rot_out,
			const std::string &sign_in_name, std::mt19937 &rng, float scale_base = 0.005f)
	{
		std::vector<uint8_t> u8(static_cast<size_t>(N) * K);
		std::vector<uint8_t> sr(static_cast<size_t>(N) * 2u);
		for (uint8_t &b : u8) b = static_cast<uint8_t>(rng() & 0xFFu);
		for (uint32_t r = 0u; r < N; r++) {
			const uint16_t h = f32_to_f16_bits(scale_base * (0.8f + 0.02f * (r % 9u)));
			std::memcpy(sr.data() + static_cast<size_t>(r) * 2u, &h, 2u);
		}
		FitqRecSpec r{};
		r.kind           = "plain8";
		r.role           = role;
		r.shape          = {N, K};
		r.parts["s_row"] = std::move(sr);
		r.parts["u8"]    = std::move(u8);
		if (rot_out > 1u) {
			std::vector<uint8_t> os;
			fill_random_signs(os, N, rng);
			r.parts["out_signs"] = std::move(os);
		}
		r.extra["rot_in"]  = JsonValue(static_cast<int64_t>(rot_in));
		r.extra["rot_out"] = JsonValue(static_cast<int64_t>(rot_out));
		r.extra["sign_in"] = (rot_in > 1u) ? JsonValue(sign_in_name) : JsonValue(nullptr);
		records[name]      = std::move(r);
	}

	void add_packed(const std::string &name, const std::string &role,
			const char *code_name, uint32_t N, uint32_t K,
			uint32_t rot_in, uint32_t rot_out,
			const std::string &sign_in_name, std::mt19937 &rng,
			float scale_base = 0.02f, float unit_f = 0.0625f)
	{
		const FitqCodeSpec *sp      = fitq_code_spec_by_name(code_name);
		const size_t        n_tiles = static_cast<size_t>(N / 16u) * (K / 16u);
		std::vector<uint8_t> st(n_tiles * sp->W * 4u);
		for (size_t i = 0u; i < st.size(); i += 4u) {
			const uint32_t w = rng();
			std::memcpy(st.data() + i, &w, 4u);
		}
		std::vector<uint8_t> sr(static_cast<size_t>(N) * 2u);
		for (uint32_t r = 0u; r < N; r++) {
			const uint16_t h = f32_to_f16_bits(scale_base * (0.8f + 0.02f * (r % 13u)));
			std::memcpy(sr.data() + static_cast<size_t>(r) * 2u, &h, 2u);
		}
		FitqRecSpec r{};
		r.kind             = "packed";
		r.role             = role;
		r.shape            = {N, K};
		r.parts["s_row"]   = std::move(sr);
		r.parts["streams"] = std::move(st);
		if (rot_out > 1u) {
			std::vector<uint8_t> os;
			fill_random_signs(os, N, rng);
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
		records[name]      = std::move(r);
	}

	std::vector<uint8_t> build_bytes(const std::filesystem::path *write_sidecars_dir = nullptr,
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
			rj["parts"]        = std::move(pj);
			tensors[rkv.first] = std::move(rj);
			tsha[rkv.first]    = JsonValue(sha256_hex(concat.data(), concat.size()));
		}

		JsonValue names = JsonValue::make_object();
		names["embedding"] = JsonValue(embed_name);
		names["experts"]   = JsonValue(experts_pfx);
		names["head"]      = JsonValue(head_name);
		names["layers"]    = JsonValue(layers_pfx);

		JsonValue meta = JsonValue::make_object();
		meta["names"]         = std::move(names);
		meta["partial"]       = JsonValue(nullptr);
		meta["snapshot"]      = JsonValue("1.0");
		meta["tensor_sha256"] = tsha;

		if (!config_json_str.empty()) {
			JsonValue parsed_cfg;
			if (json_parse(config_json_str, parsed_cfg) == 0) {
				JsonValue m = JsonValue::make_object();
				m["config"]   = std::move(parsed_cfg);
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

		const std::string T    = canonical_json(tsha);
		const std::string R    = canonical_json(tensors);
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

	std::vector<uint8_t> build_bytes(const std::filesystem::path &write_sidecars_dir) const
	{
		return build_bytes(&write_sidecars_dir);
	}
};

} /* namespace cinder::fitq_test */

#endif /* CINDER_TESTS_FITQ_TEST_HELPERS_H */
