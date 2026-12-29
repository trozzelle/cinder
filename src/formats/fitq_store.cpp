/*
 * Cinder: engine/fitq_store.cpp
 *
 * Isolated mmap-backed FITQ v1.0 (.fitq) binary container ModelStore.
 * Strictly follows FORMAT.md v1.0 (§2-§8, §11.1) and ADR 0002 (no cross-includes
 * of gguf.h, safetensors_hf.h, or *_safetensors.h; composes engine/hf_config.{h,cpp}).
 */

#include "formats/fitq_store.h"
#include "quant/ggml_dequant.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "base/log.h"
#include "quant/quant_format.h"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <map>
#include <set>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder {
namespace {

constexpr uint64_t kMaxFitqHeaderBytes = 128ull * 1024ull * 1024ull;
constexpr uint64_t kU32Max             = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool starts_with(std::string_view s, std::string_view pre)
{
	return s.size() >= pre.size() && s.substr(0u, pre.size()) == pre;
}

bool ends_with(std::string_view s, std::string_view suf)
{
	return s.size() >= suf.size() && s.substr(s.size() - suf.size()) == suf;
}

bool mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

bool is_pow2_u64(uint64_t v)
{
	return v != 0u && (v & (v - 1u)) == 0u;
}

uint32_t log2_pow2_u32(uint32_t v)
{
	uint32_t k = 0u;
	while ((1u << k) < v)
		k++;
	return k;
}

bool is_hex64_lower(std::string_view s)
{
	if (s.size() != 64u)
		return false;
	for (char c : s) {
		if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
			return false;
	}
	return true;
}

bool is_valid_source_filename(std::string_view s)
{
	if (s.empty() || s == "." || s == ".." || ends_with(s, ".fitq"))
		return false;
	for (char c : s) {
		const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
				(c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
		if (!ok)
			return false;
	}
	return true;
}

void sha256_update_large(CC_SHA256_CTX &ctx, const uint8_t *data, size_t nbytes)
{
	constexpr size_t kChunk = 1ull << 30; /* 1 GiB (< UINT32_MAX for CC_LONG) */
	size_t off = 0u;
	while (off < nbytes) {
		const size_t n = std::min(kChunk, nbytes - off);
		CC_SHA256_Update(&ctx, data + off, static_cast<CC_LONG>(n));
		off += n;
	}
}

std::string sha256_hex_finish(CC_SHA256_CTX &ctx)
{
	unsigned char digest[CC_SHA256_DIGEST_LENGTH];
	CC_SHA256_Final(digest, &ctx);
	static constexpr char kHex[] = "0123456789abcdef";
	std::string out(64u, '0');
	for (size_t i = 0u; i < CC_SHA256_DIGEST_LENGTH; i++) {
		out[2u * i + 0u] = kHex[digest[i] >> 4];
		out[2u * i + 1u] = kHex[digest[i] & 0xFu];
	}
	return out;
}

std::string sha256_hex_bytes(const uint8_t *data, size_t nbytes)
{
	CC_SHA256_CTX ctx;
	CC_SHA256_Init(&ctx);
	sha256_update_large(ctx, data, nbytes);
	return sha256_hex_finish(ctx);
}

/* UTF-8 byte order matches Unicode code-point order on valid UTF-8 strings. */
bool utf8_valid(std::string_view s)
{
	size_t i = 0u;
	while (i < s.size()) {
		const uint8_t b = static_cast<uint8_t>(s[i]);
		if (b < 0x80u) {
			i++;
		} else if ((b & 0xE0u) == 0xC0u) {
			if (i + 1u >= s.size()) return false;
			const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
			if ((b1 & 0xC0u) != 0x80u) return false;
			const uint32_t cp = ((b & 0x1Fu) << 6) | (b1 & 0x3Fu);
			if (cp < 0x80u) return false;
			i += 2u;
		} else if ((b & 0xF0u) == 0xE0u) {
			if (i + 2u >= s.size()) return false;
			const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
			const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
			if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
			const uint32_t cp = ((b & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
			if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
			i += 3u;
		} else if ((b & 0xF8u) == 0xF0u) {
			if (i + 3u >= s.size()) return false;
			const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
			const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
			const uint8_t b3 = static_cast<uint8_t>(s[i + 3u]);
			if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u)
				return false;
			const uint32_t cp = ((b & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
					    ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
			if (cp < 0x10000u || cp > 0x10FFFFu) return false;
			i += 4u;
		} else {
			return false;
		}
	}
	return true;
}

/* -------------------------------------------------------------------------- */
/* Minimal JSON byte-span scanner for stored weights_sha256 (§4.2.1)          */
/* -------------------------------------------------------------------------- */

void skip_json_ws(std::string_view s, size_t &p)
{
	while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n'))
		p++;
}

bool skip_json_string(std::string_view s, size_t &p)
{
	if (p >= s.size() || s[p] != '"')
		return false;
	p++;
	while (p < s.size()) {
		if (s[p] == '\\') {
			p += 2u;
			if (p > s.size())
				return false;
			continue;
		}
		if (s[p] == '"') {
			p++;
			return true;
		}
		p++;
	}
	return false;
}

bool skip_json_value(std::string_view s, size_t &p, uint32_t depth = 0u)
{
	if (depth > 128u)
		return false;
	skip_json_ws(s, p);
	if (p >= s.size())
		return false;
	const char c = s[p];
	if (c == '"')
		return skip_json_string(s, p);
	if (c == '{') {
		p++;
		skip_json_ws(s, p);
		if (p < s.size() && s[p] == '}') {
			p++;
			return true;
		}
		for (;;) {
			skip_json_ws(s, p);
			if (!skip_json_string(s, p))
				return false;
			skip_json_ws(s, p);
			if (p >= s.size() || s[p] != ':')
				return false;
			p++;
			if (!skip_json_value(s, p, depth + 1u))
				return false;
			skip_json_ws(s, p);
			if (p >= s.size())
				return false;
			if (s[p] == '}') {
				p++;
				return true;
			}
			if (s[p] != ',')
				return false;
			p++;
		}
	}
	if (c == '[') {
		p++;
		skip_json_ws(s, p);
		if (p < s.size() && s[p] == ']') {
			p++;
			return true;
		}
		for (;;) {
			if (!skip_json_value(s, p, depth + 1u))
				return false;
			skip_json_ws(s, p);
			if (p >= s.size())
				return false;
			if (s[p] == ']') {
				p++;
				return true;
			}
			if (s[p] != ',')
				return false;
			p++;
		}
	}
	while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
	       s[p] != ' ' && s[p] != '\t' && s[p] != '\r' && s[p] != '\n') {
		p++;
	}
	return true;
}

/* Locate raw stored JSON substring of member `target_key` inside object `obj_sv`. */
bool find_json_member_span(std::string_view obj_sv,
			   std::string_view target_key,
			   std::string_view &out_val)
{
	size_t p = 0u;
	skip_json_ws(obj_sv, p);
	if (p >= obj_sv.size() || obj_sv[p] != '{')
		return false;
	p++;
	skip_json_ws(obj_sv, p);
	if (p < obj_sv.size() && obj_sv[p] == '}')
		return false;

	for (;;) {
		skip_json_ws(obj_sv, p);
		const size_t ks = p;
		if (!skip_json_string(obj_sv, p))
			return false;
		const std::string_view raw_key = obj_sv.substr(ks, p - ks);
		JsonValue parsed_key;
		if (json_parse(raw_key, parsed_key) != 0 || !parsed_key.is_string())
			return false;

		skip_json_ws(obj_sv, p);
		if (p >= obj_sv.size() || obj_sv[p] != ':')
			return false;
		p++;
		skip_json_ws(obj_sv, p);
		const size_t vs = p;
		if (!skip_json_value(obj_sv, p))
			return false;
		const size_t ve = p;

		if (parsed_key.as_string() == target_key) {
			out_val = obj_sv.substr(vs, ve - vs);
			return true;
		}
		skip_json_ws(obj_sv, p);
		if (p >= obj_sv.size() || obj_sv[p] == '}')
			return false;
		if (obj_sv[p] != ',')
			return false;
		p++;
	}
}

/* -------------------------------------------------------------------------- */
/* FITQ exact dtype table & scalar helpers                                    */
/* -------------------------------------------------------------------------- */

bool exact_dtype_info(std::string_view name, size_t &item_bytes, PlaneDtype &pd)
{
	pd = PlaneDtype::Unknown;
	if (name == "BOOL")         { item_bytes = 1u; pd = PlaneDtype::U8;     return true; }
	if (name == "U8")           { item_bytes = 1u; pd = PlaneDtype::U8;     return true; }
	if (name == "I8")           { item_bytes = 1u; pd = PlaneDtype::Unknown;return true; }
	if (name == "U16")          { item_bytes = 2u; pd = PlaneDtype::Unknown;return true; }
	if (name == "I16")          { item_bytes = 2u; pd = PlaneDtype::I16;    return true; }
	if (name == "U32")          { item_bytes = 4u; pd = PlaneDtype::U32;    return true; }
	if (name == "I32")          { item_bytes = 4u; pd = PlaneDtype::I32;    return true; }
	if (name == "U64")          { item_bytes = 8u; pd = PlaneDtype::Unknown;return true; }
	if (name == "I64")          { item_bytes = 8u; pd = PlaneDtype::Unknown;return true; }
	if (name == "F16")          { item_bytes = 2u; pd = PlaneDtype::F16;    return true; }
	if (name == "BF16")         { item_bytes = 2u; pd = PlaneDtype::BF16;   return true; }
	if (name == "F32")          { item_bytes = 4u; pd = PlaneDtype::F32;    return true; }
	if (name == "F64")          { item_bytes = 8u; pd = PlaneDtype::Unknown;return true; }
	if (name == "F8_E4M3")      { item_bytes = 1u; pd = PlaneDtype::F8E4M3; return true; }
	if (name == "F8_E5M2")      { item_bytes = 1u; pd = PlaneDtype::Unknown;return true; }
	return false;
}

float read_float_elem(const uint8_t *p, PlaneDtype dt, size_t idx)
{
	if (dt == PlaneDtype::F32) {
		float v = 0.0f;
		std::memcpy(&v, p + idx * 4u, 4u);
		return v;
	}
	if (dt == PlaneDtype::F16)
		return f16_to_f32(read_u16_le(p + idx * 2u));
	if (dt == PlaneDtype::BF16)
		return bf16_to_f32(read_u16_le(p + idx * 2u));
	return 0.0f;
}

bool check_unused_sign_bits_zero(const uint8_t *data, uint64_t n)
{
	const uint64_t rem = n & 31u;
	if (rem == 0u)
		return true;
	const uint64_t last_word_idx = n >> 5;
	const uint32_t last_word = read_u32_le(data + last_word_idx * 4u);
	const uint32_t valid_mask = (1u << rem) - 1u;
	return (last_word & ~valid_mask) == 0u;
}

bool check_fp16_scales_finite_nonzero(const uint8_t *data, uint64_t n)
{
	for (uint64_t i = 0u; i < n; i++) {
		const float v = f16_to_f32(read_u16_le(data + i * 2u));
		if (!std::isfinite(v) || v == 0.0f)
			return false;
	}
	return true;
}

bool check_record_allowed_keys(const JsonValue::Object &obj, const std::set<std::string_view> &allowed)
{
	for (const auto &kv : obj) {
		if (allowed.find(kv.first) == allowed.end())
			return false;
	}
	return true;
}

struct PartSlice {
	const uint8_t *data   = nullptr;
	uint64_t       off    = 0u;
	uint64_t       nbytes = 0u;
};

struct SignRecord {
	uint32_t       n      = 0u;
	uint32_t       block  = 0u;
	const uint8_t *data   = nullptr;
	size_t         nbytes = 0u;
};

struct ExpertBucketKey {
	uint32_t    layer = 0u;
	std::string kind; /* "gate_up" or "down" */
	bool operator<(const ExpertBucketKey &o) const
	{
		if (layer != o.layer) return layer < o.layer;
		return kind < o.kind;
	}
};

struct MetaNames {
	std::string layers;
	std::string experts;
	std::string embedding;
	std::string head;
};

/* Parse a strict non-negative integer from a JSON value (rejects floats). */
bool get_strict_u64(const JsonValue *v, uint64_t &out)
{
	if (!v || !v->is_int())
		return false;
	const int64_t x = v->as_int(-1);
	if (x < 0)
		return false;
	out = static_cast<uint64_t>(x);
	return true;
}

/* Parse a strict JSON real (not an integer) per FORMAT.md §3.2 / §11.1. */
bool get_strict_real(const JsonValue *v, double &out)
{
	if (!v || v->type() != JsonValue::Type::Number)
		return false;
	out = v->as_double(0.0);
	return std::isfinite(out);
}

/* Map a FITQ record name to a Cinder canonical tensor name using meta.names. */
bool map_fitq_record_name(const std::string &name,
			  const MetaNames &names,
			  const ModelConfig &cfg,
			  std::string &out_canon,
			  int32_t &out_exp_idx,
			  std::string &out_exp_kind,
			  uint32_t &out_exp_layer)
{
	out_exp_idx   = -1;
	out_exp_kind.clear();
	out_exp_layer = 0u;

	if (name == names.embedding) {
		out_canon = "token_embd.weight";
		return true;
	}
	if (name == names.head) {
		out_canon = "output.weight";
		return true;
	}

	if (starts_with(name, names.layers)) {
		const size_t pfx_len = names.layers.size();
		const size_t dot = name.find('.', pfx_len);
		if (dot != std::string::npos && dot > pfx_len) {
			uint64_t layer_u64 = 0u;
			bool ok = true;
			for (size_t i = pfx_len; i < dot; i++) {
				if (name[i] < '0' || name[i] > '9') { ok = false; break; }
				layer_u64 = layer_u64 * 10u + static_cast<uint64_t>(name[i] - '0');
				if (layer_u64 > kU32Max) { ok = false; break; }
			}
			if (ok) {
				const uint32_t layer = static_cast<uint32_t>(layer_u64);
				const std::string sub = name.substr(dot + 1u);
				const std::string exp_pfx = names.experts + ".";
				if (starts_with(sub, exp_pfx)) {
					const size_t es = exp_pfx.size();
					const size_t edot = sub.find('.', es);
					if (edot != std::string::npos && edot > es) {
						uint64_t eidx_u64 = 0u;
						bool eok = true;
						for (size_t i = es; i < edot; i++) {
							if (sub[i] < '0' || sub[i] > '9') { eok = false; break; }
							eidx_u64 = eidx_u64 * 10u + static_cast<uint64_t>(sub[i] - '0');
							if (eidx_u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
								eok = false;
								break;
							}
						}
						if (eok) {
							const std::string suffix = sub.substr(edot + 1u);
							if (suffix == "gate_up" || suffix == "down") {
								out_exp_idx   = static_cast<int32_t>(eidx_u64);
								out_exp_kind  = suffix;
								out_exp_layer = layer;
								out_canon = "blk." + std::to_string(layer) + ".ffn_" +
									    suffix + "_exps.weight";
								return true;
							}
						}
					}
				}
				const std::string normalized = "layers." + std::to_string(layer) + "." + sub;
				return hf_map_to_canonical(normalized, cfg, out_canon,
							   &out_exp_idx, &out_exp_kind, &out_exp_layer);
			}
		}
	}

	return hf_map_to_canonical(hf_strip_prefix(name), cfg, out_canon,
				   &out_exp_idx, &out_exp_kind, &out_exp_layer);
}

size_t align16(size_t n)
{
	return (n + 15u) & ~size_t{15u};
}

/* Read a regular sidecar file (symlinks followed, e.g. Hugging Face cache snapshots) with bounded size. */
int read_fitq_sidecar_file(const std::string &path,
			   uint64_t max_bytes,
			   bool &exists_out,
			   std::string &out,
			   std::string *err)
{
	exists_out = false;
	out.clear();
	const int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0) {
		const int e = errno;
		if (e == ENOENT)
			return 0;
		set_err(err, "failed to open FITQ sidecar file: " + path);
		return -e;
	}
	exists_out = true;
	struct stat st{};
	if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
		::close(fd);
		set_err(err, "FITQ sidecar is not a regular file: " + path);
		return -EINVAL;
	}
	if (static_cast<uint64_t>(st.st_size) > max_bytes) {
		::close(fd);
		set_err(err, "FITQ sidecar exceeds size limit: " + path);
		return -EINVAL;
	}
	const size_t total = static_cast<size_t>(st.st_size);
	out.assign(total, '\0');
	size_t off = 0u;
	while (off < total) {
		const ssize_t n = ::read(fd, out.data() + off, total - off);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			::close(fd);
			out.clear();
			set_err(err, "failed to read FITQ sidecar file: " + path);
			return -EIO;
		}
		if (n == 0)
			break;
		off += static_cast<size_t>(n);
	}
	::close(fd);
	out.resize(off);
	return 0;
}

} /* namespace */

FitqStore::~FitqStore()
{
	close();
}

void FitqStore::close()
{
	if (mapped_ && mapped_ != MAP_FAILED && file_size_ > 0u)
		munmap(mapped_, file_size_);
	if (fd_ >= 0)
		::close(fd_);
	fd_                = -1;
	mapped_            = nullptr;
	file_size_         = 0u;
	header_sig_data_   = nullptr;
	header_sig_nbytes_ = 0u;
	dir_path_.clear();
	cfg_ = ModelConfig{};
	config_json_ = JsonValue{};
	has_vision_  = false;
	has_source_files_ = false;
	payload_verified_ = false;
	source_files_.clear();
	recipes_.clear();
	recipe_index_.clear();
}

int FitqStore::verify_source_file_if_listed(const std::string &filename,
					    const std::string &bytes,
					    std::string *err) const
{
	auto it = source_files_.find(filename);
	if (it == source_files_.end())
		return 0;
	if (static_cast<uint64_t>(bytes.size()) != it->second.bytes) {
		set_err(err, "FITQ source_files byte length mismatch for '" + filename + "'");
		return -EINVAL;
	}
	const std::string got = sha256_hex_bytes(
		reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size());
	if (got != it->second.sha256) {
		set_err(err, "FITQ source_files sha256 mismatch for '" + filename + "'");
		return -EINVAL;
	}
	return 0;
}

std::vector<std::string> FitqStore::folder_candidates(const std::string &dir_path)
{
	std::vector<std::string> found;
	DIR *d = opendir(dir_path.c_str());
	if (!d)
		return found;
	struct dirent *ent = nullptr;
	while ((ent = readdir(d)) != nullptr) {
		const std::string name(ent->d_name);
		/* Dotfiles include AppleDouble `._x.fitq` resource forks written on exFAT/SMB volumes. */
		if (name.empty() || name[0] == '.' || !ends_with(name, ".fitq"))
			continue;
		std::string full = hf_join_path(dir_path, name);
		struct stat est{};
		if (stat(full.c_str(), &est) != 0 || !S_ISREG(est.st_mode))
			continue;
		const int fd = ::open(full.c_str(), O_RDONLY);
		if (fd < 0)
			continue;
		char magic[4] = {};
		const ssize_t n = ::read(fd, magic, sizeof(magic));
		::close(fd);
		if (n == 4 && std::memcmp(magic, "FITQ", 4) == 0)
			found.push_back(std::move(full));
	}
	closedir(d);
	return found;
}

struct FitqStore::OpenCtx {
	struct ParsedRecord {
		const JsonValue::Object           *obj = nullptr;
		std::string                        kind;
		std::string                        role;
		std::vector<uint64_t>              shape;
		std::map<std::string, PartSlice>   parts;
	};

	std::string                                                  file_path;
	bool                                                         verify_payload = true;
	JsonValue                                                    root;
	const JsonValue                                             *meta_v       = nullptr;
	const JsonValue                                             *tens_v       = nullptr;
	const JsonValue                                             *tsha_v       = nullptr;
	MetaNames                                                    names{};
	uint64_t                                                     payload_base = 0u;
	std::map<std::string, ParsedRecord>                          parsed_records;
	std::unordered_map<std::string, SignRecord>                  signs_map;
	std::map<ExpertBucketKey, std::map<uint32_t, FitqMatrixSrc>> expert_buckets;
	std::map<uint32_t, std::vector<uint64_t>>                    ple_mult_by_layer;
	std::map<uint32_t, std::vector<uint32_t>>                    ple_off_by_layer;
	std::map<uint32_t, std::vector<uint32_t>>                    ple_vsz_by_layer;
};

int FitqStore::open_and_map(const std::string &path, OpenCtx &ctx, std::string *err)
{
	struct stat st{};
	if (stat(path.c_str(), &st) != 0) {
		const int e = errno ? errno : ENOENT;
		set_err(err, "cannot stat FITQ path: " + path);
		return -e;
	}

	if (S_ISDIR(st.st_mode)) {
		dir_path_ = path;
		std::vector<std::string> found = folder_candidates(dir_path_);
		if (found.empty()) {
			set_err(err, "no .fitq file with FITQ magic found in directory: " + dir_path_);
			return -ENOENT;
		}
		if (found.size() > 1u) {
			set_err(err, "ambiguous FITQ folder (found " + std::to_string(found.size()) +
				     " .fitq files in " + dir_path_ + "; FORMAT.md §2 requires exactly one)");
			return -EINVAL;
		}
		ctx.file_path = std::move(found[0]);
	} else if (S_ISREG(st.st_mode)) {
		ctx.file_path = path;
		dir_path_     = hf_parent_dir(path);
	} else {
		set_err(err, "FITQ path is neither a regular file nor a directory: " + path);
		return -EINVAL;
	}

	fd_ = ::open(ctx.file_path.c_str(), O_RDONLY);
	if (fd_ < 0) {
		const int e = errno ? errno : EIO;
		set_err(err, "failed to open FITQ file: " + ctx.file_path);
		return -e;
	}
	struct stat fst{};
	if (fstat(fd_, &fst) != 0) {
		const int e = errno ? errno : EINVAL;
		set_err(err, "failed to stat FITQ file: " + ctx.file_path);
		return -e;
	}
	if (!S_ISREG(fst.st_mode) || fst.st_size < 64) {
		set_err(err, "truncated or invalid FITQ file (< 64 bytes): " + ctx.file_path);
		return -EINVAL;
	}
	file_size_ = static_cast<size_t>(fst.st_size);
	void *p = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
	if (p == MAP_FAILED) {
		const int e = errno ? errno : ENOMEM;
		set_err(err, "mmap failed for FITQ file: " + ctx.file_path);
		return -e;
	}
	mapped_ = static_cast<uint8_t *>(p);
	return 0;
}

int FitqStore::parse_and_verify_header(OpenCtx &ctx, std::string *err)
{
	/* ---- 1. Container prefix & header framing (§3.1) ---- */
	if (std::memcmp(mapped_, "FITQ", 4) != 0) {
		set_err(err, "invalid FITQ magic in " + ctx.file_path);
		return -EINVAL;
	}
	const uint32_t container_ver = read_u32_le(mapped_ + 4u);
	if (container_ver != 1u) {
		set_err(err, "unsupported FITQ container version " + std::to_string(container_ver));
		return -EINVAL;
	}
	uint64_t H = 0u;
	std::memcpy(&H, mapped_ + 8u, sizeof(H));
	if (H == 0u || H > kMaxFitqHeaderBytes || H > file_size_ - 16u || ((16u + H) & 63u) != 0u) {
		set_err(err, "invalid FITQ header length H=" + std::to_string(H));
		return -EINVAL;
	}
	ctx.payload_base = 16u + H;

	const std::string_view hdr_padded(reinterpret_cast<const char *>(mapped_ + 16u),
					  static_cast<size_t>(H));
	size_t json_len = hdr_padded.size();
	while (json_len > 0u && hdr_padded[json_len - 1u] == ' ')
		json_len--;
	const size_t pad_bytes = hdr_padded.size() - json_len;
	if (json_len < 2u || pad_bytes >= 64u ||
	    hdr_padded[0] != '{' || hdr_padded[json_len - 1u] != '}') {
		set_err(err, "invalid FITQ header padding or JSON framing");
		return -EINVAL;
	}
	const std::string_view json_sv = hdr_padded.substr(0u, json_len);
	if (!utf8_valid(json_sv)) {
		set_err(err, "FITQ header is not valid UTF-8");
		return -EINVAL;
	}

	JsonParseOptions popts{};
	popts.reject_duplicate_keys = true;
	if (json_parse(json_sv, ctx.root, err, popts) != 0 || !ctx.root.is_object()) {
		if (err && err->empty())
			set_err(err, "corrupt FITQ JSON header");
		return -EINVAL;
	}

	/* ---- 2. Top-level keys & meta integrity (§4.1, §4.2.1, §4.2.3, §11.1) ---- */
	const auto &root_obj = ctx.root.as_object();
	if (root_obj.size() != 4u ||
	    !ctx.root.find("format") || !ctx.root.find("meta") ||
	    !ctx.root.find("tensors") || !ctx.root.find("version")) {
		set_err(err, "FITQ header must have exactly keys {format, meta, tensors, version}");
		return -EINVAL;
	}
	const JsonValue *fmt_v  = ctx.root.find("format");
	const JsonValue *ver_v  = ctx.root.find("version");
	const JsonValue *meta_v = ctx.root.find("meta");
	const JsonValue *tens_v = ctx.root.find("tensors");
	if (!fmt_v->is_string() || fmt_v->as_string() != "FITQ" ||
	    !ver_v->is_int() || ver_v->as_int(-1) != 1 ||
	    !meta_v->is_object() || !tens_v->is_object() || tens_v->as_object().empty()) {
		set_err(err, "invalid FITQ format/version/meta/tensors top-level values");
		return -EINVAL;
	}
	ctx.meta_v = meta_v;
	ctx.tens_v = tens_v;

	/* 1.0 header form: no sizes or stats keys */
	if (meta_v->find("sizes") || meta_v->find("stats")) {
		set_err(err, "FITQ 1.0 header must not contain meta.sizes or meta.stats");
		return -EINVAL;
	}

	/* Partial files refused unless explicitly requested */
	if (const JsonValue *pv = meta_v->find("partial"); pv && !pv->is_null()) {
		set_err(err, "FITQ file has non-null meta.partial (incomplete test file)");
		return -EINVAL;
	}

	/* Required meta.names (§4.2.3) */
	const JsonValue *names_v = meta_v->find("names");
	if (!names_v || !names_v->is_object() || names_v->as_object().size() != 4u) {
		set_err(err, "missing or malformed meta.names in FITQ header");
		return -EINVAL;
	}
	const auto get_nonempty_str = [](const JsonValue *obj, const char *k, std::string &dst) -> bool {
		const JsonValue *v = obj->find(k);
		if (!v || !v->is_string() || v->as_string().empty())
			return false;
		dst = v->as_string();
		return true;
	};
	if (!get_nonempty_str(names_v, "embedding", ctx.names.embedding) ||
	    !get_nonempty_str(names_v, "experts", ctx.names.experts) ||
	    !get_nonempty_str(names_v, "head", ctx.names.head) ||
	    !get_nonempty_str(names_v, "layers", ctx.names.layers)) {
		set_err(err, "meta.names must contain 4 non-empty strings {embedding, experts, head, layers}");
		return -EINVAL;
	}

	/* Integrity keys: signature, tensor_sha256, weights_sha256 */
	const JsonValue *sig_v  = meta_v->find("signature");
	const JsonValue *tsha_v = meta_v->find("tensor_sha256");
	const JsonValue *wsha_v = meta_v->find("weights_sha256");
	if (!sig_v || !sig_v->is_string() || !is_hex64_lower(sig_v->as_string()) ||
	    !wsha_v || !wsha_v->is_string() || !is_hex64_lower(wsha_v->as_string()) ||
	    !tsha_v || !tsha_v->is_object()) {
		set_err(err, "missing or malformed FITQ integrity keys (signature/weights_sha256/tensor_sha256)");
		return -EINVAL;
	}
	ctx.tsha_v = tsha_v;

	/* Verify meta.signature (§3.2, §4.2.1) by streaming 3 zero-copy chunks over json_sv */
	std::string_view meta_span;
	if (!find_json_member_span(json_sv, "meta", meta_span)) {
		set_err(err, "failed to locate meta span in FITQ header");
		return -EINVAL;
	}
	{
		std::string_view sig_span;
		if (!find_json_member_span(meta_span, "signature", sig_span) ||
		    sig_span.size() != 66u || sig_span.front() != '"' || sig_span.back() != '"' ||
		    sig_span.substr(1u, 64u) != sig_v->as_string()) {
			set_err(err, "FITQ header missing canonical meta.signature \"<64hex>\"");
			return -EINVAL;
		}
		static constexpr uint8_t kZero64[64] = {
			'0','0','0','0','0','0','0','0','0','0','0','0','0','0','0','0',
			'0','0','0','0','0','0','0','0','0','0','0','0','0','0','0','0',
			'0','0','0','0','0','0','0','0','0','0','0','0','0','0','0','0',
			'0','0','0','0','0','0','0','0','0','0','0','0','0','0','0','0',
		};
		const size_t hex_off = static_cast<size_t>(sig_span.data() - json_sv.data()) + 1u;
		CC_SHA256_CTX sctx;
		CC_SHA256_Init(&sctx);
		const uint8_t *jbytes = reinterpret_cast<const uint8_t *>(json_sv.data());
		sha256_update_large(sctx, jbytes, hex_off);
		sha256_update_large(sctx, kZero64, sizeof(kZero64));
		sha256_update_large(sctx, jbytes + hex_off + 64u, json_sv.size() - (hex_off + 64u));
		if (sha256_hex_finish(sctx) != sig_v->as_string()) {
			set_err(err, "FITQ meta.signature sha256 mismatch");
			return -EINVAL;
		}
		header_sig_data_   = jbytes + hex_off;
		header_sig_nbytes_ = 64u;
	}

	/* Verify meta.weights_sha256 (§4.2.1) using verbatim stored header spans */
	{
		std::string_view tsha_span, tens_span;
		if (!find_json_member_span(meta_span, "tensor_sha256", tsha_span) ||
		    !find_json_member_span(json_sv, "tensors", tens_span)) {
			set_err(err, "failed to locate meta.tensor_sha256 / tensors spans in FITQ header");
			return -EINVAL;
		}
		CC_SHA256_CTX wctx;
		CC_SHA256_Init(&wctx);
		static constexpr std::string_view kPre = "{\"tensor_sha256\":";
		static constexpr std::string_view kMid = ",\"tensors\":";
		static constexpr std::string_view kSuf = "}";
		sha256_update_large(wctx, reinterpret_cast<const uint8_t *>(kPre.data()), kPre.size());
		sha256_update_large(wctx, reinterpret_cast<const uint8_t *>(tsha_span.data()), tsha_span.size());
		sha256_update_large(wctx, reinterpret_cast<const uint8_t *>(kMid.data()), kMid.size());
		sha256_update_large(wctx, reinterpret_cast<const uint8_t *>(tens_span.data()), tens_span.size());
		sha256_update_large(wctx, reinterpret_cast<const uint8_t *>(kSuf.data()), kSuf.size());
		if (sha256_hex_finish(wctx) != wsha_v->as_string()) {
			set_err(err, "FITQ meta.weights_sha256 mismatch");
			return -EINVAL;
		}
	}

	/* Parse optional meta.source_files (§4.2.1, §11.1) */
	has_source_files_ = false;
	if (const JsonValue *sf_v = meta_v->find("source_files")) {
		if (!sf_v->is_object()) {
			set_err(err, "meta.source_files must be a JSON object");
			return -EINVAL;
		}
		has_source_files_ = true;
		for (const auto &kv : sf_v->as_object()) {
			if (!is_valid_source_filename(kv.first) || !kv.second.is_object() ||
			    kv.second.as_object().size() != 2u) {
				set_err(err, "invalid meta.source_files entry '" + kv.first + "'");
				return -EINVAL;
			}
			uint64_t fbytes = 0u;
			const JsonValue *shv = kv.second.find("sha256");
			if (!get_strict_u64(kv.second.find("bytes"), fbytes) ||
			    !shv || !shv->is_string() || !is_hex64_lower(shv->as_string())) {
				set_err(err, "malformed bytes/sha256 in meta.source_files['" + kv.first + "']");
				return -EINVAL;
			}
			source_files_[kv.first] = SourceFileEntry{fbytes, shv->as_string()};
		}
	}
	return 0;
}

int FitqStore::verify_payload_parts(OpenCtx &ctx, std::string *err)
{
	/* ---- 3. Common record checks, payload layout & tensor_sha256 (§3.3, §4.3, §11.1) ----
	 * Metadata mode keeps framing/bounds checks but skips gap bytes and tensor_sha256 (payload reads). */
	const bool verify_payload = ctx.verify_payload;
	const auto &tens_obj = ctx.tens_v->as_object();
	const auto &tsha_obj = ctx.tsha_v->as_object();
	if (tens_obj.size() != tsha_obj.size()) {
		set_err(err, "meta.tensor_sha256 keys do not match tensors");
		return -EINVAL;
	}

	const uint64_t payload_size = static_cast<uint64_t>(file_size_) - ctx.payload_base;
	const uint8_t *payload_ptr  = mapped_ + ctx.payload_base;

	uint64_t cursor = 0u;
	bool first_part = true;
	for (const auto &tkv : tens_obj) {
		const std::string &tname = tkv.first;
		auto sha_it = tsha_obj.find(tname);
		if (sha_it == tsha_obj.end() || !sha_it->second.is_string() ||
		    !is_hex64_lower(sha_it->second.as_string())) {
			set_err(err, "missing or invalid meta.tensor_sha256 for '" + tname + "'");
			return -EINVAL;
		}
		if (!tkv.second.is_object()) {
			set_err(err, "tensor record '" + tname + "' is not an object");
			return -EINVAL;
		}
		const auto &robj = tkv.second.as_object();
		const JsonValue *kv_kind  = tkv.second.find("kind");
		const JsonValue *kv_role  = tkv.second.find("role");
		const JsonValue *kv_shape = tkv.second.find("shape");
		const JsonValue *kv_parts = tkv.second.find("parts");
		if (!kv_kind || !kv_kind->is_string() ||
		    !kv_role || !kv_role->is_string() ||
		    !kv_shape || !kv_shape->is_array() ||
		    !kv_parts || !kv_parts->is_object() || kv_parts->as_object().empty()) {
			set_err(err, "missing or invalid common keys on record '" + tname + "'");
			return -EINVAL;
		}
		if (const JsonValue *lv = tkv.second.find("layer")) {
			if (!lv->is_int()) {
				set_err(err, "non-integer 'layer' on record '" + tname + "'");
				return -EINVAL;
			}
		}

		OpenCtx::ParsedRecord pr{};
		pr.obj  = &robj;
		pr.kind = kv_kind->as_string();
		pr.role = kv_role->as_string();
		for (const JsonValue &dv : kv_shape->as_array()) {
			uint64_t dim = 0u;
			if (!get_strict_u64(&dv, dim)) {
				set_err(err, "invalid shape dimension on record '" + tname + "'");
				return -EINVAL;
			}
			pr.shape.push_back(dim);
		}

		CC_SHA256_CTX tctx;
		CC_SHA256_Init(&tctx);
		for (const auto &pkv : kv_parts->as_object()) {
			if (!pkv.second.is_array() || pkv.second.as_array().size() != 2u) {
				set_err(err, "malformed part '" + pkv.first + "' on record '" + tname + "'");
				return -EINVAL;
			}
			uint64_t off = 0u, len = 0u;
			if (!get_strict_u64(&pkv.second.as_array()[0], off) ||
			    !get_strict_u64(&pkv.second.as_array()[1], len) || len == 0u) {
				set_err(err, "invalid part offset/length on '" + tname + "." + pkv.first + "'");
				return -EINVAL;
			}
			const uint64_t expected_off = first_part ? 0u : ((cursor + 63u) & ~uint64_t{63u});
			if (off != expected_off || off > payload_size || len > payload_size - off) {
				set_err(err, "misaligned/out-of-order/out-of-bounds part '" +
					     tname + "." + pkv.first + "'");
				return -EINVAL;
			}
			if (verify_payload) {
				for (uint64_t g = cursor; g < off; g++) {
					if (payload_ptr[g] != 0u) {
						set_err(err, "non-zero gap byte before part '" +
							     tname + "." + pkv.first + "'");
						return -EINVAL;
					}
				}
			}
			const uint8_t *pdata = payload_ptr + off;
			if (verify_payload)
				sha256_update_large(tctx, pdata, static_cast<size_t>(len));
			pr.parts.emplace(pkv.first, PartSlice{pdata, off, len});
			cursor     = off + len;
			first_part = false;
		}
		if (verify_payload && sha256_hex_finish(tctx) != sha_it->second.as_string()) {
			set_err(err, "tensor_sha256 mismatch on record '" + tname + "'");
			return -EINVAL;
		}
		ctx.parsed_records.emplace(tname, std::move(pr));
	}
	if (cursor != payload_size) {
		set_err(err, "trailing bytes after last FITQ part");
		return -EINVAL;
	}
	return 0;
}

int FitqStore::load_model_config(OpenCtx &ctx, std::string *err)
{
	/* ---- 4. Parse ModelConfig from config.json (or embedded meta.model.config) ---- */
	std::string cfg_raw;
	bool cfg_exists = false;
	const std::string cfg_path = hf_join_path(dir_path_, "config.json");
	const auto cfg_sf = source_files_.find("config.json");
	const uint64_t cfg_cap = (cfg_sf != source_files_.end())
					 ? std::min<uint64_t>(cfg_sf->second.bytes, kMaxFitqHeaderBytes)
					 : kMaxFitqHeaderBytes;
	int rrc = read_fitq_sidecar_file(cfg_path, cfg_cap, cfg_exists, cfg_raw, err);
	if (rrc != 0)
		return rrc;
	if (cfg_exists) {
		if (has_source_files_ && cfg_sf == source_files_.end()) {
			set_err(err, "unlisted config.json present in FITQ folder with meta.source_files");
			return -EINVAL;
		}
		int rc = verify_source_file_if_listed("config.json", cfg_raw, err);
		if (rc != 0)
			return rc;
		JsonValue cfg_json;
		JsonParseOptions cfg_opts{};
		cfg_opts.allow_nonfinite = true;
		if (json_parse(cfg_raw, cfg_json, err, cfg_opts) != 0 || !cfg_json.is_object()) {
			if (err && err->empty())
				set_err(err, "invalid config.json in " + dir_path_);
			return -EINVAL;
		}
		config_json_ = cfg_json;
		return hf_parse_model_config_json(cfg_json, cfg_, err);
	}
	if (!has_source_files_) {
		const JsonValue *m_v  = ctx.meta_v->find("model");
		const JsonValue *mc_v = (m_v && m_v->is_object()) ? m_v->find("config") : nullptr;
		if (!mc_v || !mc_v->is_object()) {
			set_err(err, "missing config.json and meta.model.config in standalone FITQ file");
			return -ENOENT;
		}
		config_json_ = *mc_v;
		return hf_parse_model_config_json(*mc_v, cfg_, err);
	}
	set_err(err, "missing config.json in FITQ folder " + dir_path_);
	return -ENOENT;
}

int FitqStore::index_signs_records(OpenCtx &ctx, std::string *err)
{
	/* ---- 5. Index and validate all `signs` records (§5.5); bit contents only when verifying payload ---- */
	for (const auto &rkv : ctx.parsed_records) {
		const std::string &rname        = rkv.first;
		const OpenCtx::ParsedRecord &pr = rkv.second;
		if (pr.kind != "signs")
			continue;
		static const std::set<std::string_view> kSignsKeys = {
			"kind", "role", "shape", "parts", "n", "block", "layer",
		};
		if (!check_record_allowed_keys(*pr.obj, kSignsKeys)) {
			set_err(err, "unexpected key on signs record '" + rname + "'");
			return -EINVAL;
		}
		uint64_t n = 0u, block = 0u;
		auto n_it = pr.obj->find("n");
		auto b_it = pr.obj->find("block");
		if (n_it == pr.obj->end() || b_it == pr.obj->end() ||
		    !get_strict_u64(&n_it->second, n) || !get_strict_u64(&b_it->second, block) ||
		    n == 0u || n > kU32Max || !is_pow2_u64(block) || (n % block) != 0u ||
		    pr.shape.size() != 1u || pr.shape[0] != n) {
			set_err(err, "invalid signs metadata/shape on '" + rname + "'");
			return -EINVAL;
		}
		if (pr.parts.size() != 1u || pr.parts.count("bits") == 0u) {
			set_err(err, "signs record '" + rname + "' must have exactly part 'bits'");
			return -EINVAL;
		}
		const PartSlice &bits = pr.parts.at("bits");
		const uint64_t need_bytes = ((n + 31u) / 32u) * 4u;
		if (bits.nbytes != need_bytes ||
		    (ctx.verify_payload && !check_unused_sign_bits_zero(bits.data, n))) {
			set_err(err, "invalid signs bits size or non-zero unused bits on '" + rname + "'");
			return -EINVAL;
		}
		ctx.signs_map.emplace(rname, SignRecord{static_cast<uint32_t>(n),
							static_cast<uint32_t>(block),
							bits.data,
							static_cast<size_t>(bits.nbytes)});
	}
	return 0;
}

int FitqStore::parse_tensor_records(OpenCtx &ctx, std::string *err)
{
	/* ---- 6. Validate and map tensor records into canonical recipes ----
	 * Payload content checks (scales, sign/pad/BOOL bits) run only when verifying payload. */
	const bool vp = ctx.verify_payload;
	const auto &parsed_records    = ctx.parsed_records;
	const auto &signs_map         = ctx.signs_map;
	const auto &names             = ctx.names;
	auto       &expert_buckets    = ctx.expert_buckets;
	auto       &ple_mult_by_layer = ctx.ple_mult_by_layer;
	auto       &ple_off_by_layer  = ctx.ple_off_by_layer;
	auto       &ple_vsz_by_layer  = ctx.ple_vsz_by_layer;
	using ParsedRecord = OpenCtx::ParsedRecord;

	auto parse_rotation_fields = [&](const std::string &rname,
					 const ParsedRecord &pr,
					 uint64_t N,
					 uint64_t K,
					 uint32_t &rot_in_log2,
					 uint32_t &rot_out_log2,
					 const uint8_t *&si_ptr,
					 size_t &si_bytes,
					 const uint8_t *&so_ptr,
					 size_t &so_bytes) -> int {
		uint64_t ri = 0u, ro = 0u;
		auto ri_it = pr.obj->find("rot_in");
		auto ro_it = pr.obj->find("rot_out");
		auto si_it = pr.obj->find("sign_in");
		if (ri_it == pr.obj->end() || ro_it == pr.obj->end() || si_it == pr.obj->end() ||
		    !get_strict_u64(&ri_it->second, ri) || !get_strict_u64(&ro_it->second, ro)) {
			set_err(err, "missing or invalid rot_in/rot_out/sign_in on '" + rname + "'");
			return -EINVAL;
		}
		if (!is_pow2_u64(ri) || !is_pow2_u64(ro) || (K % ri) != 0u || (N % ro) != 0u) {
			set_err(err, "invalid rot_in/rot_out power-of-two divisibility on '" + rname + "'");
			return -EINVAL;
		}
		if (ri > (1u << kFitqMaxRotInLog2) || ro > (1u << kFitqMaxRotOutLog2)) {
			set_err(err, "rot_in/rot_out exceeds engine must-support limit on '" + rname + "'");
			return -ENOTSUP;
		}
		rot_in_log2  = log2_pow2_u32(static_cast<uint32_t>(ri));
		rot_out_log2 = log2_pow2_u32(static_cast<uint32_t>(ro));

		si_ptr   = nullptr;
		si_bytes = 0u;
		if (ri == 1u) {
			if (!si_it->second.is_null()) {
				set_err(err, "sign_in must be null when rot_in == 1 on '" + rname + "'");
				return -EINVAL;
			}
		} else {
			if (!si_it->second.is_string()) {
				set_err(err, "sign_in must name a signs record when rot_in > 1 on '" + rname + "'");
				return -EINVAL;
			}
			auto s_it = signs_map.find(si_it->second.as_string());
			if (s_it == signs_map.end() ||
			    s_it->second.n != K || s_it->second.block != ri) {
				set_err(err, "sign_in target missing or mismatched (n/block) on '" + rname + "'");
				return -EINVAL;
			}
			si_ptr   = s_it->second.data;
			si_bytes = s_it->second.nbytes;
		}

		so_ptr   = nullptr;
		so_bytes = 0u;
		auto so_it = pr.parts.find("out_signs");
		if (ro == 1u) {
			if (so_it != pr.parts.end()) {
				set_err(err, "out_signs part forbidden when rot_out == 1 on '" + rname + "'");
				return -EINVAL;
			}
		} else {
			const uint64_t need_so = ((N + 31u) / 32u) * 4u;
			if (so_it == pr.parts.end() || so_it->second.nbytes != need_so ||
			    (vp && !check_unused_sign_bits_zero(so_it->second.data, N))) {
				set_err(err, "missing or invalid out_signs part on '" + rname + "'");
				return -EINVAL;
			}
			so_ptr   = so_it->second.data;
			so_bytes = static_cast<size_t>(so_it->second.nbytes);
		}
		return 0;
	};

	auto parse_code_fields = [&](const std::string &rname,
				     const ParsedRecord &pr,
				     const FitqCodeSpec *&out_spec,
				     uint32_t &out_unit_bits) -> int {
		auto code_it   = pr.obj->find("code");
		auto effort_it = pr.obj->find("effort");
		auto unit_it   = pr.obj->find("unit");
		auto centre_it = pr.obj->find("centre");
		auto L_it      = pr.obj->find("L");
		auto kS_it     = pr.obj->find("kS");
		auto V_it      = pr.obj->find("V");
		if (code_it == pr.obj->end() || !code_it->second.is_string() ||
		    effort_it == pr.obj->end() || !effort_it->second.is_string() ||
		    unit_it == pr.obj->end() || centre_it == pr.obj->end() ||
		    L_it == pr.obj->end() || kS_it == pr.obj->end() || V_it == pr.obj->end()) {
			set_err(err, "missing code/effort/unit/centre/L/kS/V on '" + rname + "'");
			return -EINVAL;
		}
		out_spec = fitq_code_spec_by_name(code_it->second.as_string());
		if (!out_spec) {
			set_err(err, "unknown FITQ code '" + code_it->second.as_string() +
				     "' on needed record '" + rname + "'");
			return -ENOTSUP;
		}
		double unit_d = 0.0, centre_d = 0.0;
		uint64_t L_v = 0u, kS_v = 0u, V_v = 0u;
		if (!get_strict_real(&unit_it->second, unit_d) ||
		    !get_strict_real(&centre_it->second, centre_d) ||
		    !get_strict_u64(&L_it->second, L_v) ||
		    !get_strict_u64(&kS_it->second, kS_v) ||
		    !get_strict_u64(&V_it->second, V_v)) {
			set_err(err, "wrong JSON type for unit/centre/L/kS/V on '" + rname + "'");
			return -EINVAL;
		}
		const float unit_f = static_cast<float>(unit_d);
		if (!std::isfinite(unit_f) || unit_f <= 0.0f || static_cast<double>(unit_f) != unit_d) {
			set_err(err, "unit is not finite positive exact fp32 on '" + rname + "'");
			return -EINVAL;
		}
		const double expected_centre = static_cast<double>(out_spec->centre256) / 256.0;
		if (centre_d != expected_centre || L_v != out_spec->L || kS_v != out_spec->kS || V_v != 4u) {
			set_err(err, "redundant code constants (centre/L/kS/V) mismatch on '" + rname + "'");
			return -EINVAL;
		}
		std::memcpy(&out_unit_bits, &unit_f, sizeof(out_unit_bits));
		return 0;
	};

	auto build_dense_fitq_bundle = [](const FitqMatrixSrc &src, WeightBundle &wb) {
		const bool has_si = (src.rot_in_log2 > 0u);
		const bool has_so = (src.rot_out_log2 > 0u);
		wb = WeightBundle{};
		wb.format         = WeightFormat::Fitq;
		wb.ggml_type      = GgmlType::Unknown;
		wb.format_flags   = fitq_pack_flags(src.kind, src.code,
						    src.rot_in_log2, src.rot_out_log2,
						    has_si, has_so, false);
		wb.format_meta[0] = fitq_pack_meta0(src.unit_f32_bits, src.words_param);
		wb.format_meta[1] = 0u;
		wb.n_planes       = fitq_expected_n_planes(wb.format_flags);
		wb.materialized   = true;

		if (src.kind == FitqKind::Packed) {
			const FitqCodeSpec *sp = fitq_code_spec(src.code);
			wb.bits = sp ? (sp->bits_half / 2u) : 0u;
			wb.planes[0].data      = src.w_data;
			wb.planes[0].nbytes    = src.w_nbytes;
			wb.planes[0].dtype     = PlaneDtype::U32;
			wb.planes[0].layout    = PlaneLayout::Tiled2D;
			wb.planes[0].tile_r    = kFitqTileDim;
			wb.planes[0].tile_k    = kFitqTileDim;
			wb.planes[0].row_bytes = static_cast<uint32_t>(
				(static_cast<uint64_t>(src.K) / kFitqTileDim) *
				static_cast<uint64_t>(src.words_param) * 4u);
		} else if (src.kind == FitqKind::PackedRow) {
			const FitqCodeSpec *sp = fitq_code_spec(src.code);
			wb.bits = sp ? (sp->bits_half / 2u) : 0u;
			wb.planes[0].data      = src.w_data;
			wb.planes[0].nbytes    = src.w_nbytes;
			wb.planes[0].dtype     = PlaneDtype::U32;
			wb.planes[0].layout    = PlaneLayout::RowMajor;
			wb.planes[0].row_bytes = src.words_param * 4u;
		} else {
			wb.bits = 8u;
			wb.planes[0].data      = src.w_data;
			wb.planes[0].nbytes    = src.w_nbytes;
			wb.planes[0].dtype     = PlaneDtype::U8;
			wb.planes[0].layout    = PlaneLayout::RowMajor;
			wb.planes[0].row_bytes = src.K;
		}

		wb.planes[1].data      = src.s_row_data;
		wb.planes[1].nbytes    = src.s_row_nbytes;
		wb.planes[1].dtype     = PlaneDtype::F16;
		wb.planes[1].layout    = PlaneLayout::OutputVec;
		wb.planes[1].row_bytes = 2u;

		if (has_si) {
			const uint32_t idx = fitq_sign_in_plane(wb.format_flags);
			wb.planes[idx].data   = src.sign_in_data;
			wb.planes[idx].nbytes = src.sign_in_nbytes;
			wb.planes[idx].dtype  = PlaneDtype::U32;
			wb.planes[idx].layout = PlaneLayout::InputVec;
		}
		if (has_so) {
			const uint32_t idx = fitq_out_signs_plane(wb.format_flags);
			wb.planes[idx].data   = src.out_signs_data;
			wb.planes[idx].nbytes = src.out_signs_nbytes;
			wb.planes[idx].dtype     = PlaneDtype::U32;
			wb.planes[idx].layout    = PlaneLayout::Tiled2D;
			wb.planes[idx].tile_r    = 32u;
			wb.planes[idx].tile_k    = 1u;
			wb.planes[idx].row_bytes = 4u;
		}
	};

	auto register_fitq_matrix = [&](const std::string &rname,
					const std::string &canon,
					int32_t exp_idx,
					const std::string &exp_kind,
					uint32_t exp_layer,
					const FitqMatrixSrc &src) -> int {
		if (exp_idx >= 0) {
			auto &emap = expert_buckets[ExpertBucketKey{exp_layer, exp_kind}];
			if (!emap.emplace(static_cast<uint32_t>(exp_idx), src).second) {
				set_err(err, "duplicate FITQ expert record '" + rname + "'");
				return -EINVAL;
			}
			return 0;
		}
		if (recipe_index_.count(canon) != 0u) {
			set_err(err, "duplicate canonical tensor '" + canon + "'");
			return -EINVAL;
		}
		TensorRecipe rec{};
		rec.transform   = TransformKind::FitqDense;
		rec.fitq_dense  = src;
		rec.view.name   = canon;
		rec.view.format = WeightFormat::Fitq;
		rec.view.type   = GgmlType::Unknown;
		rec.view.ndims  = 2u;
		rec.view.dims[0]= src.K;
		rec.view.dims[1]= src.R;
		rec.view.data   = src.w_data;
		rec.view.nbytes = src.w_nbytes;
		build_dense_fitq_bundle(src, rec.view.bundle);
		recipe_index_[canon] = recipes_.size();
		recipes_.push_back(std::move(rec));
		return 0;
	};

	for (const auto &rkv : parsed_records) {
		const std::string &rname = rkv.first;
		if (rkv.second.kind == "signs")
			continue;

		std::string canon;
		int32_t     exp_idx   = -1;
		std::string exp_kind;
		uint32_t    exp_layer = 0u;
		const bool is_vision = rkv.second.role == "vision" || hf_is_vision_key(rname);
		const bool mapped = is_vision
			? hf_map_vision_tensor_name(rname, canon)
			: map_fitq_record_name(rname, names, cfg_, canon, exp_idx, exp_kind, exp_layer);
		if (!mapped) {
			if (!is_vision && rkv.second.kind != "packed" && rkv.second.kind != "plain8" &&
			    rkv.second.kind != "int8row" && rkv.second.kind != "packedrow" &&
			    rkv.second.kind != "exact") {
				CINDER_LOG_WARN("loader",
				                "skipping unneeded unknown record '%s' (kind '%s')",
				                rname.c_str(), rkv.second.kind.c_str());
			}
			continue;
		}
		if (is_vision && canon == "vision.patch_embed.weight")
			has_vision_ = true;

		/* Conv patch kernel [out, in, (t,) kh, kw] -> 2D [out, in_flat], and Gemma 4
		 * pos_embed [2, pos_size, D] -> 2D [2 * pos_size, D] (same row-major bytes). */
		ParsedRecord pr_flat;
		const bool flatten_patch =
			canon == "vision.patch_embed.weight" && rkv.second.shape.size() > 2u;
		const bool flatten_pos =
			canon == "vision.pos_embed.weight" && rkv.second.shape.size() == 3u;
		const bool flatten = flatten_patch || flatten_pos;
		if (flatten_patch) {
			pr_flat = rkv.second;
			uint64_t in_flat = 1u;
			for (size_t i = 1u; i < pr_flat.shape.size(); i++) {
				if (!mul_u64(in_flat, pr_flat.shape[i], in_flat)) {
					set_err(err, "patch_embed shape overflow on '" + rname + "'");
					return -EINVAL;
				}
			}
			pr_flat.shape = {rkv.second.shape[0], in_flat};
		} else if (flatten_pos) {
			pr_flat = rkv.second;
			uint64_t rows = 1u;
			if (!mul_u64(pr_flat.shape[0], pr_flat.shape[1], rows)) {
				set_err(err, "pos_embed shape overflow on '" + rname + "'");
				return -EINVAL;
			}
			pr_flat.shape = {rows, pr_flat.shape[2]};
		}
		const ParsedRecord &pr = flatten ? pr_flat : rkv.second;

		if (pr.kind == "packed") {
			static const std::set<std::string_view> kPackedKeys = {
				"kind", "role", "shape", "parts", "layer",
				"code", "effort", "unit", "centre", "L", "kS", "V",
				"rot_in", "rot_out", "sign_in",
			};
			if (!check_record_allowed_keys(*pr.obj, kPackedKeys)) {
				set_err(err, "unexpected key on packed record '" + rname + "'");
				return -EINVAL;
			}
			if (pr.shape.size() != 2u || pr.shape[0] == 0u || pr.shape[1] == 0u ||
			    (pr.shape[0] % 16u) != 0u || (pr.shape[1] % 16u) != 0u ||
			    pr.shape[0] > kU32Max || pr.shape[1] > kU32Max) {
				set_err(err, "invalid packed shape on '" + rname + "'");
				return -EINVAL;
			}
			const uint64_t N = pr.shape[0], K = pr.shape[1];
			const FitqCodeSpec *spec = nullptr;
			uint32_t unit_bits = 0u;
			int rc = parse_code_fields(rname, pr, spec, unit_bits);
			if (rc != 0)
				return rc;

			uint32_t ri_log2 = 0u, ro_log2 = 0u;
			const uint8_t *si_ptr = nullptr, *so_ptr = nullptr;
			size_t si_bytes = 0u, so_bytes = 0u;
			rc = parse_rotation_fields(rname, pr, N, K, ri_log2, ro_log2,
						   si_ptr, si_bytes, so_ptr, so_bytes);
			if (rc != 0)
				return rc;

			const size_t expected_parts = (ro_log2 > 0u) ? 3u : 2u;
			auto st_it = pr.parts.find("streams");
			auto sr_it = pr.parts.find("s_row");
			const uint64_t strip_bytes  = (K / 16u) * static_cast<uint64_t>(spec->W) * 4u;
			uint64_t need_streams = 0u;
			const uint64_t need_srow    = N * 2u;
			if (strip_bytes == 0u || strip_bytes > kU32Max ||
			    !mul_u64(N / 16u, strip_bytes, need_streams) ||
			    pr.parts.size() != expected_parts ||
			    st_it == pr.parts.end() || sr_it == pr.parts.end() ||
			    st_it->second.nbytes != need_streams ||
			    sr_it->second.nbytes != need_srow ||
			    (vp && !check_fp16_scales_finite_nonzero(sr_it->second.data, N))) {
				set_err(err, "invalid packed parts or s_row scales on '" + rname + "'");
				return -EINVAL;
			}

			FitqMatrixSrc src{};
			src.kind            = FitqKind::Packed;
			src.code            = spec->code;
			src.K               = static_cast<uint32_t>(K);
			src.R               = static_cast<uint32_t>(N);
			src.rot_in_log2     = ri_log2;
			src.rot_out_log2    = ro_log2;
			src.unit_f32_bits   = unit_bits;
			src.words_param     = spec->W;
			src.w_data          = st_it->second.data;
			src.w_nbytes        = static_cast<size_t>(st_it->second.nbytes);
			src.s_row_data      = sr_it->second.data;
			src.s_row_nbytes    = static_cast<size_t>(sr_it->second.nbytes);
			src.sign_in_data    = si_ptr;
			src.sign_in_nbytes  = si_bytes;
			src.out_signs_data  = so_ptr;
			src.out_signs_nbytes= so_bytes;

			rc = register_fitq_matrix(rname, canon, exp_idx, exp_kind, exp_layer, src);
			if (rc != 0)
				return rc;
		} else if (pr.kind == "plain8") {
			static const std::set<std::string_view> kPlain8Keys = {
				"kind", "role", "shape", "parts", "layer",
				"rot_in", "rot_out", "sign_in",
			};
			if (!check_record_allowed_keys(*pr.obj, kPlain8Keys)) {
				set_err(err, "unexpected key on plain8 record '" + rname + "'");
				return -EINVAL;
			}
			if (pr.shape.size() != 2u || pr.shape[0] == 0u || pr.shape[1] == 0u ||
			    (pr.shape[0] % 16u) != 0u || (pr.shape[1] % 16u) != 0u ||
			    pr.shape[0] > kU32Max || pr.shape[1] > kU32Max) {
				set_err(err, "invalid plain8 shape on '" + rname + "'");
				return -EINVAL;
			}
			const uint64_t N = pr.shape[0], K = pr.shape[1];
			uint32_t ri_log2 = 0u, ro_log2 = 0u;
			const uint8_t *si_ptr = nullptr, *so_ptr = nullptr;
			size_t si_bytes = 0u, so_bytes = 0u;
			int rc = parse_rotation_fields(rname, pr, N, K, ri_log2, ro_log2,
						       si_ptr, si_bytes, so_ptr, so_bytes);
			if (rc != 0)
				return rc;

			const size_t expected_parts = (ro_log2 > 0u) ? 3u : 2u;
			auto u8_it = pr.parts.find("u8");
			auto sr_it = pr.parts.find("s_row");
			uint64_t need_u8 = 0u;
			if (pr.parts.size() != expected_parts ||
			    u8_it == pr.parts.end() || sr_it == pr.parts.end() ||
			    !mul_u64(N, K, need_u8) ||
			    u8_it->second.nbytes != need_u8 ||
			    sr_it->second.nbytes != N * 2u ||
			    (vp && !check_fp16_scales_finite_nonzero(sr_it->second.data, N))) {
				set_err(err, "invalid plain8 parts or s_row scales on '" + rname + "'");
				return -EINVAL;
			}

			FitqMatrixSrc src{};
			src.kind            = FitqKind::Plain8;
			src.code            = FitqCode::None;
			src.K               = static_cast<uint32_t>(K);
			src.R               = static_cast<uint32_t>(N);
			src.rot_in_log2     = ri_log2;
			src.rot_out_log2    = ro_log2;
			src.unit_f32_bits   = 0x3F800000u;
			src.words_param     = 0u;
			src.w_data          = u8_it->second.data;
			src.w_nbytes        = static_cast<size_t>(u8_it->second.nbytes);
			src.s_row_data      = sr_it->second.data;
			src.s_row_nbytes    = static_cast<size_t>(sr_it->second.nbytes);
			src.sign_in_data    = si_ptr;
			src.sign_in_nbytes  = si_bytes;
			src.out_signs_data  = so_ptr;
			src.out_signs_nbytes= so_bytes;

			rc = register_fitq_matrix(rname, canon, exp_idx, exp_kind, exp_layer, src);
			if (rc != 0)
				return rc;
		} else if (pr.kind == "int8row") {
			static const std::set<std::string_view> kInt8RowKeys = {
				"kind", "role", "shape", "parts", "layer",
			};
			if (!check_record_allowed_keys(*pr.obj, kInt8RowKeys) || exp_idx >= 0) {
				set_err(err, "unexpected key or expert role on int8row record '" + rname + "'");
				return -EINVAL;
			}
			if (pr.shape.size() != 2u || pr.shape[0] == 0u || pr.shape[1] == 0u ||
			    pr.shape[0] > kU32Max || pr.shape[1] > kU32Max) {
				set_err(err, "invalid int8row shape on '" + rname + "'");
				return -EINVAL;
			}
			const uint64_t R = pr.shape[0], d = pr.shape[1];
			auto u8_it = pr.parts.find("u8");
			auto sc_it = pr.parts.find("scale");
			uint64_t need_u8 = 0u;
			if (pr.parts.size() != 2u || u8_it == pr.parts.end() || sc_it == pr.parts.end() ||
			    !mul_u64(R, d, need_u8) || u8_it->second.nbytes != need_u8 ||
			    sc_it->second.nbytes != R * 2u ||
			    (vp && !check_fp16_scales_finite_nonzero(sc_it->second.data, R))) {
				set_err(err, "invalid int8row parts or scales on '" + rname + "'");
				return -EINVAL;
			}
			FitqMatrixSrc src{};
			src.kind          = FitqKind::Int8Row;
			src.code          = FitqCode::None;
			src.K             = static_cast<uint32_t>(d);
			src.R             = static_cast<uint32_t>(R);
			src.unit_f32_bits = 0x3F800000u;
			src.w_data        = u8_it->second.data;
			src.w_nbytes      = static_cast<size_t>(u8_it->second.nbytes);
			src.s_row_data    = sc_it->second.data;
			src.s_row_nbytes  = static_cast<size_t>(sc_it->second.nbytes);
			int rc = register_fitq_matrix(rname, canon, -1, "", 0u, src);
			if (rc != 0)
				return rc;
		} else if (pr.kind == "packedrow") {
			static const std::set<std::string_view> kPackedRowKeys = {
				"kind", "role", "shape", "parts", "layer",
				"code", "effort", "unit", "centre", "L", "kS", "V",
			};
			if (!check_record_allowed_keys(*pr.obj, kPackedRowKeys) || exp_idx >= 0) {
				set_err(err, "unexpected key or expert role on packedrow record '" + rname + "'");
				return -EINVAL;
			}
			if (pr.shape.size() != 2u || pr.shape[0] == 0u || pr.shape[1] == 0u ||
			    (pr.shape[1] % 32u) != 0u || pr.shape[0] > kU32Max || pr.shape[1] > kU32Max) {
				set_err(err, "invalid packedrow shape on '" + rname + "'");
				return -EINVAL;
			}
			const uint64_t R = pr.shape[0], d = pr.shape[1];
			const FitqCodeSpec *spec = nullptr;
			uint32_t unit_bits = 0u;
			int rc = parse_code_fields(rname, pr, spec, unit_bits);
			if (rc != 0)
				return rc;

			const uint32_t S = fitq_packedrow_row_words(*spec, static_cast<uint32_t>(d));
			auto st_it = pr.parts.find("streams");
			auto sc_it = pr.parts.find("scale");
			uint64_t need_streams = 0u;
			if (S == 0u || pr.parts.size() != 2u ||
			    st_it == pr.parts.end() || sc_it == pr.parts.end() ||
			    !mul_u64(R, static_cast<uint64_t>(S) * 4u, need_streams) ||
			    st_it->second.nbytes != need_streams ||
			    sc_it->second.nbytes != R * 2u ||
			    (vp && !check_fp16_scales_finite_nonzero(sc_it->second.data, R))) {
				set_err(err, "invalid packedrow parts or scales on '" + rname + "'");
				return -EINVAL;
			}

			/* Validate tail-piece zero pad bits on every row (§5.6, §11.1) */
			const uint32_t rem = static_cast<uint32_t>(d & 255u);
			if (vp && rem != 0u) {
				const uint32_t full_words = static_cast<uint32_t>(d / 256u) * spec->W;
				const uint32_t tail_words = S - full_words;
				uint32_t tw[48];
				for (uint64_t r = 0u; r < R; r++) {
					const uint8_t *tp = st_it->second.data +
							    (r * S + full_words) * 4u;
					for (uint32_t i = 0u; i < tail_words && i < 48u; i++)
						tw[i] = read_u32_le(tp + i * 4u);
					if (fitq_check_pad_bits(*spec, tw, rem) != 0) {
						set_err(err, "non-zero pad bits in packedrow tail on '" + rname + "'");
						return -EINVAL;
					}
				}
			}

			FitqMatrixSrc src{};
			src.kind          = FitqKind::PackedRow;
			src.code          = spec->code;
			src.K             = static_cast<uint32_t>(d);
			src.R             = static_cast<uint32_t>(R);
			src.unit_f32_bits = unit_bits;
			src.words_param   = S;
			src.w_data        = st_it->second.data;
			src.w_nbytes      = static_cast<size_t>(st_it->second.nbytes);
			src.s_row_data    = sc_it->second.data;
			src.s_row_nbytes  = static_cast<size_t>(sc_it->second.nbytes);
			rc = register_fitq_matrix(rname, canon, -1, "", 0u, src);
			if (rc != 0)
				return rc;
		} else if (pr.kind == "exact") {
			static const std::set<std::string_view> kExactKeys = {
				"kind", "role", "shape", "parts", "layer", "dtype",
			};
			if (!check_record_allowed_keys(*pr.obj, kExactKeys) || exp_idx >= 0) {
				set_err(err, "unexpected key or expert role on exact record '" + rname + "'");
				return -EINVAL;
			}
			auto dt_it = pr.obj->find("dtype");
			if (dt_it == pr.obj->end() || !dt_it->second.is_string()) {
				set_err(err, "missing dtype on exact record '" + rname + "'");
				return -EINVAL;
			}
			size_t item_bytes = 0u;
			PlaneDtype pd = PlaneDtype::Unknown;
			const std::string &dt_str = dt_it->second.as_string();
			if (!exact_dtype_info(dt_str, item_bytes, pd)) {
				set_err(err, "unknown exact dtype '" + dt_str + "' on needed record '" + rname + "'");
				return -ENOTSUP;
			}
			auto data_it = pr.parts.find("data");
			uint64_t nelem = 1u;
			for (uint64_t d : pr.shape) {
				if (!mul_u64(nelem, d, nelem)) {
					set_err(err, "exact shape overflow on '" + rname + "'");
					return -EINVAL;
				}
			}
			uint64_t need_bytes = 0u;
			if (pr.parts.size() != 1u || data_it == pr.parts.end() ||
			    !mul_u64(nelem, static_cast<uint64_t>(item_bytes), need_bytes) ||
			    data_it->second.nbytes != need_bytes) {
				set_err(err, "invalid exact part 'data' on '" + rname + "'");
				return -EINVAL;
			}
			if (vp && dt_str == "BOOL") {
				for (uint64_t i = 0u; i < need_bytes; i++) {
					if (data_it->second.data[i] > 1u) {
						set_err(err, "BOOL byte > 1 on exact record '" + rname + "'");
						return -EINVAL;
					}
				}
			}

			/* PLE n-gram integer metadata constants (table_const I64/U64/I32/U32 1D tensors) */
			const bool is_ple_mult = ends_with(canon, ".ple_layer_multipliers");
			const bool is_ple_off  = ends_with(canon, ".ple_head_offsets");
			const bool is_ple_vsz  = ends_with(canon, ".ple_head_vocab_sizes");
			if (is_ple_mult || is_ple_off || is_ple_vsz) {
				if (pr.shape.size() != 1u || pr.shape[0] == 0u || pr.shape[0] > 65536u ||
				    (dt_str != "I64" && dt_str != "U64" && dt_str != "I32" && dt_str != "U32")) {
					set_err(err, "invalid PLE table_const tensor '" + rname + "'");
					return -EINVAL;
				}
				uint32_t pl_layer = 0u;
				bool layer_ok = false;
				if (starts_with(canon, "blk.")) {
					const size_t dot = canon.find('.', 4u);
					if (dot != std::string::npos && dot > 4u) {
						const size_t dlen = dot - 4u;
						if (!(dlen > 1u && canon[4u] == '0')) {
							uint64_t lv = 0u;
							layer_ok = true;
							for (size_t i = 4u; i < dot; i++) {
								const char c = canon[i];
								if (c < '0' || c > '9') { layer_ok = false; break; }
								lv = lv * 10u + static_cast<uint64_t>(c - '0');
								if (lv >= cfg_.n_layers) { layer_ok = false; break; }
							}
							if (layer_ok)
								pl_layer = static_cast<uint32_t>(lv);
						}
					}
				}
				if (!layer_ok) {
					set_err(err, "invalid or out-of-range PLE table_const layer in '" + rname + "'");
					return -EINVAL;
				}
				const size_t cnt = static_cast<size_t>(pr.shape[0]);
				const uint8_t *raw = data_it->second.data;
				auto read_u64_elem = [&](size_t idx, uint64_t &out_v) -> bool {
					if (dt_str == "I64") {
						int64_t v = 0;
						std::memcpy(&v, raw + idx * 8u, 8u);
						if (v < 0) return false;
						out_v = static_cast<uint64_t>(v);
						return true;
					}
					if (dt_str == "U64") {
						std::memcpy(&out_v, raw + idx * 8u, 8u);
						return true;
					}
					if (dt_str == "I32") {
						int32_t v = 0;
						std::memcpy(&v, raw + idx * 4u, 4u);
						if (v < 0) return false;
						out_v = static_cast<uint64_t>(v);
						return true;
					}
					uint32_t v = 0u;
					std::memcpy(&v, raw + idx * 4u, 4u);
					out_v = static_cast<uint64_t>(v);
					return true;
				};
				if (is_ple_mult) {
					std::vector<uint64_t> vals(cnt);
					for (size_t i = 0u; i < cnt; i++) {
						if (!read_u64_elem(i, vals[i])) {
							set_err(err, "negative PLE multiplier in '" + rname + "'");
							return -EINVAL;
						}
					}
					if (!ple_mult_by_layer.emplace(pl_layer, std::move(vals)).second) {
						set_err(err, "duplicate PLE multiplier table_const in '" + rname + "'");
						return -EINVAL;
					}
				} else {
					std::vector<uint32_t> vals(cnt);
					for (size_t i = 0u; i < cnt; i++) {
						uint64_t v = 0u;
						if (!read_u64_elem(i, v) || v > kU32Max || (is_ple_vsz && v == 0u)) {
							set_err(err, "invalid PLE head table constant in '" + rname + "'");
							return -EINVAL;
						}
						vals[i] = static_cast<uint32_t>(v);
					}
					const bool inserted = is_ple_off
						? ple_off_by_layer.emplace(pl_layer, std::move(vals)).second
						: ple_vsz_by_layer.emplace(pl_layer, std::move(vals)).second;
					if (!inserted) {
						set_err(err, "duplicate PLE head table_const in '" + rname + "'");
						return -EINVAL;
					}
				}
				continue;
			}

			if (!plane_dtype_is_float(pd)) {
				set_err(err, "unsupported non-float exact dtype '" + dt_str +
					     "' on needed tensor '" + canon + "'");
				return -ENOTSUP;
			}
			if (recipe_index_.count(canon) != 0u) {
				set_err(err, "duplicate canonical tensor '" + canon + "'");
				return -EINVAL;
			}

			TensorRecipe rec{};
			rec.view.name       = canon;
			rec.exact_src.data  = data_it->second.data;
			rec.exact_src.nbytes= static_cast<size_t>(data_it->second.nbytes);
			rec.exact_src.dtype = pd;
			rec.exact_src.shape = pr.shape;

			const bool is_zero_norm = hf_is_zero_centered_norm(cfg_.arch, canon);
			if (ends_with(canon, ".ssm_a") || is_zero_norm ||
			    ends_with(canon, ".ssm_dt.bias") ||
			    ends_with(canon, ".ssm_norm.weight") || ends_with(canon, ".ssm_d") ||
			    ends_with(canon, ".ssm_conv1d.bias") ||
			    ends_with(canon, ".shortconv.conv.bias")) {
				if (pr.shape.size() != 1u) {
					set_err(err, "unexpected 1D transform rank on '" + rname + "'");
					return -EINVAL;
				}
				rec.transform    = ends_with(canon, ".ssm_a") ? TransformKind::NegExpF32
						 : is_zero_norm               ? TransformKind::NormAddOneF32
									      : TransformKind::CastF32;
				rec.view.format  = WeightFormat::GgmlBlock;
				rec.view.type    = GgmlType::F32;
				rec.view.ndims   = 1u;
				rec.view.dims[0] = pr.shape[0];
				rec.view.data    = rec.exact_src.data;
				rec.view.nbytes  = static_cast<size_t>(pr.shape[0] * 4u);
			} else if (ends_with(canon, ".ssm_conv1d.weight") ||
			           ends_with(canon, ".shortconv.conv.weight") ||
			           ends_with(canon, ".ple_conv1d.weight")) {
				if (pr.shape.size() < 2u || pr.shape.size() > 3u ||
				    (pr.shape.size() == 3u && pr.shape[1] != 1u && pr.shape[2] != 1u)) {
					set_err(err, "unexpected conv1d shape on '" + rname + "'");
					return -EINVAL;
				}
				const uint64_t C = pr.shape[0];
				const uint64_t K = (pr.shape.size() == 3u && pr.shape[1] == 1u)
							   ? pr.shape[2]
							   : pr.shape[1];
				uint64_t ck = 0u, ck4 = 0u;
				if (!mul_u64(C, K, ck) || !mul_u64(ck, 4u, ck4)) {
					set_err(err, "conv1d byte size overflow on '" + rname + "'");
					return -EINVAL;
				}
				rec.transform    = TransformKind::CastF32;
				rec.view.format  = WeightFormat::GgmlBlock;
				rec.view.type    = GgmlType::F32;
				rec.view.ndims   = 2u;
				rec.view.dims[0] = K;
				rec.view.dims[1] = C;
				rec.view.data    = rec.exact_src.data;
				rec.view.nbytes  = static_cast<size_t>(ck4);
			} else {
				rec.transform   = TransformKind::Direct;
				rec.view.format = WeightFormat::GgmlBlock;
				rec.view.type   = (pd == PlaneDtype::F32)  ? GgmlType::F32
						: (pd == PlaneDtype::F16)  ? GgmlType::F16
									   : GgmlType::BF16;
				if (pr.shape.empty() && rec.exact_src.nbytes > 0u) {
					rec.view.ndims = 1u;
					rec.view.dims[0] = 1u;
				} else {
					rec.view.ndims = static_cast<uint32_t>(pr.shape.size());
					if (rec.view.ndims > 4u) {
						set_err(err,
						        "rank > 4 on exact record '" + rname + "'");
						return -EINVAL;
					}
					/* Convert HF row-major [d0, ..., d_{n-1}] to GGML innermost-first dims */
					for (uint32_t i = 0u; i < rec.view.ndims; i++)
						rec.view.dims[i] =
							pr.shape[rec.view.ndims - 1u - i];
				}
				rec.view.data   = rec.exact_src.data;
				rec.view.nbytes = rec.exact_src.nbytes;
			}
			recipe_index_[canon] = recipes_.size();
			recipes_.push_back(std::move(rec));
		} else {
			set_err(err, "unknown FITQ record kind '" + pr.kind + "' on needed record '" + rname + "'");
			return -ENOTSUP;
		}
	}
	return 0;
}

int FitqStore::stack_expert_recipes(OpenCtx &ctx, std::string *err)
{
	/* ---- 7. Stack per-expert 2D FITQ records into 3D [K, R, E] bundles (§8.2) ---- */
	for (auto &bkv : ctx.expert_buckets) {
		const ExpertBucketKey &bk = bkv.first;
		auto &emap                = bkv.second;
		const std::string canon   = "blk." + std::to_string(bk.layer) + ".ffn_" + bk.kind + "_exps.weight";
		const uint32_t E = (cfg_.n_experts > 0u) ? cfg_.n_experts
							 : static_cast<uint32_t>(emap.size());
		if (emap.size() != E) {
			set_err(err, "incomplete FITQ experts for " + canon + ": found " +
				     std::to_string(emap.size()) + " of " + std::to_string(E));
			return -EINVAL;
		}
		if (recipe_index_.count(canon) != 0u) {
			set_err(err, "duplicate canonical expert tensor '" + canon + "'");
			return -EINVAL;
		}

		TensorRecipe stacked{};
		stacked.transform = TransformKind::FitqExperts;
		stacked.fitq_experts.reserve(E);

		bool any_mixed    = false;
		bool any_si       = false;
		bool any_so       = false;
		bool all_same_si  = true;
		size_t max_wbytes = 0u;

		for (uint32_t e = 0u; e < E; e++) {
			auto it = emap.find(e);
			if (it == emap.end()) {
				set_err(err, "missing expert " + std::to_string(e) + " for " + canon);
				return -EINVAL;
			}
			const FitqMatrixSrc &src = it->second;
			if (e == 0u) {
				any_si = (src.rot_in_log2 > 0u);
				any_so = (src.rot_out_log2 > 0u);
			} else {
				const FitqMatrixSrc &f0 = stacked.fitq_experts.front();
				if (src.K != f0.K || src.R != f0.R) {
					set_err(err, "expert " + std::to_string(e) + " shape mismatch in " + canon);
					return -EINVAL;
				}
				if (src.kind != f0.kind || src.code != f0.code ||
				    src.unit_f32_bits != f0.unit_f32_bits ||
				    src.rot_in_log2 != f0.rot_in_log2 ||
				    src.rot_out_log2 != f0.rot_out_log2) {
					any_mixed = true;
				}
				if (src.rot_in_log2 > 0u)  any_si = true;
				if (src.rot_out_log2 > 0u) any_so = true;
				if (src.sign_in_data != f0.sign_in_data)
					all_same_si = false;
			}
			max_wbytes = std::max(max_wbytes, src.w_nbytes);
			stacked.fitq_experts.push_back(src);
		}

		const FitqMatrixSrc &f0 = stacked.fitq_experts.front();
		const uint32_t K = f0.K;
		const uint32_t R = f0.R;
		const bool shared_si = any_si && all_same_si && (f0.sign_in_data != nullptr);
		stacked.mixed_experts  = any_mixed;
		stacked.shared_sign_in = shared_si;

		stacked.view.name    = canon;
		stacked.view.format  = WeightFormat::Fitq;
		stacked.view.type    = GgmlType::Unknown;
		stacked.view.ndims   = 3u;
		stacked.view.dims[0] = K;
		stacked.view.dims[1] = R;
		stacked.view.dims[2] = E;
		stacked.view.dims[3] = 1u;

		WeightBundle &wb = stacked.view.bundle;
		wb = WeightBundle{};
		wb.format       = WeightFormat::Fitq;
		wb.ggml_type    = GgmlType::Unknown;
		wb.materialized = false;

		if (!any_mixed) {
			wb.format_flags   = fitq_pack_flags(f0.kind, f0.code,
							    f0.rot_in_log2, f0.rot_out_log2,
							    any_si, any_so, false);
			wb.format_meta[0] = fitq_pack_meta0(f0.unit_f32_bits, f0.words_param);
			wb.format_meta[1] = 0u;
			wb.n_planes       = fitq_expected_n_planes(wb.format_flags);
			if (f0.kind == FitqKind::Packed) {
				const FitqCodeSpec *sp = fitq_code_spec(f0.code);
				wb.bits = sp ? (sp->bits_half / 2u) : 0u;
				wb.planes[0].dtype     = PlaneDtype::U32;
				wb.planes[0].layout    = PlaneLayout::Tiled2D;
				wb.planes[0].tile_r    = kFitqTileDim;
				wb.planes[0].tile_k    = kFitqTileDim;
				wb.planes[0].row_bytes = static_cast<uint32_t>(
					(static_cast<uint64_t>(K) / kFitqTileDim) *
					static_cast<uint64_t>(f0.words_param) * 4u);
			} else {
				wb.bits = 8u;
				wb.planes[0].dtype     = PlaneDtype::U8;
				wb.planes[0].layout    = PlaneLayout::RowMajor;
				wb.planes[0].row_bytes = K;
			}
			wb.planes[0].expert_stride = f0.w_nbytes;
			wb.planes[0].nbytes        = f0.w_nbytes * E;
		} else {
			wb.format_flags   = fitq_pack_flags(FitqKind::Packed, FitqCode::None,
							    0u, 0u, any_si, any_so, true);
			wb.format_meta[0] = 0u;
			wb.format_meta[1] = 0u;
			wb.n_planes       = fitq_expected_n_planes(wb.format_flags);
			wb.bits           = 0u;
			if (max_wbytes > kU32Max) {
				set_err(err, "FITQ mixed expert payload exceeds 4 GiB limit on '" + canon + "'");
				return -EINVAL;
			}
			const size_t stride0 = sizeof(FitqExpertMeta) + align16(max_wbytes);
			wb.planes[0].dtype         = PlaneDtype::U8;
			wb.planes[0].layout        = PlaneLayout::OpaqueBlob;
			wb.planes[0].expert_stride = stride0;
			wb.planes[0].nbytes        = stride0 * E;
		}

		wb.planes[1].dtype         = PlaneDtype::F16;
		wb.planes[1].layout        = PlaneLayout::OutputVec;
		wb.planes[1].row_bytes     = 2u;
		wb.planes[1].expert_stride = static_cast<uint64_t>(R) * 2u;
		wb.planes[1].nbytes        = static_cast<size_t>(R) * 2u * E;

		if (any_si) {
			const uint32_t idx = fitq_sign_in_plane(wb.format_flags);
			const size_t sb    = ((static_cast<size_t>(K) + 31u) / 32u) * 4u;
			wb.planes[idx].dtype         = PlaneDtype::U32;
			wb.planes[idx].layout        = PlaneLayout::InputVec;
			wb.planes[idx].expert_stride = shared_si ? 0u : sb;
			wb.planes[idx].nbytes        = shared_si ? sb : sb * E;
			if (shared_si)
				wb.planes[idx].data = f0.sign_in_data;
		}
		if (any_so) {
			const uint32_t idx = fitq_out_signs_plane(wb.format_flags);
			const size_t sb    = ((static_cast<size_t>(R) + 31u) / 32u) * 4u;
			wb.planes[idx].dtype         = PlaneDtype::U32;
			wb.planes[idx].layout        = PlaneLayout::Tiled2D;
			wb.planes[idx].tile_r        = 32u;
			wb.planes[idx].tile_k        = 1u;
			wb.planes[idx].row_bytes     = 4u;
			wb.planes[idx].expert_stride = sb;
			wb.planes[idx].nbytes        = sb * E;
		}

		stacked.view.data   = nullptr;
		stacked.view.nbytes = wb.planes[0].nbytes;
		recipe_index_[canon] = recipes_.size();
		recipes_.push_back(std::move(stacked));
	}
	return 0;
}

int FitqStore::reconcile_config_and_ple(OpenCtx &ctx, std::string *err)
{
	hf_reconcile_model_config([this](const std::string &name) { return find_tensor(name); }, cfg_);

	auto validate_and_flatten_ple_map = [&](const auto &by_layer,
						auto &dst_vec,
						const char *label) -> int {
		if (by_layer.empty())
			return 0;
		if (cfg_.ple_layers.size() != by_layer.size()) {
			set_err(err, std::string("PLE ") + label + " layer count mismatch");
			return -EINVAL;
		}
		dst_vec.clear();
		size_t per_layer_len = 0u;
		for (uint32_t pl : cfg_.ple_layers) {
			auto it = by_layer.find(pl);
			if (it == by_layer.end() || it->second.empty()) {
				set_err(err, std::string("PLE ") + label + " missing layer " + std::to_string(pl));
				return -EINVAL;
			}
			if (per_layer_len == 0u)
				per_layer_len = it->second.size();
			else if (it->second.size() != per_layer_len) {
				set_err(err, std::string("PLE ") + label + " inconsistent per-layer length");
				return -EINVAL;
			}
			dst_vec.insert(dst_vec.end(), it->second.begin(), it->second.end());
		}
		return 0;
	};
	if (int rc = validate_and_flatten_ple_map(ctx.ple_mult_by_layer, cfg_.ple_layer_multipliers, "layer_multipliers"); rc != 0)
		return rc;
	if (int rc = validate_and_flatten_ple_map(ctx.ple_off_by_layer, cfg_.ple_head_offsets, "head_offsets"); rc != 0)
		return rc;
	if (int rc = validate_and_flatten_ple_map(ctx.ple_vsz_by_layer, cfg_.ple_head_vocab_sizes, "head_vocab_sizes"); rc != 0)
		return rc;
	return 0;
}

int FitqStore::open(const std::string &path, std::string *err, ModelStoreOpenMode mode)
{
	close();
	struct OpenGuard {
		FitqStore *self;
		bool       armed = true;
		~OpenGuard() { if (armed) self->close(); }
	} guard{this};

	OpenCtx ctx{};
	ctx.verify_payload = (mode != ModelStoreOpenMode::Metadata);
	int rc = open_and_map(path, ctx, err);
	if (rc == 0)
		rc = parse_and_verify_header(ctx, err);
	if (rc == 0)
		rc = verify_payload_parts(ctx, err);
	if (rc == 0)
		rc = load_model_config(ctx, err);
	if (rc == 0)
		rc = index_signs_records(ctx, err);
	if (rc == 0)
		rc = parse_tensor_records(ctx, err);
	if (rc == 0)
		rc = stack_expert_recipes(ctx, err);
	if (rc == 0)
		rc = reconcile_config_and_ple(ctx, err);
	if (rc != 0)
		return rc;
	payload_verified_ = ctx.verify_payload;
	if (!payload_verified_) {
		/* Unverified payload: expose shapes and plane sizes only. */
		for (TensorRecipe &rec : recipes_) {
			rec.view.data = nullptr;
			rec.view.bundle.materialized = false;
			for (WeightPlane &pl : rec.view.bundle.planes)
				pl.data = nullptr;
		}
	}
	guard.armed = false;
	return 0;
}

const TensorView *FitqStore::find_tensor(const std::string &name) const
{
	auto it = recipe_index_.find(name);
	if (it == recipe_index_.end())
		return nullptr;
	return &recipes_[it->second].view;
}

void FitqStore::for_each_tensor(
	const std::function<void(const std::string &, const TensorView &)> &fn) const
{
	for (const TensorRecipe &rec : recipes_)
		fn(rec.view.name, rec.view);
}

int FitqStore::parse_model_config(ModelConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "FitqStore is not open");
		return -EINVAL;
	}
	out = cfg_;
	return 0;
}

int FitqStore::parse_vision_config(VisionConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "FitqStore is not open");
		return -EINVAL;
	}
	if (!has_vision_) {
		set_err(err, "model store does not contain a vision encoder");
		return -ENOTSUP;
	}
	return hf_parse_vision_config(dir_path_, config_json_, out, err);
}

int FitqStore::resolve_tokenizer_source(TokenizerSource &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "FitqStore is not open");
		return -EINVAL;
	}
	/* Verify tokenizer/template/config sidecars against meta.source_files before reading (§2, §11.1) */
	for (const char *fname : {"config.json", "tokenizer.json", "tokenizer_config.json",
				  "special_tokens_map.json", "chat_template.jinja"}) {
		const auto it = source_files_.find(fname);
		const bool listed = (it != source_files_.end());
		if (!listed && !has_source_files_)
			continue;
		const uint64_t cap = listed
					     ? std::min<uint64_t>(it->second.bytes, kMaxFitqHeaderBytes)
					     : kMaxFitqHeaderBytes;
		bool exists = false;
		std::string raw;
		const int rrc = read_fitq_sidecar_file(hf_join_path(dir_path_, fname), cap, exists, raw, err);
		if (rrc != 0)
			return rrc;
		if (listed) {
			if (!exists) {
				set_err(err, std::string("missing listed FITQ source file: ") + fname);
				return -ENOENT;
			}
			const int rc = verify_source_file_if_listed(fname, raw, err);
			if (rc != 0)
				return rc;
		} else if (exists) {
			set_err(err, std::string("unlisted FITQ sidecar file present on disk: ") + fname);
			return -EINVAL;
		}
	}
	out = TokenizerSource{TokenizerSource::Kind::HfDir, nullptr, dir_path_};
	return 0;
}

int FitqStore::materialize_exact_recipe(const TensorRecipe &rec,
					std::vector<uint8_t> &scratch,
					const uint8_t **out_ptr,
					size_t *out_nbytes,
					std::string *err) const
{
	if (rec.transform == TransformKind::Direct) {
		*out_ptr    = rec.view.data;
		*out_nbytes = rec.view.nbytes;
		return 0;
	}
	const size_t n_elems = rec.view.nbytes / 4u;
	scratch.resize(rec.view.nbytes);
	float *dst = reinterpret_cast<float *>(scratch.data());
	if (rec.transform == TransformKind::NormAddOneF32) {
		for (size_t i = 0u; i < n_elems; i++)
			dst[i] = read_float_elem(rec.exact_src.data, rec.exact_src.dtype, i) + 1.0f;
	} else if (rec.transform == TransformKind::NegExpF32) {
		for (size_t i = 0u; i < n_elems; i++)
			dst[i] = -std::exp(read_float_elem(rec.exact_src.data, rec.exact_src.dtype, i));
	} else if (rec.transform == TransformKind::CastF32) {
		for (size_t i = 0u; i < n_elems; i++)
			dst[i] = read_float_elem(rec.exact_src.data, rec.exact_src.dtype, i);
	} else {
		set_err(err, "unsupported FITQ exact transform");
		return -EINVAL;
	}
	*out_ptr    = scratch.data();
	*out_nbytes = scratch.size();
	return 0;
}

int FitqStore::materialize_fitq_experts(const TensorRecipe &rec,
					std::vector<std::vector<uint8_t>> &plane_scratch,
					WeightBundle &out,
					std::string *err) const
{
	const WeightBundle &meta = rec.view.bundle;
	const uint32_t E = static_cast<uint32_t>(rec.fitq_experts.size());
	if (E == 0u || meta.n_planes < 2u || meta.n_planes > kMaxWeightPlanes) {
		set_err(err, "invalid FITQ expert recipe");
		return -EINVAL;
	}

	out = meta;
	plane_scratch.clear();
	plane_scratch.resize(meta.n_planes);

	/* Plane 0: weights */
	plane_scratch[0].assign(meta.planes[0].nbytes, 0u);
	for (uint32_t e = 0u; e < E; e++) {
		const FitqMatrixSrc &src = rec.fitq_experts[e];
		uint8_t *dst = plane_scratch[0].data() +
			       static_cast<size_t>(e) * meta.planes[0].expert_stride;
		if (!rec.mixed_experts) {
			std::memcpy(dst, src.w_data, src.w_nbytes);
		} else {
			FitqExpertMeta em{};
			em.flags = fitq_pack_flags(src.kind, src.code,
						   src.rot_in_log2, src.rot_out_log2,
						   src.rot_in_log2 > 0u, src.rot_out_log2 > 0u, false);
			em.unit_f32_bits = src.unit_f32_bits;
			em.payload_bytes = static_cast<uint32_t>(src.w_nbytes);
			em.w_words       = src.words_param;
			std::memcpy(dst, &em, sizeof(em));
			std::memcpy(dst + sizeof(em), src.w_data, src.w_nbytes);
		}
	}
	out.planes[0].data = plane_scratch[0].data();

	/* Plane 1: s_row */
	plane_scratch[1].resize(meta.planes[1].nbytes);
	for (uint32_t e = 0u; e < E; e++) {
		const FitqMatrixSrc &src = rec.fitq_experts[e];
		std::memcpy(plane_scratch[1].data() +
				    static_cast<size_t>(e) * meta.planes[1].expert_stride,
			    src.s_row_data, src.s_row_nbytes);
	}
	out.planes[1].data = plane_scratch[1].data();

	/* Optional sign_in */
	const uint32_t si_idx = fitq_sign_in_plane(meta.format_flags);
	if (si_idx < kMaxWeightPlanes) {
		if (rec.shared_sign_in) {
			out.planes[si_idx].data = rec.fitq_experts[0].sign_in_data;
		} else {
			plane_scratch[si_idx].assign(meta.planes[si_idx].nbytes, 0u);
			for (uint32_t e = 0u; e < E; e++) {
				const FitqMatrixSrc &src = rec.fitq_experts[e];
				if (src.sign_in_data && src.sign_in_nbytes > 0u) {
					std::memcpy(plane_scratch[si_idx].data() +
							    static_cast<size_t>(e) * meta.planes[si_idx].expert_stride,
						    src.sign_in_data, src.sign_in_nbytes);
				}
			}
			out.planes[si_idx].data = plane_scratch[si_idx].data();
		}
	}

	/* Optional out_signs */
	const uint32_t so_idx = fitq_out_signs_plane(meta.format_flags);
	if (so_idx < kMaxWeightPlanes) {
		plane_scratch[so_idx].assign(meta.planes[so_idx].nbytes, 0u);
		for (uint32_t e = 0u; e < E; e++) {
			const FitqMatrixSrc &src = rec.fitq_experts[e];
			if (src.out_signs_data && src.out_signs_nbytes > 0u) {
				std::memcpy(plane_scratch[so_idx].data() +
						    static_cast<size_t>(e) * meta.planes[so_idx].expert_stride,
					    src.out_signs_data, src.out_signs_nbytes);
			}
		}
		out.planes[so_idx].data = plane_scratch[so_idx].data();
	}

	out.materialized = true;
	return 0;
}

int FitqStore::materialize_tensor(const TensorView &tv,
				  std::vector<uint8_t> &scratch,
				  const uint8_t **out_ptr,
				  size_t *out_nbytes,
				  std::string *err) const
{
	if (!out_ptr || !out_nbytes)
		return -EINVAL;
	if (!payload_verified_) {
		set_err(err, "FitqStore opened in metadata mode; weight access refused: " + tv.name);
		return -EPERM;
	}
	/* ADR 0002 Invariant 3: fail fast BEFORE reserving scratch on multi-plane FITQ tensors */
	if (tv.format == WeightFormat::Fitq) {
		set_err(err, "FITQ tensor '" + tv.name + "' is multi-plane; use materialize_bundle()");
		return -ENOTSUP;
	}
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		if (tv.data && tv.nbytes > 0u) {
			*out_ptr    = tv.data;
			*out_nbytes = tv.nbytes;
			return 0;
		}
		set_err(err, "unknown tensor in FitqStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform == TransformKind::FitqDense || rec.transform == TransformKind::FitqExperts) {
		set_err(err, "FITQ tensor '" + tv.name + "' is multi-plane; use materialize_bundle()");
		return -ENOTSUP;
	}
	return materialize_exact_recipe(rec, scratch, out_ptr, out_nbytes, err);
}

int FitqStore::materialize_bundle(const TensorView &tv,
				  std::vector<std::vector<uint8_t>> &plane_scratch,
				  WeightBundle &out,
				  std::string *err) const
{
	plane_scratch.clear();
	if (!payload_verified_) {
		set_err(err, "FitqStore opened in metadata mode; weight access refused: " + tv.name);
		return -EPERM;
	}
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end())
		return ModelStore::materialize_bundle(tv, plane_scratch, out, err);

	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform == TransformKind::FitqDense) {
		/* Zero-copy mmap view */
		out = rec.view.bundle;
		return 0;
	}
	if (rec.transform == TransformKind::FitqExperts)
		return materialize_fitq_experts(rec, plane_scratch, out, err);

	return ModelStore::materialize_bundle(rec.view, plane_scratch, out, err);
}

int FitqStore::materialize_expert_slice(const TensorView &tv, uint32_t expert_id,
                                        std::vector<std::vector<uint8_t>> &plane_scratch,
                                        WeightBundle &out, std::string *err) const
{
	plane_scratch.clear();
	out = WeightBundle{};
	if (!payload_verified_) {
		set_err(err,
		        "FitqStore opened in metadata mode; weight access refused: " + tv.name);
		return -EPERM;
	}
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end())
		return ModelStore::materialize_expert_slice(tv, expert_id, plane_scratch, out, err);

	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform != TransformKind::FitqExperts)
		return ModelStore::materialize_expert_slice(rec.view, expert_id, plane_scratch, out,
		                                            err);

	const WeightBundle &meta = rec.view.bundle;
	if (expert_id >= rec.fitq_experts.size() || meta.n_planes < 2u ||
	    meta.n_planes > kMaxWeightPlanes) {
		set_err(err, "invalid FITQ expert_id or bundle for '" + tv.name + "'");
		return -EINVAL;
	}

	const FitqMatrixSrc &src = rec.fitq_experts[expert_id];
	out = meta;
	auto ensure_scratch = [&]() {
		if (plane_scratch.size() < meta.n_planes)
			plane_scratch.resize(meta.n_planes);
	};

	/* Plane 0: weights (zero-copy for uniform unpadded experts; O(1) scratch for mixed/padded). */
	const size_t stride0 = meta.planes[0].expert_stride;
	if (!rec.mixed_experts) {
		if (src.w_nbytes > stride0) {
			set_err(err, "FITQ expert weight exceeds stride for '" + tv.name + "'");
			return -EINVAL;
		}
		if (src.w_nbytes == stride0) {
			out.planes[0].data = src.w_data;
			out.planes[0].nbytes = stride0;
		} else {
			ensure_scratch();
			plane_scratch[0].assign(stride0, 0u);
			if (src.w_data && src.w_nbytes > 0u)
				std::memcpy(plane_scratch[0].data(), src.w_data, src.w_nbytes);
			out.planes[0].data = plane_scratch[0].data();
			out.planes[0].nbytes = stride0;
		}
	} else {
		if (sizeof(FitqExpertMeta) > stride0 ||
		    src.w_nbytes > stride0 - sizeof(FitqExpertMeta)) {
			set_err(err,
			        "FITQ mixed expert weight exceeds stride for '" + tv.name + "'");
			return -EINVAL;
		}
		ensure_scratch();
		plane_scratch[0].assign(stride0, 0u);
		FitqExpertMeta em{};
		em.flags = fitq_pack_flags(src.kind, src.code, src.rot_in_log2, src.rot_out_log2,
		                           src.rot_in_log2 > 0u, src.rot_out_log2 > 0u, false);
		em.unit_f32_bits = src.unit_f32_bits;
		em.payload_bytes = static_cast<uint32_t>(src.w_nbytes);
		em.w_words = src.words_param;
		std::memcpy(plane_scratch[0].data(), &em, sizeof(em));
		if (src.w_data && src.w_nbytes > 0u)
			std::memcpy(plane_scratch[0].data() + sizeof(em), src.w_data, src.w_nbytes);
		out.planes[0].data = plane_scratch[0].data();
		out.planes[0].nbytes = stride0;
	}

	/* Plane 1: s_row */
	const size_t stride1 = meta.planes[1].expert_stride;
	if (src.s_row_nbytes > stride1) {
		set_err(err, "FITQ expert s_row exceeds stride for '" + tv.name + "'");
		return -EINVAL;
	}
	if (src.s_row_nbytes == stride1) {
		out.planes[1].data = src.s_row_data;
		out.planes[1].nbytes = stride1;
	} else {
		ensure_scratch();
		plane_scratch[1].assign(stride1, 0u);
		if (src.s_row_data && src.s_row_nbytes > 0u)
			std::memcpy(plane_scratch[1].data(), src.s_row_data, src.s_row_nbytes);
		out.planes[1].data = plane_scratch[1].data();
		out.planes[1].nbytes = stride1;
	}

	/* Optional sign_in */
	const uint32_t si_idx = fitq_sign_in_plane(meta.format_flags);
	if (si_idx < kMaxWeightPlanes) {
		if (rec.shared_sign_in) {
			out.planes[si_idx].data = rec.fitq_experts[0].sign_in_data;
		} else {
			const size_t stride_si = meta.planes[si_idx].expert_stride;
			if (src.sign_in_nbytes > stride_si) {
				set_err(err,
				        "FITQ expert sign_in exceeds stride for '" + tv.name + "'");
				return -EINVAL;
			}
			if (src.sign_in_data && src.sign_in_nbytes == stride_si) {
				out.planes[si_idx].data = src.sign_in_data;
				out.planes[si_idx].nbytes = stride_si;
			} else {
				ensure_scratch();
				plane_scratch[si_idx].assign(stride_si, 0u);
				if (src.sign_in_data && src.sign_in_nbytes > 0u)
					std::memcpy(plane_scratch[si_idx].data(), src.sign_in_data,
					            src.sign_in_nbytes);
				out.planes[si_idx].data = plane_scratch[si_idx].data();
				out.planes[si_idx].nbytes = stride_si;
			}
		}
	}

	/* Optional out_signs */
	const uint32_t so_idx = fitq_out_signs_plane(meta.format_flags);
	if (so_idx < kMaxWeightPlanes) {
		const size_t stride_so = meta.planes[so_idx].expert_stride;
		if (src.out_signs_nbytes > stride_so) {
			set_err(err, "FITQ expert out_signs exceeds stride for '" + tv.name + "'");
			return -EINVAL;
		}
		if (src.out_signs_data && src.out_signs_nbytes == stride_so) {
			out.planes[so_idx].data = src.out_signs_data;
			out.planes[so_idx].nbytes = stride_so;
		} else {
			ensure_scratch();
			plane_scratch[so_idx].assign(stride_so, 0u);
			if (src.out_signs_data && src.out_signs_nbytes > 0u)
				std::memcpy(plane_scratch[so_idx].data(), src.out_signs_data,
				            src.out_signs_nbytes);
			out.planes[so_idx].data = plane_scratch[so_idx].data();
			out.planes[so_idx].nbytes = stride_so;
		}
	}

	out.materialized = true;
	return 0;
}

void FitqStore::for_each_fingerprint_source(
	const std::function<void(const std::string &, const uint8_t *, size_t)> &fn) const
{
	if (!payload_verified_)
		return;
	auto emit = [&](const std::string &name, const uint8_t *data, size_t nbytes) {
		if (data && nbytes > 0u)
			fn(name, data, nbytes);
	};
	/* Verified 64-byte header SHA-256 commits to header-only metadata (unit, code, exact dtype, rotations). */
	emit("__fitq_header_signature", header_sig_data_, header_sig_nbytes_);
	auto emit_matrix = [&](const std::string &name, const FitqMatrixSrc &src) {
		emit(name + ".w", src.w_data, src.w_nbytes);
		emit(name + ".s_row", src.s_row_data, src.s_row_nbytes);
		emit(name + ".sign_in", src.sign_in_data, src.sign_in_nbytes);
		emit(name + ".out_signs", src.out_signs_data, src.out_signs_nbytes);
	};
	for (const TensorRecipe &rec : recipes_) {
		switch (rec.transform) {
		case TransformKind::FitqDense:
			emit_matrix(rec.view.name, rec.fitq_dense);
			break;
		case TransformKind::FitqExperts:
			for (size_t e = 0u; e < rec.fitq_experts.size(); e++)
				emit_matrix(rec.view.name + ".e" + std::to_string(e), rec.fitq_experts[e]);
			break;
		case TransformKind::Direct:
		case TransformKind::NormAddOneF32:
		case TransformKind::NegExpF32:
		case TransformKind::CastF32:
			emit(rec.view.name, rec.exact_src.data, rec.exact_src.nbytes);
			break;
		}
	}
}

} /* namespace cinder */
