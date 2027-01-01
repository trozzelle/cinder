/*
 * Cinder: formats/fitq/fitq_header_verify.cpp
 *
 * FITQ v1.0 container mmap opening, header JSON verification, signature /
 * weights_sha256 / tensor_sha256 / sidecar SHA-256 verification, and close().
 */

#include "base/json.h"
#include "core/model_config.h"
#include "formats/fitq/internal/fitq_store_internal.h"
#include "formats/fitq_store.h"
#include "formats/hf_config.h"
#include "quant/ggml_dequant.h"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder
{
namespace
{

using fitq_detail::ends_with;
using fitq_detail::get_strict_u64;
using fitq_detail::is_hex64_lower;
using fitq_detail::kMaxFitqHeaderBytes;
using fitq_detail::PartSlice;
using fitq_detail::set_err;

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
			if (i + 1u >= s.size())
				return false;
			const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
			if ((b1 & 0xC0u) != 0x80u)
				return false;
			const uint32_t cp = ((b & 0x1Fu) << 6) | (b1 & 0x3Fu);
			if (cp < 0x80u)
				return false;
			i += 2u;
		} else if ((b & 0xF0u) == 0xE0u) {
			if (i + 2u >= s.size())
				return false;
			const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
			const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
			if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u)
				return false;
			const uint32_t cp =
				((b & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
			if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu))
				return false;
			i += 3u;
		} else if ((b & 0xF8u) == 0xF0u) {
			if (i + 3u >= s.size())
				return false;
			const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
			const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
			const uint8_t b3 = static_cast<uint8_t>(s[i + 3u]);
			if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u)
				return false;
			const uint32_t cp = ((b & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
			                    ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
			if (cp < 0x10000u || cp > 0x10FFFFu)
				return false;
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
	while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' && s[p] != ' ' &&
	       s[p] != '\t' && s[p] != '\r' && s[p] != '\n') {
		p++;
	}
	return true;
}

/* Locate raw stored JSON substring of member `target_key` inside object `obj_sv`. */
bool find_json_member_span(std::string_view obj_sv, std::string_view target_key,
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

} /* namespace */

int FitqStore::verify_source_file_if_listed(const std::string &filename, const std::string &bytes,
                                            std::string *err) const
{
	auto it = source_files_.find(filename);
	if (it == source_files_.end())
		return 0;
	if (static_cast<uint64_t>(bytes.size()) != it->second.bytes) {
		set_err(err, "FITQ source_files byte length mismatch for '" + filename + "'");
		return -EINVAL;
	}
	const std::string got =
		sha256_hex_bytes(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size());
	if (got != it->second.sha256) {
		set_err(err, "FITQ source_files sha256 mismatch for '" + filename + "'");
		return -EINVAL;
	}
	return 0;
}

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
			set_err(err,
			        "no .fitq file with FITQ magic found in directory: " + dir_path_);
			return -ENOENT;
		}
		if (found.size() > 1u) {
			set_err(err, "ambiguous FITQ folder (found " +
			                     std::to_string(found.size()) + " .fitq files in " +
			                     dir_path_ + "; FORMAT.md §2 requires exactly one)");
			return -EINVAL;
		}
		ctx.file_path = std::move(found[0]);
	} else if (S_ISREG(st.st_mode)) {
		ctx.file_path = path;
		dir_path_ = hf_parent_dir(path);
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
	if (json_len < 2u || pad_bytes >= 64u || hdr_padded[0] != '{' ||
	    hdr_padded[json_len - 1u] != '}') {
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
	if (root_obj.size() != 4u || !ctx.root.find("format") || !ctx.root.find("meta") ||
	    !ctx.root.find("tensors") || !ctx.root.find("version")) {
		set_err(err, "FITQ header must have exactly keys {format, meta, tensors, version}");
		return -EINVAL;
	}
	const JsonValue *fmt_v = ctx.root.find("format");
	const JsonValue *ver_v = ctx.root.find("version");
	const JsonValue *meta_v = ctx.root.find("meta");
	const JsonValue *tens_v = ctx.root.find("tensors");
	if (!fmt_v->is_string() || fmt_v->as_string() != "FITQ" || !ver_v->is_int() ||
	    ver_v->as_int(-1) != 1 || !meta_v->is_object() || !tens_v->is_object() ||
	    tens_v->as_object().empty()) {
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
	const auto get_nonempty_str = [](const JsonValue *obj, const char *k,
	                                 std::string &dst) -> bool {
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
		set_err(err, "meta.names must contain 4 non-empty strings {embedding, experts, "
		             "head, layers}");
		return -EINVAL;
	}

	/* Integrity keys: signature, tensor_sha256, weights_sha256 */
	const JsonValue *sig_v = meta_v->find("signature");
	const JsonValue *tsha_v = meta_v->find("tensor_sha256");
	const JsonValue *wsha_v = meta_v->find("weights_sha256");
	if (!sig_v || !sig_v->is_string() || !is_hex64_lower(sig_v->as_string()) || !wsha_v ||
	    !wsha_v->is_string() || !is_hex64_lower(wsha_v->as_string()) || !tsha_v ||
	    !tsha_v->is_object()) {
		set_err(err, "missing or malformed FITQ integrity keys "
		             "(signature/weights_sha256/tensor_sha256)");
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
			'0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
			'0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
			'0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
			'0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
			'0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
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
		header_sig_data_ = jbytes + hex_off;
		header_sig_nbytes_ = 64u;
	}

	/* Verify meta.weights_sha256 (§4.2.1) using verbatim stored header spans */
	{
		std::string_view tsha_span, tens_span;
		if (!find_json_member_span(meta_span, "tensor_sha256", tsha_span) ||
		    !find_json_member_span(json_sv, "tensors", tens_span)) {
			set_err(err, "failed to locate meta.tensor_sha256 / tensors spans in FITQ "
			             "header");
			return -EINVAL;
		}
		CC_SHA256_CTX wctx;
		CC_SHA256_Init(&wctx);
		static constexpr std::string_view kPre = "{\"tensor_sha256\":";
		static constexpr std::string_view kMid = ",\"tensors\":";
		static constexpr std::string_view kSuf = "}";
		sha256_update_large(wctx, reinterpret_cast<const uint8_t *>(kPre.data()),
		                    kPre.size());
		sha256_update_large(wctx, reinterpret_cast<const uint8_t *>(tsha_span.data()),
		                    tsha_span.size());
		sha256_update_large(wctx, reinterpret_cast<const uint8_t *>(kMid.data()),
		                    kMid.size());
		sha256_update_large(wctx, reinterpret_cast<const uint8_t *>(tens_span.data()),
		                    tens_span.size());
		sha256_update_large(wctx, reinterpret_cast<const uint8_t *>(kSuf.data()),
		                    kSuf.size());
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
			if (!get_strict_u64(kv.second.find("bytes"), fbytes) || !shv ||
			    !shv->is_string() || !is_hex64_lower(shv->as_string())) {
				set_err(err, "malformed bytes/sha256 in meta.source_files['" +
				                     kv.first + "']");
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
	const uint8_t *payload_ptr = mapped_ + ctx.payload_base;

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
		const JsonValue *kv_kind = tkv.second.find("kind");
		const JsonValue *kv_role = tkv.second.find("role");
		const JsonValue *kv_shape = tkv.second.find("shape");
		const JsonValue *kv_parts = tkv.second.find("parts");
		if (!kv_kind || !kv_kind->is_string() || !kv_role || !kv_role->is_string() ||
		    !kv_shape || !kv_shape->is_array() || !kv_parts || !kv_parts->is_object() ||
		    kv_parts->as_object().empty()) {
			set_err(err, "missing or invalid common keys on record '" + tname + "'");
			return -EINVAL;
		}
		if (const JsonValue *lv = tkv.second.find("layer")) {
			if (!lv->is_int()) {
				set_err(err, "non-integer 'layer' on record '" + tname + "'");
				return -EINVAL;
			}
		}

		FitqStore::ParsedRecord pr{};
		pr.obj = &robj;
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
				set_err(err, "malformed part '" + pkv.first + "' on record '" +
				                     tname + "'");
				return -EINVAL;
			}
			uint64_t off = 0u, len = 0u;
			if (!get_strict_u64(&pkv.second.as_array()[0], off) ||
			    !get_strict_u64(&pkv.second.as_array()[1], len) || len == 0u) {
				set_err(err, "invalid part offset/length on '" + tname + "." +
				                     pkv.first + "'");
				return -EINVAL;
			}
			const uint64_t expected_off =
				first_part ? 0u : ((cursor + 63u) & ~uint64_t{63u});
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
			cursor = off + len;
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

} /* namespace cinder */
