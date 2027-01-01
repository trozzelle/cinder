/*
 * Cinder: formats/fitq/internal/fitq_store_internal.h
 *
 * Private shared helpers and OpenCtx/ParsedRecord definitions for
 * src/formats/fitq/. Never include outside src/formats/fitq/.
 */
#ifndef CINDER_FORMATS_FITQ_STORE_INTERNAL_H
#define CINDER_FORMATS_FITQ_STORE_INTERNAL_H

#include "base/json.h"
#include "formats/fitq_store.h"
#include "quant/ggml_dequant.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cinder::fitq_detail
{

inline constexpr uint64_t kMaxFitqHeaderBytes = 128ull * 1024ull * 1024ull;
inline constexpr uint64_t kU32Max = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline bool starts_with(std::string_view s, std::string_view pre)
{
	return s.size() >= pre.size() && s.substr(0u, pre.size()) == pre;
}

inline bool ends_with(std::string_view s, std::string_view suf)
{
	return s.size() >= suf.size() && s.substr(s.size() - suf.size()) == suf;
}

inline bool mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

inline bool is_pow2_u64(uint64_t v)
{
	return v != 0u && (v & (v - 1u)) == 0u;
}

inline uint32_t log2_pow2_u32(uint32_t v)
{
	uint32_t k = 0u;
	while ((1u << k) < v)
		k++;
	return k;
}

inline bool is_hex64_lower(std::string_view s)
{
	if (s.size() != 64u)
		return false;
	for (char c : s) {
		if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
			return false;
	}
	return true;
}

inline bool check_unused_sign_bits_zero(const uint8_t *data, uint64_t n)
{
	const uint64_t rem = n & 31u;
	if (rem == 0u)
		return true;
	const uint64_t last_word_idx = n >> 5;
	const uint32_t last_word = read_u32_le(data + last_word_idx * 4u);
	const uint32_t valid_mask = (1u << rem) - 1u;
	return (last_word & ~valid_mask) == 0u;
}

inline bool check_fp16_scales_finite_nonzero(const uint8_t *data, uint64_t n)
{
	for (uint64_t i = 0u; i < n; i++) {
		const float v = f16_to_f32(read_u16_le(data + i * 2u));
		if (!std::isfinite(v) || v == 0.0f)
			return false;
	}
	return true;
}

inline bool check_record_allowed_keys(const JsonValue::Object &obj,
                                      const std::set<std::string_view> &allowed)
{
	for (const auto &kv : obj) {
		if (allowed.find(kv.first) == allowed.end())
			return false;
	}
	return true;
}

/* Parse a strict non-negative integer from a JSON value (rejects floats). */
inline bool get_strict_u64(const JsonValue *v, uint64_t &out)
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
inline bool get_strict_real(const JsonValue *v, double &out)
{
	if (!v || v->type() != JsonValue::Type::Number)
		return false;
	out = v->as_double(0.0);
	return std::isfinite(out);
}

struct PartSlice {
	const uint8_t *data = nullptr;
	uint64_t off = 0u;
	uint64_t nbytes = 0u;
};

struct SignRecord {
	uint32_t n = 0u;
	uint32_t block = 0u;
	const uint8_t *data = nullptr;
	size_t nbytes = 0u;
};

struct ExpertBucketKey {
	uint32_t layer = 0u;
	std::string kind; /* "gate_up" or "down" */
	bool operator<(const ExpertBucketKey &o) const
	{
		if (layer != o.layer)
			return layer < o.layer;
		return kind < o.kind;
	}
};

struct MetaNames {
	std::string layers;
	std::string experts;
	std::string embedding;
	std::string head;
};

int read_fitq_sidecar_file(const std::string &path, uint64_t max_bytes, bool &exists_out,
                           std::string &out, std::string *err);

} /* namespace cinder::fitq_detail */

namespace cinder
{

struct FitqStore::ParsedRecord {
	const JsonValue::Object *obj = nullptr;
	std::string kind;
	std::string role;
	std::vector<uint64_t> shape;
	std::map<std::string, fitq_detail::PartSlice> parts;
};

struct FitqStore::OpenCtx {
	std::string file_path;
	bool verify_payload = true;
	JsonValue root;
	const JsonValue *meta_v = nullptr;
	const JsonValue *tens_v = nullptr;
	const JsonValue *tsha_v = nullptr;
	fitq_detail::MetaNames names{};
	uint64_t payload_base = 0u;
	std::map<std::string, FitqStore::ParsedRecord> parsed_records;
	std::unordered_map<std::string, fitq_detail::SignRecord> signs_map;
	std::map<fitq_detail::ExpertBucketKey, std::map<uint32_t, FitqMatrixSrc>> expert_buckets;
	std::map<uint32_t, std::vector<uint64_t>> ple_mult_by_layer;
	std::map<uint32_t, std::vector<uint32_t>> ple_off_by_layer;
	std::map<uint32_t, std::vector<uint32_t>> ple_vsz_by_layer;
};

} /* namespace cinder */

#endif /* CINDER_FORMATS_FITQ_STORE_INTERNAL_H */
