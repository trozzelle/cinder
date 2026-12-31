/*
 * Cinder: text/grammar/internal/grammar_internal.h
 *
 * Internal shared constants, decimal/number helpers, and JSON Schema helpers
 * across the split grammar translation units.
 */
#ifndef CINDER_TEXT_GRAMMAR_INTERNAL_H
#define CINDER_TEXT_GRAMMAR_INTERNAL_H

#include "base/json.h"
#include "text/grammar.h"
#include "text/grammar_utf8.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace cinder::grammar_internal
{

inline constexpr uint32_t kMaxTopsPerState = 1024u;
inline constexpr uint32_t kMaxExpandDepth = 2048u;
inline constexpr size_t kCompactThreshold = size_t{1} << 16;

void set_err(std::string *err, const std::string &msg);
ByteSet digit_set();
ByteSet range_set(uint8_t lo, uint8_t hi);
ByteSet json_string_safe_set();

/* Decimal & numeric schema helpers */
inline constexpr uint64_t kMaxIntMagnitude = 9999999999999999ull;  /* 16 digits */
inline constexpr uint64_t kMaxDecimalIntMag = 9000000000000000ull; /* 9e15 */
inline constexpr uint32_t kMaxBoundFracDigits = 12u;
inline constexpr uint32_t kMaxOutputFracDigits = 16u;
inline constexpr uint32_t kMaxMultipleOfP = 1000u;
inline constexpr uint32_t kMaxMultipleOfS = 6u;
inline constexpr int64_t kMaxEnumMultiples = 2048;

struct DecimalBound {
	bool neg = false;
	uint64_t ip = 0u; /* integer part magnitude (0..kMaxDecimalIntMag) */
	std::string frac; /* fractional digits without trailing zeros */
};

bool is_annotation_key(const std::string &k);
bool is_unsupported_key(const std::string &k, const JsonValue &v);
bool is_implicitly_open_object(const JsonValue *s);
bool parse_nonneg_int(const JsonValue &v, int64_t &out);
std::string escape_json_string(std::string_view s);
std::string repeat_char(char c, size_t n);

void int_range(GrammarBuilder &b, bool has_lo, int64_t lo, bool has_hi, int64_t hi,
               std::vector<GrammarBuilder::Seq> &out);
bool json_number_to_i64(const JsonValue &v, bool ceil_mode, int64_t &out);
int json_number_to_decimal(const JsonValue &v, DecimalBound &out, uint32_t max_frac_digits);
int cmp_decimal_mag(uint64_t ip_a, const std::string &fa, uint64_t ip_b, const std::string &fb);
int cmp_decimal(const DecimalBound &a, const DecimalBound &b);
void emit_decimal_mag_range(GrammarBuilder &b, bool neg, uint64_t a_ip, const std::string &a_frac,
                            bool a_strict, bool has_b, uint64_t b_ip, const std::string &b_frac,
                            bool b_strict, std::vector<GrammarBuilder::Seq> &out);
int parse_multiple_of(const JsonValue &v, uint32_t &p_out, uint32_t &s_out, std::string &err_out);

int64_t ceil_div_i64(int64_t a, int64_t d);
int64_t floor_div_i64(int64_t a, int64_t d);
__int128 ceil_div_i128(__int128 a, __int128 d);
__int128 floor_div_i128(__int128 a, __int128 d);
uint32_t opt_zero_frac_rule(GrammarBuilder &b);
std::vector<uint32_t> build_int_mod_dfa(GrammarBuilder &b, uint32_t d,
                                        const std::vector<uint32_t> &end_rules,
                                        const std::vector<uint8_t> &can_accept_bare);
void build_frac_mod_dfa(GrammarBuilder &b, uint32_t p, uint32_t s, uint32_t p_int,
                        std::vector<uint32_t> &frac_entry, uint32_t *frac_nonzero_zero = nullptr);
bool compile_frac_mod_bounded(GrammarBuilder &b, uint32_t p, uint32_t s, uint32_t r_start,
                              const std::string &lo_frac, bool has_hi, const std::string &hi_frac,
                              bool require_nonzero, uint32_t &out_rule);
void emit_nonneg_range_mod(GrammarBuilder &b, uint64_t a, uint64_t hi, uint32_t d, bool neg_prefix,
                           const std::vector<uint32_t> &end_rules,
                           const std::vector<uint8_t> &accept_bare,
                           std::vector<GrammarBuilder::Seq> &out);
uint32_t decimal_set_rule(GrammarBuilder &b,
                          std::vector<std::tuple<std::string, bool, uint32_t>> items);
std::tuple<std::string, bool, uint32_t> format_scaled_decimal(__int128 val, uint32_t s);
DecimalBound scaled_to_decimal_bound(__int128 val, uint32_t s);

/* JSON Schema type / literal helpers */
std::vector<std::string> schema_types(const JsonValue &t);
bool is_lower_bound_key(const std::string &k);
bool is_upper_bound_key(const std::string &k);
bool json_values_equal(const JsonValue &a, const JsonValue &b);
size_t utf8_codepoint_len(std::string_view s);
std::vector<std::string> infer_schema_types(const JsonValue &schema);
std::vector<std::string> schema_possible_types(const JsonValue &schema);
bool is_forbid_contradiction(const JsonValue &m, const std::string &forbid_key);
bool json_value_has_type(const JsonValue &v, const std::vector<std::string> &types);

/* Object entry sequence / DP compiler (shared between schema_object.cpp and schema_object_dp.cpp) */
struct ObjectEntriesSpec {
	const std::vector<GrammarBuilder::Seq> &kv;
	const std::vector<uint8_t> &key_req;
	const std::vector<int> &dep_bit;
	const std::vector<uint16_t> &must_on_take;
	const std::vector<uint16_t> &forbid_on_skip;
	bool has_dep = false;
	int64_t min_props = 0;
	int64_t max_props = -1;
	bool has_max_props = false;
	bool has_extra = false;
	uint32_t extra_entry_rule = 0u;
	GElem ws;
	const GrammarBuilder::Seq &sep;
};

int compile_object_entries(GrammarBuilder &b, const ObjectEntriesSpec &spec,
                           GrammarBuilder::Seq &out, bool &unsat, std::string &err_msg);

} /* namespace cinder::grammar_internal */

#endif /* CINDER_TEXT_GRAMMAR_INTERNAL_H */
