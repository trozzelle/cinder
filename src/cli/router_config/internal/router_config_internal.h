/*
 * Cinder CLI: src/cli/router_config/internal/router_config_internal.h
 *
 * Private shared helpers and validation declarations for src/cli/router_config/.
 * Never include outside src/cli/.
 */
#ifndef CINDER_CLI_ROUTER_CONFIG_INTERNAL_H
#define CINDER_CLI_ROUTER_CONFIG_INTERNAL_H

#include "cli/cinder_router_config.h"
#include "cli/cinder_toml.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder::cli::router_cfg_detail
{

inline constexpr const char *kNameRule = "names must be 1-256 printable ASCII characters without "
					 "whitespace or ':' and must not start with '-'";

inline constexpr const char *kAutoPolicyExpect =
	"one of hip-first, metal-first, unified-first, metal-only, prefill-first";

inline char to_lower(char c)
{
	return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline std::string shorten(const std::string &s)
{
	constexpr size_t kMax = 64u;
	return s.size() <= kMax ? s : s.substr(0u, kMax) + "...";
}

inline bool valid_name(std::string_view s)
{
	if (s.empty() || s.size() > 256u || s.front() == '-')
		return false;
	for (unsigned char c : s) {
		if (c <= 0x20u || c >= 0x7Fu || c == ':')
			return false;
	}
	return true;
}

/* Cache ids may legitimately contain ':' (owner/repo:quant); still require addressable text. */
inline bool addressable_cache_id(const std::string &id)
{
	if (id.empty() || id.size() > 256u || id.front() == '-')
		return false;
	for (unsigned char c : id) {
		if (c <= 0x20u || c >= 0x7Fu)
			return false;
	}
	return true;
}

struct Diag {
	std::string source;
	std::string *err = nullptr;

	int fail(int line, const std::string &msg, int rc = -EINVAL) const
	{
		if (err)
			*err = (line > 0) ? source + ":" + std::to_string(line) + ": " + msg
			                  : source + ": " + msg;
		return rc;
	}
};

struct LoadCtx {
	std::string config_dir; /* absolute directory of router.toml ("" without a file) */
	std::string models_dir;
	bool allow_auto_pull = false;
};

/* Name -> line of its definition, shared across all models to catch duplicates. */
using RouteLines = std::map<std::string, int>;

std::string canonical_or_same(const std::string &p);
std::string normalize_lexical(const std::string &path);

int get_string(const Diag &d, const TomlTable &t, const char *key, std::string &out, bool &present);
int get_bool(const Diag &d, const TomlTable &t, const char *key, bool &out, bool &present);
int get_uint(const Diag &d, const TomlTable &t, const char *key, int64_t lo, int64_t hi,
             uint32_t &out, bool &present);
int get_double(const Diag &d, const TomlTable &t, const char *key, double lo, double hi,
               double &out, bool &present);
int get_int(const Diag &d, const TomlTable &t, const char *key, int64_t lo, int64_t hi,
            int32_t &out, bool &present);
int get_double_open_lo(const Diag &d, const TomlTable &t, const char *key, double lo, double hi,
                       double &out, bool &present);
int get_spec_uint(const Diag &d, const TomlTable &t, const char *key, const char *flag,
                  uint32_t &out, bool &present);
int get_spec_double(const Diag &d, const TomlTable &t, const char *key, const char *flag,
                    double &out, bool &present);
int get_duration(const Diag &d, const TomlTable &t, const char *key, uint32_t &out, bool &present);

/* Enum-like string keys: the message names the accepted spellings. */
template <typename T, typename ParseFn>
int get_enum(const Diag &d, const TomlTable &t, const char *key, const char *expected,
             ParseFn parse, T &out, bool &present)
{
	present = false;
	const TomlValue *v = t.find(key);
	if (!v)
		return 0;
	if (!v->is_string() || !parse(v->str, out))
		return d.fail(v->line, std::string("'") + key + "' must be " + expected);
	present = true;
	return 0;
}

const std::pair<const std::string, TomlValue> *
find_unknown_key(const TomlTable &t, std::initializer_list<const char *> allowed);
int reject_unknown_keys(const Diag &d, const TomlTable &t,
                        std::initializer_list<const char *> allowed, const std::string &where);
int register_name(const Diag &d, RouteLines &routes, const std::string &name, int line);
int resolve_model_ref(const Diag &d, int line, const char *what, const std::string &ref,
                      const LoadCtx &ctx, std::string &out_path, bool &pending);

bool parse_weights_name(const std::string &s, std::string &out);
bool parse_moe_cold_tier_str(const std::string &s, std::string &out);

int parse_extra_args(const Diag &d, const TomlTable &t, std::vector<std::string> &out);
int parse_profiles(const Diag &d, const TomlValue &pv, std::vector<RouterProfile> &out);
int parse_model_entry(const Diag &d, const TomlTable &t, const LoadCtx &ctx, RouteLines &routes,
                      RouterModelConfig &m);

} /* namespace cinder::cli::router_cfg_detail */

#endif /* CINDER_CLI_ROUTER_CONFIG_INTERNAL_H */
