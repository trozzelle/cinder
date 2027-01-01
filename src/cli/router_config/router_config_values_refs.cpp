/*
 * Cinder CLI: src/cli/router_config/router_config_values_refs.cpp
 *
 * Typed TOML getters, enum/role/duration parsers, cached model lookup, and
 * model reference resolution for `router.toml`.
 */

#include "cli/cinder_router_config.h"
#include "cli/router_config/internal/router_config_internal.h"
#include "cli/cinder_models.h"
#include "cli/cinder_toml.h"
#include "core/engine_config.h"
#include "core/engine_options.h"
#include "fit/quant_isq.h"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace cinder::cli
{
namespace
{

using router_cfg_detail::to_lower;

std::string fmt_num(double v)
{
	char buf[40];
	std::snprintf(buf, sizeof(buf), "%.15g", v);
	return buf;
}

bool path_exists(const std::string &p)
{
	struct stat st{};
	return ::stat(p.c_str(), &st) == 0;
}

std::string lower_ascii(std::string s)
{
	for (char &c : s)
		c = to_lower(c);
	return s;
}

/* Entry path of the cached model called `name`: exact id or cache directory name, then the same
 * case-insensitively, then - for a name without ":quant" - the only cached quant of that repo. */
std::string match_cached_name(const std::vector<CachedModel> &cached, const std::string &name)
{
	for (const auto &c : cached) {
		if (c.id == name || c.dir_name == name)
			return c.entry_path;
	}
	const std::string lc = lower_ascii(name);
	for (const auto &c : cached) {
		if (lower_ascii(c.id) == lc || lower_ascii(c.dir_name) == lc)
			return c.entry_path;
	}
	if (name.find(':') != std::string::npos)
		return {};
	const std::string prefix = lc + ":";
	const CachedModel *only = nullptr;
	size_t quants = 0u;
	for (const auto &c : cached) {
		if (lower_ascii(c.id).rfind(prefix, 0u) == 0u) {
			only = &c;
			++quants;
		}
	}
	return quants == 1u ? only->entry_path : std::string();
}

/*
 * Cached checkpoint for a bare reference, looked up in models_dir only: unlike the `cinder` CLI,
 * the router never tries the reference as a path relative to its working directory, which has
 * nothing to do with the config. Cached ids match as elsewhere (exact, case-insensitive, an
 * unambiguous quant, a ".gguf" suffix on the quant ignored); an "@rev" pin matches only a copy
 * pulled at exactly that revision.
 */
std::string find_cached_model(const std::string &models_dir, const std::string &ref)
{
	const std::vector<CachedModel> cached = list_cached_models(models_dir);
	if (std::string hit = match_cached_name(cached, ref); !hit.empty())
		return hit;
	std::string repo, rev, quant;
	if (!parse_hf_model_ref(ref, repo, rev, quant))
		return {};
	if (quant.size() > 5u && lower_ascii(quant.substr(quant.size() - 5u)) == ".gguf")
		quant.resize(quant.size() - 5u);
	const std::string base = quant.empty() ? repo : repo + ":" + quant;
	if (rev.empty())
		return base != ref ? match_cached_name(cached, base) : std::string();

	const std::string want = lower_ascii(base);
	const std::string prefix = lower_ascii(repo) + ":";
	const CachedModel *only = nullptr;
	size_t quants = 0u;
	for (const auto &c : cached) {
		const std::string id = lower_ascii(c.id);
		if (c.revision == rev && id == want)
			return c.entry_path;
		if (quant.empty() && id.rfind(prefix, 0u) == 0u) {
			++quants;
			if (c.revision == rev)
				only = &c;
		}
	}
	return quants == 1u && only ? only->entry_path : std::string();
}

} /* namespace */

namespace router_cfg_detail
{

std::string canonical_or_same(const std::string &p)
{
	char *real = ::realpath(p.c_str(), nullptr);
	if (!real)
		return p;
	std::string out = real;
	std::free(real);
	return out;
}

/* Collapses "." and ".." segments of an absolute path without touching the filesystem. */
std::string normalize_lexical(const std::string &path)
{
	std::vector<std::string> parts;
	size_t i = 0u;
	while (i <= path.size()) {
		size_t j = path.find('/', i);
		if (j == std::string::npos)
			j = path.size();
		const std::string seg = path.substr(i, j - i);
		if (seg == "..") {
			if (!parts.empty())
				parts.pop_back();
		} else if (!seg.empty() && seg != ".") {
			parts.push_back(seg);
		}
		i = j + 1u;
	}
	std::string out;
	for (const auto &p : parts)
		out += "/" + p;
	return out.empty() ? "/" : out;
}

int get_string(const Diag &d, const TomlTable &t, const char *key, std::string &out, bool &present)
{
	present = false;
	const TomlValue *v = t.find(key);
	if (!v)
		return 0;
	if (!v->is_string())
		return d.fail(v->line, std::string("'") + key + "' must be a string");
	out = v->str;
	present = true;
	return 0;
}

int get_bool(const Diag &d, const TomlTable &t, const char *key, bool &out, bool &present)
{
	present = false;
	const TomlValue *v = t.find(key);
	if (!v)
		return 0;
	if (!v->is_bool())
		return d.fail(v->line, std::string("'") + key + "' must be a boolean");
	out = v->b;
	present = true;
	return 0;
}

int get_uint(const Diag &d, const TomlTable &t, const char *key, int64_t lo, int64_t hi,
             uint32_t &out, bool &present)
{
	present = false;
	const TomlValue *v = t.find(key);
	if (!v)
		return 0;
	if (!v->is_int() || v->i < lo || v->i > hi) {
		return d.fail(v->line, std::string("'") + key + "' must be an integer between " +
		                               std::to_string(lo) + " and " + std::to_string(hi));
	}
	out = static_cast<uint32_t>(v->i);
	present = true;
	return 0;
}

int get_double(const Diag &d, const TomlTable &t, const char *key, double lo, double hi,
               double &out, bool &present)
{
	present = false;
	const TomlValue *v = t.find(key);
	if (!v)
		return 0;
	if (!v->is_number() || !std::isfinite(v->as_double()) || v->as_double() < lo ||
	    v->as_double() > hi) {
		return d.fail(v->line, std::string("'") + key + "' must be a number between " +
		                               fmt_num(lo) + " and " + fmt_num(hi));
	}
	out = v->as_double();
	present = true;
	return 0;
}

int get_int(const Diag &d, const TomlTable &t, const char *key, int64_t lo, int64_t hi,
            int32_t &out, bool &present)
{
	present = false;
	const TomlValue *v = t.find(key);
	if (!v)
		return 0;
	if (!v->is_int() || v->i < lo || v->i > hi) {
		return d.fail(v->line, std::string("'") + key + "' must be an integer between " +
		                               std::to_string(lo) + " and " + std::to_string(hi));
	}
	out = static_cast<int32_t>(v->i);
	present = true;
	return 0;
}

int get_double_open_lo(const Diag &d, const TomlTable &t, const char *key, double lo, double hi,
                       double &out, bool &present)
{
	present = false;
	const TomlValue *v = t.find(key);
	if (!v)
		return 0;
	if (!v->is_number() || !std::isfinite(v->as_double()) || v->as_double() <= lo ||
	    v->as_double() > hi) {
		return d.fail(v->line, std::string("'") + key + "' must be a number greater than " +
		                               fmt_num(lo) + " and at most " + fmt_num(hi));
	}
	out = v->as_double();
	present = true;
	return 0;
}

int get_spec_uint(const Diag &d, const TomlTable &t, const char *key, const char *flag,
                  uint32_t &out, bool &present)
{
	present = false;
	const TomlValue *v = t.find(key);
	if (!v)
		return 0;
	const EngineOptionSpec *spec = find_engine_option_spec(flag);
	if (!spec || !spec->int_bounds.has_bounds)
		return d.fail(v->line, std::string("internal error: missing schema bounds for '") +
		                               key + "'");
	if (!v->is_int() || !check_option_int_bounds(*spec, v->i))
		return d.fail(v->line, format_option_int_bounds_error(key, *spec));
	out = static_cast<uint32_t>(v->i);
	present = true;
	return 0;
}

int get_spec_double(const Diag &d, const TomlTable &t, const char *key, const char *flag,
                    double &out, bool &present)
{
	present = false;
	const TomlValue *v = t.find(key);
	if (!v)
		return 0;
	const EngineOptionSpec *spec = find_engine_option_spec(flag);
	if (!spec || !spec->float_bounds.has_bounds)
		return d.fail(v->line, std::string("internal error: missing schema bounds for '") +
		                               key + "'");
	if (!v->is_number() || !check_option_float_bounds(*spec, v->as_double()))
		return d.fail(v->line, format_option_float_bounds_error(key, *spec));
	out = v->as_double();
	present = true;
	return 0;
}

int get_duration(const Diag &d, const TomlTable &t, const char *key, uint32_t &out, bool &present)
{
	present = false;
	const TomlValue *v = t.find(key);
	if (!v)
		return 0;
	if (v->is_int()) {
		if (v->i < 0 || v->i > static_cast<int64_t>(UINT32_MAX)) {
			return d.fail(v->line, std::string("'") + key + "' must be between 0 and " +
			                               std::to_string(UINT32_MAX) + " seconds");
		}
		out = static_cast<uint32_t>(v->i);
		present = true;
		return 0;
	}
	if (!v->is_string()) {
		return d.fail(v->line, std::string("'") + key +
		                               "' must be a duration string (off, 90s, 10m, 1.5h) "
		                               "or an integer number of seconds");
	}
	if (!parse_duration_sec(v->str, out)) {
		return d.fail(v->line, "invalid duration \"" + v->str + "\" for '" + key +
		                               "' (expected off, N, Ns, Nm or Nh)");
	}
	present = true;
	return 0;
}

/* Smallest-line key of `t` that is not in `allowed`, or nullptr. */
const std::pair<const std::string, TomlValue> *
find_unknown_key(const TomlTable &t, std::initializer_list<const char *> allowed)
{
	const std::pair<const std::string, TomlValue> *worst = nullptr;
	for (const auto &kv : t.entries) {
		bool known = false;
		for (const char *a : allowed) {
			if (kv.first == a) {
				known = true;
				break;
			}
		}
		if (!known && (!worst || kv.second.line < worst->second.line))
			worst = &kv;
	}
	return worst;
}

int reject_unknown_keys(const Diag &d, const TomlTable &t,
                        std::initializer_list<const char *> allowed, const std::string &where)
{
	if (const auto *bad = find_unknown_key(t, allowed))
		return d.fail(bad->second.line, "unknown key '" + bad->first + "' in " + where);
	return 0;
}

int register_name(const Diag &d, RouteLines &routes, const std::string &name, int line)
{
	auto [it, inserted] = routes.emplace(name, line);
	if (!inserted) {
		return d.fail(line, "duplicate model name '" + shorten(name) +
		                            "' (already defined on line " +
		                            std::to_string(it->second) + ")");
	}
	return 0;
}

bool parse_weights_name(const std::string &s, std::string &out)
{
	IsqOptions opts{};
	if (!parse_isq_option(s, opts))
		return false;
	out = isq_options_label(opts);
	return true;
}

bool parse_moe_cold_tier_str(const std::string &s, std::string &out)
{
	MoeColdTier tier{};
	if (!cinder::parse_moe_cold_tier_name(s, tier))
		return false;
	out = moe_cold_tier_name(tier);
	return true;
}

/*
 * Resolve a `model` / `draft_model` / `mtp_model` / `dflash2_model` value to a checkpoint path:
 *   `/abs`, `~/x`, `./x`, `../x`  -> that local path (relative ones against the config directory)
 *   anything else                 -> a path next to router.toml, else a cached model id (never a
 *                                    path relative to the working directory)
 * Uncached Hugging Face references fail with the `cinder pull` command, or (auto-pull) are
 * accepted and reported through `pending`.
 */
int resolve_model_ref(const Diag &d, int line, const char *what, const std::string &ref,
                      const LoadCtx &ctx, std::string &out_path, bool &pending)
{
	out_path.clear();
	pending = false;
	if (ref.empty())
		return d.fail(line, std::string("'") + what + "' must not be empty");

	const bool is_abs = ref.front() == '/';
	const bool is_home = ref == "~" || ref.rfind("~/", 0u) == 0u;
	const bool is_dot = ref == "." || ref == ".." || ref.rfind("./", 0u) == 0u ||
	                    ref.rfind("../", 0u) == 0u;
	if (is_abs || is_home || is_dot) {
		std::string composed;
		if (is_abs) {
			composed = ref;
		} else if (is_home) {
			const char *home = std::getenv("HOME");
			if (!home || home[0] == '\0')
				return d.fail(
					line,
					std::string(what) + " '" + ref +
						"': cannot expand '~' because $HOME is not set");
			composed = std::string(home) + ref.substr(1u);
		} else {
			composed = (ctx.config_dir.empty() ? std::string(".") : ctx.config_dir) +
			           "/" + ref;
		}
		if (composed.front() != '/') {
			char *cwd = ::realpath(".", nullptr);
			if (cwd) {
				composed = std::string(cwd) + "/" + composed;
				std::free(cwd);
			}
		}
		const std::string norm = normalize_lexical(composed);
		if (!path_exists(norm)) {
			return d.fail(line,
			              std::string(what) + " '" + ref +
			                      "' does not exist (resolved to '" + norm + "')",
			              -ENOENT);
		}
		out_path = canonical_or_same(norm);
		return 0;
	}

	if (!ctx.config_dir.empty()) {
		const std::string next_to_config = normalize_lexical(ctx.config_dir + "/" + ref);
		if (path_exists(next_to_config)) {
			out_path = canonical_or_same(next_to_config);
			return 0;
		}
	}

	/* Cached ids (exact, case-insensitive, unambiguous quant) and `@rev` pins; never pulls. */
	const std::string resolved = find_cached_model(ctx.models_dir, ref);
	if (!resolved.empty()) {
		out_path = canonical_or_same(resolved);
		return 0;
	}

	std::string repo, rev, quant;
	if (parse_hf_model_ref(ref, repo, rev, quant)) {
		if (ctx.allow_auto_pull) {
			pending = true;
			return 0;
		}
		const std::string hint = "cinder pull " + repo +
		                         (rev.empty() ? std::string() : "@" + rev) +
		                         (quant.empty() ? std::string() : " --file " + quant);
		return d.fail(line,
		              std::string(what) + " '" + ref + "' is not cached; fetch it with: " +
		                      hint + " (or start the router with --auto-pull)",
		              -ENOENT);
	}
	return d.fail(line,
	              std::string(what) + " '" + ref +
	                      "' not found: it is not an existing path or a cached model id",
	              -ENOENT);
}

} /* namespace router_cfg_detail */

bool parse_router_role(std::string_view s, RouterModelRole &out_role)
{
	if (s == "auto") {
		out_role = RouterModelRole::Auto;
		return true;
	}
	if (s == "chat") {
		out_role = RouterModelRole::Chat;
		return true;
	}
	if (s == "embed") {
		out_role = RouterModelRole::Embed;
		return true;
	}
	if (s == "rerank") {
		out_role = RouterModelRole::Rerank;
		return true;
	}
	if (s == "stt" || s == "audio") {
		out_role = RouterModelRole::Stt;
		return true;
	}
	if (s == "tts") {
		out_role = RouterModelRole::Tts;
		return true;
	}
	return false;
}

const char *router_role_name(RouterModelRole role)
{
	switch (role) {
	case RouterModelRole::Auto:
		return "auto";
	case RouterModelRole::Chat:
		return "chat";
	case RouterModelRole::Embed:
		return "embed";
	case RouterModelRole::Rerank:
		return "rerank";
	case RouterModelRole::Stt:
		return "stt";
	case RouterModelRole::Tts:
		return "tts";
	}
	return "auto";
}

bool parse_duration_sec(std::string_view s, uint32_t &out_sec)
{
	size_t b = 0u;
	size_t e = s.size();
	while (b < e && (s[b] == ' ' || s[b] == '\t'))
		++b;
	while (e > b && (s[e - 1u] == ' ' || s[e - 1u] == '\t'))
		--e;
	std::string t(s.substr(b, e - b));
	for (char &c : t)
		c = to_lower(c);
	if (t.empty())
		return false;
	if (t == "off") {
		out_sec = 0u;
		return true;
	}

	uint64_t mult = 1u;
	bool has_unit = false;
	if (t.back() == 's' || t.back() == 'm' || t.back() == 'h') {
		mult = t.back() == 's' ? 1u : (t.back() == 'm' ? 60u : 3600u);
		has_unit = true;
		t.pop_back();
	}
	if (t.empty() || t.front() < '0' || t.front() > '9')
		return false;
	size_t p = 0u;
	while (p < t.size() && t[p] >= '0' && t[p] <= '9')
		++p;
	const size_t int_end = p;
	bool frac = false;
	if (p < t.size() && t[p] == '.') {
		frac = true;
		++p;
		const size_t fs = p;
		while (p < t.size() && t[p] >= '0' && t[p] <= '9')
			++p;
		if (p == fs)
			return false;
	}
	if (p != t.size() || (frac && !has_unit))
		return false;

	uint64_t total = 0u;
	if (!frac) {
		uint64_t v = 0u;
		for (size_t i = 0u; i < int_end; ++i) {
			v = v * 10u + static_cast<uint64_t>(t[i] - '0');
			if (v > UINT32_MAX)
				return false;
		}
		total = v * mult;
	} else {
		const double value = std::strtod(t.c_str(), nullptr);
		const double secs = value * static_cast<double>(mult);
		if (!(secs < static_cast<double>(UINT32_MAX) + 0.5))
			return false;
		total = static_cast<uint64_t>(std::llround(secs));
		if (total == 0u && value != 0.0)
			return false; /* would silently turn a duration into "off" */
	}
	if (total > UINT32_MAX)
		return false;
	out_sec = static_cast<uint32_t>(total);
	return true;
}

} /* namespace cinder::cli */
