/*
 * Cinder CLI: src/cli/router_config/router_config_load.cpp
 *
 * `extra_args`, `[models.profiles.*]`, `[router]` parsing, cache discovery,
 * `load_router_config`, and `<model>:<profile>` name resolution.
 */

#include "cli/cinder_router_config.h"
#include "cli/router_config/internal/router_config_internal.h"
#include "cli/cinder_models.h"
#include "cli/cinder_toml.h"
#include "base/log.h"
#include "base/net_socket.h"
#include "core/engine_config.h"
#include "core/engine_options.h"
#include "fit/model_fit.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder::cli
{
namespace
{

using router_cfg_detail::addressable_cache_id;
using router_cfg_detail::canonical_or_same;
using router_cfg_detail::Diag;
using router_cfg_detail::find_unknown_key;
using router_cfg_detail::get_bool;
using router_cfg_detail::get_double;
using router_cfg_detail::get_double_open_lo;
using router_cfg_detail::get_duration;
using router_cfg_detail::get_enum;
using router_cfg_detail::get_int;
using router_cfg_detail::get_spec_uint;
using router_cfg_detail::get_string;
using router_cfg_detail::get_uint;
using router_cfg_detail::kAutoPolicyExpect;
using router_cfg_detail::kNameRule;
using router_cfg_detail::LoadCtx;
using router_cfg_detail::normalize_lexical;
using router_cfg_detail::parse_model_entry;
using router_cfg_detail::parse_moe_cold_tier_str;
using router_cfg_detail::parse_weights_name;
using router_cfg_detail::reject_unknown_keys;
using router_cfg_detail::RouteLines;
using router_cfg_detail::shorten;
using router_cfg_detail::valid_name;

bool parse_reasoning_effort_name(std::string_view s, std::string &out)
{
	if (s == "none" || s == "minimal" || s == "low" || s == "medium" || s == "high") {
		out.assign(s.data(), s.size());
		return true;
	}
	return false;
}

int parse_router_table(const Diag &d, const TomlTable &t, const std::string &config_dir,
                       RouterConfig &cfg)
{
	if (int rc = reject_unknown_keys(d, t,
	                                 {"host",
	                                  "port",
	                                  "auto_policy",
	                                  "auto_disagg",
	                                  "discover_cache",
	                                  "keep_awake",
	                                  "max_loaded",
	                                  "idle_ttl",
	                                  "load_wait_timeout",
	                                  "shutdown_timeout",
	                                  "gpu_watchdog_sec",
	                                  "prefix_cache_disk_mb",
	                                  "prefix_cache_dir",
	                                  "prefix_cache_disk_writes_gb",
	                                  "kv_swap_ram_mb",
	                                  "kv_swap_disk_mb",
	                                  "kv_swap_dir",
	                                  "kv_swap_disk_writes_gb",
	                                  "cache_history_spacing",
	                                  "weights",
	                                  "moe_cache_gb",
	                                  "moe_cache_slots",
	                                  "moe_cold_tier",
	                                  "log_level",
	                                  "log_format",
	                                  "log_file",
	                                  "log_max_mb",
	                                  "log_backups",
	                                  "os_log",
	                                  "log_prompts",
	                                  "full_logging"},
	                                 "[router]"))
		return rc;

	bool present = false;
	if (const TomlValue *hv = t.find("host")) {
		bool ok = hv->is_string() && !hv->str.empty();
		if (ok) {
			for (unsigned char c : hv->str) {
				if (c <= 0x20u || c >= 0x7Fu)
					ok = false;
			}
		}
		if (!ok)
			return d.fail(hv->line,
			              "'host' must be a non-empty string without whitespace");
		if (hv->str.rfind("unix:", 0) == 0) {
			ListenEndpoint ep;
			std::string perr;
			if (parse_listen_endpoint(hv->str, 0u, ep, &perr) != 0)
				return d.fail(hv->line, "invalid 'host' unix socket: " + perr);
		}
		cfg.host = hv->str;
	}
	uint32_t u = 0u;
	if (int rc = get_spec_uint(d, t, "port", "--port", u, present))
		return rc;
	if (present)
		cfg.port = static_cast<uint16_t>(u);
	{
		AutoPolicy pol{};
		if (int rc = get_enum(d, t, "auto_policy", kAutoPolicyExpect,
		                      cinder::parse_auto_policy_name, pol, present))
			return rc;
		if (present)
			cfg.auto_policy = pol;
	}
	if (int rc = get_bool(d, t, "auto_disagg", cfg.auto_disagg, present))
		return rc;
	if (int rc = get_bool(d, t, "discover_cache", cfg.discover_cache, present))
		return rc;
	if (int rc = get_bool(d, t, "keep_awake", cfg.keep_awake, present))
		return rc;
	if (int rc = get_uint(d, t, "max_loaded", 1, 1024, u, present))
		return rc;
	if (present)
		cfg.max_loaded = u;
	if (int rc = get_duration(d, t, "idle_ttl", u, present))
		return rc;
	if (present)
		cfg.idle_ttl_sec = u;
	if (int rc = get_duration(d, t, "load_wait_timeout", u, present))
		return rc;
	if (present)
		cfg.load_wait_timeout_sec = u;
	if (int rc = get_duration(d, t, "shutdown_timeout", u, present))
		return rc;
	if (present)
		cfg.shutdown_timeout_sec = u;
	if (int rc = get_spec_uint(d, t, "gpu_watchdog_sec", "--gpu-watchdog-sec", u, present))
		return rc;
	if (present)
		cfg.gpu_watchdog_sec = u;
	if (int rc = get_spec_uint(d, t, "prefix_cache_disk_mb", "--prefix-cache-disk-mb", u,
	                           present))
		return rc;
	if (present)
		cfg.prefix_cache_disk_mb = u;
	if (int rc = get_spec_uint(d, t, "prefix_cache_disk_writes_gb",
	                           "--prefix-cache-disk-writes-gb", u, present))
		return rc;
	if (present)
		cfg.prefix_cache_disk_writes_gb = u;
	if (int rc = get_spec_uint(d, t, "cache_history_spacing", "--cache-history-spacing", u,
	                           present))
		return rc;
	if (present)
		cfg.cache_history_spacing = u;
	if (int rc = get_spec_uint(d, t, "kv_swap_ram_mb", "--kv-swap-ram-mb", u, present))
		return rc;
	if (present)
		cfg.kv_swap_ram_mb = u;
	if (int rc = get_spec_uint(d, t, "kv_swap_disk_mb", "--kv-swap-disk-mb", u, present))
		return rc;
	if (present)
		cfg.kv_swap_disk_mb = u;
	if (int rc = get_spec_uint(d, t, "kv_swap_disk_writes_gb", "--kv-swap-disk-writes-gb", u,
	                           present))
		return rc;
	if (present)
		cfg.kv_swap_disk_writes_gb = u;
	if (int rc = get_enum(d, t, "weights", "none, auto, q8_0, fp8, q4_0, mlx8, mlx4 or mxfp4",
	                      parse_weights_name, cfg.weights, present))
		return rc;
	{
		double x = 0.0;
		if (int rc = get_double(d, t, "moe_cache_gb", 0.0, 1048576.0, x, present))
			return rc;
		if (present)
			cfg.moe_cache_gb = x;
	}
	if (int rc = get_spec_uint(d, t, "moe_cache_slots", "--moe-cache-slots", u, present))
		return rc;
	if (present)
		cfg.moe_cache_slots = u;
	if (int rc = get_enum(d, t, "moe_cold_tier", "auto, gpu-stream or cpu",
	                      parse_moe_cold_tier_str, cfg.moe_cold_tier, present))
		return rc;
	if (const TomlValue *lv = t.find("log_level")) {
		log::LogLevel lvl = log::LogLevel::Info;
		if (!lv->is_string() || !log::parse_log_level(lv->str, lvl))
			return d.fail(lv->line,
			              "'log_level' must be one of: error, warn, info, debug");
		cfg.log.level = lvl;
	}
	if (const TomlValue *fv = t.find("log_format")) {
		log::LogFormat fmt = log::LogFormat::Text;
		if (!fv->is_string() || !log::parse_log_format(fv->str, fmt))
			return d.fail(fv->line, "'log_format' must be 'text' or 'json'");
		cfg.log.format = fmt;
	}
	if (const TomlValue *fpv = t.find("log_file")) {
		if (!fpv->is_string() || fpv->str.empty())
			return d.fail(fpv->line, "'log_file' must be a non-empty string");
		for (unsigned char c : fpv->str) {
			if (c < 0x20u || c == 0x7Fu)
				return d.fail(fpv->line,
				              "'log_file' must not contain control characters");
		}
		std::string p = fpv->str;
		if (p == "~" || p.rfind("~/", 0u) == 0u) {
			const char *home = std::getenv("HOME");
			if (!home || home[0] == '\0')
				return d.fail(
					fpv->line,
					"'log_file': cannot expand '~' because $HOME is not set");
			p = std::string(home) + p.substr(1u);
		} else if (p[0] != '/') {
			if (config_dir.empty())
				return d.fail(
					fpv->line,
					"'log_file' must be an absolute path or start with '~/'");
			p = normalize_lexical(config_dir + "/" + p);
		}
		cfg.log.file_path = std::move(p);
	}
	if (int rc = get_spec_uint(d, t, "log_max_mb", "--log-max-mb", u, present))
		return rc;
	if (present)
		cfg.log.max_file_mb = u;
	if (int rc = get_spec_uint(d, t, "log_backups", "--log-backups", u, present))
		return rc;
	if (present)
		cfg.log.max_backups = u;
	{
		bool b = false;
		if (int rc = get_bool(d, t, "os_log", b, present))
			return rc;
		if (present)
			cfg.log.os_log = b;
		if (int rc = get_bool(d, t, "log_prompts", b, present))
			return rc;
		if (present)
			cfg.log.log_prompts = b;
		if (int rc = get_bool(d, t, "full_logging", b, present))
			return rc;
		if (present)
			cfg.log.full_logging = b;
	}
	if (const TomlValue *pv = t.find("prefix_cache_dir")) {
		bool ok = pv->is_string() && !pv->str.empty();
		if (ok) {
			for (unsigned char c : pv->str) {
				if (c < 0x20u || c == 0x7Fu)
					ok = false;
			}
		}
		if (!ok) {
			return d.fail(pv->line, "'prefix_cache_dir' must be a non-empty string "
			                        "without control characters");
		}
		std::string dir = pv->str;
		if (dir == "~" || dir.rfind("~/", 0u) == 0u) {
			const char *home = std::getenv("HOME");
			if (!home || home[0] == '\0') {
				return d.fail(
					pv->line,
					"'prefix_cache_dir' '" + shorten(dir) +
						"': cannot expand '~' because $HOME is not set");
			}
			dir = std::string(home) + dir.substr(1u);
		} else if (dir[0] != '/') {
			if (config_dir.empty()) {
				return d.fail(
					pv->line,
					"'prefix_cache_dir' '" + shorten(dir) +
						"' must be an absolute path or start with '~/'");
			}
			dir = normalize_lexical(config_dir + "/" + dir);
		}
		cfg.prefix_cache_dir = std::move(dir);
	}
	if (const TomlValue *sv = t.find("kv_swap_dir")) {
		bool ok = sv->is_string() && !sv->str.empty();
		if (ok) {
			for (unsigned char c : sv->str) {
				if (c < 0x20u || c == 0x7Fu)
					ok = false;
			}
		}
		if (!ok) {
			return d.fail(sv->line, "'kv_swap_dir' must be a non-empty string without "
			                        "control characters");
		}
		std::string dir = sv->str;
		if (dir == "~" || dir.rfind("~/", 0u) == 0u) {
			const char *home = std::getenv("HOME");
			if (!home || home[0] == '\0') {
				return d.fail(
					sv->line,
					"'kv_swap_dir' '" + shorten(dir) +
						"': cannot expand '~' because $HOME is not set");
			}
			dir = std::string(home) + dir.substr(1u);
		} else if (dir[0] != '/') {
			if (config_dir.empty()) {
				return d.fail(
					sv->line,
					"'kv_swap_dir' '" + shorten(dir) +
						"' must be an absolute path or start with '~/'");
			}
			dir = normalize_lexical(config_dir + "/" + dir);
		}
		cfg.kv_swap_dir = std::move(dir);
	}
	return 0;
}

/* Appends cache entries that do not collide with an explicit route or checkpoint. */
void merge_cached_models(RouterConfig &cfg, RouteLines &routes)
{
	std::set<std::string> taken_paths;
	for (const auto &m : cfg.models) {
		if (!m.model_path.empty())
			taken_paths.insert(canonical_or_same(m.model_path));
	}
	for (const CachedModel &c : list_cached_models(cfg.models_dir)) {
		if (!addressable_cache_id(c.id) || routes.count(c.id) != 0u)
			continue;
		if (!taken_paths.insert(canonical_or_same(c.entry_path)).second)
			continue;
		RouterModelConfig m;
		m.id = c.id;
		m.model = c.id;
		m.model_path = c.entry_path;
		m.discovered = true;
		routes.emplace(c.id, 0);
		cfg.models.push_back(std::move(m));
	}
}

void apply_router_model_defaults(RouterConfig &cfg)
{
	/* [router] SSD prefix-cache cap is global across the shared directory so no single model can
	 * shrink another model's quota; individual models opt out via `prefix_cache_disk = false`. */
	for (RouterModelConfig &m : cfg.models) {
		if (m.weights.empty() && !cfg.weights.empty())
			m.weights = cfg.weights;
		if (!m.moe_cache_gb.has_value() && cfg.moe_cache_gb.has_value())
			m.moe_cache_gb = cfg.moe_cache_gb;
		if (!m.moe_cache_slots.has_value() && cfg.moe_cache_slots.has_value())
			m.moe_cache_slots = cfg.moe_cache_slots;
		if (m.moe_cold_tier.empty() && !cfg.moe_cold_tier.empty())
			m.moe_cold_tier = cfg.moe_cold_tier;
		if (!m.gpu_watchdog_sec.has_value() && cfg.gpu_watchdog_sec.has_value())
			m.gpu_watchdog_sec = cfg.gpu_watchdog_sec;
		const bool opted_out = m.prefix_cache_disk.has_value() && !*m.prefix_cache_disk;
		if (opted_out || cfg.prefix_cache_disk_mb == 0u) {
			m.prefix_cache_disk_mb = std::nullopt;
			m.prefix_cache_dir.clear();
			m.prefix_cache_disk_writes_gb = std::nullopt;
			m.cache_history_spacing = std::nullopt;
			continue;
		}
		m.prefix_cache_disk_mb = cfg.prefix_cache_disk_mb;
		if (!cfg.prefix_cache_dir.empty())
			m.prefix_cache_dir = cfg.prefix_cache_dir;
		m.prefix_cache_disk_writes_gb = cfg.prefix_cache_disk_writes_gb;
		if (!m.cache_history_spacing)
			m.cache_history_spacing = cfg.cache_history_spacing;
	}

	for (RouterModelConfig &m : cfg.models) {
		const bool opted_out = m.kv_swap_disk.has_value() && !*m.kv_swap_disk;
		if (opted_out || cfg.kv_swap_disk_mb == 0u) {
			m.kv_swap_ram_mb = std::nullopt;
			m.kv_swap_disk_mb = std::nullopt;
			m.kv_swap_dir.clear();
			m.kv_swap_disk_writes_gb = std::nullopt;
			continue;
		}
		m.kv_swap_ram_mb = cfg.kv_swap_ram_mb;
		m.kv_swap_disk_mb = cfg.kv_swap_disk_mb;
		if (!cfg.kv_swap_dir.empty())
			m.kv_swap_dir = cfg.kv_swap_dir;
		m.kv_swap_disk_writes_gb = cfg.kv_swap_disk_writes_gb;
	}
}

/* Absolute directory holding `toml_path` ("" for the empty path). */
std::string config_directory(const std::string &toml_path)
{
	if (toml_path.empty())
		return {};
	const size_t slash = toml_path.rfind('/');
	const std::string dir = slash == std::string::npos
	                                ? std::string(".")
	                                : (slash == 0u ? "/" : toml_path.substr(0u, slash));
	return canonical_or_same(dir);
}

} /* namespace */

namespace router_cfg_detail
{

int parse_extra_args(const Diag &d, const TomlTable &t, std::vector<std::string> &out)
{
	const TomlValue *v = t.find("extra_args");
	if (!v)
		return 0;
	if (!v->is_array())
		return d.fail(v->line, "'extra_args' must be an array of strings");
	for (size_t i = 0u; i < v->items.size(); ++i) {
		const TomlValue &item = v->items[i];
		if (!item.is_string())
			return d.fail(v->line, "'extra_args' must be an array of strings");
		/* A NUL would cut the flag short in the child's argv after it passed the check below (and
		 * no flag needs any other control character). */
		for (unsigned char c : item.str) {
			if (c < 0x20u || c == 0x7Fu) {
				return d.fail(
					v->line,
					"extra_args[" + std::to_string(i) +
						"] must not contain NUL or control characters");
			}
		}
		out.push_back(item.str);
	}
	/* Walk option boundaries by arity so option values (e.g. `--scope-dir --chat-template-file`)
	 * are never misidentified as flags; cinder-serve also requires two-token `--flag <value>`
	 * spellings for two_arg_extra options. */
	for (size_t i = 0u; i < out.size(); i = next_engine_serve_arg_index(out, i)) {
		const std::string &a = out[i];
		if (a.rfind("-", 0u) != 0u)
			continue;
		const size_t eq = a.find('=');
		const std::string flag = (eq != std::string::npos) ? a.substr(0u, eq) : a;
		const std::string_view lookup_flag =
			(flag == "-m") ? std::string_view("--model") : std::string_view(flag);
		const EngineOptionSpec *spec = find_engine_option_spec(lookup_flag);
		if (spec && spec->router_reserved) {
			if (!spec->router_toml_key.empty()) {
				return d.fail(v->line, "extra_args must not contain '" + flag +
				                               "': set it with the '" +
				                               std::string(spec->router_toml_key) +
				                               "' key instead");
			}
			return d.fail(v->line, "extra_args must not contain '" + flag +
			                               "': the router owns this flag");
		}
		if (!spec || !spec->two_arg_extra)
			continue;
		if (a.size() > spec->flag.size() && a[spec->flag.size()] == '=') {
			return d.fail(v->line, "extra_args must use two-token '" +
			                               std::string(spec->flag) +
			                               " <value>' form instead of '" +
			                               std::string(spec->flag) + "=...'");
		}
		if (i + 1u >= out.size()) {
			return d.fail(v->line,
			              "'" + a + "' in extra_args requires a following value");
		}
		EngineOptions tmp_opts{};
		std::string bind_err;
		bool handled = false;
		char prog[] = "router";
		std::string flag_tok = a;
		std::string val_tok = out[i + 1u];
		char *mini_argv[] = {prog, flag_tok.data(), val_tok.data()};
		int arg_idx = 1;
		const int rc = parse_bound_engine_flag(mini_argv[arg_idx], arg_idx, 3, mini_argv,
		                                       tmp_opts, handled, bind_err);
		if (spec->flag == "--target-gpu" || spec->flag == "--draft-gpu") {
			const GpuChoice parsed_gpu = (spec->flag == "--target-gpu")
			                                     ? tmp_opts.target_gpu
			                                     : tmp_opts.draft_gpu;
			if (rc != 0 || parsed_gpu == BackendKind::Cuda) {
				return d.fail(
					v->line,
					"invalid " + a + " value '" + out[i + 1u] +
						"' in 'extra_args' (expected cpu, metal or hip)");
			}
		} else if (spec->flag == "--prefill-chunk") {
			if (rc != 0) {
				return d.fail(v->line,
				              "invalid --prefill-chunk value '" + out[i + 1u] +
				                      "' in 'extra_args' (expected >= 0, 0 = auto, "
				                      "or auto:<N> with N >= 1)");
			}
		} else if (spec->flag == "--kv-pool-tokens") {
			if (rc != 0) {
				return d.fail(
					v->line,
					"invalid --kv-pool-tokens value '" + out[i + 1u] +
						"' in 'extra_args' (expected an integer >= 0)");
			}
		}
	}
	return 0;
}

int parse_profiles(const Diag &d, const TomlValue &pv, std::vector<RouterProfile> &out)
{
	if (!pv.is_table())
		return d.fail(
			pv.line,
			"'profiles' must be a table of profile tables ([models.profiles.<name>])");
	for (const auto &kv : pv.table.entries) {
		const std::string &name = kv.first;
		const TomlValue &pt = kv.second;
		if (!pt.is_table()) {
			return d.fail(pt.line, "profile '" + name +
			                               "' must be a table ([models.profiles." +
			                               name + "])");
		}
		if (!valid_name(name)) {
			return d.fail(pt.line,
			              "invalid profile name '" + shorten(name) + "': " + kNameRule);
		}
		const std::string where = "[models.profiles." + name + "]";
		if (int rc = reject_unknown_keys(d, pt.table,
		                                 {"enable_thinking", "temperature", "top_p",
		                                  "top_k", "min_p", "typical_p", "repeat_penalty",
		                                  "repeat_last_n", "max_tokens", "presence_penalty",
		                                  "frequency_penalty", "thinking_token_budget",
		                                  "reasoning_effort", "system_prompt"},
		                                 where))
			return rc;

		RouterProfile p;
		p.name = name;
		bool present = false;
		bool b = false;
		double x = 0.0;
		uint32_t u = 0u;
		int32_t s32 = 0;
		if (int rc = get_bool(d, pt.table, "enable_thinking", b, present))
			return rc;
		if (present)
			p.enable_thinking = b;
		if (int rc = get_double(d, pt.table, "temperature", 0.0, 2.0, x, present))
			return rc;
		if (present)
			p.temperature = x;
		if (int rc = get_double(d, pt.table, "top_p", 0.0, 1.0, x, present))
			return rc;
		if (present)
			p.top_p = x;
		if (int rc = get_uint(d, pt.table, "top_k", 0, static_cast<int64_t>(UINT32_MAX), u,
		                      present))
			return rc;
		if (present)
			p.top_k = u;
		if (int rc = get_double(d, pt.table, "min_p", 0.0, 1.0, x, present))
			return rc;
		if (present)
			p.min_p = x;
		if (int rc = get_double_open_lo(d, pt.table, "typical_p", 0.0, 1.0, x, present))
			return rc;
		if (present)
			p.typical_p = x;
		if (int rc = get_double_open_lo(d, pt.table, "repeat_penalty", 0.0, 10.0, x,
		                                present))
			return rc;
		if (present)
			p.repeat_penalty = x;
		if (int rc = get_int(d, pt.table, "repeat_last_n", -1, 4096, s32, present))
			return rc;
		if (present)
			p.repeat_last_n = s32;
		if (int rc = get_uint(d, pt.table, "max_tokens", 1,
		                      static_cast<int64_t>(UINT32_MAX), u, present))
			return rc;
		if (present)
			p.max_tokens = u;
		if (int rc = get_double(d, pt.table, "presence_penalty", -2.0, 2.0, x, present))
			return rc;
		if (present)
			p.presence_penalty = x;
		if (int rc = get_double(d, pt.table, "frequency_penalty", -2.0, 2.0, x, present))
			return rc;
		if (present)
			p.frequency_penalty = x;
		if (int rc = get_int(d, pt.table, "thinking_token_budget", -1,
		                     static_cast<int64_t>(INT32_MAX), s32, present))
			return rc;
		if (present)
			p.thinking_token_budget = s32;
		if (int rc = get_enum(d, pt.table, "reasoning_effort",
		                      "one of none, minimal, low, medium, high",
		                      parse_reasoning_effort_name, p.reasoning_effort, present))
			return rc;
		if (int rc = get_string(d, pt.table, "system_prompt", p.system_prompt, present))
			return rc;
		out.push_back(std::move(p));
	}
	return 0;
}

} /* namespace router_cfg_detail */

int load_router_config(const std::string &toml_path, const std::string &models_dir,
                       bool allow_auto_pull, RouterConfig &out, std::string *err)
{
	RouterConfig cfg;
	cfg.models_dir = models_dir;
	cfg.config_path = toml_path;
	if (const char *env = std::getenv("CINDER_AUTO_POLICY"); env && env[0] != '\0') {
		AutoPolicy pol{};
		if (parse_auto_policy(env, pol))
			cfg.auto_policy = pol;
	}
	if (const char *env_disagg = std::getenv("CINDER_AUTO_DISAGG");
	    env_disagg &&
	    (std::strcmp(env_disagg, "1") == 0 || std::strcmp(env_disagg, "true") == 0)) {
		cfg.auto_disagg = true;
	}

	TomlTable root;
	if (!toml_path.empty()) {
		if (int rc = parse_toml_file(toml_path, root, err))
			return rc;
	}
	const Diag d{toml_path.empty() ? std::string("router config") : toml_path, err};

	if (const auto *bad = find_unknown_key(root, {"router", "models"})) {
		return d.fail(bad->second.line, "unknown top-level key '" + bad->first +
		                                        "' (expected [router] and [[models]])");
	}
	LoadCtx ctx;
	ctx.config_dir = config_directory(toml_path);
	ctx.models_dir = models_dir;
	ctx.allow_auto_pull = allow_auto_pull;

	if (const TomlValue *rv = root.find("router")) {
		if (!rv->is_table())
			return d.fail(rv->line, "'router' must be a table ([router])");
		if (int rc = parse_router_table(d, rv->table, ctx.config_dir, cfg))
			return rc;
	}
	RouteLines routes;
	if (const TomlValue *mv = root.find("models")) {
		const bool empty_array = mv->is_array() && mv->items.empty();
		if (!mv->is_array_of_tables() && !empty_array)
			return d.fail(mv->line, "'models' must be an array of tables ([[models]])");
		for (const TomlTable &entry : mv->tables) {
			RouterModelConfig m;
			if (int rc = parse_model_entry(d, entry, ctx, routes, m))
				return rc;
			if (m.prefix_cache_disk.has_value() && *m.prefix_cache_disk &&
			    cfg.prefix_cache_disk_mb == 0u) {
				return d.fail(entry.find("prefix_cache_disk")->line,
				              "'prefix_cache_disk = true' requires [router] "
				              "prefix_cache_disk_mb > 0");
			}
			if (m.kv_swap_disk.has_value() && *m.kv_swap_disk &&
			    cfg.kv_swap_disk_mb == 0u) {
				return d.fail(entry.find("kv_swap_disk")->line,
				              "'kv_swap_disk = true' requires [router] "
				              "kv_swap_disk_mb > 0");
			}
			cfg.models.push_back(std::move(m));
		}
	}

	if (cfg.discover_cache)
		merge_cached_models(cfg, routes);

	apply_router_model_defaults(cfg);

	out = std::move(cfg);
	return 0;
}

void refresh_discovered_models_in_config(RouterConfig &cfg)
{
	cfg.models.erase(std::remove_if(cfg.models.begin(), cfg.models.end(),
	                                [](const RouterModelConfig &m) { return m.discovered; }),
	                 cfg.models.end());
	if (!cfg.discover_cache || cfg.models_dir.empty())
		return;
	RouteLines routes;
	for (const auto &m : cfg.models) {
		routes.emplace(m.id, m.line);
		for (const auto &a : m.aliases)
			routes.emplace(a, m.line);
	}
	merge_cached_models(cfg, routes);
	apply_router_model_defaults(cfg);
}

bool resolve_router_model_name(const RouterConfig &cfg, std::string_view requested,
                               const RouterModelConfig *&out_model,
                               const RouterProfile *&out_profile, std::string *out_lora_name)
{
	out_model = nullptr;
	out_profile = nullptr;
	if (out_lora_name)
		out_lora_name->clear();
	if (requested.empty())
		return false;

	auto names = [](const RouterModelConfig &m, std::string_view name) {
		if (m.id == name)
			return true;
		return std::find(m.aliases.begin(), m.aliases.end(), name) != m.aliases.end();
	};

	/* An exact id / alias always wins, so cache ids such as "owner/repo:Q4_K_M" stay addressable. */
	for (const auto &m : cfg.models) {
		if (names(m, requested)) {
			out_model = &m;
			return true;
		}
	}

	const size_t colon = requested.rfind(':');
	if (colon == std::string_view::npos || colon == 0u || colon + 1u == requested.size())
		return false;
	const std::string_view base = requested.substr(0u, colon);
	const std::string_view prof = requested.substr(colon + 1u);
	for (const auto &m : cfg.models) {
		if (!names(m, base))
			continue;
		for (const auto &p : m.profiles) {
			if (p.name == prof) {
				out_model = &m;
				out_profile = &p;
				return true;
			}
		}
		for (const auto &ln : m.lora_names) {
			if (ln == prof) {
				out_model = &m;
				if (out_lora_name)
					*out_lora_name = ln;
				return true;
			}
		}
	}
	return false;
}

} /* namespace cinder::cli */
