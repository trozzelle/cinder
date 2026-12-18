/*
 * Cinder CLI: src/cli/cinder_router_config.cpp
 *
 * router.toml loader / validator, `<model>:<profile>` route lookup and request overlays.
 * Validation is deliberately strict (unknown keys, wrong types and out-of-range values are
 * errors) because the file is edited by hand and a silently ignored typo is worse than a
 * refused start. Every message is "<path>:<line>: <reason>".
 */
#include "cli/cinder_router_config.h"

#include "cli/cinder_models.h"
#include "cli/cinder_toml.h"
#include "net_socket.h"
#include "lora.h"
#include "tts_config.h"
#include "vision_config.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <set>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cinder::cli {
namespace {

constexpr const char *kNameRule =
	"names must be 1-256 printable ASCII characters without whitespace or ':' and must not start with '-'";
constexpr uint32_t kMaxChildBatchSlots = 16u; /* mirrors kMaxBatchSlots in engine/backend.h */

/* ---- small helpers ------------------------------------------------------------------------ */

char to_lower(char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; }

std::string fmt_num(double v)
{
	char buf[40];
	std::snprintf(buf, sizeof(buf), "%.15g", v);
	return buf;
}

std::string shorten(const std::string &s)
{
	constexpr size_t kMax = 64u;
	return s.size() <= kMax ? s : s.substr(0u, kMax) + "...";
}

bool valid_name(std::string_view s)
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
bool addressable_cache_id(const std::string &id)
{
	if (id.empty() || id.size() > 256u || id.front() == '-')
		return false;
	for (unsigned char c : id) {
		if (c <= 0x20u || c >= 0x7Fu)
			return false;
	}
	return true;
}

bool path_exists(const std::string &p)
{
	struct stat st{};
	return ::stat(p.c_str(), &st) == 0;
}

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
	size_t                   i = 0u;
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

struct Diag {
	std::string  source;
	std::string *err = nullptr;

	int fail(int line, const std::string &msg, int rc = -EINVAL) const
	{
		if (err)
			*err = (line > 0) ? source + ":" + std::to_string(line) + ": " + msg : source + ": " + msg;
		return rc;
	}
};

/* ---- typed TOML getters (all report "<path>:<line>: 'key' must be ...") ---------------------- */

int get_string(const Diag &d, const TomlTable &t, const char *key, std::string &out, bool &present)
{
	present = false;
	const TomlValue *v = t.find(key);
	if (!v)
		return 0;
	if (!v->is_string())
		return d.fail(v->line, std::string("'") + key + "' must be a string");
	out     = v->str;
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
	out     = v->b;
	present = true;
	return 0;
}

int get_uint(const Diag &d, const TomlTable &t, const char *key, int64_t lo, int64_t hi, uint32_t &out,
	     bool &present)
{
	present = false;
	const TomlValue *v = t.find(key);
	if (!v)
		return 0;
	if (!v->is_int() || v->i < lo || v->i > hi) {
		return d.fail(v->line, std::string("'") + key + "' must be an integer between " + std::to_string(lo) +
					       " and " + std::to_string(hi));
	}
	out     = static_cast<uint32_t>(v->i);
	present = true;
	return 0;
}

int get_double(const Diag &d, const TomlTable &t, const char *key, double lo, double hi, double &out,
	       bool &present)
{
	present = false;
	const TomlValue *v = t.find(key);
	if (!v)
		return 0;
	if (!v->is_number() || !std::isfinite(v->as_double()) || v->as_double() < lo || v->as_double() > hi) {
		return d.fail(v->line, std::string("'") + key + "' must be a number between " + fmt_num(lo) + " and " +
					       fmt_num(hi));
	}
	out     = v->as_double();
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

bool parse_reasoning_effort_name(std::string_view s, std::string &out)
{
	if (s == "none" || s == "minimal" || s == "low" || s == "medium" || s == "high") {
		out.assign(s.data(), s.size());
		return true;
	}
	return false;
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
		out     = static_cast<uint32_t>(v->i);
		present = true;
		return 0;
	}
	if (!v->is_string()) {
		return d.fail(v->line, std::string("'") + key +
					       "' must be a duration string (off, 90s, 10m, 1.5h) or an integer number of seconds");
	}
	if (!parse_duration_sec(v->str, out)) {
		return d.fail(v->line, "invalid duration \"" + v->str + "\" for '" + key +
					       "' (expected off, N, Ns, Nm or Nh)");
	}
	present = true;
	return 0;
}

/* Enum-like string keys: the message names the accepted spellings. */
template <typename T, typename ParseFn>
int get_enum(const Diag &d, const TomlTable &t, const char *key, const char *expected, ParseFn parse, T &out,
	     bool &present)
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

/* Smallest-line key of `t` that is not in `allowed`, or nullptr. */
const std::pair<const std::string, TomlValue> *find_unknown_key(const TomlTable &t,
								std::initializer_list<const char *> allowed)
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

int reject_unknown_keys(const Diag &d, const TomlTable &t, std::initializer_list<const char *> allowed,
			const std::string &where)
{
	if (const auto *bad = find_unknown_key(t, allowed))
		return d.fail(bad->second.line, "unknown key '" + bad->first + "' in " + where);
	return 0;
}

/* ---- enum spellings (match engine/cli_options.h) -------------------------------------------- */

bool parse_mode_name(const std::string &s, bool &is_auto, FitExecMode &m)
{
	is_auto = false;
	if (s == "auto") {
		is_auto = true;
		return true;
	}
	if (s == "single-cpu" || s == "cpu")     { m = FitExecMode::SingleCpu;     return true; }
	if (s == "single-metal" || s == "metal") { m = FitExecMode::SingleMetal;   return true; }
	if (s == "single-hip" || s == "hip")     { m = FitExecMode::SingleHip;     return true; }
	if (s == "single-cuda" || s == "cuda") {
		m = FitExecMode::SingleCuda;
		return true;
	}
	if (s == "layer-split")                  { m = FitExecMode::LayerSplit;    return true; }
	if (s == "expert-split")                 { m = FitExecMode::ExpertSplit;   return true; }
	if (s == "speculative")                  { m = FitExecMode::Speculative;   return true; }
	if (s == "prefill-decode")               { m = FitExecMode::PrefillDecode; return true; }
	if (s == "prefill-accel") {
		m = FitExecMode::PrefillAccel;
		return true;
	}
	return false;
}

bool parse_kv_name(const std::string &s, KvCacheType &out)
{
	if (s == "f16")                   { out = KvCacheType::F16;     return true; }
	if (s == "bf16")                  { out = KvCacheType::BF16;    return true; }
	if (s == "f8_e4m3" || s == "fp8") { out = KvCacheType::F8_E4M3; return true; }
	if (s == "q8_0")                  { out = KvCacheType::Q8_0;    return true; }
	if (s == "q4_0")                  { out = KvCacheType::Q4_0;    return true; }
	if (s == "tq4")                   { out = KvCacheType::TQ4;     return true; }
	if (s == "tq3")                   { out = KvCacheType::TQ3;     return true; }
	return false;
}

bool parse_gpu_name(const std::string &s, FitGpuChoice &out)
{
	if (s == "cpu")                 { out = FitGpuChoice::Cpu;   return true; }
	if (s == "metal")               { out = FitGpuChoice::Metal; return true; }
	if (s == "hip" || s == "r9700") { out = FitGpuChoice::Hip;   return true; }
	if (s == "cuda") {
		out = FitGpuChoice::Cuda;
		return true;
	}
	return false;
}

bool parse_u32_str(const std::string &s, uint32_t &out)
{
	if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0])))
		return false;
	char *end = nullptr;
	errno = 0;
	unsigned long v = std::strtoul(s.c_str(), &end, 10);
	if (errno != 0 || end == s.c_str() || *end != '\0' || v > 0xFFFFFFFFul)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

bool parse_auto_policy_name(const std::string &s, AutoPolicy &out) { return parse_auto_policy(s, out); }

bool parse_draft_mode_name(const std::string &s, std::string &out)
{
	if (s != "external" && s != "mtp" && s != "dflash2" && s != "eagle3")
		return false;
	out = s;
	return true;
}

bool parse_weights_name(const std::string &s, std::string &out)
{
	IsqOptions opts{};
	if (!parse_isq_option(s, opts))
		return false;
	out = isq_options_label(opts);
	return true;
}

bool parse_moe_cold_tier_name(const std::string &s, std::string &out)
{
	if (s != "auto" && s != "gpu-stream" && s != "cpu")
		return false;
	out = s;
	return true;
}

bool parse_matmul_name(const std::string &s, std::string &out)
{
	if (s != "auto" && s != "scalar" && s != "wmma" && s != "mpp")
		return false;
	out = s;
	return true;
}

bool parse_reasoning_name(const std::string &s, std::string &out)
{
	if (s != "auto" && s != "deepseek" && s != "none")
		return false;
	out = s;
	return true;
}

constexpr const char *kAutoPolicyExpect =
	"one of hip-first, metal-first, unified-first, metal-only, prefill-first, cuda-first";

/* ---- model reference resolution ------------------------------------------------------------- */

struct LoadCtx {
	std::string config_dir; /* absolute directory of router.toml ("" without a file) */
	std::string models_dir;
	bool        allow_auto_pull = false;
};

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
	const std::string  prefix = lc + ":";
	const CachedModel *only   = nullptr;
	size_t             quants = 0u;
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

	const std::string  want   = lower_ascii(base);
	const std::string  prefix = lower_ascii(repo) + ":";
	const CachedModel *only   = nullptr;
	size_t             quants = 0u;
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

/*
 * Resolve a `model` / `draft_model` / `mtp_model` / `dflash2_model` value to a checkpoint path:
 *   `/abs`, `~/x`, `./x`, `../x`  -> that local path (relative ones against the config directory)
 *   anything else                 -> a path next to router.toml, else a cached model id (never a
 *                                    path relative to the working directory)
 * Uncached Hugging Face references fail with the `cinder pull` command, or (auto-pull) are
 * accepted and reported through `pending`.
 */
int resolve_model_ref(const Diag &d, int line, const char *what, const std::string &ref, const LoadCtx &ctx,
		      std::string &out_path, bool &pending)
{
	out_path.clear();
	pending = false;
	if (ref.empty())
		return d.fail(line, std::string("'") + what + "' must not be empty");

	const bool is_abs = ref.front() == '/';
	const bool is_home = ref == "~" || ref.rfind("~/", 0u) == 0u;
	const bool is_dot  = ref == "." || ref == ".." || ref.rfind("./", 0u) == 0u || ref.rfind("../", 0u) == 0u;
	if (is_abs || is_home || is_dot) {
		std::string composed;
		if (is_abs) {
			composed = ref;
		} else if (is_home) {
			const char *home = std::getenv("HOME");
			if (!home || home[0] == '\0')
				return d.fail(line, std::string(what) + " '" + ref + "': cannot expand '~' because $HOME is not set");
			composed = std::string(home) + ref.substr(1u);
		} else {
			composed = (ctx.config_dir.empty() ? std::string(".") : ctx.config_dir) + "/" + ref;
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
			return d.fail(line, std::string(what) + " '" + ref + "' does not exist (resolved to '" + norm + "')",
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
		const std::string hint = "cinder pull " + repo + (rev.empty() ? std::string() : "@" + rev) +
					 (quant.empty() ? std::string() : " --file " + quant);
		return d.fail(line, std::string(what) + " '" + ref + "' is not cached; fetch it with: " + hint +
					    " (or start the router with --auto-pull)",
			      -ENOENT);
	}
	return d.fail(line, std::string(what) + " '" + ref +
				    "' not found: it is not an existing path or a cached model id",
		      -ENOENT);
}

/* ---- extra_args ----------------------------------------------------------------------------- */

struct ReservedFlag {
	const char *flag;
	const char *key; /* dedicated config key, or nullptr when the router itself owns the flag */
};

/*
 * Flags the router must control: the ones that wire the child into the router, and the ones the
 * device pool derives its memory reservation from (a second `--mode` would let a child ignore
 * the placement the pool budgeted for).
 */
constexpr ReservedFlag kReservedFlags[] = {
	{"--host", nullptr},
	{"--port", nullptr},
	{"--port-file", nullptr},
	{"--api-key", nullptr},
	{"--cors-origin", nullptr},
	{"--model", nullptr},
	{"-m", nullptr},
	{"--model-alias", nullptr},
	{"--idle-release", nullptr},
	{"--keep-awake", "[router] keep_awake"},
	{"--no-keep-awake", "[router] keep_awake"},
	{"--gpu-watchdog-sec", "gpu_watchdog_sec"},
	{"--gpu-watchdog-exit", nullptr},
	{"--no-gpu-watchdog-exit", nullptr},
	{"--prefix-cache-disk-mb", "[router] prefix_cache_disk_mb"},
	{"--prefix-cache-dir", "[router] prefix_cache_dir"},
	{"--prefix-cache-disk-writes-gb", "[router] prefix_cache_disk_writes_gb"},
	{"--kv-pool-grow", "kv_pool_grow"},
	{"--no-kv-pool-grow", "kv_pool_grow"},
	{"--kv-swap-ram-mb", "[router] kv_swap_ram_mb"},
	{"--kv-swap-disk-mb", "[router] kv_swap_disk_mb"},
	{"--kv-swap-dir", "[router] kv_swap_dir"},
	{"--kv-swap-disk-writes-gb", "[router] kv_swap_disk_writes_gb"},
	{"--cache-history-spacing", "cache_history_spacing"},
	{"--mode", "mode"},
	{"--auto-policy", "auto_policy"},
	{"--auto-disagg", "auto_disagg"},
	{"--no-auto-disagg", "auto_disagg"},
	{"--experimental-multi-egpu", "[router] experimental_multi_egpu"},
	{"--no-experimental-multi-egpu", "[router] experimental_multi_egpu"},
	{"--egpu-health-interval", "[router] egpu_health_interval"},
	{"--context-len", "context_len"},
	{"--context", "context_len"},
	{"--weights", "weights"},
	{"--lora", "loras"},
	{"--kv-type", "kv_type"},
	{"--kv-type-k", "kv_type_k"},
	{"--kv-type-v", "kv_type_v"},
	{"--max-batch-size", "max_batch_size"},
	{"--split-layer", "split_layer"},
	{"--expert-ratio", "expert_ratio"},
	{"--moe-cache-gb", "moe_cache_gb"},
	{"--moe-cache-slots", "moe_cache_slots"},
	{"--moe-cold-tier", "moe_cold_tier"},
	{"--first-gpu", "first_gpu"},
	{"--second-gpu", "second_gpu"},
	{"--hip-vram-budget-gb", "hip_vram_budget_gb"},
	{"--cuda-vram-budget-gb", "cuda_vram_budget_gb"},
	{"--metal-vram-budget-gb", "metal_vram_budget_gb"},
	{"--pd-min-prompt-tokens", "pd_min_prompt_tokens"},
	{"--draft-mode", "draft_mode"},
	{"--draft-model", "draft_model"},
	{"--mtp-model", "mtp_model"},
	{"--dflash2-model", "dflash2_model"},
	{"--eagle3-model", "eagle3_model"},
	{"--mmproj", "mmproj"},
	{"--vision-gpu", "vision_gpu"},
	{"--no-vision", "vision_gpu"},
	{"--allow-image-urls", "allow_image_urls"},
	{"--max-pdf-pages", "max_pdf_pages"},
	{"--pdf-dpi", "pdf_dpi"},
	{"--video-fps", "video_fps"},
	{"--max-video-frames", "max_video_frames"},
	{"--max-video-bytes", "max_video_bytes"},
	{"--max-audio-bytes", "max_audio_bytes"},
	{"--max-audio-seconds", "max_audio_seconds"},
	{"--max-tts-chars", "max_tts_chars"},
	{"--max-tts-seconds", "max_tts_seconds"},
};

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
				return d.fail(v->line, "extra_args[" + std::to_string(i) +
							       "] must not contain NUL or control characters");
			}
		}
		std::string flag = item.str;
		if (flag.rfind("-", 0u) == 0u) {
			if (const size_t eq = flag.find('='); eq != std::string::npos)
				flag.resize(eq);
			for (const auto &r : kReservedFlags) {
				if (flag != r.flag)
					continue;
				if (r.key) {
					return d.fail(v->line, "extra_args must not contain '" + flag + "': set it with the '" +
								       r.key + "' key instead");
				}
				return d.fail(v->line, "extra_args must not contain '" + flag + "': the router owns this flag");
			}
		}
		out.push_back(item.str);
	}
	/* cinder-serve only accepts two-token `--flag <value>` spellings for these options. */
	for (size_t i = 0u; i < out.size(); ++i) {
		const std::string &a = out[i];
		for (const char *flag : {"--target-gpu", "--draft-gpu", "--prefill-chunk"}) {
			const size_t n = std::strlen(flag);
			if (a.size() > n && a.compare(0u, n, flag) == 0 && a[n] == '=') {
				return d.fail(v->line,
				              std::string("extra_args must use two-token '") +
				                      flag + " <value>' form instead of '" + flag +
				                      "=...'");
			}
		}
		if (a == "--target-gpu" || a == "--draft-gpu") {
			if (i + 1u >= out.size())
				return d.fail(v->line,
				              "'" + a +
				                      "' in extra_args requires a following value");
			FitGpuChoice gpu{};
			if (!parse_gpu_name(out[i + 1u], gpu)) {
				return d.fail(
					v->line,
					"invalid " + a + " value '" + out[i + 1u] +
						"' in 'extra_args' (expected cpu, metal or hip)");
			}
			++i;
		} else if (a == "--prefill-chunk") {
			if (i + 1u >= out.size())
				return d.fail(v->line, "'--prefill-chunk' in extra_args requires a "
				                       "following value");
			uint32_t chunk = 0u;
			if (!parse_u32_str(out[i + 1u], chunk)) {
				return d.fail(
					v->line,
					"invalid --prefill-chunk value '" + out[i + 1u] +
						"' in 'extra_args' (expected an integer >= 0)");
			}
			++i;
		}
	}
	return 0;
}

/* ---- [models.profiles.<name>] ---------------------------------------------------------------- */

int parse_profiles(const Diag &d, const TomlValue &pv, std::vector<RouterProfile> &out)
{
	if (!pv.is_table())
		return d.fail(pv.line, "'profiles' must be a table of profile tables ([models.profiles.<name>])");
	for (const auto &kv : pv.table.entries) {
		const std::string &name = kv.first;
		const TomlValue   &pt   = kv.second;
		if (!pt.is_table()) {
			return d.fail(pt.line, "profile '" + name + "' must be a table ([models.profiles." + name + "])");
		}
		if (!valid_name(name)) {
			return d.fail(pt.line, "invalid profile name '" + shorten(name) + "': " + kNameRule);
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
		bool     present = false;
		bool     b       = false;
		double   x       = 0.0;
		uint32_t u       = 0u;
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
		if (int rc = get_uint(d, pt.table, "top_k", 0, static_cast<int64_t>(UINT32_MAX), u, present))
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
		if (int rc = get_uint(d, pt.table, "max_tokens", 1, static_cast<int64_t>(UINT32_MAX), u, present))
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

/* ---- [[models]] ----------------------------------------------------------------------------- */

/* Name -> line of its definition, shared across all models to catch duplicates. */
using RouteLines = std::map<std::string, int>;

int register_name(const Diag &d, RouteLines &routes, const std::string &name, int line)
{
	auto [it, inserted] = routes.emplace(name, line);
	if (!inserted) {
		return d.fail(line, "duplicate model name '" + shorten(name) + "' (already defined on line " +
					    std::to_string(it->second) + ")");
	}
	return 0;
}

int parse_model_entry(const Diag &d, const TomlTable &t, const LoadCtx &ctx, RouteLines &routes,
		      RouterModelConfig &m)
{
	m.line = t.line;
	if (int rc = reject_unknown_keys(d, t,
	                                 {"id",
	                                  "model",
	                                  "aliases",
	                                  "mode",
	                                  "auto_policy",
	                                  "auto_disagg",
	                                  "role",
	                                  "pin",
	                                  "idle_ttl",
	                                  "context_len",
	                                  "weights",
	                                  "loras",
	                                  "kv_type",
	                                  "kv_type_k",
	                                  "kv_type_v",
	                                  "max_batch_size",
	                                  "prefix_cache_mb",
	                                  "prefix_cache_slots",
	                                  "prefix_cache_disk",
	                                  "kv_pool_grow",
	                                  "kv_swap_disk",
	                                  "cache_history_spacing",
	                                  "split_layer",
	                                  "expert_ratio",
	                                  "moe_cache_gb",
	                                  "moe_cache_slots",
	                                  "moe_cold_tier",
	                                  "first_gpu",
	                                  "second_gpu",
	                                  "prefill_gpu",
	                                  "decode_gpu",
	                                  "pd_min_prompt_tokens",
	                                  "draft_model",
	                                  "mtp_model",
	                                  "dflash2_model",
	                                  "eagle3_model",
	                                  "mmproj",
	                                  "vision_gpu",
	                                  "allow_image_urls",
	                                  "max_pdf_pages",
	                                  "pdf_dpi",
	                                  "video_fps",
	                                  "max_video_frames",
	                                  "max_video_bytes",
	                                  "max_audio_bytes",
	                                  "max_audio_seconds",
	                                  "max_tts_chars",
	                                  "max_tts_seconds",
	                                  "gpu_watchdog_sec",
	                                  "draft_mode",
	                                  "draft_tokens",
	                                  "matmul_path",
	                                  "reasoning_format",
	                                  "default_enable_thinking",
	                                  "hip_vram_budget_gb",
	                                  "cuda_vram_budget_gb",
	                                  "metal_vram_budget_gb",
	                                  "device",
	                                  "extra_args",
	                                  "profiles"},
	                                 "[[models]]"))
		return rc;

	bool present = false;
	if (int rc = get_string(d, t, "id", m.id, present))
		return rc;
	if (!present)
		return d.fail(t.line, "[[models]] entry is missing required key 'id'");
	if (int rc = get_string(d, t, "model", m.model, present))
		return rc;
	if (!present)
		return d.fail(t.line, "[[models]] entry is missing required key 'model'");

	/* Identity: id, aliases and every `<name>:<profile>` must be unique across the whole file. */
	const int id_line = t.find("id")->line;
	if (!valid_name(m.id))
		return d.fail(id_line, "invalid model name '" + shorten(m.id) + "': " + kNameRule);
	if (int rc = register_name(d, routes, m.id, id_line))
		return rc;

	if (const TomlValue *av = t.find("aliases")) {
		if (!av->is_array())
			return d.fail(av->line, "'aliases' must be an array of strings");
		for (const auto &a : av->items) {
			if (!a.is_string())
				return d.fail(av->line, "'aliases' must be an array of strings");
			if (!valid_name(a.str))
				return d.fail(av->line, "invalid model name '" + shorten(a.str) + "': " + kNameRule);
			if (int rc = register_name(d, routes, a.str, av->line))
				return rc;
			m.aliases.push_back(a.str);
		}
	}

	/* Placement and lifecycle. */
	if (const TomlValue *mv = t.find("mode")) {
		bool is_auto = false;
		if (!mv->is_string() || !parse_mode_name(mv->str, is_auto, m.mode)) {
			return d.fail(mv->line,
			              "'mode' must be auto, single-cpu, single-metal, "
			              "single-hip, single-cuda, layer-split, expert-split, "
			              "speculative, prefill-decode or prefill-accel");
		}
		m.mode_auto = is_auto;
	}
	{
		AutoPolicy pol{};
		bool       has = false;
		if (int rc = get_enum(d, t, "auto_policy", kAutoPolicyExpect, parse_auto_policy_name, pol, has))
			return rc;
		if (has)
			m.auto_policy = pol;
	}
	{
		bool ad = false;
		bool has_ad = false;
		if (int rc = get_bool(d, t, "auto_disagg", ad, has_ad))
			return rc;
		if (has_ad)
			m.auto_disagg = ad;
	}
	{
		RouterModelRole role = RouterModelRole::Auto;
		bool has = false;
		if (int rc = get_enum(d, t, "role", "auto, chat, embed, rerank, stt or tts",
		                      parse_router_role, role, has))
			return rc;
		if (has)
			m.role = role;
	}
	{
		bool pin = false;
		if (int rc = get_bool(d, t, "pin", pin, present))
			return rc;
		m.pin = present && pin;
		uint32_t ttl = 0u;
		if (int rc = get_duration(d, t, "idle_ttl", ttl, present))
			return rc;
		if (present)
			m.idle_ttl_sec = ttl;
	}

	/* Engine options. */
	if (const TomlValue *cv = t.find("context_len")) {
		if (cv->is_string() && cv->str == "auto") {
			m.context_len = 0u;
		} else if (cv->is_int() && cv->i >= 1 && cv->i <= static_cast<int64_t>(UINT32_MAX)) {
			m.context_len = static_cast<uint32_t>(cv->i);
		} else {
			return d.fail(cv->line, "'context_len' must be \"auto\" or an integer between 1 and " +
						       std::to_string(UINT32_MAX));
		}
	}
	{
		KvCacheType both{};
		KvCacheType k{};
		KvCacheType v{};
		bool        has_both = false;
		bool        has_k    = false;
		bool        has_v    = false;
		if (int rc = get_enum(d, t, "kv_type", "f16, bf16, f8_e4m3, fp8, q8_0, q4_0, tq4 or tq3", parse_kv_name, both, has_both))
			return rc;
		if (int rc = get_enum(d, t, "kv_type_k", "f16, bf16, f8_e4m3, fp8, q8_0, q4_0, tq4 or tq3", parse_kv_name, k, has_k))
			return rc;
		if (int rc = get_enum(d, t, "kv_type_v", "f16, bf16, f8_e4m3, fp8, q8_0, q4_0, tq4 or tq3", parse_kv_name, v, has_v))
			return rc;
		if (has_k)
			m.kv_type_k = k;
		else if (has_both)
			m.kv_type_k = both;
		if (has_v)
			m.kv_type_v = v;
		else if (has_both)
			m.kv_type_v = both;
	}
	{
		uint32_t u = 0u;
		if (int rc = get_uint(d, t, "max_batch_size", 1, kMaxChildBatchSlots, u, present))
			return rc;
		if (present)
			m.max_batch_size = u;
		if (int rc = get_uint(d, t, "prefix_cache_mb", 0, static_cast<int64_t>(UINT32_MAX), u, present))
			return rc;
		if (present)
			m.prefix_cache_mb = u;
		bool b = false;
		if (int rc = get_bool(d, t, "prefix_cache_disk", b, present))
			return rc;
		if (present)
			m.prefix_cache_disk = b;
		if (int rc = get_uint(d, t, "cache_history_spacing", 0, static_cast<int64_t>(UINT32_MAX), u, present))
			return rc;
		if (present)
			m.cache_history_spacing = u;
		if (int rc = get_uint(d, t, "prefix_cache_slots", 0, static_cast<int64_t>(UINT32_MAX), u, present))
			return rc;
		if (present)
			m.prefix_cache_slots = u;
		if (int rc = get_bool(d, t, "kv_pool_grow", b, present))
			return rc;
		if (present)
			m.kv_pool_grow = b;
		if (int rc = get_bool(d, t, "kv_swap_disk", b, present))
			return rc;
		if (present)
			m.kv_swap_disk = b;
		if (int rc = get_uint(d, t, "split_layer", 0, static_cast<int64_t>(UINT32_MAX), u, present))
			return rc;
		if (present)
			m.split_layer = u;
		if (int rc = get_uint(d, t, "pd_min_prompt_tokens", 0,
		                      static_cast<int64_t>(UINT32_MAX), u, present))
			return rc;
		if (present)
			m.pd_min_prompt_tokens = u;
		if (int rc = get_uint(d, t, "draft_tokens", 1, static_cast<int64_t>(UINT32_MAX), u, present))
			return rc;
		if (present)
			m.draft_tokens = u;

		double x = 0.0;
		if (int rc = get_double(d, t, "expert_ratio", 0.0, 1.0, x, present))
			return rc;
		if (present)
			m.expert_ratio = x;
		if (int rc = get_double(d, t, "hip_vram_budget_gb", 0.0, 1048576.0, x, present))
			return rc;
		if (present)
			m.hip_vram_budget_gb = x;
		if (int rc = get_double(d, t, "cuda_vram_budget_gb", 0.0, 1048576.0, x, present))
			return rc;
		if (present)
			m.cuda_vram_budget_gb = x;
		if (int rc = get_double(d, t, "metal_vram_budget_gb", 0.0, 1048576.0, x, present))
			return rc;
		if (present)
			m.metal_vram_budget_gb = x;
		std::string dev_id;
		if (int rc = get_string(d, t, "device", dev_id, present))
			return rc;
		if (present) {
			FitGpuChoice dk{};
			uint32_t didx = 0u;
			if (!parse_canonical_device_id(dev_id, dk, didx)) {
				return d.fail(t.find("device")->line,
				              "'device' must be \"metal\", \"hip:<0..15>\", or "
				              "\"cuda:<0..15>\"");
			}
			m.device = std::move(dev_id);
		}
		if (int rc = get_double(d, t, "moe_cache_gb", 0.0, 1048576.0, x, present))
			return rc;
		if (present)
			m.moe_cache_gb = x;
		uint32_t msu = 0u;
		if (int rc = get_uint(d, t, "moe_cache_slots", 0, static_cast<int64_t>(UINT32_MAX),
		                      msu, present))
			return rc;
		if (present)
			m.moe_cache_slots = msu;
	}
	{
		FitGpuChoice g{};
		bool         has = false;
		if (int rc = get_enum(d, t, "first_gpu", "cpu, metal, hip or cuda", parse_gpu_name,
		                      g, has))
			return rc;
		if (has)
			m.first_gpu = g;
		if (int rc = get_enum(d, t, "second_gpu", "cpu, metal, hip or cuda", parse_gpu_name,
		                      g, has))
			return rc;
		if (has)
			m.second_gpu = g;
		if (int rc = get_enum(d, t, "prefill_gpu", "cpu, metal, hip or cuda",
		                      parse_gpu_name, g, has))
			return rc;
		if (has)
			m.prefill_gpu = g;
		if (int rc = get_enum(d, t, "decode_gpu", "cpu, metal, hip or cuda", parse_gpu_name,
		                      g, has))
			return rc;
		if (has)
			m.decode_gpu = g;
	}
	if (!m.device.empty() && !m.mode_auto) {
		FitGpuChoice dk{};
		uint32_t didx = 0u;
		(void)parse_canonical_device_id(m.device, dk, didx);
		const int dev_line = t.find("device")->line;
		bool conflict = false;
		if (m.mode == FitExecMode::SingleCpu) {
			conflict = true;
		} else if (m.mode == FitExecMode::SingleMetal) {
			conflict = (dk != FitGpuChoice::Metal);
		} else if (m.mode == FitExecMode::SingleHip) {
			conflict = (dk != FitGpuChoice::Hip);
		} else if (m.mode == FitExecMode::SingleCuda) {
			conflict = (dk != FitGpuChoice::Cuda);
		} else if (m.mode == FitExecMode::LayerSplit ||
		           m.mode == FitExecMode::ExpertSplit) {
			const FitGpuChoice g1 = m.first_gpu.value_or(
				m.mode == FitExecMode::ExpertSplit ? FitGpuChoice::Metal
								   : FitGpuChoice::Hip);
			const FitGpuChoice g2 = m.second_gpu.value_or(
				m.mode == FitExecMode::ExpertSplit ? FitGpuChoice::Hip
								   : FitGpuChoice::Metal);
			conflict = (dk != g1 && dk != g2);
		} else if (m.mode == FitExecMode::PrefillDecode ||
		           m.mode == FitExecMode::PrefillAccel) {
			const FitGpuChoice g1 = m.prefill_gpu.value_or(FitGpuChoice::Hip);
			const FitGpuChoice g2 = m.decode_gpu.value_or(FitGpuChoice::Metal);
			conflict = (dk != g1 && dk != g2);
		} else if (m.mode == FitExecMode::Speculative &&
		           (m.first_gpu.has_value() || m.second_gpu.has_value())) {
			const FitGpuChoice g1 = m.first_gpu.value_or(FitGpuChoice::Metal);
			const FitGpuChoice g2 = m.second_gpu.value_or(FitGpuChoice::Hip);
			conflict = (dk != g1 && dk != g2);
		}
		if (conflict) {
			return d.fail(dev_line, "model '" + m.id + "' sets mode = \"" +
			                                std::string(fit_exec_mode_name(m.mode)) +
			                                "\" which conflicts with device = \"" +
			                                m.device + "\"");
		}
	}
	if (int rc = get_enum(d, t, "draft_mode", "external, mtp, dflash2 or eagle3",
	                      parse_draft_mode_name, m.draft_mode, present))
		return rc;
	if (int rc = get_enum(d, t, "weights", "none, auto, q8_0, fp8, q4_0, mlx8, mlx4 or mxfp4",
	                      parse_weights_name, m.weights, present))
		return rc;
	if (int rc = get_enum(d, t, "moe_cold_tier", "auto, gpu-stream or cpu",
	                      parse_moe_cold_tier_name, m.moe_cold_tier, present))
		return rc;
	if (int rc = get_enum(d, t, "matmul_path", "auto, scalar, wmma or mpp", parse_matmul_name, m.matmul_path, present))
		return rc;
	if (int rc = get_enum(d, t, "reasoning_format", "auto, deepseek or none", parse_reasoning_name,
			      m.reasoning_format, present))
		return rc;
	{
		bool b = false;
		if (int rc = get_bool(d, t, "default_enable_thinking", b, present))
			return rc;
		if (present)
			m.default_enable_thinking = b;
	}
	{
		bool b = false;
		if (int rc = get_bool(d, t, "allow_image_urls", b, present))
			return rc;
		if (present)
			m.allow_image_urls = b;
		uint32_t pu = 0u;
		if (int rc = get_uint(d, t, "gpu_watchdog_sec", 0, static_cast<int64_t>(UINT32_MAX),
		                      pu, present))
			return rc;
		if (present)
			m.gpu_watchdog_sec = pu;
		if (int rc = get_uint(d, t, "max_pdf_pages", 1, 32, pu, present))
			return rc;
		if (present)
			m.max_pdf_pages = pu;
		if (int rc = get_uint(d, t, "pdf_dpi", 72, 300, pu, present))
			return rc;
		if (present)
			m.pdf_dpi = pu;
		double vf = 0.0;
		if (int rc = get_double(d, t, "video_fps", 0.1, 30.0, vf, present))
			return rc;
		if (present)
			m.video_fps = vf;
		if (int rc = get_uint(d, t, "max_video_frames", 1, 128, pu, present))
			return rc;
		if (present)
			m.max_video_frames = pu;
		if (int rc = get_uint(d, t, "max_video_bytes", 1048576, 268435456, pu, present))
			return rc;
		if (present)
			m.max_video_bytes = pu;
		if (int rc = get_uint(d, t, "max_audio_bytes", 1048576, 268435456, pu, present))
			return rc;
		if (present)
			m.max_audio_bytes = pu;
		if (int rc = get_uint(d, t, "max_audio_seconds", 1, 28800, pu, present))
			return rc;
		if (present)
			m.max_audio_seconds = pu;
		if (int rc = get_uint(d, t, "max_tts_chars", kMinMaxTtsChars, kMaxMaxTtsChars, pu,
		                      present))
			return rc;
		if (present)
			m.max_tts_chars = pu;
		if (int rc = get_uint(d, t, "max_tts_seconds", kMinMaxTtsSec, kMaxMaxTtsSec, pu,
		                      present))
			return rc;
		if (present)
			m.max_tts_seconds = pu;
		if (const TomlValue *vv = t.find("vision_gpu")) {
			VisionGpuChoice choice{};
			if (!vv->is_string() || !parse_vision_gpu(vv->str, choice))
				return d.fail(vv->line, "'vision_gpu' must be auto, metal, hip, cpu or disabled");
			m.vision_gpu = vision_gpu_name(choice);
		}
	}
	if (int rc = parse_extra_args(d, t, m.extra_args))
		return rc;

	/* Profiles, then their synthesized `<name>:<profile>` routes. */
	if (const TomlValue *pv = t.find("profiles")) {
		if (int rc = parse_profiles(d, *pv, m.profiles))
			return rc;
		for (const auto &p : m.profiles) {
			const int p_line = pv->table.find(p.name)->line;
			if (int rc = register_name(d, routes, m.id + ":" + p.name, p_line))
				return rc;
			for (const auto &alias : m.aliases) {
				if (int rc = register_name(d, routes, alias + ":" + p.name, p_line))
					return rc;
			}
		}
	}

	/* Read optional drafter / projector string keys and validate draft_mode consistency before
	 * touching the filesystem. */
	bool has_draft_model = false;
	bool has_mtp_model = false;
	bool has_dflash2_model = false;
	bool has_eagle3_model = false;
	bool has_mmproj = false;
	if (int rc = get_string(d, t, "draft_model", m.draft_model, has_draft_model))
		return rc;
	if (int rc = get_string(d, t, "mtp_model", m.mtp_model, has_mtp_model))
		return rc;
	if (int rc = get_string(d, t, "dflash2_model", m.dflash2_model, has_dflash2_model))
		return rc;
	if (int rc = get_string(d, t, "eagle3_model", m.eagle3_model, has_eagle3_model))
		return rc;
	if (int rc = get_string(d, t, "mmproj", m.mmproj, has_mmproj))
		return rc;

	if (has_dflash2_model && m.dflash2_model.empty())
		return d.fail(t.find("dflash2_model")->line, "'dflash2_model' must not be empty");
	if (has_eagle3_model && m.eagle3_model.empty())
		return d.fail(t.find("eagle3_model")->line, "'eagle3_model' must not be empty");
	auto validate_same_gpu_sidecar = [&](const char *mode_label) -> int {
		if (m.mode_auto || m.mode != FitExecMode::Speculative) {
			return d.fail(t.find("draft_mode")->line,
			              std::string("draft_mode = \"") + mode_label +
			                      "\" requires mode = \"speculative\"");
		}
		/* Resolve effective (target_gpu, draft_gpu) from extra_args -> first_gpu/second_gpu -> defaults. */
		bool has_tg = false;
		bool has_dg = false;
		FitGpuChoice eff_tg = FitGpuChoice::Metal;
		FitGpuChoice eff_dg = FitGpuChoice::Hip;
		for (size_t i = 0u; i < m.extra_args.size(); ++i) {
			const std::string &a = m.extra_args[i];
			auto consume_gpu = [&](const char *flag, bool &has_flag,
			                       FitGpuChoice &dst) -> int {
				if (a != flag)
					return 0;
				if (i + 1u >= m.extra_args.size() ||
				    !parse_gpu_name(m.extra_args[i + 1u], dst))
					return -EINVAL;
				has_flag = true;
				++i;
				return 1;
			};
			int rc_g = consume_gpu("--target-gpu", has_tg, eff_tg);
			if (rc_g < 0)
				return d.fail(t.find("extra_args")->line,
				              "invalid --target-gpu value in 'extra_args'");
			if (rc_g > 0)
				continue;
			rc_g = consume_gpu("--draft-gpu", has_dg, eff_dg);
			if (rc_g < 0)
				return d.fail(t.find("extra_args")->line,
				              "invalid --draft-gpu value in 'extra_args'");
		}
		if (!has_tg && m.first_gpu.has_value()) {
			eff_tg = *m.first_gpu;
			has_tg = true;
		}
		if (!has_dg && m.second_gpu.has_value()) {
			eff_dg = *m.second_gpu;
			has_dg = true;
		}
		if (eff_tg != eff_dg) {
			return d.fail(t.find("draft_mode")->line,
			              std::string("draft_mode = \"") + mode_label +
			                      "\" requires matching --target-gpu and --draft-gpu "
			                      "(same device)");
		}
		return 0;
	};
	if (m.draft_mode == "dflash2") {
		if (!has_dflash2_model) {
			return d.fail(t.find("draft_mode")->line,
			              "draft_mode = \"dflash2\" requires 'dflash2_model'");
		}
		if (has_draft_model && !m.draft_model.empty()) {
			return d.fail(t.find("draft_model")->line,
			              "'draft_model' cannot be used with draft_mode = \"dflash2\"");
		}
		if (has_mtp_model && !m.mtp_model.empty()) {
			return d.fail(t.find("mtp_model")->line,
			              "'mtp_model' cannot be used with draft_mode = \"dflash2\"");
		}
		if (has_eagle3_model) {
			return d.fail(
				t.find("eagle3_model")->line,
				"'eagle3_model' cannot be used with draft_mode = \"dflash2\"");
		}
		if (int rc = validate_same_gpu_sidecar("dflash2"))
			return rc;
	} else if (has_dflash2_model) {
		return d.fail(t.find("dflash2_model")->line,
		              "'dflash2_model' requires draft_mode = \"dflash2\"");
	}
	if (m.draft_mode == "eagle3") {
		if (!has_eagle3_model) {
			return d.fail(t.find("draft_mode")->line,
			              "draft_mode = \"eagle3\" requires 'eagle3_model'");
		}
		if (has_draft_model && !m.draft_model.empty()) {
			return d.fail(t.find("draft_model")->line,
			              "'draft_model' cannot be used with draft_mode = \"eagle3\"");
		}
		if (has_mtp_model && !m.mtp_model.empty()) {
			return d.fail(t.find("mtp_model")->line,
			              "'mtp_model' cannot be used with draft_mode = \"eagle3\"");
		}
		if (int rc = validate_same_gpu_sidecar("eagle3"))
			return rc;
	} else if (has_eagle3_model) {
		return d.fail(t.find("eagle3_model")->line,
		              "'eagle3_model' requires draft_mode = \"eagle3\"");
	}

	/* Finally the filesystem: the checkpoint and optional draft / MTP / DFlash2 / projector refs. */
	bool pending = false;
	if (int rc = resolve_model_ref(d, t.find("model")->line, "model", m.model, ctx, m.model_path, pending))
		return rc;
	m.pending_pull = pending;
	auto resolve_optional = [&](const char *key, const std::string &raw, std::string &resolved,
	                            bool is_present) {
		if (!is_present)
			return 0;
		if (int rc = resolve_model_ref(d, t.find(key)->line, key, raw, ctx, resolved, pending))
			return rc;
		m.pending_pull = m.pending_pull || pending;
		return 0;
	};
	if (int rc = resolve_optional("draft_model", m.draft_model, m.draft_model_path,
	                              has_draft_model))
		return rc;
	if (int rc = resolve_optional("mtp_model", m.mtp_model, m.mtp_model_path, has_mtp_model))
		return rc;
	if (int rc = resolve_optional("dflash2_model", m.dflash2_model, m.dflash2_model_path,
	                              has_dflash2_model))
		return rc;
	if (int rc = resolve_optional("eagle3_model", m.eagle3_model, m.eagle3_model_path,
	                              has_eagle3_model))
		return rc;
	if (int rc = resolve_optional("mmproj", m.mmproj, m.mmproj_path, has_mmproj))
		return rc;

	if (const TomlValue *lv = t.find("loras")) {
		if (!lv->is_array())
			return d.fail(lv->line, "loras must be an array of strings");
		std::set<std::string> seen_names;
		for (const TomlValue &el : lv->items) {
			if (!el.is_string() || el.str.empty())
				return d.fail(el.line,
				              "each entry in loras must be a non-empty string");
			LoraSpec spec{};
			std::string lerr;
			if (!parse_lora_spec(el.str, spec, &lerr))
				return d.fail(el.line,
				              "invalid loras entry '" + el.str + "': " + lerr);
			std::string resolved_path = spec.path;
			if (!resolved_path.empty() && resolved_path[0] == '~') {
				if (const char *home = std::getenv("HOME");
				    home && home[0] != '\0') {
					if (resolved_path.size() == 1u)
						resolved_path = home;
					else if (resolved_path[1] == '/')
						resolved_path = std::string(home) +
						                resolved_path.substr(1u);
				}
			} else if (!resolved_path.empty() && resolved_path[0] != '/' &&
			           !ctx.config_dir.empty()) {
				resolved_path =
					normalize_lexical(ctx.config_dir + "/" + resolved_path);
			}
			struct stat st = {};
			if (::stat(resolved_path.c_str(), &st) != 0) {
				return d.fail(el.line, "loras path not found: " + resolved_path,
				              -ENOENT);
			}
			if (!spec.name.empty()) {
				if (spec.name == "." || spec.name == "..") {
					return d.fail(el.line,
					              "loras adapter name cannot be '.' or '..'");
				}
				if (spec.name.rfind("__default_", 0u) == 0u) {
					return d.fail(el.line,
					              "loras adapter name prefix '__default_' is "
					              "reserved");
				}
				if (!seen_names.insert(spec.name).second) {
					return d.fail(el.line, "duplicate LoRA adapter name '" +
					                               spec.name + "' on model '" +
					                               m.id + "'");
				}
				if (int rc = register_name(d, routes, m.id + ":" + spec.name,
				                           el.line))
					return rc;
				for (const auto &alias : m.aliases) {
					if (int rc = register_name(
						    d, routes, alias + ":" + spec.name, el.line))
						return rc;
				}
				m.lora_names.push_back(spec.name);
			}
			char scale_buf[32];
			std::snprintf(scale_buf, sizeof(scale_buf), "%.9g",
			              static_cast<double>(spec.scale));
			std::string out_spec;
			if (!spec.name.empty())
				out_spec = spec.name + "=";
			out_spec += resolved_path;
			out_spec += ":";
			out_spec += scale_buf;
			m.loras.push_back(std::move(out_spec));
		}
	}
	return 0;
}

/* ---- [router] -------------------------------------------------------------------------------- */

int parse_router_table(const Diag &d, const TomlTable &t, const std::string &config_dir, RouterConfig &cfg)
{
	if (int rc = reject_unknown_keys(d, t,
	                                 {"host",
	                                  "port",
	                                  "auto_policy",
	                                  "auto_disagg",
	                                  "experimental_multi_egpu",
	                                  "discover_cache",
	                                  "keep_awake",
	                                  "max_loaded",
	                                  "idle_ttl",
	                                  "load_wait_timeout",
	                                  "shutdown_timeout",
	                                  "egpu_health_interval",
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
	                                  "moe_cold_tier"},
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
			return d.fail(hv->line, "'host' must be a non-empty string without whitespace");
		if (hv->str.rfind("unix:", 0) == 0) {
			ListenEndpoint ep;
			std::string perr;
			if (parse_listen_endpoint(hv->str, 0u, ep, &perr) != 0)
				return d.fail(hv->line, "invalid 'host' unix socket: " + perr);
		}
		cfg.host = hv->str;
	}
	uint32_t u = 0u;
	if (int rc = get_uint(d, t, "port", 0, 65535, u, present))
		return rc;
	if (present)
		cfg.port = static_cast<uint16_t>(u);
	{
		AutoPolicy pol{};
		if (int rc = get_enum(d, t, "auto_policy", kAutoPolicyExpect, parse_auto_policy_name, pol, present))
			return rc;
		if (present)
			cfg.auto_policy = pol;
	}
	if (int rc = get_bool(d, t, "auto_disagg", cfg.auto_disagg, present))
		return rc;
	if (int rc =
	            get_bool(d, t, "experimental_multi_egpu", cfg.experimental_multi_egpu, present))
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
	if (int rc = get_duration(d, t, "egpu_health_interval", u, present))
		return rc;
	if (present)
		cfg.egpu_health_interval_sec = u;
	if (int rc = get_uint(d, t, "gpu_watchdog_sec", 0, static_cast<int64_t>(UINT32_MAX), u,
	                      present))
		return rc;
	if (present)
		cfg.gpu_watchdog_sec = u;
	if (int rc = get_uint(d, t, "prefix_cache_disk_mb", 0, static_cast<int64_t>(UINT32_MAX), u, present))
		return rc;
	if (present)
		cfg.prefix_cache_disk_mb = u;
	if (int rc = get_uint(d, t, "prefix_cache_disk_writes_gb", 0, static_cast<int64_t>(UINT32_MAX), u, present))
		return rc;
	if (present)
		cfg.prefix_cache_disk_writes_gb = u;
	if (int rc = get_uint(d, t, "cache_history_spacing", 0, static_cast<int64_t>(UINT32_MAX), u, present))
		return rc;
	if (present)
		cfg.cache_history_spacing = u;
	if (int rc = get_uint(d, t, "kv_swap_ram_mb", 0, static_cast<int64_t>(UINT32_MAX), u,
	                      present))
		return rc;
	if (present)
		cfg.kv_swap_ram_mb = u;
	if (int rc = get_uint(d, t, "kv_swap_disk_mb", 0, static_cast<int64_t>(UINT32_MAX), u,
	                      present))
		return rc;
	if (present)
		cfg.kv_swap_disk_mb = u;
	if (int rc = get_uint(d, t, "kv_swap_disk_writes_gb", 0, static_cast<int64_t>(UINT32_MAX),
	                      u, present))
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
	if (int rc = get_uint(d, t, "moe_cache_slots", 0, static_cast<int64_t>(UINT32_MAX), u,
	                      present))
		return rc;
	if (present)
		cfg.moe_cache_slots = u;
	if (int rc = get_enum(d, t, "moe_cold_tier", "auto, gpu-stream or cpu",
	                      parse_moe_cold_tier_name, cfg.moe_cold_tier, present))
		return rc;
	if (const TomlValue *pv = t.find("prefix_cache_dir")) {
		bool ok = pv->is_string() && !pv->str.empty();
		if (ok) {
			for (unsigned char c : pv->str) {
				if (c < 0x20u || c == 0x7Fu)
					ok = false;
			}
		}
		if (!ok) {
			return d.fail(pv->line,
				      "'prefix_cache_dir' must be a non-empty string without control characters");
		}
		std::string dir = pv->str;
		if (dir == "~" || dir.rfind("~/", 0u) == 0u) {
			const char *home = std::getenv("HOME");
			if (!home || home[0] == '\0') {
				return d.fail(pv->line,
					      "'prefix_cache_dir' '" + shorten(dir) + "': cannot expand '~' because $HOME is not set");
			}
			dir = std::string(home) + dir.substr(1u);
		} else if (dir[0] != '/') {
			if (config_dir.empty()) {
				return d.fail(pv->line,
					      "'prefix_cache_dir' '" + shorten(dir) + "' must be an absolute path or start with '~/'");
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
		m.id         = c.id;
		m.model      = c.id;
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
			m.cache_history_spacing       = std::nullopt;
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
	const std::string dir = slash == std::string::npos ? std::string(".") : (slash == 0u ? "/" : toml_path.substr(0u, slash));
	return canonical_or_same(dir);
}

/* ---- profile overlay helpers ----------------------------------------------------------------- */

bool absent(const JsonValue &obj, const char *key)
{
	const JsonValue *v = obj.find(key);
	return !v || v->is_null();
}

JsonValue text_part(const std::string &text)
{
	JsonValue part = JsonValue::make_object();
	part["type"]   = "text";
	part["text"]   = text;
	return part;
}

std::string with_prompt(const std::string &prompt, const std::string &existing)
{
	return existing.empty() ? prompt : prompt + "\n\n" + existing;
}

void prepend_openai_system(JsonValue &body, const std::string &prompt)
{
	auto &obj = body.as_object();
	auto  it  = obj.find("messages");
	if (it == obj.end() || !it->second.is_array())
		return;
	JsonValue::Array &msgs = it->second.as_array();

	if (!msgs.empty() && msgs.front().is_object()) {
		JsonValue       &first = msgs.front();
		const JsonValue *role  = first.find("role");
		if (role && role->is_string() && (role->as_string() == "system" || role->as_string() == "developer")) {
			const JsonValue *content = first.find("content");
			if (content && content->is_string()) {
				const std::string merged = with_prompt(prompt, content->as_string());
				first["content"]         = merged;
			} else if (content && content->is_array()) {
				first["content"].as_array().insert(first["content"].as_array().begin(),
								   text_part(prompt + "\n\n"));
			} else {
				first["content"] = prompt;
			}
			return;
		}
	}
	JsonValue sys = JsonValue::make_object();
	sys["role"]    = "system";
	sys["content"] = prompt;
	msgs.insert(msgs.begin(), std::move(sys));
}

void prepend_anthropic_system(JsonValue &body, const std::string &prompt)
{
	const JsonValue *sys = body.find("system");
	if (!sys || sys->is_null()) {
		body["system"] = prompt;
	} else if (sys->is_string()) {
		const std::string merged = with_prompt(prompt, sys->as_string());
		body["system"]           = merged;
	} else if (sys->is_array()) {
		auto &arr = body["system"].as_array();
		arr.insert(arr.begin(), text_part(prompt + "\n\n"));
	}
}

void prepend_responses_instructions(JsonValue &body, const std::string &prompt)
{
	const JsonValue *ins = body.find("instructions");
	if (!ins || ins->is_null()) {
		body["instructions"] = prompt;
	} else if (ins->is_string()) {
		const std::string merged = with_prompt(prompt, ins->as_string());
		body["instructions"]     = merged;
	}
}

/* cinder-serve turns thinking off for reasoning.effort "none" and on for any other effort;
 * "medium" is the API's default level. */
void set_reasoning_effort_str(JsonValue &body, const std::string &effort)
{
	const JsonValue *reasoning = body.find("reasoning");
	if (!reasoning || reasoning->is_null()) {
		JsonValue r       = JsonValue::make_object();
		r["effort"]       = effort;
		body["reasoning"] = std::move(r);
	} else if (reasoning->is_object() && absent(*reasoning, "effort")) {
		body["reasoning"]["effort"] = effort;
	}
}

int32_t effort_tier_budget(std::string_view effort)
{
	if (effort == "minimal")
		return 256;
	if (effort == "low")
		return 1024;
	if (effort == "medium")
		return 4096;
	if (effort == "high")
		return 16384;
	return -1;
}

void prepend_ollama_generate_system(JsonValue &body, const std::string &prompt)
{
	const JsonValue *raw = body.find("raw");
	if (raw && raw->is_bool() && raw->as_bool(false))
		return;
	const JsonValue *sys = body.find("system");
	if (!sys || sys->is_null()) {
		body["system"] = prompt;
	} else if (sys->is_string()) {
		const std::string merged = with_prompt(prompt, sys->as_string());
		body["system"] = merged;
	}
}

void apply_ollama_overlay(const RouterProfile &profile, bool is_generate, JsonValue &body)
{
	const bool has_any_option = profile.temperature || profile.top_p || profile.top_k ||
	                            profile.min_p || profile.typical_p || profile.repeat_penalty ||
	                            profile.repeat_last_n || profile.presence_penalty ||
	                            profile.frequency_penalty || profile.max_tokens;
	if (has_any_option) {
		const JsonValue *opts = body.find("options");
		if (!opts || opts->is_null()) {
			body["options"] = JsonValue::make_object();
			opts = body.find("options");
		}
		if (opts && opts->is_object()) {
			JsonValue &o = body["options"];
			if (profile.temperature && absent(o, "temperature"))
				o["temperature"] = *profile.temperature;
			if (profile.top_p && absent(o, "top_p"))
				o["top_p"] = std::max(*profile.top_p, 0.01);
			if (profile.top_k && absent(o, "top_k"))
				o["top_k"] = static_cast<int64_t>(*profile.top_k);
			if (profile.min_p && absent(o, "min_p"))
				o["min_p"] = *profile.min_p;
			if (profile.typical_p && absent(o, "typical_p"))
				o["typical_p"] = *profile.typical_p;
			if (profile.repeat_penalty && absent(o, "repeat_penalty"))
				o["repeat_penalty"] = *profile.repeat_penalty;
			if (profile.repeat_last_n && absent(o, "repeat_last_n"))
				o["repeat_last_n"] = static_cast<int64_t>(*profile.repeat_last_n);
			if (profile.presence_penalty && absent(o, "presence_penalty"))
				o["presence_penalty"] = *profile.presence_penalty;
			if (profile.frequency_penalty && absent(o, "frequency_penalty"))
				o["frequency_penalty"] = *profile.frequency_penalty;
			if (profile.max_tokens && absent(o, "num_predict"))
				o["num_predict"] = static_cast<int64_t>(*profile.max_tokens);
		}
	}

	if (absent(body, "think")) {
		if (!profile.reasoning_effort.empty()) {
			if (profile.reasoning_effort == "none")
				body["think"] = false;
			else if (profile.reasoning_effort == "minimal")
				body["think"] = "low";
			else
				body["think"] = profile.reasoning_effort;
		} else if (profile.enable_thinking) {
			body["think"] = *profile.enable_thinking;
		} else if (profile.thinking_token_budget && *profile.thinking_token_budget == 0) {
			body["think"] = false;
		}
	}

	if (!profile.system_prompt.empty()) {
		if (is_generate)
			prepend_ollama_generate_system(body, profile.system_prompt);
		else
			prepend_openai_system(body, profile.system_prompt);
	}
}

} /* namespace */

/* ---- public API ------------------------------------------------------------------------------ */

bool parse_canonical_device_id(std::string_view id, FitGpuChoice &out_kind, uint32_t &out_index)
{
	if (id == "metal") {
		out_kind = FitGpuChoice::Metal;
		out_index = 0u;
		return true;
	}
	FitGpuChoice kind = FitGpuChoice::Hip;
	std::string_view rest;
	if (id.size() > 4u && id.substr(0u, 4u) == "hip:") {
		kind = FitGpuChoice::Hip;
		rest = id.substr(4u);
	} else if (id.size() > 5u && id.substr(0u, 5u) == "cuda:") {
		kind = FitGpuChoice::Cuda;
		rest = id.substr(5u);
	} else {
		return false;
	}
	if (rest.empty() || rest.size() > 2u || (rest.size() > 1u && rest[0] == '0'))
		return false;
	uint32_t idx = 0u;
	for (char c : rest) {
		if (c < '0' || c > '9')
			return false;
		idx = idx * 10u + static_cast<uint32_t>(c - '0');
	}
	if (idx > 15u)
		return false;
	out_kind = kind;
	out_index = idx;
	return true;
}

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

	uint64_t mult     = 1u;
	bool     has_unit = false;
	if (t.back() == 's' || t.back() == 'm' || t.back() == 'h') {
		mult     = t.back() == 's' ? 1u : (t.back() == 'm' ? 60u : 3600u);
		has_unit = true;
		t.pop_back();
	}
	if (t.empty() || t.front() < '0' || t.front() > '9')
		return false;
	size_t p = 0u;
	while (p < t.size() && t[p] >= '0' && t[p] <= '9')
		++p;
	const size_t int_end = p;
	bool         frac    = false;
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
		const double secs  = value * static_cast<double>(mult);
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

int load_router_config(const std::string &toml_path, const std::string &models_dir,
                       bool allow_auto_pull, RouterConfig &out, std::string *err,
                       std::optional<bool> experimental_multi_egpu_override)
{
	RouterConfig cfg;
	cfg.models_dir  = models_dir;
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
	if (const char *env_multi = std::getenv("CINDER_EXPERIMENTAL_MULTI_EGPU");
	    env_multi &&
	    (std::strcmp(env_multi, "1") == 0 || std::strcmp(env_multi, "true") == 0)) {
		cfg.experimental_multi_egpu = true;
	}

	TomlTable root;
	if (!toml_path.empty()) {
		if (int rc = parse_toml_file(toml_path, root, err))
			return rc;
	}
	const Diag d{toml_path.empty() ? std::string("router config") : toml_path, err};

	if (const auto *bad = find_unknown_key(root, {"router", "devices", "models"})) {
		return d.fail(bad->second.line,
		              "unknown top-level key '" + bad->first +
		                      "' (expected [router], [[devices]], and [[models]])");
	}
	LoadCtx ctx;
	ctx.config_dir      = config_directory(toml_path);
	ctx.models_dir      = models_dir;
	ctx.allow_auto_pull = allow_auto_pull;

	if (const TomlValue *rv = root.find("router")) {
		if (!rv->is_table())
			return d.fail(rv->line, "'router' must be a table ([router])");
		if (int rc = parse_router_table(d, rv->table, ctx.config_dir, cfg))
			return rc;
	}
	if (experimental_multi_egpu_override.has_value())
		cfg.experimental_multi_egpu = *experimental_multi_egpu_override;
	if (const TomlValue *dv = root.find("devices")) {
		const bool empty_array = dv->is_array() && dv->items.empty();
		if (!dv->is_array_of_tables() && !empty_array)
			return d.fail(dv->line,
			              "'devices' must be an array of tables ([[devices]])");
		std::set<std::string> seen_devs;
		uint32_t enabled_egpus = 0u;
		for (const TomlTable &entry : dv->tables) {
			if (int rc = reject_unknown_keys(
				    d, entry, {"id", "kind", "socket", "vram_budget_gb", "enabled"},
				    "[[devices]]"))
				return rc;
			RouterDeviceConfig dev;
			dev.line = entry.line;
			bool present = false;
			if (int rc = get_string(d, entry, "id", dev.id, present))
				return rc;
			if (!present)
				return d.fail(entry.line,
				              "[[devices]] entry is missing required key 'id'");
			FitGpuChoice id_kind{};
			uint32_t id_index = 0u;
			if (!parse_canonical_device_id(dev.id, id_kind, id_index) ||
			    (id_kind != FitGpuChoice::Hip && id_kind != FitGpuChoice::Cuda)) {
				return d.fail(entry.find("id")->line,
				              "[[devices]] 'id' must be \"hip:<0..15>\" or "
				              "\"cuda:<0..15>\"");
			}
			if (!seen_devs.insert(dev.id).second) {
				return d.fail(entry.find("id")->line, "duplicate device id '" +
				                                              dev.id +
				                                              "' in [[devices]]");
			}
			std::string kind_str;
			if (int rc = get_string(d, entry, "kind", kind_str, present))
				return rc;
			if (!present) {
				dev.kind = id_kind;
			} else {
				if (kind_str == "hip")
					dev.kind = FitGpuChoice::Hip;
				else if (kind_str == "cuda")
					dev.kind = FitGpuChoice::Cuda;
				else
					return d.fail(
						entry.find("kind")->line,
						"[[devices]] 'kind' must be \"hip\" or \"cuda\"");
				if (dev.kind != id_kind) {
					return d.fail(
						entry.find("kind")->line,
						"[[devices]] 'kind' does not match device id '" +
							dev.id + "'");
				}
			}
			if (int rc = get_string(d, entry, "socket", dev.socket, present))
				return rc;
			if (present) {
				const int sline = entry.find("socket")->line;
				if (dev.kind != FitGpuChoice::Hip) {
					return d.fail(sline,
					              "[[devices]] 'socket' is valid only for kind "
					              "= \"hip\"");
				}
				if (dev.socket.empty()) {
					return d.fail(sline,
					              "[[devices]] 'socket' must be non-empty");
				}
				for (unsigned char c : dev.socket) {
					if (c < 0x20u || c == 0x7Fu) {
						return d.fail(sline,
						              "[[devices]] 'socket' must not "
						              "contain control characters");
					}
				}
				if (dev.socket.rfind("~/", 0u) == 0u) {
					const char *home = std::getenv("HOME");
					if (!home || home[0] == '\0') {
						return d.fail(sline,
						              "[[devices]] 'socket' cannot expand "
						              "'~' because $HOME is not set");
					}
					dev.socket = std::string(home) + dev.socket.substr(1u);
					for (unsigned char c : dev.socket) {
						if (c < 0x20u || c == 0x7Fu) {
							return d.fail(sline,
							              "[[devices]] 'socket' must "
							              "not contain control "
							              "characters");
						}
					}
				} else if (dev.socket[0] != '/') {
					return d.fail(sline,
					              "[[devices]] 'socket' must be an absolute "
					              "path starting with '/' or '~/'");
				}
				if (dev.socket.size() >= sizeof(sockaddr_un::sun_path)) {
					return d.fail(
						sline,
						"[[devices]] 'socket' path exceeds Unix socket "
						"limit (" +
							std::to_string(
								sizeof(sockaddr_un::sun_path) -
								1u) +
							" bytes)");
				}
			}
			double vgb = 0.0;
			if (int rc = get_double(d, entry, "vram_budget_gb", 0.0, 1048576.0, vgb,
			                        present))
				return rc;
			if (present)
				dev.vram_budget_gb = vgb;
			if (int rc = get_bool(d, entry, "enabled", dev.enabled, present))
				return rc;
			if (dev.enabled)
				++enabled_egpus;
			cfg.devices.push_back(std::move(dev));
		}
		if (!cfg.experimental_multi_egpu && enabled_egpus > 1u) {
			return d.fail(dv->line,
			              "more than one enabled external GPU in [[devices]] requires "
			              "[router] experimental_multi_egpu = true (macrdna/macnv "
			              "currently support one active eGPU)");
		}
		uint32_t enabled_hip_egpus = 0u;
		for (const auto &dev : cfg.devices) {
			if (dev.enabled && dev.kind == FitGpuChoice::Hip)
				++enabled_hip_egpus;
		}
		if (enabled_hip_egpus > 1u) {
			std::set<std::string> seen_sockets;
			for (const auto &dev : cfg.devices) {
				if (!dev.enabled || dev.kind != FitGpuChoice::Hip)
					continue;
				if (dev.socket.empty()) {
					return d.fail(
						dev.line,
						"[[devices]] entry '" + dev.id +
							"' must set an explicit 'socket' when "
							"multiple HIP devices are enabled");
				}
				if (!seen_sockets.insert(dev.socket).second) {
					return d.fail(dev.line,
					              "duplicate [[devices]] HIP 'socket' '" +
					                      dev.socket + "' on '" + dev.id + "'");
				}
			}
		}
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
					      "'prefix_cache_disk = true' requires [router] prefix_cache_disk_mb > 0");
			}
			if (m.kv_swap_disk.has_value() && *m.kv_swap_disk &&
			    cfg.kv_swap_disk_mb == 0u) {
				return d.fail(entry.find("kv_swap_disk")->line,
				              "'kv_swap_disk = true' requires [router] "
				              "kv_swap_disk_mb > 0");
			}
			if (!m.device.empty() && m.device != "metal" && !cfg.devices.empty()) {
				bool matched = false;
				for (const auto &dev : cfg.devices) {
					if (dev.id == m.device && dev.enabled) {
						matched = true;
						break;
					}
				}
				if (!matched) {
					return d.fail(
						entry.find("device")->line,
						"model '" + m.id + "' targets device '" + m.device +
							"' which is not enabled in [[devices]]");
				}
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
	cfg.models.erase(
		std::remove_if(cfg.models.begin(), cfg.models.end(),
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
	out_model   = nullptr;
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
				out_model   = &m;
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

void apply_profile_overlay(const RouterProfile &profile,
			   const std::string &canonical_model_id,
			   ProfileApiDialect dialect,
			   JsonValue &body)
{
	if (!body.is_object())
		return;
	body["model"] = canonical_model_id;

	if (dialect == ProfileApiDialect::OllamaChat ||
	    dialect == ProfileApiDialect::OllamaGenerate) {
		apply_ollama_overlay(profile, dialect == ProfileApiDialect::OllamaGenerate, body);
		return;
	}

	if (profile.temperature && absent(body, "temperature"))
		body["temperature"] = *profile.temperature;
	if (profile.top_p && absent(body, "top_p"))
		body["top_p"] = *profile.top_p;
	if (profile.min_p && absent(body, "min_p"))
		body["min_p"] = *profile.min_p;
	if (profile.repeat_penalty && absent(body, "repeat_penalty"))
		body["repeat_penalty"] = *profile.repeat_penalty;

	if (dialect == ProfileApiDialect::OpenAiResponses) {
		if (profile.typical_p && absent(body, "typical_p"))
			body["typical_p"] = *profile.typical_p;
		if (profile.repeat_last_n && absent(body, "repeat_last_n"))
			body["repeat_last_n"] = static_cast<int64_t>(*profile.repeat_last_n);
		if (profile.max_tokens && absent(body, "max_output_tokens"))
			body["max_output_tokens"] = static_cast<int64_t>(*profile.max_tokens);
		if (!profile.reasoning_effort.empty())
			set_reasoning_effort_str(body, profile.reasoning_effort);
		else if (profile.enable_thinking)
			set_reasoning_effort_str(body,
			                         *profile.enable_thinking ? "medium" : "none");
		if (!profile.system_prompt.empty())
			prepend_responses_instructions(body, profile.system_prompt);
		return;
	}

	if (profile.top_k && absent(body, "top_k"))
		body["top_k"] = static_cast<int64_t>(*profile.top_k);

	if (dialect == ProfileApiDialect::AnthropicMessages) {
		if (profile.max_tokens && absent(body, "max_tokens"))
			body["max_tokens"] = static_cast<int64_t>(*profile.max_tokens);
		int32_t profile_budget = effort_tier_budget(profile.reasoning_effort);
		if (profile.thinking_token_budget && *profile.thinking_token_budget >= 0)
			profile_budget = *profile.thinking_token_budget;
		const JsonValue *existing_th = body.find("thinking");
		if (!existing_th || existing_th->is_null()) {
			if (profile.enable_thinking && !*profile.enable_thinking) {
				JsonValue th = JsonValue::make_object();
				th["type"] = "disabled";
				body["thinking"] = std::move(th);
			} else if (!profile.reasoning_effort.empty()) {
				JsonValue th = JsonValue::make_object();
				if (profile.reasoning_effort == "none") {
					th["type"] = "disabled";
				} else {
					th["type"] = "enabled";
					if (profile_budget >= 0) {
						th["budget_tokens"] =
							static_cast<int64_t>(profile_budget);
					}
				}
				body["thinking"] = std::move(th);
			} else if (profile.thinking_token_budget) {
				if (*profile.thinking_token_budget == 0) {
					JsonValue th = JsonValue::make_object();
					th["type"] = "disabled";
					body["thinking"] = std::move(th);
				} else if (*profile.thinking_token_budget > 0) {
					JsonValue th = JsonValue::make_object();
					th["type"] = "enabled";
					th["budget_tokens"] = static_cast<int64_t>(
						*profile.thinking_token_budget);
					body["thinking"] = std::move(th);
				} else if (profile.enable_thinking) {
					JsonValue th = JsonValue::make_object();
					th["type"] =
						*profile.enable_thinking ? "enabled" : "disabled";
					body["thinking"] = std::move(th);
				}
			} else if (profile.enable_thinking) {
				JsonValue th = JsonValue::make_object();
				th["type"] = *profile.enable_thinking ? "enabled" : "disabled";
				body["thinking"] = std::move(th);
			}
		} else if (existing_th->is_object() && absent(*existing_th, "budget_tokens") &&
		           profile_budget >= 0) {
			const JsonValue *tt = existing_th->find("type");
			if (tt && tt->is_string() &&
			    (tt->as_string() == "enabled" || tt->as_string() == "adaptive")) {
				body["thinking"]["budget_tokens"] =
					static_cast<int64_t>(profile_budget);
			}
		}
		if (!profile.system_prompt.empty())
			prepend_anthropic_system(body, profile.system_prompt);
		return;
	}

	if (profile.typical_p && absent(body, "typical_p"))
		body["typical_p"] = *profile.typical_p;
	if (profile.repeat_last_n && absent(body, "repeat_last_n"))
		body["repeat_last_n"] = static_cast<int64_t>(*profile.repeat_last_n);
	if (profile.max_tokens && absent(body, "max_tokens") && absent(body, "max_completion_tokens"))
		body["max_tokens"] = static_cast<int64_t>(*profile.max_tokens);
	if (profile.presence_penalty && absent(body, "presence_penalty"))
		body["presence_penalty"] = *profile.presence_penalty;
	if (profile.frequency_penalty && absent(body, "frequency_penalty"))
		body["frequency_penalty"] = *profile.frequency_penalty;
	/* Treat OpenAI thinking controls as one group so profile defaults never override an
	 * explicit client reasoning_effort, thinking_token_budget, or enable_thinking. */
	const JsonValue *kw = body.find("chat_template_kwargs");
	const bool client_set_kw_think = kw && kw->is_object() && !absent(*kw, "enable_thinking");
	const bool client_set_thinking = !absent(body, "thinking_token_budget") ||
	                                 !absent(body, "reasoning_effort") || client_set_kw_think;
	if (!client_set_thinking) {
		if (profile.thinking_token_budget) {
			body["thinking_token_budget"] =
				static_cast<int64_t>(*profile.thinking_token_budget);
		}
		if (!profile.reasoning_effort.empty())
			body["reasoning_effort"] = profile.reasoning_effort;
		if (profile.enable_thinking) {
			if (!kw || kw->is_null()) {
				JsonValue o = JsonValue::make_object();
				o["enable_thinking"] = *profile.enable_thinking;
				body["chat_template_kwargs"] = std::move(o);
			} else if (kw->is_object()) {
				body["chat_template_kwargs"]["enable_thinking"] =
					*profile.enable_thinking;
			}
		}
	}
	if (!profile.system_prompt.empty())
		prepend_openai_system(body, profile.system_prompt);
}

} /* namespace cinder::cli */
