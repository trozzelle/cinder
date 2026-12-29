/*
 * Cinder CLI: src/cli/cinder_bench.cpp
 */

#include "cli/cinder_bench.h"
#include "cli/cinder_http_client.h"
#include "cli/cinder_models.h"
#include "cli/cinder_power.h"
#include "core/engine_options.h"
#include "base/json.h"
#include "formats/model_store.h"
#include "base/net_socket.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <poll.h>
#include <sstream>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
extern char **environ;

namespace cinder::cli {
namespace {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string trim_ws(std::string_view s)
{
	size_t lo = 0u;
	while (lo < s.size() && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n'))
		++lo;
	size_t hi = s.size();
	while (hi > lo && (s[hi - 1u] == ' ' || s[hi - 1u] == '\t' || s[hi - 1u] == '\r' || s[hi - 1u] == '\n'))
		--hi;
	return std::string(s.substr(lo, hi - lo));
}

bool parse_u32_strict(const std::string &s, uint32_t &out)
{
	if (s.empty())
		return false;
	for (char c : s) {
		if (!std::isdigit(static_cast<unsigned char>(c)))
			return false;
	}
	errno = 0;
	char *end = nullptr;
	const unsigned long v = std::strtoul(s.c_str(), &end, 10);
	if (errno != 0 || !end || *end != '\0' || v > 0xfffffffful)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

bool parse_u64_strict(const std::string &s, uint64_t &out)
{
	if (s.empty())
		return false;
	for (char c : s) {
		if (!std::isdigit(static_cast<unsigned char>(c)))
			return false;
	}
	errno = 0;
	char *end = nullptr;
	const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
	if (errno != 0 || !end || *end != '\0')
		return false;
	out = static_cast<uint64_t>(v);
	return true;
}

bool parse_double_strict(const std::string &s, double &out)
{
	if (s.empty())
		return false;
	errno = 0;
	char *end = nullptr;
	const double v = std::strtod(s.c_str(), &end);
	if (errno != 0 || !end || *end != '\0' || !std::isfinite(v))
		return false;
	out = v;
	return true;
}

std::vector<std::string> split_csv_dedup(std::string_view raw)
{
	std::vector<std::string> out;
	size_t pos = 0u;
	while (pos <= raw.size()) {
		const size_t comma = raw.find(',', pos);
		const std::string_view tok = (comma == std::string_view::npos)
						     ? raw.substr(pos)
						     : raw.substr(pos, comma - pos);
		const std::string trimmed = trim_ws(tok);
		if (!trimmed.empty() &&
		    std::find(out.begin(), out.end(), trimmed) == out.end()) {
			out.push_back(trimmed);
		}
		if (comma == std::string_view::npos)
			break;
		pos = comma + 1u;
	}
	return out;
}

bool parse_u32_csv(const char *flag,
		   const std::string &raw,
		   uint32_t min_val,
		   uint32_t max_val,
		   std::vector<uint32_t> &out,
		   std::string &err)
{
	out.clear();
	size_t pos = 0u;
	while (pos <= raw.size()) {
		const size_t comma = raw.find(',', pos);
		const std::string item = trim_ws((comma == std::string::npos)
							 ? std::string_view(raw).substr(pos)
							 : std::string_view(raw).substr(pos, comma - pos));
		uint32_t v = 0u;
		if (!parse_u32_strict(item, v) || v < min_val || v > max_val) {
			err = std::string(flag) + ": invalid value '" + item + "' (expected " +
			      std::to_string(min_val) + ".." + std::to_string(max_val) + ")";
			return false;
		}
		if (std::find(out.begin(), out.end(), v) == out.end())
			out.push_back(v);
		if (comma == std::string::npos)
			break;
		pos = comma + 1u;
	}
	if (out.empty()) {
		err = std::string(flag) + ": expected at least one value";
		return false;
	}
	return true;
}

std::string prompt_prefix(uint64_t seed, bool warm_prefix, uint64_t nonce_seq, uint32_t worker_idx)
{
	if (warm_prefix)
		return "[bench warm " + std::to_string(seed) + "] ";
	/* Put varying nonce_seq + worker_idx first so token 0 differs across cells, repeats, and runs. */
	return std::to_string(nonce_seq) + "-" + std::to_string(worker_idx) + "-" +
	       std::to_string(seed) + " [bench] ";
}

const std::vector<std::string_view> &corpus_words()
{
	static const std::vector<std::string_view> kWords = []() {
		static constexpr std::string_view kText =
			"Modern computing systems combine unified host memory with high-bandwidth discrete accelerators "
			"across peripheral interconnects to evaluate large transformer architectures efficiently. "
			"During prompt processing, matrix multiplications saturate tensor cores while paged key-value "
			"caches organize attention history into fixed blocks that minimize fragmentation and copy overhead. "
			"During token generation, memory bandwidth governs latency per step as layer weights stream from "
			"local graphics memory or unified system RAM into compact register tiles and shared scratchpads. "
			"Careful scheduling overlaps host command submission with device kernel execution so bubbles remain "
			"small across deep stacks of attention, normalization, gated linear recurrence, and mixture-of-experts "
			"feedforward layers. Engineers measure prefill speed, time to first token, inter-token decode cadence, "
			"and concurrent batch throughput across varied sequence lengths to validate algorithmic improvements, "
			"quantization formats, and cache policies before deploying models to interactive developer workflows. "
			"Observing steady progression across warm and cold runs reveals whether performance bottlenecks lie "
			"in weight bandwidth, attention scaling, host dispatch overhead, or cross-device activation transfers. ";
		std::vector<std::string_view> words;
		size_t i = 0u;
		while (i < kText.size()) {
			while (i < kText.size() && kText[i] == ' ')
				++i;
			const size_t start = i;
			while (i < kText.size() && kText[i] != ' ')
				++i;
			if (i > start)
				words.push_back(kText.substr(start, i - start));
		}
		return words;
	}();
	return kWords;
}

constexpr std::string_view kContinuationTail =
	" Continue writing a detailed technical chronicle with numbered observations without stopping: 1.";

std::string assemble_corpus_prompt(const std::string &prefix, size_t n_words, bool include_tail)
{
	const auto &words = corpus_words();
	std::string out;
	out.reserve(prefix.size() + n_words * 7u + (include_tail ? kContinuationTail.size() : 0u));
	out += prefix;
	for (size_t i = 0u; i < n_words; ++i) {
		if (i > 0u)
			out.push_back(' ');
		out.append(words[i % words.size()]);
	}
	if (include_tail)
		out.append(kContinuationTail);
	return out;
}

double percentile_sorted(const std::vector<double> &sorted, double q)
{
	if (sorted.empty())
		return 0.0;
	if (sorted.size() == 1u)
		return sorted[0];
	const double pos = q * static_cast<double>(sorted.size() - 1u);
	const size_t lo  = static_cast<size_t>(std::floor(pos));
	const size_t hi  = std::min(sorted.size() - 1u, lo + 1u);
	const double t   = pos - static_cast<double>(lo);
	return sorted[lo] * (1.0 - t) + sorted[hi] * t;
}

std::string fmt_fixed(double v, int prec)
{
	std::ostringstream oss;
	oss << std::fixed << std::setprecision(prec) << v;
	return oss.str();
}

std::string fmt_stat_cell(const ScalarStats &st, uint32_t repeats, int prec)
{
	if (st.mean <= 0.0 && st.max <= 0.0)
		return "-";
	if (repeats >= 2u && st.stddev > 0.0)
		return fmt_fixed(st.mean, prec) + " ± " + fmt_fixed(st.stddev, prec);
	return fmt_fixed(st.mean, prec);
}

std::string fmt_tokens_cell(uint32_t target, double actual_mean)
{
	if (actual_mean <= 0.0)
		return std::to_string(target);
	const double rel = std::fabs(actual_mean - static_cast<double>(target)) /
			   static_cast<double>(std::max<uint32_t>(target, 1u));
	if (rel > 0.05)
		return std::to_string(target) + " (" + std::to_string(static_cast<uint64_t>(std::llround(actual_mean))) + ")";
	return std::to_string(target);
}

std::string fmt_delta_pct(bool matched, double pct)
{
	if (!matched)
		return "-";
	std::ostringstream oss;
	if (pct >= 0.0)
		oss << "+";
	oss << std::fixed << std::setprecision(1) << pct << "%";
	return oss.str();
}

std::string csv_escape(std::string_view s)
{
	bool need_quotes = false;
	for (char c : s) {
		if (c == ',' || c == '"' || c == '\n' || c == '\r') {
			need_quotes = true;
			break;
		}
	}
	if (!need_quotes)
		return std::string(s);
	std::string out;
	out.reserve(s.size() + 4u);
	out.push_back('"');
	for (char c : s) {
		if (c == '"')
			out.push_back('"');
		out.push_back(c);
	}
	out.push_back('"');
	return out;
}

JsonValue stats_to_json(const ScalarStats &s)
{
	JsonValue obj = JsonValue::make_object();
	obj["mean"]   = s.mean;
	obj["stddev"] = s.stddev;
	obj["p50"]    = s.p50;
	obj["p95"]    = s.p95;
	obj["min"]    = s.min;
	obj["max"]    = s.max;
	return obj;
}

const char *driver_kind_name(BenchDriverKind k)
{
	return (k == BenchDriverKind::Infer) ? "infer" : "serve";
}

} /* namespace */

int parse_bench_args(const std::vector<std::string> &args, BenchOptions &out, std::string &err)
{
	out = BenchOptions{};
	err.clear();

	if (const char *env_key = std::getenv("CINDER_API_KEY"); env_key && env_key[0] != '\0')
		out.api_key = env_key;

	bool have_model = false;

	auto take_value = [&](size_t &i, const std::string &arg, const std::string &flag_name, std::string &val) -> bool {
		const size_t eq = arg.find('=');
		if (eq != std::string::npos) {
			val = arg.substr(eq + 1u);
			return true;
		}
		if (i + 1u >= args.size()) {
			err = flag_name + " requires a value";
			return false;
		}
		val = args[++i];
		return true;
	};

	auto match_flag = [](const std::string &arg, const char *f1, const char *f2 = nullptr) -> bool {
		auto check = [&](const char *f) {
			if (!f)
				return false;
			const size_t n = std::strlen(f);
			return arg == f || (arg.size() > n && arg.compare(0u, n, f) == 0 && arg[n] == '=');
		};
		return check(f1) || check(f2);
	};

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &arg = args[i];
		if (arg == "--") {
			out.extra_args.insert(out.extra_args.end(),
					      args.begin() + static_cast<std::ptrdiff_t>(i + 1u),
					      args.end());
			break;
		}
		if (arg == "-h" || arg == "--help") {
			out.help = true;
			return 0;
		}
		if (arg == "--warm-prefix") {
			out.warm_prefix = true;
			continue;
		}
		if (arg == "--keep-awake") {
			out.keep_awake = true;
			continue;
		}
		if (arg == "--no-keep-awake") {
			out.keep_awake = false;
			continue;
		}
		if (arg == "--no-pull") {
			out.no_pull = true;
			continue;
		}
		if (arg == "-q" || arg == "--quiet") {
			out.quiet = true;
			continue;
		}

		std::string val;
		if (match_flag(arg, "-m", "--model")) {
			if (!take_value(i, arg, "--model", val) || val.empty()) {
				if (err.empty())
					err = "--model requires a non-empty value";
				return -EINVAL;
			}
			if (have_model) {
				err = "model specified more than once";
				return -EINVAL;
			}
			out.model  = val;
			have_model = true;
		} else if (match_flag(arg, "--url")) {
			if (!take_value(i, arg, "--url", val) || val.empty()) {
				if (err.empty())
					err = "--url requires a non-empty http:// URL";
				return -EINVAL;
			}
			out.url = val;
		} else if (match_flag(arg, "--api-key")) {
			if (!take_value(i, arg, "--api-key", val))
				return -EINVAL;
			out.api_key = val;
		} else if (match_flag(arg, "--driver")) {
			if (!take_value(i, arg, "--driver", val))
				return -EINVAL;
			if (val == "serve")
				out.driver = BenchDriverKind::Serve;
			else if (val == "infer")
				out.driver = BenchDriverKind::Infer;
			else {
				err = "invalid --driver '" + val + "' (expected serve | infer)";
				return -EINVAL;
			}
		} else if (match_flag(arg, "--mode")) {
			if (!take_value(i, arg, "--mode", val))
				return -EINVAL;
			const auto parsed = split_csv_dedup(val);
			if (parsed.empty()) {
				err = "--mode requires at least one mode";
				return -EINVAL;
			}
			for (const auto &m : parsed) {
				if (!is_canonical_exec_mode(m)) {
					err = "invalid --mode '" + m + "' (expected " +
					      join_canonical_names(
						      canonical_exec_mode_names_with_auto(),
						      " | ") +
					      ")";
					return -EINVAL;
				}
			}
			out.modes         = parsed;
			out.mode_explicit = true;
		} else if (match_flag(arg, "--kv-type")) {
			if (!take_value(i, arg, "--kv-type", val))
				return -EINVAL;
			const auto parsed = split_csv_dedup(val);
			if (parsed.empty()) {
				err = "--kv-type requires at least one format";
				return -EINVAL;
			}
			for (const auto &k : parsed) {
				if (!is_canonical_kv_type(k)) {
					err = "invalid --kv-type '" + k + "' (expected " +
					      join_canonical_names(canonical_kv_type_names(),
					                           " | ") +
					      ")";
					return -EINVAL;
				}
			}
			out.kv_types         = parsed;
			out.kv_type_explicit = true;
		} else if (match_flag(arg, "-p", "--prompt-tokens")) {
			if (!take_value(i, arg, "--prompt-tokens", val))
				return -EINVAL;
			if (!parse_u32_csv("--prompt-tokens", val, 1u, 1048576u, out.prompt_tokens, err))
				return -EINVAL;
		} else if (match_flag(arg, "-n", "--gen-tokens")) {
			if (!take_value(i, arg, "--gen-tokens", val))
				return -EINVAL;
			if (!parse_u32_csv("--gen-tokens", val, 1u, 131072u, out.gen_tokens, err))
				return -EINVAL;
		} else if (match_flag(arg, "-c", "--concurrency")) {
			if (!take_value(i, arg, "--concurrency", val))
				return -EINVAL;
			if (!parse_u32_csv("--concurrency", val, 1u, 64u, out.concurrencies, err))
				return -EINVAL;
		} else if (match_flag(arg, "--warmup")) {
			if (!take_value(i, arg, "--warmup", val))
				return -EINVAL;
			if (!parse_u32_strict(val, out.warmup) || out.warmup > 100u) {
				err = "invalid --warmup '" + val + "' (expected 0..100)";
				return -EINVAL;
			}
		} else if (match_flag(arg, "-r", "--repeats")) {
			if (!take_value(i, arg, "--repeats", val))
				return -EINVAL;
			if (!parse_u32_strict(val, out.repeats) || out.repeats == 0u || out.repeats > 1000u) {
				err = "invalid --repeats '" + val + "' (expected 1..1000)";
				return -EINVAL;
			}
		} else if (match_flag(arg, "--context-len")) {
			if (!take_value(i, arg, "--context-len", val))
				return -EINVAL;
			if (!parse_u32_strict(val, out.context_len) || out.context_len == 0u) {
				err = "invalid --context-len '" + val + "' (expected positive integer)";
				return -EINVAL;
			}
		} else if (match_flag(arg, "--seed")) {
			if (!take_value(i, arg, "--seed", val))
				return -EINVAL;
			if (!parse_u64_strict(val, out.seed)) {
				err = "invalid --seed '" + val + "'";
				return -EINVAL;
			}
		} else if (match_flag(arg, "--startup-timeout")) {
			if (!take_value(i, arg, "--startup-timeout", val))
				return -EINVAL;
			if (!parse_u32_strict(val, out.startup_timeout_sec) ||
			    out.startup_timeout_sec == 0u || out.startup_timeout_sec > 3600u) {
				err = "invalid --startup-timeout '" + val + "' (expected 1..3600)";
				return -EINVAL;
			}
		} else if (match_flag(arg, "--request-timeout")) {
			if (!take_value(i, arg, "--request-timeout", val))
				return -EINVAL;
			if (!parse_u32_strict(val, out.request_timeout_sec) ||
			    out.request_timeout_sec == 0u || out.request_timeout_sec > 86400u) {
				err = "invalid --request-timeout '" + val + "' (expected 1..86400)";
				return -EINVAL;
			}
		} else if (match_flag(arg, "--format")) {
			if (!take_value(i, arg, "--format", val))
				return -EINVAL;
			if (val == "md" || val == "markdown")
				out.format = BenchOutputFormat::Markdown;
			else if (val == "json")
				out.format = BenchOutputFormat::Json;
			else if (val == "csv")
				out.format = BenchOutputFormat::Csv;
			else {
				err = "invalid --format '" + val + "' (expected md | json | csv)";
				return -EINVAL;
			}
		} else if (match_flag(arg, "-o", "--output")) {
			if (!take_value(i, arg, "--output", val) || val.empty()) {
				if (err.empty())
					err = "--output requires a file path";
				return -EINVAL;
			}
			out.output_path = val;
		} else if (match_flag(arg, "--baseline")) {
			if (!take_value(i, arg, "--baseline", val) || val.empty()) {
				if (err.empty())
					err = "--baseline requires a JSON file path";
				return -EINVAL;
			}
			out.baseline_path = val;
		} else if (!arg.empty() && arg[0] != '-') {
			if (have_model) {
				err = "unexpected positional argument '" + arg + "'";
				return -EINVAL;
			}
			out.model  = arg;
			have_model = true;
		} else {
			err = "unknown option '" + arg + "'";
			return -EINVAL;
		}
	}

	if (out.model.empty() && out.url.empty()) {
		err = "either <MODEL> or --url <http://host:port> is required";
		return -EINVAL;
	}
	if (!out.url.empty()) {
		std::string normalized;
		std::string nerr;
		if (cinder::normalize_http_base_url(out.url, normalized, &nerr) != 0) {
			err = "--url must be http://host:port, http+unix://<encoded-path> or "
			      "unix:/path (" +
			      nerr + ")";
			return -EINVAL;
		}
		out.url = std::move(normalized);
	}
	if (out.driver == BenchDriverKind::Infer) {
		if (!out.url.empty()) {
			err = "--driver infer cannot be combined with --url";
			return -EINVAL;
		}
		for (uint32_t c : out.concurrencies) {
			if (c > 1u) {
				err = "--driver infer does not support --concurrency > 1";
				return -EINVAL;
			}
		}
	}
	if (!out.url.empty()) {
		if (out.mode_explicit) {
			err = "--mode cannot be combined with --url (target server is already configured)";
			return -EINVAL;
		}
		if (out.kv_type_explicit) {
			err = "--kv-type cannot be combined with --url (target server is already configured)";
			return -EINVAL;
		}
		out.modes    = {"remote"};
		out.kv_types = {"-"};
	}
	if (out.context_len > 0u) {
		uint32_t max_p = 0u;
		uint32_t max_n = 0u;
		for (uint32_t p : out.prompt_tokens)
			max_p = std::max(max_p, p);
		for (uint32_t n : out.gen_tokens)
			max_n = std::max(max_n, n);
		if (static_cast<uint64_t>(out.context_len) <
		    static_cast<uint64_t>(max_p) + static_cast<uint64_t>(max_n)) {
			err = "--context-len (" + std::to_string(out.context_len) +
			      ") is smaller than max prompt + gen tokens (" +
			      std::to_string(static_cast<uint64_t>(max_p) + static_cast<uint64_t>(max_n)) + ")";
			return -EINVAL;
		}
	}

	return 0;
}

uint32_t resolve_bench_context_len(const BenchOptions &opts)
{
	if (opts.context_len > 0u)
		return opts.context_len;
	uint32_t max_p = 0u;
	uint32_t max_n = 0u;
	for (uint32_t p : opts.prompt_tokens)
		max_p = std::max(max_p, p);
	for (uint32_t n : opts.gen_tokens)
		max_n = std::max(max_n, n);
	const uint64_t needed = static_cast<uint64_t>(max_p) + static_cast<uint64_t>(max_n) + 256ull;
	return static_cast<uint32_t>(std::max<uint64_t>(2048ull, needed));
}

std::vector<BenchCellSpec> expand_bench_cells(const BenchOptions &opts)
{
	std::vector<BenchCellSpec> cells;
	cells.reserve(opts.modes.size() * opts.kv_types.size() *
		      opts.prompt_tokens.size() * opts.gen_tokens.size() * opts.concurrencies.size());
	for (const auto &mode : opts.modes) {
		for (const auto &kv : opts.kv_types) {
			for (uint32_t p : opts.prompt_tokens) {
				for (uint32_t n : opts.gen_tokens) {
					for (uint32_t c : opts.concurrencies) {
						BenchCellSpec cell;
						cell.mode          = mode;
						cell.kv_type       = kv;
						cell.prompt_tokens = p;
						cell.gen_tokens    = n;
						cell.concurrency   = c;
						cells.push_back(std::move(cell));
					}
				}
			}
		}
	}
	return cells;
}

std::string build_synthetic_prompt_estimated(uint32_t target_tokens,
					     double chars_per_token,
					     uint64_t seed,
					     bool warm_prefix,
					     uint64_t nonce_seq,
					     uint32_t worker_idx)
{
	const double cpt = std::clamp(chars_per_token, 1.5, 8.0);
	const std::string pfx = prompt_prefix(seed, warm_prefix, nonce_seq, worker_idx);
	const double target_chars = static_cast<double>(std::max<uint32_t>(target_tokens, 1u)) * cpt;
	const bool use_tail = target_chars > static_cast<double>(pfx.size() + kContinuationTail.size() + 16u);
	const double overhead = static_cast<double>(pfx.size() + (use_tail ? kContinuationTail.size() : 0u));
	if (target_chars <= overhead) {
		if (target_tokens <= 4u)
			return "Hello";
		return pfx + "Continue:";
	}
	const size_t body_chars = static_cast<size_t>(std::max(1.0, target_chars - overhead));
	const auto &words = corpus_words();
	std::string out;
	out.reserve(static_cast<size_t>(target_chars) + 64u);
	out += pfx;
	size_t idx = 0u;
	while (out.size() - pfx.size() < body_chars) {
		if (idx > 0u)
			out.push_back(' ');
		out.append(words[idx % words.size()]);
		++idx;
	}
	if (use_tail)
		out.append(kContinuationTail);
	return out;
}

std::string build_synthetic_prompt_exact(const cinder::Tokenizer &tok,
					 uint32_t target_tokens,
					 uint64_t seed,
					 bool warm_prefix,
					 uint64_t nonce_seq,
					 uint32_t worker_idx)
{
	const uint32_t want = std::max<uint32_t>(target_tokens, 1u);
	const std::string pfx = prompt_prefix(seed, warm_prefix, nonce_seq, worker_idx);
	auto count_toks = [&](const std::string &s) -> size_t {
		return tok.encode(s, false).size();
	};

	/* Check whether prefix + tail fits inside target_tokens. */
	const size_t pfx_tail_toks = count_toks(pfx + std::string(kContinuationTail));
	const bool use_tail = (pfx_tail_toks + 4u <= want);

	if (!use_tail) {
		const size_t pfx_toks = count_toks(pfx);
		if (pfx_toks >= want) {
			/* Very tiny target_tokens: encode prefix and trim token IDs directly. */
			auto ids = tok.encode(pfx, false);
			if (ids.size() > want)
				ids.resize(want);
			const std::string decoded = tok.decode(ids);
			return decoded.empty() ? std::string("Hello") : decoded;
		}
	}

	/* Exponential bracket search on word count, then binary search. */
	size_t lo = 0u;
	size_t hi = std::max<size_t>(1u, static_cast<size_t>(want));
	while (count_toks(assemble_corpus_prompt(pfx, hi, use_tail)) < want && hi < 2097152u) {
		lo = hi;
		hi *= 2u;
	}

	std::string best = assemble_corpus_prompt(pfx, lo, use_tail);
	size_t best_diff = (count_toks(best) > want) ? (count_toks(best) - want) : (want - count_toks(best));

	while (lo <= hi) {
		const size_t mid = lo + (hi - lo) / 2u;
		std::string cand = assemble_corpus_prompt(pfx, mid, use_tail);
		const size_t n = count_toks(cand);
		const size_t diff = (n > want) ? (n - want) : (want - n);
		if (diff < best_diff) {
			best_diff = diff;
			best      = std::move(cand);
			if (diff == 0u)
				return best;
		}
		if (n < want)
			lo = mid + 1u;
		else {
			if (mid == 0u)
				break;
			hi = mid - 1u;
		}
	}
	return best;
}

int parse_cinder_infer_stats_line(std::string_view stderr_text, ParsedInferStats &out)
{
	out = ParsedInferStats{};
	size_t pos = 0u;
	std::string_view matched_line;
	while (pos < stderr_text.size()) {
		const size_t nl = stderr_text.find('\n', pos);
		std::string_view line = (nl == std::string_view::npos)
						? stderr_text.substr(pos)
						: stderr_text.substr(pos, nl - pos);
		if (!line.empty() && line.back() == '\r')
			line.remove_suffix(1u);
		if (line.find("[cinder-infer]") != std::string_view::npos &&
		    line.find("prompt_tokens=") != std::string_view::npos) {
			matched_line = line;
		}
		if (nl == std::string_view::npos)
			break;
		pos = nl + 1u;
	}
	if (matched_line.empty())
		return -ENOENT;

	bool has_prompt = false;
	bool has_gen    = false;
	bool has_pp     = false;
	bool has_tg     = false;

	size_t i = 0u;
	while (i < matched_line.size()) {
		while (i < matched_line.size() && std::isspace(static_cast<unsigned char>(matched_line[i])))
			++i;
		const size_t start = i;
		while (i < matched_line.size() && !std::isspace(static_cast<unsigned char>(matched_line[i])))
			++i;
		const std::string_view tok = matched_line.substr(start, i - start);
		const size_t eq = tok.find('=');
		if (eq == std::string_view::npos || eq == 0u || eq + 1u >= tok.size())
			continue;
		const std::string_view k = tok.substr(0u, eq);
		const std::string      v(tok.substr(eq + 1u));

		if (k == "mode") {
			out.mode = v;
		} else if (k == "arch") {
			out.arch = v;
		} else if (k == "prompt_tokens") {
			has_prompt = parse_u32_strict(v, out.prompt_tokens);
		} else if (k == "generated_tokens") {
			has_gen = parse_u32_strict(v, out.generated_tokens);
		} else if (k == "prefill_tok_s") {
			has_pp = parse_double_strict(v, out.prefill_tok_s);
		} else if (k == "decode_tok_s") {
			has_tg = parse_double_strict(v, out.decode_tok_s);
		} else if (k == "handoff_us") {
			(void)parse_double_strict(v, out.handoff_us);
		} else if (k == "state_transfer_ms") {
			(void)parse_double_strict(v, out.state_transfer_ms);
		} else if (k == "spec_accept_rate") {
			(void)parse_double_strict(v, out.spec_accept_rate);
		} else if (k == "zero_copy") {
			out.zero_copy = (v == "true" || v == "1");
		}
	}

	if (!has_prompt || !has_gen || !has_pp || !has_tg)
		return -EIO;
	return 0;
}

ScalarStats compute_scalar_stats(const std::vector<double> &values)
{
	ScalarStats st;
	if (values.empty())
		return st;

	double sum = 0.0;
	for (double v : values)
		sum += v;
	st.mean = sum / static_cast<double>(values.size());

	if (values.size() >= 2u) {
		double sq = 0.0;
		for (double v : values) {
			const double d = v - st.mean;
			sq += d * d;
		}
		st.stddev = std::sqrt(sq / static_cast<double>(values.size() - 1u));
	}

	std::vector<double> sorted = values;
	std::sort(sorted.begin(), sorted.end());
	st.min = sorted.front();
	st.max = sorted.back();
	st.p50 = percentile_sorted(sorted, 0.50);
	st.p95 = percentile_sorted(sorted, 0.95);
	return st;
}

int run_benchmark_suite(const BenchOptions &opts,
			BenchDriver &driver,
			const cinder::Tokenizer *local_tok,
			const volatile sig_atomic_t *cancel_flag,
			const std::function<void(std::string_view)> &progress_cb,
			BenchReport &report)
{
	const uint32_t context_len = resolve_bench_context_len(opts);
	const auto cells = expand_bench_cells(opts);
	report.driver      = opts.driver;
	report.warm_prefix = opts.warm_prefix;
	report.warmup      = opts.warmup;
	report.repeats     = opts.repeats;
	report.results.clear();
	report.results.reserve(cells.size());

	uint32_t max_c = 1u;
	for (uint32_t c : opts.concurrencies)
		max_c = std::max(max_c, c);

	bool any_error = false;
	double remote_chars_per_token = 4.0;
	bool remote_calibrated = false;

	size_t idx = 0u;
	uint64_t global_nonce_seq = 1u;
	if (!opts.url.empty()) {
		/* Salt --url cold nonces with wall time + pid so consecutive runs don't hit warm remote cache. */
		const uint64_t now_us = static_cast<uint64_t>(
			std::chrono::duration_cast<std::chrono::microseconds>(
				std::chrono::system_clock::now().time_since_epoch())
				.count());
		global_nonce_seq = ((now_us ^ (static_cast<uint64_t>(::getpid()) << 16u)) & 0xffffffffull) * 1000ull + 1ull;
	}

	while (idx < cells.size()) {
		if (cancel_flag && *cancel_flag)
			return 130;

		const std::string &group_mode = cells[idx].mode;
		const std::string &group_kv   = cells[idx].kv_type;
		size_t group_end = idx;
		while (group_end < cells.size() &&
		       cells[group_end].mode == group_mode &&
		       cells[group_end].kv_type == group_kv) {
			++group_end;
		}

		if (progress_cb) {
			progress_cb("Preparing mode=" + group_mode + " kv=" + group_kv +
				    " (context_len=" + std::to_string(context_len) + ")...");
		}

		BenchCellContext ctx;
		std::string prep_err;
		int prc = driver.prepare_cell(group_mode, group_kv, max_c, context_len, ctx, &prep_err);
		if (prc == -ECANCELED || (cancel_flag && *cancel_flag)) {
			driver.finish_cell();
			return 130;
		}
		if (prc != 0) {
			any_error = true;
			const std::string msg = prep_err.empty() ? "cell setup failed" : prep_err;
			if (progress_cb)
				progress_cb("ERROR mode=" + group_mode + " kv=" + group_kv + ": " + msg);
			for (size_t k = idx; k < group_end; ++k) {
				BenchCellResult res;
				res.mode                 = cells[k].mode;
				res.resolved_mode        = cells[k].mode;
				res.kv_type              = cells[k].kv_type;
				res.target_prompt_tokens = cells[k].prompt_tokens;
				res.target_gen_tokens    = cells[k].gen_tokens;
				res.concurrency          = cells[k].concurrency;
				res.warm_prefix          = opts.warm_prefix;
				res.status               = "error";
				res.error                = msg;
				report.results.push_back(std::move(res));
			}
			driver.finish_cell();
			idx = group_end;
			continue;
		}

		struct CellGuard {
			BenchDriver *d = nullptr;
			~CellGuard()
			{
				if (d)
					d->finish_cell();
			}
		} guard{&driver};

		if (ctx.has_gpu_telemetry && !report.has_gpu) {
			report.has_gpu = true;
			report.gpu     = ctx.gpu_telemetry;
		}
		if (!ctx.active_model_id.empty() && report.model.id.empty())
			report.model.id = ctx.active_model_id;

		bool need_reprepare = false;

		for (size_t k = idx; k < group_end; ++k) {
			if (cancel_flag && *cancel_flag)
				return 130;

			const BenchCellSpec &cell = cells[k];
			if (need_reprepare) {
				/* Previous cell failed; tear down and re-prepare before attempting next cell. */
				driver.finish_cell();
				ctx = BenchCellContext{};
				prep_err.clear();
				prc = driver.prepare_cell(group_mode, group_kv, max_c, context_len, ctx, &prep_err);
				if (prc == -ECANCELED || (cancel_flag && *cancel_flag))
					return 130;
				if (prc != 0) {
					any_error = true;
					const std::string msg = prep_err.empty() ? "server recovery failed" : prep_err;
					if (progress_cb)
						progress_cb("ERROR mode=" + group_mode + " kv=" + group_kv + ": " + msg);
					for (size_t j = k; j < group_end; ++j) {
						BenchCellResult er;
						er.mode                 = cells[j].mode;
						er.resolved_mode        = cells[j].mode;
						er.kv_type              = cells[j].kv_type;
						er.target_prompt_tokens = cells[j].prompt_tokens;
						er.target_gen_tokens    = cells[j].gen_tokens;
						er.concurrency          = cells[j].concurrency;
						er.warm_prefix          = opts.warm_prefix;
						er.status               = "error";
						er.error                = msg;
						report.results.push_back(std::move(er));
					}
					break;
				}
				need_reprepare = false;
			}

			BenchCellResult res;
			res.mode = (group_mode == "remote" && !ctx.resolved_mode.empty())
					   ? ctx.resolved_mode
					   : cell.mode;
			res.resolved_mode        = ctx.resolved_mode.empty() ? res.mode : ctx.resolved_mode;
			res.fit_reason           = ctx.fit_reason;
			res.kv_type              = cell.kv_type;
			res.target_prompt_tokens = cell.prompt_tokens;
			res.target_gen_tokens    = cell.gen_tokens;
			res.concurrency          = cell.concurrency;
			res.warm_prefix          = opts.warm_prefix;
			res.has_zero_copy        = ctx.has_zero_copy;
			res.zero_copy            = ctx.zero_copy;

			if (progress_cb) {
				progress_cb("Running mode=" + res.resolved_mode + " kv=" + cell.kv_type +
					    " p=" + std::to_string(cell.prompt_tokens) +
					    " n=" + std::to_string(cell.gen_tokens) +
					    " c=" + std::to_string(cell.concurrency) +
					    " (warmup=" + std::to_string(opts.warmup) +
					    ", repeats=" + std::to_string(opts.repeats) + ")...");
			}

			auto make_request = [&](uint32_t iter_idx) -> BenchRequest {
				BenchRequest req;
				req.mode                 = cell.mode;
				req.kv_type              = cell.kv_type;
				req.model_id             = !ctx.active_model_id.empty() ? ctx.active_model_id : opts.model;
				req.target_prompt_tokens = cell.prompt_tokens;
				req.target_gen_tokens    = cell.gen_tokens;
				req.concurrency          = cell.concurrency;
				req.seed                 = opts.seed;
				req.warm_prefix          = opts.warm_prefix;
				req.iteration_index      = iter_idx;
				req.prompts.reserve(cell.concurrency);
				const uint64_t seq = global_nonce_seq++;
				for (uint32_t w = 0u; w < cell.concurrency; ++w) {
					if (local_tok != nullptr) {
						req.prompts.push_back(build_synthetic_prompt_exact(
							*local_tok, cell.prompt_tokens, opts.seed,
							opts.warm_prefix, seq, w));
					} else {
						req.prompts.push_back(build_synthetic_prompt_estimated(
							cell.prompt_tokens, remote_chars_per_token, opts.seed,
							opts.warm_prefix, seq, w));
					}
				}
				return req;
			};

			bool cell_failed = false;
			std::string iter_err;

			/* Warmup iterations (excluded from stats; calibrates remote prompt length once). */
			for (uint32_t w = 0u; w < opts.warmup; ++w) {
				if (cancel_flag && *cancel_flag)
					return 130;
				BenchRequest wreq = make_request(w);
				BenchIterationResult wout;
				const int rc = driver.run_iteration(wreq, wout, &iter_err);
				if (rc == -ECANCELED || (cancel_flag && *cancel_flag))
					return 130;
				if (rc != 0) {
					cell_failed = true;
					break;
				}
				if (local_tok == nullptr && !remote_calibrated &&
				    !wout.requests.empty() &&
				    wout.requests[0].prompt_tokens_from_usage &&
				    wout.requests[0].prompt_tokens >= 32u &&
				    !wreq.prompts.empty()) {
					const double measured = static_cast<double>(wreq.prompts[0].size()) /
								static_cast<double>(wout.requests[0].prompt_tokens);
					remote_chars_per_token = std::clamp(measured, 1.5, 8.0);
					remote_calibrated      = true;
				}
			}

			if (cell_failed) {
				any_error      = true;
				need_reprepare = true;
				res.status     = "error";
				res.error      = iter_err.empty() ? "warmup iteration failed" : iter_err;
				if (progress_cb) {
					progress_cb("ERROR mode=" + res.resolved_mode + " p=" +
						    std::to_string(cell.prompt_tokens) + " n=" +
						    std::to_string(cell.gen_tokens) + " c=" +
						    std::to_string(cell.concurrency) + ": " + res.error);
				}
				report.results.push_back(std::move(res));
				continue;
			}

			std::vector<double> prompt_tok_vals;
			std::vector<double> gen_tok_vals;
			std::vector<double> ttft_vals;
			std::vector<double> prefill_vals;
			std::vector<double> decode_vals;
			std::vector<double> agg_vals;
			std::vector<double> handoff_vals;
			std::vector<double> state_vals;
			std::vector<double> spec_vals;

			for (uint32_t r = 0u; r < opts.repeats; ++r) {
				if (cancel_flag && *cancel_flag)
					return 130;
				BenchRequest mreq = make_request(opts.warmup + r);
				BenchIterationResult mout;
				const int rc = driver.run_iteration(mreq, mout, &iter_err);
				if (rc == -ECANCELED || (cancel_flag && *cancel_flag))
					return 130;
				if (rc != 0) {
					cell_failed = true;
					break;
				}
				for (const auto &s : mout.requests) {
					prompt_tok_vals.push_back(static_cast<double>(s.prompt_tokens));
					gen_tok_vals.push_back(static_cast<double>(s.gen_tokens));
					if (s.ttft_ms > 0.0)
						ttft_vals.push_back(s.ttft_ms);
					if (s.prefill_tok_s > 0.0)
						prefill_vals.push_back(s.prefill_tok_s);
					if (s.decode_tok_s > 0.0)
						decode_vals.push_back(s.decode_tok_s);
					if (s.has_infer_metrics) {
						res.has_infer_metrics = true;
						res.has_zero_copy     = true;
						res.zero_copy         = s.zero_copy;
						if (!s.infer_mode.empty())
							res.resolved_mode = s.infer_mode;
						handoff_vals.push_back(s.handoff_us);
						state_vals.push_back(s.state_transfer_ms);
						spec_vals.push_back(s.spec_accept_rate);
					}
				}
				if (mout.agg_decode_tok_s > 0.0)
					agg_vals.push_back(mout.agg_decode_tok_s);
			}

			if (cell_failed) {
				any_error      = true;
				need_reprepare = true;
				res.status     = "error";
				res.error      = iter_err.empty() ? "measured iteration failed" : iter_err;
				if (progress_cb) {
					progress_cb("ERROR mode=" + res.resolved_mode + " p=" +
						    std::to_string(cell.prompt_tokens) + " n=" +
						    std::to_string(cell.gen_tokens) + " c=" +
						    std::to_string(cell.concurrency) + ": " + res.error);
				}
				report.results.push_back(std::move(res));
				continue;
			}

			res.actual_prompt_tokens_mean = compute_scalar_stats(prompt_tok_vals).mean;
			res.actual_gen_tokens_mean    = compute_scalar_stats(gen_tok_vals).mean;
			res.ttft_ms                   = compute_scalar_stats(ttft_vals);
			res.prefill_tok_s             = compute_scalar_stats(prefill_vals);
			res.decode_tok_s              = compute_scalar_stats(decode_vals);
			res.agg_decode_tok_s          = compute_scalar_stats(agg_vals);
			if (res.has_infer_metrics) {
				res.handoff_us        = compute_scalar_stats(handoff_vals);
				res.state_transfer_ms = compute_scalar_stats(state_vals);
				res.spec_accept_rate  = compute_scalar_stats(spec_vals);
			}
			report.results.push_back(std::move(res));
		}

		idx = group_end;
	}

	return any_error ? 1 : 0;
}

int load_bench_baseline_json(std::string_view json_text,
			     std::vector<BaselineEntry> &out,
			     std::string *err)
{
	out.clear();
	JsonValue root;
	std::string perr;
	if (json_parse(std::string(json_text), root, &perr) != 0 || !root.is_object()) {
		set_err(err, "baseline is not valid JSON" + (perr.empty() ? std::string() : (": " + perr)));
		return -EINVAL;
	}
	const JsonValue *schema = root.find("schema");
	if (!schema || !schema->is_string() || schema->as_string() != "cinder.bench/v1") {
		set_err(err, "baseline JSON schema must be 'cinder.bench/v1'");
		return -EINVAL;
	}
	const JsonValue *results = root.find("results");
	if (!results || !results->is_array()) {
		set_err(err, "baseline JSON missing 'results' array");
		return -EINVAL;
	}

	for (const auto &item : results->as_array()) {
		if (!item.is_object())
			continue;
		if (const JsonValue *st = item.find("status"); st && st->is_string() && st->as_string() != "ok")
			continue;
		const JsonValue *mode = item.find("mode");
		const JsonValue *kv   = item.find("kv_type");
		const JsonValue *tp   = item.find("target_prompt_tokens");
		const JsonValue *tg   = item.find("target_gen_tokens");
		const JsonValue *conc = item.find("concurrency");
		if (!mode || !mode->is_string() || !kv || !kv->is_string() ||
		    !tp || !tp->is_number() || !tg || !tg->is_number() || !conc || !conc->is_number()) {
			continue;
		}
		BaselineEntry e;
		e.key.mode                 = mode->as_string();
		e.key.kv_type              = kv->as_string();
		e.key.target_prompt_tokens = static_cast<uint32_t>(tp->as_int(0));
		e.key.target_gen_tokens    = static_cast<uint32_t>(tg->as_int(0));
		e.key.concurrency          = static_cast<uint32_t>(conc->as_int(1));
		if (const JsonValue *wp = item.find("warm_prefix"); wp && wp->is_bool())
			e.key.warm_prefix = wp->as_bool(false);

		auto read_mean = [&](const char *field, double &dst) {
			if (const JsonValue *obj = item.find(field); obj && obj->is_object()) {
				if (const JsonValue *m = obj->find("mean"); m && m->is_number())
					dst = m->as_double(0.0);
			}
		};
		read_mean("prefill_tok_s", e.prefill_tok_s_mean);
		read_mean("decode_tok_s", e.decode_tok_s_mean);
		read_mean("ttft_ms", e.ttft_ms_mean);
		out.push_back(std::move(e));
	}
	return 0;
}

void apply_bench_baseline(BenchReport &report, const std::vector<BaselineEntry> &baseline)
{
	report.has_baseline = true;
	for (auto &r : report.results) {
		r.baseline = BaselineDelta{};
		if (r.status != "ok")
			continue;
		const BaselineKey k{
			r.mode, r.kv_type, r.target_prompt_tokens,
			r.target_gen_tokens, r.concurrency, r.warm_prefix};
		for (const auto &b : baseline) {
			if (b.key == k) {
				r.baseline.matched = true;
				if (b.prefill_tok_s_mean > 0.0 && r.prefill_tok_s.mean > 0.0) {
					r.baseline.has_prefill = true;
					r.baseline.prefill_pct =
						(r.prefill_tok_s.mean - b.prefill_tok_s_mean) / b.prefill_tok_s_mean * 100.0;
				}
				if (b.decode_tok_s_mean > 0.0 && r.decode_tok_s.mean > 0.0) {
					r.baseline.has_decode = true;
					r.baseline.decode_pct =
						(r.decode_tok_s.mean - b.decode_tok_s_mean) / b.decode_tok_s_mean * 100.0;
				}
				if (b.ttft_ms_mean > 0.0 && r.ttft_ms.mean > 0.0) {
					r.baseline.has_ttft = true;
					r.baseline.ttft_pct =
						(r.ttft_ms.mean - b.ttft_ms_mean) / b.ttft_ms_mean * 100.0;
				}
				break;
			}
		}
	}
}

std::string format_bench_json(const BenchReport &report)
{
	JsonValue root         = JsonValue::make_object();
	root["schema"]         = report.schema;
	root["timestamp_utc"]  = report.timestamp_utc;
	root["cinder_version"] = report.cinder_version;
	root["driver"]         = driver_kind_name(report.driver);
	root["warm_prefix"]    = report.warm_prefix;
	root["warmup"]         = static_cast<int64_t>(report.warmup);
	root["repeats"]        = static_cast<int64_t>(report.repeats);

	JsonValue host   = JsonValue::make_object();
	host["cpu"]      = report.host.cpu;
	host["ram_bytes"] = static_cast<int64_t>(report.host.ram_bytes);
	root["host"]     = std::move(host);

	JsonValue model          = JsonValue::make_object();
	model["id"]              = report.model.id;
	model["path"]            = report.model.path;
	model["arch"]            = report.model.arch;
	model["file_size_bytes"] = static_cast<int64_t>(report.model.file_size_bytes);
	root["model"]            = std::move(model);

	if (report.has_gpu) {
		JsonValue gpu           = JsonValue::make_object();
		gpu["product_name"]     = report.gpu.product_name;
		gpu["gfx_target"]       = report.gpu.gfx_target;
		if (report.gpu.has_mem) {
			gpu["vram_used_bytes"]  = static_cast<int64_t>(report.gpu.vram_used_bytes);
			gpu["vram_total_bytes"] = static_cast<int64_t>(report.gpu.vram_total_bytes);
		}
		if (report.gpu.has_temp)
			gpu["gpu_temp_c"] = report.gpu.gpu_temp_c;
		root["gpu"] = std::move(gpu);
	}

	JsonValue arr = JsonValue::make_array();
	for (const auto &r : report.results) {
		JsonValue item                    = JsonValue::make_object();
		item["mode"]                      = r.mode;
		item["resolved_mode"]             = r.resolved_mode;
		if (!r.fit_reason.empty())
			item["fit_reason"] = r.fit_reason;
		item["kv_type"]                   = r.kv_type;
		item["target_prompt_tokens"]      = static_cast<int64_t>(r.target_prompt_tokens);
		item["target_gen_tokens"]         = static_cast<int64_t>(r.target_gen_tokens);
		item["concurrency"]               = static_cast<int64_t>(r.concurrency);
		item["warm_prefix"]               = r.warm_prefix;
		item["actual_prompt_tokens_mean"] = r.actual_prompt_tokens_mean;
		item["actual_gen_tokens_mean"]    = r.actual_gen_tokens_mean;
		item["ttft_ms"]                   = stats_to_json(r.ttft_ms);
		item["prefill_tok_s"]             = stats_to_json(r.prefill_tok_s);
		item["decode_tok_s"]              = stats_to_json(r.decode_tok_s);
		item["agg_decode_tok_s"]          = stats_to_json(r.agg_decode_tok_s);
		if (r.has_zero_copy)
			item["zero_copy"] = r.zero_copy;
		if (r.has_infer_metrics) {
			JsonValue im            = JsonValue::make_object();
			im["handoff_us"]        = stats_to_json(r.handoff_us);
			im["state_transfer_ms"] = stats_to_json(r.state_transfer_ms);
			im["spec_accept_rate"]  = stats_to_json(r.spec_accept_rate);
			item["infer_metrics"]   = std::move(im);
		}
		if (r.baseline.matched) {
			JsonValue bd      = JsonValue::make_object();
			bd["prefill_pct"] = r.baseline.has_prefill ? JsonValue(r.baseline.prefill_pct) : JsonValue(nullptr);
			bd["decode_pct"]  = r.baseline.has_decode  ? JsonValue(r.baseline.decode_pct)  : JsonValue(nullptr);
			bd["ttft_pct"]    = r.baseline.has_ttft    ? JsonValue(r.baseline.ttft_pct)    : JsonValue(nullptr);
			item["baseline_delta"] = std::move(bd);
		}
		item["status"] = r.status;
		if (!r.error.empty())
			item["error"] = r.error;
		arr.push_back(std::move(item));
	}
	root["results"] = std::move(arr);
	return json_stringify(root) + "\n";
}

std::string format_bench_markdown(const BenchReport &report)
{
	std::ostringstream oss;

	/* Header banner */
	const std::string model_label = !report.model.id.empty() ? report.model.id : report.model.path;
	oss << "Cinder Bench (" << (report.cinder_version.empty() ? "dev" : report.cinder_version)
	    << ") | Driver: " << driver_kind_name(report.driver)
	    << " | Prefill: " << (report.warm_prefix ? "warm-prefix" : "cold")
	    << " | Warmup: " << report.warmup << ", Repeats: " << report.repeats << "\n";
	if (!model_label.empty()) {
		oss << "Model: " << model_label;
		if (!report.model.arch.empty())
			oss << " (" << report.model.arch << ")";
		if (report.model.file_size_bytes > 0u) {
			const double gb = static_cast<double>(report.model.file_size_bytes) / (1024.0 * 1024.0 * 1024.0);
			oss << " [" << fmt_fixed(gb, 2) << " GiB]";
		}
		oss << "\n";
	}
	if (!report.host.cpu.empty() || report.host.ram_bytes > 0u) {
		oss << "Host: " << (report.host.cpu.empty() ? "Apple Silicon" : report.host.cpu);
		if (report.host.ram_bytes > 0u) {
			const double ram_gb = static_cast<double>(report.host.ram_bytes) / (1024.0 * 1024.0 * 1024.0);
			oss << " (" << fmt_fixed(ram_gb, 0) << " GiB RAM)";
		}
		if (report.has_gpu && !report.gpu.product_name.empty()) {
			oss << " | eGPU: " << report.gpu.product_name;
			if (!report.gpu.gfx_target.empty())
				oss << " (" << report.gpu.gfx_target << ")";
			if (report.gpu.has_mem && report.gpu.vram_total_bytes > 0u) {
				const double used_gb  = static_cast<double>(report.gpu.vram_used_bytes) / (1024.0 * 1024.0 * 1024.0);
				const double total_gb = static_cast<double>(report.gpu.vram_total_bytes) / (1024.0 * 1024.0 * 1024.0);
				oss << " " << fmt_fixed(used_gb, 1) << "/" << fmt_fixed(total_gb, 1) << " GiB";
			}
			if (report.gpu.has_temp)
				oss << " " << fmt_fixed(report.gpu.gpu_temp_c, 0) << "C";
		}
		oss << "\n";
	}
	oss << "\n";

	const bool show_infer = (report.driver == BenchDriverKind::Infer);
	const bool show_base  = report.has_baseline;

	std::vector<std::string> headers = {
		"Mode", "KV", "Prompt", "Gen", "Conc",
		"TTFT (ms)", "Prefill (tok/s)", "Decode (tok/s)", "Agg (tok/s)"};
	std::vector<bool> right_align = {false, false, true, true, true, true, true, true, true};
	if (show_infer) {
		headers.push_back("Handoff (us)");
		headers.push_back("State (ms)");
		headers.push_back("Spec Acc");
		right_align.push_back(true);
		right_align.push_back(true);
		right_align.push_back(true);
	}
	if (show_base) {
		headers.push_back("dPP");
		headers.push_back("dTG");
		right_align.push_back(true);
		right_align.push_back(true);
	}

	std::vector<std::vector<std::string>> rows;
	rows.reserve(report.results.size());
	for (const auto &r : report.results) {
		std::vector<std::string> row;
		const std::string mode_disp =
			(r.mode == "auto" && !r.resolved_mode.empty() && r.resolved_mode != "auto")
				? ("auto(" + r.resolved_mode + ")")
				: r.mode;
		row.push_back(mode_disp);
		row.push_back(r.kv_type);
		row.push_back(fmt_tokens_cell(r.target_prompt_tokens, r.actual_prompt_tokens_mean));
		row.push_back(fmt_tokens_cell(r.target_gen_tokens, r.actual_gen_tokens_mean));
		row.push_back(std::to_string(r.concurrency));
		if (r.status != "ok") {
			row.push_back("ERR");
			row.push_back("-");
			row.push_back("-");
			row.push_back("-");
			if (show_infer) {
				row.push_back("-");
				row.push_back("-");
				row.push_back("-");
			}
			if (show_base) {
				row.push_back("-");
				row.push_back("-");
			}
		} else {
			row.push_back(fmt_stat_cell(r.ttft_ms, report.repeats, 1));
			row.push_back(fmt_stat_cell(r.prefill_tok_s, report.repeats, 1));
			row.push_back(fmt_stat_cell(r.decode_tok_s, report.repeats, 1));
			row.push_back(fmt_stat_cell(r.agg_decode_tok_s, report.repeats, 1));
			if (show_infer) {
				row.push_back(r.has_infer_metrics ? fmt_fixed(r.handoff_us.mean, 1) : "-");
				row.push_back(r.has_infer_metrics ? fmt_fixed(r.state_transfer_ms.mean, 2) : "-");
				row.push_back(r.has_infer_metrics ? fmt_fixed(r.spec_accept_rate.mean, 3) : "-");
			}
			if (show_base) {
				row.push_back(fmt_delta_pct(r.baseline.has_prefill, r.baseline.prefill_pct));
				row.push_back(fmt_delta_pct(r.baseline.has_decode, r.baseline.decode_pct));
			}
		}
		rows.push_back(std::move(row));
	}

	/* Compute display widths (UTF-8 aware for `±`, which is 2 bytes / 1 display cell). */
	auto display_width = [](const std::string &s) -> size_t {
		size_t w = 0u;
		for (unsigned char c : s) {
			if ((c & 0xc0u) != 0x80u)
				++w;
		}
		return w;
	};

	std::vector<size_t> widths(headers.size(), 3u);
	for (size_t c = 0u; c < headers.size(); ++c)
		widths[c] = std::max(widths[c], display_width(headers[c]));
	for (const auto &row : rows) {
		for (size_t c = 0u; c < row.size() && c < widths.size(); ++c)
			widths[c] = std::max(widths[c], display_width(row[c]));
	}

	auto emit_row = [&](const std::vector<std::string> &cells_row) {
		oss << "|";
		for (size_t c = 0u; c < cells_row.size(); ++c) {
			const size_t dw  = display_width(cells_row[c]);
			const size_t pad = (widths[c] > dw) ? (widths[c] - dw) : 0u;
			oss << " ";
			if (right_align[c])
				oss << std::string(pad, ' ') << cells_row[c];
			else
				oss << cells_row[c] << std::string(pad, ' ');
			oss << " |";
		}
		oss << "\n";
	};

	emit_row(headers);
	oss << "|";
	for (size_t c = 0u; c < widths.size(); ++c) {
		oss << " ";
		if (right_align[c])
			oss << std::string(widths[c] - 1u, '-') << ":";
		else
			oss << std::string(widths[c], '-');
		oss << " |";
	}
	oss << "\n";
	for (const auto &row : rows)
		emit_row(row);

	for (const auto &r : report.results) {
		if (r.status != "ok" && !r.error.empty()) {
			oss << "\nError [" << r.mode << " kv=" << r.kv_type
			    << " p=" << r.target_prompt_tokens << " n=" << r.target_gen_tokens
			    << " c=" << r.concurrency << "]: " << r.error << "\n";
		}
	}

	return oss.str();
}

std::string format_bench_csv(const BenchReport &report)
{
	std::ostringstream oss;
	oss << "mode,resolved_mode,kv_type,target_prompt_tokens,target_gen_tokens,concurrency,warm_prefix,"
	       "actual_prompt_tokens_mean,actual_gen_tokens_mean,"
	       "ttft_ms_mean,ttft_ms_stddev,ttft_ms_p50,ttft_ms_p95,"
	       "prefill_tok_s_mean,prefill_tok_s_stddev,"
	       "decode_tok_s_mean,decode_tok_s_stddev,"
	       "agg_decode_tok_s_mean,agg_decode_tok_s_stddev,"
	       "handoff_us_mean,state_transfer_ms_mean,spec_accept_rate_mean,"
	       "baseline_prefill_pct,baseline_decode_pct,baseline_ttft_pct,status,error\n";

	for (const auto &r : report.results) {
		oss << csv_escape(r.mode) << ","
		    << csv_escape(r.resolved_mode) << ","
		    << csv_escape(r.kv_type) << ","
		    << r.target_prompt_tokens << ","
		    << r.target_gen_tokens << ","
		    << r.concurrency << ","
		    << (r.warm_prefix ? "true" : "false") << ","
		    << fmt_fixed(r.actual_prompt_tokens_mean, 2) << ","
		    << fmt_fixed(r.actual_gen_tokens_mean, 2) << ","
		    << fmt_fixed(r.ttft_ms.mean, 3) << ","
		    << fmt_fixed(r.ttft_ms.stddev, 3) << ","
		    << fmt_fixed(r.ttft_ms.p50, 3) << ","
		    << fmt_fixed(r.ttft_ms.p95, 3) << ","
		    << fmt_fixed(r.prefill_tok_s.mean, 3) << ","
		    << fmt_fixed(r.prefill_tok_s.stddev, 3) << ","
		    << fmt_fixed(r.decode_tok_s.mean, 3) << ","
		    << fmt_fixed(r.decode_tok_s.stddev, 3) << ","
		    << fmt_fixed(r.agg_decode_tok_s.mean, 3) << ","
		    << fmt_fixed(r.agg_decode_tok_s.stddev, 3) << ","
		    << (r.has_infer_metrics ? fmt_fixed(r.handoff_us.mean, 3) : "") << ","
		    << (r.has_infer_metrics ? fmt_fixed(r.state_transfer_ms.mean, 3) : "") << ","
		    << (r.has_infer_metrics ? fmt_fixed(r.spec_accept_rate.mean, 4) : "") << ","
		    << (r.baseline.has_prefill ? fmt_fixed(r.baseline.prefill_pct, 2) : "") << ","
		    << (r.baseline.has_decode  ? fmt_fixed(r.baseline.decode_pct, 2)  : "") << ","
		    << (r.baseline.has_ttft    ? fmt_fixed(r.baseline.ttft_pct, 2)    : "") << ","
		    << csv_escape(r.status) << ","
		    << csv_escape(r.error) << "\n";
	}
	return oss.str();
}

namespace {

using BenchClock = std::chrono::steady_clock;

/* True for AF_UNIX endpoints and TCP endpoints bound to a loopback host. */
bool is_local_http_url(const std::string &url)
{
	cinder::HttpEndpoint ep;
	return cinder::parse_http_endpoint(url, ep) == 0 && cinder::is_local_http_endpoint(ep);
}

std::string normalize_base_url(const std::string &raw_url)
{
	std::string url;
	if (cinder::normalize_http_base_url(raw_url, url) != 0)
		url = raw_url;
	constexpr std::string_view kV1 = "/v1";
	if (url.size() > kV1.size() && url.compare(url.size() - kV1.size(), kV1.size(), kV1) == 0)
		url.resize(url.size() - kV1.size());
	return url;
}

void probe_status_endpoint(const std::string &base_url,
			   const std::string &api_key,
			   const volatile sig_atomic_t *cancel_flag,
			   BenchCellContext &ctx)
{
	HttpRequestOptions hopts;
	hopts.timeout_ms   = 5000;
	hopts.bearer_token = api_key;
	hopts.cancel_flag  = cancel_flag;
	HttpResponse resp;
	if (http_get(base_url + "/v1/status", hopts, resp) != 0 || resp.status != 200)
		return;
	JsonValue root;
	if (json_parse(resp.body, root) != 0 || !root.is_object())
		return;
	const JsonValue *data = root.find("data");
	if (!data || !data->is_array() || data->as_array().empty())
		return;
	const JsonValue &item = data->as_array()[0];
	if (!item.is_object())
		return;
	if (ctx.active_model_id.empty()) {
		if (const JsonValue *id = item.find("id"); id && id->is_string() && !id->as_string().empty())
			ctx.active_model_id = id->as_string();
	}
	const JsonValue *cobj = item.find("cinder");
	if (!cobj || !cobj->is_object())
		return;
	if (const JsonValue *m = cobj->find("mode"); m && m->is_string() && !m->as_string().empty())
		ctx.resolved_mode = m->as_string();
	if (const JsonValue *fr = cobj->find("fit_reason"); fr && fr->is_string())
		ctx.fit_reason = fr->as_string();
	if (const JsonValue *zc = cobj->find("zero_copy"); zc && zc->is_bool()) {
		ctx.has_zero_copy = true;
		ctx.zero_copy     = zc->as_bool(false);
	}
}

int probe_first_model_id(const std::string &base_url,
			 const std::string &api_key,
			 const volatile sig_atomic_t *cancel_flag,
			 std::string &out_id,
			 std::string *err)
{
	HttpRequestOptions hopts;
	hopts.timeout_ms   = 10000;
	hopts.bearer_token = api_key;
	hopts.cancel_flag  = cancel_flag;
	HttpResponse resp;
	const int rc = http_get(base_url + "/v1/models", hopts, resp, err);
	if (rc != 0)
		return rc;
	if (resp.status < 200 || resp.status >= 300) {
		set_err(err, "GET /v1/models returned HTTP " + std::to_string(resp.status));
		return -EIO;
	}
	JsonValue root;
	std::string perr;
	if (json_parse(resp.body, root, &perr) != 0 || !root.is_object()) {
		set_err(err, "invalid JSON from GET /v1/models" + (perr.empty() ? std::string() : (": " + perr)));
		return -EIO;
	}
	const JsonValue *data = root.find("data");
	if (!data || !data->is_array() || data->as_array().empty()) {
		set_err(err, "GET /v1/models returned no models (pass --model <id> explicitly)");
		return -ENOENT;
	}
	const JsonValue &first = data->as_array()[0];
	if (!first.is_object()) {
		set_err(err, "malformed entry in GET /v1/models");
		return -EIO;
	}
	const JsonValue *id = first.find("id");
	if (!id || !id->is_string() || id->as_string().empty()) {
		set_err(err, "model entry in GET /v1/models missing 'id'");
		return -EIO;
	}
	out_id = id->as_string();
	return 0;
}

class ServeBenchDriver final : public BenchDriver {
public:
	ServeBenchDriver(const InstallPaths &paths,
			 const BenchOptions &opts,
			 const std::string &resolved_model_path,
			 const volatile sig_atomic_t *cancel_flag,
			 const std::string &server_bin_override)
		: paths_(paths),
		  opts_(opts),
		  resolved_model_path_(resolved_model_path),
		  cancel_flag_(cancel_flag),
		  server_bin_override_(server_bin_override),
		  attach_mode_(!opts.url.empty())
	{
		if (attach_mode_)
			base_url_ = normalize_base_url(opts.url);
	}

	~ServeBenchDriver() override { finish_cell(); }

	int prepare_cell(const std::string &mode,
			 const std::string &kv_type,
			 uint32_t max_concurrency,
			 uint32_t context_len,
			 BenchCellContext &ctx,
			 std::string *err) override
	{
		finish_cell();
		ctx = BenchCellContext{};
		use_chat_fallback_.store(false, std::memory_order_relaxed);

		if (attach_mode_) {
			ctx.active_model_id = opts_.model;
			if (ctx.active_model_id.empty()) {
				const int mrc = probe_first_model_id(
					base_url_, opts_.api_key, cancel_flag_, ctx.active_model_id, err);
				if (mrc != 0)
					return mrc;
			}
			probe_status_endpoint(base_url_, opts_.api_key, cancel_flag_, ctx);
			if (ctx.resolved_mode.empty())
				ctx.resolved_mode = "remote";
			if (is_local_http_url(base_url_)) {
				DaemonTelemetry dt;
				if (probe_macrdnad(default_socket_path(), &dt, 1000) == 0) {
					ctx.has_gpu_telemetry = true;
					ctx.gpu_telemetry     = dt;
				}
			}
			return 0;
		}

		std::vector<std::string> serve_args;
		serve_args.push_back("--mode");
		serve_args.push_back(mode);
		serve_args.push_back("--kv-type");
		serve_args.push_back(kv_type);
		serve_args.push_back("--context-len");
		serve_args.push_back(std::to_string(context_len));
		if (!opts_.warm_prefix) {
			serve_args.push_back("--prefix-cache-slots");
			serve_args.push_back("0");
		}
		if (max_concurrency > 1u) {
			serve_args.push_back("--max-batch-size");
			serve_args.push_back(std::to_string(std::min<uint32_t>(16u, max_concurrency)));
		}
		if (max_concurrency > 16u) {
			serve_args.push_back("--max-queue");
			serve_args.push_back(std::to_string(max_concurrency));
		}
		/* cinder bench owns its own KeepAwakeGuard for the sweep (and honors --no-keep-awake). */
		serve_args.push_back("--no-keep-awake");
		for (const auto &a : opts_.extra_args)
			serve_args.push_back(a);

		if (server_bin_override_.empty() && engine_args_require_hip(serve_args)) {
			const std::string sock = default_socket_path();
			const int drc = probe_macrdnad(sock);
			if (drc != 0) {
				set_err(err, trim_ws(format_daemon_unavailable_error(sock, drc)));
				return drc;
			}
		}

		ManagedServeConfig scfg;
		scfg.model_path          = resolved_model_path_;
		scfg.extra_args          = std::move(serve_args);
		scfg.startup_timeout_sec = opts_.startup_timeout_sec;
		scfg.cancel_flag         = cancel_flag_;
		scfg.server_bin_override = server_bin_override_;

		const int rc = proc_.start(paths_, scfg, err);
		if (rc != 0)
			return rc;

		base_url_ = proc_.base_url();
		probe_status_endpoint(base_url_, "", cancel_flag_, ctx);
		if (ctx.active_model_id.empty()) {
			std::string ignore;
			(void)probe_first_model_id(base_url_, "", cancel_flag_, ctx.active_model_id, &ignore);
		}
		if (ctx.active_model_id.empty())
			ctx.active_model_id = opts_.model;

		DaemonTelemetry dt;
		if (probe_macrdnad(default_socket_path(), &dt, 1000) == 0) {
			ctx.has_gpu_telemetry = true;
			ctx.gpu_telemetry     = dt;
		}
		return 0;
	}

	int run_iteration(const BenchRequest &req,
			  BenchIterationResult &out,
			  std::string *err) override
	{
		out = BenchIterationResult{};
		const uint32_t conc = std::max<uint32_t>(1u, req.concurrency);
		out.requests.resize(conc);

		auto attach_managed_log = [&](std::string *e) {
			if (!e || attach_mode_)
				return;
			const std::string tail = trim_ws(proc_.read_log_tail(512u));
			if (!tail.empty())
				*e += " (server log: " + tail + ")";
		};

		if (conc == 1u) {
			const std::string prompt = req.prompts.empty() ? std::string("Hello") : req.prompts[0];
			const auto t0 = BenchClock::now();
			const int rc = run_one_request(req.model_id, prompt, req.target_prompt_tokens,
						       req.target_gen_tokens, req.seed, out.requests[0], err);
			const auto t1 = BenchClock::now();
			if (rc != 0) {
				if (rc != -ECANCELED)
					attach_managed_log(err);
				return rc;
			}
			out.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
			out.agg_decode_tok_s = (out.wall_ms > 0.0 && out.requests[0].gen_tokens > 0u)
						       ? (static_cast<double>(out.requests[0].gen_tokens) /
							  (out.wall_ms / 1000.0))
						       : 0.0;
			return 0;
		}

		std::mutex              mu;
		std::condition_variable cv_ready;
		std::condition_variable cv_go;
		uint32_t                ready_count = 0u;
		bool                    go          = false;

		std::vector<int>         rcs(conc, 0);
		std::vector<std::string> errs(conc);
		std::vector<std::thread> threads;
		threads.reserve(conc);

		for (uint32_t w = 0u; w < conc; ++w) {
			threads.emplace_back([&, w]() {
				{
					std::unique_lock<std::mutex> lk(mu);
					++ready_count;
					if (ready_count == conc)
						cv_ready.notify_one();
					cv_go.wait(lk, [&]() { return go; });
				}
				const std::string prompt = (w < req.prompts.size()) ? req.prompts[w] : std::string("Hello");
				rcs[w] = run_one_request(req.model_id, prompt, req.target_prompt_tokens,
							 req.target_gen_tokens, req.seed + w, out.requests[w], &errs[w]);
			});
		}

		{
			std::unique_lock<std::mutex> lk(mu);
			cv_ready.wait(lk, [&]() { return ready_count == conc; });
		}
		const auto batch_t0 = BenchClock::now();
		{
			std::lock_guard<std::mutex> lk(mu);
			go = true;
		}
		cv_go.notify_all();

		for (auto &t : threads)
			t.join();
		const auto batch_t1 = BenchClock::now();

		for (uint32_t w = 0u; w < conc; ++w) {
			if (rcs[w] == -ECANCELED) {
				set_err(err, errs[w].empty() ? "request cancelled" : errs[w]);
				return -ECANCELED;
			}
		}
		for (uint32_t w = 0u; w < conc; ++w) {
			if (rcs[w] != 0) {
				set_err(err, errs[w].empty() ? "concurrent request failed" : errs[w]);
				attach_managed_log(err);
				return rcs[w];
			}
		}

		out.wall_ms = std::chrono::duration<double, std::milli>(batch_t1 - batch_t0).count();
		uint64_t total_gen = 0u;
		for (const auto &s : out.requests)
			total_gen += s.gen_tokens;
		out.agg_decode_tok_s = (out.wall_ms > 0.0 && total_gen > 0u)
					       ? (static_cast<double>(total_gen) / (out.wall_ms / 1000.0))
					       : 0.0;
		return 0;
	}

	void finish_cell() override
	{
		if (!attach_mode_) {
			proc_.stop();
			base_url_.clear();
		}
	}

private:
	std::string build_completions_body(const std::string &model_id,
					   const std::string &prompt,
					   uint32_t max_tokens,
					   uint64_t seed) const
	{
		JsonValue root      = JsonValue::make_object();
		root["model"]       = model_id.empty() ? std::string("default") : model_id;
		root["prompt"]      = prompt;
		root["max_tokens"]  = static_cast<int64_t>(max_tokens);
		root["temperature"] = 0.0;
		root["seed"]        = static_cast<int64_t>(seed);
		root["stream"]      = true;
		JsonValue so        = JsonValue::make_object();
		so["include_usage"] = true;
		root["stream_options"] = std::move(so);
		return json_stringify(root);
	}

	std::string build_chat_body(const std::string &model_id,
				    const std::string &prompt,
				    uint32_t max_tokens,
				    uint64_t seed) const
	{
		JsonValue root      = JsonValue::make_object();
		root["model"]       = model_id.empty() ? std::string("default") : model_id;
		JsonValue msgs      = JsonValue::make_array();
		JsonValue umsg      = JsonValue::make_object();
		umsg["role"]        = "user";
		umsg["content"]     = prompt;
		msgs.push_back(std::move(umsg));
		root["messages"]    = std::move(msgs);
		root["max_tokens"]  = static_cast<int64_t>(max_tokens);
		root["temperature"] = 0.0;
		root["seed"]        = static_cast<int64_t>(seed);
		root["stream"]      = true;
		JsonValue so        = JsonValue::make_object();
		so["include_usage"] = true;
		root["stream_options"] = std::move(so);
		return json_stringify(root);
	}

	int execute_sse(bool use_chat,
			const std::string &model_id,
			const std::string &prompt,
			uint32_t target_prompt_tokens,
			uint32_t max_tokens,
			uint64_t seed,
			int &http_status,
			BenchSingleSample &out,
			std::string *err) const
	{
		const std::string url  = base_url_ + (use_chat ? "/v1/chat/completions" : "/v1/completions");
		const std::string body = use_chat ? build_chat_body(model_id, prompt, max_tokens, seed)
						  : build_completions_body(model_id, prompt, max_tokens, seed);

		HttpRequestOptions hopts;
		hopts.timeout_ms   = static_cast<int>(opts_.request_timeout_sec * 1000u);
		hopts.bearer_token = attach_mode_ ? opts_.api_key : std::string();
		hopts.cancel_flag  = cancel_flag_;

		bool                   got_first        = false;
		BenchClock::time_point t_first{};
		uint32_t               chunk_tokens     = 0u;
		bool                   has_usage_prompt = false;
		bool                   has_usage_gen    = false;
		uint32_t               usage_prompt     = 0u;
		uint32_t               usage_gen        = 0u;
		std::string            sse_error;

		const auto t0 = BenchClock::now();
		const int rc = http_post_sse(
			url, body, hopts, http_status,
			[&](std::string_view ev) -> bool {
				JsonValue j;
				if (json_parse(std::string(ev), j) != 0 || !j.is_object())
					return true;
				if (const JsonValue *eobj = j.find("error"); eobj && !eobj->is_null()) {
					if (eobj->is_object()) {
						if (const JsonValue *m = eobj->find("message"); m && m->is_string())
							sse_error = m->as_string();
					} else if (eobj->is_string()) {
						sse_error = eobj->as_string();
					}
					if (sse_error.empty())
						sse_error = "server reported error inside SSE stream";
					return false;
				}
				if (const JsonValue *choices = j.find("choices");
				    choices && choices->is_array() && !choices->as_array().empty()) {
					const JsonValue &ch = choices->as_array()[0];
					if (ch.is_object()) {
						bool has_piece = false;
						if (const JsonValue *txt = ch.find("text");
						    txt && txt->is_string() && !txt->as_string().empty()) {
							has_piece = true;
						}
						if (const JsonValue *delta = ch.find("delta"); delta && delta->is_object()) {
							if (const JsonValue *c = delta->find("content");
							    c && c->is_string() && !c->as_string().empty()) {
								has_piece = true;
							}
							if (const JsonValue *rc_v = delta->find("reasoning_content");
							    rc_v && rc_v->is_string() && !rc_v->as_string().empty()) {
								has_piece = true;
							}
						}
						if (has_piece) {
							if (!got_first) {
								t_first   = BenchClock::now();
								got_first = true;
							}
							++chunk_tokens;
						}
					}
				}
				if (const JsonValue *usage = j.find("usage"); usage && usage->is_object()) {
					if (const JsonValue *pt = usage->find("prompt_tokens"); pt && pt->is_number()) {
						const int64_t v = pt->as_int(0);
						if (v > 0) {
							has_usage_prompt = true;
							usage_prompt     = static_cast<uint32_t>(v);
						}
					}
					if (const JsonValue *ct = usage->find("completion_tokens"); ct && ct->is_number()) {
						const int64_t v = ct->as_int(0);
						if (v >= 0) {
							has_usage_gen = true;
							usage_gen     = static_cast<uint32_t>(v);
						}
					}
				}
				return true;
			},
			err);
		const auto t_end = BenchClock::now();
		if (!sse_error.empty()) {
			set_err(err, sse_error);
			return -EIO;
		}
		if (rc != 0)
			return rc;
		if (!got_first && chunk_tokens == 0u && (!has_usage_gen || usage_gen == 0u)) {
			set_err(err, "SSE stream completed with no generated tokens");
			return -EIO;
		}

		if (!got_first)
			t_first = t_end;

		out = BenchSingleSample{};
		out.prompt_tokens            = has_usage_prompt ? usage_prompt : target_prompt_tokens;
		out.prompt_tokens_from_usage = has_usage_prompt;
		out.gen_tokens               = has_usage_gen ? usage_gen : chunk_tokens;
		out.ttft_ms                  = std::chrono::duration<double, std::milli>(t_first - t0).count();
		out.total_ms                 = std::chrono::duration<double, std::milli>(t_end - t0).count();
		if (out.ttft_ms > 0.0 && out.prompt_tokens > 0u)
			out.prefill_tok_s = static_cast<double>(out.prompt_tokens) / (out.ttft_ms / 1000.0);
		const double decode_s = std::chrono::duration<double>(t_end - t_first).count();
		if (out.gen_tokens > 1u && decode_s > 0.0)
			out.decode_tok_s = static_cast<double>(out.gen_tokens - 1u) / decode_s;
		return 0;
	}

	int run_one_request(const std::string &model_id,
			    const std::string &prompt,
			    uint32_t target_prompt_tokens,
			    uint32_t max_tokens,
			    uint64_t seed,
			    BenchSingleSample &out,
			    std::string *err)
	{
		int status = 0;
		const bool use_chat = use_chat_fallback_.load(std::memory_order_acquire);
		int rc = execute_sse(use_chat, model_id, prompt, target_prompt_tokens, max_tokens, seed, status, out, err);
		if (rc != 0 && !use_chat && (status == 404 || status == 405)) {
			use_chat_fallback_.store(true, std::memory_order_release);
			status = 0;
			rc = execute_sse(true, model_id, prompt, target_prompt_tokens, max_tokens, seed, status, out, err);
		}
		return rc;
	}

	InstallPaths                 paths_;
	BenchOptions                 opts_;
	std::string                  resolved_model_path_;
	const volatile sig_atomic_t *cancel_flag_ = nullptr;
	std::string                  server_bin_override_;
	bool                         attach_mode_ = false;
	ManagedServeProcess          proc_;
	std::string                  base_url_;
	std::atomic<bool>            use_chat_fallback_{false};
};

std::vector<std::string> build_engine_child_env(const InstallPaths &paths)
{
	std::vector<std::string> env_strs;
	bool has_hip_lib = false;
	bool has_hsaco   = false;
	bool has_sock    = false;
	if (environ != nullptr) {
		for (char **ep = environ; *ep != nullptr; ++ep) {
			const std::string_view kv(*ep);
			if (kv.rfind("CINDER_HIP_LIB=", 0u) == 0u) {
				if (kv.size() == 15u)
					continue;
				has_hip_lib = true;
			} else if (kv.rfind("CINDER_HSACO=", 0u) == 0u) {
				if (kv.size() == 13u)
					continue;
				has_hsaco = true;
			} else if (kv.rfind("MACRDNA_SOCKET=", 0u) == 0u) {
				if (kv.size() == 15u)
					continue;
				has_sock = true;
			}
			env_strs.emplace_back(kv);
		}
	}
	if (!has_hip_lib) {
		const std::string hip = find_hip_library(paths);
		if (!hip.empty())
			env_strs.push_back("CINDER_HIP_LIB=" + hip);
	}
	if (!has_hsaco) {
		const std::string hsaco = find_hsaco_file(paths);
		if (!hsaco.empty())
			env_strs.push_back("CINDER_HSACO=" + hsaco);
	}
	if (!has_sock) {
		const std::string sock = default_socket_path();
		if (!sock.empty())
			env_strs.push_back("MACRDNA_SOCKET=" + sock);
	}
	return env_strs;
}

class InferBenchDriver final : public BenchDriver {
public:
	InferBenchDriver(const InstallPaths &paths,
			 const BenchOptions &opts,
			 const std::string &resolved_model_path,
			 const volatile sig_atomic_t *cancel_flag,
			 const std::string &infer_bin_override)
		: paths_(paths),
		  opts_(opts),
		  resolved_model_path_(resolved_model_path),
		  cancel_flag_(cancel_flag),
		  infer_bin_override_(infer_bin_override)
	{
	}

	int prepare_cell(const std::string &mode,
			 const std::string &kv_type,
			 uint32_t /*max_concurrency*/,
			 uint32_t context_len,
			 BenchCellContext &ctx,
			 std::string *err) override
	{
		ctx          = BenchCellContext{};
		context_len_ = context_len;
		const std::string bin = infer_bin_override_.empty()
						? find_libexec_binary(paths_, "cinder-infer")
						: infer_bin_override_;
		if (::access(bin.c_str(), X_OK) != 0) {
			set_err(err, "cinder-infer executable not found or not executable: " + bin);
			return -ENOENT;
		}

		std::vector<std::string> probe_args = {"--mode", mode, "--kv-type", kv_type};
		for (const auto &a : opts_.extra_args)
			probe_args.push_back(a);
		if (infer_bin_override_.empty() && engine_args_require_hip(probe_args)) {
			const std::string sock = default_socket_path();
			const int drc = probe_macrdnad(sock);
			if (drc != 0) {
				set_err(err, trim_ws(format_daemon_unavailable_error(sock, drc)));
				return drc;
			}
		}
		DaemonTelemetry dt;
		if (probe_macrdnad(default_socket_path(), &dt, 1000) == 0) {
			ctx.has_gpu_telemetry = true;
			ctx.gpu_telemetry     = dt;
		}
		return 0;
	}

	int run_iteration(const BenchRequest &req,
			  BenchIterationResult &out,
			  std::string *err) override
	{
		out = BenchIterationResult{};
		const std::string bin = infer_bin_override_.empty()
						? find_libexec_binary(paths_, "cinder-infer")
						: infer_bin_override_;
		const std::string prompt = req.prompts.empty() ? std::string("Hello") : req.prompts[0];
		if (prompt.size() > 256u * 1024u) {
			set_err(err, "prompt exceeds --driver infer argv size limit (256 KiB); use --driver serve for long prompts");
			return -E2BIG;
		}

		std::vector<std::string> argv_strs = {
			bin,
			"--model", resolved_model_path_,
			"--mode", req.mode,
			"--kv-type", req.kv_type,
			"--context-len", std::to_string(context_len_),
			"--max-tokens", std::to_string(req.target_gen_tokens),
			"--temp", "0",
			"--seed", std::to_string(req.seed),
			"--no-chat",
			"--prompt", prompt,
		};
		for (const auto &a : opts_.extra_args)
			argv_strs.push_back(a);

		/* Prepare argv and envp in the parent so the child performs only async-signal-safe calls. */
		std::vector<char *> cargv;
		cargv.reserve(argv_strs.size() + 1u);
		for (auto &s : argv_strs)
			cargv.push_back(s.data());
		cargv.push_back(nullptr);

		std::vector<std::string> env_strs = build_engine_child_env(paths_);
		std::vector<char *> cenvp;
		cenvp.reserve(env_strs.size() + 1u);
		for (auto &s : env_strs)
			cenvp.push_back(s.data());
		cenvp.push_back(nullptr);

		int pipefd[2] = {-1, -1};
		if (::pipe(pipefd) != 0) {
			set_err(err, std::string("pipe() failed: ") + std::strerror(errno));
			return -errno;
		}

		const auto t0 = BenchClock::now();
		const pid_t child = ::fork();
		if (child < 0) {
			const int e = errno;
			::close(pipefd[0]);
			::close(pipefd[1]);
			set_err(err, std::string("fork() failed: ") + std::strerror(e));
			return -e;
		}

		if (child == 0) {
			::close(pipefd[0]);
			const int devnull = ::open("/dev/null", O_RDWR);
			if (devnull >= 0) {
				(void)::dup2(devnull, STDIN_FILENO);
				(void)::dup2(devnull, STDOUT_FILENO);
				if (devnull > STDERR_FILENO)
					::close(devnull);
			}
			(void)::dup2(pipefd[1], STDERR_FILENO);
			if (pipefd[1] > STDERR_FILENO)
				::close(pipefd[1]);

			::execve(bin.c_str(), cargv.data(), cenvp.data());
			static constexpr char kFail[] = "cinder-infer: execve failed\n";
			(void)::write(STDERR_FILENO, kFail, sizeof(kFail) - 1u);
			::_exit(127);
		}

		::close(pipefd[1]);
		const int fl = ::fcntl(pipefd[0], F_GETFL, 0);
		if (fl >= 0)
			(void)::fcntl(pipefd[0], F_SETFL, fl | O_NONBLOCK);

		auto kill_and_reap = [&]() {
			::kill(child, SIGTERM);
			for (int i = 0; i < 20; ++i) {
				int st = 0;
				if (::waitpid(child, &st, WNOHANG) == child)
					return;
				::usleep(50000);
			}
			::kill(child, SIGKILL);
			int st = 0;
			while (::waitpid(child, &st, 0) < 0 && errno == EINTR) {}
		};

		const auto deadline = BenchClock::now() + std::chrono::seconds(opts_.request_timeout_sec);
		std::string captured;
		char buf[4096];
		bool eof = false;

		while (!eof) {
			if (cancel_flag_ && *cancel_flag_) {
				::close(pipefd[0]);
				kill_and_reap();
				set_err(err, "cancelled during cinder-infer");
				return -ECANCELED;
			}
			if (BenchClock::now() >= deadline) {
				::close(pipefd[0]);
				kill_and_reap();
				set_err(err, "cinder-infer timed out after " + std::to_string(opts_.request_timeout_sec) + "s");
				return -ETIMEDOUT;
			}
			struct pollfd pfd{};
			pfd.fd     = pipefd[0];
			pfd.events = POLLIN;
			const int pr = ::poll(&pfd, 1, 50);
			if (pr < 0) {
				if (errno == EINTR)
					continue;
				break;
			}
			if (pr == 0)
				continue;
			const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
			if (n > 0) {
				captured.append(buf, static_cast<size_t>(n));
				if (captured.size() > 512u * 1024u)
					captured.erase(0u, captured.size() - 256u * 1024u);
			} else if (n == 0) {
				eof = true;
			} else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
				break;
			}
		}
		::close(pipefd[0]);

		int status = 0;
		while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {}
		const auto t1 = BenchClock::now();

		if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
			std::string msg = "cinder-infer failed";
			if (WIFEXITED(status))
				msg += " (exit code " + std::to_string(WEXITSTATUS(status)) + ")";
			else if (WIFSIGNALED(status))
				msg += " (signal " + std::to_string(WTERMSIG(status)) + ")";
			const std::string tail = trim_ws(captured);
			if (!tail.empty())
				msg += ": " + tail.substr(tail.size() > 512u ? tail.size() - 512u : 0u);
			set_err(err, msg);
			return -EIO;
		}

		ParsedInferStats pst;
		if (parse_cinder_infer_stats_line(captured, pst) != 0) {
			set_err(err, "failed to parse [cinder-infer] stats line from stderr");
			return -EIO;
		}

		BenchSingleSample s;
		s.prompt_tokens     = pst.prompt_tokens;
		s.gen_tokens        = pst.generated_tokens;
		s.prefill_tok_s     = pst.prefill_tok_s;
		s.decode_tok_s      = pst.decode_tok_s;
		s.ttft_ms           = (pst.prefill_tok_s > 0.0 && pst.prompt_tokens > 0u)
					      ? (static_cast<double>(pst.prompt_tokens) / pst.prefill_tok_s * 1000.0)
					      : 0.0;
		s.total_ms          = std::chrono::duration<double, std::milli>(t1 - t0).count();
		s.has_infer_metrics = true;
		s.infer_mode        = pst.mode;
		s.handoff_us        = pst.handoff_us;
		s.state_transfer_ms = pst.state_transfer_ms;
		s.spec_accept_rate  = pst.spec_accept_rate;
		s.zero_copy         = pst.zero_copy;

		out.requests.push_back(s);
		out.wall_ms          = s.total_ms;
		out.agg_decode_tok_s = s.decode_tok_s;
		return 0;
	}

	void finish_cell() override {}

private:
	InstallPaths                 paths_;
	BenchOptions                 opts_;
	std::string                  resolved_model_path_;
	const volatile sig_atomic_t *cancel_flag_ = nullptr;
	std::string                  infer_bin_override_;
	uint32_t                     context_len_ = 2048u;
};

volatile sig_atomic_t g_bench_cancel = 0;

void on_bench_signal(int /*sig*/)
{
	g_bench_cancel = 1;
}

struct BenchSignalGuard {
	struct sigaction old_int{};
	struct sigaction old_term{};
	struct sigaction old_hup{};
	struct sigaction old_quit{};
	struct sigaction old_pipe{};
	bool             has_int  = false;
	bool             has_term = false;
	bool             has_hup  = false;
	bool             has_quit = false;
	bool             has_pipe = false;

	BenchSignalGuard()
	{
		g_bench_cancel = 0;
		struct sigaction sa{};
		sa.sa_handler = on_bench_signal;
		sigemptyset(&sa.sa_mask);
		sa.sa_flags = 0;
		has_int  = (::sigaction(SIGINT, &sa, &old_int) == 0);
		has_term = (::sigaction(SIGTERM, &sa, &old_term) == 0);
		has_hup  = (::sigaction(SIGHUP, &sa, &old_hup) == 0);
		has_quit = (::sigaction(SIGQUIT, &sa, &old_quit) == 0);
		struct sigaction ign{};
		ign.sa_handler = SIG_IGN;
		sigemptyset(&ign.sa_mask);
		ign.sa_flags = 0;
		has_pipe = (::sigaction(SIGPIPE, &ign, &old_pipe) == 0);
	}

	~BenchSignalGuard()
	{
		if (has_int)
			(void)::sigaction(SIGINT, &old_int, nullptr);
		if (has_term)
			(void)::sigaction(SIGTERM, &old_term, nullptr);
		if (has_hup)
			(void)::sigaction(SIGHUP, &old_hup, nullptr);
		if (has_quit)
			(void)::sigaction(SIGQUIT, &old_quit, nullptr);
		if (has_pipe)
			(void)::sigaction(SIGPIPE, &old_pipe, nullptr);
	}
};

BenchHostInfo probe_host_info()
{
	BenchHostInfo info;
#ifdef __APPLE__
	char cpu_buf[256] = {};
	size_t cpu_len    = sizeof(cpu_buf) - 1u;
	if (::sysctlbyname("machdep.cpu.brand_string", cpu_buf, &cpu_len, nullptr, 0) == 0 && cpu_len > 0u) {
		cpu_buf[std::min(cpu_len, sizeof(cpu_buf) - 1u)] = '\0';
		info.cpu = trim_ws(cpu_buf);
	}
	uint64_t mem = 0u;
	size_t mem_len = sizeof(mem);
	if (::sysctlbyname("hw.memsize", &mem, &mem_len, nullptr, 0) == 0)
		info.ram_bytes = mem;
#endif
	return info;
}

std::string format_utc_now()
{
	const std::time_t now = std::time(nullptr);
	struct tm utc{};
	::gmtime_r(&now, &utc);
	char buf[32] = {};
	std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc);
	return std::string(buf);
}

void print_bench_usage()
{
	const std::string mode_list =
		join_canonical_names(canonical_exec_mode_names_with_auto(), ", ");
	const std::string kv_list = join_canonical_names(canonical_kv_type_names(), ", ");
	std::printf(
		"Usage:\n"
		"  cinder bench <MODEL> [options] [-- <extra cinder-serve / cinder-infer flags>]\n"
		"  cinder bench --url <http://host:port|unix:/path> [--model <id>] [options]\n"
		"\n"
		"Target & Driver:\n"
		"  -m, --model <MODEL>          Local checkpoint path, cached model ID, or HF repo "
		"ref\n"
		"  --url <http://host:port|unix:/path>\n"
		"                               Attach to a running Cinder or OpenAI-compatible "
		"server\n"
		"  --api-key <key>              Bearer token (default: $CINDER_API_KEY)\n"
		"  --driver <serve|infer>       Execution driver (default: serve)\n"
		"  --no-pull                    Never auto-pull an uncached HF model reference\n"
		"\n"
		"Sweep Matrix (comma-separated lists):\n"
		"  --mode <list>                Engine modes: %s (default: auto; managed mode "
		"only)\n"
		"  --kv-type <list>             KV cache formats: %s (default: f16)\n"
		"  -p, --prompt-tokens <list>   Prompt token lengths (default: 512)\n"
		"  -n, --gen-tokens <list>      Generated token lengths (default: 128)\n"
		"  -c, --concurrency <list>     Parallel request counts 1..64 (default: 1; serve "
		"driver)\n"
		"\n"
		"Execution & Reporting:\n"
		"  --warmup <N>                 Warmup iterations per cell (default: 1)\n"
		"  -r, --repeats <N>            Measured repeats per cell (default: 3)\n"
		"  --context-len <N>            Explicit context length (default: auto)\n"
		"  --seed <N>                   RNG seed (default: 42)\n"
		"  --warm-prefix                Reuse identical prefix across repeats to benchmark "
		"prefix cache\n"
		"  --startup-timeout <sec>      Managed server startup timeout (default: 120)\n"
		"  --request-timeout <sec>      Per-request timeout (default: 300)\n"
		"  --keep-awake / --no-keep-awake  Prevent macOS idle sleep during sweeps "
		"(default: on)\n"
		"  --format <md|json|csv>       Output format (default: md)\n"
		"  -o, --output <path>          Write formatted report to file in addition to "
		"stdout\n"
		"  --baseline <prev.json>       Compare against a prior cinder.bench/v1 JSON file\n"
		"  -q, --quiet                  Suppress progress output on stderr\n"
		"  -h, --help                   Show this help message\n",
		mode_list.c_str(), kv_list.c_str());
}

} /* namespace */

std::unique_ptr<BenchDriver> create_serve_bench_driver(const InstallPaths &paths,
						       const BenchOptions &opts,
						       const std::string &resolved_model_path,
						       const volatile sig_atomic_t *cancel_flag,
						       const std::string &server_bin_override)
{
	return std::make_unique<ServeBenchDriver>(paths, opts, resolved_model_path, cancel_flag, server_bin_override);
}

std::unique_ptr<BenchDriver> create_infer_bench_driver(const InstallPaths &paths,
						       const BenchOptions &opts,
						       const std::string &resolved_model_path,
						       const volatile sig_atomic_t *cancel_flag,
						       const std::string &infer_bin_override)
{
	return std::make_unique<InferBenchDriver>(paths, opts, resolved_model_path, cancel_flag, infer_bin_override);
}

int cmd_bench(const InstallPaths &paths, const std::vector<std::string> &args)
{
	BenchOptions opts;
	std::string perr;
	if (parse_bench_args(args, opts, perr) != 0) {
		std::fprintf(stderr, "cinder bench: %s\nRun 'cinder bench --help' for usage.\n", perr.c_str());
		return 2;
	}
	if (opts.help) {
		print_bench_usage();
		return 0;
	}

	/* Pre-validate --baseline before loading any model weights. */
	std::vector<BaselineEntry> baseline;
	if (!opts.baseline_path.empty()) {
		std::ifstream bfs(opts.baseline_path);
		if (!bfs.is_open()) {
			std::fprintf(stderr, "cinder bench: cannot read baseline file '%s'\n",
				     opts.baseline_path.c_str());
			return 2;
		}
		std::ostringstream bss;
		bss << bfs.rdbuf();
		std::string berr;
		if (load_bench_baseline_json(bss.str(), baseline, &berr) != 0) {
			std::fprintf(stderr, "cinder bench: %s\n", berr.c_str());
			return 2;
		}
	}

	BenchReport report;
	report.timestamp_utc  = format_utc_now();
	report.cinder_version = read_cinder_version(paths);
	const bool local_target = opts.url.empty() || is_local_http_url(opts.url);
	if (local_target)
		report.host = probe_host_info();
	report.model.id = opts.model;
	std::string resolved_model_path;
	std::unique_ptr<cinder::Tokenizer> local_tok;

	if (opts.url.empty()) {
		bool pull_attempted = false;
		std::string rerr;
		resolved_model_path = resolve_or_pull_model_arg(
			paths, opts.model, default_models_dir(), !opts.no_pull, &pull_attempted, &rerr);
		if (resolved_model_path.empty()) {
			if (pull_attempted && !rerr.empty()) {
				std::fprintf(stderr, "cinder bench: %s\n", rerr.c_str());
			} else {
				std::fprintf(stderr, "cinder bench: model not found: %s\n", opts.model.c_str());
			}
			return 1;
		}
		report.model.path = resolved_model_path;

		/* Metadata-only store probe for architecture, size, and exact-token prompt calibration. */
		std::unique_ptr<cinder::ModelStore> store;
		std::string serr;
		if (cinder::open_model_store(resolved_model_path, store, &serr,
					     cinder::ModelStoreOpenMode::Metadata) == 0 && store) {
			report.model.file_size_bytes = store->file_size();
			cinder::ModelConfig cfg;
			if (store->parse_model_config(cfg) == 0 && !cfg.arch_name.empty())
				report.model.arch = cfg.arch_name;
			auto tok = std::make_unique<cinder::Tokenizer>();
			if (tok->load_from_store(*store) == 0)
				local_tok = std::move(tok);
		}
	}

	BenchSignalGuard sig_guard;
	KeepAwakeGuard   keep_awake;
	if (opts.keep_awake) {
		std::string kerr;
		if (!keep_awake.acquire("cinder bench sweep", &kerr) && !opts.quiet) {
			std::fprintf(stderr, "[cinder bench] warning: keep-awake unavailable (%s)\n", kerr.c_str());
		}
	}

	std::unique_ptr<BenchDriver> driver =
		(opts.driver == BenchDriverKind::Infer)
			? create_infer_bench_driver(paths, opts, resolved_model_path, &g_bench_cancel)
			: create_serve_bench_driver(paths, opts, resolved_model_path, &g_bench_cancel);

	auto progress = [&](std::string_view msg) {
		const bool is_err = msg.rfind("ERROR ", 0u) == 0u;
		if (!opts.quiet || is_err)
			std::fprintf(stderr, "[cinder bench] %.*s\n", static_cast<int>(msg.size()), msg.data());
	};

	int rc = 1;
	try {
		rc = run_benchmark_suite(opts, *driver, local_tok.get(), &g_bench_cancel, progress, report);
	} catch (const std::exception &e) {
		driver->finish_cell();
		std::fprintf(stderr, "cinder bench: unexpected error: %s\n", e.what());
		return 1;
	}
	if (!opts.baseline_path.empty())
		apply_bench_baseline(report, baseline);

	std::string formatted;
	switch (opts.format) {
	case BenchOutputFormat::Markdown: formatted = format_bench_markdown(report); break;
	case BenchOutputFormat::Json:     formatted = format_bench_json(report); break;
	case BenchOutputFormat::Csv:      formatted = format_bench_csv(report); break;
	}

	if (!report.results.empty()) {
		std::fwrite(formatted.data(), 1u, formatted.size(), stdout);
		std::fflush(stdout);
	}
	if (rc == 130)
		std::fprintf(stderr, "[cinder bench] cancelled\n");
	if (!opts.output_path.empty() && rc != 130) {
		std::ofstream ofs(opts.output_path, std::ios::out | std::ios::trunc);
		if (!ofs.is_open() || !(ofs << formatted) || !ofs.flush()) {
			std::fprintf(stderr, "cinder bench: failed to write report to '%s'\n",
				     opts.output_path.c_str());
			return 1;
		}
	}

	return rc;
}

} /* namespace cinder::cli */
