/*
 * Cinder CLI: src/cli/cinder_bench.cpp
 */

#include "cli/cinder_bench.h"
#include "cli/cinder_http_client.h"
#include "cli/cinder_models.h"
#include "cli/cinder_power.h"
#include "json.h"
#include "model_store.h"
#include "tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>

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

bool is_valid_mode(std::string_view m)
{
	return m == "auto" || m == "single-cpu" || m == "single-metal" || m == "single-hip" ||
	       m == "single-cuda" || m == "layer-split" || m == "expert-split" ||
	       m == "speculative" || m == "prefill-decode";
}

bool is_valid_kv_type(std::string_view k)
{
	return k == "f16" || k == "q8_0" || k == "q4_0";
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

std::string prompt_prefix(uint64_t seed, bool warm_prefix, uint32_t iter_idx, uint32_t worker_idx)
{
	if (warm_prefix)
		return "[bench warm " + std::to_string(seed) + "] ";
	return "[bench run " + std::to_string(seed) + "-" + std::to_string(iter_idx) + "-" +
	       std::to_string(worker_idx) + "] ";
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
				if (!is_valid_mode(m)) {
					err = "invalid --mode '" + m + "'";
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
				if (!is_valid_kv_type(k)) {
					err = "invalid --kv-type '" + k + "' (expected f16 | q8_0 | q4_0)";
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
			if (!parse_u32_strict(val, out.startup_timeout_sec) || out.startup_timeout_sec == 0u) {
				err = "invalid --startup-timeout '" + val + "'";
				return -EINVAL;
			}
		} else if (match_flag(arg, "--request-timeout")) {
			if (!take_value(i, arg, "--request-timeout", val))
				return -EINVAL;
			if (!parse_u32_strict(val, out.request_timeout_sec) || out.request_timeout_sec == 0u) {
				err = "invalid --request-timeout '" + val + "'";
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
	if (!out.url.empty() && out.url.rfind("http://", 0u) != 0u) {
		err = "--url must start with http://";
		return -EINVAL;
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
					     uint32_t iter_idx,
					     uint32_t worker_idx)
{
	const double cpt = std::clamp(chars_per_token, 1.5, 8.0);
	const std::string pfx = prompt_prefix(seed, warm_prefix, iter_idx, worker_idx);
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
					 uint32_t iter_idx,
					 uint32_t worker_idx)
{
	const uint32_t want = std::max<uint32_t>(target_tokens, 1u);
	const std::string pfx = prompt_prefix(seed, warm_prefix, iter_idx, worker_idx);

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
		const int prc = driver.prepare_cell(group_mode, group_kv, max_c, context_len, ctx, &prep_err);
		if (prc == -ECANCELED || (cancel_flag && *cancel_flag)) {
			driver.finish_cell();
			return 130;
		}
		if (prc != 0) {
			any_error = true;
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
				res.error                = prep_err.empty() ? "cell setup failed" : prep_err;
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

		for (size_t k = idx; k < group_end; ++k) {
			if (cancel_flag && *cancel_flag)
				return 130;

			const BenchCellSpec &cell = cells[k];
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
				for (uint32_t w = 0u; w < cell.concurrency; ++w) {
					if (local_tok != nullptr) {
						req.prompts.push_back(build_synthetic_prompt_exact(
							*local_tok, cell.prompt_tokens, opts.seed,
							opts.warm_prefix, iter_idx, w));
					} else {
						req.prompts.push_back(build_synthetic_prompt_estimated(
							cell.prompt_tokens, remote_chars_per_token, opts.seed,
							opts.warm_prefix, iter_idx, w));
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
				    !wout.requests.empty() && wout.requests[0].prompt_tokens > 0u &&
				    !wreq.prompts.empty()) {
					const double measured = static_cast<double>(wreq.prompts[0].size()) /
								static_cast<double>(wout.requests[0].prompt_tokens);
					remote_chars_per_token = std::clamp(measured, 1.5, 8.0);
					remote_calibrated      = true;
				}
			}

			if (cell_failed) {
				any_error  = true;
				res.status = "error";
				res.error  = iter_err.empty() ? "warmup iteration failed" : iter_err;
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
					ttft_vals.push_back(s.ttft_ms);
					prefill_vals.push_back(s.prefill_tok_s);
					decode_vals.push_back(s.decode_tok_s);
					if (s.has_infer_metrics) {
						res.has_infer_metrics = true;
						res.has_zero_copy     = true;
						res.zero_copy         = s.zero_copy;
						handoff_vals.push_back(s.handoff_us);
						state_vals.push_back(s.state_transfer_ms);
						spec_vals.push_back(s.spec_accept_rate);
					}
				}
				if (mout.agg_decode_tok_s > 0.0)
					agg_vals.push_back(mout.agg_decode_tok_s);
				else if (!mout.requests.empty()) {
					double sum_d = 0.0;
					for (const auto &s : mout.requests)
						sum_d += s.decode_tok_s;
					agg_vals.push_back(sum_d);
				}
			}

			if (cell_failed) {
				any_error  = true;
				res.status = "error";
				res.error  = iter_err.empty() ? "measured iteration failed" : iter_err;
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
				if (b.prefill_tok_s_mean > 0.0) {
					r.baseline.prefill_pct =
						(r.prefill_tok_s.mean - b.prefill_tok_s_mean) / b.prefill_tok_s_mean * 100.0;
				}
				if (b.decode_tok_s_mean > 0.0) {
					r.baseline.decode_pct =
						(r.decode_tok_s.mean - b.decode_tok_s_mean) / b.decode_tok_s_mean * 100.0;
				}
				if (b.ttft_ms_mean > 0.0) {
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
			JsonValue bd       = JsonValue::make_object();
			bd["prefill_pct"]  = r.baseline.prefill_pct;
			bd["decode_pct"]   = r.baseline.decode_pct;
			bd["ttft_pct"]     = r.baseline.ttft_pct;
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
				row.push_back(fmt_delta_pct(r.baseline.matched, r.baseline.prefill_pct));
				row.push_back(fmt_delta_pct(r.baseline.matched, r.baseline.decode_pct));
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
		    << (r.baseline.matched ? fmt_fixed(r.baseline.prefill_pct, 2) : "") << ","
		    << (r.baseline.matched ? fmt_fixed(r.baseline.decode_pct, 2) : "") << ","
		    << (r.baseline.matched ? fmt_fixed(r.baseline.ttft_pct, 2) : "") << ","
		    << csv_escape(r.status) << ","
		    << csv_escape(r.error) << "\n";
	}
	return oss.str();
}

std::unique_ptr<BenchDriver> create_serve_bench_driver(const InstallPaths & /*paths*/,
						       const BenchOptions & /*opts*/,
						       const std::string & /*resolved_model_path*/,
						       const volatile sig_atomic_t * /*cancel_flag*/,
						       const std::string & /*server_bin_override*/)
{
	return nullptr;
}

std::unique_ptr<BenchDriver> create_infer_bench_driver(const InstallPaths & /*paths*/,
						       const BenchOptions & /*opts*/,
						       const std::string & /*resolved_model_path*/,
						       const volatile sig_atomic_t * /*cancel_flag*/,
						       const std::string & /*infer_bin_override*/)
{
	return nullptr;
}

int cmd_bench(const InstallPaths & /*paths*/, const std::vector<std::string> & /*args*/)
{
	return 1;
}

} /* namespace cinder::cli */
