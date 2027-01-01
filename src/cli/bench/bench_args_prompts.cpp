/*
 * Cinder CLI: src/cli/bench/bench_args_prompts.cpp
 *
 * Argument parsing, cell expansion, synthetic prompt builders, cinder-infer
 * stats parsing, and scalar statistics for `cinder bench`.
 */

#include "cli/cinder_bench.h"
#include "cli/bench/internal/bench_internal.h"
#include "core/engine_options.h"
#include "base/net_socket.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder::cli
{
namespace
{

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
		const std::string trimmed = bench_detail::trim_ws(tok);
		if (!trimmed.empty() && std::find(out.begin(), out.end(), trimmed) == out.end()) {
			out.push_back(trimmed);
		}
		if (comma == std::string_view::npos)
			break;
		pos = comma + 1u;
	}
	return out;
}

bool parse_u32_csv(const char *flag, const std::string &raw, uint32_t min_val, uint32_t max_val,
                   std::vector<uint32_t> &out, std::string &err)
{
	out.clear();
	size_t pos = 0u;
	while (pos <= raw.size()) {
		const size_t comma = raw.find(',', pos);
		const std::string item = bench_detail::trim_ws(
			(comma == std::string::npos)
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
			"Modern computing systems combine unified host memory with high-bandwidth "
			"discrete accelerators "
			"across peripheral interconnects to evaluate large transformer "
			"architectures efficiently. "
			"During prompt processing, matrix multiplications saturate tensor cores "
			"while paged key-value "
			"caches organize attention history into fixed blocks that minimize "
			"fragmentation and copy overhead. "
			"During token generation, memory bandwidth governs latency per step as "
			"layer weights stream from "
			"local graphics memory or unified system RAM into compact register tiles "
			"and shared scratchpads. "
			"Careful scheduling overlaps host command submission with device kernel "
			"execution so bubbles remain "
			"small across deep stacks of attention, normalization, gated linear "
			"recurrence, and mixture-of-experts "
			"feedforward layers. Engineers measure prefill speed, time to first token, "
			"inter-token decode cadence, "
			"and concurrent batch throughput across varied sequence lengths to "
			"validate algorithmic improvements, "
			"quantization formats, and cache policies before deploying models to "
			"interactive developer workflows. "
			"Observing steady progression across warm and cold runs reveals whether "
			"performance bottlenecks lie "
			"in weight bandwidth, attention scaling, host dispatch overhead, or "
			"cross-device activation transfers. ";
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

constexpr std::string_view kContinuationTail = " Continue writing a detailed technical chronicle "
					       "with numbered observations without stopping: 1.";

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
	const size_t lo = static_cast<size_t>(std::floor(pos));
	const size_t hi = std::min(sorted.size() - 1u, lo + 1u);
	const double t = pos - static_cast<double>(lo);
	return sorted[lo] * (1.0 - t) + sorted[hi] * t;
}

} /* namespace */

int parse_bench_args(const std::vector<std::string> &args, BenchOptions &out, std::string &err)
{
	out = BenchOptions{};
	err.clear();

	if (const char *env_key = std::getenv("CINDER_API_KEY"); env_key && env_key[0] != '\0')
		out.api_key = env_key;

	bool have_model = false;

	auto take_value = [&](size_t &i, const std::string &arg, const std::string &flag_name,
	                      std::string &val) -> bool {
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

	auto match_flag = [](const std::string &arg, const char *f1,
	                     const char *f2 = nullptr) -> bool {
		auto check = [&](const char *f) {
			if (!f)
				return false;
			const size_t n = std::strlen(f);
			return arg == f ||
			       (arg.size() > n && arg.compare(0u, n, f) == 0 && arg[n] == '=');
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
			out.model = val;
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
			out.modes = parsed;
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
			out.kv_types = parsed;
			out.kv_type_explicit = true;
		} else if (match_flag(arg, "-p", "--prompt-tokens")) {
			if (!take_value(i, arg, "--prompt-tokens", val))
				return -EINVAL;
			if (!parse_u32_csv("--prompt-tokens", val, 1u, 1048576u, out.prompt_tokens,
			                   err))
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
			if (!parse_u32_strict(val, out.repeats) || out.repeats == 0u ||
			    out.repeats > 1000u) {
				err = "invalid --repeats '" + val + "' (expected 1..1000)";
				return -EINVAL;
			}
		} else if (match_flag(arg, "--context-len")) {
			if (!take_value(i, arg, "--context-len", val))
				return -EINVAL;
			if (!parse_u32_strict(val, out.context_len) || out.context_len == 0u) {
				err = "invalid --context-len '" + val +
				      "' (expected positive integer)";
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
			out.model = arg;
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
			err = "--mode cannot be combined with --url (target server is already "
			      "configured)";
			return -EINVAL;
		}
		if (out.kv_type_explicit) {
			err = "--kv-type cannot be combined with --url (target server is already "
			      "configured)";
			return -EINVAL;
		}
		out.modes = {"remote"};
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
			      std::to_string(static_cast<uint64_t>(max_p) +
			                     static_cast<uint64_t>(max_n)) +
			      ")";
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
	const uint64_t needed =
		static_cast<uint64_t>(max_p) + static_cast<uint64_t>(max_n) + 256ull;
	return static_cast<uint32_t>(std::max<uint64_t>(2048ull, needed));
}

std::vector<BenchCellSpec> expand_bench_cells(const BenchOptions &opts)
{
	std::vector<BenchCellSpec> cells;
	cells.reserve(opts.modes.size() * opts.kv_types.size() * opts.prompt_tokens.size() *
	              opts.gen_tokens.size() * opts.concurrencies.size());
	for (const auto &mode : opts.modes) {
		for (const auto &kv : opts.kv_types) {
			for (uint32_t p : opts.prompt_tokens) {
				for (uint32_t n : opts.gen_tokens) {
					for (uint32_t c : opts.concurrencies) {
						BenchCellSpec cell;
						cell.mode = mode;
						cell.kv_type = kv;
						cell.prompt_tokens = p;
						cell.gen_tokens = n;
						cell.concurrency = c;
						cells.push_back(std::move(cell));
					}
				}
			}
		}
	}
	return cells;
}

std::string build_synthetic_prompt_estimated(uint32_t target_tokens, double chars_per_token,
                                             uint64_t seed, bool warm_prefix, uint64_t nonce_seq,
                                             uint32_t worker_idx)
{
	const double cpt = std::clamp(chars_per_token, 1.5, 8.0);
	const std::string pfx = prompt_prefix(seed, warm_prefix, nonce_seq, worker_idx);
	const double target_chars =
		static_cast<double>(std::max<uint32_t>(target_tokens, 1u)) * cpt;
	const bool use_tail =
		target_chars > static_cast<double>(pfx.size() + kContinuationTail.size() + 16u);
	const double overhead =
		static_cast<double>(pfx.size() + (use_tail ? kContinuationTail.size() : 0u));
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

std::string build_synthetic_prompt_exact(const cinder::Tokenizer &tok, uint32_t target_tokens,
                                         uint64_t seed, bool warm_prefix, uint64_t nonce_seq,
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
	size_t best_diff =
		(count_toks(best) > want) ? (count_toks(best) - want) : (want - count_toks(best));

	while (lo <= hi) {
		const size_t mid = lo + (hi - lo) / 2u;
		std::string cand = assemble_corpus_prompt(pfx, mid, use_tail);
		const size_t n = count_toks(cand);
		const size_t diff = (n > want) ? (n - want) : (want - n);
		if (diff < best_diff) {
			best_diff = diff;
			best = std::move(cand);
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
	bool has_gen = false;
	bool has_pp = false;
	bool has_tg = false;

	size_t i = 0u;
	while (i < matched_line.size()) {
		while (i < matched_line.size() &&
		       std::isspace(static_cast<unsigned char>(matched_line[i])))
			++i;
		const size_t start = i;
		while (i < matched_line.size() &&
		       !std::isspace(static_cast<unsigned char>(matched_line[i])))
			++i;
		const std::string_view tok = matched_line.substr(start, i - start);
		const size_t eq = tok.find('=');
		if (eq == std::string_view::npos || eq == 0u || eq + 1u >= tok.size())
			continue;
		const std::string_view k = tok.substr(0u, eq);
		const std::string v(tok.substr(eq + 1u));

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

} /* namespace cinder::cli */
