/*
 * Cinder Scope: scope/fit/scope_fit_corpus.cpp
 *
 * Bundled default J-lens corpus, corpus token window loaders, and shared
 * fit_detail helpers.
 */
#include "scope/fit/internal/scope_fit_internal.h"

#include "base/json.h"
#include "scope/store/scope_steer.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace cinder::scope
{

namespace fit_detail
{

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

uint64_t fnv1a_bytes(const void *data, size_t nbytes, uint64_t seed)
{
	const auto *p = static_cast<const uint8_t *>(data);
	uint64_t h = seed;
	for (size_t i = 0u; i < nbytes; ++i) {
		h ^= static_cast<uint64_t>(p[i]);
		h *= 1099511628211ull;
	}
	return h;
}

uint64_t fnv1a_str(const std::string &s, uint64_t seed)
{
	return fnv1a_bytes(s.data(), s.size(), seed);
}

/*
 * Check if `tok` can actually produce JSON syntax (`{`, `}`, `"`), so we attach
 * GrammarConstraint on every real LLM vocabulary while degrading gracefully on
 * tiny synthetic test vocabularies lacking punctuation.
 */
std::shared_ptr<TokenConstraint> try_make_json_schema_constraint(const Tokenizer &tok,
                                                                 const std::string &schema_json)
{
	JsonValue schema;
	if (json_parse(schema_json, schema) != 0 || !schema.is_object())
		return nullptr;
	auto grammar = std::make_shared<Grammar>();
	std::string gerr;
	if (build_json_schema_grammar(schema, *grammar, &gerr) != 0)
		return nullptr;
	auto trie = TokenTrie::build(tok);
	if (!trie)
		return nullptr;
	auto constraint = std::make_shared<GrammarConstraint>(std::move(grammar), std::move(trie));
	const uint32_t vocab = tok.vocab_size();
	if (vocab == 0u)
		return nullptr;
	std::vector<float> probe(vocab, 0.0f);
	constraint->mask_logits(probe.data(), vocab);
	bool any_allowed = false;
	for (float v : probe) {
		if (std::isfinite(v)) {
			any_allowed = true;
			break;
		}
	}
	return any_allowed ? constraint : nullptr;
}

/* Detect repetitive / degenerate rollout text for generation-edge probing. */
bool is_degenerate_reply(const std::string &text)
{
	if (text.empty())
		return true;
	/* Check repeated 12-char substring loops */
	if (text.size() >= 48u) {
		const size_t n = text.size();
		const std::string tail = text.substr(n - 16u, 16u);
		size_t count = 0u;
		size_t pos = 0u;
		while ((pos = text.find(tail, pos)) != std::string::npos) {
			++count;
			pos += 8u;
			if (count >= 3u)
				return true;
		}
	}
	/* Check excessive single-character run */
	size_t run = 1u;
	for (size_t i = 1u; i < text.size(); ++i) {
		if (text[i] == text[i - 1u]) {
			if (++run >= 12u)
				return true;
		} else {
			run = 1u;
		}
	}
	return false;
}

/* Build a single-layer SteerOp from a concept vectors map (scaled by layer_norms if present). */
int make_single_layer_steer_plan(const std::map<std::string, ScopeTensor> &vectors, uint32_t layer,
                                 float dose, uint32_t d_model, std::shared_ptr<ScopePlan> &plan_out,
                                 std::string *err)
{
	plan_out = std::make_shared<ScopePlan>();
	if (std::fabs(dose) < 1e-7f) {
		plan_out->steer_signature = 0u;
		return 0;
	}
	const std::string key = "layer_" + std::to_string(layer);
	auto it = vectors.find(key);
	if (it == vectors.end() || it->second.data.size() != d_model) {
		set_err(err, "missing concept vector for " + key);
		return -ENOENT;
	}
	float scale = dose;
	auto nit = vectors.find("layer_norms");
	if (nit != vectors.end() && layer < nit->second.data.size() &&
	    std::isfinite(nit->second.data[layer]) && nit->second.data[layer] > 0.0f) {
		scale *= nit->second.data[layer];
	}
	SteerOp op;
	op.layer = layer;
	op.only_at_pos = -1;
	op.add_vec.resize(d_model);
	for (uint32_t i = 0u; i < d_model; ++i)
		op.add_vec[i] = it->second.data[i] * scale;
	plan_out->steer_ops.push_back(std::move(op));
	plan_out->steer_signature = compute_steer_signature(plan_out->steer_ops, false);
	return 0;
}

std::string format_dose_key(float d)
{
	char buf[32];
	std::snprintf(buf, sizeof(buf), "%.4f", static_cast<double>(d));
	std::string s(buf);
	if (s.find('.') != std::string::npos) {
		while (!s.empty() && s.back() == '0')
			s.pop_back();
		if (!s.empty() && s.back() == '.')
			s.pop_back();
	}
	if (s == "-0" || s.empty())
		s = "0";
	return s;
}

} /* namespace fit_detail */

namespace
{

namespace fs = std::filesystem;

int load_corpus_token_stream(const std::string &path_or_empty, const Tokenizer &tok,
                             std::vector<int32_t> &stream_out, std::string &kind_out,
                             uint64_t &corpus_hash_out, std::string *err)
{
	stream_out.clear();
	kind_out.clear();
	corpus_hash_out = 0u;

	std::vector<std::string> texts;
	uint64_t chash = 14695981039346656037ull;

	if (path_or_empty.empty()) {
		kind_out = "default";
		texts = default_jlens_corpus();
		chash = fit_detail::fnv1a_str("default:", chash);
	} else {
		std::error_code ec;
		const fs::path p(path_or_empty);
		if (!fs::exists(p, ec)) {
			fit_detail::set_err(err, "corpus path not found: " + path_or_empty);
			return -ENOENT;
		}
		if (fs::is_regular_file(p, ec)) {
			kind_out = "txt";
			std::ifstream ifs(p, std::ios::binary);
			if (!ifs) {
				fit_detail::set_err(err,
				                    "failed to read corpus file: " + path_or_empty);
				return -EIO;
			}
			std::ostringstream ss;
			ss << ifs.rdbuf();
			texts.push_back(ss.str());
			chash = fit_detail::fnv1a_str("txt:" + p.filename().string(), chash);
		} else if (fs::is_directory(p, ec)) {
			kind_out = "dir";
			std::vector<fs::path> files;
			for (const auto &ent : fs::directory_iterator(p, ec)) {
				if (!ent.is_regular_file(ec))
					continue;
				const std::string ext = ent.path().extension().string();
				if (ext == ".txt" || ext == ".md" || ext == ".jsonl" || ext.empty())
					files.push_back(ent.path());
			}
			std::sort(files.begin(), files.end());
			if (files.empty()) {
				fit_detail::set_err(err, "corpus directory has no text files: " +
				                                 path_or_empty);
				return -EINVAL;
			}
			chash = fit_detail::fnv1a_str("dir:", chash);
			for (const auto &fp : files) {
				std::ifstream ifs(fp, std::ios::binary);
				if (!ifs)
					continue;
				std::ostringstream ss;
				ss << ifs.rdbuf();
				std::string s = ss.str();
				if (!s.empty()) {
					chash = fit_detail::fnv1a_str(fp.filename().string(),
					                              chash);
					texts.push_back(std::move(s));
				}
			}
		} else {
			fit_detail::set_err(
				err, "corpus path is neither a regular file nor a directory: " +
					     path_or_empty);
			return -EINVAL;
		}
	}

	for (const auto &t : texts) {
		if (t.empty())
			continue;
		chash = fit_detail::fnv1a_str(t, chash);
		std::vector<int32_t> enc = tok.encode(t, false);
		stream_out.insert(stream_out.end(), enc.begin(), enc.end());
	}
	corpus_hash_out = chash;
	return 0;
}

} /* namespace */

const std::vector<std::string> &default_jlens_corpus()
{
	static const std::vector<std::string> kCorpus = {
		"In distributed systems, consensus protocols trade latency against fault "
		"tolerance. "
		"When a leader replicates log entries across a quorum of followers, each commit "
		"advances "
		"the state machine deterministically even under asymmetric network partitions.",

		"The memory hierarchy on modern Apple Silicon unifies CPU and GPU physical pages "
		"while "
		"external PCIe accelerators over Thunderbolt expose a narrower aperture. Careful "
		"staging "
		"and asynchronous ring handoffs hide transfer latency across heterogeneous layers.",

		"```cpp\n"
		"template <typename T>\n"
		"size_t lower_bound_index(const std::vector<T> &xs, const T &target) {\n"
		"    size_t lo = 0, hi = xs.size();\n"
		"    while (lo < hi) {\n"
		"        size_t mid = lo + (hi - lo) / 2;\n"
		"        if (xs[mid] < target) lo = mid + 1;\n"
		"        else hi = mid;\n"
		"    }\n"
		"    return lo;\n"
		"}\n"
		"```\n"
		"Binary search maintains the loop invariant that all elements before lo are "
		"strictly smaller.",

		"Atmospheric circulation transports thermal energy from equatorial latitudes "
		"toward the poles. "
		"Coriolis deflection splits each hemisphere into Hadley, Ferrel, and polar cells, "
		"shaping "
		"prevailing trade winds, mid-latitude storm tracks, and subtropical high-pressure "
		"belts.",

		"User: How should I structure database migrations for zero-downtime deployments?\n"
		"Assistant: Use an expand-and-contract pattern. First add nullable columns or new "
		"tables, "
		"deploy application code that dual-writes and reads safely from both schemas, "
		"backfill "
		"historical rows in small throttled batches, and only drop legacy columns in a "
		"later release.",

		"Numerical linear algebra favors Cholesky factorization for symmetric "
		"positive-definite "
		"normal equations. Adding a small ridge penalty lambda along the diagonal "
		"regularizes "
		"ill-conditioned Gram matrices without distorting well-supported principal "
		"directions.",

		"```python\n"
		"def parse_key_values(lines):\n"
		"    result = {}\n"
		"    for raw in lines:\n"
		"        line = raw.strip()\n"
		"        if not line or line.startswith('#'):\n"
		"            continue\n"
		"        key, sep, val = line.partition('=')\n"
		"        if sep:\n"
		"            result[key.strip()] = val.strip()\n"
		"    return result\n"
		"```\n"
		"Partitioning on the first delimiter preserves equals signs inside values.",

		"Sourdough fermentation relies on a symbiotic culture of wild yeasts and lactic "
		"acid bacteria. "
		"Longer cold retardation slows yeast gas production relative to organic acid "
		"accumulation, "
		"yielding deeper flavor complexity and a more extensible gluten network.",

		"In transformer interpretability, intermediate residual streams evolve gradually "
		"from lexical "
		"features in early layers toward abstract semantics and next-token predictions in "
		"deep layers. "
		"A learned linear Jacobian lens maps layer l activations directly into final-layer "
		"coordinates.",

		"User: Why does floating-point addition fail to be associative?\n"
		"Assistant: Because each intermediate sum rounds to a fixed number of significand "
		"bits. "
		"Adding a tiny value to a huge accumulator can lose the small term completely, "
		"whereas "
		"pairwise summation or FP64 accumulation preserves precision over thousands of "
		"terms.",

		"Acoustic instruments radiate sound through coupled mechanical resonances. On a "
		"steel-string "
		"guitar, vibrating strings excite the bridge and spruce soundboard, whose air "
		"cavity Helmholtz "
		"mode reinforces low frequencies while upper top modes shape brilliance and "
		"attack.",

		"```sql\n"
		"SELECT checkpoint_id, layer, expert_id, SUM(n_tokens) AS total_tokens\n"
		"FROM expert_totals\n"
		"WHERE session_id = ''\n"
		"GROUP BY checkpoint_id, layer, expert_id\n"
		"ORDER BY total_tokens DESC\n"
		"LIMIT 16;\n"
		"```\n"
		"Indexing composite lookup columns avoids full table scans as trace history grows.",

		"Maritime navigation before accurate chronometers could determine latitude from "
		"solar noon "
		"altitude but struggled with longitude. Harrison's marine timekeepers solved the "
		"problem by "
		"maintaining a steady reference clock despite temperature swings and deck motion.",

		"User: What is the difference between L1 and L2 regularization?\n"
		"Assistant: L2 regularization shrinks correlated weights smoothly toward zero and "
		"corresponds "
		"to a Gaussian prior, keeping normal equations closed-form. L1 regularization "
		"encourages "
		"exact sparsity by penalizing absolute magnitude, acting as automatic feature "
		"selection.",

		"Modern compilers lower high-level control flow into static single assignment form "
		"so dataflow "
		"analyses like constant propagation, dead code elimination, and register "
		"coalescing become "
		"linear in the number of def-use edges rather than quadratic over arbitrary "
		"mutable slots.",

		"Coastal kelp forests buffer shoreline wave energy while anchoring complex marine "
		"food webs. "
		"Sea otters maintain ecosystem balance by preying on purple sea urchins that would "
		"otherwise "
		"graze holdfasts and convert dense underwater canopies into barren rock flats.",
	};
	return kCorpus;
}

int load_corpus_windows(const std::string &path_or_empty, const Tokenizer &tok,
                        uint32_t window_tokens, uint32_t max_windows,
                        std::vector<std::vector<int32_t>> &windows_out, std::string &kind_out,
                        uint64_t &corpus_hash_out, std::string *err)
{
	windows_out.clear();
	kind_out.clear();
	corpus_hash_out = 0u;
	if (window_tokens < 4u) {
		fit_detail::set_err(err, "window_tokens must be >= 4");
		return -EINVAL;
	}

	std::vector<int32_t> stream;
	int rc = load_corpus_token_stream(path_or_empty, tok, stream, kind_out, corpus_hash_out,
	                                  err);
	if (rc != 0)
		return rc;
	if (stream.size() < 4u) {
		fit_detail::set_err(err, "corpus tokenized to fewer than 4 tokens");
		return -EINVAL;
	}

	const size_t step = std::max<size_t>(4u, std::min<size_t>(window_tokens, stream.size()));
	size_t off = 0u;
	while (off + 4u <= stream.size()) {
		const size_t take = std::min<size_t>(window_tokens, stream.size() - off);
		windows_out.emplace_back(stream.begin() + static_cast<ptrdiff_t>(off),
		                         stream.begin() + static_cast<ptrdiff_t>(off + take));
		off += step;
		if (max_windows > 0u && windows_out.size() >= max_windows)
			break;
	}
	if (windows_out.empty()) {
		fit_detail::set_err(err, "failed to slice any token windows from corpus");
		return -EINVAL;
	}
	return 0;
}

int load_corpus_train_heldout_windows(const std::string &path_or_empty, const Tokenizer &tok,
                                      uint32_t window_tokens,
                                      std::vector<std::vector<int32_t>> &train_windows_out,
                                      std::vector<std::vector<int32_t>> &heldout_windows_out,
                                      std::string &kind_out, uint64_t &corpus_hash_out,
                                      std::string *err)
{
	train_windows_out.clear();
	heldout_windows_out.clear();
	kind_out.clear();
	corpus_hash_out = 0u;
	if (window_tokens < 4u) {
		fit_detail::set_err(err, "window_tokens must be >= 4");
		return -EINVAL;
	}

	std::vector<int32_t> stream;
	int rc = load_corpus_token_stream(path_or_empty, tok, stream, kind_out, corpus_hash_out,
	                                  err);
	if (rc != 0)
		return rc;
	if (stream.size() < 8u) {
		fit_detail::set_err(err, "corpus tokenized to fewer than 8 tokens (cannot form "
		                         "disjoint train/held-out split)");
		return -EINVAL;
	}

	/* Always reserve a strictly disjoint held-out tail slice before slicing train windows. */
	size_t heldout_len = 0u;
	if (stream.size() >= static_cast<size_t>(window_tokens) * 2u) {
		heldout_len = window_tokens;
	} else {
		heldout_len = std::max<size_t>(4u, stream.size() / 5u);
		if (stream.size() - heldout_len < 4u)
			heldout_len = stream.size() - 4u;
	}
	const size_t train_len = stream.size() - heldout_len;

	heldout_windows_out.emplace_back(stream.begin() + static_cast<ptrdiff_t>(train_len),
	                                 stream.end());

	const size_t step = std::max<size_t>(4u, std::min<size_t>(window_tokens, train_len));
	size_t off = 0u;
	while (off + 4u <= train_len) {
		const size_t take = std::min<size_t>(window_tokens, train_len - off);
		train_windows_out.emplace_back(stream.begin() + static_cast<ptrdiff_t>(off),
		                               stream.begin() + static_cast<ptrdiff_t>(off + take));
		off += step;
	}
	if (train_windows_out.empty() || heldout_windows_out.empty()) {
		fit_detail::set_err(
			err, "failed to slice disjoint train/held-out token windows from corpus");
		return -EINVAL;
	}
	return 0;
}

} /* namespace cinder::scope */
