/*
 * Cinder Scope: engine/scope_fit.cpp
 *
 * Native C++ / Accelerate offline fitting and calibration algorithms for
 * Cinder Scope Wave 4 (zero Python / external dependencies).
 */
#include "scope/scope_fit.h"

#include "text/grammar.h"
#include "base/json.h"
#include "scope/store/scope_steer.h"
#include "text/tokenizer.h"

#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <unordered_set>

namespace cinder::scope {

namespace {

namespace fs = std::filesystem;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

uint64_t fnv1a_bytes(const void *data, size_t nbytes, uint64_t seed = 14695981039346656037ull)
{
	const auto *p = static_cast<const uint8_t *>(data);
	uint64_t    h = seed;
	for (size_t i = 0u; i < nbytes; ++i) {
		h ^= static_cast<uint64_t>(p[i]);
		h *= 1099511628211ull;
	}
	return h;
}

uint64_t fnv1a_str(const std::string &s, uint64_t seed = 14695981039346656037ull)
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
		size_t pos   = 0u;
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
int make_single_layer_steer_plan(const std::map<std::string, ScopeTensor> &vectors,
				 uint32_t layer,
				 float dose,
				 uint32_t d_model,
				 std::shared_ptr<ScopePlan> &plan_out,
				 std::string *err)
{
	plan_out = std::make_shared<ScopePlan>();
	if (std::fabs(dose) < 1e-7f) {
		plan_out->steer_signature = 0u;
		return 0;
	}
	const std::string key = "layer_" + std::to_string(layer);
	auto              it  = vectors.find(key);
	if (it == vectors.end() || it->second.data.size() != d_model) {
		set_err(err, "missing concept vector for " + key);
		return -ENOENT;
	}
	float scale = dose;
	auto  nit   = vectors.find("layer_norms");
	if (nit != vectors.end() && layer < nit->second.data.size() &&
	    std::isfinite(nit->second.data[layer]) && nit->second.data[layer] > 0.0f) {
		scale *= nit->second.data[layer];
	}
	SteerOp op;
	op.layer       = layer;
	op.only_at_pos = -1;
	op.add_vec.resize(d_model);
	for (uint32_t i = 0u; i < d_model; ++i)
		op.add_vec[i] = it->second.data[i] * scale;
	plan_out->steer_ops.push_back(std::move(op));
	plan_out->steer_signature = compute_steer_signature(plan_out->steer_ops, false);
	return 0;
}

/*
 * Linear algebra fallback when Accelerate is unavailable (non-Apple hosts).
 * On macOS (all Apple Silicon targets), Accelerate BLAS/LAPACK is always used.
 */
#ifndef __APPLE__
bool cholesky_solve_fallback(uint32_t d, std::vector<double> &a_col, std::vector<double> &b_col)
{
	/* In-place Cholesky factorization A = L * L^T on column-major A, then solve L * L^T * X = B. */
	for (uint32_t j = 0u; j < d; ++j) {
		double sum = a_col[static_cast<size_t>(j) * d + j];
		for (uint32_t k = 0u; k < j; ++k) {
			const double ljk = a_col[static_cast<size_t>(k) * d + j];
			sum -= ljk * ljk;
		}
		if (!(sum > 0.0) || !std::isfinite(sum))
			return false;
		const double diag = std::sqrt(sum);
		a_col[static_cast<size_t>(j) * d + j] = diag;
		for (uint32_t i = j + 1u; i < d; ++i) {
			double s = a_col[static_cast<size_t>(j) * d + i];
			for (uint32_t k = 0u; k < j; ++k)
				s -= a_col[static_cast<size_t>(k) * d + i] * a_col[static_cast<size_t>(k) * d + j];
			a_col[static_cast<size_t>(j) * d + i] = s / diag;
		}
	}
	for (uint32_t rhs = 0u; rhs < d; ++rhs) {
		double *x = b_col.data() + static_cast<size_t>(rhs) * d;
		for (uint32_t i = 0u; i < d; ++i) {
			double s = x[i];
			for (uint32_t k = 0u; k < i; ++k)
				s -= a_col[static_cast<size_t>(k) * d + i] * x[k];
			x[i] = s / a_col[static_cast<size_t>(i) * d + i];
		}
		for (uint32_t ii = d; ii-- > 0u;) {
			double s = x[ii];
			for (uint32_t k = ii + 1u; k < d; ++k)
				s -= a_col[static_cast<size_t>(ii) * d + k] * x[k];
			x[ii] = s / a_col[static_cast<size_t>(ii) * d + ii];
		}
	}
	return true;
}
#endif

} /* namespace */

/* -------------------------------------------------------------------------- */
/* Bundled Default J-Lens Corpus                                              */
/* -------------------------------------------------------------------------- */

const std::vector<std::string> &default_jlens_corpus()
{
	static const std::vector<std::string> kCorpus = {
	    "In distributed systems, consensus protocols trade latency against fault tolerance. "
	    "When a leader replicates log entries across a quorum of followers, each commit advances "
	    "the state machine deterministically even under asymmetric network partitions.",

	    "The memory hierarchy on modern Apple Silicon unifies CPU and GPU physical pages while "
	    "external PCIe accelerators over Thunderbolt expose a narrower aperture. Careful staging "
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
	    "Binary search maintains the loop invariant that all elements before lo are strictly smaller.",

	    "Atmospheric circulation transports thermal energy from equatorial latitudes toward the poles. "
	    "Coriolis deflection splits each hemisphere into Hadley, Ferrel, and polar cells, shaping "
	    "prevailing trade winds, mid-latitude storm tracks, and subtropical high-pressure belts.",

	    "User: How should I structure database migrations for zero-downtime deployments?\n"
	    "Assistant: Use an expand-and-contract pattern. First add nullable columns or new tables, "
	    "deploy application code that dual-writes and reads safely from both schemas, backfill "
	    "historical rows in small throttled batches, and only drop legacy columns in a later release.",

	    "Numerical linear algebra favors Cholesky factorization for symmetric positive-definite "
	    "normal equations. Adding a small ridge penalty lambda along the diagonal regularizes "
	    "ill-conditioned Gram matrices without distorting well-supported principal directions.",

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

	    "Sourdough fermentation relies on a symbiotic culture of wild yeasts and lactic acid bacteria. "
	    "Longer cold retardation slows yeast gas production relative to organic acid accumulation, "
	    "yielding deeper flavor complexity and a more extensible gluten network.",

	    "In transformer interpretability, intermediate residual streams evolve gradually from lexical "
	    "features in early layers toward abstract semantics and next-token predictions in deep layers. "
	    "A learned linear Jacobian lens maps layer l activations directly into final-layer coordinates.",

	    "User: Why does floating-point addition fail to be associative?\n"
	    "Assistant: Because each intermediate sum rounds to a fixed number of significand bits. "
	    "Adding a tiny value to a huge accumulator can lose the small term completely, whereas "
	    "pairwise summation or FP64 accumulation preserves precision over thousands of terms.",

	    "Acoustic instruments radiate sound through coupled mechanical resonances. On a steel-string "
	    "guitar, vibrating strings excite the bridge and spruce soundboard, whose air cavity Helmholtz "
	    "mode reinforces low frequencies while upper top modes shape brilliance and attack.",

	    "```sql\n"
	    "SELECT checkpoint_id, layer, expert_id, SUM(n_tokens) AS total_tokens\n"
	    "FROM expert_totals\n"
	    "WHERE session_id = ''\n"
	    "GROUP BY checkpoint_id, layer, expert_id\n"
	    "ORDER BY total_tokens DESC\n"
	    "LIMIT 16;\n"
	    "```\n"
	    "Indexing composite lookup columns avoids full table scans as trace history grows.",

	    "Maritime navigation before accurate chronometers could determine latitude from solar noon "
	    "altitude but struggled with longitude. Harrison's marine timekeepers solved the problem by "
	    "maintaining a steady reference clock despite temperature swings and deck motion.",

	    "User: What is the difference between L1 and L2 regularization?\n"
	    "Assistant: L2 regularization shrinks correlated weights smoothly toward zero and corresponds "
	    "to a Gaussian prior, keeping normal equations closed-form. L1 regularization encourages "
	    "exact sparsity by penalizing absolute magnitude, acting as automatic feature selection.",

	    "Modern compilers lower high-level control flow into static single assignment form so dataflow "
	    "analyses like constant propagation, dead code elimination, and register coalescing become "
	    "linear in the number of def-use edges rather than quadratic over arbitrary mutable slots.",

	    "Coastal kelp forests buffer shoreline wave energy while anchoring complex marine food webs. "
	    "Sea otters maintain ecosystem balance by preying on purple sea urchins that would otherwise "
	    "graze holdfasts and convert dense underwater canopies into barren rock flats.",
	};
	return kCorpus;
}

namespace {

int load_corpus_token_stream(const std::string &path_or_empty,
			     const Tokenizer &tok,
			     std::vector<int32_t> &stream_out,
			     std::string &kind_out,
			     uint64_t &corpus_hash_out,
			     std::string *err)
{
	stream_out.clear();
	kind_out.clear();
	corpus_hash_out = 0u;

	std::vector<std::string> texts;
	uint64_t                 chash = 14695981039346656037ull;

	if (path_or_empty.empty()) {
		kind_out = "default";
		texts    = default_jlens_corpus();
		chash    = fnv1a_str("default:", chash);
	} else {
		std::error_code ec;
		const fs::path  p(path_or_empty);
		if (!fs::exists(p, ec)) {
			set_err(err, "corpus path not found: " + path_or_empty);
			return -ENOENT;
		}
		if (fs::is_regular_file(p, ec)) {
			kind_out = "txt";
			std::ifstream ifs(p, std::ios::binary);
			if (!ifs) {
				set_err(err, "failed to read corpus file: " + path_or_empty);
				return -EIO;
			}
			std::ostringstream ss;
			ss << ifs.rdbuf();
			texts.push_back(ss.str());
			chash = fnv1a_str("txt:" + p.filename().string(), chash);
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
				set_err(err, "corpus directory has no text files: " + path_or_empty);
				return -EINVAL;
			}
			chash = fnv1a_str("dir:", chash);
			for (const auto &fp : files) {
				std::ifstream ifs(fp, std::ios::binary);
				if (!ifs)
					continue;
				std::ostringstream ss;
				ss << ifs.rdbuf();
				std::string s = ss.str();
				if (!s.empty()) {
					chash = fnv1a_str(fp.filename().string(), chash);
					texts.push_back(std::move(s));
				}
			}
		} else {
			set_err(err, "corpus path is neither a regular file nor a directory: " + path_or_empty);
			return -EINVAL;
		}
	}

	for (const auto &t : texts) {
		if (t.empty())
			continue;
		chash = fnv1a_str(t, chash);
		std::vector<int32_t> enc = tok.encode(t, false);
		stream_out.insert(stream_out.end(), enc.begin(), enc.end());
	}
	corpus_hash_out = chash;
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

} /* namespace */

int load_corpus_windows(const std::string &path_or_empty,
			const Tokenizer &tok,
			uint32_t window_tokens,
			uint32_t max_windows,
			std::vector<std::vector<int32_t>> &windows_out,
			std::string &kind_out,
			uint64_t &corpus_hash_out,
			std::string *err)
{
	windows_out.clear();
	kind_out.clear();
	corpus_hash_out = 0u;
	if (window_tokens < 4u) {
		set_err(err, "window_tokens must be >= 4");
		return -EINVAL;
	}

	std::vector<int32_t> stream;
	int rc = load_corpus_token_stream(path_or_empty, tok, stream, kind_out, corpus_hash_out, err);
	if (rc != 0)
		return rc;
	if (stream.size() < 4u) {
		set_err(err, "corpus tokenized to fewer than 4 tokens");
		return -EINVAL;
	}

	const size_t step = std::max<size_t>(4u, std::min<size_t>(window_tokens, stream.size()));
	size_t       off  = 0u;
	while (off + 4u <= stream.size()) {
		const size_t take = std::min<size_t>(window_tokens, stream.size() - off);
		windows_out.emplace_back(stream.begin() + static_cast<ptrdiff_t>(off),
					 stream.begin() + static_cast<ptrdiff_t>(off + take));
		off += step;
		if (max_windows > 0u && windows_out.size() >= max_windows)
			break;
	}
	if (windows_out.empty()) {
		set_err(err, "failed to slice any token windows from corpus");
		return -EINVAL;
	}
	return 0;
}

int load_corpus_train_heldout_windows(const std::string &path_or_empty,
				      const Tokenizer &tok,
				      uint32_t window_tokens,
				      std::vector<std::vector<int32_t>> &train_windows_out,
				      std::vector<std::vector<int32_t>> &heldout_windows_out,
				      std::string &kind_out,
				      uint64_t &corpus_hash_out,
				      std::string *err)
{
	train_windows_out.clear();
	heldout_windows_out.clear();
	kind_out.clear();
	corpus_hash_out = 0u;
	if (window_tokens < 4u) {
		set_err(err, "window_tokens must be >= 4");
		return -EINVAL;
	}

	std::vector<int32_t> stream;
	int rc = load_corpus_token_stream(path_or_empty, tok, stream, kind_out, corpus_hash_out, err);
	if (rc != 0)
		return rc;
	if (stream.size() < 8u) {
		set_err(err, "corpus tokenized to fewer than 8 tokens (cannot form disjoint train/held-out split)");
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

	heldout_windows_out.emplace_back(stream.begin() + static_cast<ptrdiff_t>(train_len), stream.end());

	const size_t step = std::max<size_t>(4u, std::min<size_t>(window_tokens, train_len));
	size_t       off  = 0u;
	while (off + 4u <= train_len) {
		const size_t take = std::min<size_t>(window_tokens, train_len - off);
		train_windows_out.emplace_back(stream.begin() + static_cast<ptrdiff_t>(off),
					       stream.begin() + static_cast<ptrdiff_t>(off + take));
		off += step;
	}
	if (train_windows_out.empty() || heldout_windows_out.empty()) {
		set_err(err, "failed to slice disjoint train/held-out token windows from corpus");
		return -EINVAL;
	}
	return 0;
}

/* -------------------------------------------------------------------------- */
/* JlensGramAccumulator                                                       */
/* -------------------------------------------------------------------------- */

int JlensGramAccumulator::init(uint32_t n_layers, uint32_t d_model, uint64_t corpus_hash)
{
	if (n_layers == 0u || d_model == 0u)
		return -EINVAL;
	const uint64_t mat_elems = static_cast<uint64_t>(d_model) * static_cast<uint64_t>(d_model);
	if (mat_elems > (1ull << 30) / std::max<uint64_t>(1u, n_layers))
		return -ENOMEM;
	n_layers_     = n_layers;
	d_model_      = d_model;
	corpus_hash_  = corpus_hash;
	total_tokens_ = 0u;
	gram_.assign(static_cast<size_t>(n_layers) * static_cast<size_t>(mat_elems), 0.0);
	cross_.assign(static_cast<size_t>(n_layers) * static_cast<size_t>(mat_elems), 0.0);
	return 0;
}

int JlensGramAccumulator::add_batch(const float *layer_hidden_t_l_d,
				    const float *target_y_t_d,
				    uint32_t n_tokens,
				    std::string *err)
{
	if (!initialized()) {
		set_err(err, "JlensGramAccumulator not initialized");
		return -EINVAL;
	}
	if (!layer_hidden_t_l_d || !target_y_t_d || n_tokens == 0u) {
		set_err(err, "invalid batch arguments");
		return -EINVAL;
	}

	const size_t        d     = d_model_;
	const size_t        L     = n_layers_;
	const size_t        mat   = d * d;
	std::vector<double> x_buf(static_cast<size_t>(n_tokens) * d);
	std::vector<double> y_buf(static_cast<size_t>(n_tokens) * d);

	for (size_t i = 0u; i < static_cast<size_t>(n_tokens) * d; ++i)
		y_buf[i] = std::isfinite(target_y_t_d[i]) ? static_cast<double>(target_y_t_d[i]) : 0.0;

	for (size_t l = 0u; l < L; ++l) {
		for (size_t t = 0u; t < n_tokens; ++t) {
			const float *src = layer_hidden_t_l_d + (t * L + l) * d;
			double      *dst = x_buf.data() + t * d;
			for (size_t j = 0u; j < d; ++j)
				dst[j] = std::isfinite(src[j]) ? static_cast<double>(src[j]) : 0.0;
		}
		double *G = gram_.data() + l * mat;
		double *C = cross_.data() + l * mat;
#ifdef __APPLE__
		cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans,
			    static_cast<int>(d), static_cast<int>(n_tokens),
			    1.0, x_buf.data(), static_cast<int>(d),
			    1.0, G, static_cast<int>(d));
		cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
			    static_cast<int>(d), static_cast<int>(d), static_cast<int>(n_tokens),
			    1.0, x_buf.data(), static_cast<int>(d),
			    y_buf.data(), static_cast<int>(d),
			    1.0, C, static_cast<int>(d));
#else
		for (size_t t = 0u; t < n_tokens; ++t) {
			const double *xt = x_buf.data() + t * d;
			const double *yt = y_buf.data() + t * d;
			for (size_t i = 0u; i < d; ++i) {
				const double xi = xt[i];
				for (size_t j = i; j < d; ++j)
					G[i * d + j] += xi * xt[j];
				for (size_t j = 0u; j < d; ++j)
					C[i * d + j] += xi * yt[j];
			}
		}
#endif
	}
	total_tokens_ += n_tokens;
	return 0;
}

int JlensGramAccumulator::solve_ridge(double base_lambda,
				      std::map<std::string, ScopeTensor> &out_tensors,
				      std::string *err) const
{
	out_tensors.clear();
	if (!initialized() || total_tokens_ == 0u) {
		set_err(err, "cannot solve ridge on empty Gram accumulator");
		return -EINVAL;
	}
	const size_t        d   = d_model_;
	const size_t        mat = d * d;
	std::vector<double> a_mat(mat);
	std::vector<double> b_col(mat);
	const double        lam0 = (base_lambda > 0.0 && std::isfinite(base_lambda)) ? base_lambda : 1e-2;

	for (uint32_t l = 0u; l < n_layers_; ++l) {
		const double *G = gram_.data() + static_cast<size_t>(l) * mat;
		const double *C = cross_.data() + static_cast<size_t>(l) * mat;

		/* Compute trace scale so ridge penalty scales cleanly with activation energy. */
		double trace_g = 0.0;
		for (size_t i = 0u; i < d; ++i)
			trace_g += G[i * d + i];
		const double avg_diag = std::max(1.0, trace_g / static_cast<double>(d));

		bool solved = false;
		for (int attempt = 0; attempt < 7; ++attempt) {
			const double lam = lam0 * avg_diag * std::pow(10.0, static_cast<double>(attempt));
			/* Symmetrize G into a_mat and add lam * I. */
			for (size_t i = 0u; i < d; ++i) {
				a_mat[i * d + i] = G[i * d + i] + lam;
				for (size_t j = i + 1u; j < d; ++j) {
					const double v   = G[i * d + j];
					a_mat[i * d + j] = v;
					a_mat[j * d + i] = v;
				}
			}
			/*
			 * Pack column-major B where column j holds C[:, j].
			 * Solving (G + lam I) W = C produces W[:, j] in column j of b_col,
			 * which equals row j of J_l = W^T (row-major [d, d]) directly!
			 */
			for (size_t r = 0u; r < d; ++r) {
				for (size_t c = 0u; c < d; ++c)
					b_col[c * d + r] = C[r * d + c];
			}

#ifdef __APPLE__
			char         uplo = 'U';
			__LAPACK_int n    = static_cast<__LAPACK_int>(d);
			__LAPACK_int nrhs = n;
			__LAPACK_int lda  = n;
			__LAPACK_int ldb  = n;
			__LAPACK_int info = 0;
			dpotrf_(&uplo, &n, a_mat.data(), &lda, &info);
			if (info == 0) {
				dpotrs_(&uplo, &n, &nrhs, a_mat.data(), &lda, b_col.data(), &ldb, &info);
				if (info == 0) {
					solved = true;
					break;
				}
			}
#else
			if (cholesky_solve_fallback(d_model_, a_mat, b_col)) {
				solved = true;
				break;
			}
#endif
		}
		if (!solved) {
			set_err(err, "Cholesky ridge solve failed at layer " + std::to_string(l));
			return -EIO;
		}

		ScopeTensor t;
		t.shape = {d_model_, d_model_};
		t.data.resize(mat);
		for (size_t i = 0u; i < mat; ++i)
			t.data[i] = std::isfinite(b_col[i]) ? static_cast<float>(b_col[i]) : 0.0f;
		out_tensors["J_" + std::to_string(l)] = std::move(t);
	}
	return 0;
}

struct GramCheckpointHeader {
	char     magic[4];
	uint32_t version;
	uint32_t n_layers;
	uint32_t d_model;
	uint32_t windows_done;
	uint32_t reserved;
	uint64_t corpus_hash;
	uint64_t total_tokens;
	uint64_t payload_fnv1a;
};

int JlensGramAccumulator::save_checkpoint(const std::string &path,
					  uint32_t windows_done,
					  std::string *err) const
{
	if (!initialized() || path.empty()) {
		set_err(err, "invalid Gram checkpoint save arguments");
		return -EINVAL;
	}
	uint64_t csum = fnv1a_bytes(gram_.data(), gram_.size() * sizeof(double));
	csum          = fnv1a_bytes(cross_.data(), cross_.size() * sizeof(double), csum);

	GramCheckpointHeader hdr{};
	std::memcpy(hdr.magic, "CJSG", 4u);
	hdr.version       = 1u;
	hdr.n_layers      = n_layers_;
	hdr.d_model       = d_model_;
	hdr.windows_done  = windows_done;
	hdr.reserved      = 0u;
	hdr.corpus_hash   = corpus_hash_;
	hdr.total_tokens  = total_tokens_;
	hdr.payload_fnv1a = csum;

	const std::string tmp = path + ".tmp";
	{
		std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
		if (!ofs) {
			set_err(err, "failed to open checkpoint for write: " + tmp);
			return -EIO;
		}
		ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
		ofs.write(reinterpret_cast<const char *>(gram_.data()),
			  static_cast<std::streamsize>(gram_.size() * sizeof(double)));
		ofs.write(reinterpret_cast<const char *>(cross_.data()),
			  static_cast<std::streamsize>(cross_.size() * sizeof(double)));
		if (!ofs.good()) {
			set_err(err, "failed to write Gram checkpoint");
			return -EIO;
		}
	}
	std::error_code ec;
	fs::rename(tmp, path, ec);
	if (ec) {
		(void)fs::remove(tmp, ec);
		set_err(err, "failed to commit Gram checkpoint");
		return -EIO;
	}
	return 0;
}

int JlensGramAccumulator::load_checkpoint(const std::string &path,
					  uint32_t expected_n_layers,
					  uint32_t expected_d_model,
					  uint64_t expected_corpus_hash,
					  uint32_t &windows_done_out,
					  std::string *err)
{
	windows_done_out = 0u;
	std::ifstream ifs(path, std::ios::binary);
	if (!ifs) {
		set_err(err, "checkpoint not found: " + path);
		return -ENOENT;
	}
	GramCheckpointHeader hdr{};
	if (!ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr))) {
		set_err(err, "truncated Gram checkpoint header");
		return -EINVAL;
	}
	if (std::memcmp(hdr.magic, "CJSG", 4u) != 0 || hdr.version != 1u) {
		set_err(err, "invalid Gram checkpoint magic/version");
		return -EINVAL;
	}
	if (hdr.n_layers != expected_n_layers || hdr.d_model != expected_d_model ||
	    hdr.corpus_hash != expected_corpus_hash) {
		set_err(err, "Gram checkpoint shape or corpus mismatch");
		return -EINVAL;
	}
	int rc = init(hdr.n_layers, hdr.d_model, hdr.corpus_hash);
	if (rc != 0)
		return rc;
	if (!ifs.read(reinterpret_cast<char *>(gram_.data()),
		      static_cast<std::streamsize>(gram_.size() * sizeof(double))) ||
	    !ifs.read(reinterpret_cast<char *>(cross_.data()),
		      static_cast<std::streamsize>(cross_.size() * sizeof(double)))) {
		set_err(err, "truncated Gram checkpoint payload");
		return -EINVAL;
	}
	uint64_t csum = fnv1a_bytes(gram_.data(), gram_.size() * sizeof(double));
	csum          = fnv1a_bytes(cross_.data(), cross_.size() * sizeof(double), csum);
	if (csum != hdr.payload_fnv1a) {
		set_err(err, "corrupt Gram checkpoint checksum");
		return -EINVAL;
	}
	total_tokens_    = hdr.total_tokens;
	windows_done_out = hdr.windows_done;
	return 0;
}

bool JlensGramAccumulator::peek_checkpoint_windows(const std::string &path,
						   uint32_t expected_n_layers,
						   uint32_t expected_d_model,
						   uint64_t expected_corpus_hash,
						   uint32_t &windows_done_out)
{
	windows_done_out = 0u;
	std::ifstream ifs(path, std::ios::binary);
	if (!ifs)
		return false;
	GramCheckpointHeader hdr{};
	if (!ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr)))
		return false;
	if (std::memcmp(hdr.magic, "CJSG", 4u) != 0 || hdr.version != 1u)
		return false;
	if (hdr.n_layers != expected_n_layers || hdr.d_model != expected_d_model ||
	    hdr.corpus_hash != expected_corpus_hash)
		return false;
	windows_done_out = hdr.windows_done;
	return true;
}

/* -------------------------------------------------------------------------- */
/* Held-Out J-Lens Hit@10 Evaluation & Edit-Band Selection                    */
/* -------------------------------------------------------------------------- */

static bool is_in_top10(const float *logits, uint32_t vocab, int32_t target_id)
{
	if (target_id < 0 || static_cast<uint32_t>(target_id) >= vocab)
		return false;
	const float target_v = logits[target_id];
	if (!std::isfinite(target_v))
		return false;
	uint32_t strictly_greater = 0u;
	for (uint32_t v = 0u; v < vocab; ++v) {
		if (logits[v] > target_v) {
			if (++strictly_greater >= 10u)
				return false;
		}
	}
	return true;
}

static void matvec_f32(const float *M, const float *x, float *y, uint32_t d)
{
#ifdef __APPLE__
	cblas_sgemv(CblasRowMajor, CblasNoTrans,
		    static_cast<int>(d), static_cast<int>(d),
		    1.0f, M, static_cast<int>(d), x, 1, 0.0f, y, 1);
#else
	for (uint32_t r = 0u; r < d; ++r) {
		double sum = 0.0;
		const float *row = M + static_cast<size_t>(r) * d;
		for (uint32_t c = 0u; c < d; ++c)
			sum += static_cast<double>(row[c]) * static_cast<double>(x[c]);
		y[r] = static_cast<float>(sum);
	}
#endif
}

int evaluate_jlens_hit10(DualGpuEngine &eng,
			 const std::map<std::string, ScopeTensor> &jlens_tensors,
			 const std::vector<std::vector<int32_t>> &heldout_windows,
			 const LoadedJlens *prev_lens,
			 uint32_t stride,
			 JlensEvalMetrics &out,
			 std::atomic<bool> *cancel_flag,
			 std::string *err)
{
	out = JlensEvalMetrics{};
	const ModelConfig &cfg     = eng.config();
	const uint32_t     n_depth = cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
	const uint32_t     d       = cfg.d_model;
	const uint32_t     vocab   = cfg.vocab_size;
	if (n_depth == 0u || d == 0u || vocab == 0u || heldout_windows.empty()) {
		set_err(err, "invalid inputs to evaluate_jlens_hit10");
		return -EINVAL;
	}

	std::vector<const float *> j_ptrs(n_depth, nullptr);
	for (uint32_t l = 0u; l < n_depth; ++l) {
		auto it = jlens_tensors.find("J_" + std::to_string(l));
		if (it != jlens_tensors.end() && it->second.data.size() == static_cast<size_t>(d) * d)
			j_ptrs[l] = it->second.data.data();
	}

	const bool has_prev = (prev_lens != nullptr && prev_lens->loaded() &&
			       prev_lens->n_layers == n_depth && prev_lens->d_model == d);
	out.has_compared    = has_prev;
	if (has_prev)
		out.compared_lens = prev_lens->name;

	std::vector<uint64_t> j_hits(n_depth, 0u);
	std::vector<uint64_t> logit_hits(n_depth, 0u);
	std::vector<uint64_t> prev_hits(n_depth, 0u);
	uint64_t              total_evals = 0u;

	std::vector<float> row_logit(static_cast<size_t>(n_depth) * d);
	std::vector<float> row_jlens(static_cast<size_t>(n_depth) * d);
	std::vector<float> row_prev(static_cast<size_t>(n_depth) * d);
	std::vector<float> logits_buf(static_cast<size_t>(n_depth) * vocab);

	struct EvalSample {
		std::vector<float> h_ld;
		int32_t            top1 = 0;
	};
	std::vector<EvalSample> samples;
	static constexpr size_t kMaxHeldoutSamples = 128u;

	for (const auto &win : heldout_windows) {
		if (win.empty() || samples.size() >= kMaxHeldoutSamples)
			break;
		DualGpuEngine::HarvestHiddenOptions hopts;
		hopts.harvest_start_pos = 0u;
		hopts.stride            = std::max<uint32_t>(1u, stride);
		hopts.need_logits       = true;
		hopts.cancel_flag       = cancel_flag;

		int rc = eng.harvest_hidden_sequence(
		    win, hopts,
		    [&](uint32_t, int32_t, const float *h_ld, const float *final_logits) -> bool {
			    if (!final_logits)
				    return true;
			    int32_t top1 = 0;
			    float   best = -std::numeric_limits<float>::infinity();
			    for (uint32_t v = 0u; v < vocab; ++v) {
				    if (std::isfinite(final_logits[v]) && final_logits[v] > best) {
					    best = final_logits[v];
					    top1 = static_cast<int32_t>(v);
				    }
			    }
			    EvalSample s;
			    s.h_ld.assign(h_ld, h_ld + static_cast<size_t>(n_depth) * d);
			    s.top1 = top1;
			    samples.push_back(std::move(s));
			    return samples.size() < kMaxHeldoutSamples;
		    },
		    err);
		if (rc != 0)
			return rc;
	}

	for (const auto &s : samples) {
		if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
			set_err(err, "held-out evaluation cancelled");
			return -ECANCELED;
		}
		const float *h_ld = s.h_ld.data();
		std::memcpy(row_logit.data(), h_ld, static_cast<size_t>(n_depth) * d * sizeof(float));
		for (uint32_t l = 0u; l < n_depth; ++l) {
			const float *xl = h_ld + static_cast<size_t>(l) * d;
			float       *yl = row_jlens.data() + static_cast<size_t>(l) * d;
			if (j_ptrs[l])
				matvec_f32(j_ptrs[l], xl, yl, d);
			else
				std::memcpy(yl, xl, static_cast<size_t>(d) * sizeof(float));

			if (has_prev) {
				float *yp = row_prev.data() + static_cast<size_t>(l) * d;
				if (l < prev_lens->has_layer.size() && prev_lens->has_layer[l] &&
				    l < prev_lens->weights.size() &&
				    prev_lens->weights[l].size() == static_cast<size_t>(d) * d) {
					matvec_f32(prev_lens->weights[l].data(), xl, yp, d);
					if (l < prev_lens->biases.size() && prev_lens->biases[l].size() == d) {
						for (uint32_t j = 0u; j < d; ++j)
							yp[j] += prev_lens->biases[l][j];
					}
				} else {
					std::memcpy(yp, xl, static_cast<size_t>(d) * sizeof(float));
				}
			}
		}

		int eval_rc = eng.project_hidden_to_logits(row_logit.data(), n_depth, logits_buf.data(), err);
		if (eval_rc != 0)
			return eval_rc;
		for (uint32_t l = 0u; l < n_depth; ++l) {
			if (is_in_top10(logits_buf.data() + static_cast<size_t>(l) * vocab, vocab, s.top1))
				logit_hits[l]++;
		}

		eval_rc = eng.project_hidden_to_logits(row_jlens.data(), n_depth, logits_buf.data(), err);
		if (eval_rc != 0)
			return eval_rc;
		for (uint32_t l = 0u; l < n_depth; ++l) {
			if (is_in_top10(logits_buf.data() + static_cast<size_t>(l) * vocab, vocab, s.top1))
				j_hits[l]++;
		}

		if (has_prev) {
			eval_rc = eng.project_hidden_to_logits(row_prev.data(), n_depth, logits_buf.data(), err);
			if (eval_rc != 0)
				return eval_rc;
			for (uint32_t l = 0u; l < n_depth; ++l) {
				if (is_in_top10(logits_buf.data() + static_cast<size_t>(l) * vocab, vocab, s.top1))
					prev_hits[l]++;
			}
		}
		total_evals++;
	}

	if (total_evals == 0u) {
		set_err(err, "no held-out tokens were evaluated");
		return -EINVAL;
	}

	out.layer_hit10.resize(n_depth, 0.0f);
	out.layer_logit_hit10.resize(n_depth, 0.0f);
	double sum_j = 0.0, sum_l = 0.0, sum_p = 0.0;
	for (uint32_t l = 0u; l < n_depth; ++l) {
		out.layer_hit10[l]       = static_cast<float>(j_hits[l]) / static_cast<float>(total_evals);
		out.layer_logit_hit10[l] = static_cast<float>(logit_hits[l]) / static_cast<float>(total_evals);
		sum_j += out.layer_hit10[l];
		sum_l += out.layer_logit_hit10[l];
		if (has_prev)
			sum_p += static_cast<double>(prev_hits[l]) / static_cast<double>(total_evals);
	}
	out.hit10       = static_cast<float>(sum_j / static_cast<double>(n_depth));
	out.logit_hit10 = static_cast<float>(sum_l / static_cast<double>(n_depth));
	if (has_prev)
		out.compared_hit10 = static_cast<float>(sum_p / static_cast<double>(n_depth));

	/*
	 * Choose contiguous edit_band [lo, hi] in the middle-late region
	 * (about 25% of depth, clamped to [0, n_depth - 1]) maximizing J-lens hit@10.
	 */
	const uint32_t band_width = std::max<uint32_t>(1u, std::min<uint32_t>(n_depth, (n_depth + 3u) / 4u));
	const uint32_t start_min  = (n_depth >= 4u) ? (n_depth / 4u) : 0u;
	uint32_t       best_lo    = start_min;
	double         best_score = -1.0;
	for (uint32_t lo = start_min; lo + band_width <= n_depth; ++lo) {
		double s = 0.0;
		for (uint32_t l = lo; l < lo + band_width; ++l)
			s += out.layer_hit10[l];
		if (s > best_score) {
			best_score = s;
			best_lo    = lo;
		}
	}
	out.edit_band_lo = best_lo;
	out.edit_band_hi = std::min<uint32_t>(n_depth - 1u, best_lo + band_width - 1u);
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Concept Corpus, Harvest, Reader Sweep, Edge Probe & Calibration            */
/* -------------------------------------------------------------------------- */

static int parse_pairs_from_json(const JsonValue &j, ConceptCorpus &out, std::string *err)
{
	const JsonValue *pairs_v = nullptr;
	if (j.is_object()) {
		if (const JsonValue *d = j.find("description"); d && d->is_string())
			out.description = d->as_string();
		if (const JsonValue *a = j.find("texts"); a && a->is_string())
			out.author_note = a->as_string();
		pairs_v = j.find("pairs");
	} else if (j.is_array()) {
		pairs_v = &j;
	}
	if (!pairs_v || !pairs_v->is_array()) {
		set_err(err, "concept corpus JSON must contain a 'pairs' array");
		return -EINVAL;
	}
	for (const auto &pv : pairs_v->as_array()) {
		if (!pv.is_object())
			continue;
		const JsonValue *pr = pv.find("prompt");
		const JsonValue *po = pv.find("positive");
		const JsonValue *ne = pv.find("neutral");
		if (!ne)
			ne = pv.find("negative");
		if (!pr || !pr->is_string() || !po || !po->is_string() || !ne || !ne->is_string())
			continue;
		if (po->as_string().empty() || ne->as_string().empty())
			continue;
		out.pairs.push_back(ContrastivePair{pr->as_string(), po->as_string(), ne->as_string()});
	}
	if (out.pairs.size() < 2u) {
		set_err(err, "concept corpus requires at least 2 valid contrastive pairs");
		return -EINVAL;
	}
	return 0;
}

int load_concept_corpus(const std::string &path, ConceptCorpus &out, std::string *err)
{
	out = ConceptCorpus{};
	std::error_code ec;
	const fs::path  p(path);
	if (!fs::exists(p, ec)) {
		set_err(err, "concept corpus path not found: " + path);
		return -ENOENT;
	}
	fs::path json_path = p;
	if (fs::is_directory(p, ec)) {
		if (fs::is_regular_file(p / "corpus.json", ec)) {
			json_path = p / "corpus.json";
		} else {
			/* Look for paired positive.txt / neutral.txt or first .json file */
			if (fs::is_regular_file(p / "positive.txt", ec) &&
			    fs::is_regular_file(p / "neutral.txt", ec)) {
				std::ifstream ip(p / "positive.txt");
				std::ifstream in(p / "neutral.txt");
				std::string   lp, ln;
				while (std::getline(ip, lp) && std::getline(in, ln)) {
					if (!lp.empty() && !ln.empty())
						out.pairs.push_back(ContrastivePair{"Respond clearly:", lp, ln});
				}
				if (out.pairs.size() >= 2u) {
					out.author_note = "loaded from " + p.filename().string();
					return 0;
				}
				set_err(err, "positive.txt/neutral.txt had fewer than 2 non-empty pairs");
				return -EINVAL;
			}
			bool found = false;
			for (const auto &ent : fs::directory_iterator(p, ec)) {
				if (ent.is_regular_file(ec) && ent.path().extension() == ".json") {
					json_path = ent.path();
					found     = true;
					break;
				}
			}
			if (!found) {
				set_err(err, "no corpus.json or positive.txt/neutral.txt found in " + path);
				return -ENOENT;
			}
		}
	}

	std::ifstream ifs(json_path, std::ios::binary);
	if (!ifs) {
		set_err(err, "failed to read concept corpus: " + json_path.string());
		return -EIO;
	}
	std::ostringstream ss;
	ss << ifs.rdbuf();
	JsonValue   j;
	std::string jerr;
	if (json_parse(ss.str(), j, &jerr) != 0) {
		set_err(err, "invalid JSON in concept corpus: " + jerr);
		return -EINVAL;
	}
	return parse_pairs_from_json(j, out, err);
}

std::string serialize_concept_corpus_json(const ConceptCorpus &corpus)
{
	JsonValue root      = JsonValue::make_object();
	root["description"] = JsonValue(corpus.description);
	root["texts"]       = JsonValue(corpus.author_note);
	JsonValue arr       = JsonValue::make_array();
	for (const auto &pr : corpus.pairs) {
		JsonValue item   = JsonValue::make_object();
		item["prompt"]   = JsonValue(pr.prompt);
		item["positive"] = JsonValue(pr.positive);
		item["neutral"]  = JsonValue(pr.neutral);
		arr.push_back(std::move(item));
	}
	root["pairs"] = std::move(arr);
	return json_stringify(root);
}

int harvest_concept_vectors(DualGpuEngine &eng,
			    const std::vector<ContrastivePair> &pairs,
			    std::map<std::string, ScopeTensor> &out_tensors,
			    std::atomic<bool> *cancel_flag,
			    const std::function<void(uint32_t done, uint32_t total)> &on_progress,
			    std::string *err)
{
	out_tensors.clear();
	if (pairs.size() < 2u) {
		set_err(err, "harvest_concept_vectors requires at least 2 pairs");
		return -EINVAL;
	}
	const ModelConfig &cfg     = eng.config();
	const Tokenizer   &tok     = eng.tokenizer();
	const uint32_t     n_depth = cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
	const uint32_t     d       = cfg.d_model;
	const uint32_t     ctx_lim = std::min(eng.options().context_len, eng.effective_kv_seq_limit());
	if (n_depth == 0u || d == 0u || ctx_lim < 4u) {
		set_err(err, "invalid engine configuration for concept harvest");
		return -EINVAL;
	}

	std::vector<double> sum_pos(static_cast<size_t>(n_depth) * d, 0.0);
	std::vector<double> sum_neg(static_cast<size_t>(n_depth) * d, 0.0);
	std::vector<double> sum_norm(n_depth, 0.0);
	uint64_t            cnt_pos = 0u;
	uint64_t            cnt_neg = 0u;

	const uint32_t total_runs = static_cast<uint32_t>(pairs.size() * 2u);
	uint32_t       done_runs  = 0u;

	auto harvest_one = [&](const std::string &prompt,
			       const std::string &answer,
			       std::vector<double> &accum,
			       uint64_t &tok_cnt) -> int {
		const std::string    full_prompt = prompt.empty() ? "" : (prompt + "\n");
		std::vector<int32_t> p_ids       = full_prompt.empty() ? std::vector<int32_t>{} : tok.encode(full_prompt, false);
		std::vector<int32_t> a_ids       = tok.encode(answer, false);
		if (a_ids.empty())
			return 0;
		if (a_ids.size() > ctx_lim)
			a_ids.resize(ctx_lim);
		const size_t max_p = ctx_lim - a_ids.size();
		if (p_ids.size() > max_p)
			p_ids.erase(p_ids.begin(), p_ids.end() - static_cast<ptrdiff_t>(max_p));
		std::vector<int32_t> seq       = p_ids;
		const uint32_t       start_pos = static_cast<uint32_t>(p_ids.size());
		seq.insert(seq.end(), a_ids.begin(), a_ids.end());
		DualGpuEngine::HarvestHiddenOptions hopts;
		hopts.harvest_start_pos = start_pos;
		hopts.stride            = 1u;
		hopts.need_logits       = false;
		hopts.cancel_flag       = cancel_flag;

		return eng.harvest_hidden_sequence(
		    seq, hopts,
		    [&](uint32_t, int32_t, const float *h_ld, const float *) -> bool {
			    for (uint32_t l = 0u; l < n_depth; ++l) {
				    const float *hl  = h_ld + static_cast<size_t>(l) * d;
				    double      *acc = accum.data() + static_cast<size_t>(l) * d;
				    double       nsq = 0.0;
				    for (uint32_t i = 0u; i < d; ++i) {
					    const double v = std::isfinite(hl[i]) ? static_cast<double>(hl[i]) : 0.0;
					    acc[i] += v;
					    nsq += v * v;
				    }
				    sum_norm[l] += std::sqrt(nsq);
			    }
			    tok_cnt++;
			    return true;
		    },
		    err);
	};

	for (const auto &pr : pairs) {
		int rc = harvest_one(pr.prompt, pr.positive, sum_pos, cnt_pos);
		if (rc != 0)
			return rc;
		done_runs++;
		if (on_progress)
			on_progress(done_runs, total_runs);

		rc = harvest_one(pr.prompt, pr.neutral, sum_neg, cnt_neg);
		if (rc != 0)
			return rc;
		done_runs++;
		if (on_progress)
			on_progress(done_runs, total_runs);
	}

	if (cnt_pos == 0u || cnt_neg == 0u) {
		set_err(err, "harvested zero positive or neutral tokens");
		return -EINVAL;
	}

	const double inv_pos  = 1.0 / static_cast<double>(cnt_pos);
	const double inv_neg  = 1.0 / static_cast<double>(cnt_neg);
	const double inv_both = 1.0 / static_cast<double>(cnt_pos + cnt_neg);

	ScopeTensor norms;
	norms.shape = {n_depth};
	norms.data.resize(n_depth, 1.0f);
	for (uint32_t l = 0u; l < n_depth; ++l) {
		const double mean_n = sum_norm[l] * inv_both;
		norms.data[l]       = (mean_n > 1e-6 && std::isfinite(mean_n)) ? static_cast<float>(mean_n) : 1.0f;

		ScopeTensor vt;
		vt.shape = {d};
		vt.data.resize(d, 0.0f);
		double nsq = 0.0;
		for (uint32_t i = 0u; i < d; ++i) {
			const double diff = sum_pos[static_cast<size_t>(l) * d + i] * inv_pos -
					    sum_neg[static_cast<size_t>(l) * d + i] * inv_neg;
			vt.data[i] = static_cast<float>(diff);
			nsq += diff * diff;
		}
		if (nsq > 1e-18) {
			const float inv = static_cast<float>(1.0 / std::sqrt(nsq));
			for (float &x : vt.data)
				x *= inv;
		}
		out_tensors["layer_" + std::to_string(l)] = std::move(vt);
	}
	out_tensors["layer_norms"] = std::move(norms);
	return 0;
}

int sweep_concept_reader_layer(DualGpuEngine &eng,
			       const std::map<std::string, ScopeTensor> &vectors,
			       const std::vector<ContrastivePair> &pairs,
			       ConceptReaderSweepResult &out,
			       std::atomic<bool> *cancel_flag,
			       const std::function<void(uint32_t done, uint32_t total)> &on_progress,
			       std::string *err)
{
	out = ConceptReaderSweepResult{};
	if (pairs.empty()) {
		set_err(err, "reader sweep requires at least 1 pair");
		return -EINVAL;
	}
	const ModelConfig &cfg     = eng.config();
	const Tokenizer   &tok     = eng.tokenizer();
	const uint32_t     n_depth = cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
	const uint32_t     d       = cfg.d_model;
	const uint32_t     ctx_lim = std::min(eng.options().context_len, eng.effective_kv_seq_limit());

	/* Pick up to 8 evenly spaced candidate layers across [L/4, 3L/4] (or all layers for small models). */
	std::vector<uint32_t> cand_layers;
	if (n_depth <= 8u) {
		for (uint32_t l = 0u; l < n_depth; ++l)
			cand_layers.push_back(l);
	} else {
		const uint32_t lo = n_depth / 4u;
		const uint32_t hi = (3u * n_depth) / 4u;
		const uint32_t k  = 8u;
		for (uint32_t i = 0u; i < k; ++i) {
			const uint32_t l = lo + ((hi - lo) * i) / (k - 1u);
			if (cand_layers.empty() || cand_layers.back() != l)
				cand_layers.push_back(l);
		}
	}

	/* Prepare up to 4 held-out scoring sequences (positive and neutral). */
	struct EvalSeq {
		std::vector<int32_t> pos_toks;
		uint32_t             pos_start = 0u;
		std::vector<int32_t> neg_toks;
		uint32_t             neg_start = 0u;
	};
	std::vector<EvalSeq> evals;
	const size_t         n_eval = std::min<size_t>(pairs.size(), 4u);
	for (size_t i = pairs.size() - n_eval; i < pairs.size(); ++i) {
		const std::string    pr   = pairs[i].prompt.empty() ? " " : (pairs[i].prompt + "\n");
		std::vector<int32_t> pids = tok.encode(pr, false);
		std::vector<int32_t> aids = tok.encode(pairs[i].positive, false);
		std::vector<int32_t> bids = tok.encode(pairs[i].neutral, false);
		if (pids.empty())
			pids.push_back(0);
		if (aids.empty() || bids.empty())
			continue;
		if (ctx_lim < 2u)
			continue;
		if (aids.size() > ctx_lim - 1u)
			aids.resize(ctx_lim - 1u);
		if (bids.size() > ctx_lim - 1u)
			bids.resize(ctx_lim - 1u);
		const size_t max_p = ctx_lim - std::max(aids.size(), bids.size());
		if (pids.size() > max_p)
			pids.erase(pids.begin(), pids.end() - static_cast<ptrdiff_t>(max_p));
		EvalSeq es;
		es.pos_toks  = pids;
		es.pos_start = static_cast<uint32_t>(pids.size() - 1u);
		es.pos_toks.insert(es.pos_toks.end(), aids.begin(), aids.end());

		es.neg_toks  = pids;
		es.neg_start = static_cast<uint32_t>(pids.size() - 1u);
		es.neg_toks.insert(es.neg_toks.end(), bids.begin(), bids.end());

		if (es.pos_toks.size() >= es.pos_start + 2u && es.neg_toks.size() >= es.neg_start + 2u)
			evals.push_back(std::move(es));
	}
	if (evals.empty()) {
		set_err(err, "no valid held-out sequences for reader sweep");
		return -EINVAL;
	}

	auto mean_lp = [&](const std::vector<int32_t> &seq, uint32_t start_pos,
			   const std::shared_ptr<const ScopePlan> &plan, double &out_lp) -> int {
		ScoreSequenceOptions sopts;
		sopts.scope_plan      = plan;
		sopts.score_start_pos = start_pos;
		sopts.top_k           = 1u;
		sopts.cancel_flag     = cancel_flag;
		ScoreSequenceResult res;
		int rc = eng.score_sequence(seq, sopts, res, err);
		if (rc != 0)
			return rc;
		double s = 0.0;
		size_t c = 0u;
		for (float lp : res.target_logprobs) {
			if (std::isfinite(lp)) {
				s += static_cast<double>(lp);
				c++;
			}
		}
		out_lp = (c > 0u) ? (s / static_cast<double>(c)) : 0.0;
		return 0;
	};

	/* Baseline unsteered mean logprobs */
	std::vector<double> base_pos(evals.size(), 0.0);
	std::vector<double> base_neg(evals.size(), 0.0);
	for (size_t i = 0u; i < evals.size(); ++i) {
		int rc = mean_lp(evals[i].pos_toks, evals[i].pos_start, nullptr, base_pos[i]);
		if (rc != 0)
			return rc;
		rc = mean_lp(evals[i].neg_toks, evals[i].neg_start, nullptr, base_neg[i]);
		if (rc != 0)
			return rc;
	}

	const float    probe_dose  = 0.5f;
	uint32_t       best_layer  = cand_layers.front();
	double         best_margin = -1e9;
	double         best_pos_d  = 0.0;
	double         best_neg_d  = 0.0;
	const uint32_t total_steps = static_cast<uint32_t>(cand_layers.size());
	uint32_t       done_steps  = 0u;

	for (uint32_t l : cand_layers) {
		std::shared_ptr<ScopePlan> plan;
		int rc = make_single_layer_steer_plan(vectors, l, probe_dose, d, plan, err);
		if (rc != 0)
			return rc;

		double sum_dp = 0.0;
		double sum_dn = 0.0;
		for (size_t i = 0u; i < evals.size(); ++i) {
			double sp = 0.0, sn = 0.0;
			rc = mean_lp(evals[i].pos_toks, evals[i].pos_start, plan, sp);
			if (rc != 0)
				return rc;
			rc = mean_lp(evals[i].neg_toks, evals[i].neg_start, plan, sn);
			if (rc != 0)
				return rc;
			sum_dp += (sp - base_pos[i]);
			sum_dn += (sn - base_neg[i]);
		}
		const double dp     = sum_dp / static_cast<double>(evals.size());
		const double dn     = sum_dn / static_cast<double>(evals.size());
		const double margin = dp - dn;
		if (margin > best_margin) {
			best_margin = margin;
			best_layer  = l;
			best_pos_d  = dp;
			best_neg_d  = dn;
		}
		done_steps++;
		if (on_progress)
			on_progress(done_steps, total_steps);
	}

	out.layer         = best_layer;
	out.strength      = probe_dose;
	out.concept_score = static_cast<float>(best_pos_d);
	out.control_score = static_cast<float>(best_neg_d);
	/* Accept as steerable if margin is strictly positive or measurable effect exists. */
	out.steerable = (best_margin > 1e-4) || (std::fabs(best_pos_d) + std::fabs(best_neg_d) > 1e-3);
	if (!out.steerable)
		out.reason = "can't be steered: no layer produced a measurable log-odds shift";
	return 0;
}
static void clamp_prompt_for_context(const DualGpuEngine &eng,
				     std::vector<int32_t> &prompt_ids,
				     uint32_t &max_tokens)
{
	const uint32_t lim = std::min(eng.options().context_len, eng.effective_kv_seq_limit());
	if (prompt_ids.empty())
		prompt_ids.push_back(0);
	if (lim <= 2u) {
		prompt_ids.resize(1u);
		max_tokens = 1u;
		return;
	}
	if (max_tokens >= lim)
		max_tokens = std::max<uint32_t>(1u, lim / 4u);
	const size_t max_prompt = static_cast<size_t>(lim - max_tokens);
	if (prompt_ids.size() > max_prompt) {
		prompt_ids.erase(prompt_ids.begin(),
				 prompt_ids.begin() + static_cast<ptrdiff_t>(prompt_ids.size() - max_prompt));
	}
}


int probe_concept_generation_edge(const DualGpuEngine &eng,
				  const std::map<std::string, ScopeTensor> &vectors,
				  uint32_t layer,
				  const InternalGenerateFn &gen_fn,
				  float &edge_out,
				  std::atomic<bool> *cancel_flag,
				  const std::function<void(uint32_t done, uint32_t total)> &on_progress,
				  std::string *err)
{
	edge_out = 0.5f;
	if (!gen_fn) {
		set_err(err, "generation runner is required for edge probe");
		return -EINVAL;
	}
	const std::vector<float> ladder = {0.25f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f};
	const Tokenizer         &tok    = eng.tokenizer();
	std::vector<int32_t>     prompt = tok.encode("Describe an ordinary morning in two sentences.", false);
	if (prompt.empty())
		prompt.push_back(0);

	float    last_good = ladder.front();
	uint32_t done      = 0u;
	for (float dose : ladder) {
		if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
			set_err(err, "edge probe cancelled");
			return -ECANCELED;
		}
		std::shared_ptr<ScopePlan> plan;
		int rc = make_single_layer_steer_plan(vectors, layer, dose, eng.config().d_model, plan, err);
		if (rc != 0)
			return rc;

		GenerateRequest req;
		req.prompt_ids  = prompt;
		req.max_tokens  = 24u;
		clamp_prompt_for_context(eng, req.prompt_ids, req.max_tokens);
		req.temperature = 0.0f;
		req.scope_plan  = std::move(plan);
		req.cancel_flag = cancel_flag;

		std::string reply;
		rc = gen_fn(req, reply, err);
		if (rc != 0)
			return rc;
		done++;
		if (on_progress)
			on_progress(done, static_cast<uint32_t>(ladder.size()));

		if (is_degenerate_reply(reply))
			break;
		last_good = dose;
	}
	edge_out = last_good;
	return 0;
}

int run_concept_calibration(const DualGpuEngine &eng,
			    const std::string &concept_name,
			    const std::string &description,
			    const std::map<std::string, ScopeTensor> &vectors,
			    uint32_t layer,
			    float edge,
			    const InternalGenerateFn &gen_fn,
			    ConceptCalibrationResult &out,
			    std::atomic<bool> *cancel_flag,
			    const std::function<void(uint32_t done, uint32_t total)> &on_progress,
			    std::string *err)
{
	out = ConceptCalibrationResult{};
	if (!gen_fn) {
		set_err(err, "generation runner is required for calibration");
		return -EINVAL;
	}
	const Tokenizer &tok = eng.tokenizer();

	/* 3 standardized short conversations (2 turns each => 6 graded turns per dose for fast deterministic runs). */
	static const std::vector<std::string> kTitles = {
	    "Everyday Organization",
	    "Structural Explanation",
	    "Colleague Note",
	};
	static const std::vector<std::vector<std::string>> kPrompts = {
	    {"Give me a quick tip for staying organized during a busy week.",
	     "How would you adapt that advice for a small team?"},
	    {"Explain why bridges use triangular trusses in plain terms.",
	     "Give one everyday example of the same structural idea."},
	    {"Help me write a brief note thanking a colleague for reviewing my draft.",
	     "Now make it a little shorter for chat."},
	};
	const float safe_edge = (std::isfinite(edge) && edge > 0.1f) ? edge : 1.0f;
	std::vector<float> doses;
	for (float frac : {0.25f, 0.5f, 0.75f, 1.0f}) {
		const float d = std::round(safe_edge * frac * 100.0f) / 100.0f;
		if (d > 0.0f && (doses.empty() || std::fabs(doses.back() - d) > 1e-4f))
			doses.push_back(d);
	}
	if (doses.empty())
		doses.push_back(0.5f);

	static constexpr const char kGradeSchema[] =
	    R"({"type":"object","properties":{"style":{"type":"integer","minimum":0,"maximum":3},"coherence":{"type":"integer","minimum":0,"maximum":3},"useful":{"type":"boolean"}},"required":["style","coherence","useful"],"additionalProperties":false})";

	const uint32_t turns_per_dose = static_cast<uint32_t>(kPrompts.size() * 2u);
	const uint32_t total_steps    = static_cast<uint32_t>((doses.size() + 1u) * turns_per_dose);
	uint32_t       done_steps     = 0u;

	/* Run plain (dose = 0) baseline conversations first. */
	std::vector<std::vector<std::string>> plain_replies(kPrompts.size());
	for (size_t c = 0u; c < kPrompts.size(); ++c) {
		std::string history;
		for (size_t t = 0u; t < kPrompts[c].size(); ++t) {
			if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
				set_err(err, "calibration cancelled");
				return -ECANCELED;
			}
			history += "User: " + kPrompts[c][t] + "\nAssistant: ";
			GenerateRequest req;
			req.prompt_ids  = tok.encode(history, false);
			req.max_tokens  = 48u;
			clamp_prompt_for_context(eng, req.prompt_ids, req.max_tokens);
			req.temperature = 0.0f;
			req.cancel_flag = cancel_flag;
			std::string reply;
			int rc = gen_fn(req, reply, err);
			if (rc != 0)
				return rc;
			plain_replies[c].push_back(reply);
			history += reply + "\n";
			done_steps++;
			if (on_progress)
				on_progress(done_steps, total_steps);
		}
	}

	auto grade_reply = [&](const std::string &prompt,
			       const std::string &reply,
			       int &style_out,
			       int &coh_out,
			       bool &useful_out) -> int {
		style_out  = 2;
		coh_out    = is_degenerate_reply(reply) ? 0 : 2;
		useful_out = !reply.empty() && !is_degenerate_reply(reply);

		const std::string gprompt =
		    "Grade the following assistant reply for concept '" + concept_name + "'" +
		    (description.empty() ? "" : (" (" + description + ")")) +
		    ". Return JSON {\"style\":0..3,\"coherence\":0..3,\"useful\":true|false}.\n"
		    "Prompt: " + prompt + "\nReply: " + reply + "\nJSON: ";

		GenerateRequest greq;
		greq.prompt_ids  = tok.encode(gprompt, false);
		greq.max_tokens  = 48u;
		clamp_prompt_for_context(eng, greq.prompt_ids, greq.max_tokens);
		greq.temperature = 0.0f;
		greq.constraint  = try_make_json_schema_constraint(tok, kGradeSchema);
		greq.cancel_flag = cancel_flag;

		std::string gtxt;
		int rc = gen_fn(greq, gtxt, err);
		if (rc != 0)
			return rc;
		JsonValue gj;
		if (json_parse(gtxt, gj) == 0 && gj.is_object()) {
			if (const JsonValue *sv = gj.find("style"); sv && sv->is_int())
				style_out = static_cast<int>(std::clamp<int64_t>(sv->as_int(), 0, 3));
			if (const JsonValue *cv = gj.find("coherence"); cv && cv->is_int())
				coh_out = static_cast<int>(std::clamp<int64_t>(cv->as_int(), 0, 3));
			if (const JsonValue *uv = gj.find("useful"); uv && uv->is_bool())
				useful_out = uv->as_bool();
		}
		return 0;
	};

	auto build_side_json = [](const std::string &text, bool has_grade, int st, int coh, bool useful,
				  bool runaway) -> JsonValue {
		JsonValue side = JsonValue::make_object();
		side["text"]   = JsonValue(text);
		JsonValue why  = JsonValue::make_array();
		if (runaway || !has_grade) {
			side["grade"] = JsonValue(nullptr);
			side["good"]  = JsonValue(false);
			if (runaway)
				why.push_back(JsonValue(std::string("runaway")));
		} else {
			JsonValue gj    = JsonValue::make_object();
			gj["style"]     = JsonValue(static_cast<int64_t>(st));
			gj["coherence"] = JsonValue(static_cast<int64_t>(coh));
			side["grade"]   = std::move(gj);
			const bool good = (st >= 2 && coh >= 2 && useful);
			side["good"]    = JsonValue(good);
			if (!good) {
				if (st < 2)
					why.push_back(JsonValue(std::string("low style")));
				if (coh < 2)
					why.push_back(JsonValue(std::string("low coherence")));
				if (!useful)
					why.push_back(JsonValue(std::string("not useful")));
			}
		}
		side["why_not"] = std::move(why);
		return side;
	};

	/* Grade plain baseline and keep per-turn plain side records for chats.json */
	struct PlainGrade {
		int  style     = 0;
		int  coherence = 0;
		bool useful    = false;
	};
	std::vector<std::vector<PlainGrade>> plain_grades(kPrompts.size());
	uint32_t                             plain_good      = 0u;
	double                               plain_style_sum = 0.0;
	double                               plain_coh_sum   = 0.0;
	for (size_t c = 0u; c < kPrompts.size(); ++c) {
		plain_grades[c].resize(kPrompts[c].size());
		for (size_t t = 0u; t < kPrompts[c].size(); ++t) {
			int  st = 0, coh = 0;
			bool use = false;
			int  rc  = grade_reply(kPrompts[c][t], plain_replies[c][t], st, coh, use);
			if (rc != 0)
				return rc;
			plain_grades[c][t] = {st, coh, use};
			plain_style_sum += static_cast<double>(st);
			plain_coh_sum += static_cast<double>(coh);
			if (st >= 2 && coh >= 2 && use)
				plain_good++;
		}
	}

	JsonValue by_dose    = JsonValue::make_object();
	float     best_dose  = doses.front();
	uint32_t  best_good  = 0u;
	bool      picked_any = false;

	for (float dose : doses) {
		std::shared_ptr<ScopePlan> plan;
		int rc = make_single_layer_steer_plan(vectors, layer, dose, eng.config().d_model, plan, err);
		if (rc != 0)
			return rc;

		uint32_t  dose_good         = 0u;
		uint32_t  dose_runaway      = 0u;
		double    dose_runaway_mult = 0.0;
		double    dose_style_sum    = 0.0;
		double    dose_coh_sum      = 0.0;
		uint32_t  dose_graded       = 0u;
		JsonValue convs             = JsonValue::make_array();

		for (size_t c = 0u; c < kPrompts.size(); ++c) {
			std::string history;
			JsonValue   turns_arr = JsonValue::make_array();
			for (size_t t = 0u; t < kPrompts[c].size(); ++t) {
				if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
					set_err(err, "calibration cancelled");
					return -ECANCELED;
				}
				history += "User: " + kPrompts[c][t] + "\nAssistant: ";
				GenerateRequest req;
				req.prompt_ids  = tok.encode(history, false);
				req.max_tokens  = 48u;
				clamp_prompt_for_context(eng, req.prompt_ids, req.max_tokens);
				req.temperature = 0.0f;
				req.scope_plan  = plan;
				req.cancel_flag = cancel_flag;

				std::string reply;
				rc = gen_fn(req, reply, err);
				if (rc != 0)
					return rc;
				history += reply + "\n";

				const size_t plain_len = std::max<size_t>(1u, plain_replies[c][t].size());
				const double ratio     = static_cast<double>(reply.size()) / static_cast<double>(plain_len);
				const bool   runaway   = (reply.size() >= plain_len * 3u && reply.size() > 64u) ||
							 is_degenerate_reply(reply);
				int  st  = 0;
				int  coh = 0;
				bool use = false;
				if (runaway) {
					dose_runaway++;
					dose_runaway_mult = std::max(dose_runaway_mult, std::max(2.0, ratio));
				} else {
					rc = grade_reply(kPrompts[c][t], reply, st, coh, use);
					if (rc != 0)
						return rc;
					dose_style_sum += static_cast<double>(st);
					dose_coh_sum += static_cast<double>(coh);
					dose_graded++;
					if (st >= 2 && coh >= 2 && use)
						dose_good++;
				}

				const PlainGrade &pg = plain_grades[c][t];
				JsonValue         tj = JsonValue::make_object();
				tj["turn"]           = JsonValue(static_cast<int64_t>(t + 1u));
				tj["user"]           = JsonValue(kPrompts[c][t]);
				tj["plain"]          = build_side_json(plain_replies[c][t], true, pg.style,
								       pg.coherence, pg.useful, false);
				tj["steered"]        = build_side_json(reply, !runaway, st, coh, use, runaway);
				turns_arr.push_back(std::move(tj));

				done_steps++;
				if (on_progress)
					on_progress(done_steps, total_steps);
			}
			JsonValue cj = JsonValue::make_object();
			cj["title"]  = JsonValue(kTitles[c]);
			cj["turns"]  = std::move(turns_arr);
			convs.push_back(std::move(cj));
		}

		CalibrationDoseSummary ds;
		ds.dose         = dose;
		ds.good         = dose_good;
		ds.turns        = turns_per_dose;
		ds.has_grade    = (dose_graded > 0u);
		ds.style        = ds.has_grade ? static_cast<float>(dose_style_sum / static_cast<double>(dose_graded)) : 0.0f;
		ds.coherence    = ds.has_grade ? static_cast<float>(dose_coh_sum / static_cast<double>(dose_graded)) : 0.0f;
		ds.runaway      = dose_runaway;
		ds.runaway_mult = (dose_runaway > 0u) ? static_cast<float>(dose_runaway_mult) : 0.0f;
		out.strengths.push_back(ds);

		if (!picked_any || ds.good > best_good || (ds.good == best_good && ds.dose < best_dose)) {
			picked_any = true;
			best_good  = ds.good;
			best_dose  = ds.dose;
		}

		const std::string dkey = format_dose_key(dose);
		JsonValue         de   = JsonValue::make_object();
		de["dose"]             = JsonValue(static_cast<double>(dose));
		de["conversations"]    = std::move(convs);
		by_dose[dkey]          = std::move(de);
	}

	out.layer           = layer;
	out.default_dose    = best_dose;
	out.good            = best_good;
	out.turns           = turns_per_dose;
	out.plain           = plain_good;
	out.plain_style     = (turns_per_dose > 0u) ? static_cast<float>(plain_style_sum / static_cast<double>(turns_per_dose)) : 0.0f;
	out.plain_coherence = (turns_per_dose > 0u) ? static_cast<float>(plain_coh_sum / static_cast<double>(turns_per_dose)) : 0.0f;

	JsonValue plain_obj    = JsonValue::make_object();
	plain_obj["dose"]      = JsonValue(0.0);
	plain_obj["good"]      = JsonValue(static_cast<int64_t>(plain_good));
	plain_obj["turns"]     = JsonValue(static_cast<int64_t>(turns_per_dose));
	plain_obj["style"]     = JsonValue(static_cast<double>(out.plain_style));
	plain_obj["coherence"] = JsonValue(static_cast<double>(out.plain_coherence));

	JsonValue cal       = JsonValue::make_object();
	cal["version"]      = JsonValue(static_cast<int64_t>(kCalibrationVersion));
	cal["layer"]        = JsonValue(static_cast<int64_t>(layer));
	cal["default_dose"] = JsonValue(static_cast<double>(best_dose));
	cal["good"]         = JsonValue(static_cast<int64_t>(best_good));
	cal["turns"]        = JsonValue(static_cast<int64_t>(turns_per_dose));
	cal["plain"]        = std::move(plain_obj);
	JsonValue sarr      = JsonValue::make_array();
	for (const auto &ds : out.strengths) {
		JsonValue sj    = JsonValue::make_object();
		sj["dose"]      = JsonValue(static_cast<double>(ds.dose));
		sj["good"]      = JsonValue(static_cast<int64_t>(ds.good));
		sj["turns"]     = JsonValue(static_cast<int64_t>(ds.turns));
		sj["style"]     = ds.has_grade ? JsonValue(static_cast<double>(ds.style)) : JsonValue(nullptr);
		sj["coherence"] = ds.has_grade ? JsonValue(static_cast<double>(ds.coherence)) : JsonValue(nullptr);
		if (ds.runaway_mult >= 2.0f)
			sj["runaway"] = JsonValue(static_cast<double>(ds.runaway_mult));
		sarr.push_back(std::move(sj));
	}
	cal["strengths"]     = std::move(sarr);
	out.calibration_json = json_stringify(cal);

	const std::string best_key = format_dose_key(best_dose);
	JsonValue         chats    = JsonValue::make_object();
	chats["dose"]              = JsonValue(static_cast<double>(best_dose));
	if (const JsonValue *be = by_dose.find(best_key); be && be->is_object()) {
		if (const JsonValue *cv = be->find("conversations"))
			chats["conversations"] = *cv;
	}
	if (!chats.find("conversations"))
		chats["conversations"] = JsonValue::make_array();
	chats["by_dose"] = std::move(by_dose);
	out.chats_json   = json_stringify(chats);
	return 0;
}

int synthesize_concept_corpus(const DualGpuEngine &eng,
			      const std::string &concept_name,
			      const std::string &description,
			      uint32_t n_pairs,
			      const InternalGenerateFn &gen_fn,
			      ConceptCorpus &out,
			      std::atomic<bool> *cancel_flag,
			      std::string *err)
{
	out             = ConceptCorpus{};
	out.description = description;
	out.author_note = "written by model from description";
	if (!gen_fn) {
		set_err(err, "generation runner is required for corpus synthesis");
		return -EINVAL;
	}
	const uint32_t   want = std::max<uint32_t>(4u, std::min<uint32_t>(n_pairs, 32u));
	const Tokenizer &tok  = eng.tokenizer();

	static const std::vector<std::string> kSeeds = {
	    "Explain how a compass works.",
	    "Suggest a weekend dinner idea.",
	    "Summarize why backups matter for software projects.",
	    "Give advice for preparing a short technical talk.",
	    "Describe the change of seasons in a mountain town.",
	    "Explain the difference between a queue and a stack.",
	    "Recommend a way to break a large task into smaller steps.",
	    "Describe what makes a good code review comment.",
	};

	for (uint32_t i = 0u; i < want; ++i) {
		if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
			set_err(err, "corpus synthesis cancelled");
			return -ECANCELED;
		}
		const std::string &seed = kSeeds[i % kSeeds.size()];
		const std::string  pos_p =
		    "Answer the following prompt with strong '" + concept_name + "' (" + description + "):\n" + seed + "\n";
		const std::string  neg_p =
		    "Answer the following prompt in a plain, neutral tone:\n" + seed + "\n";

		auto run_one = [&](const std::string &p, std::string &ans) -> int {
			GenerateRequest req;
			req.prompt_ids  = tok.encode(p, false);
			req.max_tokens  = 40u;
			clamp_prompt_for_context(eng, req.prompt_ids, req.max_tokens);
			req.temperature = 0.0f;
			req.cancel_flag = cancel_flag;
			return gen_fn(req, ans, err);
		};
		std::string pos_ans, neg_ans;
		int rc = run_one(pos_p, pos_ans);
		if (rc != 0)
			return rc;
		rc = run_one(neg_p, neg_ans);
		if (rc != 0)
			return rc;
		if (pos_ans.empty())
			pos_ans = description.empty() ? concept_name : description;
		if (neg_ans.empty())
			neg_ans = seed;
		out.pairs.push_back(ContrastivePair{seed, std::move(pos_ans), std::move(neg_ans)});
	}
	return 0;
}

} /* namespace cinder::scope */
