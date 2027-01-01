/*
 * Cinder Scope: scope/fit/scope_fit_jlens.cpp
 *
 * Constant-memory FP64 Gram accumulator, Cholesky ridge J-lens solver, binary
 * checkpointing, and held-out hit@10 evaluation.
 */
#include "scope/fit/internal/scope_fit_internal.h"

#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>

namespace cinder::scope
{

namespace
{

namespace fs = std::filesystem;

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
				s -= a_col[static_cast<size_t>(k) * d + i] *
				     a_col[static_cast<size_t>(k) * d + j];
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

int JlensGramAccumulator::init(uint32_t n_layers, uint32_t d_model, uint64_t corpus_hash)
{
	if (n_layers == 0u || d_model == 0u)
		return -EINVAL;
	const uint64_t mat_elems = static_cast<uint64_t>(d_model) * static_cast<uint64_t>(d_model);
	if (mat_elems > (1ull << 30) / std::max<uint64_t>(1u, n_layers))
		return -ENOMEM;
	n_layers_ = n_layers;
	d_model_ = d_model;
	corpus_hash_ = corpus_hash;
	total_tokens_ = 0u;
	gram_.assign(static_cast<size_t>(n_layers) * static_cast<size_t>(mat_elems), 0.0);
	cross_.assign(static_cast<size_t>(n_layers) * static_cast<size_t>(mat_elems), 0.0);
	return 0;
}

int JlensGramAccumulator::add_batch(const float *layer_hidden_t_l_d, const float *target_y_t_d,
                                    uint32_t n_tokens, std::string *err)
{
	if (!initialized()) {
		fit_detail::set_err(err, "JlensGramAccumulator not initialized");
		return -EINVAL;
	}
	if (!layer_hidden_t_l_d || !target_y_t_d || n_tokens == 0u) {
		fit_detail::set_err(err, "invalid batch arguments");
		return -EINVAL;
	}

	const size_t d = d_model_;
	const size_t L = n_layers_;
	const size_t mat = d * d;
	std::vector<double> x_buf(static_cast<size_t>(n_tokens) * d);
	std::vector<double> y_buf(static_cast<size_t>(n_tokens) * d);

	for (size_t i = 0u; i < static_cast<size_t>(n_tokens) * d; ++i)
		y_buf[i] =
			std::isfinite(target_y_t_d[i]) ? static_cast<double>(target_y_t_d[i]) : 0.0;

	for (size_t l = 0u; l < L; ++l) {
		for (size_t t = 0u; t < n_tokens; ++t) {
			const float *src = layer_hidden_t_l_d + (t * L + l) * d;
			double *dst = x_buf.data() + t * d;
			for (size_t j = 0u; j < d; ++j)
				dst[j] = std::isfinite(src[j]) ? static_cast<double>(src[j]) : 0.0;
		}
		double *G = gram_.data() + l * mat;
		double *C = cross_.data() + l * mat;
#ifdef __APPLE__
		cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, static_cast<int>(d),
		            static_cast<int>(n_tokens), 1.0, x_buf.data(), static_cast<int>(d), 1.0,
		            G, static_cast<int>(d));
		cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, static_cast<int>(d),
		            static_cast<int>(d), static_cast<int>(n_tokens), 1.0, x_buf.data(),
		            static_cast<int>(d), y_buf.data(), static_cast<int>(d), 1.0, C,
		            static_cast<int>(d));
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
		fit_detail::set_err(err, "cannot solve ridge on empty Gram accumulator");
		return -EINVAL;
	}
	const size_t d = d_model_;
	const size_t mat = d * d;
	std::vector<double> a_mat(mat);
	std::vector<double> b_col(mat);
	const double lam0 = (base_lambda > 0.0 && std::isfinite(base_lambda)) ? base_lambda : 1e-2;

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
			const double lam =
				lam0 * avg_diag * std::pow(10.0, static_cast<double>(attempt));
			/* Symmetrize G into a_mat and add lam * I. */
			for (size_t i = 0u; i < d; ++i) {
				a_mat[i * d + i] = G[i * d + i] + lam;
				for (size_t j = i + 1u; j < d; ++j) {
					const double v = G[i * d + j];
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
			char uplo = 'U';
			__LAPACK_int n = static_cast<__LAPACK_int>(d);
			__LAPACK_int nrhs = n;
			__LAPACK_int lda = n;
			__LAPACK_int ldb = n;
			__LAPACK_int info = 0;
			dpotrf_(&uplo, &n, a_mat.data(), &lda, &info);
			if (info == 0) {
				dpotrs_(&uplo, &n, &nrhs, a_mat.data(), &lda, b_col.data(), &ldb,
				        &info);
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
			fit_detail::set_err(err, "Cholesky ridge solve failed at layer " +
			                                 std::to_string(l));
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
	char magic[4];
	uint32_t version;
	uint32_t n_layers;
	uint32_t d_model;
	uint32_t windows_done;
	uint32_t reserved;
	uint64_t corpus_hash;
	uint64_t total_tokens;
	uint64_t payload_fnv1a;
};

int JlensGramAccumulator::save_checkpoint(const std::string &path, uint32_t windows_done,
                                          std::string *err) const
{
	if (!initialized() || path.empty()) {
		fit_detail::set_err(err, "invalid Gram checkpoint save arguments");
		return -EINVAL;
	}
	uint64_t csum = fit_detail::fnv1a_bytes(gram_.data(), gram_.size() * sizeof(double));
	csum = fit_detail::fnv1a_bytes(cross_.data(), cross_.size() * sizeof(double), csum);

	GramCheckpointHeader hdr{};
	std::memcpy(hdr.magic, "CJSG", 4u);
	hdr.version = 1u;
	hdr.n_layers = n_layers_;
	hdr.d_model = d_model_;
	hdr.windows_done = windows_done;
	hdr.reserved = 0u;
	hdr.corpus_hash = corpus_hash_;
	hdr.total_tokens = total_tokens_;
	hdr.payload_fnv1a = csum;

	const std::string tmp = path + ".tmp";
	{
		std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
		if (!ofs) {
			fit_detail::set_err(err, "failed to open checkpoint for write: " + tmp);
			return -EIO;
		}
		ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
		ofs.write(reinterpret_cast<const char *>(gram_.data()),
		          static_cast<std::streamsize>(gram_.size() * sizeof(double)));
		ofs.write(reinterpret_cast<const char *>(cross_.data()),
		          static_cast<std::streamsize>(cross_.size() * sizeof(double)));
		if (!ofs.good()) {
			fit_detail::set_err(err, "failed to write Gram checkpoint");
			return -EIO;
		}
	}
	std::error_code ec;
	fs::rename(tmp, path, ec);
	if (ec) {
		(void)fs::remove(tmp, ec);
		fit_detail::set_err(err, "failed to commit Gram checkpoint");
		return -EIO;
	}
	return 0;
}

int JlensGramAccumulator::load_checkpoint(const std::string &path, uint32_t expected_n_layers,
                                          uint32_t expected_d_model, uint64_t expected_corpus_hash,
                                          uint32_t &windows_done_out, std::string *err)
{
	windows_done_out = 0u;
	std::ifstream ifs(path, std::ios::binary);
	if (!ifs) {
		fit_detail::set_err(err, "checkpoint not found: " + path);
		return -ENOENT;
	}
	GramCheckpointHeader hdr{};
	if (!ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr))) {
		fit_detail::set_err(err, "truncated Gram checkpoint header");
		return -EINVAL;
	}
	if (std::memcmp(hdr.magic, "CJSG", 4u) != 0 || hdr.version != 1u) {
		fit_detail::set_err(err, "invalid Gram checkpoint magic/version");
		return -EINVAL;
	}
	if (hdr.n_layers != expected_n_layers || hdr.d_model != expected_d_model ||
	    hdr.corpus_hash != expected_corpus_hash) {
		fit_detail::set_err(err, "Gram checkpoint shape or corpus mismatch");
		return -EINVAL;
	}
	int rc = init(hdr.n_layers, hdr.d_model, hdr.corpus_hash);
	if (rc != 0)
		return rc;
	if (!ifs.read(reinterpret_cast<char *>(gram_.data()),
	              static_cast<std::streamsize>(gram_.size() * sizeof(double))) ||
	    !ifs.read(reinterpret_cast<char *>(cross_.data()),
	              static_cast<std::streamsize>(cross_.size() * sizeof(double)))) {
		fit_detail::set_err(err, "truncated Gram checkpoint payload");
		return -EINVAL;
	}
	uint64_t csum = fit_detail::fnv1a_bytes(gram_.data(), gram_.size() * sizeof(double));
	csum = fit_detail::fnv1a_bytes(cross_.data(), cross_.size() * sizeof(double), csum);
	if (csum != hdr.payload_fnv1a) {
		fit_detail::set_err(err, "corrupt Gram checkpoint checksum");
		return -EINVAL;
	}
	total_tokens_ = hdr.total_tokens;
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
	cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(d), static_cast<int>(d), 1.0f, M,
	            static_cast<int>(d), x, 1, 0.0f, y, 1);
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
                         const LoadedJlens *prev_lens, uint32_t stride, JlensEvalMetrics &out,
                         std::atomic<bool> *cancel_flag, std::string *err)
{
	out = JlensEvalMetrics{};
	const ModelConfig &cfg = eng.config();
	const uint32_t n_depth =
		cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
	const uint32_t d = cfg.d_model;
	const uint32_t vocab = cfg.vocab_size;
	if (n_depth == 0u || d == 0u || vocab == 0u || heldout_windows.empty()) {
		fit_detail::set_err(err, "invalid inputs to evaluate_jlens_hit10");
		return -EINVAL;
	}

	std::vector<const float *> j_ptrs(n_depth, nullptr);
	for (uint32_t l = 0u; l < n_depth; ++l) {
		auto it = jlens_tensors.find("J_" + std::to_string(l));
		if (it != jlens_tensors.end() &&
		    it->second.data.size() == static_cast<size_t>(d) * d)
			j_ptrs[l] = it->second.data.data();
	}

	const bool has_prev = (prev_lens != nullptr && prev_lens->loaded() &&
	                       prev_lens->n_layers == n_depth && prev_lens->d_model == d);
	out.has_compared = has_prev;
	if (has_prev)
		out.compared_lens = prev_lens->name;

	std::vector<uint64_t> j_hits(n_depth, 0u);
	std::vector<uint64_t> logit_hits(n_depth, 0u);
	std::vector<uint64_t> prev_hits(n_depth, 0u);
	uint64_t total_evals = 0u;

	std::vector<float> row_logit(static_cast<size_t>(n_depth) * d);
	std::vector<float> row_jlens(static_cast<size_t>(n_depth) * d);
	std::vector<float> row_prev(static_cast<size_t>(n_depth) * d);
	std::vector<float> logits_buf(static_cast<size_t>(n_depth) * vocab);

	struct EvalSample {
		std::vector<float> h_ld;
		int32_t top1 = 0;
	};
	std::vector<EvalSample> samples;
	static constexpr size_t kMaxHeldoutSamples = 128u;

	for (const auto &win : heldout_windows) {
		if (win.empty() || samples.size() >= kMaxHeldoutSamples)
			break;
		DualGpuEngine::HarvestHiddenOptions hopts;
		hopts.harvest_start_pos = 0u;
		hopts.stride = std::max<uint32_t>(1u, stride);
		hopts.need_logits = true;
		hopts.cancel_flag = cancel_flag;

		int rc = eng.harvest_hidden_sequence(
			win, hopts,
			[&](uint32_t, int32_t, const float *h_ld,
		            const float *final_logits) -> bool {
				if (!final_logits)
					return true;
				int32_t top1 = 0;
				float best = -std::numeric_limits<float>::infinity();
				for (uint32_t v = 0u; v < vocab; ++v) {
					if (std::isfinite(final_logits[v]) &&
				            final_logits[v] > best) {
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
			fit_detail::set_err(err, "held-out evaluation cancelled");
			return -ECANCELED;
		}
		const float *h_ld = s.h_ld.data();
		std::memcpy(row_logit.data(), h_ld,
		            static_cast<size_t>(n_depth) * d * sizeof(float));
		for (uint32_t l = 0u; l < n_depth; ++l) {
			const float *xl = h_ld + static_cast<size_t>(l) * d;
			float *yl = row_jlens.data() + static_cast<size_t>(l) * d;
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
					if (l < prev_lens->biases.size() &&
					    prev_lens->biases[l].size() == d) {
						for (uint32_t j = 0u; j < d; ++j)
							yp[j] += prev_lens->biases[l][j];
					}
				} else {
					std::memcpy(yp, xl, static_cast<size_t>(d) * sizeof(float));
				}
			}
		}

		int eval_rc = eng.project_hidden_to_logits(row_logit.data(), n_depth,
		                                           logits_buf.data(), err);
		if (eval_rc != 0)
			return eval_rc;
		for (uint32_t l = 0u; l < n_depth; ++l) {
			if (is_in_top10(logits_buf.data() + static_cast<size_t>(l) * vocab, vocab,
			                s.top1))
				logit_hits[l]++;
		}

		eval_rc = eng.project_hidden_to_logits(row_jlens.data(), n_depth, logits_buf.data(),
		                                       err);
		if (eval_rc != 0)
			return eval_rc;
		for (uint32_t l = 0u; l < n_depth; ++l) {
			if (is_in_top10(logits_buf.data() + static_cast<size_t>(l) * vocab, vocab,
			                s.top1))
				j_hits[l]++;
		}

		if (has_prev) {
			eval_rc = eng.project_hidden_to_logits(row_prev.data(), n_depth,
			                                       logits_buf.data(), err);
			if (eval_rc != 0)
				return eval_rc;
			for (uint32_t l = 0u; l < n_depth; ++l) {
				if (is_in_top10(logits_buf.data() + static_cast<size_t>(l) * vocab,
				                vocab, s.top1))
					prev_hits[l]++;
			}
		}
		total_evals++;
	}

	if (total_evals == 0u) {
		fit_detail::set_err(err, "no held-out tokens were evaluated");
		return -EINVAL;
	}

	out.layer_hit10.resize(n_depth, 0.0f);
	out.layer_logit_hit10.resize(n_depth, 0.0f);
	double sum_j = 0.0, sum_l = 0.0, sum_p = 0.0;
	for (uint32_t l = 0u; l < n_depth; ++l) {
		out.layer_hit10[l] =
			static_cast<float>(j_hits[l]) / static_cast<float>(total_evals);
		out.layer_logit_hit10[l] =
			static_cast<float>(logit_hits[l]) / static_cast<float>(total_evals);
		sum_j += out.layer_hit10[l];
		sum_l += out.layer_logit_hit10[l];
		if (has_prev)
			sum_p += static_cast<double>(prev_hits[l]) /
			         static_cast<double>(total_evals);
	}
	out.hit10 = static_cast<float>(sum_j / static_cast<double>(n_depth));
	out.logit_hit10 = static_cast<float>(sum_l / static_cast<double>(n_depth));
	if (has_prev)
		out.compared_hit10 = static_cast<float>(sum_p / static_cast<double>(n_depth));

	/*
	 * Choose contiguous edit_band [lo, hi] in the middle-late region
	 * (about 25% of depth, clamped to [0, n_depth - 1]) maximizing J-lens hit@10.
	 */
	const uint32_t band_width =
		std::max<uint32_t>(1u, std::min<uint32_t>(n_depth, (n_depth + 3u) / 4u));
	const uint32_t start_min = (n_depth >= 4u) ? (n_depth / 4u) : 0u;
	uint32_t best_lo = start_min;
	double best_score = -1.0;
	for (uint32_t lo = start_min; lo + band_width <= n_depth; ++lo) {
		double s = 0.0;
		for (uint32_t l = lo; l < lo + band_width; ++l)
			s += out.layer_hit10[l];
		if (s > best_score) {
			best_score = s;
			best_lo = lo;
		}
	}
	out.edit_band_lo = best_lo;
	out.edit_band_hi = std::min<uint32_t>(n_depth - 1u, best_lo + band_width - 1u);
	return 0;
}

} /* namespace cinder::scope */
