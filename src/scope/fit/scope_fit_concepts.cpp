/*
 * Cinder Scope: scope/fit/scope_fit_concepts.cpp
 *
 * Contrastive concept corpus loading/serialization, residual vector
 * harvesting, and reader-layer log-odds sweeps.
 */
#include "scope/fit/internal/scope_fit_internal.h"

#include "base/json.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace cinder::scope
{

namespace
{
namespace fs = std::filesystem;
} /* namespace */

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
		fit_detail::set_err(err, "concept corpus JSON must contain a 'pairs' array");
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
		out.pairs.push_back(
			ContrastivePair{pr->as_string(), po->as_string(), ne->as_string()});
	}
	if (out.pairs.size() < 2u) {
		fit_detail::set_err(err,
		                    "concept corpus requires at least 2 valid contrastive pairs");
		return -EINVAL;
	}
	return 0;
}

int load_concept_corpus(const std::string &path, ConceptCorpus &out, std::string *err)
{
	out = ConceptCorpus{};
	std::error_code ec;
	const fs::path p(path);
	if (!fs::exists(p, ec)) {
		fit_detail::set_err(err, "concept corpus path not found: " + path);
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
				std::string lp, ln;
				while (std::getline(ip, lp) && std::getline(in, ln)) {
					if (!lp.empty() && !ln.empty())
						out.pairs.push_back(ContrastivePair{
							"Respond clearly:", lp, ln});
				}
				if (out.pairs.size() >= 2u) {
					out.author_note = "loaded from " + p.filename().string();
					return 0;
				}
				fit_detail::set_err(err, "positive.txt/neutral.txt had fewer than "
				                         "2 non-empty pairs");
				return -EINVAL;
			}
			bool found = false;
			for (const auto &ent : fs::directory_iterator(p, ec)) {
				if (ent.is_regular_file(ec) && ent.path().extension() == ".json") {
					json_path = ent.path();
					found = true;
					break;
				}
			}
			if (!found) {
				fit_detail::set_err(
					err,
					"no corpus.json or positive.txt/neutral.txt found in " +
						path);
				return -ENOENT;
			}
		}
	}

	std::ifstream ifs(json_path, std::ios::binary);
	if (!ifs) {
		fit_detail::set_err(err, "failed to read concept corpus: " + json_path.string());
		return -EIO;
	}
	std::ostringstream ss;
	ss << ifs.rdbuf();
	JsonValue j;
	std::string jerr;
	if (json_parse(ss.str(), j, &jerr) != 0) {
		fit_detail::set_err(err, "invalid JSON in concept corpus: " + jerr);
		return -EINVAL;
	}
	return parse_pairs_from_json(j, out, err);
}

std::string serialize_concept_corpus_json(const ConceptCorpus &corpus)
{
	JsonValue root = JsonValue::make_object();
	root["description"] = JsonValue(corpus.description);
	root["texts"] = JsonValue(corpus.author_note);
	JsonValue arr = JsonValue::make_array();
	for (const auto &pr : corpus.pairs) {
		JsonValue item = JsonValue::make_object();
		item["prompt"] = JsonValue(pr.prompt);
		item["positive"] = JsonValue(pr.positive);
		item["neutral"] = JsonValue(pr.neutral);
		arr.push_back(std::move(item));
	}
	root["pairs"] = std::move(arr);
	return json_stringify(root);
}

int harvest_concept_vectors(DualGpuEngine &eng, const std::vector<ContrastivePair> &pairs,
                            std::map<std::string, ScopeTensor> &out_tensors,
                            std::atomic<bool> *cancel_flag,
                            const std::function<void(uint32_t done, uint32_t total)> &on_progress,
                            std::string *err)
{
	out_tensors.clear();
	if (pairs.size() < 2u) {
		fit_detail::set_err(err, "harvest_concept_vectors requires at least 2 pairs");
		return -EINVAL;
	}
	const ModelConfig &cfg = eng.config();
	const Tokenizer &tok = eng.tokenizer();
	const uint32_t n_depth =
		cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
	const uint32_t d = cfg.d_model;
	const uint32_t ctx_lim = std::min(eng.options().context_len, eng.effective_kv_seq_limit());
	if (n_depth == 0u || d == 0u || ctx_lim < 4u) {
		fit_detail::set_err(err, "invalid engine configuration for concept harvest");
		return -EINVAL;
	}

	std::vector<double> sum_pos(static_cast<size_t>(n_depth) * d, 0.0);
	std::vector<double> sum_neg(static_cast<size_t>(n_depth) * d, 0.0);
	std::vector<double> sum_norm(n_depth, 0.0);
	uint64_t cnt_pos = 0u;
	uint64_t cnt_neg = 0u;

	const uint32_t total_runs = static_cast<uint32_t>(pairs.size() * 2u);
	uint32_t done_runs = 0u;

	auto harvest_one = [&](const std::string &prompt, const std::string &answer,
	                       std::vector<double> &accum, uint64_t &tok_cnt) -> int {
		const std::string full_prompt = prompt.empty() ? "" : (prompt + "\n");
		std::vector<int32_t> p_ids = full_prompt.empty() ? std::vector<int32_t>{}
		                                                 : tok.encode(full_prompt, false);
		std::vector<int32_t> a_ids = tok.encode(answer, false);
		if (a_ids.empty())
			return 0;
		if (a_ids.size() > ctx_lim)
			a_ids.resize(ctx_lim);
		const size_t max_p = ctx_lim - a_ids.size();
		if (p_ids.size() > max_p)
			p_ids.erase(p_ids.begin(), p_ids.end() - static_cast<ptrdiff_t>(max_p));
		std::vector<int32_t> seq = p_ids;
		const uint32_t start_pos = static_cast<uint32_t>(p_ids.size());
		seq.insert(seq.end(), a_ids.begin(), a_ids.end());
		DualGpuEngine::HarvestHiddenOptions hopts;
		hopts.harvest_start_pos = start_pos;
		hopts.stride = 1u;
		hopts.need_logits = false;
		hopts.cancel_flag = cancel_flag;

		return eng.harvest_hidden_sequence(
			seq, hopts,
			[&](uint32_t, int32_t, const float *h_ld, const float *) -> bool {
				for (uint32_t l = 0u; l < n_depth; ++l) {
					const float *hl = h_ld + static_cast<size_t>(l) * d;
					double *acc = accum.data() + static_cast<size_t>(l) * d;
					double nsq = 0.0;
					for (uint32_t i = 0u; i < d; ++i) {
						const double v =
							std::isfinite(hl[i])
								? static_cast<double>(hl[i])
								: 0.0;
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
		fit_detail::set_err(err, "harvested zero positive or neutral tokens");
		return -EINVAL;
	}

	const double inv_pos = 1.0 / static_cast<double>(cnt_pos);
	const double inv_neg = 1.0 / static_cast<double>(cnt_neg);
	const double inv_both = 1.0 / static_cast<double>(cnt_pos + cnt_neg);

	ScopeTensor norms;
	norms.shape = {n_depth};
	norms.data.resize(n_depth, 1.0f);
	for (uint32_t l = 0u; l < n_depth; ++l) {
		const double mean_n = sum_norm[l] * inv_both;
		norms.data[l] = (mean_n > 1e-6 && std::isfinite(mean_n))
		                        ? static_cast<float>(mean_n)
		                        : 1.0f;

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

int sweep_concept_reader_layer(
	DualGpuEngine &eng, const std::map<std::string, ScopeTensor> &vectors,
	const std::vector<ContrastivePair> &pairs, ConceptReaderSweepResult &out,
	std::atomic<bool> *cancel_flag,
	const std::function<void(uint32_t done, uint32_t total)> &on_progress, std::string *err)
{
	out = ConceptReaderSweepResult{};
	if (pairs.empty()) {
		fit_detail::set_err(err, "reader sweep requires at least 1 pair");
		return -EINVAL;
	}
	const ModelConfig &cfg = eng.config();
	const Tokenizer &tok = eng.tokenizer();
	const uint32_t n_depth =
		cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
	const uint32_t d = cfg.d_model;
	const uint32_t ctx_lim = std::min(eng.options().context_len, eng.effective_kv_seq_limit());

	/* Pick up to 8 evenly spaced candidate layers across [L/4, 3L/4] (or all layers for small models). */
	std::vector<uint32_t> cand_layers;
	if (n_depth <= 8u) {
		for (uint32_t l = 0u; l < n_depth; ++l)
			cand_layers.push_back(l);
	} else {
		const uint32_t lo = n_depth / 4u;
		const uint32_t hi = (3u * n_depth) / 4u;
		const uint32_t k = 8u;
		for (uint32_t i = 0u; i < k; ++i) {
			const uint32_t l = lo + ((hi - lo) * i) / (k - 1u);
			if (cand_layers.empty() || cand_layers.back() != l)
				cand_layers.push_back(l);
		}
	}

	/* Prepare up to 4 held-out scoring sequences (positive and neutral). */
	struct EvalSeq {
		std::vector<int32_t> pos_toks;
		uint32_t pos_start = 0u;
		std::vector<int32_t> neg_toks;
		uint32_t neg_start = 0u;
	};
	std::vector<EvalSeq> evals;
	const size_t n_eval = std::min<size_t>(pairs.size(), 4u);
	for (size_t i = pairs.size() - n_eval; i < pairs.size(); ++i) {
		const std::string pr = pairs[i].prompt.empty() ? " " : (pairs[i].prompt + "\n");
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
		es.pos_toks = pids;
		es.pos_start = static_cast<uint32_t>(pids.size() - 1u);
		es.pos_toks.insert(es.pos_toks.end(), aids.begin(), aids.end());

		es.neg_toks = pids;
		es.neg_start = static_cast<uint32_t>(pids.size() - 1u);
		es.neg_toks.insert(es.neg_toks.end(), bids.begin(), bids.end());

		if (es.pos_toks.size() >= es.pos_start + 2u &&
		    es.neg_toks.size() >= es.neg_start + 2u)
			evals.push_back(std::move(es));
	}
	if (evals.empty()) {
		fit_detail::set_err(err, "no valid held-out sequences for reader sweep");
		return -EINVAL;
	}

	auto mean_lp = [&](const std::vector<int32_t> &seq, uint32_t start_pos,
	                   const std::shared_ptr<const ScopePlan> &plan, double &out_lp) -> int {
		ScoreSequenceOptions sopts;
		sopts.scope_plan = plan;
		sopts.score_start_pos = start_pos;
		sopts.top_k = 1u;
		sopts.cancel_flag = cancel_flag;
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

	const float probe_dose = 0.5f;
	uint32_t best_layer = cand_layers.front();
	double best_margin = -1e9;
	double best_pos_d = 0.0;
	double best_neg_d = 0.0;
	const uint32_t total_steps = static_cast<uint32_t>(cand_layers.size());
	uint32_t done_steps = 0u;

	for (uint32_t l : cand_layers) {
		std::shared_ptr<ScopePlan> plan;
		int rc = fit_detail::make_single_layer_steer_plan(vectors, l, probe_dose, d, plan,
		                                                  err);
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
		const double dp = sum_dp / static_cast<double>(evals.size());
		const double dn = sum_dn / static_cast<double>(evals.size());
		const double margin = dp - dn;
		if (margin > best_margin) {
			best_margin = margin;
			best_layer = l;
			best_pos_d = dp;
			best_neg_d = dn;
		}
		done_steps++;
		if (on_progress)
			on_progress(done_steps, total_steps);
	}

	out.layer = best_layer;
	out.strength = probe_dose;
	out.concept_score = static_cast<float>(best_pos_d);
	out.control_score = static_cast<float>(best_neg_d);
	/* Accept as steerable if margin is strictly positive or measurable effect exists. */
	out.steerable =
		(best_margin > 1e-4) || (std::fabs(best_pos_d) + std::fabs(best_neg_d) > 1e-3);
	if (!out.steerable)
		out.reason = "can't be steered: no layer produced a measurable log-odds shift";
	return 0;
}

} /* namespace cinder::scope */
