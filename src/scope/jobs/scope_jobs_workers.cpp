/*
 * Cinder Scope: scope/jobs/scope_jobs_workers.cpp
 *
 * Background worker threads for concept learn, concept calibrate, and J-lens learn.
 */
#include "scope/jobs/internal/scope_jobs_internal.h"

#include "runtime/scheduler/scheduler.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <utility>
#include <vector>

namespace cinder::scope
{

namespace
{
namespace fs = std::filesystem;
} /* namespace */

void ScopeJobManager::run_concept_learn_worker(std::shared_ptr<ActiveJob> job,
                                               ConceptLearnRequest req, DualGpuEngine *eng,
                                               std::shared_ptr<ScopeStore> store,
                                               ExclusiveLeaseRunner excl, InternalGenerateFn gen_fn)
{
	std::string err;
	const std::string target_model = job->model_id;

	/* Step 0: Load or synthesize contrastive corpus */
	update_step(job, 0u, "running", "", "loading contrastive corpus");
	ConceptCorpus corpus;
	std::string corpus_source = "write";
	bool corpus_stored = false;
	int rc = 0;

	if (!req.corpus_path.empty()) {
		rc = load_concept_corpus(req.corpus_path, corpus, &err);
		corpus_source = "corpus";
		if (corpus.description.empty())
			corpus.description = req.description;
	} else {
		const std::string cdir_s = store->checkpoint_dir(target_model);
		const fs::path stored =
			cdir_s.empty() ? fs::path{}
				       : (fs::path(cdir_s) / "concepts" / req.name / "corpus.json");
		std::error_code ec;
		if (!stored.empty() && fs::is_regular_file(stored, ec)) {
			rc = load_concept_corpus(stored.string(), corpus, &err);
			corpus_source = "own";
			corpus_stored = true;
			if (corpus.description.empty())
				corpus.description = req.description;
		} else {
			if (req.description.empty()) {
				finish_job(job, "failed",
				           "description is required to synthesize corpus",
				           JsonValue(nullptr));
				return;
			}
			rc = synthesize_concept_corpus(*eng, req.name, req.description, 6u, gen_fn,
			                               corpus, &job->cancel_flag, &err);
			corpus_source = "write";
		}
	}
	if (rc != 0) {
		finish_job(job, rc == -ECANCELED ? "interrupted" : "failed",
		           err.empty() ? "corpus preparation failed" : err, JsonValue(nullptr));
		return;
	}
	{
		std::lock_guard<std::mutex> lk(mu_);
		job->corpus_source = corpus_source;
		job->corpus_stored = corpus_stored;
		if (job->description.empty())
			job->description = corpus.description;
	}
	update_step(job, 0u, "done",
	            std::to_string(corpus.pairs.size()) + " pairs (" + corpus_source + ")");

	/* Step 1 & 2: Exclusive engine lease for hidden harvesting + reader-layer sweep */
	std::map<std::string, ScopeTensor> vectors;
	ConceptReaderSweepResult sweep;
	const std::string pause_msg =
		"cinder scope concept learn '" + req.name + "' is measuring the model";

	update_step(job, 1u, "running", "", "harvesting residual activations", -1, -1, -1.0,
	            "measuring the items");
	rc = excl(
		pause_msg,
		[&](DualGpuEngine &e, std::string *rerr) -> int {
			int hrc = harvest_concept_vectors(
				e, corpus.pairs, vectors, &job->cancel_flag,
				[&](uint32_t d, uint32_t tot) {
					update_step(job, 1u, "running", "", "harvesting pairs",
			                            static_cast<int64_t>(d),
			                            static_cast<int64_t>(tot), -1.0,
			                            "measuring the items");
				},
				rerr);
			if (hrc != 0)
				return hrc;
			update_step(job, 1u, "done", std::to_string(vectors.size()) + " tensors",
		                    "", -1, -1, -1.0, "selection sweep");

			update_step(job, 2u, "running", "", "sweeping candidate layers", -1, -1,
		                    -1.0, "selection sweep");
			int src = sweep_concept_reader_layer(
				e, vectors, corpus.pairs, sweep, &job->cancel_flag,
				[&](uint32_t d, uint32_t tot) {
					update_step(job, 2u, "running", "", "scoring layers",
			                            static_cast<int64_t>(d),
			                            static_cast<int64_t>(tot), -1.0,
			                            "selection sweep");
				},
				rerr);
			return src;
		},
		&job->cancel_flag, &err);

	if (rc != 0) {
		finish_job(job, rc == -ECANCELED ? "interrupted" : "failed",
		           err.empty() ? "concept harvest/sweep failed" : err, JsonValue(nullptr));
		return;
	}

	if (!sweep.steerable) {
		update_step(job, 2u, "done", "not steerable");
		update_step(job, 3u, "skipped", "stopped early");
		update_step(job, 4u, "skipped", "stopped early");
		JsonValue res = JsonValue::make_object();
		res["steerable"] = JsonValue(false);
		res["reason"] = JsonValue(sweep.reason);
		res["steer"] = JsonValue(nullptr);
		finish_job(job, "done", "", std::move(res));
		return;
	}

	update_step(job, 2u, "done", "layer " + std::to_string(sweep.layer));

	/* Step 3: Generation edge ladder (non-exclusive chat requests) */
	update_step(job, 3u, "running", "", "probing generation edge");
	float edge = 1.0f;
	rc = probe_concept_generation_edge(
		*eng, vectors, sweep.layer, gen_fn, edge, &job->cancel_flag,
		[&](uint32_t d, uint32_t tot) {
			update_step(job, 3u, "running", "", "testing dose ladder",
		                    static_cast<int64_t>(d), static_cast<int64_t>(tot));
		},
		&err);
	if (rc != 0) {
		finish_job(job, rc == -ECANCELED ? "interrupted" : "failed",
		           err.empty() ? "edge probe failed" : err, JsonValue(nullptr));
		return;
	}
	char ebuf[32];
	std::snprintf(ebuf, sizeof(ebuf), "edge %.2f", static_cast<double>(edge));
	update_step(job, 3u, "done", ebuf);

	/* Save learned vectors, profile.json, and corpus.json before calibration */
	auto build_profile_json = [&](const ConceptCalibrationResult *cal) -> std::string {
		JsonValue p = JsonValue::make_object();
		p["name"] = JsonValue(req.name);
		p["title"] = JsonValue(req.name);
		p["description"] = JsonValue(corpus.description);
		p["texts"] = JsonValue(corpus.author_note);

		JsonValue r = JsonValue::make_object();
		r["layer"] = JsonValue(static_cast<int64_t>(sweep.layer));
		r["strength"] = JsonValue(static_cast<double>(sweep.strength));
		r["concept"] = JsonValue(static_cast<double>(sweep.concept_score));
		r["control"] = JsonValue(static_cast<double>(sweep.control_score));
		p["reader"] = std::move(r);
		JsonValue g = JsonValue::make_object();
		g["edge"] = JsonValue(static_cast<double>(edge));
		p["generation"] = std::move(g);

		if (cal) {
			JsonValue s = JsonValue::make_object();
			s["layer"] = JsonValue(static_cast<int64_t>(cal->layer));
			s["strength"] = JsonValue(static_cast<double>(cal->default_dose));
			s["basis"] = JsonValue(std::string("chat"));
			p["steer"] = std::move(s);
		}
		return json_stringify(p);
	};

	const std::string corpus_str = serialize_concept_corpus_json(corpus);
	rc = store->save_concept_artifacts(target_model, req.name, vectors,
	                                   build_profile_json(nullptr), corpus_str, &err);
	if (rc != 0) {
		finish_job(job, "failed", err.empty() ? "failed to save concept artifacts" : err,
		           JsonValue(nullptr));
		return;
	}

	/* Step 4: Auto-calibrate */
	update_step(job, 4u, "running", "", "calibrating chat doses");
	ConceptCalibrationResult cal;
	rc = run_concept_calibration(
		*eng, req.name, corpus.description, vectors, sweep.layer, edge, gen_fn, cal,
		&job->cancel_flag,
		[&](uint32_t d, uint32_t tot) {
			update_step(job, 4u, "running", "", "grading turns",
		                    static_cast<int64_t>(d), static_cast<int64_t>(tot));
		},
		&err);
	if (rc != 0) {
		finish_job(job, rc == -ECANCELED ? "interrupted" : "failed",
		           err.empty() ? "concept calibration failed" : err, JsonValue(nullptr));
		return;
	}

	rc = store->save_concept_calibration(target_model, req.name, cal.calibration_json,
	                                     cal.chats_json, &err);
	if (rc == 0)
		rc = store->save_concept_artifacts(target_model, req.name, {},
		                                   build_profile_json(&cal), "", &err);
	if (rc != 0) {
		finish_job(job, "failed", err.empty() ? "failed to save calibration" : err,
		           JsonValue(nullptr));
		return;
	}

	char cbuf[64];
	std::snprintf(cbuf, sizeof(cbuf), "dose %.2f (%u/%u good)",
	              static_cast<double>(cal.default_dose), cal.good, cal.turns);
	update_step(job, 4u, "done", cbuf);

	JsonValue cal_j;
	(void)json_parse(cal.calibration_json, cal_j);
	JsonValue steer_j = JsonValue::make_object();
	steer_j["layer"] = JsonValue(static_cast<int64_t>(cal.layer));
	steer_j["strength"] = JsonValue(static_cast<double>(cal.default_dose));
	steer_j["basis"] = JsonValue(std::string("chat"));

	JsonValue res = JsonValue::make_object();
	res["steerable"] = JsonValue(true);
	res["reason"] = JsonValue(nullptr);
	res["calibration"] = std::move(cal_j);
	res["steer"] = std::move(steer_j);
	finish_job(job, "done", "", std::move(res));
}

void ScopeJobManager::run_concept_calibrate_worker(std::shared_ptr<ActiveJob> job,
                                                   ConceptCalibrateRequest req, DualGpuEngine *eng,
                                                   std::shared_ptr<ScopeStore> store,
                                                   InternalGenerateFn gen_fn)
{
	std::string err;
	const std::string target_model = job->model_id;
	std::map<std::string, ScopeTensor> vectors;
	bool is_word = false;
	if (store->load_steer_vectors(target_model, req.name, vectors, is_word, &err) != 0 ||
	    is_word) {
		finish_job(job, "failed", err.empty() ? "concept vectors not found" : err,
		           JsonValue(nullptr));
		return;
	}

	/* Read existing profile.json for layer, edge, and description */
	uint32_t layer = 0u;
	float edge = 1.0f;
	std::string desc;
	JsonValue prof_obj = JsonValue::make_object();
	{
		const std::string cdir_s = store->checkpoint_dir(target_model);
		if (!cdir_s.empty()) {
			std::ifstream ifs(fs::path(cdir_s) / "concepts" / req.name /
			                  "profile.json");
			if (ifs) {
				std::ostringstream ss;
				ss << ifs.rdbuf();
				if (json_parse(ss.str(), prof_obj) == 0 && prof_obj.is_object()) {
					if (const JsonValue *dv = prof_obj.find("description");
					    dv && dv->is_string())
						desc = dv->as_string();
					if (const JsonValue *rv = prof_obj.find("reader");
					    rv && rv->is_object()) {
						const JsonValue *lv = rv->find("layer");
						if (!lv || !lv->is_number())
							lv = rv->find("best_layer");
						if (lv && lv->is_number() && lv->as_int() >= 0)
							layer = static_cast<uint32_t>(lv->as_int());
					}
					if (const JsonValue *gv = prof_obj.find("generation");
					    gv && gv->is_object()) {
						if (const JsonValue *ev = gv->find("edge");
						    ev && ev->is_number())
							edge = static_cast<float>(ev->as_double());
					}
				}
			}
		}
	}
	const ModelConfig &cfg = eng->config();
	const uint32_t n_depth =
		cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
	if (layer >= n_depth)
		layer = n_depth / 2u;

	update_step(job, 0u, "running", "", "grading turns");
	ConceptCalibrationResult cal;
	int rc = run_concept_calibration(
		*eng, req.name, desc, vectors, layer, edge, gen_fn, cal, &job->cancel_flag,
		[&](uint32_t d, uint32_t tot) {
			update_step(job, 0u, "running", "", "grading turns",
		                    static_cast<int64_t>(d), static_cast<int64_t>(tot));
		},
		&err);
	if (rc != 0) {
		finish_job(job, rc == -ECANCELED ? "interrupted" : "failed",
		           err.empty() ? "concept calibration failed" : err, JsonValue(nullptr));
		return;
	}

	rc = store->save_concept_calibration(target_model, req.name, cal.calibration_json,
	                                     cal.chats_json, &err);
	if (rc == 0) {
		JsonValue s = JsonValue::make_object();
		s["layer"] = JsonValue(static_cast<int64_t>(cal.layer));
		s["strength"] = JsonValue(static_cast<double>(cal.default_dose));
		s["basis"] = JsonValue(std::string("chat"));
		prof_obj["steer"] = std::move(s);
		rc = store->save_concept_artifacts(target_model, req.name, {},
		                                   json_stringify(prof_obj), "", &err);
	}
	if (rc != 0) {
		finish_job(job, "failed", err.empty() ? "failed to save calibration" : err,
		           JsonValue(nullptr));
		return;
	}

	char cbuf[64];
	std::snprintf(cbuf, sizeof(cbuf), "dose %.2f (%u/%u good)",
	              static_cast<double>(cal.default_dose), cal.good, cal.turns);
	update_step(job, 0u, "done", cbuf);

	JsonValue cal_j;
	(void)json_parse(cal.calibration_json, cal_j);
	JsonValue res = JsonValue::make_object();
	res["calibration"] = std::move(cal_j);
	finish_job(job, "done", "", std::move(res));
}

void ScopeJobManager::run_lens_learn_worker(std::shared_ptr<ActiveJob> job, LensLearnRequest req,
                                            DualGpuEngine *eng, std::shared_ptr<ScopeStore> store,
                                            ExclusiveLeaseRunner excl,
                                            std::function<void()> on_lens_updated)
{
	std::string err;
	const std::string target_model = job->model_id;
	const ModelConfig &cfg = eng->config();
	const uint32_t n_depth =
		cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
	const uint32_t d_model = cfg.d_model;
	const uint32_t ctx_lim =
		std::min(eng->options().context_len, eng->effective_kv_seq_limit());
	const uint32_t win_toks = std::max<uint32_t>(
		8u,
		std::min<uint32_t>(req.window_tokens > 0u ? req.window_tokens : 2048u, ctx_lim));
	const uint32_t stride = std::max<uint32_t>(1u, req.stride);

	/* Step 0: Load corpus windows with strictly disjoint held-out tail slice */
	update_step(job, 0u, "running", "", "tokenizing corpus windows");
	std::vector<std::vector<int32_t>> train_wins;
	std::vector<std::vector<int32_t>> heldout_wins;
	std::string kind;
	uint64_t chash = 0u;
	int rc = load_corpus_train_heldout_windows(req.source_path, eng->tokenizer(), win_toks,
	                                           train_wins, heldout_wins, kind, chash, &err);
	if (rc != 0) {
		finish_job(job, "failed", err.empty() ? "failed to load corpus" : err,
		           JsonValue(nullptr));
		return;
	}

	const std::string lens_name = jobs_detail::sanitize_lens_slug(target_model) + "-learned-" +
	                              jobs_detail::today_yyyymmdd();
	const std::string cdir_s = store->checkpoint_dir(target_model);
	const fs::path lens_dir =
		cdir_s.empty() ? fs::path{} : (fs::path(cdir_s) / "lenses" / lens_name);
	const fs::path ckpt_path = lens_dir.empty() ? fs::path{} : (lens_dir / "resume.gram.bin");
	const double deadline = req.until_hhmm.empty()
	                                ? -1.0
	                                : jobs_detail::deadline_epoch_for_hhmm(req.until_hhmm);

	/* Enumerate unique (train_window, stride_phase) passes so deterministic windows are never duplicated. */
	struct PassSpec {
		size_t win_idx = 0u;
		uint32_t phase = 0u;
	};
	std::vector<PassSpec> passes;
	for (uint32_t ph = 0u; ph < stride; ++ph) {
		for (size_t wi = 0u; wi < train_wins.size(); ++wi) {
			if (ph < train_wins[wi].size())
				passes.push_back({wi, ph});
		}
	}
	if (passes.empty()) {
		finish_job(job, "failed", "no valid training passes available for corpus",
		           JsonValue(nullptr));
		return;
	}
	const uint32_t max_unique = static_cast<uint32_t>(passes.size());
	const uint32_t target_win =
		(req.windows > 0u) ? std::min(req.windows, max_unique) : max_unique;

	JlensGramAccumulator acc;
	uint32_t windows_done = 0u;
	bool has_saved_lens = false;
	if (!req.fresh && !ckpt_path.empty()) {
		uint32_t resumed = 0u;
		if (acc.load_checkpoint(ckpt_path.string(), n_depth, d_model, chash, resumed) ==
		    0) {
			windows_done = resumed;
			std::error_code lec;
			if (windows_done > 0u &&
			    fs::is_regular_file(lens_dir / "jlens.safetensors", lec))
				has_saved_lens = true;
		}
	}
	if (!acc.initialized()) {
		rc = acc.init(n_depth, d_model, chash);
		if (rc != 0) {
			finish_job(job, "failed", "failed to initialize JlensGramAccumulator",
			           JsonValue(nullptr));
			return;
		}
	}
	update_step(job, 0u, "done",
	            std::to_string(train_wins.size()) + " train / " +
	                    std::to_string(heldout_wins.size()) + " held-out (" + kind + ")");

	/* Step 1 & 2: Exclusive engine lease to stream unique passes, solve Cholesky ridge, and evaluate held-out hit@10 */
	std::map<std::string, ScopeTensor> fitted_tensors;
	JlensEvalMetrics eval_m;
	bool saved_any = false;
	bool was_canceled = false;
	bool hit_deadline = false;
	const std::string pause_msg = "cinder scope jlens learn is fitting " + lens_name;
	const std::shared_ptr<const LoadedJlens> prev_lens = eng->active_jlens();

	update_step(job, 1u, "running", "", "harvesting windows",
	            static_cast<int64_t>(windows_done), static_cast<int64_t>(target_win), -1.0,
	            "fitting");

	rc = excl(
		pause_msg,
		[&](DualGpuEngine &e, std::string *rerr) -> int {
			const uint32_t total_goal =
				std::min(max_unique, std::max(windows_done, target_win));
			for (uint32_t w = windows_done; w < total_goal; ++w) {
				if (job->cancel_flag.load(std::memory_order_relaxed)) {
					was_canceled = true;
					break;
				}
				if (deadline > 0.0 && jobs_detail::now_epoch_f64() >= deadline) {
					hit_deadline = true;
					break;
				}

				const PassSpec &ps = passes[w];
				const auto &win = train_wins[ps.win_idx];
				std::vector<float> batch_h;
				std::vector<float> batch_y;
				uint32_t n_toks = 0u;

				DualGpuEngine::HarvestHiddenOptions hopts;
				hopts.harvest_start_pos = ps.phase;
				hopts.stride = stride;
				hopts.need_logits = false;
				hopts.cancel_flag = &job->cancel_flag;

				int hrc = e.harvest_hidden_sequence(
					win, hopts,
					[&](uint32_t, int32_t, const float *h_ld,
			                    const float *) -> bool {
						const size_t ld =
							static_cast<size_t>(n_depth) * d_model;
						batch_h.insert(batch_h.end(), h_ld, h_ld + ld);
						const float *y_last =
							h_ld +
							static_cast<size_t>(n_depth - 1u) * d_model;
						batch_y.insert(batch_y.end(), y_last,
				                               y_last + d_model);
						n_toks++;
						return true;
					},
					rerr);
				if (hrc == -ECANCELED) {
					was_canceled = true;
					break;
				}
				if (hrc != 0)
					return hrc;
				if (n_toks == 0u)
					continue;

				int arc =
					acc.add_batch(batch_h.data(), batch_y.data(), n_toks, rerr);
				if (arc != 0)
					return arc;
				windows_done = w + 1u;

				int src = acc.solve_ridge(1e-2, fitted_tensors, rerr);
				if (src != 0)
					return src;

				/* Evaluate held-out hit@10 and commit atomic lens + resume checkpoint after each window */
				int erc = evaluate_jlens_hit10(e, fitted_tensors, heldout_wins,
			                                       prev_lens.get(), stride, eval_m,
			                                       &job->cancel_flag, rerr);
				if (erc == -ECANCELED) {
					was_canceled = true;
					break;
				}
				if (erc != 0)
					return erc;

				JsonValue meta = JsonValue::make_object();
				meta["name"] = JsonValue(lens_name);
				meta["source"] = JsonValue(std::string("cinder-learned"));
				meta["learned_for"] = JsonValue(target_model);
				meta["fitted"] = JsonValue(jobs_detail::today_yyyymmdd());
				meta["n_prompts"] = JsonValue(static_cast<int64_t>(windows_done));
				meta["hit10"] = JsonValue(static_cast<double>(eval_m.hit10));
				meta["logit_hit10"] =
					JsonValue(static_cast<double>(eval_m.logit_hit10));
				if (eval_m.has_compared) {
					JsonValue cmp = JsonValue::make_object();
					cmp["lens"] = JsonValue(eval_m.compared_lens);
					cmp["hit10"] = JsonValue(
						static_cast<double>(eval_m.compared_hit10));
					meta["compared"] = std::move(cmp);
				}
				JsonValue eb = JsonValue::make_array();
				eb.push_back(JsonValue(static_cast<int64_t>(eval_m.edit_band_lo)));
				eb.push_back(JsonValue(static_cast<int64_t>(eval_m.edit_band_hi)));
				meta["edit_band"] = std::move(eb);

				int wrc = store->save_learned_lens(target_model, lens_name,
			                                           fitted_tensors,
			                                           json_stringify(meta), rerr);
				if (wrc != 0)
					return wrc;
				saved_any = true;
				has_saved_lens = true;
				if (!ckpt_path.empty())
					(void)acc.save_checkpoint(ckpt_path.string(), windows_done);

				{
					std::lock_guard<std::mutex> lk(mu_);
					job->fit_lens = lens_name;
					job->fit_windows = windows_done;
					job->fit_hit10 = eval_m.hit10;
					job->fit_logit = eval_m.logit_hit10;
				}
				char wsum[96];
				std::snprintf(wsum, sizeof(wsum),
			                      "window %u/%u (hit@10 %.3f vs logit %.3f)",
			                      windows_done, total_goal,
			                      static_cast<double>(eval_m.hit10),
			                      static_cast<double>(eval_m.logit_hit10));
				update_step(job, 1u, "running", wsum, wsum,
			                    static_cast<int64_t>(windows_done),
			                    static_cast<int64_t>(total_goal), -1.0, "fitting");
			}
			return 0;
		},
		&job->cancel_flag, &err);

	if (rc == -ECANCELED)
		was_canceled = true;
	if (rc != 0 && !(rc == -ECANCELED && has_saved_lens)) {
		finish_job(job, rc == -ECANCELED ? "interrupted" : "failed",
		           err.empty() ? "jlens learn failed" : err, JsonValue(nullptr));
		return;
	}
	if (!has_saved_lens) {
		if (was_canceled) {
			finish_job(job, "interrupted", "cancelled by user", JsonValue(nullptr));
		} else if (hit_deadline) {
			finish_job(job, "failed", "deadline reached before any window was saved",
			           JsonValue(nullptr));
		} else {
			finish_job(job, "failed", "no lens windows were saved", JsonValue(nullptr));
		}
		return;
	}

	if (saved_any && on_lens_updated)
		on_lens_updated();

	update_step(job, 1u, "done", std::to_string(windows_done) + " windows");
	char esum[96];
	std::snprintf(esum, sizeof(esum), "hit@10 %.3f vs logit %.3f",
	              static_cast<double>(eval_m.hit10), static_cast<double>(eval_m.logit_hit10));
	update_step(job, 2u, saved_any ? "done" : "skipped",
	            saved_any ? esum : "resumed from existing lens");

	JsonValue res = JsonValue::make_object();
	res["lens"] = JsonValue(lens_name);
	res["windows"] = JsonValue(static_cast<int64_t>(windows_done));
	if (saved_any) {
		JsonValue ho = JsonValue::make_object();
		ho["hit10"] = JsonValue(static_cast<double>(eval_m.hit10));
		ho["logit_hit10"] = JsonValue(static_cast<double>(eval_m.logit_hit10));
		res["heldout"] = std::move(ho);
	} else {
		res["heldout"] = JsonValue(nullptr);
	}
	finish_job(job, was_canceled ? "interrupted" : "done",
	           was_canceled ? "cancelled by user (completed windows preserved)" : "",
	           std::move(res));
}

} /* namespace cinder::scope */
