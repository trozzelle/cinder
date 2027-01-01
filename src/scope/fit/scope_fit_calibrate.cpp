/*
 * Cinder Scope: scope/fit/scope_fit_calibrate.cpp
 *
 * Concept generation edge probing, GrammarConstraint-graded multi-turn
 * calibration, and contrastive corpus synthesis.
 */
#include "scope/fit/internal/scope_fit_internal.h"

#include "base/json.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <vector>

namespace cinder::scope
{

static void clamp_prompt_for_context(const DualGpuEngine &eng, std::vector<int32_t> &prompt_ids,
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
		                 prompt_ids.begin() +
		                         static_cast<ptrdiff_t>(prompt_ids.size() - max_prompt));
	}
}

int probe_concept_generation_edge(
	const DualGpuEngine &eng, const std::map<std::string, ScopeTensor> &vectors, uint32_t layer,
	const InternalGenerateFn &gen_fn, float &edge_out, std::atomic<bool> *cancel_flag,
	const std::function<void(uint32_t done, uint32_t total)> &on_progress, std::string *err)
{
	edge_out = 0.5f;
	if (!gen_fn) {
		fit_detail::set_err(err, "generation runner is required for edge probe");
		return -EINVAL;
	}
	const std::vector<float> ladder = {0.25f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f};
	const Tokenizer &tok = eng.tokenizer();
	std::vector<int32_t> prompt =
		tok.encode("Describe an ordinary morning in two sentences.", false);
	if (prompt.empty())
		prompt.push_back(0);

	float last_good = ladder.front();
	uint32_t done = 0u;
	for (float dose : ladder) {
		if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
			fit_detail::set_err(err, "edge probe cancelled");
			return -ECANCELED;
		}
		std::shared_ptr<ScopePlan> plan;
		int rc = fit_detail::make_single_layer_steer_plan(vectors, layer, dose,
		                                                  eng.config().d_model, plan, err);
		if (rc != 0)
			return rc;

		GenerateRequest req;
		req.prompt_ids = prompt;
		req.max_tokens = 24u;
		clamp_prompt_for_context(eng, req.prompt_ids, req.max_tokens);
		req.temperature = 0.0f;
		req.scope_plan = std::move(plan);
		req.cancel_flag = cancel_flag;

		std::string reply;
		rc = gen_fn(req, reply, err);
		if (rc != 0)
			return rc;
		done++;
		if (on_progress)
			on_progress(done, static_cast<uint32_t>(ladder.size()));

		if (fit_detail::is_degenerate_reply(reply))
			break;
		last_good = dose;
	}
	edge_out = last_good;
	return 0;
}

int run_concept_calibration(const DualGpuEngine &eng, const std::string &concept_name,
                            const std::string &description,
                            const std::map<std::string, ScopeTensor> &vectors, uint32_t layer,
                            float edge, const InternalGenerateFn &gen_fn,
                            ConceptCalibrationResult &out, std::atomic<bool> *cancel_flag,
                            const std::function<void(uint32_t done, uint32_t total)> &on_progress,
                            std::string *err)
{
	out = ConceptCalibrationResult{};
	if (!gen_fn) {
		fit_detail::set_err(err, "generation runner is required for calibration");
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
	const uint32_t total_steps = static_cast<uint32_t>((doses.size() + 1u) * turns_per_dose);
	uint32_t done_steps = 0u;

	/* Run plain (dose = 0) baseline conversations first. */
	std::vector<std::vector<std::string>> plain_replies(kPrompts.size());
	for (size_t c = 0u; c < kPrompts.size(); ++c) {
		std::string history;
		for (size_t t = 0u; t < kPrompts[c].size(); ++t) {
			if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
				fit_detail::set_err(err, "calibration cancelled");
				return -ECANCELED;
			}
			history += "User: " + kPrompts[c][t] + "\nAssistant: ";
			GenerateRequest req;
			req.prompt_ids = tok.encode(history, false);
			req.max_tokens = 48u;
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

	auto grade_reply = [&](const std::string &prompt, const std::string &reply, int &style_out,
	                       int &coh_out, bool &useful_out) -> int {
		style_out = 2;
		coh_out = fit_detail::is_degenerate_reply(reply) ? 0 : 2;
		useful_out = !reply.empty() && !fit_detail::is_degenerate_reply(reply);

		const std::string gprompt =
			"Grade the following assistant reply for concept '" + concept_name + "'" +
			(description.empty() ? "" : (" (" + description + ")")) +
			". Return JSON {\"style\":0..3,\"coherence\":0..3,\"useful\":true|false}.\n"
			"Prompt: " +
			prompt + "\nReply: " + reply + "\nJSON: ";

		GenerateRequest greq;
		greq.prompt_ids = tok.encode(gprompt, false);
		greq.max_tokens = 48u;
		clamp_prompt_for_context(eng, greq.prompt_ids, greq.max_tokens);
		greq.temperature = 0.0f;
		greq.constraint = fit_detail::try_make_json_schema_constraint(tok, kGradeSchema);
		greq.cancel_flag = cancel_flag;

		std::string gtxt;
		int rc = gen_fn(greq, gtxt, err);
		if (rc != 0)
			return rc;
		JsonValue gj;
		if (json_parse(gtxt, gj) == 0 && gj.is_object()) {
			if (const JsonValue *sv = gj.find("style"); sv && sv->is_int())
				style_out =
					static_cast<int>(std::clamp<int64_t>(sv->as_int(), 0, 3));
			if (const JsonValue *cv = gj.find("coherence"); cv && cv->is_int())
				coh_out = static_cast<int>(std::clamp<int64_t>(cv->as_int(), 0, 3));
			if (const JsonValue *uv = gj.find("useful"); uv && uv->is_bool())
				useful_out = uv->as_bool();
		}
		return 0;
	};

	auto build_side_json = [](const std::string &text, bool has_grade, int st, int coh,
	                          bool useful, bool runaway) -> JsonValue {
		JsonValue side = JsonValue::make_object();
		side["text"] = JsonValue(text);
		JsonValue why = JsonValue::make_array();
		if (runaway || !has_grade) {
			side["grade"] = JsonValue(nullptr);
			side["good"] = JsonValue(false);
			if (runaway)
				why.push_back(JsonValue(std::string("runaway")));
		} else {
			JsonValue gj = JsonValue::make_object();
			gj["style"] = JsonValue(static_cast<int64_t>(st));
			gj["coherence"] = JsonValue(static_cast<int64_t>(coh));
			side["grade"] = std::move(gj);
			const bool good = (st >= 2 && coh >= 2 && useful);
			side["good"] = JsonValue(good);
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
		int style = 0;
		int coherence = 0;
		bool useful = false;
	};
	std::vector<std::vector<PlainGrade>> plain_grades(kPrompts.size());
	uint32_t plain_good = 0u;
	double plain_style_sum = 0.0;
	double plain_coh_sum = 0.0;
	for (size_t c = 0u; c < kPrompts.size(); ++c) {
		plain_grades[c].resize(kPrompts[c].size());
		for (size_t t = 0u; t < kPrompts[c].size(); ++t) {
			int st = 0, coh = 0;
			bool use = false;
			int rc = grade_reply(kPrompts[c][t], plain_replies[c][t], st, coh, use);
			if (rc != 0)
				return rc;
			plain_grades[c][t] = {st, coh, use};
			plain_style_sum += static_cast<double>(st);
			plain_coh_sum += static_cast<double>(coh);
			if (st >= 2 && coh >= 2 && use)
				plain_good++;
		}
	}

	JsonValue by_dose = JsonValue::make_object();
	float best_dose = doses.front();
	uint32_t best_good = 0u;
	bool picked_any = false;

	for (float dose : doses) {
		std::shared_ptr<ScopePlan> plan;
		int rc = fit_detail::make_single_layer_steer_plan(vectors, layer, dose,
		                                                  eng.config().d_model, plan, err);
		if (rc != 0)
			return rc;

		uint32_t dose_good = 0u;
		uint32_t dose_runaway = 0u;
		double dose_runaway_mult = 0.0;
		double dose_style_sum = 0.0;
		double dose_coh_sum = 0.0;
		uint32_t dose_graded = 0u;
		JsonValue convs = JsonValue::make_array();

		for (size_t c = 0u; c < kPrompts.size(); ++c) {
			std::string history;
			JsonValue turns_arr = JsonValue::make_array();
			for (size_t t = 0u; t < kPrompts[c].size(); ++t) {
				if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
					fit_detail::set_err(err, "calibration cancelled");
					return -ECANCELED;
				}
				history += "User: " + kPrompts[c][t] + "\nAssistant: ";
				GenerateRequest req;
				req.prompt_ids = tok.encode(history, false);
				req.max_tokens = 48u;
				clamp_prompt_for_context(eng, req.prompt_ids, req.max_tokens);
				req.temperature = 0.0f;
				req.scope_plan = plan;
				req.cancel_flag = cancel_flag;

				std::string reply;
				rc = gen_fn(req, reply, err);
				if (rc != 0)
					return rc;
				history += reply + "\n";

				const size_t plain_len =
					std::max<size_t>(1u, plain_replies[c][t].size());
				const double ratio = static_cast<double>(reply.size()) /
				                     static_cast<double>(plain_len);
				const bool runaway =
					(reply.size() >= plain_len * 3u && reply.size() > 64u) ||
					fit_detail::is_degenerate_reply(reply);
				int st = 0;
				int coh = 0;
				bool use = false;
				if (runaway) {
					dose_runaway++;
					dose_runaway_mult =
						std::max(dose_runaway_mult, std::max(2.0, ratio));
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
				JsonValue tj = JsonValue::make_object();
				tj["turn"] = JsonValue(static_cast<int64_t>(t + 1u));
				tj["user"] = JsonValue(kPrompts[c][t]);
				tj["plain"] = build_side_json(plain_replies[c][t], true, pg.style,
				                              pg.coherence, pg.useful, false);
				tj["steered"] =
					build_side_json(reply, !runaway, st, coh, use, runaway);
				turns_arr.push_back(std::move(tj));

				done_steps++;
				if (on_progress)
					on_progress(done_steps, total_steps);
			}
			JsonValue cj = JsonValue::make_object();
			cj["title"] = JsonValue(kTitles[c]);
			cj["turns"] = std::move(turns_arr);
			convs.push_back(std::move(cj));
		}

		CalibrationDoseSummary ds;
		ds.dose = dose;
		ds.good = dose_good;
		ds.turns = turns_per_dose;
		ds.has_grade = (dose_graded > 0u);
		ds.style = ds.has_grade ? static_cast<float>(dose_style_sum /
		                                             static_cast<double>(dose_graded))
		                        : 0.0f;
		ds.coherence = ds.has_grade ? static_cast<float>(dose_coh_sum /
		                                                 static_cast<double>(dose_graded))
		                            : 0.0f;
		ds.runaway = dose_runaway;
		ds.runaway_mult =
			(dose_runaway > 0u) ? static_cast<float>(dose_runaway_mult) : 0.0f;
		out.strengths.push_back(ds);

		if (!picked_any || ds.good > best_good ||
		    (ds.good == best_good && ds.dose < best_dose)) {
			picked_any = true;
			best_good = ds.good;
			best_dose = ds.dose;
		}

		const std::string dkey = fit_detail::format_dose_key(dose);
		JsonValue de = JsonValue::make_object();
		de["dose"] = JsonValue(static_cast<double>(dose));
		de["conversations"] = std::move(convs);
		by_dose[dkey] = std::move(de);
	}

	out.layer = layer;
	out.default_dose = best_dose;
	out.good = best_good;
	out.turns = turns_per_dose;
	out.plain = plain_good;
	out.plain_style =
		(turns_per_dose > 0u)
			? static_cast<float>(plain_style_sum / static_cast<double>(turns_per_dose))
			: 0.0f;
	out.plain_coherence =
		(turns_per_dose > 0u)
			? static_cast<float>(plain_coh_sum / static_cast<double>(turns_per_dose))
			: 0.0f;

	JsonValue plain_obj = JsonValue::make_object();
	plain_obj["dose"] = JsonValue(0.0);
	plain_obj["good"] = JsonValue(static_cast<int64_t>(plain_good));
	plain_obj["turns"] = JsonValue(static_cast<int64_t>(turns_per_dose));
	plain_obj["style"] = JsonValue(static_cast<double>(out.plain_style));
	plain_obj["coherence"] = JsonValue(static_cast<double>(out.plain_coherence));

	JsonValue cal = JsonValue::make_object();
	cal["version"] = JsonValue(static_cast<int64_t>(kCalibrationVersion));
	cal["layer"] = JsonValue(static_cast<int64_t>(layer));
	cal["default_dose"] = JsonValue(static_cast<double>(best_dose));
	cal["good"] = JsonValue(static_cast<int64_t>(best_good));
	cal["turns"] = JsonValue(static_cast<int64_t>(turns_per_dose));
	cal["plain"] = std::move(plain_obj);
	JsonValue sarr = JsonValue::make_array();
	for (const auto &ds : out.strengths) {
		JsonValue sj = JsonValue::make_object();
		sj["dose"] = JsonValue(static_cast<double>(ds.dose));
		sj["good"] = JsonValue(static_cast<int64_t>(ds.good));
		sj["turns"] = JsonValue(static_cast<int64_t>(ds.turns));
		sj["style"] = ds.has_grade ? JsonValue(static_cast<double>(ds.style))
		                           : JsonValue(nullptr);
		sj["coherence"] = ds.has_grade ? JsonValue(static_cast<double>(ds.coherence))
		                               : JsonValue(nullptr);
		if (ds.runaway_mult >= 2.0f)
			sj["runaway"] = JsonValue(static_cast<double>(ds.runaway_mult));
		sarr.push_back(std::move(sj));
	}
	cal["strengths"] = std::move(sarr);
	out.calibration_json = json_stringify(cal);

	const std::string best_key = fit_detail::format_dose_key(best_dose);
	JsonValue chats = JsonValue::make_object();
	chats["dose"] = JsonValue(static_cast<double>(best_dose));
	if (const JsonValue *be = by_dose.find(best_key); be && be->is_object()) {
		if (const JsonValue *cv = be->find("conversations"))
			chats["conversations"] = *cv;
	}
	if (!chats.find("conversations"))
		chats["conversations"] = JsonValue::make_array();
	chats["by_dose"] = std::move(by_dose);
	out.chats_json = json_stringify(chats);
	return 0;
}

int synthesize_concept_corpus(const DualGpuEngine &eng, const std::string &concept_name,
                              const std::string &description, uint32_t n_pairs,
                              const InternalGenerateFn &gen_fn, ConceptCorpus &out,
                              std::atomic<bool> *cancel_flag, std::string *err)
{
	out = ConceptCorpus{};
	out.description = description;
	out.author_note = "written by model from description";
	if (!gen_fn) {
		fit_detail::set_err(err, "generation runner is required for corpus synthesis");
		return -EINVAL;
	}
	const uint32_t want = std::max<uint32_t>(4u, std::min<uint32_t>(n_pairs, 32u));
	const Tokenizer &tok = eng.tokenizer();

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
			fit_detail::set_err(err, "corpus synthesis cancelled");
			return -ECANCELED;
		}
		const std::string &seed = kSeeds[i % kSeeds.size()];
		const std::string pos_p = "Answer the following prompt with strong '" +
		                          concept_name + "' (" + description + "):\n" + seed + "\n";
		const std::string neg_p =
			"Answer the following prompt in a plain, neutral tone:\n" + seed + "\n";

		auto run_one = [&](const std::string &p, std::string &ans) -> int {
			GenerateRequest req;
			req.prompt_ids = tok.encode(p, false);
			req.max_tokens = 40u;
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
