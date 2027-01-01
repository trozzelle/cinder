/*
 * Cinder CLI: cli/scope/cli_scope_inspect.cpp
 *
 * `cinder scope traces`, `experts`, and `import` handlers plus shared
 * JSON/table renderers for concepts, J-lens status, and jobs.
 */
#include "cli/cinder_scope.h"
#include "cli/scope/internal/cli_scope_internal.h"
#include "base/json.h"
#include "scope/store/scope_store.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace cinder::cli
{

using scope_detail::print_scope_usage;
using scope_detail::url_encode;

int cmd_scope_traces(const ScopeTracesArgs &args)
{
	if (args.help) {
		print_scope_usage();
		return 0;
	}

	cinder::scope::ScopeStore store;
	std::string err;
	if (store.open(cinder::scope::default_scope_dir(), &err) != 0) {
		std::fprintf(stderr, "cinder scope traces: failed to open scope store: %s\n",
		             err.c_str());
		return 1;
	}

	if (args.action == ScopeTracesAction::List) {
		auto rows = store.list_traces(args.model, args.limit);
		if (args.json) {
			cinder::JsonValue::Array arr;
			for (const auto &r : rows) {
				cinder::JsonValue::Object o;
				o["trace_id"] = cinder::JsonValue(r.trace_id);
				o["rid"] = cinder::JsonValue(r.rid);
				o["client_id"] = cinder::JsonValue(r.client_id);
				o["model_id"] = cinder::JsonValue(r.model_id);
				o["checkpoint_id"] = cinder::JsonValue(r.checkpoint_id);
				o["created_at"] =
					cinder::JsonValue(static_cast<int64_t>(r.created_at));
				o["prompt_count"] =
					cinder::JsonValue(static_cast<int64_t>(r.prompt_count));
				o["reply_count"] =
					cinder::JsonValue(static_cast<int64_t>(r.reply_count));
				o["n_moe_layers"] =
					cinder::JsonValue(static_cast<int64_t>(r.n_moe_layers));
				o["expert_k"] = cinder::JsonValue(static_cast<int64_t>(r.expert_k));
				o["lens_step"] =
					cinder::JsonValue(static_cast<int64_t>(r.lens_step));
				o["decode_tps"] = cinder::JsonValue(r.decode_tps);
				arr.push_back(cinder::JsonValue(std::move(o)));
			}
			std::printf(
				"%s\n",
				cinder::json_stringify(cinder::JsonValue(std::move(arr))).c_str());
			return 0;
		}
		if (rows.empty()) {
			std::printf("No traces found.\n");
			return 0;
		}
		std::printf("%-20s  %-28s  %6s  %6s  %9s  %8s\n", "ID", "MODEL", "TOKENS", "MOE",
		            "LENS_STEP", "TPS");
		for (const auto &r : rows) {
			std::string moe = (r.n_moe_layers > 0u) ? (std::to_string(r.n_moe_layers) +
			                                           "x" + std::to_string(r.expert_k))
			                                        : "-";
			std::printf("%-20s  %-28s  %6u  %6s  %9d  %8.1f\n", r.trace_id.c_str(),
			            r.model_id.c_str(), r.reply_count, moe.c_str(), r.lens_step,
			            r.decode_tps);
		}
		return 0;
	}

	if (args.action == ScopeTracesAction::Show) {
		cinder::scope::ScopeTraceRecord r;
		int rc = store.get_trace(args.trace_id, r);
		if (rc != 0) {
			std::fprintf(stderr, "cinder scope traces show: trace '%s' not found\n",
			             args.trace_id.c_str());
			return 1;
		}
		if (args.json) {
			cinder::JsonValue::Object o;
			o["trace_id"] = cinder::JsonValue(r.trace_id);
			o["rid"] = cinder::JsonValue(r.rid);
			o["client_id"] = cinder::JsonValue(r.client_id);
			o["model_id"] = cinder::JsonValue(r.model_id);
			o["checkpoint_id"] = cinder::JsonValue(r.checkpoint_id);
			o["created_at"] = cinder::JsonValue(static_cast<int64_t>(r.created_at));
			o["prompt_count"] = cinder::JsonValue(static_cast<int64_t>(r.prompt_count));
			o["reply_count"] = cinder::JsonValue(static_cast<int64_t>(r.reply_count));
			o["capped_at"] = cinder::JsonValue(static_cast<int64_t>(r.capped_at));
			o["steer_label"] = cinder::JsonValue(r.steer_label);
			o["edit_of"] = cinder::JsonValue(r.edit_of);
			o["edit_at"] = cinder::JsonValue(static_cast<int64_t>(r.edit_at));
			o["routing_file"] = cinder::JsonValue(r.routing_file);
			o["n_moe_layers"] = cinder::JsonValue(static_cast<int64_t>(r.n_moe_layers));
			o["expert_k"] = cinder::JsonValue(static_cast<int64_t>(r.expert_k));
			o["lens_step"] = cinder::JsonValue(static_cast<int64_t>(r.lens_step));
			o["decode_tps"] = cinder::JsonValue(r.decode_tps);
			std::printf(
				"%s\n",
				cinder::json_stringify(cinder::JsonValue(std::move(o))).c_str());
			return 0;
		}
		std::printf("trace_id:      %s\n", r.trace_id.c_str());
		if (!r.rid.empty())
			std::printf("rid:           %s\n", r.rid.c_str());
		std::printf("model_id:      %s\n", r.model_id.c_str());
		if (!r.checkpoint_id.empty())
			std::printf("checkpoint_id: %s\n", r.checkpoint_id.c_str());
		if (!r.client_id.empty())
			std::printf("client_id:     %s\n", r.client_id.c_str());
		std::printf("prompt_tokens: %zu\n", r.prompt_tokens.size());
		std::printf("reply_tokens:  %u\n", r.reply_count);
		std::printf("lens_step:     %d\n", r.lens_step);
		std::printf("decode_tps:    %.2f\n", r.decode_tps);
		std::printf("moe:           %u layers, top-%u\n", r.n_moe_layers, r.expert_k);
		if (!r.routing_file.empty())
			std::printf("routing_file:  %s\n", r.routing_file.c_str());
		return 0;
	}

	/* Rm */
	int rc = store.delete_trace(args.trace_id, &err);
	if (rc != 0) {
		std::fprintf(stderr, "cinder scope traces rm: %s\n",
		             err.empty() ? std::strerror(-rc) : err.c_str());
		return 1;
	}
	std::printf("Deleted trace %s\n", args.trace_id.c_str());
	return 0;
}

int cmd_scope_experts(const ScopeExpertsArgs &args)
{
	if (args.help) {
		print_scope_usage();
		return 0;
	}

	ParsedLoopbackUrl pu;
	std::string err;
	if (parse_base_url(args.url, pu, err) != 0) {
		std::fprintf(stderr, "cinder scope experts: %s\n", err.c_str());
		return 1;
	}

	std::string path;
	if (args.action == ScopeExpertsAction::Specialists) {
		path = "/scope/api/experts/specialists?layer=" + std::to_string(args.layer);
		if (!args.model.empty())
			path += "&model=" + url_encode(args.model);
		if (!args.client.empty())
			path += "&client=" + url_encode(args.client);
	} else if (args.action == ScopeExpertsAction::Expert) {
		path = "/scope/api/experts/expert?layer=" + std::to_string(args.layer) +
		       "&e=" + std::to_string(args.expert_id);
		if (!args.model.empty())
			path += "&model=" + url_encode(args.model);
		if (!args.client.empty())
			path += "&client=" + url_encode(args.client);
	} else {
		path = "/scope/api/experts/grid?layer=" + std::to_string(args.layer);
		if (!args.model.empty())
			path += "&model=" + url_encode(args.model);
	}

	int status = 0;
	std::string body;
	int rc = http_get_loopback(pu.host, pu.port, path, 5000, status, body, &err);
	if (rc != 0) {
		std::fprintf(stderr, "cinder scope experts: request failed: %s\n", err.c_str());
		return 1;
	}

	if (status != 200) {
		std::string detail = body;
		cinder::JsonValue ej;
		if (cinder::json_parse(body, ej) == 0 && ej.is_object()) {
			if (const auto *d = ej.find("detail"); d && d->is_string())
				detail = d->as_string();
		}
		std::fprintf(stderr, "cinder scope experts: HTTP %d: %s\n", status, detail.c_str());
		return 1;
	}

	if (args.json) {
		std::printf("%s\n", body.c_str());
		return 0;
	}

	cinder::JsonValue root;
	if (cinder::json_parse(body, root) != 0 || !root.is_object()) {
		std::printf("%s\n", body.c_str());
		return 0;
	}

	if (args.action == ScopeExpertsAction::Specialists) {
		const char *against = "";
		if (const auto *a = root.find("against"); a && a->is_string())
			against = a->as_string().c_str();
		std::printf("Layer %u specialists (against=%s):\n", args.layer, against);
		if (const auto *exps = root.find("experts"); exps && exps->is_array()) {
			for (const auto &item : exps->as_array()) {
				if (!item.is_object())
					continue;
				int eid = item.find("e") ? item.find("e")->as_int(-1) : -1;
				std::printf("  E%-4d:", eid);
				if (const auto *top = item.find("top"); top && top->is_array()) {
					for (const auto &tok : top->as_array()) {
						if (tok.is_string())
							std::printf(" %s", tok.as_string().c_str());
					}
				}
				std::printf("\n");
			}
		}
	} else if (args.action == ScopeExpertsAction::Expert) {
		uint64_t n = root.find("n") ? static_cast<uint64_t>(root.find("n")->as_int(0)) : 0u;
		double share = root.find("share") ? root.find("share")->as_double(0.0) : 0.0;
		int rank = root.find("rank") ? root.find("rank")->as_int(-1) : -1;
		std::printf("Layer %u Expert %u: n=%llu share=%.4f rank=%d\n", args.layer,
		            args.expert_id, static_cast<unsigned long long>(n), share, rank);
		if (const auto *top = root.find("top");
		    top && top->is_array() && !top->as_array().empty()) {
			std::printf("  Top tokens:\n");
			for (const auto &t : top->as_array()) {
				std::string txt;
				double lift = 0.0;
				int64_t cnt = 0;
				if (t.is_array() && t.as_array().size() >= 3u) {
					const auto &arr = t.as_array();
					if (arr[0].is_string())
						txt = arr[0].as_string();
					lift = arr[1].as_double(0.0);
					cnt = arr[2].as_int(0);
				} else if (t.is_object()) {
					txt = t.find("text") ? t.find("text")->as_string() : "";
					lift = t.find("lift") ? t.find("lift")->as_double(0.0)
					                      : 0.0;
					cnt = t.find("count") ? t.find("count")->as_int(0) : 0;
				} else {
					continue;
				}
				std::printf("    %-16s lift=%.2f count=%lld\n", txt.c_str(), lift,
				            static_cast<long long>(cnt));
			}
		}
	} else {
		int cols = root.find("cols") ? root.find("cols")->as_int(0) : 0;
		int rows = root.find("rows") ? root.find("rows")->as_int(0) : 0;
		int num_e = root.find("num_experts") ? root.find("num_experts")->as_int(0) : 0;
		int toks = root.find("sample_tokens") ? root.find("sample_tokens")->as_int(0) : 0;
		std::printf("Layer %u expert grid: %dx%d (%d experts, %d sample tokens)\n",
		            args.layer, cols, rows, num_e, toks);
	}
	return 0;
}

int cmd_scope_import(const ScopeImportArgs &args)
{
	if (args.help) {
		print_scope_usage();
		return 0;
	}

	cinder::scope::ScopeStore store;
	std::string err;
	if (store.open(cinder::scope::default_scope_dir(), &err) != 0) {
		std::fprintf(stderr, "cinder scope import: failed to open scope store: %s\n",
		             err.c_str());
		return 1;
	}

	uint32_t n_layers = args.n_layers;
	uint32_t d_model = args.d_model;
	if (n_layers == 0u || d_model == 0u) {
		cinder::scope::ScopeModelRecord rec;
		if (store.get_model(args.model, rec) != 0 || rec.n_layers == 0u ||
		    rec.d_model == 0u) {
			std::fprintf(stderr,
			             "cinder scope import: model '%s' not registered; pass "
			             "--layers and --d-model\n",
			             args.model.c_str());
			return 1;
		}
		if (n_layers == 0u)
			n_layers = rec.n_layers;
		if (d_model == 0u)
			d_model = rec.d_model;
	}

	cinder::scope::MetalscopeImportReport report;
	int rc = store.import_from_metalscope(args.metalscope_dir, args.model, n_layers, d_model,
	                                      report, &err);
	if (rc != 0) {
		std::fprintf(stderr, "cinder scope import: %s\n",
		             err.empty() ? std::strerror(-rc) : err.c_str());
		return 1;
	}

	cinder::scope::ScopeModelRecord existing;
	if (store.get_model(args.model, existing) != 0) {
		cinder::scope::ScopeModelRecord reg;
		reg.model_id = args.model;
		reg.checkpoint_id = args.model;
		reg.n_layers = n_layers;
		reg.d_model = d_model;
		std::string uerr;
		if (store.upsert_model(reg, &uerr) != 0)
			report.warnings.push_back(
				"imported artifacts but failed to register model metadata: " +
				uerr);
	}

	if (args.json) {
		cinder::JsonValue::Object o;
		o["model"] = cinder::JsonValue(args.model);
		o["lenses_imported"] =
			cinder::JsonValue(static_cast<int64_t>(report.lenses_imported));
		o["concepts_imported"] =
			cinder::JsonValue(static_cast<int64_t>(report.concepts_imported));
		o["skipped"] = cinder::JsonValue(static_cast<int64_t>(report.skipped));
		cinder::JsonValue::Array warns;
		for (const auto &w : report.warnings)
			warns.push_back(cinder::JsonValue(w));
		o["warnings"] = cinder::JsonValue(std::move(warns));
		std::printf("%s\n",
		            cinder::json_stringify(cinder::JsonValue(std::move(o))).c_str());
		return 0;
	}

	std::printf("Imported for %s: %u lenses, %u concepts (%u skipped)\n", args.model.c_str(),
	            report.lenses_imported, report.concepts_imported, report.skipped);
	for (const auto &w : report.warnings)
		std::fprintf(stderr, "  warning: %s\n", w.c_str());
	return 0;
}

namespace scope_detail
{

int render_concepts_output(const std::string &raw_json, bool json_out, const char *cmd_label)
{
	if (json_out) {
		std::printf("%s\n", raw_json.c_str());
		return 0;
	}
	cinder::JsonValue root;
	if (cinder::json_parse(raw_json, root) != 0 || !root.is_object()) {
		std::fprintf(stderr, "%s: invalid JSON response from server\n", cmd_label);
		return 1;
	}
	std::string model;
	if (const cinder::JsonValue *mv = root.find("model"); mv && mv->is_string())
		model = mv->as_string();
	const cinder::JsonValue *carr = root.find("concepts");
	if (!carr || !carr->is_array() || carr->as_array().empty()) {
		if (!model.empty())
			std::printf("No concepts found for %s.\n", model.c_str());
		else
			std::printf("No concepts found.\n");
		return 0;
	}
	std::printf("%-20s  %-10s  %-10s  %s\n", "NAME", "STEER", "CALIBRATED", "DESCRIPTION");
	for (const auto &c : carr->as_array()) {
		if (!c.is_object())
			continue;
		std::string name = (c.find("name") && c.find("name")->is_string())
		                           ? c.find("name")->as_string()
		                           : "";
		std::string desc = (c.find("description") && c.find("description")->is_string())
		                           ? c.find("description")->as_string()
		                           : "";
		bool calibrated = (c.find("calibration") && c.find("calibration")->is_object());
		std::string steer_s = "-";
		if (const cinder::JsonValue *sv = c.find("steer"); sv && sv->is_object()) {
			if (const cinder::JsonValue *ok = sv->find("steerable");
			    ok && ok->is_bool())
				steer_s = ok->as_bool() ? "yes" : "no";
			else if (const cinder::JsonValue *lv = sv->find("layer");
			         lv && lv->is_number())
				steer_s = "yes";
		}
		if (const cinder::JsonValue *ev = c.find("error");
		    ev && ev->is_string() && !ev->as_string().empty())
			steer_s = "error";
		std::printf("%-20s  %-10s  %-10s  %s\n", name.c_str(), steer_s.c_str(),
		            calibrated ? "yes" : "no", desc.c_str());
	}
	if (const cinder::JsonValue *nv = root.find("norms_note");
	    nv && nv->is_string() && !nv->as_string().empty())
		std::printf("Note: %s\n", nv->as_string().c_str());
	return 0;
}

int render_lens_status(const std::string &raw_json, bool json_out)
{
	if (json_out) {
		std::printf("%s\n", raw_json.c_str());
		return 0;
	}
	cinder::JsonValue root;
	if (cinder::json_parse(raw_json, root) != 0 || !root.is_object()) {
		std::fprintf(stderr, "cinder scope jlens status: invalid JSON response\n");
		return 1;
	}
	std::string model = (root.find("model") && root.find("model")->is_string())
	                            ? root.find("model")->as_string()
	                            : "";
	std::string active = "logit";
	if (const cinder::JsonValue *av = root.find("active");
	    av && av->is_string() && !av->as_string().empty()) {
		active = av->as_string();
	} else if (const cinder::JsonValue *ca = root.find("candidates"); ca && ca->is_array()) {
		for (const auto &entry : ca->as_array()) {
			if (!entry.is_object())
				continue;
			if (entry.find("in_use") && entry.find("in_use")->as_bool(false) &&
			    entry.find("name") && entry.find("name")->is_string()) {
				active = entry.find("name")->as_string();
				break;
			}
		}
	}
	std::printf("J-Lens Status%s%s\n", model.empty() ? "" : " for ", model.c_str());
	std::printf("  Active lens: %s\n", active.c_str());
	if (const cinder::JsonValue *pv = root.find("path");
	    pv && pv->is_string() && !pv->as_string().empty())
		std::printf("  Path:        %s\n", pv->as_string().c_str());
	if (const cinder::JsonValue *ca = root.find("candidates");
	    ca && ca->is_array() && !ca->as_array().empty()) {
		std::printf("  Candidates:\n");
		for (const auto &entry : ca->as_array()) {
			if (!entry.is_object())
				continue;
			std::string cname = (entry.find("name") && entry.find("name")->is_string())
			                            ? entry.find("name")->as_string()
			                            : "";
			bool in_use = entry.find("in_use") && entry.find("in_use")->as_bool(false);
			std::string why = (entry.find("why") && entry.find("why")->is_string())
			                          ? entry.find("why")->as_string()
			                          : "";
			std::printf("    %s %-28s", in_use ? "*" : " ", cname.c_str());
			if (const cinder::JsonValue *hv = entry.find("hit10");
			    hv && hv->is_number())
				std::printf("  hit@10=%.3f", hv->as_double(0.0));
			if (!why.empty())
				std::printf("  (%s)", why.c_str());
			std::printf("\n");
		}
	}
	return 0;
}

int render_jobs_output(const std::string &raw_json, bool json_out)
{
	if (json_out) {
		std::printf("%s\n", raw_json.c_str());
		return 0;
	}
	cinder::JsonValue root;
	if (cinder::json_parse(raw_json, root) != 0 || !root.is_object()) {
		std::fprintf(stderr, "cinder scope jobs: invalid JSON response\n");
		return 1;
	}
	const cinder::JsonValue *latest = root.find("latest");
	const cinder::JsonValue *jobs = root.find("jobs");
	bool has_latest = (latest && latest->is_object());
	bool has_jobs = (jobs && jobs->is_array() && !jobs->as_array().empty());

	if (!has_latest && !has_jobs) {
		std::printf("No scope jobs.\n");
		return 0;
	}

	if (has_latest) {
		std::string jid = (latest->find("job") && latest->find("job")->is_string())
		                          ? latest->find("job")->as_string()
		                          : "";
		std::string kind = (latest->find("kind") && latest->find("kind")->is_string())
		                           ? latest->find("kind")->as_string()
		                           : "";
		std::string name = (latest->find("name") && latest->find("name")->is_string())
		                           ? latest->find("name")->as_string()
		                           : "";
		std::string phase = (latest->find("phase") && latest->find("phase")->is_string())
		                            ? latest->find("phase")->as_string()
		                            : "";
		std::string outcome =
			(latest->find("outcome") && latest->find("outcome")->is_string())
				? latest->find("outcome")->as_string()
				: "running";
		double prog =
			(latest->find("progress") && latest->find("progress")->is_number())
				? std::clamp(latest->find("progress")->as_double(0.0), 0.0, 1.0)
				: 0.0;
		std::printf("Latest: %s (%s%s%s)  phase=%s  progress=%d%%  outcome=%s\n",
		            jid.c_str(), kind.c_str(), name.empty() ? "" : " ", name.c_str(),
		            phase.c_str(), static_cast<int>(std::llround(prog * 100.0)),
		            outcome.c_str());
		if (const cinder::JsonValue *ev = latest->find("error");
		    ev && ev->is_string() && !ev->as_string().empty())
			std::printf("  Error: %s\n", ev->as_string().c_str());
		if (const cinder::JsonValue *sv = latest->find("steps"); sv && sv->is_array()) {
			for (const auto &st : sv->as_array()) {
				if (!st.is_object())
					continue;
				std::string lbl =
					(st.find("label") && st.find("label")->is_string())
						? st.find("label")->as_string()
						: "";
				std::string sst =
					(st.find("status") && st.find("status")->is_string())
						? st.find("status")->as_string()
						: "";
				std::string sum =
					(st.find("summary") && st.find("summary")->is_string())
						? st.find("summary")->as_string()
						: "";
				std::string det =
					(st.find("detail") && st.find("detail")->is_string())
						? st.find("detail")->as_string()
						: "";
				std::printf("  [%-7s] %-16s", sst.c_str(), lbl.c_str());
				if (st.find("n") && st.find("n")->is_number() && st.find("total") &&
				    st.find("total")->is_number() &&
				    st.find("total")->as_int() > 0) {
					std::printf(
						" (%lld/%lld)",
						static_cast<long long>(st.find("n")->as_int()),
						static_cast<long long>(st.find("total")->as_int()));
				}
				if (!sum.empty())
					std::printf(" %s", sum.c_str());
				else if (!det.empty())
					std::printf(" %s", det.c_str());
				std::printf("\n");
			}
		}
	}

	if (has_jobs) {
		std::printf("%-20s  %-10s  %-18s  %-12s  %s\n", "JOB", "KIND", "NAME", "PHASE",
		            "OUTCOME");
		for (const auto &entry : jobs->as_array()) {
			if (!entry.is_object())
				continue;
			std::string jid = (entry.find("job") && entry.find("job")->is_string())
			                          ? entry.find("job")->as_string()
			                          : "";
			std::string kind = (entry.find("kind") && entry.find("kind")->is_string())
			                           ? entry.find("kind")->as_string()
			                           : "";
			std::string name = (entry.find("name") && entry.find("name")->is_string())
			                           ? entry.find("name")->as_string()
			                           : "";
			std::string phase =
				(entry.find("phase") && entry.find("phase")->is_string())
					? entry.find("phase")->as_string()
					: "";
			std::string outcome =
				(entry.find("outcome") && entry.find("outcome")->is_string())
					? entry.find("outcome")->as_string()
					: "running";
			std::printf("%-20s  %-10s  %-18s  %-12s  %s\n", jid.c_str(), kind.c_str(),
			            name.empty() ? "-" : name.c_str(),
			            phase.empty() ? "-" : phase.c_str(), outcome.c_str());
		}
	}
	return 0;
}

} /* namespace scope_detail */

} /* namespace cinder::cli */
