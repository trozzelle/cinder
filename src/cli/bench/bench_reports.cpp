/*
 * Cinder CLI: src/cli/bench/bench_reports.cpp
 *
 * Baseline loading/diffing and JSON, Markdown, and CSV formatters for `cinder bench`.
 */

#include "cli/cinder_bench.h"
#include "cli/bench/internal/bench_internal.h"
#include "base/json.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cinder::cli
{
namespace
{

using bench_detail::driver_kind_name;
using bench_detail::fmt_fixed;
using bench_detail::set_err;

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
		return std::to_string(target) + " (" +
		       std::to_string(static_cast<uint64_t>(std::llround(actual_mean))) + ")";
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
	obj["mean"] = s.mean;
	obj["stddev"] = s.stddev;
	obj["p50"] = s.p50;
	obj["p95"] = s.p95;
	obj["min"] = s.min;
	obj["max"] = s.max;
	return obj;
}

} /* namespace */

int load_bench_baseline_json(std::string_view json_text, std::vector<BaselineEntry> &out,
                             std::string *err)
{
	out.clear();
	JsonValue root;
	std::string perr;
	if (json_parse(std::string(json_text), root, &perr) != 0 || !root.is_object()) {
		set_err(err, "baseline is not valid JSON" +
		                     (perr.empty() ? std::string() : (": " + perr)));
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
		if (const JsonValue *st = item.find("status");
		    st && st->is_string() && st->as_string() != "ok")
			continue;
		const JsonValue *mode = item.find("mode");
		const JsonValue *kv = item.find("kv_type");
		const JsonValue *tp = item.find("target_prompt_tokens");
		const JsonValue *tg = item.find("target_gen_tokens");
		const JsonValue *conc = item.find("concurrency");
		if (!mode || !mode->is_string() || !kv || !kv->is_string() || !tp ||
		    !tp->is_number() || !tg || !tg->is_number() || !conc || !conc->is_number()) {
			continue;
		}
		BaselineEntry e;
		e.key.mode = mode->as_string();
		e.key.kv_type = kv->as_string();
		e.key.target_prompt_tokens = static_cast<uint32_t>(tp->as_int(0));
		e.key.target_gen_tokens = static_cast<uint32_t>(tg->as_int(0));
		e.key.concurrency = static_cast<uint32_t>(conc->as_int(1));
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
			r.mode,        r.kv_type,    r.target_prompt_tokens, r.target_gen_tokens,
			r.concurrency, r.warm_prefix};
		for (const auto &b : baseline) {
			if (b.key == k) {
				r.baseline.matched = true;
				if (b.prefill_tok_s_mean > 0.0 && r.prefill_tok_s.mean > 0.0) {
					r.baseline.has_prefill = true;
					r.baseline.prefill_pct =
						(r.prefill_tok_s.mean - b.prefill_tok_s_mean) /
						b.prefill_tok_s_mean * 100.0;
				}
				if (b.decode_tok_s_mean > 0.0 && r.decode_tok_s.mean > 0.0) {
					r.baseline.has_decode = true;
					r.baseline.decode_pct =
						(r.decode_tok_s.mean - b.decode_tok_s_mean) /
						b.decode_tok_s_mean * 100.0;
				}
				if (b.ttft_ms_mean > 0.0 && r.ttft_ms.mean > 0.0) {
					r.baseline.has_ttft = true;
					r.baseline.ttft_pct = (r.ttft_ms.mean - b.ttft_ms_mean) /
					                      b.ttft_ms_mean * 100.0;
				}
				break;
			}
		}
	}
}

std::string format_bench_json(const BenchReport &report)
{
	JsonValue root = JsonValue::make_object();
	root["schema"] = report.schema;
	root["timestamp_utc"] = report.timestamp_utc;
	root["cinder_version"] = report.cinder_version;
	root["driver"] = driver_kind_name(report.driver);
	root["warm_prefix"] = report.warm_prefix;
	root["warmup"] = static_cast<int64_t>(report.warmup);
	root["repeats"] = static_cast<int64_t>(report.repeats);

	JsonValue host = JsonValue::make_object();
	host["cpu"] = report.host.cpu;
	host["ram_bytes"] = static_cast<int64_t>(report.host.ram_bytes);
	root["host"] = std::move(host);

	JsonValue model = JsonValue::make_object();
	model["id"] = report.model.id;
	model["path"] = report.model.path;
	model["arch"] = report.model.arch;
	model["file_size_bytes"] = static_cast<int64_t>(report.model.file_size_bytes);
	root["model"] = std::move(model);

	if (report.has_gpu) {
		JsonValue gpu = JsonValue::make_object();
		gpu["product_name"] = report.gpu.product_name;
		gpu["gfx_target"] = report.gpu.gfx_target;
		if (report.gpu.has_mem) {
			gpu["vram_used_bytes"] = static_cast<int64_t>(report.gpu.vram_used_bytes);
			gpu["vram_total_bytes"] = static_cast<int64_t>(report.gpu.vram_total_bytes);
		}
		if (report.gpu.has_temp)
			gpu["gpu_temp_c"] = report.gpu.gpu_temp_c;
		root["gpu"] = std::move(gpu);
	}

	JsonValue arr = JsonValue::make_array();
	for (const auto &r : report.results) {
		JsonValue item = JsonValue::make_object();
		item["mode"] = r.mode;
		item["resolved_mode"] = r.resolved_mode;
		if (!r.fit_reason.empty())
			item["fit_reason"] = r.fit_reason;
		item["kv_type"] = r.kv_type;
		item["target_prompt_tokens"] = static_cast<int64_t>(r.target_prompt_tokens);
		item["target_gen_tokens"] = static_cast<int64_t>(r.target_gen_tokens);
		item["concurrency"] = static_cast<int64_t>(r.concurrency);
		item["warm_prefix"] = r.warm_prefix;
		item["actual_prompt_tokens_mean"] = r.actual_prompt_tokens_mean;
		item["actual_gen_tokens_mean"] = r.actual_gen_tokens_mean;
		item["ttft_ms"] = stats_to_json(r.ttft_ms);
		item["prefill_tok_s"] = stats_to_json(r.prefill_tok_s);
		item["decode_tok_s"] = stats_to_json(r.decode_tok_s);
		item["agg_decode_tok_s"] = stats_to_json(r.agg_decode_tok_s);
		if (r.has_zero_copy)
			item["zero_copy"] = r.zero_copy;
		if (r.has_infer_metrics) {
			JsonValue im = JsonValue::make_object();
			im["handoff_us"] = stats_to_json(r.handoff_us);
			im["state_transfer_ms"] = stats_to_json(r.state_transfer_ms);
			im["spec_accept_rate"] = stats_to_json(r.spec_accept_rate);
			item["infer_metrics"] = std::move(im);
		}
		if (r.baseline.matched) {
			JsonValue bd = JsonValue::make_object();
			bd["prefill_pct"] = r.baseline.has_prefill
			                            ? JsonValue(r.baseline.prefill_pct)
			                            : JsonValue(nullptr);
			bd["decode_pct"] = r.baseline.has_decode ? JsonValue(r.baseline.decode_pct)
			                                         : JsonValue(nullptr);
			bd["ttft_pct"] = r.baseline.has_ttft ? JsonValue(r.baseline.ttft_pct)
			                                     : JsonValue(nullptr);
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
	const std::string model_label =
		!report.model.id.empty() ? report.model.id : report.model.path;
	oss << "Cinder Bench (" << (report.cinder_version.empty() ? "dev" : report.cinder_version)
	    << ") | Driver: " << driver_kind_name(report.driver)
	    << " | Prefill: " << (report.warm_prefix ? "warm-prefix" : "cold")
	    << " | Warmup: " << report.warmup << ", Repeats: " << report.repeats << "\n";
	if (!model_label.empty()) {
		oss << "Model: " << model_label;
		if (!report.model.arch.empty())
			oss << " (" << report.model.arch << ")";
		if (report.model.file_size_bytes > 0u) {
			const double gb = static_cast<double>(report.model.file_size_bytes) /
			                  (1024.0 * 1024.0 * 1024.0);
			oss << " [" << fmt_fixed(gb, 2) << " GiB]";
		}
		oss << "\n";
	}
	if (!report.host.cpu.empty() || report.host.ram_bytes > 0u) {
		oss << "Host: " << (report.host.cpu.empty() ? "Apple Silicon" : report.host.cpu);
		if (report.host.ram_bytes > 0u) {
			const double ram_gb = static_cast<double>(report.host.ram_bytes) /
			                      (1024.0 * 1024.0 * 1024.0);
			oss << " (" << fmt_fixed(ram_gb, 0) << " GiB RAM)";
		}
		if (report.has_gpu && !report.gpu.product_name.empty()) {
			oss << " | eGPU: " << report.gpu.product_name;
			if (!report.gpu.gfx_target.empty())
				oss << " (" << report.gpu.gfx_target << ")";
			if (report.gpu.has_mem && report.gpu.vram_total_bytes > 0u) {
				const double used_gb =
					static_cast<double>(report.gpu.vram_used_bytes) /
					(1024.0 * 1024.0 * 1024.0);
				const double total_gb =
					static_cast<double>(report.gpu.vram_total_bytes) /
					(1024.0 * 1024.0 * 1024.0);
				oss << " " << fmt_fixed(used_gb, 1) << "/" << fmt_fixed(total_gb, 1)
				    << " GiB";
			}
			if (report.gpu.has_temp)
				oss << " " << fmt_fixed(report.gpu.gpu_temp_c, 0) << "C";
		}
		oss << "\n";
	}
	oss << "\n";

	const bool show_infer = (report.driver == BenchDriverKind::Infer);
	const bool show_base = report.has_baseline;

	std::vector<std::string> headers = {
		"Mode",       "KV",        "Prompt",          "Gen",
		"Conc",       "TTFT (ms)", "Prefill (tok/s)", "Decode (tok/s)",
		"Agg (tok/s)"};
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
				row.push_back(r.has_infer_metrics ? fmt_fixed(r.handoff_us.mean, 1)
				                                  : "-");
				row.push_back(r.has_infer_metrics
				                      ? fmt_fixed(r.state_transfer_ms.mean, 2)
				                      : "-");
				row.push_back(r.has_infer_metrics
				                      ? fmt_fixed(r.spec_accept_rate.mean, 3)
				                      : "-");
			}
			if (show_base) {
				row.push_back(fmt_delta_pct(r.baseline.has_prefill,
				                            r.baseline.prefill_pct));
				row.push_back(fmt_delta_pct(r.baseline.has_decode,
				                            r.baseline.decode_pct));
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
			const size_t dw = display_width(cells_row[c]);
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
	oss << "mode,resolved_mode,kv_type,target_prompt_tokens,target_gen_tokens,concurrency,warm_"
	       "prefix,"
	       "actual_prompt_tokens_mean,actual_gen_tokens_mean,"
	       "ttft_ms_mean,ttft_ms_stddev,ttft_ms_p50,ttft_ms_p95,"
	       "prefill_tok_s_mean,prefill_tok_s_stddev,"
	       "decode_tok_s_mean,decode_tok_s_stddev,"
	       "agg_decode_tok_s_mean,agg_decode_tok_s_stddev,"
	       "handoff_us_mean,state_transfer_ms_mean,spec_accept_rate_mean,"
	       "baseline_prefill_pct,baseline_decode_pct,baseline_ttft_pct,status,error\n";

	for (const auto &r : report.results) {
		oss << csv_escape(r.mode) << "," << csv_escape(r.resolved_mode) << ","
		    << csv_escape(r.kv_type) << "," << r.target_prompt_tokens << ","
		    << r.target_gen_tokens << "," << r.concurrency << ","
		    << (r.warm_prefix ? "true" : "false") << ","
		    << fmt_fixed(r.actual_prompt_tokens_mean, 2) << ","
		    << fmt_fixed(r.actual_gen_tokens_mean, 2) << "," << fmt_fixed(r.ttft_ms.mean, 3)
		    << "," << fmt_fixed(r.ttft_ms.stddev, 3) << "," << fmt_fixed(r.ttft_ms.p50, 3)
		    << "," << fmt_fixed(r.ttft_ms.p95, 3) << ","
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
		    << (r.baseline.has_decode ? fmt_fixed(r.baseline.decode_pct, 2) : "") << ","
		    << (r.baseline.has_ttft ? fmt_fixed(r.baseline.ttft_pct, 2) : "") << ","
		    << csv_escape(r.status) << "," << csv_escape(r.error) << "\n";
	}
	return oss.str();
}

} /* namespace cinder::cli */
