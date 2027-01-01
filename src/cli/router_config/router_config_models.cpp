/*
 * Cinder CLI: src/cli/router_config/router_config_models.cpp
 *
 * `[[models]]` table parsing and validation for `router.toml`.
 */

#include "cli/cinder_router_config.h"
#include "cli/router_config/internal/router_config_internal.h"
#include "cli/cinder_toml.h"
#include "core/engine_config.h"
#include "core/engine_options.h"
#include "core/vision_config.h"
#include "fit/model_fit.h"
#include "formats/lora.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <set>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace cinder::cli
{
namespace
{

bool parse_mode_name(const std::string &s, bool &is_auto, FitExecMode &m)
{
	is_auto = false;
	if (s == "auto") {
		is_auto = true;
		return true;
	}
	return cinder::parse_exec_mode(s, m) && m != ExecMode::SingleCuda;
}

bool parse_router_gpu_name(const std::string &s, GpuChoice &out)
{
	return cinder::parse_backend_kind(s, out) && out != BackendKind::Cuda;
}

bool parse_draft_mode_str(const std::string &s, std::string &out)
{
	DraftMode dm{};
	if (!cinder::parse_draft_mode_name(s, dm) || dm == DraftMode::Ngram)
		return false;
	out = s;
	return true;
}

bool parse_matmul_name(const std::string &s, std::string &out)
{
	MatmulPath parsed{};
	if (!cinder::parse_matmul_path_name(s, parsed))
		return false;
	out = s;
	return true;
}

bool parse_reasoning_name(const std::string &s, std::string &out)
{
	if (s != "auto" && s != "deepseek" && s != "none")
		return false;
	out = s;
	return true;
}

} /* namespace */

namespace router_cfg_detail
{

int parse_model_entry(const Diag &d, const TomlTable &t, const LoadCtx &ctx, RouteLines &routes,
                      RouterModelConfig &m)
{
	m.line = t.line;
	if (int rc = reject_unknown_keys(d, t,
	                                 {"id",
	                                  "model",
	                                  "aliases",
	                                  "mode",
	                                  "auto_policy",
	                                  "auto_disagg",
	                                  "role",
	                                  "pin",
	                                  "idle_ttl",
	                                  "context_len",
	                                  "weights",
	                                  "loras",
	                                  "kv_type",
	                                  "kv_type_k",
	                                  "kv_type_v",
	                                  "max_batch_size",
	                                  "prefix_cache_mb",
	                                  "prefix_cache_slots",
	                                  "prefix_cache_disk",
	                                  "kv_pool_grow",
	                                  "kv_swap_disk",
	                                  "cache_history_spacing",
	                                  "split_layer",
	                                  "expert_ratio",
	                                  "moe_cache_gb",
	                                  "moe_cache_slots",
	                                  "moe_cold_tier",
	                                  "first_gpu",
	                                  "second_gpu",
	                                  "prefill_gpu",
	                                  "decode_gpu",
	                                  "pd_min_prompt_tokens",
	                                  "draft_model",
	                                  "mtp_model",
	                                  "dflash2_model",
	                                  "eagle3_model",
	                                  "mmproj",
	                                  "vision_gpu",
	                                  "allow_image_urls",
	                                  "max_pdf_pages",
	                                  "pdf_dpi",
	                                  "video_fps",
	                                  "max_video_frames",
	                                  "max_video_bytes",
	                                  "max_audio_bytes",
	                                  "max_audio_seconds",
	                                  "max_tts_chars",
	                                  "max_tts_seconds",
	                                  "gpu_watchdog_sec",
	                                  "draft_mode",
	                                  "draft_tokens",
	                                  "matmul_path",
	                                  "reasoning_format",
	                                  "default_enable_thinking",
	                                  "hip_vram_budget_gb",
	                                  "metal_vram_budget_gb",
	                                  "extra_args",
	                                  "profiles"},
	                                 "[[models]]"))
		return rc;

	bool present = false;
	if (int rc = get_string(d, t, "id", m.id, present))
		return rc;
	if (!present)
		return d.fail(t.line, "[[models]] entry is missing required key 'id'");
	if (int rc = get_string(d, t, "model", m.model, present))
		return rc;
	if (!present)
		return d.fail(t.line, "[[models]] entry is missing required key 'model'");

	/* Identity: id, aliases and every `<name>:<profile>` must be unique across the whole file. */
	const int id_line = t.find("id")->line;
	if (!valid_name(m.id))
		return d.fail(id_line, "invalid model name '" + shorten(m.id) + "': " + kNameRule);
	if (int rc = register_name(d, routes, m.id, id_line))
		return rc;

	if (const TomlValue *av = t.find("aliases")) {
		if (!av->is_array())
			return d.fail(av->line, "'aliases' must be an array of strings");
		for (const auto &a : av->items) {
			if (!a.is_string())
				return d.fail(av->line, "'aliases' must be an array of strings");
			if (!valid_name(a.str))
				return d.fail(av->line, "invalid model name '" + shorten(a.str) +
				                                "': " + kNameRule);
			if (int rc = register_name(d, routes, a.str, av->line))
				return rc;
			m.aliases.push_back(a.str);
		}
	}

	/* Placement and lifecycle. */
	if (const TomlValue *mv = t.find("mode")) {
		bool is_auto = false;
		if (!mv->is_string() || !parse_mode_name(mv->str, is_auto, m.mode)) {
			return d.fail(mv->line, "'mode' must be auto, single-cpu, single-metal, "
			                        "single-hip, layer-split, expert-split, "
			                        "speculative, prefill-decode or prefill-accel");
		}
		m.mode_auto = is_auto;
	}
	{
		AutoPolicy pol{};
		bool has = false;
		if (int rc = get_enum(d, t, "auto_policy", kAutoPolicyExpect,
		                      cinder::parse_auto_policy_name, pol, has))
			return rc;
		if (has)
			m.auto_policy = pol;
	}
	{
		bool ad = false;
		bool has_ad = false;
		if (int rc = get_bool(d, t, "auto_disagg", ad, has_ad))
			return rc;
		if (has_ad)
			m.auto_disagg = ad;
	}
	{
		RouterModelRole role = RouterModelRole::Auto;
		bool has = false;
		if (int rc = get_enum(d, t, "role", "auto, chat, embed, rerank, stt or tts",
		                      parse_router_role, role, has))
			return rc;
		if (has)
			m.role = role;
	}
	{
		bool pin = false;
		if (int rc = get_bool(d, t, "pin", pin, present))
			return rc;
		m.pin = present && pin;
		uint32_t ttl = 0u;
		if (int rc = get_duration(d, t, "idle_ttl", ttl, present))
			return rc;
		if (present)
			m.idle_ttl_sec = ttl;
	}

	/* Engine options (scalar ranges and enum parsers backed by EngineOptionSpec). */
	if (const TomlValue *cv = t.find("context_len")) {
		const EngineOptionSpec *ctx_spec = find_engine_option_spec("--context-len");
		if (cv->is_string() && cv->str == "auto") {
			m.context_len = 0u;
		} else if (cv->is_int() && ctx_spec && check_option_int_bounds(*ctx_spec, cv->i)) {
			m.context_len = static_cast<uint32_t>(cv->i);
		} else {
			return d.fail(cv->line,
			              "'context_len' must be \"auto\" or an integer between " +
			                      std::to_string(ctx_spec->int_bounds.min_val) +
			                      " and " +
			                      std::to_string(ctx_spec->int_bounds.max_val));
		}
	}
	{
		KvCacheType both{};
		KvCacheType k{};
		KvCacheType v{};
		bool has_both = false;
		bool has_k = false;
		bool has_v = false;
		constexpr const char *kKvExpect = "f16, bf16, f8_e4m3, fp8, q8_0, q4_0, tq4 or tq3";
		if (int rc = get_enum(d, t, "kv_type", kKvExpect, cinder::parse_kv_cache_type, both,
		                      has_both))
			return rc;
		if (int rc = get_enum(d, t, "kv_type_k", kKvExpect, cinder::parse_kv_cache_type, k,
		                      has_k))
			return rc;
		if (int rc = get_enum(d, t, "kv_type_v", kKvExpect, cinder::parse_kv_cache_type, v,
		                      has_v))
			return rc;
		if (has_k)
			m.kv_type_k = k;
		else if (has_both)
			m.kv_type_k = both;
		if (has_v)
			m.kv_type_v = v;
		else if (has_both)
			m.kv_type_v = both;
	}
	{
		struct ModelUintBinding {
			const char *key;
			const char *flag;
			std::optional<uint32_t> RouterModelConfig::*field;
		};
		static constexpr ModelUintBinding kUintBindings[] = {
			{"max_batch_size", "--max-batch-size", &RouterModelConfig::max_batch_size},
			{"prefix_cache_mb", "--prefix-cache-mb",
		         &RouterModelConfig::prefix_cache_mb},
			{"cache_history_spacing", "--cache-history-spacing",
		         &RouterModelConfig::cache_history_spacing},
			{"prefix_cache_slots", "--prefix-cache-slots",
		         &RouterModelConfig::prefix_cache_slots},
			{"split_layer", "--split-layer", &RouterModelConfig::split_layer},
			{"pd_min_prompt_tokens", "--pd-min-prompt-tokens",
		         &RouterModelConfig::pd_min_prompt_tokens},
			{"draft_tokens", "--draft-tokens", &RouterModelConfig::draft_tokens},
			{"moe_cache_slots", "--moe-cache-slots",
		         &RouterModelConfig::moe_cache_slots},
			{"gpu_watchdog_sec", "--gpu-watchdog-sec",
		         &RouterModelConfig::gpu_watchdog_sec},
			{"max_pdf_pages", "--max-pdf-pages", &RouterModelConfig::max_pdf_pages},
			{"pdf_dpi", "--pdf-dpi", &RouterModelConfig::pdf_dpi},
			{"max_video_frames", "--max-video-frames",
		         &RouterModelConfig::max_video_frames},
			{"max_video_bytes", "--max-video-bytes",
		         &RouterModelConfig::max_video_bytes},
			{"max_audio_bytes", "--max-audio-bytes",
		         &RouterModelConfig::max_audio_bytes},
			{"max_audio_seconds", "--max-audio-seconds",
		         &RouterModelConfig::max_audio_seconds},
			{"max_tts_chars", "--max-tts-chars", &RouterModelConfig::max_tts_chars},
			{"max_tts_seconds", "--max-tts-seconds",
		         &RouterModelConfig::max_tts_seconds},
		};
		for (const ModelUintBinding &b : kUintBindings) {
			uint32_t u = 0u;
			if (int rc = get_spec_uint(d, t, b.key, b.flag, u, present))
				return rc;
			if (present)
				m.*(b.field) = u;
		}

		struct ModelDoubleBinding {
			const char *key;
			const char *flag;
			std::optional<double> RouterModelConfig::*field;
		};
		static constexpr ModelDoubleBinding kDoubleBindings[] = {
			{"expert_ratio", "--expert-ratio", &RouterModelConfig::expert_ratio},
			{"video_fps", "--video-fps", &RouterModelConfig::video_fps},
		};
		for (const ModelDoubleBinding &b : kDoubleBindings) {
			double x = 0.0;
			if (int rc = get_spec_double(d, t, b.key, b.flag, x, present))
				return rc;
			if (present)
				m.*(b.field) = x;
		}
		double x = 0.0;
		if (int rc = get_double(d, t, "hip_vram_budget_gb", 0.0, 1048576.0, x, present))
			return rc;
		if (present)
			m.hip_vram_budget_gb = x;
		if (int rc = get_double(d, t, "metal_vram_budget_gb", 0.0, 1048576.0, x, present))
			return rc;
		if (present)
			m.metal_vram_budget_gb = x;
		if (int rc = get_double(d, t, "moe_cache_gb", 0.0, 1048576.0, x, present))
			return rc;
		if (present)
			m.moe_cache_gb = x;

		struct ModelBoolBinding {
			const char *key;
			std::optional<bool> RouterModelConfig::*field;
		};
		static constexpr ModelBoolBinding kBoolBindings[] = {
			{"prefix_cache_disk", &RouterModelConfig::prefix_cache_disk},
			{"kv_pool_grow", &RouterModelConfig::kv_pool_grow},
			{"kv_swap_disk", &RouterModelConfig::kv_swap_disk},
			{"default_enable_thinking", &RouterModelConfig::default_enable_thinking},
			{"allow_image_urls", &RouterModelConfig::allow_image_urls},
		};
		for (const ModelBoolBinding &b : kBoolBindings) {
			bool bv = false;
			if (int rc = get_bool(d, t, b.key, bv, present))
				return rc;
			if (present)
				m.*(b.field) = bv;
		}
	}
	{
		GpuChoice g{};
		bool has = false;
		if (int rc = get_enum(d, t, "first_gpu", "cpu, metal or hip", parse_router_gpu_name,
		                      g, has))
			return rc;
		if (has)
			m.first_gpu = g;
		if (int rc = get_enum(d, t, "second_gpu", "cpu, metal or hip",
		                      parse_router_gpu_name, g, has))
			return rc;
		if (has)
			m.second_gpu = g;
		if (int rc = get_enum(d, t, "prefill_gpu", "cpu, metal or hip",
		                      parse_router_gpu_name, g, has))
			return rc;
		if (has)
			m.prefill_gpu = g;
		if (int rc = get_enum(d, t, "decode_gpu", "cpu, metal or hip",
		                      parse_router_gpu_name, g, has))
			return rc;
		if (has)
			m.decode_gpu = g;
	}
	if (int rc = get_enum(d, t, "draft_mode", "external, mtp, dflash2 or eagle3",
	                      parse_draft_mode_str, m.draft_mode, present))
		return rc;
	if (int rc = get_enum(d, t, "weights", "none, auto, q8_0, fp8, q4_0, mlx8, mlx4 or mxfp4",
	                      parse_weights_name, m.weights, present))
		return rc;
	if (int rc = get_enum(d, t, "moe_cold_tier", "auto, gpu-stream or cpu",
	                      parse_moe_cold_tier_str, m.moe_cold_tier, present))
		return rc;
	if (int rc = get_enum(d, t, "matmul_path", "auto, scalar, wmma or mpp", parse_matmul_name,
	                      m.matmul_path, present))
		return rc;
	if (int rc = get_enum(d, t, "reasoning_format", "auto, deepseek or none",
	                      parse_reasoning_name, m.reasoning_format, present))
		return rc;
	if (const TomlValue *vv = t.find("vision_gpu")) {
		VisionGpuChoice choice{};
		if (!vv->is_string() || !parse_vision_gpu(vv->str, choice))
			return d.fail(vv->line,
			              "'vision_gpu' must be auto, metal, hip, cpu or disabled");
		m.vision_gpu = vision_gpu_name(choice);
	}
	if (int rc = parse_extra_args(d, t, m.extra_args))
		return rc;

	/* Profiles, then their synthesized `<name>:<profile>` routes. */
	if (const TomlValue *pv = t.find("profiles")) {
		if (int rc = parse_profiles(d, *pv, m.profiles))
			return rc;
		for (const auto &p : m.profiles) {
			const int p_line = pv->table.find(p.name)->line;
			if (int rc = register_name(d, routes, m.id + ":" + p.name, p_line))
				return rc;
			for (const auto &alias : m.aliases) {
				if (int rc = register_name(d, routes, alias + ":" + p.name, p_line))
					return rc;
			}
		}
	}

	/* Read optional drafter / projector string keys and validate draft_mode consistency before
	 * touching the filesystem. */
	bool has_draft_model = false;
	bool has_mtp_model = false;
	bool has_dflash2_model = false;
	bool has_eagle3_model = false;
	bool has_mmproj = false;
	if (int rc = get_string(d, t, "draft_model", m.draft_model, has_draft_model))
		return rc;
	if (int rc = get_string(d, t, "mtp_model", m.mtp_model, has_mtp_model))
		return rc;
	if (int rc = get_string(d, t, "dflash2_model", m.dflash2_model, has_dflash2_model))
		return rc;
	if (int rc = get_string(d, t, "eagle3_model", m.eagle3_model, has_eagle3_model))
		return rc;
	if (int rc = get_string(d, t, "mmproj", m.mmproj, has_mmproj))
		return rc;

	if (has_dflash2_model && m.dflash2_model.empty())
		return d.fail(t.find("dflash2_model")->line, "'dflash2_model' must not be empty");
	if (has_eagle3_model && m.eagle3_model.empty())
		return d.fail(t.find("eagle3_model")->line, "'eagle3_model' must not be empty");
	auto validate_same_gpu_sidecar = [&](const char *mode_label) -> int {
		if (m.mode_auto || m.mode != FitExecMode::Speculative) {
			return d.fail(t.find("draft_mode")->line,
			              std::string("draft_mode = \"") + mode_label +
			                      "\" requires mode = \"speculative\"");
		}
		/* Resolve effective (target_gpu, draft_gpu) from extra_args -> first_gpu/second_gpu -> defaults. */
		EngineOptions extra_opts{};
		EngineCliState extra_state{};
		std::string bind_err;
		if (parse_bound_engine_args_with_arity(m.extra_args, extra_opts, &extra_state,
		                                       bind_err, /*stop_on_error=*/true) < 0) {
			return d.fail(t.find("extra_args")->line, bind_err);
		}
		GpuChoice eff_tg =
			extra_state.target_gpu_set
				? extra_opts.target_gpu
				: (m.first_gpu.has_value() ? *m.first_gpu : GpuChoice::Metal);
		GpuChoice eff_dg =
			extra_state.draft_gpu_set
				? extra_opts.draft_gpu
				: (m.second_gpu.has_value() ? *m.second_gpu : GpuChoice::Hip);
		if (eff_tg != eff_dg) {
			return d.fail(t.find("draft_mode")->line,
			              std::string("draft_mode = \"") + mode_label +
			                      "\" requires matching --target-gpu and --draft-gpu "
			                      "(same device)");
		}
		return 0;
	};
	if (m.draft_mode == "dflash2") {
		if (!has_dflash2_model) {
			return d.fail(t.find("draft_mode")->line,
			              "draft_mode = \"dflash2\" requires 'dflash2_model'");
		}
		if (has_draft_model && !m.draft_model.empty()) {
			return d.fail(t.find("draft_model")->line,
			              "'draft_model' cannot be used with draft_mode = \"dflash2\"");
		}
		if (has_mtp_model && !m.mtp_model.empty()) {
			return d.fail(t.find("mtp_model")->line,
			              "'mtp_model' cannot be used with draft_mode = \"dflash2\"");
		}
		if (has_eagle3_model) {
			return d.fail(
				t.find("eagle3_model")->line,
				"'eagle3_model' cannot be used with draft_mode = \"dflash2\"");
		}
		if (int rc = validate_same_gpu_sidecar("dflash2"))
			return rc;
	} else if (has_dflash2_model) {
		return d.fail(t.find("dflash2_model")->line,
		              "'dflash2_model' requires draft_mode = \"dflash2\"");
	}
	if (m.draft_mode == "eagle3") {
		if (!has_eagle3_model) {
			return d.fail(t.find("draft_mode")->line,
			              "draft_mode = \"eagle3\" requires 'eagle3_model'");
		}
		if (has_draft_model && !m.draft_model.empty()) {
			return d.fail(t.find("draft_model")->line,
			              "'draft_model' cannot be used with draft_mode = \"eagle3\"");
		}
		if (has_mtp_model && !m.mtp_model.empty()) {
			return d.fail(t.find("mtp_model")->line,
			              "'mtp_model' cannot be used with draft_mode = \"eagle3\"");
		}
		if (int rc = validate_same_gpu_sidecar("eagle3"))
			return rc;
	} else if (has_eagle3_model) {
		return d.fail(t.find("eagle3_model")->line,
		              "'eagle3_model' requires draft_mode = \"eagle3\"");
	}

	/* Finally the filesystem: the checkpoint and optional draft / MTP / DFlash2 / projector refs. */
	bool pending = false;
	if (int rc = resolve_model_ref(d, t.find("model")->line, "model", m.model, ctx,
	                               m.model_path, pending))
		return rc;
	m.pending_pull = pending;
	auto resolve_optional = [&](const char *key, const std::string &raw, std::string &resolved,
	                            bool is_present) {
		if (!is_present)
			return 0;
		if (int rc = resolve_model_ref(d, t.find(key)->line, key, raw, ctx, resolved,
		                               pending))
			return rc;
		m.pending_pull = m.pending_pull || pending;
		return 0;
	};
	if (int rc = resolve_optional("draft_model", m.draft_model, m.draft_model_path,
	                              has_draft_model))
		return rc;
	if (int rc = resolve_optional("mtp_model", m.mtp_model, m.mtp_model_path, has_mtp_model))
		return rc;
	if (int rc = resolve_optional("dflash2_model", m.dflash2_model, m.dflash2_model_path,
	                              has_dflash2_model))
		return rc;
	if (int rc = resolve_optional("eagle3_model", m.eagle3_model, m.eagle3_model_path,
	                              has_eagle3_model))
		return rc;
	if (int rc = resolve_optional("mmproj", m.mmproj, m.mmproj_path, has_mmproj))
		return rc;

	if (const TomlValue *lv = t.find("loras")) {
		if (!lv->is_array())
			return d.fail(lv->line, "loras must be an array of strings");
		std::set<std::string> seen_names;
		for (const TomlValue &el : lv->items) {
			if (!el.is_string() || el.str.empty())
				return d.fail(el.line,
				              "each entry in loras must be a non-empty string");
			LoraSpec spec{};
			std::string lerr;
			if (!parse_lora_spec(el.str, spec, &lerr))
				return d.fail(el.line,
				              "invalid loras entry '" + el.str + "': " + lerr);
			std::string resolved_path = spec.path;
			if (!resolved_path.empty() && resolved_path[0] == '~') {
				if (const char *home = std::getenv("HOME");
				    home && home[0] != '\0') {
					if (resolved_path.size() == 1u)
						resolved_path = home;
					else if (resolved_path[1] == '/')
						resolved_path = std::string(home) +
						                resolved_path.substr(1u);
				}
			} else if (!resolved_path.empty() && resolved_path[0] != '/' &&
			           !ctx.config_dir.empty()) {
				resolved_path =
					normalize_lexical(ctx.config_dir + "/" + resolved_path);
			}
			struct stat st = {};
			if (::stat(resolved_path.c_str(), &st) != 0) {
				return d.fail(el.line, "loras path not found: " + resolved_path,
				              -ENOENT);
			}
			if (!spec.name.empty()) {
				if (spec.name == "." || spec.name == "..") {
					return d.fail(el.line,
					              "loras adapter name cannot be '.' or '..'");
				}
				if (spec.name.rfind("__default_", 0u) == 0u) {
					return d.fail(el.line,
					              "loras adapter name prefix '__default_' is "
					              "reserved");
				}
				if (!seen_names.insert(spec.name).second) {
					return d.fail(el.line, "duplicate LoRA adapter name '" +
					                               spec.name + "' on model '" +
					                               m.id + "'");
				}
				if (int rc = register_name(d, routes, m.id + ":" + spec.name,
				                           el.line))
					return rc;
				for (const auto &alias : m.aliases) {
					if (int rc = register_name(
						    d, routes, alias + ":" + spec.name, el.line))
						return rc;
				}
				m.lora_names.push_back(spec.name);
			}
			char scale_buf[32];
			std::snprintf(scale_buf, sizeof(scale_buf), "%.9g",
			              static_cast<double>(spec.scale));
			std::string out_spec;
			if (!spec.name.empty())
				out_spec = spec.name + "=";
			out_spec += resolved_path;
			out_spec += ":";
			out_spec += scale_buf;
			m.loras.push_back(std::move(out_spec));
		}
	}
	return 0;
}

} /* namespace router_cfg_detail */
} /* namespace cinder::cli */
