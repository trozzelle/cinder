/*
 * Cinder unit tests: tests/test_engine_options_roundtrip.cpp
 *
 * Offline, zero-GPU verification of ADR 0005 EngineOptionSchema invariants:
 *   - Every EngineOptionSpec has a unique `--flag` starting with `--` and round-trips through
 *     find_engine_option_spec().
 *   - Every router_reserved flag is rejected in router.toml `extra_args` with its expected
 *     `router_toml_key` guidance (or router-owned diagnostic).
 *   - Table-driven router-to-child `argv` round-trip: build_child_serve_args() ->
 *     cli::try_parse_engine_flag() + cli::finalize_engine_options() with zero unrecognized
 *     flags and exact EngineOptions field round-trip across modes, KV types, cache/swap/MoE
 *     options, drafters, vision/audio/TTS limits, weights, LoRA, matmul, reasoning, VRAM
 *     budgets, calibration, and watchdog options.
 *   - Canonical enum string table round-trips for KV types, execution modes, and auto policies.
 */

#include "cli/cinder_daemon_check.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_router_config.h"
#include "cli_options.h"
#include "engine_options.h"
#include "model_fit.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace cinder;
using namespace cinder::cli;

namespace
{

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__,      \
			             #cond);                                                       \
			std::abort();                                                              \
		}                                                                                  \
	} while (0)

#define CHECK_STR(actual, expected)                                                                \
	do {                                                                                       \
		const std::string a_ = (actual);                                                   \
		const std::string e_ = (expected);                                                 \
		if (a_ != e_) {                                                                    \
			std::fprintf(stderr,                                                       \
			             "%s:%d: CHECK_STR failed: %s\n"                               \
			             "  actual:   %s\n"                                            \
			             "  expected: %s\n",                                           \
			             __FILE__, __LINE__, #actual, a_.c_str(), e_.c_str());         \
			std::abort();                                                              \
		}                                                                                  \
	} while (0)

#define CHECK_NEAR(actual, expected, eps)                                                          \
	do {                                                                                       \
		const double a_ = static_cast<double>(actual);                                     \
		const double e_ = static_cast<double>(expected);                                   \
		if (!std::isfinite(a_) || std::fabs(a_ - e_) > (eps)) {                            \
			std::fprintf(stderr,                                                       \
			             "%s:%d: CHECK_NEAR failed: %s\n"                              \
			             "  actual:   %.15g\n"                                         \
			             "  expected: %.15g\n",                                        \
			             __FILE__, __LINE__, #actual, a_, e_);                         \
			std::abort();                                                              \
		}                                                                                  \
	} while (0)

void write_file(const std::string &path, const std::string &content)
{
	std::ofstream ofs(path, std::ios::out | std::ios::trunc | std::ios::binary);
	CHECK(ofs.is_open());
	ofs << content;
	CHECK(ofs.good());
}

struct TempDir {
	std::string path;

	TempDir()
	{
		char tmpl[] = "/tmp/cinder_opts_test_XXXXXX";
		char *made = ::mkdtemp(tmpl);
		CHECK(made != nullptr);
		char *real = ::realpath(made, nullptr);
		CHECK(real != nullptr);
		path = real;
		std::free(real);
	}

	~TempDir()
	{
		if (path.rfind("/private/tmp/cinder_opts_test_", 0u) == 0u ||
		    path.rfind("/tmp/cinder_opts_test_", 0u) == 0u) {
			const std::string cmd = "rm -rf '" + path + "'";
			const int rc = std::system(cmd.c_str());
			(void)rc;
		}
	}

	std::string at(const std::string &rel) const
	{
		return path + "/" + rel;
	}
};

void test_spec_table_invariants()
{
	const auto specs = canonical_engine_option_specs();
	CHECK(!specs.empty());

	auto split_lines = [](const std::string &text) -> std::vector<std::string> {
		std::vector<std::string> lines;
		size_t start = 0u;
		while (start < text.size()) {
			const size_t nl = text.find('\n', start);
			if (nl == std::string::npos) {
				lines.push_back(text.substr(start));
				break;
			}
			lines.push_back(text.substr(start, nl - start));
			start = nl + 1u;
		}
		return lines;
	};

	const std::string infer_usage = format_engine_options_usage(EngineUsageTarget::Infer);
	const std::string serve_usage = format_engine_options_usage(EngineUsageTarget::Serve);
	CHECK(!infer_usage.empty());
	CHECK(!serve_usage.empty());
	CHECK(format_engine_options_usage() == infer_usage);

	const std::vector<std::string> infer_lines = split_lines(infer_usage);
	const std::vector<std::string> serve_lines = split_lines(serve_usage);

	auto find_flag_line = [](const std::vector<std::string> &lines,
	                         const EngineOptionSpec &spec,
	                         std::string_view expected_summary) -> std::string {
		std::string prefix = "  " + std::string(spec.flag);
		if (!spec.help_metavar.empty()) {
			prefix.push_back(' ');
			prefix.append(spec.help_metavar);
		}
		prefix.append("  ");
		for (const std::string &line : lines) {
			if (line.rfind(prefix, 0u) != 0u)
				continue;
			const size_t desc_pos = line.find_first_not_of(' ', prefix.size());
			CHECK(desc_pos != std::string::npos);
			CHECK_STR(line.substr(desc_pos), std::string(expected_summary));
			return line;
		}
		std::fprintf(stderr, "Missing structured usage line for %.*s\n",
		             static_cast<int>(spec.flag.size()), spec.flag.data());
		std::abort();
	};

	std::set<std::string_view> seen;
	for (const EngineOptionSpec &spec : specs) {
		CHECK(spec.flag.size() > 2u);
		CHECK(spec.flag.rfind("--", 0u) == 0u);
		CHECK(seen.insert(spec.flag).second);
		const EngineOptionSpec *found = find_engine_option_spec(spec.flag);
		CHECK(found == &spec);
		CHECK(!spec.help_summary.empty());
		if (spec.value_kind != OptionValueKind::Flag)
			CHECK(!spec.help_metavar.empty());
		if (spec.cli_exposed) {
			CHECK(spec.parse_cli != nullptr);
			(void)find_flag_line(infer_lines, spec, spec.help_summary);
			const std::string_view serve_summary = spec.serve_help_summary.empty()
			                                               ? spec.help_summary
			                                               : spec.serve_help_summary;
			(void)find_flag_line(serve_lines, spec, serve_summary);
		}
	}

	/* Verify binary-specific defaults and critical speculative usage notes. */
	{
		const auto *ctx_spec = find_engine_option_spec("--context-len");
		const auto *max_tok_spec = find_engine_option_spec("--max-tokens");
		const auto *pc_spec = find_engine_option_spec("--prefix-cache-slots");
		const auto *d2_spec = find_engine_option_spec("--dflash2-model");
		const auto *e3_spec = find_engine_option_spec("--eagle3-model");
		const auto *agree_spec = find_engine_option_spec("--draft-hybrid-agree");
		CHECK(ctx_spec && max_tok_spec && pc_spec && d2_spec && e3_spec && agree_spec);

		const std::string infer_ctx =
			find_flag_line(infer_lines, *ctx_spec, ctx_spec->help_summary);
		const std::string serve_ctx =
			find_flag_line(serve_lines, *ctx_spec, ctx_spec->serve_help_summary);
		CHECK(infer_ctx.find("default: 2048") != std::string::npos);
		CHECK(serve_ctx.find("default: 4096") != std::string::npos);

		const std::string infer_mt =
			find_flag_line(infer_lines, *max_tok_spec, max_tok_spec->help_summary);
		const std::string serve_mt = find_flag_line(serve_lines, *max_tok_spec,
		                                            max_tok_spec->serve_help_summary);
		CHECK(infer_mt.find("default: 64") != std::string::npos);
		CHECK(serve_mt.find("default: 512") != std::string::npos);

		const std::string infer_pc =
			find_flag_line(infer_lines, *pc_spec, pc_spec->help_summary);
		const std::string serve_pc =
			find_flag_line(serve_lines, *pc_spec, pc_spec->serve_help_summary);
		CHECK(infer_pc.find("default: 0") != std::string::npos);
		CHECK(serve_pc.find("default: 4") != std::string::npos);

		const std::string d2_line =
			find_flag_line(infer_lines, *d2_spec, d2_spec->help_summary);
		const std::string e3_line =
			find_flag_line(infer_lines, *e3_spec, e3_spec->help_summary);
		CHECK(d2_line.find("draft-gpu must equal target-gpu") != std::string::npos);
		CHECK(e3_line.find("draft-gpu must equal target-gpu") != std::string::npos);

		const std::string agree_line =
			find_flag_line(serve_lines, *agree_spec, agree_spec->help_summary);
		CHECK(agree_line.find("same-GPU") != std::string::npos);
		CHECK(agree_line.find("cross-GPU") != std::string::npos);
	}
	CHECK(find_engine_option_spec("--nonexistent-engine-flag") == nullptr);
	CHECK(find_engine_option_spec("-m") == nullptr);
	CHECK(engine_serve_flag_value_arity("--ui-dir") == 1u);
	CHECK(engine_serve_flag_value_arity("--no-ui") == 0u);

	for (const char *two_arg : {"--target-gpu", "--draft-gpu", "--prefill-chunk"}) {
		const EngineOptionSpec *spec = find_engine_option_spec(two_arg);
		CHECK(spec != nullptr);
		CHECK(!spec->router_reserved);
		CHECK(spec->two_arg_extra);
	}

	CHECK_STR(join_canonical_names({}), "");
	CHECK_STR(join_canonical_names(canonical_kv_type_names()),
	          "f16|bf16|f8_e4m3|q8_0|q4_0|tq4|tq3");
	CHECK_STR(join_canonical_names(canonical_auto_policy_names(), " | "),
	          "hip-first | metal-first | unified-first | metal-only | prefill-first");

	std::printf("  [PASS] canonical_engine_option_specs uniqueness, lookup, and formatting\n");
}

void test_router_reserved_extra_args_rejected()
{
	TempDir td;
	write_file(td.at("model.gguf"), "gguf");
	const std::string models_dir = td.at("models");
	CHECK(::mkdir(models_dir.c_str(), 0755) == 0);
	const std::string toml_path = td.at("router.toml");

	auto check_rejected = [&](const std::string &flag, const std::string &expected_key,
	                          bool is_flag_kind, bool check_eq_form) {
		const std::string args_arr =
			is_flag_kind ? ("[\"" + flag + "\"]") : ("[\"" + flag + "\", \"1\"]");
		write_file(toml_path, "[router]\ndiscover_cache = false\n\n[[models]]\nid = \"m\"\n"
		                      "model = \"./model.gguf\"\nextra_args = " +
		                              args_arr + "\n");
		RouterConfig cfg;
		std::string err;
		const int rc = load_router_config(toml_path, models_dir, false, cfg, &err);
		CHECK(rc == -EINVAL);
		const std::string expected_msg =
			expected_key.empty()
				? ("extra_args must not contain '" + flag +
		                   "': the router owns this flag")
				: ("extra_args must not contain '" + flag + "': set it with the '" +
		                   expected_key + "' key instead");
		CHECK(err.find(expected_msg) != std::string::npos);

		if (check_eq_form) {
			write_file(toml_path,
			           "[router]\ndiscover_cache = false\n\n[[models]]\nid = \"m\"\n"
			           "model = \"./model.gguf\"\nextra_args = [\"" +
			                   flag + "=1\"]\n");
			RouterConfig eq_cfg;
			std::string eq_err;
			const int eq_rc =
				load_router_config(toml_path, models_dir, false, eq_cfg, &eq_err);
			CHECK(eq_rc == -EINVAL);
			CHECK(eq_err.find(expected_msg) != std::string::npos);
		}
	};

	size_t reserved_count = 0u;
	for (const EngineOptionSpec &spec : canonical_engine_option_specs()) {
		if (!spec.router_reserved)
			continue;
		++reserved_count;
		check_rejected(std::string(spec.flag), std::string(spec.router_toml_key),
		               spec.value_kind == OptionValueKind::Flag, true);
	}
	CHECK(reserved_count == 74u);

	/* Verify arity and router_reserved schema metadata for all 9 logging flags. */
	struct LoggingFlagExpect {
		const char *flag;
		size_t arity;
		OptionValueKind kind;
		const char *toml_key;
	};
	const LoggingFlagExpect logging_flags[] = {
		{"--log-level", 1u, OptionValueKind::String, "[router] log_level"},
		{"--log-format", 1u, OptionValueKind::String, "[router] log_format"},
		{"--log-file", 1u, OptionValueKind::String, "[router] log_file"},
		{"--log-max-mb", 1u, OptionValueKind::Int, "[router] log_max_mb"},
		{"--log-backups", 1u, OptionValueKind::Int, "[router] log_backups"},
		{"--os-log", 0u, OptionValueKind::Flag, "[router] os_log"},
		{"--no-os-log", 0u, OptionValueKind::Flag, "[router] os_log"},
		{"--log-prompts", 0u, OptionValueKind::Flag, "[router] log_prompts"},
		{"--full-logging", 0u, OptionValueKind::Flag, "[router] full_logging"},
	};
	for (const auto &lf : logging_flags) {
		const EngineOptionSpec *spec = find_engine_option_spec(lf.flag);
		CHECK(spec != nullptr);
		CHECK(spec->router_reserved);
		CHECK(spec->help_group == OptionHelpGroup::ServerOnly);
		CHECK(spec->value_kind == lf.kind);
		CHECK_STR(std::string(spec->router_toml_key), lf.toml_key);
		CHECK(engine_serve_flag_value_arity(lf.flag) == lf.arity);
		CHECK(engine_serve_flag_value_arity(std::string(lf.flag) + "=x") == 0u);
	}

	/* `-m` short alias is also rejected as router-owned. */
	check_rejected("-m", "", false, false);

	/* Non-reserved engine flags remain allowed in extra_args. */
	write_file(toml_path, "[router]\ndiscover_cache = false\n\n[[models]]\nid = \"m\"\n"
	                      "model = \"./model.gguf\"\n"
	                      "extra_args = [\"--prefix-cache-mb\", \"16\", \"--wire-f32\", "
	                      "\"--no-hip-graph\"]\n");
	RouterConfig ok_cfg;
	std::string ok_err;
	CHECK(load_router_config(toml_path, models_dir, false, ok_cfg, &ok_err) == 0);

	std::printf(
		"  [PASS] all %zu router_reserved flags (+ -m) rejected in extra_args with TOML "
		"guidance\n",
		reserved_count);
}

void test_canonical_enum_roundtrips()
{
	/* KV cache types */
	for (std::string_view name : canonical_kv_type_names()) {
		CHECK(is_canonical_kv_type(name));
		KvCacheType kv{};
		CHECK(parse_kv_cache_type(name, kv));
		CHECK_STR(kv_cache_type_name(kv), std::string(name));
	}
	CHECK(is_canonical_kv_type("fp8"));
	{
		KvCacheType fp8_kv{};
		CHECK(parse_kv_cache_type("fp8", fp8_kv));
		CHECK(fp8_kv == KvCacheType::F8_E4M3);
	}
	CHECK(!is_canonical_kv_type("fp32"));
	CHECK(!is_canonical_kv_type(""));

	/* Execution modes */
	for (std::string_view name : canonical_exec_mode_names_with_auto()) {
		CHECK(is_canonical_exec_mode(name, true));
		if (name == "auto") {
			CHECK(!is_canonical_exec_mode(name, false));
			continue;
		}
		CHECK(is_canonical_exec_mode(name, false));
		ExecMode mode{};
		CHECK(parse_exec_mode(name, mode));
		CHECK_STR(exec_mode_name(mode), std::string(name));
	}
	CHECK(!is_canonical_exec_mode("turbo", true));
	CHECK(!is_canonical_exec_mode("", true));

	/* Auto policies */
	for (std::string_view name : canonical_auto_policy_names()) {
		AutoPolicy pol{};
		CHECK(parse_auto_policy_name(name, pol));
		CHECK_STR(auto_policy_name_str(pol), std::string(name));
	}

	for (MatmulPath p :
	     {MatmulPath::Auto, MatmulPath::Scalar, MatmulPath::Wmma, MatmulPath::Mpp}) {
		MatmulPath parsed{};
		CHECK(parse_matmul_path_name(matmul_path_name(p), parsed));
		CHECK(parsed == p);
	}
	{
		MatmulPath parsed{};
		CHECK(!parse_matmul_path_name("", parsed));
		CHECK(!parse_matmul_path_name("bogus", parsed));
	}

	uint32_t u = 99u;
	CHECK(parse_option_u32("0", u) && u == 0u);
	CHECK(parse_option_u32("4294967295", u) && u == 4294967295u);
	CHECK(!parse_option_u32("", u));
	CHECK(!parse_option_u32("-1", u));
	CHECK(!parse_option_u32("+1", u));
	CHECK(!parse_option_u32(" 1", u));
	CHECK(!parse_option_u32("4294967296", u));
	CHECK(!parse_option_u32("12abc", u));

	/* Verify --prefill-chunk auto:<N> sets upper-bound auto cap while preserving auto mode,
	 * honors caps below kDefaultPrefillChunk, and matches canonical schema metadata. */
	{
		const EngineOptionSpec *pc_spec = find_engine_option_spec("--prefill-chunk");
		CHECK(pc_spec != nullptr && pc_spec->value_kind == OptionValueKind::String);

		uint32_t c = 0u, cap = 0u;
		bool exp = false;
		CHECK(parse_prefill_chunk_arg("0", c, exp, cap) && c == 0u && !exp && cap == 0u);
		CHECK(parse_prefill_chunk_arg("256", c, exp, cap) && c == 256u && exp && cap == 0u);
		CHECK(parse_prefill_chunk_arg("auto:512", c, exp, cap) && c == 0u && !exp &&
		      cap == 512u);
		CHECK(!parse_prefill_chunk_arg("auto:0", c, exp, cap));
		CHECK(!parse_prefill_chunk_arg("auto:", c, exp, cap));

		EngineOptions eo{};
		cli::EngineCliState st{};
		const char *argv[] = {"cinder-serve", "--prefill-chunk", "auto:512"};
		int i = 1;
		CHECK(cli::try_parse_engine_flag(3, const_cast<char **>(argv), i, eo, st) == 1);
		cli::finalize_engine_options(eo, st);
		CHECK(!eo.prefill_chunk_explicit);
		CHECK(eo.prefill_chunk == kDefaultPrefillChunk);
		CHECK(eo.prefill_chunk_auto_cap == 512u);
		/* Capped auto mode keeps calibration active so device ceilings are never raised. */
		CHECK(!eo.explicit_flags.prefill_chunk_set);

		EngineOptions eo_small{};
		cli::EngineCliState st_small{};
		const char *argv_small[] = {"cinder-serve", "--prefill-chunk", "auto:64"};
		int j = 1;
		CHECK(cli::try_parse_engine_flag(3, const_cast<char **>(argv_small), j, eo_small,
		                                 st_small) == 1);
		cli::finalize_engine_options(eo_small, st_small);
		CHECK(!eo_small.prefill_chunk_explicit);
		CHECK(eo_small.prefill_chunk == 64u);
		CHECK(eo_small.prefill_chunk_auto_cap == 64u);
		CHECK(!eo_small.explicit_flags.prefill_chunk_set);

		EngineOptions eo_exp{};
		cli::EngineCliState st_exp{};
		const char *argv_exp[] = {"cinder-serve", "--prefill-chunk", "256"};
		int k = 1;
		CHECK(cli::try_parse_engine_flag(3, const_cast<char **>(argv_exp), k, eo_exp,
		                                 st_exp) == 1);
		cli::finalize_engine_options(eo_exp, st_exp);
		CHECK(eo_exp.prefill_chunk_explicit);
		CHECK(eo_exp.prefill_chunk == 256u);
		CHECK(eo_exp.prefill_chunk_auto_cap == 0u);
		CHECK(eo_exp.explicit_flags.prefill_chunk_set);
	}

	std::printf("  [PASS] canonical enum round-trips (kv_type, exec_mode, auto_policy, "
	            "matmul_path, u32)\n");
}

struct ParsedChildServe {
	EngineOptions engine;
	cli::EngineCliState state;
	std::string host;
	uint32_t port = 99999u;
	std::string port_file;
	std::string model_alias;
	bool keep_awake = true;
	bool has_gpu_watchdog_sec = false;
	uint32_t gpu_watchdog_sec = 0u;
	bool gpu_watchdog_exit = false;
	std::string idle_release;
	std::string api_key;
	std::string reasoning_format;
	std::string default_enable_thinking;
};

void parse_child_serve_argv(const std::vector<std::string> &args, ParsedChildServe &out)
{
	std::vector<std::string> mutable_args;
	mutable_args.reserve(args.size() + 1u);
	mutable_args.emplace_back("cinder-serve");
	for (const std::string &a : args)
		mutable_args.push_back(a);

	std::vector<char *> argv;
	argv.reserve(mutable_args.size());
	for (std::string &s : mutable_args)
		argv.push_back(s.data());

	const int argc = static_cast<int>(argv.size());
	for (int i = 1; i < argc; ++i) {
		const std::string_view arg(argv[i]);
		if (arg.rfind("--", 0u) == 0u) {
			const size_t eq = arg.find('=');
			const std::string_view flag =
				(eq != std::string_view::npos) ? arg.substr(0u, eq) : arg;
			CHECK(find_engine_option_spec(flag) != nullptr);
		}

		const int shared =
			cli::try_parse_engine_flag(argc, argv.data(), i, out.engine, out.state);
		CHECK(shared >= 0);
		if (shared > 0)
			continue;

		auto need_val = [&]() -> const char * {
			CHECK(i + 1 < argc);
			return argv[++i];
		};

		if (arg == "--host") {
			out.host = need_val();
		} else if (arg == "--port") {
			CHECK(cli::parse_u32(need_val(), out.port));
		} else if (arg == "--port-file") {
			out.port_file = need_val();
		} else if (arg == "--model-alias") {
			out.model_alias = need_val();
		} else if (arg == "--no-keep-awake") {
			out.keep_awake = false;
		} else if (arg == "--gpu-watchdog-sec") {
			CHECK(cli::parse_u32(need_val(), out.gpu_watchdog_sec));
			out.has_gpu_watchdog_sec = true;
		} else if (arg == "--gpu-watchdog-exit") {
			out.gpu_watchdog_exit = true;
		} else if (arg == "--idle-release") {
			out.idle_release = need_val();
		} else if (arg == "--api-key") {
			out.api_key = need_val();
		} else if (arg == "--max-batch-size") {
			CHECK(cli::parse_u32(need_val(), out.engine.max_batch_size));
		} else if (arg == "--reasoning-format") {
			out.reasoning_format = need_val();
		} else if (arg == "--default-enable-thinking") {
			out.default_enable_thinking = need_val();
		} else {
			std::fprintf(stderr,
			             "Unrecognized flag emitted by build_child_serve_args: %s\n",
			             std::string(arg).c_str());
			std::abort();
		}
	}

	cli::finalize_engine_options(out.engine, out.state);
}

void test_router_to_child_argv_roundtrip()
{
	struct RoundTripCase {
		const char *name;
		RouterModelConfig model;
		FitPlan plan;
		std::string port_file;
		std::string calibration_path;
		bool no_calibration = false;
		bool expect_watchdog_exit = true;
		VisionGpuChoice expected_vision_gpu = VisionGpuChoice::Auto;
		IsqScheme expected_isq = IsqScheme::None;
		bool expected_isq_auto = false;
		MatmulPath expected_matmul = MatmulPath::Auto;
		DraftMode expected_draft_mode = DraftMode::External;
		MoeColdTier expected_moe_cold_tier = MoeColdTier::Auto;
		bool expected_kv_pool_grow = true;
		bool expect_no_hip_graph = false;
		uint32_t expected_prefill_chunk = kDefaultPrefillChunk;
	};

	std::vector<RoundTripCase> cases;

	/* 1. single-metal + f16 + vision + audio/tts + lora + weights + matmul + reasoning + cal */
	{
		RoundTripCase c;
		c.name = "single-metal-f16-vision-lora-cal";
		c.model.id = "qwen3-vl";
		c.model.model_path = "/models/qwen3-vl";
		c.model.kv_type_k = KvCacheType::F16;
		c.model.kv_type_v = KvCacheType::F16;
		c.model.max_batch_size = 4u;
		c.model.gpu_watchdog_sec = 90u;
		c.model.prefix_cache_mb = 256u;
		c.model.prefix_cache_slots = 4u;
		c.model.kv_pool_grow = true;
		c.model.mmproj_path = "/models/mmproj.gguf";
		c.model.vision_gpu = "metal";
		c.model.allow_image_urls = true;
		c.model.max_pdf_pages = 12u;
		c.model.pdf_dpi = 200u;
		c.model.video_fps = 2.5;
		c.model.max_video_frames = 16u;
		c.model.max_video_bytes = 8388608u;
		c.model.weights = "mlx4";
		c.model.loras = {"style=/models/lora.safetensors:0.75"};
		c.model.matmul_path = "mpp";
		c.model.reasoning_format = "deepseek";
		c.model.default_enable_thinking = false;
		c.model.metal_vram_budget_gb = 36.5;
		c.plan.chosen_mode = ExecMode::SingleMetal;
		c.plan.resolved_context_len = 8192u;
		c.port_file = "/run/qwen3-vl.port";
		c.calibration_path = "/tmp/cal.json";
		c.expected_vision_gpu = VisionGpuChoice::Metal;
		c.expected_isq = IsqScheme::Mlx4;
		c.expected_matmul = MatmulPath::Mpp;
		cases.push_back(std::move(c));
	}

	/* 2. single-hip + bf16 + no-kv-pool-grow + kv-swap + watchdog 0 + no-vision + audio/tts */
	{
		RoundTripCase c;
		c.name = "single-hip-bf16-swap-audio-tts-novis";
		c.model.id = "hip-model";
		c.model.model_path = "/models/hip.gguf";
		c.model.kv_type_k = KvCacheType::BF16;
		c.model.kv_type_v = KvCacheType::BF16;
		c.model.gpu_watchdog_sec = 0u;
		c.model.kv_pool_grow = false;
		c.model.kv_swap_ram_mb = 1024u;
		c.model.kv_swap_disk_mb = 4096u;
		c.model.kv_swap_dir = "/tmp/kv-swap";
		c.model.kv_swap_disk_writes_gb = 25u;
		c.model.vision_gpu = "disabled";
		c.model.max_audio_bytes = 4194304u;
		c.model.max_audio_seconds = 600u;
		c.model.max_tts_chars = 2048u;
		c.model.max_tts_seconds = 120u;
		c.model.hip_vram_budget_gb = 24.5;
		c.model.weights = "auto";
		c.plan.chosen_mode = ExecMode::SingleHip;
		c.plan.resolved_context_len = 16384u;
		c.port_file = "/run/hip.port";
		c.no_calibration = true;
		c.expect_watchdog_exit = false;
		c.expected_vision_gpu = VisionGpuChoice::Disabled;
		c.expected_isq_auto = true;
		c.expected_kv_pool_grow = false;
		cases.push_back(std::move(c));
	}

	/* 3. layer-split + f8_e4m3 + SSD prefix-cache + wmma */
	{
		RoundTripCase c;
		c.name = "layer-split-f8_e4m3-ssd-prefix-cache";
		c.model.id = "split70b";
		c.model.model_path = "/models/split70b.gguf";
		c.model.kv_type_k = KvCacheType::F8_E4M3;
		c.model.kv_type_v = KvCacheType::F8_E4M3;
		c.model.max_batch_size = 6u;
		c.model.prefix_cache_mb = 512u;
		c.model.prefix_cache_slots = 8u;
		c.model.prefix_cache_disk_mb = 2048u;
		c.model.prefix_cache_dir = "/tmp/prefix-ssd";
		c.model.prefix_cache_disk_writes_gb = 15u;
		c.model.cache_history_spacing = 256u;
		c.model.weights = "q8_0";
		c.model.matmul_path = "wmma";
		c.plan.chosen_mode = ExecMode::LayerSplit;
		c.plan.first_gpu = GpuChoice::Hip;
		c.plan.second_gpu = GpuChoice::Metal;
		c.plan.split_layer = 18u;
		c.plan.resolved_context_len = 32768u;
		c.port_file = "/run/split70b.port";
		c.expected_isq = IsqScheme::Q8_0;
		c.expected_matmul = MatmulPath::Wmma;
		cases.push_back(std::move(c));
	}

	/* 4. expert-split + q8_0 + moe-cache + extra_args */
	{
		RoundTripCase c;
		c.name = "expert-split-q8_0-moecache-extra";
		c.model.id = "moe-model";
		c.model.model_path = "/models/moe";
		c.model.kv_type_k = KvCacheType::Q8_0;
		c.model.kv_type_v = KvCacheType::Q8_0;
		c.model.moe_cold_tier = "gpu-stream";
		c.model.weights = "mxfp4";
		c.model.extra_args = {"--no-hip-graph", "--prefill-chunk", "256"};
		c.plan.chosen_mode = ExecMode::ExpertSplit;
		c.plan.first_gpu = GpuChoice::Metal;
		c.plan.second_gpu = GpuChoice::Hip;
		c.plan.expert_ratio = 0.625f;
		c.plan.moe_cache_enabled = true;
		c.plan.moe_cache_slots = 12u;
		c.plan.resolved_context_len = 8192u;
		c.port_file = "/run/moe.port";
		c.expected_isq = IsqScheme::Mxfp4;
		c.expected_moe_cold_tier = MoeColdTier::GpuStream;
		c.expect_no_hip_graph = true;
		c.expected_prefill_chunk = 256u;
		cases.push_back(std::move(c));
	}

	/* 5. prefill-decode + q4_0 */
	{
		RoundTripCase c;
		c.name = "prefill-decode-q4_0";
		c.model.id = "pd-model";
		c.model.model_path = "/models/pd.gguf";
		c.model.kv_type_k = KvCacheType::Q4_0;
		c.model.kv_type_v = KvCacheType::Q4_0;
		c.model.pd_min_prompt_tokens = 384u;
		c.model.matmul_path = "scalar";
		c.plan.chosen_mode = ExecMode::PrefillDecode;
		c.plan.first_gpu = GpuChoice::Hip;
		c.plan.second_gpu = GpuChoice::Metal;
		c.plan.resolved_context_len = 12288u;
		c.port_file = "/run/pd.port";
		c.expected_matmul = MatmulPath::Scalar;
		cases.push_back(std::move(c));
	}

	/* 6. prefill-accel + tq4 */
	{
		RoundTripCase c;
		c.name = "prefill-accel-tq4";
		c.model.id = "pa-model";
		c.model.model_path = "/models/pa.gguf";
		c.model.kv_type_k = KvCacheType::TQ4;
		c.model.kv_type_v = KvCacheType::TQ4;
		c.model.pd_min_prompt_tokens = 0u;
		c.plan.chosen_mode = ExecMode::PrefillAccel;
		c.plan.first_gpu = GpuChoice::Hip;
		c.plan.second_gpu = GpuChoice::Metal;
		c.plan.split_layer = 10u;
		c.plan.resolved_context_len = 16384u;
		c.port_file = "/run/pa.port";
		cases.push_back(std::move(c));
	}

	/* 7. speculative external + tq3 + moe-cache cpu tier */
	{
		RoundTripCase c;
		c.name = "speculative-external-tq3";
		c.model.id = "spec-ext";
		c.model.model_path = "/models/target.gguf";
		c.model.kv_type_k = KvCacheType::TQ3;
		c.model.kv_type_v = KvCacheType::TQ3;
		c.model.draft_mode = "external";
		c.model.draft_model_path = "/models/draft.gguf";
		c.model.draft_tokens = 6u;
		c.model.moe_cold_tier = "cpu";
		c.plan.chosen_mode = ExecMode::Speculative;
		c.plan.first_gpu = GpuChoice::Metal;
		c.plan.second_gpu = GpuChoice::Hip;
		c.plan.moe_cache_enabled = true;
		c.plan.moe_cache_slots = 8u;
		c.plan.resolved_context_len = 4096u;
		c.port_file = "/run/spec-ext.port";
		c.expected_draft_mode = DraftMode::External;
		c.expected_moe_cold_tier = MoeColdTier::Cpu;
		cases.push_back(std::move(c));
	}

	/* 8. speculative mtp */
	{
		RoundTripCase c;
		c.name = "speculative-mtp";
		c.model.id = "spec-mtp";
		c.model.model_path = "/models/target.gguf";
		c.model.draft_mode = "mtp";
		c.model.mtp_model_path = "/models/mtp.gguf";
		c.model.draft_tokens = 4u;
		c.plan.chosen_mode = ExecMode::Speculative;
		c.plan.first_gpu = GpuChoice::Metal;
		c.plan.second_gpu = GpuChoice::Metal;
		c.plan.resolved_context_len = 4096u;
		c.port_file = "/run/spec-mtp.port";
		c.expected_draft_mode = DraftMode::Mtp;
		cases.push_back(std::move(c));
	}

	/* 9. speculative dflash2 */
	{
		RoundTripCase c;
		c.name = "speculative-dflash2";
		c.model.id = "spec-dflash2";
		c.model.model_path = "/models/target";
		c.model.draft_mode = "dflash2";
		c.model.dflash2_model_path = "/models/dflash2";
		c.model.draft_tokens = 15u;
		c.plan.chosen_mode = ExecMode::Speculative;
		c.plan.first_gpu = GpuChoice::Metal;
		c.plan.second_gpu = GpuChoice::Metal;
		c.plan.resolved_context_len = 8192u;
		c.port_file = "/run/spec-dflash2.port";
		c.expected_draft_mode = DraftMode::DFlash2;
		cases.push_back(std::move(c));
	}

	/* 10. speculative eagle3 */
	{
		RoundTripCase c;
		c.name = "speculative-eagle3";
		c.model.id = "spec-eagle3";
		c.model.model_path = "/models/target";
		c.model.draft_mode = "eagle3";
		c.model.eagle3_model_path = "/models/eagle3";
		c.model.draft_tokens = 5u;
		c.plan.chosen_mode = ExecMode::Speculative;
		c.plan.first_gpu = GpuChoice::Hip;
		c.plan.second_gpu = GpuChoice::Hip;
		c.plan.resolved_context_len = 8192u;
		c.port_file = "/run/spec-eagle3.port";
		c.expected_draft_mode = DraftMode::Eagle3;
		cases.push_back(std::move(c));
	}

	/* 11. speculative ngram */
	{
		RoundTripCase c;
		c.name = "speculative-ngram";
		c.model.id = "spec-ngram";
		c.model.model_path = "/models/target.gguf";
		c.model.draft_mode = "ngram";
		c.model.draft_tokens = 8u;
		c.plan.chosen_mode = ExecMode::Speculative;
		c.plan.first_gpu = GpuChoice::Metal;
		c.plan.second_gpu = GpuChoice::Metal;
		c.plan.resolved_context_len = 4096u;
		c.port_file = "/run/spec-ngram.port";
		c.expected_draft_mode = DraftMode::Ngram;
		cases.push_back(std::move(c));
	}

	for (const RoundTripCase &tc : cases) {
		const std::vector<std::string> argv = build_child_serve_args(
			tc.model, tc.plan, tc.port_file, tc.calibration_path, tc.no_calibration);

		ParsedChildServe parsed;
		parse_child_serve_argv(argv, parsed);
		const EngineOptions &e = parsed.engine;

		/* Router wiring flags */
		CHECK_STR(parsed.host, "127.0.0.1");
		CHECK(parsed.port == 0u);
		CHECK_STR(parsed.port_file, tc.port_file);
		CHECK_STR(parsed.model_alias, tc.model.id);
		CHECK(!parsed.keep_awake);
		CHECK(parsed.gpu_watchdog_exit == tc.expect_watchdog_exit);
		if (tc.model.gpu_watchdog_sec.has_value()) {
			CHECK(parsed.has_gpu_watchdog_sec);
			CHECK(parsed.gpu_watchdog_sec == *tc.model.gpu_watchdog_sec);
		} else {
			CHECK(!parsed.has_gpu_watchdog_sec);
		}

		/* Core placement & model paths */
		CHECK_STR(e.model_path, tc.model.model_path);
		CHECK(!e.auto_mode);
		CHECK(e.mode == tc.plan.chosen_mode);
		CHECK(e.context_len == tc.plan.resolved_context_len);

		if (tc.plan.chosen_mode == ExecMode::LayerSplit ||
		    tc.plan.chosen_mode == ExecMode::ExpertSplit) {
			CHECK(e.first_gpu == tc.plan.first_gpu);
			CHECK(e.second_gpu == tc.plan.second_gpu);
		}
		if (tc.plan.chosen_mode == ExecMode::PrefillDecode ||
		    tc.plan.chosen_mode == ExecMode::PrefillAccel) {
			CHECK(e.prefill_gpu == tc.plan.first_gpu);
			CHECK(e.decode_gpu == tc.plan.second_gpu);
		}
		if (tc.plan.chosen_mode == ExecMode::Speculative) {
			CHECK(e.target_gpu == tc.plan.first_gpu);
			CHECK(e.draft_gpu == tc.plan.second_gpu);
		}
		if ((tc.plan.chosen_mode == ExecMode::LayerSplit ||
		     tc.plan.chosen_mode == ExecMode::PrefillAccel) &&
		    tc.plan.split_layer > 0u) {
			CHECK(e.split_layer == tc.plan.split_layer);
			CHECK(e.explicit_flags.split_layer_set);
		}
		if (tc.plan.chosen_mode == ExecMode::ExpertSplit && tc.plan.expert_ratio > 0.0f) {
			CHECK_NEAR(e.expert_ratio, tc.plan.expert_ratio, 1e-6);
			CHECK(e.explicit_flags.expert_ratio_set);
		}
		if (tc.plan.moe_cache_enabled && tc.plan.moe_cache_slots > 0u) {
			CHECK(e.moe_cache_slots == tc.plan.moe_cache_slots);
			CHECK(e.moe_cold_tier == tc.expected_moe_cold_tier);
		}

		/* Batch & KV cache / swap / prefix cache */
		if (tc.model.max_batch_size.has_value())
			CHECK(e.max_batch_size == *tc.model.max_batch_size);
		if (tc.model.kv_type_k.has_value())
			CHECK(e.kv_type_k == *tc.model.kv_type_k);
		if (tc.model.kv_type_v.has_value())
			CHECK(e.kv_type_v == *tc.model.kv_type_v);
		CHECK(e.kv_pool_grow == tc.expected_kv_pool_grow);
		if (tc.model.prefix_cache_mb.has_value())
			CHECK(e.prefix_cache_mb == *tc.model.prefix_cache_mb);
		if (tc.model.prefix_cache_slots.has_value())
			CHECK(e.prefix_cache_slots == *tc.model.prefix_cache_slots);
		if (tc.model.prefix_cache_disk_mb && *tc.model.prefix_cache_disk_mb > 0u) {
			CHECK(e.prefix_cache_disk_mb == *tc.model.prefix_cache_disk_mb);
			CHECK_STR(e.prefix_cache_dir, tc.model.prefix_cache_dir);
			if (tc.model.prefix_cache_disk_writes_gb.has_value())
				CHECK(e.prefix_cache_disk_writes_gb ==
				      *tc.model.prefix_cache_disk_writes_gb);
			if (tc.model.cache_history_spacing.has_value())
				CHECK(e.cache_history_spacing == *tc.model.cache_history_spacing);
		}
		if (tc.model.kv_swap_disk_mb && *tc.model.kv_swap_disk_mb > 0u) {
			CHECK(e.kv_swap_disk_mb == *tc.model.kv_swap_disk_mb);
			if (tc.model.kv_swap_ram_mb.has_value())
				CHECK(e.kv_swap_ram_mb == *tc.model.kv_swap_ram_mb);
			CHECK_STR(e.kv_swap_dir, tc.model.kv_swap_dir);
			if (tc.model.kv_swap_disk_writes_gb.has_value())
				CHECK(e.kv_swap_disk_writes_gb == *tc.model.kv_swap_disk_writes_gb);
		}
		if (tc.model.pd_min_prompt_tokens.has_value()) {
			CHECK(e.pd_min_prompt_tokens == *tc.model.pd_min_prompt_tokens);
			CHECK(e.explicit_flags.pd_min_prompt_tokens_set);
		}

		/* Drafters */
		CHECK_STR(e.draft_model_path, tc.model.draft_model_path);
		CHECK_STR(e.mtp_model_path, tc.model.mtp_model_path);
		CHECK_STR(e.dflash2_model_path, tc.model.dflash2_model_path);
		CHECK_STR(e.eagle3_model_path, tc.model.eagle3_model_path);
		if (!tc.model.draft_mode.empty())
			CHECK(e.draft_mode == tc.expected_draft_mode);
		if (tc.model.draft_tokens.has_value()) {
			CHECK(e.draft_tokens == *tc.model.draft_tokens);
			CHECK(e.draft_tokens_explicit);
		}

		/* Vision / Audio / TTS */
		CHECK_STR(e.mmproj_path, tc.model.mmproj_path);
		CHECK(e.vision_gpu == tc.expected_vision_gpu);
		CHECK(e.allow_image_urls ==
		      (tc.model.allow_image_urls && *tc.model.allow_image_urls));
		if (tc.model.max_pdf_pages.has_value())
			CHECK(e.max_pdf_pages == *tc.model.max_pdf_pages);
		if (tc.model.pdf_dpi.has_value())
			CHECK(e.pdf_dpi == *tc.model.pdf_dpi);
		if (tc.model.video_fps.has_value())
			CHECK_NEAR(e.video_fps, *tc.model.video_fps, 1e-9);
		if (tc.model.max_video_frames.has_value())
			CHECK(e.max_video_frames == *tc.model.max_video_frames);
		if (tc.model.max_video_bytes.has_value())
			CHECK(e.max_video_bytes == *tc.model.max_video_bytes);
		if (tc.model.max_audio_bytes.has_value())
			CHECK(e.max_audio_bytes == *tc.model.max_audio_bytes);
		if (tc.model.max_audio_seconds.has_value())
			CHECK(e.max_audio_seconds == *tc.model.max_audio_seconds);
		if (tc.model.max_tts_chars.has_value())
			CHECK(e.max_tts_chars == *tc.model.max_tts_chars);
		if (tc.model.max_tts_seconds.has_value())
			CHECK(e.max_tts_seconds == *tc.model.max_tts_seconds);

		/* Weights, LoRA, Matmul, Reasoning, Budgets, Calibration, Extra args */
		CHECK(e.isq.is_auto == tc.expected_isq_auto);
		CHECK(e.isq.scheme == tc.expected_isq);
		CHECK(e.loras.size() == tc.model.loras.size());
		if (!tc.model.loras.empty()) {
			CHECK_STR(e.loras[0].name, "style");
			CHECK_STR(e.loras[0].path, "/models/lora.safetensors");
			CHECK_NEAR(e.loras[0].scale, 0.75, 1e-6);
		}
		CHECK(e.matmul_path == tc.expected_matmul);
		if (!tc.model.reasoning_format.empty())
			CHECK_STR(parsed.reasoning_format, tc.model.reasoning_format);
		if (tc.model.default_enable_thinking.has_value())
			CHECK_STR(parsed.default_enable_thinking,
			          *tc.model.default_enable_thinking ? "true" : "false");
		if (tc.model.hip_vram_budget_gb.has_value())
			CHECK_NEAR(e.hip_vram_budget_gb, *tc.model.hip_vram_budget_gb, 1e-6);
		if (tc.model.metal_vram_budget_gb.has_value())
			CHECK_NEAR(e.metal_vram_budget_gb, *tc.model.metal_vram_budget_gb, 1e-6);
		CHECK(e.no_calibration == tc.no_calibration);
		if (!tc.no_calibration && !tc.calibration_path.empty())
			CHECK_STR(e.calibration_path, tc.calibration_path);
		CHECK(e.enable_hip_graph == !tc.expect_no_hip_graph);
		CHECK(e.prefill_chunk == tc.expected_prefill_chunk);
	}

	std::printf("  [PASS] router-to-child argv round-trip across %zu comprehensive cases\n",
	            cases.size());
}

void test_cinder_daemon_check_canonical_gpu_parsing()
{
	/* Default is single-metal (does not require macrdnad). */
	CHECK(!engine_args_require_hip({}));
	CHECK(!engine_args_require_hip({"--mode", "single-metal"}));
	CHECK(!engine_args_require_hip({"--mode", "single-cpu"}));
	CHECK(!engine_args_require_hip({"--mode", "auto"}));
	CHECK(engine_args_require_hip({"--mode", "single-hip"}));

	/*
	 * Non-canonical / invalid GPU values (e.g., "amd") at ANY of the 6 GPU flag positions
	 * must return false (deferring to engine option validation), even when the other GPU
	 * slot defaults to or is explicitly set to "hip".
	 */
	CHECK(!engine_args_require_hip(
		{"--mode", "layer-split", "--first-gpu", "amd", "--second-gpu", "metal"}));
	CHECK(!engine_args_require_hip({"--mode", "layer-split", "--first-gpu", "amd"}));
	CHECK(!engine_args_require_hip(
		{"--mode", "layer-split", "--first-gpu", "cpu", "--second-gpu", "amd"}));
	CHECK(!engine_args_require_hip(
		{"--mode", "layer-split", "--first-gpu", "hip", "--second-gpu", "amd"}));
	CHECK(!engine_args_require_hip({"--mode", "expert-split", "--first-gpu", "amd"}));
	CHECK(!engine_args_require_hip({"--mode", "expert-split", "--second-gpu", "amd"}));
	CHECK(!engine_args_require_hip(
		{"--mode", "expert-split", "--first-gpu", "metal", "--second-gpu", "amd"}));
	CHECK(!engine_args_require_hip(
		{"--mode", "prefill-decode", "--prefill-gpu", "amd", "--decode-gpu", "metal"}));
	CHECK(!engine_args_require_hip(
		{"--mode", "prefill-decode", "--prefill-gpu", "cpu", "--decode-gpu", "amd"}));
	CHECK(!engine_args_require_hip(
		{"--mode", "prefill-decode", "--prefill-gpu", "hip", "--decode-gpu", "amd"}));
	CHECK(!engine_args_require_hip(
		{"--mode", "speculative", "--draft-gpu", "amd", "--target-gpu", "metal"}));
	CHECK(!engine_args_require_hip(
		{"--mode", "speculative", "--draft-gpu", "cpu", "--target-gpu", "amd"}));
	CHECK(!engine_args_require_hip(
		{"--mode", "speculative", "--draft-gpu", "hip", "--target-gpu", "amd"}));
	CHECK(!engine_args_require_hip({"--mode", "single-hip", "--first-gpu", "amd"}));
	CHECK(!engine_args_require_hip(
		{"--mode", "layer-split", "--first-gpu=amd", "--second-gpu", "metal"}));
	CHECK(!engine_args_require_hip(
		{"--mode", "layer-split", "--first-gpu=", "--second-gpu", "metal"}));
	CHECK(!engine_args_require_hip({"--mode", "layer-split", "--first-gpu"}));

	/* Canonical "cuda" must be recognized as Cuda (not ignored & left at Hip default). */
	CHECK(!engine_args_require_hip(
		{"--mode", "layer-split", "--first-gpu", "cuda", "--second-gpu", "metal"}));
	CHECK(!engine_args_require_hip(
		{"--mode", "prefill-decode", "--prefill-gpu", "cuda", "--decode-gpu", "metal"}));
	CHECK(!engine_args_require_hip(
		{"--mode", "speculative", "--draft-gpu", "cuda", "--target-gpu", "metal"}));

	/* Canonical "hip" and "r9700" require macrdnad across multi-GPU modes. */
	CHECK(engine_args_require_hip(
		{"--mode", "layer-split", "--first-gpu", "r9700", "--second-gpu", "metal"}));
	CHECK(engine_args_require_hip(
		{"--mode", "expert-split", "--first-gpu", "metal", "--second-gpu", "hip"}));
	CHECK(engine_args_require_hip(
		{"--mode", "expert-split"})); /* default: Metal primary + Hip secondary */
	CHECK(!engine_args_require_hip(
		{"--mode", "expert-split", "--first-gpu", "metal", "--second-gpu", "cpu"}));

	/* Option-value boundaries: values belonging to other flags must never be parsed as flags. */
	CHECK(!engine_args_require_hip(
		{"--prompt", "--mode", "--first-gpu", "amd", "--mode", "layer-split"}));
	CHECK(engine_args_require_hip({"--mode", "single-hip", "--prompt", "--first-gpu"}));
	CHECK(engine_args_require_hip({"--mode", "single-hip", "-p", "--first-gpu"}));
	CHECK(!engine_args_require_hip({"-p", "--mode", "single-hip"}));
	CHECK(!engine_args_require_hip({"--model", "--mode", "single-hip"}));
	CHECK(!engine_args_require_hip({"-m", "--mode", "single-hip"}));
	CHECK(engine_args_require_hip({"--mode", "single-hip", "-m", "--first-gpu"}));
	CHECK(!engine_args_require_hip({"--config", "--mode", "single-hip"}));
	CHECK(!engine_args_require_hip({"-c", "--mode", "single-hip"}));
	CHECK(engine_args_require_hip({"--mode", "single-hip", "--system", "--first-gpu"}));
	CHECK(engine_args_require_hip({"--mode", "single-hip", "--scope-dir", "--first-gpu"}));
	CHECK(engine_args_require_hip(
		{"--mode", "single-hip", "--tool-call-parser", "--first-gpu"}));
	CHECK(engine_args_require_hip({"--prompt=--mode", "--mode", "single-hip"}));
	CHECK(engine_args_require_hip({"--no-hip-graph", "--mode", "single-hip"}));
	CHECK(!engine_args_require_hip({"--", "--mode", "single-hip"}));
	CHECK(engine_args_require_hip({"--mode", "single-hip", "--", "--first-gpu"}));
	CHECK(engine_args_require_hip({"--prompt", "--", "--mode", "single-hip"}));

	std::printf(
		"  [PASS] cinder_daemon_check canonical GPU parsing matches parse_backend_kind\n");
}

void test_bound_options_roundtrip_and_parity()
{
	auto parse_argv = [](const std::vector<std::string> &args, EngineOptions &out,
	                     std::string &err) -> int {
		std::vector<std::string> mut = args;
		std::vector<char *> ptrs;
		ptrs.reserve(mut.size() + 1u);
		char prog[] = "cinder-test";
		ptrs.push_back(prog);
		for (std::string &s : mut)
			ptrs.push_back(s.data());
		const int argc = static_cast<int>(ptrs.size());
		for (int i = 1; i < argc; ++i) {
			bool handled = false;
			const int rc = parse_bound_engine_flag(ptrs[i], i, argc, ptrs.data(), out,
			                                       handled, err);
			if (!handled)
				return 1;
			if (rc != 0)
				return rc;
		}
		return 0;
	};

	/* Unknown flag leaves handled=false, rc=0. */
	{
		EngineOptions o{};
		std::string err;
		char arg0[] = "prog";
		char arg1[] = "--totally-unknown-flag";
		char *argv[] = {arg0, arg1};
		int i = 1;
		bool handled = true;
		CHECK(parse_bound_engine_flag(argv[1], i, 2, argv, o, handled, err) == 0);
		CHECK(!handled);
		CHECK(err.empty());
	}

	/* Missing value sets handled=true, rc<0, non-empty err. */
	{
		EngineOptions o{};
		std::string err;
		char arg0[] = "prog";
		char arg1[] = "--split-layer";
		char *argv[] = {arg0, arg1};
		int i = 1;
		bool handled = false;
		CHECK(parse_bound_engine_flag(argv[1], i, 2, argv, o, handled, err) < 0);
		CHECK(handled);
		CHECK(!err.empty());
	}

	/* Short alias -m and --context alias round-trip. */
	{
		EngineOptions o{};
		std::string err;
		CHECK(parse_argv({"-m", "/tmp/m.gguf", "--context", "4096"}, o, err) == 0);
		CHECK_STR(o.model_path, "/tmp/m.gguf");
		CHECK(o.context_len == 4096u);
	}

	/* Full round-trip of all bound EngineOptions fields via append_bound_engine_argv() -> parse_bound_engine_flag(). */
	{
		const EngineOptions defaults{};
		EngineOptions src{};
		src.mode = ExecMode::PrefillAccel;
		src.auto_mode = false;
		src.auto_policy = AutoPolicy::PrefillFirst;
		src.allow_auto_disagg = true;
		src.layer_split_pipeline = false;
		src.model_path = "/models/main.gguf";
		src.draft_model_path = "/models/draft.gguf";
		src.mtp_model_path = "/models/mtp.gguf";
		src.dflash2_model_path = "/models/dflash2";
		src.eagle3_model_path = "/models/eagle3";
		src.split_layer = 14u;
		src.hip_vram_budget_gb = 22.5f;
		src.metal_vram_budget_gb = 48.25f;
		src.first_gpu = GpuChoice::Metal;
		src.second_gpu = GpuChoice::Cpu;
		src.expert_ratio = 0.375f;
		src.moe_cache_gb = 6.5f;
		src.moe_cache_slots = 10u;
		src.moe_cold_tier = MoeColdTier::Cpu;
		src.prefill_gpu = GpuChoice::Metal;
		src.decode_gpu = GpuChoice::Hip;
		src.pd_min_prompt_tokens = 384u;
		src.explicit_flags.pd_min_prompt_tokens_set = true;
		src.draft_mode = DraftMode::Eagle3;
		src.draft_gpu = GpuChoice::Metal;
		src.target_gpu = GpuChoice::Hip;
		src.draft_tokens = 7u;
		src.draft_tokens_explicit = true;
		src.hybrid_draft.copy_agree_tokens = 3u;
		src.hybrid_draft.enable_prompt_copy = false;
		src.ngram_min_match = 6u;
		src.adaptive_draft.enabled = true;
		src.adaptive_draft_explicit = true;
		src.spec_calibrate_hold_costs = true;
		src.context_len = 12288u;
		src.max_tokens = 1024u;
		src.prefill_chunk = 256u;
		src.prefill_chunk_explicit = true;
		src.min_p = 0.05f;
		src.typical_p = 0.9f;
		src.repeat_penalty = 1.15f;
		src.repeat_last_n = 128;
		src.xtc_probability = 0.2f;
		src.xtc_threshold = 0.25f;
		src.dry_multiplier = 0.8f;
		src.dry_base = 2.0f;
		src.dry_allowed_length = 4u;
		src.dry_penalty_last_n = 512;
		src.dry_sequence_breakers = {"\n", "::"};
		src.wire_f32 = true;
		src.force_staged = true;
		src.prefix_cache_slots = 12u;
		src.prefix_cache_mb = 2048u;
		src.prefix_cache_disk_mb = 4096u;
		src.prefix_cache_dir = "/tmp/pc";
		src.prefix_cache_disk_writes_gb = 30u;
		src.cache_history_spacing = 256u;
		src.mmproj_path = "/models/mmproj.gguf";
		src.vision_gpu = VisionGpuChoice::Hip;
		src.vision_cache_mb = 256u;
		src.max_pdf_pages = 8u;
		src.pdf_dpi = 200u;
		src.allow_image_urls = true;
		src.video_fps = 2.5;
		src.max_video_frames = 24u;
		src.max_video_bytes = 16777216u;
		src.max_audio_bytes = 8388608u;
		src.max_audio_seconds = 1200u;
		src.max_tts_chars = 8192u;
		src.max_tts_seconds = 600u;
		src.snac_model_path = "/models/snac.gguf";
		src.tts_arch = TtsArchOverride::Orpheus;
		src.kv_type_k = KvCacheType::TQ4;
		src.kv_type_v = KvCacheType::F8_E4M3;
		src.kv_pool_tokens = 16384u;
		src.kv_pool_grow = false;
		src.kv_swap_ram_mb = 1024u;
		src.kv_swap_disk_mb = 8192u;
		src.kv_swap_dir = "/tmp/swap";
		src.kv_swap_disk_writes_gb = 10u;
		src.state_format = RecurrentStateFormat::Bf16;
		src.cached_state_format = RecurrentStateFormat::Q8_0;
		src.cached_state_format_auto = false;
		src.isq.is_auto = false;
		src.isq.scheme = IsqScheme::Mlx4;
		src.matmul_path = MatmulPath::Mpp;
		src.enable_hip_graph = false;
		src.head_screen = HeadScreenMode::On;
		src.fast_prefill = true;
		src.hip_lib_path = "/opt/libamdhip64.dylib";
		src.hsaco_path = "/opt/r9700_ops.hsaco";
		src.cuda_vram_budget_gb = 19.5f;
		src.enable_cuda_graph = false;
		src.cuda_lib_path = "/opt/libcuda.dylib";
		src.cubin_path = "/opt/sm90.cubin";
		src.chat_template_file = "/models/chat.jinja";
		src.loras.push_back(LoraSpec{"style", "/models/lora.safetensors", 0.75f});
		src.calibration_path = "/tmp/cal.json";
		src.no_calibration = false;

		std::vector<std::string> argv;
		append_bound_engine_argv(src, defaults, argv);
		CHECK(!argv.empty());

		EngineOptions dst{};
		std::string err;
		CHECK(parse_argv(argv, dst, err) == 0);

		CHECK(dst.mode == src.mode);
		CHECK(dst.auto_mode == src.auto_mode);
		CHECK(dst.auto_policy == src.auto_policy);
		CHECK(dst.allow_auto_disagg == src.allow_auto_disagg);
		CHECK(dst.layer_split_pipeline == src.layer_split_pipeline);
		CHECK_STR(dst.model_path, src.model_path);
		CHECK_STR(dst.draft_model_path, src.draft_model_path);
		CHECK_STR(dst.mtp_model_path, src.mtp_model_path);
		CHECK_STR(dst.dflash2_model_path, src.dflash2_model_path);
		CHECK_STR(dst.eagle3_model_path, src.eagle3_model_path);
		CHECK(dst.split_layer == src.split_layer);
		CHECK_NEAR(dst.hip_vram_budget_gb, src.hip_vram_budget_gb, 1e-6);
		CHECK_NEAR(dst.metal_vram_budget_gb, src.metal_vram_budget_gb, 1e-6);
		CHECK(dst.first_gpu == src.first_gpu);
		CHECK(dst.second_gpu == src.second_gpu);
		CHECK_NEAR(dst.expert_ratio, src.expert_ratio, 1e-6);
		CHECK_NEAR(dst.moe_cache_gb, src.moe_cache_gb, 1e-6);
		CHECK(dst.moe_cache_slots == src.moe_cache_slots);
		CHECK(dst.moe_cold_tier == src.moe_cold_tier);
		CHECK(dst.prefill_gpu == src.prefill_gpu);
		CHECK(dst.decode_gpu == src.decode_gpu);
		CHECK(dst.pd_min_prompt_tokens == src.pd_min_prompt_tokens);
		CHECK(dst.draft_mode == src.draft_mode);
		CHECK(dst.draft_gpu == src.draft_gpu);
		CHECK(dst.target_gpu == src.target_gpu);
		CHECK(dst.draft_tokens == src.draft_tokens);
		CHECK(dst.draft_tokens_explicit == src.draft_tokens_explicit);
		CHECK(dst.hybrid_draft.copy_agree_tokens == src.hybrid_draft.copy_agree_tokens);
		CHECK(dst.hybrid_draft.enable_prompt_copy == src.hybrid_draft.enable_prompt_copy);
		CHECK(dst.ngram_min_match == src.ngram_min_match);
		CHECK(dst.adaptive_draft.enabled == src.adaptive_draft.enabled);
		CHECK(dst.adaptive_draft_explicit == src.adaptive_draft_explicit);
		CHECK(dst.spec_calibrate_hold_costs == src.spec_calibrate_hold_costs);
		CHECK(dst.context_len == src.context_len);
		CHECK(dst.max_tokens == src.max_tokens);
		CHECK(dst.prefill_chunk == src.prefill_chunk);
		CHECK(dst.prefill_chunk_explicit == src.prefill_chunk_explicit);
		CHECK_NEAR(dst.min_p, src.min_p, 1e-6);
		CHECK_NEAR(dst.typical_p, src.typical_p, 1e-6);
		CHECK_NEAR(dst.repeat_penalty, src.repeat_penalty, 1e-6);
		CHECK(dst.repeat_last_n == src.repeat_last_n);
		CHECK_NEAR(dst.xtc_probability, src.xtc_probability, 1e-6);
		CHECK_NEAR(dst.xtc_threshold, src.xtc_threshold, 1e-6);
		CHECK_NEAR(dst.dry_multiplier, src.dry_multiplier, 1e-6);
		CHECK_NEAR(dst.dry_base, src.dry_base, 1e-6);
		CHECK(dst.dry_allowed_length == src.dry_allowed_length);
		CHECK(dst.dry_penalty_last_n == src.dry_penalty_last_n);
		CHECK(dst.dry_sequence_breakers == src.dry_sequence_breakers);
		CHECK(dst.wire_f32 == src.wire_f32);
		CHECK(dst.force_staged == src.force_staged);
		CHECK(dst.prefix_cache_slots == src.prefix_cache_slots);
		CHECK(dst.prefix_cache_mb == src.prefix_cache_mb);
		CHECK(dst.prefix_cache_disk_mb == src.prefix_cache_disk_mb);
		CHECK_STR(dst.prefix_cache_dir, src.prefix_cache_dir);
		CHECK(dst.prefix_cache_disk_writes_gb == src.prefix_cache_disk_writes_gb);
		CHECK(dst.cache_history_spacing == src.cache_history_spacing);
		CHECK_STR(dst.mmproj_path, src.mmproj_path);
		CHECK(dst.vision_gpu == src.vision_gpu);
		CHECK(dst.vision_cache_mb == src.vision_cache_mb);
		CHECK(dst.max_pdf_pages == src.max_pdf_pages);
		CHECK(dst.pdf_dpi == src.pdf_dpi);
		CHECK(dst.allow_image_urls == src.allow_image_urls);
		CHECK_NEAR(dst.video_fps, src.video_fps, 1e-9);
		CHECK(dst.max_video_frames == src.max_video_frames);
		CHECK(dst.max_video_bytes == src.max_video_bytes);
		CHECK(dst.max_audio_bytes == src.max_audio_bytes);
		CHECK(dst.max_audio_seconds == src.max_audio_seconds);
		CHECK(dst.max_tts_chars == src.max_tts_chars);
		CHECK(dst.max_tts_seconds == src.max_tts_seconds);
		CHECK_STR(dst.snac_model_path, src.snac_model_path);
		CHECK(dst.tts_arch == src.tts_arch);
		CHECK(dst.kv_type_k == src.kv_type_k);
		CHECK(dst.kv_type_v == src.kv_type_v);
		CHECK(dst.kv_pool_tokens == src.kv_pool_tokens);
		CHECK(dst.kv_pool_grow == src.kv_pool_grow);
		CHECK(dst.kv_swap_ram_mb == src.kv_swap_ram_mb);
		CHECK(dst.kv_swap_disk_mb == src.kv_swap_disk_mb);
		CHECK_STR(dst.kv_swap_dir, src.kv_swap_dir);
		CHECK(dst.kv_swap_disk_writes_gb == src.kv_swap_disk_writes_gb);
		CHECK(dst.state_format == src.state_format);
		CHECK(dst.cached_state_format == src.cached_state_format);
		CHECK(dst.cached_state_format_auto == src.cached_state_format_auto);
		CHECK(dst.isq.is_auto == src.isq.is_auto);
		CHECK(dst.isq.scheme == src.isq.scheme);
		CHECK(dst.matmul_path == src.matmul_path);
		CHECK(dst.enable_hip_graph == src.enable_hip_graph);
		CHECK(dst.head_screen == src.head_screen);
		CHECK(dst.fast_prefill == src.fast_prefill);
		CHECK_STR(dst.hip_lib_path, src.hip_lib_path);
		CHECK_STR(dst.hsaco_path, src.hsaco_path);
		CHECK_NEAR(dst.cuda_vram_budget_gb, src.cuda_vram_budget_gb, 1e-6);
		CHECK(dst.enable_cuda_graph == src.enable_cuda_graph);
		CHECK_STR(dst.cuda_lib_path, src.cuda_lib_path);
		CHECK_STR(dst.cubin_path, src.cubin_path);
		CHECK_STR(dst.chat_template_file, src.chat_template_file);
		CHECK(dst.loras.size() == 1u);
		CHECK_STR(dst.loras[0].name, src.loras[0].name);
		CHECK_STR(dst.loras[0].path, src.loras[0].path);
		CHECK_NEAR(dst.loras[0].scale, src.loras[0].scale, 1e-6);
		CHECK_STR(dst.calibration_path, src.calibration_path);
		CHECK(dst.no_calibration == src.no_calibration);

		/* Also verify --mode auto, --prefill-chunk auto:<N>, --no-vision, --no-calibration, --no-adaptive-draft, --weights auto. */
		EngineOptions src2{};
		src2.auto_mode = true;
		src2.mode = ExecMode::SingleMetal;
		src2.prefill_chunk = 64u;
		src2.prefill_chunk_explicit = false;
		src2.prefill_chunk_auto_cap = 64u;
		src2.vision_gpu = VisionGpuChoice::Disabled;
		src2.no_calibration = true;
		src2.adaptive_draft.enabled = false;
		src2.adaptive_draft_explicit = true;
		src2.isq.is_auto = true;
		src2.isq.scheme = IsqScheme::None;

		std::vector<std::string> argv2;
		append_bound_engine_argv(src2, defaults, argv2);
		EngineOptions dst2{};
		CHECK(parse_argv(argv2, dst2, err) == 0);
		CHECK(dst2.auto_mode == true);
		CHECK(dst2.prefill_chunk_auto_cap == 64u);
		CHECK(!dst2.prefill_chunk_explicit);
		CHECK(dst2.vision_gpu == VisionGpuChoice::Disabled);
		CHECK(dst2.no_calibration);
		CHECK(dst2.adaptive_draft_explicit && !dst2.adaptive_draft.enabled);
		CHECK(dst2.isq.is_auto && dst2.isq.scheme == IsqScheme::None);
	}

	/* CLI vs TOML identical out-of-range & invalid-enum rejections. */
	{
		TempDir td;
		write_file(td.at("model.gguf"), "gguf");
		const std::string models_dir = td.at("models");
		CHECK(::mkdir(models_dir.c_str(), 0755) == 0);
		const std::string toml_path = td.at("router.toml");

		struct ParityRejection {
			const char *flag;
			const char *cli_val;
			const char *toml_line;
		};
		const ParityRejection cases[] = {
			{"--mode", "bogus-mode", "mode = \"bogus-mode\""},
			{"--auto-policy", "bogus-policy", "auto_policy = \"bogus-policy\""},
			{"--context-len", "-1", "context_len = -1"},
			{"--kv-type", "fp32", "kv_type = \"fp32\""},
			{"--kv-type-k", "fp32", "kv_type_k = \"fp32\""},
			{"--kv-type-v", "fp32", "kv_type_v = \"fp32\""},
			{"--split-layer", "-1", "split_layer = -1"},
			{"--expert-ratio", "-0.1", "expert_ratio = -0.1"},
			{"--expert-ratio", "1.1", "expert_ratio = 1.1"},
			{"--hip-vram-budget-gb", "-1", "hip_vram_budget_gb = -1"},
			{"--metal-vram-budget-gb", "-0.5", "metal_vram_budget_gb = -0.5"},
			{"--moe-cache-gb", "-0.5", "moe_cache_gb = -0.5"},
			{"--moe-cache-slots", "-1", "moe_cache_slots = -1"},
			{"--moe-cold-tier", "disk", "moe_cold_tier = \"disk\""},
			{"--first-gpu", "tpu", "first_gpu = \"tpu\""},
			{"--second-gpu", "tpu", "second_gpu = \"tpu\""},
			{"--prefill-gpu", "tpu", "prefill_gpu = \"tpu\""},
			{"--decode-gpu", "tpu", "decode_gpu = \"tpu\""},
			{"--draft-mode", "bogus", "draft_mode = \"bogus\""},
			{"--draft-tokens", "0", "draft_tokens = 0"},
			{"--weights", "int2", "weights = \"int2\""},
			{"--matmul-path", "npu", "matmul_path = \"npu\""},
			{"--vision-gpu", "npu", "vision_gpu = \"npu\""},
			{"--max-pdf-pages", "0", "max_pdf_pages = 0"},
			{"--max-pdf-pages", "33", "max_pdf_pages = 33"},
			{"--pdf-dpi", "71", "pdf_dpi = 71"},
			{"--pdf-dpi", "301", "pdf_dpi = 301"},
			{"--video-fps", "0.05", "video_fps = 0.05"},
			{"--video-fps", "30.5", "video_fps = 30.5"},
			{"--max-video-frames", "0", "max_video_frames = 0"},
			{"--max-video-frames", "129", "max_video_frames = 129"},
			{"--max-video-bytes", "1048575", "max_video_bytes = 1048575"},
			{"--max-video-bytes", "268435457", "max_video_bytes = 268435457"},
			{"--max-audio-bytes", "1048575", "max_audio_bytes = 1048575"},
			{"--max-audio-bytes", "268435457", "max_audio_bytes = 268435457"},
			{"--max-audio-seconds", "0", "max_audio_seconds = 0"},
			{"--max-audio-seconds", "28801", "max_audio_seconds = 28801"},
			{"--max-tts-chars", "63", "max_tts_chars = 63"},
			{"--max-tts-chars", "32769", "max_tts_chars = 32769"},
			{"--max-tts-seconds", "0", "max_tts_seconds = 0"},
			{"--max-tts-seconds", "1801", "max_tts_seconds = 1801"},
			{"--pd-min-prompt-tokens", "-1", "pd_min_prompt_tokens = -1"},
		};
		for (const ParityRejection &tc : cases) {
			EngineOptions o{};
			std::string cli_err;
			const int cli_rc = parse_argv({tc.flag, tc.cli_val}, o, cli_err);
			CHECK(cli_rc < 0);
			CHECK(!cli_err.empty());

			write_file(toml_path,
			           "[router]\ndiscover_cache = false\n\n[[models]]\nid = \"m\"\n"
			           "model = \"./model.gguf\"\n" +
			                   std::string(tc.toml_line) + "\n");
			RouterConfig rcfg;
			std::string toml_err;
			const int toml_rc =
				load_router_config(toml_path, models_dir, false, rcfg, &toml_err);
			CHECK(toml_rc == -EINVAL);
			CHECK(!toml_err.empty());
		}

		/* Additional CLI-only range bounds (samplers, ngram). */
		const std::pair<const char *, const char *> cli_only_bad[] = {
			{"--ngram-min-match", "0"},
			{"--ngram-min-match", "65"},
			{"--min-p", "-0.1"},
			{"--min-p", "1.1"},
			{"--typical-p", "0.0"},
			{"--typical-p", "1.1"},
			{"--repeat-penalty", "0.0"},
			{"--repeat-penalty", "10.1"},
			{"--repeat-last-n", "-2"},
			{"--repeat-last-n", "4097"},
			{"--xtc-probability", "-0.1"},
			{"--xtc-probability", "1.1"},
			{"--xtc-threshold", "-0.1"},
			{"--xtc-threshold", "0.6"},
			{"--dry-multiplier", "-0.1"},
			{"--dry-multiplier", "10.1"},
			{"--dry-base", "0.9"},
			{"--dry-base", "10.1"},
			{"--dry-allowed-length", "0"},
			{"--dry-allowed-length", "257"},
			{"--dry-penalty-last-n", "-2"},
			{"--dry-penalty-last-n", "4097"},
		};
		for (const auto &p : cli_only_bad) {
			EngineOptions o{};
			std::string cli_err;
			CHECK(parse_argv({p.first, p.second}, o, cli_err) < 0);
			CHECK(!cli_err.empty());
		}

		/* TOML caps VRAM / MoE budgets at 1048576 GB while CLI accepts any finite >= 0. */
		for (const auto &toml_cap : std::vector<std::pair<const char *, const char *>>{
			     {"--hip-vram-budget-gb", "hip_vram_budget_gb = 2000000"},
			     {"--metal-vram-budget-gb", "metal_vram_budget_gb = 2000000"},
			     {"--moe-cache-gb", "moe_cache_gb = 2000000"},
		     }) {
			EngineOptions o{};
			std::string cli_err;
			CHECK(parse_argv({toml_cap.first, "2000000"}, o, cli_err) == 0);

			write_file(toml_path,
			           "[router]\ndiscover_cache = false\n\n[[models]]\nid = \"m\"\n"
			           "model = \"./model.gguf\"\n" +
			                   std::string(toml_cap.second) + "\n");
			RouterConfig rcfg;
			std::string toml_err;
			CHECK(load_router_config(toml_path, models_dir, false, rcfg, &toml_err) ==
			      -EINVAL);
			CHECK(!toml_err.empty());
		}
		{
			EngineOptions o{};
			std::string cli_err;
			CHECK(parse_argv({"--cuda-vram-budget-gb", "2000000"}, o, cli_err) == 0);
			CHECK_NEAR(o.cuda_vram_budget_gb, 2000000.0, 1.0);
		}
	}

	/* Full parse -> finalize -> emit -> parse -> finalize explicit-flag preservation. */
	{
		auto parse_and_finalize = [](const std::vector<std::string> &args,
		                             EngineOptions &out, cli::EngineCliState &state) {
			std::vector<std::string> mut = args;
			std::vector<char *> ptrs;
			ptrs.reserve(mut.size() + 1u);
			char prog[] = "cinder-serve";
			ptrs.push_back(prog);
			for (std::string &s : mut)
				ptrs.push_back(s.data());
			const int argc = static_cast<int>(ptrs.size());
			for (int i = 1; i < argc; ++i) {
				CHECK(cli::try_parse_engine_flag(argc, ptrs.data(), i, out,
				                                 state) == 1);
			}
			cli::finalize_engine_options(out, state);
		};

		/* 1. Explicit `--draft-hybrid-agree 1` across GPUs must survive emit -> re-parse -> finalize. */
		{
			EngineOptions o1{};
			cli::EngineCliState s1{};
			parse_and_finalize({"--mode", "speculative", "--draft-mode", "mtp",
			                    "--draft-gpu", "hip", "--target-gpu", "metal",
			                    "--draft-hybrid-agree", "1"},
			                   o1, s1);
			CHECK(s1.hybrid_agree_set);
			CHECK(o1.explicit_flags.draft_hybrid_agree_set);
			CHECK(o1.hybrid_draft.copy_agree_tokens == 1u);
			CHECK(o1.hybrid_draft.enable_prompt_copy);

			std::vector<std::string> emitted;
			append_bound_engine_argv(o1, EngineOptions{}, emitted);
			bool saw_agree = false;
			bool saw_pd = false;
			for (size_t i = 0u; i < emitted.size(); ++i) {
				if (emitted[i] == "--draft-hybrid-agree" &&
				    i + 1u < emitted.size() && emitted[i + 1u] == "1") {
					saw_agree = true;
				}
				if (emitted[i] == "--pd-min-prompt-tokens")
					saw_pd = true;
			}
			CHECK(saw_agree);
			/* Omitted pd_min_prompt_tokens (finalized to 256) must NOT be emitted as explicit. */
			CHECK(!saw_pd);

			EngineOptions o2{};
			cli::EngineCliState s2{};
			parse_and_finalize(emitted, o2, s2);
			CHECK(s2.hybrid_agree_set);
			CHECK(o2.explicit_flags.draft_hybrid_agree_set);
			CHECK(o2.hybrid_draft.copy_agree_tokens == 1u);
			CHECK(o2.hybrid_draft.enable_prompt_copy);
			CHECK(o2.pd_min_prompt_tokens == kDefaultPdMinPromptTokens);
			CHECK(!o2.explicit_flags.pd_min_prompt_tokens_set);
			CHECK(!s2.pd_min_prompt_tokens_set);
		}

		/* 2. Explicit `--pd-min-prompt-tokens 256` IS emitted and stays explicit. */
		{
			EngineOptions o1{};
			cli::EngineCliState s1{};
			parse_and_finalize({"--pd-min-prompt-tokens", "256"}, o1, s1);
			CHECK(s1.pd_min_prompt_tokens_set);
			CHECK(o1.explicit_flags.pd_min_prompt_tokens_set);
			CHECK(o1.pd_min_prompt_tokens == 256u);

			std::vector<std::string> emitted;
			append_bound_engine_argv(o1, EngineOptions{}, emitted);
			bool saw_pd = false;
			for (size_t i = 0u; i + 1u < emitted.size(); ++i) {
				if (emitted[i] == "--pd-min-prompt-tokens" &&
				    emitted[i + 1u] == "256")
					saw_pd = true;
			}
			CHECK(saw_pd);

			EngineOptions o2{};
			cli::EngineCliState s2{};
			parse_and_finalize(emitted, o2, s2);
			CHECK(s2.pd_min_prompt_tokens_set);
			CHECK(o2.explicit_flags.pd_min_prompt_tokens_set);
			CHECK(o2.pd_min_prompt_tokens == 256u);
		}

		/* 3. KV override precedence (`--kv-type` + `--kv-type-k`/`--kv-type-v`) in both orders. */
		for (const auto &args : std::vector<std::vector<std::string>>{
			     {"--kv-type", "q8_0", "--kv-type-k", "q4_0"},
			     {"--kv-type-k", "q4_0", "--kv-type", "q8_0"},
		     }) {
			EngineOptions o1{};
			cli::EngineCliState s1{};
			parse_and_finalize(args, o1, s1);
			CHECK(o1.kv_type_k == KvCacheType::Q4_0);
			CHECK(o1.kv_type_v == KvCacheType::Q8_0);

			std::vector<std::string> emitted;
			append_bound_engine_argv(o1, EngineOptions{}, emitted);
			EngineOptions o2{};
			cli::EngineCliState s2{};
			parse_and_finalize(emitted, o2, s2);
			CHECK(o2.kv_type_k == KvCacheType::Q4_0);
			CHECK(o2.kv_type_v == KvCacheType::Q8_0);
		}
	}

	/* Float parser edge cases: NaN, Inf, -Inf, overflow, underflow, leading/trailing spaces, boundaries. */
	{
		float f = 0.0f;
		double d = 0.0;
		for (const char *bad :
		     {"", "   ", "NaN", "nan", "-nan", "Inf", "inf", "-Inf", "+Inf", "infinity",
		      "1.5 ", "1.5abc", "1e40", "-1e40", "1e-50"}) {
			CHECK(!parse_option_f32(bad, f));
		}
		for (const char *bad :
		     {"", "   ", "NaN", "nan", "-nan", "Inf", "inf", "-Inf", "+Inf", "infinity",
		      "1.5 ", "1.5abc", "1e400", "-1e400", "1e-400"}) {
			CHECK(!parse_option_f64(bad, d));
		}
		/* Leading whitespace accepted (matching std::strtof/std::strtod), 1e-50 valid in f64. */
		CHECK(parse_option_f32(" 1.5", f) && std::fabs(f - 1.5f) < 1e-6f);
		CHECK(parse_option_f64(" 24.1", d) && std::fabs(d - 24.1) < 1e-12);
		CHECK(parse_option_f64("1e-50", d) && d > 0.0 && d < 1e-49);
		CHECK(parse_option_f32("0", f) && f == 0.0f);

		for (const char *bad_cli : {"NaN", "Inf", "-Inf", "1e40", "1e-50", "-0.001"}) {
			EngineOptions o{};
			std::string cli_err;
			CHECK(parse_argv({"--hip-vram-budget-gb", bad_cli}, o, cli_err) < 0);
			CHECK(!cli_err.empty());
		}
		/* Boundary checks on [0, 1] and [0.1, 30.0]. */
		{
			EngineOptions o{};
			std::string err;
			CHECK(parse_argv({"--expert-ratio", "0.0"}, o, err) == 0);
			CHECK(parse_argv({"--expert-ratio", "1.0"}, o, err) == 0);
			CHECK(parse_argv({"--video-fps", "0.1"}, o, err) == 0);
			CHECK(parse_argv({"--video-fps", "30.0"}, o, err) == 0);
			CHECK(parse_argv({"--video-fps", "NaN"}, o, err) < 0);
			CHECK(parse_argv({"--video-fps", "Inf"}, o, err) < 0);
		}
	}

	std::printf(
		"  [PASS] bound option round-trip, usage coverage, and CLI/TOML range parity\n");
}

} /* namespace */

int main()
{
	std::printf("Running engine_options round-trip tests...\n");
	test_spec_table_invariants();
	test_router_reserved_extra_args_rejected();
	test_canonical_enum_roundtrips();
	test_router_to_child_argv_roundtrip();
	test_cinder_daemon_check_canonical_gpu_parsing();
	test_bound_options_roundtrip_and_parity();
	std::printf("All engine_options round-trip tests passed.\n");
	return 0;
}
