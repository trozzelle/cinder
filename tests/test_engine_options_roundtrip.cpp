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

	std::set<std::string_view> seen;
	for (const EngineOptionSpec &spec : specs) {
		CHECK(spec.flag.size() > 2u);
		CHECK(spec.flag.rfind("--", 0u) == 0u);
		CHECK(seen.insert(spec.flag).second);
		const EngineOptionSpec *found = find_engine_option_spec(spec.flag);
		CHECK(found == &spec);
	}
	CHECK(find_engine_option_spec("--nonexistent-engine-flag") == nullptr);
	CHECK(find_engine_option_spec("-m") == nullptr);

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
	CHECK(reserved_count == 63u);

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
		c.plan.first_gpu = FitGpuChoice::Hip;
		c.plan.second_gpu = FitGpuChoice::Metal;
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
		c.plan.first_gpu = FitGpuChoice::Metal;
		c.plan.second_gpu = FitGpuChoice::Hip;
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
		c.plan.first_gpu = FitGpuChoice::Hip;
		c.plan.second_gpu = FitGpuChoice::Metal;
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
		c.plan.first_gpu = FitGpuChoice::Hip;
		c.plan.second_gpu = FitGpuChoice::Metal;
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
		c.plan.first_gpu = FitGpuChoice::Metal;
		c.plan.second_gpu = FitGpuChoice::Hip;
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
		c.plan.first_gpu = FitGpuChoice::Metal;
		c.plan.second_gpu = FitGpuChoice::Metal;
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
		c.plan.first_gpu = FitGpuChoice::Metal;
		c.plan.second_gpu = FitGpuChoice::Metal;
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
		c.plan.first_gpu = FitGpuChoice::Hip;
		c.plan.second_gpu = FitGpuChoice::Hip;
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
		c.plan.first_gpu = FitGpuChoice::Metal;
		c.plan.second_gpu = FitGpuChoice::Metal;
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
			CHECK(e.first_gpu == static_cast<GpuChoice>(tc.plan.first_gpu));
			CHECK(e.second_gpu == static_cast<GpuChoice>(tc.plan.second_gpu));
		}
		if (tc.plan.chosen_mode == ExecMode::PrefillDecode ||
		    tc.plan.chosen_mode == ExecMode::PrefillAccel) {
			CHECK(e.prefill_gpu == static_cast<GpuChoice>(tc.plan.first_gpu));
			CHECK(e.decode_gpu == static_cast<GpuChoice>(tc.plan.second_gpu));
		}
		if (tc.plan.chosen_mode == ExecMode::Speculative) {
			CHECK(e.target_gpu == static_cast<GpuChoice>(tc.plan.first_gpu));
			CHECK(e.draft_gpu == static_cast<GpuChoice>(tc.plan.second_gpu));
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

} /* namespace */

int main()
{
	std::printf("Running engine_options round-trip tests...\n");
	test_spec_table_invariants();
	test_router_reserved_extra_args_rejected();
	test_canonical_enum_roundtrips();
	test_router_to_child_argv_roundtrip();
	test_cinder_daemon_check_canonical_gpu_parsing();
	std::printf("All engine_options round-trip tests passed.\n");
	return 0;
}
