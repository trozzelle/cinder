/*
 * Cinder Stage 2b.1 / 2b.2: engine/main.cpp
 *
 * CLI frontend (`cinder-infer`) for DualGpuEngine supporting single-cpu,
 * single-metal, single-hip, layer-split, expert-split, speculative
 * (external & native MTP), and prefill-decode modes.
 */

#include "scheduler.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cinder;

void print_usage(const char *prog)
{
	std::fprintf(stderr,
		"Usage: %s --model <path> [options]\n\n"
		"Model & Mode:\n"
		"  --model <path>              GGUF file or MLX safetensors directory path (required)\n"
		"  --draft-model <path>        Draft model path (GGUF or MLX, speculative external mode)\n"
		"  --mtp-model <path>          Optional separate MTP model path (--draft-mode mtp)\n"
		"  --mode <mode>               single-cpu | single-metal | single-hip |\n"
		"                              layer-split | expert-split | speculative | prefill-decode\n"
		"                              (default: single-metal)\n\n"
		"Multi-GPU Placement:\n"
		"  --split-layer <N>           Layer split index (0 = auto VRAM/bandwidth aware)\n"
		"  --hip-vram-budget-gb <GB>   R9700 VRAM budget for auto layer/expert split (default: 28.0)\n"
		"  --expert-ratio <float>      Fraction of routed experts on worker GPU (0 = auto)\n"
		"  --first-gpu <dev>           Primary/first GPU (cpu|metal|hip; default: hip for layer-split,\n"
		"                              metal for expert-split)\n"
		"  --second-gpu <dev>          Secondary/worker GPU (cpu|metal|hip; default: metal for layer-split,\n"
		"                              hip for expert-split)\n"
		"  --prefill-gpu <dev>         Prefill GPU for prefill-decode (default: hip)\n"
		"  --decode-gpu <dev>          Decode GPU for prefill-decode (default: metal)\n"
		"  --draft-mode <mode>         Speculative drafter: external | mtp (default: external)\n"
		"  --draft-gpu <dev>           Draft GPU for speculative (default: hip)\n"
		"  --target-gpu <dev>          Target GPU for speculative (default: metal)\n"
		"  --draft-tokens <K>          Draft tokens per speculative round (default: 4)\n\n"
		"Prompt & Sampling:\n"
		"  --prompt <text>             Input prompt (default: \"Hello\")\n"
		"  --system <text>             Optional system prompt for chat template\n"
		"  --no-chat / --raw           Pass prompt directly without chat template\n"
		"  --chat                      Wrap prompt in model chat template (default)\n"
		"  --max-tokens <N>            Max generated tokens (default: 64)\n"
		"  --context-len <N>           Context / KV cache length (default: 2048)\n"
		"  --prefill-chunk <N>         Prefill chunk size in tokens (default: 128)\n"
		"  --temp <float>              Sampling temperature, 0 = greedy (default: 0.0)\n"
		"  --top-k <N>                 Top-k filter when temp > 0 (default: 40)\n"
		"  --top-p <float>             Top-p nucleus filter when temp > 0 (default: 0.95)\n"
		"  --seed <N>                  RNG seed (default: 42)\n"
		"  --prefix-cache-slots <N>    Max prefix cache entries (0 disables, default: 4)\n"
		"  --prefix-cache-mb <M>       Prefix cache host RAM cap in MiB (default: 4096)\n\n"
		"Fabric & Diagnostics:\n"
		"  --wire-f32                  Transfer FP32 hidden states instead of FP16\n"
		"  --force-staged              Force staged copy baseline (A/B test)\n"
		"  --dump-logits               Print top-5 final step logits to stderr\n"
		"  --hip-lib <path>            Path to libamdhip64.dylib (or CINDER_HIP_LIB)\n"
		"  --hsaco <path>              Path to r9700_ops.hsaco (or CINDER_HSACO)\n"
		"  --help / -h                 Show this help message\n",
		prog ? prog : "cinder-infer");
}

bool parse_mode(const std::string &s, ExecMode &out)
{
	if (s == "single-cpu" || s == "cpu") {
		out = ExecMode::SingleCpu;
		return true;
	}
	if (s == "single-metal" || s == "metal") {
		out = ExecMode::SingleMetal;
		return true;
	}
	if (s == "single-hip" || s == "hip") {
		out = ExecMode::SingleHip;
		return true;
	}
	if (s == "layer-split") {
		out = ExecMode::LayerSplit;
		return true;
	}
	if (s == "expert-split") {
		out = ExecMode::ExpertSplit;
		return true;
	}
	if (s == "speculative") {
		out = ExecMode::Speculative;
		return true;
	}
	if (s == "prefill-decode") {
		out = ExecMode::PrefillDecode;
		return true;
	}
	return false;
}

const char *mode_name(ExecMode m)
{
	switch (m) {
	case ExecMode::SingleCpu:     return "single-cpu";
	case ExecMode::SingleMetal:   return "single-metal";
	case ExecMode::SingleHip:     return "single-hip";
	case ExecMode::LayerSplit:    return "layer-split";
	case ExecMode::ExpertSplit:   return "expert-split";
	case ExecMode::Speculative:   return "speculative";
	case ExecMode::PrefillDecode: return "prefill-decode";
	}
	return "unknown";
}

bool parse_draft_mode(const std::string &s, DraftMode &out)
{
	if (s == "external") {
		out = DraftMode::External;
		return true;
	}
	if (s == "mtp") {
		out = DraftMode::Mtp;
		return true;
	}
	return false;
}

bool parse_gpu(const std::string &s, GpuChoice &out)
{
	if (s == "cpu") {
		out = GpuChoice::Cpu;
		return true;
	}
	if (s == "metal") {
		out = GpuChoice::Metal;
		return true;
	}
	if (s == "hip" || s == "r9700") {
		out = GpuChoice::Hip;
		return true;
	}
	return false;
}

bool parse_u32(const char *s, uint32_t &out)
{
	if (!s || !std::isdigit(static_cast<unsigned char>(s[0])))
		return false;
	char *end = nullptr;
	errno = 0;
	unsigned long v = std::strtoul(s, &end, 10);
	if (errno != 0 || end == s || *end != '\0' || v > 0xFFFFFFFFul)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

bool parse_u64(const char *s, uint64_t &out)
{
	if (!s || !std::isdigit(static_cast<unsigned char>(s[0])))
		return false;
	char *end = nullptr;
	errno = 0;
	unsigned long long v = std::strtoull(s, &end, 10);
	if (errno != 0 || end == s || *end != '\0')
		return false;
	out = static_cast<uint64_t>(v);
	return true;
}

bool parse_f32(const char *s, float &out)
{
	if (!s || *s == '\0')
		return false;
	char *end = nullptr;
	errno = 0;
	float v = std::strtof(s, &end);
	if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v))
		return false;
	out = v;
	return true;
}

const char *arch_fallback_name(const ModelConfig &cfg)
{
	if (!cfg.arch_name.empty())
		return cfg.arch_name.c_str();
	switch (cfg.arch) {
	case ArchKind::Llama:     return "llama";
	case ArchKind::Qwen2:     return "qwen2";
	case ArchKind::Qwen3:     return "qwen3";
	case ArchKind::Qwen35:    return "qwen35";
	case ArchKind::Qwen35Moe: return "qwen35moe";
	case ArchKind::Qwen4Exp:  return "qwen4exp";
	}
	return "unknown";
}

} /* anonymous namespace */

int main(int argc, char **argv)
{
	EngineOptions opts;
	std::string prompt = "Hello";
	std::string system_prompt;
	bool use_chat = true;
	bool first_gpu_set  = false;
	bool second_gpu_set = false;

	if (const char *env_hip = std::getenv("CINDER_HIP_LIB"))
		opts.hip_lib_path = env_hip;
	if (const char *env_hsaco = std::getenv("CINDER_HSACO"))
		opts.hsaco_path = env_hsaco;

	auto require_arg = [&](int &i, const char *flag) -> const char * {
		if (i + 1 >= argc) {
			std::fprintf(stderr, "Error: %s requires a value\n", flag);
			return nullptr;
		}
		return argv[++i];
	};

	for (int i = 1; i < argc; i++) {
		std::string arg = argv[i];
		if (arg == "--help" || arg == "-h") {
			print_usage(argv[0]);
			return 0;
		} else if (arg == "--model") {
			const char *v = require_arg(i, "--model");
			if (!v) return 2;
			opts.model_path = v;
		} else if (arg == "--draft-model") {
			const char *v = require_arg(i, "--draft-model");
			if (!v) return 2;
			opts.draft_model_path = v;
		} else if (arg == "--mtp-model") {
			const char *v = require_arg(i, "--mtp-model");
			if (!v) return 2;
			opts.mtp_model_path = v;
		} else if (arg == "--mode") {
			const char *v = require_arg(i, "--mode");
			if (!v || !parse_mode(v, opts.mode)) {
				std::fprintf(stderr, "Error: invalid --mode '%s'\n", v ? v : "");
				return 2;
			}
		} else if (arg == "--split-layer") {
			const char *v = require_arg(i, "--split-layer");
			if (!v || !parse_u32(v, opts.split_layer)) {
				std::fprintf(stderr, "Error: invalid --split-layer\n");
				return 2;
			}
		} else if (arg == "--hip-vram-budget-gb") {
			const char *v = require_arg(i, "--hip-vram-budget-gb");
			if (!v || !parse_f32(v, opts.hip_vram_budget_gb) || opts.hip_vram_budget_gb <= 0.0f) {
				std::fprintf(stderr, "Error: invalid --hip-vram-budget-gb\n");
				return 2;
			}
		} else if (arg == "--expert-ratio") {
			const char *v = require_arg(i, "--expert-ratio");
			if (!v || !parse_f32(v, opts.expert_ratio) ||
			    opts.expert_ratio < 0.0f || opts.expert_ratio > 1.0f) {
				std::fprintf(stderr, "Error: invalid --expert-ratio (must be in [0.0, 1.0])\n");
				return 2;
			}
		} else if (arg == "--draft-mode") {
			const char *v = require_arg(i, "--draft-mode");
			if (!v || !parse_draft_mode(v, opts.draft_mode)) {
				std::fprintf(stderr, "Error: invalid --draft-mode '%s'\n", v ? v : "");
				return 2;
			}
		} else if (arg == "--first-gpu") {
			const char *v = require_arg(i, "--first-gpu");
			if (!v || !parse_gpu(v, opts.first_gpu)) {
				std::fprintf(stderr, "Error: invalid --first-gpu\n");
				return 2;
			}
			first_gpu_set = true;
		} else if (arg == "--second-gpu") {
			const char *v = require_arg(i, "--second-gpu");
			if (!v || !parse_gpu(v, opts.second_gpu)) {
				std::fprintf(stderr, "Error: invalid --second-gpu\n");
				return 2;
			}
			second_gpu_set = true;
		} else if (arg == "--prefill-gpu") {
			const char *v = require_arg(i, "--prefill-gpu");
			if (!v || !parse_gpu(v, opts.prefill_gpu)) {
				std::fprintf(stderr, "Error: invalid --prefill-gpu\n");
				return 2;
			}
		} else if (arg == "--decode-gpu") {
			const char *v = require_arg(i, "--decode-gpu");
			if (!v || !parse_gpu(v, opts.decode_gpu)) {
				std::fprintf(stderr, "Error: invalid --decode-gpu\n");
				return 2;
			}
		} else if (arg == "--draft-gpu") {
			const char *v = require_arg(i, "--draft-gpu");
			if (!v || !parse_gpu(v, opts.draft_gpu)) {
				std::fprintf(stderr, "Error: invalid --draft-gpu\n");
				return 2;
			}
		} else if (arg == "--target-gpu") {
			const char *v = require_arg(i, "--target-gpu");
			if (!v || !parse_gpu(v, opts.target_gpu)) {
				std::fprintf(stderr, "Error: invalid --target-gpu\n");
				return 2;
			}
		} else if (arg == "--draft-tokens") {
			const char *v = require_arg(i, "--draft-tokens");
			if (!v || !parse_u32(v, opts.draft_tokens) || opts.draft_tokens == 0u) {
				std::fprintf(stderr, "Error: invalid --draft-tokens\n");
				return 2;
			}
		} else if (arg == "--prompt") {
			const char *v = require_arg(i, "--prompt");
			if (!v) return 2;
			prompt = v;
		} else if (arg == "--system") {
			const char *v = require_arg(i, "--system");
			if (!v) return 2;
			system_prompt = v;
		} else if (arg == "--no-chat" || arg == "--raw") {
			use_chat = false;
		} else if (arg == "--chat") {
			use_chat = true;
		} else if (arg == "--max-tokens") {
			const char *v = require_arg(i, "--max-tokens");
			if (!v || !parse_u32(v, opts.max_tokens)) {
				std::fprintf(stderr, "Error: invalid --max-tokens\n");
				return 2;
			}
		} else if (arg == "--context-len" || arg == "--context") {
			const char *v = require_arg(i, arg.c_str());
			if (!v || !parse_u32(v, opts.context_len) || opts.context_len == 0u) {
				std::fprintf(stderr, "Error: invalid %s\n", arg.c_str());
				return 2;
			}
		} else if (arg == "--prefill-chunk") {
			const char *v = require_arg(i, "--prefill-chunk");
			if (!v || !parse_u32(v, opts.prefill_chunk) || opts.prefill_chunk == 0u) {
				std::fprintf(stderr, "Error: invalid --prefill-chunk\n");
				return 2;
			}
		} else if (arg == "--temp") {
			const char *v = require_arg(i, "--temp");
			if (!v || !parse_f32(v, opts.temperature) || opts.temperature < 0.0f) {
				std::fprintf(stderr, "Error: invalid --temp\n");
				return 2;
			}
		} else if (arg == "--top-k") {
			const char *v = require_arg(i, "--top-k");
			if (!v || !parse_u32(v, opts.top_k)) {
				std::fprintf(stderr, "Error: invalid --top-k\n");
				return 2;
			}
		} else if (arg == "--prefix-cache-slots") {
			const char *v = require_arg(i, "--prefix-cache-slots");
			if (!v || !parse_u32(v, opts.prefix_cache_slots)) {
				std::fprintf(stderr, "Error: invalid --prefix-cache-slots\n");
				return 2;
			}
		} else if (arg == "--prefix-cache-mb") {
			const char *v = require_arg(i, "--prefix-cache-mb");
			uint32_t mb = 0u;
			if (!v || !parse_u32(v, mb)) {
				std::fprintf(stderr, "Error: invalid --prefix-cache-mb\n");
				return 2;
			}
			opts.prefix_cache_mb = mb;
		} else if (arg == "--top-p") {
			const char *v = require_arg(i, "--top-p");
			if (!v || !parse_f32(v, opts.top_p) || opts.top_p <= 0.0f || opts.top_p > 1.0f) {
				std::fprintf(stderr, "Error: invalid --top-p\n");
				return 2;
			}
		} else if (arg == "--seed") {
			const char *v = require_arg(i, "--seed");
			if (!v || !parse_u64(v, opts.seed)) {
				std::fprintf(stderr, "Error: invalid --seed\n");
				return 2;
			}
		} else if (arg == "--wire-f32") {
			opts.wire_f32 = true;
		} else if (arg == "--force-staged") {
			opts.force_staged = true;
		} else if (arg == "--dump-logits") {
			opts.dump_logits = true;
		} else if (arg == "--hip-lib") {
			const char *v = require_arg(i, "--hip-lib");
			if (!v) return 2;
			opts.hip_lib_path = v;
		} else if (arg == "--hsaco") {
			const char *v = require_arg(i, "--hsaco");
			if (!v) return 2;
			opts.hsaco_path = v;
		} else {
			std::fprintf(stderr, "Error: unknown argument '%s'\n", arg.c_str());
			print_usage(argv[0]);
			return 2;
		}
	}

	/* Default expert-split placement: Metal primary trunk + HIP worker experts */
	if (opts.mode == ExecMode::ExpertSplit) {
		if (!first_gpu_set)
			opts.first_gpu = GpuChoice::Metal;
		if (!second_gpu_set)
			opts.second_gpu = GpuChoice::Hip;
	}

	if (opts.model_path.empty()) {
		std::fprintf(stderr, "Error: --model <path> is required\n");
		print_usage(argv[0]);
		return 2;
	}

	DualGpuEngine engine;
	std::string err;
	int rc = engine.init(opts, &err);
	if (rc != 0) {
		std::fprintf(stderr, "Error initializing engine (%d): %s\n", rc, err.c_str());
		return 1;
	}

	const ModelConfig &cfg = engine.config();
	const Tokenizer &tok = engine.tokenizer();

	std::string formatted = use_chat
					? tok.format_chat_prompt(cfg.arch, prompt, system_prompt)
					: prompt;
	const bool add_bos = tok.should_add_bos(formatted);
	std::vector<int32_t> prompt_ids = tok.encode(formatted, add_bos);
	if (prompt_ids.empty()) {
		std::fprintf(stderr, "Error: prompt tokenized to 0 tokens\n");
		engine.shutdown();
		return 1;
	}

	RunStats stats;
	bool printed_any = false;
	rc = engine.generate(
		prompt_ids, opts.max_tokens, stats,
		[&](int32_t token_id, const std::string &piece) {
			(void)token_id;
			if (!piece.empty()) {
				std::fwrite(piece.data(), 1u, piece.size(), stdout);
				std::fflush(stdout);
				printed_any = true;
			}
		},
		&err);

	if (printed_any)
		std::fputc('\n', stdout);
	std::fflush(stdout);

	if (rc != 0) {
		std::fprintf(stderr, "Error during generation (%d): %s\n", rc, err.c_str());
		engine.shutdown();
		return 1;
	}

	std::fprintf(stderr,
		"[cinder-infer] mode=%s arch=%s prompt_tokens=%u generated_tokens=%u "
		"prefill_tok_s=%.2f decode_tok_s=%.2f handoff_us=%.1f "
		"state_transfer_ms=%.2f spec_accept_rate=%.3f spec_zero_replay=%s "
		"expert_split_active=%llu expert_split_skip=%llu zero_copy=%s\n",
		mode_name(opts.mode),
		arch_fallback_name(cfg),
		stats.prompt_tokens,
		stats.generated_tokens,
		stats.prefill_tok_s(),
		stats.decode_tok_s(),
		stats.mean_handoff_us(),
		stats.state_transfer_ms,
		stats.spec_accept_rate(),
		stats.spec_zero_replay ? "true" : "false",
		static_cast<unsigned long long>(stats.expert_split_active_layers),
		static_cast<unsigned long long>(stats.expert_split_skip_layers),
		stats.shared_zero_copy ? "true" : "false");

	if (opts.dump_logits && !stats.last_logits.empty()) {
		const size_t n = stats.last_logits.size();
		const size_t k = std::min<size_t>(5u, n);
		std::vector<std::pair<float, uint32_t>> top;
		top.reserve(n);
		for (size_t i = 0; i < n; i++)
			top.emplace_back(stats.last_logits[i], static_cast<uint32_t>(i));
		std::partial_sort(top.begin(), top.begin() + static_cast<ptrdiff_t>(k), top.end(),
				  [](const auto &a, const auto &b) {
					  const bool an = std::isnan(a.first);
					  const bool bn = std::isnan(b.first);
					  if (an != bn)
						  return !an;
					  if (a.first != b.first)
						  return a.first > b.first;
					  return a.second < b.second;
				  });
		std::fprintf(stderr, "[cinder-infer] top-%zu logits:", k);
		for (size_t i = 0; i < k; i++)
			std::fprintf(stderr, " %u=%.6f", top[i].second, top[i].first);
		std::fprintf(stderr, "\n");
	}

	engine.shutdown();
	return 0;
}
