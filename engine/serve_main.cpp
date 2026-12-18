/*
 * Cinder Stage 2b.3a: engine/serve_main.cpp
 *
 * OpenAI-compatible HTTP/SSE server binary (`cinder-serve`) with clean
 * SIGINT/SIGTERM self-pipe shutdown for llama-swap and launchd.
 */
#include "cli_options.h"
#include "server.h"
#include "model_fit.h"
#include "backend.h"
#include "tool_call.h"

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <unistd.h>

namespace {

using namespace cinder;

int g_sig_pipe[2] = {-1, -1};

void on_signal(int /*sig*/)
{
	if (g_sig_pipe[1] >= 0) {
		char b = 1;
		ssize_t ignored = ::write(g_sig_pipe[1], &b, 1);
		(void)ignored;
	}
}

bool signal_received()
{
	if (g_sig_pipe[0] < 0)
		return false;
	struct pollfd pfd{};
	pfd.fd     = g_sig_pipe[0];
	pfd.events = POLLIN;
	return ::poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN) != 0;
}

void print_usage(const char *prog)
{
	std::fprintf(
		stderr,
		"Usage: %s --model <path> [options]\n\n"
		"Server Options:\n"
		"  --host <addr>               Listen address (default: 127.0.0.1), or "
		"unix:/path/to/cinder.sock\n"
		"                              for an owner-only (0600) Unix domain socket "
		"(--port is ignored)\n"
		"  --port <port>               Listen port (default: 18080)\n"
		"  --model-alias <name>        Model ID advertised in /v1/models and /v1/status\n"
		"                              (default: model filename; HF cache snapshots use "
		"org/repo)\n"
		"  --scope-dir <path>          Cinder Scope store directory (default: "
		"$CINDER_SCOPE_DIR or ~/.cache/cinder/scope)\n"
		"  --cors-origin <origins>     Allowed CORS origin(s) for /v1/*: '*' or "
		"comma-separated http(s) origins\n"
		"                              (default: $CINDER_CORS_ORIGIN or loopback browser "
		"origins only)\n"
		"  --api-key <secret>          Require API key via Authorization: Bearer or "
		"X-Api-Key\n"
		"                              (prefer $CINDER_API_KEY env var so secrets stay out "
		"of ps)\n"
		"  --idle-release <dur>        Release the model's memory after this much idle "
		"time: off | <seconds> | 90s | 10m | 1.5h\n"
		"                              (default: off). The next request reloads it; POST "
		"/v1/memory/release releases on demand\n"
		"  --keep-awake / --no-keep-awake  Hold (default) or skip a macOS power assertion "
		"that "
		"prevents idle system sleep while a request is active\n"
		"  --gpu-watchdog-sec <N>      Trip the hung-GPU watchdog when a dispatch is "
		"silent for N seconds: "
		"/health turns 503 'degraded' and inference is refused; 0 disables (default: 120)\n"
		"  --gpu-watchdog-exit         Exit with status 75 on a watchdog trip so a "
		"supervisor restarts "
		"the server\n"
		"  --no-gpu-watchdog-exit      Stay up in the degraded state on a trip (default)\n"
		"  --port-file <path>          Write the bound listen port to this file once "
		"listening (removed on exit)\n"
		"  --slot-save-path <dir>      Directory (0700) enabling POST "
		"/slots/{id}?action=save|restore\n"
		"  --responses-store-max <N>   Max in-memory /v1/responses entries; 0 disables "
		"(default: 1000)\n"
		"  --responses-store-mb <MiB>  Max in-memory /v1/responses memory cap in MiB "
		"(default: 64)\n"
		"  --responses-store-ttl <dur> In-memory /v1/responses TTL: off | <s> | 10m | 24h "
		"(default: 24h)\n"
		"  --max-queue <N>             Max queued HTTP requests before 503 (default: 16)\n"
		"  --max-batch-size <N>        Concurrent batch slots 1..16 (default: 4)\n"
		"  --reasoning-format <fmt>    auto | deepseek | none (default: auto)\n"
		"  --default-enable-thinking <bool>  true | false (default: true)\n"
		"  --chat-template-file <path> Override chat template with an explicit Jinja2 "
		"file\n"
		"  --tool-call-parser <fmt>    auto | none | hermes | qwen_xml | llama3 | inkling2 "
		"|\n"
		"                              glm_xml | kimi_k2 | mistral | deepseek | gemma | "
		"minimax (default: auto)\n\n"
		"Model & Dual-GPU Options:\n"
		"  --model <path>              GGUF file or safetensors directory "
		"(MLX/FP8/NVFP4/compressed-tensors/EXL3) (required)\n"
		"  --draft-model <path>        External draft model path (speculative mode)\n"
		"  --mtp-model <path>          Separate MTP model path (--draft-mode mtp)\n"
		"  --dflash2-model <dir>       DFlash2DraftModel checkpoint directory "
		"(--draft-mode dflash2; draft-gpu must equal target-gpu)\n"
		"  --eagle3-model <dir>        EAGLE-3 drafter checkpoint directory "
		"(--draft-mode eagle3; draft-gpu must equal target-gpu)\n"
		"  --mode <mode>               auto | single-cpu | single-metal | single-hip | "
		"single-cuda |\n"
		"                              layer-split | expert-split | speculative | "
		"prefill-decode | prefill-accel\n"
		"  --auto-policy <policy>      hip-first | metal-first | unified-first | "
		"metal-only | prefill-first | cuda-first\n"
		"                              (default: $CINDER_AUTO_POLICY or hip-first)\n"
		"  --auto-disagg / --no-auto-disagg\n"
		"                              allow auto-fit to upgrade to calibration-gated "
		"prefill-decode / prefill-accel\n"
		"  --estimate-only             Print preflight memory/placement plan and exit (0 "
		"fits, 3 no fit)\n"
		"  --json                      Format --estimate-only output as JSON\n"
		"  --split-layer <N>           Layer split index (0 = auto VRAM aware)\n"
		"  --hip-vram-budget-gb <GB>   HIP GPU VRAM budget for auto split (0 = auto from "
		"GPU VRAM, fallback 28.0)\n"
		"  --cuda-vram-budget-gb <GB>  CUDA GPU VRAM budget for KV pool sizing (0 = auto "
		"from GPU VRAM, fallback 21.0)\n"
		"  --metal-vram-budget-gb <GB> Metal working-set preflight budget in GB (0 = auto, "
		"90%% of recommended working set)\n"
		"  --expert-ratio <float>      Fraction of routed experts on worker GPU (0 = "
		"auto)\n"
		"  --moe-cache-gb <GB>         MoE hot expert cache VRAM cap in GB (0 = auto "
		"fallback when full model does not fit)\n"
		"  --moe-cache-slots <S>       Resident expert slots per MoE layer (0 = auto from "
		"budget)\n"
		"  --moe-cold-tier <tier>      Cold MoE execution policy: auto | gpu-stream | cpu "
		"(default: auto)\n"
		"  --first-gpu / --second-gpu  cpu | metal | hip\n"
		"  --prefill-gpu / --decode-gpu cpu | metal | hip\n"
		"  --pd-min-prompt-tokens <N>  Short-prompt/suffix decode-GPU bypass threshold "
		"(default: 256; 0 = always offload)\n"
		"  --draft-mode <mode>         external | mtp | dflash2 | ngram | eagle3 (default: "
		"external)\n"
		"  --draft-gpu / --target-gpu  cpu | metal | hip\n"
		"  --draft-tokens <K>          Speculative draft tokens per round (default: 4; "
		"dflash2: its block_size - 1; ngram: 8)\n"
		"  --ngram-min-match <N>       Minimum matching tokens for --draft-mode ngram "
		"(default: 4, range 1..64)\n"
		"  --adaptive-draft            Enable empirical hold-cost adaptive draft depth "
		"(default: auto on GPU when --draft-tokens unset)\n"
		"  --no-adaptive-draft         Keep fixed --draft-tokens without adaptive depth\n"
		"  --spec-calibrate            Run startup verify-width warmup calibration for "
		"hold_costs\n"
		"  --no-spec-calibrate         Skip startup verify-width warmup calibration\n"
		"  --draft-hybrid-agree <N>    Promote a prompt-copy continuation (up to 16 "
		"drafts) once its first N tokens agree\n"
		"                              with the neural drafts (default: 1; 0 = whenever it "
		"is longer). On by default\n"
		"                              when draft and target share a GPU; setting it "
		"enables cross-GPU use\n"
		"  --no-prompt-copy            Disable hybrid prompt-copy lookup for mtp / dflash2 "
		"/ eagle3 "
		"speculation\n"
		"  --context-len <N>           KV cache context length (default: 4096)\n"
		"  --max-tokens <N>            Default max_tokens if omitted by client (default: "
		"512)\n"
		"  --prefill-chunk <N>         Prefill chunk size (0 = auto, default: sized to the "
		"free VRAM headroom on\n"
		"                              single-hip / single-metal / prefill-decode / "
		"prefill-accel, else 128)\n"
		"  --min-p <float>             Min-p filter relative to top token when temp > 0 "
		"(default: 0.0, off)\n"
		"  --typical-p <float>         Locally typical sampling threshold when temp > 0 "
		"(default: 1.0, off)\n"
		"  --repeat-penalty <float>    Repetition penalty over recent window (default: "
		"1.0, off)\n"
		"  --repeat-last-n <N>         Token window for --repeat-penalty (-1 = up to 4096, "
		"0 = off, default: 64)\n"
		"  --xtc-probability <float>   XTC sampler activation probability (default: 0.0, "
		"off)\n"
		"  --xtc-threshold <float>     XTC candidate probability threshold in [0, 0.5] "
		"(default: 0.1)\n"
		"  --dry-multiplier <float>    DRY repetition penalty multiplier (default: 0.0, "
		"off)\n"
		"  --dry-base <float>          DRY exponential penalty base >= 1.0 (default: "
		"1.75)\n"
		"  --dry-allowed-length <N>    DRY minimum match length before penalizing "
		"(default: 2)\n"
		"  --dry-penalty-last-n <N>    DRY lookback window (-1 = up to 4096, 0 = off, "
		"default: -1)\n"
		"  --dry-sequence-breaker <s>  Repeatable DRY sequence breaker string (default: "
		"\\n : \" *)\n"
		"  --thinking-token-budget <N> Default max tokens inside <think>...</think> (-1 = "
		"unlimited, default: -1)\n"
		"  --strict-thinking           Forbid unsolicited <think> blocks when thinking is "
		"disabled\n"
		"  --prefix-cache-slots <N>    Max prefix cache snapshots (0 disables, default: "
		"4)\n"
		"  --prefix-cache-mb <M>       Prefix cache host RAM cap in MiB (default: 4096)\n"
		"  --prefix-cache-disk-mb <M>  Persistent SSD prefix cache cap in MiB (0 = off, "
		"default: 0)\n"
		"  --prefix-cache-dir <path>   Persistent prefix cache dir (default: "
		"$CINDER_PREFIX_CACHE_DIR or ~/.cache/cinder/prefix-cache)\n"
		"  --prefix-cache-disk-writes-gb <GB>  Rolling 24h SSD write-wear cap in GiB (0 = "
		"unlimited, default: 20)\n"
		"  --cache-history-spacing <N> Min token spacing for superseded SSD checkpoints (0 "
		"= keep all, default: 512)\n"
		"  --weights <mode>            Load-time in-situ quantization (ISQ) for "
		"F32/F16/BF16 "
		"checkpoints:\n"
		"                              none | auto | q8_0 | fp8 | q4_0 | mlx8 | mlx4 | "
		"mxfp4 "
		"(default: none)\n"
		"  --lora <spec>               Repeatable runtime LoRA adapter: "
		"[<name>=]<path>[:<scale>] (HF PEFT, MLX-LM, or GGUF)\n"
		"  --kv-type <type>            KV cache format for K and V: f16 | bf16 | f8_e4m3 | "
		"fp8 | q8_0 | q4_0 | tq4 | tq3 (default: f16)\n"
		"  --kv-type-k <type>          Override K cache format: f16 | bf16 | f8_e4m3 | fp8 "
		"| q8_0 | q4_0 | tq4 | tq3\n"
		"  --kv-type-v <type>          Override V cache format: f16 | bf16 | f8_e4m3 | fp8 "
		"| q8_0 | q4_0 | tq4 | tq3\n"
		"  --state-format <fmt>        Live recurrent state format (GDN/KDA): fp32 | bf16 "
		"(default: fp32)\n"
		"  --cached-state-format <fmt> Cached snapshot recurrent state format: auto | fp32 "
		"| bf16 | q8_0 (default: auto)\n"
		"  --kv-pool-tokens <N>        Paged KV pool capacity per backend in tokens (0 = "
		"auto)\n"
		"  --kv-pool-grow              Enable dynamic layer-by-layer KV pool growth "
		"(default)\n"
		"  --no-kv-pool-grow           Disable dynamic KV pool growth (pre-allocate full "
		"pool)\n"
		"  --kv-swap-ram-mb <N>        Host-RAM cap in MiB for preempted slot snapshots "
		"when disk swap is enabled (default: 2048)\n"
		"  --kv-swap-disk-mb <N>       Ephemeral NVMe KV swap cap in MiB for preempted "
		"slots (default: 0 = disabled)\n"
		"  --kv-swap-dir <PATH>        Ephemeral NVMe KV swap directory (default: "
		"$CINDER_KV_SWAP_DIR or ~/.cache/cinder/kv-swap)\n"
		"  --kv-swap-disk-writes-gb <N> Rolling 24h SSD write-wear cap in GiB for KV swap "
		"(default: 40, 0 = unlimited)\n"
		"  --wire-f32                  Use FP32 over TB5 shared ring instead of FP16\n"
		"  --force-staged              Force staged copy baseline (A/B test)\n"
		"  --hip-lib <path>            Path to libamdhip64.dylib (or CINDER_HIP_LIB)\n"
		"  --cuda-lib <path>           Path to libcuda.dylib (or CINDER_CUDA_LIB / "
		"MACNV_CUDA_LIB)\n"
		"  --matmul-path <path>        Matmul path: auto | scalar | wmma | mpp (default: "
		"auto)\n"
		"  --no-hip-graph              Disable HIP Graph decode capture on the HIP GPU (or "
		"CINDER_NO_HIP_GRAPH=1)\n"
		"  --no-cuda-graph             Disable CUDA Graph decode capture on the CUDA GPU "
		"(or CINDER_NO_CUDA_GRAPH=1)\n"
		"  --head-screen <mode>        HeadScreen exact top-k LM head: auto | on | off "
		"(default: auto)\n"
		"  --calibration <path>        Load host/model calibration profile (default: "
		"$CINDER_CALIBRATION_PATH or ~/.config/cinder/calibration.json)\n"
		"  --no-calibration            Ignore saved host/model calibration profile (or "
		"CINDER_NO_CALIBRATION=1)\n"
		"  --fast-prefill              Lossy 8-bit activations in R9700 EXL3 / FITQ "
		"prefill matrix kernels (default: off)\n"
		"  --hsaco <path>              Path to r9700_ops.hsaco (or CINDER_HSACO)\n"
		"  --cubin <path>              Path to cuda_sm<XY>_ops.cubin (or CINDER_CUBIN)\n"
		"  --help / -h                 Show this help\n",
		prog ? prog : "cinder-serve");
	std::fprintf(stderr, "\n%s", cli::vision_usage_text());
}

} /* namespace */

int main(int argc, char **argv)
{
	ServerOptions sopts;
	sopts.engine.context_len    = 4096u;
	sopts.engine.max_tokens     = 512u;
	sopts.engine.max_batch_size = 0u; /* 0 = auto default (4) */
	cli::apply_engine_env_defaults(sopts.engine);
	if (const char *env_cors = std::getenv("CINDER_CORS_ORIGIN"); env_cors && env_cors[0] != '\0')
		sopts.cors_origin = env_cors;
	if (const char *env_key = std::getenv("CINDER_API_KEY"); env_key && env_key[0] != '\0')
		sopts.api_key = env_key;
	cli::EngineCliState cli_state;
	bool estimate_only = false;
	bool json_output   = false;

	auto req_arg = [&](int &i, const char *flag) -> const char * {
		if (i + 1 >= argc) {
			std::fprintf(stderr, "Error: %s requires an argument\n", flag);
			return nullptr;
		}
		return argv[++i];
	};

	for (int i = 1; i < argc; i++) {
		std::string a(argv[i]);
		if (a == "--help" || a == "-h") {
			print_usage(argv[0]);
			return 0;
		}
		int shared = cli::try_parse_engine_flag(argc, argv, i, sopts.engine, cli_state);
		if (shared < 0)
			return 2;
		if (shared > 0)
			continue;

		if (a == "--host") {
			const char *v = req_arg(i, "--host");
			if (!v) return 2;
			sopts.host = v;
		} else if (a == "--port") {
			uint32_t p = 0u;
			const char *v = req_arg(i, "--port");
			if (!v || !cli::parse_u32(v, p) || p > 65535u) {
				std::fprintf(stderr, "Error: invalid --port\n");
				return 2;
			}
			sopts.port = static_cast<uint16_t>(p);
		} else if (a == "--model-alias") {
			const char *v = req_arg(i, "--model-alias");
			if (!v) return 2;
			sopts.model_alias = v;
		} else if (a == "--scope-dir") {
			const char *v = req_arg(i, "--scope-dir");
			if (!v) return 2;
			sopts.scope_dir = v;
		} else if (a == "--cors-origin") {
			const char *v = req_arg(i, "--cors-origin");
			if (!v) return 2;
			sopts.cors_origin = v;
		} else if (a == "--api-key") {
			const char *v = req_arg(i, "--api-key");
			if (!v) return 2;
			if (v[0] == '\0') {
				std::fprintf(stderr, "Error: --api-key must not be empty\n");
				return 2;
			}
			sopts.api_key = v;
		} else if (a == "--max-queue") {
			const char *v = req_arg(i, "--max-queue");
			if (!v || !cli::parse_u32(v, sopts.max_queue) || sopts.max_queue == 0u) {
				std::fprintf(stderr, "Error: invalid --max-queue\n");
				return 2;
			}
		} else if (a == "--idle-release") {
			const char *v = req_arg(i, "--idle-release");
			if (!v) return 2;
			if (!parse_idle_release_duration(v, sopts.idle_release_sec)) {
				std::fprintf(stderr,
					     "Error: invalid --idle-release '%s' (expected off, seconds, or a number with an s, m or h suffix)\n",
					     v);
				return 2;
			}
		} else if (a == "--gpu-watchdog-sec") {
			const char *v = req_arg(i, "--gpu-watchdog-sec");
			if (!v || !cli::parse_u32(v, sopts.gpu_watchdog_sec)) {
				std::fprintf(stderr, "Error: invalid --gpu-watchdog-sec (expected "
				                     "whole seconds; 0 disables)\n");
				return 2;
			}
		} else if (a == "--gpu-watchdog-exit") {
			sopts.gpu_watchdog_exit = true;
		} else if (a == "--no-gpu-watchdog-exit") {
			sopts.gpu_watchdog_exit = false;
		} else if (a == "--port-file") {
			const char *v = req_arg(i, "--port-file");
			if (!v) return 2;
			if (v[0] == '\0') {
				std::fprintf(stderr, "Error: --port-file must not be empty\n");
				return 2;
			}
			sopts.port_file = v;
		} else if (a == "--slot-save-path") {
			const char *v = req_arg(i, "--slot-save-path");
			if (!v) return 2;
			if (v[0] == '\0') {
				std::fprintf(stderr, "Error: --slot-save-path must not be empty\n");
				return 2;
			}
			sopts.slot_save_path = v;
		} else if (a == "--responses-store-max") {
			uint32_t m = 0u;
			const char *v = req_arg(i, "--responses-store-max");
			if (!v || !cli::parse_u32(v, m)) {
				std::fprintf(stderr, "Error: invalid --responses-store-max\n");
				return 2;
			}
			sopts.responses_store_max = m;
		} else if (a == "--responses-store-mb") {
			uint32_t mb = 0u;
			const char *v = req_arg(i, "--responses-store-mb");
			if (!v || !cli::parse_u32(v, mb)) {
				std::fprintf(stderr, "Error: invalid --responses-store-mb\n");
				return 2;
			}
			sopts.responses_store_mb = mb;
		} else if (a == "--responses-store-ttl") {
			const char *v = req_arg(i, "--responses-store-ttl");
			if (!v) return 2;
			if (!parse_idle_release_duration(v, sopts.responses_store_ttl_sec)) {
				std::fprintf(stderr,
					     "Error: invalid --responses-store-ttl '%s' (expected off, seconds, or a number with an s, m or h suffix)\n",
					     v);
				return 2;
			}
		} else if (a == "--max-batch-size") {
			const char *v = req_arg(i, "--max-batch-size");
			if (!v || !cli::parse_u32(v, sopts.engine.max_batch_size) ||
			    sopts.engine.max_batch_size == 0u || sopts.engine.max_batch_size > kMaxBatchSlots) {
				std::fprintf(stderr, "Error: --max-batch-size must be in 1..%u\n", kMaxBatchSlots);
				return 2;
			}
		} else if (a == "--reasoning-format") {
			const char *v = req_arg(i, "--reasoning-format");
			if (!v) return 2;
			std::string s(v);
			if (s == "auto")          sopts.reasoning_format = ReasoningFormat::Auto;
			else if (s == "deepseek") sopts.reasoning_format = ReasoningFormat::DeepSeek;
			else if (s == "none")     sopts.reasoning_format = ReasoningFormat::None;
			else { std::fprintf(stderr, "Error: invalid --reasoning-format\n"); return 2; }
		} else if (a == "--default-enable-thinking") {
			const char *v = req_arg(i, "--default-enable-thinking");
			if (!v) return 2;
			if (std::strcmp(v, "true") == 0 || std::strcmp(v, "1") == 0) {
				sopts.default_enable_thinking = true;
			} else if (std::strcmp(v, "false") == 0 || std::strcmp(v, "0") == 0) {
				sopts.default_enable_thinking = false;
			} else {
				std::fprintf(stderr, "Error: invalid --default-enable-thinking\n");
				return 2;
			}
		} else if (a == "--thinking-token-budget") {
			const char *v = req_arg(i, "--thinking-token-budget");
			int32_t budget = -1;
			if (!v || !cli::parse_i32(v, budget) || budget < -1) {
				std::fprintf(
					stderr,
					"Error: invalid --thinking-token-budget (must be >= -1)\n");
				return 2;
			}
			sopts.thinking_token_budget = budget;
		} else if (a == "--keep-awake") {
			sopts.keep_awake = true;
		} else if (a == "--no-keep-awake") {
			sopts.keep_awake = false;
		} else if (a == "--strict-thinking") {
			sopts.strict_thinking = true;
		} else if (a == "--tool-call-parser") {
			const char *v = req_arg(i, "--tool-call-parser");
			if (!v) return 2;
			ToolCallFormat parsed = ToolCallFormat::None;
			if (!parse_tool_call_format_name(v, parsed)) {
				std::fprintf(stderr, "Error: invalid --tool-call-parser '%s'\n", v);
				return 2;
			}
			sopts.tool_call_parser = v;
		} else if (a == "--estimate-only") {
			estimate_only = true;
		} else if (a == "--json") {
			json_output = true;
		} else {
			std::fprintf(stderr, "Error: unknown argument '%s'\n", a.c_str());
			return 2;
		}
	}

	cli::finalize_engine_options(sopts.engine, cli_state);

	if (json_output && !estimate_only) {
		std::fprintf(stderr, "Error: --json is only supported with --estimate-only\n");
		return 2;
	}
	if (sopts.engine.model_path.empty()) {
		std::fprintf(stderr, "Error: --model is required\n");
		print_usage(argv[0]);
		return 2;
	}
	if (!sopts.port_file.empty() && sopts.host.rfind("unix:", 0) == 0) {
		std::fprintf(stderr, "Error: --port-file cannot be combined with a unix: --host\n");
		return 2;
	}
	if (cli_state.prefix_cache_dir_set && sopts.engine.prefix_cache_disk_mb == 0u) {
		std::fprintf(stderr,
			     "[cinder-serve] warning: --prefix-cache-dir has no effect without --prefix-cache-disk-mb > 0\n");
	}
	if (sopts.engine.prefix_cache_disk_mb > 0u) {
		if (sopts.engine.prefix_cache_slots == 0u || sopts.engine.prefix_cache_mb == 0u) {
			std::fprintf(stderr, "[cinder-serve] warning: --prefix-cache-disk-mb has "
			                     "no effect when host-RAM prefix caching is disabled "
			                     "(--prefix-cache-slots 0 or --prefix-cache-mb 0)\n");
		}
	}
	if (sopts.engine.max_batch_size == 0u)
		sopts.engine.max_batch_size = 4u;
	if (estimate_only) {
		std::unique_ptr<ModelStore> store;
		ModelConfig                 cfg;
		std::string                 ferr;
		int frc = open_model_store(sopts.engine.model_path, store, &ferr, ModelStoreOpenMode::Metadata);
		if (frc == 0 && !store)
			frc = -EIO;
		if (frc == 0)
			frc = store->parse_model_config(cfg, &ferr);
		if (frc == 0)
			frc = tts_apply_arch_override(sopts.engine.tts_arch, cfg,
			                              sopts.engine.model_path,
			                              sopts.engine.snac_model_path, &ferr);
		uint64_t extra_vision_bytes = 0u;
		if (frc == 0 && !sopts.engine.mmproj_path.empty() &&
		    sopts.engine.vision_gpu != VisionGpuChoice::Disabled)
			frc = inspect_mmproj_vision_bytes(sopts.engine.mmproj_path,
			                                  extra_vision_bytes, &ferr);
		if (frc == 0)
			maybe_load_engine_calibration(*store, cfg, sopts.engine);
		FitRequest freq;
		if (frc == 0)
			frc = build_engine_fit_request(sopts.engine, *store, cfg, freq, &ferr);
		if (frc != 0) {
			std::fprintf(stderr, "Error: %s\n", ferr.empty() ? std::strerror(-frc) : ferr.c_str());
			return 1;
		}
		bool     hip_online = false;
		uint64_t hip_total  = 0u;
		uint64_t hip_free   = 0u;
		if (fit_request_needs_hip(freq))
			hip_online = probe_hip_device_vram(sopts.engine.hip_lib_path, hip_total, hip_free);
		HardwareProfile hw =
			detect_host_hardware_profile(hip_online, hip_total, hip_free, 0u);
		if (fit_request_needs_cuda(freq)) {
			std::vector<ExternalGpuInfo> cuda_devs;
			if (probe_cuda_devices(cuda_devs, sopts.engine.cuda_lib_path) == 0) {
				for (auto &d : cuda_devs)
					hw.external_gpus.push_back(std::move(d));
			}
		}
		enforce_single_egpu_gate(hw, freq.policy, /*allow_multi_egpu=*/false);
		if (sopts.engine.isq.is_auto) {
			IsqScheme resolved = IsqScheme::None;
			frc = resolve_auto_isq_scheme(*store, cfg, hw, freq, sopts.engine.isq,
			                              resolved, nullptr, sopts.engine.state_format,
			                              extra_vision_bytes);
			if (frc != 0) {
				std::fprintf(stderr, "Error: auto ISQ resolution failed\n");
				return 1;
			}
			sopts.engine.isq.is_auto = false;
			sopts.engine.isq.scheme = resolved;
		}
		if (sopts.engine.isq.scheme != IsqScheme::None) {
			store = wrap_model_store_isq(std::move(store), sopts.engine.isq);
			/* Rebuild FitRequest against the wrapped store so cross-GPU embedded MTP drafters
			 * budget post-ISQ weights identically to DualGpuEngine::init(). */
			frc = build_engine_fit_request(sopts.engine, *store, cfg, freq, &ferr);
			if (frc != 0) {
				std::fprintf(stderr, "Error: %s\n",
				             ferr.empty() ? std::strerror(-frc) : ferr.c_str());
				return 1;
			}
		}
		ModelFootprint fp;
		frc = inspect_model_footprint_store(*store, cfg, sopts.engine.kv_type_k,
		                                    sopts.engine.kv_type_v, fp,
		                                    sopts.engine.state_format);
		if (frc != 0) {
			std::fprintf(stderr, "Error: %s\n", std::strerror(-frc));
			return 1;
		}
		if (extra_vision_bytes > 0u) {
			fp.vision_bytes = extra_vision_bytes;
			fp.has_vision = true;
		}
		const FitPlan plan = plan_model_fit(fp, hw, freq);
		const std::string out = json_output
						? (format_fit_plan_json(fp, hw, plan) + "\n")
						: format_fit_plan_text(sopts.engine.model_path, fp, hw, plan);
		std::fwrite(out.data(), 1u, out.size(), stdout);
		return plan.fits ? 0 : 3;
	}

	if (::pipe(g_sig_pipe) != 0) {
		std::fprintf(stderr, "Error: pipe() failed\n");
		return 1;
	}
	for (int i = 0; i < 2; i++) {
		int fl = fcntl(g_sig_pipe[i], F_GETFL, 0);
		if (fl >= 0)
			(void)fcntl(g_sig_pipe[i], F_SETFL, fl | O_NONBLOCK);
		(void)fcntl(g_sig_pipe[i], F_SETFD, FD_CLOEXEC);
	}
	std::signal(SIGPIPE, SIG_IGN);
	std::signal(SIGINT, on_signal);
	std::signal(SIGTERM, on_signal);

	CinderServer server;
	std::string err;
	int rc = server.start(sopts, &err);
	if (rc != 0) {
		std::fprintf(stderr, "Error starting cinder-serve: %s\n", err.c_str());
		::close(g_sig_pipe[0]);
		::close(g_sig_pipe[1]);
		return 1;
	}

	if (!server.bound_unix_path().empty()) {
		std::fprintf(stderr, "[cinder-serve] listening on unix:%s (loading %s...)\n",
		             server.bound_unix_path().c_str(), server.model_alias().c_str());
	} else {
		std::fprintf(stderr, "[cinder-serve] listening on http://%s:%u (loading %s...)\n",
		             sopts.host.c_str(), static_cast<unsigned>(server.bound_port()),
		             server.model_alias().c_str());
	}

	bool interrupted = false;
	for (;;) {
		if (signal_received()) {
			interrupted = true;
			break;
		}
		rc = server.wait_ready(50u, &err);
		if (rc == -ETIMEDOUT)
			continue;
		break;
	}

	if (interrupted) {
		std::fprintf(stderr, "[cinder-serve] signal received during startup, shutting down...\n");
		server.stop();
		::close(g_sig_pipe[0]);
		::close(g_sig_pipe[1]);
		return 0;
	}

	if (rc != 0) {
		std::fprintf(stderr, "[cinder-serve] model load failed: %s\n", err.c_str());
		server.stop();
		::close(g_sig_pipe[0]);
		::close(g_sig_pipe[1]);
		return 1;
	}
	std::fprintf(stderr, "[cinder-serve] ready: model=%s\n", server.model_alias().c_str());
	if (!sopts.engine.mmproj_path.empty() && sopts.engine.vision_gpu != VisionGpuChoice::Disabled)
		std::fprintf(
			stderr,
			"[cinder-serve] vision: mmproj=%s gpu=%s image-urls=%s max-pdf-pages=%u "
			"pdf-dpi=%u "
			"video-fps=%.1f max-video-frames=%u max-video-bytes=%zu cache=%zuMiB\n",
			sopts.engine.mmproj_path.c_str(), vision_gpu_name(sopts.engine.vision_gpu),
			sopts.engine.allow_image_urls ? "on" : "off", sopts.engine.max_pdf_pages,
			sopts.engine.pdf_dpi, sopts.engine.video_fps, sopts.engine.max_video_frames,
			sopts.engine.max_video_bytes, sopts.engine.vision_cache_mb);

	struct pollfd pfd{};
	pfd.fd     = g_sig_pipe[0];
	pfd.events = POLLIN;
	int exit_code = 0;
	for (;;) {
		int prc = ::poll(&pfd, 1, 1000);
		if (prc < 0 && errno == EINTR)
			continue;
		if (prc == 0) {
			/* Waking from an idle release can fail (the memory may have been taken meanwhile). A server stuck in
			 * that state would refuse every request: exit non-zero so the supervisor restarts it. */
			if (server.wait_ready(1u, &err) == -EIO) {
				std::fprintf(stderr, "[cinder-serve] exiting: the model could not be reloaded\n");
				exit_code = 1;
				break;
			}
			continue;
		}
		break;
	}

	std::fprintf(stderr, "[cinder-serve] shutting down...\n");
	server.stop();
	::close(g_sig_pipe[0]);
	::close(g_sig_pipe[1]);
	return exit_code;
}
