/*
 * Cinder Stage 2b.3a: engine/serve_main.cpp
 *
 * OpenAI-compatible HTTP/SSE server binary (`cinder-serve`) with clean
 * SIGINT/SIGTERM self-pipe shutdown for llama-swap and launchd.
 */
#include "server.h"

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

void print_usage(const char *prog)
{
	std::fprintf(stderr,
		"Usage: %s --model <path> [options]\n\n"
		"Server Options:\n"
		"  --host <addr>               Listen address (default: 127.0.0.1)\n"
		"  --port <port>               Listen port (default: 18080)\n"
		"  --model-alias <name>        Model ID advertised in /v1/models and /v1/status\n"
		"  --max-queue <N>             Max queued HTTP requests before 503 (default: 16)\n"
		"  --reasoning-format <fmt>    auto | deepseek | none (default: auto)\n"
		"  --default-enable-thinking <bool>  true | false (default: true)\n\n"
		"Model & Dual-GPU Options:\n"
		"  --model <path>              GGUF file or MLX safetensors directory (required)\n"
		"  --draft-model <path>        External draft model path (speculative mode)\n"
		"  --mtp-model <path>          Separate MTP model path (--draft-mode mtp)\n"
		"  --mode <mode>               single-cpu | single-metal | single-hip |\n"
		"                              layer-split | expert-split | speculative | prefill-decode\n"
		"  --split-layer <N>           Layer split index (0 = auto VRAM aware)\n"
		"  --hip-vram-budget-gb <GB>   R9700 VRAM budget for auto split (default: 28.0)\n"
		"  --expert-ratio <float>      Fraction of routed experts on worker GPU (0 = auto)\n"
		"  --first-gpu / --second-gpu  cpu | metal | hip\n"
		"  --prefill-gpu / --decode-gpu cpu | metal | hip\n"
		"  --draft-mode <mode>         external | mtp (default: external)\n"
		"  --draft-gpu / --target-gpu  cpu | metal | hip\n"
		"  --draft-tokens <K>          Speculative draft tokens per round (default: 4)\n"
		"  --context-len <N>           KV cache context length (default: 4096)\n"
		"  --max-tokens <N>            Default max_tokens if omitted by client (default: 512)\n"
		"  --prefill-chunk <N>         Prefill chunk size (default: 128)\n"
		"  --prefix-cache-slots <N>    Max prefix cache snapshots (0 disables, default: 4)\n"
		"  --prefix-cache-mb <M>       Prefix cache host RAM cap in MiB (default: 4096)\n"
		"  --wire-f32                  Use FP32 over TB5 shared ring instead of FP16\n"
		"  --hip-lib <path>            Path to libamdhip64.dylib\n"
		"  --hsaco <path>              Path to r9700_ops.hsaco\n"
		"  --help / -h                 Show this help\n",
		prog ? prog : "cinder-serve");
}

bool parse_mode(const std::string &s, ExecMode &out)
{
	if (s == "single-cpu" || s == "cpu")     { out = ExecMode::SingleCpu;     return true; }
	if (s == "single-metal" || s == "metal") { out = ExecMode::SingleMetal;   return true; }
	if (s == "single-hip" || s == "hip")     { out = ExecMode::SingleHip;     return true; }
	if (s == "layer-split")                  { out = ExecMode::LayerSplit;    return true; }
	if (s == "expert-split")                 { out = ExecMode::ExpertSplit;   return true; }
	if (s == "speculative")                  { out = ExecMode::Speculative;   return true; }
	if (s == "prefill-decode")               { out = ExecMode::PrefillDecode; return true; }
	return false;
}

bool parse_gpu(const std::string &s, GpuChoice &out)
{
	if (s == "cpu")   { out = GpuChoice::Cpu;   return true; }
	if (s == "metal") { out = GpuChoice::Metal; return true; }
	if (s == "hip")   { out = GpuChoice::Hip;   return true; }
	return false;
}

bool parse_u32(const char *s, uint32_t &out)
{
	if (!s || !*s)
		return false;
	char *ep = nullptr;
	unsigned long v = std::strtoul(s, &ep, 10);
	if (!ep || *ep != '\0')
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

bool parse_f32(const char *s, float &out)
{
	if (!s || !*s)
		return false;
	char *ep = nullptr;
	float v = std::strtof(s, &ep);
	if (!ep || *ep != '\0')
		return false;
	out = v;
	return true;
}

} /* namespace */

int main(int argc, char **argv)
{
	ServerOptions sopts;
	sopts.engine.context_len = 4096u;
	sopts.engine.max_tokens  = 512u;
	bool first_gpu_set = false;
	bool second_gpu_set = false;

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
		} else if (a == "--host") {
			const char *v = req_arg(i, "--host");
			if (!v) return 2;
			sopts.host = v;
		} else if (a == "--port") {
			uint32_t p = 0u;
			const char *v = req_arg(i, "--port");
			if (!v || !parse_u32(v, p) || p > 65535u) {
				std::fprintf(stderr, "Error: invalid --port\n");
				return 2;
			}
			sopts.port = static_cast<uint16_t>(p);
		} else if (a == "--model-alias") {
			const char *v = req_arg(i, "--model-alias");
			if (!v) return 2;
			sopts.model_alias = v;
		} else if (a == "--max-queue") {
			const char *v = req_arg(i, "--max-queue");
			if (!v || !parse_u32(v, sopts.max_queue) || sopts.max_queue == 0u) return 2;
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
			sopts.default_enable_thinking = (std::strcmp(v, "true") == 0 || std::strcmp(v, "1") == 0);
		} else if (a == "--model" || a == "-m") {
			const char *v = req_arg(i, a.c_str());
			if (!v) return 2;
			sopts.engine.model_path = v;
		} else if (a == "--draft-model") {
			const char *v = req_arg(i, "--draft-model");
			if (!v) return 2;
			sopts.engine.draft_model_path = v;
		} else if (a == "--mtp-model") {
			const char *v = req_arg(i, "--mtp-model");
			if (!v) return 2;
			sopts.engine.mtp_model_path = v;
		} else if (a == "--mode") {
			const char *v = req_arg(i, "--mode");
			if (!v || !parse_mode(v, sopts.engine.mode)) return 2;
		} else if (a == "--split-layer") {
			const char *v = req_arg(i, "--split-layer");
			if (!v || !parse_u32(v, sopts.engine.split_layer)) return 2;
		} else if (a == "--hip-vram-budget-gb") {
			const char *v = req_arg(i, "--hip-vram-budget-gb");
			if (!v || !parse_f32(v, sopts.engine.hip_vram_budget_gb)) return 2;
		} else if (a == "--expert-ratio") {
			const char *v = req_arg(i, "--expert-ratio");
			if (!v || !parse_f32(v, sopts.engine.expert_ratio)) return 2;
		} else if (a == "--first-gpu") {
			const char *v = req_arg(i, "--first-gpu");
			if (!v || !parse_gpu(v, sopts.engine.first_gpu)) return 2;
			first_gpu_set = true;
		} else if (a == "--second-gpu") {
			const char *v = req_arg(i, "--second-gpu");
			if (!v || !parse_gpu(v, sopts.engine.second_gpu)) return 2;
			second_gpu_set = true;
		} else if (a == "--prefill-gpu") {
			const char *v = req_arg(i, "--prefill-gpu");
			if (!v || !parse_gpu(v, sopts.engine.prefill_gpu)) return 2;
		} else if (a == "--decode-gpu") {
			const char *v = req_arg(i, "--decode-gpu");
			if (!v || !parse_gpu(v, sopts.engine.decode_gpu)) return 2;
		} else if (a == "--draft-mode") {
			const char *v = req_arg(i, "--draft-mode");
			if (!v) return 2;
			if (std::strcmp(v, "mtp") == 0)           sopts.engine.draft_mode = DraftMode::Mtp;
			else if (std::strcmp(v, "external") == 0) sopts.engine.draft_mode = DraftMode::External;
			else return 2;
		} else if (a == "--draft-gpu") {
			const char *v = req_arg(i, "--draft-gpu");
			if (!v || !parse_gpu(v, sopts.engine.draft_gpu)) return 2;
		} else if (a == "--target-gpu") {
			const char *v = req_arg(i, "--target-gpu");
			if (!v || !parse_gpu(v, sopts.engine.target_gpu)) return 2;
		} else if (a == "--draft-tokens") {
			const char *v = req_arg(i, "--draft-tokens");
			if (!v || !parse_u32(v, sopts.engine.draft_tokens) || sopts.engine.draft_tokens == 0u) return 2;
		} else if (a == "--context-len" || a == "--context") {
			const char *v = req_arg(i, a.c_str());
			if (!v || !parse_u32(v, sopts.engine.context_len) || sopts.engine.context_len == 0u) return 2;
		} else if (a == "--max-tokens") {
			const char *v = req_arg(i, "--max-tokens");
			if (!v || !parse_u32(v, sopts.engine.max_tokens)) return 2;
		} else if (a == "--prefill-chunk") {
			const char *v = req_arg(i, "--prefill-chunk");
			if (!v || !parse_u32(v, sopts.engine.prefill_chunk) || sopts.engine.prefill_chunk == 0u) return 2;
		} else if (a == "--prefix-cache-slots") {
			const char *v = req_arg(i, "--prefix-cache-slots");
			if (!v || !parse_u32(v, sopts.engine.prefix_cache_slots)) return 2;
		} else if (a == "--prefix-cache-mb") {
			uint32_t mb = 0u;
			const char *v = req_arg(i, "--prefix-cache-mb");
			if (!v || !parse_u32(v, mb)) return 2;
			sopts.engine.prefix_cache_mb = mb;
		} else if (a == "--wire-f32") {
			sopts.engine.wire_f32 = true;
		} else if (a == "--hip-lib") {
			const char *v = req_arg(i, "--hip-lib");
			if (!v) return 2;
			sopts.engine.hip_lib_path = v;
		} else if (a == "--hsaco") {
			const char *v = req_arg(i, "--hsaco");
			if (!v) return 2;
			sopts.engine.hsaco_path = v;
		} else {
			std::fprintf(stderr, "Error: unknown argument '%s'\n", a.c_str());
			return 2;
		}
	}

	if (sopts.engine.model_path.empty()) {
		std::fprintf(stderr, "Error: --model is required\n");
		print_usage(argv[0]);
		return 2;
	}
	if (sopts.engine.mode == ExecMode::ExpertSplit) {
		if (!first_gpu_set)  sopts.engine.first_gpu  = GpuChoice::Metal;
		if (!second_gpu_set) sopts.engine.second_gpu = GpuChoice::Hip;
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
		return 1;
	}

	std::fprintf(stderr, "[cinder-serve] listening on http://%s:%u (loading %s...)\n",
		     sopts.host.c_str(), static_cast<unsigned>(server.bound_port()),
		     server.model_alias().c_str());

	rc = server.wait_ready(0u, &err);
	if (rc != 0) {
		std::fprintf(stderr, "[cinder-serve] model load failed: %s\n", err.c_str());
		server.stop();
		return 1;
	}
	std::fprintf(stderr, "[cinder-serve] ready: model=%s\n", server.model_alias().c_str());

	struct pollfd pfd{};
	pfd.fd     = g_sig_pipe[0];
	pfd.events = POLLIN;
	for (;;) {
		int prc = ::poll(&pfd, 1, -1);
		if (prc < 0 && errno == EINTR)
			continue;
		break;
	}

	std::fprintf(stderr, "[cinder-serve] shutting down...\n");
	server.stop();
	::close(g_sig_pipe[0]);
	::close(g_sig_pipe[1]);
	return 0;
}
