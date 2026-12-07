/*
 * Cinder Stage 2b.1 / 2b.2: engine/main.cpp
 *
 * CLI frontend (`cinder-infer`) for DualGpuEngine supporting single-cpu,
 * single-metal, single-hip, layer-split, expert-split, speculative
 * (external & native MTP), and prefill-decode modes.
 */

#include "cli_options.h"
#include "scheduler.h"
#include "model_alias.h"
#include "scope_steer.h"
#include "scope_store.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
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
		"  --model <path>              GGUF file or safetensors directory (MLX/FP8/NVFP4/compressed-tensors/EXL3) (required)\n"
		"  --draft-model <path>        Draft model path (speculative external mode)\n"
		"  --mtp-model <path>          Optional separate MTP model path (--draft-mode mtp)\n"
		"  --mode <mode>               single-cpu | single-metal | single-hip |\n"
		"                              layer-split | expert-split | speculative | prefill-decode\n"
		"                              (default: single-metal)\n\n"
		"Multi-GPU Placement:\n"
		"  --split-layer <N>           Layer split index (0 = auto VRAM/bandwidth aware)\n"
		"  --hip-vram-budget-gb <GB>   HIP GPU VRAM budget for auto layer/expert split (0 = auto from GPU VRAM, fallback 28.0)\n"
		"  --metal-vram-budget-gb <GB> Metal working-set preflight budget in GB (0 = auto, 90%% of recommended working set)\n"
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
		"  --prefix-cache-slots <N>    Max prefix cache entries (0 disables, default: 0)\n"
		"  --prefix-cache-mb <M>       Prefix cache host RAM cap in MiB (default: 4096)\n"
		"  --kv-type <type>            KV cache format for K and V: f16 | q8_0 | q4_0 (default: f16)\n"
		"  --steer <spec>              Apply Cinder Scope activation steering spec (e.g. concept@0.4/24)\n"
		"  --scope-dir <path>          Cinder Scope store directory for --steer (default: $CINDER_SCOPE_DIR or ~/.cache/cinder/scope)\n"
		"  --scope-model <id>          Model/checkpoint id in ScopeStore for --steer (default: model filename; HF cache snapshots use org/repo)\n"
		"  --disable-lookup            Disable PLE/Engram n-gram lookup layers during inference\n"
		"  --kv-type-k <type>          Override K cache format: f16 | q8_0 | q4_0\n"
		"  --kv-type-v <type>          Override V cache format: f16 | q8_0 | q4_0\n"
		"  --kv-pool-tokens <N>        Paged KV pool capacity per backend in tokens (0 = auto)\n\n"
		"Fabric & Diagnostics:\n"
		"  --wire-f32                  Transfer FP32 hidden states instead of FP16\n"
		"  --force-staged              Force staged copy baseline (A/B test)\n"
		"  --dump-logits               Print top-5 final step logits to stderr\n"
		"  --hip-lib <path>            Path to libamdhip64.dylib (or CINDER_HIP_LIB)\n"
		"  --matmul-path <path>        Matmul path: auto | scalar | wmma | mpp (default: auto)\n"
		"  --no-hip-graph              Disable HIP Graph decode capture on the HIP GPU (or CINDER_NO_HIP_GRAPH=1)\n"
		"  --hsaco <path>              Path to r9700_ops.hsaco (or CINDER_HSACO)\n"
		"  --profile                   Print end-of-run stage and backend timing breakdown\n"
		"  --profile-ops               Enable inside-layer 6-bucket op breakdown (implies --profile)\n"
		"  --profile-json <path>       Write schema_version 1 JSON profile summary\n"
		"  --trace <path.json>         Export Chrome/Perfetto Trace Event JSON timeline\n"
		"  --metal-capture <path>      Capture a single step to .gputrace (requires MTL_CAPTURE_ENABLED=1)\n"
		"  --metal-capture-step <S>    Target capture step: 'prefill' or 0-indexed decode step (default: 0)\n"
		"  --bench-batch <B>           Submit B identical prompt copies via continuous batching (default: 1)\n"
		"  --bench-batch-cold          Salt per-slot prompts under --bench-batch to force cold prefill\n"
		"  --help / -h                 Show this help message\n",
		prog ? prog : "cinder-infer");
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
	case ArchKind::Inkling2Loop: return "inkling2_loop";
	case ArchKind::DeepSeekMla: return "deepseek2";
	case ArchKind::Glm5Next: return "glm5_next";
	}
	return "unknown";
}

} /* anonymous namespace */

int main(int argc, char **argv)
{
	EngineOptions opts;
	opts.prefix_cache_slots = 0u; /* single-shot CLI disables prefix cache by default */
	cli::apply_engine_env_defaults(opts);
	cli::EngineCliState cli_state;

	std::string prompt = "Hello";
	std::string system_prompt;
	bool use_chat = true;
	std::string steer_spec;
	std::string scope_dir;
	std::string scope_model;
	bool        disable_lookup = false;
	uint32_t    bench_batch    = 1u;
	bool        bench_batch_cold = false;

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
		}
		int shared = cli::try_parse_engine_flag(argc, argv, i, opts, cli_state);
		if (shared < 0)
			return 2;
		if (shared > 0)
			continue;

		if (arg == "--prompt") {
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
		} else if (arg == "--temp") {
			const char *v = require_arg(i, "--temp");
			if (!v || !cli::parse_f32(v, opts.temperature) || opts.temperature < 0.0f) {
				std::fprintf(stderr, "Error: invalid --temp\n");
				return 2;
			}
		} else if (arg == "--top-k") {
			const char *v = require_arg(i, "--top-k");
			if (!v || !cli::parse_u32(v, opts.top_k)) {
				std::fprintf(stderr, "Error: invalid --top-k\n");
				return 2;
			}
		} else if (arg == "--top-p") {
			const char *v = require_arg(i, "--top-p");
			if (!v || !cli::parse_f32(v, opts.top_p) || opts.top_p <= 0.0f || opts.top_p > 1.0f) {
				std::fprintf(stderr, "Error: invalid --top-p\n");
				return 2;
			}
		} else if (arg == "--seed") {
			const char *v = require_arg(i, "--seed");
			if (!v || !cli::parse_u64(v, opts.seed)) {
				std::fprintf(stderr, "Error: invalid --seed\n");
				return 2;
			}
		} else if (arg == "--dump-logits") {
			opts.dump_logits = true;
		} else if (arg == "--steer") {
			const char *v = require_arg(i, "--steer");
			if (!v) return 2;
			steer_spec = v;
		} else if (arg == "--scope-dir") {
			const char *v = require_arg(i, "--scope-dir");
			if (!v) return 2;
			scope_dir = v;
		} else if (arg == "--scope-model") {
			const char *v = require_arg(i, "--scope-model");
			if (!v) return 2;
			scope_model = v;
		} else if (arg == "--disable-lookup") {
			disable_lookup = true;
		} else if (arg == "--bench-batch") {
			const char *v = require_arg(i, "--bench-batch");
			if (!v || !cli::parse_u32(v, bench_batch) || bench_batch == 0u ||
			    bench_batch > kMaxBatchSlots) {
				std::fprintf(stderr, "Error: invalid --bench-batch (expected 1..%u)\n",
					     kMaxBatchSlots);
				return 2;
			}
		} else if (arg == "--bench-batch-cold") {
			bench_batch_cold = true;
		} else {
			std::fprintf(stderr, "Error: unknown argument '%s'\n", arg.c_str());
			print_usage(argv[0]);
			return 2;
		}
	}

	cli::finalize_engine_options(opts, cli_state);
	if (bench_batch > 1u)
		opts.max_batch_size = bench_batch;

	if (opts.model_path.empty()) {
		std::fprintf(stderr, "Error: --model <path> is required\n");
		print_usage(argv[0]);
		return 2;
	}

	scope::ParsedSteerSpec parsed_steer;
	if (!steer_spec.empty()) {
		std::string perr;
		if (scope::parse_steer_header(steer_spec, parsed_steer, &perr) != 0) {
			std::fprintf(stderr, "Error: invalid --steer spec: %s\n", perr.c_str());
			return 2;
		}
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

	GenerateRequest req;
	req.prompt_ids = prompt_ids;
	req.max_tokens = opts.max_tokens;
	if (!steer_spec.empty() || disable_lookup) {
		auto plan            = std::make_shared<scope::ScopePlan>();
		plan->disable_lookup = disable_lookup;
		if (!parsed_steer.clauses.empty()) {
			scope::ScopeStore store;
			const std::string sdir = scope_dir.empty() ? scope::default_scope_dir() : scope_dir;
			std::string       serr;
			if (store.open(sdir, &serr) != 0) {
				std::fprintf(stderr, "Error: failed to open scope store '%s': %s\n",
					     sdir.c_str(), serr.c_str());
				engine.shutdown();
				return 1;
			}
			std::string smodel = scope_model;
			if (smodel.empty())
				smodel = cinder::engine::derive_default_model_alias(opts.model_path);
			const uint32_t n_depth = cfg.is_inkling2()
							 ? cfg.inkling2.n_visits(cfg.n_layers)
							 : cfg.n_layers;
			if (scope::compile_steer_spec(store, smodel, n_depth, cfg.d_model,
						      parsed_steer, /*only_at_pos=*/-1,
						      plan->steer_ops, &serr) != 0) {
				std::fprintf(stderr, "Error: failed to compile --steer '%s': %s\n",
					     steer_spec.c_str(), serr.c_str());
				store.close();
				engine.shutdown();
				return 1;
			}
			store.close();
		}
		plan->steer_signature = scope::compute_steer_signature(plan->steer_ops, plan->disable_lookup);
		req.scope_plan        = std::move(plan);
	}

	RunStats stats;
	bool printed_any = false;
	uint32_t batch_decode_tokens = 0u;
	if (bench_batch <= 1u) {
		rc = engine.generate(
			req, stats,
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
	} else {
		double batch_prefill_ms = 0.0;
		double batch_decode_ms  = 0.0;
		uint32_t completed = 0u;
		int first_err_rc = 0;
		std::string first_err;
		double max_prefill_ms = 0.0;
		uint32_t total_prompt = 0u;
		uint32_t total_gen    = 0u;
		std::vector<int32_t> cold_tok0;
		if (bench_batch_cold) {
			const int32_t vocab_sz = static_cast<int32_t>(cfg.vocab_size);
			if (vocab_sz <= 0) {
				rc  = -EINVAL;
				err = "cannot salt --bench-batch-cold prompts with empty vocab";
			} else {
				cold_tok0.reserve(bench_batch);
				cold_tok0.push_back(req.prompt_ids[0]);
				for (uint32_t b = 1u; b < bench_batch; b++) {
					int32_t cand = cold_tok0.back();
					bool found = false;
					for (int32_t tries = 0; tries < vocab_sz; tries++) {
						cand = (cand + 1) % vocab_sz;
						if (tok.is_eos(cand) || cand == tok.bos_id())
							continue;
						if (std::find(cold_tok0.begin(), cold_tok0.end(), cand) != cold_tok0.end())
							continue;
						cold_tok0.push_back(cand);
						found = true;
						break;
					}
					if (!found) {
						rc  = -EINVAL;
						err = "vocab too small to assign distinct --bench-batch-cold slot prefixes";
						break;
					}
				}
			}
		}
		for (uint32_t b = 0u; rc == 0 && b < bench_batch; b++) {
			BatchSubmitItem item{};
			item.req = req;
			if (bench_batch_cold)
				item.req.prompt_ids[0] = cold_tok0[b];
			item.on_done = [&](int slot_rc, const RunStats &st, const std::string &slot_err) {
				completed++;
				if (slot_rc != 0 && first_err_rc == 0) {
					first_err_rc = slot_rc;
					first_err    = slot_err;
				} else if (bench_batch_cold &&
					   (st.prefix_cache_hit || st.cached_prompt_tokens > 0u) &&
					   first_err_rc == 0) {
					first_err_rc = -EIO;
					first_err    = "unexpected prefix cache hit under --bench-batch-cold (" +
						       std::to_string(st.cached_prompt_tokens) + " cached tokens)";
				}
				max_prefill_ms     = std::max(max_prefill_ms, st.prefill_ms);
				total_prompt      += st.prompt_tokens;
				total_gen         += st.generated_tokens;
				if (st.generated_tokens > 1u)
					batch_decode_tokens += (st.generated_tokens - 1u);
				stats.handoff_total_us           += st.handoff_total_us;
				stats.handoff_count              += st.handoff_count;
				stats.expert_split_active_layers += st.expert_split_active_layers;
				stats.expert_split_skip_layers   += st.expert_split_skip_layers;
				stats.shared_zero_copy           |= st.shared_zero_copy;
			};
			rc = engine.submit_batch_request(std::move(item));
			if (rc != 0) {
				err = "submit_batch_request failed";
				break;
			}
		}
		if (rc == 0) {
			std::string step_err;
			while (completed < bench_batch) {
				bool more = engine.step_batch(&step_err, /*has_external_waiters=*/false);
				const BatchRuntimeStatus bs = engine.batch_status();
				batch_prefill_ms += bs.last_step_prefill_ms;
				batch_decode_ms  += bs.last_step_decode_ms;
				if (!more && completed < bench_batch) {
					rc  = -EIO;
					err = !step_err.empty() ? step_err : "batch did not complete";
					break;
				}
			}
		}
		if (rc == 0 && first_err_rc != 0) {
			rc  = first_err_rc;
			err = first_err;
		}
		stats.prompt_tokens    = total_prompt;
		stats.generated_tokens = total_gen;
		stats.prefill_ms       = batch_prefill_ms;
		stats.decode_ms        = batch_decode_ms;
		if (rc == 0 && engine.perf_profiler_mut()) {
			engine.perf_profiler_mut()->set_throughput(
				batch_prefill_ms, batch_decode_ms, max_prefill_ms,
				total_prompt, total_gen,
				static_cast<int32_t>(batch_decode_tokens));
		}
	}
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
		cli::mode_name(opts.mode),
		arch_fallback_name(cfg),
		stats.prompt_tokens,
		stats.generated_tokens,
		stats.prefill_tok_s(),
		(bench_batch <= 1u)
			? stats.decode_tok_s()
			: ((batch_decode_tokens > 0u && stats.decode_ms > 0.0)
				? (static_cast<double>(batch_decode_tokens) * 1e3 / stats.decode_ms)
				: 0.0),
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

	int export_rc = 0;
	if (const PerfProfiler *prof = engine.perf_profiler()) {
		if (opts.profile) {
			const std::string summary = prof->format_terminal_summary();
			std::fwrite(summary.data(), 1u, summary.size(), stderr);
		}
		if (!opts.profile_json_path.empty()) {
			std::string perr;
			if (prof->write_profile_json(opts.profile_json_path, &perr) != 0) {
				std::fprintf(stderr, "Error writing --profile-json: %s\n", perr.c_str());
				export_rc = 1;
			}
		}
		if (!opts.trace_json_path.empty()) {
			std::string terr;
			if (prof->write_trace_json(opts.trace_json_path, &terr) != 0) {
				std::fprintf(stderr, "Error writing --trace: %s\n", terr.c_str());
				export_rc = 1;
			}
		}
	}

	engine.shutdown();
	return export_rc;

	/* unreachable: returned above */
}
