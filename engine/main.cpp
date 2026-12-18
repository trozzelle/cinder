/*
 * Cinder Stage 2b.1 / 2b.2: engine/main.cpp
 *
 * CLI frontend (`cinder-infer`) for DualGpuEngine supporting single-cpu,
 * single-metal, single-hip, layer-split, expert-split, speculative
 * (external & native MTP), and prefill-decode modes.
 */

#include "audio_decode.h"
#include "audio_encode.h"
#include "calibrate_probe.h"
#include "cli_options.h"
#include "model_alias.h"
#include "model_fit.h"
#include "model_store.h"
#include "kokoro_backend.h"
#include "kokoro_tts_model.h"
#include "orpheus_tts_model.h"
#include "parakeet_backend.h"
#include "parakeet_model.h"
#include "qwen3_tts_model.h"
#include "scheduler.h"
#include "scope_steer.h"
#include "scope_store.h"
#include "snac_decoder_backend.h"
#include "stt_engine.h"
#include "tts_backend.h"
#include "tts_engine.h"
#include "whisper_backend.h"
#include "whisper_model.h"
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cinder;

void print_usage(const char *prog)
{
	std::fprintf(
		stderr,
		"Usage: %s --model <path> [options]\n\n"
		"Model & Mode:\n"
		"  --model <path>              GGUF file or safetensors directory "
		"(MLX/FP8/NVFP4/compressed-tensors/EXL3) (required)\n"
		"  --draft-model <path>        Draft model path (speculative external mode)\n"
		"  --mtp-model <path>          Optional separate MTP model path (--draft-mode "
		"mtp)\n"
		"  --dflash2-model <dir>       DFlash2DraftModel checkpoint directory "
		"(--draft-mode dflash2; draft-gpu must equal target-gpu)\n"
		"  --eagle3-model <dir>        EAGLE-3 drafter checkpoint directory "
		"(--draft-mode eagle3; draft-gpu must equal target-gpu)\n"
		"  --mode <mode>               auto | single-cpu | single-metal | single-hip | "
		"single-cuda |\n"
		"                              layer-split | expert-split | speculative | "
		"prefill-decode | prefill-accel\n"
		"                              (default: single-metal)\n"
		"  --auto-policy <policy>      hip-first | metal-first | unified-first | "
		"metal-only | prefill-first | cuda-first\n"
		"  --auto-disagg / --no-auto-disagg\n"
		"                              allow auto-fit to upgrade to calibration-gated "
		"prefill-decode / prefill-accel\n\n"
		"  --split-layer <N>           Layer split index (0 = auto VRAM/bandwidth aware)\n"
		"  --hip-vram-budget-gb <GB>   HIP GPU VRAM budget for auto layer/expert split (0 "
		"= auto from GPU VRAM, fallback 28.0)\n"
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
		"  --first-gpu <dev>           Primary/first GPU (cpu|metal|hip; default: hip for "
		"layer-split,\n"
		"                              metal for expert-split)\n"
		"  --second-gpu <dev>          Secondary/worker GPU (cpu|metal|hip; default: metal "
		"for layer-split,\n"
		"                              hip for expert-split)\n"
		"  --prefill-gpu <dev>         Prefill GPU for prefill-decode / prefill-accel "
		"(default: hip)\n"
		"  --decode-gpu <dev>          Decode GPU for prefill-decode / prefill-accel "
		"(default: metal)\n"
		"  --pd-min-prompt-tokens <N>  Short-prompt/suffix decode-GPU bypass threshold for "
		"prefill-decode / prefill-accel (default: 256; 0 = always offload)\n"
		"  --draft-mode <mode>         Speculative drafter: external | mtp | dflash2 | "
		"ngram | eagle3 "
		"(default: external)\n"
		"  --draft-gpu <dev>           Draft GPU for speculative (default: hip)\n"
		"  --target-gpu <dev>          Target GPU for speculative (default: metal)\n"
		"  --draft-tokens <K>          Draft tokens per speculative round (default: 4; "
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
		"drafts, one verify pass) once its first N\n"
		"                              tokens agree with the neural drafts (default: 1; 0 "
		"= whenever it is longer).\n"
		"                              On by default when draft and target share a GPU; "
		"setting it enables cross-GPU use\n"
		"  --no-prompt-copy            Disable hybrid prompt-copy lookup for mtp / dflash2 "
		"/ eagle3 "
		"speculation\n\n"
		"Prompt & Sampling:\n"
		"  --prompt <text>             Input prompt (default: \"Hello\")\n"
		"  --system <text>             Optional system prompt for chat template\n"
		"  --image <path>              Attach an image or PDF (repeatable; max 32 decoded "
		"images/pages;\n"
		"                              requires a vision-capable model or --mmproj)\n"
		"  --video <path>              Attach a video or animated GIF (MP4, MOV, M4V, "
		"WebM, GIF; repeatable;\n"
		"                              requires a vision-capable model or --mmproj)\n"
		"  --audio-input <path>        Attach an audio clip (WAV, MP3, FLAC, M4A, etc.; "
		"repeatable, max 4;\n"
		"                              requires an audio-capable VLM (Gemma 4 E2B/E4B or "
		"Qwen2.5-Omni))\n"
		"  --audio <path>              Transcribe or translate an audio/video file using a "
		"Whisper or Parakeet STT model\n"
		"  --language <code>           Force STT language (ISO-639-1 code or name; "
		"default: auto-detect)\n"
		"  --translate                 Translate speech to English (Whisper only)\n"
		"  --audio-format <fmt>        STT output format: text | json | verbose_json | "
		"srt | vtt (default: text)\n"
		"  --output <path>             Write STT transcription output to a file\n"
		"  --max-audio-bytes <N>       Max raw audio file size in bytes (default: "
		"26214400)\n"
		"  --max-audio-seconds <N>     Max decoded audio duration in seconds (default: "
		"7200)\n"
		"  --tts <text>                Synthesize speech from text using a TTS model "
		"(Qwen3-TTS, Orpheus-3B, or Kokoro-82M)\n"
		"  --tts-file <path>           Read TTS input text from a file (or '-' for stdin)\n"
		"  --snac-model <path>         SNAC 24 kHz vocoder path for Orpheus-3B TTS\n"
		"  --tts-arch <arch>           TTS architecture override: auto | qwen3 | orpheus | "
		"kokoro (default: auto)\n"
		"  --voice <name>              TTS speaker name or OpenAI voice alias (default: "
		"alloy)\n"
		"  --instructions <text>       Optional TTS style/emotion or VoiceDesign persona\n"
		"  --tts-format <fmt>          TTS output format: wav | pcm | flac | aac "
		"(default: wav)\n"
		"  --speed <float>             TTS speaking speed in [0.25, 4.0] (default: 1.0)\n"
		"  --stdout                    Allow writing binary TTS audio directly to stdout\n"
		"  --max-tts-chars <N>         Max TTS input characters, 64..32768 (default: "
		"4096)\n"
		"  --max-tts-seconds <N>       Max TTS audio duration in seconds, 1..1800 "
		"(default: 300)\n"
		"  --no-chat / --raw           Pass prompt directly without chat template\n"
		"  --chat                      Wrap prompt in model chat template (default)\n"
		"  --chat-template-file <path> Override chat template with an explicit Jinja2 "
		"file\n"
		"  --max-tokens <N>            Max generated tokens (default: 64)\n"
		"  --context-len <N>           Context / KV cache length (default: 2048)\n"
		"  --prefill-chunk <N>         Prefill chunk size in tokens (0 = auto, default: "
		"sized to the free VRAM\n"
		"                              headroom on single-hip / single-metal / "
		"prefill-decode / prefill-accel, else 128)\n"
		"  --temp <float>              Sampling temperature, 0 = greedy (default: 0.0)\n"
		"  --top-k <N>                 Top-k filter when temp > 0 (default: 40)\n"
		"  --top-p <float>             Top-p nucleus filter when temp > 0 (default: 0.95)\n"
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
		"  --seed <N>                  RNG seed (default: 42)\n"
		"  --prefix-cache-slots <N>    Max prefix cache entries (0 disables, default: 0)\n"
		"  --prefix-cache-mb <M>       Prefix cache host RAM cap in MiB (default: 4096)\n"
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
		"  --steer <spec>              Apply Cinder Scope activation steering spec (e.g. "
		"concept@0.4/24)\n"
		"  --scope-dir <path>          Cinder Scope store directory for --steer (default: "
		"$CINDER_SCOPE_DIR or ~/.cache/cinder/scope)\n"
		"  --scope-model <id>          Model/checkpoint id in ScopeStore for --steer "
		"(default: model filename; HF cache snapshots use org/repo)\n"
		"  --disable-lookup            Disable PLE/Engram n-gram lookup layers during "
		"inference\n"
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
		"(default: 40, 0 = unlimited)\n\n"
		"Fabric & Diagnostics:\n"
		"  --wire-f32                  Transfer FP32 hidden states instead of FP16\n"
		"  --force-staged              Force staged copy baseline (A/B test)\n"
		"  --dump-logits               Print top-5 final step logits to stderr\n"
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
		"  --fast-prefill              Lossy 8-bit activations in R9700 EXL3 / FITQ "
		"prefill matrix kernels (default: off)\n"
		"  --hsaco <path>              Path to r9700_ops.hsaco (or CINDER_HSACO)\n"
		"  --cubin <path>              Path to cuda_sm<XY>_ops.cubin (or CINDER_CUBIN)\n"
		"  --calibration <path>        Load host/model calibration profile (default: "
		"$CINDER_CALIBRATION_PATH or ~/.config/cinder/calibration.json)\n"
		"  --no-calibration            Ignore saved host/model calibration profile (or "
		"CINDER_NO_CALIBRATION=1)\n"
		"  --help / -h                 Show this help message\n",
		prog ? prog : "cinder-infer");
	std::fprintf(stderr, "\n%s", cli::vision_usage_text());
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
	case ArchKind::Mistral:
		return "mistral";
	case ArchKind::Gemma:
		return "gemma";
	case ArchKind::Bert:
		return "bert";
	case ArchKind::ModernBert:
		return "modernbert";
	case ArchKind::Gemma3:
		return "gemma3";
	case ArchKind::Phi3:
		return "phi3";
	case ArchKind::GptOss:
		return "gpt-oss";
	case ArchKind::Whisper:
		return "whisper";
	case ArchKind::Llama4:
		return "llama4";
	case ArchKind::Gemma4:
		return "gemma4";
	case ArchKind::Qwen3Tts:
		return "qwen3_tts";
	case ArchKind::MiniMaxM2:
		return "minimax_m2";
	case ArchKind::Cohere:
		return "cohere";
	case ArchKind::Kokoro:
		return "kokoro";
	case ArchKind::OrpheusTts:
		return "orpheus_tts";
	case ArchKind::Parakeet:
		return "parakeet";
	case ArchKind::NemotronH:
		return "nemotron_h";
	case ArchKind::Lfm2:
		return "lfm2";
	case ArchKind::GraniteHybrid:
		return "granitehybrid";
	case ArchKind::Bamba:
		return "bamba";
	case ArchKind::Gemma3n:
		return "gemma3n";
	}

	return "unknown";
}

constexpr size_t kMaxCliImages = 32u;

int32_t first_special_id(const Tokenizer &tok, std::initializer_list<const char *> names)
{
	for (const char *n : names) {
		const int32_t id = tok.find_special_token_id(n);
		if (id >= 0)
			return id;
	}
	return -1;
}

/* Token ids framing one image in a raw (--no-chat) prompt: [start?] placeholder [end?]. */
bool raw_image_marker(const Tokenizer &tok, const VisionConfig &vcfg, std::vector<int32_t> &marker)
{
	int32_t image_id = vcfg.image_token_id;
	int32_t start_id = vcfg.vision_start_token_id;
	int32_t end_id   = vcfg.vision_end_token_id;
	switch (vcfg.arch) {
	case VisionArch::Qwen3Vl:
		if (image_id < 0) image_id = first_special_id(tok, {"<|image_pad|>", "<|vision_pad|>"});
		if (start_id < 0) start_id = first_special_id(tok, {"<|vision_start|>"});
		if (end_id < 0)   end_id   = first_special_id(tok, {"<|vision_end|>"});
		break;
	case VisionArch::Pixtral:
		if (image_id < 0) image_id = first_special_id(tok, {"[IMG]"});
		start_id = end_id = -1;
		break;
	case VisionArch::SigLip:
		if (image_id < 0) image_id = first_special_id(tok, {"<image_soft_token>", "<start_of_image>"});
		if (start_id < 0) start_id = first_special_id(tok, {"<start_of_image>"});
		if (end_id < 0)   end_id   = first_special_id(tok, {"<end_of_image>"});
		break;
	case VisionArch::Gemma4:
		if (image_id < 0)
			image_id = first_special_id(
				tok, {"<|image|>", "<image_soft_token>", "<start_of_image>"});
		if (start_id < 0)
			start_id = first_special_id(tok, {"<|image>", "<start_of_image>"});
		if (end_id < 0)
			end_id = first_special_id(tok, {"<image|>", "<end_of_image>"});
		break;
	case VisionArch::Llama4:
		if (image_id < 0)
			image_id = first_special_id(tok, {"<|image|>"});
		start_id = end_id = -1;
		break;
	default:
		break;
	}
	if (image_id < 0)
		image_id = first_special_id(tok, {"<image>"});
	if (image_id < 0)
		return false;
	marker.clear();
	if (start_id >= 0 && start_id != image_id)
		marker.push_back(start_id);
	marker.push_back(image_id);
	if (end_id >= 0 && end_id != image_id)
		marker.push_back(end_id);
	return true;
}

bool raw_video_marker(const Tokenizer &tok, const VisionConfig &cfg, std::vector<int32_t> &out)
{
	out.clear();
	int32_t vid_id = cfg.video_token_id;
	if (vid_id < 0)
		vid_id = tok.find_special_token_id("<|video_pad|>");
	if (vid_id < 0)
		return false;
	const int32_t s = cfg.vision_start_token_id >= 0
	                          ? cfg.vision_start_token_id
	                          : tok.find_special_token_id("<|vision_start|>");
	const int32_t e = cfg.vision_end_token_id >= 0
	                          ? cfg.vision_end_token_id
	                          : tok.find_special_token_id("<|vision_end|>");
	if (s >= 0)
		out.push_back(s);
	out.push_back(vid_id);
	if (e >= 0)
		out.push_back(e);
	return true;
}

/* Loads every --image path (images or PDFs, one DecodedImage per image/page). Returns 0 or -1 (message on stderr). */
int load_cli_images(const std::vector<std::string> &paths, const EngineOptions &opts,
		    std::vector<DecodedImage> &decoded)
{
	MediaLoadOptions mopt;
	mopt.allow_local_files = true;
	mopt.max_pdf_pages     = opts.max_pdf_pages;
	mopt.pdf_dpi           = opts.pdf_dpi;
	for (const std::string &path : paths) {
		std::string merr;
		const int   mrc = vision_load_media_file(path, mopt, decoded, &merr);
		if (mrc != 0) {
			std::fprintf(stderr, "Error: failed to load --image '%s': %s\n", path.c_str(),
				     merr.empty() ? "decode failed" : merr.c_str());
			return -1;
		}
		if (decoded.size() > kMaxCliImages) {
			std::fprintf(stderr, "Error: too many images/pages (max %zu per request)\n", kMaxCliImages);
			return -1;
		}
	}
	return 0;
}

int load_cli_videos(const std::vector<std::string> &paths, const EngineOptions &opts,
                    bool native_video, std::vector<DecodedImage> &images,
                    std::vector<DecodedVideo> &videos)
{
	VideoLoadOptions base_vopt;
	base_vopt.allow_local_files = true;
	base_vopt.fps = opts.video_fps;
	base_vopt.min_frames = 2u;
	base_vopt.max_frames = opts.max_video_frames;
	base_vopt.max_raw_bytes = opts.max_video_bytes;
	for (const std::string &path : paths) {
		VideoLoadOptions vopt = base_vopt;
		if (!native_video) {
			if (images.size() >= kMaxCliImages) {
				std::fprintf(
					stderr,
					"Error: too many images/frames (max %zu per request)\n",
					kMaxCliImages);
				return -1;
			}
			const uint32_t remaining =
				static_cast<uint32_t>(kMaxCliImages - images.size());
			vopt.max_frames = std::min<uint32_t>(vopt.max_frames, remaining);
			vopt.min_frames = std::min<uint32_t>(vopt.min_frames, vopt.max_frames);
		}
		DecodedVideo vid;
		std::string verr;
		if (vision_load_video_file(path, vopt, vid, &verr) != 0) {
			std::fprintf(stderr, "Error: failed to load --video '%s': %s\n",
			             path.c_str(), verr.empty() ? "decode failed" : verr.c_str());
			return -1;
		}
		if (!vision_decoded_video_pixels_within_budget(images, videos, vid)) {
			std::fprintf(
				stderr,
				"Error: total decoded image/video pixels exceed 64 MP limit\n");
			return -1;
		}
		if (native_video) {
			videos.push_back(std::move(vid));
		} else {
			if (images.size() + vid.frames.size() > kMaxCliImages) {
				std::fprintf(
					stderr,
					"Error: too many images/frames (max %zu per request)\n",
					kMaxCliImages);
				return -1;
			}
			for (DecodedImage &f : vid.frames)
				images.push_back(std::move(f));
		}
	}
	return 0;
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
	std::vector<std::string> image_paths;
	std::vector<std::string> video_paths;
	std::vector<std::string> audio_input_paths;
	std::string audio_path;
	std::string audio_language;
	bool audio_translate = false;
	std::string audio_format = "text";
	std::string audio_output_path;
	std::string tts_text;
	std::string tts_file;
	std::string tts_voice = "alloy";
	bool tts_voice_explicit = false;
	std::string tts_instructions;
	std::string tts_ref_audio;
	std::string tts_ref_text;
	bool tts_x_vector_only = false;
	std::string tts_format_str = "wav";
	float tts_speed = 1.0f;
	bool tts_to_stdout = false;
	bool seed_explicit = false;
	bool prompt_explicit = false;
	bool calibrate_probe = false;
	bool calibrate_quick = false;
	bool calibrate_skip_host = false;
	bool calibrate_json = false;
	bool calibrate_device_set = false;
	bool mode_flag_seen = false;
	CalibrateDeviceTarget calibrate_device = CalibrateDeviceTarget::Auto;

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
		if (arg == "--mode")
			mode_flag_seen = true;
		int shared = cli::try_parse_engine_flag(argc, argv, i, opts, cli_state);
		if (shared < 0)
			return 2;
		if (shared > 0)
			continue;

		if (arg == "--prompt") {
			const char *v = require_arg(i, "--prompt");
			if (!v) return 2;
			prompt = v;
			prompt_explicit = true;
		} else if (arg == "--system") {
			const char *v = require_arg(i, "--system");
			if (!v) return 2;
			system_prompt = v;
		} else if (arg == "--image") {
			const char *v = require_arg(i, "--image");
			if (!v || v[0] == '\0') {
				std::fprintf(stderr, "Error: invalid --image\n");
				return 2;
			}
			image_paths.emplace_back(v);
		} else if (arg == "--video") {
			const char *v = require_arg(i, "--video");
			if (!v || v[0] == '\0') {
				std::fprintf(stderr, "Error: invalid --video\n");
				return 2;
			}
			video_paths.emplace_back(v);
		} else if (arg == "--audio-input") {
			const char *v = require_arg(i, "--audio-input");
			if (!v || v[0] == '\0') {
				std::fprintf(stderr, "Error: invalid --audio-input\n");
				return 2;
			}
			audio_input_paths.emplace_back(v);
		} else if (arg == "--audio") {
			const char *v = require_arg(i, "--audio");
			if (!v || v[0] == '\0') {
				std::fprintf(stderr, "Error: invalid --audio\n");
				return 2;
			}
			audio_path = v;
		} else if (arg == "--language") {
			const char *v = require_arg(i, "--language");
			if (!v || v[0] == '\0') {
				std::fprintf(stderr, "Error: invalid --language\n");
				return 2;
			}
			audio_language = v;
		} else if (arg == "--translate") {
			audio_translate = true;
		} else if (arg == "--audio-format") {
			const char *v = require_arg(i, "--audio-format");
			if (!v || (std::string_view(v) != "text" && std::string_view(v) != "json" &&
			           std::string_view(v) != "verbose_json" &&
			           std::string_view(v) != "srt" && std::string_view(v) != "vtt")) {
				std::fprintf(stderr,
				             "Error: invalid --audio-format (must be text, json, "
				             "verbose_json, srt, or vtt)\n");
				return 2;
			}
			audio_format = v;
		} else if (arg == "--output") {
			const char *v = require_arg(i, "--output");
			if (!v || v[0] == '\0') {
				std::fprintf(stderr, "Error: invalid --output\n");
				return 2;
			}
			audio_output_path = v;
		} else if (arg == "--tts") {
			const char *v = require_arg(i, "--tts");
			if (!v)
				return 2;
			tts_text = v;
		} else if (arg == "--tts-file") {
			const char *v = require_arg(i, "--tts-file");
			if (!v || v[0] == '\0') {
				std::fprintf(stderr, "Error: invalid --tts-file\n");
				return 2;
			}
			tts_file = v;
		} else if (arg == "--voice") {
			const char *v = require_arg(i, "--voice");
			if (!v || v[0] == '\0') {
				std::fprintf(stderr, "Error: invalid --voice\n");
				return 2;
			}
			tts_voice = v;
			tts_voice_explicit = true;
		} else if (arg == "--instructions") {
			const char *v = require_arg(i, "--instructions");
			if (!v)
				return 2;
			tts_instructions = v;
		} else if (arg == "--ref-audio") {
			const char *v = require_arg(i, "--ref-audio");
			if (!v || v[0] == '\0') {
				std::fprintf(stderr, "Error: invalid --ref-audio\n");
				return 2;
			}
			tts_ref_audio = v;
		} else if (arg == "--ref-text") {
			const char *v = require_arg(i, "--ref-text");
			if (!v)
				return 2;
			tts_ref_text = v;
		} else if (arg == "--x-vector-only") {
			tts_x_vector_only = true;
		} else if (arg == "--tts-format") {
			const char *v = require_arg(i, "--tts-format");
			TtsAudioFormat parsed_fmt = TtsAudioFormat::Wav;
			if (!v || !parse_tts_audio_format(v, parsed_fmt)) {
				std::fprintf(stderr,
				             "Error: invalid --tts-format (must be wav, pcm, "
				             "flac, or aac)\n");
				return 2;
			}
			tts_format_str = tts_audio_format_name(parsed_fmt);
		} else if (arg == "--speed") {
			const char *v = require_arg(i, "--speed");
			if (!v || !cli::parse_f32(v, tts_speed) || !std::isfinite(tts_speed) ||
			    tts_speed < 0.25f || tts_speed > 4.0f) {
				std::fprintf(stderr,
				             "Error: invalid --speed (must be in 0.25..4.0)\n");
				return 2;
			}
		} else if (arg == "--stdout") {
			tts_to_stdout = true;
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
			seed_explicit = true;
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
		} else if (arg == "--calibrate-probe") {
			calibrate_probe = true;
		} else if (arg == "--calibrate-device") {
			const char *v = require_arg(i, "--calibrate-device");
			if (!v || !parse_calibrate_device_target(v, calibrate_device)) {
				std::fprintf(stderr,
				             "Error: invalid --calibrate-device '%s' (expected "
				             "auto|metal|hip|both)\n",
				             v ? v : "");
				return 2;
			}
			calibrate_device_set = true;
		} else if (arg == "--quick") {
			calibrate_quick = true;
		} else if (arg == "--skip-host-probe") {
			calibrate_skip_host = true;
		} else if (arg == "--json") {
			calibrate_json = true;
		} else {
			std::fprintf(stderr, "Error: unknown argument '%s'\n", arg.c_str());
			print_usage(argv[0]);
			return 2;
		}
	}

	cli::finalize_engine_options(opts, cli_state);

	if (!calibrate_probe &&
	    (calibrate_device_set || calibrate_quick || calibrate_skip_host || calibrate_json)) {
		std::fprintf(stderr, "Error: --calibrate-device/--quick/--skip-host-probe/--json "
		                     "require --calibrate-probe\n");
		return 2;
	}

	if (calibrate_probe) {
		CalibrateProbeOptions popts;
		popts.device = calibrate_device;
		popts.quick = calibrate_quick;
		popts.skip_host = calibrate_skip_host;
		popts.mode_explicit = mode_flag_seen;
		popts.engine_opts = opts;
		popts.engine_opts.no_calibration = true;
		CalibrateProbeOutput pout;
		std::string perr;
		const int prc = run_calibrate_probe(popts, pout, &perr);
		if (prc != 0) {
			std::fprintf(stderr, "Error: calibration probe failed: %s\n", perr.c_str());
			return 1;
		}
		JsonDumpsOptions jopts;
		jopts.indent = calibrate_json ? 2 : -1;
		const std::string text =
			json_dumps_python(calibrate_probe_output_to_json(pout), jopts);
		std::printf("%s\n", text.c_str());
		return 0;
	}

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

	/* Detect dedicated Whisper / Parakeet STT checkpoints (or explicit --audio). */
	{
		std::unique_ptr<ModelStore> probe_store;
		std::string perr;
		if (open_model_store(opts.model_path, probe_store, &perr,
		                     ModelStoreOpenMode::Metadata) == 0 &&
		    probe_store) {
			ModelConfig probe_cfg{};
			if (probe_store->parse_model_config(probe_cfg, &perr) == 0) {
				if (tts_apply_arch_override(opts.tts_arch, probe_cfg,
				                            opts.model_path, opts.snac_model_path,
				                            &perr) != 0) {
					std::fprintf(stderr, "Error: %s\n", perr.c_str());
					return 2;
				}
				if (probe_cfg.is_stt()) {
					const char *stt_label =
						probe_cfg.is_parakeet() ? "Parakeet" : "Whisper";
					if (audio_path.empty()) {
						std::fprintf(stderr,
						             "Error: %s speech-to-text models "
						             "require --audio <path>\n",
						             stt_label);
						return 2;
					}
					if (probe_cfg.is_parakeet() && audio_translate) {
						std::fprintf(
							stderr,
							"Error: Parakeet speech-to-text models "
							"do not support --translate (use "
							"transcription only)\n");
						return 2;
					}
					std::string norm_lang;
					if (!audio_language.empty()) {
						norm_lang =
							whisper_normalize_language(audio_language);
						if (norm_lang.empty()) {
							if (probe_cfg.is_whisper()) {
								std::fprintf(
									stderr,
									"Error: unsupported "
									"Whisper language "
									"'%s'\n",
									audio_language.c_str());
								return 2;
							}
							norm_lang = audio_language;
						}
					}
					std::unique_ptr<ModelStore> sstore;
					std::string serr;
					if (open_model_store(opts.model_path, sstore, &serr) != 0 ||
					    !sstore) {
						std::fprintf(stderr, "Error opening %s model: %s\n",
						             stt_label, serr.c_str());
						return 1;
					}
					ModelConfig scfg{};
					if (sstore->parse_model_config(scfg, &serr) != 0 ||
					    !scfg.is_stt()) {
						std::fprintf(stderr,
						             "Error parsing %s config: %s\n",
						             stt_label, serr.c_str());
						return 1;
					}
					Tokenizer wtok;
					if (scfg.is_whisper() &&
					    sstore->load_tokenizer(wtok, &serr) != 0) {
						std::fprintf(
							stderr,
							"Error loading Whisper tokenizer: %s\n",
							serr.c_str());
						return 1;
					}
					ExecMode chosen = opts.mode;
					if (opts.auto_mode) {
						ModelFootprint fp{};
						const int frc = inspect_model_footprint_store(
							*sstore, scfg, opts.kv_type_k,
							opts.kv_type_v, fp);
						if (frc != 0) {
							std::fprintf(stderr,
							             "Error inspecting %s model "
							             "footprint (%d)\n",
							             stt_label, frc);
							return 1;
						}
						FitRequest freq{};
						freq.policy = opts.auto_policy;
						freq.hip_vram_budget_gb = opts.hip_vram_budget_gb;
						freq.metal_vram_budget_gb =
							opts.metal_vram_budget_gb;
						bool hip_avail = false;
						uint64_t hip_total = 0u;
						uint64_t hip_free = 0u;
						if (fit_request_needs_hip(freq)) {
							hip_avail = probe_hip_device_vram(
								opts.hip_lib_path, hip_total,
								hip_free);
						}
						const HardwareProfile hw =
							detect_host_hardware_profile(
								hip_avail, hip_total, hip_free, 0u);
						const FitPlan plan = plan_model_fit(fp, hw, freq);
						if (!plan.fits) {
							std::string reason = plan.reason;
							if (reason.empty()) {
								reason = std::string(stt_label) +
								         " model does not fit "
								         "available device memory";
							}
							std::fprintf(stderr, "Error: %s\n",
							             reason.c_str());
							return 1;
						}
						chosen = static_cast<ExecMode>(plan.chosen_mode);
					}
					std::unique_ptr<SttEngine> stt_eng;
					if (scfg.is_parakeet()) {
						std::unique_ptr<ParakeetBackend> pb;
						if (chosen == ExecMode::SingleCpu) {
							pb = create_cpu_parakeet_backend();
						} else if (chosen == ExecMode::SingleMetal) {
							pb = create_metal_parakeet_backend();
						} else if (chosen == ExecMode::SingleHip) {
							pb = create_hip_parakeet_backend();
						} else {
							std::fprintf(
								stderr,
								"Error: Parakeet models support "
								"only single-cpu, single-metal, "
								"and single-hip (got %s)\n",
								exec_mode_name(chosen));
							return 2;
						}
						if (!pb ||
						    pb->init(*sstore, scfg.parakeet, &serr) != 0) {
							std::fprintf(stderr,
							             "Error initializing Parakeet "
							             "backend: %s\n",
							             serr.c_str());
							return 1;
						}
						auto peng = std::make_unique<ParakeetEngine>();
						if (peng->init(std::move(pb), scfg.parakeet,
						               &serr) != 0) {
							std::fprintf(stderr,
							             "Error initializing Parakeet "
							             "engine: %s\n",
							             serr.c_str());
							return 1;
						}
						stt_eng = std::move(peng);
					} else {
						std::unique_ptr<WhisperBackend> wb;
						if (chosen == ExecMode::SingleCpu) {
							wb = create_cpu_whisper_backend();
						} else if (chosen == ExecMode::SingleMetal) {
							wb = create_metal_whisper_backend();
						} else if (chosen == ExecMode::SingleHip) {
							wb = create_hip_whisper_backend();
						} else {
							std::fprintf(
								stderr,
								"Error: Whisper models support "
								"only single-cpu, single-metal, "
								"and single-hip (got %s)\n",
								exec_mode_name(chosen));
							return 2;
						}
						if (!wb ||
						    wb->init(*sstore, scfg.whisper, &serr) != 0) {
							std::fprintf(stderr,
							             "Error initializing Whisper "
							             "backend: %s\n",
							             serr.c_str());
							return 1;
						}
						auto weng = std::make_unique<WhisperEngine>();
						if (weng->init(std::move(wb), scfg.whisper,
						               std::move(wtok), &serr) != 0) {
							std::fprintf(stderr,
							             "Error initializing Whisper "
							             "engine: %s\n",
							             serr.c_str());
							return 1;
						}
						stt_eng = std::move(weng);
					}
					AudioDecodeOptions dopt{};
					dopt.target_sample_rate = stt_eng->sample_rate();
					dopt.max_raw_bytes = opts.max_audio_bytes;
					dopt.max_duration_sec = opts.max_audio_seconds;
					DecodedAudio audio{};
					if (audio_decode_file(audio_path, dopt, audio, &serr) !=
					    0) {
						std::fprintf(stderr,
						             "Error decoding audio '%s': %s\n",
						             audio_path.c_str(), serr.c_str());
						return 1;
					}
					SttRequest sreq{};
					sreq.language = norm_lang;
					sreq.prompt = prompt_explicit ? prompt : std::string();
					sreq.translate = audio_translate;
					sreq.temperature = opts.temperature;
					sreq.seed = opts.seed;
					const bool stream_stdout = (audio_format == "text" &&
					                            audio_output_path.empty());
					if (stream_stdout) {
						sreq.on_text_delta = [](std::string_view delta) {
							if (!delta.empty()) {
								std::fwrite(delta.data(), 1u,
								            delta.size(), stdout);
								std::fflush(stdout);
							}
							return true;
						};
					}
					SttResult sres{};
					if (stt_eng->transcribe(audio.pcm.data(), audio.pcm.size(),
					                        sreq, sres, &serr) != 0) {
						std::fprintf(stderr,
						             "Error transcribing audio: %s\n",
						             serr.c_str());
						return 1;
					}
					if (stream_stdout) {
						std::fputc('\n', stdout);
						std::fflush(stdout);
						return 0;
					}
					std::string formatted;
					if (audio_format == "json")
						formatted = whisper_format_json(sres) + "\n";
					else if (audio_format == "verbose_json")
						formatted =
							whisper_format_verbose_json(sres) + "\n";
					else if (audio_format == "srt")
						formatted = whisper_format_srt(sres);
					else if (audio_format == "vtt")
						formatted = whisper_format_vtt(sres);
					else
						formatted = whisper_format_text(sres);
					if (!audio_output_path.empty()) {
						std::ofstream outf(audio_output_path,
						                   std::ios::binary |
						                           std::ios::trunc);
						if (!outf) {
							std::fprintf(
								stderr,
								"Error opening output file '%s'\n",
								audio_output_path.c_str());
							return 1;
						}
						outf.write(formatted.data(),
						           static_cast<std::streamsize>(
								   formatted.size()));
						if (!outf.good()) {
							std::fprintf(
								stderr,
								"Error writing output file '%s'\n",
								audio_output_path.c_str());
							return 1;
						}
					} else {
						std::fwrite(formatted.data(), 1u, formatted.size(),
						            stdout);
						std::fflush(stdout);
					}
					return 0;
				} else if (probe_cfg.is_tts()) {
					if (!audio_path.empty()) {
						std::fprintf(stderr,
						             "Error: --audio requires a Whisper or "
						             "Parakeet speech-to-text model\n");
						return 2;
					}
					if (!tts_text.empty() && !tts_file.empty()) {
						std::fprintf(
							stderr,
							"Error: --tts and --tts-file are mutually "
							"exclusive\n");
						return 2;
					}
					std::string input_text = tts_text;
					if (!tts_file.empty()) {
						if (tts_file == "-") {
							char buf[4096];
							while (true) {
								const size_t n = std::fread(
									buf, 1u, sizeof(buf),
									stdin);
								if (n > 0u)
									input_text.append(buf, n);
								if (input_text.size() >
								    opts.max_tts_chars + 1u)
									break;
								if (n < sizeof(buf))
									break;
							}
						} else {
							const int tfd = ::open(
								tts_file.c_str(),
								O_RDONLY | O_CLOEXEC | O_NONBLOCK);
							if (tfd < 0) {
								std::fprintf(
									stderr,
									"Error opening TTS input "
									"file '%s': %s\n",
									tts_file.c_str(),
									std::strerror(errno));
								return 1;
							}
							struct stat tst;
							std::memset(&tst, 0, sizeof(tst));
							if (::fstat(tfd, &tst) != 0) {
								const int e = errno;
								::close(tfd);
								std::fprintf(
									stderr,
									"Error stating TTS input "
									"file '%s': %s\n",
									tts_file.c_str(),
									std::strerror(e));
								return 1;
							}
							if (S_ISDIR(tst.st_mode) ||
							    !S_ISREG(tst.st_mode)) {
								::close(tfd);
								std::fprintf(
									stderr,
									"Error: TTS input path "
									"'%s' must be a regular "
									"file\n",
									tts_file.c_str());
								return 2;
							}
							char buf[4096];
							for (;;) {
								const ssize_t got = ::read(
									tfd, buf, sizeof(buf));
								if (got < 0) {
									if (errno == EINTR)
										continue;
									const int e = errno;
									::close(tfd);
									std::fprintf(
										stderr,
										"Error reading TTS "
										"input file '%s': "
										"%s\n",
										tts_file.c_str(),
										std::strerror(e));
									return 1;
								}
								if (got == 0)
									break;
								input_text.append(
									buf,
									static_cast<size_t>(got));
								if (input_text.size() >
								    opts.max_tts_chars + 1u)
									break;
							}
							::close(tfd);
						}
					}
					if (input_text.empty()) {
						std::fprintf(
							stderr,
							"Error: TTS models require --tts <text> "
							"or --tts-file <path>\n");
						return 2;
					}
					if (input_text.size() > opts.max_tts_chars) {
						std::fprintf(
							stderr,
							"Error: TTS input exceeds --max-tts-chars "
							"(%zu > %u)\n",
							input_text.size(), opts.max_tts_chars);
						return 2;
					}
					if (audio_output_path.empty() && !tts_to_stdout &&
					    ::isatty(STDOUT_FILENO) != 0) {
						std::fprintf(
							stderr,
							"Error: refusing to write binary audio to "
							"a terminal; pass --output <path> or "
							"--stdout\n");
						return 2;
					}
					TtsAudioFormat tts_fmt = TtsAudioFormat::Wav;
					if (!parse_tts_audio_format(tts_format_str, tts_fmt)) {
						std::fprintf(stderr,
						             "Error: invalid --tts-format '%s'\n",
						             tts_format_str.c_str());
						return 2;
					}

					auto resolve_single_device_mode =
						[&](const ModelStore &st, const ModelConfig &mcfg,
					            const char *label, ExecMode &chosen) -> int {
						chosen = opts.mode;
						if (!opts.auto_mode)
							return 0;
						ModelFootprint fp{};
						const int frc = inspect_model_footprint_store(
							st, mcfg, opts.kv_type_k, opts.kv_type_v,
							fp);
						if (frc != 0) {
							std::fprintf(stderr,
							             "Error inspecting %s model "
							             "footprint (%d)\n",
							             label, frc);
							return 1;
						}
						FitRequest freq{};
						freq.policy = opts.auto_policy;
						freq.hip_vram_budget_gb = opts.hip_vram_budget_gb;
						freq.metal_vram_budget_gb =
							opts.metal_vram_budget_gb;
						bool hip_avail = false;
						uint64_t hip_total = 0u;
						uint64_t hip_free = 0u;
						if (fit_request_needs_hip(freq)) {
							hip_avail = probe_hip_device_vram(
								opts.hip_lib_path, hip_total,
								hip_free);
						}
						const HardwareProfile hw =
							detect_host_hardware_profile(
								hip_avail, hip_total, hip_free, 0u);
						const FitPlan plan = plan_model_fit(fp, hw, freq);
						if (!plan.fits) {
							std::string reason = plan.reason;
							if (reason.empty()) {
								reason = std::string(label) +
								         " model does not fit "
								         "available device memory";
							}
							std::fprintf(stderr, "Error: %s\n",
							             reason.c_str());
							return 1;
						}
						chosen = static_cast<ExecMode>(plan.chosen_mode);
						return 0;
					};

					DualGpuEngine orpheus_llm;
					std::unique_ptr<TtsEngine> tts_engine;
					std::string terr;

					if (probe_cfg.arch == ArchKind::OrpheusTts) {
						std::string snac_path;
						if (snac_resolve_model_path(
							    opts.snac_model_path,
							    probe_cfg.orpheus.model_dir, snac_path,
							    &terr) != 0) {
							std::fprintf(stderr,
							             "Error resolving SNAC 24 kHz "
							             "model: %s\n",
							             terr.c_str());
							return 1;
						}
						if (orpheus_llm.init(opts, &terr) != 0) {
							std::fprintf(
								stderr,
								"Error initializing Orpheus-3B "
								"backbone: %s\n",
								terr.c_str());
							return 1;
						}
						const ExecMode chosen = orpheus_llm.options().mode;
						std::unique_ptr<SnacDecoderBackend> snac;
						if (chosen == ExecMode::SingleCpu) {
							snac = create_cpu_snac_decoder_backend();
						} else if (chosen == ExecMode::SingleHip) {
							snac = create_hip_snac_decoder_backend();
						} else {
							snac = create_metal_snac_decoder_backend();
						}
						if (!snac || snac->init(snac_path, &terr) != 0) {
							orpheus_llm.shutdown();
							std::fprintf(
								stderr,
								"Error initializing SNAC 24 kHz "
								"decoder: %s\n",
								terr.empty() ? "backend error"
									     : terr.c_str());
							return 1;
						}
						OrpheusTtsConfig ocfg = probe_cfg.orpheus;
						ocfg.snac_model_path = snac_path;
						auto oeng = std::make_unique<OrpheusTtsEngine>();
						if (oeng->init(&orpheus_llm, ocfg, std::move(snac),
						               &terr) != 0) {
							orpheus_llm.shutdown();
							std::fprintf(
								stderr,
								"Error initializing Orpheus-3B "
								"engine: %s\n",
								terr.c_str());
							return 1;
						}
						tts_engine = std::move(oeng);
					} else {
						std::unique_ptr<ModelStore> tstore;
						if (open_model_store(opts.model_path, tstore,
						                     &terr) != 0 ||
						    !tstore) {
							std::fprintf(
								stderr,
								"Error opening TTS model: %s\n",
								terr.c_str());
							return 1;
						}
						ModelConfig tcfg{};
						if (tstore->parse_model_config(tcfg, &terr) != 0 ||
						    !tcfg.is_tts()) {
							std::fprintf(
								stderr,
								"Error parsing TTS config: %s\n",
								terr.c_str());
							return 1;
						}
						if (probe_cfg.arch == ArchKind::Kokoro) {
							if (tcfg.kokoro.model_dir.empty())
								tcfg.kokoro.model_dir =
									opts.model_path;
							ExecMode chosen = opts.mode;
							if (resolve_single_device_mode(
								    *tstore, tcfg, "Kokoro-82M",
								    chosen) != 0)
								return 1;
							std::unique_ptr<KokoroBackend> kb;
							if (chosen == ExecMode::SingleCpu) {
								kb = create_cpu_kokoro_backend();
							} else if (chosen ==
							           ExecMode::SingleMetal) {
								kb = create_metal_kokoro_backend();
							} else if (chosen == ExecMode::SingleHip) {
								kb = create_hip_kokoro_backend();
							} else {
								std::fprintf(
									stderr,
									"Error: Kokoro-82M models "
									"support only single-cpu, "
									"single-metal, and "
									"single-hip (got %s)\n",
									exec_mode_name(chosen));
								return 2;
							}
							auto keng =
								std::make_unique<KokoroTtsEngine>();
							if (!kb ||
							    keng->init(*tstore, tcfg.kokoro,
							               std::move(kb), &terr) != 0) {
								std::fprintf(
									stderr,
									"Error initializing "
									"Kokoro-82M engine: %s\n",
									terr.empty()
										? "backend error"
										: terr.c_str());
								return 1;
							}
							tts_engine = std::move(keng);
						} else {
							Tokenizer ttok;
							if (tstore->load_tokenizer(ttok, &terr) !=
							    0) {
								std::fprintf(
									stderr,
									"Error loading Qwen3-TTS "
									"tokenizer: %s\n",
									terr.c_str());
								return 1;
							}
							ExecMode chosen = opts.mode;
							if (resolve_single_device_mode(
								    *tstore, tcfg, "Qwen3-TTS",
								    chosen) != 0)
								return 1;
							std::unique_ptr<TtsBackend> tb;
							if (chosen == ExecMode::SingleCpu) {
								tb = create_cpu_tts_backend();
							} else if (chosen ==
							           ExecMode::SingleMetal) {
								tb = create_metal_tts_backend();
							} else if (chosen == ExecMode::SingleHip) {
								tb = create_hip_tts_backend();
							} else {
								std::fprintf(
									stderr,
									"Error: Qwen3-TTS models "
									"support only single-cpu, "
									"single-metal, and "
									"single-hip (got %s)\n",
									exec_mode_name(chosen));
								return 2;
							}
							auto teng =
								std::make_unique<Qwen3TtsEngine>();
							if (!tb ||
							    teng->init(*tstore, tcfg.tts,
							               std::move(ttok),
							               std::move(tb), &terr) != 0) {
								std::fprintf(
									stderr,
									"Error initializing "
									"Qwen3-TTS engine: %s\n",
									terr.empty()
										? "backend error"
										: terr.c_str());
								return 1;
							}
							tts_engine = std::move(teng);
						}
					}

					TtsRequest treq;
					treq.input = input_text;
					treq.voice = (tts_engine->requires_explicit_voice() &&
					              !tts_voice_explicit)
					                     ? std::string()
					                     : tts_voice;
					treq.instructions = tts_instructions;
					treq.language =
						audio_language.empty() ? "auto" : audio_language;
					treq.speed = tts_speed;
					treq.max_audio_seconds = opts.max_tts_seconds;
					treq.seed = opts.seed;
					treq.has_seed = seed_explicit;
					treq.ref_text = tts_ref_text;
					treq.x_vector_only = tts_x_vector_only;
					if (!tts_ref_audio.empty()) {
						AudioDecodeOptions ropt;
						const uint32_t ref_sr =
							tts_engine->ref_sample_rate();
						ropt.target_sample_rate =
							ref_sr > 0u ? ref_sr : 24000u;
						ropt.max_raw_bytes = kDefaultMaxRefAudioBytes;
						ropt.max_duration_sec = kDefaultMaxRefAudioSec;
						DecodedAudio rdec;
						if (audio_decode_file(tts_ref_audio, ropt, rdec,
						                      &terr) != 0) {
							tts_engine.reset();
							orpheus_llm.shutdown();
							std::fprintf(
								stderr,
								"Error decoding --ref-audio '%s': "
								"%s\n",
								tts_ref_audio.c_str(),
								terr.c_str());
							return 1;
						}
						treq.ref_audio_pcm_24k = std::move(rdec.pcm);
					}
					TtsResult tres;
					if (tts_engine->synthesize(treq, tres, &terr) != 0) {
						tts_engine.reset();
						orpheus_llm.shutdown();
						std::fprintf(stderr,
						             "Error synthesizing speech: %s\n",
						             terr.c_str());
						return 1;
					}
					tts_engine.reset();
					orpheus_llm.shutdown();
					std::vector<uint8_t> encoded;
					if (audio_encode_bytes(tres.pcm_24k.data(),
					                       tres.pcm_24k.size(),
					                       tres.sample_rate, tts_fmt, encoded,
					                       &terr) != 0) {
						std::fprintf(stderr,
						             "Error encoding TTS audio: %s\n",
						             terr.c_str());
						return 1;
					}
					if (!audio_output_path.empty()) {
						std::ofstream outf(audio_output_path,
						                   std::ios::binary |
						                           std::ios::trunc);
						if (!outf) {
							std::fprintf(
								stderr,
								"Error opening output file '%s'\n",
								audio_output_path.c_str());
							return 1;
						}
						outf.write(reinterpret_cast<const char *>(
								   encoded.data()),
						           static_cast<std::streamsize>(
								   encoded.size()));
						if (!outf.good()) {
							std::fprintf(
								stderr,
								"Error writing output file '%s'\n",
								audio_output_path.c_str());
							return 1;
						}
					} else {
						if (!encoded.empty()) {
							std::fwrite(encoded.data(), 1u,
							            encoded.size(), stdout);
						}
						std::fflush(stdout);
					}
					return 0;
				} else if (!audio_path.empty()) {
					std::fprintf(
						stderr,
						"Error: --audio requires a Whisper or Parakeet "
						"speech-to-text model\n");
					return 2;
				} else if (!tts_text.empty() || !tts_file.empty()) {
					std::fprintf(
						stderr,
						"Error: --tts requires a TTS text-to-speech model "
						"(Qwen3-TTS, Orpheus-3B, or Kokoro-82M)\n");
					return 2;
				}
			}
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

	std::vector<DecodedImage> images;
	std::vector<DecodedVideo> videos;
	std::vector<DecodedAudio> audios;
	std::vector<uint32_t> audio_soft_counts;
	std::vector<VisionGridGeometry> geoms;
	std::vector<VideoPromptSpec> vspecs;
	if (!image_paths.empty() || !video_paths.empty()) {
		if (!engine.has_vision()) {
			std::fprintf(stderr,
			             "Error: --image/--video requires a vision-capable model "
			             "(embedded vision.* "
			             "tensors or --mmproj) and vision enabled (not --no-vision)\n");
			engine.shutdown();
			return 1;
		}
		if (!image_paths.empty() && load_cli_images(image_paths, opts, images) != 0) {
			engine.shutdown();
			return 1;
		}
		const bool native_vid = vision_uses_native_video(engine.vision_config());
		if (!video_paths.empty() &&
		    load_cli_videos(video_paths, opts, native_vid, images, videos) != 0) {
			engine.shutdown();
			return 1;
		}
		geoms.resize(images.size());
		for (size_t k = 0; k < images.size(); k++) {
			std::string gerr;
			if (vision_compute_grid(engine.vision_config(), images[k].width, images[k].height,
						VisionDetailLevel::Auto, geoms[k], &gerr) != 0) {
				std::fprintf(stderr, "Error: image %zu geometry: %s\n", k, gerr.c_str());
				engine.shutdown();
				return 1;
			}
		}
		vspecs.resize(videos.size());
		for (size_t k = 0; k < videos.size(); k++) {
			std::string gerr;
			if (videos[k].frames.empty() ||
			    vision_compute_video_grid(
				    engine.vision_config(),
				    static_cast<uint32_t>(videos[k].frames.size()),
				    videos[k].frames[0].width, videos[k].frames[0].height,
				    VisionDetailLevel::Auto, vspecs[k].geom, &gerr) != 0) {
				std::fprintf(stderr, "Error: video %zu geometry: %s\n", k,
				             gerr.empty() ? "invalid video" : gerr.c_str());
				engine.shutdown();
				return 1;
			}
			vspecs[k].slice_timestamps_sec = vision_video_slice_timestamps(
				videos[k].timestamps_sec,
				engine.vision_config().temporal_patch_size);
			if (vspecs[k].slice_timestamps_sec.size() != vspecs[k].geom.grid_t)
				vspecs[k].slice_timestamps_sec.assign(vspecs[k].geom.grid_t, 0.0);
		}
	}

	if (!audio_input_paths.empty()) {
		if (!engine.has_audio_vlm()) {
			std::fprintf(stderr, "Error: --audio-input requires an audio-capable VLM "
			                     "(e.g. Gemma 4 E2B/E4B or Qwen2.5-Omni)\n");
			engine.shutdown();
			return 1;
		}
		if (audio_input_paths.size() > kDefaultMaxVlmAudiosPerReq) {
			std::fprintf(stderr, "Error: too many --audio-input clips (max %u)\n",
			             kDefaultMaxVlmAudiosPerReq);
			engine.shutdown();
			return 1;
		}
		AudioDecodeOptions aopt;
		aopt.target_sample_rate = engine.audio_vlm_config().sample_rate > 0u
		                                  ? engine.audio_vlm_config().sample_rate
		                                  : 16000u;
		aopt.max_raw_bytes = kDefaultMaxVlmAudioBytes;
		aopt.max_duration_sec = kDefaultMaxVlmAudioSec;
		for (const std::string &ap : audio_input_paths) {
			DecodedAudio dec;
			std::string aerr;
			if (audio_decode_file(ap, aopt, dec, &aerr) != 0) {
				std::fprintf(stderr,
				             "Error: failed to decode --audio-input '%s': %s\n",
				             ap.c_str(), aerr.c_str());
				engine.shutdown();
				return 1;
			}
			const uint32_t cnt =
				engine.audio_vlm_config().compute_soft_token_count_for_samples(
					dec.pcm.size());
			if (cnt == 0u) {
				std::fprintf(stderr,
				             "Error: --audio-input '%s' produced 0 audio tokens\n",
				             ap.c_str());
				engine.shutdown();
				return 1;
			}
			audio_soft_counts.push_back(cnt);
			audios.push_back(std::move(dec));
		}
	}

	std::vector<int32_t> prompt_ids;
	if (use_chat) {
		std::vector<ChatMessage> msgs;
		if (!system_prompt.empty())
			msgs.push_back(ChatMessage{"system", system_prompt});
		ChatMessage user_msg{"user", prompt};
		for (size_t k = 0; k < images.size(); k++) {
			ChatContentPart part;
			part.kind        = ChatContentPart::Kind::Image;
			part.image_index = k;
			user_msg.parts.push_back(std::move(part));
		}
		for (size_t k = 0; k < videos.size(); k++) {
			ChatContentPart part;
			part.kind = ChatContentPart::Kind::Video;
			part.video_index = k;
			user_msg.parts.push_back(std::move(part));
		}
		for (size_t k = 0; k < audios.size(); k++) {
			ChatContentPart part;
			part.kind = ChatContentPart::Kind::Audio;
			part.audio_index = k;
			user_msg.parts.push_back(std::move(part));
		}
		if (!images.empty() || !videos.empty() || !audios.empty()) {
			ChatContentPart text;
			text.kind = ChatContentPart::Kind::Text;
			text.text = prompt;
			user_msg.parts.push_back(std::move(text));
		}
		msgs.push_back(std::move(user_msg));
		std::string terr;
		if (tok.format_messages(cfg.arch, msgs, true, true, prompt_ids, nullptr, nullptr, nullptr, &terr) != 0) {
			std::fprintf(stderr, "Error formatting chat prompt: %s\n",
				     terr.empty() ? "template evaluation failed" : terr.c_str());
			engine.shutdown();
			return 1;
		}
	} else {
		const bool add_bos = tok.should_add_bos(prompt);
		prompt_ids = tok.encode(prompt, add_bos);
		if (!images.empty() || !videos.empty() || !audios.empty()) {
			std::vector<int32_t> imarker, vmarker, amarker;
			if (!images.empty() &&
			    !raw_image_marker(tok, engine.vision_config(), imarker)) {
				std::fprintf(stderr, "Error: image placeholder token not found in vocabulary\n");
				engine.shutdown();
				return 1;
			}
			if (!videos.empty() &&
			    !raw_video_marker(tok, engine.vision_config(), vmarker)) {
				std::fprintf(
					stderr,
					"Error: video placeholder token not found in vocabulary\n");
				engine.shutdown();
				return 1;
			}
			if (!audios.empty()) {
				const AudioVlmConfig &acfg = engine.audio_vlm_config();
				int32_t aid = acfg.audio_token_id;
				if (aid < 0)
					aid = tok.find_special_token_id("<|audio|>");
				if (aid < 0)
					aid = tok.find_special_token_id("<|AUDIO|>");
				if (aid < 0) {
					std::fprintf(stderr, "Error: audio placeholder token not "
					                     "found in vocabulary\n");
					engine.shutdown();
					return 1;
				}
				if (acfg.boa_token_id >= 0)
					amarker.push_back(acfg.boa_token_id);
				amarker.push_back(aid);
				if (acfg.eoa_token_id >= 0)
					amarker.push_back(acfg.eoa_token_id);
			}
			std::vector<int32_t> with_media;
			with_media.reserve(prompt_ids.size() + images.size() * imarker.size() +
			                   videos.size() * vmarker.size() +
			                   audios.size() * amarker.size());
			size_t head = (add_bos && !prompt_ids.empty()) ? 1u : 0u;
			with_media.insert(with_media.end(), prompt_ids.begin(),
			                  prompt_ids.begin() + static_cast<ptrdiff_t>(head));
			for (size_t k = 0; k < images.size(); k++)
				with_media.insert(with_media.end(), imarker.begin(), imarker.end());
			for (size_t k = 0; k < videos.size(); k++)
				with_media.insert(with_media.end(), vmarker.begin(), vmarker.end());
			for (size_t k = 0; k < audios.size(); k++)
				with_media.insert(with_media.end(), amarker.begin(), amarker.end());
			with_media.insert(with_media.end(),
			                  prompt_ids.begin() + static_cast<ptrdiff_t>(head),
			                  prompt_ids.end());
			prompt_ids = std::move(with_media);
		}
	}
	std::vector<VisionImageSpan> image_spans;
	if (!images.empty() || !videos.empty()) {
		std::vector<int32_t> expanded;
		std::string          xerr;
		if (tok.expand_multimodal_prompt(engine.vision_config(), geoms, vspecs, prompt_ids,
		                                 expanded, image_spans, &xerr) != 0) {
			std::fprintf(stderr, "Error expanding multimodal placeholders: %s\n",
			             xerr.c_str());
			engine.shutdown();
			return 1;
		}
		prompt_ids = std::move(expanded);
	}
	std::vector<AudioVlmSpan> audio_spans;
	if (!audios.empty()) {
		std::vector<int32_t> expanded;
		std::string xerr;
		if (tok.expand_audio_prompt(engine.audio_vlm_config(), audio_soft_counts,
		                            prompt_ids, expanded, audio_spans,
		                            image_spans.empty() ? nullptr : &image_spans,
		                            &xerr) != 0) {
			std::fprintf(stderr, "Error expanding audio placeholders: %s\n",
			             xerr.c_str());
			engine.shutdown();
			return 1;
		}
		prompt_ids = std::move(expanded);
	}
	if (prompt_ids.empty()) {
		std::fprintf(stderr, "Error: prompt tokenized to 0 tokens\n");
		engine.shutdown();
		return 1;
	}

	GenerateRequest req;
	req.prompt_ids = prompt_ids;
	req.max_tokens = opts.max_tokens;
	if (!images.empty() || !videos.empty()) {
		req.image_details.assign(images.size(), VisionDetailLevel::Auto);
		req.images = std::move(images);
		req.video_details.assign(videos.size(), VisionDetailLevel::Auto);
		req.videos = std::move(videos);
		req.image_spans = std::move(image_spans);
	}
	if (!audios.empty()) {
		req.audios = std::move(audios);
		req.audio_spans = std::move(audio_spans);
	}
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
		cli::mode_name(engine.options().mode),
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
