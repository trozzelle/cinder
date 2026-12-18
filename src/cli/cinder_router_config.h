/*
 * Cinder CLI: src/cli/cinder_router_config.h
 *
 * Human-editable `router.toml` schema for `cinder serve --router`: router defaults, per-model
 * placement / lifecycle / engine options, zero-reload `<model>:<profile>` request presets, plus
 * zero-config discovery of the local model cache.
 *
 *   [router]                     # every key optional
 *   host = "127.0.0.1"           port = 18080            auto_policy = "hip-first"
 *   discover_cache = true        max_loaded = 4          idle_ttl = "10m"
 *   load_wait_timeout = "60s"    shutdown_timeout = "10s"
 *
 *   [[models]]
 *   id = "qwen"                  model = "mlx-community/Qwen3-4B-4bit"   aliases = ["default"]
 *   mode = "auto"                pin = false              idle_ttl = "30m"
 *   context_len = 32768          extra_args = ["--no-hip-graph"]
 *
 *   [models.profiles.fast]       # routed as model "qwen:fast" (and "default:fast")
 *   enable_thinking = false      temperature = 0.2        system_prompt = "Answer briefly."
 */
#ifndef CINDER_CLI_ROUTER_CONFIG_H
#define CINDER_CLI_ROUTER_CONFIG_H

#include "json.h"
#include "model_fit.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cinder::cli {

/*
 * Parse "off" / "0" (-> 0), plain seconds ("600"), or a number with an s / m / h suffix
 * ("90s", "10m", "1.5h"; case-insensitive, surrounding blanks ignored). Fractions must round to
 * at least one whole second. Returns false (leaving out_sec untouched) for anything else.
 */
bool parse_duration_sec(std::string_view s, uint32_t &out_sec);

/* Request preset selected with "<model>:<profile>"; applied only to fields the client omitted. */
struct RouterProfile {
	std::string             name;
	std::optional<bool>     enable_thinking;
	std::optional<double>   temperature;
	std::optional<double>   top_p;
	std::optional<uint32_t> top_k;
	std::optional<double> min_p;
	std::optional<double> typical_p;
	std::optional<double> repeat_penalty;
	std::optional<int32_t> repeat_last_n;
	std::optional<uint32_t> max_tokens;
	std::optional<double>   presence_penalty;
	std::optional<double>   frequency_penalty;
	std::optional<int32_t> thinking_token_budget;
	std::string reasoning_effort; /* "" = unset; none | minimal | low | medium | high */
	std::string system_prompt;    /* empty = none */
};

enum class RouterModelRole : uint8_t {
	Auto = 0,
	Chat = 1,
	Embed = 2,
	Rerank = 3,
	Stt = 4,
	Tts = 5,
};

bool parse_router_role(std::string_view s, RouterModelRole &out_role);
const char *router_role_name(RouterModelRole role);

/*
 * Parse canonical device ID: "metal" (index 0), "hip:<0..15>", or "cuda:<0..15>".
 * Returns false for any malformed or out-of-range string.
 */
bool parse_canonical_device_id(std::string_view id, FitGpuChoice &out_kind, uint32_t &out_index);

struct RouterDeviceConfig {
	std::string id;                        /* canonical "<hip|cuda>:<0..15>", unique */
	FitGpuChoice kind = FitGpuChoice::Hip; /* Hip or Cuda */
	std::string socket;                    /* optional macrdnad socket (Hip only) */
	std::optional<double> vram_budget_gb;  /* optional per-device VRAM cap (0 = auto) */
	bool enabled = true;
	int line = 0;
};

struct RouterModelConfig {
	/* ---- identity ---- */
	std::string              id;         /* 1..256 printable ASCII chars, no ':' / whitespace, not starting with '-' */
	std::string              model;      /* local path or cached / Hugging Face reference, as written */
	std::string              model_path; /* resolved checkpoint passed to `cinder-serve --model`; empty while pending_pull */
	std::vector<std::string> aliases;
	bool                     discovered   = false; /* synthesized from the model cache rather than a [[models]] entry */
	bool                     pending_pull = false; /* uncached Hugging Face reference accepted because auto-pull is on */
	int                      line         = 0;     /* line of the [[models]] header (0 for discovered entries) */

	/* ---- placement and lifecycle ---- */
	bool                      mode_auto = true;                  /* mode = "auto": the pool picks the placement */
	FitExecMode               mode      = FitExecMode::SingleMetal; /* used when !mode_auto */
	std::optional<AutoPolicy> auto_policy;                       /* overrides the router-wide policy */
	std::optional<bool> auto_disagg;              /* overrides router-wide auto_disagg */
	RouterModelRole role = RouterModelRole::Auto; /* auto | chat | embed | rerank | stt | tts */
	bool                      pin = false;                       /* never evicted or idle-reaped */
	std::optional<uint32_t>   idle_ttl_sec;                      /* unset: inherit the router default; 0 = never idle out */

	/* ---- cinder-serve options (unset = engine default) ---- */
	uint32_t                    context_len = 0u; /* 0 = auto */
	std::optional<KvCacheType>  kv_type_k;        /* `kv_type` fills whichever of k / v is not set explicitly */
	std::optional<KvCacheType>  kv_type_v;
	std::optional<uint32_t>     max_batch_size;
	std::optional<uint32_t>
		gpu_watchdog_sec; /* hung-GPU watchdog seconds (inherited from [router] when unset); 0 disables */
	std::optional<uint32_t>     prefix_cache_mb;
	std::optional<bool>         prefix_cache_disk;            /* false opts this model out of [router] prefix_cache_disk_mb */
	std::optional<uint32_t>     prefix_cache_disk_mb;         /* inherited from [router] when enabled; 0 / unset = off */
	std::string                 prefix_cache_dir;             /* inherited from [router]; "" = engine default directory */
	std::optional<uint32_t>     prefix_cache_disk_writes_gb;  /* inherited from [router]; 0 = unlimited */
	std::optional<uint32_t>     cache_history_spacing;        /* min token spacing of retained checkpoints; 0 = keep all */
	std::optional<uint32_t>     prefix_cache_slots;
	std::optional<bool> kv_pool_grow;
	std::optional<bool>
		kv_swap_disk; /* false opts this model out of [router] kv_swap_disk_mb */
	std::optional<uint32_t> kv_swap_ram_mb; /* inherited from [router] when enabled */
	std::optional<uint32_t>
		kv_swap_disk_mb; /* inherited from [router] when enabled; 0 / unset = off */
	std::string kv_swap_dir; /* inherited from [router]; "" = engine default directory */
	std::optional<uint32_t> kv_swap_disk_writes_gb; /* inherited from [router]; 0 = unlimited */
	std::optional<uint32_t>     split_layer;  /* explicit layer-split only; 0 = let the planner choose */
	std::optional<double>       expert_ratio; /* explicit expert-split only; 0 = let the planner choose */
	std::optional<double> moe_cache_gb;       /* MoE hot expert cache cap in GB; 0 = auto */
	std::optional<uint32_t> moe_cache_slots; /* Resident expert slots per MoE layer; 0 = auto */
	std::string moe_cold_tier;               /* "" | auto | gpu-stream | cpu */
	std::optional<FitGpuChoice> first_gpu;    /* explicit layer-split / expert-split only */
	std::optional<FitGpuChoice> second_gpu;   /* (the pool reserves memory for exactly this layout) */
	std::optional<FitGpuChoice> prefill_gpu;
	std::optional<FitGpuChoice> decode_gpu;
	std::optional<uint32_t>
		pd_min_prompt_tokens; /* prefill-decode / prefill-accel short-suffix bypass threshold */
	std::string                 draft_model;      /* as written */
	std::string                 draft_model_path; /* resolved; empty when unset or pending_pull */
	std::string                 mmproj;           /* as written; GGUF multimodal projector */
	std::string                 mmproj_path;      /* resolved; empty when unset or pending_pull */
	std::string                 vision_gpu;       /* "" | auto | metal | hip | cpu | disabled */
	std::optional<bool>         allow_image_urls;
	std::optional<uint32_t>     max_pdf_pages;    /* 1..32 */
	std::optional<uint32_t>     pdf_dpi;          /* 72..300 */
	std::optional<double> video_fps;              /* 0.1..30.0 */
	std::optional<uint32_t> max_video_frames;     /* 1..128 */
	std::optional<uint32_t> max_video_bytes;      /* 1 MiB..256 MiB */
	std::optional<uint32_t> max_audio_bytes;      /* 1 MiB..256 MiB */
	std::optional<uint32_t> max_audio_seconds;    /* 1..28800 */
	std::optional<uint32_t> max_tts_chars;        /* 64..32768 */
	std::optional<uint32_t> max_tts_seconds;      /* 1..1800 */
	std::string                 mtp_model;
	std::string                 mtp_model_path;
	std::string dflash2_model;      /* as written; DFlash2DraftModel directory */
	std::string dflash2_model_path; /* resolved; empty when unset or pending_pull */
	std::string eagle3_model;       /* as written; EAGLE-3 checkpoint directory */
	std::string eagle3_model_path;  /* resolved; empty when unset or pending_pull */
	std::string draft_mode;         /* "" | "external" | "mtp" | "dflash2" | "eagle3" */
	std::optional<uint32_t>     draft_tokens;
	std::string weights; /* "" | none | auto | q8_0 | fp8 | q4_0 | mlx8 | mlx4 | mxfp4 */
	std::string                 matmul_path;      /* "" | auto | scalar | wmma | mpp */
	std::string                 reasoning_format; /* "" | auto | deepseek | none */
	std::optional<bool>         default_enable_thinking;
	std::optional<double>       hip_vram_budget_gb;
	std::optional<double> cuda_vram_budget_gb;
	std::optional<double>       metal_vram_budget_gb;
	std::string device; /* optional canonical device ID ("metal", "hip:0", "cuda:0", ...) */
	std::vector<std::string> loras;      /* resolved `[<name>=]<path>[:<scale>]` specs */
	std::vector<std::string> lora_names; /* explicit `<name>` entries from `loras` */
	std::vector<std::string>    extra_args;       /* raw cinder-serve flags that have no dedicated key */

	std::vector<RouterProfile> profiles;          /* sorted by name */
};

struct RouterConfig {
	std::string host                  = "127.0.0.1";
	uint16_t    port                  = 18080u;
	AutoPolicy  auto_policy           = AutoPolicy::HipFirst;
	bool auto_disagg = false; /* opt-in PrefillDecode / PrefillAccel auto upgrade */
	bool experimental_multi_egpu =
		false; /* gate >1 active external GPU (macrdna/macnv currently support 1) */
	bool        discover_cache        = true;
	bool keep_awake =
		true; /* hold a power assertion while a request is active; false disables */
	uint32_t    max_loaded            = 4u;   /* concurrently loaded children (>= 1) */
	uint32_t    idle_ttl_sec          = 600u; /* default per-model idle TTL; 0 = never */
	uint32_t    load_wait_timeout_sec = 60u;  /* how long a request may wait for capacity or a load */
	uint32_t    shutdown_timeout_sec  = 10u;
	uint32_t egpu_health_interval_sec =
		5u; /* periodic eGPU hot-plug / disconnect probe interval; 0 = disabled */
	std::optional<uint32_t>
		gpu_watchdog_sec; /* default hung-GPU watchdog seconds for every child; unset = engine default; 0 disables */
	std::string models_dir;                   /* cache directory used for resolution and discovery */
	uint32_t    prefix_cache_disk_mb  = 0u;   /* router-wide SSD prefix cache cap (MiB); 0 = disabled */
	std::string prefix_cache_dir;             /* router-wide SSD prefix cache directory; "" = engine default */
	uint32_t    prefix_cache_disk_writes_gb = 20u; /* router-wide rolling 24h SSD write cap (GiB); 0 = unlimited */
	uint32_t    cache_history_spacing = 512u; /* default checkpoint spacing (tokens); 0 = keep all */
	uint32_t kv_swap_ram_mb =
		2048u; /* router-wide host-RAM swap cap (MiB) when kv_swap_disk_mb > 0 */
	uint32_t kv_swap_disk_mb =
		0u;              /* router-wide ephemeral NVMe KV swap cap (MiB); 0 = disabled */
	std::string kv_swap_dir; /* router-wide NVMe KV swap dir; "" = engine default */
	uint32_t kv_swap_disk_writes_gb =
		40u;         /* router-wide rolling 24h SSD write cap (GiB); 0 = unlimited */
	std::string weights; /* default load-time ISQ for models that omit `weights` */
	std::optional<double> moe_cache_gb;      /* default MoE hot expert cache cap in GB */
	std::optional<uint32_t> moe_cache_slots; /* default resident expert slots per MoE layer */
	std::string moe_cold_tier;    /* default cold MoE policy: "" | auto | gpu-stream | cpu */
	std::string calibration_path; /* explicit --calibration path ("" = default path) */
	bool no_calibration = false;  /* --no-calibration / CINDER_NO_CALIBRATION=1 */
	std::string config_path;                  /* source file ("" for the zero-config defaults) */

	/* Optional [[devices]] overrides (empty = zero-config auto-discovery). */
	std::vector<RouterDeviceConfig> devices;

	/* Explicit [[models]] entries in file order, then discovered cache entries sorted by id. */
	std::vector<RouterModelConfig> models;
};

/*
 * Load and validate `toml_path` (an empty path yields the defaults plus cache discovery).
 *
 * Validation is strict and fails on the first problem with "<toml_path>:<line>: <reason>":
 *   - unknown keys, wrong value types, out-of-range numbers, malformed durations / enums
 *   - invalid or duplicate names across every `id`, alias and synthesized `<name>:<profile>`
 *   - router-owned, placement, or SSD prefix-cache flags inside `extra_args` (--host, --port,
 *     --port-file, --api-key, --cors-origin, --model, --model-alias, --idle-release,
 *     --gpu-watchdog-sec, --gpu-watchdog-exit, --no-gpu-watchdog-exit,
 *     --prefix-cache-disk-mb, --prefix-cache-dir, --prefix-cache-disk-writes-gb,
 *     --cache-history-spacing, plus the flags the pool derives its memory reservations from,
 *     e.g. --mode / --context-len / --kv-type) and entries holding control characters
 *   - local model paths that do not exist (relative `./` and `../` paths resolve against the
 *     directory of `toml_path`; other bare names are looked up next to `toml_path`, then in
 *     `models_dir` - never in the working directory) and cached / Hugging Face references that
 *     are not in `models_dir` (the message ends with the `cinder pull ...` command that fetches
 *     them). With `allow_auto_pull` an uncached reference is accepted instead and flagged
 *     `pending_pull`; nothing is downloaded here.
 *
 * With `discover_cache` every cached model whose id and checkpoint do not collide with an
 * explicit entry is appended. `RouterConfig::auto_policy` starts at $CINDER_AUTO_POLICY (when
 * valid), so precedence is: caller CLI flag > file > environment > default.
 *
 * Returns 0, -ENOENT (missing config file, local path or uncached model), -EFBIG (file larger
 * than 1 MiB), another negated errno when the file cannot be read (e.g. -EACCES, -EISDIR) or
 * -EINVAL (anything else); `out` is untouched on failure.
 */
int load_router_config(const std::string &toml_path, const std::string &models_dir,
                       bool allow_auto_pull, RouterConfig &out, std::string *err = nullptr,
                       std::optional<bool> experimental_multi_egpu_override = std::nullopt);

/* Re-scan cfg.models_dir and refresh discovered (non-explicit) model entries in place. */
void refresh_discovered_models_in_config(RouterConfig &cfg);

/*
 * Resolve the "model" a client sent: an `id` or alias selects the model itself; "<name>:<profile>"
 * selects the model plus one of its profiles. On success out_model is never null and out_profile
 * is null unless a profile was named. On failure both are null.
 */
bool resolve_router_model_name(const RouterConfig &cfg, std::string_view requested,
                               const RouterModelConfig *&out_model,
                               const RouterProfile *&out_profile,
                               std::string *out_lora_name = nullptr);

/* The request schema apply_profile_overlay() edits. */
enum class ProfileApiDialect : uint8_t {
	OpenAiChat,        /* POST /v1/chat/completions and /v1/completions */
	AnthropicMessages, /* POST /v1/messages and /v1/messages/count_tokens */
	OpenAiResponses,   /* POST /v1/responses */
	OllamaChat,        /* POST /api/chat */
	OllamaGenerate,    /* POST /api/generate */
};

/*
 * Apply `profile` to a client request body and point "model" at the canonical id. Fields the
 * client already sent (non-null) are never overwritten.
 *   OpenAiChat: temperature, top_p, top_k, min_p, typical_p, repeat_penalty, repeat_last_n,
 *     presence / frequency penalty, max_tokens (skipped when max_completion_tokens is present),
 *     thinking_token_budget, reasoning_effort, chat_template_kwargs.enable_thinking, and
 *     `system_prompt` placed before the content of the leading "system" / "developer" message of
 *     `messages` (or as a new first "system" message).
 *   AnthropicMessages: temperature, top_p, top_k, min_p, repeat_penalty, max_tokens, `thinking`
 *     (enabled / disabled and budget_tokens from enable_thinking, reasoning_effort, or
 *     thinking_token_budget), and `system_prompt` prepended to the top-level `system` (string or
 *     text blocks).
 *   OpenAiResponses: temperature, top_p, min_p, typical_p, repeat_penalty, repeat_last_n,
 *     max_output_tokens (from max_tokens), reasoning.effort (from reasoning_effort or
 *     enable_thinking), and `system_prompt` prepended to `instructions`.
 *   OllamaChat / OllamaGenerate: sampler fields and max_tokens (-> num_predict) under `options`,
 *     `think` from reasoning_effort or enable_thinking, and `system_prompt` prepended to the
 *     leading `messages` system turn (OllamaChat) or top-level `system` when `raw` is not true
 *     (OllamaGenerate).
 * A body that is not a JSON object is left untouched.
 */
void apply_profile_overlay(const RouterProfile &profile,
			   const std::string &canonical_model_id,
			   ProfileApiDialect dialect,
			   JsonValue &body);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_ROUTER_CONFIG_H */
