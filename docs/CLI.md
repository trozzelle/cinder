# CLI & Operational Reference

Operational reference for `cinder` CLI commands: model management, interactive chat, single-shot inference, kernel tuning, `launchd` serving agents, and diagnostics.

## Model Cache & Interactive Chat (`pull`, `models`, `chat`)

`cinder chat`, `cinder serve`, `cinder infer`, and `cinder bench` accept either a local model path or a Hugging Face repo spec (`owner/repo[@rev][:quant]`) and automatically pull uncached models into `~/.cache/cinder/models` (override via `$CINDER_MODELS_DIR`; opt out with `--no-pull` or `CINDER_NO_AUTO_PULL=1`).

```sh
# Interactive streaming chat (auto-pulls if uncached and manages a loopback cinder-serve)
cinder chat mlx-community/Qwen3-8B-4bit
cinder chat owner/model-gguf:Q4_K_M -- --mode layer-split --kv-type q8_0

# Explicitly pull safetensors (MLX/FP8/NVFP4/MXFP4/compressed-tensors/EXL3) or a specific GGUF quant
cinder pull owner/model-mlx
cinder pull owner/model-gguf --file Q4_K_M

# Inspect cached models, check hardware fit, or remove cached entries
cinder models
cinder models --fit
cinder models --fit --json
cinder info /path/to/model.gguf --auto-policy hip-first --context-len 8192
cinder models path owner/model-mlx
cinder models rm owner/model-mlx

# Attach to an existing OpenAI-compatible server with schema/tool options or stats
cinder chat --url http://127.0.0.1:18080 --prompt "Explain Thunderbolt 5." --stats
cinder chat --url http://127.0.0.1:18080 --json-schema schema.json --tools tools.json --tool-choice auto
# Attach images, PDFs, or videos to a vision-capable model (repeatable; or use `/image` / `/video` interactively)
cinder chat owner/vision-model --image photo.png --prompt "What is in this picture?"
cinder chat owner/vision-model --video clip.mp4 --prompt "What happens in this video?"
```

### Ollama Model Lifecycle in Router Mode

`cinder serve --router` gives Ollama clients the same model management as `ollama`: `POST /api/pull`, `DELETE /api/delete`, `POST /api/copy`, and `POST /api/create`, plus per-request `keep_alive` on `/api/chat`, `/api/generate`, `/api/embed`, and `/api/embeddings` and an `expires_at` timestamp on `GET /api/ps`. Endpoint details, request fields, and status codes are in [docs/SERVER.md](SERVER.md#ollama-model-lifecycle-router-mode); single-model `cinder serve` answers the management routes with HTTP `501`.

```sh
curl http://127.0.0.1:18080/api/pull -d '{"model": "owner/model-gguf:Q4_K_M"}'
curl http://127.0.0.1:18080/api/create -d '{"model": "coder-terse", "from": "coder", "system": "Answer briefly.", "parameters": {"temperature": 0.2}}'
curl -X DELETE http://127.0.0.1:18080/api/delete -d '{"model": "coder-terse"}'
```

- **Shared download path:** `/api/pull` accepts the same `owner/repo[@rev][:quant]` references as `cinder pull` and stores the files under the same `models_dir`, so a model pulled through either route is available to both. When the download finishes, the router refreshes its discovered-cache catalog live; the model appears in `/v1/models` and `/api/tags` without a reload or restart. Concurrent pulls of the same reference return `409`.
- **Custom overlays:** `/api/copy` and `/api/create` store a system prompt, template, named LoRA adapters, and sampling defaults on top of an existing model without copying weights. They persist in `<models_dir>/.cinder-ollama-models.json` (mode `0600`).
- **Deletion semantics:** `DELETE /api/delete` removes a custom overlay (its base model is untouched) or an auto-discovered cached model, unloading it first if it is idle. Models declared as `[[models]]` entries in `router.toml` are protected and return `409`, as do models that custom overlays still depend on, pinned or busy models, and models with a pull in progress.

## Single-Shot Inference & Kernel Tuning (`infer`)

```sh
# Single-GPU inference (Metal 4 or AMD R9700 HIP 7; accepts a local path or HF repo spec)
cinder infer /path/to/model.gguf --mode single-hip --prompt "Explain Thunderbolt 5." --max-tokens 128

# Native zero-copy safetensors directory (MLX, FP8, NVFP4, MXFP4, compressed-tensors, or EXL3)
cinder infer /path/to/safetensors-model-dir --mode single-metal --prompt "Hello" --max-tokens 64

# Heterogeneous MoE expert-split (Apple Silicon trunk + R9700 routed experts)
cinder infer /path/to/moe-model.gguf --mode expert-split --first-gpu metal --second-gpu hip \
  --prompt "Explain Thunderbolt 5." --max-tokens 128

# Cross-GPU speculative decoding with embedded or standalone native MTP drafter
cinder infer /path/to/model-with-mtp.gguf --mode speculative --draft-mode mtp \
  --draft-gpu hip --target-gpu metal --draft-tokens 2 --prompt "Explain Thunderbolt 5." --max-tokens 128

# Same-GPU speculative decoding with a DFlash2 block drafter (CPU, Metal, or R9700 HIP target)
cinder infer /path/to/Qwen4-35B-A3B --mode speculative --draft-mode dflash2 \
  --dflash2-model /path/to/Qwen4-35B-A3B-Dflash2 --draft-gpu hip --target-gpu hip \
  --prompt "Explain Thunderbolt 5." --max-tokens 128

# Same-GPU speculative decoding with a native EAGLE-3 drafter (CPU, Metal, R9700 HIP, or CUDA target)
cinder infer /path/to/target-model --mode speculative --draft-mode eagle3 \
  --eagle3-model /path/to/eagle3-drafter --draft-gpu metal --target-gpu metal \
  --prompt "Explain Thunderbolt 5." --max-tokens 128

# Multimodal single-shot inference (Safetensors/FITQ vision checkpoint or GGUF with --mmproj)
cinder infer /path/to/vision-model.gguf --mmproj /path/to/mmproj.gguf \
  --image photo.png --prompt "Describe this image." --max-tokens 128
cinder infer /path/to/qwen3vl-model --video clip.mp4 --video-fps 1.0 --max-video-frames 16 \
  --prompt "Describe this clip." --max-tokens 128
cinder-infer --model /path/to/gemma-4-E2B-it --audio-input clip.wav \
  --prompt "Describe what you hear." --max-tokens 128
```

### Supported Model Architectures & Formats

| Family | GGUF `general.architecture` | HF / Safetensors `model_type` | Attention, RoPE & MoE Highlights |
| --- | --- | --- | --- |
| Llama (incl. legacy Mistral / Mixtral `llama` GGUFs) | `llama` | `llama` | Interleaved RoPE, `Linear` / `Llama 3` / `YaRN` RoPE scaling, GQA, optional per-layer SWA & MoE |
| Phi-3 / Phi-4 | `phi3` | `phi3`, `phi4` | Fused `qkv_proj` / `gate_up_proj` (and split projections), NeoX partial RoPE, `LongRoPE` short/long dynamic switching, optional bounded-ring SWA, `<|end|>` stop token & Phi chat fallback |
| gpt-oss | `gpt-oss` | `gpt_oss` | Per-head virtual attention sinks, alternating bounded-ring SWA (`even = SWA`, `odd = full`), YaRN RoPE, pre-gate router bias & softmax-after-topK MoE, `GptOssSwiGlu` (asymmetric clamp, `alpha = 1.702`, `up_bias = 1.0`), per-expert biases, native 4D MXFP4 safetensors & GGUF, Harmony `<|return|>` stop token & fallback |
| Llama 4 (text & vision) | `llama4` | `llama4`, `llama4_text` | iRoPE (`no_rope_layers` / `attention.rope_pattern`), chunked local attention (`(q / W) * W`), post-RoPE weightless QK-norm, NoPE Q temperature tuning, interleaved dense/MoE (`moe_layers` / `interleave_moe_layer_step`), pre-expert sigmoid scaling + shared expert, native multi-tile ViT + PixelShuffle vision tower (embedded safetensors & GGUF `llama4` `--mmproj`), `<\|eot\|>` / `<\|eom\|>` stop tokens & `<\|header_start\|>` fallback |
| Mistral / Ministral / Mixtral | `mistral3`, `ministral`, `ministral3` | `mistral`, `mistral3`, `ministral`, `ministral3`, `mixtral` | Per-layer bounded-ring SWA (pure & hybrid SWA + full), `YaRN` / `Linear` RoPE scaling, Mistral 3 `llama_4_scaling_beta` / GGUF `attention.temperature_scale` all-layer Q temperature scaling, Mixtral `block_sparse_moe` / `switch_mlp`, `[INST]` fallback & Mistral tool parser |
| Gemma 1 / Gemma 2 / Gemma 3 (text) | `gemma`, `gemma2`, `gemma3` | `gemma`, `gemma2`, `gemma3`, `gemma3_text` | `sqrt(d_model)` embedding scaling, GeGLU tanh, 4-norm blocks (`gemma2`/`gemma3`), attention & final logit softcapping + 1:1 bounded-ring SWA (`gemma2`), 5:1 bounded-ring SWA + local/global RoPE + QK-norm (`gemma3`; multimodal checkpoints also load their SigLIP vision encoder), `<end_of_turn>` stop token & Gemma tool parser |
| Gemma 4 (text, vision & audio VLM) | `gemma4` | `gemma4`, `gemma4_text` | Standard RMSNorm, `sqrt(d_model)` embedding scale, `attn_scale = 1.0`, heterogeneous 5:1 SWA (`hd = 256`) / global (`hd = 512`) attention with Proportional RoPE, `attention_k_eq_v`, weightless `v_norm`, cross-layer KV sharing, double-wide shared-layer MLP, parallel dense + routed GeGLU MoE (`Gemma4TextRouter` + `per_expert_scale`), lazy host-mmap stateless token PLE, `layer_scalar`, native Gemma 4 vision tower (embedded safetensors/MLX & GGUF `gemma4v` `--mmproj`) with exact SWA blockwise bidirectional attention masking, embedded USM AudioConformer (`audio_tower` + `embed_audio` on E2B/E4B), `<turn\|>` stop token & `<\|turn>` chat fallback |
| Gemma 3n (text) | `gemma3n` | `gemma3n`, `gemma3n_text` | Standard RMSNorm 4-norm blocks with GeGLU tanh, `sqrt(d_model)` embedding scale, `attn_scale = 1.0`, E2B / E4B / arbitrary MatFormer per-layer `intermediate_size`, AltUp `p = 4` multi-stream residuals (prediction / correction with router modalities), Laurel low-rank residual augmentation, 4:1 SWA / full attention with weightless `v_norm` and cross-layer KV sharing, Gaussian Top-K activation sparsity (`activation_sparsity_pattern`), lazy host-mmap stateless token PLE injected into the inactive streams, final-logit softcapping, text-only loading of multimodal `Gemma3nForConditionalGeneration` checkpoints (vision and audio encoders are not loaded), `<end_of_turn>` stop token & `<start_of_turn>` chat fallback |
| MiniMax-M2 | `minimax-m2` | `minimax_m2` | Full-dim QK RMSNorm (`[q_dim]` / `[kv_dim]`), partial NeoX RoPE (`rope_theta = 5000000`), sigmoid + `e_score_correction_bias` (`exp_probs_b.bias`) `noaux_tc` MoE routing, automatic `minimax` XML tool-call parser |
| Cohere Command-R / Command-A | `command-r`, `cohere2` | `cohere`, `cohere2` | No-bias LayerNorm (`attn_norm` & `output_norm`), parallel attention + SwiGLU FFN (shared `attn_norm`, no `ffn_norm`), optional 2D per-head LayerNorm QK-norm (`[head_dim, n_heads]`), interleaved RoPE (`rope_theta = 500000` / `10000`), post-`lm_head` `logit_scale`, hybrid SWA+RoPE / full-attention+NoPE (`cohere2`, default `sliding_window = 4096`, pattern `4`), `<\|START_OF_TURN_TOKEN\|>` chat fallback |
| Qwen 2 / Qwen 3 / Qwen3-MoE | `qwen2`, `qwen3`, `qwen3moe` | `qwen2`, `qwen3`, `qwen3_moe` | NeoX RoPE, QKV bias (`qwen2`), QK-norm (`qwen3`/`qwen3moe`), routed MoE (`qwen3moe`) |
| Qwen 3.5 / 3.5-MoE / Qwen4 | `qwen35`, `qwen35moe`, `qwen4exp` | `qwen3_5`, `qwen3_5_moe`, `qwen4_moe` | Hybrid Gated DeltaNet + gated FullAttention, routed + shared MoE, `mHC` + QSA + PLE (`qwen4exp`), native MTP |
| Nemotron-H / Nemotron-3 | `nemotron_h`, `nemotron_h_moe` | `nemotron_h` | Hybrid Mamba-2 + NoPE FullAttention + non-gated ReLU² MLP / MoE in single-sublayer blocks (`hybrid_override_pattern` `M` / `*` / `-` / `E`), `noaux_tc` routing with shared ReLU² expert, latent MoE bottleneck (`moe_latent_size`), trailing `mtp.*` blocks ignored |
| LFM2 / LFM2.5 / LFM2-MoE | `lfm2`, `lfm2moe` | `lfm2`, `lfm2_moe` | Gated causal depthwise short convolution (conv-only state) interleaved with QK-norm GQA, `token_embd_norm` final norm, dense SwiGLU or sigmoid MoE with `expert_bias` (leading dense blocks) |
| Granite 4.0 Hybrid | `granitehybrid` | `granitemoehybrid` | Mamba-2 + NoPE / RoPE attention, dense or MoE with `shared_mlp`, embedding / attention / residual multipliers and a divisor logit scale, softmax-after-topK routing |
| Bamba | `bamba` | `bamba` | Mamba-2 + partial NeoX RoPE (`partial_rotary_factor = 0.5`) GQA + SwiGLU, `attn_layer_indices` layer selection |
| DeepSeek / GLM-4.7 / Kimi-K2 | `deepseek2` | `deepseek_v2`, `deepseek_v3`, `kimi_k2`, `glm4_moe_lite`, `glm4_moe` (MLA) | Compressed-latent MLA, YaRN / NoPE, `noaux_tc` / group-limited MoE, native MTP |
| GLM-5.3-Flash | — | `glm5_next`, `glm5_next_text` | Generalized `mHC`, hybrid Kimi Delta Attention + DSA-MLA, `noaux_tc` MoE, native MTP |
| Inkling 2 Mini | `inkling2_loop` | — | Looped shared-weight core, visit-scheduled SWA ring, SiTU MoE |
| BERT / RoBERTa / XLM-R / BGE-M3 | `bert` | `bert`, `roberta`, `xlm-roberta`, `camembert` | Bidirectional encoder (zero KV cache), WordPiece / Unigram, `cls`/`mean` embeddings & cross-encoder reranking |
| ModernBERT | `modern-bert`, `modernbert` | `modernbert` | Bidirectional global + local SWA, RoPE, GeGLU/SiLU embeddings & cross-encoder reranking |
| EmbeddingGemma | `gemma-embedding` | `gemma3`, `gemma3_text` (`use_bidirectional_attention`) | Bidirectional 4-norm Gemma 3 backbone, QK-norm, dual-theta RoPE, SentenceTransformers `Dense` projection stacks |
| Whisper (v1/v2/v3/turbo/distil) | — | `whisper` (HF & `mlx-community`) | Dedicated encoder-decoder speech-to-text (80/128-bin Slaney Mel, CPU / Metal 4 / R9700 HIP 7, `/v1/audio/{transcriptions,translations}`) |
| Parakeet TDT (0.6B v2/v3) | — | `parakeet` (HF / NeMo & `mlx-community`) | Dedicated FastConformer-TDT speech-to-text (128-bin NeMo Mel, 8x `dw_striding`, 2-layer LSTM + TDT joint, CPU / Metal 4 / R9700 HIP 7, `/v1/audio/transcriptions`) |
| Qwen3-TTS (12 Hz 0.6B/1.7B) | — | `qwen3_tts` (HF & `mlx-community`) | Dedicated speech synthesis (28-layer Talker + 5-layer 16-codebook CodePredictor + 12 Hz Speech Tokenizer Decoder, CPU / Metal 4 / R9700 HIP 7, `/v1/audio/speech`) |
| Orpheus-3B (+ SNAC 24 kHz) | `llama` (`<custom_token_1/10>`) | `llama` (`orpheus_tts` sidecar) | Llama-3.2 3B speech backbone (single-device or dual-GPU) + 7-token SNAC 24 kHz vocoder (`--snac-model`, 8 English voices + inline emotion tags, `/v1/audio/speech`) |
| Kokoro-82M | — | `kokoro` (`plbert` + `istftnet`) | StyleTTS2 + ALBERT + iSTFTNet speech synthesis (zero-Python G2P, 54 voices + voice blends, single-device CPU / Metal 4 / R9700 HIP 7, `/v1/audio/speech`) |

Supported checkpoint formats across model families: single/multi-shard GGUF (26 `GgmlType` codecs including `MXFP4` / `NVFP4`), MLX safetensors (Affine 2–8-bit + non-affine `mxfp4`/`nvfp4`/`mxfp8`), HF FP8 (`fp8` / `fbgemm_fp8`), `compressed-tensors` FP8 & NVFP4, native NVFP4 / MXFP4 safetensors, AutoAWQ (`gemm`/`gemv`) & AutoGPTQ/GPTQModel (`gptq`/`gptq_v2`), ExLlamaV3 (`EXL3`), native FITQ v1.0 (`.fitq`), plus load-time in-situ quantization (`--weights`) for unquantized `F32`/`F16`/`BF16` checkpoints.

### Unix-Domain Socket Clients

`cinder serve` and `cinder serve --router` can listen on an owner-only (`0600`) Unix-domain socket with `--host unix:/path/to/cinder.sock` (or `host = "unix:/path/to/cinder.sock"` in the `[router]` table of `router.toml`); `--port` is ignored and `--port-file` is rejected. Stale sockets are cleaned up on startup, a live listener is never replaced, and the socket is unlinked on clean shutdown. Transport and security details are in [docs/SERVER.md](SERVER.md#unix-domain-socket-transport).

```sh
cinder serve /path/to/model.gguf --host unix:/tmp/cinder.sock

cinder chat --url unix:/tmp/cinder.sock --prompt "Explain Thunderbolt 5."
cinder bench --url unix:/tmp/cinder.sock -p 512,2048 -n 128
cinder transcribe meeting.m4a --server unix:/tmp/cinder.sock --model whisper-turbo
cinder speak "Hello." --server unix:/tmp/cinder.sock --model qwen3-tts --output hello.wav
cinder scope status --url unix:/tmp/cinder.sock
eval "$(cinder launch env --url unix:/tmp/cinder.sock)"
```

- **URL forms:** `cinder chat`, `cinder bench`, `cinder scope`, and `cinder launch` take `--url`; `cinder transcribe` and `cinder speak` take `--server`. Each accepts `unix:/path/to/cinder.sock` or `http+unix://<percent-encoded-path>` (for example `http+unix://%2Ftmp%2Fcinder.sock`) in addition to `http://host[:port]`. A trailing `/` is stripped, and query strings and fragments are rejected.
- **`cinder launch`:** `env`, `exec`, and `--print-env` accept a Unix-socket URL and print the normalized `http+unix://` base URL for clients that understand it. The `claude`, `codex`, `opencode`, `pi`, and `omp` launchers start third-party tools that need a TCP endpoint and require an `http://` URL.
- **Trust:** CLI requests over a Unix socket send `Host: localhost` and are treated as local, so they pass the loopback checks without an API key unless the server sets `--api-key`.

### Tuning Options (`infer` and `serve`)

- **Zero-GPU auto-fit & placement:** `--mode auto` (paired with `--auto-policy <hip-first|metal-first|unified-first|metal-only|prefill-first>`) inspects checkpoint metadata, live Metal / R9700 free memory, and matched host calibration measurements before allocating GPU buffers to pick `prefill-decode`, `prefill-accel`, `single-hip`, `single-metal`, `expert-split`, `layer-split`, or `single-cpu`. `prefill-first` (or `--auto-disagg` / `$CINDER_AUTO_DISAGG=1` under non-`metal-only` policies) uses calibration-directed prefill/decode role selection with a `1.15×` compute asymmetry gate and propagates calibrated `--pd-min-prompt-tokens`. Pass `--estimate-only` (or run `cinder info <model>`) to print the resolved mode, layer split, and estimated Metal/R9700 footprint without loading weights.
- **Layer-split decode pipelining:** In `--mode layer-split`, Cinder overlaps GPU1 and GPU2 during decode via a persistent primary worker over the 4-slot ring: 2-micro-batch concurrent decode when 2+ slots are decoding and depth-1 solo speculative lookahead (using OpenAI `prediction` or prompt-copy n-gram drafts with exact KV/recurrent rollback and miss-streak backoff) when 1 slot is decoding. Pass `--no-layer-split-pipeline` (or `$CINDER_NO_LAYER_SPLIT_PIPELINE=1`) to force serial decode.
- **Idle VRAM release (`serve`):** `--idle-release <dur>` (e.g. `5m`, `10m`, `off`) unloads model weights into a dormant state after inactivity and transparently reloads on the next inference request; `POST /v1/memory/release` triggers immediate release on demand.
- **Active-request keep-awake (`serve`, macOS):** `cinder-serve` and `cinder serve --router` hold an `IOPMAssertion` (`kIOPMAssertionTypePreventUserIdleSystemSleep`) only while requests, jobs, or model reloads are active, plus a 5-second release grace window, so idle or `dormant` servers never prevent system sleep. It is on by default; `--no-keep-awake` (or `keep_awake = false` in `[router]` of `router.toml`) opts out. `GET /v1/status` reports `keep_awake_active`, and `GET /metrics` exports `cinder_serve_keep_awake_active` (single server) and `cinder_router_keep_awake_active` (router). See [docs/SERVER.md](SERVER.md#active-request-keep-awake-macos).
- **Hung-GPU watchdog (`serve`):** `--gpu-watchdog-sec <N>` (default `120`; `0` disables; `gpu_watchdog_sec` in `[router]` or `[[models]]`) trips when an active inference dispatch (`step_batch`, `embed`, `rerank`, `audio`, `tts`, or a short `exclusive` task) goes silent for `N` seconds; prefill chunks and generated tokens count as progress, and model loading, dormant reloads, idle waiting, and background Scope lease jobs are never armed. A trip makes the server sticky `degraded`: `GET /health` returns `503` with `"status": "degraded"`, inference endpoints return `503`, and `GET /v1/status` and `GET /metrics` expose `watchdog_*` fields and `cinder_serve_watchdog_trips_total` / `cinder_serve_watchdog_tripped`. With `--gpu-watchdog-exit` (`--no-gpu-watchdog-exit` is the single-server default) the process instead exits with status `75` (`EX_TEMPFAIL`) so its supervisor restarts it; the router and `cinder service install` enable that automatically, and the watchdog never touches the DriverKit `.dext` or `macrdnad`. See [docs/SERVER.md](SERVER.md#hung-gpu-watchdog).
- **Structured logging (`infer` and `serve`):** `--log-level <error|warn|info|debug>` (default `info`), `--log-format <text|json>` (default `text`), `--log-file <path>`, and `--os-log` / `--no-os-log` work on both `infer` and `serve`; `serve` also supports `--log-max-mb <1..1024>`, `--log-backups <0..20>`, `--log-prompts`, and `--full-logging` (with env fallbacks `CINDER_LOG_LEVEL`, `CINDER_LOG_FORMAT`, `CINDER_LOG_FILE`, `CINDER_LOG_MAX_MB`, `CINDER_LOG_BACKUPS`, `CINDER_OS_LOG`, `CINDER_LOG_PROMPTS`, and `CINDER_FULL_LOGGING`). See [docs/SERVER.md](SERVER.md#structured-logging-request-tracing--live-log-api).
- **Load-time in-situ quantization (`--weights`):** `--weights <none|auto|q8_0|fp8|q4_0|mlx8|mlx4|mxfp4>` (default `none`; aliases `f8_e4m3`, `mlx_8bit`, `mlx_4bit`) quantizes eligible `F32`/`F16`/`BF16` linear and MoE projection weights on-the-fly during model load while preserving norms, biases, routers, vision, embeddings, and already-quantized weights. `--weights auto` inspects metadata without reading weight bytes and selects the highest precision in `[none, q8_0, mlx4, q4_0]` that fits the target GPU budget (supported in `cinder infer`, `cinder serve`, `cinder info --weights`, and `router.toml`).
- **Runtime LoRA adapters (`--lora`):** Repeatable `--lora [<name>=]<path>[:<scale>]` loads HF PEFT safetensors (`adapter_config.json` + `adapter_model.safetensors`), MLX-LM (`adapters.safetensors`), or GGUF LoRA (`adapter.type = "lora"`) adapters over any quantized or unquantized base checkpoint on CPU, Metal 4, and R9700 HIP 7. Unnamed adapters are active by default and stack; named adapters (`coder=/path/to/adapter:0.8`) register for per-request selection (`model: "<alias>:coder"`, `"lora"`, `"adapters"`) or hot-swapping via `/v1/loras` (and `router.toml` `loras`).
- **Offline streaming LoRA merge (`cinder merge`):** `cinder merge <base_model> --lora <path>[:<scale>] ... -o <out_dir> [--dtype auto|bf16|f16|f32] [--max-shard-gb 4.5] [--dequantize] [--overwrite]` folds one or more HF PEFT, MLX-LM, or GGUF LoRA adapters into a Hugging Face safetensors base checkpoint without Python, streaming one tensor at a time into sharded safetensors + `model.safetensors.index.json` + updated `config.json` and tokenizer assets. Pass `--dequantize` to dequantize MLX/FP8/FP4/AWQ/GPTQ/EXL3 base tensors before merging.
- **Offline streaming quantization (`cinder quantize`):** `cinder quantize <model> --format <fmt> -o <out> [options]` quantizes unquantized (`F32`/`F16`/`BF16`) checkpoints offline without Python (or re-quantizes existing quantized checkpoints with `--requantize`):
  - **Safetensors → Safetensors directory:** `mlx2`, `mlx3`, `mlx4`, `mlx5`, `mlx6`, `mlx8` (`--group-size 32|64|128`, default `64`, optional `--embed-bits` / `--output-bits` mixed-precision overrides), `mxfp4` (MLX block-32 E8M0), and `fp8` (`--fp8-mode block|row`, `--block-size 128`, default `[128, 128]`), streaming sharded safetensors (`--max-shard-gb 4.5`) with companion planes kept in the same shard, updated `config.json`, and copied tokenizer/chat/preprocessor assets.
  - **GGUF → GGUF v3 file:** `q8_0`, `q4_0`, `mxfp4`, `q4_k`, `q6_k`, and mixed `q4_k_m` (`Q6_K` on `attn_v`, `ffn_down*`, and `output.weight`; `Q4_K` on remaining projections with automatic `Q8_0` fallback when `K % 256 != 0 && K % 32 == 0`), optional `--embed-type` / `--output-type` overrides, multi-shard GGUF consolidation (stripping `split.*`), and atomic temp-file rename.
  - Sensitive norms, biases, routers, SSM/conv kernels, and vision/audio towers stay unquantized; pass `--quantize-embed` / `--quantize-output`, `--threads <N>`, `--overwrite`, or `--json` (`cinder.quantize/v1`).
- **Paged KV cache, dynamic growth & tiered NVMe swap:** `--kv-type <f16|bf16|f8_e4m3|fp8|q8_0|q4_0|tq4|tq3>`, `--kv-type-k <type>`, `--kv-type-v <type>`, `--state-format <fp32|bf16>` (live GDN/KDA/Mamba-2 recurrent state; ShortConv conv-only state stays FP32), `--cached-state-format <auto|fp32|bf16|q8_0>` (host-RAM and `.cpx` SSD snapshot state for GDN/KDA/Mamba-2), `--kv-pool-tokens <N>` (`0` = automatic sizing), `--kv-pool-grow` / `--no-kv-pool-grow` (default on when `--kv-pool-tokens 0`, starting with a modest initial KV allocation and expanding layer-by-layer on demand up to the budgeted ceiling before preempting), and opt-in mid-generation NVMe swap for preempted slots (`--kv-swap-disk-mb <M>`, `--kv-swap-ram-mb <M>`, `--kv-swap-dir <path>`, `--kv-swap-disk-writes-gb <GB>`).
- **HIP Graph decode capture:** Enabled by default on `single-hip` for low-overhead R9700 decode; disable with `--no-hip-graph` or `CINDER_NO_HIP_GRAPH=1`.
- **Matrix-core & prefill kernel paths (`--matmul-path <auto|scalar|wmma|mpp>`):** `auto` routes by shape across Scalar, Metal 3.1 `simdgroup_matrix`, Metal 4 `mpp::tensor_ops::matmul2d`, and R9700 `gfx1201` Wave32 WMMA, with tiled paged FlashAttention (single-sequence prefill `>= 16` tokens) and 2-stage Chunked WY Gated DeltaNet prefill (`>= 32` tokens). `--matmul-path scalar` forces scalar attention and step-by-step DeltaNet recurrence without allocating Chunked DeltaNet scratch.
- **Fast prefill (R9700 HIP, lossy, opt-in, experimental):** `--fast-prefill` stages activations as 8-bit integers in the EXL3 and FITQ matrix-core kernels for prompt-sized batches (64 tokens or more). Speculative verify passes, batched decode and decode stay on the FP16 path. Replies can differ slightly from the default. On the models measured so far it is slower than the default (Qwen4-35B-A3B FITQ: 810 vs 1,001 prompt tok/s), so leave it off unless you are benchmarking it.
- **Auto prefill chunk:** with `--prefill-chunk` left at its default, `single-hip`, `single-metal`, `prefill-decode` and `prefill-accel` size the chunk to the free memory (up to 2,048 tokens for MoE models on the R9700). The larger chunk is only used while one request is being served; with other requests decoding, prompts are read 128 tokens at a time so their replies keep streaming.
- **Disaggregated prefill-decode & prefill accelerator:** `--mode prefill-decode` keeps a single-slot prefill instance on `--prefill-gpu` (default `hip`) and a multi-slot (`1..16`) decode instance on `--decode-gpu` (default `metal`), overlapping remote prompt prefill with active batched decode over the 4-slot shared ring while sharing host-RAM and SSD prefix caches. `--mode prefill-accel` loads only the first `--split-layer <K>` layers (`0` = auto-sized to prefill GPU VRAM) onto `--prefill-gpu` and the full model onto `--decode-gpu`, accelerating long prompts on models that fit Apple Silicon UMA but exceed R9700 VRAM. `--pd-min-prompt-tokens <N>` (default `256`; `0` = always offload) keeps short prompts and cached-prefix short suffixes local on the decode GPU to avoid ring transfer overhead.
- **Daemon fail-fast:** `single-metal` and `single-cpu` run without `macrdnad`. Any HIP or hybrid dual-GPU mode probes `macrdnad` via `macrdna-stat --json` first and fails fast with remediation instructions if the daemon is not running (override socket with `--socket`, `MACRDNA_SOCKET`, or legacy `CINDER_SOCKET`; default `/tmp/macrdnad.sock`).
- **DFlash2 speculative drafting:** `--draft-mode dflash2 --dflash2-model <dir>` loads a `DFlash2DraftModel` checkpoint and drafts from the target's own hidden states on CPU, Metal, or R9700 HIP (`--draft-gpu` must equal `--target-gpu`). `--draft-tokens` defaults to the drafter's `block_size - 1`.
- **EAGLE-3 speculative drafting:** `--draft-mode eagle3 --eagle3-model <dir>` loads a Hugging Face EAGLE-3 checkpoint (`fc` 3-layer target hidden feature fusion, concatenated `[embed(tok) ; hidden]` single-layer decoder, optional compressed `draft_vocab_size` with `d2t` mapping) and drafts autoregressively on the target's own device (CPU, Metal 4, R9700 HIP 7, or CUDA; `--draft-gpu` must equal `--target-gpu`).
- **Standalone n-gram & adaptive speculative decoding:** `--draft-mode ngram` runs zero-weight prompt/history n-gram matching (`--ngram-min-match <N>`, default `4`, up to `16` tokens per verify pass) on CPU, Metal, R9700 HIP, or CUDA without loading a separate drafter model; pure-attention models speculate concurrently across multiple active slots via `run_layer_range_verify_batched()`. Empirical `hold_costs` adaptive depth (`--adaptive-draft` / `--no-adaptive-draft`, auto-enabled on GPU when `--draft-tokens` is unset; optional startup micro-calibration via `--spec-calibrate`) tunes `K` per slot with hysteresis and automatic `K=0` backoff/re-probing.
- **Hybrid prompt-copy drafting:** with `--draft-mode mtp`, `dflash2`, or `eagle3`, Cinder also looks for the current text earlier in the prompt and history (at least 8 matching tokens). A copied continuation of up to 16 tokens replaces the neural drafts in one verify pass once its first `--draft-hybrid-agree <N>` tokens agree with them (default `1`; `0` promotes any longer copy). It is on by default when the drafter and the target share a GPU. Cross-GPU speculation keeps `--draft-tokens` + 1 verify rows unless `--draft-hybrid-agree` is given, because the 16-token window also grows the recurrent-state history on the target. `--no-prompt-copy` turns the lookup off. The lookup stands down while 4 or more requests are decoding at once.
- **Exact LM-head screen (Metal 4 & R9700 HIP):** `--head-screen <auto|on|off>` (default `auto`) screens the vocabulary with a compact 4-bit + 2-bit index and Cauchy-Schwarz error bounds, then computes exact logits only for rows that can still reach the top-k. Results match the full LM head. `auto` enables it for vocabularies of at least 65,536 tokens; it is skipped for constrained, penalized, logprob, and Scope token-stats requests (and active `lm_head` LoRAs). The index is uploaded after the weights and KV cache are allocated and only when the remaining GPU memory / working-set headroom still covers it and the prefill scratch; if a screen kernel fails, the backend falls back to the full LM head. On Metal 4 (macOS 15+), `CINDER_NO_METAL_RESIDENCY=1` disables `MTLResidencySet` buffer residency tracking.
- **Persistent prefix cache, `/slots`, & stateful `/v1/responses` (`serve`):** `--prefix-cache-disk-mb <M>` (opt-in, `0` = off), `--prefix-cache-dir <path>`, `--prefix-cache-disk-writes-gb <GB>`, `--cache-history-spacing <N>`, `--slot-save-path <dir>` (opt-in `0700` dir for `POST /slots/{id}?action=save|restore`), and `--responses-store-{max,mb,ttl}` (bounded in-memory `/v1/responses` LRU+TTL store); see [docs/SERVER.md](SERVER.md#persistent-ssd-prefix-cache).
- **Chat templates & tool-call parsers (`infer` and `serve`):** `--chat-template-file <path>` overrides the checkpoint's embedded Jinja2 chat template (fails fast on bad files or syntax errors); `--tool-call-parser <auto|none|hermes|qwen_xml|llama3|inkling2|glm_xml|kimi_k2|mistral|deepseek|gemma|minimax>` (for `serve`) overrides automatic tool-call format detection. See [docs/SERVER.md](SERVER.md#chat-templates-jinja2).
- **Samplers & thinking budgets:** Full `llama.cpp`-style host-side sampler controls (`--min-p`, `--typical-p`, `--repeat-penalty`, `--repeat-last-n`, `--xtc-probability`, `--xtc-threshold`, `--dry-multiplier`, `--dry-base`, `--dry-allowed-length`, `--dry-penalty-last-n`, repeatable `--dry-sequence-breaker`) on `infer` and `serve`, plus enforced `<think>…</think>` budgets (`--thinking-token-budget <N>`, `--strict-thinking`) on `serve`. See [docs/SERVER.md](SERVER.md#samplers-thinking-budgets--ollama-compatibility).

### Router Power, Watchdog & Web UI Settings (`router.toml`)

```toml
[router]
# host = "unix:/tmp/cinder.sock"  # serve the router on an owner-only Unix-domain socket (port is ignored)
keep_awake = true                 # macOS: hold an idle-sleep assertion while requests, loads, or pulls are active (false disables)
gpu_watchdog_sec = 120            # hung-GPU watchdog timeout in seconds for every child (0 disables)
log_level = "info"                # error | warn | info | debug
log_format = "text"               # text | json (router console; children emit JSONL to per-slot files)
# log_file = "~/.local/state/cinder/router.log"
# log_max_mb = 50                 # 1..1024 MiB per rotating file
# log_backups = 3                 # 0..20 retained backups
# os_log = false
# log_prompts = false
# full_logging = false
# ui_dir = "/path/to/ui"          # override embedded Web UI static directory (CLI --ui-dir > TOML > $CINDER_UI_DIR > share/cinder/ui)
# no_ui = false                   # disable embedded Web UI static serving (CLI --no-ui > TOML > $CINDER_NO_UI)
```

`cinder serve --router` serves the embedded Web UI on `GET /` (unless disabled via `--no-ui`, `[router] no_ui = true`, or `$CINDER_NO_UI=1`) and reloads `ui_dir` / `no_ui` atomically on `SIGHUP` or `POST /v1/router/reload`. `--ui-dir` and `--no-ui` are router-owned flags and are rejected inside per-model `extra_args`.

```toml
[[models]]
id = "coder"
model = "mlx-community/Qwen3-8B-4bit"
gpu_watchdog_sec = 300            # per-model override; 0 disables the watchdog for this model
```

`cinder serve --router` accepts `--no-keep-awake` (and `--keep-awake`, the default) as the command-line form of `[router] keep_awake`. The router holds the single power assertion and starts every child with `--no-keep-awake`, and it starts every child with `--gpu-watchdog-exit` (unless that model's `gpu_watchdog_sec` resolves to `0`) so a stalled child exits with status `75` and is replaced on the next request. `--gpu-watchdog-sec`, `--gpu-watchdog-exit`, and `--no-gpu-watchdog-exit` cannot appear in a model's `extra_args`; use `gpu_watchdog_sec`. A changed `keep_awake` or `host` needs a router restart; `POST /v1/router/reload` does not apply them.

### Router Prefix Cache Settings (`router.toml`)

```toml
[router]
prefix_cache_disk_mb = 8192        # global SSD prefix cache cap in MiB across all models (0 = off, default)
prefix_cache_dir = "~/.cache/cinder/prefix-cache"
prefix_cache_disk_writes_gb = 20   # rolling 24h write cap in GiB (0 = unlimited)
kv_swap_ram_mb = 2048              # bounded host-RAM swap cap in MiB when kv_swap_disk_mb > 0
kv_swap_disk_mb = 0                # opt-in ephemeral NVMe swap cap in MiB for preempted slots (0 = off)
kv_swap_dir = "~/.cache/cinder/kv-swap"
kv_swap_disk_writes_gb = 40        # rolling 24h SSD write cap in GiB (0 = unlimited)
auto_disagg = false                # opt-in PrefillDecode / PrefillAccel auto upgrade (non-metal-only policies)
moe_cache_gb = 0                   # default MoE hot expert cache cap in GB (0 = auto fallback if oversized)
moe_cache_slots = 0                # default resident expert slots per MoE layer (0 = auto from budget)
moe_cold_tier = "auto"             # cold MoE policy: "auto" | "gpu-stream" | "cpu"
cache_history_spacing = 512        # tokens between retained checkpoints for pure-attention models (0 = keep all)
shutdown_timeout = "10s"           # allow GPU teardown plus SSD flush (no new writes start after 5s; an in-flight write finishes)

[[models]]
id = "coder"
model = "mlx-community/Qwen3-8B-4bit"
cache_history_spacing = 1024       # per-model spacing override

[[models]]
id = "scratch"
model = "mlx-community/Qwen3-8B-4bit"
prefix_cache_disk = false          # opt this model out of the persistent cache
kv_pool_grow = true                # enable/disable dynamic layer-by-layer KV pool growth
kv_swap_disk = false               # opt this model out of ephemeral NVMe KV swap
auto_disagg = true                 # per-model override for auto PrefillDecode / PrefillAccel upgrade
moe_cache_slots = 16               # per-model MoE cache slot override
moe_cold_tier = "gpu-stream"       # per-model cold MoE execution policy
```

`[router]` sets the shared directory, global size cap (`prefix_cache_disk_mb`), and daily write cap for all supervised models (relative `prefix_cache_dir` paths resolve against the config file directory); `[[models]]` entries may override `cache_history_spacing` or opt out with `prefix_cache_disk = false`.

## Speech-to-Text Transcription (`transcribe`)

`cinder transcribe <audio-file>` transcribes local audio/video files (WAV, MP3, M4A, AAC, FLAC, AIFF, CAF, MP4, MOV, M4V) via Whisper or Parakeet FastConformer-TDT checkpoints — or translates speech to English via Whisper (`--translate`) — either directly against a local checkpoint (`--model`, delegating to `cinder-infer --audio`) or by uploading `multipart/form-data` to a running `cinder serve` / `--router` instance (`--server`):

```sh
# Local Whisper or Parakeet checkpoint on Metal 4 / R9700 HIP 7 / CPU
cinder transcribe meeting.m4a --model mlx-community/parakeet-tdt-0.6b-v3 --format srt --output meeting.srt

# Remote upload to cinder serve or cinder serve --router with SSE streaming
cinder transcribe interview.mp3 --server http://127.0.0.1:18080 --model whisper-turbo --stream

# Translate non-English speech to English (Whisper checkpoints only)
cinder transcribe lecture.wav --model mlx-community/whisper-large-v3-turbo --translate --format verbose_json
```

Key flags: `--model <path|ref>`, `--server <url>`, `--api-key <key>` (or `$CINDER_API_KEY`), `--language <code>`, `--translate`, `--prompt <text>`, `--format <text|json|verbose_json|srt|vtt>`, `--temperature <0.0..1.0>`, `--stream` (`--server` mode with `--format text`), `--output <path>`, `--mode <auto|single-metal|single-hip|single-cpu>`, `--max-audio-bytes <N>`, `--max-audio-seconds <N>`, and `--no-pull`.

## Text-to-Speech Synthesis (`speak`)

`cinder speak [text]` synthesizes speech from text (positional argument or `--input-file <path|->`) either directly against a local TTS checkpoint (`--model` across Qwen3-TTS, Orpheus-3B + SNAC 24 kHz, or Kokoro-82M, delegating to `cinder-infer --tts`) or via `POST /v1/audio/speech` on a running `cinder serve` / `--router` instance (`--server`):

```sh
# Remote synthesis via cinder serve or --router (WAV, FLAC, or AAC)
cinder speak "Thunderbolt 5 delivers 80 gigabits per second." \
  --server http://127.0.0.1:18080 --model qwen3-tts --voice alloy --format flac -o tb5.flac
cinder speak "Saved as AAC audio." \
  --server http://127.0.0.1:18080 --model qwen3-tts --voice nova --format aac -o note.m4a

# Remote chunked streaming PCM piped to stdout (24 kHz mono S16LE)
cinder speak "Streaming low-latency speech." \
  --server http://127.0.0.1:18080 --model qwen3-tts --voice vivian --format pcm --stream --stdout \
  > speech.pcm

# Zero-shot voice cloning on a Qwen3-TTS Base checkpoint (full ICL or --x-vector-only)
cinder speak "Cloned speech from reference audio." \
  --model Qwen/Qwen3-TTS-12Hz-0.6B-Base \
  --ref-audio reference.wav --ref-text "Transcript of reference audio." \
  --output cloned.wav

# Local Metal 4 synthesis with CustomVoice style instructions
cinder speak "Welcome to Cinder." \
  --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --voice ryan --instructions "Warm, energetic studio announcer." \
  --language en --mode single-metal -o welcome.wav

# Local Orpheus-3B synthesis with explicit SNAC 24 kHz vocoder
cinder speak "That was hilarious <laugh>." \
  --model mlx-community/orpheus-3b-0.1-ft-4bit --snac-model mlx-community/snac_24khz \
  --voice tara --mode single-metal -o orpheus.wav

# Local Kokoro-82M synthesis with weighted voice blending
cinder speak "Crisp zero-Python Kokoro speech." \
  --model mlx-community/Kokoro-82M-4bit --voice "af_bella:0.6,af_heart:0.4" \
  --mode single-metal -o kokoro.wav

# Direct cinder-infer invocation
cinder-infer --model /path/to/orpheus-3b --snac-model /path/to/snac_24khz --mode single-metal \
  --tts "Hello from cinder-infer." --voice tara --tts-format wav --output out.wav
```

- **Key flags (`cinder speak`):** `--server <url>`, `--model <path|ref>`, `--snac-model <path|ref>` (SNAC 24 kHz vocoder path for local Orpheus-3B), `--tts-arch <auto|qwen3|orpheus|kokoro>`, `--voice <name>` (default `alloy`; accepts native speakers, Kokoro voice blends, or OpenAI voice aliases), `--instructions <text>`, `--language <lang>` (default `auto`), `--format <wav|pcm|flac|aac>` (default `wav`), `--speed <0.25..4.0>` (default `1.0`), `--stream` (`--server` mode with `wav` or `pcm`), `--seed <u64>`, `-o` / `--output <path>`, `--stdout` (required when writing raw audio to a terminal), `--input-file <path|->`, `--mode <auto|single-metal|single-hip|single-cpu|layer-split|...>`, `--api-key <key>` (or `$CINDER_API_KEY`), `--max-tts-chars <N>` (`64..32768`, default `4096`), `--max-tts-seconds <N>` (`1..1800`, default `300`), and `--no-pull`.
- **Direct `cinder-infer` flags:** `--tts <text>` (or `--tts-file <path|->`), `--model <path>`, `--snac-model <path>`, `--tts-arch <auto|qwen3|orpheus|kokoro>`, `--voice <name>`, `--instructions <text>`, `--language <lang>`, `--tts-format <wav|pcm|flac|aac>`, `--speed <float>`, `--output <path>`, `--stdout`, `--seed <u64>`, `--mode <auto|single-metal|single-hip|single-cpu|layer-split|...>`, `--max-tts-chars <N>`, and `--max-tts-seconds <N>`.


## Benchmarking (`bench`)

`cinder bench` runs standardized prefill/decode throughput and latency sweeps across execution modes, KV cache formats, prompt/generation lengths, and concurrency levels. By default it spawns one ephemeral `cinder-serve` per `(mode, kv-type)` group so weights load once across all sweep points, isolates cold prefill with a unique per-request prefix nonce, and holds a macOS `IOPMAssertion` to prevent idle sleep (`--no-keep-awake` to disable). Its managed servers run with `--no-keep-awake` because the sweep holds the assertion itself, and `--url` also accepts `unix:/path/to/cinder.sock` (see [Unix-Domain Socket Clients](#unix-domain-socket-clients)).

```sh
# Prompt-length sweep on auto-selected mode (Markdown table output)
cinder bench mlx-community/Qwen3-8B-4bit -p 512,2048,8192 -n 128 -r 3

# Compare execution modes and KV cache formats side-by-side
cinder bench /path/to/model.gguf --mode single-metal,single-hip,layer-split --kv-type f16,q8_0 -p 512 -n 128

# Concurrent batch throughput sweep and warm prefix-cache TTFT
cinder bench /path/to/model.gguf --mode single-hip -p 2048 -n 128 -c 1,4
cinder bench /path/to/model.gguf --mode single-hip -p 4096 -n 64 --warm-prefix

# Save a cinder.bench/v1 JSON baseline and diff a later run against it
cinder bench /path/to/model.gguf --mode single-metal -p 512,2048 -n 128 --format json -o baseline.json
cinder bench /path/to/model.gguf --mode single-metal -p 512,2048 -n 128 --baseline baseline.json

# Attach to a running cinder serve, --router, or any OpenAI-compatible HTTP endpoint
cinder bench --url http://127.0.0.1:18080 -p 512,2048 -n 128 -c 1,4

# Capture dual-GPU internal metrics (handoff_us, state_transfer_ms, spec_accept_rate) via cinder-infer
cinder bench /path/to/model.gguf --driver infer --mode layer-split -p 512 -n 128

# Forward extra engine flags after `--`
cinder bench /path/to/model --mode single-hip -p 512 -n 128 -- --head-screen on --fast-prefill
```

- **Output formats:** `--format md` (aligned Markdown table, default), `--format json` (`cinder.bench/v1` schema with mean/stddev/p50/p95/min/max and host/GPU telemetry), and `--format csv`. Pass `-o <path>` to write the formatted report to a file in addition to stdout.
- **Metrics & concurrency:** In `serve` mode, `Decode (tok/s)` measures per-request inter-token decode rate after TTFT while `Agg (tok/s)` (`agg_decode_tok_s`) measures end-to-end generated tokens over batch wall time (including prefill); in `infer` mode, `Agg (tok/s)` mirrors `Decode (tok/s)`. Mixed `-c` sweeps size the managed server's batch slots and queue for `max(c)` across the sweep.
- **Baseline comparison:** `--baseline <prev.json>` matches rows on `(mode, kv_type, prompt_tokens, gen_tokens, concurrency, warm_prefix)` and displays percentage deltas (`dPP`, `dTG`).

## Coding-Agent Launchers (`launch`)

`cinder launch` configures and launches coding agents against a local or remote Cinder server without modifying global agent config files (`~/.claude`, `~/.codex`, `~/.config/opencode`, `~/.pi`, `~/.omp`).

By default it uses **smart attach-first** discovery: if a local `cinder serve` or `cinder serve --router` is already listening on `http://127.0.0.1:18080` and serves the requested model (or no model was passed), it attaches directly; otherwise, when `<MODEL>` is supplied, it spawns an ephemeral `cinder-serve` for the session and shuts it down cleanly when the agent exits.

```sh
# Attach to a running `cinder serve` / `cinder serve --router` on 127.0.0.1:18080
cinder launch claude
cinder launch codex coder
cinder launch opencode --url http://127.0.0.1:18080 --model coder
cinder launch pi --url http://127.0.0.1:18080
cinder launch omp --url http://127.0.0.1:18080

# Auto-spawn a temporary managed server for a local or cached model
cinder launch claude mlx-community/Qwen3-8B-4bit --mode single-metal -- -p "Summarize this repo"

# Print POSIX shell exports for eval, or wrap any custom command
eval "$(cinder launch env --url http://127.0.0.1:18080)"
cinder launch exec --url http://127.0.0.1:18080 -- python3 my_agent.py

# Preview resolved URL, model, env vars, and argv without spawning
cinder launch codex --url http://127.0.0.1:18080 --model coder --dry-run
```

- **Targets:** `claude` (Anthropic `/v1/messages`, scrubbing inherited Bedrock/Vertex/Foundry override vars), `codex` (OpenAI `/v1/responses`), `opencode` (ephemeral `OPENCODE_CONFIG_CONTENT` provider), `pi` / `omp` (ephemeral `-e <temp-dir>/cinder-provider.js` extension registering provider `"cinder"` via env-referenced `OPENAI_API_KEY`, keeping user settings, extensions, profiles, and session history intact), `env`, and `exec`.
- **Unix sockets:** `--url unix:/path/to/cinder.sock` (or `http+unix://<percent-encoded-path>`) is accepted by `env`, `exec`, and `--print-env`; the `claude`, `codex`, `opencode`, `pi`, and `omp` launchers require an `http://` TCP URL. See [Unix-Domain Socket Clients](#unix-domain-socket-clients).
- **Flags:** `--url`, `-m/--model`, `--api-key` (default `$CINDER_API_KEY`), `--managed`, `--mode`, `--kv-type`, `--context-len`, `--serve-arg`, `--startup-timeout`, `--print-env` (unsupported with `pi`/`omp`, which require an ephemeral `-e` extension file), `--dry-run` (redacts non-placeholder API keys), `--no-pull`, and `-- <agent args...>`.
- **Exit codes:** `0` on success, `1` on runtime/probe/server failure, `2` on invalid arguments or unsupported `--print-env` combinations, `127` when the target binary is not found or fails to exec, and `128 + signal` when terminated by a signal.

## Native MCP Server (`cinder mcp`)

`cinder mcp` runs a zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 server over `stdin`/`stdout` (auto-detecting newline-delimited JSON-RPC and `Content-Length` framing, with all diagnostics isolated to `stderr`). Local catalog, hardware, model-fit, and diagnostic tools work even when no server is running; inference, media, and load/unload tools connect to an existing `cinder-serve` or `cinder serve --router` endpoint over TCP or a `unix:` socket without spawning hidden background GPU processes.

```sh
# Connect to a local server or router (default: $CINDER_URL or http://127.0.0.1:18080)
cinder mcp
cinder mcp --url unix:/tmp/cinder.sock
cinder mcp --url http://127.0.0.1:18080 --read-only
```

- **Flags:**
  - `--url <URL>` — Cinder server or router URL (default: `$CINDER_URL` or `http://127.0.0.1:18080`; accepts `http://`, `unix:/path`, and `http+unix://<percent-encoded-path>`).
  - `--api-key <KEY>` — Bearer token forwarded to the server (default: `$CINDER_API_KEY`; never echoed in tool outputs or errors).
  - `--models-dir <DIR>` — Local model cache directory (default: `$CINDER_MODELS_DIR` or `~/.cache/cinder/models`).
  - `--read-only` — Omits mutating tools (`cinder_load_model`, `cinder_unload_model`, `cinder_pull_model`) from `tools/list`, rejects direct calls to them with `isError: true`, and disables file writes via `output_path` in `cinder_speak`.
  - `--timeout-ms <MS>` — HTTP timeout for inference and media requests in milliseconds (default: `300000`, range `1000..3600000`).

### MCP Tools & Resources

| Tool / Resource | Category | Notes |
|---|---|---|
| `cinder_list_models` | Catalog | Lists locally cached models and (when reachable) live `/v1/models` entries. |
| `cinder_model_info` | Catalog | Zero-GPU checkpoint footprint and auto-fit placement plan against host RAM, Metal, and attached R9700. |
| `cinder_status` | Diagnostics | Host hardware, `macrdnad` telemetry, and live server `/health` + `/v1/status` (degrades gracefully if offline). |
| `cinder_doctor` | Diagnostics | Runs `cinder doctor` host, prefix, `macrdna` SDK, and daemon checks as structured JSON. |
| `cinder_chat` | Inference | Calls `/v1/chat/completions` (`messages` or `prompt`, optional `system`, `temperature`, `top_p`, `max_tokens`, `reasoning_effort`, `json_schema`). |
| `cinder_embed` | Inference | Calls `/v1/embeddings` for a string or string array (optional `dimensions`). |
| `cinder_rerank` | Inference | Calls `/v1/rerank` for a `query` and candidate `documents` (optional `top_n`). |
| `cinder_transcribe` | Media | Uploads a local regular audio file (`audio_path`) to `/v1/audio/transcriptions` (or `/v1/audio/translations`). |
| `cinder_speak` | Media | Calls `/v1/audio/speech`; returns inline base64 audio (up to 10 MiB) or atomically writes `0600` to `output_path` (disabled under `--read-only`). |
| `cinder_load_model` | Lifecycle | Calls `POST /v1/models/load` on a router (falls back to empty `/api/generate` with `keep_alive: -1` on single-model `cinder-serve`). Disabled under `--read-only`. |
| `cinder_unload_model` | Lifecycle | Calls `POST /v1/models/unload` on a router (falls back to `POST /v1/memory/release` on single-model `cinder-serve`). Disabled under `--read-only`. |
| `cinder_pull_model` | Lifecycle | Downloads a Hugging Face model (`repo`, optional `file` GGUF selector) into `models_dir` with progress strictly on `stderr`. Disabled under `--read-only`. |
| `cinder://models` | Resource | Read-only JSON snapshot of local cached models and live `/v1/models`. |
| `cinder://status` | Resource | Read-only JSON snapshot of hardware, `macrdnad`, and live server status. |

### MCP Host Configuration Examples

**Claude Desktop / Cursor (`mcpServers` JSON):**

```json
{
  "mcpServers": {
    "cinder": {
      "command": "cinder",
      "args": ["mcp", "--url", "http://127.0.0.1:18080"]
    }
  }
}
```

**Claude Code CLI:**

```sh
claude mcp add cinder -- cinder mcp --url http://127.0.0.1:18080
```

**Codex (`~/.codex/config.toml`):**

```toml
[mcp_servers.cinder]
command = "cinder"
args = ["mcp", "--url", "http://127.0.0.1:18080", "--read-only"]
```

## Per-Host & Per-Model Calibration (`cinder calibrate`)

`cinder calibrate` measures host GPU/interconnect performance and optional per-model kernel behavior, writing a hardware-fingerprinted profile that `cinder infer`, `cinder serve`, and `cinder serve --router` load automatically at startup.

```sh
# Fast zero-model host probe (Apple Silicon Metal, attached R9700 HIP 7, and Thunderbolt 5)
cinder calibrate
cinder calibrate --device auto --quick
cinder calibrate --device metal --dry-run --json
cinder calibrate --device both --output ~/.config/cinder/calibration.json

# Per-model sweep (single load; accepts a local path or HF repo spec)
cinder calibrate mlx-community/Qwen3-8B-4bit --mode single-metal --kv-type q8_0 --context-len 8192
cinder calibrate /path/to/model.gguf --mode single-hip --weights none --quick

# Inspect active/partial/stale status and derived settings
cinder calibrate show
cinder calibrate show --calibration ~/.config/cinder/calibration.json --json

# Clear one model entry or the entire profile
cinder calibrate reset --model Qwen3-8B-4bit
cinder calibrate reset --calibration ~/.config/cinder/calibration.json
```

- **Host probe (`cinder calibrate [--device auto|metal|hip|both] [--quick] [--dry-run] [--output PATH] [--json]`):** Runs a fast zero-model probe measuring Apple Silicon Metal shared-memory bandwidth plus F16 `4096×4096` WMMA/MPP GEMM throughput, attached R9700 GDDR6 bandwidth plus F16 `4096×4096` GEMM throughput, and Thunderbolt 5 zero-copy vs. staged RTT latency and H2D/D2H bandwidth. Derives host defaults for dense/MoE `prefill_chunk`, Metal `matmul_path` (`auto`, `wmma`, `mpp`), bandwidth-weighted `hip_split_ratio`, `pd_min_prompt_tokens`, and staged TB5 preference. `--device auto` skips R9700/TB5 cleanly when no eGPU is attached; `--dry-run` prints derived settings without writing disk; `--output PATH` targets a custom profile path.
- **Per-model sweep (`cinder calibrate <MODEL> [--mode ...] [--kv-type ...] [--weights ...] [--context-len N] [--quick]`):** Performs a single-load sweep for autoregressive generation models to tune per-model `prefill_chunk` (`prefill_chunk_metal` / `prefill_chunk_hip`), Metal 4 WMMA vs. MPP (`matmul_path`), and `M = 1..16` speculative verify-window `hold_costs_ms` plus `max_spec_concurrency` (`2..8`). Disaggregated `pd_min_prompt_tokens` defaults are derived from the host Metal, R9700, and Thunderbolt 5 calibration profile.
- **Inspect & reset (`show`, `reset`):** `cinder calibrate show [--calibration PATH] [--json]` compares the saved host fingerprint against the live machine, reports `ACTIVE`, `PARTIAL`, or `STALE` status, and prints derived host and per-model settings. `cinder calibrate reset [--model NAME] [--calibration PATH]` deletes a single model entry or removes the calibration file.
- **Storage, partial matching & precedence:** Profiles are persisted atomically to `~/.config/cinder/calibration.json` with mode `0600` (override path via `--calibration <path>` or `$CINDER_CALIBRATION_PATH`; bypass auto-loading via `--no-calibration` or `CINDER_NO_CALIBRATION=1`). Hardware matching validates the Apple Silicon host separately from the R9700 eGPU: unplugging the eGPU reports `PARTIAL` and keeps Metal calibration active while disabling R9700/TB5 overrides until reattached, whereas changing the Apple host or Metal capabilities marks the profile `STALE`. Startup override resolution follows strict precedence: `CLI / router.toml > model calibration > host calibration > built-in defaults`.

## Live Terminal Monitor (`cinder top`)

`cinder top` launches a native, zero-runtime-dependency terminal dashboard (`libexec/cinder/cinder-tui`, built with Rust + `ratatui`) for monitoring single-model `cinder-serve`, multi-model `cinder serve --router`, and local Apple Silicon UMA / Thunderbolt 5 R9700 hardware telemetry.

```sh
# Attach to default local server/router (http://127.0.0.1:18080, $CINDER_BASE_URL, or $CINDER_URL)
cinder top

# Attach over Unix domain socket or remote HTTP with Bearer auth
cinder top --url unix:/tmp/cinder.sock
cinder top --url http://192.168.1.20:18080 --api-key "$CINDER_API_KEY"

# Non-interactive single-frame or machine-readable JSON snapshots
cinder top --once
cinder top --json
cinder top --once --hardware-only
```

- **Flags & environment:**
  - `--url <url>` (`$CINDER_BASE_URL` → `$CINDER_URL`, default `http://127.0.0.1:18080`): accepts `http://host:port`, `unix:/path`, or `http+unix://<encoded-path>`.
  - `--api-key <key>` (`$CINDER_API_KEY`): optional Bearer token (never displayed on screen or emitted in `--json`).
  - `--socket <path>` (`$MACRDNA_SOCKET` → `$CINDER_SOCKET` → `/tmp/macrdnad.sock`): `macrdnad` socket for local eGPU telemetry.
  - `--interval <ms>` (default `1000`, range `200..60000`): polling cadence.
  - `--model <id>`: pre-select a model in router mode.
  - `--tab <overview|slots|hardware>`: initial view tab (default `overview`).
  - `--once` / `--json`: capture one snapshot and exit (`0` when connected or `--hardware-only`, `1` when unreachable or unauthorized; `--json` implies `--once`).
  - `--hardware-only`: monitor local Apple Silicon UMA (`sysctl` + Mach `host_statistics64`) and `macrdnad` without an HTTP server.
  - `--no-color` (also honors `$NO_COLOR`) and `--ascii`: monochrome / ASCII-only rendering.
- **Tabs & interactive controls:**
  - **Overview (`1`):** Apple Silicon UMA/Metal and R9700 GDDR6/temp/DART gauges, selectable router Models table (or single-server Engine summary), and 60-sample rolling decode/prompt tok/s sparklines plus KV/swap/prefix/MoE/speculative counters.
  - **Slots & KV (`2`):** Active `/slots` table, dynamic KV pool growth, NVMe KV swap, MoE expert cache, prefix cache, and LayerSplit pipeline telemetry.
  - **Hardware & Health (`3`):** Detailed Apple Silicon UMA breakdown, R9700 PCI/temp sparkline/DART pool, keep-awake assertion, hung-GPU watchdog status, and router pool counters.
  - **Keys:** `1`/`2`/`3` or `Tab`/`Shift+Tab` switch tabs, `↑`/`↓` or `j`/`k` move selection, `Space` pause/resume, `r` immediate refresh, `+`/`-` adjust poll interval, `?` help overlay, `q` / `Ctrl-C` quit.
  - **Confirmation-guarded actions (background worker):** `l` load selected model (`POST /v1/models/load`), `u` unload (`POST /v1/models/unload`; `U` / force option on `409 model_busy`), `m` memory release (`POST /v1/memory/release`, with scope selector in router mode), `R` reload router config (`POST /v1/router/reload`).
- **Resilient reconnect & local fallback:** In interactive mode, if the target server is offline or restarts, `cinder top` keeps running with a `RECONNECTING` banner using exponential backoff and automatically re-attaches when the server returns; when targeting localhost (`127.0.0.1`, `localhost`, `::1`, `unix:...`), local Apple Silicon UMA and `macrdnad` telemetry continue updating while disconnected.

## Diagnostics (`doctor`)

```sh
cinder doctor         # Verify host macOS/SIP, install prefix, macrdna SDK, and macrdnad status
cinder doctor --json  # Machine-readable check output
```

`cinder doctor` reports `macrdnad` as informational (`WARN` rather than fatal) when offline so Metal-only installs pass cleanly while still highlighting when R9700 eGPU modes require `macrdna daemon` or `macrdna service install`.

## Background Services (`launchd`)

Install persistent user LaunchAgents (`com.cinder.serve` and optional `com.cinder.dock-agent` for Negent Console v1):

```sh
# cinder-serve (auto-starts at login; waits for macrdnad when --mode uses HIP)
cinder service install --model /path/to/model.gguf --mode layer-split --port 18080

# cinder-serve + optional Negent Dockr telemetry publisher
cinder service install --model /path/to/model.gguf --mode layer-split --port 18080 \
  --dock-host http://<dock-host>.local --dock-fallback-host http://<dock-ip>

# Multi-model device-aware router as a LaunchAgent
cinder service install --router --router-config ~/.config/cinder/router.toml --port 18080

cinder service status
cinder logs -f
cinder service restart
cinder service uninstall
```

Connect `cinder logs` directly to a running server or router (including `unix:` sockets) to query recent logs or follow live SSE events without waking dormant router models:

```sh
# Fetch recent logs from a running server or router (uses $CINDER_API_KEY if --api-key is omitted)
cinder logs --server http://127.0.0.1:18080 -n 200

# Follow live logs for one model or component, or emit raw JSONL
cinder logs --server unix:/tmp/cinder.sock --model coder --level debug -f
cinder logs --server http://127.0.0.1:18080 --component server --json -f
```

- **Keep-awake & watchdog:** The `com.cinder.serve` LaunchAgent inherits the server defaults: the macOS keep-awake assertion is held only while requests are active (forward `--no-keep-awake` after `--` to opt out), and `cinder service install` adds `--gpu-watchdog-exit`, so a server whose GPU stalls exits with status `75` and `launchd` restarts it. Forward `--gpu-watchdog-sec 0` after `--` to disable the watchdog (no exit flag is added), or forward your own `--gpu-watchdog-exit` / `--no-gpu-watchdog-exit` to override. See [docs/SERVER.md](SERVER.md#hung-gpu-watchdog).

Store models used by `launchd` agents on internal storage rather than `/Volumes/*` to avoid headless macOS TCC external-volume prompts (`cinder service install` warns if a `/Volumes/*` path is configured). Manage the `macrdnad` LaunchAgent separately via `macrdna service`.

## AMD Driver, Power, Scheduling & Compatibility Runtimes (`macrdna`)

Driver lifecycle, telemetry, power limits, GPU scheduling, and compatibility runtimes are owned by [`macrdna`](https://github.com/trozzelle/macrdna). Invoking legacy driver subcommands on `cinder` prints a redirect hint and exits with code `2`:

| Task | Command |
| --- | --- |
| Start/manage RDNA daemon | `macrdna daemon` / `macrdna service` |
| Live GPU telemetry | `macrdna status` / `macrdna stat` |
| Power limits & fan curves | `macrdna power` |
| Multi-device GPU scheduling | `macrdna gpu run --device <metal\|r9700\|both> -- <cmd...>` |
| Install `TinyGPU.app` / runtimes | `macrdna runtime` / `macrdna setup` |
| Run external HIP/Vulkan/HSA tools | `macrdna exec <hip\|vulkan\|hsa> -- <cmd...>` |
| Compile `gfx1201` HSACO kernels | `macrdna hipcc` / `macrdna-hipcc` |
