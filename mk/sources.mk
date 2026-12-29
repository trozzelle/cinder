# Canonical engine source lists and derived release / ASan object variables.
# GNU Make 3.81 compatible (macOS /usr/bin/make).

ENGINE_STORE_NAMES := \
	json \
	log \
	net_socket \
	http_transport \
	engine_options \
	gguf \
	gguf_writer \
	ggml_dequant \
	quant_format \
	quant_exl3 \
	quant_fp4 \
	quant_fitq \
	quant_awq_gptq \
	quant_encode \
	quant_isq \
	lora \
	hf_config \
	fitq_store \
	safetensors_hf \
	mlx_safetensors \
	fp8_safetensors \
	fp4_safetensors \
	exl3_safetensors \
	compressed_tensors_safetensors \
	awq_gptq_safetensors \
	model_store \
	weight_materializer \
	mla_model \
	rope_math \
	glm5_model \
	dflash2_model \
	eagle3_model \
	encoder_model \
	encoder_tokenizer \
	jinja \
	tokenizer \
	head_screen \
	calibration \
	model_memory_geometry \
	model_fit \
	vision_preprocess \
	audio_mel \
	http_multipart \
	ollama_protocol

ENGINE_CPU_EXTRA_NAMES := \
	kv_block_pool \
	moe_expert_cache \
	moe_cold_cpu \
	backend_state_coordinator \
	model_weight_manifest \
	scope_capture \
	snapshot_disk_codec \
	backend_cpu \
	inkling2_model \
	inkling2_cpu \
	draft_hybrid \
	spec_adaptive

ENGINE_VISION_NONMETAL_NAMES := \
	vision_image \
	vision_video \
	vision_cpu \
	vision_hip \
	vision_embed_cache

ENGINE_AUDIO_VLM_CPU_NAMES := \
	audio_embed_cache \
	audio_vlm_cpu

ENGINE_WHISPER_CPU_NAMES := \
	whisper_cpu \
	whisper_model

ENGINE_PARAKEET_CPU_NAMES := \
	parakeet_cpu \
	parakeet_model

ENGINE_TTS_CPU_NAMES := \
	audio_wsola \
	audio_encode_pcm \
	tts_voice_cache \
	tts_clone_cpu \
	tts_cpu \
	qwen3_tts_model \
	snac_decoder_cpu \
	orpheus_tts_model \
	kokoro_g2p \
	kokoro_cpu \
	kokoro_tts_model

ENGINE_TTS_HIP_NAMES := \
	tts_hip \
	snac_decoder_hip \
	kokoro_hip

ENGINE_TTS_METAL_NAMES := \
	tts_metal \
	snac_decoder_metal \
	kokoro_metal

ENGINE_FULL_EXTRA_NAMES := \
	prefix_disk_store \
	prefix_cache \
	kv_swap_store \
	grammar \
	grammar_gbnf \
	prediction_cursor \
	tool_call \
	tool_call_grammar \
	hip_runtime \
	hip_quant_ops \
	hip_quant_exl3 \
	hip_quant_fp4 \
	hip_quant_fitq \
	hip_quant_awq_gptq \
	hip_graph_cache \
	sidecar_hip \
	backend_hip \
	inkling2_hip \
	sampling \
	thinking_budget \
	scope_lens \
	spec_drafter \
	scheduler \
	scheduler_topology \
	scheduler_exec \
	model_session_bootstrap \
	scope_lens_exec \
	calibrate_probe \
	calibrate_probe_hip

ENGINE_SERVER_NAMES := \
	media_ingest \
	server \
	server_output_router \
	scope_live \
	scope_store \
	scope_steer \
	scope_fit \
	scope_jobs \
	scope_router \
	scope_server \
	server_openai \
	server_audio \
	server_anthropic \
	server_ollama \
	responses_store \
	server_responses \
	keep_awake \
	gpu_watchdog

ENGINE_METAL_CORE_NAMES := \
	metal_quant_ops \
	metal_quant_exl3 \
	metal_quant_fp4 \
	metal_quant_fitq \
	metal_quant_awq_gptq \
	metal_runtime \
	metal_residency \
	sidecar_metal \
	backend_metal \
	inkling2_metal

ENGINE_METAL_MODALITY_NAMES := \
	calibrate_probe_metal \
	vision_metal \
	whisper_metal \
	tts_metal \
	snac_decoder_metal \
	kokoro_metal \
	audio_vlm_metal \
	parakeet_metal

ENGINE_HIP_RUNTIME_OBJ := $(ENGINE_OBJ_DIR)/hip_runtime.o $(ENGINE_OBJ_DIR)/hip_graph_cache.o
ASAN_HIP_RUNTIME_OBJ := $(ASAN_OBJ_DIR)/engine_hip_runtime.o $(ASAN_OBJ_DIR)/engine_hip_graph_cache.o
ENGINE_METAL_RUNTIME_OBJS := $(ENGINE_OBJ_DIR)/metal_runtime.o $(ENGINE_OBJ_DIR)/metal_residency.o
ASAN_METAL_RUNTIME_OBJS := $(ASAN_OBJ_DIR)/engine_mm_metal_runtime.o $(ASAN_OBJ_DIR)/engine_mm_metal_residency.o

# Release engine object lists
ENGINE_STORE_OBJS := $(addprefix $(ENGINE_OBJ_DIR)/,$(addsuffix .o,$(ENGINE_STORE_NAMES)))
ENGINE_VISION_OBJS := \
	$(addprefix $(ENGINE_OBJ_DIR)/,$(addsuffix .o,$(ENGINE_VISION_NONMETAL_NAMES))) \
	$(ENGINE_OBJ_DIR)/vision_metal.o
ENGINE_AUDIO_VLM_CPU_OBJS := $(addprefix $(ENGINE_OBJ_DIR)/,$(addsuffix .o,$(ENGINE_AUDIO_VLM_CPU_NAMES)))
ENGINE_AUDIO_VLM_OBJS := \
	$(ENGINE_AUDIO_VLM_CPU_OBJS) \
	$(ENGINE_OBJ_DIR)/audio_vlm_hip.o \
	$(ENGINE_OBJ_DIR)/audio_vlm_metal.o
ENGINE_WHISPER_CPU_OBJS := $(addprefix $(ENGINE_OBJ_DIR)/,$(addsuffix .o,$(ENGINE_WHISPER_CPU_NAMES)))
ENGINE_WHISPER_OBJS := \
	$(ENGINE_WHISPER_CPU_OBJS) \
	$(ENGINE_OBJ_DIR)/audio_decode.o \
	$(ENGINE_OBJ_DIR)/whisper_hip.o \
	$(ENGINE_OBJ_DIR)/whisper_metal.o
ENGINE_PARAKEET_CPU_OBJS := $(addprefix $(ENGINE_OBJ_DIR)/,$(addsuffix .o,$(ENGINE_PARAKEET_CPU_NAMES)))
ENGINE_PARAKEET_OBJS := \
	$(ENGINE_PARAKEET_CPU_OBJS) \
	$(ENGINE_OBJ_DIR)/parakeet_metal.o
ENGINE_TTS_CPU_OBJS := $(addprefix $(ENGINE_OBJ_DIR)/,$(addsuffix .o,$(ENGINE_TTS_CPU_NAMES)))
ENGINE_TTS_OBJS := \
	$(ENGINE_TTS_CPU_OBJS) \
	$(ENGINE_OBJ_DIR)/audio_encode.o \
	$(addprefix $(ENGINE_OBJ_DIR)/,$(addsuffix .o,$(ENGINE_TTS_HIP_NAMES))) \
	$(addprefix $(ENGINE_OBJ_DIR)/,$(addsuffix .o,$(ENGINE_TTS_METAL_NAMES)))
ENGINE_CORE_OBJS := \
	$(ENGINE_STORE_OBJS) \
	$(addprefix $(ENGINE_OBJ_DIR)/,$(addsuffix .o,$(ENGINE_CPU_EXTRA_NAMES))) \
	$(addprefix $(ENGINE_OBJ_DIR)/,$(addsuffix .o,$(ENGINE_METAL_CORE_NAMES))) \
	$(addprefix $(ENGINE_OBJ_DIR)/,$(addsuffix .o,$(ENGINE_FULL_EXTRA_NAMES))) \
	$(ENGINE_OBJ_DIR)/calibrate_probe_metal.o \
	$(ENGINE_VISION_OBJS) \
	$(ENGINE_AUDIO_VLM_OBJS) \
	$(ENGINE_WHISPER_OBJS) \
	$(ENGINE_PARAKEET_OBJS) \
	$(ENGINE_OBJ_DIR)/parakeet_hip.o \
	$(ENGINE_TTS_OBJS)
ENGINE_SERVER_OBJS := $(addprefix $(ENGINE_OBJ_DIR)/,$(addsuffix .o,$(ENGINE_SERVER_NAMES)))
ENGINE_DEPS := $(ENGINE_CORE_OBJS:.o=.d) $(ENGINE_SERVER_OBJS:.o=.d) $(ENGINE_OBJ_DIR)/main.d $(ENGINE_OBJ_DIR)/serve_main.d

# ASan engine object lists (derived from the same canonical source lists)
ASAN_ENGINE_STORE_OBJS := $(addprefix $(ASAN_OBJ_DIR)/engine_,$(addsuffix .o,$(ENGINE_STORE_NAMES)))
ASAN_ENGINE_CPU_OBJS := \
	$(ASAN_ENGINE_STORE_OBJS) \
	$(addprefix $(ASAN_OBJ_DIR)/engine_,$(addsuffix .o,$(ENGINE_CPU_EXTRA_NAMES)))
ASAN_VISION_OBJS := $(addprefix $(ASAN_OBJ_DIR)/engine_,$(addsuffix .o,$(ENGINE_VISION_NONMETAL_NAMES)))
ASAN_ENGINE_AUDIO_VLM_CPU_OBJS := $(addprefix $(ASAN_OBJ_DIR)/engine_,$(addsuffix .o,$(ENGINE_AUDIO_VLM_CPU_NAMES)))
ASAN_AUDIO_VLM_OBJS := \
	$(ASAN_ENGINE_AUDIO_VLM_CPU_OBJS) \
	$(ASAN_OBJ_DIR)/engine_audio_vlm_hip.o
ASAN_ENGINE_WHISPER_CPU_OBJS := $(addprefix $(ASAN_OBJ_DIR)/engine_,$(addsuffix .o,$(ENGINE_WHISPER_CPU_NAMES)))
ASAN_WHISPER_OBJS := \
	$(ASAN_ENGINE_WHISPER_CPU_OBJS) \
	$(ASAN_OBJ_DIR)/engine_audio_decode.o \
	$(ASAN_OBJ_DIR)/engine_whisper_hip.o
ASAN_PARAKEET_OBJS := $(addprefix $(ASAN_OBJ_DIR)/engine_,$(addsuffix .o,$(ENGINE_PARAKEET_CPU_NAMES)))
ASAN_ENGINE_PARAKEET_CPU_OBJS := $(ASAN_PARAKEET_OBJS)
ASAN_ENGINE_TTS_CPU_OBJS := $(addprefix $(ASAN_OBJ_DIR)/engine_,$(addsuffix .o,$(ENGINE_TTS_CPU_NAMES)))
ASAN_TTS_OBJS := \
	$(ASAN_ENGINE_TTS_CPU_OBJS) \
	$(ASAN_OBJ_DIR)/engine_audio_encode.o \
	$(addprefix $(ASAN_OBJ_DIR)/engine_,$(addsuffix .o,$(ENGINE_TTS_HIP_NAMES)))
ASAN_ENGINE_FULL_OBJS := \
	$(ASAN_ENGINE_CPU_OBJS) \
	$(ASAN_VISION_OBJS) \
	$(ASAN_AUDIO_VLM_OBJS) \
	$(ASAN_WHISPER_OBJS) \
	$(ASAN_PARAKEET_OBJS) \
	$(ASAN_OBJ_DIR)/engine_parakeet_hip.o \
	$(ASAN_TTS_OBJS) \
	$(addprefix $(ASAN_OBJ_DIR)/engine_,$(addsuffix .o,$(ENGINE_FULL_EXTRA_NAMES)))
ASAN_ENGINE_SERVER_OBJS := $(addprefix $(ASAN_OBJ_DIR)/engine_,$(addsuffix .o,$(ENGINE_SERVER_NAMES)))
ASAN_METAL_CORE_OBJS := $(addprefix $(ASAN_OBJ_DIR)/engine_mm_,$(addsuffix .o,$(ENGINE_METAL_CORE_NAMES)))
ASAN_METAL_OBJS := \
	$(ASAN_METAL_CORE_OBJS) \
	$(addprefix $(ASAN_OBJ_DIR)/engine_mm_,$(addsuffix .o,$(ENGINE_METAL_MODALITY_NAMES)))
ASAN_REL_METAL_OBJS := \
	$(addprefix $(ENGINE_OBJ_DIR)/,$(addsuffix .o,$(ENGINE_METAL_CORE_NAMES))) \
	$(addprefix $(ENGINE_OBJ_DIR)/,$(addsuffix .o,$(ENGINE_METAL_MODALITY_NAMES)))
