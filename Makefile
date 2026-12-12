CC ?= clang
CXX ?= clang++
MACOS_MIN_VERSION ?= 15.0
MACOS_MIN_FLAG := -mmacosx-version-min=$(MACOS_MIN_VERSION)
MACOSX_DEPLOYMENT_TARGET ?= $(MACOS_MIN_VERSION)
export MACOSX_DEPLOYMENT_TARGET

# External macrdna SDK discovery (MACRDNA_HOME -> pkg-config -> macrdna sdk prefix -> standard prefixes)
MACRDNA_PREFIX ?= $(shell \
	h="$${MACRDNA_HOME%/}"; \
	if [ -n "$$h" ] && [ -f "$$h/include/macrdna/metal.h" ] && [ -f "$$h/lib/libmacrdna_metal.dylib" ]; then \
		printf '%s' "$$h"; \
	elif p=$$(pkg-config --variable=prefix macrdna-metal 2>/dev/null) && p="$${p%/}" && [ -n "$$p" ] && [ -f "$$p/include/macrdna/metal.h" ] && [ -f "$$p/lib/libmacrdna_metal.dylib" ]; then \
		printf '%s' "$$p"; \
	elif p=$$(macrdna sdk prefix 2>/dev/null) && p="$${p%/}" && [ -n "$$p" ] && [ -f "$$p/include/macrdna/metal.h" ] && [ -f "$$p/lib/libmacrdna_metal.dylib" ]; then \
		printf '%s' "$$p"; \
	else \
		for cand in "$$HOME/.local/macrdna" /opt/macrdna /opt/homebrew/opt/macrdna/libexec /usr/local/opt/macrdna/libexec; do \
			if [ -f "$$cand/include/macrdna/metal.h" ] && [ -f "$$cand/lib/libmacrdna_metal.dylib" ]; then \
				printf '%s' "$$cand"; \
				break; \
			fi; \
		done; \
	fi)
MACRDNA_INC_DIR       := $(MACRDNA_PREFIX)/include
MACRDNA_LIB_DIR       := $(MACRDNA_PREFIX)/lib
MACRDNA_METAL_LIB     := $(MACRDNA_LIB_DIR)/libmacrdna_metal.dylib
MACRDNA_METAL_CFLAGS  := -I$(MACRDNA_INC_DIR)
MACRDNA_METAL_LDFLAGS := -L$(MACRDNA_LIB_DIR) -lmacrdna_metal -Wl,-rpath,$(MACRDNA_LIB_DIR)
MACRDNA_HIPCC         := $(MACRDNA_PREFIX)/bin/macrdna-hipcc

# Optional external macnv SDK discovery (MACNV_HOME -> pkg-config -> macnv sdk prefix -> standard prefixes)
MACNV_PREFIX ?= $(shell \
	h="$${MACNV_HOME%/}"; \
	if [ -n "$$h" ] && [ -f "$$h/lib/libcuda.dylib" ]; then \
		printf '%s' "$$h"; \
	elif p=$$(pkg-config --variable=prefix macnv-cuda 2>/dev/null) && p="$${p%/}" && [ -n "$$p" ] && [ -f "$$p/lib/libcuda.dylib" ]; then \
		printf '%s' "$$p"; \
	elif p=$$(macnv sdk prefix 2>/dev/null) && p="$${p%/}" && [ -n "$$p" ] && [ -f "$$p/lib/libcuda.dylib" ]; then \
		printf '%s' "$$p"; \
	else \
		for cand in "$$HOME/.local/macnv" /opt/macnv /opt/homebrew/opt/macnv/libexec /usr/local/opt/macnv/libexec; do \
			if [ -f "$$cand/lib/libcuda.dylib" ]; then \
				printf '%s' "$$cand"; \
				break; \
			fi; \
		done; \
	fi)
MACNV_NVCC := $(MACNV_PREFIX)/bin/macnv-nvcc
MACNV_STAT := $(MACNV_PREFIX)/bin/macnv-stat

CINDER_MOD_CFLAGS := $(MACOS_MIN_FLAG) -std=gnu11 -Wall -Wextra -Werror -O2 -g -Isrc

# cinder-infer (Stage 2b.1 dual-GPU GGUF inference engine)
ENGINE_OBJ_DIR := build/engine/obj
ENGINE_METAL_EMBED := build/engine/metal_ops_embedded.inc
ENGINE_METALLIB := build/engine/metal_ops.metallib
ENGINE_METAL4_METALLIB := build/engine/metal4_ops.metallib
ENGINE_METAL_KERNEL_SRCS := \
	engine/kernels/metal_params.h \
	engine/kernels/metal_common.metal \
	engine/kernels/metal_mma.metal \
	engine/kernels/quant_ggml.metal \
	engine/kernels/quant_mlx.metal \
	engine/kernels/quant_fp8.metal \
	engine/kernels/quant_exl3.metal \
	engine/kernels/quant_fp4.metal \
	engine/kernels/quant_fitq.metal \
	engine/kernels/inkling2_ops.metal \
	engine/kernels/metal_flash_attn.metal \
	engine/kernels/metal_deltanet_chunk.metal \
	engine/kernels/mla_ops.metal \
	engine/kernels/glm5_ops.metal \
	engine/kernels/metal_ops.metal
# Companion Metal 4 (-std=metal4.0) library: MetalPerformancePrimitives matmul2d kernels.
# metal4_quant_<fmt>.metal re-use their own quant_<fmt>.metal tile loaders, so those are
# tracked as dependencies too.
ENGINE_METAL4_KERNEL_SRCS := \
	engine/kernels/metal_params.h \
	engine/kernels/metal_common.metal \
	engine/kernels/quant_ggml.metal \
	engine/kernels/quant_mlx.metal \
	engine/kernels/quant_fp8.metal \
	engine/kernels/quant_exl3.metal \
	engine/kernels/quant_fp4.metal \
	engine/kernels/quant_fitq.metal \
	engine/kernels/metal4_mpp.metal \
	engine/kernels/metal4_quant_ggml.metal \
	engine/kernels/metal4_quant_mlx.metal \
	engine/kernels/metal4_quant_fp8.metal \
	engine/kernels/metal4_quant_exl3.metal \
	engine/kernels/metal4_quant_fp4.metal \
	engine/kernels/metal4_quant_fitq.metal \
	engine/kernels/metal4_ops.metal
ENGINE_HIP_KERNEL_SRCS := \
	engine/kernels/hip_common.hip \
	engine/kernels/hip_wmma.hip \
	engine/kernels/hip_flash_attn.hip \
	engine/kernels/mla_ops.hip \
	engine/kernels/glm5_ops.hip \
	engine/kernels/hip_deltanet_chunk.hip \
	engine/kernels/quant_ggml.hip \
	engine/kernels/quant_mlx.hip \
	engine/kernels/quant_fp8.hip \
	engine/kernels/quant_fp4.hip \
	engine/kernels/quant_exl3.hip \
	engine/kernels/quant_fitq.hip \
	engine/kernels/inkling2_ops.hip \
	engine/kernels/r9700_ops.hip
ENGINE_CXXFLAGS := $(MACOS_MIN_FLAG) -std=c++20 -O2 -g -Wall -Wextra -Werror -Isrc -Iengine $(MACRDNA_METAL_CFLAGS)
ENGINE_DEPFLAGS := -MMD -MP
ENGINE_OBJCXXFLAGS := -ObjC++ -fno-objc-arc $(ENGINE_CXXFLAGS) -Ibuild/engine
ENGINE_STORE_OBJS := \
	$(ENGINE_OBJ_DIR)/json.o \
	$(ENGINE_OBJ_DIR)/gguf.o \
	$(ENGINE_OBJ_DIR)/ggml_dequant.o \
	$(ENGINE_OBJ_DIR)/quant_format.o \
	$(ENGINE_OBJ_DIR)/quant_exl3.o \
	$(ENGINE_OBJ_DIR)/quant_fp4.o \
	$(ENGINE_OBJ_DIR)/quant_fitq.o \
	$(ENGINE_OBJ_DIR)/hf_config.o \
	$(ENGINE_OBJ_DIR)/fitq_store.o \
	$(ENGINE_OBJ_DIR)/safetensors_hf.o \
	$(ENGINE_OBJ_DIR)/mlx_safetensors.o \
	$(ENGINE_OBJ_DIR)/fp8_safetensors.o \
	$(ENGINE_OBJ_DIR)/fp4_safetensors.o \
	$(ENGINE_OBJ_DIR)/exl3_safetensors.o \
	$(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o \
	$(ENGINE_OBJ_DIR)/model_store.o \
	$(ENGINE_OBJ_DIR)/mla_model.o \
	$(ENGINE_OBJ_DIR)/glm5_model.o \
	$(ENGINE_OBJ_DIR)/dflash2_model.o \
	$(ENGINE_OBJ_DIR)/jinja.o \
	$(ENGINE_OBJ_DIR)/tokenizer.o \
	$(ENGINE_OBJ_DIR)/head_screen.o \
	$(ENGINE_OBJ_DIR)/model_fit.o
ENGINE_CORE_OBJS := \
	$(ENGINE_STORE_OBJS) \
	$(ENGINE_OBJ_DIR)/grammar.o \
	$(ENGINE_OBJ_DIR)/tool_call.o \
	$(ENGINE_OBJ_DIR)/tool_call_grammar.o \
	$(ENGINE_OBJ_DIR)/prefix_disk_store.o \
	$(ENGINE_OBJ_DIR)/prefix_cache.o \
	$(ENGINE_OBJ_DIR)/kv_block_pool.o \
	$(ENGINE_OBJ_DIR)/backend_state_coordinator.o \
	$(ENGINE_OBJ_DIR)/model_weight_manifest.o \
	$(ENGINE_OBJ_DIR)/backend_cpu.o \
	$(ENGINE_OBJ_DIR)/inkling2_model.o \
	$(ENGINE_OBJ_DIR)/inkling2_cpu.o \
	$(ENGINE_OBJ_DIR)/metal_quant_ops.o \
	$(ENGINE_OBJ_DIR)/metal_quant_exl3.o \
	$(ENGINE_OBJ_DIR)/metal_quant_fp4.o \
	$(ENGINE_OBJ_DIR)/metal_quant_fitq.o \
	$(ENGINE_OBJ_DIR)/backend_metal.o \
	$(ENGINE_OBJ_DIR)/inkling2_metal.o \
	$(ENGINE_OBJ_DIR)/hip_quant_ops.o \
	$(ENGINE_OBJ_DIR)/hip_quant_exl3.o \
	$(ENGINE_OBJ_DIR)/hip_quant_fp4.o \
	$(ENGINE_OBJ_DIR)/hip_quant_fitq.o \
	$(ENGINE_OBJ_DIR)/hip_graph_cache.o \
	$(ENGINE_OBJ_DIR)/backend_hip.o \
	$(ENGINE_OBJ_DIR)/inkling2_hip.o \
	$(ENGINE_OBJ_DIR)/sampling.o \
	$(ENGINE_OBJ_DIR)/scope_lens.o \
	$(ENGINE_OBJ_DIR)/draft_hybrid.o \
	$(ENGINE_OBJ_DIR)/scheduler.o \
	$(ENGINE_OBJ_DIR)/scheduler_exec.o
# HTTP server objects: the OpenAI chat/completions/embeddings handlers plus the Anthropic Messages and OpenAI Responses adapters.
ENGINE_SERVER_OBJS := \
	$(ENGINE_OBJ_DIR)/server.o \
	$(ENGINE_OBJ_DIR)/scope_live.o \
	$(ENGINE_OBJ_DIR)/scope_store.o \
	$(ENGINE_OBJ_DIR)/scope_steer.o \
	$(ENGINE_OBJ_DIR)/scope_fit.o \
	$(ENGINE_OBJ_DIR)/scope_jobs.o \
	$(ENGINE_OBJ_DIR)/scope_server.o \
	$(ENGINE_OBJ_DIR)/server_anthropic.o \
	$(ENGINE_OBJ_DIR)/server_responses.o
ENGINE_DEPS := $(ENGINE_CORE_OBJS:.o=.d) $(ENGINE_SERVER_OBJS:.o=.d) $(ENGINE_OBJ_DIR)/main.d $(ENGINE_OBJ_DIR)/serve_main.d

# Unified native C++20 cinder CLI
CINDER_GIT_VERSION := $(shell git describe --tags --always 2>/dev/null | sed 's/^v//')
CINDER_VERSION ?= $(if $(CINDER_GIT_VERSION),$(CINDER_GIT_VERSION),0.1.0-dev)
_CINDER_VER_OK_CHARS := 0 1 2 3 4 5 6 7 8 9 a b c d e f g h i j k l m n o p q r s t u v w x y z A B C D E F G H I J K L M N O P Q R S T U V W X Y Z . _ + -
_CINDER_VER_CHECK := $(CINDER_VERSION)
$(foreach _c,$(_CINDER_VER_OK_CHARS),$(eval _CINDER_VER_CHECK := $(subst $(_c),,$(_CINDER_VER_CHECK))))
ifneq ($(strip $(_CINDER_VER_CHECK)),)
$(error Invalid CINDER_VERSION '$(CINDER_VERSION)': allowed characters are [0-9A-Za-z._+-])
endif
ifneq ($(words $(CINDER_VERSION)),1)
$(error Invalid CINDER_VERSION '$(CINDER_VERSION)': must be a single non-empty token)
endif
CINDER_VERSION_FLAG := -DCINDER_VERSION_STRING=\"$(CINDER_VERSION)\"
CINDER_VERSION_STAMP := build/cli/version.stamp
CLI_OBJ_DIR := build/cli/obj
CLI_CXXFLAGS := $(MACOS_MIN_FLAG) -std=c++20 -O2 -g -Wall -Wextra -Werror -Isrc -Iengine
CLI_CORE_OBJS := \
	$(CLI_OBJ_DIR)/cinder_paths.o \
	$(CLI_OBJ_DIR)/cinder_daemon_check.o \
	$(CLI_OBJ_DIR)/cinder_doctor.o
CLI_ALL_OBJS := \
	$(CLI_CORE_OBJS) \
	$(CLI_OBJ_DIR)/cinder_models.o \
	$(CLI_OBJ_DIR)/cinder_toml.o \
	$(CLI_OBJ_DIR)/cinder_router_config.o \
	$(CLI_OBJ_DIR)/cinder_device_pool.o \
	$(CLI_OBJ_DIR)/cinder_router.o \
	$(CLI_OBJ_DIR)/cinder_chat.o \
	$(CLI_OBJ_DIR)/cinder_service.o \
	$(CLI_OBJ_DIR)/cinder_scope.o \
	$(CLI_OBJ_DIR)/cinder_power.o \
	$(CLI_OBJ_DIR)/cinder_http_client.o \
	$(CLI_OBJ_DIR)/cinder_bench.o \
	$(CLI_OBJ_DIR)/cinder_launch.o
.PHONY: all cli check-hsaco-scratch test-cinder-cli test-cinder-models-chat test-cinder-service-runtime test-cinder-scope-cli test-cinder-http-client test-cinder-bench test-cinder-launch test-cinder-install install dist check-format-seams check-macrdna-sdk test-asan-cpu test-asan engine serve engine-hsaco test-engine-gguf test-engine-mlx test-engine-fp8 test-engine-fp8-metal test-engine-fp4 test-engine-fp4-metal test-engine-compressed-tensors test-engine-exl3 test-engine-exl3-metal test-engine-fitq test-engine-fitq-metal test-engine-head-screen test-engine-inkling2 test-engine-inkling2-metal test-engine-mla test-engine-glm5 test-engine-dflash2 test-engine-mla-metal test-engine-glm5-metal test-engine-mla-hip test-engine-glm5-hip test-engine-moe-grouping test-engine-prefill-math test-engine-draft-hybrid test-engine-kv-pool test-engine-batch test-engine-scope test-engine-scope-metal test-engine-scope-steer-metal test-scope-store test-scope-steer test-scope-jobs test-engine-parity test-engine-hip-mock test-engine-inkling2-hip-mock test-engine-scope-hip-mock test-engine-serve test-engine-grammar exact-gate perf-gate clean test-server-idle-release

all: cli engine serve test-cinder-cli test-cinder-models-chat test-cinder-service-runtime test-cinder-scope-cli test-cinder-http-client test-cinder-bench test-cinder-launch test-engine-gguf test-engine-mlx test-engine-fp8 test-engine-fp8-metal test-engine-fp4 test-engine-fp4-metal test-engine-compressed-tensors test-engine-exl3 test-engine-exl3-metal test-engine-fitq test-engine-fitq-metal test-engine-head-screen test-engine-inkling2 test-engine-inkling2-metal test-engine-mla test-engine-glm5 test-engine-dflash2 test-engine-mla-metal test-engine-glm5-metal test-engine-moe-grouping test-engine-prefill-math test-engine-draft-hybrid test-engine-kv-pool test-engine-batch test-engine-scope test-engine-scope-metal test-engine-scope-steer-metal test-scope-store test-scope-steer test-scope-jobs test-engine-parity test-engine-hip-mock test-engine-inkling2-hip-mock test-engine-scope-hip-mock test-engine-serve test-engine-grammar

cli: build/cinder
test-cinder-cli: build/test_cinder_cli
	./build/test_cinder_cli
test-cinder-models-chat: build/test_cinder_models_chat
	./build/test_cinder_models_chat
test-cinder-service-runtime: build/test_cinder_service_runtime
	./build/test_cinder_service_runtime
test-cinder-http-client: build/test_cinder_http_client
	./build/test_cinder_http_client
test-cinder-bench: build/test_cinder_bench
	./build/test_cinder_bench
test-cinder-launch: build/test_cinder_launch
	./build/test_cinder_launch
test-cinder-install:
	bash tests/test_cinder_install.sh
install:
	bash scripts/install-prefix.sh $(if $(PREFIX),--prefix "$(PREFIX)") $(if $(BIN_DIR),--bin-dir "$(BIN_DIR)") $(if $(NO_HIP),--no-hip) $(if $(NO_DEPS),--no-deps) $(if $(NO_SYMLINK),--no-symlink) $(if $(VERSION),--version "$(VERSION)")
dist:
	bash scripts/install-prefix.sh --dist-dir "$(if $(DIST_DIR),$(DIST_DIR),dist)" $(if $(VERSION),--version "$(VERSION)") $(if $(NO_HIP),--no-hip) $(if $(NO_DEPS),--no-deps) $(if $(STAGE_EXISTING),--stage-existing)
check-format-seams:
	bash scripts/check-format-seams.sh --self-test
ASAN_DIR         := build/asan
ASAN_OBJ_DIR     := $(ASAN_DIR)/obj
ASAN_CXXFLAGS    := $(MACOS_MIN_FLAG) -std=c++20 -Wall -Wextra -Werror -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Isrc -Iengine -MMD -MP $(MACRDNA_METAL_CFLAGS)
ASAN_OBJCXXFLAGS := -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -Ibuild/engine
ASAN_LDFLAGS     := $(MACOS_MIN_FLAG) -fsanitize=address,undefined

ASAN_ENGINE_STORE_OBJS := \
	$(ASAN_OBJ_DIR)/engine_json.o \
	$(ASAN_OBJ_DIR)/engine_gguf.o \
	$(ASAN_OBJ_DIR)/engine_ggml_dequant.o \
	$(ASAN_OBJ_DIR)/engine_quant_format.o \
	$(ASAN_OBJ_DIR)/engine_quant_exl3.o \
	$(ASAN_OBJ_DIR)/engine_quant_fp4.o \
	$(ASAN_OBJ_DIR)/engine_quant_fitq.o \
	$(ASAN_OBJ_DIR)/engine_hf_config.o \
	$(ASAN_OBJ_DIR)/engine_fitq_store.o \
	$(ASAN_OBJ_DIR)/engine_safetensors_hf.o \
	$(ASAN_OBJ_DIR)/engine_mlx_safetensors.o \
	$(ASAN_OBJ_DIR)/engine_fp8_safetensors.o \
	$(ASAN_OBJ_DIR)/engine_fp4_safetensors.o \
	$(ASAN_OBJ_DIR)/engine_exl3_safetensors.o \
	$(ASAN_OBJ_DIR)/engine_compressed_tensors_safetensors.o \
	$(ASAN_OBJ_DIR)/engine_model_store.o \
	$(ASAN_OBJ_DIR)/engine_mla_model.o \
	$(ASAN_OBJ_DIR)/engine_glm5_model.o \
	$(ASAN_OBJ_DIR)/engine_dflash2_model.o \
	$(ASAN_OBJ_DIR)/engine_jinja.o \
	$(ASAN_OBJ_DIR)/engine_tokenizer.o \
	$(ASAN_OBJ_DIR)/engine_head_screen.o \
	$(ASAN_OBJ_DIR)/engine_model_fit.o

ASAN_ENGINE_CPU_OBJS := \
	$(ASAN_ENGINE_STORE_OBJS) \
	$(ASAN_OBJ_DIR)/engine_kv_block_pool.o \
	$(ASAN_OBJ_DIR)/engine_backend_state_coordinator.o \
	$(ASAN_OBJ_DIR)/engine_model_weight_manifest.o \
	$(ASAN_OBJ_DIR)/engine_backend_cpu.o \
	$(ASAN_OBJ_DIR)/engine_inkling2_model.o \
	$(ASAN_OBJ_DIR)/engine_inkling2_cpu.o \
	$(ASAN_OBJ_DIR)/engine_draft_hybrid.o

ASAN_ENGINE_FULL_OBJS := \
	$(ASAN_ENGINE_CPU_OBJS) \
	$(ASAN_OBJ_DIR)/engine_prefix_disk_store.o \
	$(ASAN_OBJ_DIR)/engine_prefix_cache.o \
	$(ASAN_OBJ_DIR)/engine_grammar.o \
	$(ASAN_OBJ_DIR)/engine_tool_call.o \
	$(ASAN_OBJ_DIR)/engine_tool_call_grammar.o \
	$(ASAN_OBJ_DIR)/engine_hip_quant_ops.o \
	$(ASAN_OBJ_DIR)/engine_hip_quant_exl3.o \
	$(ASAN_OBJ_DIR)/engine_hip_quant_fp4.o \
	$(ASAN_OBJ_DIR)/engine_hip_quant_fitq.o \
	$(ASAN_OBJ_DIR)/engine_hip_graph_cache.o \
	$(ASAN_OBJ_DIR)/engine_backend_hip.o \
	$(ASAN_OBJ_DIR)/engine_inkling2_hip.o \
	$(ASAN_OBJ_DIR)/engine_sampling.o \
	$(ASAN_OBJ_DIR)/engine_scope_lens.o \
	$(ASAN_OBJ_DIR)/engine_scheduler.o \
	$(ASAN_OBJ_DIR)/engine_scheduler_exec.o

ASAN_ENGINE_SERVER_OBJS := \
	$(ASAN_OBJ_DIR)/engine_server.o \
	$(ASAN_OBJ_DIR)/engine_scope_live.o \
	$(ASAN_OBJ_DIR)/engine_scope_store.o \
	$(ASAN_OBJ_DIR)/engine_scope_steer.o \
	$(ASAN_OBJ_DIR)/engine_scope_fit.o \
	$(ASAN_OBJ_DIR)/engine_scope_jobs.o \
	$(ASAN_OBJ_DIR)/engine_scope_server.o \
	$(ASAN_OBJ_DIR)/engine_server_anthropic.o \
	$(ASAN_OBJ_DIR)/engine_server_responses.o
ASAN_METAL_OBJS := \
	$(ASAN_OBJ_DIR)/engine_mm_metal_quant_ops.o \
	$(ASAN_OBJ_DIR)/engine_mm_metal_quant_exl3.o \
	$(ASAN_OBJ_DIR)/engine_mm_metal_quant_fp4.o \
	$(ASAN_OBJ_DIR)/engine_mm_metal_quant_fitq.o \
	$(ASAN_OBJ_DIR)/engine_mm_backend_metal.o \
	$(ASAN_OBJ_DIR)/engine_mm_inkling2_metal.o

ASAN_REL_METAL_OBJS := \
	$(ENGINE_OBJ_DIR)/metal_quant_ops.o \
	$(ENGINE_OBJ_DIR)/metal_quant_exl3.o \
	$(ENGINE_OBJ_DIR)/metal_quant_fp4.o \
	$(ENGINE_OBJ_DIR)/metal_quant_fitq.o \
	$(ENGINE_OBJ_DIR)/backend_metal.o \
	$(ENGINE_OBJ_DIR)/inkling2_metal.o

$(ASAN_OBJ_DIR)/engine_%.o: engine/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_mm_%.o: engine/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/cli_cinder_paths.o: src/cli/cinder_paths.cpp $(CINDER_VERSION_STAMP)
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) $(CINDER_VERSION_FLAG) -c $< -o $@

$(ASAN_OBJ_DIR)/cli_%.o: src/cli/%.cpp
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_cpp_%.o: tests/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_mm_%.o: tests/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_cpp_test_engine_mlx.o: tests/test_engine_mlx.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -DCINDER_MLX_TEST_CPU_ONLY=1 -c $< -o $@

$(ASAN_OBJ_DIR)/test_cpp_test_engine_batch.o: tests/test_engine_batch.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -DCINDER_BATCH_TEST_CPU_ONLY=1 -c $< -o $@

$(ASAN_DIR)/test_engine_gguf: $(ASAN_OBJ_DIR)/test_cpp_test_engine_gguf.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_gguf.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_mlx: $(ASAN_OBJ_DIR)/test_cpp_test_engine_mlx.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_mlx.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_fp8: $(ASAN_OBJ_DIR)/test_cpp_test_engine_fp8.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_fp8.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_fp4: $(ASAN_OBJ_DIR)/test_cpp_test_engine_fp4.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_fp4.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_compressed_tensors: $(ASAN_OBJ_DIR)/test_cpp_test_engine_compressed_tensors.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_compressed_tensors.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

# Sanitizer build of the compressed-tensors test, linked next to the release test binaries.
build/test_engine_compressed_tensors_asan: $(ASAN_DIR)/test_engine_compressed_tensors
	ln -sf asan/test_engine_compressed_tensors $@

$(ASAN_DIR)/test_engine_exl3: $(ASAN_OBJ_DIR)/test_cpp_test_engine_exl3.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_exl3.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_fitq: $(ASAN_OBJ_DIR)/test_cpp_test_engine_fitq.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_fitq.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
$(ASAN_DIR)/test_engine_head_screen: $(ASAN_OBJ_DIR)/test_cpp_test_engine_head_screen.o $(ASAN_ENGINE_STORE_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_head_screen.o $(ASAN_ENGINE_STORE_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_mla: $(ASAN_OBJ_DIR)/test_cpp_test_engine_mla.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_mla.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_glm5: $(ASAN_OBJ_DIR)/test_cpp_test_engine_glm5.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_glm5.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_inkling2: $(ASAN_OBJ_DIR)/test_cpp_test_engine_inkling2.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_inkling2.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_moe_grouping: $(ASAN_OBJ_DIR)/test_cpp_test_engine_moe_grouping.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_moe_grouping.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_prefill_math: $(ASAN_OBJ_DIR)/test_cpp_test_engine_prefill_math.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -o $@

$(ASAN_DIR)/test_engine_draft_hybrid: $(ASAN_OBJ_DIR)/test_cpp_test_engine_draft_hybrid.o $(ASAN_OBJ_DIR)/engine_draft_hybrid.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -o $@

$(ASAN_DIR)/test_engine_dflash2: $(ASAN_OBJ_DIR)/test_cpp_test_engine_dflash2.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_dflash2.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_kv_pool: $(ASAN_OBJ_DIR)/test_cpp_test_engine_kv_pool.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_kv_pool.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
$(ASAN_DIR)/test_mock_hip.dylib: tests/mock_hip.c tests/mock_hip.h
	@mkdir -p $(ASAN_DIR)
	$(CC) $(CINDER_MOD_CFLAGS) -fPIC -dynamiclib -fsanitize=address,undefined -fno-omit-frame-pointer tests/mock_hip.c -o $@

$(ASAN_DIR)/test_engine_hip_mock: $(ASAN_OBJ_DIR)/test_cpp_test_engine_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_inkling2_hip_mock: $(ASAN_OBJ_DIR)/test_cpp_test_engine_inkling2_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_inkling2_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_scope_hip_mock: $(ASAN_OBJ_DIR)/test_cpp_test_engine_scope_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_scope_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_mock_cuda.dylib: tests/test_mock_cuda.cpp tests/mock_cuda.h
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) -fPIC -dynamiclib -fsanitize=address,undefined -fno-omit-frame-pointer tests/test_mock_cuda.cpp -o $@

$(ASAN_DIR)/test_engine_cuda_mock: $(ASAN_OBJ_DIR)/test_cpp_test_engine_cuda_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_cuda_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_batch: $(ASAN_OBJ_DIR)/test_cpp_test_engine_batch.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_batch.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_scope: $(ASAN_OBJ_DIR)/test_cpp_test_engine_scope.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_scope.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_scope_store: $(ASAN_OBJ_DIR)/test_cpp_test_scope_store.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_scope_lens.o $(ASAN_OBJ_DIR)/engine_scope_store.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lsqlite3 -framework Accelerate -lpthread -o $@

$(ASAN_DIR)/test_scope_steer: $(ASAN_OBJ_DIR)/test_cpp_test_scope_steer.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_scope_steer.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@

$(ASAN_DIR)/test_scope_jobs: $(ASAN_OBJ_DIR)/test_cpp_test_scope_jobs.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_OBJ_DIR)/engine_scope_fit.o $(ASAN_OBJ_DIR)/engine_scope_jobs.o $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_scope_jobs.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_OBJ_DIR)/engine_scope_fit.o $(ASAN_OBJ_DIR)/engine_scope_jobs.o $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_parity: $(ASAN_OBJ_DIR)/test_cpp_test_engine_parity.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_parity.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_serve: $(ASAN_OBJ_DIR)/test_cpp_test_engine_serve.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_serve.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_server_idle_release: $(ASAN_OBJ_DIR)/test_cpp_test_server_idle_release.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_server_idle_release.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_scope_live: $(ASAN_OBJ_DIR)/test_cpp_test_scope_live.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_scope_lens.o $(ASAN_OBJ_DIR)/engine_scope_live.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -framework Accelerate -lpthread -o $@

$(ASAN_DIR)/cinder-infer: $(ASAN_OBJ_DIR)/engine_main.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/engine_main.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_scope_server: $(ASAN_OBJ_DIR)/test_cpp_test_scope_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(ASAN_DIR)/cinder-infer | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_scope_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_grammar: $(ASAN_OBJ_DIR)/test_cpp_test_engine_grammar.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_grammar.o $(ASAN_OBJ_DIR)/engine_tool_call.o $(ASAN_OBJ_DIR)/engine_tool_call_grammar.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -o $@
$(ASAN_DIR)/test_engine_jinja: $(ASAN_OBJ_DIR)/test_cpp_test_engine_jinja.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -o $@

$(ASAN_DIR)/test_prefix_disk_store: $(ASAN_OBJ_DIR)/test_cpp_test_prefix_disk_store.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_kv_block_pool.o $(ASAN_OBJ_DIR)/engine_backend_state_coordinator.o $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_prefix_cache.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_prefix_disk_store.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_kv_block_pool.o $(ASAN_OBJ_DIR)/engine_backend_state_coordinator.o $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_prefix_cache.o $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_metal_quant: $(ASAN_OBJ_DIR)/test_mm_test_engine_metal_quant.o $(ASAN_OBJ_DIR)/engine_mm_metal_quant_ops.o $(ASAN_OBJ_DIR)/engine_mm_metal_quant_exl3.o $(ASAN_OBJ_DIR)/engine_mm_metal_quant_fp4.o $(ASAN_OBJ_DIR)/engine_mm_metal_quant_fitq.o $(ASAN_OBJ_DIR)/engine_quant_exl3.o $(ASAN_OBJ_DIR)/engine_quant_fp4.o $(ASAN_OBJ_DIR)/engine_quant_fitq.o $(ASAN_OBJ_DIR)/engine_quant_format.o $(ASAN_OBJ_DIR)/engine_ggml_dequant.o | $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -framework Metal -framework Foundation -o $@

$(ASAN_DIR)/test_engine_fp8_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_fp8_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_fp8_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_fp4_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_fp4_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_fp4_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_exl3_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_exl3_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_exl3_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_fitq_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_fitq_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_fitq_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_inkling2_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_inkling2_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_inkling2_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_mla_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_mla_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_mla_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_glm5_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_glm5_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_glm5_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_scope_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_scope_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_OBJ_DIR)/engine_scope_fit.o $(ASAN_OBJ_DIR)/engine_scope_jobs.o $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_scope_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_OBJ_DIR)/engine_scope_fit.o $(ASAN_OBJ_DIR)/engine_scope_jobs.o $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_scope_steer_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_scope_steer_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_scope_steer_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_prefix_cache_metal: $(ASAN_OBJ_DIR)/test_mm_test_prefix_cache_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_prefix_cache.o $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_prefix_cache_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_prefix_cache.o $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
$(ASAN_DIR)/test_cinder_cli: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_cli.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_doctor.o $(ASAN_OBJ_DIR)/engine_json.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_models_chat: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_models_chat.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_chat.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@
$(ASAN_DIR)/test_cinder_scope_cli: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_scope_cli.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_scope.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_scope_lens.o $(ASAN_OBJ_DIR)/engine_scope_store.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -framework Accelerate -lsqlite3 -lpthread -o $@

$(ASAN_DIR)/test_cinder_service_runtime: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_service_runtime.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/engine_json.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_toml: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_device_pool: $(ASAN_OBJ_DIR)/test_cpp_test_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_router: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_model_fit: $(ASAN_OBJ_DIR)/test_cpp_test_model_fit.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_http_client: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_power.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/engine_json.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -framework IOKit -framework CoreFoundation -lpthread -o $@

$(ASAN_DIR)/test_cinder_bench: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_bench.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_power.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_bench.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -framework IOKit -framework CoreFoundation -lpthread -o $@

$(ASAN_DIR)/test_cinder_launch: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_launch.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_launch.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

-include $(wildcard $(ASAN_OBJ_DIR)/*.d)

ASAN_CPU_TEST_BINS := \
	$(ASAN_DIR)/test_engine_gguf \
	$(ASAN_DIR)/test_engine_mlx \
	$(ASAN_DIR)/test_engine_fp8 \
	$(ASAN_DIR)/test_engine_fp4 \
	$(ASAN_DIR)/test_engine_compressed_tensors \
	$(ASAN_DIR)/test_engine_exl3 \
	$(ASAN_DIR)/test_engine_fitq \
	$(ASAN_DIR)/test_engine_head_screen \
	$(ASAN_DIR)/test_engine_mla \
	$(ASAN_DIR)/test_engine_glm5 \
	$(ASAN_DIR)/test_engine_inkling2 \
	$(ASAN_DIR)/test_engine_moe_grouping \
	$(ASAN_DIR)/test_engine_prefill_math \
	$(ASAN_DIR)/test_engine_draft_hybrid \
	$(ASAN_DIR)/test_engine_dflash2 \
	$(ASAN_DIR)/test_engine_kv_pool \
	$(ASAN_DIR)/test_prefix_disk_store \
	$(ASAN_DIR)/test_mock_hip.dylib \
	$(ASAN_DIR)/test_engine_hip_mock \
	$(ASAN_DIR)/test_engine_inkling2_hip_mock \
	$(ASAN_DIR)/test_engine_scope_hip_mock \
	$(ASAN_DIR)/test_mock_cuda.dylib \
	$(ASAN_DIR)/test_engine_cuda_mock \
	$(ASAN_DIR)/test_engine_batch \
	$(ASAN_DIR)/test_engine_scope \
	$(ASAN_DIR)/test_scope_store \
	$(ASAN_DIR)/test_scope_steer \
	$(ASAN_DIR)/test_scope_jobs \
	$(ASAN_DIR)/test_engine_parity \
	$(ASAN_DIR)/test_engine_serve \
	$(ASAN_DIR)/test_server_idle_release \
	$(ASAN_DIR)/test_scope_live \
	$(ASAN_DIR)/test_scope_server \
	$(ASAN_DIR)/test_engine_grammar \
	$(ASAN_DIR)/test_engine_jinja \
	$(ASAN_DIR)/test_cinder_cli \
	$(ASAN_DIR)/test_cinder_models_chat \
	$(ASAN_DIR)/test_cinder_service_runtime \
	$(ASAN_DIR)/test_cinder_toml \
	$(ASAN_DIR)/test_device_pool \
	$(ASAN_DIR)/test_cinder_router \
	$(ASAN_DIR)/test_cinder_scope_cli \
	$(ASAN_DIR)/test_model_fit \
	$(ASAN_DIR)/test_cinder_http_client \
	$(ASAN_DIR)/test_cinder_bench \
	$(ASAN_DIR)/test_cinder_launch

ASAN_METAL_TEST_BINS := \
	$(ASAN_DIR)/test_engine_metal_quant \
	$(ASAN_DIR)/test_engine_fp8_metal \
	$(ASAN_DIR)/test_engine_fp4_metal \
	$(ASAN_DIR)/test_engine_exl3_metal \
	$(ASAN_DIR)/test_engine_fitq_metal \
	$(ASAN_DIR)/test_engine_inkling2_metal \
	$(ASAN_DIR)/test_engine_mla_metal \
	$(ASAN_DIR)/test_engine_glm5_metal \
	$(ASAN_DIR)/test_engine_scope_metal \
	$(ASAN_DIR)/test_engine_scope_steer_metal \
	$(ASAN_DIR)/test_prefix_cache_metal

ASAN_TEST_BINS := $(ASAN_CPU_TEST_BINS) $(ASAN_METAL_TEST_BINS)

test-asan-cpu: check-format-seams $(ASAN_TEST_BINS)
	./$(ASAN_DIR)/test_engine_gguf
	./$(ASAN_DIR)/test_engine_mlx
	./$(ASAN_DIR)/test_engine_fp8
	./$(ASAN_DIR)/test_engine_fp4
	./$(ASAN_DIR)/test_engine_compressed_tensors
	./$(ASAN_DIR)/test_engine_exl3
	./$(ASAN_DIR)/test_engine_fitq
	./$(ASAN_DIR)/test_engine_head_screen
	./$(ASAN_DIR)/test_engine_mla
	./$(ASAN_DIR)/test_engine_glm5
	./$(ASAN_DIR)/test_engine_inkling2
	./$(ASAN_DIR)/test_engine_moe_grouping
	./$(ASAN_DIR)/test_engine_prefill_math
	./$(ASAN_DIR)/test_engine_draft_hybrid
	./$(ASAN_DIR)/test_engine_dflash2
	./$(ASAN_DIR)/test_engine_kv_pool --cpu-only
	./$(ASAN_DIR)/test_prefix_disk_store
	./$(ASAN_DIR)/test_engine_hip_mock ./$(ASAN_DIR)/test_mock_hip.dylib
	./$(ASAN_DIR)/test_engine_inkling2_hip_mock ./$(ASAN_DIR)/test_mock_hip.dylib
	./$(ASAN_DIR)/test_engine_scope_hip_mock ./$(ASAN_DIR)/test_mock_hip.dylib
	./$(ASAN_DIR)/test_engine_cuda_mock ./$(ASAN_DIR)/test_mock_cuda.dylib
	./$(ASAN_DIR)/test_engine_batch
	./$(ASAN_DIR)/test_engine_scope
	./$(ASAN_DIR)/test_scope_store
	./$(ASAN_DIR)/test_scope_steer
	./$(ASAN_DIR)/test_scope_jobs
	./$(ASAN_DIR)/test_engine_parity --cpu-only
	./$(ASAN_DIR)/test_engine_serve --cpu-only
	./$(ASAN_DIR)/test_server_idle_release
	./$(ASAN_DIR)/test_scope_live
	./$(ASAN_DIR)/test_scope_server
	./$(ASAN_DIR)/test_engine_grammar
	./$(ASAN_DIR)/test_engine_jinja
	./$(ASAN_DIR)/test_cinder_cli
	./$(ASAN_DIR)/test_cinder_models_chat
	./$(ASAN_DIR)/test_cinder_service_runtime
	./$(ASAN_DIR)/test_cinder_toml
	./$(ASAN_DIR)/test_device_pool
	./$(ASAN_DIR)/test_cinder_router
	./$(ASAN_DIR)/test_cinder_scope_cli
	./$(ASAN_DIR)/test_model_fit
	./$(ASAN_DIR)/test_cinder_http_client
	./$(ASAN_DIR)/test_cinder_bench
	./$(ASAN_DIR)/test_cinder_launch

test-asan: test-asan-cpu
	./$(ASAN_DIR)/test_engine_metal_quant
	./$(ASAN_DIR)/test_engine_fp8_metal
	./$(ASAN_DIR)/test_engine_fp4_metal
	./$(ASAN_DIR)/test_engine_exl3_metal
	./$(ASAN_DIR)/test_engine_fitq_metal
	./$(ASAN_DIR)/test_engine_inkling2_metal
	./$(ASAN_DIR)/test_engine_mla_metal
	./$(ASAN_DIR)/test_engine_glm5_metal
	./$(ASAN_DIR)/test_engine_scope_metal
	./$(ASAN_DIR)/test_engine_scope_steer_metal
	./$(ASAN_DIR)/test_prefix_cache_metal


engine: build/cinder-infer build/cinder-serve $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)

serve: build/cinder-serve $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)

engine-hsaco: build/engine/r9700_ops.hsaco

$(ENGINE_METAL_EMBED): $(ENGINE_METAL_KERNEL_SRCS)
	@mkdir -p build/engine
	python3 -c 'import pathlib, re; \
		root = pathlib.Path("engine/kernels").resolve(); \
		inc = re.compile(r"^[ \t]*#include[ \t]+\"([^\"]+)\"[ \t]*$$", re.M); \
		fail = lambda msg: (_ for _ in ()).throw(RuntimeError(msg)); \
		expand = lambda p, seen=frozenset(): ( \
			(lambda rp: ( \
				fail("include escapes kernels dir: " + str(p)) if not rp.is_relative_to(root) else \
				fail("cyclic include: " + str(rp)) if rp in seen else \
				inc.sub(lambda m: ( \
					fail("absolute include forbidden: " + m.group(1)) if (not m.group(1) or m.group(1).startswith("/")) else \
					expand(rp.parent / m.group(1), seen | {rp}) \
				), rp.read_text()) \
			))(p.resolve()) \
		); \
		src = expand(root / "metal_ops.metal").encode("utf-8") + b"\0"; \
		rows = [",".join(str(b) for b in src[i:i+24]) for i in range(0, len(src), 24)]; \
		pathlib.Path("$@").write_text("static const unsigned char kEmbeddedMetalOpsSource[] = {\n" + ",\n".join(rows) + "\n};\n")'

$(ENGINE_METALLIB): $(ENGINE_METAL_KERNEL_SRCS)
	@mkdir -p build/engine
	@if xcrun -f metal >/dev/null 2>&1 && xcrun -f metallib >/dev/null 2>&1 && printf '' | xcrun metal -std=metal3.1 $(MACOS_MIN_FLAG) -x metal -c - -o /dev/null >/dev/null 2>&1; then \
		xcrun metal -std=metal3.1 $(MACOS_MIN_FLAG) -O2 -Wall -Wextra -Werror -Iengine/kernels -c engine/kernels/metal_ops.metal -o build/engine/metal_ops.air && \
		xcrun metallib build/engine/metal_ops.air -o $@ && \
		rm -f build/engine/metal_ops.air && \
		echo "Built $@ (Metal 4 MSL kernels)"; \
	else \
		echo "Note: xcrun metal toolchain not installed; MetalBackend will use compiled-in MSL source"; \
	fi

$(ENGINE_METAL4_METALLIB): $(ENGINE_METAL4_KERNEL_SRCS)
	@mkdir -p build/engine
	@if xcrun -f metal >/dev/null 2>&1 && xcrun -f metallib >/dev/null 2>&1; then \
		if printf '' | xcrun metal -std=metal4.0 -x metal -c - -o /dev/null >/dev/null 2>&1; then \
			xcrun metal -std=metal4.0 -O2 -Wall -Wextra -Werror -Iengine/kernels -c engine/kernels/metal4_ops.metal -o build/engine/metal4_ops.air && \
			xcrun metallib build/engine/metal4_ops.air -o $@ && \
			rm -f build/engine/metal4_ops.air && \
			echo "Built $@ (Metal 4 MPP matmul2d kernels)"; \
		else \
			echo "Warning: Xcode metal toolchain predates -std=metal4.0; skipping $@ (Metal 4 MPP matmul disabled, Metal 3.1 simdgroup_matrix remains available)"; \
		fi; \
	else \
		echo "Note: xcrun metal toolchain not installed; skipping $@ (Metal 4 MPP matmul disabled)"; \
	fi

check-macrdna-sdk:
	@if [ -z "$(MACRDNA_PREFIX)" ] || [ ! -f "$(MACRDNA_INC_DIR)/macrdna/metal.h" ] || [ ! -f "$(MACRDNA_METAL_LIB)" ]; then \
		echo "error: macrdna SDK not found (checked MACRDNA_HOME, pkg-config, macrdna sdk prefix, ~/.local/macrdna, /opt/macrdna, Homebrew)." >&2; \
		echo "Install with: brew install trozzelle/tap/macrdna  (or set MACRDNA_HOME=/path/to/macrdna)" >&2; \
		exit 1; \
	fi

build/engine/r9700_ops.hsaco: $(ENGINE_HIP_KERNEL_SRCS) | check-macrdna-sdk
	@mkdir -p build/engine
	@if [ ! -x "$(MACRDNA_HIPCC)" ]; then \
		echo "error: macrdna-hipcc not found at $(MACRDNA_HIPCC); install macrdna with HIP support" >&2; \
		exit 1; \
	fi
	"$(MACRDNA_HIPCC)" --genco --offload-arch=gfx1201 -O3 -Wall -Wextra -Werror \
		-Iengine/kernels engine/kernels/r9700_ops.hip -o $@
	@scripts/check-hsaco-scratch.sh $@ || { rm -f $@; exit 1; }
	@echo "Built $@ (R9700 gfx1201 HIP kernels via macrdna-hipcc)"

# Fails if any kernel in the HSACO uses scratch (.private_segment_fixed_size > 0), or if the LLVM tools are missing.
check-hsaco-scratch: build/engine/r9700_ops.hsaco
	scripts/check-hsaco-scratch.sh --require-tools build/engine/r9700_ops.hsaco

test-engine-gguf: build/test_engine_gguf
	./build/test_engine_gguf

test-engine-mlx: build/test_engine_mlx build/test_engine_metal_quant
	./build/test_engine_mlx
	./build/test_engine_metal_quant

test-engine-fp8: build/test_engine_fp8
	./build/test_engine_fp8

test-engine-fp8-metal: build/test_engine_fp8_metal
	./build/test_engine_fp8_metal

test-engine-fp4: build/test_engine_fp4
	./build/test_engine_fp4

test-engine-fp4-metal: build/test_engine_fp4_metal
	./build/test_engine_fp4_metal

test-engine-compressed-tensors: build/test_engine_compressed_tensors
	./build/test_engine_compressed_tensors

test-engine-exl3: build/test_engine_exl3
	./build/test_engine_exl3
test-engine-exl3-metal: build/test_engine_exl3_metal
	./build/test_engine_exl3_metal
test-engine-fitq: build/test_engine_fitq
	./build/test_engine_fitq
test-engine-fitq-metal: build/test_engine_fitq_metal
	./build/test_engine_fitq_metal
test-engine-head-screen: build/test_engine_head_screen
	./build/test_engine_head_screen
test-engine-mla: build/test_engine_mla
	./build/test_engine_mla
test-engine-glm5: build/test_engine_glm5
	./build/test_engine_glm5
test-engine-inkling2: build/test_engine_inkling2
	./build/test_engine_inkling2
test-engine-inkling2-metal: build/test_engine_inkling2_metal
	./build/test_engine_inkling2_metal
test-engine-mla-metal: build/test_engine_mla_metal
	./build/test_engine_mla_metal
test-engine-glm5-metal: build/test_engine_glm5_metal
	./build/test_engine_glm5_metal
test-engine-mla-hip: build/test_engine_mla_hip build/engine/r9700_ops.hsaco
	./build/test_engine_mla_hip
test-engine-glm5-hip: build/test_engine_glm5_hip build/engine/r9700_ops.hsaco
	./build/test_engine_glm5_hip
test-engine-moe-grouping: build/test_engine_moe_grouping
	./build/test_engine_moe_grouping

test-engine-prefill-math: build/test_engine_prefill_math
	./build/test_engine_prefill_math

test-engine-draft-hybrid: build/test_engine_draft_hybrid
	./build/test_engine_draft_hybrid

test-engine-dflash2: build/test_engine_dflash2
	./build/test_engine_dflash2

exact-gate: build/test_engine_kernel_gate $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	./build/test_engine_kernel_gate --backend metal --mode exact --matmul-path all

perf-gate: build/test_engine_kernel_gate $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	./build/test_engine_kernel_gate --backend metal --mode perf --matmul-path all

test-engine-kv-pool: build/test_engine_kv_pool
	./build/test_engine_kv_pool

test-engine-batch: build/test_engine_batch
	./build/test_engine_batch

test-engine-scope: build/test_engine_scope
	./build/test_engine_scope
test-engine-scope-metal: build/test_engine_scope_metal
	./build/test_engine_scope_metal
test-engine-scope-steer-metal: build/test_engine_scope_steer_metal
	./build/test_engine_scope_steer_metal

test-scope-store: build/test_scope_store
	./build/test_scope_store

test-engine-parity: build/test_engine_parity
	./build/test_engine_parity

test-engine-hip-mock: build/test_engine_hip_mock build/test_mock_hip.dylib
	./build/test_engine_hip_mock ./build/test_mock_hip.dylib

test-engine-inkling2-hip-mock: build/test_engine_inkling2_hip_mock build/test_mock_hip.dylib
	./build/test_engine_inkling2_hip_mock ./build/test_mock_hip.dylib

test-engine-scope-hip-mock: build/test_engine_scope_hip_mock build/test_mock_hip.dylib
	./build/test_engine_scope_hip_mock ./build/test_mock_hip.dylib

test-engine-cuda-mock: build/test_engine_cuda_mock build/test_mock_cuda.dylib
	./build/test_engine_cuda_mock ./build/test_mock_cuda.dylib

test-engine-serve: build/test_engine_serve
	./build/test_engine_serve

test-server-idle-release: build/test_server_idle_release
	./build/test_server_idle_release

test-engine-grammar: build/test_engine_grammar
	./build/test_engine_grammar

test-engine-jinja: build/test_engine_jinja
	./build/test_engine_jinja

$(ENGINE_OBJ_DIR)/json.o: engine/json.cpp engine/json.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/gguf.o: engine/gguf.cpp engine/gguf.h engine/model_store.h engine/model_config.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/ggml_dequant.o: engine/ggml_dequant.cpp engine/ggml_dequant.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/quant_format.o: engine/quant_format.cpp engine/quant_format.h engine/quant_exl3.h engine/quant_fp4.h engine/quant_fitq.h engine/ggml_dequant.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@
$(ENGINE_OBJ_DIR)/head_screen.o: engine/head_screen.cpp engine/head_screen.h engine/cpu_parallel.h engine/ggml_dequant.h engine/quant_format.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/quant_exl3.o: engine/quant_exl3.cpp engine/quant_exl3.h engine/quant_format.h engine/ggml_dequant.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/quant_fp4.o: engine/quant_fp4.cpp engine/quant_fp4.h engine/quant_format.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/quant_fitq.o: engine/quant_fitq.cpp engine/quant_fitq.h engine/quant_format.h engine/ggml_dequant.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/hf_config.o: engine/hf_config.cpp engine/hf_config.h engine/json.h engine/model_config.h engine/glm5_model.h engine/mla_model.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/fitq_store.o: engine/fitq_store.cpp engine/fitq_store.h engine/hf_config.h engine/model_store.h engine/model_config.h engine/quant_fitq.h engine/quant_format.h engine/ggml_dequant.h engine/json.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/safetensors_hf.o: engine/safetensors_hf.cpp engine/safetensors_hf.h engine/hf_config.h engine/json.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/mlx_safetensors.o: engine/mlx_safetensors.cpp engine/mlx_safetensors.h engine/safetensors_hf.h engine/model_store.h engine/model_config.h engine/quant_format.h engine/ggml_dequant.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/fp8_safetensors.o: engine/fp8_safetensors.cpp engine/fp8_safetensors.h engine/safetensors_hf.h engine/model_store.h engine/model_config.h engine/quant_format.h engine/ggml_dequant.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/fp4_safetensors.o: engine/fp4_safetensors.cpp engine/fp4_safetensors.h engine/safetensors_hf.h engine/model_store.h engine/model_config.h engine/quant_format.h engine/quant_fp4.h engine/ggml_dequant.h engine/json.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/exl3_safetensors.o: engine/exl3_safetensors.cpp engine/exl3_safetensors.h engine/safetensors_hf.h engine/model_store.h engine/model_config.h engine/quant_format.h engine/quant_exl3.h engine/ggml_dequant.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o: engine/compressed_tensors_safetensors.cpp engine/compressed_tensors_safetensors.h engine/safetensors_hf.h engine/model_store.h engine/model_config.h engine/quant_format.h engine/quant_fp4.h engine/ggml_dequant.h engine/json.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/model_store.o: engine/model_store.cpp engine/model_store.h engine/gguf.h engine/fitq_store.h engine/hf_config.h engine/mlx_safetensors.h engine/fp8_safetensors.h engine/fp4_safetensors.h engine/exl3_safetensors.h engine/compressed_tensors_safetensors.h engine/safetensors_hf.h engine/quant_format.h engine/json.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@
$(ENGINE_OBJ_DIR)/jinja.o: engine/jinja.cpp engine/jinja.h engine/json.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@
$(ENGINE_OBJ_DIR)/tokenizer.o: engine/tokenizer.cpp engine/tokenizer.h engine/jinja.h engine/gguf.h engine/json.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@
$(ENGINE_OBJ_DIR)/model_fit.o: engine/model_fit.cpp engine/model_fit.h engine/kv_block_pool.h engine/model_config.h engine/model_store.h engine/quant_format.h engine/mla_model.h engine/json.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/grammar.o: engine/grammar.cpp engine/grammar.h engine/token_constraint.h engine/json.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/tool_call.o: engine/tool_call.cpp engine/tool_call_internal.h engine/tool_call.h engine/grammar.h engine/json.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@
$(ENGINE_OBJ_DIR)/tool_call_grammar.o: engine/tool_call_grammar.cpp engine/tool_call_internal.h engine/tool_call.h engine/grammar.h engine/json.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/prefix_disk_store.o: engine/prefix_disk_store.cpp engine/prefix_disk_store.h engine/backend.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/prefix_cache.o: engine/prefix_cache.cpp engine/prefix_cache.h engine/prefix_disk_store.h engine/backend.h engine/scheduler.h engine/scope_types.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@
$(ENGINE_OBJ_DIR)/kv_block_pool.o: engine/kv_block_pool.cpp engine/kv_block_pool.h engine/backend.h engine/ggml_dequant.h engine/quant_format.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/backend_state_coordinator.o: engine/backend_state_coordinator.cpp engine/backend_state_coordinator.h engine/kv_block_pool.h engine/backend.h engine/model_config.h engine/ggml_dequant.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/model_weight_manifest.o: engine/model_weight_manifest.cpp engine/model_weight_manifest.h engine/model_store.h engine/model_config.h engine/ggml_dequant.h engine/quant_format.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/backend_cpu.o: engine/backend_cpu.cpp engine/backend.h engine/kv_block_pool.h engine/backend_state_coordinator.h engine/model_weight_manifest.h engine/ggml_dequant.h engine/quant_format.h engine/model_store.h engine/gguf.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/inkling2_model.o: engine/inkling2_model.cpp engine/inkling2_model.h engine/model_store.h engine/model_config.h engine/quant_format.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/mla_model.o: engine/mla_model.cpp engine/mla_model.h engine/json.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/glm5_model.o: engine/glm5_model.cpp engine/glm5_model.h engine/mla_model.h engine/json.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/dflash2_model.o: engine/dflash2_model.cpp engine/dflash2_model.h engine/safetensors_hf.h engine/hf_config.h engine/ggml_dequant.h engine/json.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/inkling2_cpu.o: engine/inkling2_cpu.cpp engine/inkling2_model.h engine/cpu_parallel.h engine/backend.h engine/kv_block_pool.h engine/ggml_dequant.h engine/quant_format.h engine/model_store.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/metal_quant_ops.o: engine/metal_quant_ops.mm engine/metal_quant_ops.h engine/metal_quant_exl3.h engine/metal_quant_fp4.h engine/metal_quant_fitq.h engine/model_config.h engine/kernels/metal_params.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/metal_quant_exl3.o: engine/metal_quant_exl3.mm engine/metal_quant_exl3.h engine/metal_quant_ops.h engine/quant_exl3.h engine/model_config.h engine/kernels/metal_params.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/metal_quant_fp4.o: engine/metal_quant_fp4.mm engine/metal_quant_fp4.h engine/metal_quant_ops.h engine/quant_fp4.h engine/model_config.h engine/kernels/metal_params.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/metal_quant_fitq.o: engine/metal_quant_fitq.mm engine/metal_quant_fitq.h engine/metal_quant_ops.h engine/quant_fitq.h engine/model_config.h engine/kernels/metal_params.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/backend_metal.o: engine/backend_metal.mm engine/artifact_paths.h engine/backend.h engine/kv_block_pool.h engine/backend_state_coordinator.h engine/model_weight_manifest.h engine/metal_quant_ops.h engine/quant_format.h engine/ggml_dequant.h engine/model_store.h engine/gguf.h engine/model_config.h engine/kernels/metal_params.h $(ENGINE_METAL_EMBED)
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/inkling2_metal.o: engine/inkling2_metal.mm engine/artifact_paths.h engine/backend.h engine/inkling2_model.h engine/metal_quant_ops.h engine/quant_format.h engine/model_store.h engine/model_config.h engine/kernels/metal_params.h $(ENGINE_METAL_EMBED)
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/hip_quant_ops.o: engine/hip_quant_ops.cpp engine/hip_quant_ops.h engine/hip_quant_exl3.h engine/hip_quant_fitq.h engine/hip_quant_fp4.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/hip_quant_exl3.o: engine/hip_quant_exl3.cpp engine/hip_quant_exl3.h engine/hip_quant_ops.h engine/quant_exl3.h engine/quant_format.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/hip_quant_fp4.o: engine/hip_quant_fp4.cpp engine/hip_quant_fp4.h engine/hip_quant_ops.h engine/quant_fp4.h engine/quant_format.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/hip_quant_fitq.o: engine/hip_quant_fitq.cpp engine/hip_quant_fitq.h engine/hip_quant_ops.h engine/quant_fitq.h engine/quant_format.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/hip_graph_cache.o: engine/hip_graph_cache.cpp engine/hip_graph_cache.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/backend_hip.o: engine/backend_hip.cpp engine/artifact_paths.h engine/backend.h engine/kv_block_pool.h engine/backend_state_coordinator.h engine/model_weight_manifest.h engine/mla_model.h engine/glm5_model.h engine/head_screen.h engine/ggml_dequant.h engine/quant_format.h engine/hip_graph_cache.h engine/hip_quant_ops.h engine/model_store.h engine/gguf.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/inkling2_hip.o: engine/inkling2_hip.cpp engine/artifact_paths.h engine/inkling2_model.h engine/backend.h engine/kv_block_pool.h engine/hip_graph_cache.h engine/hip_quant_ops.h engine/quant_format.h engine/model_store.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/scope_lens.o: engine/scope_lens.cpp engine/scope_lens.h engine/scope_types.h engine/backend.h engine/json.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/scheduler.o: engine/scheduler.cpp engine/scheduler.h engine/scope_types.h engine/scope_lens.h engine/prefix_cache.h engine/backend.h engine/model_store.h engine/tokenizer.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/draft_hybrid.o: engine/draft_hybrid.cpp engine/draft_hybrid.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/scheduler_exec.o: engine/scheduler_exec.cpp engine/scheduler.h engine/scope_types.h engine/scope_lens.h engine/token_constraint.h engine/prefix_cache.h engine/reasoning_parser.h engine/sampling.h engine/backend.h engine/tokenizer.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/sampling.o: engine/sampling.cpp engine/sampling.h engine/scheduler.h engine/scope_types.h engine/backend.h engine/tokenizer.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/main.o: engine/main.cpp engine/cli_options.h engine/model_alias.h engine/scheduler.h engine/scope_types.h engine/scope_steer.h engine/scope_store.h engine/backend.h engine/model_store.h engine/gguf.h engine/tokenizer.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(ENGINE_OBJ_DIR)/main.o $(ENGINE_OBJ_DIR)/serve_main.o: | check-macrdna-sdk
$(ENGINE_OBJ_DIR)/server.o: engine/server.cpp engine/server.h engine/model_alias.h engine/server_anthropic.h engine/server_responses.h engine/scheduler.h engine/scope_types.h engine/sampling.h engine/json.h engine/reasoning_parser.h engine/tokenizer.h engine/grammar.h engine/tool_call.h engine/token_constraint.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/scope_live.o: engine/scope_live.cpp engine/scope_live.h engine/scope_types.h engine/json.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/scope_store.o: engine/scope_store.cpp engine/scope_store.h engine/scope_lens.h engine/scope_types.h engine/json.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/scope_steer.o: engine/scope_steer.cpp engine/scope_steer.h engine/scope_store.h engine/scope_lens.h engine/scope_types.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/scope_fit.o: engine/scope_fit.cpp engine/scope_fit.h engine/scheduler.h engine/grammar.h engine/json.h engine/scope_lens.h engine/scope_steer.h engine/scope_types.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/scope_jobs.o: engine/scope_jobs.cpp engine/scope_jobs.h engine/scope_fit.h engine/scope_store.h engine/scope_steer.h engine/scheduler.h engine/json.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/scope_server.o: engine/scope_server.cpp engine/scope_server.h engine/scope_live.h engine/scope_steer.h engine/scope_store.h engine/scope_types.h engine/json.h engine/scheduler.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/server_anthropic.o: engine/server_anthropic.cpp engine/server_anthropic.h engine/json.h engine/tool_call.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/server_responses.o: engine/server_responses.cpp engine/server_responses.h engine/json.h engine/tool_call.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/serve_main.o: engine/serve_main.cpp engine/cli_options.h engine/model_alias.h engine/server.h engine/scheduler.h engine/scope_types.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

-include $(ENGINE_DEPS)

build/cinder-infer: $(ENGINE_CORE_OBJS) $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/main.o | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_CORE_OBJS) $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/main.o \
		$(MACRDNA_METAL_LDFLAGS) -Wl,-rpath,@executable_path/../../lib \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"

build/cinder-serve: $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(ENGINE_OBJ_DIR)/serve_main.o | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(ENGINE_OBJ_DIR)/serve_main.o \
		$(MACRDNA_METAL_LDFLAGS) -Wl,-rpath,@executable_path/../../lib \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_gguf: tests/test_engine_gguf.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_gguf.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_mlx: tests/test_engine_mlx.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_mlx.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_fp8: tests/test_engine_fp8.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_fp8.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_fp4: tests/test_engine_fp4.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_fp4.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_compressed_tensors: tests/test_engine_compressed_tensors.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_compressed_tensors.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_exl3: tests/test_engine_exl3.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_exl3.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_fitq: tests/test_engine_fitq.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_fitq.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"
build/test_engine_head_screen: tests/test_engine_head_screen.cpp $(ENGINE_STORE_OBJS) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_head_screen.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"
build/test_engine_mla: tests/test_engine_mla.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_mla.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_glm5: tests/test_engine_glm5.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_glm5.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_metal_quant: tests/test_engine_metal_quant.mm $(ENGINE_OBJ_DIR)/metal_quant_ops.o $(ENGINE_OBJ_DIR)/metal_quant_exl3.o $(ENGINE_OBJ_DIR)/metal_quant_fp4.o $(ENGINE_OBJ_DIR)/metal_quant_fitq.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/quant_fitq.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_metal_quant.mm $(ENGINE_OBJ_DIR)/metal_quant_ops.o $(ENGINE_OBJ_DIR)/metal_quant_exl3.o $(ENGINE_OBJ_DIR)/metal_quant_fp4.o $(ENGINE_OBJ_DIR)/metal_quant_fitq.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/quant_fitq.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/ggml_dequant.o \
		-framework Metal -framework Foundation -o $@
	@echo "Built $@"

build/test_engine_fp8_metal: tests/test_engine_fp8_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_fp8_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_fp4_metal: tests/test_engine_fp4_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_fp4_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_exl3_metal: tests/test_engine_exl3_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_exl3_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_fitq_metal: tests/test_engine_fitq_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_fitq_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_inkling2_metal: tests/test_engine_inkling2_metal.mm tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_inkling2_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_mla_metal: tests/test_engine_mla_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_mla_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_glm5_metal: tests/test_engine_glm5_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_glm5_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_mla_hip: tests/test_engine_mla_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) -DCINDER_LIVE_HIP_TEST=1 tests/test_engine_mla_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_glm5_hip: tests/test_engine_glm5_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) -DCINDER_LIVE_HIP_TEST=1 tests/test_engine_glm5_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_kernel_gate: tests/test_engine_kernel_gate.mm engine/moe_grouping.h engine/backend.h engine/metal_quant_ops.h engine/hip_quant_ops.h engine/kernels/metal_params.h engine/quant_format.h engine/quant_exl3.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_kernel_gate.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_moe_grouping: tests/test_engine_moe_grouping.cpp engine/moe_grouping.h engine/backend.h engine/cli_options.h engine/scheduler.h engine/scope_types.h $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_moe_grouping.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_prefill_math: tests/test_engine_prefill_math.cpp engine/prefill_kernels.h engine/kv_block_pool.h
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_prefill_math.cpp -o $@
	@echo "Built $@"

build/test_engine_draft_hybrid: tests/test_engine_draft_hybrid.cpp engine/draft_hybrid.h $(ENGINE_OBJ_DIR)/draft_hybrid.o
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_draft_hybrid.cpp $(ENGINE_OBJ_DIR)/draft_hybrid.o -o $@
	@echo "Built $@"

build/test_engine_dflash2: tests/test_engine_dflash2.cpp tests/mini_gguf.h engine/dflash2_model.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_dflash2.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_kv_pool: tests/test_engine_kv_pool.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_kv_pool.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_batch: tests/test_engine_batch.cpp tests/mini_gguf.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_batch.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_scope: tests/test_engine_scope.cpp tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_scope.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_scope_metal: tests/test_engine_scope_metal.mm tests/inkling2_synth.h $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/scope_fit.o $(ENGINE_OBJ_DIR)/scope_jobs.o $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_scope_metal.mm $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/scope_fit.o $(ENGINE_OBJ_DIR)/scope_jobs.o $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_scope_steer_metal: tests/test_engine_scope_steer_metal.mm tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_scope_steer_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_scope_store: tests/test_scope_store.cpp $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_scope_store.cpp $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
build/test_scope_steer: tests/test_scope_steer.cpp tests/inkling2_synth.h $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_scope_steer.cpp $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
test-scope-steer: build/test_scope_steer
	./build/test_scope_steer
build/test_scope_jobs: tests/test_scope_jobs.cpp tests/inkling2_synth.h $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/scope_fit.o $(ENGINE_OBJ_DIR)/scope_jobs.o $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_scope_jobs.cpp $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/scope_fit.o $(ENGINE_OBJ_DIR)/scope_jobs.o $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
test-scope-jobs: build/test_scope_jobs
	./build/test_scope_jobs
build/test_engine_inkling2: tests/test_engine_inkling2.cpp tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_inkling2.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_parity: tests/test_engine_parity.cpp $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_parity.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_serve: tests/test_engine_serve.cpp tests/inkling2_synth.h engine/model_alias.h $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_serve.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
build/test_server_idle_release: tests/test_server_idle_release.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_server_idle_release.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
build/test_scope_live: tests/test_scope_live.cpp $(ENGINE_OBJ_DIR)/scope_live.o $(ENGINE_OBJ_DIR)/scope_lens.o $(ENGINE_STORE_OBJS)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) $^ -framework Accelerate -lpthread -o $@
	@echo "Built $@"

build/test_scope_server: tests/test_scope_server.cpp tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) build/cinder-infer | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_scope_server.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_grammar: tests/test_engine_grammar.cpp tests/test_engine_grammar_golden.inc $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/grammar.o $(ENGINE_OBJ_DIR)/tool_call.o $(ENGINE_OBJ_DIR)/tool_call_grammar.o
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_grammar.cpp $(filter %.o,$^) -o $@
	@echo "Built $@"

build/test_engine_jinja: tests/test_engine_jinja.cpp $(ENGINE_STORE_OBJS)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_jinja.cpp $(filter %.o,$^) -o $@
	@echo "Built $@"

build/test_mock_hip.dylib: tests/mock_hip.c tests/mock_hip.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) -fPIC -dynamiclib tests/mock_hip.c -o $@
	@echo "Built $@"

build/test_engine_hip_mock: tests/test_engine_hip_mock.cpp tests/mock_hip.h tests/mini_gguf.h engine/artifact_paths.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_hip_mock.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_inkling2_hip_mock: tests/test_engine_inkling2_hip_mock.cpp tests/mock_hip.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_inkling2_hip_mock.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_scope_hip_mock: tests/test_engine_scope_hip_mock.cpp tests/mock_hip.h tests/inkling2_synth.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_scope_hip_mock.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

build/test_mock_cuda.dylib: tests/test_mock_cuda.cpp tests/mock_cuda.h
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) -fPIC -dynamiclib tests/test_mock_cuda.cpp -o $@
	@echo "Built $@"

build/test_engine_cuda_mock: tests/test_engine_cuda_mock.cpp tests/mock_cuda.h engine/artifact_paths.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_cuda_mock.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"
.PHONY: FORCE
$(CINDER_VERSION_STAMP): FORCE
	@mkdir -p $(dir $@)
	@if ! printf '%s\n' '$(CINDER_VERSION)' | cmp -s - $@ 2>/dev/null; then \
		max_m=0; \
		for f in $@ $(CLI_OBJ_DIR)/cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o build/cinder build/test_cinder_cli $(ASAN_DIR)/test_cinder_cli; do \
			if [ -e "$$f" ]; then \
				m=$$(/usr/bin/stat -f %m "$$f" 2>/dev/null || echo 0); \
				[ "$$m" -gt "$$max_m" ] && max_m=$$m; \
			fi; \
		done; \
		n=0; \
		while [ "$$n" -lt 15 ] && [ "$$(date +%s)" -le "$$max_m" ]; do \
			sleep 0.1; \
			n=$$((n + 1)); \
		done; \
		printf '%s\n' '$(CINDER_VERSION)' > $@; \
	fi
$(CLI_OBJ_DIR)/cinder_paths.o: src/cli/cinder_paths.cpp $(CINDER_VERSION_STAMP)
	@mkdir -p $(CLI_OBJ_DIR)
	$(CXX) $(CLI_CXXFLAGS) $(CINDER_VERSION_FLAG) -MMD -MP -c $< -o $@
$(CLI_OBJ_DIR)/%.o: src/cli/%.cpp
	@mkdir -p $(CLI_OBJ_DIR)
	$(CXX) $(CLI_CXXFLAGS) -MMD -MP -c $< -o $@

-include $(wildcard $(CLI_OBJ_DIR)/*.d)
build/cinder: $(CLI_ALL_OBJS) $(CLI_OBJ_DIR)/cinder_main.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/scope_lens.o $(ENGINE_OBJ_DIR)/scope_store.o
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) $(CLI_ALL_OBJS) $(CLI_OBJ_DIR)/cinder_main.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/scope_lens.o $(ENGINE_OBJ_DIR)/scope_store.o -framework Accelerate -framework IOKit -framework CoreFoundation -lsqlite3 -lpthread -o $@
	@echo "Built $@"

build/test_cinder_cli: tests/test_cinder_cli.cpp $(CLI_CORE_OBJS) $(ENGINE_OBJ_DIR)/json.o
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) tests/test_cinder_cli.cpp $(CLI_CORE_OBJS) $(ENGINE_OBJ_DIR)/json.o -lpthread -o $@
	@echo "Built $@"

build/test_cinder_models_chat: tests/test_cinder_models_chat.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_chat.o $(ENGINE_STORE_OBJS)
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) $^ -lpthread -o $@
	@echo "Built $@"

build/test_cinder_scope_cli: tests/test_cinder_scope_cli.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_scope.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/scope_lens.o $(ENGINE_OBJ_DIR)/scope_store.o
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) $^ -framework Accelerate -lsqlite3 -lpthread -o $@
	@echo "Built $@"
test-cinder-scope-cli: build/test_cinder_scope_cli
	./build/test_cinder_scope_cli

build/test_cinder_service_runtime: tests/test_cinder_service_runtime.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_service.o $(ENGINE_OBJ_DIR)/json.o
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) tests/test_cinder_service_runtime.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_service.o $(ENGINE_OBJ_DIR)/json.o -lpthread -o $@
	@echo "Built $@"

build/test_cinder_toml: tests/test_cinder_toml.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(ENGINE_STORE_OBJS)
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) $^ -lpthread -o $@
	@echo "Built $@"

build/test_device_pool: tests/test_device_pool.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o $(ENGINE_STORE_OBJS)
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) $^ -lpthread -o $@
	@echo "Built $@"

build/test_cinder_router: tests/test_cinder_router.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o $(CLI_OBJ_DIR)/cinder_router.o $(CLI_OBJ_DIR)/cinder_service.o $(ENGINE_STORE_OBJS)
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) $^ -lpthread -o $@
	@echo "Built $@"

build/test_model_fit: tests/test_model_fit.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(ENGINE_STORE_OBJS)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) $^ -lpthread -o $@
	@echo "Built $@"
test-model-fit: build/test_model_fit
	./build/test_model_fit

build/test_cinder_http_client: tests/test_cinder_http_client.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_power.o $(CLI_OBJ_DIR)/cinder_http_client.o $(ENGINE_OBJ_DIR)/json.o
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) $^ -framework IOKit -framework CoreFoundation -lpthread -o $@
	@echo "Built $@"

build/test_cinder_bench: tests/test_cinder_bench.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_power.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_bench.o $(ENGINE_STORE_OBJS)
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) $^ -framework IOKit -framework CoreFoundation -lpthread -o $@
	@echo "Built $@"

build/test_cinder_launch: tests/test_cinder_launch.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_launch.o $(ENGINE_STORE_OBJS)
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) $^ -lpthread -o $@
	@echo "Built $@"

clean:
	rm -rf build

# Optional NVIDIA CUDA kernel build rules (via external macnv SDK)
-include mk/engine_cubin.mk
