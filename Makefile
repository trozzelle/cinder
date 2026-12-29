CC ?= clang
CXX ?= clang++
CARGO ?= cargo
MACOS_MIN_VERSION ?= 15.0
MACOS_MIN_FLAG := -mmacosx-version-min=$(MACOS_MIN_VERSION)
MACOS_HEADERPAD_FLAG := -Wl,-headerpad_max_install_names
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

DEBUG_FLAGS ?= -g
ASAN_DEBUG_FLAGS ?= -g
CINDER_MOD_CFLAGS := $(MACOS_MIN_FLAG) -std=gnu11 -Wall -Wextra -Werror -O2 $(DEBUG_FLAGS) -Isrc

# cinder-infer (Stage 2b.1 dual-GPU GGUF inference engine)
ENGINE_OBJ_DIR := build/engine/obj
ENGINE_METAL_EMBED := build/engine/metal_ops_embedded.inc
ENGINE_METALLIB := build/engine/metal_ops.metallib
ENGINE_METAL4_METALLIB := build/engine/metal4_ops.metallib
ENGINE_METAL_KERNEL_SRCS := \
	kernels/shared/metal_params.h \
	kernels/metal/core/metal_common.metal \
	kernels/metal/core/metal_mma.metal \
	kernels/metal/quant/quant_ggml.metal \
	kernels/metal/quant/quant_mlx.metal \
	kernels/metal/quant/quant_fp8.metal \
	kernels/metal/quant/quant_exl3.metal \
	kernels/metal/quant/quant_fp4.metal \
	kernels/metal/quant/quant_fitq.metal \
	kernels/metal/quant/quant_awq_gptq.metal \
	kernels/metal/modalities/inkling2_ops.metal \
	kernels/metal/attn/metal_flash_attn.metal \
	kernels/metal/attn/metal_deltanet_chunk.metal \
	kernels/metal/models/mla_ops.metal \
	kernels/metal/models/glm5_ops.metal \
	kernels/metal/models/encoder_ops.metal \
	kernels/metal/modalities/vision_ops.metal \
	kernels/metal/modalities/whisper_ops.metal \
	kernels/metal/modalities/tts_ops.metal \
	kernels/metal/modalities/tts_extra_ops.metal \
	kernels/metal/modalities/audio_vlm_ops.metal \
	kernels/metal/modalities/parakeet_ops.metal \
	kernels/metal/models/lora_ops.metal \
	kernels/metal/models/head_screen_ops.metal \
	kernels/metal/models/dflash2_ops.metal \
	kernels/metal/models/gemma3n_ops.metal \
	kernels/metal/models/eagle3_ops.metal \
	kernels/metal/models/mamba2_ops.metal \
	kernels/metal/metal_ops.metal
# Companion Metal 4 (-std=metal4.0) library: MetalPerformancePrimitives matmul2d kernels.
# metal4_quant_<fmt>.metal re-use their own quant_<fmt>.metal tile loaders, so those are
# tracked as dependencies too.
ENGINE_METAL4_KERNEL_SRCS := \
	kernels/shared/metal_params.h \
	kernels/metal/core/metal_common.metal \
	kernels/metal/quant/quant_ggml.metal \
	kernels/metal/quant/quant_mlx.metal \
	kernels/metal/quant/quant_fp8.metal \
	kernels/metal/quant/quant_exl3.metal \
	kernels/metal/quant/quant_fp4.metal \
	kernels/metal/quant/quant_fitq.metal \
	kernels/metal/quant/quant_awq_gptq.metal \
	kernels/metal4/core/metal4_mpp.metal \
	kernels/metal4/quant/metal4_quant_ggml.metal \
	kernels/metal4/quant/metal4_quant_mlx.metal \
	kernels/metal4/quant/metal4_quant_fp8.metal \
	kernels/metal4/quant/metal4_quant_exl3.metal \
	kernels/metal4/quant/metal4_quant_fp4.metal \
	kernels/metal4/quant/metal4_quant_fitq.metal \
	kernels/metal4/quant/metal4_quant_awq_gptq.metal \
	kernels/metal4/attn/metal4_flash_attn.metal \
	kernels/metal4/metal4_ops.metal
ENGINE_HIP_KERNEL_SRCS := \
	kernels/hip/core/hip_common.hip \
	kernels/hip/core/hip_wmma.hip \
	kernels/hip/attn/hip_flash_attn.hip \
	kernels/hip/models/mla_ops.hip \
	kernels/hip/models/glm5_ops.hip \
	kernels/hip/attn/hip_deltanet_chunk.hip \
	kernels/hip/quant/quant_ggml.hip \
	kernels/hip/quant/quant_mlx.hip \
	kernels/hip/quant/quant_fp8.hip \
	kernels/hip/quant/quant_fp4.hip \
	kernels/hip/quant/quant_exl3.hip \
	kernels/hip/quant/quant_fitq.hip \
	kernels/hip/quant/quant_awq_gptq.hip \
	kernels/hip/modalities/vision_ops.hip \
	kernels/hip/modalities/whisper_ops.hip \
	kernels/hip/modalities/tts_ops.hip \
	kernels/hip/modalities/tts_extra_ops.hip \
	kernels/hip/modalities/audio_vlm_ops.hip \
	kernels/hip/modalities/parakeet_ops.hip \
	kernels/hip/modalities/inkling2_ops.hip \
	kernels/hip/models/encoder_ops.hip \
	kernels/hip/models/lora_ops.hip \
	kernels/hip/models/eagle3_ops.hip \
	kernels/hip/models/mamba2_ops.hip \
	kernels/hip/models/gemma3n_ops.hip \
	kernels/hip/r9700_ops.hip
ENGINE_CXXFLAGS := $(MACOS_MIN_FLAG) -std=c++20 -O2 $(DEBUG_FLAGS) -Wall -Wextra -Werror -Isrc $(MACRDNA_METAL_CFLAGS)
ENGINE_DEPFLAGS := -MMD -MP
ENGINE_OBJCXXFLAGS := -ObjC++ -fno-objc-arc $(ENGINE_CXXFLAGS) -Ikernels -Ibuild/engine
ASAN_DIR         ?= build/asan
ASAN_OBJ_DIR     := $(ASAN_DIR)/obj
TEST_DEP_DIR     := build/tests/deps
ENGINE_TEST_DEPFLAGS = $(ENGINE_DEPFLAGS) -MF $(TEST_DEP_DIR)/$(@F).d -MT $@

ENGINE_VIDEO_LDFLAGS := -framework AVFoundation -framework CoreMedia -framework CoreVideo
ENGINE_AUDIO_LDFLAGS := $(ENGINE_VIDEO_LDFLAGS) -framework AudioToolbox -framework Foundation
# IOPMAssertion idle-sleep prevention (src/server/keep_awake.cpp, src/cli/cinder_power.cpp): every binary that links either needs these.
MACOS_IOKIT_LDFLAGS := -framework IOKit -framework CoreFoundation
# Every link of ENGINE_SERVER_OBJS (which holds keep_awake.o) takes ENGINE_IMAGE_LDFLAGS, so IOKit rides along with it.
ENGINE_IMAGE_LDFLAGS := -framework ImageIO -framework CoreGraphics $(ENGINE_VIDEO_LDFLAGS) -framework AudioToolbox $(MACOS_IOKIT_LDFLAGS) -lz
ENGINE_VISION_LDFLAGS := $(ENGINE_IMAGE_LDFLAGS) -framework Foundation -framework Metal

include mk/sources.mk

# Unified native C++20 cinder CLI
CINDER_GIT_VERSION := $(shell git describe --tags --always 2>/dev/null | sed -E 's/^v([0-9])/\1/')
_CINDER_DEFAULT_VERSION := $(if $(CINDER_GIT_VERSION),$(CINDER_GIT_VERSION),0.1.0-dev)
_CINDER_DEFAULT_BUILD_ID := $(shell git describe --always --dirty 2>/dev/null || echo nogit)
ifeq ($(origin CINDER_VERSION),undefined)
ifeq ($(origin VERSION),undefined)
CINDER_VERSION := $(_CINDER_DEFAULT_VERSION)
else
CINDER_VERSION := $(VERSION)
endif
endif
ifeq ($(origin CINDER_BUILD_ID),undefined)
CINDER_BUILD_ID := $(_CINDER_DEFAULT_BUILD_ID)
endif
_CINDER_VER_OK_CHARS := 0 1 2 3 4 5 6 7 8 9 a b c d e f g h i j k l m n o p q r s t u v w x y z A B C D E F G H I J K L M N O P Q R S T U V W X Y Z . _ + -
_CINDER_COMMA := ,
# Pure-Make recursive allowlist stripper (no $(eval), no shell invocation).
_cinder_strip_ok = $(if $(2),$(call _cinder_strip_ok,$(subst $(firstword $(2)),,$(1)),$(wordlist 2,$(words $(2)),$(2))),$(1))
define _cinder_validate_token
$(if $(findstring $$,$(value $(1)))$(findstring $(_CINDER_COMMA),$(value $(1))),$(error Invalid $(1): allowed characters are [0-9A-Za-z._+-]))$(if $(filter 1,$(words $($(1)))),,$(error Invalid $(1): must be a single non-empty token))$(if $(subst $(strip $($(1))),,$($(1))),$(error Invalid $(1): whitespace and newlines are not allowed))$(if $(call _cinder_strip_ok,$($(1)),$(_CINDER_VER_OK_CHARS)),$(error Invalid $(1) '$($(1))': allowed characters are [0-9A-Za-z._+-]))
endef
$(strip $(call _cinder_validate_token,CINDER_VERSION))
$(strip $(call _cinder_validate_token,CINDER_BUILD_ID))
CINDER_VERSION_FLAG := -DCINDER_VERSION_STRING=\"$(CINDER_VERSION)\" -DCINDER_BUILD_ID=\"$(CINDER_BUILD_ID)\"
CINDER_VERSION_STAMP := build/cli/version.stamp
CLI_OBJ_DIR := build/cli/obj
CLI_CXXFLAGS := $(MACOS_MIN_FLAG) -std=c++20 -O2 $(DEBUG_FLAGS) -Wall -Wextra -Werror -Isrc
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
	$(CLI_OBJ_DIR)/cinder_router.o $(CLI_OBJ_DIR)/cinder_ollama_store.o \
	$(ENGINE_OBJ_DIR)/keep_awake.o \
	$(CLI_OBJ_DIR)/cinder_chat.o \
	$(CLI_OBJ_DIR)/cinder_transcribe.o \
	$(CLI_OBJ_DIR)/cinder_speak.o \
	$(CLI_OBJ_DIR)/cinder_service.o \
	$(CLI_OBJ_DIR)/cinder_scope.o \
	$(CLI_OBJ_DIR)/cinder_power.o \
	$(CLI_OBJ_DIR)/cinder_http_client.o \
	$(CLI_OBJ_DIR)/cinder_bench.o \
	$(CLI_OBJ_DIR)/cinder_launch.o \
	$(CLI_OBJ_DIR)/cinder_merge.o \
	$(CLI_OBJ_DIR)/cinder_quantize_safetensors.o \
	$(CLI_OBJ_DIR)/cinder_quantize_gguf.o \
	$(CLI_OBJ_DIR)/cinder_quantize.o \
	$(CLI_OBJ_DIR)/cinder_calibrate.o \
	$(CLI_OBJ_DIR)/cinder_mcp_protocol.o \
	$(CLI_OBJ_DIR)/cinder_mcp.o
.PHONY: all cli tui test-tui engine-metallib check-hsaco-scratch test-cinder-cli test-cinder-models-chat test-cinder-service-runtime test-cinder-scope-cli test-cinder-http-client test-cinder-bench test-cinder-launch test-cinder-merge test-cinder-quantize-safetensors test-cinder-quantize-gguf test-cinder-quantize-cli test-cinder-calibrate test-cinder-mcp-protocol test-cinder-mcp test-engine-options-roundtrip test-cinder-install install dist check-format-seams check-runtime-seams check-serving-seams check-architecture check-macrdna-sdk test-asan-cpu test-asan engine serve engine-hsaco test-engine-gguf test-engine-mlx test-engine-fp8 test-engine-fp8-metal test-engine-fp4 test-engine-fp4-metal test-engine-compressed-tensors test-engine-exl3 test-engine-exl3-metal test-engine-fitq test-engine-fitq-metal test-engine-awq-gptq test-scheduler-topology test-engine-awq-gptq-metal test-engine-isq test-engine-quant-encode test-engine-isq-metal test-engine-lora test-engine-lora-metal test-engine-lora-hip test-engine-eagle3-hip test-engine-moe-cache-hip test-engine-lora-serve test-engine-head-screen test-engine-head-screen-metal test-engine-inkling2 test-engine-inkling2-metal test-engine-mla test-engine-glm5 test-spec-drafter test-engine-dflash2 test-engine-dflash2-metal test-engine-eagle3 test-engine-eagle3-metal test-engine-eagle3-e2e test-engine-encoder test-engine-rerank test-engine-swa-rope test-engine-gemma test-engine-phi4 test-engine-gptoss test-engine-llama4 test-engine-gemma4 test-engine-ws1c test-engine-ws1d test-engine-ws1f test-engine-swa-metal test-engine-kv-grow-metal test-engine-moe-cache-metal test-engine-encoder-metal test-engine-gemma-metal test-engine-phi4-metal test-engine-gptoss-metal test-engine-llama4-metal test-engine-gemma4-metal test-engine-ws1d-metal test-engine-ws1c-metal test-engine-ws1f-metal test-engine-mla-metal test-engine-glm5-metal test-engine-mla-hip test-engine-glm5-hip test-engine-swa-hip test-engine-encoder-hip test-engine-moe-grouping test-engine-prefill-math test-engine-draft-hybrid test-engine-calibration test-engine-calibrate-probe test-engine-kv-pool test-engine-batch test-engine-scope test-engine-scope-metal test-engine-scope-steer-metal test-scope-capture test-scope-store test-scope-steer test-scope-jobs test-engine-parity test-engine-hip-mock test-engine-inkling2-hip-mock test-engine-scope-hip-mock test-engine-serve test-engine-ollama test-engine-grammar test-safetensors-hf exact-gate perf-gate clean test-server-idle-release test-engine-audio-server test-engine-parakeet-server

all: cli engine serve test-cinder-cli test-cinder-models-chat test-cinder-service-runtime test-cinder-scope-cli test-cinder-http-client test-cinder-bench test-cinder-launch test-cinder-merge test-cinder-quantize-safetensors test-cinder-quantize-gguf test-cinder-quantize-cli test-cinder-calibrate test-cinder-mcp-protocol test-cinder-mcp test-engine-gguf test-engine-mlx test-engine-fp8 test-engine-fp8-metal test-engine-fp4 test-engine-fp4-metal test-engine-compressed-tensors test-engine-exl3 test-engine-exl3-metal test-engine-fitq test-engine-fitq-metal test-engine-awq-gptq test-engine-awq-gptq-metal test-engine-isq test-engine-quant-encode test-engine-isq-metal test-engine-lora test-engine-lora-metal test-engine-lora-hip test-engine-eagle3-hip test-engine-moe-cache-hip test-engine-lora-serve test-engine-head-screen test-engine-head-screen-metal test-engine-inkling2 test-engine-inkling2-metal test-engine-mla test-engine-glm5 test-spec-drafter test-engine-dflash2 test-engine-dflash2-metal test-engine-eagle3 test-engine-eagle3-metal test-engine-eagle3-e2e test-engine-encoder test-engine-rerank test-engine-swa-rope test-engine-gemma test-engine-phi4 test-engine-gptoss test-engine-llama4 test-engine-gemma4 test-engine-ws1c test-engine-ws1d test-engine-ws1f test-engine-swa-metal test-engine-kv-grow-metal test-engine-moe-cache-metal test-engine-encoder-metal test-engine-gemma-metal test-engine-phi4-metal test-engine-gptoss-metal test-engine-llama4-metal test-engine-gemma4-metal test-engine-ws1d-metal test-engine-ws1c-metal test-engine-ws1f-metal test-engine-mla-metal test-engine-glm5-metal test-engine-moe-grouping test-engine-prefill-math test-engine-draft-hybrid test-engine-calibration test-engine-calibrate-probe test-engine-kv-pool test-engine-batch test-engine-scope test-engine-scope-metal test-engine-scope-steer-metal test-scope-capture test-scope-store test-scope-steer test-scope-jobs test-engine-parity test-engine-hip-mock test-engine-inkling2-hip-mock test-engine-scope-hip-mock test-engine-serve test-engine-ollama test-engine-grammar


cli: build/cinder

TUI_SRCS := $(shell find tui/src -type f -name '*.rs' 2>/dev/null) tui/Cargo.toml tui/Cargo.lock

tui: build/cinder-tui

build/cinder-tui: $(TUI_SRCS)
	@mkdir -p build
	$(CARGO) build --release --locked --manifest-path tui/Cargo.toml
	rm -f $@ && install -m 0755 tui/target/release/cinder-tui $@

test-tui:
	$(CARGO) test --locked --manifest-path tui/Cargo.toml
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
test-cinder-calibrate: build/test_cinder_calibrate
	./build/test_cinder_calibrate
test-cinder-mcp-protocol: build/test_cinder_mcp_protocol
	./build/test_cinder_mcp_protocol
test-cinder-mcp: build/test_cinder_mcp
	./build/test_cinder_mcp
test-cinder-install:
	bash tests/test_cinder_install.sh
install:
	bash scripts/install-prefix.sh $(if $(PREFIX),--prefix "$(PREFIX)") $(if $(BIN_DIR),--bin-dir "$(BIN_DIR)") $(if $(NO_HIP),--no-hip) $(if $(NO_DEPS),--no-deps) $(if $(NO_SYMLINK),--no-symlink) --version "$(CINDER_VERSION)"
dist:
	bash scripts/install-prefix.sh --dist-dir "$(if $(DIST_DIR),$(DIST_DIR),dist)" --version "$(CINDER_VERSION)" $(if $(NO_HIP),--no-hip) $(if $(NO_DEPS),--no-deps) $(if $(STAGE_EXISTING),--stage-existing)
.PHONY: pkg
pkg: dist
	bash scripts/build-pkg.sh \
		--archive "$(if $(DIST_DIR),$(DIST_DIR),dist)/cinder-$(CINDER_VERSION)-macos-arm64.tar.gz" \
		--version "$(CINDER_VERSION)" \
		--output "$(if $(DIST_DIR),$(DIST_DIR),dist)/cinder-$(CINDER_VERSION)-macos-arm64.pkg"
check-format-seams:
	bash scripts/check-format-seams.sh --self-test

check-runtime-seams:
	bash scripts/check-runtime-seams.sh --self-test

check-serving-seams:
	bash scripts/check-serving-seams.sh --self-test

check-architecture:
	python3 tools/check_architecture.py --self-test
ASAN_SAN_FLAGS   ?= -O1 $(ASAN_DEBUG_FLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer
ASAN_SAN_LDFLAGS ?= -fsanitize=address,undefined
ASAN_CXXFLAGS    := $(MACOS_MIN_FLAG) -std=c++20 -Wall -Wextra -Werror $(ASAN_SAN_FLAGS) -Isrc -MMD -MP $(MACRDNA_METAL_CFLAGS)
ASAN_OBJCXXFLAGS := -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -Ikernels -Ibuild/engine
ASAN_LDFLAGS     := $(MACOS_MIN_FLAG) $(ASAN_SAN_LDFLAGS)

# ASan engine object lists are derived in mk/sources.mk.

$(ASAN_OBJ_DIR)/engine_%.o: src/base/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/core/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/quant/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/formats/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/text/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/fit/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/backend/common/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/backend/cpu/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/backend/hip/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/backend/hip/quant/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/modalities/vision/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/modalities/audio/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/modalities/audio/audio_vlm/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/modalities/stt/whisper/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/modalities/stt/parakeet/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/modalities/tts/core/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/modalities/tts/kokoro/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/modalities/tts/orpheus/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/modalities/tts/qwen3/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/modalities/tts/snac/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/modalities/inkling2/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/runtime/scheduler/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/runtime/cache/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/runtime/spec/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/runtime/calibrate/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/runtime/session/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/scope/store/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/scope/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/server/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: src/server/routes/%.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_main.o: apps/cinder-infer/main.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_serve_main.o: apps/cinder-serve/serve_main.cpp | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_server_ollama.o: src/server/routes/server_ollama.cpp $(CINDER_VERSION_STAMP) | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) $(CINDER_VERSION_FLAG) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_mm_%.o: src/backend/metal/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_mm_%.o: src/backend/metal/quant/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_mm_%.o: src/modalities/vision/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_mm_%.o: src/modalities/audio/audio_vlm/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_mm_%.o: src/modalities/stt/whisper/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_mm_%.o: src/modalities/stt/parakeet/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_mm_%.o: src/modalities/tts/core/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_mm_%.o: src/modalities/tts/kokoro/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_mm_%.o: src/modalities/tts/snac/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_mm_%.o: src/modalities/inkling2/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_mm_%.o: src/runtime/calibrate/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_vision_image.o: src/modalities/vision/vision_image.mm src/modalities/vision/vision_image.h | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_vision_video.o: src/modalities/vision/vision_video.mm src/modalities/vision/vision_video.h src/modalities/vision/vision_image.h | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_audio_decode.o: src/modalities/audio/audio_decode.mm src/modalities/audio/audio_decode.h src/core/audio_config.h | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_mm_test_engine_audio_decode.o: tests/test_engine_audio_decode.mm src/modalities/audio/audio_decode.h src/core/audio_config.h | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_audio_encode.o: src/modalities/audio/audio_encode.mm src/modalities/audio/audio_encode.h src/base/audio_encode_pcm.h | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_mm_test_engine_audio_encode.o: tests/test_engine_audio_encode.mm src/modalities/audio/audio_encode.h src/base/audio_encode_pcm.h src/modalities/audio/audio_decode.h src/core/audio_config.h | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_mm_test_engine_video_decode.o: tests/test_engine_video_decode.mm src/modalities/vision/vision_video.h src/modalities/vision/vision_image.h | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_mm_test_engine_video_server.o: tests/test_engine_video_server.mm src/server/server.h src/modalities/vision/vision_video.h src/cli/cinder_chat.h src/cli/cinder_router_config.h src/cli/cinder_device_pool.h src/cli/cinder_router.h | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_mm_test_engine_audio_server.o: tests/test_engine_audio_server.mm src/server/server.h src/modalities/audio/audio_decode.h src/base/http_multipart.h src/fit/model_fit.h src/cli/cinder_transcribe.h src/cli/cinder_router_config.h src/cli/cinder_device_pool.h src/cli/cinder_router.h | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_mm_test_engine_parakeet_server.o: tests/test_engine_parakeet_server.mm src/server/server.h src/modalities/audio/audio_decode.h src/base/http_multipart.h src/fit/model_fit.h src/core/parakeet_config.h src/cli/cinder_transcribe.h src/cli/cinder_router_config.h src/cli/cinder_device_pool.h src/cli/cinder_router.h | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_mm_test_engine_tts_server.o: tests/test_engine_tts_server.mm src/server/server.h src/modalities/audio/audio_decode.h src/modalities/audio/audio_encode.h src/base/audio_encode_pcm.h src/core/tts_config.h src/fit/model_fit.h src/cli/cinder_speak.h src/cli/cinder_router_config.h src/cli/cinder_device_pool.h src/cli/cinder_router.h | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_mm_test_engine_tts_extra_server.o: tests/test_engine_tts_extra_server.mm src/server/server.h src/modalities/audio/audio_decode.h src/modalities/audio/audio_encode.h src/base/audio_encode_pcm.h src/core/tts_config.h src/core/orpheus_config.h src/core/kokoro_config.h src/fit/model_fit.h src/fit/cli_options.h src/runtime/scheduler/scheduler.h src/cli/cinder_speak.h | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_mm_test_engine_audio_vlm_server.o: tests/test_engine_audio_vlm_server.mm src/server/server.h src/core/audio_vlm_config.h src/modalities/audio/audio_vlm/audio_vlm_backend.h src/modalities/audio/audio_decode.h src/base/audio_encode_pcm.h | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_mm_test_engine_tts_cloning_server.o: tests/test_engine_tts_cloning_server.mm src/server/server.h src/base/audio_encode_pcm.h src/core/tts_config.h src/fit/model_fit.h src/cli/cinder_speak.h | check-macrdna-sdk
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -c $< -o $@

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

$(ASAN_DIR)/test_gpu_watchdog: $(ASAN_OBJ_DIR)/test_cpp_test_gpu_watchdog.o $(ASAN_OBJ_DIR)/engine_gpu_watchdog.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_gpu_watchdog.o $(ASAN_OBJ_DIR)/engine_gpu_watchdog.o -lpthread -o $@

$(ASAN_DIR)/test_engine_mlx: $(ASAN_OBJ_DIR)/test_cpp_test_engine_mlx.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_mlx.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_fp8: $(ASAN_OBJ_DIR)/test_cpp_test_engine_fp8.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_fp8.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_fp4: $(ASAN_OBJ_DIR)/test_cpp_test_engine_fp4.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_fp4.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_awq_gptq: $(ASAN_OBJ_DIR)/test_cpp_test_engine_awq_gptq.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_awq_gptq.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_isq: $(ASAN_OBJ_DIR)/test_cpp_test_engine_isq.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_isq.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_quant_encode: $(ASAN_OBJ_DIR)/test_cpp_test_engine_quant_encode.o $(ASAN_ENGINE_STORE_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_quant_encode.o $(ASAN_ENGINE_STORE_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_lora: $(ASAN_OBJ_DIR)/test_cpp_test_engine_lora.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_lora.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_cinder_merge: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_merge.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_merge.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_cinder_merge.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_merge.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_cinder_quantize_safetensors: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_quantize_safetensors.o $(ASAN_OBJ_DIR)/cli_cinder_quantize_safetensors.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_cinder_quantize_safetensors.o $(ASAN_OBJ_DIR)/cli_cinder_quantize_safetensors.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_cinder_quantize_gguf: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_quantize_gguf.o $(ASAN_OBJ_DIR)/cli_cinder_quantize_gguf.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_cinder_quantize_gguf.o $(ASAN_OBJ_DIR)/cli_cinder_quantize_gguf.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_cinder_quantize_cli: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_quantize_cli.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_quantize_safetensors.o $(ASAN_OBJ_DIR)/cli_cinder_quantize_gguf.o $(ASAN_OBJ_DIR)/cli_cinder_quantize.o $(ASAN_ENGINE_STORE_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_cinder_quantize_cli.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_quantize_safetensors.o $(ASAN_OBJ_DIR)/cli_cinder_quantize_gguf.o $(ASAN_OBJ_DIR)/cli_cinder_quantize.o $(ASAN_ENGINE_STORE_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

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
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_mla.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_swa_rope: $(ASAN_OBJ_DIR)/test_cpp_test_engine_swa_rope.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_swa_rope.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_encoder: $(ASAN_OBJ_DIR)/test_cpp_test_engine_encoder.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_encoder.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_vision_cpu: $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_cpu.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_vision_image.o $(ASAN_OBJ_DIR)/engine_vision_cpu.o $(ASAN_OBJ_DIR)/engine_vision_embed_cache.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_cpu.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_vision_image.o $(ASAN_OBJ_DIR)/engine_vision_cpu.o $(ASAN_OBJ_DIR)/engine_vision_embed_cache.o $(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_vision_ws1e: $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_ws1e.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_vision_image.o $(ASAN_OBJ_DIR)/engine_vision_cpu.o $(ASAN_OBJ_DIR)/engine_vision_embed_cache.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_ws1e.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_vision_image.o $(ASAN_OBJ_DIR)/engine_vision_cpu.o $(ASAN_OBJ_DIR)/engine_vision_embed_cache.o $(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_audio_decode: $(ASAN_OBJ_DIR)/test_mm_test_engine_audio_decode.o $(ASAN_OBJ_DIR)/engine_audio_decode.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_audio_decode.o $(ASAN_OBJ_DIR)/engine_audio_decode.o $(ENGINE_AUDIO_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_audio_encode: $(ASAN_OBJ_DIR)/test_mm_test_engine_audio_encode.o $(ASAN_OBJ_DIR)/engine_audio_encode.o $(ASAN_OBJ_DIR)/engine_audio_encode_pcm.o $(ASAN_OBJ_DIR)/engine_audio_decode.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_audio_encode.o $(ASAN_OBJ_DIR)/engine_audio_encode.o $(ASAN_OBJ_DIR)/engine_audio_encode_pcm.o $(ASAN_OBJ_DIR)/engine_audio_decode.o $(ENGINE_AUDIO_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_whisper_cpu: $(ASAN_OBJ_DIR)/test_cpp_test_engine_whisper_cpu.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_WHISPER_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_whisper_cpu.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_WHISPER_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lz -lpthread -o $@

$(ASAN_DIR)/test_engine_audio_vlm_cpu: $(ASAN_OBJ_DIR)/test_cpp_test_engine_audio_vlm_cpu.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_AUDIO_VLM_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_audio_vlm_cpu.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_AUDIO_VLM_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_parakeet_cpu: $(ASAN_OBJ_DIR)/test_cpp_test_engine_parakeet_cpu.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_PARAKEET_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_whisper_model.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_parakeet_cpu.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_PARAKEET_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_whisper_model.o $(MACRDNA_METAL_LDFLAGS) -lz -lpthread -o $@

$(ASAN_DIR)/test_engine_tts_cpu: $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_cpu.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_cpu.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_tts_extra_cpu: $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_extra_cpu.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_extra_cpu.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_tts_cloning_cpu: $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_cloning_cpu.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_cloning_cpu.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_whisper_hip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_whisper_hip.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_WHISPER_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_whisper_hip.o $(ASAN_HIP_RUNTIME_OBJ) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_whisper_hip.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_WHISPER_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_whisper_hip.o $(ASAN_HIP_RUNTIME_OBJ) $(MACRDNA_METAL_LDFLAGS) -lz -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_parakeet_hip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_parakeet_hip.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_PARAKEET_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_parakeet_hip.o $(ASAN_HIP_RUNTIME_OBJ) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_parakeet_hip.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_PARAKEET_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_parakeet_hip.o $(ASAN_HIP_RUNTIME_OBJ) $(MACRDNA_METAL_LDFLAGS) -lz -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_tts_hip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_hip.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_tts_hip.o $(ASAN_HIP_RUNTIME_OBJ) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_hip.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_tts_hip.o $(ASAN_HIP_RUNTIME_OBJ) $(MACRDNA_METAL_LDFLAGS) -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_tts_extra_hip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_extra_hip.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_snac_decoder_hip.o $(ASAN_OBJ_DIR)/engine_kokoro_hip.o $(ASAN_HIP_RUNTIME_OBJ) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_extra_hip.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_snac_decoder_hip.o $(ASAN_OBJ_DIR)/engine_kokoro_hip.o $(ASAN_HIP_RUNTIME_OBJ) $(MACRDNA_METAL_LDFLAGS) -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_audio_vlm_hip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_audio_vlm_hip.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_AUDIO_VLM_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_audio_vlm_hip.o $(ASAN_HIP_RUNTIME_OBJ) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_audio_vlm_hip.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_AUDIO_VLM_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_audio_vlm_hip.o $(ASAN_HIP_RUNTIME_OBJ) $(MACRDNA_METAL_LDFLAGS) -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_tts_cloning_hip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_cloning_hip.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_tts_hip.o $(ASAN_HIP_RUNTIME_OBJ) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_cloning_hip.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_tts_hip.o $(ASAN_HIP_RUNTIME_OBJ) $(MACRDNA_METAL_LDFLAGS) -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_video_core: $(ASAN_OBJ_DIR)/test_cpp_test_engine_video_core.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_vision_image.o $(ASAN_OBJ_DIR)/engine_vision_cpu.o $(ASAN_OBJ_DIR)/engine_vision_embed_cache.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_video_core.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_vision_image.o $(ASAN_OBJ_DIR)/engine_vision_cpu.o $(ASAN_OBJ_DIR)/engine_vision_embed_cache.o $(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_video_decode: $(ASAN_OBJ_DIR)/test_mm_test_engine_video_decode.o $(ASAN_OBJ_DIR)/engine_vision_image.o $(ASAN_OBJ_DIR)/engine_vision_video.o $(ASAN_OBJ_DIR)/engine_vision_preprocess.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_video_decode.o $(ASAN_OBJ_DIR)/engine_vision_image.o $(ASAN_OBJ_DIR)/engine_vision_video.o $(ASAN_OBJ_DIR)/engine_vision_preprocess.o $(ENGINE_VISION_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_video_scheduler: $(ASAN_OBJ_DIR)/test_cpp_test_engine_video_scheduler.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_video_scheduler.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_vision_hip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate $(ENGINE_VISION_LDFLAGS) -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_vision_ws1e_hip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_ws1e_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_ws1e_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -framework Accelerate $(ENGINE_VISION_LDFLAGS) -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_ws1c_hip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1c_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1c_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_ws1f_hip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1f_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1f_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_gemma: $(ASAN_OBJ_DIR)/test_cpp_test_engine_gemma.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_gemma.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_phi4: $(ASAN_OBJ_DIR)/test_cpp_test_engine_phi4.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_phi4.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_gptoss: $(ASAN_OBJ_DIR)/test_cpp_test_engine_gptoss.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_gptoss.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_llama4: $(ASAN_OBJ_DIR)/test_cpp_test_engine_llama4.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_llama4.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_gemma4: $(ASAN_OBJ_DIR)/test_cpp_test_engine_gemma4.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_gemma4.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_ws1c: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1c.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1c.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_ws1d: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1d.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1d.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_ws1f: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1f.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1f.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_glm5: $(ASAN_OBJ_DIR)/test_cpp_test_engine_glm5.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_glm5.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_inkling2: $(ASAN_OBJ_DIR)/test_cpp_test_engine_inkling2.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_inkling2.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_moe_grouping: $(ASAN_OBJ_DIR)/test_cpp_test_engine_moe_grouping.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_moe_grouping.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_prefill_math: $(ASAN_OBJ_DIR)/test_cpp_test_engine_prefill_math.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -o $@

$(ASAN_DIR)/test_engine_draft_hybrid: $(ASAN_OBJ_DIR)/test_cpp_test_engine_draft_hybrid.o $(ASAN_OBJ_DIR)/engine_draft_hybrid.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -o $@

$(ASAN_DIR)/test_engine_spec_adaptive: $(ASAN_OBJ_DIR)/test_cpp_test_engine_spec_adaptive.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_spec_adaptive.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_verify_batched: $(ASAN_OBJ_DIR)/test_cpp_test_engine_verify_batched.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_verify_batched.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_multislot_spec: $(ASAN_OBJ_DIR)/test_cpp_test_engine_multislot_spec.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_multislot_spec.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_ws6a: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws6a.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws6a.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_calibration: $(ASAN_OBJ_DIR)/test_cpp_test_engine_calibration.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_calibration.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_calibrate_probe: $(ASAN_OBJ_DIR)/test_cpp_test_engine_calibrate_probe.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_calibrate_probe.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_spec_drafter: $(ASAN_OBJ_DIR)/test_cpp_test_spec_drafter.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_spec_drafter.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_scheduler_topology: $(ASAN_OBJ_DIR)/test_cpp_test_scheduler_topology.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_scheduler_topology.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_dflash2: $(ASAN_OBJ_DIR)/test_cpp_test_engine_dflash2.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_dflash2.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_eagle3: $(ASAN_OBJ_DIR)/test_cpp_test_engine_eagle3.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_eagle3.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_eagle3_e2e: $(ASAN_OBJ_DIR)/test_cpp_test_engine_eagle3_e2e.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_eagle3_e2e.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_kv_pool: $(ASAN_OBJ_DIR)/test_cpp_test_engine_kv_pool.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_kv_pool.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
$(ASAN_DIR)/test_mock_hip.dylib: tests/mock_hip.c tests/mock_hip.h
	@mkdir -p $(ASAN_DIR)
	$(CC) $(CINDER_MOD_CFLAGS) -fPIC -dynamiclib $(ASAN_SAN_FLAGS) tests/mock_hip.c -o $@

$(ASAN_DIR)/test_mock_hip_nomemset.dylib: tests/mock_hip.c tests/mock_hip.h
	@mkdir -p $(ASAN_DIR)
	$(CC) $(CINDER_MOD_CFLAGS) -fPIC -dynamiclib $(ASAN_SAN_FLAGS) -DMOCK_HIP_NO_MEMSET tests/mock_hip.c -o $@
ASAN_DEVICE_RUNTIME_MODALITY_OBJS := \
	$(ASAN_OBJ_DIR)/engine_vision_cpu.o \
	$(ASAN_OBJ_DIR)/engine_vision_hip.o \
	$(ASAN_ENGINE_AUDIO_VLM_CPU_OBJS) \
	$(ASAN_OBJ_DIR)/engine_audio_vlm_hip.o \
	$(ASAN_ENGINE_WHISPER_CPU_OBJS) \
	$(ASAN_OBJ_DIR)/engine_whisper_hip.o \
	$(ASAN_ENGINE_PARAKEET_CPU_OBJS) \
	$(ASAN_OBJ_DIR)/engine_parakeet_hip.o \
	$(ASAN_ENGINE_TTS_CPU_OBJS) \
	$(ASAN_OBJ_DIR)/engine_tts_hip.o \
	$(ASAN_OBJ_DIR)/engine_kokoro_hip.o \
	$(ASAN_OBJ_DIR)/engine_snac_decoder_hip.o

$(ASAN_DIR)/test_device_runtimes: $(ASAN_OBJ_DIR)/test_cpp_test_device_runtimes.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_HIP_RUNTIME_OBJ) $(ASAN_DEVICE_RUNTIME_MODALITY_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_device_runtimes.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_HIP_RUNTIME_OBJ) $(ASAN_DEVICE_RUNTIME_MODALITY_OBJS) $(MACRDNA_METAL_LDFLAGS) -lz -lpthread -ldl -o $@

$(ASAN_DIR)/test_metal_runtime: $(ASAN_OBJ_DIR)/test_mm_test_metal_runtime.o $(ASAN_METAL_RUNTIME_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_metal_runtime.o $(ASAN_METAL_RUNTIME_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -o $@

$(ASAN_DIR)/test_engine_hip_mock: $(ASAN_OBJ_DIR)/test_cpp_test_engine_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_inkling2_hip_mock: $(ASAN_OBJ_DIR)/test_cpp_test_engine_inkling2_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_inkling2_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_scope_hip_mock: $(ASAN_OBJ_DIR)/test_cpp_test_engine_scope_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_scope_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_lora_hip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_lora_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_lora_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_eagle3_hip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_eagle3_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_eagle3_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_kv_grow_hip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_kv_grow_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_kv_grow_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_moe_cache_hip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_moe_cache_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_moe_cache_hip.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_mock_cuda.dylib: tests/test_mock_cuda.cpp tests/mock_cuda.h
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) -fPIC -dynamiclib $(ASAN_SAN_FLAGS) tests/test_mock_cuda.cpp -o $@
$(ASAN_DIR)/test_engine_cuda_mock: $(ASAN_OBJ_DIR)/test_cpp_test_engine_cuda_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_cuda_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_batch: $(ASAN_OBJ_DIR)/test_cpp_test_engine_batch.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_batch.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_scope: $(ASAN_OBJ_DIR)/test_cpp_test_engine_scope.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_scope.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_scope_capture: $(ASAN_OBJ_DIR)/test_cpp_test_scope_capture.o $(ASAN_OBJ_DIR)/engine_scope_capture.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -o $@

$(ASAN_DIR)/test_scope_store: $(ASAN_OBJ_DIR)/test_cpp_test_scope_store.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_scope_lens.o $(ASAN_OBJ_DIR)/engine_scope_store.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lsqlite3 -framework Accelerate -lpthread -o $@

$(ASAN_DIR)/test_scope_steer: $(ASAN_OBJ_DIR)/test_cpp_test_scope_steer.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_scope_steer.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@

$(ASAN_DIR)/test_scope_jobs: $(ASAN_OBJ_DIR)/test_cpp_test_scope_jobs.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_OBJ_DIR)/engine_scope_fit.o $(ASAN_OBJ_DIR)/engine_scope_jobs.o $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_scope_jobs.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_OBJ_DIR)/engine_scope_fit.o $(ASAN_OBJ_DIR)/engine_scope_jobs.o $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_parity: $(ASAN_OBJ_DIR)/test_cpp_test_engine_parity.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_parity.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_model_session_bootstrap: $(ASAN_OBJ_DIR)/test_cpp_test_model_session_bootstrap.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_model_session_bootstrap.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_media_ingest: $(ASAN_OBJ_DIR)/test_cpp_test_media_ingest.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_vision_image.o $(ASAN_OBJ_DIR)/engine_vision_video.o $(ASAN_OBJ_DIR)/engine_audio_decode.o $(ASAN_OBJ_DIR)/engine_media_ingest.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_media_ingest.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_vision_image.o $(ASAN_OBJ_DIR)/engine_vision_video.o $(ASAN_OBJ_DIR)/engine_audio_decode.o $(ASAN_OBJ_DIR)/engine_media_ingest.o $(ENGINE_VISION_LDFLAGS) $(ENGINE_AUDIO_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_server_openai_audio: $(ASAN_OBJ_DIR)/test_cpp_test_server_openai_audio.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_vision_image.o $(ASAN_OBJ_DIR)/engine_vision_video.o $(ASAN_OBJ_DIR)/engine_audio_decode.o $(ASAN_OBJ_DIR)/engine_audio_encode_pcm.o $(ASAN_OBJ_DIR)/engine_media_ingest.o $(ASAN_OBJ_DIR)/engine_grammar.o $(ASAN_OBJ_DIR)/engine_tool_call.o $(ASAN_OBJ_DIR)/engine_thinking_budget.o $(ASAN_OBJ_DIR)/engine_tts_voice_cache.o $(ASAN_OBJ_DIR)/engine_whisper_model.o $(ASAN_OBJ_DIR)/engine_server_responses.o $(ASAN_OBJ_DIR)/engine_server_openai.o $(ASAN_OBJ_DIR)/engine_server_audio.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_server_openai_audio.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_vision_image.o $(ASAN_OBJ_DIR)/engine_vision_video.o $(ASAN_OBJ_DIR)/engine_audio_decode.o $(ASAN_OBJ_DIR)/engine_audio_encode_pcm.o $(ASAN_OBJ_DIR)/engine_media_ingest.o $(ASAN_OBJ_DIR)/engine_grammar.o $(ASAN_OBJ_DIR)/engine_tool_call.o $(ASAN_OBJ_DIR)/engine_thinking_budget.o $(ASAN_OBJ_DIR)/engine_tts_voice_cache.o $(ASAN_OBJ_DIR)/engine_whisper_model.o $(ASAN_OBJ_DIR)/engine_server_responses.o $(ASAN_OBJ_DIR)/engine_server_openai.o $(ASAN_OBJ_DIR)/engine_server_audio.o $(ENGINE_VISION_LDFLAGS) $(ENGINE_AUDIO_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_server_output_router: $(ASAN_OBJ_DIR)/test_cpp_test_server_output_router.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_vision_image.o $(ASAN_OBJ_DIR)/engine_vision_video.o $(ASAN_OBJ_DIR)/engine_audio_decode.o $(ASAN_OBJ_DIR)/engine_media_ingest.o $(ASAN_OBJ_DIR)/engine_grammar.o $(ASAN_OBJ_DIR)/engine_tool_call.o $(ASAN_OBJ_DIR)/engine_thinking_budget.o $(ASAN_OBJ_DIR)/engine_server_responses.o $(ASAN_OBJ_DIR)/engine_server_openai.o $(ASAN_OBJ_DIR)/engine_server_anthropic.o $(ASAN_OBJ_DIR)/engine_server_ollama.o $(ASAN_OBJ_DIR)/engine_server_output_router.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_server_output_router.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_vision_image.o $(ASAN_OBJ_DIR)/engine_vision_video.o $(ASAN_OBJ_DIR)/engine_audio_decode.o $(ASAN_OBJ_DIR)/engine_media_ingest.o $(ASAN_OBJ_DIR)/engine_grammar.o $(ASAN_OBJ_DIR)/engine_tool_call.o $(ASAN_OBJ_DIR)/engine_thinking_budget.o $(ASAN_OBJ_DIR)/engine_server_responses.o $(ASAN_OBJ_DIR)/engine_server_openai.o $(ASAN_OBJ_DIR)/engine_server_anthropic.o $(ASAN_OBJ_DIR)/engine_server_ollama.o $(ASAN_OBJ_DIR)/engine_server_output_router.o $(ENGINE_VISION_LDFLAGS) $(ENGINE_AUDIO_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_serve: $(ASAN_OBJ_DIR)/test_cpp_test_engine_serve.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_serve.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_server_logging: $(ASAN_OBJ_DIR)/test_cpp_test_engine_server_logging.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_server_logging.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_server_ws6a: $(ASAN_OBJ_DIR)/test_cpp_test_engine_server_ws6a.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_server_ws6a.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_lora_serve: $(ASAN_OBJ_DIR)/test_cpp_test_engine_lora_serve.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_lora_serve.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_rerank: $(ASAN_OBJ_DIR)/test_cpp_test_engine_rerank.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_rerank.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_vision_server: $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_chat.o $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_chat.o $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_vision_ws1e_server: $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_ws1e_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_ws1e_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_ws1c_server: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1c_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1c_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_ws1f_server: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1f_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1f_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_video_server: $(ASAN_OBJ_DIR)/test_mm_test_engine_video_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_chat.o $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_video_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_chat.o $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_audio_server: $(ASAN_OBJ_DIR)/test_mm_test_engine_audio_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_transcribe.o $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_audio_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_transcribe.o $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_parakeet_server: $(ASAN_OBJ_DIR)/test_mm_test_engine_parakeet_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_transcribe.o $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_parakeet_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_transcribe.o $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_tts_server: $(ASAN_OBJ_DIR)/test_mm_test_engine_tts_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_speak.o $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_tts_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_speak.o $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_tts_extra_server: $(ASAN_OBJ_DIR)/test_mm_test_engine_tts_extra_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_speak.o $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_tts_extra_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_speak.o $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_audio_vlm_server: $(ASAN_OBJ_DIR)/test_mm_test_engine_audio_vlm_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_audio_vlm_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_tts_cloning_server: $(ASAN_OBJ_DIR)/test_mm_test_engine_tts_cloning_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_speak.o $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_tts_cloning_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_speak.o $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_ollama: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ollama.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ollama.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_server_idle_release: $(ASAN_OBJ_DIR)/test_cpp_test_server_idle_release.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_server_idle_release.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_scope_live: $(ASAN_OBJ_DIR)/test_cpp_test_scope_live.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_scope_lens.o $(ASAN_OBJ_DIR)/engine_scope_live.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -framework Accelerate -lpthread -o $@

$(ASAN_DIR)/cinder-infer: $(ASAN_OBJ_DIR)/engine_main.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_REL_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/engine_main.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_scope_server: $(ASAN_OBJ_DIR)/test_cpp_test_scope_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(ASAN_DIR)/cinder-infer | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_scope_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_grammar: $(ASAN_OBJ_DIR)/test_cpp_test_engine_grammar.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_grammar.o $(ASAN_OBJ_DIR)/engine_tool_call.o $(ASAN_OBJ_DIR)/engine_tool_call_grammar.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -o $@
$(ASAN_DIR)/test_grammar_gbnf: $(ASAN_OBJ_DIR)/test_cpp_test_grammar_gbnf.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_grammar.o $(ASAN_OBJ_DIR)/engine_grammar_gbnf.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -o $@
$(ASAN_DIR)/test_responses_store: $(ASAN_OBJ_DIR)/test_cpp_test_responses_store.o $(ASAN_OBJ_DIR)/engine_json.o $(ASAN_OBJ_DIR)/engine_responses_store.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@
$(ASAN_DIR)/test_prediction_cursor: $(ASAN_OBJ_DIR)/test_cpp_test_prediction_cursor.o $(ASAN_OBJ_DIR)/engine_prediction_cursor.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -o $@
$(ASAN_DIR)/test_engine_jinja: $(ASAN_OBJ_DIR)/test_cpp_test_engine_jinja.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -o $@
$(ASAN_DIR)/test_net_socket: $(ASAN_OBJ_DIR)/test_cpp_test_net_socket.o $(ASAN_OBJ_DIR)/engine_net_socket.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@
$(ASAN_DIR)/test_http_transport: $(ASAN_OBJ_DIR)/test_cpp_test_http_transport.o $(ASAN_OBJ_DIR)/engine_http_transport.o $(ASAN_OBJ_DIR)/engine_net_socket.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@
$(ASAN_DIR)/test_engine_log: $(ASAN_OBJ_DIR)/test_cpp_test_engine_log.o $(ASAN_OBJ_DIR)/engine_json.o $(ASAN_OBJ_DIR)/engine_log.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@
$(ASAN_DIR)/test_engine_sampling: $(ASAN_OBJ_DIR)/test_cpp_test_engine_sampling.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_sampling.o $(ASAN_OBJ_DIR)/engine_thinking_budget.o $(ASAN_OBJ_DIR)/engine_grammar.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -o $@

$(ASAN_DIR)/test_snapshot_disk_codec: $(ASAN_OBJ_DIR)/test_cpp_test_snapshot_disk_codec.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_kv_block_pool.o $(ASAN_OBJ_DIR)/engine_backend_state_coordinator.o $(ASAN_OBJ_DIR)/engine_snapshot_disk_codec.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_snapshot_disk_codec.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_kv_block_pool.o $(ASAN_OBJ_DIR)/engine_backend_state_coordinator.o $(ASAN_OBJ_DIR)/engine_snapshot_disk_codec.o $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_prefix_disk_store: $(ASAN_OBJ_DIR)/test_cpp_test_prefix_disk_store.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_kv_block_pool.o $(ASAN_OBJ_DIR)/engine_backend_state_coordinator.o $(ASAN_OBJ_DIR)/engine_snapshot_disk_codec.o $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_prefix_cache.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_prefix_disk_store.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_kv_block_pool.o $(ASAN_OBJ_DIR)/engine_backend_state_coordinator.o $(ASAN_OBJ_DIR)/engine_snapshot_disk_codec.o $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_prefix_cache.o $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_kv_swap: $(ASAN_OBJ_DIR)/test_cpp_test_engine_kv_swap.o $(ASAN_OBJ_DIR)/engine_snapshot_disk_codec.o $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_kv_swap_store.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_kv_swap.o $(ASAN_OBJ_DIR)/engine_snapshot_disk_codec.o $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_kv_swap_store.o -lpthread -o $@

$(ASAN_DIR)/test_engine_moe_cache: $(ASAN_OBJ_DIR)/test_cpp_test_engine_moe_cache.o $(ASAN_ENGINE_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_moe_cache.o $(ASAN_ENGINE_CPU_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Accelerate -lpthread -o $@

$(ASAN_DIR)/test_engine_metal_quant: $(ASAN_OBJ_DIR)/test_mm_test_engine_metal_quant.o $(ASAN_OBJ_DIR)/engine_mm_metal_quant_ops.o $(ASAN_OBJ_DIR)/engine_mm_metal_quant_exl3.o $(ASAN_OBJ_DIR)/engine_mm_metal_quant_fp4.o $(ASAN_OBJ_DIR)/engine_mm_metal_quant_fitq.o $(ASAN_OBJ_DIR)/engine_mm_metal_quant_awq_gptq.o $(ASAN_OBJ_DIR)/engine_quant_exl3.o $(ASAN_OBJ_DIR)/engine_quant_fp4.o $(ASAN_OBJ_DIR)/engine_quant_fitq.o $(ASAN_OBJ_DIR)/engine_quant_awq_gptq.o $(ASAN_OBJ_DIR)/engine_quant_format.o $(ASAN_OBJ_DIR)/engine_ggml_dequant.o $(ASAN_OBJ_DIR)/engine_log.o $(ASAN_OBJ_DIR)/engine_json.o | $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_engine_awq_gptq_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_awq_gptq_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_awq_gptq_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_CORE_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_isq_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_isq_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_isq_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_lora_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_lora_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_lora_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_head_screen_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_head_screen_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_head_screen_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_CORE_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_fp8_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_fp8_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_fp8_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_CORE_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_fp4_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_fp4_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_fp4_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_CORE_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_exl3_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_exl3_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_exl3_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_CORE_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_fitq_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_fitq_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_fitq_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_inkling2_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_inkling2_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_inkling2_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_eagle3_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_eagle3_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_eagle3_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_encoder_metal: $(ASAN_OBJ_DIR)/test_cpp_test_engine_encoder_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_encoder_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_swa_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_swa_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_swa_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_kv_grow_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_kv_grow_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_kv_grow_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_moe_cache_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_moe_cache_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_moe_cache_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_vision_metal: $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_vision_ws1e_metal: $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_ws1e_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_vision_ws1e_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_whisper_metal: $(ASAN_OBJ_DIR)/test_cpp_test_engine_whisper_metal.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_WHISPER_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_mm_whisper_metal.o $(ASAN_METAL_RUNTIME_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_whisper_metal.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_WHISPER_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_mm_whisper_metal.o $(ASAN_METAL_RUNTIME_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lz -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_parakeet_metal: $(ASAN_OBJ_DIR)/test_cpp_test_engine_parakeet_metal.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_PARAKEET_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_mm_parakeet_metal.o $(ASAN_METAL_RUNTIME_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_parakeet_metal.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_PARAKEET_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_mm_parakeet_metal.o $(ASAN_METAL_RUNTIME_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lz -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_tts_metal: $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_metal.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_mm_tts_metal.o $(ASAN_METAL_RUNTIME_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_metal.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_mm_tts_metal.o $(ASAN_METAL_RUNTIME_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_tts_extra_metal: $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_extra_metal.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_mm_snac_decoder_metal.o $(ASAN_OBJ_DIR)/engine_mm_kokoro_metal.o $(ASAN_METAL_RUNTIME_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_extra_metal.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_mm_snac_decoder_metal.o $(ASAN_OBJ_DIR)/engine_mm_kokoro_metal.o $(ASAN_METAL_RUNTIME_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_audio_vlm_metal: $(ASAN_OBJ_DIR)/test_cpp_test_engine_audio_vlm_metal.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_AUDIO_VLM_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_mm_audio_vlm_metal.o $(ASAN_METAL_RUNTIME_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_audio_vlm_metal.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_AUDIO_VLM_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_mm_audio_vlm_metal.o $(ASAN_METAL_RUNTIME_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_tts_cloning_metal: $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_cloning_metal.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_mm_tts_metal.o $(ASAN_METAL_RUNTIME_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_tts_cloning_metal.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_ENGINE_TTS_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_mm_tts_metal.o $(ASAN_METAL_RUNTIME_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_gemma_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_gemma_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_gemma_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_phi4_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_phi4_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_phi4_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_gptoss_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_gptoss_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_gptoss_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_llama4_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_llama4_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_llama4_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_gemma4_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_gemma4_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_gemma4_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_ws1d_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_ws1d_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_ws1d_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_ws1c_metal: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1c_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1c_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_ws1f_metal: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1f_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ws1f_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_mla_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_mla_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_mla_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_glm5_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_glm5_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_glm5_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_dflash2_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_dflash2_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_dflash2_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_scope_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_scope_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_OBJ_DIR)/engine_scope_fit.o $(ASAN_OBJ_DIR)/engine_scope_jobs.o $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_scope_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_OBJ_DIR)/engine_scope_fit.o $(ASAN_OBJ_DIR)/engine_scope_jobs.o $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_scope_steer_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_scope_steer_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_scope_steer_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_prefix_cache_metal: $(ASAN_OBJ_DIR)/test_mm_test_prefix_cache_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_prefix_cache.o $(ASAN_METAL_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_prefix_cache_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_prefix_disk_store.o $(ASAN_OBJ_DIR)/engine_prefix_cache.o $(ASAN_METAL_CORE_OBJS) $(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
$(ASAN_DIR)/test_cinder_cli: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_cli.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_doctor.o $(ASAN_OBJ_DIR)/engine_json.o $(ASAN_OBJ_DIR)/engine_engine_options.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_models_chat: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_models_chat.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_chat.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@
$(ASAN_DIR)/test_cinder_scope_cli: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_scope_cli.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_scope.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_scope_lens.o $(ASAN_OBJ_DIR)/engine_scope_store.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -framework Accelerate -lsqlite3 -lpthread -o $@

$(ASAN_DIR)/test_cinder_service_runtime: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_service_runtime.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/engine_json.o $(ASAN_OBJ_DIR)/engine_log.o $(ASAN_OBJ_DIR)/engine_http_transport.o $(ASAN_OBJ_DIR)/engine_net_socket.o $(ASAN_OBJ_DIR)/engine_engine_options.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_toml: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_device_pool: $(ASAN_OBJ_DIR)/test_cpp_test_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_engine_options_roundtrip: $(ASAN_OBJ_DIR)/test_cpp_test_engine_options_roundtrip.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_ENGINE_STORE_OBJS) | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(filter %.o,$^) -lpthread -o $@

$(ASAN_DIR)/test_keep_awake: $(ASAN_OBJ_DIR)/test_cpp_test_keep_awake.o $(ASAN_OBJ_DIR)/engine_keep_awake.o $(ASAN_OBJ_DIR)/engine_log.o $(ASAN_OBJ_DIR)/engine_json.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ $(MACOS_IOKIT_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_ollama_store: $(ASAN_OBJ_DIR)/test_cpp_test_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/engine_json.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_router: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_keep_awake.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ $(MACOS_IOKIT_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_model_memory_geometry: $(ASAN_OBJ_DIR)/test_cpp_test_model_memory_geometry.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_kv_block_pool.o $(ASAN_OBJ_DIR)/engine_backend_state_coordinator.o | check-macrdna-sdk
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_model_memory_geometry.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_kv_block_pool.o $(ASAN_OBJ_DIR)/engine_backend_state_coordinator.o $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_model_fit: $(ASAN_OBJ_DIR)/test_cpp_test_model_fit.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_safetensors_hf: $(ASAN_OBJ_DIR)/test_cpp_test_safetensors_hf.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_http_client: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_power.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/engine_json.o $(ASAN_OBJ_DIR)/engine_http_transport.o $(ASAN_OBJ_DIR)/engine_net_socket.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ $(MACOS_IOKIT_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_cinder_mcp_protocol: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_mcp_protocol.o $(ASAN_OBJ_DIR)/cli_cinder_mcp_protocol.o $(ASAN_OBJ_DIR)/engine_json.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_mcp: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_mcp.o $(ASAN_OBJ_DIR)/cli_cinder_mcp.o $(ASAN_OBJ_DIR)/cli_cinder_mcp_protocol.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_doctor.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_power.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_transcribe.o $(ASAN_OBJ_DIR)/cli_cinder_speak.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_audio_encode_pcm.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ $(MACOS_IOKIT_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_cinder_bench: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_bench.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_power.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_bench.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ $(MACOS_IOKIT_LDFLAGS) -lpthread -o $@

$(ASAN_DIR)/test_cinder_launch: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_launch.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_launch.o $(ASAN_ENGINE_STORE_OBJS)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_calibrate: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_calibrate.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_toml.o $(ASAN_OBJ_DIR)/cli_cinder_router_config.o $(ASAN_OBJ_DIR)/cli_cinder_device_pool.o $(ASAN_OBJ_DIR)/cli_cinder_router.o $(ASAN_OBJ_DIR)/cli_cinder_ollama_store.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_http_client.o $(ASAN_OBJ_DIR)/cli_cinder_calibrate.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_keep_awake.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ $(MACOS_IOKIT_LDFLAGS) -lpthread -o $@

-include $(wildcard $(ASAN_OBJ_DIR)/*.d)

ASAN_CPU_TEST_BINS := \
	$(ASAN_DIR)/test_gpu_watchdog \
	$(ASAN_DIR)/test_engine_gguf \
	$(ASAN_DIR)/test_engine_mlx \
	$(ASAN_DIR)/test_engine_fp8 \
	$(ASAN_DIR)/test_engine_fp4 \
	$(ASAN_DIR)/test_engine_compressed_tensors \
	$(ASAN_DIR)/test_engine_exl3 \
	$(ASAN_DIR)/test_engine_fitq \
	$(ASAN_DIR)/test_engine_awq_gptq \
	$(ASAN_DIR)/test_engine_isq \
	$(ASAN_DIR)/test_engine_quant_encode \
	$(ASAN_DIR)/test_engine_lora \
	$(ASAN_DIR)/test_cinder_merge \
	$(ASAN_DIR)/test_cinder_quantize_safetensors \
	$(ASAN_DIR)/test_cinder_quantize_gguf \
	$(ASAN_DIR)/test_cinder_quantize_cli \
	$(ASAN_DIR)/test_cinder_calibrate \
	$(ASAN_DIR)/test_engine_head_screen \
	$(ASAN_DIR)/test_engine_mla \
	$(ASAN_DIR)/test_engine_swa_rope \
	$(ASAN_DIR)/test_engine_encoder \
	$(ASAN_DIR)/test_engine_vision_cpu \
	$(ASAN_DIR)/test_engine_vision_ws1e \
	$(ASAN_DIR)/test_engine_video_core \
	$(ASAN_DIR)/test_engine_video_decode \
	$(ASAN_DIR)/test_engine_video_scheduler \
	$(ASAN_DIR)/test_engine_vision_hip \
	$(ASAN_DIR)/test_engine_vision_ws1e_hip \
	$(ASAN_DIR)/test_engine_ws1c_hip \
	$(ASAN_DIR)/test_engine_ws1f_hip \
	$(ASAN_DIR)/test_engine_vision_server \
	$(ASAN_DIR)/test_engine_vision_ws1e_server \
	$(ASAN_DIR)/test_engine_ws1c_server \
	$(ASAN_DIR)/test_engine_ws1f_server \
	$(ASAN_DIR)/test_engine_video_server \
	$(ASAN_DIR)/test_engine_audio_decode \
	$(ASAN_DIR)/test_engine_audio_encode \
	$(ASAN_DIR)/test_engine_whisper_cpu \
	$(ASAN_DIR)/test_engine_audio_vlm_cpu \
	$(ASAN_DIR)/test_engine_audio_vlm_hip \
	$(ASAN_DIR)/test_engine_parakeet_cpu \
	$(ASAN_DIR)/test_engine_whisper_hip \
	$(ASAN_DIR)/test_engine_parakeet_hip \
	$(ASAN_DIR)/test_engine_tts_cpu \
	$(ASAN_DIR)/test_engine_tts_extra_cpu \
	$(ASAN_DIR)/test_engine_tts_cloning_cpu \
	$(ASAN_DIR)/test_engine_tts_hip \
	$(ASAN_DIR)/test_engine_tts_extra_hip \
	$(ASAN_DIR)/test_engine_tts_cloning_hip \
	$(ASAN_DIR)/test_engine_audio_server \
	$(ASAN_DIR)/test_engine_audio_vlm_server \
	$(ASAN_DIR)/test_engine_parakeet_server \
	$(ASAN_DIR)/test_engine_tts_server \
	$(ASAN_DIR)/test_engine_tts_cloning_server \
	$(ASAN_DIR)/test_engine_tts_extra_server \
	$(ASAN_DIR)/test_engine_gemma \
	$(ASAN_DIR)/test_engine_phi4 \
	$(ASAN_DIR)/test_engine_gptoss \
	$(ASAN_DIR)/test_engine_llama4 \
	$(ASAN_DIR)/test_engine_gemma4 \
	$(ASAN_DIR)/test_engine_ws1c \
	$(ASAN_DIR)/test_engine_ws1d \
	$(ASAN_DIR)/test_engine_ws1f \
	$(ASAN_DIR)/test_engine_glm5 \
	$(ASAN_DIR)/test_engine_inkling2 \
	$(ASAN_DIR)/test_engine_moe_grouping \
	$(ASAN_DIR)/test_engine_prefill_math \
	$(ASAN_DIR)/test_engine_draft_hybrid \
	$(ASAN_DIR)/test_engine_spec_adaptive \
	$(ASAN_DIR)/test_engine_verify_batched \
	$(ASAN_DIR)/test_engine_multislot_spec \
	$(ASAN_DIR)/test_engine_ws6a \
	$(ASAN_DIR)/test_engine_calibration \
	$(ASAN_DIR)/test_engine_calibrate_probe \
	$(ASAN_DIR)/test_spec_drafter \
	$(ASAN_DIR)/test_scheduler_topology \
	$(ASAN_DIR)/test_engine_dflash2 \
	$(ASAN_DIR)/test_engine_eagle3 \
	$(ASAN_DIR)/test_engine_eagle3_e2e \
	$(ASAN_DIR)/test_engine_kv_pool \
	$(ASAN_DIR)/test_engine_kv_swap \
	$(ASAN_DIR)/test_engine_moe_cache \
	$(ASAN_DIR)/test_snapshot_disk_codec \
	$(ASAN_DIR)/test_prefix_disk_store \
	$(ASAN_DIR)/test_mock_hip.dylib \
	$(ASAN_DIR)/test_mock_hip_nomemset.dylib \
	$(ASAN_DIR)/test_device_runtimes \
	$(ASAN_DIR)/test_engine_hip_mock \
	$(ASAN_DIR)/test_engine_inkling2_hip_mock \
	$(ASAN_DIR)/test_engine_scope_hip_mock \
	$(ASAN_DIR)/test_engine_lora_hip \
	$(ASAN_DIR)/test_engine_eagle3_hip \
	$(ASAN_DIR)/test_engine_kv_grow_hip \
	$(ASAN_DIR)/test_engine_moe_cache_hip \
	$(ASAN_DIR)/test_mock_cuda.dylib \
	$(ASAN_DIR)/test_engine_cuda_mock \
	$(ASAN_DIR)/test_engine_batch \
	$(ASAN_DIR)/test_engine_scope \
	$(ASAN_DIR)/test_scope_capture \
	$(ASAN_DIR)/test_scope_store \
	$(ASAN_DIR)/test_scope_steer \
	$(ASAN_DIR)/test_scope_jobs \
	$(ASAN_DIR)/test_engine_parity \
	$(ASAN_DIR)/test_model_session_bootstrap \
	$(ASAN_DIR)/test_media_ingest \
	$(ASAN_DIR)/test_server_openai_audio \
	$(ASAN_DIR)/test_server_output_router \
	$(ASAN_DIR)/test_engine_serve \
	$(ASAN_DIR)/test_engine_server_ws6a \
	$(ASAN_DIR)/test_engine_lora_serve \
	$(ASAN_DIR)/test_engine_rerank \
	$(ASAN_DIR)/test_server_idle_release \
	$(ASAN_DIR)/test_scope_live \
	$(ASAN_DIR)/test_scope_server \
	$(ASAN_DIR)/test_engine_grammar \
	$(ASAN_DIR)/test_grammar_gbnf \
	$(ASAN_DIR)/test_responses_store \
	$(ASAN_DIR)/test_prediction_cursor \
	$(ASAN_DIR)/test_engine_jinja \
	$(ASAN_DIR)/test_net_socket \
	$(ASAN_DIR)/test_http_transport \
	$(ASAN_DIR)/test_engine_log \
	$(ASAN_DIR)/test_engine_server_logging \
	$(ASAN_DIR)/test_engine_ollama \
	$(ASAN_DIR)/test_engine_sampling \
	$(ASAN_DIR)/test_cinder_cli \
	$(ASAN_DIR)/test_cinder_models_chat \
	$(ASAN_DIR)/test_cinder_service_runtime \
	$(ASAN_DIR)/test_cinder_toml \
	$(ASAN_DIR)/test_device_pool \
	$(ASAN_DIR)/test_engine_options_roundtrip \
	$(ASAN_DIR)/test_ollama_store \
	$(ASAN_DIR)/test_cinder_router \
	$(ASAN_DIR)/test_cinder_scope_cli \
	$(ASAN_DIR)/test_model_memory_geometry \
	$(ASAN_DIR)/test_model_fit \
	$(ASAN_DIR)/test_safetensors_hf \
	$(ASAN_DIR)/test_cinder_http_client \
	$(ASAN_DIR)/test_cinder_bench \
	$(ASAN_DIR)/test_cinder_launch \
	$(ASAN_DIR)/test_keep_awake \
	$(ASAN_DIR)/test_cinder_mcp_protocol \
	$(ASAN_DIR)/test_cinder_mcp

ASAN_METAL_TEST_BINS := \
	$(ASAN_DIR)/test_metal_runtime \
	$(ASAN_DIR)/test_engine_metal_quant \
	$(ASAN_DIR)/test_engine_head_screen_metal \
	$(ASAN_DIR)/test_engine_fp8_metal \
	$(ASAN_DIR)/test_engine_fp4_metal \
	$(ASAN_DIR)/test_engine_exl3_metal \
	$(ASAN_DIR)/test_engine_fitq_metal \
	$(ASAN_DIR)/test_engine_awq_gptq_metal \
	$(ASAN_DIR)/test_engine_isq_metal \
	$(ASAN_DIR)/test_engine_lora_metal \
	$(ASAN_DIR)/test_engine_inkling2_metal \
	$(ASAN_DIR)/test_engine_eagle3_metal \
	$(ASAN_DIR)/test_engine_swa_metal \
	$(ASAN_DIR)/test_engine_kv_grow_metal \
	$(ASAN_DIR)/test_engine_moe_cache_metal \
	$(ASAN_DIR)/test_engine_encoder_metal \
	$(ASAN_DIR)/test_engine_gemma_metal \
	$(ASAN_DIR)/test_engine_phi4_metal \
	$(ASAN_DIR)/test_engine_gptoss_metal \
	$(ASAN_DIR)/test_engine_llama4_metal \
	$(ASAN_DIR)/test_engine_gemma4_metal \
	$(ASAN_DIR)/test_engine_ws1d_metal \
	$(ASAN_DIR)/test_engine_ws1c_metal \
	$(ASAN_DIR)/test_engine_ws1f_metal \
	$(ASAN_DIR)/test_engine_mla_metal \
	$(ASAN_DIR)/test_engine_glm5_metal \
	$(ASAN_DIR)/test_engine_dflash2_metal \
	$(ASAN_DIR)/test_engine_scope_metal \
	$(ASAN_DIR)/test_engine_scope_steer_metal \
	$(ASAN_DIR)/test_prefix_cache_metal \
	$(ASAN_DIR)/test_engine_vision_metal \
	$(ASAN_DIR)/test_engine_vision_ws1e_metal \
	$(ASAN_DIR)/test_engine_whisper_metal \
	$(ASAN_DIR)/test_engine_parakeet_metal \
	$(ASAN_DIR)/test_engine_tts_metal \
	$(ASAN_DIR)/test_engine_tts_extra_metal \
	$(ASAN_DIR)/test_engine_audio_vlm_metal \
	$(ASAN_DIR)/test_engine_tts_cloning_metal

ASAN_TEST_BINS := $(ASAN_CPU_TEST_BINS) $(ASAN_METAL_TEST_BINS)

# Shard the two largest CPU ASAN test binaries across parallel Make targets so
# multi-core test runs saturate all cores without a long single-core tail.
ASAN_CPU_SHARDED_BINS := test_engine_parity test_engine_serve
ASAN_CPU_SHARD_NAMES := \
	test_engine_parity-spec-ext \
	test_engine_parity-spec-mtp \
	test_engine_parity-core \
	test_engine_serve-inkling-embed \
	test_engine_serve-adapters \
	test_engine_serve-core

# Schedule slowest CPU ASAN tests first (Longest-Processing-Time-First) so
# `make -j$(N) run-asan-cpu-tests` saturates all cores without a straggler tail.
ASAN_CPU_TEST_SLOW_FIRST := \
	test_engine_parity-spec-ext \
	test_engine_serve-inkling-embed \
	test_engine_parity-spec-mtp \
	test_engine_serve-adapters \
	test_engine_kv_pool \
	test_engine_fitq \
	test_engine_inkling2 \
	test_engine_grammar \
	test_engine_serve-core \
	test_engine_lora_serve \
	test_engine_hip_mock \
	test_server_idle_release \
	test_engine_ollama \
	test_engine_exl3 \
	test_engine_parity-core \
	test_engine_glm5 \
	test_engine_prefill_math

ASAN_CPU_UNSHARDED_NAMES := $(filter-out $(ASAN_CPU_SHARDED_BINS),$(filter-out %.dylib,$(notdir $(ASAN_CPU_TEST_BINS))))
ASAN_CPU_TEST_ALL_NAMES  := $(ASAN_CPU_UNSHARDED_NAMES) $(ASAN_CPU_SHARD_NAMES)
ASAN_CPU_TEST_NAMES := \
	$(filter $(ASAN_CPU_TEST_ALL_NAMES),$(ASAN_CPU_TEST_SLOW_FIRST)) \
	$(filter-out $(ASAN_CPU_TEST_SLOW_FIRST),$(ASAN_CPU_TEST_ALL_NAMES))
ASAN_CPU_RUN_TARGETS := $(addprefix asan-cpu-run-,$(ASAN_CPU_TEST_NAMES))

ASAN_CPU_BIN_test_engine_parity-spec-ext      := test_engine_parity
ASAN_CPU_ARGS_test_engine_parity-spec-ext     := --cpu-only --suite=spec-ext
ASAN_CPU_BIN_test_engine_parity-spec-mtp      := test_engine_parity
ASAN_CPU_ARGS_test_engine_parity-spec-mtp     := --cpu-only --suite=spec-mtp
ASAN_CPU_BIN_test_engine_parity-core          := test_engine_parity
ASAN_CPU_ARGS_test_engine_parity-core         := --cpu-only --suite=core
ASAN_CPU_BIN_test_engine_serve-inkling-embed  := test_engine_serve
ASAN_CPU_ARGS_test_engine_serve-inkling-embed := --cpu-only --suite=inkling-embed
ASAN_CPU_BIN_test_engine_serve-adapters       := test_engine_serve
ASAN_CPU_ARGS_test_engine_serve-adapters      := --cpu-only --suite=adapters
ASAN_CPU_BIN_test_engine_serve-core           := test_engine_serve
ASAN_CPU_ARGS_test_engine_serve-core          := --cpu-only --suite=core

ASAN_CPU_ARGS_test_engine_kv_pool           := --cpu-only
ASAN_CPU_ARGS_test_engine_verify_batched    := --cpu-only
ASAN_CPU_ARGS_test_engine_multislot_spec    := --cpu-only
ASAN_CPU_ARGS_test_engine_ws6a              := --cpu-only
ASAN_CPU_ARGS_test_engine_server_ws6a       := --cpu-only
ASAN_CPU_ARGS_test_engine_eagle3_e2e        := --cpu-only
ASAN_CPU_ARGS_test_device_runtimes           := ./$(ASAN_DIR)/test_mock_hip.dylib ./$(ASAN_DIR)/test_mock_cuda.dylib
ASAN_CPU_ARGS_test_engine_hip_mock          := ./$(ASAN_DIR)/test_mock_hip.dylib
ASAN_CPU_ARGS_test_engine_vision_hip        := --mock ./$(ASAN_DIR)/test_mock_hip.dylib
ASAN_CPU_ARGS_test_engine_vision_ws1e_hip   := --mock ./$(ASAN_DIR)/test_mock_hip.dylib
ASAN_CPU_ARGS_test_engine_ws1c_hip          := ./$(ASAN_DIR)/test_mock_hip.dylib
ASAN_CPU_ARGS_test_engine_ws1f_hip          := ./$(ASAN_DIR)/test_mock_hip.dylib
ASAN_CPU_ARGS_test_engine_whisper_hip       := --mock ./$(ASAN_DIR)/test_mock_hip.dylib
ASAN_CPU_ARGS_test_engine_parakeet_hip      := --mock ./$(ASAN_DIR)/test_mock_hip.dylib
ASAN_CPU_ARGS_test_engine_tts_hip           := --mock ./$(ASAN_DIR)/test_mock_hip.dylib
ASAN_CPU_ARGS_test_engine_tts_extra_hip     := --mock ./$(ASAN_DIR)/test_mock_hip.dylib
ASAN_CPU_ARGS_test_engine_audio_vlm_hip     := --mock ./$(ASAN_DIR)/test_mock_hip.dylib
ASAN_CPU_ARGS_test_engine_tts_cloning_hip   := --mock ./$(ASAN_DIR)/test_mock_hip.dylib
ASAN_CPU_ARGS_test_engine_inkling2_hip_mock := ./$(ASAN_DIR)/test_mock_hip.dylib
ASAN_CPU_ARGS_test_engine_scope_hip_mock    := ./$(ASAN_DIR)/test_mock_hip.dylib
ASAN_CPU_ARGS_test_engine_lora_hip          := ./$(ASAN_DIR)/test_mock_hip.dylib
ASAN_CPU_ARGS_test_engine_eagle3_hip        := ./$(ASAN_DIR)/test_mock_hip.dylib ./$(ASAN_DIR)/test_mock_cuda.dylib
ASAN_CPU_ARGS_test_engine_kv_grow_hip       := ./$(ASAN_DIR)/test_mock_hip.dylib ./$(ASAN_DIR)/test_mock_cuda.dylib
ASAN_CPU_ARGS_test_engine_moe_cache_hip     := ./$(ASAN_DIR)/test_mock_hip.dylib ./$(ASAN_DIR)/test_mock_cuda.dylib
ASAN_CPU_ARGS_test_engine_cuda_mock         := ./$(ASAN_DIR)/test_mock_cuda.dylib
ASAN_CPU_ARGS_test_model_session_bootstrap   := ./$(ASAN_DIR)/test_mock_hip.dylib ./$(ASAN_DIR)/test_mock_hip_nomemset.dylib

asan-cpu-run-test_engine_parity-spec-ext:      $(ASAN_DIR)/test_engine_parity
asan-cpu-run-test_engine_parity-spec-mtp:      $(ASAN_DIR)/test_engine_parity
asan-cpu-run-test_engine_parity-core:          $(ASAN_DIR)/test_engine_parity
asan-cpu-run-test_engine_serve-inkling-embed:  $(ASAN_DIR)/test_engine_serve
asan-cpu-run-test_engine_serve-adapters:       $(ASAN_DIR)/test_engine_serve
asan-cpu-run-test_engine_serve-core:           $(ASAN_DIR)/test_engine_serve
asan-cpu-run-test_device_runtimes: $(ASAN_DIR)/test_mock_hip.dylib $(ASAN_DIR)/test_mock_cuda.dylib
asan-cpu-run-test_engine_hip_mock: $(ASAN_DIR)/test_mock_hip.dylib
asan-cpu-run-test_engine_vision_hip: $(ASAN_DIR)/test_mock_hip.dylib
asan-cpu-run-test_engine_vision_ws1e_hip: $(ASAN_DIR)/test_mock_hip.dylib
asan-cpu-run-test_engine_ws1c_hip: $(ASAN_DIR)/test_mock_hip.dylib
asan-cpu-run-test_engine_ws1f_hip: $(ASAN_DIR)/test_mock_hip.dylib
asan-cpu-run-test_engine_whisper_hip: $(ASAN_DIR)/test_mock_hip.dylib
asan-cpu-run-test_engine_parakeet_hip: $(ASAN_DIR)/test_mock_hip.dylib
asan-cpu-run-test_engine_tts_hip: $(ASAN_DIR)/test_mock_hip.dylib
asan-cpu-run-test_engine_tts_extra_hip: $(ASAN_DIR)/test_mock_hip.dylib
asan-cpu-run-test_engine_audio_vlm_hip: $(ASAN_DIR)/test_mock_hip.dylib
asan-cpu-run-test_engine_tts_cloning_hip: $(ASAN_DIR)/test_mock_hip.dylib
asan-cpu-run-test_engine_inkling2_hip_mock: $(ASAN_DIR)/test_mock_hip.dylib
asan-cpu-run-test_engine_scope_hip_mock: $(ASAN_DIR)/test_mock_hip.dylib
asan-cpu-run-test_engine_lora_hip: $(ASAN_DIR)/test_mock_hip.dylib
asan-cpu-run-test_engine_eagle3_hip: $(ASAN_DIR)/test_mock_hip.dylib $(ASAN_DIR)/test_mock_cuda.dylib
asan-cpu-run-test_engine_kv_grow_hip: $(ASAN_DIR)/test_mock_hip.dylib $(ASAN_DIR)/test_mock_cuda.dylib
asan-cpu-run-test_engine_moe_cache_hip: $(ASAN_DIR)/test_mock_hip.dylib $(ASAN_DIR)/test_mock_cuda.dylib
asan-cpu-run-test_engine_cuda_mock: $(ASAN_DIR)/test_mock_cuda.dylib
asan-cpu-run-test_model_session_bootstrap: $(ASAN_DIR)/test_mock_hip.dylib $(ASAN_DIR)/test_mock_hip_nomemset.dylib

$(addprefix asan-cpu-run-,$(ASAN_CPU_UNSHARDED_NAMES)): asan-cpu-run-%: $(ASAN_DIR)/%

.PHONY: test-asan-cpu-bins test-asan-metal-bins run-asan-cpu-tests $(ASAN_CPU_RUN_TARGETS)
test-asan-cpu-bins: $(ASAN_CPU_TEST_BINS)
test-asan-metal-bins: $(ASAN_METAL_TEST_BINS)

# Two-phase build-then-run guarantees all binaries exist before LPT test scheduling starts,
# preventing slow binaries from being deferred behind shorter tests.
test-asan-cpu: check-format-seams check-runtime-seams check-serving-seams check-architecture
	@$(MAKE) --no-print-directory test-asan-cpu-bins
	@$(MAKE) --no-print-directory run-asan-cpu-tests

run-asan-cpu-tests: $(ASAN_CPU_RUN_TARGETS)

$(ASAN_CPU_RUN_TARGETS): asan-cpu-run-%:
	@bin="$(or $(ASAN_CPU_BIN_$*),$*)"; \
	log="$(ASAN_DIR)/.run-$*.log"; \
	t0=$$(date +%s); \
	if ./$(ASAN_DIR)/$$bin $(ASAN_CPU_ARGS_$*) >"$$log" 2>&1; then \
		dt=$$(($$(date +%s) - t0)); \
		rm -f "$$log"; \
		printf '[PASS] %s (%ds)\n' '$*' "$$dt"; \
	else \
		rc=$$?; \
		printf '[FAIL] %s (exit %d)\n' '$*' "$$rc" >&2; \
		cat "$$log" >&2; \
		rm -f "$$log"; \
		exit "$$rc"; \
	fi

test-asan: check-format-seams check-runtime-seams check-serving-seams check-architecture
	@$(MAKE) --no-print-directory test-asan-cpu-bins test-asan-metal-bins
	@$(MAKE) --no-print-directory run-asan-cpu-tests
	@set -e; for bin in $(ASAN_METAL_TEST_BINS); do \
		./$$bin; \
	done
	./$(ASAN_DIR)/test_model_session_bootstrap $(ASAN_CPU_ARGS_test_model_session_bootstrap) --metal

engine-metallib: $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)

engine: build/cinder-infer build/cinder-serve $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)

serve: build/cinder-serve $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)

engine-hsaco: build/engine/r9700_ops.hsaco

$(ENGINE_METAL_EMBED): tools/embed_metal_ops.py $(ENGINE_METAL_KERNEL_SRCS)
	@mkdir -p build/engine
	python3 tools/embed_metal_ops.py --root kernels --entry kernels/metal/metal_ops.metal --output $@

$(ENGINE_METALLIB): $(ENGINE_METAL_KERNEL_SRCS)
	@mkdir -p build/engine
	@if xcrun -f metal >/dev/null 2>&1 && xcrun -f metallib >/dev/null 2>&1 && printf '' | xcrun metal -std=metal3.1 $(MACOS_MIN_FLAG) -x metal -c - -o /dev/null >/dev/null 2>&1; then \
		xcrun metal -std=metal3.1 $(MACOS_MIN_FLAG) -O2 -Wall -Wextra -Werror -Ikernels -c kernels/metal/metal_ops.metal -o build/engine/metal_ops.air && \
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
			xcrun metal -std=metal4.0 -O2 -Wall -Wextra -Werror -Ikernels -c kernels/metal4/metal4_ops.metal -o build/engine/metal4_ops.air && \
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
		-Ikernels kernels/hip/r9700_ops.hip -o $@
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
test-engine-awq-gptq: build/test_engine_awq_gptq
	./build/test_engine_awq_gptq
test-engine-awq-gptq-metal: build/test_engine_awq_gptq_metal
	./build/test_engine_awq_gptq_metal
test-engine-isq: build/test_engine_isq
	./build/test_engine_isq
test-engine-quant-encode: build/test_engine_quant_encode
	./build/test_engine_quant_encode
test-engine-isq-metal: build/test_engine_isq_metal
	./build/test_engine_isq_metal
test-engine-lora: build/test_engine_lora
	./build/test_engine_lora
test-engine-lora-metal: build/test_engine_lora_metal
	./build/test_engine_lora_metal
test-cinder-merge: build/test_cinder_merge
	./build/test_cinder_merge
test-cinder-quantize-safetensors: build/test_cinder_quantize_safetensors
	./build/test_cinder_quantize_safetensors
test-cinder-quantize-gguf: build/test_cinder_quantize_gguf
	./build/test_cinder_quantize_gguf
test-cinder-quantize-cli: build/test_cinder_quantize_cli
	./build/test_cinder_quantize_cli
test-engine-head-screen: build/test_engine_head_screen
	./build/test_engine_head_screen
test-engine-head-screen-metal: build/test_engine_head_screen_metal
	./build/test_engine_head_screen_metal
test-engine-mla: build/test_engine_mla
	./build/test_engine_mla
test-engine-swa-rope: build/test_engine_swa_rope
	./build/test_engine_swa_rope
test-engine-encoder: build/test_engine_encoder
	./build/test_engine_encoder
.PHONY: test-engine-vision-cpu test-engine-vision-ws1e test-engine-vision-server test-engine-vision-ws1e-server
test-engine-vision-cpu: build/test_engine_vision_cpu
	./build/test_engine_vision_cpu

test-engine-vision-ws1e: build/test_engine_vision_ws1e
	./build/test_engine_vision_ws1e

.PHONY: test-engine-video-core
test-engine-video-core: build/test_engine_video_core
	./build/test_engine_video_core

.PHONY: test-engine-audio-decode
test-engine-audio-decode: build/test_engine_audio_decode
	./build/test_engine_audio_decode

.PHONY: test-engine-audio-encode
test-engine-audio-encode: build/test_engine_audio_encode
	./build/test_engine_audio_encode

.PHONY: test-engine-whisper-cpu
test-engine-whisper-cpu: build/test_engine_whisper_cpu
	./build/test_engine_whisper_cpu

.PHONY: test-engine-audio-vlm-cpu
test-engine-audio-vlm-cpu: build/test_engine_audio_vlm_cpu
	./build/test_engine_audio_vlm_cpu

.PHONY: test-engine-parakeet-cpu
test-engine-parakeet-cpu: build/test_engine_parakeet_cpu
	./build/test_engine_parakeet_cpu

.PHONY: test-engine-tts-cpu
test-engine-tts-cpu: build/test_engine_tts_cpu
	./build/test_engine_tts_cpu

.PHONY: test-engine-tts-extra-cpu
test-engine-tts-extra-cpu: build/test_engine_tts_extra_cpu
	./build/test_engine_tts_extra_cpu
.PHONY: test-engine-tts-cloning-cpu
test-engine-tts-cloning-cpu: build/test_engine_tts_cloning_cpu
	./build/test_engine_tts_cloning_cpu

.PHONY: test-engine-tts-cloning-server
test-engine-tts-cloning-server: $(ASAN_DIR)/test_engine_tts_cloning_server
	./$(ASAN_DIR)/test_engine_tts_cloning_server

.PHONY: test-model-session-bootstrap
test-model-session-bootstrap: build/test_model_session_bootstrap build/test_mock_hip.dylib build/test_mock_hip_nomemset.dylib
	./build/test_model_session_bootstrap ./build/test_mock_hip.dylib ./build/test_mock_hip_nomemset.dylib

.PHONY: test-media-ingest
test-media-ingest: build/test_media_ingest
	./build/test_media_ingest

.PHONY: test-server-openai-audio
test-server-openai-audio: build/test_server_openai_audio
	./build/test_server_openai_audio

.PHONY: test-server-output-router
test-server-output-router: build/test_server_output_router
	./build/test_server_output_router

.PHONY: test-engine-whisper-metal
test-engine-whisper-metal: build/test_engine_whisper_metal
	./build/test_engine_whisper_metal

.PHONY: test-engine-parakeet-metal
test-engine-parakeet-metal: build/test_engine_parakeet_metal
	./build/test_engine_parakeet_metal

.PHONY: test-engine-tts-metal
test-engine-tts-metal: build/test_engine_tts_metal
	./build/test_engine_tts_metal

.PHONY: test-engine-tts-extra-metal test-engine-tts-extra-server
test-engine-tts-extra-metal: build/test_engine_tts_extra_metal
	./build/test_engine_tts_extra_metal
test-engine-tts-extra-server: build/test_engine_tts_extra_server
	./build/test_engine_tts_extra_server

.PHONY: test-engine-audio-vlm-metal test-engine-audio-vlm-server
test-engine-audio-vlm-metal: build/test_engine_audio_vlm_metal
	./build/test_engine_audio_vlm_metal
test-engine-audio-vlm-server: build/test_engine_audio_vlm_server
	./build/test_engine_audio_vlm_server
.PHONY: test-engine-tts-cloning-metal
test-engine-tts-cloning-metal: build/test_engine_tts_cloning_metal
	./build/test_engine_tts_cloning_metal
.PHONY: test-engine-whisper-hip
test-engine-whisper-hip: build/test_engine_whisper_hip build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_whisper_hip
.PHONY: test-engine-parakeet-hip
test-engine-parakeet-hip: build/test_engine_parakeet_hip build/test_mock_hip.dylib build/engine/r9700_ops.hsaco
	@if [ "$$CINDER_TEST_LIVE_HIP" = "1" ]; then \
		CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_parakeet_hip; \
	else \
		./build/test_engine_parakeet_hip --mock ./build/test_mock_hip.dylib; \
	fi
.PHONY: test-engine-tts-hip
test-engine-tts-hip: build/test_engine_tts_hip build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_tts_hip
.PHONY: test-engine-tts-extra-hip
test-engine-tts-extra-hip: build/test_engine_tts_extra_hip build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_tts_extra_hip
.PHONY: test-engine-audio-vlm-hip
test-engine-audio-vlm-hip: build/test_engine_audio_vlm_hip build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_audio_vlm_hip

.PHONY: test-engine-tts-cloning-hip
test-engine-tts-cloning-hip: build/test_engine_tts_cloning_hip build/test_mock_hip.dylib build/engine/r9700_ops.hsaco
	./build/test_engine_tts_cloning_hip --mock ./build/test_mock_hip.dylib
	@if [ "$${CINDER_TEST_LIVE_HIP:-0}" = "1" ]; then \
		CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_tts_cloning_hip; \
	fi
.PHONY: test-engine-vision-metal
test-engine-vision-metal: build/test_engine_vision_metal
	./build/test_engine_vision_metal
.PHONY: test-engine-vision-ws1e-metal
test-engine-vision-ws1e-metal: build/test_engine_vision_ws1e_metal
	./build/test_engine_vision_ws1e_metal
.PHONY: test-engine-vision-hip test-engine-vision-ws1e-hip
test-engine-vision-hip: build/test_engine_vision_hip build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_vision_hip

test-engine-vision-ws1e-hip: build/test_engine_vision_ws1e_hip build/test_mock_hip.dylib
	./build/test_engine_vision_ws1e_hip --mock ./build/test_mock_hip.dylib
test-engine-gemma: build/test_engine_gemma
	./build/test_engine_gemma
test-engine-phi4: build/test_engine_phi4
	./build/test_engine_phi4
test-engine-gptoss: build/test_engine_gptoss
	./build/test_engine_gptoss
test-engine-llama4: build/test_engine_llama4
	./build/test_engine_llama4
test-engine-gemma4: build/test_engine_gemma4
	./build/test_engine_gemma4
test-engine-ws1c: build/test_engine_ws1c
	./build/test_engine_ws1c
test-engine-ws1d: build/test_engine_ws1d
	./build/test_engine_ws1d
test-engine-ws1f: build/test_engine_ws1f
	./build/test_engine_ws1f
test-engine-glm5: build/test_engine_glm5
	./build/test_engine_glm5
test-engine-inkling2: build/test_engine_inkling2
	./build/test_engine_inkling2
test-engine-inkling2-metal: build/test_engine_inkling2_metal
	./build/test_engine_inkling2_metal
test-engine-eagle3-metal: build/test_engine_eagle3_metal
	./build/test_engine_eagle3_metal
test-engine-swa-metal: build/test_engine_swa_metal
	./build/test_engine_swa_metal
test-engine-kv-grow-metal: build/test_engine_kv_grow_metal
	./build/test_engine_kv_grow_metal
test-engine-moe-cache-metal: build/test_engine_moe_cache_metal
	./build/test_engine_moe_cache_metal
test-engine-encoder-metal: build/test_engine_encoder_metal
	./build/test_engine_encoder_metal
test-engine-gemma-metal: build/test_engine_gemma_metal
	./build/test_engine_gemma_metal
test-engine-phi4-metal: build/test_engine_phi4_metal
	./build/test_engine_phi4_metal
test-engine-gptoss-metal: build/test_engine_gptoss_metal
	./build/test_engine_gptoss_metal
test-engine-llama4-metal: build/test_engine_llama4_metal
	./build/test_engine_llama4_metal
test-engine-gemma4-metal: build/test_engine_gemma4_metal
	./build/test_engine_gemma4_metal

test-engine-ws1d-metal: build/test_engine_ws1d_metal
	./build/test_engine_ws1d_metal

test-engine-ws1c-metal: build/test_engine_ws1c_metal
	./build/test_engine_ws1c_metal

test-engine-ws1f-metal: build/test_engine_ws1f_metal
	./build/test_engine_ws1f_metal

test-engine-mla-metal: build/test_engine_mla_metal
	./build/test_engine_mla_metal
test-engine-glm5-metal: build/test_engine_glm5_metal
	./build/test_engine_glm5_metal
test-engine-mla-hip: build/test_engine_mla_hip build/engine/r9700_ops.hsaco
	./build/test_engine_mla_hip
test-engine-glm5-hip: build/test_engine_glm5_hip build/engine/r9700_ops.hsaco
	./build/test_engine_glm5_hip
test-engine-swa-hip: build/test_engine_swa_hip build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_swa_hip
test-engine-encoder-hip: build/test_engine_encoder_hip build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_encoder_hip
.PHONY: test-engine-gemma-hip test-engine-gemma4-hip test-engine-ws1d-hip test-engine-ws1c-hip test-engine-ws1f-hip test-engine-phi4-hip test-engine-gptoss-hip test-engine-llama4-hip
test-engine-gemma-hip: build/test_engine_gemma_hip build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_gemma_hip
test-engine-gemma4-hip: build/test_engine_gemma4_hip build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_gemma4_hip
test-engine-ws1d-hip: build/test_engine_ws1d_hip build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_ws1d_hip
test-engine-ws1c-hip: build/test_engine_ws1c_hip build/test_mock_hip.dylib build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_ws1c_hip ./build/test_mock_hip.dylib
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_ws1c_hip
test-engine-ws1f-hip: build/test_engine_ws1f_hip build/test_mock_hip.dylib build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_ws1f_hip ./build/test_mock_hip.dylib
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_ws1f_hip
test-engine-phi4-hip: build/test_engine_phi4_hip build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_phi4_hip
test-engine-gptoss-hip: build/test_engine_gptoss_hip build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_gptoss_hip
test-engine-llama4-hip: build/test_engine_llama4_hip build/engine/r9700_ops.hsaco
	CINDER_HSACO=$(abspath build/engine/r9700_ops.hsaco) ./build/test_engine_llama4_hip
test-engine-moe-grouping: build/test_engine_moe_grouping
	./build/test_engine_moe_grouping

test-engine-prefill-math: build/test_engine_prefill_math
	./build/test_engine_prefill_math

test-engine-draft-hybrid: build/test_engine_draft_hybrid
	./build/test_engine_draft_hybrid

test-engine-calibration: build/test_engine_calibration
	./build/test_engine_calibration

test-engine-calibrate-probe: build/test_engine_calibrate_probe
	./build/test_engine_calibrate_probe

test-spec-drafter: build/test_spec_drafter
	./build/test_spec_drafter

test-engine-dflash2: build/test_engine_dflash2
	./build/test_engine_dflash2

test-engine-dflash2-metal: build/test_engine_dflash2_metal
	./build/test_engine_dflash2_metal

test-engine-eagle3: build/test_engine_eagle3
	./build/test_engine_eagle3

test-engine-eagle3-e2e: build/test_engine_eagle3_e2e
	./build/test_engine_eagle3_e2e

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

test-engine-lora-hip: build/test_engine_lora_hip build/test_mock_hip.dylib
	./build/test_engine_lora_hip ./build/test_mock_hip.dylib

test-engine-eagle3-hip: build/test_engine_eagle3_hip build/test_mock_hip.dylib build/test_mock_cuda.dylib
	./build/test_engine_eagle3_hip ./build/test_mock_hip.dylib
	./build/test_engine_eagle3_hip ./build/test_mock_cuda.dylib

test-engine-kv-grow-hip: build/test_engine_kv_grow_hip build/test_mock_hip.dylib build/test_mock_cuda.dylib
	./build/test_engine_kv_grow_hip ./build/test_mock_hip.dylib ./build/test_mock_cuda.dylib

test-engine-moe-cache-hip: build/test_engine_moe_cache_hip build/test_mock_hip.dylib build/test_mock_cuda.dylib
	./build/test_engine_moe_cache_hip ./build/test_mock_hip.dylib ./build/test_mock_cuda.dylib

test-engine-cuda-mock: build/test_engine_cuda_mock build/test_mock_cuda.dylib
	./build/test_engine_cuda_mock ./build/test_mock_cuda.dylib

test-engine-serve: build/test_engine_serve
	./build/test_engine_serve
test-engine-lora-serve: build/test_engine_lora_serve
	./build/test_engine_lora_serve
test-engine-rerank: build/test_engine_rerank
	./build/test_engine_rerank

test-engine-vision-server: build/test_engine_vision_server
	./build/test_engine_vision_server
test-engine-vision-ws1e-server: build/test_engine_vision_ws1e_server
	./build/test_engine_vision_ws1e_server
.PHONY: test-engine-ws1c-server
test-engine-ws1c-server: build/test_engine_ws1c_server
	./build/test_engine_ws1c_server

.PHONY: test-engine-ws1f-server
test-engine-ws1f-server: build/test_engine_ws1f_server
	./build/test_engine_ws1f_server

test-engine-audio-server: build/test_engine_audio_server
	./build/test_engine_audio_server

test-engine-parakeet-server: build/test_engine_parakeet_server
	./build/test_engine_parakeet_server

test-engine-ollama: build/test_engine_ollama
	./build/test_engine_ollama

test-server-idle-release: build/test_server_idle_release
	./build/test_server_idle_release

test-engine-grammar: build/test_engine_grammar
	./build/test_engine_grammar

.PHONY: test-grammar-gbnf test-responses-store test-prediction-cursor
test-grammar-gbnf: build/test_grammar_gbnf
	./build/test_grammar_gbnf

test-responses-store: build/test_responses_store
	./build/test_responses_store

test-prediction-cursor: build/test_prediction_cursor
	./build/test_prediction_cursor

test-engine-jinja: build/test_engine_jinja
	./build/test_engine_jinja

.PHONY: test-net-socket
test-net-socket: build/test_net_socket
	./build/test_net_socket

.PHONY: test-http-transport
test-http-transport: build/test_http_transport
	./build/test_http_transport

.PHONY: test-engine-sampling
test-engine-sampling: build/test_engine_sampling
	./build/test_engine_sampling

# Release engine object pattern rules (with automatic -MMD -MP header dependencies).
$(ENGINE_OBJ_DIR)/%.o: src/base/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/core/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/quant/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/formats/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/text/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/fit/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/backend/common/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/backend/cpu/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/backend/hip/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/backend/hip/quant/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/vision/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/audio/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/audio/audio_vlm/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/stt/whisper/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/stt/parakeet/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/tts/core/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/tts/kokoro/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/tts/orpheus/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/tts/qwen3/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/tts/snac/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/inkling2/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/runtime/scheduler/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/runtime/cache/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/runtime/spec/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/runtime/calibrate/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/runtime/session/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/scope/store/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/scope/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/server/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/server/routes/%.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/main.o: apps/cinder-infer/main.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/serve_main.o: apps/cinder-serve/serve_main.cpp | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/server_ollama.o: src/server/routes/server_ollama.cpp $(CINDER_VERSION_STAMP) | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(CINDER_VERSION_FLAG) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/backend/metal/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/backend/metal/quant/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/vision/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/audio/audio_vlm/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/stt/whisper/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/stt/parakeet/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/tts/core/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/tts/kokoro/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/tts/snac/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/modalities/inkling2/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/%.o: src/runtime/calibrate/%.mm $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/vision_image.o: src/modalities/vision/vision_image.mm | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/vision_video.o: src/modalities/vision/vision_video.mm | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/audio_decode.o: src/modalities/audio/audio_decode.mm | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/audio_encode.o: src/modalities/audio/audio_encode.mm | check-macrdna-sdk
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) -ObjC++ -fno-objc-arc $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

-include $(ENGINE_DEPS)

build/cinder-infer: $(ENGINE_CORE_OBJS) $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/main.o | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_CORE_OBJS) $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/main.o \
		$(MACRDNA_METAL_LDFLAGS) -Wl,-rpath,@executable_path/../../lib $(MACOS_HEADERPAD_FLAG) \
		-framework Metal $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"

build/cinder-serve: $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(ENGINE_OBJ_DIR)/serve_main.o | check-macrdna-sdk
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(ENGINE_OBJ_DIR)/serve_main.o \
		$(MACRDNA_METAL_LDFLAGS) -Wl,-rpath,@executable_path/../../lib $(MACOS_HEADERPAD_FLAG) \
		-framework Metal $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_vision_cpu: tests/test_engine_vision_cpu.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/snapshot_disk_codec.o $(ENGINE_OBJ_DIR)/backend_cpu.o $(ENGINE_OBJ_DIR)/prefix_disk_store.o $(ENGINE_OBJ_DIR)/vision_image.o $(ENGINE_OBJ_DIR)/vision_cpu.o $(ENGINE_OBJ_DIR)/vision_embed_cache.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_vision_cpu.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -lpthread -o $@

build/test_engine_vision_ws1e: tests/test_engine_vision_ws1e.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/snapshot_disk_codec.o $(ENGINE_OBJ_DIR)/backend_cpu.o $(ENGINE_OBJ_DIR)/prefix_disk_store.o $(ENGINE_OBJ_DIR)/vision_image.o $(ENGINE_OBJ_DIR)/vision_cpu.o $(ENGINE_OBJ_DIR)/vision_embed_cache.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_vision_ws1e.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_video_core: tests/test_engine_video_core.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/snapshot_disk_codec.o $(ENGINE_OBJ_DIR)/backend_cpu.o $(ENGINE_OBJ_DIR)/prefix_disk_store.o $(ENGINE_OBJ_DIR)/vision_image.o $(ENGINE_OBJ_DIR)/vision_cpu.o $(ENGINE_OBJ_DIR)/vision_embed_cache.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_video_core.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_audio_decode: tests/test_engine_audio_decode.mm $(ENGINE_OBJ_DIR)/audio_decode.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) -ObjC++ -fno-objc-arc $(ENGINE_CXXFLAGS) tests/test_engine_audio_decode.mm $(ENGINE_OBJ_DIR)/audio_decode.o \
		$(ENGINE_AUDIO_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_audio_encode: tests/test_engine_audio_encode.mm $(ENGINE_OBJ_DIR)/audio_encode.o $(ENGINE_OBJ_DIR)/audio_encode_pcm.o $(ENGINE_OBJ_DIR)/audio_decode.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) -ObjC++ -fno-objc-arc $(ENGINE_CXXFLAGS) tests/test_engine_audio_encode.mm $(filter %.o,$^) \
		$(ENGINE_AUDIO_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_whisper_cpu: tests/test_engine_whisper_cpu.cpp $(ENGINE_STORE_OBJS) $(ENGINE_WHISPER_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_whisper_cpu.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lz -lpthread -o $@
	@echo "Built $@"

build/test_engine_audio_vlm_cpu: tests/test_engine_audio_vlm_cpu.cpp $(ENGINE_STORE_OBJS) $(ENGINE_AUDIO_VLM_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_audio_vlm_cpu.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

build/test_engine_parakeet_cpu: tests/test_engine_parakeet_cpu.cpp $(ENGINE_STORE_OBJS) $(ENGINE_PARAKEET_CPU_OBJS) $(ENGINE_OBJ_DIR)/whisper_model.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_parakeet_cpu.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lz -lpthread -o $@
	@echo "Built $@"

build/test_engine_tts_cpu: tests/test_engine_tts_cpu.cpp $(ENGINE_STORE_OBJS) $(ENGINE_TTS_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_tts_cpu.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_tts_extra_cpu: tests/test_engine_tts_extra_cpu.cpp $(ENGINE_STORE_OBJS) $(ENGINE_TTS_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_tts_extra_cpu.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_tts_cloning_cpu: tests/test_engine_tts_cloning_cpu.cpp $(ENGINE_STORE_OBJS) $(ENGINE_TTS_CPU_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_tts_cloning_cpu.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_whisper_metal: tests/test_engine_whisper_metal.cpp $(ENGINE_STORE_OBJS) $(ENGINE_WHISPER_CPU_OBJS) $(ENGINE_OBJ_DIR)/whisper_metal.o $(ENGINE_METAL_RUNTIME_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_whisper_metal.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lz -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_parakeet_metal: tests/test_engine_parakeet_metal.cpp $(ENGINE_STORE_OBJS) $(ENGINE_PARAKEET_CPU_OBJS) $(ENGINE_OBJ_DIR)/parakeet_metal.o $(ENGINE_METAL_RUNTIME_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_parakeet_metal.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lz -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_tts_metal: tests/test_engine_tts_metal.cpp $(ENGINE_STORE_OBJS) $(ENGINE_TTS_CPU_OBJS) $(ENGINE_OBJ_DIR)/tts_metal.o $(ENGINE_METAL_RUNTIME_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_tts_metal.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_tts_extra_metal: tests/test_engine_tts_extra_metal.cpp $(ENGINE_STORE_OBJS) $(ENGINE_TTS_CPU_OBJS) $(ENGINE_OBJ_DIR)/snac_decoder_metal.o $(ENGINE_OBJ_DIR)/kokoro_metal.o $(ENGINE_METAL_RUNTIME_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_tts_extra_metal.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_tts_extra_server: tests/test_engine_tts_extra_server.mm $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o $(CLI_OBJ_DIR)/cinder_router.o $(CLI_OBJ_DIR)/cinder_ollama_store.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_speak.o $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_tts_extra_server.mm $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o \
		$(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o \
		$(CLI_OBJ_DIR)/cinder_router.o $(CLI_OBJ_DIR)/cinder_ollama_store.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_speak.o \
		$(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_audio_vlm_metal: tests/test_engine_audio_vlm_metal.cpp $(ENGINE_STORE_OBJS) $(ENGINE_AUDIO_VLM_CPU_OBJS) $(ENGINE_OBJ_DIR)/audio_vlm_metal.o $(ENGINE_METAL_RUNTIME_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_audio_vlm_metal.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_audio_vlm_server: tests/test_engine_audio_vlm_server.mm $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_audio_vlm_server.mm $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_tts_cloning_metal: tests/test_engine_tts_cloning_metal.cpp $(ENGINE_STORE_OBJS) $(ENGINE_TTS_CPU_OBJS) $(ENGINE_OBJ_DIR)/tts_metal.o $(ENGINE_METAL_RUNTIME_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_tts_cloning_metal.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_whisper_hip: tests/test_engine_whisper_hip.cpp tests/mock_hip.h src/modalities/stt/whisper/whisper_backend.h $(ENGINE_STORE_OBJS) $(ENGINE_WHISPER_CPU_OBJS) $(ENGINE_OBJ_DIR)/whisper_hip.o $(ENGINE_HIP_RUNTIME_OBJ) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_whisper_hip.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lz -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_parakeet_hip: tests/test_engine_parakeet_hip.cpp tests/mock_hip.h src/modalities/stt/parakeet/parakeet_backend.h src/core/parakeet_config.h $(ENGINE_STORE_OBJS) $(ENGINE_PARAKEET_CPU_OBJS) $(ENGINE_OBJ_DIR)/parakeet_hip.o $(ENGINE_HIP_RUNTIME_OBJ) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_parakeet_hip.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lz -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_tts_hip: tests/test_engine_tts_hip.cpp tests/mock_hip.h src/modalities/tts/core/tts_backend.h $(ENGINE_STORE_OBJS) $(ENGINE_TTS_CPU_OBJS) $(ENGINE_OBJ_DIR)/tts_hip.o $(ENGINE_HIP_RUNTIME_OBJ) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_tts_hip.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_tts_extra_hip: tests/test_engine_tts_extra_hip.cpp tests/mock_hip.h src/modalities/tts/snac/snac_decoder_backend.h src/modalities/tts/kokoro/kokoro_backend.h $(ENGINE_STORE_OBJS) $(ENGINE_TTS_CPU_OBJS) $(ENGINE_OBJ_DIR)/snac_decoder_hip.o $(ENGINE_OBJ_DIR)/kokoro_hip.o $(ENGINE_HIP_RUNTIME_OBJ) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_tts_extra_hip.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_audio_vlm_hip: tests/test_engine_audio_vlm_hip.cpp tests/mock_hip.h src/modalities/audio/audio_vlm/audio_vlm_backend.h $(ENGINE_STORE_OBJS) $(ENGINE_AUDIO_VLM_CPU_OBJS) $(ENGINE_OBJ_DIR)/audio_vlm_hip.o $(ENGINE_HIP_RUNTIME_OBJ) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_audio_vlm_hip.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_tts_cloning_hip: tests/test_engine_tts_cloning_hip.cpp tests/mock_hip.h src/modalities/tts/core/tts_backend.h $(ENGINE_STORE_OBJS) $(ENGINE_TTS_CPU_OBJS) $(ENGINE_OBJ_DIR)/tts_hip.o $(ENGINE_HIP_RUNTIME_OBJ) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_tts_cloning_hip.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_vision_metal: tests/test_engine_vision_metal.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_vision_metal.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
build/test_engine_vision_ws1e_metal: tests/test_engine_vision_ws1e_metal.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_vision_ws1e_metal.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_vision_hip: tests/test_engine_vision_hip.cpp tests/mock_hip.h src/modalities/vision/vision_backend.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_vision_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate $(ENGINE_VISION_LDFLAGS) -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_vision_ws1e_hip: tests/test_engine_vision_ws1e_hip.cpp tests/mock_hip.h src/modalities/vision/vision_backend.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_vision_ws1e_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation -framework Accelerate $(ENGINE_VISION_LDFLAGS) -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_gguf: tests/test_engine_gguf.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_gguf.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_mlx: tests/test_engine_mlx.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_mlx.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_fp8: tests/test_engine_fp8.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_fp8.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_fp4: tests/test_engine_fp4.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_fp4.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_awq_gptq: tests/test_engine_awq_gptq.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_awq_gptq.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_isq: tests/test_engine_isq.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_isq.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_quant_encode: tests/test_engine_quant_encode.cpp $(ENGINE_STORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_quant_encode.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_lora: tests/test_engine_lora.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_lora.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_compressed_tensors: tests/test_engine_compressed_tensors.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_compressed_tensors.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_exl3: tests/test_engine_exl3.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_exl3.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_fitq: tests/test_engine_fitq.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_fitq.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"
build/test_engine_head_screen: tests/test_engine_head_screen.cpp $(ENGINE_STORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_head_screen.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"
build/test_engine_encoder: tests/test_engine_encoder.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_encoder.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"
build/test_engine_mla: tests/test_engine_mla.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_mla.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_swa_rope: tests/test_engine_swa_rope.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_swa_rope.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_gemma: tests/test_engine_gemma.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_gemma.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_phi4: tests/test_engine_phi4.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_phi4.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_gptoss: tests/test_engine_gptoss.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_gptoss.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_llama4: tests/test_engine_llama4.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_llama4.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_gemma4: tests/test_engine_gemma4.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_gemma4.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_ws1c: tests/test_engine_ws1c.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_ws1c.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_ws1d: tests/test_engine_ws1d.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_ws1d.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_ws1f: tests/test_engine_ws1f.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_ws1f.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_swa_hip: tests/test_engine_swa_hip.cpp $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_swa_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_encoder_hip: tests/test_engine_encoder_hip.cpp $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_encoder_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_gemma_hip: tests/test_engine_gemma_hip.cpp $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_gemma_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_gemma4_hip: tests/test_engine_gemma4_hip.cpp $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_gemma4_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_ws1d_hip: tests/test_engine_ws1d_hip.cpp $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_ws1d_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_ws1c_hip: tests/test_engine_ws1c_hip.cpp tests/mock_hip.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_ws1c_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_ws1f_hip: tests/test_engine_ws1f_hip.cpp tests/mock_hip.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_ws1f_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_phi4_hip: tests/test_engine_phi4_hip.cpp $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_phi4_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_gptoss_hip: tests/test_engine_gptoss_hip.cpp $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_gptoss_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_llama4_hip: tests/test_engine_llama4_hip.cpp $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_llama4_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_glm5: tests/test_engine_glm5.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_glm5.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_metal_quant: tests/test_engine_metal_quant.mm $(ENGINE_OBJ_DIR)/metal_quant_ops.o $(ENGINE_OBJ_DIR)/metal_quant_exl3.o $(ENGINE_OBJ_DIR)/metal_quant_fp4.o $(ENGINE_OBJ_DIR)/metal_quant_fitq.o $(ENGINE_OBJ_DIR)/metal_quant_awq_gptq.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/quant_fitq.o $(ENGINE_OBJ_DIR)/quant_awq_gptq.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/log.o $(ENGINE_OBJ_DIR)/json.o $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_metal_quant.mm $(ENGINE_OBJ_DIR)/metal_quant_ops.o $(ENGINE_OBJ_DIR)/metal_quant_exl3.o $(ENGINE_OBJ_DIR)/metal_quant_fp4.o $(ENGINE_OBJ_DIR)/metal_quant_fitq.o $(ENGINE_OBJ_DIR)/metal_quant_awq_gptq.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/quant_fitq.o $(ENGINE_OBJ_DIR)/quant_awq_gptq.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/log.o $(ENGINE_OBJ_DIR)/json.o \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_awq_gptq_metal: tests/test_engine_awq_gptq_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_awq_gptq_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_isq_metal: tests/test_engine_isq_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_isq_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_lora_metal: tests/test_engine_lora_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_lora_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_head_screen_metal: tests/test_engine_head_screen_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_head_screen_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_fp8_metal: tests/test_engine_fp8_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_fp8_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_fp4_metal: tests/test_engine_fp4_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_fp4_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_exl3_metal: tests/test_engine_exl3_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_exl3_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_fitq_metal: tests/test_engine_fitq_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_fitq_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_inkling2_metal: tests/test_engine_inkling2_metal.mm tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_inkling2_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_encoder_metal: tests/test_engine_encoder_metal.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_encoder_metal.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_swa_metal: tests/test_engine_swa_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_swa_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_kv_grow_metal: tests/test_engine_kv_grow_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_kv_grow_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_moe_cache_metal: tests/test_engine_moe_cache_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_moe_cache_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_gemma_metal: tests/test_engine_gemma_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_gemma_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_phi4_metal: tests/test_engine_phi4_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_phi4_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_gptoss_metal: tests/test_engine_gptoss_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_gptoss_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_llama4_metal: tests/test_engine_llama4_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_llama4_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_gemma4_metal: tests/test_engine_gemma4_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_gemma4_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_ws1d_metal: tests/test_engine_ws1d_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_ws1d_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_ws1c_metal: tests/test_engine_ws1c_metal.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_ws1c_metal.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_ws1f_metal: tests/test_engine_ws1f_metal.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_ws1f_metal.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_mla_metal: tests/test_engine_mla_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_mla_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_glm5_metal: tests/test_engine_glm5_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_glm5_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_mla_hip: tests/test_engine_mla_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) -DCINDER_LIVE_HIP_TEST=1 tests/test_engine_mla_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_glm5_hip: tests/test_engine_glm5_metal.mm $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) -DCINDER_LIVE_HIP_TEST=1 tests/test_engine_glm5_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_kernel_gate: tests/test_engine_kernel_gate.mm src/core/moe_grouping.h src/backend/common/backend.h src/backend/metal/quant/metal_quant_ops.h src/backend/hip/quant/hip_quant_ops.h kernels/shared/metal_params.h src/quant/quant_format.h src/quant/quant_exl3.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_kernel_gate.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_moe_grouping: tests/test_engine_moe_grouping.cpp src/core/moe_grouping.h src/backend/common/backend.h src/fit/cli_options.h src/runtime/scheduler/scheduler.h src/core/scope_types.h $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_moe_grouping.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_engine_prefill_math: tests/test_engine_prefill_math.cpp src/core/prefill_kernels.h src/backend/common/kv_block_pool.h
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_prefill_math.cpp -o $@
	@echo "Built $@"

build/test_engine_draft_hybrid: tests/test_engine_draft_hybrid.cpp src/runtime/spec/draft_hybrid.h $(ENGINE_OBJ_DIR)/draft_hybrid.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_draft_hybrid.cpp $(ENGINE_OBJ_DIR)/draft_hybrid.o -o $@
	@echo "Built $@"

build/test_engine_spec_adaptive: tests/test_engine_spec_adaptive.cpp tests/mini_gguf.h src/runtime/spec/spec_adaptive.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_spec_adaptive.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_verify_batched: tests/test_engine_verify_batched.cpp tests/mini_gguf.h src/backend/common/backend.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_verify_batched.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_multislot_spec: tests/test_engine_multislot_spec.cpp tests/mini_gguf.h src/runtime/scheduler/scheduler.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_multislot_spec.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

.PHONY: test-engine-ws6a test-engine-server-ws6a
test-engine-ws6a: build/test_engine_ws6a
	./build/test_engine_ws6a --cpu-only

test-engine-server-ws6a: build/test_engine_server_ws6a
	./build/test_engine_server_ws6a --cpu-only

build/test_engine_server_ws6a: tests/test_engine_server_ws6a.cpp tests/mini_gguf.h src/server/server.h $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_server_ws6a.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_ws6a: tests/test_engine_ws6a.cpp tests/mini_gguf.h src/runtime/scheduler/scheduler.h src/runtime/cache/prefix_cache.h src/runtime/cache/prefix_disk_store.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_ws6a.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_calibration: tests/test_engine_calibration.cpp src/fit/calibration.h src/fit/cli_options.h src/fit/model_fit.h src/runtime/scheduler/scheduler.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_calibration.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_calibrate_probe: tests/test_engine_calibrate_probe.cpp tests/mini_gguf.h src/runtime/calibrate/calibrate_probe.h src/fit/calibration.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_calibrate_probe.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_spec_drafter: tests/test_spec_drafter.cpp src/runtime/spec/spec_drafter.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_spec_drafter.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_scheduler_topology: tests/test_scheduler_topology.cpp src/runtime/scheduler/scheduler_topology.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_scheduler_topology.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

test-scheduler-topology: build/test_scheduler_topology
	./build/test_scheduler_topology

build/test_engine_dflash2: tests/test_engine_dflash2.cpp tests/mini_gguf.h src/formats/dflash2_model.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_dflash2.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_dflash2_metal: tests/test_engine_dflash2_metal.mm tests/mini_gguf.h src/formats/dflash2_model.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_dflash2_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_eagle3: tests/test_engine_eagle3.cpp tests/mini_gguf.h src/formats/eagle3_model.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_eagle3.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_eagle3_e2e: tests/test_engine_eagle3_e2e.cpp tests/mini_gguf.h src/formats/eagle3_model.h src/runtime/scheduler/scheduler.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_eagle3_e2e.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_eagle3_metal: tests/test_engine_eagle3_metal.mm tests/mini_gguf.h src/formats/eagle3_model.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_eagle3_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_kv_pool: tests/test_engine_kv_pool.cpp $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_kv_pool.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_batch: tests/test_engine_batch.cpp tests/mini_gguf.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_batch.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_scope: tests/test_engine_scope.cpp tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_scope.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_scope_metal: tests/test_engine_scope_metal.mm tests/inkling2_synth.h $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/scope_fit.o $(ENGINE_OBJ_DIR)/scope_jobs.o $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_scope_metal.mm $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/scope_fit.o $(ENGINE_OBJ_DIR)/scope_jobs.o $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_scope_steer_metal: tests/test_engine_scope_steer_metal.mm tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_scope_steer_metal.mm $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_scope_capture: tests/test_scope_capture.cpp src/backend/common/scope_capture.h $(ENGINE_OBJ_DIR)/scope_capture.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_scope_capture.cpp $(ENGINE_OBJ_DIR)/scope_capture.o -o $@
	@echo "Built $@"
test-scope-capture: build/test_scope_capture
	./build/test_scope_capture

build/test_snapshot_disk_codec: tests/test_snapshot_disk_codec.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/snapshot_disk_codec.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_snapshot_disk_codec.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"
.PHONY: test-snapshot-disk-codec test-prefix-disk-store test-engine-kv-swap
test-snapshot-disk-codec: build/test_snapshot_disk_codec
	./build/test_snapshot_disk_codec

build/test_prefix_disk_store: tests/test_prefix_disk_store.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/snapshot_disk_codec.o $(ENGINE_OBJ_DIR)/prefix_disk_store.o $(ENGINE_OBJ_DIR)/prefix_cache.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_prefix_disk_store.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"
test-prefix-disk-store: build/test_prefix_disk_store
	./build/test_prefix_disk_store

build/test_engine_kv_swap: tests/test_engine_kv_swap.cpp $(ENGINE_OBJ_DIR)/snapshot_disk_codec.o $(ENGINE_OBJ_DIR)/prefix_disk_store.o $(ENGINE_OBJ_DIR)/kv_swap_store.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_kv_swap.cpp $(filter %.o,$^) \
		-lpthread -o $@
	@echo "Built $@"
test-engine-kv-swap: build/test_engine_kv_swap
	./build/test_engine_kv_swap

build/test_scope_store: tests/test_scope_store.cpp $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_scope_store.cpp $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
build/test_scope_steer: tests/test_scope_steer.cpp tests/inkling2_synth.h $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_scope_steer.cpp $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
test-scope-steer: build/test_scope_steer
	./build/test_scope_steer
build/test_scope_jobs: tests/test_scope_jobs.cpp tests/inkling2_synth.h $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/scope_fit.o $(ENGINE_OBJ_DIR)/scope_jobs.o $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_scope_jobs.cpp $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/scope_fit.o $(ENGINE_OBJ_DIR)/scope_jobs.o $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
test-scope-jobs: build/test_scope_jobs
	./build/test_scope_jobs
build/test_engine_inkling2: tests/test_engine_inkling2.cpp tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(ENGINE_METALLIB) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_inkling2.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_parity: tests/test_engine_parity.cpp $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_parity.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_model_session_bootstrap: tests/test_model_session_bootstrap.cpp $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_model_session_bootstrap.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

build/test_media_ingest: tests/test_media_ingest.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/vision_image.o $(ENGINE_OBJ_DIR)/vision_video.o $(ENGINE_OBJ_DIR)/audio_decode.o $(ENGINE_OBJ_DIR)/media_ingest.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_media_ingest.cpp $(filter %.o,$^) \
		$(ENGINE_VISION_LDFLAGS) $(ENGINE_AUDIO_LDFLAGS) -lpthread -o $@

build/test_server_openai_audio: tests/test_server_openai_audio.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/vision_image.o $(ENGINE_OBJ_DIR)/vision_video.o $(ENGINE_OBJ_DIR)/audio_decode.o $(ENGINE_OBJ_DIR)/audio_encode_pcm.o $(ENGINE_OBJ_DIR)/media_ingest.o $(ENGINE_OBJ_DIR)/grammar.o $(ENGINE_OBJ_DIR)/tool_call.o $(ENGINE_OBJ_DIR)/thinking_budget.o $(ENGINE_OBJ_DIR)/tts_voice_cache.o $(ENGINE_OBJ_DIR)/whisper_model.o $(ENGINE_OBJ_DIR)/server_responses.o $(ENGINE_OBJ_DIR)/server_openai.o $(ENGINE_OBJ_DIR)/server_audio.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_server_openai_audio.cpp $(filter %.o,$^) \
		$(ENGINE_VISION_LDFLAGS) $(ENGINE_AUDIO_LDFLAGS) -lpthread -o $@

build/test_server_output_router: tests/test_server_output_router.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/vision_image.o $(ENGINE_OBJ_DIR)/vision_video.o $(ENGINE_OBJ_DIR)/audio_decode.o $(ENGINE_OBJ_DIR)/media_ingest.o $(ENGINE_OBJ_DIR)/grammar.o $(ENGINE_OBJ_DIR)/tool_call.o $(ENGINE_OBJ_DIR)/thinking_budget.o $(ENGINE_OBJ_DIR)/server_responses.o $(ENGINE_OBJ_DIR)/server_openai.o $(ENGINE_OBJ_DIR)/server_anthropic.o $(ENGINE_OBJ_DIR)/server_ollama.o $(ENGINE_OBJ_DIR)/server_output_router.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_server_output_router.cpp $(filter %.o,$^) \
		$(ENGINE_VISION_LDFLAGS) $(ENGINE_AUDIO_LDFLAGS) -lpthread -o $@

build/test_engine_serve: tests/test_engine_serve.cpp tests/inkling2_synth.h src/base/model_alias.h $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_serve.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_server_logging: tests/test_engine_server_logging.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_server_logging.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_lora_serve: tests/test_engine_lora_serve.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_lora_serve.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_rerank: tests/test_engine_rerank.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o $(CLI_OBJ_DIR)/cinder_router.o $(CLI_OBJ_DIR)/cinder_ollama_store.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_http_client.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_rerank.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o \
		$(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o \
		$(CLI_OBJ_DIR)/cinder_router.o $(CLI_OBJ_DIR)/cinder_ollama_store.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_http_client.o \
		$(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) \
		-framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_vision_server: tests/test_engine_vision_server.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_chat.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_vision_server.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_chat.o \
		$(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
build/test_engine_vision_ws1e_server: tests/test_engine_vision_ws1e_server.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_vision_ws1e_server.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
build/test_engine_ws1c_server: tests/test_engine_ws1c_server.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_ws1c_server.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
build/test_engine_ws1f_server: tests/test_engine_ws1f_server.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_ws1f_server.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) $(ENGINE_VISION_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
build/test_engine_audio_server: tests/test_engine_audio_server.mm $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o $(CLI_OBJ_DIR)/cinder_router.o $(CLI_OBJ_DIR)/cinder_ollama_store.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_transcribe.o $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_audio_server.mm $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o $(CLI_OBJ_DIR)/cinder_router.o $(CLI_OBJ_DIR)/cinder_ollama_store.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_transcribe.o \
		$(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
build/test_engine_parakeet_server: tests/test_engine_parakeet_server.mm $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o $(CLI_OBJ_DIR)/cinder_router.o $(CLI_OBJ_DIR)/cinder_ollama_store.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_transcribe.o $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_engine_parakeet_server.mm $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o $(CLI_OBJ_DIR)/cinder_router.o $(CLI_OBJ_DIR)/cinder_ollama_store.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_transcribe.o \
		$(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
build/test_engine_ollama: tests/test_engine_ollama.cpp tests/scripted_qwen3_synth.h $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_ollama.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
build/test_gpu_watchdog: tests/test_gpu_watchdog.cpp $(ENGINE_OBJ_DIR)/gpu_watchdog.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_gpu_watchdog.cpp $(ENGINE_OBJ_DIR)/gpu_watchdog.o -lpthread -o $@
	@echo "Built $@"
build/test_server_idle_release: tests/test_server_idle_release.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_server_idle_release.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
build/test_scope_live: tests/test_scope_live.cpp $(ENGINE_OBJ_DIR)/scope_live.o $(ENGINE_OBJ_DIR)/scope_lens.o $(ENGINE_STORE_OBJS)
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) -framework Accelerate -lpthread -o $@
	@echo "Built $@"

build/test_scope_server: tests/test_scope_server.cpp tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) build/cinder-infer | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_scope_server.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_grammar: tests/test_engine_grammar.cpp tests/test_engine_grammar_golden.inc $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/grammar.o $(ENGINE_OBJ_DIR)/tool_call.o $(ENGINE_OBJ_DIR)/tool_call_grammar.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_grammar.cpp $(filter %.o,$^) -o $@
	@echo "Built $@"

build/test_grammar_gbnf: tests/test_grammar_gbnf.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/grammar.o $(ENGINE_OBJ_DIR)/grammar_gbnf.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_grammar_gbnf.cpp $(filter %.o,$^) -o $@
	@echo "Built $@"

build/test_responses_store: tests/test_responses_store.cpp $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/responses_store.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_responses_store.cpp $(filter %.o,$^) -lpthread -o $@
	@echo "Built $@"

build/test_prediction_cursor: tests/test_prediction_cursor.cpp $(ENGINE_OBJ_DIR)/prediction_cursor.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_prediction_cursor.cpp $(filter %.o,$^) -o $@
	@echo "Built $@"

build/test_engine_jinja: tests/test_engine_jinja.cpp $(ENGINE_STORE_OBJS)
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_jinja.cpp $(filter %.o,$^) -o $@
	@echo "Built $@"

build/test_net_socket: tests/test_net_socket.cpp $(ENGINE_OBJ_DIR)/net_socket.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_net_socket.cpp $(filter %.o,$^) -lpthread -o $@
	@echo "Built $@"

build/test_http_transport: tests/test_http_transport.cpp $(ENGINE_OBJ_DIR)/http_transport.o $(ENGINE_OBJ_DIR)/net_socket.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_http_transport.cpp $(filter %.o,$^) -lpthread -o $@
	@echo "Built $@"

build/test_engine_sampling: tests/test_engine_sampling.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/sampling.o $(ENGINE_OBJ_DIR)/thinking_budget.o $(ENGINE_OBJ_DIR)/grammar.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_sampling.cpp $(filter %.o,$^) -o $@
	@echo "Built $@"

build/test_mock_hip.dylib: tests/mock_hip.c tests/mock_hip.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) -fPIC -dynamiclib tests/mock_hip.c -o $@
	@echo "Built $@"

build/test_mock_hip_nomemset.dylib: tests/mock_hip.c tests/mock_hip.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) -fPIC -dynamiclib -DMOCK_HIP_NO_MEMSET tests/mock_hip.c -o $@
	@echo "Built $@"

ENGINE_DEVICE_RUNTIME_MODALITY_OBJS := \
	$(ENGINE_OBJ_DIR)/vision_cpu.o \
	$(ENGINE_OBJ_DIR)/vision_hip.o \
	$(ENGINE_AUDIO_VLM_CPU_OBJS) \
	$(ENGINE_OBJ_DIR)/audio_vlm_hip.o \
	$(ENGINE_WHISPER_CPU_OBJS) \
	$(ENGINE_OBJ_DIR)/whisper_hip.o \
	$(ENGINE_PARAKEET_CPU_OBJS) \
	$(ENGINE_OBJ_DIR)/parakeet_hip.o \
	$(ENGINE_TTS_CPU_OBJS) \
	$(ENGINE_OBJ_DIR)/tts_hip.o \
	$(ENGINE_OBJ_DIR)/kokoro_hip.o \
	$(ENGINE_OBJ_DIR)/snac_decoder_hip.o

build/test_device_runtimes: tests/test_device_runtimes.cpp tests/mini_gguf.h tests/mock_hip.h tests/mock_cuda.h src/backend/hip/hip_runtime.h src/formats/weight_materializer.h src/quant/quant_format.h $(ENGINE_STORE_OBJS) $(ENGINE_HIP_RUNTIME_OBJ) $(ENGINE_DEVICE_RUNTIME_MODALITY_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_device_runtimes.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lz -lpthread -ldl -o $@
	@echo "Built $@"

build/test_metal_runtime: tests/test_metal_runtime.mm src/backend/metal/metal_runtime.h src/backend/metal/metal_residency.h $(ENGINE_METAL_RUNTIME_OBJS) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_OBJCXXFLAGS) tests/test_metal_runtime.mm $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -framework Metal -framework Foundation -o $@
	@echo "Built $@"

build/test_engine_hip_mock: tests/test_engine_hip_mock.cpp tests/mock_hip.h tests/mini_gguf.h src/base/artifact_paths.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_hip_mock.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_inkling2_hip_mock: tests/test_engine_inkling2_hip_mock.cpp tests/mock_hip.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_inkling2_hip_mock.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_scope_hip_mock: tests/test_engine_scope_hip_mock.cpp tests/mock_hip.h tests/inkling2_synth.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_scope_hip_mock.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@

build/test_engine_lora_hip: tests/test_engine_lora_hip.cpp tests/mock_hip.h tests/mini_gguf.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_lora_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_eagle3_hip: tests/test_engine_eagle3_hip.cpp tests/mock_hip.h tests/mock_cuda.h tests/mini_gguf.h src/formats/eagle3_model.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_eagle3_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_kv_grow_hip: tests/test_engine_kv_grow_hip.cpp tests/mock_hip.h tests/mock_cuda.h tests/mini_gguf.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_kv_grow_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_moe_cache_hip: tests/test_engine_moe_cache_hip.cpp tests/mock_hip.h tests/mock_cuda.h tests/mini_gguf.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_moe_cache_hip.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_mock_cuda.dylib: tests/test_mock_cuda.cpp tests/mock_cuda.h
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) -fPIC -dynamiclib tests/test_mock_cuda.cpp -o $@
	@echo "Built $@"

build/test_engine_cuda_mock: tests/test_engine_cuda_mock.cpp tests/mock_cuda.h src/base/artifact_paths.h $(ENGINE_CORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_cuda_mock.cpp $(ENGINE_CORE_OBJS) \
		$(MACRDNA_METAL_LDFLAGS) \
		-framework Metal -framework Foundation $(ENGINE_IMAGE_LDFLAGS) -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"
.PHONY: FORCE
_CINDER_STAMP_WANT := $(CINDER_VERSION) $(CINDER_BUILD_ID)
_CINDER_STAMP_CUR  := $(shell cat $(CINDER_VERSION_STAMP) 2>/dev/null)
ifneq ($(_CINDER_STAMP_CUR),$(_CINDER_STAMP_WANT))
$(CINDER_VERSION_STAMP): FORCE
endif
$(CINDER_VERSION_STAMP):
	@mkdir -p $(dir $@)
	@if ! printf '%s %s\n' '$(CINDER_VERSION)' '$(CINDER_BUILD_ID)' | cmp -s - $@ 2>/dev/null; then \
		max_m=0; \
		for f in $@ $(CLI_OBJ_DIR)/cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ENGINE_OBJ_DIR)/server_ollama.o $(ASAN_OBJ_DIR)/engine_server_ollama.o build/cinder build/test_cinder_cli $(ASAN_DIR)/test_cinder_cli; do \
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
		printf '%s %s\n' '$(CINDER_VERSION)' '$(CINDER_BUILD_ID)' > $@; \
	fi
$(CLI_OBJ_DIR)/cinder_paths.o: src/cli/cinder_paths.cpp $(CINDER_VERSION_STAMP)
	@mkdir -p $(CLI_OBJ_DIR)
	$(CXX) $(CLI_CXXFLAGS) $(CINDER_VERSION_FLAG) -MMD -MP -c $< -o $@
$(CLI_OBJ_DIR)/cinder_main.o: apps/cinder/cinder_main.cpp
	@mkdir -p $(CLI_OBJ_DIR)
	$(CXX) $(CLI_CXXFLAGS) -MMD -MP -c $< -o $@
$(CLI_OBJ_DIR)/%.o: src/cli/%.cpp
	@mkdir -p $(CLI_OBJ_DIR)
	$(CXX) $(CLI_CXXFLAGS) -MMD -MP -c $< -o $@

-include $(wildcard $(CLI_OBJ_DIR)/*.d)
build/cinder: $(CLI_ALL_OBJS) $(CLI_OBJ_DIR)/cinder_main.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/audio_encode_pcm.o $(ENGINE_OBJ_DIR)/scope_lens.o $(ENGINE_OBJ_DIR)/scope_store.o
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) $(CLI_ALL_OBJS) $(CLI_OBJ_DIR)/cinder_main.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/audio_encode_pcm.o $(ENGINE_OBJ_DIR)/scope_lens.o $(ENGINE_OBJ_DIR)/scope_store.o $(MACOS_HEADERPAD_FLAG) -framework Accelerate $(MACOS_IOKIT_LDFLAGS) -lsqlite3 -lpthread -o $@
	@echo "Built $@"

build/test_cinder_cli: tests/test_cinder_cli.cpp $(CLI_CORE_OBJS) $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/engine_options.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(CLI_CXXFLAGS) tests/test_cinder_cli.cpp $(CLI_CORE_OBJS) $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/engine_options.o -lpthread -o $@
	@echo "Built $@"

build/test_cinder_models_chat: tests/test_cinder_models_chat.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_chat.o $(ENGINE_STORE_OBJS)
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(CLI_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) -lpthread -o $@
	@echo "Built $@"

build/test_cinder_scope_cli: tests/test_cinder_scope_cli.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_scope.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/scope_lens.o $(ENGINE_OBJ_DIR)/scope_store.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(CLI_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) -framework Accelerate -lsqlite3 -lpthread -o $@
	@echo "Built $@"
test-cinder-scope-cli: build/test_cinder_scope_cli
	./build/test_cinder_scope_cli

build/test_cinder_service_runtime: tests/test_cinder_service_runtime.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_http_client.o $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/log.o $(ENGINE_OBJ_DIR)/http_transport.o $(ENGINE_OBJ_DIR)/net_socket.o $(ENGINE_OBJ_DIR)/engine_options.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(CLI_CXXFLAGS) tests/test_cinder_service_runtime.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_http_client.o $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/log.o $(ENGINE_OBJ_DIR)/http_transport.o $(ENGINE_OBJ_DIR)/net_socket.o $(ENGINE_OBJ_DIR)/engine_options.o -lpthread -o $@
	@echo "Built $@"

build/test_cinder_toml: tests/test_cinder_toml.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(ENGINE_STORE_OBJS)
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(CLI_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) -lpthread -o $@
	@echo "Built $@"

build/test_device_pool: tests/test_device_pool.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o $(ENGINE_STORE_OBJS)
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(CLI_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) -lpthread -o $@
	@echo "Built $@"

build/test_engine_options_roundtrip: tests/test_engine_options_roundtrip.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o $(ENGINE_STORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_engine_options_roundtrip.cpp $(filter %.o,$^) -lpthread -o $@
	@echo "Built $@"
test-engine-options-roundtrip: build/test_engine_options_roundtrip
	./build/test_engine_options_roundtrip

build/test_keep_awake: tests/test_keep_awake.cpp src/base/keep_awake.h $(ENGINE_OBJ_DIR)/keep_awake.o $(ENGINE_OBJ_DIR)/log.o $(ENGINE_OBJ_DIR)/json.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_keep_awake.cpp $(ENGINE_OBJ_DIR)/keep_awake.o $(ENGINE_OBJ_DIR)/log.o $(ENGINE_OBJ_DIR)/json.o $(MACOS_IOKIT_LDFLAGS) -lpthread -o $@
	@echo "Built $@"
.PHONY: test-keep-awake
test-keep-awake: build/test_keep_awake
	./build/test_keep_awake
build/test_ollama_store: tests/test_ollama_store.cpp $(CLI_OBJ_DIR)/cinder_ollama_store.o $(ENGINE_OBJ_DIR)/json.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(CLI_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) -lpthread -o $@
	@echo "Built $@"
test-ollama-store: build/test_ollama_store
	./build/test_ollama_store

build/test_cinder_router: tests/test_cinder_router.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o $(CLI_OBJ_DIR)/cinder_router.o $(CLI_OBJ_DIR)/cinder_ollama_store.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_http_client.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/keep_awake.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(CLI_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) $(MACOS_IOKIT_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_model_memory_geometry: tests/test_model_memory_geometry.cpp $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) $(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"
test-model-memory-geometry: build/test_model_memory_geometry
	./build/test_model_memory_geometry

build/test_model_fit: tests/test_model_fit.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(ENGINE_STORE_OBJS)
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) -lpthread -o $@
	@echo "Built $@"
test-model-fit: build/test_model_fit
	./build/test_model_fit

build/test_safetensors_hf: tests/test_safetensors_hf.cpp $(ENGINE_STORE_OBJS)
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) -lpthread -o $@
	@echo "Built $@"
test-safetensors-hf: build/test_safetensors_hf
	./build/test_safetensors_hf

build/test_cinder_http_client: tests/test_cinder_http_client.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_power.o $(CLI_OBJ_DIR)/cinder_http_client.o $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/http_transport.o $(ENGINE_OBJ_DIR)/net_socket.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(CLI_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) $(MACOS_IOKIT_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_cinder_mcp_protocol: tests/test_cinder_mcp_protocol.cpp $(CLI_OBJ_DIR)/cinder_mcp_protocol.o $(ENGINE_OBJ_DIR)/json.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(CLI_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) -lpthread -o $@
	@echo "Built $@"

build/test_cinder_mcp: tests/test_cinder_mcp.cpp $(CLI_OBJ_DIR)/cinder_mcp.o $(CLI_OBJ_DIR)/cinder_mcp_protocol.o $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_doctor.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_power.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_transcribe.o $(CLI_OBJ_DIR)/cinder_speak.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/audio_encode_pcm.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(CLI_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) $(MACOS_IOKIT_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_cinder_bench: tests/test_cinder_bench.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_power.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_bench.o $(ENGINE_STORE_OBJS)
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(CLI_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) $(MACOS_IOKIT_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_cinder_launch: tests/test_cinder_launch.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_launch.o $(ENGINE_STORE_OBJS)
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(CLI_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) -lpthread -o $@
	@echo "Built $@"

build/test_cinder_calibrate: tests/test_cinder_calibrate.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_toml.o $(CLI_OBJ_DIR)/cinder_router_config.o $(CLI_OBJ_DIR)/cinder_device_pool.o $(CLI_OBJ_DIR)/cinder_router.o $(CLI_OBJ_DIR)/cinder_ollama_store.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_http_client.o $(CLI_OBJ_DIR)/cinder_calibrate.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/keep_awake.o
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(CLI_CXXFLAGS) $(filter %.cpp %.mm %.c %.o,$^) $(MACOS_IOKIT_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_cinder_merge: tests/test_cinder_merge.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_merge.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_cinder_merge.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@

build/test_cinder_quantize_safetensors: tests/test_cinder_quantize_safetensors.cpp $(CLI_OBJ_DIR)/cinder_quantize_safetensors.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_cinder_quantize_safetensors.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_cinder_quantize_gguf: tests/test_cinder_quantize_gguf.cpp $(CLI_OBJ_DIR)/cinder_quantize_gguf.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/scope_capture.o $(ENGINE_OBJ_DIR)/backend_cpu.o | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_cinder_quantize_gguf.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

build/test_cinder_quantize_cli: tests/test_cinder_quantize_cli.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_quantize_safetensors.o $(CLI_OBJ_DIR)/cinder_quantize_gguf.o $(CLI_OBJ_DIR)/cinder_quantize.o $(ENGINE_STORE_OBJS) | check-macrdna-sdk
	@mkdir -p build $(TEST_DEP_DIR)
	$(CXX) $(ENGINE_TEST_DEPFLAGS) $(ENGINE_CXXFLAGS) tests/test_cinder_quantize_cli.cpp $(filter %.o,$^) \
		$(MACRDNA_METAL_LDFLAGS) -lpthread -o $@
	@echo "Built $@"

-include $(wildcard $(TEST_DEP_DIR)/*.d)

clean:
	rm -rf build

# ---------------------------------------------------------------------------
# Source coverage of the headless CPU test suite (llvm-cov)
# ---------------------------------------------------------------------------

COV_DIR := build/cov
COV_FLAGS := -fprofile-instr-generate -fcoverage-mapping
LLVM_PROFDATA ?= $(or $(shell xcrun --find llvm-profdata 2>/dev/null),$(shell command -v llvm-profdata 2>/dev/null),llvm-profdata)
LLVM_COV ?= $(or $(shell xcrun --find llvm-cov 2>/dev/null),$(shell command -v llvm-cov 2>/dev/null),llvm-cov)

.PHONY: coverage
coverage:
	@command -v "$(LLVM_PROFDATA)" >/dev/null 2>&1 || { echo "error: llvm-profdata not found" >&2; exit 1; }
	@command -v "$(LLVM_COV)" >/dev/null 2>&1 || { echo "error: llvm-cov not found" >&2; exit 1; }
	@rm -rf "$(COV_DIR)"
	@$(MAKE) --no-print-directory -j"$$(sysctl -n hw.ncpu 2>/dev/null || echo 4)" \
		ASAN_DIR="$(COV_DIR)" \
		ASAN_SAN_FLAGS="-O0 -g $(COV_FLAGS)" \
		ASAN_SAN_LDFLAGS="$(COV_FLAGS)" \
		test-asan-cpu-bins
	@LLVM_PROFILE_FILE="$(COV_DIR)/prof-%p-%m.profraw" \
		$(MAKE) --no-print-directory \
		ASAN_DIR="$(COV_DIR)" \
		ASAN_SAN_FLAGS="-O0 -g $(COV_FLAGS)" \
		ASAN_SAN_LDFLAGS="$(COV_FLAGS)" \
		run-asan-cpu-tests
	@"$(LLVM_PROFDATA)" merge -sparse "$(COV_DIR)"/*.profraw -o "$(COV_DIR)/coverage.profdata"
	@objs=""; first=""; \
	for obj in $(filter-out %.dylib,$(patsubst $(ASAN_DIR)/%,$(COV_DIR)/%,$(ASAN_CPU_TEST_BINS))); do \
		if [ -z "$$first" ]; then first="$$obj"; else objs="$$objs -object $$obj"; fi; \
	done; \
	"$(LLVM_COV)" report "$$first" $$objs \
		-instr-profile="$(COV_DIR)/coverage.profdata" \
		-ignore-filename-regex='(^|/)(tests|third_party)/'

# ---------------------------------------------------------------------------
# Fuzzing (libFuzzer + ASan/UBSan; standalone replay when libFuzzer is unavailable)
# ---------------------------------------------------------------------------

UNAME_S := $(shell uname -s)
FUZZ_DIR := build/fuzz
FUZZ_OBJ_DIR := $(FUZZ_DIR)/obj
FUZZ_MODE_FILE := $(FUZZ_DIR)/.libfuzzer
FUZZ_SECONDS ?= 10
FUZZ_CXX ?= $(or $(firstword $(wildcard /opt/homebrew/opt/llvm@22/bin/clang++ /opt/homebrew/opt/llvm/bin/clang++ /usr/local/opt/llvm@22/bin/clang++ /usr/local/opt/llvm/bin/clang++)),clang++)
FUZZ_OS_FLAGS := $(if $(filter Darwin,$(UNAME_S)),$(MACOS_MIN_FLAG),-D_GNU_SOURCE)
FUZZ_CXXFLAGS := $(FUZZ_OS_FLAGS) -std=c++20 -Wall -Wextra -Werror -O1 $(ASAN_DEBUG_FLAGS) -fno-omit-frame-pointer -Isrc -MMD -MP
FUZZ_BINS := $(FUZZ_DIR)/fuzz_json $(FUZZ_DIR)/fuzz_toml $(FUZZ_DIR)/fuzz_jinja $(FUZZ_DIR)/fuzz_grammar
FUZZ_RUN_TARGETS := $(addprefix fuzz-run-,$(notdir $(FUZZ_BINS)))

_FUZZ_MODE_CUR_CXX := $(shell sed -n '2p' $(FUZZ_MODE_FILE) 2>/dev/null)
ifneq ($(_FUZZ_MODE_CUR_CXX),$(FUZZ_CXX))
$(FUZZ_MODE_FILE): FORCE
endif
$(FUZZ_MODE_FILE):
	@mkdir -p $(FUZZ_DIR)
	@if [ -d "$(FUZZ_OBJ_DIR)" ]; then \
		max_m=0; \
		for f in $(FUZZ_OBJ_DIR)/*.o; do \
			[ -e "$$f" ] || continue; \
			m=$$(stat -f %m "$$f" 2>/dev/null || stat -c %Y "$$f" 2>/dev/null || echo 0); \
			[ "$$m" -gt "$$max_m" ] && max_m=$$m; \
		done; \
		n=0; \
		while [ "$$n" -lt 15 ] && [ "$$(date +%s)" -le "$$max_m" ]; do \
			sleep 0.1; \
			n=$$((n + 1)); \
		done; \
	fi
	@if printf 'extern "C" int LLVMFuzzerTestOneInput(const unsigned char *, unsigned long) { return 0; }\n' | \
		$(FUZZ_CXX) -x c++ -fsanitize=fuzzer,address,undefined - -o $(FUZZ_DIR)/.probe 2>/dev/null; then \
		printf '1\n%s\n' '$(FUZZ_CXX)' > $@; \
	else \
		printf '0\n%s\n' '$(FUZZ_CXX)' > $@; \
	fi
	@rm -f $(FUZZ_DIR)/.probe

# Compile individual translation units (-c) so shared objects (src/base/json.cpp)
# build once and ccache caches every fuzz object across CI runs.
define fuzz_compile
@mkdir -p $(@D)
@if [ "$$(sed -n '1p' $(FUZZ_MODE_FILE))" = "1" ]; then \
	$(FUZZ_CXX) $(FUZZ_CXXFLAGS) -fsanitize=fuzzer-no-link,address,undefined -c $< -o $@; \
else \
	$(FUZZ_CXX) $(FUZZ_CXXFLAGS) -DCINDER_FUZZ_STANDALONE -fsanitize=address,undefined -c $< -o $@; \
fi
endef

define fuzz_link
@mkdir -p $(@D)
@rm -f $@ $@.standalone
@if [ "$$(sed -n '1p' $(FUZZ_MODE_FILE))" = "1" ]; then \
	$(FUZZ_CXX) $(FUZZ_OS_FLAGS) -fsanitize=fuzzer,address,undefined $(filter %.o,$^) -o $@ && \
	echo "built libFuzzer target $@"; \
else \
	$(FUZZ_CXX) $(FUZZ_OS_FLAGS) -fsanitize=address,undefined $(filter %.o,$^) -o $@ && touch $@.standalone && \
	echo "built standalone ASan/UBSan fuzz target $@ (no libFuzzer in $(firstword $(FUZZ_CXX)))"; \
fi
endef

$(FUZZ_OBJ_DIR)/fuzz_%.o: tests/fuzz/fuzz_%.cpp $(FUZZ_MODE_FILE)
	$(fuzz_compile)

$(FUZZ_OBJ_DIR)/engine_%.o: src/base/%.cpp $(FUZZ_MODE_FILE)
	$(fuzz_compile)

$(FUZZ_OBJ_DIR)/engine_%.o: src/core/%.cpp $(FUZZ_MODE_FILE)
	$(fuzz_compile)

$(FUZZ_OBJ_DIR)/engine_%.o: src/quant/%.cpp $(FUZZ_MODE_FILE)
	$(fuzz_compile)

$(FUZZ_OBJ_DIR)/engine_%.o: src/formats/%.cpp $(FUZZ_MODE_FILE)
	$(fuzz_compile)

$(FUZZ_OBJ_DIR)/engine_%.o: src/text/%.cpp $(FUZZ_MODE_FILE)
	$(fuzz_compile)

$(FUZZ_OBJ_DIR)/engine_%.o: src/fit/%.cpp $(FUZZ_MODE_FILE)
	$(fuzz_compile)

$(FUZZ_OBJ_DIR)/cli_%.o: src/cli/%.cpp $(FUZZ_MODE_FILE)
	$(fuzz_compile)

-include $(wildcard $(FUZZ_OBJ_DIR)/*.d)

$(FUZZ_DIR)/fuzz_json: $(FUZZ_OBJ_DIR)/fuzz_json.o $(FUZZ_OBJ_DIR)/engine_json.o $(FUZZ_MODE_FILE)
	$(fuzz_link)

$(FUZZ_DIR)/fuzz_toml: $(FUZZ_OBJ_DIR)/fuzz_toml.o $(FUZZ_OBJ_DIR)/cli_cinder_toml.o $(FUZZ_MODE_FILE)
	$(fuzz_link)

$(FUZZ_DIR)/fuzz_jinja: $(FUZZ_OBJ_DIR)/fuzz_jinja.o $(FUZZ_OBJ_DIR)/engine_jinja.o $(FUZZ_OBJ_DIR)/engine_json.o $(FUZZ_MODE_FILE)
	$(fuzz_link)

$(FUZZ_DIR)/fuzz_grammar: $(FUZZ_OBJ_DIR)/fuzz_grammar.o $(FUZZ_OBJ_DIR)/engine_grammar.o $(FUZZ_OBJ_DIR)/engine_json.o $(FUZZ_MODE_FILE)
	$(fuzz_link)

.PHONY: fuzz-bins run-fuzz $(FUZZ_RUN_TARGETS) fuzz
fuzz-bins: $(FUZZ_BINS)
run-fuzz: $(FUZZ_RUN_TARGETS)

$(FUZZ_RUN_TARGETS): fuzz-run-%: $(FUZZ_DIR)/%
	@log="$(FUZZ_DIR)/.run-$*.log"; \
	t0=$$(date +%s); \
	if [ -e "$(FUZZ_DIR)/$*.standalone" ]; then \
		./$(FUZZ_DIR)/$* >"$$log" 2>&1; \
		rc=$$?; \
	else \
		./$(FUZZ_DIR)/$* -max_total_time=$(FUZZ_SECONDS) -artifact_prefix="$(FUZZ_DIR)/$*-" -print_final_stats=1 >"$$log" 2>&1; \
		rc=$$?; \
	fi; \
	dt=$$(($$(date +%s) - t0)); \
	if [ "$$rc" -eq 0 ]; then \
		summary=$$(grep -E 'DONE|stat::number_of_executed_units|PASS' "$$log" | tail -n 2 | tr '\n' ' '); \
		rm -f "$$log"; \
		printf '[PASS] %s (%ds) %s\n' '$*' "$$dt" "$$summary"; \
	else \
		printf '[FAIL] %s (exit %d)\n' '$*' "$$rc" >&2; \
		cat "$$log" >&2; \
		rm -f "$$log"; \
		exit "$$rc"; \
	fi

fuzz:
	@$(MAKE) --no-print-directory fuzz-bins
	@$(MAKE) --no-print-directory run-fuzz

# ---------------------------------------------------------------------------
# Linting and formatting
# ---------------------------------------------------------------------------

SHELLCHECK ?= shellcheck
ACTIONLINT ?= actionlint
RUFF ?= ruff
LYCHEE ?= lychee
CLANG_FORMAT ?= $(or $(firstword $(wildcard /opt/homebrew/opt/llvm@22/bin/clang-format /usr/local/opt/llvm@22/bin/clang-format)),$(shell command -v clang-format 2>/dev/null),$(firstword $(wildcard /opt/homebrew/opt/llvm/bin/clang-format /usr/local/opt/llvm/bin/clang-format)),clang-format)
GIT_CLANG_FORMAT ?= $(or $(firstword $(wildcard /opt/homebrew/opt/llvm@22/bin/git-clang-format /usr/local/opt/llvm@22/bin/git-clang-format)),$(shell command -v git-clang-format 2>/dev/null),$(firstword $(wildcard /opt/homebrew/opt/llvm/bin/git-clang-format /usr/local/opt/llvm/bin/git-clang-format)),git-clang-format)
FORMAT_BASE ?=
FORMAT_ALL ?= 0

LINT_SH_FILES := install.sh $(sort $(wildcard scripts/*.sh tests/*.sh))
LINT_PY_FILES := $(sort $(wildcard tools/*.py tests/*.py))
FORMAT_CPP_PATHSPEC := apps src tests ':(exclude)third_party'
FORMAT_CPP_EXTS := c,h,cpp,hpp,cc,mm,m
FORMAT_CPP_REGEX := \.(c|h|cpp|hpp|cc|mm|m)$$

# Resolve the git-clang-format base: FORMAT_BASE, else merge-base with origin/main or main.
format_base_sh = ref="$(FORMAT_BASE)"; if [ -z "$$ref" ]; then if git rev-parse --verify -q origin/main >/dev/null; then ref="origin/main"; elif git rev-parse --verify -q main >/dev/null; then ref="main"; else ref="HEAD~1"; fi; fi; base=$$(git merge-base HEAD "$$ref" 2>/dev/null || echo "$$ref")

.PHONY: lint-sh lint-py lint-ci lint-docs lint format format-check
lint-sh:
	@command -v "$(SHELLCHECK)" >/dev/null 2>&1 || { echo "error: shellcheck not found (brew install shellcheck)" >&2; exit 1; }
	@echo "==> shellcheck ($(words $(LINT_SH_FILES)) scripts)"
	@"$(SHELLCHECK)" $(LINT_SH_FILES)

lint-py:
	@command -v "$(RUFF)" >/dev/null 2>&1 || { echo "error: ruff not found (brew install ruff)" >&2; exit 1; }
	@echo "==> ruff ($(LINT_PY_FILES))"
	@"$(RUFF)" check $(LINT_PY_FILES)
	@"$(RUFF)" format --check $(LINT_PY_FILES)

lint-ci:
	@command -v "$(ACTIONLINT)" >/dev/null 2>&1 || { echo "error: actionlint not found (brew install actionlint)" >&2; exit 1; }
	@echo "==> actionlint"
	@"$(ACTIONLINT)"

lint-docs:
	@command -v "$(LYCHEE)" >/dev/null 2>&1 || { echo "error: lychee not found (brew install lychee)" >&2; exit 1; }
	@echo "==> lychee (markdown links)"
	@git ls-files -- '*.md' | xargs "$(LYCHEE)" --offline --no-progress --include-fragments

lint: lint-sh lint-py lint-ci lint-docs

format:
	@command -v "$(CLANG_FORMAT)" >/dev/null 2>&1 || { echo "error: clang-format not found (brew install llvm@22 or clang-format)" >&2; exit 1; }
	@if [ "$(FORMAT_ALL)" = "1" ]; then \
		files=$$(git ls-files -- $(FORMAT_CPP_PATHSPEC) | grep -E '$(FORMAT_CPP_REGEX)'); \
		[ -z "$$files" ] || printf '%s\n' "$$files" | xargs "$(CLANG_FORMAT)" -i; \
	else \
		$(format_base_sh); \
		if ! git rev-parse --verify -q "$$base^{commit}" >/dev/null; then \
			echo "==> format_diff skipped (base ref '$$base' unavailable)"; \
		else \
			python3 tools/format_diff.py --base "$$base" --clang-format "$(CLANG_FORMAT)" --extensions "$(FORMAT_CPP_EXTS)" -- $(FORMAT_CPP_PATHSPEC); \
		fi; \
	fi
	@if command -v "$(RUFF)" >/dev/null 2>&1; then "$(RUFF)" format $(LINT_PY_FILES); fi

format-check:
	@command -v "$(CLANG_FORMAT)" >/dev/null 2>&1 || { echo "error: clang-format not found (brew install llvm@22 or clang-format)" >&2; exit 1; }
	@if [ "$(FORMAT_ALL)" = "1" ]; then \
		echo "==> clang-format --dry-run --Werror (all tracked C/C++/Objective-C++ files)"; \
		files=$$(git ls-files -- $(FORMAT_CPP_PATHSPEC) | grep -E '$(FORMAT_CPP_REGEX)'); \
		[ -z "$$files" ] || printf '%s\n' "$$files" | xargs "$(CLANG_FORMAT)" --dry-run --Werror; \
	else \
		$(format_base_sh); \
		if ! git rev-parse --verify -q "$$base^{commit}" >/dev/null; then \
			echo "==> format_diff skipped (base ref '$$base' unavailable)"; \
		else \
			echo "==> format_diff --check $$base"; \
			python3 tools/format_diff.py --check --base "$$base" --clang-format "$(CLANG_FORMAT)" --extensions "$(FORMAT_CPP_EXTS)" -- $(FORMAT_CPP_PATHSPEC); \
		fi; \
	fi
	@command -v "$(RUFF)" >/dev/null 2>&1 || { echo "error: ruff not found (brew install ruff)" >&2; exit 1; }
	@echo "==> ruff format --check ($(LINT_PY_FILES))"
	@"$(RUFF)" format --check $(LINT_PY_FILES)

# Optional NVIDIA CUDA kernel build rules (via external macnv SDK)
-include mk/engine_cubin.mk
