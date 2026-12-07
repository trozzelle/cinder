CC ?= clang
CXX ?= clang++
MACOS_MIN_VERSION ?= 15.0
MACOS_MIN_FLAG := -mmacosx-version-min=$(MACOS_MIN_VERSION)
# Propagate the deployment target to CMake/Meson sub-builds (hip, radv, llama-vulkan, loom-serve).
MACOSX_DEPLOYMENT_TARGET ?= $(MACOS_MIN_VERSION)
export MACOSX_DEPLOYMENT_TARGET
MLG_DIR ?= third_party/mac_linuxgpu
LINUX_DIR := $(MLG_DIR)/third_party/linux
MLG_LIB := $(MLG_DIR)/build-cinder/libmacamgdu-cinder.a
MLG_INC := $(MLG_DIR)/linuxu/headers
HSA_INC := $(MLG_DIR)/hsa/third_party/hsa/include
HSA_PUB := $(MLG_DIR)/hsa/include
HSA_SRC := $(MLG_DIR)/hsa/src
AMDGPU_INC := $(MLG_DIR)/dext/amdgpu

CFLAGS := $(MACOS_MIN_FLAG) -O2 -g -Wall -Wextra -std=gnu11 -Isrc -I$(MLG_INC)
CXXFLAGS := $(MACOS_MIN_FLAG) -O2 -g -Wall -Wextra -std=c++20 -Isrc -I$(MLG_INC) -I$(HSA_INC) -I$(HSA_SRC) -I$(AMDGPU_INC)
LDFLAGS := -framework IOKit -framework CoreFoundation -lpthread

CINDER_MOD_CFLAGS := $(MACOS_MIN_FLAG) -std=gnu11 -Wall -Wextra -Werror -O2 -g -Isrc

# libhsa-runtime64.dylib backed by Cinder (zero-SIP cinderd transport)
HSA_OUT_DIR := build/hsa
HSA_OBJ_DIR := build/hsa/obj
HSA_DYLIB := $(HSA_OUT_DIR)/libhsa-runtime64.0.1.0.dylib
HSA_RT_SRCS := \
	runtime.cpp gpu_signals.cpp gpu_signal_service.cpp memory.cpp \
	bar_writes.cpp queues.cpp power.cpp device_init.cpp isa.cpp \
	isa_target.cpp signal_kernels.cpp code_object.cpp code_heap.cpp \
	executable.cpp virtual_memory.cpp host_services.cpp host_window.cpp \
	allocation_census.cpp ipc_memory.cpp ipc_signal.cpp \
	platform_extensions.cpp transport_fake.cpp
HSA_RT_OBJS := $(addprefix $(HSA_OBJ_DIR)/,$(HSA_RT_SRCS:.cpp=.o)) $(HSA_OBJ_DIR)/transport_cinder.o $(HSA_OBJ_DIR)/cinder_wire.o $(HSA_OBJ_DIR)/cinder_bar_trap.o
HSA_RT_CXXFLAGS := $(MACOS_MIN_FLAG) -std=c++20 -O2 -g -fPIC -fvisibility=hidden -fvisibility-inlines-hidden \
	-Wall -Wextra -Werror -DHSA_EXPORT \
	-Isrc -I$(HSA_PUB) -I$(HSA_INC) -I$(HSA_SRC) -I$(MLG_DIR)/host -I$(MLG_DIR)/dext/sources
HSA_RT_CFLAGS := $(MACOS_MIN_FLAG) -std=gnu11 -O2 -g -fPIC -fvisibility=hidden -Wall -Wextra -Werror -Isrc

# libmlg_drm + libdrm_mlg backed by Cinder (zero-SIP Unix socket transport)
LIBDRM_MLG := build/libdrm-mlg
MLG_DRM_OBJ_DIR := build/libmlg_drm
MLG_DRM_CFLAGS := $(MACOS_MIN_FLAG) -std=gnu11 -Wall -Wextra -Werror -O2 -g -fPIC -DMLG_LX_CLIENT_BUILD \
	-Isrc \
	-I$(MLG_DIR)/host \
	-I$(MLG_DIR)/libmlg_drm/include \
	-I$(MLG_DIR)/libmlg_drm/compat \
	-I$(MLG_DIR)/libmlg_drm/src \
	-I$(LINUX_DIR)/include/uapi \
	-idirafter $(MLG_INC)

MLG_LX_ABI := $(shell sed -n 's/^\#define MLG_LX_ABI[[:space:]]*\([0-9][0-9]*\)$$/\1/p' $(MLG_INC)/rt/lx_abi.h 2>/dev/null || echo 1)

MLG_DRM_OBJS := \
	$(MLG_DRM_OBJ_DIR)/mlg_drm.o \
	$(MLG_DRM_OBJ_DIR)/mlg_transport_cinder.o \
	$(MLG_DRM_OBJ_DIR)/cinder_wire.o \
	$(MLG_DRM_OBJ_DIR)/cinder_bar_trap.o \
	$(MLG_DRM_OBJ_DIR)/cinder_kfd_sysfs.o \
	$(MLG_DRM_OBJ_DIR)/lx_frame.o \
	$(MLG_DRM_OBJ_DIR)/lx_describe.o

LIBDRM_MLG_SRCS := $(wildcard $(MLG_DIR)/libmlg_drm/libdrm/src/*.c)
LIBDRM_MLG_OBJS := $(addprefix $(LIBDRM_MLG)/obj/,$(notdir $(LIBDRM_MLG_SRCS:.c=.o)))
LIBDRM_MLG_UAPI := drm.h drm_mode.h drm_fourcc.h amdgpu_drm.h
LIBDRM_MLG_VERSION := 2.4.133
CINDER_UAPI_DIR := $(LIBDRM_MLG)/include/cinder-uapi
CINDER_UAPI_HEADERS := \
	$(addprefix $(CINDER_UAPI_DIR)/drm/,$(LIBDRM_MLG_UAPI)) \
	$(addprefix $(CINDER_UAPI_DIR)/linux/,kfd_ioctl.h kfd_sysfs.h sync_file.h bits.h const.h ioctl.h types.h) \
	$(CINDER_UAPI_DIR)/asm/ioctl.h
LIBDRM_MLG_HEADERS := \
	$(addprefix $(LIBDRM_MLG)/include/libdrm/,$(LIBDRM_MLG_UAPI) linux/bits.h linux/const.h) \
	$(LIBDRM_MLG)/include/rt/lx_abi.h \
	$(CINDER_UAPI_HEADERS)

LIBDRM_MLG_CFLAGS := $(MACOS_MIN_FLAG) -std=c11 -Wall -Wextra -Werror -O2 -g -fPIC \
	-I$(MLG_DIR)/libmlg_drm/libdrm/include \
	-I$(MLG_DIR)/libmlg_drm/libdrm/src \
	-I$(MLG_DIR)/libmlg_drm/include \
	-I$(LIBDRM_MLG)/include/libdrm \
	-I$(LIBDRM_MLG)/include

# libcinder_metal.dylib (Stage 2a zero-copy Metal <-> R9700 fabric; Metal + Foundation only)
METAL_OUT_DIR := build/metal
METAL_DYLIB   := $(METAL_OUT_DIR)/libcinder_metal.dylib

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
	engine/kernels/metal4_mpp.metal \
	engine/kernels/metal4_quant_ggml.metal \
	engine/kernels/metal4_quant_mlx.metal \
	engine/kernels/metal4_quant_fp8.metal \
	engine/kernels/metal4_quant_exl3.metal \
	engine/kernels/metal4_quant_fp4.metal \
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
	engine/kernels/inkling2_ops.hip \
	engine/kernels/r9700_ops.hip
ENGINE_CXXFLAGS := $(MACOS_MIN_FLAG) -std=c++20 -O2 -g -Wall -Wextra -Werror -Isrc -Iengine
ENGINE_DEPFLAGS := -MMD -MP
ENGINE_OBJCXXFLAGS := -ObjC++ -fno-objc-arc $(ENGINE_CXXFLAGS) -Ibuild/engine
ENGINE_STORE_OBJS := \
	$(ENGINE_OBJ_DIR)/json.o \
	$(ENGINE_OBJ_DIR)/gguf.o \
	$(ENGINE_OBJ_DIR)/ggml_dequant.o \
	$(ENGINE_OBJ_DIR)/quant_format.o \
	$(ENGINE_OBJ_DIR)/quant_exl3.o \
	$(ENGINE_OBJ_DIR)/quant_fp4.o \
	$(ENGINE_OBJ_DIR)/safetensors_hf.o \
	$(ENGINE_OBJ_DIR)/mlx_safetensors.o \
	$(ENGINE_OBJ_DIR)/fp8_safetensors.o \
	$(ENGINE_OBJ_DIR)/fp4_safetensors.o \
	$(ENGINE_OBJ_DIR)/exl3_safetensors.o \
	$(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o \
	$(ENGINE_OBJ_DIR)/model_store.o \
	$(ENGINE_OBJ_DIR)/mla_model.o \
	$(ENGINE_OBJ_DIR)/glm5_model.o \
	$(ENGINE_OBJ_DIR)/tokenizer.o
ENGINE_CORE_OBJS := \
	$(ENGINE_STORE_OBJS) \
	$(ENGINE_OBJ_DIR)/grammar.o \
	$(ENGINE_OBJ_DIR)/tool_call.o \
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
	$(ENGINE_OBJ_DIR)/backend_metal.o \
	$(ENGINE_OBJ_DIR)/inkling2_metal.o \
	$(ENGINE_OBJ_DIR)/hip_quant_ops.o \
	$(ENGINE_OBJ_DIR)/hip_quant_exl3.o \
	$(ENGINE_OBJ_DIR)/hip_quant_fp4.o \
	$(ENGINE_OBJ_DIR)/hip_graph_cache.o \
	$(ENGINE_OBJ_DIR)/backend_hip.o \
	$(ENGINE_OBJ_DIR)/inkling2_hip.o \
	$(ENGINE_OBJ_DIR)/sampling.o \
	$(ENGINE_OBJ_DIR)/perf_profiler.o \
	$(ENGINE_OBJ_DIR)/scope_lens.o \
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
	$(CLI_OBJ_DIR)/cinder_doctor.o \
	$(CLI_OBJ_DIR)/cinder_hipcc.o
CLI_ALL_OBJS := \
	$(CLI_CORE_OBJS) \
	$(CLI_OBJ_DIR)/cinder_models.o \
	$(CLI_OBJ_DIR)/cinder_chat.o \
	$(CLI_OBJ_DIR)/cinder_service.o \
	$(CLI_OBJ_DIR)/cinder_runtime.o \
	$(CLI_OBJ_DIR)/cinder_gpu_state.o \
	$(CLI_OBJ_DIR)/cinder_gpu.o \
	$(CLI_OBJ_DIR)/cinder_scope.o \
	$(CLI_OBJ_DIR)/cinder_power.o

.PHONY: all cli test-cinder-cli test-cinder-models-chat test-cinder-service-runtime test-cinder-gpu-state test-cinder-gpu-cli test-cinder-scope-cli test-cinder-power-cli test-cinder-install install dist lib-cinder probe smoke cinderd cinder-stat test-wire test-power test-firmware test-bar-trap test-slab-pool test-kfd-sysfs test-metal-ring test-metal-offline test-metal-adapters test-metal-dual check-format-seams test-asan-cpu test-asan libmlg-drm libdrm-mlg test-drm test-kfd-lx hsa test-hsa hip rocm-sysroot test-hip metal engine serve engine-hsaco test-engine-gguf test-engine-mlx test-engine-fp8 test-engine-fp8-metal test-engine-fp4 test-engine-fp4-metal test-engine-compressed-tensors test-engine-exl3 test-engine-exl3-metal test-engine-inkling2 test-engine-inkling2-metal test-engine-mla test-engine-glm5 test-engine-mla-metal test-engine-glm5-metal test-engine-mla-hip test-engine-glm5-hip test-engine-moe-grouping test-engine-prefill-math test-engine-kv-pool test-engine-batch test-engine-scope test-engine-scope-metal test-engine-scope-steer-metal test-scope-store test-scope-steer test-scope-jobs test-engine-parity test-engine-hip-mock test-engine-inkling2-hip-mock test-engine-scope-hip-mock test-engine-serve test-engine-grammar exact-gate perf-gate radv llama-vulkan loom-serve clean

all: cli probe smoke cinderd cinder-stat test-cinder-cli test-cinder-models-chat test-cinder-service-runtime test-cinder-gpu-state test-cinder-gpu-cli test-cinder-scope-cli test-cinder-power-cli test-wire test-power test-firmware test-bar-trap test-slab-pool test-kfd-sysfs test-metal-ring libdrm-mlg test-drm test-kfd-lx hsa test-hsa test-hip metal test-metal-offline test-metal-adapters test-metal-dual engine serve test-engine-gguf test-engine-mlx test-engine-fp8 test-engine-fp8-metal test-engine-fp4 test-engine-fp4-metal test-engine-compressed-tensors test-engine-exl3 test-engine-exl3-metal test-engine-inkling2 test-engine-inkling2-metal test-engine-mla test-engine-glm5 test-engine-mla-metal test-engine-glm5-metal test-engine-moe-grouping test-engine-prefill-math test-engine-kv-pool test-engine-batch test-engine-scope test-engine-scope-metal test-engine-scope-steer-metal test-scope-store test-engine-parity test-engine-hip-mock test-engine-inkling2-hip-mock test-engine-scope-hip-mock test-engine-serve test-engine-grammar

lib-cinder:
	@MLG_DIR="$(MLG_DIR)" bash scripts/fetch-mac-linuxgpu.sh
	$(MAKE) -C $(MLG_DIR) -f $(abspath mk/cinder_lib.mk) CC="$(CC)" MACOS_MIN_VERSION=$(MACOS_MIN_VERSION) -j$$(sysctl -n hw.ncpu) lib-cinder

# Fail-fast guards: MLG_LX_ABI and LIBDRM_MLG_SRCS are evaluated at parse time,
# so the upstream checkout cannot be fetched inside the same make run.
$(MLG_LIB):
	@echo "error: $(MLG_LIB) not built; run 'make lib-cinder' first" >&2
	@exit 1

$(MLG_DRM_OBJS) $(LIBDRM_MLG_HEADERS): | $(LINUX_DIR)/include/uapi/drm/drm.h

$(LINUX_DIR)/include/uapi/%:
	@echo "error: $(LINUX_DIR) headers missing; run 'scripts/fetch-mac-linuxgpu.sh' and 'make lib-cinder' (or '$(MLG_DIR)/scripts/bootstrap.sh --skip-firmware --from-make') first" >&2
	@exit 1

radv:
	bash scripts/build-radv.sh

llama-vulkan:
	bash scripts/build-llama-vulkan.sh

loom-serve:
	bash scripts/build-loom-serve.sh

hip:
	bash scripts/build-hip.sh

rocm-sysroot:
	bash scripts/fetch-rocm-sysroot.sh

probe: build/cinder_probe
smoke: build/cinder_compute_smoke
cinderd: build/cinderd
cinder-stat: build/cinder-stat
cli: build/cinder
test-cinder-cli: build/test_cinder_cli
	./build/test_cinder_cli
test-cinder-models-chat: build/test_cinder_models_chat
	./build/test_cinder_models_chat
test-cinder-service-runtime: build/test_cinder_service_runtime
	./build/test_cinder_service_runtime
test-cinder-gpu-state: build/test_cinder_gpu_state
	./build/test_cinder_gpu_state
test-cinder-power-cli: build/test_cinder_power_cli
	./build/test_cinder_power_cli
test-cinder-gpu-cli: build/test_cinder_gpu_cli
	./build/test_cinder_gpu_cli
test-cinder-install:
	bash tests/test_cinder_install.sh
install:
	bash scripts/install-prefix.sh $(if $(PREFIX),--prefix "$(PREFIX)") $(if $(BIN_DIR),--bin-dir "$(BIN_DIR)") $(if $(EXTRA),--extra "$(EXTRA)") $(if $(NO_HIP),--no-hip) $(if $(NO_DEPS),--no-deps) $(if $(NO_SYMLINK),--no-symlink) $(if $(VERSION),--version "$(VERSION)")
dist:
	bash scripts/install-prefix.sh --dist-dir "$(if $(DIST_DIR),$(DIST_DIR),dist)" $(if $(VERSION),--version "$(VERSION)") $(if $(EXTRA),--extra "$(EXTRA)") $(if $(NO_HIP),--no-hip) $(if $(NO_DEPS),--no-deps) $(if $(STAGE_EXISTING),--stage-existing)
test-wire: build/test_cinder_wire
	./build/test_cinder_wire
.PHONY: test-power test-firmware
test-power: build/test_cinder_power
	./build/test_cinder_power
test-firmware: build/test_cinder_firmware
	./build/test_cinder_firmware
test-bar-trap: build/test_cinder_bar_trap
	./build/test_cinder_bar_trap
test-slab-pool: build/test_cinder_slab_pool
	./build/test_cinder_slab_pool
test-kfd-sysfs: build/test_cinder_kfd_sysfs
	./build/test_cinder_kfd_sysfs
test-metal-ring: build/test_cinder_metal_ring
	./build/test_cinder_metal_ring
test-metal-offline: build/test_cinder_metal_offline
	./build/test_cinder_metal_offline
test-metal-adapters: build/test_cinder_metal_adapters
	./build/test_cinder_metal_adapters
check-format-seams:
	bash scripts/check-format-seams.sh --self-test

ASAN_DIR         := build/asan
ASAN_OBJ_DIR     := $(ASAN_DIR)/obj
ASAN_CFLAGS      := $(CINDER_MOD_CFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -MMD -MP
ASAN_CXXFLAGS    := $(MACOS_MIN_FLAG) -std=c++20 -Wall -Wextra -Werror -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Isrc -Iengine -MMD -MP
ASAN_OBJCXXFLAGS := -ObjC++ -fno-objc-arc $(ASAN_CXXFLAGS) -Ibuild/engine
ASAN_LDFLAGS     := $(MACOS_MIN_FLAG) -fsanitize=address,undefined

ASAN_ENGINE_STORE_OBJS := \
	$(ASAN_OBJ_DIR)/engine_json.o \
	$(ASAN_OBJ_DIR)/engine_gguf.o \
	$(ASAN_OBJ_DIR)/engine_ggml_dequant.o \
	$(ASAN_OBJ_DIR)/engine_quant_format.o \
	$(ASAN_OBJ_DIR)/engine_quant_exl3.o \
	$(ASAN_OBJ_DIR)/engine_quant_fp4.o \
	$(ASAN_OBJ_DIR)/engine_safetensors_hf.o \
	$(ASAN_OBJ_DIR)/engine_mlx_safetensors.o \
	$(ASAN_OBJ_DIR)/engine_fp8_safetensors.o \
	$(ASAN_OBJ_DIR)/engine_fp4_safetensors.o \
	$(ASAN_OBJ_DIR)/engine_exl3_safetensors.o \
	$(ASAN_OBJ_DIR)/engine_compressed_tensors_safetensors.o \
	$(ASAN_OBJ_DIR)/engine_model_store.o \
	$(ASAN_OBJ_DIR)/engine_mla_model.o \
	$(ASAN_OBJ_DIR)/engine_glm5_model.o \
	$(ASAN_OBJ_DIR)/engine_tokenizer.o

ASAN_ENGINE_CPU_OBJS := \
	$(ASAN_ENGINE_STORE_OBJS) \
	$(ASAN_OBJ_DIR)/engine_kv_block_pool.o \
	$(ASAN_OBJ_DIR)/engine_backend_state_coordinator.o \
	$(ASAN_OBJ_DIR)/engine_model_weight_manifest.o \
	$(ASAN_OBJ_DIR)/engine_backend_cpu.o \
	$(ASAN_OBJ_DIR)/engine_inkling2_model.o \
	$(ASAN_OBJ_DIR)/engine_perf_profiler.o \
	$(ASAN_OBJ_DIR)/engine_inkling2_cpu.o

ASAN_ENGINE_HIP_OBJS := \
	$(ASAN_ENGINE_STORE_OBJS) \
	$(ASAN_OBJ_DIR)/engine_kv_block_pool.o \
	$(ASAN_OBJ_DIR)/engine_backend_state_coordinator.o \
	$(ASAN_OBJ_DIR)/engine_model_weight_manifest.o \
	$(ASAN_OBJ_DIR)/engine_hip_quant_ops.o \
	$(ASAN_OBJ_DIR)/engine_hip_quant_exl3.o \
	$(ASAN_OBJ_DIR)/engine_hip_quant_fp4.o \
	$(ASAN_OBJ_DIR)/engine_hip_graph_cache.o \
	$(ASAN_OBJ_DIR)/engine_perf_profiler.o \
	$(ASAN_OBJ_DIR)/engine_backend_hip.o

ASAN_ENGINE_FULL_OBJS := \
	$(ASAN_ENGINE_CPU_OBJS) \
	$(ASAN_OBJ_DIR)/engine_prefix_cache.o \
	$(ASAN_OBJ_DIR)/engine_grammar.o \
	$(ASAN_OBJ_DIR)/engine_tool_call.o \
	$(ASAN_OBJ_DIR)/engine_hip_quant_ops.o \
	$(ASAN_OBJ_DIR)/engine_hip_quant_exl3.o \
	$(ASAN_OBJ_DIR)/engine_hip_quant_fp4.o \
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
	$(ASAN_OBJ_DIR)/engine_mm_backend_metal.o \
	$(ASAN_OBJ_DIR)/engine_mm_inkling2_metal.o

ASAN_REL_METAL_OBJS := \
	$(ENGINE_OBJ_DIR)/metal_quant_ops.o \
	$(ENGINE_OBJ_DIR)/metal_quant_exl3.o \
	$(ENGINE_OBJ_DIR)/metal_quant_fp4.o \
	$(ENGINE_OBJ_DIR)/backend_metal.o \
	$(ENGINE_OBJ_DIR)/inkling2_metal.o

$(ASAN_OBJ_DIR)/src_%.o: src/%.c
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CC) $(ASAN_CFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_%.o: engine/%.cpp
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/engine_mm_%.o: engine/%.mm $(ENGINE_METAL_EMBED)
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/cli_cinder_paths.o: src/cli/cinder_paths.cpp $(CINDER_VERSION_STAMP)
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) $(CINDER_VERSION_FLAG) -c $< -o $@

$(ASAN_OBJ_DIR)/cli_%.o: src/cli/%.cpp
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_c_%.o: tests/%.c
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CC) $(ASAN_CFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_cpp_%.o: tests/%.cpp
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_mm_%.o: tests/%.mm $(ENGINE_METAL_EMBED)
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_OBJCXXFLAGS) -c $< -o $@

$(ASAN_OBJ_DIR)/test_cpp_test_engine_mlx.o: tests/test_engine_mlx.cpp
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -DCINDER_MLX_TEST_CPU_ONLY=1 -c $< -o $@

$(ASAN_OBJ_DIR)/test_cpp_test_engine_batch.o: tests/test_engine_batch.cpp
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CXX) $(ASAN_CXXFLAGS) -DCINDER_BATCH_TEST_CPU_ONLY=1 -c $< -o $@

$(ASAN_DIR)/test_cinder_wire: $(ASAN_OBJ_DIR)/test_c_test_cinder_wire.o $(ASAN_OBJ_DIR)/src_cinder_wire.o
	@mkdir -p $(ASAN_DIR)
	$(CC) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_power: $(ASAN_OBJ_DIR)/test_c_test_cinder_power.o $(ASAN_OBJ_DIR)/src_cinder_power_config.o $(ASAN_OBJ_DIR)/src_cinderd_power.o $(ASAN_OBJ_DIR)/src_cinder_wire.o
	@mkdir -p $(ASAN_DIR)
	$(CC) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_firmware: $(ASAN_OBJ_DIR)/test_c_test_cinder_firmware.o $(ASAN_OBJ_DIR)/src_cinder_firmware.o
	@mkdir -p $(ASAN_DIR)
	$(CC) $(ASAN_LDFLAGS) $^ -o $@
$(ASAN_DIR)/test_cinder_bar_trap: tests/test_cinder_bar_trap.c src/cinder_bar_trap.c src/cinder_bar_trap.h
	@mkdir -p $(ASAN_DIR)
	$(CC) $(CINDER_MOD_CFLAGS) -fsanitize=undefined -fno-omit-frame-pointer tests/test_cinder_bar_trap.c src/cinder_bar_trap.c -lpthread -o $@

$(ASAN_DIR)/test_cinder_slab_pool: $(ASAN_OBJ_DIR)/test_c_test_cinder_slab_pool.o $(ASAN_OBJ_DIR)/src_cinder_slab_pool.o
	@mkdir -p $(ASAN_DIR)
	$(CC) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_kfd_sysfs: $(ASAN_OBJ_DIR)/test_c_test_cinder_kfd_sysfs.o $(ASAN_OBJ_DIR)/src_cinder_kfd_sysfs.o
	@mkdir -p $(ASAN_DIR)
	$(CC) $(ASAN_LDFLAGS) $^ -o $@

$(ASAN_DIR)/test_cinder_metal_ring: $(ASAN_OBJ_DIR)/test_c_test_cinder_metal_ring.o $(ASAN_OBJ_DIR)/src_cinder_metal_ring.o
	@mkdir -p $(ASAN_DIR)
	$(CC) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_engine_gguf: $(ASAN_OBJ_DIR)/test_cpp_test_engine_gguf.o $(ASAN_ENGINE_CPU_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_gguf.o $(ASAN_ENGINE_CPU_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -lpthread -o $@

$(ASAN_DIR)/test_engine_mlx: $(ASAN_OBJ_DIR)/test_cpp_test_engine_mlx.o $(ASAN_ENGINE_CPU_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_mlx.o $(ASAN_ENGINE_CPU_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -lpthread -o $@

$(ASAN_DIR)/test_engine_fp8: $(ASAN_OBJ_DIR)/test_cpp_test_engine_fp8.o $(ASAN_ENGINE_CPU_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_fp8.o $(ASAN_ENGINE_CPU_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -lpthread -o $@

$(ASAN_DIR)/test_engine_fp4: $(ASAN_OBJ_DIR)/test_cpp_test_engine_fp4.o $(ASAN_ENGINE_CPU_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_fp4.o $(ASAN_ENGINE_CPU_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -lpthread -o $@

$(ASAN_DIR)/test_engine_compressed_tensors: $(ASAN_OBJ_DIR)/test_cpp_test_engine_compressed_tensors.o $(ASAN_ENGINE_CPU_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_compressed_tensors.o $(ASAN_ENGINE_CPU_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -lpthread -o $@

# Sanitizer build of the compressed-tensors test, linked next to the release test binaries.
build/test_engine_compressed_tensors_asan: $(ASAN_DIR)/test_engine_compressed_tensors
	ln -sf asan/test_engine_compressed_tensors $@

$(ASAN_DIR)/test_engine_exl3: $(ASAN_OBJ_DIR)/test_cpp_test_engine_exl3.o $(ASAN_ENGINE_CPU_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_exl3.o $(ASAN_ENGINE_CPU_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -lpthread -o $@

$(ASAN_DIR)/test_engine_mla: $(ASAN_OBJ_DIR)/test_cpp_test_engine_mla.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_mla.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_glm5: $(ASAN_OBJ_DIR)/test_cpp_test_engine_glm5.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_glm5.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_inkling2: $(ASAN_OBJ_DIR)/test_cpp_test_engine_inkling2.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_inkling2.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_moe_grouping: $(ASAN_OBJ_DIR)/test_cpp_test_engine_moe_grouping.o $(ASAN_ENGINE_CPU_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_moe_grouping.o $(ASAN_ENGINE_CPU_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -lpthread -o $@

$(ASAN_DIR)/test_engine_prefill_math: $(ASAN_OBJ_DIR)/test_cpp_test_engine_prefill_math.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -o $@

$(ASAN_DIR)/test_engine_perf_profiler: $(ASAN_OBJ_DIR)/test_cpp_test_engine_perf_profiler.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_perf_profiler.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_ring1_contracts: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ring1_contracts.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_hip_graph_cache.o $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ring1_contracts.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_OBJ_DIR)/engine_hip_graph_cache.o -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_kv_pool: $(ASAN_OBJ_DIR)/test_cpp_test_engine_kv_pool.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_kv_pool.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
$(ASAN_DIR)/test_mock_hip.dylib: tests/mock_hip.c tests/mock_hip.h
	@mkdir -p $(ASAN_DIR)
	$(CC) $(CINDER_MOD_CFLAGS) -fPIC -dynamiclib -fsanitize=address,undefined -fno-omit-frame-pointer tests/mock_hip.c -o $@

$(ASAN_DIR)/test_engine_hip_mock: $(ASAN_OBJ_DIR)/test_cpp_test_engine_hip_mock.o $(ASAN_ENGINE_HIP_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_hip_mock.o $(ASAN_ENGINE_HIP_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_inkling2_hip_mock: $(ASAN_OBJ_DIR)/test_cpp_test_engine_inkling2_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_inkling2_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_scope_hip_mock: $(ASAN_OBJ_DIR)/test_cpp_test_engine_scope_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_scope_hip_mock.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_batch: $(ASAN_OBJ_DIR)/test_cpp_test_engine_batch.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_batch.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_scope: $(ASAN_OBJ_DIR)/test_cpp_test_engine_scope.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_scope.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_scope_store: $(ASAN_OBJ_DIR)/test_cpp_test_scope_store.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_scope_lens.o $(ASAN_OBJ_DIR)/engine_scope_store.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lsqlite3 -framework Accelerate -lpthread -o $@

$(ASAN_DIR)/test_scope_steer: $(ASAN_OBJ_DIR)/test_cpp_test_scope_steer.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_scope_steer.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@

$(ASAN_DIR)/test_scope_jobs: $(ASAN_OBJ_DIR)/test_cpp_test_scope_jobs.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_OBJ_DIR)/engine_scope_fit.o $(ASAN_OBJ_DIR)/engine_scope_jobs.o $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_scope_jobs.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_OBJ_DIR)/engine_scope_fit.o $(ASAN_OBJ_DIR)/engine_scope_jobs.o $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_parity: $(ASAN_OBJ_DIR)/test_cpp_test_engine_parity.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_parity.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_serve: $(ASAN_OBJ_DIR)/test_cpp_test_engine_serve.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_serve.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_scope_live: $(ASAN_OBJ_DIR)/test_cpp_test_scope_live.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_scope_lens.o $(ASAN_OBJ_DIR)/engine_scope_live.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -framework Accelerate -lpthread -o $@

$(ASAN_DIR)/cinder-infer: $(ASAN_OBJ_DIR)/engine_main.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/engine_main.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_scope_server: $(ASAN_OBJ_DIR)/test_cpp_test_scope_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) $(METAL_DYLIB) $(ASAN_DIR)/cinder-infer
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_scope_server.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_ENGINE_SERVER_OBJS) $(ASAN_REL_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_grammar: $(ASAN_OBJ_DIR)/test_cpp_test_engine_grammar.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_grammar.o $(ASAN_OBJ_DIR)/engine_tool_call.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -o $@

$(ASAN_DIR)/test_engine_metal_quant: $(ASAN_OBJ_DIR)/test_mm_test_engine_metal_quant.o $(ASAN_OBJ_DIR)/engine_mm_metal_quant_ops.o $(ASAN_OBJ_DIR)/engine_mm_metal_quant_exl3.o $(ASAN_OBJ_DIR)/engine_mm_metal_quant_fp4.o $(ASAN_OBJ_DIR)/engine_quant_exl3.o $(ASAN_OBJ_DIR)/engine_quant_fp4.o $(ASAN_OBJ_DIR)/engine_quant_format.o $(ASAN_OBJ_DIR)/engine_ggml_dequant.o | $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -framework Metal -framework Foundation -o $@

$(ASAN_DIR)/test_engine_fp8_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_fp8_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_fp8_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_fp4_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_fp4_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_fp4_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_exl3_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_exl3_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_exl3_metal.o $(ASAN_ENGINE_CPU_OBJS) $(ASAN_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_inkling2_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_inkling2_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(METAL_DYLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_inkling2_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_mla_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_mla_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_mla_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_glm5_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_glm5_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_glm5_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@

$(ASAN_DIR)/test_engine_scope_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_scope_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_OBJ_DIR)/engine_scope_fit.o $(ASAN_OBJ_DIR)/engine_scope_jobs.o $(ASAN_METAL_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_scope_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/engine_scope_steer.o $(ASAN_OBJ_DIR)/engine_scope_fit.o $(ASAN_OBJ_DIR)/engine_scope_jobs.o $(ASAN_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_scope_steer_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_scope_steer_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_scope_steer_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_perf_metal: $(ASAN_OBJ_DIR)/test_mm_test_engine_perf_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_mm_test_engine_perf_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_ring1_metal: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ring1_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ring1_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_ring2_metal: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ring2_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ring2_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
$(ASAN_DIR)/test_engine_ring3_metal: $(ASAN_OBJ_DIR)/test_cpp_test_engine_ring3_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $(ASAN_OBJ_DIR)/test_cpp_test_engine_ring3_metal.o $(ASAN_ENGINE_FULL_OBJS) $(ASAN_METAL_OBJS) -L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/../metal -framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
$(ASAN_DIR)/test_cinder_cli: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_cli.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_doctor.o $(ASAN_OBJ_DIR)/cli_cinder_hipcc.o $(ASAN_OBJ_DIR)/engine_json.o $(ASAN_OBJ_DIR)/src_cinder_wire.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_models_chat: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_models_chat.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_chat.o $(ASAN_OBJ_DIR)/engine_json.o $(ASAN_OBJ_DIR)/src_cinder_wire.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@
$(ASAN_DIR)/test_cinder_scope_cli: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_scope_cli.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_models.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_scope.o $(ASAN_ENGINE_STORE_OBJS) $(ASAN_OBJ_DIR)/engine_scope_lens.o $(ASAN_OBJ_DIR)/engine_scope_store.o $(ASAN_OBJ_DIR)/src_cinder_wire.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -framework Accelerate -lsqlite3 -lpthread -o $@


$(ASAN_DIR)/test_cinder_service_runtime: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_service_runtime.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_runtime.o $(ASAN_OBJ_DIR)/engine_json.o $(ASAN_OBJ_DIR)/src_cinder_wire.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_gpu_state: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_gpu_state.o $(ASAN_OBJ_DIR)/cli_cinder_gpu_state.o $(ASAN_OBJ_DIR)/engine_json.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_power_cli: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_power_cli.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_power.o $(ASAN_OBJ_DIR)/engine_json.o $(ASAN_OBJ_DIR)/src_cinder_wire.o $(ASAN_OBJ_DIR)/src_cinder_power_config.o $(ASAN_OBJ_DIR)/src_cinderd_power.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

$(ASAN_DIR)/test_cinder_gpu_cli: $(ASAN_OBJ_DIR)/test_cpp_test_cinder_gpu_cli.o $(ASAN_OBJ_DIR)/cli_cinder_paths.o $(ASAN_OBJ_DIR)/cli_cinder_daemon_check.o $(ASAN_OBJ_DIR)/cli_cinder_service.o $(ASAN_OBJ_DIR)/cli_cinder_gpu_state.o $(ASAN_OBJ_DIR)/cli_cinder_gpu.o $(ASAN_OBJ_DIR)/engine_json.o $(ASAN_OBJ_DIR)/src_cinder_wire.o
	@mkdir -p $(ASAN_DIR)
	$(CXX) $(ASAN_LDFLAGS) $^ -lpthread -o $@

-include $(wildcard $(ASAN_OBJ_DIR)/*.d)

ASAN_CPU_TEST_BINS := \
	$(ASAN_DIR)/test_cinder_wire \
	$(ASAN_DIR)/test_cinder_power \
	$(ASAN_DIR)/test_cinder_power_cli \
	$(ASAN_DIR)/test_cinder_firmware \
	$(ASAN_DIR)/test_cinder_bar_trap \
	$(ASAN_DIR)/test_cinder_slab_pool \
	$(ASAN_DIR)/test_cinder_kfd_sysfs \
	$(ASAN_DIR)/test_cinder_metal_ring \
	$(ASAN_DIR)/test_engine_gguf \
	$(ASAN_DIR)/test_engine_mlx \
	$(ASAN_DIR)/test_engine_fp8 \
	$(ASAN_DIR)/test_engine_fp4 \
	$(ASAN_DIR)/test_engine_compressed_tensors \
	$(ASAN_DIR)/test_engine_exl3 \
	$(ASAN_DIR)/test_engine_mla \
	$(ASAN_DIR)/test_engine_glm5 \
	$(ASAN_DIR)/test_engine_inkling2 \
	$(ASAN_DIR)/test_engine_moe_grouping \
	$(ASAN_DIR)/test_engine_prefill_math \
	$(ASAN_DIR)/test_engine_perf_profiler \
	$(ASAN_DIR)/test_engine_ring1_contracts \
	$(ASAN_DIR)/test_engine_kv_pool \
	$(ASAN_DIR)/test_mock_hip.dylib \
	$(ASAN_DIR)/test_engine_hip_mock \
	$(ASAN_DIR)/test_engine_inkling2_hip_mock \
	$(ASAN_DIR)/test_engine_scope_hip_mock \
	$(ASAN_DIR)/test_engine_batch \
	$(ASAN_DIR)/test_engine_scope \
	$(ASAN_DIR)/test_scope_store \
	$(ASAN_DIR)/test_scope_steer \
	$(ASAN_DIR)/test_scope_jobs \
	$(ASAN_DIR)/test_engine_parity \
	$(ASAN_DIR)/test_engine_serve \
	$(ASAN_DIR)/test_scope_live \
	$(ASAN_DIR)/test_scope_server \
	$(ASAN_DIR)/test_engine_grammar \
	$(ASAN_DIR)/test_cinder_cli \
	$(ASAN_DIR)/test_cinder_models_chat \
	$(ASAN_DIR)/test_cinder_service_runtime \
	$(ASAN_DIR)/test_cinder_gpu_state \
	$(ASAN_DIR)/test_cinder_gpu_cli \
	$(ASAN_DIR)/test_cinder_scope_cli

ASAN_METAL_TEST_BINS := \
	$(ASAN_DIR)/test_engine_metal_quant \
	$(ASAN_DIR)/test_engine_fp8_metal \
	$(ASAN_DIR)/test_engine_fp4_metal \
	$(ASAN_DIR)/test_engine_exl3_metal \
	$(ASAN_DIR)/test_engine_inkling2_metal \
	$(ASAN_DIR)/test_engine_mla_metal \
	$(ASAN_DIR)/test_engine_glm5_metal \
	$(ASAN_DIR)/test_engine_scope_metal \
	$(ASAN_DIR)/test_engine_scope_steer_metal \
	$(ASAN_DIR)/test_engine_perf_metal \
	$(ASAN_DIR)/test_engine_ring1_metal \
	$(ASAN_DIR)/test_engine_ring2_metal \
	$(ASAN_DIR)/test_engine_ring3_metal
ASAN_TEST_BINS := $(ASAN_CPU_TEST_BINS) $(ASAN_METAL_TEST_BINS)

test-asan-cpu: check-format-seams $(ASAN_TEST_BINS)
	./$(ASAN_DIR)/test_cinder_wire
	./$(ASAN_DIR)/test_cinder_power
	./$(ASAN_DIR)/test_cinder_power_cli
	./$(ASAN_DIR)/test_cinder_firmware
	./$(ASAN_DIR)/test_cinder_bar_trap
	./$(ASAN_DIR)/test_cinder_slab_pool
	./$(ASAN_DIR)/test_cinder_kfd_sysfs
	./$(ASAN_DIR)/test_cinder_metal_ring
	./$(ASAN_DIR)/test_engine_gguf
	./$(ASAN_DIR)/test_engine_mlx
	./$(ASAN_DIR)/test_engine_fp8
	./$(ASAN_DIR)/test_engine_fp4
	./$(ASAN_DIR)/test_engine_compressed_tensors
	./$(ASAN_DIR)/test_engine_exl3
	./$(ASAN_DIR)/test_engine_mla
	./$(ASAN_DIR)/test_engine_glm5
	./$(ASAN_DIR)/test_engine_inkling2
	./$(ASAN_DIR)/test_engine_moe_grouping
	./$(ASAN_DIR)/test_engine_prefill_math
	./$(ASAN_DIR)/test_engine_perf_profiler
	./$(ASAN_DIR)/test_engine_ring1_contracts
	./$(ASAN_DIR)/test_engine_kv_pool --cpu-only
	./$(ASAN_DIR)/test_engine_hip_mock ./$(ASAN_DIR)/test_mock_hip.dylib
	./$(ASAN_DIR)/test_engine_inkling2_hip_mock ./$(ASAN_DIR)/test_mock_hip.dylib
	./$(ASAN_DIR)/test_engine_scope_hip_mock ./$(ASAN_DIR)/test_mock_hip.dylib
	./$(ASAN_DIR)/test_engine_batch
	./$(ASAN_DIR)/test_engine_scope
	./$(ASAN_DIR)/test_scope_store
	./$(ASAN_DIR)/test_scope_steer
	./$(ASAN_DIR)/test_scope_jobs
	./$(ASAN_DIR)/test_engine_parity --cpu-only
	./$(ASAN_DIR)/test_engine_serve --cpu-only
	./$(ASAN_DIR)/test_scope_live
	./$(ASAN_DIR)/test_scope_server
	./$(ASAN_DIR)/test_engine_grammar
	./$(ASAN_DIR)/test_cinder_cli
	./$(ASAN_DIR)/test_cinder_models_chat
	./$(ASAN_DIR)/test_cinder_service_runtime
	./$(ASAN_DIR)/test_cinder_gpu_state
	./$(ASAN_DIR)/test_cinder_gpu_cli
	./$(ASAN_DIR)/test_cinder_scope_cli
	bash tests/test_cinder_gpu_lock.sh
	python3 tests/test_diff_perf_report.py

test-asan: test-asan-cpu
	./$(ASAN_DIR)/test_engine_metal_quant
	./$(ASAN_DIR)/test_engine_fp8_metal
	./$(ASAN_DIR)/test_engine_fp4_metal
	./$(ASAN_DIR)/test_engine_exl3_metal
	./$(ASAN_DIR)/test_engine_inkling2_metal
	./$(ASAN_DIR)/test_engine_mla_metal
	./$(ASAN_DIR)/test_engine_glm5_metal
	./$(ASAN_DIR)/test_engine_scope_metal
	./$(ASAN_DIR)/test_engine_scope_steer_metal
	./$(ASAN_DIR)/test_engine_perf_metal
	./$(ASAN_DIR)/test_engine_ring1_metal
	./$(ASAN_DIR)/test_engine_ring2_metal
	./$(ASAN_DIR)/test_engine_ring3_metal

libmlg-drm: $(MLG_DRM_OBJ_DIR)/libmlg_drm.dylib
libdrm-mlg: $(LIBDRM_MLG)/lib/libdrm_mlg.dylib
test-drm: build/test_cinder_drm
test-kfd-lx: build/test_cinder_kfd_lx
hsa: $(HSA_DYLIB)
test-hsa: build/test_cinder_hsa
test-hip: build/test_cinder_hip
metal: $(METAL_DYLIB)
test-metal-dual: build/test_cinder_metal_dual

build/tinygpu_bridge.o: src/tinygpu_bridge.c src/tinygpu_bridge.h src/cinder_slab_pool.h src/cinder_bar_trap.h
	@mkdir -p build
	$(CC) $(CFLAGS) -c src/tinygpu_bridge.c -o $@

build/cinder_slab_pool.o: src/cinder_slab_pool.c src/cinder_slab_pool.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) -c src/cinder_slab_pool.c -o $@

build/cinder_firmware.o: src/cinder_firmware.c src/cinder_firmware.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) -c src/cinder_firmware.c -o $@

build/cinder_gpu_host.o: src/cinder_gpu_host.c src/cinder_gpu_host.h src/cinder_firmware.h src/tinygpu_bridge.h
	@mkdir -p build
	$(CC) $(CFLAGS) -c src/cinder_gpu_host.c -o $@

build/cinder_wire.o: src/cinder_wire.c src/cinder_wire.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) -c src/cinder_wire.c -o $@

build/cinder_power_config.o: src/cinder_power_config.c src/cinder_power_config.h src/cinder_wire.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) -c src/cinder_power_config.c -o $@

build/cinderd_power.o: src/cinderd_power.c src/cinderd_power.h src/cinder_power_config.h src/cinder_wire.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) -c src/cinderd_power.c -o $@

build/cinderd_power_hw.o: src/cinderd_power_hw.c src/cinderd_power.h src/cinder_wire.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) -c src/cinderd_power_hw.c -o $@

build/cinder_bar_trap.o: src/cinder_bar_trap.c src/cinder_bar_trap.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) -c src/cinder_bar_trap.c -o $@

build/cinder_kfd_sysfs.o: src/cinder_kfd_sysfs.c src/cinder_kfd_sysfs.h src/cinder_wire.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) -c src/cinder_kfd_sysfs.c -o $@

build/cinderd_device.o: src/cinderd_device.c src/cinderd_device.h src/cinder_kfd_sysfs.h src/cinder_wire.h src/tinygpu_bridge.h
	@mkdir -p build
	$(CC) $(CFLAGS) -c src/cinderd_device.c -o $@

build/cinderd.o: src/cinderd.c src/cinder_gpu_host.h src/cinder_kfd_sysfs.h src/cinder_slab_pool.h src/cinder_wire.h src/cinderd_device.h src/cinderd_hsa.h src/cinder_power_config.h src/cinderd_power.h src/tinygpu_bridge.h
	@mkdir -p build
	$(CC) $(CFLAGS) -c src/cinderd.c -o $@

build/cinderd_hsa.o: src/cinderd_hsa.cpp src/cinderd_hsa.h src/cinderd_device.h src/cinder_kfd_sysfs.h src/cinder_wire.h src/tinygpu_bridge.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c src/cinderd_hsa.cpp -o $@

build/cinder_probe: src/cinder_probe.c src/cinder_gpu_host.h src/tinygpu_bridge.h build/cinder_gpu_host.o build/cinder_firmware.o build/tinygpu_bridge.o build/cinder_slab_pool.o build/cinder_bar_trap.o $(MLG_LIB)
	@mkdir -p build
	$(CC) $(CFLAGS) src/cinder_probe.c build/cinder_gpu_host.o build/cinder_firmware.o build/tinygpu_bridge.o build/cinder_slab_pool.o build/cinder_bar_trap.o $(MLG_LIB) $(LDFLAGS) -o $@
	@echo "Built $@"

build/cinder_compute_smoke: src/cinder_compute_smoke.cpp src/cinder_gpu_host.h src/tinygpu_bridge.h build/cinder_gpu_host.o build/cinder_firmware.o build/tinygpu_bridge.o build/cinder_slab_pool.o build/cinder_bar_trap.o $(MLG_LIB)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/cinder_compute_smoke.cpp build/cinder_gpu_host.o build/cinder_firmware.o build/tinygpu_bridge.o build/cinder_slab_pool.o build/cinder_bar_trap.o $(MLG_LIB) $(LDFLAGS) -o $@
	@echo "Built $@"

build/cinderd: build/cinderd.o build/cinder_power_config.o build/cinderd_power.o build/cinderd_power_hw.o build/cinderd_device.o build/cinderd_hsa.o build/cinder_gpu_host.o build/cinder_firmware.o build/cinder_kfd_sysfs.o build/cinder_wire.o build/cinder_bar_trap.o build/cinder_slab_pool.o build/tinygpu_bridge.o $(MLG_LIB)
	@mkdir -p build
	$(CXX) $(MACOS_MIN_FLAG) build/cinderd.o build/cinder_power_config.o build/cinderd_power.o build/cinderd_power_hw.o build/cinderd_device.o build/cinderd_hsa.o build/cinder_gpu_host.o build/cinder_firmware.o build/cinder_kfd_sysfs.o build/cinder_wire.o build/cinder_bar_trap.o build/cinder_slab_pool.o build/tinygpu_bridge.o $(MLG_LIB) $(LDFLAGS) -o $@
	@echo "Built $@"

build/cinder-stat: src/cinder_stat.c build/cinder_wire.o src/cinder_wire.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) src/cinder_stat.c build/cinder_wire.o -lpthread -o $@
	@echo "Built $@"

build/test_cinder_wire: tests/test_cinder_wire.c build/cinder_wire.o src/cinder_wire.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) tests/test_cinder_wire.c build/cinder_wire.o -lpthread -o $@
	@echo "Built $@"

build/test_cinder_power: tests/test_cinder_power.c build/cinder_power_config.o build/cinderd_power.o build/cinder_wire.o src/cinder_power_config.h src/cinderd_power.h src/cinder_wire.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) tests/test_cinder_power.c build/cinder_power_config.o build/cinderd_power.o build/cinder_wire.o -lpthread -o $@
	@echo "Built $@"

build/test_cinder_firmware: tests/test_cinder_firmware.c build/cinder_firmware.o src/cinder_firmware.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) tests/test_cinder_firmware.c build/cinder_firmware.o -o $@
	@echo "Built $@"

build/test_cinder_bar_trap: tests/test_cinder_bar_trap.c build/cinder_bar_trap.o src/cinder_bar_trap.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) tests/test_cinder_bar_trap.c build/cinder_bar_trap.o -lpthread -o $@
	@echo "Built $@"

build/test_cinder_slab_pool: tests/test_cinder_slab_pool.c build/cinder_slab_pool.o src/cinder_slab_pool.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) tests/test_cinder_slab_pool.c build/cinder_slab_pool.o -lpthread -o $@
	@echo "Built $@"

build/test_cinder_kfd_sysfs: tests/test_cinder_kfd_sysfs.c build/cinder_kfd_sysfs.o src/cinder_kfd_sysfs.h src/cinder_wire.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) tests/test_cinder_kfd_sysfs.c build/cinder_kfd_sysfs.o -o $@
	@echo "Built $@"

$(HSA_OBJ_DIR)/%.o: $(HSA_SRC)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(HSA_RT_CXXFLAGS) -c $< -o $@

$(HSA_OBJ_DIR)/transport_cinder.o: src/transport_cinder.cpp src/cinder_wire.h src/cinder_bar_trap.h
	@mkdir -p $(dir $@)
	$(CXX) $(HSA_RT_CXXFLAGS) -c $< -o $@

$(HSA_OBJ_DIR)/cinder_wire.o: src/cinder_wire.c src/cinder_wire.h
	@mkdir -p $(dir $@)
	$(CC) $(HSA_RT_CFLAGS) -c $< -o $@

$(HSA_OBJ_DIR)/cinder_bar_trap.o: src/cinder_bar_trap.c src/cinder_bar_trap.h
	@mkdir -p $(dir $@)
	$(CC) $(HSA_RT_CFLAGS) -c $< -o $@

$(HSA_DYLIB): $(HSA_RT_OBJS)
	@mkdir -p $(HSA_OUT_DIR)
	$(CXX) $(MACOS_MIN_FLAG) -dynamiclib -install_name @rpath/libhsa-runtime64.1.dylib $(HSA_RT_OBJS) \
		-compatibility_version 1.0 -current_version 0.1.0 -lpthread -o $@
	ln -sf libhsa-runtime64.0.1.0.dylib $(HSA_OUT_DIR)/libhsa-runtime64.1.dylib
	ln -sf libhsa-runtime64.1.dylib $(HSA_OUT_DIR)/libhsa-runtime64.dylib
	codesign --force --sign - $@ 2>/dev/null || true
	@echo "Built $@ (zero-SIP cinderd HSA runtime)"

build/test_cinder_hsa: src/test_cinder_hsa.cpp $(HSA_DYLIB)
	@mkdir -p build
	$(CXX) -std=c++20 -O2 -g -Wall -Wextra -I$(HSA_PUB) -I$(HSA_INC) \
		src/test_cinder_hsa.cpp -L$(HSA_OUT_DIR) -lhsa-runtime64 \
		-Wl,-rpath,@executable_path/hsa -lpthread -o $@
	@echo "Built $@"

$(MLG_DRM_OBJ_DIR)/mlg_drm.o: $(MLG_DIR)/libmlg_drm/src/mlg_drm.c
	@mkdir -p $(dir $@)
	$(CC) $(MLG_DRM_CFLAGS) -c $< -o $@

$(MLG_DRM_OBJ_DIR)/mlg_transport_cinder.o: src/mlg_transport_cinder.c src/cinder_wire.h src/cinder_bar_trap.h src/cinder_kfd_sysfs.h src/cinder_mlg_ext.h
	@mkdir -p $(dir $@)
	$(CC) $(MLG_DRM_CFLAGS) -c $< -o $@

$(MLG_DRM_OBJ_DIR)/cinder_wire.o: src/cinder_wire.c src/cinder_wire.h
	@mkdir -p $(dir $@)
	$(CC) $(CINDER_MOD_CFLAGS) -fPIC -fvisibility=hidden -c $< -o $@

$(MLG_DRM_OBJ_DIR)/cinder_bar_trap.o: src/cinder_bar_trap.c src/cinder_bar_trap.h
	@mkdir -p $(dir $@)
	$(CC) $(CINDER_MOD_CFLAGS) -fPIC -fvisibility=hidden -c $< -o $@

$(MLG_DRM_OBJ_DIR)/cinder_kfd_sysfs.o: src/cinder_kfd_sysfs.c src/cinder_kfd_sysfs.h src/cinder_wire.h
	@mkdir -p $(dir $@)
	$(CC) $(CINDER_MOD_CFLAGS) -fPIC -fvisibility=hidden -c $< -o $@

$(MLG_DRM_OBJ_DIR)/lx_frame.o: $(MLG_DIR)/linuxu/src/amdgpu-rt/lx_frame.c
	@mkdir -p $(dir $@)
	$(CC) $(MLG_DRM_CFLAGS) -c $< -o $@

$(MLG_DRM_OBJ_DIR)/lx_describe.o: $(MLG_DIR)/linuxu/src/amdgpu-rt/lx_describe.c
	@mkdir -p $(dir $@)
	$(CC) $(MLG_DRM_CFLAGS) -c $< -o $@

$(MLG_DRM_OBJ_DIR)/libmlg_drm.dylib: $(MLG_DRM_OBJS)
	@rm -f $(MLG_DRM_OBJ_DIR)/libmlg_drm.a
	ar rcs $(MLG_DRM_OBJ_DIR)/libmlg_drm.a $(MLG_DRM_OBJS)
	$(CC) $(MACOS_MIN_FLAG) -dynamiclib -install_name @rpath/libmlg_drm.dylib $(MLG_DRM_OBJS) \
		-compatibility_version $(MLG_LX_ABI).0 -current_version $(MLG_LX_ABI).0 \
		-lpthread -o $@
	@echo "Built $@ (ABI $(MLG_LX_ABI), zero-SIP cinderd transport)"

$(LIBDRM_MLG)/include/libdrm/%.h: $(LINUX_DIR)/include/uapi/drm/%.h
	@mkdir -p $(dir $@)
	sed -E -e 's/([[:space:](])(__user|__force|__iomem)[[:space:]]/\1/g' $< > $@

$(LIBDRM_MLG)/include/libdrm/linux/%.h: $(LINUX_DIR)/include/uapi/linux/%.h
	@mkdir -p $(dir $@)
	cp $< $@

$(LIBDRM_MLG)/include/rt/lx_abi.h: $(MLG_INC)/rt/lx_abi.h
	@mkdir -p $(dir $@)
	cp $< $@

$(CINDER_UAPI_DIR)/drm/%.h: $(LINUX_DIR)/include/uapi/drm/%.h
	@mkdir -p $(dir $@)
	sed -E -e 's/([[:space:](])(__user|__force|__iomem)[[:space:]]/\1/g' $< > $@

$(CINDER_UAPI_DIR)/linux/kfd_%.h: $(LINUX_DIR)/include/uapi/linux/kfd_%.h
	@mkdir -p $(dir $@)
	sed -E -e 's/([[:space:](])(__user|__force|__iomem)[[:space:]]/\1/g' $< > $@

$(CINDER_UAPI_DIR)/linux/sync_file.h: $(LINUX_DIR)/include/uapi/linux/sync_file.h
	@mkdir -p $(dir $@)
	sed -E -e 's/([[:space:](])(__user|__force|__iomem)[[:space:]]/\1/g' $< > $@

$(CINDER_UAPI_DIR)/linux/bits.h: $(LINUX_DIR)/include/uapi/linux/bits.h
	@mkdir -p $(dir $@)
	cp $< $@

$(CINDER_UAPI_DIR)/linux/const.h: $(LINUX_DIR)/include/uapi/linux/const.h
	@mkdir -p $(dir $@)
	cp $< $@

$(CINDER_UAPI_DIR)/linux/ioctl.h: $(MLG_DIR)/libmlg_drm/compat/linux/ioctl.h
	@mkdir -p $(dir $@)
	cp $< $@

$(CINDER_UAPI_DIR)/linux/types.h: $(MLG_DIR)/libmlg_drm/compat/linux/types.h
	@mkdir -p $(dir $@)
	cp $< $@

$(CINDER_UAPI_DIR)/asm/ioctl.h: $(MLG_DIR)/libmlg_drm/compat/asm/ioctl.h
	@mkdir -p $(dir $@)
	cp $< $@

$(LIBDRM_MLG)/obj/%.o: $(MLG_DIR)/libmlg_drm/libdrm/src/%.c $(LIBDRM_MLG_HEADERS)
	@mkdir -p $(dir $@)
	$(CC) $(LIBDRM_MLG_CFLAGS) -c $< -o $@

$(LIBDRM_MLG)/lib/libdrm_mlg.dylib: $(MLG_DRM_OBJ_DIR)/libmlg_drm.dylib $(LIBDRM_MLG_HEADERS) $(LIBDRM_MLG_OBJS)
	@mkdir -p $(LIBDRM_MLG)/lib/pkgconfig $(LIBDRM_MLG)/include/libdrm
	cp $(MLG_DRM_OBJ_DIR)/libmlg_drm.dylib $(LIBDRM_MLG)/lib/
	$(CC) $(MACOS_MIN_FLAG) -dynamiclib -install_name @rpath/libdrm_mlg.dylib $(LIBDRM_MLG_OBJS) \
		-L$(LIBDRM_MLG)/lib -lmlg_drm -Wl,-rpath,@loader_path -framework CoreGraphics \
		-o $@
	cp $(MLG_DIR)/libmlg_drm/libdrm/include/xf86drm.h $(LIBDRM_MLG)/include/
	cp $(MLG_DIR)/libmlg_drm/libdrm/include/xf86drmMode.h $(LIBDRM_MLG)/include/
	cp $(MLG_DIR)/libmlg_drm/libdrm/include/libsync.h $(LIBDRM_MLG)/include/libdrm/
	cp $(MLG_DIR)/libmlg_drm/libdrm/include/amdgpu.h $(LIBDRM_MLG)/include/libdrm/
	cp $(MLG_DIR)/libmlg_drm/include/mlg_drm.h $(LIBDRM_MLG)/include/
	cp src/cinder_mlg_ext.h $(LIBDRM_MLG)/include/
	@root=$$(cd $(LIBDRM_MLG) && pwd); \
	printf 'prefix=%s\nlibdir=$${prefix}/lib\nincludedir=$${prefix}/include\n\nName: libdrm\nDescription: libdrm for Cinder (libmlg_drm over cinderd)\nVersion: $(LIBDRM_MLG_VERSION)\nLibs: -L$${libdir} -ldrm_mlg\nCflags: -I$${includedir} -I$${includedir}/libdrm\n' "$$root" \
		> $(LIBDRM_MLG)/lib/pkgconfig/libdrm.pc; \
	printf 'prefix=%s\nlibdir=$${prefix}/lib\nincludedir=$${prefix}/include\n\nName: libdrm_amdgpu\nDescription: libdrm_amdgpu for Cinder (libmlg_drm over cinderd)\nVersion: $(LIBDRM_MLG_VERSION)\nRequires: libdrm\nLibs: -L$${libdir} -ldrm_mlg\nCflags: -I$${includedir} -I$${includedir}/libdrm\n' "$$root" \
		> $(LIBDRM_MLG)/lib/pkgconfig/libdrm_amdgpu.pc
	@echo "Built $@ + pkg-config ($(LIBDRM_MLG))"

build/test_cinder_drm: src/test_cinder_drm.c $(LIBDRM_MLG)/lib/libdrm_mlg.dylib
	@mkdir -p build
	$(CC) -std=gnu11 -Wall -Wextra -O2 -g \
		-I$(LIBDRM_MLG)/include -I$(LIBDRM_MLG)/include/libdrm \
		src/test_cinder_drm.c \
		-L$(LIBDRM_MLG)/lib -ldrm_mlg -lmlg_drm \
		-Wl,-rpath,@executable_path/libdrm-mlg/lib \
		-lpthread -o $@
	@echo "Built $@"

build/test_cinder_kfd_lx: src/test_cinder_kfd_lx.c $(LIBDRM_MLG)/lib/libdrm_mlg.dylib
	@mkdir -p build
	$(CC) -std=gnu11 -Wall -Wextra -O2 -g \
		-I$(LIBDRM_MLG)/include -I$(CINDER_UAPI_DIR) -I$(HSA_INC) \
		src/test_cinder_kfd_lx.c \
		-L$(LIBDRM_MLG)/lib -lmlg_drm \
		-Wl,-rpath,@executable_path/libdrm-mlg/lib \
		-lpthread -o $@
	@echo "Built $@"

build/test_cinder_hip: src/test_cinder_hip.c
	@mkdir -p build
	$(CC) -std=gnu11 -Wall -Wextra -Werror -O2 -g src/test_cinder_hip.c -o $@
	@echo "Built $@"

build/cinder_metal_ring.o: src/cinder_metal_ring.c src/cinder_metal_ring.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) -c src/cinder_metal_ring.c -o $@

build/test_cinder_metal_ring: tests/test_cinder_metal_ring.c build/cinder_metal_ring.o src/cinder_metal_ring.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) tests/test_cinder_metal_ring.c build/cinder_metal_ring.o -lpthread -o $@
	@echo "Built $@"

$(METAL_OUT_DIR)/cinder_metal_ring.o: src/cinder_metal_ring.c src/cinder_metal_ring.h
	@mkdir -p $(METAL_OUT_DIR)
	$(CC) $(CINDER_MOD_CFLAGS) -fPIC -c src/cinder_metal_ring.c -o $@

$(METAL_OUT_DIR)/cinder_metal.o: src/cinder_metal.mm src/cinder_metal.h src/cinder_metal_ring.h
	@mkdir -p $(METAL_OUT_DIR)
	$(CXX) $(MACOS_MIN_FLAG) -ObjC++ -fno-objc-arc -std=c++20 -Wall -Wextra -Werror -fPIC -O2 -g -Isrc -c src/cinder_metal.mm -o $@

$(METAL_DYLIB): $(METAL_OUT_DIR)/cinder_metal.o $(METAL_OUT_DIR)/cinder_metal_ring.o
	@mkdir -p $(METAL_OUT_DIR)
	$(CXX) $(MACOS_MIN_FLAG) -dynamiclib -install_name @rpath/libcinder_metal.dylib \
		$(METAL_OUT_DIR)/cinder_metal.o $(METAL_OUT_DIR)/cinder_metal_ring.o \
		-framework Metal -framework Foundation -o $@
	codesign --force --sign - $@ 2>/dev/null || true
	@echo "Built $@ (Stage 2a zero-copy Metal fabric)"

build/test_cinder_metal_offline: tests/test_cinder_metal_offline.c $(METAL_DYLIB) src/cinder_metal.h src/cinder_metal_ring.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) tests/test_cinder_metal_offline.c \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal -lpthread -o $@
	@echo "Built $@"

build/test_cinder_metal_adapters: tests/test_cinder_metal_adapters.c $(METAL_DYLIB) src/cinder_metal.h src/cinder_metal_hip.h src/cinder_metal_hsa.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) tests/test_cinder_metal_adapters.c \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal -lpthread -o $@
	@echo "Built $@"

build/test_cinder_metal_dual: src/test_cinder_metal_dual.c $(METAL_DYLIB) src/cinder_metal.h src/cinder_metal_ring.h src/cinder_metal_hip.h src/cinder_metal_hsa.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) src/test_cinder_metal_dual.c \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal -lpthread -o $@
	@echo "Built $@"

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

build/engine/r9700_ops.hsaco: $(ENGINE_HIP_KERNEL_SRCS) scripts/cinder-hipcc.sh
	@mkdir -p build/engine
	@if [ -z "$$CINDER_ROCM_PATH" ] && [ ! -f build/rocm-sysroot/opt/rocm-7.0.0/include/hip/hip_runtime.h ]; then \
		echo "error: ROCm HIP headers missing (build/rocm-sysroot); run 'make rocm-sysroot' or 'make hip' first, or set CINDER_ROCM_PATH" >&2; \
		exit 1; \
	fi
	bash scripts/cinder-hipcc.sh --genco --offload-arch=gfx1201 -O3 -Wall -Wextra -Werror \
		-Iengine/kernels engine/kernels/r9700_ops.hip -o $@
	@echo "Built $@ (R9700 gfx1201 HIP kernels)"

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

test-engine-serve: build/test_engine_serve
	./build/test_engine_serve

test-engine-grammar: build/test_engine_grammar
	./build/test_engine_grammar

$(ENGINE_OBJ_DIR)/json.o: engine/json.cpp engine/json.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/gguf.o: engine/gguf.cpp engine/gguf.h engine/model_store.h engine/model_config.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/ggml_dequant.o: engine/ggml_dequant.cpp engine/ggml_dequant.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/quant_format.o: engine/quant_format.cpp engine/quant_format.h engine/quant_exl3.h engine/quant_fp4.h engine/ggml_dequant.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/quant_exl3.o: engine/quant_exl3.cpp engine/quant_exl3.h engine/quant_format.h engine/ggml_dequant.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/quant_fp4.o: engine/quant_fp4.cpp engine/quant_fp4.h engine/quant_format.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/safetensors_hf.o: engine/safetensors_hf.cpp engine/safetensors_hf.h engine/json.h engine/model_config.h engine/tokenizer.h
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

$(ENGINE_OBJ_DIR)/model_store.o: engine/model_store.cpp engine/model_store.h engine/gguf.h engine/mlx_safetensors.h engine/fp8_safetensors.h engine/fp4_safetensors.h engine/exl3_safetensors.h engine/compressed_tensors_safetensors.h engine/safetensors_hf.h engine/quant_format.h engine/json.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@
$(ENGINE_OBJ_DIR)/tokenizer.o: engine/tokenizer.cpp engine/tokenizer.h engine/gguf.h engine/json.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/grammar.o: engine/grammar.cpp engine/grammar.h engine/token_constraint.h engine/json.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/tool_call.o: engine/tool_call.cpp engine/tool_call.h engine/grammar.h engine/json.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/prefix_cache.o: engine/prefix_cache.cpp engine/prefix_cache.h engine/backend.h engine/scheduler.h engine/scope_types.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/kv_block_pool.o: engine/kv_block_pool.cpp engine/kv_block_pool.h engine/backend.h engine/ggml_dequant.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/backend_state_coordinator.o: engine/backend_state_coordinator.cpp engine/backend_state_coordinator.h engine/kv_block_pool.h engine/backend.h engine/model_config.h src/cinder_metal.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/model_weight_manifest.o: engine/model_weight_manifest.cpp engine/model_weight_manifest.h engine/model_store.h engine/model_config.h engine/ggml_dequant.h engine/quant_format.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/backend_cpu.o: engine/backend_cpu.cpp engine/backend.h engine/kv_block_pool.h engine/backend_state_coordinator.h engine/model_weight_manifest.h engine/ggml_dequant.h engine/quant_format.h engine/model_store.h engine/gguf.h engine/model_config.h src/cinder_metal.h src/cinder_metal_ring.h src/cinder_metal_hip.h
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

$(ENGINE_OBJ_DIR)/inkling2_cpu.o: engine/inkling2_cpu.cpp engine/inkling2_model.h engine/cpu_parallel.h engine/backend.h engine/kv_block_pool.h engine/ggml_dequant.h engine/quant_format.h engine/model_store.h engine/model_config.h src/cinder_metal.h src/cinder_metal_hip.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/metal_quant_ops.o: engine/metal_quant_ops.mm engine/metal_quant_ops.h engine/metal_quant_exl3.h engine/metal_quant_fp4.h engine/model_config.h engine/kernels/metal_params.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/metal_quant_exl3.o: engine/metal_quant_exl3.mm engine/metal_quant_exl3.h engine/metal_quant_ops.h engine/quant_exl3.h engine/model_config.h engine/kernels/metal_params.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/metal_quant_fp4.o: engine/metal_quant_fp4.mm engine/metal_quant_fp4.h engine/metal_quant_ops.h engine/quant_fp4.h engine/model_config.h engine/kernels/metal_params.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/backend_metal.o: engine/backend_metal.mm engine/artifact_paths.h engine/backend.h engine/perf_profiler.h engine/kv_block_pool.h engine/backend_state_coordinator.h engine/model_weight_manifest.h engine/metal_quant_ops.h engine/quant_format.h engine/ggml_dequant.h engine/model_store.h engine/gguf.h engine/model_config.h engine/kernels/metal_params.h $(ENGINE_METAL_EMBED) src/cinder_metal.h src/cinder_metal_ring.h src/cinder_metal_hip.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/inkling2_metal.o: engine/inkling2_metal.mm engine/artifact_paths.h engine/backend.h engine/inkling2_model.h engine/metal_quant_ops.h engine/quant_format.h engine/model_store.h engine/model_config.h engine/kernels/metal_params.h $(ENGINE_METAL_EMBED) src/cinder_metal.h src/cinder_metal_ring.h src/cinder_metal_hip.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/hip_quant_ops.o: engine/hip_quant_ops.cpp engine/hip_quant_ops.h engine/hip_quant_exl3.h engine/hip_quant_fp4.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/hip_quant_exl3.o: engine/hip_quant_exl3.cpp engine/hip_quant_exl3.h engine/hip_quant_ops.h engine/quant_exl3.h engine/quant_format.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/hip_quant_fp4.o: engine/hip_quant_fp4.cpp engine/hip_quant_fp4.h engine/hip_quant_ops.h engine/quant_fp4.h engine/quant_format.h engine/model_config.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/hip_graph_cache.o: engine/hip_graph_cache.cpp engine/hip_graph_cache.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/backend_hip.o: engine/backend_hip.cpp engine/artifact_paths.h engine/backend.h engine/perf_profiler.h engine/kv_block_pool.h engine/backend_state_coordinator.h engine/model_weight_manifest.h engine/mla_model.h engine/glm5_model.h engine/ggml_dequant.h engine/quant_format.h engine/hip_graph_cache.h engine/hip_quant_ops.h engine/model_store.h engine/gguf.h engine/model_config.h src/cinder_metal.h src/cinder_metal_ring.h src/cinder_metal_hip.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/inkling2_hip.o: engine/inkling2_hip.cpp engine/artifact_paths.h engine/inkling2_model.h engine/backend.h engine/kv_block_pool.h engine/hip_graph_cache.h engine/hip_quant_ops.h engine/quant_format.h engine/model_store.h engine/model_config.h src/cinder_metal.h src/cinder_metal_hip.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/scope_lens.o: engine/scope_lens.cpp engine/scope_lens.h engine/scope_types.h engine/backend.h engine/json.h engine/tokenizer.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/scheduler.o: engine/scheduler.cpp engine/scheduler.h engine/scope_types.h engine/scope_lens.h engine/prefix_cache.h engine/backend.h engine/model_store.h engine/tokenizer.h engine/model_config.h src/cinder_metal.h src/cinder_metal_ring.h src/cinder_metal_hip.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/scheduler_exec.o: engine/scheduler_exec.cpp engine/scheduler.h engine/scope_types.h engine/scope_lens.h engine/token_constraint.h engine/prefix_cache.h engine/reasoning_parser.h engine/sampling.h engine/backend.h engine/tokenizer.h engine/model_config.h src/cinder_metal.h src/cinder_metal_ring.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/sampling.o: engine/sampling.cpp engine/sampling.h engine/scheduler.h engine/scope_types.h engine/backend.h engine/tokenizer.h engine/model_config.h src/cinder_metal.h src/cinder_metal_ring.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/perf_profiler.o: engine/perf_profiler.cpp engine/perf_profiler.h engine/json.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_OBJ_DIR)/main.o: engine/main.cpp engine/cli_options.h engine/model_alias.h engine/scheduler.h engine/scope_types.h engine/scope_steer.h engine/scope_store.h engine/backend.h engine/model_store.h engine/gguf.h engine/tokenizer.h engine/model_config.h src/cinder_metal.h src/cinder_metal_ring.h src/cinder_metal_hip.h
	@mkdir -p $(ENGINE_OBJ_DIR)
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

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

build/cinder-infer: $(ENGINE_CORE_OBJS) $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/main.o $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_CORE_OBJS) $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/main.o \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal -Wl,-rpath,@executable_path/../../lib \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"

build/cinder-serve: $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(ENGINE_OBJ_DIR)/serve_main.o $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(ENGINE_OBJ_DIR)/serve_main.o \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal -Wl,-rpath,@executable_path/../../lib \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_gguf: tests/test_engine_gguf.cpp $(ENGINE_OBJ_DIR)/gguf.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/safetensors_hf.o $(ENGINE_OBJ_DIR)/mlx_safetensors.o $(ENGINE_OBJ_DIR)/fp8_safetensors.o $(ENGINE_OBJ_DIR)/fp4_safetensors.o $(ENGINE_OBJ_DIR)/exl3_safetensors.o $(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o $(ENGINE_OBJ_DIR)/model_store.o $(ENGINE_OBJ_DIR)/tokenizer.o $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/mla_model.o $(ENGINE_OBJ_DIR)/glm5_model.o $(ENGINE_OBJ_DIR)/backend_cpu.o $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_gguf.cpp $(ENGINE_OBJ_DIR)/gguf.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/safetensors_hf.o $(ENGINE_OBJ_DIR)/mlx_safetensors.o $(ENGINE_OBJ_DIR)/fp8_safetensors.o $(ENGINE_OBJ_DIR)/fp4_safetensors.o $(ENGINE_OBJ_DIR)/exl3_safetensors.o $(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o $(ENGINE_OBJ_DIR)/model_store.o $(ENGINE_OBJ_DIR)/tokenizer.o $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/mla_model.o $(ENGINE_OBJ_DIR)/glm5_model.o $(ENGINE_OBJ_DIR)/backend_cpu.o \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal -lpthread -o $@
	@echo "Built $@"

build/test_engine_mlx: tests/test_engine_mlx.cpp $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_mlx.cpp $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_fp8: tests/test_engine_fp8.cpp $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/gguf.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/safetensors_hf.o $(ENGINE_OBJ_DIR)/mlx_safetensors.o $(ENGINE_OBJ_DIR)/fp8_safetensors.o $(ENGINE_OBJ_DIR)/fp4_safetensors.o $(ENGINE_OBJ_DIR)/exl3_safetensors.o $(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o $(ENGINE_OBJ_DIR)/model_store.o $(ENGINE_OBJ_DIR)/tokenizer.o $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/mla_model.o $(ENGINE_OBJ_DIR)/glm5_model.o $(ENGINE_OBJ_DIR)/backend_cpu.o $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_fp8.cpp \
		$(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/gguf.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/safetensors_hf.o $(ENGINE_OBJ_DIR)/mlx_safetensors.o $(ENGINE_OBJ_DIR)/fp8_safetensors.o $(ENGINE_OBJ_DIR)/fp4_safetensors.o $(ENGINE_OBJ_DIR)/exl3_safetensors.o $(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o $(ENGINE_OBJ_DIR)/model_store.o $(ENGINE_OBJ_DIR)/tokenizer.o $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/mla_model.o $(ENGINE_OBJ_DIR)/glm5_model.o $(ENGINE_OBJ_DIR)/backend_cpu.o \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal -lpthread -o $@
	@echo "Built $@"

build/test_engine_fp4: tests/test_engine_fp4.cpp $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/gguf.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/safetensors_hf.o $(ENGINE_OBJ_DIR)/mlx_safetensors.o $(ENGINE_OBJ_DIR)/fp8_safetensors.o $(ENGINE_OBJ_DIR)/fp4_safetensors.o $(ENGINE_OBJ_DIR)/exl3_safetensors.o $(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o $(ENGINE_OBJ_DIR)/model_store.o $(ENGINE_OBJ_DIR)/tokenizer.o $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/mla_model.o $(ENGINE_OBJ_DIR)/glm5_model.o $(ENGINE_OBJ_DIR)/backend_cpu.o $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_fp4.cpp \
		$(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/gguf.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/safetensors_hf.o $(ENGINE_OBJ_DIR)/mlx_safetensors.o $(ENGINE_OBJ_DIR)/fp8_safetensors.o $(ENGINE_OBJ_DIR)/fp4_safetensors.o $(ENGINE_OBJ_DIR)/exl3_safetensors.o $(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o $(ENGINE_OBJ_DIR)/model_store.o $(ENGINE_OBJ_DIR)/tokenizer.o $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/mla_model.o $(ENGINE_OBJ_DIR)/glm5_model.o $(ENGINE_OBJ_DIR)/backend_cpu.o \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal -lpthread -o $@
	@echo "Built $@"

build/test_engine_compressed_tensors: tests/test_engine_compressed_tensors.cpp $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/gguf.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/safetensors_hf.o $(ENGINE_OBJ_DIR)/mlx_safetensors.o $(ENGINE_OBJ_DIR)/fp8_safetensors.o $(ENGINE_OBJ_DIR)/fp4_safetensors.o $(ENGINE_OBJ_DIR)/exl3_safetensors.o $(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o $(ENGINE_OBJ_DIR)/model_store.o $(ENGINE_OBJ_DIR)/tokenizer.o $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/mla_model.o $(ENGINE_OBJ_DIR)/glm5_model.o $(ENGINE_OBJ_DIR)/backend_cpu.o $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_compressed_tensors.cpp $(filter %.o,$^) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal -lpthread -o $@
	@echo "Built $@"

build/test_engine_exl3: tests/test_engine_exl3.cpp $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/gguf.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/safetensors_hf.o $(ENGINE_OBJ_DIR)/mlx_safetensors.o $(ENGINE_OBJ_DIR)/fp8_safetensors.o $(ENGINE_OBJ_DIR)/fp4_safetensors.o $(ENGINE_OBJ_DIR)/exl3_safetensors.o $(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o $(ENGINE_OBJ_DIR)/model_store.o $(ENGINE_OBJ_DIR)/tokenizer.o $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/mla_model.o $(ENGINE_OBJ_DIR)/glm5_model.o $(ENGINE_OBJ_DIR)/backend_cpu.o $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_exl3.cpp \
		$(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/gguf.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/safetensors_hf.o $(ENGINE_OBJ_DIR)/mlx_safetensors.o $(ENGINE_OBJ_DIR)/fp8_safetensors.o $(ENGINE_OBJ_DIR)/fp4_safetensors.o $(ENGINE_OBJ_DIR)/exl3_safetensors.o $(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o $(ENGINE_OBJ_DIR)/model_store.o $(ENGINE_OBJ_DIR)/tokenizer.o $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/mla_model.o $(ENGINE_OBJ_DIR)/glm5_model.o $(ENGINE_OBJ_DIR)/backend_cpu.o \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal -lpthread -o $@
	@echo "Built $@"
build/test_engine_mla: tests/test_engine_mla.cpp $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_mla.cpp $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_glm5: tests/test_engine_glm5.cpp $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_glm5.cpp $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_metal_quant: tests/test_engine_metal_quant.mm $(ENGINE_OBJ_DIR)/metal_quant_ops.o $(ENGINE_OBJ_DIR)/metal_quant_exl3.o $(ENGINE_OBJ_DIR)/metal_quant_fp4.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_metal_quant.mm $(ENGINE_OBJ_DIR)/metal_quant_ops.o $(ENGINE_OBJ_DIR)/metal_quant_exl3.o $(ENGINE_OBJ_DIR)/metal_quant_fp4.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/ggml_dequant.o \
		-framework Metal -framework Foundation -o $@
	@echo "Built $@"

build/test_engine_fp8_metal: tests/test_engine_fp8_metal.mm $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL_EMBED)
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_fp8_metal.mm $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_fp4_metal: tests/test_engine_fp4_metal.mm $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED)
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_fp4_metal.mm $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_exl3_metal: tests/test_engine_exl3_metal.mm $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED)
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_exl3_metal.mm $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_inkling2_metal: tests/test_engine_inkling2_metal.mm tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED)
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_inkling2_metal.mm $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_mla_metal: tests/test_engine_mla_metal.mm $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED)
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_mla_metal.mm $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_glm5_metal: tests/test_engine_glm5_metal.mm $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED)
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_glm5_metal.mm $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_mla_hip: tests/test_engine_mla_metal.mm $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED)
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) -DCINDER_LIVE_HIP_TEST=1 tests/test_engine_mla_metal.mm $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_glm5_hip: tests/test_engine_glm5_metal.mm $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED)
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) -DCINDER_LIVE_HIP_TEST=1 tests/test_engine_glm5_metal.mm $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_kernel_gate: tests/test_engine_kernel_gate.mm engine/moe_grouping.h engine/backend.h engine/metal_quant_ops.h engine/hip_quant_ops.h engine/quant_format.h engine/quant_exl3.h $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL_EMBED)
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_kernel_gate.mm $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_moe_grouping: tests/test_engine_moe_grouping.cpp engine/moe_grouping.h engine/backend.h engine/cli_options.h engine/scheduler.h engine/scope_types.h $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/gguf.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/safetensors_hf.o $(ENGINE_OBJ_DIR)/mlx_safetensors.o $(ENGINE_OBJ_DIR)/fp8_safetensors.o $(ENGINE_OBJ_DIR)/fp4_safetensors.o $(ENGINE_OBJ_DIR)/exl3_safetensors.o $(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o $(ENGINE_OBJ_DIR)/model_store.o $(ENGINE_OBJ_DIR)/tokenizer.o $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/mla_model.o $(ENGINE_OBJ_DIR)/glm5_model.o $(ENGINE_OBJ_DIR)/backend_cpu.o $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_moe_grouping.cpp \
		$(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/gguf.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/safetensors_hf.o $(ENGINE_OBJ_DIR)/mlx_safetensors.o $(ENGINE_OBJ_DIR)/fp8_safetensors.o $(ENGINE_OBJ_DIR)/fp4_safetensors.o $(ENGINE_OBJ_DIR)/exl3_safetensors.o $(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o $(ENGINE_OBJ_DIR)/model_store.o $(ENGINE_OBJ_DIR)/tokenizer.o $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/mla_model.o $(ENGINE_OBJ_DIR)/glm5_model.o $(ENGINE_OBJ_DIR)/backend_cpu.o \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal -lpthread -o $@
	@echo "Built $@"

build/test_engine_prefill_math: tests/test_engine_prefill_math.cpp engine/prefill_kernels.h engine/kv_block_pool.h
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_prefill_math.cpp -o $@
	@echo "Built $@"

build/test_engine_kv_pool: tests/test_engine_kv_pool.cpp $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_kv_pool.cpp $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_batch: tests/test_engine_batch.cpp $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_batch.cpp $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_scope: tests/test_engine_scope.cpp tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_scope.cpp $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_scope_metal: tests/test_engine_scope_metal.mm tests/inkling2_synth.h $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/scope_fit.o $(ENGINE_OBJ_DIR)/scope_jobs.o $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED)
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_scope_metal.mm $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/scope_fit.o $(ENGINE_OBJ_DIR)/scope_jobs.o $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
build/test_engine_scope_steer_metal: tests/test_engine_scope_steer_metal.mm tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB) $(ENGINE_METAL_EMBED)
	@mkdir -p build
	$(CXX) $(ENGINE_OBJCXXFLAGS) tests/test_engine_scope_steer_metal.mm $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_scope_store: tests/test_scope_store.cpp $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_CORE_OBJS) $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_scope_store.cpp $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
build/test_scope_steer: tests/test_scope_steer.cpp tests/inkling2_synth.h $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_CORE_OBJS) $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_scope_steer.cpp $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
test-scope-steer: build/test_scope_steer
	./build/test_scope_steer
build/test_scope_jobs: tests/test_scope_jobs.cpp tests/inkling2_synth.h $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/scope_fit.o $(ENGINE_OBJ_DIR)/scope_jobs.o $(ENGINE_CORE_OBJS) $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_scope_jobs.cpp $(ENGINE_OBJ_DIR)/scope_store.o $(ENGINE_OBJ_DIR)/scope_steer.o $(ENGINE_OBJ_DIR)/scope_fit.o $(ENGINE_OBJ_DIR)/scope_jobs.o $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
test-scope-jobs: build/test_scope_jobs
	./build/test_scope_jobs
build/test_engine_inkling2: tests/test_engine_inkling2.cpp tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_inkling2.cpp $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_parity: tests/test_engine_parity.cpp $(ENGINE_CORE_OBJS) $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_parity.cpp $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_serve: tests/test_engine_serve.cpp tests/inkling2_synth.h engine/model_alias.h $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_serve.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"
build/test_scope_live: tests/test_scope_live.cpp $(ENGINE_OBJ_DIR)/scope_live.o $(ENGINE_OBJ_DIR)/scope_lens.o $(ENGINE_STORE_OBJS)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) $^ -framework Accelerate -lpthread -o $@
	@echo "Built $@"

build/test_scope_server: tests/test_scope_server.cpp tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) $(METAL_DYLIB) build/cinder-infer
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_scope_server.cpp $(ENGINE_CORE_OBJS) $(ENGINE_SERVER_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lsqlite3 -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_grammar: tests/test_engine_grammar.cpp tests/test_engine_grammar_golden.inc $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/gguf.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/safetensors_hf.o $(ENGINE_OBJ_DIR)/mlx_safetensors.o $(ENGINE_OBJ_DIR)/fp8_safetensors.o $(ENGINE_OBJ_DIR)/fp4_safetensors.o $(ENGINE_OBJ_DIR)/exl3_safetensors.o $(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o $(ENGINE_OBJ_DIR)/model_store.o $(ENGINE_OBJ_DIR)/tokenizer.o $(ENGINE_OBJ_DIR)/mla_model.o $(ENGINE_OBJ_DIR)/glm5_model.o $(ENGINE_OBJ_DIR)/grammar.o $(ENGINE_OBJ_DIR)/tool_call.o
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_grammar.cpp $(filter %.o,$^) -o $@
	@echo "Built $@"

build/test_mock_hip.dylib: tests/mock_hip.c tests/mock_hip.h
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) -fPIC -dynamiclib tests/mock_hip.c -o $@
	@echo "Built $@"

build/test_engine_hip_mock: tests/test_engine_hip_mock.cpp tests/mock_hip.h engine/artifact_paths.h $(ENGINE_OBJ_DIR)/gguf.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/safetensors_hf.o $(ENGINE_OBJ_DIR)/mlx_safetensors.o $(ENGINE_OBJ_DIR)/fp8_safetensors.o $(ENGINE_OBJ_DIR)/fp4_safetensors.o $(ENGINE_OBJ_DIR)/exl3_safetensors.o $(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o $(ENGINE_OBJ_DIR)/model_store.o $(ENGINE_OBJ_DIR)/tokenizer.o $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/mla_model.o $(ENGINE_OBJ_DIR)/glm5_model.o $(ENGINE_OBJ_DIR)/hip_quant_ops.o $(ENGINE_OBJ_DIR)/hip_quant_exl3.o $(ENGINE_OBJ_DIR)/hip_quant_fp4.o $(ENGINE_OBJ_DIR)/hip_graph_cache.o $(ENGINE_OBJ_DIR)/perf_profiler.o $(ENGINE_OBJ_DIR)/backend_hip.o $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_hip_mock.cpp \
		$(ENGINE_OBJ_DIR)/gguf.o $(ENGINE_OBJ_DIR)/ggml_dequant.o $(ENGINE_OBJ_DIR)/quant_format.o $(ENGINE_OBJ_DIR)/quant_exl3.o $(ENGINE_OBJ_DIR)/quant_fp4.o $(ENGINE_OBJ_DIR)/safetensors_hf.o $(ENGINE_OBJ_DIR)/mlx_safetensors.o $(ENGINE_OBJ_DIR)/fp8_safetensors.o $(ENGINE_OBJ_DIR)/fp4_safetensors.o $(ENGINE_OBJ_DIR)/exl3_safetensors.o $(ENGINE_OBJ_DIR)/compressed_tensors_safetensors.o $(ENGINE_OBJ_DIR)/model_store.o $(ENGINE_OBJ_DIR)/tokenizer.o $(ENGINE_OBJ_DIR)/json.o $(ENGINE_OBJ_DIR)/kv_block_pool.o $(ENGINE_OBJ_DIR)/backend_state_coordinator.o $(ENGINE_OBJ_DIR)/model_weight_manifest.o $(ENGINE_OBJ_DIR)/mla_model.o $(ENGINE_OBJ_DIR)/glm5_model.o $(ENGINE_OBJ_DIR)/hip_quant_ops.o $(ENGINE_OBJ_DIR)/hip_quant_exl3.o $(ENGINE_OBJ_DIR)/hip_quant_fp4.o $(ENGINE_OBJ_DIR)/hip_graph_cache.o $(ENGINE_OBJ_DIR)/perf_profiler.o $(ENGINE_OBJ_DIR)/backend_hip.o \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_inkling2_hip_mock: tests/test_engine_inkling2_hip_mock.cpp tests/mock_hip.h $(ENGINE_CORE_OBJS) $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_inkling2_hip_mock.cpp $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/test_engine_scope_hip_mock: tests/test_engine_scope_hip_mock.cpp tests/mock_hip.h tests/inkling2_synth.h $(ENGINE_CORE_OBJS) $(METAL_DYLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/test_engine_scope_hip_mock.cpp $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

build/bench_engine_e2e: tests/bench_engine_e2e.cpp $(ENGINE_CORE_OBJS) $(METAL_DYLIB) $(ENGINE_METALLIB) $(ENGINE_METAL4_METALLIB)
	@mkdir -p build
	$(CXX) $(ENGINE_CXXFLAGS) tests/bench_engine_e2e.cpp $(ENGINE_CORE_OBJS) \
		-L$(METAL_OUT_DIR) -lcinder_metal -Wl,-rpath,@executable_path/metal \
		-framework Metal -framework Foundation -framework Accelerate -lpthread -ldl -o $@
	@echo "Built $@"

.PHONY: bench-e2e test-perf-profiler
bench-e2e: build/bench_engine_e2e
	./build/bench_engine_e2e --self-test

test-perf-profiler: $(ASAN_DIR)/test_engine_perf_profiler $(ASAN_DIR)/test_engine_ring1_contracts $(ASAN_DIR)/test_engine_perf_metal $(ASAN_DIR)/test_engine_ring1_metal $(ASAN_DIR)/test_engine_ring2_metal $(ASAN_DIR)/test_engine_ring3_metal build/bench_engine_e2e
	./$(ASAN_DIR)/test_engine_perf_profiler
	./$(ASAN_DIR)/test_engine_ring1_contracts
	./$(ASAN_DIR)/test_engine_perf_metal
	./$(ASAN_DIR)/test_engine_ring1_metal
	./$(ASAN_DIR)/test_engine_ring2_metal
	./$(ASAN_DIR)/test_engine_ring3_metal
	python3 tests/test_diff_perf_report.py
	./build/bench_engine_e2e --self-test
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
build/cinder: $(CLI_ALL_OBJS) $(CLI_OBJ_DIR)/cinder_main.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/scope_lens.o $(ENGINE_OBJ_DIR)/scope_store.o build/cinder_wire.o
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) $(CLI_ALL_OBJS) $(CLI_OBJ_DIR)/cinder_main.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/scope_lens.o $(ENGINE_OBJ_DIR)/scope_store.o build/cinder_wire.o -framework Accelerate -lsqlite3 -lpthread -o $@
	@echo "Built $@"

build/test_cinder_cli: tests/test_cinder_cli.cpp $(CLI_CORE_OBJS) $(ENGINE_OBJ_DIR)/json.o build/cinder_wire.o
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) tests/test_cinder_cli.cpp $(CLI_CORE_OBJS) $(ENGINE_OBJ_DIR)/json.o build/cinder_wire.o -lpthread -o $@
	@echo "Built $@"

build/test_cinder_models_chat: tests/test_cinder_models_chat.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_chat.o $(ENGINE_OBJ_DIR)/json.o build/cinder_wire.o
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) tests/test_cinder_models_chat.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_chat.o $(ENGINE_OBJ_DIR)/json.o build/cinder_wire.o -lpthread -o $@
	@echo "Built $@"
build/test_cinder_scope_cli: tests/test_cinder_scope_cli.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_models.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_scope.o $(ENGINE_STORE_OBJS) $(ENGINE_OBJ_DIR)/scope_lens.o $(ENGINE_OBJ_DIR)/scope_store.o build/cinder_wire.o
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) $^ -framework Accelerate -lsqlite3 -lpthread -o $@
	@echo "Built $@"
test-cinder-scope-cli: build/test_cinder_scope_cli
	./build/test_cinder_scope_cli


build/test_cinder_service_runtime: tests/test_cinder_service_runtime.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_runtime.o $(ENGINE_OBJ_DIR)/json.o build/cinder_wire.o
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) tests/test_cinder_service_runtime.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_runtime.o $(ENGINE_OBJ_DIR)/json.o build/cinder_wire.o -lpthread -o $@
	@echo "Built $@"

build/test_cinder_gpu_state: tests/test_cinder_gpu_state.cpp $(CLI_OBJ_DIR)/cinder_gpu_state.o $(ENGINE_OBJ_DIR)/json.o
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) tests/test_cinder_gpu_state.cpp $(CLI_OBJ_DIR)/cinder_gpu_state.o $(ENGINE_OBJ_DIR)/json.o -lpthread -o $@
	@echo "Built $@"

build/test_cinder_power_cli: tests/test_cinder_power_cli.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_power.o $(ENGINE_OBJ_DIR)/json.o build/cinder_wire.o build/cinder_power_config.o build/cinderd_power.o src/cli/cinder_power.h src/cinderd_power.h
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) tests/test_cinder_power_cli.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_power.o $(ENGINE_OBJ_DIR)/json.o build/cinder_wire.o build/cinder_power_config.o build/cinderd_power.o -lpthread -o $@
	@echo "Built $@"

build/test_cinder_gpu_cli: tests/test_cinder_gpu_cli.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_gpu_state.o $(CLI_OBJ_DIR)/cinder_gpu.o $(ENGINE_OBJ_DIR)/json.o build/cinder_wire.o
	@mkdir -p build
	$(CXX) $(CLI_CXXFLAGS) tests/test_cinder_gpu_cli.cpp $(CLI_OBJ_DIR)/cinder_paths.o $(CLI_OBJ_DIR)/cinder_daemon_check.o $(CLI_OBJ_DIR)/cinder_service.o $(CLI_OBJ_DIR)/cinder_gpu_state.o $(CLI_OBJ_DIR)/cinder_gpu.o $(ENGINE_OBJ_DIR)/json.o build/cinder_wire.o -lpthread -o $@
	@echo "Built $@"

clean:
	rm -rf build
