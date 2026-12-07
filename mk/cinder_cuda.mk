# Optional NVIDIA CUDA / libtinynv daemon, runtime, and offline test rules.
# Included at the bottom of the top-level Makefile.

MACUDA_DIR    ?= third_party/macuda
LIBTINYNV_DIR := $(MACUDA_DIR)/cuda-shim/libtinynv
LIBTINYNV_INC := $(MACUDA_DIR)/cuda-shim/include
LIBTINYNV_LIB := $(LIBTINYNV_DIR)/build/libtinynv.a

ifeq ($(origin WITH_AMD), undefined)
  WITH_AMD := $(if $(wildcard $(MLG_DIR)/Makefile),1,0)
endif
ifeq ($(origin WITH_CUDA), undefined)
  WITH_CUDA := $(if $(wildcard $(LIBTINYNV_DIR)/Makefile),1,0)
endif

CUDA_CLIENT_DYLIB := build/lib/libcinder_cuda.dylib
CUDA_CLIENT_CFLAGS := $(CINDER_MOD_CFLAGS) -fPIC -fvisibility=hidden

.PHONY: lib-tinynv cuda-client cinder-cuda-smoke cinderd-cuda test-cinder-cuda-wire

lib-tinynv:
	@MACUDA_DIR="$(MACUDA_DIR)" bash scripts/fetch-macuda.sh
	$(MAKE) -C $(LIBTINYNV_DIR) CC="$(CC)" -j$$(sysctl -n hw.ncpu) build/libtinynv.a

ifeq ($(wildcard $(LIBTINYNV_DIR)/Makefile),)
$(LIBTINYNV_LIB):
	@echo "error: $(LIBTINYNV_DIR) missing; run 'make lib-tinynv' (or 'bash scripts/fetch-macuda.sh') first" >&2
	@exit 1
else
$(LIBTINYNV_LIB):
	$(MAKE) -C $(LIBTINYNV_DIR) CC="$(CC)" -j$$(sysctl -n hw.ncpu) build/libtinynv.a
endif

build/cinder_cuda_wire.o: src/cinder_wire.c src/cinder_wire.h
	@mkdir -p build
	$(CC) $(CUDA_CLIENT_CFLAGS) -c src/cinder_wire.c -o $@

build/cinder_cuda_client.o: src/cinder_cuda_client.c src/cinder_wire.h
	@mkdir -p build
	$(CC) $(CUDA_CLIENT_CFLAGS) -c src/cinder_cuda_client.c -o $@

$(CUDA_CLIENT_DYLIB): build/cinder_cuda_client.o build/cinder_cuda_wire.o
	@mkdir -p $(dir $@)
	$(CC) $(MACOS_MIN_FLAG) -dynamiclib -Wl,-install_name,@rpath/libcinder_cuda.dylib $^ -lpthread -o $@
	@echo "Built $@"

cuda-client: $(CUDA_CLIENT_DYLIB)

build/cinder_cuda_smoke: src/cinder_cuda_smoke.c $(CUDA_CLIENT_DYLIB)
	@mkdir -p build
	$(CC) $(CINDER_MOD_CFLAGS) src/cinder_cuda_smoke.c -Lbuild/lib -lcinder_cuda -Wl,-rpath,@executable_path/lib -lpthread -o $@
	@echo "Built $@"

cinder-cuda-smoke: build/cinder_cuda_smoke

# Unified cinderd build when CUDA is enabled or AMD is disabled
CINDERD_CUDA_CFLAGS := $(CINDER_MOD_CFLAGS) -DCINDER_WITH_AMD=$(WITH_AMD) -DCINDER_WITH_CUDA=$(WITH_CUDA)
ifeq ($(WITH_AMD),1)
CINDERD_CUDA_CFLAGS += -I$(MLG_INC)
endif
ifeq ($(WITH_CUDA),1)
CINDERD_CUDA_CFLAGS += -I$(LIBTINYNV_INC)
endif

CINDERD_UNIFIED_OBJ := build/cinderd_amd$(WITH_AMD)_cuda$(WITH_CUDA).o
CINDERD_BRIDGE_OBJ  := build/tinygpu_bridge_amd$(WITH_AMD).o

$(CINDERD_UNIFIED_OBJ): src/cinderd.c src/cinder_wire.h src/tinygpu_bridge.h $(if $(filter 1,$(WITH_CUDA)),src/cinderd_cuda.h)
	@mkdir -p build
	$(CC) $(CINDERD_CUDA_CFLAGS) -c src/cinderd.c -o $@

$(CINDERD_BRIDGE_OBJ): src/tinygpu_bridge.c src/tinygpu_bridge.h
	@mkdir -p build
	$(CC) $(CINDERD_CUDA_CFLAGS) -c src/tinygpu_bridge.c -o $@

build/cinderd_cuda.o: src/cinderd_cuda.c src/cinderd_cuda.h src/cinder_firmware.h src/cinder_wire.h
	@mkdir -p build
	$(CC) $(CINDERD_CUDA_CFLAGS) -c src/cinderd_cuda.c -o $@

CINDERD_UNIFIED_OBJS := $(CINDERD_UNIFIED_OBJ) $(CINDERD_BRIDGE_OBJ) build/cinder_wire.o
ifeq ($(WITH_AMD),1)
CINDERD_UNIFIED_OBJS += \
	build/cinder_power_config.o build/cinderd_power.o build/cinderd_power_hw.o \
	build/cinderd_device.o build/cinderd_hsa.o build/cinder_gpu_host.o \
	build/cinder_firmware.o build/cinder_kfd_sysfs.o build/cinder_bar_trap.o \
	build/cinder_slab_pool.o $(MLG_LIB)
endif
ifeq ($(WITH_CUDA),1)
CINDERD_UNIFIED_OBJS += build/cinderd_cuda.o build/cinder_firmware.o $(LIBTINYNV_LIB)
endif

ifeq ($(WITH_AMD),0)
# Suppress Makefile's AMD-only object/archive recipes when building CUDA-only cinderd.
build/cinderd.o build/tinygpu_bridge.o build/cinder_gpu_host.o build/cinderd_device.o build/cinderd_hsa.o build/cinderd_power_hw.o $(MLG_LIB):
	@:
endif

ifneq ($(WITH_AMD)-$(WITH_CUDA),1-0)
build/cinderd: $(CINDERD_UNIFIED_OBJS)
	@mkdir -p build
	$(CXX) $(MACOS_MIN_FLAG) $(CINDERD_UNIFIED_OBJS) $(LDFLAGS) -o $@
	@echo "Built $@ (WITH_AMD=$(WITH_AMD) WITH_CUDA=$(WITH_CUDA))"
endif

ifeq ($(WITH_CUDA),1)
cinderd-cuda: $(CINDERD_UNIFIED_OBJS)
	@mkdir -p build
	$(CXX) $(MACOS_MIN_FLAG) $(CINDERD_UNIFIED_OBJS) $(LDFLAGS) -o build/cinderd
	@echo "Built build/cinderd (WITH_AMD=$(WITH_AMD) WITH_CUDA=$(WITH_CUDA))"
else
cinderd-cuda:
	$(MAKE) lib-tinynv
	$(MAKE) cinderd-cuda WITH_CUDA=1 WITH_AMD=$(WITH_AMD)
endif

# Offline ASan/UBSan test for Cinder Wire CUDA client <-> cinderd_cuda
$(ASAN_OBJ_DIR)/src_cinder_cuda_client.o: src/cinder_cuda_client.c src/cinder_wire.h
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CC) $(ASAN_CFLAGS) -DCINDER_CUDA_CLIENT_TEST_SEAMS=1 -c $< -o $@

$(ASAN_OBJ_DIR)/src_cinderd_cuda.o: src/cinderd_cuda.c src/cinderd_cuda.h src/cinder_firmware.h src/cinder_wire.h
	@mkdir -p $(ASAN_OBJ_DIR)
	$(CC) $(ASAN_CFLAGS) -DCINDER_WITH_CUDA=0 -c $< -o $@

$(ASAN_DIR)/test_cinder_cuda_wire: $(ASAN_OBJ_DIR)/test_c_test_cinder_cuda_wire.o $(ASAN_OBJ_DIR)/src_cinder_cuda_client.o $(ASAN_OBJ_DIR)/src_cinderd_cuda.o $(ASAN_OBJ_DIR)/src_cinder_wire.o
	@mkdir -p $(ASAN_DIR)
	$(CC) $(ASAN_LDFLAGS) $^ -lpthread -o $@

ASAN_TEST_BINS += $(ASAN_DIR)/test_cinder_cuda_wire
test-asan-cpu: $(ASAN_DIR)/test_cinder_cuda_wire

test-cinder-cuda-wire: $(ASAN_DIR)/test_cinder_cuda_wire
	./$(ASAN_DIR)/test_cinder_cuda_wire
