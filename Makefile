CC ?= clang
CXX ?= clang++
MLG_DIR ?= third_party/mac_linuxgpu
LINUX_DIR := $(MLG_DIR)/third_party/linux
MLG_LIB := $(MLG_DIR)/build-cinder/libmacamgdu-cinder.a
MLG_INC := $(MLG_DIR)/linuxu/headers
HSA_INC := $(MLG_DIR)/hsa/third_party/hsa/include
HSA_SRC := $(MLG_DIR)/hsa/src

CFLAGS := -O2 -g -Wall -Wextra -std=gnu11 -Isrc -I$(MLG_INC)
CXXFLAGS := -O2 -g -Wall -Wextra -std=c++20 -Isrc -I$(MLG_INC) -I$(HSA_INC) -I$(HSA_SRC)
LDFLAGS := -framework IOKit -framework CoreFoundation -lpthread

# libmlg_drm + libdrm_mlg backed by Cinder (zero-SIP Unix socket transport)
LIBDRM_MLG := build/libdrm-mlg
MLG_DRM_OBJ_DIR := build/libmlg_drm
MLG_DRM_CFLAGS := -std=gnu11 -Wall -Wextra -Werror -O2 -g -fPIC -DMLG_LX_CLIENT_BUILD \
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
	$(MLG_DRM_OBJ_DIR)/lx_frame.o \
	$(MLG_DRM_OBJ_DIR)/lx_describe.o

LIBDRM_MLG_SRCS := $(wildcard $(MLG_DIR)/libmlg_drm/libdrm/src/*.c)
LIBDRM_MLG_OBJS := $(addprefix $(LIBDRM_MLG)/obj/,$(notdir $(LIBDRM_MLG_SRCS:.c=.o)))
LIBDRM_MLG_UAPI := drm.h drm_mode.h drm_fourcc.h amdgpu_drm.h
LIBDRM_MLG_VERSION := 2.4.133
LIBDRM_MLG_HEADERS := \
	$(addprefix $(LIBDRM_MLG)/include/libdrm/,$(LIBDRM_MLG_UAPI) linux/bits.h linux/const.h) \
	$(LIBDRM_MLG)/include/rt/lx_abi.h

LIBDRM_MLG_CFLAGS := -std=c11 -Wall -Wextra -Werror -O2 -g -fPIC \
	-I$(MLG_DIR)/libmlg_drm/libdrm/include \
	-I$(MLG_DIR)/libmlg_drm/libdrm/src \
	-I$(MLG_DIR)/libmlg_drm/include \
	-I$(LIBDRM_MLG)/include/libdrm \
	-I$(LIBDRM_MLG)/include

.PHONY: all lib-cinder probe smoke cinderd libmlg-drm libdrm-mlg test-drm radv llama-vulkan clean

all: probe smoke cinderd libdrm-mlg test-drm

lib-cinder:
	$(MAKE) -C $(MLG_DIR) -f $(abspath mk/cinder_lib.mk) -j$$(sysctl -n hw.ncpu) lib-cinder

radv:
	bash scripts/build-radv.sh

llama-vulkan:
	bash scripts/build-llama-vulkan.sh

probe: build/cinder_probe
smoke: build/cinder_compute_smoke
cinderd: build/cinderd
libmlg-drm: $(MLG_DRM_OBJ_DIR)/libmlg_drm.dylib
libdrm-mlg: $(LIBDRM_MLG)/lib/libdrm_mlg.dylib
test-drm: build/test_cinder_drm

build/tinygpu_bridge.o: src/tinygpu_bridge.c src/tinygpu_bridge.h
	@mkdir -p build
	$(CC) $(CFLAGS) -c src/tinygpu_bridge.c -o $@

build/cinder_probe: src/cinder_probe.c build/tinygpu_bridge.o $(MLG_LIB)
	@mkdir -p build
	$(CC) $(CFLAGS) src/cinder_probe.c build/tinygpu_bridge.o $(MLG_LIB) $(LDFLAGS) -o $@
	@echo "Built $@"

build/cinder_compute_smoke: src/cinder_compute_smoke.cpp build/tinygpu_bridge.o $(MLG_LIB)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/cinder_compute_smoke.cpp build/tinygpu_bridge.o $(MLG_LIB) $(LDFLAGS) -o $@
	@echo "Built $@"

build/cinderd: src/cinderd.c src/cinder_wire.h build/tinygpu_bridge.o $(MLG_LIB)
	@mkdir -p build
	$(CC) $(CFLAGS) src/cinderd.c build/tinygpu_bridge.o $(MLG_LIB) $(LDFLAGS) -o $@
	@echo "Built $@"

$(MLG_DRM_OBJ_DIR)/mlg_drm.o: $(MLG_DIR)/libmlg_drm/src/mlg_drm.c
	@mkdir -p $(dir $@)
	$(CC) $(MLG_DRM_CFLAGS) -c $< -o $@

$(MLG_DRM_OBJ_DIR)/mlg_transport_cinder.o: src/mlg_transport_cinder.c src/cinder_wire.h
	@mkdir -p $(dir $@)
	$(CC) $(MLG_DRM_CFLAGS) -c $< -o $@

$(MLG_DRM_OBJ_DIR)/lx_frame.o: $(MLG_DIR)/linuxu/src/amdgpu-rt/lx_frame.c
	@mkdir -p $(dir $@)
	$(CC) $(MLG_DRM_CFLAGS) -c $< -o $@

$(MLG_DRM_OBJ_DIR)/lx_describe.o: $(MLG_DIR)/linuxu/src/amdgpu-rt/lx_describe.c
	@mkdir -p $(dir $@)
	$(CC) $(MLG_DRM_CFLAGS) -c $< -o $@

$(MLG_DRM_OBJ_DIR)/libmlg_drm.dylib: $(MLG_DRM_OBJS)
	@rm -f $(MLG_DRM_OBJ_DIR)/libmlg_drm.a
	ar rcs $(MLG_DRM_OBJ_DIR)/libmlg_drm.a $(MLG_DRM_OBJS)
	$(CC) -dynamiclib -install_name @rpath/libmlg_drm.dylib $(MLG_DRM_OBJS) \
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

$(LIBDRM_MLG)/obj/%.o: $(MLG_DIR)/libmlg_drm/libdrm/src/%.c $(LIBDRM_MLG_HEADERS)
	@mkdir -p $(dir $@)
	$(CC) $(LIBDRM_MLG_CFLAGS) -c $< -o $@

$(LIBDRM_MLG)/lib/libdrm_mlg.dylib: $(MLG_DRM_OBJ_DIR)/libmlg_drm.dylib $(LIBDRM_MLG_HEADERS) $(LIBDRM_MLG_OBJS)
	@mkdir -p $(LIBDRM_MLG)/lib/pkgconfig $(LIBDRM_MLG)/include/libdrm
	cp $(MLG_DRM_OBJ_DIR)/libmlg_drm.dylib $(LIBDRM_MLG)/lib/
	$(CC) -dynamiclib -install_name @rpath/libdrm_mlg.dylib $(LIBDRM_MLG_OBJS) \
		-L$(LIBDRM_MLG)/lib -lmlg_drm -Wl,-rpath,@loader_path -framework CoreGraphics \
		-o $@
	cp $(MLG_DIR)/libmlg_drm/libdrm/include/xf86drm.h $(LIBDRM_MLG)/include/
	cp $(MLG_DIR)/libmlg_drm/libdrm/include/xf86drmMode.h $(LIBDRM_MLG)/include/
	cp $(MLG_DIR)/libmlg_drm/libdrm/include/libsync.h $(LIBDRM_MLG)/include/libdrm/
	cp $(MLG_DIR)/libmlg_drm/libdrm/include/amdgpu.h $(LIBDRM_MLG)/include/libdrm/
	cp $(MLG_DIR)/libmlg_drm/include/mlg_drm.h $(LIBDRM_MLG)/include/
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

clean:
	rm -rf build
