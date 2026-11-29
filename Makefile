CC ?= clang
MLG_DIR ?= third_party/mac_linuxgpu
MLG_LIB := $(MLG_DIR)/build-cinder/libmacamgdu-cinder.a
MLG_INC := $(MLG_DIR)/linuxu/headers

CFLAGS := -O2 -g -Wall -Wextra -std=gnu11 -Isrc -I$(MLG_INC)
LDFLAGS := -framework IOKit -framework CoreFoundation -lpthread

.PHONY: all lib-cinder probe clean

all: probe

lib-cinder:
	$(MAKE) -C $(MLG_DIR) -f $(abspath mk/cinder_lib.mk) -j$$(sysctl -n hw.ncpu) lib-cinder

probe: build/cinder_probe

build/cinder_probe: src/cinder_probe.c src/tinygpu_bridge.c src/tinygpu_bridge.h $(MLG_LIB)
	@mkdir -p build
	$(CC) $(CFLAGS) src/cinder_probe.c src/tinygpu_bridge.c $(MLG_LIB) $(LDFLAGS) -o $@
	@echo "Built $@"

clean:
	rm -rf build
