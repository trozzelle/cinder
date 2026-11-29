CC ?= clang
CXX ?= clang++
MLG_DIR ?= third_party/mac_linuxgpu
MLG_LIB := $(MLG_DIR)/build-cinder/libmacamgdu-cinder.a
MLG_INC := $(MLG_DIR)/linuxu/headers
HSA_INC := $(MLG_DIR)/hsa/third_party/hsa/include
HSA_SRC := $(MLG_DIR)/hsa/src

CFLAGS := -O2 -g -Wall -Wextra -std=gnu11 -Isrc -I$(MLG_INC)
CXXFLAGS := -O2 -g -Wall -Wextra -std=c++20 -Isrc -I$(MLG_INC) -I$(HSA_INC) -I$(HSA_SRC)
LDFLAGS := -framework IOKit -framework CoreFoundation -lpthread

.PHONY: all lib-cinder probe smoke clean

all: probe smoke

lib-cinder:
	$(MAKE) -C $(MLG_DIR) -f $(abspath mk/cinder_lib.mk) -j$$(sysctl -n hw.ncpu) lib-cinder

probe: build/cinder_probe
smoke: build/cinder_compute_smoke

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

clean:
	rm -rf build
