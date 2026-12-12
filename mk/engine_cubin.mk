CUDA_ARCH ?= auto
ENGINE_CUDA_KERNEL_SRCS := $(ENGINE_HIP_KERNEL_SRCS) engine/kernels/cuda_wmma.cuh

ifeq ($(strip $(CUDA_ARCH)),auto)
RESOLVED_CUDA_ARCHS := $(shell "$(MACNV_STAT)" --sm-arch 2>/dev/null || echo sm_86)
else
RESOLVED_CUDA_ARCHS := $(strip $(CUDA_ARCH))
endif

ENGINE_CUBINS := $(foreach a,$(RESOLVED_CUDA_ARCHS),build/engine/cuda_$(subst _,,$(a))_ops.cubin)

.PHONY: engine-cubin check-macnv-sdk
check-macnv-sdk:
	@if [ -z "$(MACNV_PREFIX)" ] || [ ! -x "$(MACNV_NVCC)" ]; then \
		echo "error: macnv SDK not found (expected bin/macnv-nvcc under MACNV_HOME, pkg-config macnv-cuda, macnv sdk prefix, or ~/.local/macnv)" >&2; \
		echo "hint: install macnv (https://github.com/trozzelle/macnv) or pass MACNV_HOME=/path/to/macnv" >&2; \
		exit 1; \
	fi

engine-cubin: $(ENGINE_CUBINS)

build/engine/cuda_sm%_ops.cubin: $(ENGINE_CUDA_KERNEL_SRCS) | check-macnv-sdk
	@mkdir -p build/engine
	"$(MACNV_NVCC)" -x cu -cubin -std=c++17 -arch=sm_$* -O3 --fmad=true \
		-Xcompiler -Wall -Iengine/kernels engine/kernels/r9700_ops.hip -o $@
	@echo "Built $@ (NVIDIA sm_$* CUDA kernels)"
