CUDA_ARCH ?= auto
ENGINE_CUDA_KERNEL_SRCS := $(ENGINE_HIP_KERNEL_SRCS) engine/kernels/cuda_wmma.cuh

ifeq ($(strip $(CUDA_ARCH)),auto)
RESOLVED_CUDA_ARCHS := $(shell bash scripts/cinder-nvcc.sh --detect-arch 2>/dev/null || echo sm_86)
else
RESOLVED_CUDA_ARCHS := $(strip $(CUDA_ARCH))
endif

ENGINE_CUBINS := $(foreach a,$(RESOLVED_CUDA_ARCHS),build/engine/cuda_$(subst _,,$(a))_ops.cubin)

.PHONY: engine-cubin
engine-cubin: $(ENGINE_CUBINS)

build/engine/cuda_sm%_ops.cubin: $(ENGINE_CUDA_KERNEL_SRCS) scripts/cinder-nvcc.sh
	@mkdir -p build/engine
	bash scripts/cinder-nvcc.sh -x cu -cubin -std=c++17 -arch=sm_$* -O3 --fmad=true \
		-Xcompiler -Wall -Iengine/kernels engine/kernels/r9700_ops.hip -o $@
	@echo "Built $@ (NVIDIA sm_$* CUDA kernels)"
