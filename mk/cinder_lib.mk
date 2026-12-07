EMBED_FIRMWARE := 0
include Makefile

MACOS_MIN_VERSION ?= 15.0

CINDER_BUILD := build-cinder
CINDER_DRIVER_OBJS := $(call upstream_objs,$(CINDER_BUILD))
CINDER_LINUXU_SRCS := $(filter-out \
	linuxu/src/shims/dext_alloc.c \
	linuxu/src/shims/dext_errno.c \
	linuxu/src/shims/dext_stdio.c \
	linuxu/src/shims/dext_sync.c \
	linuxu/src/shims/dext_threads.c \
	linuxu/src/shims/dext_time.c,$(LINUXU_SRCS))
CINDER_LINUXU_OBJS := $(addprefix $(CINDER_BUILD)/linuxu/,$(CINDER_LINUXU_SRCS:linuxu/src/%.c=%.o)) \
	$(addprefix $(CINDER_BUILD)/linuxu/,$(addsuffix .o,$(HELPER_OBJ_NAMES))) \
	$(CINDER_BUILD)/gen/fw_rodata_generated.o
CINDER_LIB := $(CINDER_BUILD)/libmacamgdu-cinder.a

CINDER_CFLAGS := $(KERNEL_OPTFLAGS) -std=gnu11 -D__KERNEL__ \
	-DCONFIG_DRM_FBDEV_OVERALLOC=0 -DLINUXU_DEXT_DK=1 \
	-include linux/autoconf.h -ftrivial-auto-var-init=zero \
	-w -MMD -MP -Wno-incompatible-function-pointer-types \
	-include rt/device_string.h -mstrict-align \
	-mmacosx-version-min=$(MACOS_MIN_VERSION)

$(CINDER_DRIVER_OBJS) $(CINDER_LINUXU_OBJS): linuxu/headers/rt/device_string.h
$(eval $(call compile_rules,$(CINDER_BUILD),CINDER_CFLAGS))
$(foreach h,$(UPSTREAM_HELPERS),$(eval $(call helper_rule,$(CINDER_BUILD),CINDER_CFLAGS,$(word 1,$(subst :, ,$(h))),$(word 2,$(subst :, ,$(h))))))

$(CINDER_BUILD)/driver/amdgpu/gmc_v12_0.o: CINDER_CFLAGS += -Damdgpu_gmc_gart_location=rt_amdgpu_gmc_gart_location
$(CINDER_BUILD)/driver/display/dmub/src/dmub_srv.o: CINDER_CFLAGS += -include rt/dmub_inbox.h
$(CINDER_BUILD)/driver/display/dmub/src/dmub_srv.o: linuxu/headers/rt/dmub_inbox.h
$(addprefix $(CINDER_BUILD)/driver/,$(FOLDED_ASSERT_OBJECTS)): CINDER_CFLAGS += -O2 -fno-strict-aliasing
$(CINDER_BUILD)/linuxu/shims/kfifo.o: CINDER_CFLAGS += -include linux/kernel.h -include linux/bug.h
$(CINDER_BUILD)/linuxu/shims/sort.o: CINDER_CFLAGS += -include linux/compiler.h -include linux/preempt.h

$(CINDER_BUILD)/gen/fw_rodata_generated.o: $(FW_GEN) linuxu/src/fw/fw_rodata.h
	@mkdir -p $(dir $@)
	$(CC) $(CINDER_CFLAGS) $(INCPATHS) -Ilinuxu/src -c $< -o $@

lib-cinder: $(CINDER_DRIVER_OBJS) $(CINDER_LINUXU_OBJS)
	@mkdir -p $(CINDER_BUILD)
	@rm -f $(CINDER_LIB).tmp
	@ar rcs $(CINDER_LIB).tmp $(CINDER_DRIVER_OBJS) $(CINDER_LINUXU_OBJS)
	@mv $(CINDER_LIB).tmp $(CINDER_LIB)
	@echo "lib-cinder: OK ($$(du -h $(CINDER_LIB) | cut -f1))"
