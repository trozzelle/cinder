#pragma once

#include "backend/hip_mock/hip_mock_harness.h"
#include "backend/hip/quant/hip_quant_fitq.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "quant/quant_fitq.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cinder::hip_mock_test
{

struct FitqMockLoader {
	std::vector<std::string> names;
	int fail_at = -1;
};

struct FitqFakeDevCtx {
	int allocs = 0;
	int dev_allocs = 0;
	int frees = 0;
	bool fail_alloc = false;
};

struct FitqLaunchRec {
	std::string name;
	unsigned int gx = 0u, gy = 0u, gz = 0u;
	unsigned int bx = 0u, by = 0u, bz = 0u;
	unsigned int shared = 0u;
	std::vector<uint64_t> args;
};

struct FitqCapture {
	const FitqMockLoader *loader = nullptr;
	std::vector<FitqLaunchRec> launches;
	std::string fail_name;
};

struct FitqRegistryRig {
	FitqFakeDevCtx dev_ctx{};
	HipQuantDeviceOps dev_ops{};
	FitqCapture cap{};
	HipQuantRegistry reg;
	FitqMockLoader loader;
	HipQuantLaunchCtx lc{};
};

int fitq_mock_get_fn(void *ctx, const char *name, hipFunction_t &out);
int fitq_fake_alloc_upload(void *raw, const void *src, size_t nbytes, void *&out_dev);
int fitq_fake_alloc_dev(void *raw, size_t nbytes, void *&out_dev);
void fitq_fake_free_dev(void *raw, void *ptr);
int fitq_capture_launch(void *ctx, hipFunction_t fn, unsigned int gx, unsigned int gy,
                        unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz,
                        unsigned int shared_bytes, void **params);
void *fitq_fptr(uintptr_t v);
uint64_t fitq_uptr(uintptr_t v);
uint32_t fitq_f32_bits(float f);
HipWeight make_fitq_packed(uint32_t K, uint32_t R, FitqCode code, uint32_t ri_log2,
                           uint32_t ro_log2, bool has_si, bool has_so);
HipExpertWeight make_fitq_exp(uint32_t K, uint32_t R, FitqKind kind, FitqCode code,
                              uint32_t ri_log2, uint32_t ro_log2, bool has_si, bool has_so,
                              bool mixed, uint32_t E);

void test_hip_fitq_registry_part2(FitqRegistryRig &rig);
void test_hip_fitq_registry_part3(FitqRegistryRig &rig);

} /* namespace cinder::hip_mock_test */
