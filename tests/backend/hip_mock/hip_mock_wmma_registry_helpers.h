#pragma once

#include "backend/hip_mock/hip_mock_wmma_helpers.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cinder::hip_mock_test
{

struct WmmaMockLoader {
	std::vector<std::string> names;
	int fail_at = -1;
};

struct WmmaRegistryRig {
	HipQuantRegistry reg;
	WmmaMockLoader loader;
	WmmaCapture cap;
	int dummy = 0;
	uint64_t dummy_p = 0u;
	HipQuantLaunchCtx lc{};
	void *x_ptr = nullptr;
	void *y_ptr = nullptr;

	HipQuantLaunchCtx with_path(MatmulPath p) const
	{
		HipQuantLaunchCtx c = lc;
		c.matmul_path = p;
		return c;
	}
};

constexpr const char *kExl3Symbols[56] = {
	"matmul_exl3_gemv",
	"matmul_exl3_wmma",
	"moe_gate_up_swiglu_exl3",
	"moe_down_weighted_reduce_exl3",
	"moe_grouped_gate_up_swiglu_exl3_wmma",
	"moe_grouped_down_exl3_wmma",
	"matmul_exl3_gemv_splitk",
	"matmul_exl3_splitk_reduce",
	"moe_gate_up_exl3_partial",
	"moe_gate_up_exl3_reduce_swiglu",
	"moe_down_exl3_partial",
	"moe_down_exl3_reduce",
	"matmul_exl3_gate_up_swiglu",
	"matmul_exl3_gate_up_splitk",
	"matmul_exl3_gate_up_reduce_swiglu",
	"moe_grouped_down_exl3_wmma_acc_i32",
	"matmul_exl3_gemv_h8_mcg",
	"matmul_exl3_gemv_splitk_h8_mcg",
	"matmul_exl3_wmma_h8_mcg",
	"moe_gate_up_swiglu_exl3_h8_mcg",
	"moe_gate_up_exl3_partial_h8_mcg",
	"moe_down_exl3_partial_h8_mcg",
	"matmul_exl3_gate_up_swiglu_h8_mcg",
	"matmul_exl3_gate_up_splitk_h8_mcg",
	"matmul_exl3_gemv_h6_mcg",
	"matmul_exl3_gemv_splitk_h6_mcg",
	"matmul_exl3_wmma_h6_mcg",
	"moe_gate_up_swiglu_exl3_h6_mcg",
	"moe_gate_up_exl3_partial_h6_mcg",
	"moe_down_exl3_partial_h6_mcg",
	"matmul_exl3_gate_up_swiglu_h6_mcg",
	"matmul_exl3_gate_up_splitk_h6_mcg",
	"matmul_exl3_gemv_h5_mul1",
	"matmul_exl3_gemv_splitk_h5_mul1",
	"matmul_exl3_wmma_h5_mul1",
	"moe_gate_up_swiglu_exl3_h5_mul1",
	"moe_gate_up_exl3_partial_h5_mul1",
	"moe_down_exl3_partial_h5_mul1",
	"matmul_exl3_gate_up_swiglu_h5_mul1",
	"matmul_exl3_gate_up_splitk_h5_mul1",
	"matmul_exl3_gemv_h4_mcg",
	"matmul_exl3_gemv_splitk_h4_mcg",
	"matmul_exl3_wmma_h4_mcg",
	"moe_gate_up_swiglu_exl3_h4_mcg",
	"moe_gate_up_exl3_partial_h4_mcg",
	"moe_down_exl3_partial_h4_mcg",
	"matmul_exl3_gate_up_swiglu_h4_mcg",
	"matmul_exl3_gate_up_splitk_h4_mcg",
	"matmul_exl3_gemv_h12_mcg",
	"matmul_exl3_gemv_splitk_h12_mcg",
	"matmul_exl3_wmma_h12_mcg",
	"moe_gate_up_swiglu_exl3_h12_mcg",
	"moe_gate_up_exl3_partial_h12_mcg",
	"moe_down_exl3_partial_h12_mcg",
	"matmul_exl3_gate_up_swiglu_h12_mcg",
	"matmul_exl3_gate_up_splitk_h12_mcg",
};

constexpr const char *kExl3A8Symbols[3] = {
	"matmul_exl3_wmma_a8",
	"moe_grouped_gate_up_swiglu_exl3_wmma_a8",
	"moe_grouped_down_exl3_wmma_a8",
};

constexpr Exl3Shape kExl3Shapes[8] = {
	{2u, Exl3Codebook::Inst3, PlaneDtype::F16, PlaneDtype::F16},
	{4u, Exl3Codebook::Mcg, PlaneDtype::BF16, PlaneDtype::F32},
	{6u, Exl3Codebook::Mul1, PlaneDtype::F32, PlaneDtype::BF16},
	{8u, Exl3Codebook::Inst3, PlaneDtype::F32, PlaneDtype::F16},
	{16u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F32},
	{3u, Exl3Codebook::Mul1, PlaneDtype::BF16, PlaneDtype::BF16}, /* 1.5 bpw */
	{5u, Exl3Codebook::Mul1, PlaneDtype::F16, PlaneDtype::F16},   /* 2.5 bpw */
	{7u, Exl3Codebook::Mul1, PlaneDtype::F32, PlaneDtype::F32},   /* 3.5 bpw */
};

int wmma_mock_get_fn(void *ctx, const char *name, hipFunction_t &out);
void test_hip_wmma_registry_part2(WmmaRegistryRig &rig);
void test_hip_exl3_registry_part2(WmmaRegistryRig &rig);
void test_hip_exl3_registry_part3(WmmaRegistryRig &rig);

} /* namespace cinder::hip_mock_test */
