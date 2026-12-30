#pragma once

#include "backend/hip_mock/hip_mock_harness.h"
#include "backend/hip/quant/hip_quant_ops.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder::hip_mock_test
{

struct QuantMockLoader {
	std::vector<std::string> names;
	std::unordered_map<hipFunction_t, std::string> fn_to_name;
	int fail_at = -1;
};

struct QuantLaunchCapture {
	const QuantMockLoader *loader = nullptr;
	std::string fn_name;
	unsigned int gx = 0u, gy = 0u, gz = 0u;
	unsigned int bx = 0u, by = 0u, bz = 0u;
	unsigned int shared_bytes = 0u;
	std::vector<uintptr_t> ptrs;
	std::vector<uint32_t> u32s;
	std::vector<uint64_t> u64s;
	int32_t single_tok = -1;
	int mode = 0;
};

struct MlxVariantSpec {
	uint32_t bits;
	uint32_t gs;
	const char *matmul_name;
	const char *moe_gu_name;
	const char *moe_dn_name;
	PlaneDtype s_dt;
	PlaneDtype b_dt;
};

constexpr MlxVariantSpec kQuantMlxVariants[18] = {
	{2u, 32u, "matmul_mlx_q2", "moe_gate_up_swiglu_mlx_q2", "moe_down_weighted_reduce_mlx_q2",
         PlaneDtype::F16, PlaneDtype::BF16},
	{2u, 64u, "matmul_mlx_q2", "moe_gate_up_swiglu_mlx_q2", "moe_down_weighted_reduce_mlx_q2",
         PlaneDtype::BF16, PlaneDtype::F32},
	{2u, 128u, "matmul_mlx_q2", "moe_gate_up_swiglu_mlx_q2", "moe_down_weighted_reduce_mlx_q2",
         PlaneDtype::F32, PlaneDtype::F16},
	{3u, 32u, "matmul_mlx_q3", "moe_gate_up_swiglu_mlx_q3", "moe_down_weighted_reduce_mlx_q3",
         PlaneDtype::BF16, PlaneDtype::F16},
	{3u, 64u, "matmul_mlx_q3", "moe_gate_up_swiglu_mlx_q3", "moe_down_weighted_reduce_mlx_q3",
         PlaneDtype::F16, PlaneDtype::F32},
	{3u, 128u, "matmul_mlx_q3", "moe_gate_up_swiglu_mlx_q3", "moe_down_weighted_reduce_mlx_q3",
         PlaneDtype::F32, PlaneDtype::BF16},
	{4u, 32u, "matmul_mlx_q4", "moe_gate_up_swiglu_mlx_q4", "moe_down_weighted_reduce_mlx_q4",
         PlaneDtype::F16, PlaneDtype::BF16},
	{4u, 64u, "matmul_mlx_q4", "moe_gate_up_swiglu_mlx_q4", "moe_down_weighted_reduce_mlx_q4",
         PlaneDtype::BF16, PlaneDtype::F32},
	{4u, 128u, "matmul_mlx_q4", "moe_gate_up_swiglu_mlx_q4", "moe_down_weighted_reduce_mlx_q4",
         PlaneDtype::F32, PlaneDtype::F16},
	{5u, 32u, "matmul_mlx_q5", "moe_gate_up_swiglu_mlx_q5", "moe_down_weighted_reduce_mlx_q5",
         PlaneDtype::BF16, PlaneDtype::F16},
	{5u, 64u, "matmul_mlx_q5", "moe_gate_up_swiglu_mlx_q5", "moe_down_weighted_reduce_mlx_q5",
         PlaneDtype::F16, PlaneDtype::F32},
	{5u, 128u, "matmul_mlx_q5", "moe_gate_up_swiglu_mlx_q5", "moe_down_weighted_reduce_mlx_q5",
         PlaneDtype::F32, PlaneDtype::BF16},
	{6u, 32u, "matmul_mlx_q6", "moe_gate_up_swiglu_mlx_q6", "moe_down_weighted_reduce_mlx_q6",
         PlaneDtype::F16, PlaneDtype::BF16},
	{6u, 64u, "matmul_mlx_q6", "moe_gate_up_swiglu_mlx_q6", "moe_down_weighted_reduce_mlx_q6",
         PlaneDtype::BF16, PlaneDtype::F32},
	{6u, 128u, "matmul_mlx_q6", "moe_gate_up_swiglu_mlx_q6", "moe_down_weighted_reduce_mlx_q6",
         PlaneDtype::F32, PlaneDtype::F16},
	{8u, 32u, "matmul_mlx_q8", "moe_gate_up_swiglu_mlx_q8", "moe_down_weighted_reduce_mlx_q8",
         PlaneDtype::BF16, PlaneDtype::F16},
	{8u, 64u, "matmul_mlx_q8", "moe_gate_up_swiglu_mlx_q8", "moe_down_weighted_reduce_mlx_q8",
         PlaneDtype::F16, PlaneDtype::F32},
	{8u, 128u, "matmul_mlx_q8", "moe_gate_up_swiglu_mlx_q8", "moe_down_weighted_reduce_mlx_q8",
         PlaneDtype::F32, PlaneDtype::BF16},
};

struct QuantRegistryRig {
	HipQuantRegistry reg;
	QuantMockLoader loader;
	QuantLaunchCapture cap;
	int dummy_sentinel = 0;
	HipQuantLaunchCtx lc{};
};

int quant_mock_get_fn(void *ctx, const char *name, hipFunction_t &out);
int quant_capture_launch(void *ctx, hipFunction_t fn, unsigned int gx, unsigned int gy,
                         unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz,
                         unsigned int shared_bytes, void **params);
void *quant_fake_ptr(uintptr_t v);
void test_hip_quant_registry_dispatch(QuantRegistryRig &rig);

} /* namespace cinder::hip_mock_test */
