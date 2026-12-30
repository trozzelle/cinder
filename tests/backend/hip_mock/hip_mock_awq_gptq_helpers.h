#pragma once

#include "backend/hip_mock/hip_mock_wmma_registry_helpers.h"
#include "backend/hip/quant/hip_quant_awq_gptq.h"
#include "quant/quant_awq_gptq.h"

#include <cstdint>
#include <string>

namespace cinder::hip_mock_test
{

constexpr const char *kSigAwqGptqDense = "ppppppp"
					 "uuuuuuuuuuu";
constexpr const char *kSigAwqGptqGateUp = "ppppppppppp"
					  "uuuuuuuuuuuuuuuuuuuuu"
					  "qqqqqqqq";
constexpr const char *kSigAwqGptqDown = "pppppppp"
					"uuuuuuuuuuuuu"
					"qqqq";
constexpr const char *kSigAwqGptqGroupGU = "pppppppppppp"
					   "uuuuuuuuuuuuuuuuu"
					   "qqqqqqqq";
constexpr const char *kSigAwqGptqGroupDn = "pppppppp"
					   "uuuuuuuuu"
					   "qqqq";
static_assert(std::char_traits<char>::length(kSigAwqGptqDense) == 18u &&
                      std::char_traits<char>::length(kSigAwqGptqGateUp) == 40u &&
                      std::char_traits<char>::length(kSigAwqGptqDown) == 25u &&
                      std::char_traits<char>::length(kSigAwqGptqGroupGU) == 37u &&
                      std::char_traits<char>::length(kSigAwqGptqGroupDn) == 21u,
              "AwqGptq signature string lengths must match quant_awq_gptq.hip parameter lists");

struct AwqGptqTestSpec {
	uint32_t kind = kAwqGptqKindAwqGemm;
	uint32_t bits = 4u;
	uint32_t gs = 32u;
	PlaneDtype scale_dt = PlaneDtype::F16;
	bool has_qzeros = true;
	bool zero_plus_one = false;
	bool has_gidx = false;
	bool per_exp_gidx = false;
};

struct AwqGptqRegistryRig : WmmaRegistryRig {
	AwqGptqTestSpec sp_awq_gemm{
		kAwqGptqKindAwqGemm, 4u, 32u, PlaneDtype::F16, true, false, false, false};
	AwqGptqTestSpec sp_awq_gemv{
		kAwqGptqKindAwqGemv, 4u, 16u, PlaneDtype::BF16, true, false, false, false};
	AwqGptqTestSpec sp_gptq4_v1_no_gi{
		kAwqGptqKindGptq, 4u, 32u, PlaneDtype::F16, true, true, false, false};
	AwqGptqTestSpec sp_gptq4_v1_gi{
		kAwqGptqKindGptq, 4u, 32u, PlaneDtype::F32, true, true, true, false};
	AwqGptqTestSpec sp_gptq4_v2_sym{
		kAwqGptqKindGptq, 4u, 32u, PlaneDtype::BF16, false, false, false, false};
	AwqGptqTestSpec sp_gptq8_gi{
		kAwqGptqKindGptq, 8u, 32u, PlaneDtype::F16, true, false, true, true};
};

constexpr const char *kAwqGptqSymbols[6] = {
	"matmul_awq_gptq_gemv",
	"matmul_awq_gptq_wmma",
	"moe_gate_up_swiglu_awq_gptq",
	"moe_down_weighted_reduce_awq_gptq",
	"moe_grouped_gate_up_swiglu_awq_gptq_wmma",
	"moe_grouped_down_awq_gptq_wmma",
};

uint32_t awq_gptq_test_flags(const AwqGptqTestSpec &s);
WeightBundle awq_gptq_test_bundle(const AwqGptqTestSpec &s, uint32_t K, uint32_t R, uint32_t E);
HipWeight awq_gptq_test_weight(const AwqGptqTestSpec &s, uint32_t K, uint32_t R, uintptr_t base);
HipExpertWeight awq_gptq_test_expert(const AwqGptqTestSpec &s, uint32_t K, uint32_t R,
                                     uint32_t n_local, uintptr_t base);
void test_hip_awq_gptq_registry_part2(AwqGptqRegistryRig &rig);

} /* namespace cinder::hip_mock_test */
