#pragma once

#include "backend/hip_mock/hip_mock_harness.h"
#include "backend/hip/quant/hip_quant_exl3.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "quant/quant_exl3.h"
#include "quant/quant_format.h"

#include <macrdna/metal.h>
#include <macrdna/metal_hip.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cinder::hip_mock_test
{

/*
 * Kernel argument ABI of every *_wmma kernel (engine/kernels quant_{ggml,mlx,fp8}.hip), one character per
 * hipModuleLaunchKernel parameter: p = device pointer, u = uint32_t, q = uint64_t.
 */
constexpr const char *kSigGgmlDense = "pppp"
				      "uuuuu";
constexpr const char *kSigGgmlGateUp = "pppppp"
				       "uuuu"
				       "qqq";
constexpr const char *kSigGgmlDown = "ppppp"
				     "uuu"
				     "q";
constexpr const char *kSigMlxDense = "pppppp"
				     "uuuuuuuuuu";
constexpr const char *kSigMlxGateUp = "pppppppppp"
				      "uuuuuuuuuuuuuu"
				      "qqqqqq"
				      "u";
constexpr const char *kSigMlxDown = "ppppppp"
				    "uuuuuuuu"
				    "qqq";
constexpr const char *kSigFp8Dense = "ppppp"
				     "uuuuuuuuuuu";
constexpr const char *kSigFp8GateUp = "pppppppp"
				      "uuuuuuuuuuuuuuu"
				      "qqqq";
constexpr const char *kSigFp8Down = "pppppp"
				    "uuuuuuuu"
				    "qq";
static_assert(std::char_traits<char>::length(kSigGgmlDense) == 9u &&
                      std::char_traits<char>::length(kSigGgmlGateUp) == 13u &&
                      std::char_traits<char>::length(kSigGgmlDown) == 9u &&
                      std::char_traits<char>::length(kSigMlxDense) == 16u &&
                      std::char_traits<char>::length(kSigMlxGateUp) == 31u &&
                      std::char_traits<char>::length(kSigMlxDown) == 18u &&
                      std::char_traits<char>::length(kSigFp8Dense) == 16u &&
                      std::char_traits<char>::length(kSigFp8GateUp) == 27u &&
                      std::char_traits<char>::length(kSigFp8Down) == 16u,
              "kernel ABI signatures drifted from the *_wmma kernel parameter lists");

/* Parameter decode of the EXL3 kernels in quant_exl3.hip: p = pointer, u = u32, q = u64 (byte strides) */
constexpr const char *kSigExl3Dense = "pppppp"
				      "uuuuuuuuu";
constexpr const char *kSigExl3SplitK = "pppp"
				       "uuuuuuu";
constexpr const char *kSigExl3SplitKReduce = "pppp"
					     "uuuuuu";
constexpr const char *kSigExl3GateUp = "ppppppppp"
				       "uuuuuuu"
				       "uuuuu"
				       "uuuuu"
				       "qqqqqq";
constexpr const char *kSigExl3GUPartial = "ppppppp"
					  "uuuuuuu"
					  "uuuu"
					  "uuuuu"
					  "qqqq";
constexpr const char *kSigExl3GUReduce = "ppppp"
					 "uuuuuuuuu"
					 "qq";
constexpr const char *kSigExl3Down = "ppppppp"
				     "uuuuuu"
				     "uuuuu"
				     "qqq";
constexpr const char *kSigExl3DownPartial = "ppppp"
					    "uuuuuuuuuu"
					    "qq";
constexpr const char *kSigExl3DownReduce = "ppppp"
					   "uuuuuuuu"
					   "q";
constexpr const char *kSigExl3GroupGU = "pppppppppp"
					"uuu"
					"uuuuu"
					"uuuuu"
					"qqqqqq";
constexpr const char *kSigExl3GroupDn = "ppppppp"
					"uu"
					"uuuuu"
					"qqq";
static_assert(std::char_traits<char>::length(kSigExl3Dense) == 15u &&
                      std::char_traits<char>::length(kSigExl3SplitK) == 11u &&
                      std::char_traits<char>::length(kSigExl3SplitKReduce) == 10u &&
                      std::char_traits<char>::length(kSigExl3GateUp) == 32u &&
                      std::char_traits<char>::length(kSigExl3GUPartial) == 27u &&
                      std::char_traits<char>::length(kSigExl3GUReduce) == 16u &&
                      std::char_traits<char>::length(kSigExl3Down) == 21u &&
                      std::char_traits<char>::length(kSigExl3DownPartial) == 17u &&
                      std::char_traits<char>::length(kSigExl3DownReduce) == 14u &&
                      std::char_traits<char>::length(kSigExl3GroupGU) == 29u &&
                      std::char_traits<char>::length(kSigExl3GroupDn) == 17u,
              "EXL3 kernel ABI signatures drifted from the quant_exl3.hip kernel parameter lists");

/* embed_lookup, moe_gate_up_swiglu_<ggml>, moe_gate_up_swiglu_generic and moe_down_weighted_reduce_<ggml> arguments */
constexpr const char *kSigGgmlEmbed = "ppp"
				      "uuuu"
				      "u";
constexpr const char *kSigGgmlMoeGU = "ppppp"
				      "uuuuuuuu"
				      "qqq";
constexpr const char *kSigGgmlMoeGUGen = "ppppp"
					 "uuuuuuuuuu"
					 "qqq";
constexpr const char *kSigGgmlMoeDown = "ppppp"
					"uuuuuuu"
					"q";
static_assert(std::char_traits<char>::length(kSigGgmlEmbed) == 8u &&
                      std::char_traits<char>::length(kSigGgmlMoeGU) == 16u &&
                      std::char_traits<char>::length(kSigGgmlMoeGUGen) == 18u &&
                      std::char_traits<char>::length(kSigGgmlMoeDown) == 13u,
              "kernel ABI signatures drifted from the embed_lookup / moe_* kernel parameter lists");

struct WmmaLaunch {
	std::string name;
	unsigned int gx = 0u, gy = 0u, gz = 0u, bx = 0u, by = 0u, bz = 0u, shared = 0u;
	std::vector<uint64_t> args;
};

struct WmmaCapture {
	const std::vector<std::string> *names = nullptr;
	const char *sig = "";
	const char *sig2 = nullptr;
	std::vector<WmmaLaunch> launches;
};

int wmma_capture_launch(void *ctx, hipFunction_t fn, unsigned int gx, unsigned int gy,
                        unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz,
                        unsigned int shared_bytes, void **params);
bool wmma_expect_launch(const WmmaCapture &cap, const std::string &name, unsigned int gx,
                        unsigned int gy, unsigned int bx, const std::vector<uint64_t> &args);

struct WmmaGgmlCase {
	GgmlType type;
	const char *tag;
};
constexpr WmmaGgmlCase kWmmaGgmlCases[26] = {
	{GgmlType::F32, "f32"},         {GgmlType::F16, "f16"},
	{GgmlType::BF16, "bf16"},       {GgmlType::Q4_0, "q4_0"},
	{GgmlType::Q4_1, "q4_1"},       {GgmlType::Q5_0, "q5_0"},
	{GgmlType::Q5_1, "q5_1"},       {GgmlType::Q8_0, "q8_0"},
	{GgmlType::Q4_K, "q4_k"},       {GgmlType::Q5_K, "q5_k"},
	{GgmlType::Q6_K, "q6_k"},       {GgmlType::IQ4_NL, "iq4_nl"},
	{GgmlType::MXFP4, "mxfp4"},     {GgmlType::NVFP4, "nvfp4"},
	{GgmlType::Q2_K, "q2_k"},       {GgmlType::Q3_K, "q3_k"},
	{GgmlType::IQ2_XXS, "iq2_xxs"}, {GgmlType::IQ2_XS, "iq2_xs"},
	{GgmlType::IQ3_XXS, "iq3_xxs"}, {GgmlType::IQ1_S, "iq1_s"},
	{GgmlType::IQ3_S, "iq3_s"},     {GgmlType::IQ2_S, "iq2_s"},
	{GgmlType::IQ4_XS, "iq4_xs"},   {GgmlType::IQ1_M, "iq1_m"},
	{GgmlType::TQ1_0, "tq1_0"},     {GgmlType::TQ2_0, "tq2_0"},
};

struct WmmaMlxCase {
	uint32_t bits;
	uint32_t gs;
	const char *tag;
	PlaneDtype s_dt;
	PlaneDtype b_dt;
};
constexpr WmmaMlxCase kWmmaMlxCases[6] = {
	{2u, 32u, "mlx_q2", PlaneDtype::F16, PlaneDtype::BF16},
	{3u, 64u, "mlx_q3", PlaneDtype::BF16, PlaneDtype::F32},
	{4u, 128u, "mlx_q4", PlaneDtype::F32, PlaneDtype::F16},
	{5u, 32u, "mlx_q5", PlaneDtype::BF16, PlaneDtype::F16},
	{6u, 64u, "mlx_q6", PlaneDtype::F16, PlaneDtype::F32},
	{8u, 128u, "mlx_q8", PlaneDtype::F32, PlaneDtype::BF16},
};

struct WmmaFp8Meta {
	uint32_t layout, tile_r, tile_k, row_elems;
};

struct Exl3Shape {
	uint32_t halves;
	Exl3Codebook cb;
	PlaneDtype suh_dt;
	PlaneDtype svh_dt;
};

struct SuperBlockCase {
	GgmlType type;
	const char *tag;
	uint32_t id;
	uint32_t block_bytes;
};
constexpr SuperBlockCase kSuperBlockCases[5] = {
	{GgmlType::Q2_K, "q2_k", 10u, 84u},       {GgmlType::Q3_K, "q3_k", 11u, 110u},
	{GgmlType::IQ3_XXS, "iq3_xxs", 18u, 98u}, {GgmlType::IQ3_S, "iq3_s", 21u, 110u},
	{GgmlType::IQ4_XS, "iq4_xs", 23u, 136u},
};

void *wmma_ptr(uintptr_t v);
uint32_t wmma_ggml_row_bytes(GgmlType t, uint32_t K);
HipWeight wmma_ggml_weight(GgmlType t, uint32_t K, uint32_t R, uintptr_t buf);
HipExpertWeight wmma_ggml_expert(GgmlType t, uint32_t K, uint32_t R, uint32_t n_local,
                                 uintptr_t buf);
HipWeight wmma_mlx_weight(const WmmaMlxCase &v, uint32_t K, uint32_t R, uintptr_t base);
HipExpertWeight wmma_mlx_expert(const WmmaMlxCase &v, PlaneDtype s_dt, PlaneDtype b_dt, uint32_t K,
                                uint32_t R, uint32_t n_local, uintptr_t base);
HipWeight wmma_fp8_weight(PlaneLayout scales, PlaneDtype s_dt, uint32_t tile_r, uint32_t tile_k,
                          uint32_t phase, uint32_t K, uint32_t R, uintptr_t base);
HipExpertWeight wmma_fp8_expert(PlaneLayout scales, PlaneDtype s_dt, uint32_t tile_r,
                                uint32_t tile_k, uint32_t K, uint32_t R, uint32_t n_local,
                                uintptr_t base);
WmmaFp8Meta wmma_fp8_meta(PlaneLayout scales, uint32_t tile_r, uint32_t tile_k, uint32_t K);

uint32_t exl3_pad128(uint32_t n);
WeightBundle exl3_test_bundle(const Exl3Shape &s, uint32_t K, uint32_t R, uint32_t n_pad,
                              uint32_t E, bool suh_shared);
HipWeight exl3_test_weight(const Exl3Shape &s, uint32_t K, uint32_t R, uintptr_t base);
HipExpertWeight exl3_test_expert(const Exl3Shape &s, uint32_t K, uint32_t R, uint32_t n_local,
                                 uintptr_t base, bool suh_shared = false);
uint64_t exl3_addr(const void *p);
std::vector<uint64_t> exl3_words(uint64_t n_pad, uint64_t halves, uint32_t flags, PlaneDtype suh_dt,
                                 PlaneDtype svh_dt);
std::vector<uint64_t> exl3_words(const HipExpertWeight &e);
std::vector<uint64_t> exl3_words(const HipWeight &w);
void exl3_append(std::vector<uint64_t> &dst, const std::vector<uint64_t> &src);
void exl3_append_strides(std::vector<uint64_t> &dst, const HipExpertWeight &e);
void exl3_append_planes(std::vector<uint64_t> &dst, const HipExpertWeight &e);

struct WmmaMoeWorker {
	std::unique_ptr<ComputeBackend> hip;
	macrdna_metal_ctx_t *mctx = nullptr;
	macrdna_metal_buf_t *shared = nullptr;
	void *cpu = nullptr;

	WmmaMoeWorker() = default;
	WmmaMoeWorker(const WmmaMoeWorker &) = delete;
	WmmaMoeWorker &operator=(const WmmaMoeWorker &) = delete;
	~WmmaMoeWorker();
};

constexpr size_t kWmmaSharedBytes = 262144u;
constexpr size_t kWmmaRouteOff = 65536u;
constexpr size_t kWmmaOutOff = 131072u;

bool wmma_open_moe_worker(WmmaMoeWorker &w, const std::string &mock_lib_path,
                          const std::string &hsaco_path, GgufFile &gguf, ModelConfig &cfg,
                          uint32_t exp_start, uint32_t exp_end, MatmulPath path = MatmulPath::Auto);
int wmma_run_moe(WmmaMoeWorker &w, uint32_t n_tokens, uint32_t top_k, uint32_t n_exp);
int wmma_first_pass_allocs(const std::string &mock_lib_path, const std::string &hsaco_path,
                           mock_hip_state *(*get_state)(), void (*reset_state)(), GgufFile &gguf,
                           ModelConfig &cfg, uint32_t exp_start, uint32_t exp_end, MatmulPath path,
                           uint32_t n_tokens);

} /* namespace cinder::hip_mock_test */
