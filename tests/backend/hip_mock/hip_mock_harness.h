#pragma once

#include "backend/common/backend.h"
#include "backend/hip/hip_graph_cache.h"
#include "formats/gguf.h"
#include "formats/model_store.h"
#include "harness/mock_hip.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace cinder::hip_mock_test
{

namespace fs = std::filesystem;

extern int g_failures;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			::cinder::hip_mock_test::g_failures++;                                     \
			return;                                                                    \
		}                                                                                  \
	} while (0)

#define CHECK_EQ(actual, expected)                                                                 \
	do {                                                                                       \
		const long long a_ = static_cast<long long>(actual);                               \
		const long long e_ = static_cast<long long>(expected);                             \
		if (a_ != e_) {                                                                    \
			std::fprintf(stderr,                                                       \
			             "FAIL %s:%d: %s == %s (actual %lld, expected %lld)\n",        \
			             __FILE__, __LINE__, #actual, #expected, a_, e_);              \
			::cinder::hip_mock_test::g_failures++;                                     \
			return;                                                                    \
		}                                                                                  \
	} while (0)

#define CHECK_EQ_STR(actual, expected)                                                             \
	do {                                                                                       \
		const std::string a_ = (actual);                                                   \
		const std::string e_ = (expected);                                                 \
		if (a_ != e_) {                                                                    \
			std::fprintf(stderr, "FAIL %s:%d: %s\n  actual:   %s\n  expected: %s\n",   \
			             __FILE__, __LINE__, #actual, a_.c_str(), e_.c_str());         \
			::cinder::hip_mock_test::g_failures++;                                     \
			return;                                                                    \
		}                                                                                  \
	} while (0)

/*
 * Symbol-table layout of HipQuantRegistry::load_functions: every handler requests its names in
 * order, scalar kernels first, then the matrix-core (WMMA / grouped) ones.
 */
constexpr size_t kSymGgmlWmma = 80u;
constexpr size_t kSymGgmlSitu = 158u;
constexpr size_t kSymGgmlSituWmma = 184u;
constexpr size_t kSymGgmlDecodeOpt = 210u;
constexpr size_t kSymMlx = 220u;
constexpr size_t kSymMlxWmma = 240u;
constexpr size_t kSymMlxGateUp = 258u;
constexpr size_t kSymFp8 = 265u;
constexpr size_t kSymFp8Wmma = 270u;
constexpr size_t kSymExl3 = 277u;
constexpr size_t kSymExl3A8 = 333u; /* EXL3 INT8-activation group (mandatory) */
constexpr size_t kSymFp4 = 336u;
constexpr size_t kSymFitq = 344u;
constexpr size_t kSymFitqA8 = 361u; /* FITQ INT8-activation group (mandatory) */
constexpr size_t kSymAwqGptq = 364u;
constexpr size_t kSymTotal = 370u;

struct TempFile {
	std::string path;
	TempFile();
	~TempFile();
	bool write_bytes(const void *data, size_t n) const;
};

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag);
	~TempDir();
};

struct HipMockContext {
	std::string mock_lib_path;
	std::string elf_hsaco_path;
	std::string bundle_hsaco_path;
	std::string ccob_hsaco_path;
	std::string bad_hsaco_path;
	std::string short_elf_hsaco_path;
	std::string short_ccob_hsaco_path;
	void *dl = nullptr;
	mock_hip_state *(*get_state)() = nullptr;
	void (*reset_state)() = nullptr;
};

uint16_t hip_test_f32_to_bf16(float f);
uint16_t hip_test_f32_to_f16(float f);

struct MlxSfTensor {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void write_mlx_safetensors(const fs::path &path, const std::vector<MlxSfTensor> &tensors);
void write_mlx_text(const fs::path &path, const std::string &s);
void add_mlx_float_tensor(std::vector<MlxSfTensor> &list, const std::string &name,
                          const std::vector<uint64_t> &shape, const std::vector<float> &vals,
                          const std::string &dtype = "BF16");
void add_mlx_affine_tensor(std::vector<MlxSfTensor> &list, const std::string &stem,
                           const std::vector<uint64_t> &logical_shape, uint32_t bits,
                           uint32_t group_size, const std::string &scale_dtype,
                           const std::string &bias_dtype, std::mt19937 &rng);
void write_mlx_tiny_tokenizer(const fs::path &dir, uint32_t vocab_size);

enum class Fp8TestScaleMode {
	Tiled2D,
	OutputVec,
	InputVecPerExpert,
	InputVecShared,
};

void add_fp8_tensor_2d(std::vector<MlxSfTensor> &list, const std::string &stem, uint32_t R,
                       uint32_t K, Fp8TestScaleMode mode, uint32_t tile_r, uint32_t tile_k,
                       const std::string &scale_dtype, std::mt19937 &rng);
void add_fp8_tensor_3d(std::vector<MlxSfTensor> &list, const std::string &stem, uint32_t E,
                       uint32_t R, uint32_t K, Fp8TestScaleMode mode, uint32_t tile_r,
                       uint32_t tile_k, const std::string &scale_dtype, std::mt19937 &rng);

void add_hip_test_nvfp4_2d(std::vector<MlxSfTensor> &list, const std::string &stem, uint64_t R,
                           uint64_t K, bool with_global, bool with_input, std::mt19937 &rng);
void add_hip_test_nvfp4_3d(std::vector<MlxSfTensor> &list, const std::string &stem, uint64_t E,
                           uint64_t R, uint64_t K, bool per_exp_global, bool with_input,
                           std::mt19937 &rng);
void add_hip_test_mxfp4_2d(std::vector<MlxSfTensor> &list, const std::string &stem, uint64_t R,
                           uint64_t K, bool use_blocks_3d, std::mt19937 &rng);
void add_hip_test_mxfp4_3d(std::vector<MlxSfTensor> &list, const std::string &stem, uint64_t E,
                           uint64_t R, uint64_t K, bool use_blocks_4d, std::mt19937 &rng);
bool mock_log_has_kernel(const mock_hip_state *st, const char *name);

void write_moe_route(void *cpu_base, size_t route_off, uint32_t n_tokens, uint32_t top_k,
                     uint32_t n_exp);
bool wmma_is_moe_expert_kernel(const char *name);
std::vector<mock_hip_launch_record> wmma_moe_launches(const mock_hip_state *st);
std::string wmma_launch_names(const std::vector<mock_hip_launch_record> &v);
bool wmma_grouped_sequence_ok(const mock_hip_state *st, const std::string &gu_name,
                              const std::string &dn_name, uint32_t gu_gx, uint32_t dn_gx,
                              uint32_t max_tiles, uint32_t n_tokens, uint32_t top_k,
                              uint32_t d_model);
bool wmma_per_token_sequence_ok(const mock_hip_state *st, const std::string &gu_name,
                                const std::string &dn_name);

struct NodeView {
	std::string name;
	unsigned int g[3] = {0u, 0u, 0u};
	unsigned int b[3] = {0u, 0u, 0u};
	int n_args = 0;
	unsigned long long a[MOCK_HIP_MAX_ARGS] = {};
};

std::vector<NodeView> view_records(const mock_hip_launch_record *recs, int n);
std::vector<NodeView> host_launches(const mock_hip_state *s);
std::vector<NodeView> graph_nodes(const mock_hip_state *s);
std::string legacy_kernel_name(const std::string &name);
int count_kernel(const std::vector<NodeView> &v, const char *name);
const DecodeStepArgs *uploaded_step_args(const mock_hip_state *s);

} /* namespace cinder::hip_mock_test */
