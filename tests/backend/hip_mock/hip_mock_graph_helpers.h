#pragma once

#include "backend/hip_mock/hip_mock_harness.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cinder::hip_mock_test
{

int s1b_count(const mock_hip_state *st, const char *name);
int s1b_index(const mock_hip_state *st, const char *name);
bool s1b_geom(const mock_hip_launch_record &r, unsigned gx, unsigned gy, unsigned bx);
bool s1b_all_launches(const mock_hip_state *st, const char *name, int count, unsigned gx,
                      unsigned gy, unsigned bx);
constexpr const char *kS1bFlashNames[3] = {
	"gqa_attention_paged_flash_d64",
	"gqa_attention_paged_flash_d128",
	"gqa_attention_paged_flash_d256",
};
bool s1b_attention_ok(const mock_hip_state *st, uint32_t hd, bool want_flash, int n_full_layers,
                      uint32_t n_heads, uint32_t n_tokens);
bool s1b_deltanet_ok(const mock_hip_state *st, bool want_chunk, int n_lin_layers, uint32_t kd,
                     uint32_t vd, uint32_t vh, uint32_t n_tokens);

struct ScopedGraphEnv {
	std::string saved;
	bool had = false;

	explicit ScopedGraphEnv(const char *value);
	~ScopedGraphEnv();
	ScopedGraphEnv(const ScopedGraphEnv &) = delete;
	ScopedGraphEnv &operator=(const ScopedGraphEnv &) = delete;

private:
	static void set(const char *value);
};

using HipLaunchFn = int (*)(void *, unsigned int, unsigned int, unsigned int, unsigned int,
                            unsigned int, unsigned int, unsigned int, void *, void **, void **);
using HipGetFunctionFn = int (*)(void **, void *, const char *);

struct GraphStepRig {
	HipLaunchFn launch = nullptr;
	void *fn = nullptr;
	void *stream = reinterpret_cast<void *>(0x3000u);
	int runs = 0;

	bool init(void *mock);
	std::function<int()> step(int n_kernels, uint64_t *aux = nullptr, uint64_t aux_value = 0u);
};

struct GraphDecodeFixture {
	std::string lib;
	std::string hsaco;
	TempFile model_file;
	GgufFile gguf;
	ModelConfig cfg;

	bool open(uint32_t head_dim = 64u, uint32_t nh = 2u, uint32_t nkv = 2u);
	int attach(ComputeBackend &hip, uint32_t max_seq, uint32_t slots);
	std::unique_ptr<ComputeBackend> backend(uint32_t max_seq, uint32_t slots);
	int decode(ComputeBackend &hip, uint32_t slot, uint32_t pos);
};

bool register_graph_signatures(void *mock);

constexpr int kRopeStepArg = 1;
constexpr int kKvWriteStepArg = 5;
constexpr int kAttnStepArg = 6;
constexpr size_t kEagerHead = 1u;
constexpr size_t kEagerTail = 2u;

struct EagerReference {
	std::vector<NodeView> launches;
	int created_allocs = 0;
};

bool eager_reference(GraphDecodeFixture &fx, mock_hip_state *s, void (*reset_state)(),
                     EagerReference &out);

} /* namespace cinder::hip_mock_test */
