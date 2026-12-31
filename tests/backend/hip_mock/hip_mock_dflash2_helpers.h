#pragma once

#include "backend/hip_mock/hip_mock_harness.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cinder::hip_mock_test
{

struct Dflash2CkptSpec {
	std::string prefix = "model.";
	bool is_causal = false;
	bool sidecar = false;
	std::string omit;
};

struct Dflash2KernelSig {
	const char *name;
	const char *sig;
};

extern const Dflash2KernelSig kDflash2Sigs[7];

void write_dflash2_checkpoint(const fs::path &dir, uint32_t target_d, uint32_t vocab,
                              const std::string &layer_ids, uint32_t n_taps,
                              const Dflash2CkptSpec &spec = Dflash2CkptSpec{});
bool register_dflash2_signatures(int (*set_sig)(const char *, const char *));
bool dflash2_launches_decode(const mock_hip_state *st);
std::vector<mock_hip_launch_record> launches_of(const mock_hip_state *st, const char *name);
int first_launch(const mock_hip_state *st, const char *name);
size_t alloc_bytes_of(const mock_hip_state *st, unsigned long long ptr);
unsigned long long f32_arg_bits(float f);

} /* namespace cinder::hip_mock_test */
