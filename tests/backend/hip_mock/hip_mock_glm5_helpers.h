#pragma once

#include "backend/hip_mock/hip_mock_harness.h"
#include "base/json.h"

#include <cstdint>

namespace cinder::hip_mock_test
{

struct Glm5HipSpec {
	uint32_t D = 64u, vocab = 48u, layers = 4u, first_dense = 2u, hc = 4u, sinkhorn = 6u;
	uint32_t kh = 2u, kd = 32u, conv = 4u;
	uint32_t H = 4u, nope = 32u, v = 32u, kvl = 32u, qlora = 32u, rope = 0u;
	uint32_t ih = 4u, id = 32u, kpool = 2u, topk = 64u;
	uint32_t dense_ff = 64u, n_exp = 8u, top_k = 2u, d_ff_exp = 32u, n_shared = 1u;
	float swiglu_limit = 2.0f;
	bool compress = true;

	bool is_dsa(uint32_t l) const
	{
		return (l & 1u) != 0u;
	}
	uint32_t kw() const
	{
		return kh * kd;
	}
	uint32_t dq() const
	{
		return nope + rope;
	}
	uint32_t row() const
	{
		return kvl + rope;
	}
};

JsonValue glm5_hip_config_json(const Glm5HipSpec &s);
void write_glm5_hip_checkpoint(const fs::path &dir, const Glm5HipSpec &s);
const mock_hip_launch_record *mla_find(const mock_hip_state *st, const char *name, int nth = 0);

} /* namespace cinder::hip_mock_test */
