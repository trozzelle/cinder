/*
 * Cinder: tests/test_scope_capture.cpp
 *
 * Offline unit tests for zero-GPU scope_capture helpers:
 *   - Transformer multistream capture geometry, writes/shares, and lens rows
 *   - Inkling 2 visit geometry, V==0 early return, step-0 share==0, and new_block reset
 *   - MoE routing ID clamping and sum-normalized uint8 share quantization
 */
#include "backend/common/scope_capture.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

using namespace cinder;
using namespace cinder::scope;

namespace
{

void test_transformer_multistream_capture()
{
	ModelConfig cfg{};
	cfg.n_layers = 4u;
	cfg.d_model = 2u;
	cfg.hc_mult = 2u;
	cfg.mhc_variant = MhcVariant::Qwen4Exp;
	cfg.n_experts = 4u;
	cfg.n_experts_used = 2u;
	cfg.first_k_dense_replace = 1u;

	const CaptureGeometry geom = transformer_capture_geometry(cfg);
	assert(geom.n_steps == 4u);
	assert(geom.write_k == 2u);
	assert(geom.read_k == 2u);
	assert(geom.n_moe_layers == 3u);
	assert(geom.expert_k == 2u);
	assert(geom.d_model == 2u);
	assert(geom.residual_dim == 4u);

	ScopePlan plan{};
	plan.flags = kScopeCaptureWrites | kScopeCaptureLens | kScopeCaptureRouting;
	plan.lens_layers = {1u, 3u};

	ScopeStepCapture cap{};
	prepare_capture(geom, plan, cap);
	assert(cap.write_k == 2u);
	assert(cap.writes.size() == 8u);
	assert(cap.shares.size() == 4u);
	assert(cap.read_k == 2u);
	assert(cap.reads.size() == 8u);
	assert(cap.n_moe_layers == 3u);
	assert(cap.expert_k == 2u);
	assert(cap.expert_ids.size() == 6u);
	assert(cap.expert_shares.size() == 6u);
	assert(cap.lens_hidden.size() == 2u * 4u);
	assert(cap.lens_captured.size() == 2u);

	/* Step 0 always records share == 0.0f even with non-zero delta. */
	const float before0[4] = {1.0f, 1.0f, 1.0f, 1.0f};
	const float after0[4] = {2.0f, 2.0f, 1.0f, 1.0f};
	record_writes_and_lens_row(0u, cfg.d_model, cfg.hc_mult, /*reset_delta_from_zero=*/false,
	                           before0, after0, plan, cap);
	assert(std::fabs(cap.writes[0] - std::sqrt(2.0f)) < 1e-5f);
	assert(cap.shares[0] == 0.0f);

	/* Layer 1: stream 0 delta=(3,4) norm=5, stream 1 delta=(0,0) norm=0; base norm=sqrt(2). */
	const float before[4] = {1.0f, 1.0f, 0.0f, 0.0f};
	const float after[4] = {4.0f, 5.0f, 0.0f, 0.0f};
	record_writes_and_lens_row(1u, cfg.d_model, cfg.hc_mult, /*reset_delta_from_zero=*/false,
	                           before, after, plan, cap);
	assert(std::fabs(cap.writes[1u * 2u + 0u] - 5.0f) < 1e-5f);
	assert(std::fabs(cap.writes[1u * 2u + 1u] - 0.0f) < 1e-5f);
	assert(std::fabs(cap.shares[1u] - static_cast<float>(5.0 / std::sqrt(2.0))) < 1e-5f);
	assert(cap.lens_captured[0] == 1u);
	assert(std::fabs(cap.lens_hidden[0] - 4.0f) < 1e-5f);
	assert(std::fabs(cap.lens_hidden[1] - 5.0f) < 1e-5f);

	/* Null h_before records lens without touching writes/shares. */
	cap.writes[3u * 2u + 0u] = 9.0f;
	cap.shares[3u] = 7.0f;
	record_writes_and_lens_row(3u, cfg.d_model, cfg.hc_mult, false, nullptr, after, plan, cap);
	assert(cap.lens_captured[1] == 1u);
	assert(std::fabs(cap.lens_hidden[4] - 4.0f) < 1e-5f);
	assert(cap.writes[3u * 2u + 0u] == 9.0f);
	assert(cap.shares[3u] == 7.0f);

	/* Without mHC, read_k is cleared to 0. */
	ModelConfig dense_cfg{};
	dense_cfg.n_layers = 2u;
	dense_cfg.d_model = 2u;
	const CaptureGeometry dense_geom = transformer_capture_geometry(dense_cfg);
	assert(dense_geom.read_k == 0u);
	ScopeStepCapture dense_cap{};
	dense_cap.read_k = 4u;
	dense_cap.reads.assign(4u, 1.0f);
	ScopePlan writes_plan{};
	writes_plan.flags = kScopeCaptureWrites;
	prepare_capture(dense_geom, writes_plan, dense_cap);
	assert(dense_cap.read_k == 0u);
	assert(dense_cap.reads.empty());
}

void test_inkling2_block_boundary_reset()
{
	ModelConfig cfg{};
	cfg.n_layers = 4u;
	cfg.d_model = 2u;
	cfg.inkling2.attn_res_block = 2u;

	/* V == 0 early return leaves cap untouched. */
	{
		const CaptureGeometry empty_geom = inkling2_capture_geometry(cfg, 0u, 3u);
		assert(empty_geom.n_steps == 0u);
		ScopePlan plan{};
		plan.flags = kScopeCaptureWrites | kScopeCaptureLens;
		plan.lens_layers = {0u};
		ScopeStepCapture cap{};
		cap.write_k = 99u;
		prepare_capture(empty_geom, plan, cap);
		assert(cap.write_k == 99u);
		assert(cap.writes.empty());
		assert(cap.lens_captured.empty());
	}

	const CaptureGeometry geom = inkling2_capture_geometry(cfg, /*n_visits=*/6u, /*read_k=*/3u);
	assert(geom.n_steps == 6u);
	assert(geom.write_k == 1u);
	assert(geom.read_k == 3u);
	assert(geom.residual_dim == 2u);

	ScopePlan plan{};
	plan.flags = kScopeCaptureWrites;
	ScopeStepCapture cap{};
	prepare_capture(geom, plan, cap);
	assert(cap.writes.size() == 6u);
	assert(cap.shares.size() == 6u);
	assert(cap.reads.size() == 18u);

	const float before[2] = {10.0f, 10.0f};
	const float after[2] = {3.0f, 4.0f};
	/* new_block = true => diff = after (norm 5.0), share = 5 / sqrt(200) */
	record_writes_and_lens_row(2u, cfg.d_model, /*hc_mult=*/1u, /*reset_delta_from_zero=*/true,
	                           before, after, plan, cap);
	assert(std::fabs(cap.writes[2u] - 5.0f) < 1e-5f);
	assert(std::fabs(cap.shares[2u] - static_cast<float>(5.0 / std::sqrt(200.0))) < 1e-5f);

	/* step 0 always has share == 0.0f */
	record_writes_and_lens_row(0u, cfg.d_model, 1u, true, before, after, plan, cap);
	assert(std::fabs(cap.writes[0u] - 5.0f) < 1e-5f);
	assert(cap.shares[0u] == 0.0f);

	/* Tiny base clamps denominator at 1e-12 instead of dividing by zero */
	const float zero_before[2] = {0.0f, 0.0f};
	record_writes_and_lens_row(1u, cfg.d_model, 1u, false, zero_before, after, plan, cap);
	assert(std::fabs(cap.writes[1u] - 5.0f) < 1e-5f);
	assert(std::isfinite(cap.shares[1u]) && cap.shares[1u] > 1e10f);
}

void test_routing_quantization_clamp()
{
	ScopeStepCapture cap{};
	cap.n_moe_layers = 2u;
	cap.expert_k = 2u;
	cap.expert_ids.assign(4u, 0u);
	cap.expert_shares.assign(4u, 0u);

	/* Sum-normalized weights: 0.2 / 0.8 = 0.25 -> 64, 0.6 / 0.8 = 0.75 -> 191 */
	const uint32_t ids0[2] = {7u, 90000u};
	const float w0[2] = {0.2f, 0.6f};
	record_routing(0u, 2u, ids0, w0, cap);
	assert(cap.expert_ids[0] == 7u);
	assert(cap.expert_ids[1] == 0u); /* > 0xFFFF maps to 0 matching backend contract */
	assert(cap.expert_shares[0] == 64u);
	assert(cap.expert_shares[1] == 191u);

	/* Negative/zero/NaN weights and negative-as-u32 IDs map to 0 */
	const uint32_t ids1[2] = {static_cast<uint32_t>(-1), 5u};
	const float w1[2] = {std::numeric_limits<float>::quiet_NaN(), -0.5f};
	record_routing(1u, 2u, ids1, w1, cap);
	assert(cap.expert_ids[2] == 0u);
	assert(cap.expert_ids[3] == 5u);
	assert(cap.expert_shares[2] == 0u);
	assert(cap.expert_shares[3] == 0u);

	/* Out-of-bounds slot is a safe no-op */
	record_routing(2u, 2u, ids0, w0, cap);
}

} /* namespace */

int main()
{
	test_transformer_multistream_capture();
	test_inkling2_block_boundary_reset();
	test_routing_quantization_clamp();
	std::printf("test_scope_capture: ALL PASS\n");
	return 0;
}
