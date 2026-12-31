/*
 * Cinder: backend/metal/backend_metal.mm
 */

#import <Foundation/Foundation.h>

#include "backend/common/backend.h"
#include "backend/common/backend_capabilities.h"
#include "backend/common/sidecar_host.h"
#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/metal_runtime.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "backend/metal/sidecar_metal.h"
#include "base/log.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#import <Metal/Metal.h>
#include "backend/common/moe_expert_cache.h"
#include "core/engine_options.h"
#include "core/model_config.h"

namespace cinder::metal_internal
{

MetalBackend::MetalBackend()
{
	MetalSidecarTargetBridge bridge{};
	bridge.target_view = [this]() -> SidecarTargetBridge {
		SidecarTargetBridge tb{};
		tb.target_cfg = &cfg_;
		tb.layer_start = layer_start_;
		tb.layer_end = layer_end_;
		tb.max_seq_len = max_seq_len_;
		tb.has_trunk_layers = !experts_only_ && !layers_.empty();
		tb.embed_tokens_weight =
			has_embed_ ? static_cast<const void *>(&token_embd_) : nullptr;
		tb.lm_head_weight = has_head_ ? static_cast<const void *>(&lm_head_) : nullptr;
		tb.tap_stage_view = (tap_stage_buf_ != nil)
		                            ? static_cast<const void *>(tap_stage_buf_)
		                            : nullptr;
		tb.tap_stage_rows = tap_stage_rows_;
		tb.tap_stage_pos = tap_stage_pos_;
		return tb;
	};
	bridge.validate_tap_layers = [this](const std::vector<uint32_t> &ids,
	                                    std::string *why) -> int {
		return tap_layers_supported(ids, why);
	};
	bridge.on_drafter_loaded = [this](const std::vector<uint32_t> &tap_layers) {
		tap_layers_ = tap_layers;
		tap_stage_rows_ = 0u;
	};
	bridge.invalidate_tap_stage = [this]() { tap_stage_rows_ = 0u; };
	bridge.sync_target = [this]() -> int { return sync_own_cbs(); };
	bridge.matmul_path = [this]() -> MatmulPath { return matmul_path_; };
	bridge.head_screen_mode = [this]() -> HeadScreenMode { return head_screen_mode_; };
	sidecar_host_ = std::make_unique<SidecarMetalHost>(rt_, quant_reg_, std::move(bridge));
}

MetalBackend::~MetalBackend()
{
	if (rt_.ready())
		(void)sync();
	@autoreleasepool {
		clear_state();
		clear_scratch();
		clear_weights();
		sidecar_host_.reset();
		free_buf(dummy_buf_);
		release_pipelines();
		device_ = nil;
		queue_ = nil;
		library_ = nil;
		metal4_library_ = nil;
	}
	rt_.shutdown();
}

int MetalBackend::init(macrdna_metal_ctx_t *mctx)
{
	MetalRuntimeConfig rcfg{};
	rcfg.borrowed_mctx = mctx;
	rcfg.residency_label = "cinder.metal";
	rcfg.load_metal4_library = true;
	std::string rerr;
	int rc = rt_.init(rcfg, &rerr);
	if (rc != 0) {
		if (!rerr.empty())
			CINDER_LOG_ERROR("metal", "%s", rerr.c_str());
		return rc;
	}

	@autoreleasepool {
		device_ = rt_.device();
		queue_ = rt_.queue();
		library_ = rt_.library();
		metal4_library_ = rt_.metal4_library();
		metal4_status_ = rt_.metal4_status();

		dummy_buf_ = alloc_zero_buf(64u);
		if (dummy_buf_ == nil)
			return -ENOMEM;

		rc = compile_pipelines();
	}
	return rc;
}

void MetalBackend::set_head_screen_mode(HeadScreenMode mode)
{
	head_screen_mode_ = mode;
}

BackendKind MetalBackend::kind() const
{
	return BackendKind::Metal;
}

std::string MetalBackend::device_name() const
{
	return rt_.device_name();
}

ScopeCapability *MetalBackend::scope_capability()
{
	return this;
}

LoraCapability *MetalBackend::lora_capability()
{
	return this;
}

MoeCacheCapability *MetalBackend::moe_cache_capability()
{
	return this;
}

const MoeCacheCapability *MetalBackend::moe_cache_capability() const
{
	return this;
}

uint64_t MetalBackend::recommended_working_set_bytes() const
{
	return rt_.recommended_max_working_set_bytes();
}

uint64_t MetalBackend::max_buffer_length() const
{
	return rt_.max_buffer_length();
}

MoeCacheStats MetalBackend::moe_cache_stats() const
{
	return moe_cache_.stats();
}

/*
 * Smallest per-layer bound of the quantized handlers' fixed grouped-MoE scratch, in tokens: above it a
 * layer's grouped encode returns -ENOTSUP and that layer runs token by token
 * (MetalQuantOps::max_grouped_moe_rows).
 */
uint32_t MetalBackend::max_grouped_moe_prefill_tokens() const
{
	if (!moe_group_scratch_wanted())
		return 0u;
	uint32_t rows = 0u;
	auto bound = [&](const MetalLayerWeights &lw) {
		if (!lw.is_moe || lw.exp_end <= lw.exp_start || !lw.ffn_down_exps.valid() ||
		    lw.moe_gate_f16 != nil)
			return;
		const MetalExpertWeight &gate_w =
			lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_gate_exps;
		const MetalExpertWeight &up_w =
			lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_up_exps;
		const uint32_t r = quant_reg_.max_grouped_moe_rows(
			gate_w, up_w, lw.moe_fused_gate_up, lw.ffn_down_exps, cfg_.d_model,
			cfg_.d_ff_expert);
		if (r != 0u)
			rows = (rows == 0u) ? r : std::min(rows, r);
	};
	for (const auto &layer : layers_)
		bound(layer);
	if (mtp_.loaded)
		bound(mtp_.layer);
	return (rows == 0u)
	               ? 0u
	               : std::max<uint32_t>(1u, rows / std::max<uint32_t>(1u, cfg_.n_experts_used));
}

/*
 * Auto / Scalar / Wmma are always accepted. Mpp needs the Metal 4 companion library on an
 * Apple10-class GPU (macOS 26+); without it the request fails with -ENOTSUP.
 */
int MetalBackend::set_matmul_path(MatmulPath path)
{
	switch (path) {
	case MatmulPath::Auto:
	case MatmulPath::Scalar:
	case MatmulPath::Wmma:
		break;
	case MatmulPath::Mpp:
		if (!quant_reg_.has_metal4_mpp()) {
			CINDER_LOG_ERROR("metal", "--matmul-path mpp unavailable: %s",
			                 metal4_status_.empty()
			                         ? "Metal 4 companion library not loaded"
			                         : metal4_status_.c_str());
			return -ENOTSUP;
		}
		break;
	default:
		return -EINVAL;
	}
	matmul_path_ = path;
	return 0;
}

/* Auto resolves to the fastest loaded path: Mpp with the Metal 4 library, else Wmma. */
MatmulPath MetalBackend::active_matmul_path() const
{
	if (matmul_path_ == MatmulPath::Auto)
		return quant_reg_.has_metal4_mpp() ? MatmulPath::Mpp : MatmulPath::Wmma;
	return matmul_path_;
}

SidecarDrafterHost *MetalBackend::sidecar_drafter_host()
{
	return sidecar_host_.get();
}

} /* namespace cinder::metal_internal */

namespace cinder
{

std::unique_ptr<ComputeBackend> create_metal_backend(macrdna_metal_ctx_t *mctx)
{
	auto backend = std::make_unique<metal_internal::MetalBackend>();
	if (backend->init(mctx) != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
