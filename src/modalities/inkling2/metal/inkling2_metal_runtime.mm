/*
 * Cinder: modalities/inkling2/metal/inkling2_metal_runtime.mm
 */

#include "modalities/inkling2/metal/internal/inkling2_metal_impl.h"
#include "base/log.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace cinder
{
namespace inkling2_metal_detail
{

Inkling2MetalBackend::~Inkling2MetalBackend()
{
	(void)sync();
	@autoreleasepool {
		clear_state();
		scratch_.release(rt_);
		release_buf(logits_buf_);
		release_buf(steer_staging_buf_);
		steer_staging_cap_ = 0u;
		clear_weights();
		rt_.release_buffer(dummy_buf_);
		release_pipelines();
	}
	rt_.shutdown();
}

int Inkling2MetalBackend::init(macrdna_metal_ctx_t *mctx)
{
	MetalRuntimeConfig rcfg;
	rcfg.borrowed_mctx = mctx;
	rcfg.residency_label = "cinder-inkling2";
	rcfg.load_metal4_library = true;
	std::string rerr;
	const int crc = rt_.init(rcfg, &rerr);
	if (crc != 0)
		return crc;

	device_name_ = rt_.device_name() + " (Inkling 2)";
	int rc = 0;
	@autoreleasepool {
		dummy_buf_ = rt_.alloc_shared_buffer(64u);
		if (dummy_buf_ == nil)
			return -ENOMEM;
		std::memset([dummy_buf_ contents], 0, 64u);
		rc = compile_pipelines();
	}
	return rc;
}

BackendKind Inkling2MetalBackend::kind() const
{
	return BackendKind::Metal;
}

std::string Inkling2MetalBackend::device_name() const
{
	return device_name_;
}

ScopeCapability *Inkling2MetalBackend::scope_capability()
{
	return this;
}

uint64_t Inkling2MetalBackend::recommended_working_set_bytes() const
{
	return rt_.recommended_max_working_set_bytes();
}

uint64_t Inkling2MetalBackend::max_buffer_length() const
{
	return rt_.max_buffer_length();
}

/*
 * Auto / Scalar / Wmma are always accepted. Mpp needs the Metal 4 companion library on an
 * Apple10-class GPU (macOS 26+); without it the request fails with -ENOTSUP.
 */
int Inkling2MetalBackend::set_matmul_path(MatmulPath path)
{
	switch (path) {
	case MatmulPath::Auto:
	case MatmulPath::Scalar:
	case MatmulPath::Wmma:
		break;
	case MatmulPath::Mpp:
		if (!quant_reg_.has_metal4_mpp()) {
			const std::string &m4s =
				metal4_status_.empty() ? rt_.metal4_status() : metal4_status_;
			std::fprintf(
				stderr, "Inkling2MetalBackend: --matmul-path mpp unavailable: %s\n",
				m4s.empty() ? "Metal 4 companion library not loaded" : m4s.c_str());
			return -ENOTSUP;
		}
		break;
	default:
		return -EINVAL;
	}
	matmul_path_ = path;
	return 0;
}

MatmulPath Inkling2MetalBackend::active_matmul_path() const
{
	if (matmul_path_ == MatmulPath::Auto)
		return quant_reg_.has_metal4_mpp() ? MatmulPath::Mpp : MatmulPath::Wmma;
	return matmul_path_;
}

/* Prefill-decode layer-state export/import remains unsupported for inkling2_loop. */
size_t Inkling2MetalBackend::layer_state_bytes(uint32_t, uint32_t) const
{
	return 0u;
}

int Inkling2MetalBackend::export_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t,
                                                  macrdna_metal_buf_t *, size_t)
{
	return -ENOTSUP;
}

int Inkling2MetalBackend::import_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t,
                                                  macrdna_metal_buf_t *, size_t)
{
	return -ENOTSUP;
}

int Inkling2MetalBackend::sync()
{
	int rc = pending_error_ ? -EIO : 0;
	pending_error_ = false;
	@autoreleasepool {
		for (id<MTLCommandBuffer> cb : pending_cbs_) {
			[cb waitUntilCompleted];
			if ([cb status] != MTLCommandBufferStatusCompleted) {
				NSError *cb_err = [cb error];
				const char *desc =
					cb_err != nil ? [[cb_err localizedDescription] UTF8String]
						      : "unknown Metal command buffer error";
				CINDER_LOG_ERROR("metal",
				                 "inkling2: command buffer failed (status=%lu): %s",
				                 static_cast<unsigned long>([cb status]), desc);
				rc = -EIO;
			}
			[cb release];
		}
		pending_cbs_.clear();
	}
	return rc;
}

const std::vector<Inkling2MetalBackend::PsoSpec> &Inkling2MetalBackend::pso_table()
{
	static const std::vector<PsoSpec> kTable = {
		{"ink2_copy_f32", &Inkling2MetalBackend::pso_copy_, 1u},
		{"ink2_copy_bank", &Inkling2MetalBackend::pso_copy_bank_, 1u},
		{"zero_f32", &Inkling2MetalBackend::pso_zero_f32_, 1u},
		{"rmsnorm", &Inkling2MetalBackend::pso_rmsnorm_, 256u},
		{"add_residual", &Inkling2MetalBackend::pso_add_res_, 1u},
		{"pack_fp32_to_fp16", &Inkling2MetalBackend::pso_pack_f16_, 1u},
		{"unpack_fp16_to_fp32", &Inkling2MetalBackend::pso_unpack_f16_, 1u},
		{"add_fp16_to_fp32", &Inkling2MetalBackend::pso_add_f16_, 1u},
		{"ink2_mix", &Inkling2MetalBackend::pso_mix_, kMixThreads},
		{"ink2_ctrl_concat", &Inkling2MetalBackend::pso_ctrl_concat_, kMixThreads},
		{"ink2_ctrl_apply", &Inkling2MetalBackend::pso_ctrl_apply_, kMixThreads},
		{"ink2_conv", &Inkling2MetalBackend::pso_conv_, 64u},
		{"ink2_qkrv_prep", &Inkling2MetalBackend::pso_prep_, 128u},
		{"ink2_qkrv_kv_commit", &Inkling2MetalBackend::pso_prep_commit_, 128u},
		{"ink2_attention", &Inkling2MetalBackend::pso_attn_, 32u * kAttnSimdgroups},
		{"ink2_kv_commit", &Inkling2MetalBackend::pso_commit_, 1u},
		{"ink2_router", &Inkling2MetalBackend::pso_router_, 128u},
		{"ink2_softcap", &Inkling2MetalBackend::pso_softcap_, 1u},
		{"moe_group_tokens", &Inkling2MetalBackend::pso_moe_group_, 256u},
		{"moe_gather_sorted_x", &Inkling2MetalBackend::pso_moe_gather_, 256u},
		{"moe_ungroup_weighted_reduce", &Inkling2MetalBackend::pso_moe_ungroup_, 256u},
		{"scope_steer_apply_row", &Inkling2MetalBackend::pso_scope_steer_, 256u},
	};
	return kTable;
}

id<MTLComputePipelineState> Inkling2MetalBackend::make_pso(const char *fn_name)
{
	std::string pso_err;
	id<MTLComputePipelineState> pso = rt_.new_pso(fn_name, &pso_err);
	if (pso == nil)
		CINDER_LOG_ERROR("metal", "inkling2: %s", pso_err.c_str());
	return pso;
}

int Inkling2MetalBackend::compile_pipelines()
{
	for (const auto &spec : pso_table()) {
		this->*(spec.slot) = make_pso(spec.name);
		if (this->*(spec.slot) == nil ||
		    [this->*(spec.slot) maxTotalThreadsPerThreadgroup] < spec.min_threads) {
			CINDER_LOG_ERROR("metal",
			                 "inkling2: '%s' cannot run %lu threads per threadgroup",
			                 spec.name, static_cast<unsigned long>(spec.min_threads));
			release_pipelines();
			return -EINVAL;
		}
	}

	metal4_status_.clear();
	int rc = quant_reg_.init_pipelines(rt_.device(), rt_.library(), rt_.metal4_library());
	if (rc != 0 && rt_.metal4_library() != nil) {
		/* A companion library that does not match this build must not disable the backend. */
		metal4_status_ = "companion library rejected (incomplete or mismatched kernels)";
		rc = quant_reg_.init_pipelines(rt_.device(), rt_.library(), nil);
	}
	if (rc != 0) {
		release_pipelines();
		return rc;
	}
	return 0;
}

void Inkling2MetalBackend::release_pipelines()
{
	quant_reg_.release_pipelines();
	for (const auto &spec : pso_table())
		release_pso(this->*(spec.slot));
}

/* ------------------------------------------------------------------ */
/* Buffers and command buffers                                        */
/* ------------------------------------------------------------------ */

id<MTLBuffer> Inkling2MetalBackend::alloc_buf(size_t bytes)
{
	return rt_.alloc_shared_buffer(bytes > 0u ? bytes : 16u);
}

id<MTLBuffer> Inkling2MetalBackend::alloc_zero_buf(size_t bytes)
{
	id<MTLBuffer> b = alloc_buf(bytes);
	if (b != nil)
		std::memset([b contents], 0, bytes > 0u ? bytes : 16u);
	return b;
}

id<MTLBuffer> Inkling2MetalBackend::upload_bytes(const void *data, size_t bytes)
{
	if (!data || bytes == 0u)
		return nil;
	return rt_.alloc_shared_buffer(bytes, data);
}

void Inkling2MetalBackend::prune_completed_cbs()
{
	size_t write_idx = 0u;
	for (size_t i = 0u; i < pending_cbs_.size(); i++) {
		id<MTLCommandBuffer> cb = pending_cbs_[i];
		const MTLCommandBufferStatus st = [cb status];
		if (st == MTLCommandBufferStatusCompleted || st == MTLCommandBufferStatusError) {
			if (st == MTLCommandBufferStatusError) {
				@autoreleasepool {
					NSError *cb_err = [cb error];
					const char *desc =
						cb_err != nil
							? [[cb_err localizedDescription] UTF8String]
							: "unknown Metal command buffer error";
					CINDER_LOG_ERROR("metal",
					                 "inkling2: async command buffer error: %s",
					                 desc);
				}
				pending_error_ = true;
			}
			[cb release];
		} else {
			pending_cbs_[write_idx++] = cb;
		}
	}
	pending_cbs_.resize(write_idx);
}

void Inkling2MetalBackend::track_cb(id<MTLCommandBuffer> cb)
{
	prune_completed_cbs();
	if (cb != nil)
		pending_cbs_.push_back([cb retain]);
}

int Inkling2MetalBackend::commit_and_wait(id<MTLCommandBuffer> cb)
{
	[cb commit];
	track_cb(cb);
	return sync();
}

void Inkling2MetalBackend::release_buf(id<MTLBuffer> &buf)
{
	rt_.release_buffer(buf);
}

/* ------------------------------------------------------------------ */
/* Kernel encoders (all append to the active compute encoder)          */
/* ------------------------------------------------------------------ */

void Inkling2MetalBackend::note_error(int rc, const char *what)
{
	CINDER_LOG_ERROR("metal", "inkling2: %s failed (rc=%d)", what, rc);
	if (enc_err_ == 0)
		enc_err_ = rc != 0 ? rc : -EIO;
}

} /* namespace inkling2_metal_detail */

std::unique_ptr<ComputeBackend> create_inkling2_metal_backend(macrdna_metal_ctx_t *mctx)
{
	auto be = std::make_unique<inkling2_metal_detail::Inkling2MetalBackend>();
	@autoreleasepool {
		if (be->init(mctx) != 0)
			return nullptr;
	}
	return be;
}

} /* namespace cinder */
