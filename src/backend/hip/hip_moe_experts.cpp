/*
 * Cinder: backend/hip/hip_moe_experts.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/common/moe_cold_cpu.h"
#include "backend/common/moe_expert_cache.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "base/log.h"
#include "core/model_config.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <string>
#include "formats/model_store.h"

namespace cinder::hip_internal
{

/* Copies one expert's tensor planes from the store into slot `slot` of its slot-cache window. */
int HipBackend::stream_moe_expert_planes(const TensorView &tv, const HipExpertWeight &ew,
                                         uint32_t global_expert, uint32_t slot,
                                         uint64_t &copied) const
{
	WeightBundle wb{};
	std::string err;
	int rc = cached_store_->materialize_expert_slice(tv, global_expert, moe_slice_scratch_, wb,
	                                                 &err);
	if (rc != 0) {
		CINDER_LOG_ERROR(log_component(), "expert %u slice of '%s' failed: %s",
		                 global_expert, tv.name.c_str(), err.c_str());
		return rc;
	}
	if (!wb.materialized || wb.n_planes != ew.n_planes)
		return -EINVAL;
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		if (ew.expert_stride[p] == 0u)
			continue; /* shared plane: resident since load */
		const WeightPlane &pl = wb.planes[p];
		uint64_t stride = 0u;
		size_t off = 0u;
		size_t len = 0u;
		if (!pl.data ||
		    weight_plane_expert_slice_span(pl, tv.dims[1], 0u, 1u, stride, off, len) != 0 ||
		    stride != ew.expert_stride[p] || len != stride)
			return -EINVAL;
		rc = memcpy_async(ptr_add_bytes(ew.bufs[p], static_cast<size_t>(slot) * stride),
		                  pl.data + off, len, kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		copied += len;
	}
	/* A transformed (non zero-copy) expert lives in moe_slice_scratch_, which the next slice overwrites. */
	for (const auto &plane : moe_slice_scratch_) {
		if (!plane.empty())
			return sync_impl();
	}
	return 0;
}
/* Copies one expert's bias row (FP32 / FP16 / BF16 in the store) as FP32 into slot `slot` of its bias window. */
int HipBackend::stream_moe_expert_bias(const TensorView &tv, uint32_t d_out, void *dev_base,
                                       uint32_t global_expert, uint32_t slot,
                                       uint64_t &copied) const
{
	if (!dev_base)
		return -EINVAL;
	const uint8_t *ptr = nullptr;
	size_t nbytes = 0u;
	int rc = cached_store_->materialize_tensor(tv, moe_bias_scratch_, &ptr, &nbytes, nullptr);
	if (rc != 0 || !ptr)
		return (rc != 0) ? rc : -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv.type, d_out);
	const size_t byte_off = static_cast<size_t>(global_expert) * row_bytes;
	if (row_bytes == 0u || byte_off > nbytes || row_bytes > nbytes - byte_off)
		return -EINVAL;
	const size_t dst_bytes = static_cast<size_t>(d_out) * sizeof(float);
	void *dst = ptr_add_bytes(dev_base, static_cast<size_t>(slot) * dst_bytes);
	if (tv.type == GgmlType::F32) {
		rc = memcpy_async(dst, ptr + byte_off, dst_bytes, kHipMemcpyHostToDevice);
		if (rc == 0 && !moe_bias_scratch_.empty())
			rc = sync_impl();
	} else if (tv.type == GgmlType::F16 || tv.type == GgmlType::BF16) {
		moe_bias_f32_.resize(d_out);
		dequantize_row(tv.type, ptr + byte_off, d_out, moe_bias_f32_.data());
		rc = memcpy_async(dst, moe_bias_f32_.data(), dst_bytes, kHipMemcpyHostToDevice);
		if (rc == 0)
			rc = sync_impl();
	} else {
		return -ENOTSUP;
	}
	if (rc == 0)
		copied += dst_bytes;
	return rc;
}
/* Streams every tensor of one routed expert (projections and optional biases) into its cache slot. */
int HipBackend::stream_moe_expert_to_slot(const HipLayerWeights &lw, const MoeSlotUpload &up,
                                          uint64_t &copied) const
{
	copied = 0u;
	const uint32_t d_ff = (lw.moe_d_ff_expert > 0u) ? lw.moe_d_ff_expert : cfg_.d_ff_expert;
	int rc = 0;
	if (lw.moe_fused_gate_up) {
		rc = stream_moe_expert_planes(lw.tv_moe_gate_up, lw.ffn_gate_up_exps,
		                              up.global_expert, up.slot_id, copied);
	} else {
		rc = stream_moe_expert_planes(lw.tv_moe_gate, lw.ffn_gate_exps, up.global_expert,
		                              up.slot_id, copied);
		if (rc == 0)
			rc = stream_moe_expert_planes(lw.tv_moe_up, lw.ffn_up_exps,
			                              up.global_expert, up.slot_id, copied);
	}
	if (rc == 0)
		rc = stream_moe_expert_planes(lw.tv_moe_down, lw.ffn_down_exps, up.global_expert,
		                              up.slot_id, copied);
	if (rc == 0 && lw.has_tv_moe_gate_up_bias)
		rc = stream_moe_expert_bias(lw.tv_moe_gate_up_bias, 2u * d_ff,
		                            lw.moe_gate_up_exps_bias, up.global_expert, up.slot_id,
		                            copied);
	if (rc == 0 && lw.has_tv_moe_gate_bias)
		rc = stream_moe_expert_bias(lw.tv_moe_gate_bias, d_ff, lw.moe_gate_exps_bias,
		                            up.global_expert, up.slot_id, copied);
	if (rc == 0 && lw.has_tv_moe_up_bias)
		rc = stream_moe_expert_bias(lw.tv_moe_up_bias, d_ff, lw.moe_up_exps_bias,
		                            up.global_expert, up.slot_id, copied);
	if (rc == 0 && lw.has_tv_moe_down_bias)
		rc = stream_moe_expert_bias(lw.tv_moe_down_bias, cfg_.d_model,
		                            lw.moe_down_exps_bias, up.global_expert, up.slot_id,
		                            copied);
	return rc;
}
/*
 * Slot-cached routed experts. The router's picks come back to the host once, MoeExpertCache splits them into GPU
 * waves of at most S distinct experts (resident hits first) plus CPU-cold picks, and each wave streams its missing
 * experts into victim slots, remaps the picks to slot ids (-1 outside the wave) and runs the ordinary expert
 * kernels over the slot window [0, S). Everything rides one in-order stream, so a slot upload and the id remap of
 * the next wave never overtake the kernels of the wave before; only a CPU-cold result needs a host round trip.
 */
int HipBackend::run_moe_cached_experts(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
                                       void *x_in) const
{
	void *moe_in = x_in ? x_in : x_norm_buf_;
	const uint32_t top_k = cfg_.n_experts_used;
	const uint32_t d = cfg_.d_model;
	const uint32_t layer = lw.layer_index;
	const size_t total = static_cast<size_t>(n_tokens) * top_k;
	if (!cached_store_ || !moe_wave_tmp_buf_ || !moe_exp_ids_buf_ || !moe_exp_weights_buf_ ||
	    !moe_in || !lw.ffn_down_exps.valid())
		return -EINVAL;
	if (top_k == 0u || n_tokens == 0u)
		return launch_zero_f32(out_buf, n_tokens * d);

	moe_host_ids_.resize(total);
	moe_host_weights_.resize(total);
	int rc = memcpy_async(moe_host_ids_.data(), moe_exp_ids_buf_, total * sizeof(int32_t),
	                      kHipMemcpyDeviceToHost);
	if (rc == 0)
		rc = memcpy_async(moe_host_weights_.data(), moe_exp_weights_buf_,
		                  total * sizeof(float), kHipMemcpyDeviceToHost);
	if (rc == 0)
		rc = sync_impl();
	if (rc != 0) {
		(void)sync_impl();
		return rc;
	}

	MoeWavePlan &plan = moe_wave_plan_;
	rc = moe_cache_.plan_layer_waves(layer, moe_host_ids_.data(), moe_host_weights_.data(),
	                                 n_tokens, top_k,
	                                 /*is_discrete=*/true, plan);
	if (rc != 0)
		return rc;
	const bool has_cold = !plan.cpu_cold_entries.empty();
	if (plan.gpu_waves.empty() && !has_cold)
		return launch_zero_f32(out_buf, n_tokens * d);

	const size_t x_bytes = static_cast<size_t>(n_tokens) * d * sizeof(float);
	if (has_cold) {
		/* The hidden rows are final here; the host reads them while the GPU waves run. */
		moe_cpu_x_.resize(static_cast<size_t>(n_tokens) * d);
		rc = memcpy_async(moe_cpu_x_.data(), moe_in, x_bytes, kHipMemcpyDeviceToHost);
		if (rc == 0)
			rc = sync_impl();
		if (rc != 0) {
			(void)sync_impl();
			return rc;
		}
	}

	const size_t n_waves = plan.gpu_waves.size();
	struct HipWaveCtx {
		const HipBackend *self = nullptr;
		const HipLayerWeights *lw = nullptr;
		uint32_t n_tokens = 0u;
		void *out_buf = nullptr;
		void *moe_in = nullptr;
		size_t total = 0u;
		uint32_t d = 0u;
	} wctx{this, &lw, n_tokens, out_buf, moe_in, total, d};

	MoeWaveExecOps ops{};
	ops.ctx = &wctx;
	ops.pre_wave_sync = [](void *vctx, uint32_t) -> int {
		return static_cast<HipWaveCtx *>(vctx)->self->sync_impl();
	};
	ops.upload_slot = [](void *vctx, uint32_t, uint32_t slot_id, uint32_t global_expert,
	                     uint64_t *out_copied_bytes) -> int {
		auto *c = static_cast<HipWaveCtx *>(vctx);
		MoeSlotUpload up{};
		up.global_expert = global_expert;
		up.slot_id = slot_id;
		uint64_t copied = 0u;
		const int u_rc = c->self->stream_moe_expert_to_slot(*c->lw, up, copied);
		if (out_copied_bytes != nullptr)
			*out_copied_bytes = copied;
		return u_rc;
	};
	ops.drain_after_upload_error = [](void *vctx) {
		/* The slot may hold a torn expert: drain the copies, then forget it. */
		(void)static_cast<HipWaveCtx *>(vctx)->self->sync_impl();
	};
	ops.run_wave = [](void *vctx, uint32_t, const int32_t *remapped_ids, size_t remapped_count,
	                  bool accumulate) -> int {
		auto *c = static_cast<HipWaveCtx *>(vctx);
		if (remapped_count != c->total)
			return -EINVAL;
		/* Same stream as the previous wave's kernels: the ids buffer is not rewritten before they have read it. */
		int w_rc =
			c->self->memcpy_async(c->self->moe_exp_ids_buf_, remapped_ids,
		                              c->total * sizeof(int32_t), kHipMemcpyHostToDevice);
		if (w_rc != 0)
			return w_rc;
		w_rc = c->self->run_moe_local_experts_core(
			*c->lw, c->n_tokens, accumulate ? c->self->moe_wave_tmp_buf_ : c->out_buf,
			c->moe_in);
		if (w_rc == 0 && accumulate)
			w_rc = c->self->launch_add_residual(c->out_buf, c->self->moe_wave_tmp_buf_,
			                                    c->n_tokens * c->d);
		return w_rc;
	};
	ops.drain_after_run_error = [](void *vctx) {
		/* The plan and scratch vectors must outlive every queued copy. */
		(void)static_cast<HipWaveCtx *>(vctx)->self->sync_impl();
	};

	rc = moe_cache_.execute_layer_waves(layer, plan, ops);
	if (rc != 0)
		return rc;

	if (has_cold) {
		MoeColdLayerViews views{};
		views.d_ff_expert = lw.moe_d_ff_expert;
		views.fused_gate_up = lw.moe_fused_gate_up;
		if (lw.moe_fused_gate_up) {
			views.gate_up = &lw.tv_moe_gate_up;
		} else {
			views.gate = &lw.tv_moe_gate;
			views.up = &lw.tv_moe_up;
		}
		views.down = &lw.tv_moe_down;
		if (lw.has_tv_moe_gate_up_bias)
			views.gate_up_bias = &lw.tv_moe_gate_up_bias;
		if (lw.has_tv_moe_gate_bias)
			views.gate_bias = &lw.tv_moe_gate_bias;
		if (lw.has_tv_moe_up_bias)
			views.up_bias = &lw.tv_moe_up_bias;
		if (lw.has_tv_moe_down_bias)
			views.down_bias = &lw.tv_moe_down_bias;

		moe_cpu_out_.assign(static_cast<size_t>(n_tokens) * d, 0.0f);
		rc = eval_moe_cold_cpu(*cached_store_, cfg_, views, moe_cpu_x_.data(), n_tokens,
		                       plan.cpu_cold_entries.data(), plan.cpu_cold_entries.size(),
		                       moe_cpu_out_.data(), moe_cold_plane_scratch_,
		                       moe_cpu_act_scratch_);
		if (rc == 0) {
			void *dst = (n_waves == 0u) ? out_buf : moe_wave_tmp_buf_;
			rc = memcpy_async(dst, moe_cpu_out_.data(), x_bytes,
			                  kHipMemcpyHostToDevice);
			if (rc == 0 && n_waves > 0u)
				rc = launch_add_residual(out_buf, moe_wave_tmp_buf_, n_tokens * d);
		}
		/* moe_cpu_out_ is a host vector: drain before it can be reused. */
		const int src = sync_impl();
		if (rc == 0)
			rc = src;
	}
	return rc;
}
/*
 * Routed experts of the local partition into out_buf [n_tokens, d_model]. A Nemotron-H latent MoE projects the tokens down to
 * moe_latent_dim, runs the experts there and projects the accumulated result back up (the up bias belongs to the primary only).
 */
int HipBackend::run_moe_local_experts(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
                                      void *x_in) const
{
	if (lw.moe_cached)
		return run_moe_cached_experts(lw, n_tokens, out_buf, x_in);
	if (lw.moe_latent_dim == 0u)
		return run_moe_local_experts_core(lw, n_tokens, out_buf, x_in);
	if (!moe_lat_in_buf_ || !moe_lat_acc_buf_)
		return -EINVAL;
	void *moe_in = x_in ? x_in : x_norm_buf_;
	int rc = launch_matmul(moe_in, n_tokens, lw.moe_latent_down, lw.moe_latent_down_bias,
	                       moe_lat_in_buf_);
	if (rc == 0)
		rc = run_moe_local_experts_core(lw, n_tokens, moe_lat_acc_buf_, moe_lat_in_buf_);
	if (rc == 0)
		rc = launch_matmul(moe_lat_acc_buf_, n_tokens, lw.moe_latent_up,
		                   lw.moe_latent_up_bias, out_buf);
	return rc;
}
int HipBackend::run_moe_local_experts_core(const HipLayerWeights &lw, uint32_t n_tokens,
                                           void *out_buf, void *x_in) const
{
	void *moe_in = x_in ? x_in : x_norm_buf_;
	if (lw.exp_end <= lw.exp_start || !lw.ffn_down_exps.valid()) {
		const uint32_t d_in = (lw.moe_latent_dim > 0u) ? lw.moe_latent_dim : cfg_.d_model;
		return launch_zero_f32(out_buf, n_tokens * d_in);
	}

	if (moe_layer_uses_limited_path(lw))
		return run_moe_limited_experts(lw, n_tokens, out_buf, moe_in);

	const HipQuantLaunchCtx lc = quant_launch_ctx();
	const HipExpertWeight &gate_w =
		lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_gate_exps;
	const HipExpertWeight &up_w = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_up_exps;

	/* Token-grouped matrix-core path for prefill-sized batches; per-token kernels otherwise. The
	 * per-layer veto runs before any sort / gather launch, so a layer the grouped kernels cannot
	 * serve (e.g. mixed gate / up types) goes straight to the per-token kernels below. */
	if (use_grouped_moe(lw, n_tokens)) {
		const int grc =
			run_moe_grouped_experts(lw, n_tokens, out_buf, gate_w, up_w, moe_in);
		if (grc != -ENOTSUP)
			return grc;
	}

	if (cfg_.moe_scale_input) {
		const uint32_t top_k = cfg_.n_experts_used;
		if (top_k == 0u)
			return launch_zero_f32(out_buf, n_tokens * cfg_.d_model);
		if (!moe_scaled_x_buf_ || !moe_ones_weights_buf_ ||
		    (top_k > 1u && !moe_slot_out_buf_))
			return -EINVAL;
		const uint32_t tok_chunk = std::max<uint32_t>(1u, 65535u / top_k);
		for (uint32_t t0 = 0u; t0 < n_tokens; t0 += tok_chunk) {
			const uint32_t tc = std::min(tok_chunk, n_tokens - t0);
			const uint32_t n_slots = tc * top_k;
			void *x_p = ptr_add_bytes(moe_in, static_cast<size_t>(t0) * cfg_.d_model *
			                                          sizeof(float));
			void *ids_p =
				ptr_add_bytes(moe_exp_ids_buf_,
			                      static_cast<size_t>(t0) * top_k * sizeof(int32_t));
			void *wts_p =
				ptr_add_bytes(moe_exp_weights_buf_,
			                      static_cast<size_t>(t0) * top_k * sizeof(float));
			void *out_p = ptr_add_bytes(out_buf, static_cast<size_t>(t0) *
			                                             cfg_.d_model * sizeof(float));
			const uint64_t scale_total = static_cast<uint64_t>(n_slots) *
			                             static_cast<uint64_t>(cfg_.d_model);
			int rc = launch(fn_moe_scale_x_slots_,
			                static_cast<unsigned int>((scale_total + 255ull) / 256ull),
			                1u, 256u, 0u, x_p, wts_p, moe_scaled_x_buf_, tc,
			                cfg_.d_model, top_k);
			if (rc != 0)
				return rc;
			rc = quant_registry_.launch_moe_gate_up(
				lc, moe_scaled_x_buf_, gate_w, up_w, lw.moe_fused_gate_up, ids_p,
				moe_act_buf_, n_slots, cfg_.d_model, cfg_.d_ff_expert, 1u,
				lw.exp_start, lw.exp_end);
			if (rc != 0)
				return rc;
			if (top_k == 1u) {
				rc = quant_registry_.launch_moe_down(
					lc, moe_act_buf_, lw.ffn_down_exps, ids_p,
					moe_ones_weights_buf_, out_p, tc, cfg_.d_model,
					cfg_.d_ff_expert, 1u, lw.exp_start, lw.exp_end);
			} else {
				rc = quant_registry_.launch_moe_down(
					lc, moe_act_buf_, lw.ffn_down_exps, ids_p,
					moe_ones_weights_buf_, moe_slot_out_buf_, n_slots,
					cfg_.d_model, cfg_.d_ff_expert, 1u, lw.exp_start,
					lw.exp_end);
				if (rc == 0) {
					const uint64_t sum_total =
						static_cast<uint64_t>(tc) *
						static_cast<uint64_t>(cfg_.d_model);
					rc = launch(fn_moe_sum_slots_,
					            static_cast<unsigned int>((sum_total + 255ull) /
					                                      256ull),
					            1u, 256u, 0u, moe_slot_out_buf_, out_p, tc,
					            cfg_.d_model, top_k);
				}
			}
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	/* 1. Fused gate + up + SwiGLU for active local experts */
	int rc = quant_registry_.launch_moe_gate_up(lc, moe_in, gate_w, up_w, lw.moe_fused_gate_up,
	                                            moe_exp_ids_buf_, moe_act_buf_, n_tokens,
	                                            cfg_.d_model, cfg_.d_ff_expert,
	                                            cfg_.n_experts_used, lw.exp_start, lw.exp_end);
	if (rc != 0)
		return rc;

	/* 2. Down projection + weighted reduction over active local experts */
	return quant_registry_.launch_moe_down(lc, moe_act_buf_, lw.ffn_down_exps, moe_exp_ids_buf_,
	                                       moe_exp_weights_buf_, out_buf, n_tokens,
	                                       cfg_.d_model, cfg_.d_ff_expert, cfg_.n_experts_used,
	                                       lw.exp_start, lw.exp_end);
}

} /* namespace cinder::hip_internal */
