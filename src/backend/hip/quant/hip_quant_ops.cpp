/*
 * Cinder: backend/hip/quant/hip_quant_ops.cpp
 *
 * HipQuantRegistry implementation owning built-in HIP quantization format
 * handlers: WeightFormat::GgmlBlock (hip_quant_gguf*.cpp),
 * WeightFormat::MlxAffine (hip_quant_mlx*.cpp),
 * WeightFormat::Fp8Block2D (hip_quant_fp8*.cpp),
 * WeightFormat::Exl3 (hip_quant_exl3.cpp), WeightFormat::Fp4
 * (hip_quant_fp4.cpp), WeightFormat::Fitq (hip_quant_fitq.cpp), and
 * WeightFormat::AwqGptq (hip_quant_awq_gptq.cpp).
 */

#include "backend/hip/quant/hip_quant_ops.h"

#include "backend/hip/quant/hip_quant_awq_gptq.h"
#include "backend/hip/quant/hip_quant_exl3.h"
#include "backend/hip/quant/hip_quant_fitq.h"
#include "backend/hip/quant/hip_quant_fp4.h"
#include "backend/hip/quant/hip_quant_fp8.h"
#include "backend/hip/quant/hip_quant_gguf.h"
#include "backend/hip/quant/hip_quant_mlx.h"

#include <cerrno>
#include <cstdint>
#include <memory>

namespace cinder
{

struct HipQuantRegistry::Impl {
	static constexpr uint32_t kMaxEntries = 16u;

	GgmlHipState ggml_state;
	MlxHipState mlx_state;
	Fp8HipState fp8_state;
	Exl3HipState exl3_state;
	Fp4HipState fp4_state;
	FitqHipState fitq_state;
	AwqGptqHipState awq_gptq_state;
	HipQuantDeviceOps dev_ops{};
	bool has_dev_ops = false;

	struct Entry {
		HipQuantOps ops{};
		void *state = nullptr;
	};
	Entry entries[kMaxEntries]{};
	uint32_t count = 0u;

	Impl()
	{
		entries[count++] = Entry{ggml_hip_ops(), &ggml_state};
		entries[count++] = Entry{mlx_hip_ops(), &mlx_state};
		entries[count++] = Entry{fp8_hip_ops(), &fp8_state};
		entries[count++] = Entry{exl3_hip_ops(), &exl3_state};
		entries[count++] = Entry{hip_fp4_quant_ops(), &fp4_state};
		entries[count++] = Entry{hip_fitq_quant_ops(), &fitq_state};
		entries[count++] = Entry{hip_awq_gptq_quant_ops(), &awq_gptq_state};
	}

	const Entry *lookup(WeightFormat fmt) const
	{
		for (uint32_t i = 0u; i < count; i++) {
			if (entries[i].ops.format == fmt)
				return &entries[i];
		}
		return nullptr;
	}
};

HipQuantRegistry::HipQuantRegistry() : impl_(std::make_unique<Impl>()) {}

HipQuantRegistry::~HipQuantRegistry()
{
	reset();
}

int HipQuantRegistry::register_ops(const HipQuantOps &ops, void *state)
{
	if (ops.format == WeightFormat::Unknown || !ops.name || !ops.load_functions || !ops.reset ||
	    !ops.validate_bundle || !ops.launch_matmul || !ops.launch_moe_gate_up ||
	    !ops.launch_moe_down)
		return -EINVAL;
	if (impl_->lookup(ops.format) != nullptr)
		return -EEXIST;
	if (impl_->count >= Impl::kMaxEntries)
		return -ENOSPC;
	impl_->entries[impl_->count++] = Impl::Entry{ops, state};
	return 0;
}

int HipQuantRegistry::load_functions(void *loader_ctx, HipQuantGetFn get_fn,
                                     const HipQuantDeviceOps *dev_ops)
{
	if (!get_fn)
		return -EINVAL;
	if (dev_ops) {
		const bool has_alloc =
			(dev_ops->alloc_upload != nullptr) || (dev_ops->alloc_dev != nullptr);
		if (has_alloc != (dev_ops->free_dev != nullptr))
			return -EINVAL;
	}
	reset();
	if (dev_ops) {
		impl_->dev_ops = *dev_ops;
		impl_->has_dev_ops = true;
	} else {
		impl_->dev_ops = HipQuantDeviceOps{};
		impl_->has_dev_ops = false;
	}
	const HipQuantDeviceOps *active_dev = impl_->has_dev_ops ? &impl_->dev_ops : nullptr;
	for (uint32_t i = 0u; i < impl_->count; i++) {
		auto &e = impl_->entries[i];
		int rc = e.ops.load_functions(e.state, loader_ctx, get_fn, active_dev);
		if (rc != 0) {
			reset();
			return rc;
		}
	}
	return 0;
}

int HipQuantRegistry::prepare_format(WeightFormat fmt)
{
	const auto *e = impl_->lookup(fmt);
	if (!e)
		return -ENOTSUP;
	if (!e->ops.prepare_format)
		return 0;
	const HipQuantDeviceOps *active_dev = impl_->has_dev_ops ? &impl_->dev_ops : nullptr;
	return e->ops.prepare_format(e->state, active_dev);
}

void HipQuantRegistry::reset()
{
	if (!impl_)
		return;
	const HipQuantDeviceOps *active_dev = impl_->has_dev_ops ? &impl_->dev_ops : nullptr;
	for (uint32_t i = 0u; i < impl_->count; i++) {
		auto &e = impl_->entries[i];
		if (e.ops.reset)
			e.ops.reset(e.state, active_dev);
	}
	impl_->dev_ops = HipQuantDeviceOps{};
	impl_->has_dev_ops = false;
}

const HipQuantOps *HipQuantRegistry::find(WeightFormat fmt) const
{
	const auto *e = impl_->lookup(fmt);
	return e ? &e->ops : nullptr;
}

int HipQuantRegistry::validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R,
                                      bool is_expert) const
{
	const auto *e = impl_->lookup(wb.format);
	if (!e || !e->ops.validate_bundle)
		return -ENOTSUP;
	return e->ops.validate_bundle(wb, K, R, is_expert);
}

bool HipQuantRegistry::supports_embed(const HipWeight &w) const
{
	const auto *e = impl_->lookup(w.format);
	if (!e || !e->ops.launch_embed)
		return false;
	if (e->ops.supports_embed)
		return e->ops.supports_embed(e->state, w);
	return true;
}

bool HipQuantRegistry::supports_embed_bundle(const WeightBundle &wb, uint32_t K, uint32_t R) const
{
	const auto *e = impl_->lookup(wb.format);
	if (!e || !e->ops.launch_embed)
		return false;
	if (!e->ops.supports_embed)
		return true;
	if (wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes || K == 0u || R == 0u)
		return false;
	HipWeight probe{};
	probe.format = wb.format;
	probe.type = wb.ggml_type;
	probe.n_planes = wb.n_planes;
	probe.bits = wb.bits;
	probe.group_size = wb.group_size;
	probe.format_flags = wb.format_flags;
	probe.format_meta[0] = wb.format_meta[0];
	probe.format_meta[1] = wb.format_meta[1];
	probe.K = K;
	probe.R = R;
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		probe.bufs[p] =
			reinterpret_cast<void *>(static_cast<uintptr_t>(0x1000u + p * 0x100u));
		probe.plane_dtypes[p] = wb.planes[p].dtype;
		probe.plane_layouts[p] = wb.planes[p].layout;
		probe.row_bytes[p] = wb.planes[p].row_bytes;
		probe.plane_bytes[p] = wb.planes[p].nbytes;
		probe.tile_r[p] = wb.planes[p].tile_r;
		probe.tile_k[p] = wb.planes[p].tile_k;
		probe.tile_row_phase[p] = wb.planes[p].tile_row_phase;
	}
	return e->ops.supports_embed(e->state, probe);
}

bool HipQuantRegistry::supports_grouped_moe(WeightFormat fmt) const
{
	const auto *e = impl_->lookup(fmt);
	return e && e->ops.launch_moe_grouped_gate_up && e->ops.launch_moe_grouped_down;
}

bool HipQuantRegistry::supports_grouped_moe_layer(const HipExpertWeight &gate,
                                                  const HipExpertWeight &up, bool fused_gate_up,
                                                  const HipExpertWeight &down,
                                                  uint32_t max_sorted_rows) const
{
	if (gate.format != down.format || (!fused_gate_up && gate.format != up.format))
		return false;
	if (!supports_grouped_moe(gate.format))
		return false;
	const auto *e = impl_->lookup(gate.format);
	if (!e->ops.supports_grouped_moe_layer)
		return true;
	return e->ops.supports_grouped_moe_layer(e->state, gate, up, fused_gate_up, down,
	                                         max_sorted_rows);
}

uint32_t HipQuantRegistry::max_grouped_moe_rows(const HipExpertWeight &gate,
                                                const HipExpertWeight &up, bool fused_gate_up,
                                                const HipExpertWeight &down, uint32_t d_model,
                                                uint32_t d_ff_exp) const
{
	if (!supports_grouped_moe_layer(gate, up, fused_gate_up, down))
		return 0u;
	const auto *e = impl_->lookup(gate.format);
	if (!e->ops.max_grouped_moe_rows)
		return 0u;
	return e->ops.max_grouped_moe_rows(e->state, gate, up, fused_gate_up, down, d_model,
	                                   d_ff_exp);
}

bool HipQuantRegistry::supports_grouped_moe_situ(WeightFormat fmt) const
{
	const auto *e = impl_->lookup(fmt);
	return e && e->ops.launch_moe_grouped_gate_up_situ && e->ops.launch_moe_grouped_down;
}

bool HipQuantRegistry::supports_grouped_moe_situ_layer(const HipExpertWeight &gate_up,
                                                       const HipExpertWeight &down) const
{
	if (gate_up.format != down.format)
		return false;
	const auto *e = impl_->lookup(gate_up.format);
	if (!e || !e->ops.launch_moe_grouped_gate_up_situ || !e->ops.launch_moe_grouped_down)
		return false;
	if (!e->ops.supports_grouped_moe_situ_layer)
		return true;
	return e->ops.supports_grouped_moe_situ_layer(e->state, gate_up, down);
}

int HipQuantRegistry::launch_embed(const HipQuantLaunchCtx &lc, const HipWeight &emb,
                                   void *token_ids_buf, void *out_ptr, uint32_t n_tokens,
                                   uint32_t d_model, int32_t single_tok_id) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	const auto *e = impl_->lookup(emb.format);
	if (!e || !e->ops.launch_embed)
		return -ENOTSUP;
	return e->ops.launch_embed(e->state, lc, emb, token_ids_buf, out_ptr, n_tokens, d_model,
	                           single_tok_id);
}

int HipQuantRegistry::launch_matmul(const HipQuantLaunchCtx &lc, void *x, uint32_t n_tokens,
                                    const HipWeight &w, void *bias, void *y) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	const auto *e = impl_->lookup(w.format);
	if (!e)
		return -ENOTSUP;
	return e->ops.launch_matmul(e->state, lc, x, n_tokens, w, bias, y);
}

int HipQuantRegistry::launch_gate_up_swiglu(const HipQuantLaunchCtx &lc, void *x, uint32_t n_tokens,
                                            const HipWeight &gate, const HipWeight &up,
                                            void *out) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	if (gate.format != up.format)
		return -ENOTSUP;
	const auto *e = impl_->lookup(gate.format);
	if (!e || !e->ops.launch_gate_up_swiglu)
		return -ENOTSUP;
	return e->ops.launch_gate_up_swiglu(e->state, lc, x, n_tokens, gate, up, out);
}

bool HipQuantRegistry::supports_matmul_blocks(WeightFormat fmt) const
{
	const auto *e = impl_->lookup(fmt);
	return e && e->ops.launch_matmul_blocks != nullptr;
}

int HipQuantRegistry::launch_matmul_blocks(const HipQuantLaunchCtx &lc, void *x, uint32_t n_tokens,
                                           const HipWeight &w, void *y, uint32_t y_stride_floats,
                                           uint32_t n_blocks, const void *block_flags,
                                           const void *block_ids, const void *block_counts,
                                           uint32_t max_hot_blocks, bool use_ids) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	const auto *e = impl_->lookup(w.format);
	if (!e || !e->ops.launch_matmul_blocks)
		return -ENOTSUP;
	return e->ops.launch_matmul_blocks(e->state, lc, x, n_tokens, w, y, y_stride_floats,
	                                   n_blocks, block_flags, block_ids, block_counts,
	                                   max_hot_blocks, use_ids);
}

int HipQuantRegistry::launch_moe_gate_up(const HipQuantLaunchCtx &lc, void *x,
                                         const HipExpertWeight &gate, const HipExpertWeight &up,
                                         bool fused_gate_up, void *expert_ids, void *moe_act,
                                         uint32_t n_tokens, uint32_t d_model, uint32_t d_ff_exp,
                                         uint32_t top_k, uint32_t exp_start, uint32_t exp_end) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	if (!fused_gate_up && gate.format != up.format)
		return -ENOTSUP;
	const auto *e = impl_->lookup(gate.format);
	if (!e)
		return -ENOTSUP;
	return e->ops.launch_moe_gate_up(e->state, lc, x, gate, up, fused_gate_up, expert_ids,
	                                 moe_act, n_tokens, d_model, d_ff_exp, top_k, exp_start,
	                                 exp_end);
}

int HipQuantRegistry::launch_moe_down(const HipQuantLaunchCtx &lc, void *moe_act,
                                      const HipExpertWeight &down, void *expert_ids,
                                      void *expert_weights, void *out, uint32_t n_tokens,
                                      uint32_t d_model, uint32_t d_ff_exp, uint32_t top_k,
                                      uint32_t exp_start, uint32_t exp_end) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	const auto *e = impl_->lookup(down.format);
	if (!e)
		return -ENOTSUP;
	return e->ops.launch_moe_down(e->state, lc, moe_act, down, expert_ids, expert_weights, out,
	                              n_tokens, d_model, d_ff_exp, top_k, exp_start, exp_end);
}

int HipQuantRegistry::launch_moe_grouped_gate_up(const HipQuantLaunchCtx &lc, void *sorted_x,
                                                 const HipExpertWeight &gate,
                                                 const HipExpertWeight &up, bool fused_gate_up,
                                                 void *tile_map, void *tile_count_buf,
                                                 void *sorted_act, uint32_t max_tiles,
                                                 uint32_t d_model, uint32_t d_ff_exp,
                                                 uint32_t max_sorted_rows) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	if (!fused_gate_up && gate.format != up.format)
		return -ENOTSUP;
	const auto *e = impl_->lookup(gate.format);
	if (!e || !e->ops.launch_moe_grouped_gate_up)
		return -ENOTSUP;
	return e->ops.launch_moe_grouped_gate_up(e->state, lc, sorted_x, gate, up, fused_gate_up,
	                                         tile_map, tile_count_buf, sorted_act, max_tiles,
	                                         d_model, d_ff_exp, max_sorted_rows);
}

int HipQuantRegistry::launch_moe_grouped_down(const HipQuantLaunchCtx &lc, void *sorted_act,
                                              const HipExpertWeight &down, void *tile_map,
                                              void *tile_count_buf, void *sorted_out,
                                              uint32_t max_tiles, uint32_t d_ff_exp,
                                              uint32_t d_model, uint32_t max_sorted_rows) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	const auto *e = impl_->lookup(down.format);
	if (!e || !e->ops.launch_moe_grouped_down)
		return -ENOTSUP;
	return e->ops.launch_moe_grouped_down(e->state, lc, sorted_act, down, tile_map,
	                                      tile_count_buf, sorted_out, max_tiles, d_ff_exp,
	                                      d_model, max_sorted_rows);
}

int HipQuantRegistry::launch_moe_gate_up_situ(const HipQuantLaunchCtx &lc, void *x,
                                              const HipExpertWeight &gate_up, void *expert_ids,
                                              void *expert_scale, void *moe_act, uint32_t n_tokens,
                                              uint32_t d_model, uint32_t d_ff_exp, uint32_t top_k,
                                              uint32_t exp_start, uint32_t exp_end, float beta,
                                              float linear_beta) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	const auto *e = impl_->lookup(gate_up.format);
	if (!e || !e->ops.launch_moe_gate_up_situ)
		return -ENOTSUP;
	return e->ops.launch_moe_gate_up_situ(e->state, lc, x, gate_up, expert_ids, expert_scale,
	                                      moe_act, n_tokens, d_model, d_ff_exp, top_k,
	                                      exp_start, exp_end, beta, linear_beta);
}

int HipQuantRegistry::launch_moe_grouped_gate_up_situ(const HipQuantLaunchCtx &lc, void *sorted_x,
                                                      const HipExpertWeight &gate_up,
                                                      void *expert_scale, void *tile_map,
                                                      void *tile_count_buf, void *sorted_act,
                                                      uint32_t max_tiles, uint32_t d_model,
                                                      uint32_t d_ff_exp, uint32_t exp_start,
                                                      float beta, float linear_beta) const
{
	if (!lc.launch_kernel)
		return -EINVAL;
	const auto *e = impl_->lookup(gate_up.format);
	if (!e || !e->ops.launch_moe_grouped_gate_up_situ)
		return -ENOTSUP;
	return e->ops.launch_moe_grouped_gate_up_situ(
		e->state, lc, sorted_x, gate_up, expert_scale, tile_map, tile_count_buf, sorted_act,
		max_tiles, d_model, d_ff_exp, exp_start, beta, linear_beta);
}

} /* namespace cinder */
