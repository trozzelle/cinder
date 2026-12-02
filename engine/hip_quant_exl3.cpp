/*
 * Cinder: engine/hip_quant_exl3.cpp
 *
 * HIP quantization handler for WeightFormat::Exl3 (native 3-plane ExLlamaV3: [0] = I16 trellis
 * OpaqueBlob, [1] = suh InputVec, [2] = svh OutputVec / Tiled2D(128, 1) when N_pad > R).
 *
 * Every kernel owns 128 output columns per workgroup (one Hadamard block), so grids are sized by
 * N_pad / 128. Matrix products take the GEMV kernel for decode shapes (n_tokens < kWmmaMinTokens)
 * or MatmulPath::Scalar and the 64 x 128 RDNA 4 WMMA kernel otherwise; the per-token MoE kernels
 * serve decode, the token-grouped WMMA kernels serve prefill. Embedding lookups stay GgmlBlock and
 * are rejected here. Weight bundles are validated with the same exl3_validate_bundle the CPU oracle
 * and the model loader use.
 */

#include "hip_quant_exl3.h"

#include "quant_exl3.h"

#include <cerrno>
#include <cstdint>
#include <limits>

namespace cinder {
namespace {

/* Output columns per workgroup (== Hadamard block), token rows per WMMA workgroup (WMMA_BM), threads */
constexpr uint32_t kExl3Cols     = kExl3HadamardDim;
constexpr uint32_t kExl3WmmaRows = 64u;
constexpr uint32_t kExl3Threads  = 128u;

/* Everything a kernel needs to know about one validated EXL3 matrix / expert stack. */
struct Exl3Geom {
	uint32_t n_pad          = 0u; /* format_meta[1]: output dimension rounded up to 128 */
	uint32_t halves         = 0u; /* format_meta[0]: 2 * bits per weight */
	uint32_t codebook       = 0u; /* Exl3Codebook */
	uint32_t suh_dtype      = 0u; /* PlaneDtype of the input vector  */
	uint32_t svh_dtype      = 0u; /* PlaneDtype of the output vector */
	uint64_t trellis_stride = 0u; /* per-expert byte strides (experts only; suh 0 == shared) */
	uint64_t suh_stride     = 0u;
	uint64_t svh_stride     = 0u;
};

unsigned int exl3_blocks(uint32_t n)
{
	return (n + kExl3Cols - 1u) / kExl3Cols;
}

unsigned int exl3_wmma_row_tiles(uint32_t n_tokens)
{
	return (n_tokens + kExl3WmmaRows - 1u) / kExl3WmmaRows;
}

/* -------------------------------------------------------------------------- */
/* Routing                                                                    */
/* -------------------------------------------------------------------------- */

enum class Exl3Route { Gemv, Wmma, Unsupported };

/*
 * Decode-shaped batches (n_tokens < kWmmaMinTokens) and an explicit Scalar request take the GEMV
 * kernel; Mpp (Metal 4 only) is unsupported on HIP; Auto and Wmma use the RDNA 4 matrix cores.
 */
Exl3Route exl3_route_matmul(const HipQuantLaunchCtx &lc, uint32_t n_tokens)
{
	if (n_tokens < kWmmaMinTokens || lc.matmul_path == MatmulPath::Scalar)
		return Exl3Route::Gemv;
	if (lc.matmul_path == MatmulPath::Mpp)
		return Exl3Route::Unsupported;
	return Exl3Route::Wmma;
}

/* Token-grouped MoE kernels exist only on the matrix-core path. */
bool exl3_grouped_path_ok(const HipQuantLaunchCtx &lc)
{
	return lc.matmul_path == MatmulPath::Auto || lc.matmul_path == MatmulPath::Wmma;
}

/* -------------------------------------------------------------------------- */
/* Kernel table                                                               */
/* -------------------------------------------------------------------------- */

int exl3_hip_load_functions(void *state,
			    void *loader_ctx,
			    HipQuantGetFn get_fn,
			    const HipQuantDeviceOps * /*dev_ops*/)
{
	auto &st = *static_cast<Exl3HipState *>(state);
	struct Spec {
		const char *name;
		hipFunction_t Exl3HipState::*slot;
	};
	static const Spec kSpecs[] = {
		{"matmul_exl3_gemv",                     &Exl3HipState::fn_gemv},
		{"matmul_exl3_wmma",                     &Exl3HipState::fn_wmma},
		{"moe_gate_up_swiglu_exl3",              &Exl3HipState::fn_moe_gu},
		{"moe_down_weighted_reduce_exl3",        &Exl3HipState::fn_moe_down},
		{"moe_grouped_gate_up_swiglu_exl3_wmma", &Exl3HipState::fn_moe_grouped_gu_wmma},
		{"moe_grouped_down_exl3_wmma",           &Exl3HipState::fn_moe_grouped_down_wmma},
	};

	/* All six symbols or none: a partial load never leaves a half-populated table behind. */
	Exl3HipState loaded{};
	for (const auto &sp : kSpecs) {
		const int rc = get_fn(loader_ctx, sp.name, loaded.*(sp.slot));
		if (rc != 0) {
			st = Exl3HipState{};
			return rc;
		}
	}
	st = loaded;
	return 0;
}

void exl3_hip_reset(void *state, const HipQuantDeviceOps * /*dev_ops*/)
{
	*static_cast<Exl3HipState *>(state) = Exl3HipState{};
}

/* -------------------------------------------------------------------------- */
/* Weight validation (shared with the CPU oracle through exl3_validate_bundle)  */
/* -------------------------------------------------------------------------- */

/*
 * A HipWeight / HipExpertWeight is the uploaded image of a WeightBundle; rebuild the bundle (plane
 * extents are the uploaded spans) so one exl3_validate_bundle serves loader, CPU oracle and HIP.
 */
template <typename W>
WeightBundle exl3_bundle_common(const W &w)
{
	WeightBundle wb{};
	wb.format         = w.format;
	wb.ggml_type      = w.type;
	wb.n_planes       = w.n_planes;
	wb.bits           = w.bits;
	wb.group_size     = w.group_size;
	wb.format_flags   = w.format_flags;
	wb.format_meta[0] = w.format_meta[0];
	wb.format_meta[1] = w.format_meta[1];
	wb.materialized   = true;
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++) {
		WeightPlane &pl = wb.planes[p];
		pl.nbytes       = w.plane_bytes[p];
		pl.row_bytes    = w.row_bytes[p];
		pl.dtype        = w.plane_dtypes[p];
		pl.layout       = w.plane_layouts[p];
		pl.tile_r       = w.tile_r[p];
		pl.tile_k       = w.tile_k[p];
	}
	return wb;
}

WeightBundle exl3_bundle_of_matrix(const HipWeight &w)
{
	WeightBundle wb = exl3_bundle_common(w);
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++)
		wb.planes[p].tile_row_phase = w.tile_row_phase[p];
	return wb;
}

WeightBundle exl3_bundle_of_experts(const HipExpertWeight &w)
{
	WeightBundle wb = exl3_bundle_common(w);
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++)
		wb.planes[p].expert_stride = w.expert_stride[p];
	return wb;
}

/* Fill the kernel geometry of an already validated bundle. */
int exl3_fill_geom(const WeightBundle &wb, Exl3Geom &g)
{
	if (wb.format_meta[1] > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;
	g.n_pad     = static_cast<uint32_t>(wb.format_meta[1]);
	g.halves    = static_cast<uint32_t>(wb.format_meta[0]);
	g.codebook  = wb.format_flags & kExl3CodebookMask;
	g.suh_dtype = static_cast<uint32_t>(wb.planes[1].dtype);
	g.svh_dtype = static_cast<uint32_t>(wb.planes[2].dtype);
	return 0;
}

int exl3_check_matrix(const HipWeight &w, Exl3Geom &g)
{
	if (!w.valid() || w.K == 0u || w.R == 0u)
		return -EINVAL;
	const WeightBundle wb = exl3_bundle_of_matrix(w);
	const int          rc = exl3_validate_bundle(wb, w.K, w.R, false);
	if (rc != 0)
		return rc;
	return exl3_fill_geom(wb, g);
}

/* An expert stack of K inputs and R outputs per expert, with its per-expert plane strides. */
int exl3_check_expert(const HipExpertWeight &w, uint32_t K, uint32_t R, Exl3Geom &g)
{
	if (!w.valid() || K == 0u || R == 0u || w.K != K || w.R != R)
		return -EINVAL;
	const WeightBundle wb = exl3_bundle_of_experts(w);
	const int          rc = exl3_validate_bundle(wb, K, R, true);
	if (rc != 0)
		return rc;
	const int frc = exl3_fill_geom(wb, g);
	if (frc != 0)
		return frc;
	g.trellis_stride = w.expert_stride[0];
	g.suh_stride     = w.expert_stride[1];
	g.svh_stride     = w.expert_stride[2];
	return 0;
}

/* The routed-expert window [exp_start, exp_end) must lie inside the uploaded experts. */
bool exl3_local_range_ok(const HipExpertWeight &w, uint32_t exp_start, uint32_t exp_end)
{
	return exp_start <= exp_end && (exp_end - exp_start) <= w.n_local;
}

/*
 * Rows of the gate / up tensor a gate + up launch needs. A fused tensor stacks gate (rows
 * [0, d_ff_exp)) and up (rows [d_ff_exp, 2 * d_ff_exp)); the up half must begin on a Hadamard block
 * boundary because H_N never mixes rows of different 128-row blocks.
 */
int exl3_gate_up_rows(bool fused_gate_up, uint32_t d_ff_exp, uint32_t &rows)
{
	rows = d_ff_exp;
	if (!fused_gate_up)
		return 0;
	if ((d_ff_exp % kExl3Cols) != 0u || d_ff_exp > std::numeric_limits<uint32_t>::max() / 2u)
		return -EINVAL;
	rows = 2u * d_ff_exp;
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Launchers                                                                  */
/* -------------------------------------------------------------------------- */

/* Embedding tables stay GgmlBlock (F32 / F16 / BF16): an EXL3 embedding lookup does not exist. */
int exl3_hip_launch_embed(const void *,
			  const HipQuantLaunchCtx &,
			  const HipWeight &,
			  void *,
			  void *,
			  uint32_t,
			  uint32_t,
			  int32_t)
{
	return -ENOTSUP;
}

int exl3_hip_launch_matmul(const void *state,
			   const HipQuantLaunchCtx &lc,
			   void *x,
			   uint32_t n_tokens,
			   const HipWeight &w,
			   void *bias,
			   void *y)
{
	if (n_tokens == 0u || w.R == 0u || w.K == 0u)
		return 0;
	if (!x || !y)
		return -EINVAL;
	const auto &st = *static_cast<const Exl3HipState *>(state);

	Exl3Geom g;
	const int rc = exl3_check_matrix(w, g);
	if (rc != 0)
		return rc;

	const Exl3Route route = exl3_route_matmul(lc, n_tokens);
	if (route == Exl3Route::Unsupported)
		return -ENOTSUP;
	const bool    use_wmma = (route == Exl3Route::Wmma);
	hipFunction_t fn       = use_wmma ? st.fn_wmma : st.fn_gemv;
	if (!fn)
		return -EINVAL;

	void    *trellis  = w.bufs[0];
	void    *suh      = w.bufs[1];
	void    *svh      = w.bufs[2];
	void    *bias_p   = bias ? bias : lc.dummy_buf;
	uint32_t K        = w.K;
	uint32_t R        = w.R;
	uint32_t has_bias = bias ? 1u : 0u;

	void *params[] = {
		&x, &trellis, &suh, &svh, &bias_p, &y,
		&n_tokens, &K, &R, &g.n_pad, &g.halves, &g.codebook, &g.suh_dtype, &g.svh_dtype, &has_bias
	};
	const unsigned int gx = g.n_pad / kExl3Cols;
	const unsigned int gy = use_wmma ? exl3_wmma_row_tiles(n_tokens) : n_tokens;
	return lc.launch_kernel(lc.ctx, fn, gx, gy, 1u, kExl3Threads, 1u, 1u, 0u, params);
}

int exl3_hip_launch_moe_gate_up(const void *state,
				const HipQuantLaunchCtx &lc,
				void *x,
				const HipExpertWeight &gate,
				const HipExpertWeight &up,
				bool fused_gate_up,
				void *expert_ids,
				void *moe_act,
				uint32_t n_tokens,
				uint32_t d_model,
				uint32_t d_ff_exp,
				uint32_t top_k,
				uint32_t exp_start,
				uint32_t exp_end)
{
	if (n_tokens == 0u || top_k == 0u || d_ff_exp == 0u)
		return 0;
	if (!x || !expert_ids || !moe_act)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;

	uint32_t req_rows = 0u;
	if (exl3_gate_up_rows(fused_gate_up, d_ff_exp, req_rows) != 0)
		return -EINVAL;
	const auto &st = *static_cast<const Exl3HipState *>(state);
	if (!st.fn_moe_gu)
		return -EINVAL;

	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	Exl3Geom               gg;
	Exl3Geom               ug;
	int rc = exl3_check_expert(gate, d_model, req_rows, gg);
	if (rc == 0)
		rc = exl3_check_expert(u_ref, d_model, req_rows, ug);
	if (rc != 0)
		return rc;
	if (!exl3_local_range_ok(gate, exp_start, exp_end) || !exl3_local_range_ok(u_ref, exp_start, exp_end))
		return -EINVAL;

	void    *g_trellis = gate.bufs[0];
	void    *g_suh     = gate.bufs[1];
	void    *g_svh     = gate.bufs[2];
	void    *u_trellis = u_ref.bufs[0];
	void    *u_suh     = u_ref.bufs[1];
	void    *u_svh     = u_ref.bufs[2];
	uint32_t fused_u32 = fused_gate_up ? 1u : 0u;

	void *params[] = {
		&x, &g_trellis, &g_suh, &g_svh, &u_trellis, &u_suh, &u_svh, &expert_ids, &moe_act,
		&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end, &fused_u32,
		&gg.n_pad, &gg.halves, &gg.codebook, &gg.suh_dtype, &gg.svh_dtype,
		&ug.n_pad, &ug.halves, &ug.codebook, &ug.suh_dtype, &ug.svh_dtype,
		&gg.trellis_stride, &gg.suh_stride, &gg.svh_stride,
		&ug.trellis_stride, &ug.suh_stride, &ug.svh_stride
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_gu, exl3_blocks(d_ff_exp), n_tokens * top_k, 1u,
				kExl3Threads, 1u, 1u, 0u, params);
}

int exl3_hip_launch_moe_down(const void *state,
			     const HipQuantLaunchCtx &lc,
			     void *moe_act,
			     const HipExpertWeight &down,
			     void *expert_ids,
			     void *expert_weights,
			     void *out,
			     uint32_t n_tokens,
			     uint32_t d_model,
			     uint32_t d_ff_exp,
			     uint32_t top_k,
			     uint32_t exp_start,
			     uint32_t exp_end)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if (!moe_act || !expert_ids || !expert_weights || !out)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;
	const auto &st = *static_cast<const Exl3HipState *>(state);
	if (!st.fn_moe_down)
		return -EINVAL;

	Exl3Geom  g;
	const int rc = exl3_check_expert(down, d_ff_exp, d_model, g);
	if (rc != 0)
		return rc;
	if (!exl3_local_range_ok(down, exp_start, exp_end))
		return -EINVAL;

	void *d_trellis = down.bufs[0];
	void *d_suh     = down.bufs[1];
	void *d_svh     = down.bufs[2];

	void *params[] = {
		&moe_act, &d_trellis, &d_suh, &d_svh, &expert_ids, &expert_weights, &out,
		&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end,
		&g.n_pad, &g.halves, &g.codebook, &g.suh_dtype, &g.svh_dtype,
		&g.trellis_stride, &g.suh_stride, &g.svh_stride
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_down, exl3_blocks(d_model), n_tokens, 1u,
				kExl3Threads, 1u, 1u, 0u, params);
}

int exl3_hip_launch_moe_grouped_gate_up(const void *state,
					const HipQuantLaunchCtx &lc,
					void *sorted_x,
					const HipExpertWeight &gate,
					const HipExpertWeight &up,
					bool fused_gate_up,
					void *tile_map,
					void *tile_count_buf,
					void *sorted_act,
					uint32_t max_tiles,
					uint32_t d_model,
					uint32_t d_ff_exp)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_x || !tile_map || !tile_count_buf || !sorted_act)
		return -EINVAL;
	if (!exl3_grouped_path_ok(lc))
		return -ENOTSUP;

	uint32_t req_rows = 0u;
	if (exl3_gate_up_rows(fused_gate_up, d_ff_exp, req_rows) != 0)
		return -EINVAL;
	const auto &st = *static_cast<const Exl3HipState *>(state);
	if (!st.fn_moe_grouped_gu_wmma)
		return -EINVAL;

	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	Exl3Geom               gg;
	Exl3Geom               ug;
	int rc = exl3_check_expert(gate, d_model, req_rows, gg);
	if (rc == 0)
		rc = exl3_check_expert(u_ref, d_model, req_rows, ug);
	if (rc != 0)
		return rc;

	void    *g_trellis = gate.bufs[0];
	void    *g_suh     = gate.bufs[1];
	void    *g_svh     = gate.bufs[2];
	void    *u_trellis = u_ref.bufs[0];
	void    *u_suh     = u_ref.bufs[1];
	void    *u_svh     = u_ref.bufs[2];
	uint32_t fused_u32 = fused_gate_up ? 1u : 0u;

	void *params[] = {
		&sorted_x, &g_trellis, &g_suh, &g_svh, &u_trellis, &u_suh, &u_svh,
		&tile_map, &tile_count_buf, &sorted_act,
		&d_model, &d_ff_exp, &fused_u32,
		&gg.n_pad, &gg.halves, &gg.codebook, &gg.suh_dtype, &gg.svh_dtype,
		&ug.n_pad, &ug.halves, &ug.codebook, &ug.suh_dtype, &ug.svh_dtype,
		&gg.trellis_stride, &gg.suh_stride, &gg.svh_stride,
		&ug.trellis_stride, &ug.suh_stride, &ug.svh_stride
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_grouped_gu_wmma, exl3_blocks(d_ff_exp), max_tiles, 1u,
				kExl3Threads, 1u, 1u, 0u, params);
}

int exl3_hip_launch_moe_grouped_down(const void *state,
				     const HipQuantLaunchCtx &lc,
				     void *sorted_act,
				     const HipExpertWeight &down,
				     void *tile_map,
				     void *tile_count_buf,
				     void *sorted_out,
				     uint32_t max_tiles,
				     uint32_t d_ff_exp,
				     uint32_t d_model)
{
	if (max_tiles == 0u || d_model == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_act || !tile_map || !tile_count_buf || !sorted_out)
		return -EINVAL;
	if (!exl3_grouped_path_ok(lc))
		return -ENOTSUP;
	const auto &st = *static_cast<const Exl3HipState *>(state);
	if (!st.fn_moe_grouped_down_wmma)
		return -EINVAL;

	Exl3Geom  g;
	const int rc = exl3_check_expert(down, d_ff_exp, d_model, g);
	if (rc != 0)
		return rc;

	void *d_trellis = down.bufs[0];
	void *d_suh     = down.bufs[1];
	void *d_svh     = down.bufs[2];

	void *params[] = {
		&sorted_act, &d_trellis, &d_suh, &d_svh, &tile_map, &tile_count_buf, &sorted_out,
		&d_ff_exp, &d_model,
		&g.n_pad, &g.halves, &g.codebook, &g.suh_dtype, &g.svh_dtype,
		&g.trellis_stride, &g.suh_stride, &g.svh_stride
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_grouped_down_wmma, exl3_blocks(d_model), max_tiles, 1u,
				kExl3Threads, 1u, 1u, 0u, params);
}

/*
 * Per-layer grouped-MoE gate: both grouped kernels are loaded and gate / up / down are valid EXL3
 * expert stacks with matching shapes (gate / up: K = d_model, R = d_ff_exp, or 2 * d_ff_exp fused
 * on a 128-row boundary; down: K = d_ff_exp, R = d_model). Mirrors exl3_hip_launch_moe_grouped_*.
 */
bool exl3_hip_supports_grouped_moe_layer(const void *state,
					 const HipExpertWeight &gate,
					 const HipExpertWeight &up,
					 bool fused_gate_up,
					 const HipExpertWeight &down)
{
	const auto &st = *static_cast<const Exl3HipState *>(state);
	if (!st.fn_moe_grouped_gu_wmma || !st.fn_moe_grouped_down_wmma)
		return false;
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!gate.valid() || !u_ref.valid() || !down.valid() || u_ref.K != gate.K || u_ref.R != gate.R)
		return false;

	uint32_t d_ff = gate.R;
	if (fused_gate_up) {
		if ((gate.R % 2u) != 0u)
			return false;
		d_ff = gate.R / 2u;
		if ((d_ff % kExl3Cols) != 0u)
			return false;
	}
	if (down.K != d_ff || down.R != gate.K)
		return false;

	Exl3Geom g;
	return exl3_check_expert(gate, gate.K, gate.R, g) == 0 &&
	       exl3_check_expert(u_ref, u_ref.K, u_ref.R, g) == 0 &&
	       exl3_check_expert(down, down.K, down.R, g) == 0;
}

const HipQuantOps kExl3HipOps = {
	WeightFormat::Exl3,
	"exl3",
	&exl3_hip_load_functions,
	&exl3_hip_reset,
	&exl3_validate_bundle,
	&exl3_hip_launch_embed,
	&exl3_hip_launch_matmul,
	&exl3_hip_launch_moe_gate_up,
	&exl3_hip_launch_moe_down,
	&exl3_hip_launch_moe_grouped_gate_up,
	&exl3_hip_launch_moe_grouped_down,
	&exl3_hip_supports_grouped_moe_layer,
};

} /* namespace */

const HipQuantOps &exl3_hip_ops()
{
	return kExl3HipOps;
}

} /* namespace cinder */
