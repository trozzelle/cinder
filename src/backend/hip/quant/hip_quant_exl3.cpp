/*
 * Cinder: engine/hip_quant_exl3.cpp
 *
 * HIP quantization handler for WeightFormat::Exl3 (native 3-plane ExLlamaV3: [0] = I16 trellis
 * OpaqueBlob, [1] = suh InputVec, [2] = svh OutputVec / Tiled2D(128, 1) when N_pad > R).
 *
 * Every kernel owns 128 output columns per workgroup (one Hadamard block), so grids are sized by
 * N_pad / 128. Decode shapes route to coalesced wave32 dq8 GEMV (with deterministic 2-pass Split-K
 * when bounded device scratch is available and the base grid under-fills R9700's 64 CUs), and MoE
 * decode down routes to top_k-parallel + Split-K partial/reduce passes when scratch fits (falling
 * back cleanly to single-pass when scratch is absent or exceeded). Hot production (halves, codebook)
 * combinations dispatch to compile-time specialized kernels; all 27 valid combinations are supported.
 *
 * Matrix-core prefill stages activations as FP16 (exact). With HipQuantLaunchCtx::fast_prefill_min_tokens, forwards of at
 * least that many rows use the lossy per-32 INT8-activation `_a8` kernels (generic geometry only).
 */

#include "backend/hip/quant/hip_quant_exl3.h"

#include "quant/quant_exl3.h"

#include <cerrno>
#include <cstdint>
#include <limits>
#include <vector>

namespace cinder {
namespace {

/* Output columns per workgroup (== Hadamard block), token rows per WMMA workgroup (WMMA_BM), threads */
constexpr uint32_t kExl3Cols          = kExl3HadamardDim;
constexpr uint32_t kExl3WmmaRows      = 64u;
constexpr uint32_t kExl3Threads       = 128u;
constexpr uint32_t kExl3ReduceThreads = 32u;

/* Target >= 256 workgroups (4 WGs/CU across R9700's 64 CUs) for Split-K decode concurrency. */
constexpr uint32_t kExl3TargetWgs      = 256u;
constexpr uint32_t kExl3MaxSplitK      = 16u;
constexpr size_t   kExl3HipScratchBytes = 4u * 1024u * 1024u; /* 4 MiB = 1,048,576 FP32 partials */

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

/* Map hot production (halves, codebook) pairs to Exl3HipState::spec[] index, or -1 for generic. */
int exl3_hot_combo_index(uint32_t halves, uint32_t codebook)
{
	if (halves == 8u && codebook == static_cast<uint32_t>(Exl3Codebook::Mcg))
		return 0;
	if (halves == 6u && codebook == static_cast<uint32_t>(Exl3Codebook::Mcg))
		return 1;
	if (halves == 5u && codebook == static_cast<uint32_t>(Exl3Codebook::Mul1))
		return 2;
	if (halves == 4u && codebook == static_cast<uint32_t>(Exl3Codebook::Mcg))
		return 3;
	if (halves == 12u && codebook == static_cast<uint32_t>(Exl3Codebook::Mcg))
		return 4;
	return -1;
}

/* Safe byte-size check for a single split slice: n_rows * n_pad * sizeof(float). Returns 0 on overflow. */
uint64_t exl3_per_split_bytes(uint32_t n_rows, uint32_t n_pad)
{
	const uint64_t elems = static_cast<uint64_t>(n_rows) * static_cast<uint64_t>(n_pad);
	if (elems == 0u || elems > std::numeric_limits<uint64_t>::max() / sizeof(float))
		return 0u;
	return elems * sizeof(float);
}

/*
 * Choose deterministic Split-K factor for decode GEMV / MoE down partials.
 * Returns 1 when scratch is unavailable, too small for >= 2 splits, or base grid already fills R9700.
 */
uint32_t exl3_pick_split_k(uint32_t n_blocks,
			   uint32_t n_rows,
			   uint32_t K,
			   uint32_t n_pad,
			   size_t   scratch_bytes)
{
	if (scratch_bytes == 0u || K < 2u * kExl3Cols || n_blocks == 0u || n_rows == 0u)
		return 1u;
	const uint32_t k_chunks  = K / kExl3Cols;
	const uint64_t per_split = exl3_per_split_bytes(n_rows, n_pad);
	if (per_split == 0u || per_split > static_cast<uint64_t>(scratch_bytes))
		return 1u;
	const uint64_t max_sk = static_cast<uint64_t>(scratch_bytes) / per_split;
	if (max_sk < 2u)
		return 1u;

	const uint64_t base_wgs = static_cast<uint64_t>(n_blocks) * static_cast<uint64_t>(n_rows);
	if (base_wgs >= kExl3TargetWgs)
		return 1u;

	uint32_t sk = static_cast<uint32_t>((kExl3TargetWgs + base_wgs - 1u) / base_wgs);
	if (sk > kExl3MaxSplitK)
		sk = kExl3MaxSplitK;
	if (sk > k_chunks)
		sk = k_chunks;
	/* Keep at least 2 Hadamard chunks (256 K) per split when K >= 512 to amortize launch/reduce */
	if (k_chunks >= 4u && sk > k_chunks / 2u)
		sk = k_chunks / 2u;
	if (static_cast<uint64_t>(sk) > max_sk)
		sk = static_cast<uint32_t>(max_sk);
	return (sk >= 2u) ? sk : 1u;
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
/* Kernel table & scratch lifecycle                                           */
/* -------------------------------------------------------------------------- */

void exl3_hip_reset(void *state, const HipQuantDeviceOps *dev_ops)
{
	auto &st = *static_cast<Exl3HipState *>(state);
	if (st.scratch_dev && dev_ops && dev_ops->free_dev)
		dev_ops->free_dev(dev_ops->ctx, st.scratch_dev);
	st = Exl3HipState{};
}

int exl3_hip_load_functions(void *state,
			    void *loader_ctx,
			    HipQuantGetFn get_fn,
			    const HipQuantDeviceOps *dev_ops)
{
	auto &st = *static_cast<Exl3HipState *>(state);
	struct BaseSpec {
		const char *name;
		hipFunction_t Exl3HipState::*slot;
	};
	static const BaseSpec kBaseSpecs[] = {
		{"matmul_exl3_gemv",                     &Exl3HipState::fn_gemv},
		{"matmul_exl3_wmma",                     &Exl3HipState::fn_wmma},
		{"moe_gate_up_swiglu_exl3",              &Exl3HipState::fn_moe_gu},
		{"moe_down_weighted_reduce_exl3",        &Exl3HipState::fn_moe_down},
		{"moe_grouped_gate_up_swiglu_exl3_wmma", &Exl3HipState::fn_moe_grouped_gu_wmma},
		{"moe_grouped_down_exl3_wmma",           &Exl3HipState::fn_moe_grouped_down_wmma},
		{"matmul_exl3_gemv_splitk",              &Exl3HipState::fn_gemv_splitk},
		{"matmul_exl3_splitk_reduce",            &Exl3HipState::fn_splitk_reduce},
		{"moe_gate_up_exl3_partial",             &Exl3HipState::fn_moe_gu_partial},
		{"moe_gate_up_exl3_reduce_swiglu",       &Exl3HipState::fn_moe_gu_reduce},
		{"moe_down_exl3_partial",                &Exl3HipState::fn_moe_down_partial},
		{"moe_down_exl3_reduce",                 &Exl3HipState::fn_moe_down_reduce},
		{"matmul_exl3_gate_up_swiglu",           &Exl3HipState::fn_gate_up_swiglu},
		{"matmul_exl3_gate_up_splitk",           &Exl3HipState::fn_gate_up_splitk},
		{"matmul_exl3_gate_up_reduce_swiglu",    &Exl3HipState::fn_gate_up_reduce},
		{"moe_grouped_down_exl3_wmma_acc_i32",   &Exl3HipState::fn_moe_grouped_down_acc_i32},
	};
	struct HotSpec {
		const char *gemv;
		const char *gemv_splitk;
		const char *wmma;
		const char *moe_gu;
		const char *moe_gu_partial;
		const char *moe_down_partial;
		const char *gate_up_swiglu;
		const char *gate_up_splitk;
	};
	static const HotSpec kHotSpecs[kExl3HipHotCombos] = {
		{
			"matmul_exl3_gemv_h8_mcg",
			"matmul_exl3_gemv_splitk_h8_mcg",
			"matmul_exl3_wmma_h8_mcg",
			"moe_gate_up_swiglu_exl3_h8_mcg",
			"moe_gate_up_exl3_partial_h8_mcg",
			"moe_down_exl3_partial_h8_mcg",
			"matmul_exl3_gate_up_swiglu_h8_mcg",
			"matmul_exl3_gate_up_splitk_h8_mcg",
		},
		{
			"matmul_exl3_gemv_h6_mcg",
			"matmul_exl3_gemv_splitk_h6_mcg",
			"matmul_exl3_wmma_h6_mcg",
			"moe_gate_up_swiglu_exl3_h6_mcg",
			"moe_gate_up_exl3_partial_h6_mcg",
			"moe_down_exl3_partial_h6_mcg",
			"matmul_exl3_gate_up_swiglu_h6_mcg",
			"matmul_exl3_gate_up_splitk_h6_mcg",
		},
		{
			"matmul_exl3_gemv_h5_mul1",
			"matmul_exl3_gemv_splitk_h5_mul1",
			"matmul_exl3_wmma_h5_mul1",
			"moe_gate_up_swiglu_exl3_h5_mul1",
			"moe_gate_up_exl3_partial_h5_mul1",
			"moe_down_exl3_partial_h5_mul1",
			"matmul_exl3_gate_up_swiglu_h5_mul1",
			"matmul_exl3_gate_up_splitk_h5_mul1",
		},
		{
			"matmul_exl3_gemv_h4_mcg",
			"matmul_exl3_gemv_splitk_h4_mcg",
			"matmul_exl3_wmma_h4_mcg",
			"moe_gate_up_swiglu_exl3_h4_mcg",
			"moe_gate_up_exl3_partial_h4_mcg",
			"moe_down_exl3_partial_h4_mcg",
			"matmul_exl3_gate_up_swiglu_h4_mcg",
			"matmul_exl3_gate_up_splitk_h4_mcg",
		},
		{
			"matmul_exl3_gemv_h12_mcg",
			"matmul_exl3_gemv_splitk_h12_mcg",
			"matmul_exl3_wmma_h12_mcg",
			"moe_gate_up_swiglu_exl3_h12_mcg",
			"moe_gate_up_exl3_partial_h12_mcg",
			"moe_down_exl3_partial_h12_mcg",
			"matmul_exl3_gate_up_swiglu_h12_mcg",
			"matmul_exl3_gate_up_splitk_h12_mcg",
		},
	};

	/* Mandatory symbols (base + hot combos) load all or none: no half-populated table. */
	Exl3HipState loaded{};
	for (const auto &sp : kBaseSpecs) {
		const int rc = get_fn(loader_ctx, sp.name, loaded.*(sp.slot));
		if (rc != 0) {
			exl3_hip_reset(state, dev_ops);
			return rc;
		}
	}
	for (uint32_t i = 0u; i < kExl3HipHotCombos; i++) {
		const HotSpec      &hs = kHotSpecs[i];
		Exl3HipSpecKernels &sk = loaded.spec[i];
		int rc = get_fn(loader_ctx, hs.gemv, sk.fn_gemv);
		if (rc == 0)
			rc = get_fn(loader_ctx, hs.gemv_splitk, sk.fn_gemv_splitk);
		if (rc == 0)
			rc = get_fn(loader_ctx, hs.wmma, sk.fn_wmma);
		if (rc == 0)
			rc = get_fn(loader_ctx, hs.moe_gu, sk.fn_moe_gu);
		if (rc == 0)
			rc = get_fn(loader_ctx, hs.moe_gu_partial, sk.fn_moe_gu_partial);
		if (rc == 0)
			rc = get_fn(loader_ctx, hs.moe_down_partial, sk.fn_moe_down_partial);
		if (rc == 0)
			rc = get_fn(loader_ctx, hs.gate_up_swiglu, sk.fn_gate_up_swiglu);
		if (rc == 0)
			rc = get_fn(loader_ctx, hs.gate_up_splitk, sk.fn_gate_up_splitk);
		if (rc != 0) {
			exl3_hip_reset(state, dev_ops);
			return rc;
		}
	}
	/* INT8-activation group (--fast-prefill): mandatory on R9700 HIP; optional when get_optional_fn is set (CUDA). */
	static const BaseSpec kA8Specs[] = {
		{"matmul_exl3_wmma_a8",                     &Exl3HipState::fn_wmma_a8},
		{"moe_grouped_gate_up_swiglu_exl3_wmma_a8", &Exl3HipState::fn_moe_grouped_gu_wmma_a8},
		{"moe_grouped_down_exl3_wmma_a8",           &Exl3HipState::fn_moe_grouped_down_wmma_a8},
	};
	const HipQuantGetFn a8_lookup =
		(dev_ops && dev_ops->get_optional_fn) ? dev_ops->get_optional_fn : get_fn;
	void *a8_ctx = (dev_ops && dev_ops->get_optional_fn) ? dev_ops->ctx : loader_ctx;
	for (const auto &sp : kA8Specs) {
		const int rc = a8_lookup(a8_ctx, sp.name, loaded.*(sp.slot));
		if (rc != 0) {
			if (dev_ops && dev_ops->get_optional_fn && rc == -ENOTSUP) {
				loaded.*(sp.slot) = nullptr;
				continue;
			}
			exl3_hip_reset(state, dev_ops);
			return rc;
		}
	}
	/* Release any previous scratch before allocating a fresh bounded scratch buffer. */
	exl3_hip_reset(state, dev_ops);
	if (dev_ops && dev_ops->alloc_upload && dev_ops->free_dev) {
		std::vector<uint8_t> zeros(kExl3HipScratchBytes, 0u);
		void                *scratch = nullptr;
		if (dev_ops->alloc_upload(dev_ops->ctx, zeros.data(), zeros.size(), scratch) == 0 && scratch) {
			loaded.scratch_dev   = scratch;
			loaded.scratch_bytes = kExl3HipScratchBytes;
		}
	}
	st = loaded;
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Bundle reconstruction & validation                                         */
/* -------------------------------------------------------------------------- */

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

/* Extract the kernel-facing geometry of an already validated bundle. */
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

	Exl3Geom  g;
	const int rc = exl3_check_matrix(w, g);
	if (rc != 0)
		return rc;

	const Exl3Route route = exl3_route_matmul(lc, n_tokens);
	if (route == Exl3Route::Unsupported)
		return -ENOTSUP;

	const int          hot      = exl3_hot_combo_index(g.halves, g.codebook);
	const unsigned int gx       = g.n_pad / kExl3Cols;
	void              *trellis  = w.bufs[0];
	void              *suh      = w.bufs[1];
	void              *svh      = w.bufs[2];
	void              *bias_p   = bias ? bias : lc.dummy_buf;
	uint32_t           K        = w.K;
	uint32_t           R        = w.R;
	uint32_t           has_bias = bias ? 1u : 0u;

	if (route == Exl3Route::Gemv && st.scratch_dev && st.fn_gemv_splitk && st.fn_splitk_reduce) {
		uint32_t split_k = exl3_pick_split_k(gx, n_tokens, K, g.n_pad, st.scratch_bytes);
		if (split_k >= 2u) {
			hipFunction_t fn_sk = (hot >= 0 && st.spec[hot].fn_gemv_splitk)
						      ? st.spec[hot].fn_gemv_splitk
						      : st.fn_gemv_splitk;
			void *partial = st.scratch_dev;
			void *p1[]    = {
				&x, &trellis, &suh, &partial,
				&n_tokens, &K, &g.n_pad, &g.halves, &g.codebook, &g.suh_dtype, &split_k
			};
			const int rc1 = lc.launch_kernel(lc.ctx, fn_sk, gx, n_tokens, split_k,
							 kExl3Threads, 1u, 1u, 0u, p1);
			if (rc1 != 0)
				return rc1;

			void *p2[] = {
				&partial, &svh, &bias_p, &y,
				&n_tokens, &R, &g.n_pad, &g.svh_dtype, &has_bias, &split_k
			};
			return lc.launch_kernel(lc.ctx, st.fn_splitk_reduce, gx, n_tokens, 1u,
						kExl3ReduceThreads, 1u, 1u, 0u, p2);
		}
	}

	const bool    use_wmma = (route == Exl3Route::Wmma);
	hipFunction_t fn       = nullptr;
	if (use_wmma) {
		/* --fast-prefill takes the generic INT8 kernel when loaded (R9700 HIP; CUDA falls back to FP16 WMMA). */
		if (hip_fast_prefill_a8(lc, n_tokens) && st.fn_wmma_a8)
			fn = st.fn_wmma_a8;
		else
			fn = (hot >= 0 && st.spec[hot].fn_wmma) ? st.spec[hot].fn_wmma : st.fn_wmma;
	} else {
		fn = (hot >= 0 && st.spec[hot].fn_gemv) ? st.spec[hot].fn_gemv : st.fn_gemv;
	}
	if (!fn)
		return -EINVAL;

	void *params[] = {
		&x, &trellis, &suh, &svh, &bias_p, &y,
		&n_tokens, &K, &R, &g.n_pad, &g.halves, &g.codebook, &g.suh_dtype, &g.svh_dtype, &has_bias
	};
	const unsigned int gy = use_wmma ? exl3_wmma_row_tiles(n_tokens) : n_tokens;
	return lc.launch_kernel(lc.ctx, fn, gx, gy, 1u, kExl3Threads, 1u, 1u, 0u, params);
}

int exl3_hip_launch_gate_up_swiglu(const void *state,
				   const HipQuantLaunchCtx &lc,
				   void *x,
				   uint32_t n_tokens,
				   const HipWeight &gate,
				   const HipWeight &up,
				   void *out)
{
	if (n_tokens == 0u || gate.R == 0u || gate.K == 0u)
		return 0;
	if (!x || !out)
		return -EINVAL;
	if (gate.K != up.K || gate.R != up.R)
		return -EINVAL;
	if (exl3_route_matmul(lc, n_tokens) != Exl3Route::Gemv)
		return -ENOTSUP;

	const auto &st = *static_cast<const Exl3HipState *>(state);
	if (!st.fn_gate_up_swiglu && (!st.fn_gate_up_splitk || !st.fn_gate_up_reduce))
		return -ENOTSUP;

	Exl3Geom gg, ug;
	int      rc = exl3_check_matrix(gate, gg);
	if (rc == 0)
		rc = exl3_check_matrix(up, ug);
	if (rc != 0)
		return rc;
	if (gg.n_pad != ug.n_pad)
		return -EINVAL;

	int hot = -1;
	if (gg.halves == ug.halves && gg.codebook == ug.codebook)
		hot = exl3_hot_combo_index(gg.halves, gg.codebook);

	const unsigned int gx = gg.n_pad / kExl3Cols;
	void *g_trellis = gate.bufs[0];
	void *g_suh     = gate.bufs[1];
	void *g_svh     = gate.bufs[2];
	void *u_trellis = up.bufs[0];
	void *u_suh     = up.bufs[1];
	void *u_svh     = up.bufs[2];
	uint32_t K      = gate.K;
	uint32_t R      = gate.R;

	if (st.scratch_dev && st.fn_gate_up_splitk && st.fn_gate_up_reduce &&
	    gg.n_pad <= std::numeric_limits<uint32_t>::max() / 2u) {
		uint32_t split_k = exl3_pick_split_k(gx, n_tokens, K, 2u * gg.n_pad, st.scratch_bytes);
		if (split_k >= 2u) {
			hipFunction_t fn_sk = (hot >= 0 && st.spec[hot].fn_gate_up_splitk)
						      ? st.spec[hot].fn_gate_up_splitk
						      : st.fn_gate_up_splitk;
			void *partial = st.scratch_dev;
			void *p1[]    = {
				&x, &g_trellis, &g_suh, &u_trellis, &u_suh, &partial,
				&n_tokens, &K, &gg.n_pad,
				&gg.halves, &gg.codebook, &gg.suh_dtype,
				&ug.halves, &ug.codebook, &ug.suh_dtype, &split_k
			};
			const int rc1 = lc.launch_kernel(lc.ctx, fn_sk, gx, n_tokens, split_k,
							 kExl3Threads, 1u, 1u, 0u, p1);
			if (rc1 != 0)
				return rc1;

			void *p2[] = {
				&partial, &g_svh, &u_svh, &out,
				&n_tokens, &R, &gg.n_pad, &gg.svh_dtype, &ug.svh_dtype, &split_k
			};
			return lc.launch_kernel(lc.ctx, st.fn_gate_up_reduce, gx, n_tokens, 1u,
						kExl3ReduceThreads, 1u, 1u, 0u, p2);
		}
	}

	if (!st.fn_gate_up_swiglu)
		return -ENOTSUP;
	hipFunction_t fn = (hot >= 0 && st.spec[hot].fn_gate_up_swiglu)
				   ? st.spec[hot].fn_gate_up_swiglu
				   : st.fn_gate_up_swiglu;
	void *params[] = {
		&x, &g_trellis, &g_suh, &g_svh, &u_trellis, &u_suh, &u_svh, &out,
		&n_tokens, &K, &R, &gg.n_pad,
		&gg.halves, &gg.codebook, &gg.suh_dtype, &gg.svh_dtype,
		&ug.halves, &ug.codebook, &ug.suh_dtype, &ug.svh_dtype
	};
	return lc.launch_kernel(lc.ctx, fn, gx, n_tokens, 1u, kExl3Threads, 1u, 1u, 0u, params);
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

	int hot = -1;
	if (gg.halves == ug.halves && gg.codebook == ug.codebook)
		hot = exl3_hot_combo_index(gg.halves, gg.codebook);

	void              *g_trellis   = gate.bufs[0];
	void              *g_suh       = gate.bufs[1];
	void              *g_svh       = gate.bufs[2];
	void              *u_trellis   = u_ref.bufs[0];
	void              *u_suh       = u_ref.bufs[1];
	void              *u_svh       = u_ref.bufs[2];
	uint32_t           fused_u32   = fused_gate_up ? 1u : 0u;
	const unsigned int gx          = exl3_blocks(d_ff_exp);
	const uint32_t     total_slots = n_tokens * top_k;
	const uint32_t     out_pad     = gx * kExl3Cols;

	/* Split-K two-pass MoE gate+up when bounded scratch fits and base grid under-fills the GPU. */
	if (st.scratch_dev && st.fn_moe_gu_partial && st.fn_moe_gu_reduce &&
	    out_pad <= std::numeric_limits<uint32_t>::max() / 2u) {
		uint32_t split_k = exl3_pick_split_k(gx, total_slots, d_model, 2u * out_pad, st.scratch_bytes);
		if (split_k >= 2u) {
			hipFunction_t fn_part = (hot >= 0 && st.spec[hot].fn_moe_gu_partial)
							? st.spec[hot].fn_moe_gu_partial
							: st.fn_moe_gu_partial;
			void *partial = st.scratch_dev;
			void *p1[]    = {
				&x, &g_trellis, &g_suh, &u_trellis, &u_suh, &expert_ids, &partial,
				&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end, &fused_u32,
				&gg.n_pad, &gg.halves, &gg.codebook, &gg.suh_dtype,
				&ug.n_pad, &ug.halves, &ug.codebook, &ug.suh_dtype, &split_k,
				&gg.trellis_stride, &gg.suh_stride, &ug.trellis_stride, &ug.suh_stride
			};
			const int rc1 = lc.launch_kernel(lc.ctx, fn_part, gx, total_slots, split_k,
							 kExl3Threads, 1u, 1u, 0u, p1);
			if (rc1 != 0)
				return rc1;

			void *p2[] = {
				&partial, &g_svh, &u_svh, &expert_ids, &moe_act,
				&n_tokens, &d_ff_exp, &top_k, &exp_start, &exp_end, &fused_u32,
				&gg.svh_dtype, &ug.svh_dtype, &split_k,
				&gg.svh_stride, &ug.svh_stride
			};
			return lc.launch_kernel(lc.ctx, st.fn_moe_gu_reduce, gx, total_slots, 1u,
						kExl3ReduceThreads, 1u, 1u, 0u, p2);
		}
	}

	hipFunction_t fn = (hot >= 0 && st.spec[hot].fn_moe_gu) ? st.spec[hot].fn_moe_gu : st.fn_moe_gu;
	void *params[] = {
		&x, &g_trellis, &g_suh, &g_svh, &u_trellis, &u_suh, &u_svh, &expert_ids, &moe_act,
		&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end, &fused_u32,
		&gg.n_pad, &gg.halves, &gg.codebook, &gg.suh_dtype, &gg.svh_dtype,
		&ug.n_pad, &ug.halves, &ug.codebook, &ug.suh_dtype, &ug.svh_dtype,
		&gg.trellis_stride, &gg.suh_stride, &gg.svh_stride,
		&ug.trellis_stride, &ug.suh_stride, &ug.svh_stride
	};
	return lc.launch_kernel(lc.ctx, fn, gx, total_slots, 1u,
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

	void              *d_trellis = down.bufs[0];
	void              *d_suh     = down.bufs[1];
	void              *d_svh     = down.bufs[2];
	const unsigned int gx        = exl3_blocks(d_model);

	/* top_k-parallel + Split-K two-pass MoE down whenever top_k >= 2 and bounded scratch fits. */
	if (top_k >= 2u && st.scratch_dev && st.fn_moe_down_partial && st.fn_moe_down_reduce) {
		const uint32_t total_slots = n_tokens * top_k;
		const uint64_t per_split   = exl3_per_split_bytes(total_slots, g.n_pad);
		if (per_split != 0u && per_split <= static_cast<uint64_t>(st.scratch_bytes)) {
			uint32_t split_k = exl3_pick_split_k(gx, total_slots, d_ff_exp, g.n_pad, st.scratch_bytes);
			const int     hot = exl3_hot_combo_index(g.halves, g.codebook);
			hipFunction_t fn_part = (hot >= 0 && st.spec[hot].fn_moe_down_partial)
							? st.spec[hot].fn_moe_down_partial
							: st.fn_moe_down_partial;
			void *partial = st.scratch_dev;
			void *p1[]    = {
				&moe_act, &d_trellis, &d_suh, &expert_ids, &partial,
				&n_tokens, &d_ff_exp, &top_k, &exp_start, &exp_end,
				&g.n_pad, &g.halves, &g.codebook, &g.suh_dtype, &split_k,
				&g.trellis_stride, &g.suh_stride
			};
			const int rc1 = lc.launch_kernel(lc.ctx, fn_part, gx, total_slots, split_k,
							 kExl3Threads, 1u, 1u, 0u, p1);
			if (rc1 != 0)
				return rc1;

			void *p2[] = {
				&partial, &d_svh, &expert_ids, &expert_weights, &out,
				&n_tokens, &d_model, &top_k, &exp_start, &exp_end,
				&g.n_pad, &g.svh_dtype, &split_k, &g.svh_stride
			};
			return lc.launch_kernel(lc.ctx, st.fn_moe_down_reduce, gx, n_tokens, 1u,
						kExl3ReduceThreads, 1u, 1u, 0u, p2);
		}
	}

	void *params[] = {
		&moe_act, &d_trellis, &d_suh, &d_svh, &expert_ids, &expert_weights, &out,
		&n_tokens, &d_model, &d_ff_exp, &top_k, &exp_start, &exp_end,
		&g.n_pad, &g.halves, &g.codebook, &g.suh_dtype, &g.svh_dtype,
		&g.trellis_stride, &g.suh_stride, &g.svh_stride
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_down, gx, n_tokens, 1u,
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
					uint32_t d_ff_exp,
					uint32_t /*max_sorted_rows*/)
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
	const bool a8 = hip_fast_prefill_a8(lc, lc.forward_tokens) && st.fn_moe_grouped_gu_wmma_a8;
	return lc.launch_kernel(lc.ctx,
				a8 ? st.fn_moe_grouped_gu_wmma_a8 : st.fn_moe_grouped_gu_wmma,
				exl3_blocks(d_ff_exp), max_tiles, 1u,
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
				     uint32_t d_model,
				     uint32_t /*max_sorted_rows*/)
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

	const bool            a8 = hip_fast_prefill_a8(lc, lc.forward_tokens) && st.fn_moe_grouped_down_wmma_a8;
	const HipMoeL3AccCtx *l3 = lc.moe_l3_acc;
	if (l3 && l3->is_device_local_vram && l3->acc_i32 && l3->ovf_log && l3->ovf_count &&
	    l3->sorted_tok_idx && l3->sorted_weights && l3->top_k > 0u && st.fn_moe_grouped_down_acc_i32) {
		void    *sorted_tok_idx = l3->sorted_tok_idx;
		void    *sorted_weights = l3->sorted_weights;
		void    *acc_vram       = l3->acc_i32;
		void    *ovf_log        = l3->ovf_log;
		void    *ovf_count      = l3->ovf_count;
		uint32_t top_k          = l3->top_k;
		void *l3_params[] = {
			&sorted_act, &d_trellis, &d_suh, &d_svh, &tile_map, &tile_count_buf,
			&sorted_tok_idx, &sorted_weights, &acc_vram, &ovf_log, &ovf_count,
			&d_ff_exp, &d_model, &top_k,
			&g.n_pad, &g.halves, &g.codebook, &g.suh_dtype, &g.svh_dtype,
			&g.trellis_stride, &g.suh_stride, &g.svh_stride
		};
		const int lrc = lc.launch_kernel(lc.ctx,
						 st.fn_moe_grouped_down_acc_i32,
						 exl3_blocks(d_model),
						 max_tiles, 1u, kExl3Threads, 1u, 1u, 0u, l3_params);
		if (lrc == 0 && lc.moe_l3_acc_consumed)
			*lc.moe_l3_acc_consumed = true;
		return lrc;
	}

	void *params[] = {
		&sorted_act, &d_trellis, &d_suh, &d_svh, &tile_map, &tile_count_buf, &sorted_out,
		&d_ff_exp, &d_model,
		&g.n_pad, &g.halves, &g.codebook, &g.suh_dtype, &g.svh_dtype,
		&g.trellis_stride, &g.suh_stride, &g.svh_stride
	};
	return lc.launch_kernel(lc.ctx, a8 ? st.fn_moe_grouped_down_wmma_a8 : st.fn_moe_grouped_down_wmma,
				exl3_blocks(d_model), max_tiles, 1u,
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
					 const HipExpertWeight &down,
					 uint32_t /*max_sorted_rows*/)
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
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	nullptr,
	&exl3_hip_launch_gate_up_swiglu,
};

} /* namespace */

const HipQuantOps &exl3_hip_ops()
{
	return kExl3HipOps;
}

} /* namespace cinder */
