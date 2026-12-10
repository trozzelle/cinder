/*
 * Cinder: engine/hip_quant_fitq.cpp
 *
 * HIP quantization handler for WeightFormat::Fitq (native zero-copy 2-4 plane
 * FITQ v1.0: packed t2..t6 16x16 tiles, plain8, int8row, packedrow, uniform and
 * mixed-expert MoE).
 *
 * Decode shapes (n_tokens < kWmmaMinTokens) and MatmulPath::Scalar route to
 * Wave32 GEMV (`matmul_fitq_gemv` + `fitq_rotate_out` epilogue when rot_out > 1);
 * Auto and Wmma for n_tokens >= kWmmaMinTokens route to RDNA 4
 * `v_wmma_f32_16x16x16_f16` (`matmul_fitq_wmma` + `fitq_rotate_out` epilogue
 * when rot_out > 1). MatmulPath::Mpp for matrix-core batches returns -ENOTSUP.
 * Embeddings support Int8Row and PackedRow (-ENOTSUP for Packed and Plain8).
 * MoE decode routes through split high-occupancy GEMV + L2-resident epilogues
 * (`fitq_rotate_in_moe` + `moe_gate_up_gemv_fitq`/`moe_gate_up_swiglu_fitq` and
 * `moe_down_gemv_fitq`/`moe_down_weighted_reduce_fitq`), while MoE prefill
 * supports token-grouped WMMA (`fitq_rotate_in_grouped` +
 * `moe_grouped_gate_up_fitq_wmma`/`moe_grouped_gate_up_swiglu_epilogue_fitq`
 * and `moe_grouped_down_fitq_wmma`/`fitq_rotate_out_grouped`), falling back
 * with -ENOTSUP to the seam-aware per-token path when fused R % 128 != 0 or
 * when the bounded scratch cap is exceeded.
 */

#include "hip_quant_fitq.h"

#include "quant_fitq.h"
#include "quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>

namespace cinder {
namespace {

constexpr uint32_t kFitqWmmaTile        = 64u;
constexpr uint32_t kFitqThreads         = 128u;
constexpr uint32_t kFitqRotThreads      = 256u;
/* Fixed pointer-invariant scratch buffer allocated once in load_functions() (16 MiB = 4M FP32).
 * Keeping a single immutable device allocation guarantees HIP Graph capture and replay never
 * invoke hipMalloc/hipFree or observe stale pointers; large batches chunk across it cleanly,
 * and 128-token grouped MoE prefill (1024 sorted rows) fits in a single pass. */
constexpr size_t   kFitqHipScratchBytes = 16u * 1024u * 1024u;

enum class FitqRoute { Gemv, Wmma, Unsupported };

FitqRoute fitq_route_matmul(const HipQuantLaunchCtx &lc, uint32_t n_tokens)
{
	if (n_tokens < kWmmaMinTokens || lc.matmul_path == MatmulPath::Scalar)
		return FitqRoute::Gemv;
	if (lc.matmul_path == MatmulPath::Mpp)
		return FitqRoute::Unsupported;
	return FitqRoute::Wmma;
}

unsigned int fitq_wmma_tiles(uint32_t n)
{
	return (n + kFitqWmmaTile - 1u) / kFitqWmmaTile;
}

/* -------------------------------------------------------------------------- */
/* Kernel table & fixed pointer-invariant bounded scratch lifecycle           */
/* -------------------------------------------------------------------------- */

void fitq_hip_reset(void *state, const HipQuantDeviceOps *dev_ops)
{
	auto &st = *static_cast<FitqHipState *>(state);
	if (st.scratch_dev) {
		/* Prefer the allocator that created scratch_dev before falling back to caller dev_ops. */
		const HipQuantDeviceOps *ops =
			(st.has_dev_ops && st.dev_ops.free_dev) ? &st.dev_ops : dev_ops;
		if (ops && ops->free_dev)
			ops->free_dev(ops->ctx, st.scratch_dev);
		st.scratch_dev = nullptr;
	}
	st = FitqHipState{};
}

int fitq_hip_load_functions(void *state,
			    void *loader_ctx,
			    HipQuantGetFn get_fn,
			    const HipQuantDeviceOps *dev_ops)
{
	struct Spec {
		const char *name;
		hipFunction_t FitqHipState::*slot;
	};
	static const Spec kSpecs[] = {
		{"fitq_rotate_in",                &FitqHipState::fn_rotate_in},
		{"fitq_rotate_out",               &FitqHipState::fn_rotate_out},
		{"embed_lookup_fitq_int8row",     &FitqHipState::fn_embed_int8row},
		{"embed_lookup_fitq_packedrow",   &FitqHipState::fn_embed_packedrow},
		{"matmul_fitq_gemv",              &FitqHipState::fn_gemv},
		{"matmul_fitq_wmma",              &FitqHipState::fn_wmma},
		{"fitq_rotate_in_moe",            &FitqHipState::fn_rotate_in_moe},
		{"moe_gate_up_gemv_fitq",         &FitqHipState::fn_moe_gu_gemv},
		{"moe_gate_up_swiglu_fitq",       &FitqHipState::fn_moe_gu},
		{"moe_down_gemv_fitq",                        &FitqHipState::fn_moe_down_gemv},
		{"moe_down_weighted_reduce_fitq",             &FitqHipState::fn_moe_down},
		{"fitq_rotate_in_grouped",                    &FitqHipState::fn_rotate_in_grouped},
		{"moe_grouped_gate_up_fitq_wmma",             &FitqHipState::fn_moe_grouped_gu_wmma},
		{"moe_grouped_gate_up_swiglu_epilogue_fitq",  &FitqHipState::fn_moe_grouped_gu_epilogue},
		{"moe_grouped_down_fitq_wmma",                &FitqHipState::fn_moe_grouped_down_wmma},
		{"fitq_rotate_out_grouped",                   &FitqHipState::fn_rotate_out_grouped},
		{"moe_grouped_down_fitq_wmma_acc_i32",        &FitqHipState::fn_moe_grouped_down_acc_i32},
	};

	/* All 17 symbols or none: partial failure never leaves a half-populated table behind. */
	FitqHipState loaded{};
	for (const auto &sp : kSpecs) {
		const int rc = get_fn(loader_ctx, sp.name, loaded.*(sp.slot));
		if (rc != 0) {
			fitq_hip_reset(state, dev_ops);
			return rc;
		}
	}

	/* Release any previous scratch before allocating a fresh fixed bounded scratch buffer. */
	fitq_hip_reset(state, dev_ops);
	if (dev_ops && dev_ops->alloc_upload && dev_ops->free_dev) {
		loaded.dev_ops     = *dev_ops;
		loaded.has_dev_ops = true;
		try {
			std::vector<uint8_t> zeros(kFitqHipScratchBytes, 0u);
			void                *scratch = nullptr;
			if (dev_ops->alloc_upload(dev_ops->ctx, zeros.data(), zeros.size(), scratch) == 0 &&
			    scratch) {
				loaded.scratch_dev   = scratch;
				loaded.scratch_bytes = kFitqHipScratchBytes;
			}
		} catch (const std::bad_alloc &) {
			/* Keep scratch absent; unrotated dense/embed launches stay usable,
			 * while rotated dense and MoE launches return -ENOMEM / -ENOTSUP. */
		}
	}
	*static_cast<FitqHipState *>(state) = loaded;
	return 0;
}

/* -------------------------------------------------------------------------- */
/* Bundle reconstruction & validation                                         */
/* -------------------------------------------------------------------------- */

struct FitqGeom {
	uint32_t K         = 0u;
	uint32_t R         = 0u;
	FitqKind kind      = FitqKind::Packed;
	FitqCode code      = FitqCode::None;
	uint32_t rot_in    = 1u;
	uint32_t rot_out   = 1u;
	uint32_t w_words   = 0u; /* W (u32 words per 256-val tile/piece) for Packed & PackedRow */
	uint32_t row_words = 0u; /* S (u32 words per row) for PackedRow */
	float    unit_f32  = 1.0f;
	bool     is_mixed  = false;
	uint32_t si_plane  = kMaxWeightPlanes;
	uint32_t so_plane  = kMaxWeightPlanes;
};

int fitq_hip_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert)
{
	return fitq_validate_bundle(wb, K, R, is_expert);
}

template <typename W>
WeightBundle fitq_bundle_common(const W &w)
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
	/* Device pointers are not host-dereferenceable; validate metadata/spans only. */
	wb.materialized   = false;
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++) {
		WeightPlane &pl = wb.planes[p];
		pl.data         = nullptr;
		pl.nbytes       = w.plane_bytes[p];
		pl.row_bytes    = w.row_bytes[p];
		pl.dtype        = w.plane_dtypes[p];
		pl.layout       = w.plane_layouts[p];
		pl.tile_r       = w.tile_r[p];
		pl.tile_k       = w.tile_k[p];
	}
	return wb;
}

WeightBundle fitq_bundle_of_matrix(const HipWeight &w)
{
	WeightBundle wb = fitq_bundle_common(w);
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++)
		wb.planes[p].tile_row_phase = w.tile_row_phase[p];
	return wb;
}

WeightBundle fitq_bundle_of_experts(const HipExpertWeight &w)
{
	WeightBundle wb = fitq_bundle_common(w);
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++)
		wb.planes[p].expert_stride = w.expert_stride[p];
	return wb;
}

template <typename W>
void fitq_fill_geom(const W &w, FitqGeom &g)
{
	g = FitqGeom{};
	g.K        = w.K;
	g.R        = w.R;
	g.is_mixed = fitq_is_mixed_expert(w.format_flags);
	g.si_plane = fitq_sign_in_plane(w.format_flags);
	g.so_plane = fitq_out_signs_plane(w.format_flags);

	if (g.is_mixed) {
		g.kind     = FitqKind::Packed;
		g.code     = FitqCode::None;
		g.rot_in   = 1u;
		g.rot_out  = 1u;
		g.w_words  = 0u;
		g.unit_f32 = 1.0f;
		return;
	}

	g.kind    = fitq_kind_from_flags(w.format_flags);
	g.code    = fitq_code_from_flags(w.format_flags);
	g.rot_in  = fitq_rot_in(w.format_flags);
	g.rot_out = fitq_rot_out(w.format_flags);
	if (g.kind == FitqKind::Packed) {
		const FitqCodeSpec *spec = fitq_code_spec(g.code);
		g.w_words  = spec ? spec->W : 0u;
		g.unit_f32 = fitq_unit_from_bits(fitq_meta0_unit_bits(w.format_meta[0]));
	} else if (g.kind == FitqKind::PackedRow) {
		const FitqCodeSpec *spec = fitq_code_spec(g.code);
		g.w_words   = spec ? spec->W : 0u;
		g.row_words = fitq_meta0_words(w.format_meta[0]);
		g.unit_f32  = fitq_unit_from_bits(fitq_meta0_unit_bits(w.format_meta[0]));
	} else {
		g.unit_f32 = 1.0f;
	}
}

int fitq_check_matrix(const HipWeight &w, FitqGeom &g)
{
	if (!w.valid() || w.K == 0u || w.R == 0u)
		return -EINVAL;
	const WeightBundle wb = fitq_bundle_of_matrix(w);
	const int          rc = fitq_validate_bundle(wb, w.K, w.R, /*is_expert=*/false);
	if (rc != 0)
		return rc;
	fitq_fill_geom(w, g);
	return 0;
}

int fitq_check_expert(const HipExpertWeight &w, uint32_t K, uint32_t R, FitqGeom &g)
{
	if (!w.valid() || K == 0u || R == 0u || w.K != K || w.R != R || w.n_local == 0u)
		return -EINVAL;
	const WeightBundle wb = fitq_bundle_of_experts(w);
	const int          rc = fitq_validate_bundle(wb, K, R, /*is_expert=*/true);
	if (rc != 0)
		return rc;
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		uint64_t stride = 0u;
		size_t   off = 0u, len = 0u;
		if (weight_plane_expert_slice_span(wb.planes[p], R, 0u, w.n_local, stride, off, len) != 0 ||
		    len == 0u || w.plane_bytes[p] < len)
			return -EINVAL;
	}
	fitq_fill_geom(w, g);
	return 0;
}

bool fitq_local_range_ok(const HipExpertWeight &w, uint32_t exp_start, uint32_t exp_end)
{
	return exp_start <= exp_end && (exp_end - exp_start) <= w.n_local;
}

uint32_t fitq_max_mixed_rot_in(uint32_t K)
{
	const uint32_t cap = std::min<uint32_t>(K, 4096u);
	uint32_t       p   = 1u;
	while ((p << 1) <= cap)
		p <<= 1;
	return p;
}

void fitq_rotate_in_launch_cfg(bool is_mixed, uint32_t rot_in, uint32_t K,
			       unsigned int &out_threads, unsigned int &out_sh_bytes)
{
	const uint32_t eff_rot = is_mixed ? fitq_max_mixed_rot_in(K) : rot_in;
	if (eff_rot <= 128u) {
		out_threads  = is_mixed ? kFitqRotThreads : 32u;
		out_sh_bytes = 0u;
	} else {
		out_threads  = is_mixed ? kFitqRotThreads : std::min<unsigned int>(kFitqRotThreads, eff_rot / 4u);
		out_sh_bytes = eff_rot * static_cast<unsigned int>(sizeof(float));
	}
}

uint32_t fitq_moe_rotate_grid_x(const FitqGeom &g, uint32_t K)
{
	/* For mixed experts, use grid_x=1 (kernel loops over chunks/blocks per WG)
	 * to avoid wasting empty WGs when experts use rot_in == K. */
	if (g.is_mixed || g.rot_in <= 1u)
		return 1u;
	return (g.rot_in <= 128u) ? ((K + 127u) / 128u) : (K / g.rot_in);
}

unsigned int fitq_gemv_16row_threads(uint32_t K, uint32_t tgs_x, uint32_t tgs_y)
{
	return (K <= 512u && static_cast<uint64_t>(tgs_x) * tgs_y >= 256u) ? 32u : kFitqThreads;
}

/* -------------------------------------------------------------------------- */
/* Launchers                                                                  */
/* -------------------------------------------------------------------------- */

int fitq_hip_launch_embed(const void *state,
			  const HipQuantLaunchCtx &lc,
			  const HipWeight &emb,
			  void *token_ids_buf,
			  void *out_ptr,
			  uint32_t n_tokens,
			  uint32_t d_model,
			  int32_t single_tok_id)
{
	if (n_tokens == 0u || d_model == 0u)
		return 0;
	if ((single_tok_id < 0 && !token_ids_buf) || !out_ptr)
		return -EINVAL;
	const auto &st = *static_cast<const FitqHipState *>(state);

	FitqGeom  g{};
	const int rc = fitq_check_matrix(emb, g);
	if (rc != 0)
		return rc;
	if (d_model != emb.K)
		return -EINVAL;
	if (g.kind != FitqKind::Int8Row && g.kind != FitqKind::PackedRow)
		return -ENOTSUP;

	void *tok_ptr = token_ids_buf ? token_ids_buf : lc.dummy_buf;
	if (!tok_ptr)
		return -EINVAL;

	void    *w_buf      = emb.bufs[0];
	void    *s_buf      = emb.bufs[1];
	uint32_t vocab_size = emb.R;
	const unsigned int gx = (d_model + 255u) / 256u;

	if (g.kind == FitqKind::Int8Row) {
		if (!st.fn_embed_int8row)
			return -EINVAL;
		uint32_t w_rb = emb.row_bytes[0];
		void *params[] = {
			&tok_ptr, &w_buf, &s_buf, &out_ptr,
			&n_tokens, &d_model, &vocab_size, &w_rb, &single_tok_id
		};
		return lc.launch_kernel(lc.ctx, st.fn_embed_int8row, gx, n_tokens, 1u,
					kFitqRotThreads, 1u, 1u, 0u, params);
	}

	if (!st.fn_embed_packedrow)
		return -EINVAL;
	uint32_t row_words = g.row_words;
	uint32_t code_u32  = static_cast<uint32_t>(g.code);
	float    unit_f32  = g.unit_f32;
	void *params[] = {
		&tok_ptr, &w_buf, &s_buf, &out_ptr,
		&n_tokens, &d_model, &vocab_size, &row_words, &code_u32, &unit_f32, &single_tok_id
	};
	return lc.launch_kernel(lc.ctx, st.fn_embed_packedrow, gx, n_tokens, 1u,
				64u, 1u, 1u, 0u, params);
}

int fitq_hip_launch_matmul(const void *state,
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
	const auto &st = *static_cast<const FitqHipState *>(state);

	FitqGeom  g{};
	const int rc = fitq_check_matrix(w, g);
	if (rc != 0)
		return rc;

	const FitqRoute route = fitq_route_matmul(lc, n_tokens);
	if (route == FitqRoute::Unsupported)
		return -ENOTSUP;

	const bool    use_wmma = (route == FitqRoute::Wmma);
	hipFunction_t fn_mm    = use_wmma ? st.fn_wmma : st.fn_gemv;
	if (!fn_mm)
		return -EINVAL;
	if (g.rot_in > 1u && !st.fn_rotate_in)
		return -EINVAL;
	if (g.rot_out > 1u && !st.fn_rotate_out)
		return -EINVAL;

	uint32_t chunk_cap = n_tokens;
	void    *scratch   = nullptr;
	if (g.rot_in > 1u) {
		const uint64_t row_bytes = static_cast<uint64_t>(g.K) * sizeof(float);
		if (!st.scratch_dev || st.scratch_bytes < row_bytes)
			return -ENOMEM;
		const uint64_t max_toks = static_cast<uint64_t>(st.scratch_bytes) / row_bytes;
		chunk_cap = static_cast<uint32_t>(std::min<uint64_t>(n_tokens, max_toks));
		if (use_wmma && chunk_cap > kFitqWmmaTile)
			chunk_cap = (chunk_cap / kFitqWmmaTile) * kFitqWmmaTile;
		scratch = st.scratch_dev;
	}

	void    *w_buf    = w.bufs[0];
	void    *s_buf    = w.bufs[1];
	void    *si_buf   = (g.si_plane < kMaxWeightPlanes) ? w.bufs[g.si_plane] : lc.dummy_buf;
	void    *so_buf   = (g.so_plane < kMaxWeightPlanes) ? w.bufs[g.so_plane] : lc.dummy_buf;
	void    *bias_p   = bias ? bias : lc.dummy_buf;
	uint32_t K        = g.K;
	uint32_t R        = g.R;
	uint32_t w_rb     = w.row_bytes[0];
	uint32_t kind_u32 = static_cast<uint32_t>(g.kind);
	uint32_t code_u32 = static_cast<uint32_t>(g.code);
	uint32_t rot_in   = g.rot_in;
	uint32_t rot_out  = g.rot_out;
	uint32_t w_words  = g.w_words;
	float    unit_f32 = g.unit_f32;
	uint32_t has_si   = (g.si_plane < kMaxWeightPlanes) ? 1u : 0u;
	uint32_t has_bias = bias ? 1u : 0u;
	uint32_t so_phase = (g.so_plane < kMaxWeightPlanes) ? w.tile_row_phase[g.so_plane] : 0u;

	for (uint32_t tok_start = 0u; tok_start < n_tokens; tok_start += chunk_cap) {
		uint32_t chunk = std::min<uint32_t>(chunk_cap, n_tokens - tok_start);
		void *x_chunk = static_cast<uint8_t *>(x) +
				static_cast<size_t>(tok_start) * static_cast<size_t>(K) * sizeof(float);
		void *y_chunk = static_cast<uint8_t *>(y) +
				static_cast<size_t>(tok_start) * static_cast<size_t>(R) * sizeof(float);

		void *x_mm = x_chunk;
		if (rot_in > 1u) {
			unsigned int rot_bx = kFitqRotThreads, rot_sh = 0u;
			fitq_rotate_in_launch_cfg(false, rot_in, K, rot_bx, rot_sh);
			const unsigned int rot_gx = (rot_in <= 128u) ? ((K + 127u) / 128u) : (K / rot_in);
			void *rp[] = {
				&x_chunk, &si_buf, &scratch, &chunk, &K, &rot_in, &has_si
			};
			const int rrc = lc.launch_kernel(lc.ctx, st.fn_rotate_in,
							 rot_gx, chunk, 1u,
							 rot_bx, 1u, 1u, rot_sh, rp);
			if (rrc != 0)
				return rrc;
			x_mm = scratch;
		}

		if (!use_wmma) {
			const bool         is_packed = (g.kind == FitqKind::Packed);
			const unsigned int gemv_gx   = is_packed ? (R / 16u) : ((R + 3u) / 4u);
			const unsigned int gemv_bx   = is_packed ? fitq_gemv_16row_threads(K, gemv_gx, chunk) : kFitqThreads;
			void *mp[] = {
				&x_mm, &w_buf, &s_buf, &so_buf, &bias_p, &y_chunk,
				&chunk, &K, &R, &w_rb, &kind_u32, &code_u32, &rot_out,
				&w_words, &unit_f32, &has_bias, &so_phase
			};
			const int mrc = lc.launch_kernel(lc.ctx, fn_mm,
							 gemv_gx, chunk, 1u,
							 gemv_bx, 1u, 1u, 0u, mp);
			if (mrc != 0)
				return mrc;
		} else {
			void *mp[] = {
				&x_mm, &w_buf, &s_buf, &bias_p, &y_chunk,
				&chunk, &K, &R, &w_rb, &kind_u32, &code_u32, &rot_out,
				&w_words, &unit_f32, &has_bias
			};
			const int mrc = lc.launch_kernel(lc.ctx, fn_mm,
							 fitq_wmma_tiles(R), fitq_wmma_tiles(chunk), 1u,
							 kFitqThreads, 1u, 1u, 0u, mp);
			if (mrc != 0)
				return mrc;
		}

		if (rot_out > 1u) {
			void *rop[] = {
				&y_chunk, &so_buf, &bias_p, &chunk, &R, &rot_out, &has_bias, &so_phase
			};
			const int orc = lc.launch_kernel(lc.ctx, st.fn_rotate_out,
							 (R + 127u) / 128u, chunk, 1u,
							 32u, 1u, 1u, 0u, rop);
			if (orc != 0)
				return orc;
		}
	}
	return 0;
}

int fitq_hip_launch_moe_gate_up(const void *state,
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
	if (!x || !expert_ids || !moe_act || d_model == 0u)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;

	uint32_t req_rows = d_ff_exp;
	if (fused_gate_up) {
		if (d_ff_exp > std::numeric_limits<uint32_t>::max() / 2u)
			return -EINVAL;
		req_rows = 2u * d_ff_exp;
	}
	const auto &st = *static_cast<const FitqHipState *>(state);
	if (!st.fn_moe_gu || !st.fn_moe_gu_gemv)
		return -EINVAL;

	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	FitqGeom               gg{}, ug{};
	int                    rc = fitq_check_expert(gate, d_model, req_rows, gg);
	if (rc == 0)
		rc = fitq_check_expert(u_ref, d_model, req_rows, ug);
	if (rc != 0)
		return rc;
	if (!fitq_local_range_ok(gate, exp_start, exp_end) ||
	    !fitq_local_range_ok(u_ref, exp_start, exp_end))
		return -EINVAL;

	const bool need_rot_in = (gg.is_mixed && gg.si_plane < kMaxWeightPlanes) ||
				 (ug.is_mixed && ug.si_plane < kMaxWeightPlanes) ||
				 gg.rot_in > 1u || ug.rot_in > 1u;
	if (need_rot_in && !st.fn_rotate_in_moe)
		return -EINVAL;

	bool share_rot = fused_gate_up;
	if (!share_rot && !gg.is_mixed && !ug.is_mixed && gg.rot_in == ug.rot_in &&
	    gg.si_plane < kMaxWeightPlanes && ug.si_plane < kMaxWeightPlanes &&
	    gate.bufs[gg.si_plane] == u_ref.bufs[ug.si_plane] &&
	    gate.expert_stride[gg.si_plane] == u_ref.expert_stride[ug.si_plane]) {
		share_rot = true;
	}

	const uint64_t halves      = need_rot_in ? (share_rot ? 1u : 2u) : 0u;
	uint64_t       per_tok_rot = 0u, per_tok_raw = 0u, per_tok_bytes = 0u;
	if (__builtin_mul_overflow(halves * static_cast<uint64_t>(top_k),
				   static_cast<uint64_t>(d_model) * sizeof(float),
				   &per_tok_rot) ||
	    __builtin_mul_overflow(2ULL * static_cast<uint64_t>(top_k),
				   static_cast<uint64_t>(d_ff_exp) * sizeof(float),
				   &per_tok_raw) ||
	    __builtin_add_overflow(per_tok_rot, per_tok_raw, &per_tok_bytes) ||
	    per_tok_bytes == 0u || !st.scratch_dev || per_tok_bytes + 256u > st.scratch_bytes)
		return -ENOMEM;

	const uint32_t chunk_cap = static_cast<uint32_t>(
		std::min<uint64_t>(n_tokens, (static_cast<uint64_t>(st.scratch_bytes) - 256u) / per_tok_bytes));
	const size_t max_rot_bytes = static_cast<size_t>(chunk_cap) * static_cast<size_t>(per_tok_rot);
	const size_t raw_off       = (max_rot_bytes + 255u) & ~size_t(255u);
	void        *scratch       = st.scratch_dev;
	void        *raw_buf       = static_cast<uint8_t *>(scratch) + raw_off;

	void    *gw          = gate.bufs[0];
	void    *gs          = gate.bufs[1];
	void    *g_si        = (gg.si_plane < kMaxWeightPlanes) ? gate.bufs[gg.si_plane] : lc.dummy_buf;
	void    *g_so        = (gg.so_plane < kMaxWeightPlanes) ? gate.bufs[gg.so_plane] : lc.dummy_buf;
	void    *uw          = u_ref.bufs[0];
	void    *us          = u_ref.bufs[1];
	void    *u_si        = (ug.si_plane < kMaxWeightPlanes) ? u_ref.bufs[ug.si_plane] : lc.dummy_buf;
	void    *u_so        = (ug.so_plane < kMaxWeightPlanes) ? u_ref.bufs[ug.so_plane] : lc.dummy_buf;
	uint64_t gw_str      = gate.expert_stride[0];
	uint64_t gs_str      = gate.expert_stride[1];
	uint64_t g_si_str    = (gg.si_plane < kMaxWeightPlanes) ? gate.expert_stride[gg.si_plane] : 0ull;
	uint64_t g_so_str    = (gg.so_plane < kMaxWeightPlanes) ? gate.expert_stride[gg.so_plane] : 0ull;
	uint64_t uw_str      = u_ref.expert_stride[0];
	uint64_t us_str      = u_ref.expert_stride[1];
	uint64_t u_si_str    = (ug.si_plane < kMaxWeightPlanes) ? u_ref.expert_stride[ug.si_plane] : 0ull;
	uint64_t u_so_str    = (ug.so_plane < kMaxWeightPlanes) ? u_ref.expert_stride[ug.so_plane] : 0ull;
	uint32_t fused_u32   = fused_gate_up ? 1u : 0u;
	uint32_t g_flags     = gate.format_flags;
	uint32_t g_rb        = gate.row_bytes[0];
	uint32_t g_w_words   = gg.w_words;
	float    g_unit      = gg.unit_f32;
	uint32_t u_flags     = u_ref.format_flags;
	uint32_t u_rb        = u_ref.row_bytes[0];
	uint32_t u_w_words   = ug.w_words;
	float    u_unit      = ug.unit_f32;
	uint32_t K           = d_model;
	uint32_t R           = d_ff_exp;
	const unsigned int gu_gemv_gx = (2u * d_ff_exp) / 16u;
	const unsigned int gu_gx      = (d_ff_exp + 127u) / 128u;
	const uint32_t     g_rot_gx   = fitq_moe_rotate_grid_x(gg, d_model);
	const uint32_t     u_rot_gx   = fitq_moe_rotate_grid_x(ug, d_model);
	uint32_t           g_is_mixed = gg.is_mixed ? 1u : 0u;
	uint32_t           u_is_mixed = ug.is_mixed ? 1u : 0u;
	uint32_t           in_per_slot = 0u;
	uint32_t           x_per_token = need_rot_in ? 0u : 1u;

	for (uint32_t tok_start = 0u; tok_start < n_tokens; tok_start += chunk_cap) {
		uint32_t chunk     = std::min<uint32_t>(chunk_cap, n_tokens - tok_start);
		uint32_t chunk_tk  = chunk * top_k;
		uint32_t g_out_off = 0u;
		uint32_t up_off    = (need_rot_in && !share_rot) ? (chunk_tk * d_model) : 0u;
		void    *x_in      = need_rot_in ? scratch : x;

		if (need_rot_in) {
			unsigned int g_rot_bx = kFitqRotThreads, g_rot_sh = 0u;
			fitq_rotate_in_launch_cfg(gg.is_mixed, gg.rot_in, d_model, g_rot_bx, g_rot_sh);
			void *grp[] = {
				&x, &gw, &g_si, &expert_ids, &scratch,
				&gw_str, &g_si_str,
				&chunk, &top_k, &K, &tok_start, &exp_start, &exp_end,
				&g_flags, &g_is_mixed, &in_per_slot, &g_out_off
			};
			const int grc = lc.launch_kernel(lc.ctx, st.fn_rotate_in_moe, g_rot_gx, chunk_tk, 1u,
							 g_rot_bx, 1u, 1u, g_rot_sh, grp);
			if (grc != 0)
				return grc;

			if (!share_rot) {
				unsigned int u_rot_bx = kFitqRotThreads, u_rot_sh = 0u;
				fitq_rotate_in_launch_cfg(ug.is_mixed, ug.rot_in, d_model, u_rot_bx, u_rot_sh);
				void *urp[] = {
					&x, &uw, &u_si, &expert_ids, &scratch,
					&uw_str, &u_si_str,
					&chunk, &top_k, &K, &tok_start, &exp_start, &exp_end,
					&u_flags, &u_is_mixed, &in_per_slot, &up_off
				};
				const int urc = lc.launch_kernel(lc.ctx, st.fn_rotate_in_moe, u_rot_gx, chunk_tk, 1u,
								 u_rot_bx, 1u, 1u, u_rot_sh, urp);
				if (urc != 0)
					return urc;
			}
		}

		void *gp[] = {
			&x_in, &gw, &gs, &uw, &us, &expert_ids, &raw_buf,
			&gw_str, &gs_str, &uw_str, &us_str,
			&chunk, &top_k, &K, &R, &tok_start, &exp_start, &exp_end, &fused_u32,
			&g_flags, &g_rb, &g_w_words, &g_unit,
			&u_flags, &u_rb, &u_w_words, &u_unit,
			&up_off, &x_per_token
		};
		const unsigned int gu_gemv_bx = fitq_gemv_16row_threads(d_model, gu_gemv_gx, chunk_tk);
		const int gemv_rc = lc.launch_kernel(lc.ctx, st.fn_moe_gu_gemv, gu_gemv_gx, chunk_tk, 1u,
						     gu_gemv_bx, 1u, 1u, 0u, gp);
		if (gemv_rc != 0)
			return gemv_rc;

		void *mp[] = {
			&raw_buf, &gw, &gs, &g_so, &uw, &us, &u_so, &expert_ids, &moe_act,
			&gw_str, &gs_str, &g_so_str, &uw_str, &us_str, &u_so_str,
			&chunk, &top_k, &K, &R, &tok_start, &exp_start, &exp_end, &fused_u32,
			&g_flags, &g_rb, &g_w_words, &g_unit,
			&u_flags, &u_rb, &u_w_words, &u_unit,
			&up_off, &x_per_token
		};
		const int mrc = lc.launch_kernel(lc.ctx, st.fn_moe_gu, gu_gx, chunk_tk, 1u,
						 32u, 1u, 1u, 0u, mp);
		if (mrc != 0)
			return mrc;
	}
	return 0;
}

int fitq_hip_launch_moe_down(const void *state,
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
	if (!moe_act || !expert_ids || !expert_weights || !out || d_ff_exp == 0u)
		return -EINVAL;
	if (static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) >
	    static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
		return -EINVAL;
	const auto &st = *static_cast<const FitqHipState *>(state);
	if (!st.fn_moe_down || !st.fn_moe_down_gemv)
		return -EINVAL;

	FitqGeom  dg{};
	const int rc = fitq_check_expert(down, d_ff_exp, d_model, dg);
	if (rc != 0)
		return rc;
	if (!fitq_local_range_ok(down, exp_start, exp_end))
		return -EINVAL;

	void    *dw        = down.bufs[0];
	void    *ds        = down.bufs[1];
	void    *d_si      = (dg.si_plane < kMaxWeightPlanes) ? down.bufs[dg.si_plane] : lc.dummy_buf;
	void    *d_so      = (dg.so_plane < kMaxWeightPlanes) ? down.bufs[dg.so_plane] : lc.dummy_buf;
	uint64_t dw_str    = down.expert_stride[0];
	uint64_t ds_str    = down.expert_stride[1];
	uint64_t d_si_str  = (dg.si_plane < kMaxWeightPlanes) ? down.expert_stride[dg.si_plane] : 0ull;
	uint64_t d_so_str  = (dg.so_plane < kMaxWeightPlanes) ? down.expert_stride[dg.so_plane] : 0ull;
	uint32_t d_flags   = down.format_flags;
	uint32_t d_rb      = down.row_bytes[0];
	uint32_t d_w_words = dg.w_words;
	float    d_unit    = dg.unit_f32;
	uint32_t K         = d_ff_exp;
	uint32_t R         = d_model;
	const unsigned int dn_gemv_gx = d_model / 16u;
	const unsigned int dn_gx      = (d_model + 127u) / 128u;

	if (top_k == 0u) {
		uint32_t tok_off       = 0u;
		uint32_t act_global_tk = 1u;
		void *mp[] = {
			&moe_act, &dw, &ds, &d_so, &expert_ids, &expert_weights, &out,
			&dw_str, &ds_str, &d_so_str,
			&n_tokens, &top_k, &K, &R, &tok_off, &exp_start, &exp_end,
			&d_flags, &d_rb, &d_w_words, &d_unit, &act_global_tk
		};
		return lc.launch_kernel(lc.ctx, st.fn_moe_down, dn_gx, n_tokens, 1u,
					32u, 1u, 1u, 0u, mp);
	}

	const bool need_rot_in = (dg.is_mixed && dg.si_plane < kMaxWeightPlanes) || dg.rot_in > 1u;
	if (need_rot_in && !st.fn_rotate_in_moe)
		return -EINVAL;

	uint64_t per_tok_rot = 0u, per_tok_raw = 0u, per_tok_bytes = 0u;
	if (need_rot_in &&
	    __builtin_mul_overflow(static_cast<uint64_t>(top_k),
				   static_cast<uint64_t>(d_ff_exp) * sizeof(float),
				   &per_tok_rot))
		return -ENOMEM;
	if (__builtin_mul_overflow(static_cast<uint64_t>(top_k),
				   static_cast<uint64_t>(d_model) * sizeof(float),
				   &per_tok_raw) ||
	    __builtin_add_overflow(per_tok_rot, per_tok_raw, &per_tok_bytes) ||
	    per_tok_bytes == 0u || !st.scratch_dev || per_tok_bytes + 256u > st.scratch_bytes)
		return -ENOMEM;

	const uint32_t chunk_cap = static_cast<uint32_t>(
		std::min<uint64_t>(n_tokens, (static_cast<uint64_t>(st.scratch_bytes) - 256u) / per_tok_bytes));
	const size_t max_rot_bytes = static_cast<size_t>(chunk_cap) * static_cast<size_t>(per_tok_rot);
	const size_t raw_off       = (max_rot_bytes + 255u) & ~size_t(255u);
	void        *scratch       = st.scratch_dev;
	void        *raw_buf       = static_cast<uint8_t *>(scratch) + raw_off;

	const uint32_t d_rot_gx      = fitq_moe_rotate_grid_x(dg, d_ff_exp);
	uint32_t       d_is_mixed    = dg.is_mixed ? 1u : 0u;
	uint32_t       in_per_slot   = 1u;
	uint32_t       out_elem_off  = 0u;
	uint32_t       act_global_tk = need_rot_in ? 0u : 1u;

	for (uint32_t tok_start = 0u; tok_start < n_tokens; tok_start += chunk_cap) {
		uint32_t chunk    = std::min<uint32_t>(chunk_cap, n_tokens - tok_start);
		uint32_t chunk_tk = chunk * top_k;
		void    *act_in   = need_rot_in ? scratch : moe_act;

		if (need_rot_in) {
			unsigned int d_rot_bx = kFitqRotThreads, d_rot_sh = 0u;
			fitq_rotate_in_launch_cfg(dg.is_mixed, dg.rot_in, d_ff_exp, d_rot_bx, d_rot_sh);
			void *rp[] = {
				&moe_act, &dw, &d_si, &expert_ids, &scratch,
				&dw_str, &d_si_str,
				&chunk, &top_k, &K, &tok_start, &exp_start, &exp_end,
				&d_flags, &d_is_mixed, &in_per_slot, &out_elem_off
			};
			const int rrc = lc.launch_kernel(lc.ctx, st.fn_rotate_in_moe, d_rot_gx, chunk_tk, 1u,
							 d_rot_bx, 1u, 1u, d_rot_sh, rp);
			if (rrc != 0)
				return rrc;
		}

		void *gp[] = {
			&act_in, &dw, &ds, &expert_ids, &raw_buf,
			&dw_str, &ds_str,
			&chunk, &top_k, &K, &R, &tok_start, &exp_start, &exp_end,
			&d_flags, &d_rb, &d_w_words, &d_unit, &act_global_tk
		};
		const unsigned int dn_gemv_bx = fitq_gemv_16row_threads(d_ff_exp, dn_gemv_gx, chunk_tk);
		const int gemv_rc = lc.launch_kernel(lc.ctx, st.fn_moe_down_gemv, dn_gemv_gx, chunk_tk, 1u,
						     dn_gemv_bx, 1u, 1u, 0u, gp);
		if (gemv_rc != 0)
			return gemv_rc;

		void *mp[] = {
			&raw_buf, &dw, &ds, &d_so, &expert_ids, &expert_weights, &out,
			&dw_str, &ds_str, &d_so_str,
			&chunk, &top_k, &K, &R, &tok_start, &exp_start, &exp_end,
			&d_flags, &d_rb, &d_w_words, &d_unit, &act_global_tk
		};
		const int mrc = lc.launch_kernel(lc.ctx, st.fn_moe_down, dn_gx, chunk, 1u,
						 32u, 1u, 1u, 0u, mp);
		if (mrc != 0)
			return mrc;
	}
	return 0;
}

/*
 * Scratch plan of one grouped gate/up launch: the rotated activation copies (two when the gate and up
 * rotations differ), then, unless SwiGLU fuses into the GEMM epilogue, the raw up projection. The launcher
 * and fitq_hip_max_grouped_moe_rows read the same plan, so the row bound handed to the scheduler is exactly
 * what the launch accepts.
 */
struct FitqGroupedGatePlan {
	bool     need_rot_in = false;
	bool     share_rot   = false;
	bool     fuse_swiglu = false;
	uint64_t rot_halves  = 0u;
};

FitqGroupedGatePlan fitq_plan_grouped_gate_up(const FitqGeom        &gg,
					      const FitqGeom        &ug,
					      bool                   fused_gate_up,
					      const HipExpertWeight &gate,
					      const HipExpertWeight &u_ref)
{
	FitqGroupedGatePlan p;
	p.need_rot_in = (gg.is_mixed && gg.si_plane < kMaxWeightPlanes) ||
			(ug.is_mixed && ug.si_plane < kMaxWeightPlanes) ||
			gg.rot_in > 1u || ug.rot_in > 1u;
	p.share_rot = fused_gate_up || !p.need_rot_in;
	if (!p.share_rot && !gg.is_mixed && !ug.is_mixed && gg.rot_in == ug.rot_in &&
	    gg.si_plane < kMaxWeightPlanes && ug.si_plane < kMaxWeightPlanes &&
	    gate.bufs[gg.si_plane] == u_ref.bufs[ug.si_plane] &&
	    gate.expert_stride[gg.si_plane] == u_ref.expert_stride[ug.si_plane]) {
		p.share_rot = true;
	}
	p.fuse_swiglu = p.share_rot && !gg.is_mixed && !ug.is_mixed &&
			gg.rot_out <= 1u && ug.rot_out <= 1u;
	p.rot_halves  = p.need_rot_in ? (p.share_rot ? 1u : 2u) : 0u;
	return p;
}

bool fitq_grouped_down_needs_rot_in(const FitqGeom &dg)
{
	return (dg.is_mixed && dg.si_plane < kMaxWeightPlanes) || dg.rot_in > 1u;
}

/*
 * Rows of rot_row_bytes + raw_row_bytes each that fit the fixed scratch (the raw region starts 256-byte
 * aligned after the rotated rows, so 255 bytes stay in reserve); UINT64_MAX when a row needs no scratch.
 */
uint64_t fitq_scratch_rows(size_t scratch_bytes, uint64_t rot_row_bytes, uint64_t raw_row_bytes)
{
	const uint64_t per_row = rot_row_bytes + raw_row_bytes;
	if (per_row == 0u)
		return std::numeric_limits<uint64_t>::max();
	return (scratch_bytes > 255u) ? (static_cast<uint64_t>(scratch_bytes) - 255u) / per_row : 0u;
}

/*
 * Largest sorted-row count (n_tokens * top_k) the grouped gate/up and down launches both serve for this
 * layer inside the fixed scratch; 0 = unbounded (nothing rotates through scratch, or the layer is not
 * served by the grouped path). A launch with more rows returns -ENOTSUP and the layer runs per token.
 */
uint32_t fitq_hip_max_grouped_moe_rows(const void            *state,
				       const HipExpertWeight &gate,
				       const HipExpertWeight &up,
				       bool                   fused_gate_up,
				       const HipExpertWeight &down,
				       uint32_t               d_model,
				       uint32_t               d_ff_exp)
{
	const auto &st = *static_cast<const FitqHipState *>(state);
	if (!st.scratch_dev || st.scratch_bytes == 0u || d_model == 0u || d_ff_exp == 0u ||
	    (fused_gate_up && d_ff_exp > std::numeric_limits<uint32_t>::max() / 2u))
		return 0u;

	const HipExpertWeight &u_ref    = fused_gate_up ? gate : up;
	const uint32_t         req_rows = fused_gate_up ? 2u * d_ff_exp : d_ff_exp;
	FitqGeom               gg{}, ug{}, dg{};
	if (fitq_check_expert(gate, d_model, req_rows, gg) != 0 ||
	    fitq_check_expert(u_ref, d_model, req_rows, ug) != 0 ||
	    fitq_check_expert(down, d_ff_exp, d_model, dg) != 0)
		return 0u; /* the launches report the bad geometry themselves */

	const FitqGroupedGatePlan plan    = fitq_plan_grouped_gate_up(gg, ug, fused_gate_up, gate, u_ref);
	const uint64_t            rot_row = plan.rot_halves * d_model * sizeof(float);
	const uint64_t            raw_row = plan.fuse_swiglu ? 0u : static_cast<uint64_t>(d_ff_exp) * sizeof(float);
	uint64_t                  rows    = fitq_scratch_rows(st.scratch_bytes, rot_row, raw_row);
	if (fitq_grouped_down_needs_rot_in(dg)) {
		rows = std::min(rows, fitq_scratch_rows(st.scratch_bytes,
							static_cast<uint64_t>(d_ff_exp) * sizeof(float), 0u));
	}
	if (rows == std::numeric_limits<uint64_t>::max())
		return 0u;
	return static_cast<uint32_t>(std::clamp<uint64_t>(rows, 1u, std::numeric_limits<uint32_t>::max()));
}

bool fitq_hip_supports_grouped_moe_layer(const void *state,
					 const HipExpertWeight &gate,
					 const HipExpertWeight &up,
					 bool fused_gate_up,
					 const HipExpertWeight &down)
{
	const auto &st = *static_cast<const FitqHipState *>(state);
	if (!st.fn_rotate_in_grouped || !st.fn_moe_grouped_gu_wmma ||
	    !st.fn_moe_grouped_gu_epilogue || !st.fn_moe_grouped_down_wmma ||
	    !st.fn_rotate_out_grouped || !st.scratch_dev || st.scratch_bytes == 0u)
		return false;
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	if (!gate.valid() || !u_ref.valid() || !down.valid())
		return false;
	if (gate.format != WeightFormat::Fitq || u_ref.format != WeightFormat::Fitq ||
	    down.format != WeightFormat::Fitq)
		return false;
	if (fused_gate_up && ((gate.R / 2u) % 128u != 0u))
		return false;
	return true;
}

int fitq_hip_launch_moe_grouped_gate_up(const void *state,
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
	if (max_tiles == 0u || d_ff_exp == 0u)
		return 0;
	if (!sorted_x || !tile_map || !tile_count_buf || !sorted_act || d_model == 0u)
		return -EINVAL;
	if (lc.matmul_path == MatmulPath::Scalar || lc.matmul_path == MatmulPath::Mpp)
		return -ENOTSUP;
	if (fused_gate_up && (d_ff_exp % 128u != 0u))
		return -ENOTSUP;

	const auto &st = *static_cast<const FitqHipState *>(state);
	if (!st.fn_rotate_in_grouped || !st.fn_moe_grouped_gu_wmma || !st.fn_moe_grouped_gu_epilogue)
		return -ENOTSUP;

	uint32_t req_rows = d_ff_exp;
	if (fused_gate_up) {
		if (d_ff_exp > std::numeric_limits<uint32_t>::max() / 2u)
			return -EINVAL;
		req_rows = 2u * d_ff_exp;
	}
	const HipExpertWeight &u_ref = fused_gate_up ? gate : up;
	FitqGeom               gg{}, ug{};
	int                    rc = fitq_check_expert(gate, d_model, req_rows, gg);
	if (rc == 0)
		rc = fitq_check_expert(u_ref, d_model, req_rows, ug);
	if (rc != 0)
		return rc;

	const uint64_t max_rows = (lc.moe_max_sorted_rows > 0u)
					  ? static_cast<uint64_t>(lc.moe_max_sorted_rows)
					  : (static_cast<uint64_t>(max_tiles) * kFitqWmmaTile);
	const FitqGroupedGatePlan plan        = fitq_plan_grouped_gate_up(gg, ug, fused_gate_up, gate, u_ref);
	const bool                need_rot_in = plan.need_rot_in;
	const bool                share_rot   = plan.share_rot;
	const bool                fuse_swiglu = plan.fuse_swiglu;
	const uint64_t            rot_halves  = plan.rot_halves;
	const uint64_t x_row_bytes   = static_cast<uint64_t>(d_model) * sizeof(float);
	const uint64_t act_row_bytes = static_cast<uint64_t>(d_ff_exp) * sizeof(float);
	uint64_t       rot_bytes = 0u, raw_up_bytes = 0u, total_scratch = 0u;
	if (__builtin_mul_overflow(rot_halves * max_rows, x_row_bytes, &rot_bytes) ||
	    (!fuse_swiglu && __builtin_mul_overflow(max_rows, act_row_bytes, &raw_up_bytes)) ||
	    rot_bytes > std::numeric_limits<uint64_t>::max() - 255u)
		return -ENOTSUP;
	const uint64_t raw_up_off = (rot_bytes + 255u) & ~uint64_t(255u);
	if (__builtin_add_overflow(raw_up_off, raw_up_bytes, &total_scratch) ||
	    (total_scratch > 0u && (!st.scratch_dev || total_scratch > st.scratch_bytes)))
		return -ENOTSUP;

	const uint64_t up_elem_off_u64 = (need_rot_in && !share_rot) ? (max_rows * static_cast<uint64_t>(d_model)) : 0u;
	if (up_elem_off_u64 > std::numeric_limits<uint32_t>::max())
		return -ENOTSUP;

	void    *scratch  = st.scratch_dev;
	void    *raw_up   = fuse_swiglu ? lc.dummy_buf : (static_cast<uint8_t *>(scratch) + raw_up_off);
	void    *gw       = gate.bufs[0];
	void    *gs       = gate.bufs[1];
	void    *g_si     = (gg.si_plane < kMaxWeightPlanes) ? gate.bufs[gg.si_plane] : lc.dummy_buf;
	void    *g_so     = (gg.so_plane < kMaxWeightPlanes) ? gate.bufs[gg.so_plane] : lc.dummy_buf;
	void    *uw       = u_ref.bufs[0];
	void    *us       = u_ref.bufs[1];
	void    *u_si     = (ug.si_plane < kMaxWeightPlanes) ? u_ref.bufs[ug.si_plane] : lc.dummy_buf;
	void    *u_so     = (ug.so_plane < kMaxWeightPlanes) ? u_ref.bufs[ug.so_plane] : lc.dummy_buf;
	uint64_t gw_str   = gate.expert_stride[0];
	uint64_t gs_str   = gate.expert_stride[1];
	uint64_t g_si_str = (gg.si_plane < kMaxWeightPlanes) ? gate.expert_stride[gg.si_plane] : 0ull;
	uint64_t g_so_str = (gg.so_plane < kMaxWeightPlanes) ? gate.expert_stride[gg.so_plane] : 0ull;
	uint64_t uw_str   = u_ref.expert_stride[0];
	uint64_t us_str   = u_ref.expert_stride[1];
	uint64_t u_si_str = (ug.si_plane < kMaxWeightPlanes) ? u_ref.expert_stride[ug.si_plane] : 0ull;
	uint64_t u_so_str = (ug.so_plane < kMaxWeightPlanes) ? u_ref.expert_stride[ug.so_plane] : 0ull;
	uint32_t K        = d_model;
	uint32_t R        = d_ff_exp;
	uint32_t fused_u  = fused_gate_up ? 1u : 0u;
	uint32_t g_flags  = gate.format_flags;
	uint32_t g_rb     = gate.row_bytes[0];
	uint32_t g_ww     = gg.w_words;
	float    g_unit   = gg.unit_f32;
	uint32_t u_flags  = u_ref.format_flags;
	uint32_t u_rb     = u_ref.row_bytes[0];
	uint32_t u_ww     = ug.w_words;
	float    u_unit   = ug.unit_f32;
	uint32_t up_off   = static_cast<uint32_t>(up_elem_off_u64);

	const unsigned int gu_tiles_n = fitq_wmma_tiles(d_ff_exp);
	if (need_rot_in) {
		unsigned int g_rot_bx = kFitqRotThreads, g_rot_sh = 0u;
		fitq_rotate_in_launch_cfg(gg.is_mixed, gg.rot_in, d_model, g_rot_bx, g_rot_sh);
		uint32_t g_mixed = gg.is_mixed ? 1u : 0u;
		uint32_t g_off   = 0u;
		void *grp[] = {
			&sorted_x, &gw, &g_si, &tile_map, &tile_count_buf, &scratch,
			&gw_str, &g_si_str, &K, &g_flags, &g_mixed, &g_off
		};
		const int grc = lc.launch_kernel(lc.ctx, st.fn_rotate_in_grouped, gu_tiles_n, max_tiles, 1u,
						 g_rot_bx, 1u, 1u, g_rot_sh, grp);
		if (grc != 0)
			return grc;

		if (!share_rot) {
			unsigned int u_rot_bx = kFitqRotThreads, u_rot_sh = 0u;
			fitq_rotate_in_launch_cfg(ug.is_mixed, ug.rot_in, d_model, u_rot_bx, u_rot_sh);
			uint32_t u_mixed = ug.is_mixed ? 1u : 0u;
			void *urp[] = {
				&sorted_x, &uw, &u_si, &tile_map, &tile_count_buf, &scratch,
				&uw_str, &u_si_str, &K, &u_flags, &u_mixed, &up_off
			};
			const int urc = lc.launch_kernel(lc.ctx, st.fn_rotate_in_grouped, gu_tiles_n, max_tiles, 1u,
							 u_rot_bx, 1u, 1u, u_rot_sh, urp);
			if (urc != 0)
				return urc;
		}
	}

	void *x_mm = need_rot_in ? scratch : sorted_x;
	void *mp[] = {
		&x_mm, &gw, &gs, &uw, &us, &tile_map, &tile_count_buf, &sorted_act, &raw_up,
		&gw_str, &gs_str, &uw_str, &us_str,
		&K, &R, &fused_u,
		&g_flags, &g_rb, &g_ww, &g_unit,
		&u_flags, &u_rb, &u_ww, &u_unit,
		&up_off
	};
	const int mrc = lc.launch_kernel(lc.ctx, st.fn_moe_grouped_gu_wmma, gu_tiles_n, max_tiles, 1u,
					 kFitqThreads, 1u, 1u, 0u, mp);
	if (mrc != 0 || fuse_swiglu)
		return mrc;

	void *ep[] = {
		&sorted_act, &raw_up, &gw, &g_so, &uw, &u_so, &tile_map, &tile_count_buf,
		&gw_str, &g_so_str, &uw_str, &u_so_str,
		&K, &R, &fused_u,
		&g_flags, &g_rb, &g_ww, &g_unit,
		&u_flags, &u_rb, &u_ww, &u_unit
	};
	return lc.launch_kernel(lc.ctx, st.fn_moe_grouped_gu_epilogue, (d_ff_exp + 127u) / 128u, max_tiles, 1u,
				kFitqThreads, 1u, 1u, 0u, ep);
}

int fitq_hip_launch_moe_grouped_down(const void *state,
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
	if (max_tiles == 0u || d_model == 0u)
		return 0;
	if (!sorted_act || !tile_map || !tile_count_buf || !sorted_out || d_ff_exp == 0u)
		return -EINVAL;
	if (lc.matmul_path == MatmulPath::Scalar || lc.matmul_path == MatmulPath::Mpp)
		return -ENOTSUP;

	const auto &st = *static_cast<const FitqHipState *>(state);
	if (!st.fn_rotate_in_grouped || !st.fn_moe_grouped_down_wmma || !st.fn_rotate_out_grouped)
		return -ENOTSUP;

	FitqGeom  dg{};
	const int rc = fitq_check_expert(down, d_ff_exp, d_model, dg);
	if (rc != 0)
		return rc;

	const uint64_t max_rows = (lc.moe_max_sorted_rows > 0u)
					  ? static_cast<uint64_t>(lc.moe_max_sorted_rows)
					  : (static_cast<uint64_t>(max_tiles) * kFitqWmmaTile);
	const bool need_rot_in  = fitq_grouped_down_needs_rot_in(dg);
	const bool need_rot_out = dg.is_mixed || dg.rot_out > 1u;

	void    *scratch  = st.scratch_dev;
	void    *dw       = down.bufs[0];
	void    *ds       = down.bufs[1];
	void    *d_si     = (dg.si_plane < kMaxWeightPlanes) ? down.bufs[dg.si_plane] : lc.dummy_buf;
	void    *d_so     = (dg.so_plane < kMaxWeightPlanes) ? down.bufs[dg.so_plane] : lc.dummy_buf;
	uint64_t dw_str   = down.expert_stride[0];
	uint64_t ds_str   = down.expert_stride[1];
	uint64_t d_si_str = (dg.si_plane < kMaxWeightPlanes) ? down.expert_stride[dg.si_plane] : 0ull;
	uint64_t d_so_str = (dg.so_plane < kMaxWeightPlanes) ? down.expert_stride[dg.so_plane] : 0ull;
	uint32_t K        = d_ff_exp;
	uint32_t R        = d_model;
	uint32_t d_flags  = down.format_flags;
	uint32_t d_rb     = down.row_bytes[0];
	uint32_t d_ww     = dg.w_words;
	float    d_unit   = dg.unit_f32;

	const unsigned int dn_tiles_n = fitq_wmma_tiles(d_model);
	if (need_rot_in) {
		uint64_t rot_bytes = 0u;
		if (__builtin_mul_overflow(max_rows, static_cast<uint64_t>(d_ff_exp) * sizeof(float), &rot_bytes) ||
		    !scratch || rot_bytes > st.scratch_bytes)
			return -ENOTSUP;
		unsigned int d_rot_bx = kFitqRotThreads, d_rot_sh = 0u;
		fitq_rotate_in_launch_cfg(dg.is_mixed, dg.rot_in, d_ff_exp, d_rot_bx, d_rot_sh);
		uint32_t d_mixed = dg.is_mixed ? 1u : 0u;
		uint32_t d_off   = 0u;
		void *rp[] = {
			&sorted_act, &dw, &d_si, &tile_map, &tile_count_buf, &scratch,
			&dw_str, &d_si_str, &K, &d_flags, &d_mixed, &d_off
		};
		const int rrc = lc.launch_kernel(lc.ctx, st.fn_rotate_in_grouped, dn_tiles_n, max_tiles, 1u,
						 d_rot_bx, 1u, 1u, d_rot_sh, rp);
		if (rrc != 0)
			return rrc;
	}

	void *act_mm = need_rot_in ? scratch : sorted_act;
	const HipMoeL3AccCtx *l3 = lc.moe_l3_acc;
	if (!need_rot_out && l3 && l3->is_device_local_vram && l3->acc_i32 && l3->ovf_log && l3->ovf_count &&
	    l3->sorted_tok_idx && l3->sorted_weights && l3->top_k > 0u && st.fn_moe_grouped_down_acc_i32) {
		void    *sorted_tok_idx = l3->sorted_tok_idx;
		void    *sorted_weights = l3->sorted_weights;
		void    *acc_vram       = l3->acc_i32;
		void    *ovf_log        = l3->ovf_log;
		void    *ovf_count      = l3->ovf_count;
		uint32_t top_k          = l3->top_k;
		void *l3_mp[] = {
			&act_mm, &dw, &ds, &tile_map, &tile_count_buf,
			&sorted_tok_idx, &sorted_weights, &acc_vram, &ovf_log, &ovf_count,
			&dw_str, &ds_str, &K, &R, &top_k, &d_flags, &d_rb, &d_ww, &d_unit
		};
		const int lrc = lc.launch_kernel(lc.ctx, st.fn_moe_grouped_down_acc_i32, dn_tiles_n, max_tiles, 1u,
						 kFitqThreads, 1u, 1u, 0u, l3_mp);
		if (lrc == 0 && lc.moe_l3_acc_consumed)
			*lc.moe_l3_acc_consumed = true;
		return lrc;
	}

	void *mp[] = {
		&act_mm, &dw, &ds, &tile_map, &tile_count_buf, &sorted_out,
		&dw_str, &ds_str, &K, &R, &d_flags, &d_rb, &d_ww, &d_unit
	};
	const int mrc = lc.launch_kernel(lc.ctx, st.fn_moe_grouped_down_wmma, dn_tiles_n, max_tiles, 1u,
					 kFitqThreads, 1u, 1u, 0u, mp);
	if (mrc != 0)
		return mrc;
	if (need_rot_out) {
		void *op[] = {
			&sorted_out, &dw, &d_so, &tile_map, &tile_count_buf,
			&dw_str, &d_so_str, &K, &R, &d_flags, &d_rb, &d_ww, &d_unit
		};
		return lc.launch_kernel(lc.ctx, st.fn_rotate_out_grouped, (d_model + 127u) / 128u, max_tiles, 1u,
					kFitqThreads, 1u, 1u, 0u, op);
	}
	return 0;
}

const HipQuantOps kFitqHipOps = {
	WeightFormat::Fitq,
	"fitq",
	&fitq_hip_load_functions,
	&fitq_hip_reset,
	&fitq_hip_validate_bundle,
	&fitq_hip_launch_embed,
	&fitq_hip_launch_matmul,
	&fitq_hip_launch_moe_gate_up,
	&fitq_hip_launch_moe_down,
	&fitq_hip_launch_moe_grouped_gate_up,
	&fitq_hip_launch_moe_grouped_down,
	&fitq_hip_supports_grouped_moe_layer,
	nullptr, /* launch_moe_gate_up_situ */
	nullptr, /* launch_moe_grouped_gate_up_situ */
	nullptr, /* supports_grouped_moe_situ_layer */
	&fitq_hip_max_grouped_moe_rows,
};

} /* namespace */

const HipQuantOps &hip_fitq_quant_ops()
{
	return kFitqHipOps;
}

} /* namespace cinder */
