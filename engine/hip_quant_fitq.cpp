/*
 * Cinder: engine/hip_quant_fitq.cpp
 *
 * HIP quantization handler for WeightFormat::Fitq (native zero-copy 2-4 plane
 * FITQ v1.0: packed t2..t6 16x16 tiles, plain8, int8row, packedrow, uniform and
 * mixed-expert MoE).
 *
 * Decode shapes (n_tokens < kWmmaMinTokens) and MatmulPath::Scalar route to
 * Wave32 GEMV (`matmul_fitq_gemv` with in-WG rot_out <= 128); Auto and Wmma for
 * n_tokens >= kWmmaMinTokens route to RDNA 4 `v_wmma_f32_16x16x16_f16`
 * (`matmul_fitq_wmma` + `fitq_rotate_out` epilogue when rot_out > 1).
 * MatmulPath::Mpp for matrix-core batches returns -ENOTSUP. Embeddings support
 * Int8Row and PackedRow (-ENOTSUP for Packed and Plain8). Token-grouped MoE
 * handlers are left null so MoE routes through `fitq_rotate_in_moe` +
 * `moe_gate_up_swiglu_fitq` / `moe_down_weighted_reduce_fitq`, supporting
 * arbitrary rot_in/rot_out and mixed-code experts.
 */

#include "hip_quant_fitq.h"

#include "quant_fitq.h"
#include "quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace cinder {
namespace {

constexpr uint32_t kFitqWmmaTile    = 64u;
constexpr uint32_t kFitqThreads     = 128u;
constexpr uint32_t kFitqRotThreads  = 256u;
constexpr size_t   kFitqHipMaxScratch = 64u * 1024u * 1024u;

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
/* Kernel table & lazy bounded scratch lifecycle                              */
/* -------------------------------------------------------------------------- */

void fitq_hip_reset(void *state, const HipQuantDeviceOps *dev_ops)
{
	auto &st = *static_cast<FitqHipState *>(state);
	std::lock_guard<std::mutex> lk(st.scratch_mu);
	if (st.scratch_dev) {
		const HipQuantDeviceOps *ops =
			(dev_ops && dev_ops->free_dev) ? dev_ops : (st.has_dev_ops ? &st.dev_ops : nullptr);
		if (ops && ops->free_dev)
			ops->free_dev(ops->ctx, st.scratch_dev);
		st.scratch_dev = nullptr;
	}
	st.scratch_bytes      = 0u;
	st.fn_rotate_in       = nullptr;
	st.fn_rotate_out      = nullptr;
	st.fn_embed_int8row   = nullptr;
	st.fn_embed_packedrow = nullptr;
	st.fn_gemv            = nullptr;
	st.fn_wmma            = nullptr;
	st.fn_rotate_in_moe   = nullptr;
	st.fn_moe_gu          = nullptr;
	st.fn_moe_down        = nullptr;
	st.dev_ops            = HipQuantDeviceOps{};
	st.has_dev_ops        = false;
}

int fitq_hip_load_functions(void *state,
			    void *loader_ctx,
			    HipQuantGetFn get_fn,
			    const HipQuantDeviceOps *dev_ops)
{
	struct Kernels {
		hipFunction_t fn_rotate_in       = nullptr;
		hipFunction_t fn_rotate_out      = nullptr;
		hipFunction_t fn_embed_int8row   = nullptr;
		hipFunction_t fn_embed_packedrow = nullptr;
		hipFunction_t fn_gemv            = nullptr;
		hipFunction_t fn_wmma            = nullptr;
		hipFunction_t fn_rotate_in_moe   = nullptr;
		hipFunction_t fn_moe_gu          = nullptr;
		hipFunction_t fn_moe_down        = nullptr;
	};
	struct Spec {
		const char *name;
		hipFunction_t Kernels::*slot;
	};
	static const Spec kSpecs[] = {
		{"fitq_rotate_in",                &Kernels::fn_rotate_in},
		{"fitq_rotate_out",               &Kernels::fn_rotate_out},
		{"embed_lookup_fitq_int8row",     &Kernels::fn_embed_int8row},
		{"embed_lookup_fitq_packedrow",   &Kernels::fn_embed_packedrow},
		{"matmul_fitq_gemv",              &Kernels::fn_gemv},
		{"matmul_fitq_wmma",              &Kernels::fn_wmma},
		{"fitq_rotate_in_moe",            &Kernels::fn_rotate_in_moe},
		{"moe_gate_up_swiglu_fitq",       &Kernels::fn_moe_gu},
		{"moe_down_weighted_reduce_fitq", &Kernels::fn_moe_down},
	};

	Kernels loaded{};
	for (const auto &sp : kSpecs) {
		const int rc = get_fn(loader_ctx, sp.name, loaded.*(sp.slot));
		if (rc != 0) {
			fitq_hip_reset(state, dev_ops);
			return rc;
		}
	}

	fitq_hip_reset(state, dev_ops);
	auto &st              = *static_cast<FitqHipState *>(state);
	st.fn_rotate_in       = loaded.fn_rotate_in;
	st.fn_rotate_out      = loaded.fn_rotate_out;
	st.fn_embed_int8row   = loaded.fn_embed_int8row;
	st.fn_embed_packedrow = loaded.fn_embed_packedrow;
	st.fn_gemv            = loaded.fn_gemv;
	st.fn_wmma            = loaded.fn_wmma;
	st.fn_rotate_in_moe   = loaded.fn_rotate_in_moe;
	st.fn_moe_gu          = loaded.fn_moe_gu;
	st.fn_moe_down        = loaded.fn_moe_down;
	if (dev_ops) {
		st.dev_ops     = *dev_ops;
		st.has_dev_ops = true;
	}
	return 0;
}

void *fitq_ensure_scratch(const FitqHipState &st, size_t need_bytes)
{
	if (need_bytes == 0u || need_bytes > kFitqHipMaxScratch)
		return nullptr;
	std::lock_guard<std::mutex> lk(st.scratch_mu);
	if (st.scratch_dev && st.scratch_bytes >= need_bytes)
		return st.scratch_dev;
	if (!st.has_dev_ops || !st.dev_ops.alloc_upload || !st.dev_ops.free_dev)
		return nullptr;

	size_t alloc_bytes = (need_bytes + 4095u) & ~size_t(4095u);
	if (alloc_bytes > kFitqHipMaxScratch)
		alloc_bytes = kFitqHipMaxScratch;

	std::vector<uint8_t> zeros(alloc_bytes, 0u);
	void                *buf = nullptr;
	if (st.dev_ops.alloc_upload(st.dev_ops.ctx, zeros.data(), zeros.size(), buf) != 0 || !buf)
		return nullptr;

	if (st.scratch_dev)
		st.dev_ops.free_dev(st.dev_ops.ctx, st.scratch_dev);
	st.scratch_dev   = buf;
	st.scratch_bytes = alloc_bytes;
	return buf;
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
	for (uint32_t p = 0u; p < w.n_planes && p < kMaxWeightPlanes; p++) {
		if (w.tile_row_phase[p] != 0u)
			return -EINVAL;
	}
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

uint32_t fitq_moe_rotate_grid_x(const FitqGeom &g, uint32_t K)
{
	if (g.is_mixed)
		return std::max<uint32_t>(1u, K / kFitqTileDim);
	if (g.rot_in <= 1u)
		return 1u;
	return K / g.rot_in;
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
	if (use_wmma && g.rot_out > 1u && !st.fn_rotate_out)
		return -EINVAL;

	uint32_t chunk_cap = n_tokens;
	void    *scratch   = nullptr;
	if (g.rot_in > 1u) {
		const uint64_t row_bytes = static_cast<uint64_t>(g.K) * sizeof(float);
		const uint64_t max_toks  = kFitqHipMaxScratch / row_bytes;
		if (max_toks == 0u)
			return -ENOMEM;
		chunk_cap = static_cast<uint32_t>(std::min<uint64_t>(n_tokens, max_toks));
		if (use_wmma && chunk_cap > kFitqWmmaTile)
			chunk_cap = (chunk_cap / kFitqWmmaTile) * kFitqWmmaTile;
		scratch = fitq_ensure_scratch(st, static_cast<size_t>(chunk_cap) * static_cast<size_t>(row_bytes));
		if (!scratch)
			return -ENOMEM;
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
			void *rp[] = {
				&x_chunk, &si_buf, &scratch, &chunk, &K, &rot_in, &has_si
			};
			const int rrc = lc.launch_kernel(lc.ctx, st.fn_rotate_in,
							 K / rot_in, chunk, 1u,
							 kFitqRotThreads, 1u, 1u, 0u, rp);
			if (rrc != 0)
				return rrc;
			x_mm = scratch;
		}

		if (!use_wmma) {
			const uint32_t blk = (rot_out > 1u) ? rot_out : 4u;
			void *mp[] = {
				&x_mm, &w_buf, &s_buf, &so_buf, &bias_p, &y_chunk,
				&chunk, &K, &R, &w_rb, &kind_u32, &code_u32, &rot_out,
				&w_words, &unit_f32, &has_bias, &so_phase
			};
			const int mrc = lc.launch_kernel(lc.ctx, fn_mm,
							 (R + blk - 1u) / blk, chunk, 1u,
							 kFitqThreads, 1u, 1u, 0u, mp);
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

			if (rot_out > 1u) {
				void *rop[] = {
					&y_chunk, &so_buf, &bias_p, &chunk, &R, &rot_out, &has_bias, &so_phase
				};
				const int orc = lc.launch_kernel(lc.ctx, st.fn_rotate_out,
								 R / rot_out, chunk, 1u,
								 kFitqThreads, 1u, 1u, 0u, rop);
				if (orc != 0)
					return orc;
			}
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
	if (!st.fn_moe_gu)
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

	const bool need_rot_in = gg.is_mixed || ug.is_mixed || gg.rot_in > 1u || ug.rot_in > 1u;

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
	const unsigned int gu_gx = (d_ff_exp + 127u) / 128u;

	if (!need_rot_in) {
		uint32_t tok_off     = 0u;
		uint32_t up_off      = 0u;
		uint32_t x_per_token = 1u;
		void *mp[] = {
			&x, &gw, &gs, &g_so, &uw, &us, &u_so, &expert_ids, &moe_act,
			&gw_str, &gs_str, &g_so_str, &uw_str, &us_str, &u_so_str,
			&n_tokens, &top_k, &K, &R, &tok_off, &exp_start, &exp_end, &fused_u32,
			&g_flags, &g_rb, &g_w_words, &g_unit,
			&u_flags, &u_rb, &u_w_words, &u_unit,
			&up_off, &x_per_token
		};
		return lc.launch_kernel(lc.ctx, st.fn_moe_gu, gu_gx, n_tokens * top_k, 1u,
					kFitqThreads, 1u, 1u, 0u, mp);
	}

	if (!st.fn_rotate_in_moe)
		return -EINVAL;

	bool share_rot = fused_gate_up;
	if (!share_rot && !gg.is_mixed && !ug.is_mixed && gg.rot_in == ug.rot_in &&
	    gg.si_plane < kMaxWeightPlanes && ug.si_plane < kMaxWeightPlanes &&
	    gate.bufs[gg.si_plane] == u_ref.bufs[ug.si_plane] &&
	    gate.expert_stride[gg.si_plane] == u_ref.expert_stride[ug.si_plane]) {
		share_rot = true;
	}

	const uint64_t halves        = share_rot ? 1u : 2u;
	uint64_t       per_tok_bytes = 0u;
	if (__builtin_mul_overflow(halves * static_cast<uint64_t>(top_k),
				   static_cast<uint64_t>(d_model) * sizeof(float),
				   &per_tok_bytes) ||
	    per_tok_bytes == 0u || per_tok_bytes > kFitqHipMaxScratch)
		return -ENOMEM;

	const uint32_t chunk_cap = static_cast<uint32_t>(
		std::min<uint64_t>(n_tokens, kFitqHipMaxScratch / per_tok_bytes));
	void *scratch = fitq_ensure_scratch(
		st, static_cast<size_t>(chunk_cap) * static_cast<size_t>(per_tok_bytes));
	if (!scratch)
		return -ENOMEM;

	const uint32_t g_rot_gx    = fitq_moe_rotate_grid_x(gg, d_model);
	const uint32_t u_rot_gx    = fitq_moe_rotate_grid_x(ug, d_model);
	uint32_t       g_is_mixed  = gg.is_mixed ? 1u : 0u;
	uint32_t       u_is_mixed  = ug.is_mixed ? 1u : 0u;
	uint32_t       in_per_slot = 0u;
	uint32_t       x_per_token = 0u;

	for (uint32_t tok_start = 0u; tok_start < n_tokens; tok_start += chunk_cap) {
		uint32_t chunk    = std::min<uint32_t>(chunk_cap, n_tokens - tok_start);
		uint32_t chunk_tk = chunk * top_k;
		uint32_t g_out_off = 0u;
		uint32_t up_off    = share_rot ? 0u : (chunk_tk * d_model);

		void *grp[] = {
			&x, &gw, &g_si, &expert_ids, &scratch,
			&gw_str, &g_si_str,
			&chunk, &top_k, &K, &tok_start, &exp_start, &exp_end,
			&g_flags, &g_is_mixed, &in_per_slot, &g_out_off
		};
		const int grc = lc.launch_kernel(lc.ctx, st.fn_rotate_in_moe, g_rot_gx, chunk_tk, 1u,
						 kFitqRotThreads, 1u, 1u, 0u, grp);
		if (grc != 0)
			return grc;

		if (!share_rot) {
			void *urp[] = {
				&x, &uw, &u_si, &expert_ids, &scratch,
				&uw_str, &u_si_str,
				&chunk, &top_k, &K, &tok_start, &exp_start, &exp_end,
				&u_flags, &u_is_mixed, &in_per_slot, &up_off
			};
			const int urc = lc.launch_kernel(lc.ctx, st.fn_rotate_in_moe, u_rot_gx, chunk_tk, 1u,
							 kFitqRotThreads, 1u, 1u, 0u, urp);
			if (urc != 0)
				return urc;
		}

		void *mp[] = {
			&scratch, &gw, &gs, &g_so, &uw, &us, &u_so, &expert_ids, &moe_act,
			&gw_str, &gs_str, &g_so_str, &uw_str, &us_str, &u_so_str,
			&chunk, &top_k, &K, &R, &tok_start, &exp_start, &exp_end, &fused_u32,
			&g_flags, &g_rb, &g_w_words, &g_unit,
			&u_flags, &u_rb, &u_w_words, &u_unit,
			&up_off, &x_per_token
		};
		const int mrc = lc.launch_kernel(lc.ctx, st.fn_moe_gu, gu_gx, chunk_tk, 1u,
						 kFitqThreads, 1u, 1u, 0u, mp);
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
	if (!st.fn_moe_down)
		return -EINVAL;

	FitqGeom  dg{};
	const int rc = fitq_check_expert(down, d_ff_exp, d_model, dg);
	if (rc != 0)
		return rc;
	if (!fitq_local_range_ok(down, exp_start, exp_end))
		return -EINVAL;

	const bool need_rot_in = (top_k > 0u) && (dg.is_mixed || dg.rot_in > 1u);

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
	const unsigned int dn_gx = (d_model + 127u) / 128u;

	if (!need_rot_in) {
		uint32_t tok_off       = 0u;
		uint32_t act_global_tk = 1u;
		void *mp[] = {
			&moe_act, &dw, &ds, &d_so, &expert_ids, &expert_weights, &out,
			&dw_str, &ds_str, &d_so_str,
			&n_tokens, &top_k, &K, &R, &tok_off, &exp_start, &exp_end,
			&d_flags, &d_rb, &d_w_words, &d_unit, &act_global_tk
		};
		return lc.launch_kernel(lc.ctx, st.fn_moe_down, dn_gx, n_tokens, 1u,
					kFitqThreads, 1u, 1u, 0u, mp);
	}

	if (!st.fn_rotate_in_moe)
		return -EINVAL;

	uint64_t per_tok_bytes = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(top_k),
				   static_cast<uint64_t>(d_ff_exp) * sizeof(float),
				   &per_tok_bytes) ||
	    per_tok_bytes == 0u || per_tok_bytes > kFitqHipMaxScratch)
		return -ENOMEM;

	const uint32_t chunk_cap = static_cast<uint32_t>(
		std::min<uint64_t>(n_tokens, kFitqHipMaxScratch / per_tok_bytes));
	void *scratch = fitq_ensure_scratch(
		st, static_cast<size_t>(chunk_cap) * static_cast<size_t>(per_tok_bytes));
	if (!scratch)
		return -ENOMEM;

	const uint32_t d_rot_gx      = fitq_moe_rotate_grid_x(dg, d_ff_exp);
	uint32_t       d_is_mixed    = dg.is_mixed ? 1u : 0u;
	uint32_t       in_per_slot   = 1u;
	uint32_t       out_elem_off  = 0u;
	uint32_t       act_global_tk = 0u;

	for (uint32_t tok_start = 0u; tok_start < n_tokens; tok_start += chunk_cap) {
		uint32_t chunk    = std::min<uint32_t>(chunk_cap, n_tokens - tok_start);
		uint32_t chunk_tk = chunk * top_k;

		void *rp[] = {
			&moe_act, &dw, &d_si, &expert_ids, &scratch,
			&dw_str, &d_si_str,
			&chunk, &top_k, &K, &tok_start, &exp_start, &exp_end,
			&d_flags, &d_is_mixed, &in_per_slot, &out_elem_off
		};
		const int rrc = lc.launch_kernel(lc.ctx, st.fn_rotate_in_moe, d_rot_gx, chunk_tk, 1u,
						 kFitqRotThreads, 1u, 1u, 0u, rp);
		if (rrc != 0)
			return rrc;

		void *mp[] = {
			&scratch, &dw, &ds, &d_so, &expert_ids, &expert_weights, &out,
			&dw_str, &ds_str, &d_so_str,
			&chunk, &top_k, &K, &R, &tok_start, &exp_start, &exp_end,
			&d_flags, &d_rb, &d_w_words, &d_unit, &act_global_tk
		};
		const int mrc = lc.launch_kernel(lc.ctx, st.fn_moe_down, dn_gx, chunk, 1u,
						 kFitqThreads, 1u, 1u, 0u, mp);
		if (mrc != 0)
			return mrc;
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
	nullptr, /* launch_moe_grouped_gate_up: per-token MoE supports arbitrary rot_in/rot_out & mixed experts */
	nullptr, /* launch_moe_grouped_down */
	nullptr, /* supports_grouped_moe_layer */
	nullptr, /* launch_moe_gate_up_situ */
	nullptr, /* launch_moe_grouped_gate_up_situ */
	nullptr, /* supports_grouped_moe_situ_layer */
};

} /* namespace */

const HipQuantOps &hip_fitq_quant_ops()
{
	return kFitqHipOps;
}

} /* namespace cinder */
