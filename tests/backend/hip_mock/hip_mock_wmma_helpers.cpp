#include "backend/hip_mock/hip_mock_wmma_helpers.h"

#include <cstdio>
#include <cstring>

namespace cinder::hip_mock_test
{

int wmma_capture_launch(void *ctx, hipFunction_t fn, unsigned int gx, unsigned int gy,
                        unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz,
                        unsigned int shared_bytes, void **params)
{
	auto &cap = *static_cast<WmmaCapture *>(ctx);
	WmmaLaunch l;
	const uintptr_t h = reinterpret_cast<uintptr_t>(fn);
	l.name = (h >= 1u && h <= cap.names->size()) ? (*cap.names)[h - 1u]
	                                             : std::string("<unknown>");
	l.gx = gx;
	l.gy = gy;
	l.gz = gz;
	l.bx = bx;
	l.by = by;
	l.bz = bz;
	l.shared = shared_bytes;
	const char *const active_sig = (cap.sig2 && cap.launches.size() == 1u) ? cap.sig2 : cap.sig;
	for (size_t i = 0u; active_sig[i] != '\0'; i++) {
		switch (active_sig[i]) {
		case 'p':
			l.args.push_back(reinterpret_cast<uintptr_t>(
				*static_cast<void *const *>(params[i])));
			break;
		case 'u':
			l.args.push_back(*static_cast<const uint32_t *>(params[i]));
			break;
		default:
			l.args.push_back(*static_cast<const uint64_t *>(params[i]));
			break;
		}
	}
	cap.launches.push_back(std::move(l));
	return 0;
}

/* True when the capture holds exactly one launch of `name` with this grid, a (bx, 1, 1) block and these arguments. */
bool wmma_expect_launch(const WmmaCapture &cap, const std::string &name, unsigned int gx,
                        unsigned int gy, unsigned int bx, const std::vector<uint64_t> &args)
{
	if (cap.launches.size() != 1u) {
		std::fprintf(stderr, "  expected one launch of %s, saw %zu\n", name.c_str(),
		             cap.launches.size());
		return false;
	}
	const WmmaLaunch &l = cap.launches[0];
	if (l.name != name || l.gx != gx || l.gy != gy || l.gz != 1u || l.bx != bx || l.by != 1u ||
	    l.bz != 1u || l.shared != 0u) {
		std::fprintf(stderr,
		             "  expected %s grid (%u,%u,1) block (%u,1,1); launched %s grid "
		             "(%u,%u,%u) block (%u,%u,%u) shared %u\n",
		             name.c_str(), gx, gy, bx, l.name.c_str(), l.gx, l.gy, l.gz, l.bx, l.by,
		             l.bz, l.shared);
		return false;
	}
	if (l.args != args) {
		size_t i = 0u;
		while (i < l.args.size() && i < args.size() && l.args[i] == args[i])
			i++;
		const unsigned long long got = (i < l.args.size()) ? l.args[i] : 0ull;
		const unsigned long long want = (i < args.size()) ? args[i] : 0ull;
		std::fprintf(
			stderr,
			"  %s: argument %zu launched 0x%llx (of %zu), expected 0x%llx (of %zu)\n",
			name.c_str(), i, got, l.args.size(), want, args.size());
		return false;
	}
	return true;
}

void *wmma_ptr(uintptr_t v)
{
	return reinterpret_cast<void *>(v);
}

uint32_t wmma_ggml_row_bytes(GgmlType t, uint32_t K)
{
	return (K / ggml_block_size(t)) * static_cast<uint32_t>(ggml_type_size(t));
}

HipWeight wmma_ggml_weight(GgmlType t, uint32_t K, uint32_t R, uintptr_t buf)
{
	HipWeight w{};
	w.format = WeightFormat::GgmlBlock;
	w.type = t;
	w.n_planes = 1u;
	w.bufs[0] = wmma_ptr(buf);
	w.row_bytes[0] = wmma_ggml_row_bytes(t, K);
	w.K = K;
	w.R = R;
	return w;
}

HipExpertWeight wmma_ggml_expert(GgmlType t, uint32_t K, uint32_t R, uint32_t n_local,
                                 uintptr_t buf)
{
	HipExpertWeight e{};
	e.format = WeightFormat::GgmlBlock;
	e.type = t;
	e.n_planes = 1u;
	e.bufs[0] = wmma_ptr(buf);
	e.row_bytes[0] = wmma_ggml_row_bytes(t, K);
	e.expert_stride[0] = static_cast<uint64_t>(R) * e.row_bytes[0];
	e.K = K;
	e.R = R;
	e.n_local = n_local;
	return e;
}

/* 3-plane MLX affine: packed words, scales, biases (scale / bias dtypes are independent). */
HipWeight wmma_mlx_weight(const WmmaMlxCase &v, uint32_t K, uint32_t R, uintptr_t base)
{
	HipWeight w{};
	w.format = WeightFormat::MlxAffine;
	w.n_planes = 3u;
	w.bits = v.bits;
	w.group_size = v.gs;
	w.plane_dtypes[0] = PlaneDtype::U32;
	w.plane_dtypes[1] = v.s_dt;
	w.plane_dtypes[2] = v.b_dt;
	for (uint32_t p = 0u; p < 3u; p++)
		w.bufs[p] = wmma_ptr(base + 0x100u * p);
	w.row_bytes[0] = (K >> 5) * v.bits * 4u;
	w.row_bytes[1] = (K / v.gs) * static_cast<uint32_t>(plane_dtype_bytes(v.s_dt));
	w.row_bytes[2] = (K / v.gs) * static_cast<uint32_t>(plane_dtype_bytes(v.b_dt));
	w.K = K;
	w.R = R;
	return w;
}

HipExpertWeight wmma_mlx_expert(const WmmaMlxCase &v, PlaneDtype s_dt, PlaneDtype b_dt, uint32_t K,
                                uint32_t R, uint32_t n_local, uintptr_t base)
{
	HipExpertWeight e{};
	e.format = WeightFormat::MlxAffine;
	e.n_planes = 3u;
	e.bits = v.bits;
	e.group_size = v.gs;
	e.plane_dtypes[0] = PlaneDtype::U32;
	e.plane_dtypes[1] = s_dt;
	e.plane_dtypes[2] = b_dt;
	for (uint32_t p = 0u; p < 3u; p++)
		e.bufs[p] = wmma_ptr(base + 0x100u * p);
	e.row_bytes[0] = (K >> 5) * v.bits * 4u;
	e.row_bytes[1] = (K / v.gs) * static_cast<uint32_t>(plane_dtype_bytes(s_dt));
	e.row_bytes[2] = (K / v.gs) * static_cast<uint32_t>(plane_dtype_bytes(b_dt));
	for (uint32_t p = 0u; p < 3u; p++)
		e.expert_stride[p] = static_cast<uint64_t>(R) * e.row_bytes[p];
	e.K = K;
	e.R = R;
	e.n_local = n_local;
	return e;
}

/* 2-plane FP8 E4M3FN: weights + scales (InputVec / OutputVec / Tiled2D with an optional row phase). */
HipWeight wmma_fp8_weight(PlaneLayout scales, PlaneDtype s_dt, uint32_t tile_r, uint32_t tile_k,
                          uint32_t phase, uint32_t K, uint32_t R, uintptr_t base)
{
	const uint32_t s_elem = static_cast<uint32_t>(plane_dtype_bytes(s_dt));
	HipWeight w{};
	w.format = WeightFormat::Fp8Block2D;
	w.type = GgmlType::Unknown;
	w.n_planes = 2u;
	w.bits = 8u;
	w.plane_dtypes[0] = PlaneDtype::F8E4M3;
	w.plane_layouts[0] = PlaneLayout::RowMajor;
	w.plane_dtypes[1] = s_dt;
	w.plane_layouts[1] = scales;
	w.bufs[0] = wmma_ptr(base);
	w.bufs[1] = wmma_ptr(base + 0x100u);
	w.row_bytes[0] = K;
	w.row_bytes[1] = s_elem;
	if (scales == PlaneLayout::Tiled2D) {
		w.row_bytes[1] = ((K + tile_k - 1u) / tile_k) * s_elem;
		w.tile_r[1] = static_cast<uint16_t>(tile_r);
		w.tile_k[1] = static_cast<uint16_t>(tile_k);
		w.tile_row_phase[1] = static_cast<uint16_t>(phase);
	}
	w.K = K;
	w.R = R;
	return w;
}

/* Expert flavour; InputVec scales are one value shared by every expert (expert_stride[1] == 0). */
HipExpertWeight wmma_fp8_expert(PlaneLayout scales, PlaneDtype s_dt, uint32_t tile_r,
                                uint32_t tile_k, uint32_t K, uint32_t R, uint32_t n_local,
                                uintptr_t base)
{
	const uint32_t s_elem = static_cast<uint32_t>(plane_dtype_bytes(s_dt));
	HipExpertWeight e{};
	e.format = WeightFormat::Fp8Block2D;
	e.type = GgmlType::Unknown;
	e.n_planes = 2u;
	e.bits = 8u;
	e.plane_dtypes[0] = PlaneDtype::F8E4M3;
	e.plane_layouts[0] = PlaneLayout::RowMajor;
	e.plane_dtypes[1] = s_dt;
	e.plane_layouts[1] = scales;
	e.bufs[0] = wmma_ptr(base);
	e.bufs[1] = wmma_ptr(base + 0x100u);
	e.row_bytes[0] = K;
	e.expert_stride[0] = static_cast<uint64_t>(R) * K;
	e.row_bytes[1] = s_elem;
	e.expert_stride[1] = 0u;
	if (scales == PlaneLayout::Tiled2D) {
		e.row_bytes[1] = ((K + tile_k - 1u) / tile_k) * s_elem;
		e.expert_stride[1] =
			static_cast<uint64_t>((R + tile_r - 1u) / tile_r) * e.row_bytes[1];
		e.tile_r[1] = static_cast<uint16_t>(tile_r);
		e.tile_k[1] = static_cast<uint16_t>(tile_k);
	} else if (scales == PlaneLayout::OutputVec) {
		e.expert_stride[1] = static_cast<uint64_t>(R) * s_elem;
	}
	e.K = K;
	e.R = R;
	e.n_local = n_local;
	return e;
}

WmmaFp8Meta wmma_fp8_meta(PlaneLayout scales, uint32_t tile_r, uint32_t tile_k, uint32_t K)
{
	switch (scales) {
	case PlaneLayout::InputVec:
		return {0u, 1u, 1u, 1u};
	case PlaneLayout::OutputVec:
		return {1u, 1u, 1u, 1u};
	default:
		return {2u, tile_r, tile_k, (K + tile_k - 1u) / tile_k};
	}
}

uint32_t exl3_pad128(uint32_t n)
{
	return (n + 127u) / 128u * 128u;
}

/*
 * The planes Exl3SafetensorsStore emits for E experts (E == 1: one matrix) of K inputs and R outputs:
 * I16 trellis OpaqueBlob, suh InputVec (suh_shared: one vector for all experts), svh OutputVec when
 * N_pad == R and Tiled2D(128, 1) when N_pad > R.
 */
WeightBundle exl3_test_bundle(const Exl3Shape &s, uint32_t K, uint32_t R, uint32_t n_pad,
                              uint32_t E, bool suh_shared)
{
	const uint64_t suh_eb = plane_dtype_bytes(s.suh_dt);
	const uint64_t svh_eb = plane_dtype_bytes(s.svh_dt);
	const uint64_t tb = exl3_trellis_nbytes(K, n_pad, s.halves);
	const bool tiled = (n_pad != R);

	WeightBundle wb{};
	wb.format = WeightFormat::Exl3;
	wb.ggml_type = GgmlType::Unknown;
	wb.n_planes = 3u;
	wb.bits = s.halves / 2u;
	wb.group_size = kExl3HadamardDim;
	wb.format_flags = static_cast<uint32_t>(s.cb) | ((s.halves & 1u) ? kExl3FlagHalfBit : 0u);
	wb.format_meta[0] = s.halves;
	wb.format_meta[1] = n_pad;

	WeightPlane &tr = wb.planes[0];
	tr.nbytes = static_cast<size_t>(E * tb);
	tr.expert_stride = tb;
	tr.dtype = PlaneDtype::I16;
	tr.layout = PlaneLayout::OpaqueBlob;
	tr.tile_r = static_cast<uint16_t>(kExl3TileDim);
	tr.tile_k = static_cast<uint16_t>(kExl3TileDim);

	WeightPlane &su = wb.planes[1];
	su.nbytes = static_cast<size_t>((suh_shared ? 1u : E) * K * suh_eb);
	su.expert_stride = suh_shared ? 0u : K * suh_eb;
	su.dtype = s.suh_dt;
	su.layout = PlaneLayout::InputVec;

	WeightPlane &sv = wb.planes[2];
	sv.nbytes = static_cast<size_t>(E * n_pad * svh_eb);
	sv.row_bytes = static_cast<uint32_t>(tiled ? kExl3HadamardDim * svh_eb : svh_eb);
	sv.expert_stride = n_pad * svh_eb;
	sv.dtype = s.svh_dt;
	sv.layout = tiled ? PlaneLayout::Tiled2D : PlaneLayout::OutputVec;
	sv.tile_r = static_cast<uint16_t>(tiled ? kExl3HadamardDim : 1u);
	return wb;
}

/* A dense matrix as HipBackend::upload_matrix_weight leaves it: plane spans from weight_plane_byte_span. */
HipWeight exl3_test_weight(const Exl3Shape &s, uint32_t K, uint32_t R, uintptr_t base)
{
	const WeightBundle wb = exl3_test_bundle(s, K, R, exl3_pad128(R), 1u, false);
	HipWeight w{};
	w.format = wb.format;
	w.type = wb.ggml_type;
	w.n_planes = wb.n_planes;
	w.bits = wb.bits;
	w.group_size = wb.group_size;
	w.format_flags = wb.format_flags;
	w.format_meta[0] = wb.format_meta[0];
	w.format_meta[1] = wb.format_meta[1];
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl = wb.planes[p];
		uint64_t span = 0u;
		(void)weight_plane_byte_span(pl, R, false, span);
		w.plane_dtypes[p] = pl.dtype;
		w.plane_layouts[p] = pl.layout;
		w.bufs[p] = wmma_ptr(base + 0x100u * p);
		w.row_bytes[p] = pl.row_bytes;
		w.plane_bytes[p] = static_cast<size_t>(span);
		w.tile_r[p] = pl.tile_r;
		w.tile_k[p] = pl.tile_k;
		w.tile_row_phase[p] = pl.tile_row_phase;
	}
	w.K = K;
	w.R = R;
	return w;
}

/* n_local experts as HipBackend::upload_expert_slice leaves them (suh_shared: expert_stride[1] == 0). */
HipExpertWeight exl3_test_expert(const Exl3Shape &s, uint32_t K, uint32_t R, uint32_t n_local,
                                 uintptr_t base, bool suh_shared)
{
	const WeightBundle wb = exl3_test_bundle(s, K, R, exl3_pad128(R), n_local, suh_shared);
	HipExpertWeight e{};
	e.format = wb.format;
	e.type = wb.ggml_type;
	e.n_planes = wb.n_planes;
	e.bits = wb.bits;
	e.group_size = wb.group_size;
	e.format_flags = wb.format_flags;
	e.format_meta[0] = wb.format_meta[0];
	e.format_meta[1] = wb.format_meta[1];
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl = wb.planes[p];
		uint64_t stride = 0u;
		size_t off = 0u;
		size_t len = 0u;
		(void)weight_plane_expert_slice_span(pl, R, 0u, n_local, stride, off, len);
		e.plane_dtypes[p] = pl.dtype;
		e.plane_layouts[p] = pl.layout;
		e.bufs[p] = wmma_ptr(base + 0x100u * p);
		e.row_bytes[p] = pl.row_bytes;
		e.plane_bytes[p] = len;
		e.tile_r[p] = pl.tile_r;
		e.tile_k[p] = pl.tile_k;
		e.expert_stride[p] = stride;
	}
	e.K = K;
	e.R = R;
	e.n_local = n_local;
	return e;
}

uint64_t exl3_addr(const void *p)
{
	return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}

/* {n_pad, halves, codebook, suh dtype, svh dtype} of an operand, in kernel parameter order. */
std::vector<uint64_t> exl3_words(uint64_t n_pad, uint64_t halves, uint32_t flags, PlaneDtype suh_dt,
                                 PlaneDtype svh_dt)
{
	return {n_pad, halves, flags & kExl3CodebookMask, static_cast<uint32_t>(suh_dt),
	        static_cast<uint32_t>(svh_dt)};
}

std::vector<uint64_t> exl3_words(const HipExpertWeight &e)
{
	return exl3_words(e.format_meta[1], e.format_meta[0], e.format_flags, e.plane_dtypes[1],
	                  e.plane_dtypes[2]);
}

std::vector<uint64_t> exl3_words(const HipWeight &w)
{
	return exl3_words(w.format_meta[1], w.format_meta[0], w.format_flags, w.plane_dtypes[1],
	                  w.plane_dtypes[2]);
}

void exl3_append(std::vector<uint64_t> &dst, const std::vector<uint64_t> &src)
{
	dst.insert(dst.end(), src.begin(), src.end());
}

void exl3_append_strides(std::vector<uint64_t> &dst, const HipExpertWeight &e)
{
	dst.push_back(e.expert_stride[0]);
	dst.push_back(e.expert_stride[1]);
	dst.push_back(e.expert_stride[2]);
}

void exl3_append_planes(std::vector<uint64_t> &dst, const HipExpertWeight &e)
{
	dst.push_back(exl3_addr(e.bufs[0]));
	dst.push_back(exl3_addr(e.bufs[1]));
	dst.push_back(exl3_addr(e.bufs[2]));
}

WmmaMoeWorker::~WmmaMoeWorker()
{
	if (shared)
		(void)macrdna_metal_buf_destroy(shared);
	if (mctx)
		macrdna_metal_ctx_destroy(mctx);
}

bool wmma_open_moe_worker(WmmaMoeWorker &w, const std::string &mock_lib_path,
                          const std::string &hsaco_path, GgufFile &gguf, ModelConfig &cfg,
                          uint32_t exp_start, uint32_t exp_end, MatmulPath path)
{
	w.hip = create_hip_backend(mock_lib_path, hsaco_path);
	if (!w.hip || w.hip->set_matmul_path(path) != 0)
		return false;
	ExpertSlice sl{};
	sl.exp_start = exp_start;
	sl.exp_end = exp_end;
	sl.experts_only = true;
	if (w.hip->load_model(gguf, cfg, 0u, cfg.n_layers, false, false, sl) != 0 ||
	    w.hip->alloc_state(32u) != 0)
		return false;
	if (macrdna_metal_ctx_create(&w.mctx) != 0 ||
	    macrdna_metal_hip_alloc(w.mctx, w.hip->hip_alloc_fns(), kWmmaSharedBytes,
	                            MACRDNA_METAL_FLAG_ALLOW_STAGED, &w.shared) != 0)
		return false;
	struct macrdna_metal_buf_info bi{};
	if (macrdna_metal_buf_get_info(w.shared, &bi) != 0)
		return false;
	w.cpu = bi.cpu_ptr;
	return w.cpu != nullptr;
}

/* One layer-0 MoE expert pass over n_tokens routed tokens (the route table is rewritten for n_tokens first). */
int wmma_run_moe(WmmaMoeWorker &w, uint32_t n_tokens, uint32_t top_k, uint32_t n_exp)
{
	write_moe_route(w.cpu, kWmmaRouteOff, n_tokens, top_k, n_exp);
	return w.hip->run_moe_experts_from_shared(0u, n_tokens, w.shared, 0u, kWmmaRouteOff,
	                                          kWmmaOutOff, true);
}

/* hipMalloc calls made by the first MoE pass on a fresh worker (scratch is allocated lazily by that pass). */
int wmma_first_pass_allocs(const std::string &mock_lib_path, const std::string &hsaco_path,
                           mock_hip_state *(*get_state)(), void (*reset_state)(), GgufFile &gguf,
                           ModelConfig &cfg, uint32_t exp_start, uint32_t exp_end, MatmulPath path,
                           uint32_t n_tokens)
{
	reset_state();
	WmmaMoeWorker w;
	if (!wmma_open_moe_worker(w, mock_lib_path, hsaco_path, gguf, cfg, exp_start, exp_end,
	                          path))
		return -1;
	const int before = get_state()->malloc_count;
	if (wmma_run_moe(w, n_tokens, cfg.n_experts_used, cfg.n_experts) != 0)
		return -1;
	return get_state()->malloc_count - before;
}

} /* namespace cinder::hip_mock_test */
