/*
 * Cinder: engine/calibrate_probe_hip.cpp
 *
 * Synthetic R9700 HIP 7 and Thunderbolt 5 host probe executed by
 * `cinder-infer --calibrate-probe` and consumed by `cinder calibrate`:
 *   - Dynamically resolves and dlopen()s libamdhip64.dylib + r9700_ops.hsaco
 *     (-ENODEV when unavailable, zero compile-time ROCm dependency)
 *   - Queries device name and total VRAM
 *   - Measures 64 MiB (or 16 MiB if VRAM < 4 GiB) GDDR6 D2D bandwidth (GB/s)
 *   - Measures production F16 4096x4096 GEMM via HipQuantRegistry
 *   - When probe_tb5 is true, measures zero-copy vs staged TB5 RTT (us) and
 *     16 MiB bulk H2D/D2H bandwidth (GB/s) with strict reverse-order teardown
 */

#include "calibrate_probe.h"

#include "artifact_paths.h"
#include "hip_quant_ops.h"
#include "quant_format.h"

#include <macrdna/metal.h>
#include <macrdna/metal_hip.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace cinder {
namespace {

constexpr hipError_t   kHipSuccess              = 0;
constexpr int          kHipMemcpyHostToDevice   = 1;
constexpr int          kHipMemcpyDeviceToHost   = 2;
constexpr int          kHipMemcpyDeviceToDevice = 3;
constexpr unsigned int kHipStreamNonBlocking    = 1u;
constexpr unsigned int kHipEventDisableTiming   = 2u;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

template <typename FnPtr>
bool load_sym(void *dl, const char *name, FnPtr &out, bool required = true)
{
	void *sym = dlsym(dl, name);
	if (!sym) {
		out = nullptr;
		return !required;
	}
	std::memcpy(&out, &sym, sizeof(out));
	return true;
}

struct HipProbeApi {
	void *dl = nullptr;

	hipError_t (*hipInit)(unsigned int) = nullptr;
	hipError_t (*hipGetDeviceCount)(int *) = nullptr;
	hipError_t (*hipSetDevice)(int) = nullptr;
	hipError_t (*hipDeviceGetName)(char *, int, int) = nullptr;
	hipError_t (*hipMemGetInfo)(size_t *, size_t *) = nullptr;
	const char *(*hipGetErrorName)(hipError_t) = nullptr;

	hipError_t (*hipMalloc)(void **, size_t) = nullptr;
	hipError_t (*hipFree)(void *) = nullptr;
	hipError_t (*hipHostMalloc)(void **, size_t, unsigned int) = nullptr;
	hipError_t (*hipHostGetDevicePointer)(void **, void *, unsigned int) = nullptr;
	hipError_t (*hipHostFree)(void *) = nullptr;

	hipError_t (*hipMemcpyDtoDAsync)(void *, const void *, size_t, hipStream_t) = nullptr;
	hipError_t (*hipMemcpyHtoDAsync)(void *, const void *, size_t, hipStream_t) = nullptr;
	hipError_t (*hipMemcpyDtoHAsync)(void *, const void *, size_t, hipStream_t) = nullptr;
	hipError_t (*hipMemcpyAsync)(void *, const void *, size_t, int, hipStream_t) = nullptr;
	hipError_t (*hipMemsetAsync)(void *, int, size_t, hipStream_t) = nullptr;

	hipError_t (*hipStreamCreate)(hipStream_t *) = nullptr;
	hipError_t (*hipStreamCreateWithFlags)(hipStream_t *, unsigned int) = nullptr;
	hipError_t (*hipStreamDestroy)(hipStream_t) = nullptr;
	hipError_t (*hipStreamSynchronize)(hipStream_t) = nullptr;

	hipError_t (*hipEventCreateWithFlags)(hipEvent_t *, unsigned int) = nullptr;
	hipError_t (*hipEventDestroy)(hipEvent_t) = nullptr;
	hipError_t (*hipEventRecord)(hipEvent_t, hipStream_t) = nullptr;
	hipError_t (*hipEventSynchronize)(hipEvent_t) = nullptr;

	hipError_t (*hipModuleLoad)(hipModule_t *, const char *) = nullptr;
	hipError_t (*hipModuleLoadData)(hipModule_t *, const void *) = nullptr;
	hipError_t (*hipModuleUnload)(hipModule_t) = nullptr;
	hipError_t (*hipModuleGetFunction)(hipFunction_t *, hipModule_t, const char *) = nullptr;
	hipError_t (*hipModuleLaunchKernel)(hipFunction_t,
					    unsigned int, unsigned int, unsigned int,
					    unsigned int, unsigned int, unsigned int,
					    unsigned int, hipStream_t,
					    void **, void **) = nullptr;

	const char *err_str(hipError_t err) const
	{
		if (hipGetErrorName) {
			const char *s = hipGetErrorName(err);
			if (s)
				return s;
		}
		return "hipError";
	}
};

std::string resolve_hip_lib_path(const std::string &explicit_path)
{
	if (!explicit_path.empty())
		return explicit_path;
	if (std::string env = engine::resolve_env_hip_lib(); !env.empty())
		return env;
	if (std::string rel = engine::first_readable(engine::hip_lib_candidates(engine::executable_dir()));
	    !rel.empty())
		return rel;
	const char *macrdna_home = std::getenv("MACRDNA_HOME");
	const char *home         = std::getenv("HOME");
	if (std::string sdk = engine::first_readable(engine::macrdna_hip_lib_candidates(
		    macrdna_home ? macrdna_home : "", home ? home : ""));
	    !sdk.empty())
		return sdk;
	return "libamdhip64.dylib";
}

std::string resolve_hsaco_path(const std::string &explicit_path)
{
	if (!explicit_path.empty())
		return explicit_path;
	if (const char *env = std::getenv("CINDER_HSACO"); env && env[0] != '\0')
		return std::string(env);
	if (std::string rel = engine::first_readable(engine::hsaco_candidates(engine::executable_dir()));
	    !rel.empty())
		return rel;
	return "build/engine/r9700_ops.hsaco";
}

bool read_binary_file(const std::string &path, std::vector<uint8_t> &out)
{
	constexpr std::streamoff kMaxCodeBytes = 64 * 1024 * 1024;
	std::ifstream ifs(path, std::ios::in | std::ios::binary | std::ios::ate);
	if (!ifs.is_open())
		return false;
	const std::streamoff sz = ifs.tellg();
	if (sz <= 0 || sz > kMaxCodeBytes)
		return false;
	out.resize(static_cast<size_t>(sz));
	ifs.seekg(0, std::ios::beg);
	return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

double median_of(std::vector<double> &v)
{
	if (v.empty())
		return 0.0;
	std::sort(v.begin(), v.end());
	const size_t n = v.size();
	if ((n & 1u) != 0u)
		return v[n / 2u];
	return 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

struct ProbeCtx {
	HipProbeApi          api{};
	hipModule_t          module   = nullptr;
	hipStream_t          stream   = nullptr;
	hipEvent_t           sync_ev  = nullptr;
	HipQuantRegistry     quant_reg;
	std::vector<void *>  dev_allocs;
	macrdna_metal_ctx_t *mctx     = nullptr;
	macrdna_metal_buf_t *tb5_buf  = nullptr;

	~ProbeCtx()
	{
		teardown();
	}

	void teardown()
	{
		/* Always drain in-flight stream copies before destroying TB5/device buffers. */
		if (stream)
			(void)sync_stream();
		/* Reset HipQuantRegistry before dev_allocs cleanup so registry-owned buffers are freed once. */
		quant_reg.reset();
		if (tb5_buf) {
			(void)macrdna_metal_buf_destroy(tb5_buf);
			tb5_buf = nullptr;
		}
		for (auto it = dev_allocs.rbegin(); it != dev_allocs.rend(); ++it) {
			if (*it && api.hipFree)
				(void)api.hipFree(*it);
		}
		dev_allocs.clear();
		if (mctx) {
			macrdna_metal_ctx_destroy(mctx);
			mctx = nullptr;
		}
		if (sync_ev && api.hipEventDestroy) {
			(void)api.hipEventDestroy(sync_ev);
			sync_ev = nullptr;
		}
		if (stream && api.hipStreamDestroy) {
			(void)api.hipStreamDestroy(stream);
			stream = nullptr;
		}
		if (module && api.hipModuleUnload) {
			(void)api.hipModuleUnload(module);
			module = nullptr;
		}
		if (api.dl) {
			dlclose(api.dl);
			api.dl = nullptr;
		}
	}

	int alloc_dev(size_t bytes, void *&out_dev)
	{
		out_dev = nullptr;
		if (bytes == 0u)
			bytes = 16u;
		void *ptr = nullptr;
		const hipError_t hrc = api.hipMalloc(&ptr, bytes);
		if (hrc != kHipSuccess || !ptr)
			return -ENOMEM;
		dev_allocs.push_back(ptr);
		out_dev = ptr;
		return 0;
	}

	void free_dev(void *ptr)
	{
		if (!ptr)
			return;
		for (size_t i = dev_allocs.size(); i > 0u; --i) {
			if (dev_allocs[i - 1u] == ptr) {
				dev_allocs.erase(dev_allocs.begin() + static_cast<std::ptrdiff_t>(i - 1u));
				break;
			}
		}
		if (api.hipFree)
			(void)api.hipFree(ptr);
	}

	int sync_stream() const
	{
		if (api.hipStreamSynchronize) {
			const hipError_t hrc = api.hipStreamSynchronize(stream);
			return (hrc == kHipSuccess) ? 0 : -EIO;
		}
		if (sync_ev && api.hipEventRecord && api.hipEventSynchronize) {
			hipError_t hrc = api.hipEventRecord(sync_ev, stream);
			if (hrc == kHipSuccess)
				hrc = api.hipEventSynchronize(sync_ev);
			return (hrc == kHipSuccess) ? 0 : -EIO;
		}
		return -ENOTSUP;
	}

	hipError_t memcpy_d2d(void *dst, const void *src, size_t bytes) const
	{
		if (api.hipMemcpyDtoDAsync)
			return api.hipMemcpyDtoDAsync(dst, src, bytes, stream);
		return api.hipMemcpyAsync(dst, src, bytes, kHipMemcpyDeviceToDevice, stream);
	}

	hipError_t memcpy_h2d(void *dst, const void *src, size_t bytes) const
	{
		if (api.hipMemcpyHtoDAsync)
			return api.hipMemcpyHtoDAsync(dst, src, bytes, stream);
		return api.hipMemcpyAsync(dst, src, bytes, kHipMemcpyHostToDevice, stream);
	}

	hipError_t memcpy_d2h(void *dst, const void *src, size_t bytes) const
	{
		if (api.hipMemcpyDtoHAsync)
			return api.hipMemcpyDtoHAsync(dst, src, bytes, stream);
		return api.hipMemcpyAsync(dst, src, bytes, kHipMemcpyDeviceToHost, stream);
	}

	int alloc_zero_dev(size_t bytes, void *&out_dev)
	{
		int rc = alloc_dev(bytes, out_dev);
		if (rc != 0)
			return rc;
		if (api.hipMemsetAsync) {
			if (api.hipMemsetAsync(out_dev, 0, bytes, stream) != kHipSuccess ||
			    sync_stream() != 0) {
				free_dev(out_dev);
				out_dev = nullptr;
				return -EIO;
			}
			return 0;
		}
		constexpr size_t kZeroChunk = size_t{1} << 20;
		std::vector<uint8_t> zeros(std::min(bytes, kZeroChunk), 0u);
		auto *dst = static_cast<uint8_t *>(out_dev);
		for (size_t off = 0u; off < bytes;) {
			const size_t chunk = std::min(bytes - off, zeros.size());
			if (memcpy_h2d(dst + off, zeros.data(), chunk) != kHipSuccess ||
			    sync_stream() != 0) {
				free_dev(out_dev);
				out_dev = nullptr;
				return -EIO;
			}
			off += chunk;
		}
		return 0;
	}

	int upload_dev(const void *src, size_t bytes, void *&out_dev)
	{
		out_dev = nullptr;
		if (!src || bytes == 0u)
			return -EINVAL;
		void *ptr = nullptr;
		int rc = alloc_dev(bytes, ptr);
		if (rc != 0)
			return rc;
		constexpr size_t kH2DChunkBytes = size_t{128} << 20;
		auto       *dst_b = static_cast<uint8_t *>(ptr);
		const auto *src_b = static_cast<const uint8_t *>(src);
		for (size_t off = 0u; off < bytes;) {
			const size_t chunk = std::min(bytes - off, kH2DChunkBytes);
			if (memcpy_h2d(dst_b + off, src_b + off, chunk) != kHipSuccess ||
			    sync_stream() != 0) {
				(void)sync_stream();
				free_dev(ptr);
				return -EIO;
			}
			off += chunk;
		}
		out_dev = ptr;
		return 0;
	}

	int get_kernel(const char *name, hipFunction_t &out, bool optional) const
	{
		const hipError_t hrc = api.hipModuleGetFunction(&out, module, name);
		if (hrc != kHipSuccess || !out) {
			out = nullptr;
			return optional ? -ENOTSUP : -EINVAL;
		}
		return 0;
	}

	static int get_fn_thunk(void *ctx, const char *name, hipFunction_t &out)
	{
		return static_cast<const ProbeCtx *>(ctx)->get_kernel(name, out, false);
	}

	static int get_optional_fn_thunk(void *ctx, const char *name, hipFunction_t &out)
	{
		return static_cast<const ProbeCtx *>(ctx)->get_kernel(name, out, true);
	}

	static int alloc_upload_thunk(void *ctx, const void *src, size_t nbytes, void *&out_dev)
	{
		return static_cast<ProbeCtx *>(ctx)->upload_dev(src, nbytes, out_dev);
	}

	static int alloc_dev_thunk(void *ctx, size_t nbytes, void *&out_dev)
	{
		return static_cast<ProbeCtx *>(ctx)->alloc_dev(nbytes, out_dev);
	}

	static void free_dev_thunk(void *ctx, void *dev_ptr)
	{
		static_cast<ProbeCtx *>(ctx)->free_dev(dev_ptr);
	}

	static int launch_kernel_thunk(void *ctx,
				       hipFunction_t fn,
				       unsigned int gx, unsigned int gy, unsigned int gz,
				       unsigned int bx, unsigned int by, unsigned int bz,
				       unsigned int shared_bytes,
				       void **params)
	{
		const auto *self = static_cast<const ProbeCtx *>(ctx);
		const hipError_t hrc = self->api.hipModuleLaunchKernel(
			fn, gx, gy, gz, bx, by, bz, shared_bytes, self->stream, params, nullptr);
		return (hrc == kHipSuccess) ? 0 : -EIO;
	}
};

int measure_vram_bw(ProbeCtx &ctx, uint64_t total_vram, bool quick, double &bw_gbps_out, std::string *err)
{
	const size_t bytes =
		(total_vram > 0u && total_vram < (uint64_t{4} << 30)) ? (size_t{16} << 20)
								       : (size_t{64} << 20);
	void *d_src = nullptr;
	void *d_dst = nullptr;
	if (ctx.alloc_zero_dev(bytes, d_src) != 0 || ctx.alloc_zero_dev(bytes, d_dst) != 0) {
		ctx.free_dev(d_dst);
		ctx.free_dev(d_src);
		set_err(err, "hipMalloc failed during VRAM bandwidth probe");
		return -ENOMEM;
	}

	constexpr int kWarmup = 2;
	const int     n_timed = quick ? 4 : 8;
	std::vector<double> samples_s;
	samples_s.reserve(static_cast<size_t>(n_timed));

	int rc = 0;
	for (int i = 0; i < kWarmup + n_timed; ++i) {
		const auto t0 = std::chrono::steady_clock::now();
		if (ctx.memcpy_d2d(d_dst, d_src, bytes) != kHipSuccess || ctx.sync_stream() != 0) {
			set_err(err, "hipMemcpyDtoDAsync failed during VRAM bandwidth probe");
			rc = -EIO;
			break;
		}
		const auto t1 = std::chrono::steady_clock::now();
		if (i >= kWarmup)
			samples_s.push_back(std::chrono::duration<double>(t1 - t0).count());
	}

	ctx.free_dev(d_dst);
	ctx.free_dev(d_src);
	if (rc != 0)
		return rc;

	const double med_s = median_of(samples_s);
	bw_gbps_out        = (med_s > 0.0) ? ((2.0 * static_cast<double>(bytes)) / med_s / 1.0e9) : 0.0;
	return 0;
}

int measure_hip_gemm(ProbeCtx &ctx, bool quick, std::vector<CalibrationGemmPoint> &out, std::string *err)
{
	HipQuantDeviceOps dev_ops{};
	dev_ops.ctx             = &ctx;
	dev_ops.alloc_upload    = &ProbeCtx::alloc_upload_thunk;
	dev_ops.free_dev        = &ProbeCtx::free_dev_thunk;
	dev_ops.alloc_dev       = &ProbeCtx::alloc_dev_thunk;
	dev_ops.get_optional_fn = &ProbeCtx::get_optional_fn_thunk;

	int rc = ctx.quant_reg.load_functions(&ctx, &ProbeCtx::get_fn_thunk, &dev_ops);
	if (rc != 0) {
		set_err(err, "HipQuantRegistry::load_functions failed (" + std::to_string(rc) + ")");
		return rc;
	}

	constexpr uint32_t kN = 4096u;
	constexpr uint32_t kK = 4096u;
	const uint32_t m_max  = quick ? 1024u : 2048u;

	std::vector<uint16_t> w_host(size_t{kN} * kK, 0x3800u); /* 0.5f in IEEE-754 FP16 */
	TensorView tv{};
	tv.type    = GgmlType::F16;
	tv.ndims   = 2u;
	tv.dims[0] = kK;
	tv.dims[1] = kN;
	tv.data    = reinterpret_cast<const uint8_t *>(w_host.data());
	tv.nbytes  = w_host.size() * sizeof(uint16_t);

	const WeightBundle wb = weight_bundle_from_tensor_view(tv);
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes) {
		ctx.quant_reg.reset();
		set_err(err, "weight_bundle_from_tensor_view failed for synthetic F16 probe matrix");
		return -EINVAL;
	}
	rc = ctx.quant_reg.validate_bundle(wb, kK, kN, false);
	if (rc != 0) {
		ctx.quant_reg.reset();
		set_err(err, "HipQuantRegistry::validate_bundle failed (" + std::to_string(rc) + ")");
		return rc;
	}
	rc = ctx.quant_reg.prepare_format(wb.format);
	if (rc != 0) {
		ctx.quant_reg.reset();
		set_err(err, "HipQuantRegistry::prepare_format failed (" + std::to_string(rc) + ")");
		return rc;
	}

	HipWeight w{};
	w.format         = wb.format;
	w.type           = wb.ggml_type;
	w.n_planes       = wb.n_planes;
	w.bits           = wb.bits;
	w.group_size     = wb.group_size;
	w.format_flags   = wb.format_flags;
	w.format_meta[0] = wb.format_meta[0];
	w.format_meta[1] = wb.format_meta[1];
	w.K              = kK;
	w.R              = kN;

	auto release_hip_weight = [&]() {
		for (uint32_t p = 0u; p < kMaxWeightPlanes; ++p) {
			if (w.bufs[p]) {
				ctx.free_dev(w.bufs[p]);
				w.bufs[p] = nullptr;
			}
		}
	};

	for (uint32_t p = 0u; p < wb.n_planes; ++p) {
		const WeightPlane &pl = wb.planes[p];
		uint64_t pbytes       = 0u;
		if (!pl.data || weight_plane_byte_span(pl, kN, false, pbytes) != 0 || pbytes == 0u ||
		    pbytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
			release_hip_weight();
			ctx.quant_reg.reset();
			set_err(err, "invalid synthetic F16 weight plane span");
			return -EINVAL;
		}
		w.plane_dtypes[p]   = pl.dtype;
		w.plane_layouts[p]  = pl.layout;
		w.row_bytes[p]      = pl.row_bytes;
		w.plane_bytes[p]    = static_cast<size_t>(pbytes);
		w.tile_r[p]         = pl.tile_r;
		w.tile_k[p]         = pl.tile_k;
		w.tile_row_phase[p] = pl.tile_row_phase;
		rc = ctx.upload_dev(pl.data, static_cast<size_t>(pbytes), w.bufs[p]);
		if (rc != 0) {
			release_hip_weight();
			ctx.quant_reg.reset();
			set_err(err, "failed uploading synthetic F16 probe matrix");
			return rc;
		}
	}
	std::vector<uint16_t>{}.swap(w_host);

	void *d_x     = nullptr;
	void *d_y     = nullptr;
	void *d_dummy = nullptr;
	if (ctx.alloc_zero_dev(size_t{m_max} * kK * sizeof(float), d_x) != 0 ||
	    ctx.alloc_zero_dev(size_t{m_max} * kN * sizeof(float), d_y) != 0 ||
	    ctx.alloc_zero_dev(16u, d_dummy) != 0) {
		ctx.free_dev(d_dummy);
		ctx.free_dev(d_y);
		ctx.free_dev(d_x);
		release_hip_weight();
		ctx.quant_reg.reset();
		set_err(err, "hipMalloc failed for F16 GEMM probe activations/output");
		return -ENOMEM;
	}

	HipQuantLaunchCtx lc{};
	lc.ctx                     = &ctx;
	lc.dummy_buf               = d_dummy;
	lc.matmul_path             = MatmulPath::Auto;
	lc.fast_prefill_min_tokens = 0u;
	lc.launch_kernel           = &ProbeCtx::launch_kernel_thunk;

	static constexpr uint32_t kFullMs[]  = {1u, 16u, 128u, 256u, 512u, 1024u, 2048u};
	static constexpr uint32_t kQuickMs[] = {1u, 128u, 512u, 1024u};
	const uint32_t           *ms         = quick ? kQuickMs : kFullMs;
	const size_t              n_ms       = quick ? (sizeof(kQuickMs) / sizeof(kQuickMs[0]))
						     : (sizeof(kFullMs) / sizeof(kFullMs[0]));

	constexpr int kWarmup = 2;
	const int     n_timed = quick ? 3 : 6;
	out.clear();
	out.reserve(n_ms);

	for (size_t mi = 0u; mi < n_ms; ++mi) {
		const uint32_t m = ms[mi];
		std::vector<double> samples_s;
		samples_s.reserve(static_cast<size_t>(n_timed));

		for (int it = 0; it < kWarmup + n_timed; ++it) {
			const auto t0 = std::chrono::steady_clock::now();
			rc            = ctx.quant_reg.launch_matmul(lc, d_x, m, w, nullptr, d_y);
			if (rc == 0)
				rc = ctx.sync_stream();
			const auto t1 = std::chrono::steady_clock::now();
			if (rc != 0) {
				set_err(err, "launch_matmul failed at M=" + std::to_string(m) +
						     " (" + std::to_string(rc) + ")");
				break;
			}
			if (it >= kWarmup)
				samples_s.push_back(std::chrono::duration<double>(t1 - t0).count());
		}
		if (rc != 0)
			break;

		const double med_s = median_of(samples_s);
		const double gflops =
			(med_s > 0.0)
				? ((2.0 * static_cast<double>(m) * static_cast<double>(kN) *
				    static_cast<double>(kK)) /
				   med_s / 1.0e9)
				: 0.0;
		out.push_back(CalibrationGemmPoint{m, gflops});
	}

	ctx.free_dev(d_dummy);
	ctx.free_dev(d_y);
	ctx.free_dev(d_x);
	release_hip_weight();
	ctx.quant_reg.reset();
	return rc;
}

int measure_tb5_buf(ProbeCtx &ctx,
		    macrdna_metal_buf_t *buf,
		    void *dev_buf,
		    size_t bulk_bytes,
		    bool quick,
		    double &rtt_us_out,
		    double &h2d_gbps_out,
		    double &d2h_gbps_out,
		    std::string *err)
{
	struct macrdna_metal_buf_info info{};
	int rc = macrdna_metal_buf_get_info(buf, &info);
	if (rc != 0 || !info.cpu_ptr || info.size < bulk_bytes) {
		set_err(err, "macrdna_metal_buf_get_info failed during TB5 probe");
		return (rc != 0) ? rc : -EINVAL;
	}

	/* Use device-address DART GTT DMA (memcpy_d2d) when r9700_gpuva is mapped, matching HipBackend::copy_vram_and_shared. */
	void *shared_gpu_ptr = (info.r9700_gpuva != 0u)
	                               ? reinterpret_cast<void *>(static_cast<uintptr_t>(info.r9700_gpuva))
	                               : nullptr;
	auto copy_shared_to_dev = [&](size_t bytes) -> hipError_t {
		return shared_gpu_ptr ? ctx.memcpy_d2d(dev_buf, shared_gpu_ptr, bytes)
		                      : ctx.memcpy_h2d(dev_buf, info.cpu_ptr, bytes);
	};
	auto copy_dev_to_shared = [&](size_t bytes) -> hipError_t {
		return shared_gpu_ptr ? ctx.memcpy_d2d(shared_gpu_ptr, dev_buf, bytes)
		                      : ctx.memcpy_d2h(info.cpu_ptr, dev_buf, bytes);
	};

	constexpr size_t kRttBytes    = 4096u;
	constexpr int    kRttWarmup   = 4;
	const int        rtt_timed    = quick ? 8 : 16;
	constexpr int    kBulkWarmup  = 2;
	const int        bulk_timed   = quick ? 3 : 6;

	std::vector<double> rtt_us;
	rtt_us.reserve(static_cast<size_t>(rtt_timed));
	for (int i = 0; i < kRttWarmup + rtt_timed; ++i) {
		const auto t0 = std::chrono::steady_clock::now();
		if (macrdna_metal_buf_sync_to_r9700(buf, 0u, kRttBytes) != 0 ||
		    copy_shared_to_dev(kRttBytes) != kHipSuccess ||
		    copy_dev_to_shared(kRttBytes) != kHipSuccess ||
		    ctx.sync_stream() != 0 ||
		    macrdna_metal_buf_sync_to_metal(buf, 0u, kRttBytes) != 0) {
			(void)ctx.sync_stream();
			set_err(err, "TB5 4 KiB RTT probe failed");
			return -EIO;
		}
		const auto t1 = std::chrono::steady_clock::now();
		if (i >= kRttWarmup)
			rtt_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
	}
	rtt_us_out = median_of(rtt_us);

	std::vector<double> h2d_s;
	h2d_s.reserve(static_cast<size_t>(bulk_timed));
	for (int i = 0; i < kBulkWarmup + bulk_timed; ++i) {
		const auto t0 = std::chrono::steady_clock::now();
		if (macrdna_metal_buf_sync_to_r9700(buf, 0u, bulk_bytes) != 0 ||
		    copy_shared_to_dev(bulk_bytes) != kHipSuccess ||
		    ctx.sync_stream() != 0) {
			(void)ctx.sync_stream();
			set_err(err, "TB5 16 MiB H2D probe failed");
			return -EIO;
		}
		const auto t1 = std::chrono::steady_clock::now();
		if (i >= kBulkWarmup)
			h2d_s.push_back(std::chrono::duration<double>(t1 - t0).count());
	}
	const double h2d_med = median_of(h2d_s);
	h2d_gbps_out = (h2d_med > 0.0) ? (static_cast<double>(bulk_bytes) / h2d_med / 1.0e9) : 0.0;

	std::vector<double> d2h_s;
	d2h_s.reserve(static_cast<size_t>(bulk_timed));
	for (int i = 0; i < kBulkWarmup + bulk_timed; ++i) {
		const auto t0 = std::chrono::steady_clock::now();
		if (copy_dev_to_shared(bulk_bytes) != kHipSuccess ||
		    ctx.sync_stream() != 0 ||
		    macrdna_metal_buf_sync_to_metal(buf, 0u, bulk_bytes) != 0) {
			(void)ctx.sync_stream();
			set_err(err, "TB5 16 MiB D2H probe failed");
			return -EIO;
		}
		const auto t1 = std::chrono::steady_clock::now();
		if (i >= kBulkWarmup)
			d2h_s.push_back(std::chrono::duration<double>(t1 - t0).count());
	}
	const double d2h_med = median_of(d2h_s);
	d2h_gbps_out = (d2h_med > 0.0) ? (static_cast<double>(bulk_bytes) / d2h_med / 1.0e9) : 0.0;
	return 0;
}

int measure_tb5_link(ProbeCtx &ctx, bool quick, CalibrationTb5Measurements &tb5_out, std::string *err)
{
	if (!ctx.api.hipHostMalloc || !ctx.api.hipHostGetDevicePointer || !ctx.api.hipHostFree) {
		set_err(err, "HIP host-mapped allocation symbols unavailable for TB5 probe");
		return -ENODEV;
	}

	int rc = macrdna_metal_ctx_create(&ctx.mctx);
	if (rc != 0 || !ctx.mctx) {
		set_err(err, "macrdna_metal_ctx_create failed (" + std::to_string(rc) + ")");
		return (rc != 0) ? rc : -ENODEV;
	}

	struct macrdna_metal_hip_fns hip_fns{};
	hip_fns.host_malloc             = ctx.api.hipHostMalloc;
	hip_fns.host_get_device_pointer = ctx.api.hipHostGetDevicePointer;
	hip_fns.host_free               = ctx.api.hipHostFree;

	constexpr size_t kTb5Bytes = size_t{16} << 20;
	void            *dev_buf   = nullptr;
	if (ctx.alloc_zero_dev(kTb5Bytes, dev_buf) != 0) {
		set_err(err, "hipMalloc(16 MiB) failed during TB5 probe");
		return -ENOMEM;
	}

	tb5_out.measured = true;

	/* Zero-copy probe: destroy zc_buf strictly before allocating staged. */
	rc = macrdna_metal_hip_alloc(ctx.mctx, &hip_fns, kTb5Bytes,
				     MACRDNA_METAL_FLAG_ZERO_COPY_ONLY, &ctx.tb5_buf);
	if (rc == 0 && ctx.tb5_buf) {
		tb5_out.zero_copy_supported = true;
		rc = measure_tb5_buf(ctx, ctx.tb5_buf, dev_buf, kTb5Bytes, quick,
				     tb5_out.zero_copy_rtt_us,
				     tb5_out.zero_copy_h2d_gbps,
				     tb5_out.zero_copy_d2h_gbps,
				     err);
		(void)macrdna_metal_buf_destroy(ctx.tb5_buf);
		ctx.tb5_buf = nullptr;
		if (rc != 0) {
			ctx.free_dev(dev_buf);
			return rc;
		}
	} else {
		tb5_out.zero_copy_supported = false;
	}

	/* Staged probe: destroy st_buf strictly before hipFree(dev_buf) and macrdna_metal_ctx_destroy. */
	rc = macrdna_metal_hip_alloc(ctx.mctx, &hip_fns, kTb5Bytes,
				     MACRDNA_METAL_FLAG_FORCE_STAGED, &ctx.tb5_buf);
	if (rc != 0 || !ctx.tb5_buf) {
		ctx.free_dev(dev_buf);
		set_err(err, "macrdna_metal_hip_alloc(FORCE_STAGED) failed (" + std::to_string(rc) + ")");
		return (rc != 0) ? rc : -ENOMEM;
	}
	rc = measure_tb5_buf(ctx, ctx.tb5_buf, dev_buf, kTb5Bytes, quick,
			     tb5_out.staged_rtt_us,
			     tb5_out.staged_h2d_gbps,
			     tb5_out.staged_d2h_gbps,
			     err);
	(void)macrdna_metal_buf_destroy(ctx.tb5_buf);
	ctx.tb5_buf = nullptr;
	ctx.free_dev(dev_buf);
	macrdna_metal_ctx_destroy(ctx.mctx);
	ctx.mctx = nullptr;
	return rc;
}

} /* namespace */

int run_hip_and_tb5_host_probe(const std::string &hip_lib_path,
			       const std::string &hsaco_path,
			       bool quick,
			       bool probe_tb5,
			       CalibrationHostFingerprint &host_out,
			       CalibrationHipMeasurements &hip_out,
			       CalibrationTb5Measurements &tb5_out,
			       std::string *err)
{
	host_out.hip_present          = false;
	host_out.hip_device_name.clear();
	host_out.hip_vram_total_bytes = 0u;
	hip_out                       = CalibrationHipMeasurements{};
	tb5_out                       = CalibrationTb5Measurements{};

	const std::string resolved_hip = resolve_hip_lib_path(hip_lib_path);
	const std::string resolved_hsaco = resolve_hsaco_path(hsaco_path);

	ProbeCtx ctx;
	ctx.api.dl = dlopen(resolved_hip.c_str(), RTLD_NOW | RTLD_LOCAL);
	if (!ctx.api.dl) {
		const char *dlerr = dlerror();
		set_err(err, "dlopen(" + resolved_hip + ") failed: " +
				     (dlerr ? std::string(dlerr) : std::string("unknown error")));
		return -ENODEV;
	}

	bool ok = true;
	ok &= load_sym(ctx.api.dl, "hipInit",               ctx.api.hipInit);
	ok &= load_sym(ctx.api.dl, "hipGetDeviceCount",     ctx.api.hipGetDeviceCount);
	ok &= load_sym(ctx.api.dl, "hipSetDevice",          ctx.api.hipSetDevice);
	(void)load_sym(ctx.api.dl, "hipDeviceGetName",      ctx.api.hipDeviceGetName, false);
	(void)load_sym(ctx.api.dl, "hipMemGetInfo",         ctx.api.hipMemGetInfo, false);
	(void)load_sym(ctx.api.dl, "hipGetErrorName",       ctx.api.hipGetErrorName, false);
	ok &= load_sym(ctx.api.dl, "hipMalloc",             ctx.api.hipMalloc);
	ok &= load_sym(ctx.api.dl, "hipFree",               ctx.api.hipFree);
	(void)load_sym(ctx.api.dl, "hipHostMalloc",         ctx.api.hipHostMalloc, false);
	(void)load_sym(ctx.api.dl, "hipHostGetDevicePointer", ctx.api.hipHostGetDevicePointer, false);
	(void)load_sym(ctx.api.dl, "hipHostFree",           ctx.api.hipHostFree, false);
	(void)load_sym(ctx.api.dl, "hipMemcpyDtoDAsync",    ctx.api.hipMemcpyDtoDAsync, false);
	(void)load_sym(ctx.api.dl, "hipMemcpyHtoDAsync",    ctx.api.hipMemcpyHtoDAsync, false);
	(void)load_sym(ctx.api.dl, "hipMemcpyDtoHAsync",    ctx.api.hipMemcpyDtoHAsync, false);
	(void)load_sym(ctx.api.dl, "hipMemcpyAsync",        ctx.api.hipMemcpyAsync, false);
	(void)load_sym(ctx.api.dl, "hipMemsetAsync",        ctx.api.hipMemsetAsync, false);
	(void)load_sym(ctx.api.dl, "hipStreamCreateWithFlags", ctx.api.hipStreamCreateWithFlags, false);
	(void)load_sym(ctx.api.dl, "hipStreamCreate",       ctx.api.hipStreamCreate, false);
	ok &= load_sym(ctx.api.dl, "hipStreamDestroy",      ctx.api.hipStreamDestroy);
	(void)load_sym(ctx.api.dl, "hipStreamSynchronize",  ctx.api.hipStreamSynchronize, false);
	(void)load_sym(ctx.api.dl, "hipEventCreateWithFlags", ctx.api.hipEventCreateWithFlags, false);
	(void)load_sym(ctx.api.dl, "hipEventDestroy",       ctx.api.hipEventDestroy, false);
	(void)load_sym(ctx.api.dl, "hipEventRecord",        ctx.api.hipEventRecord, false);
	(void)load_sym(ctx.api.dl, "hipEventSynchronize",   ctx.api.hipEventSynchronize, false);
	(void)load_sym(ctx.api.dl, "hipModuleLoad",         ctx.api.hipModuleLoad, false);
	(void)load_sym(ctx.api.dl, "hipModuleLoadData",     ctx.api.hipModuleLoadData, false);
	ok &= load_sym(ctx.api.dl, "hipModuleUnload",       ctx.api.hipModuleUnload);
	ok &= load_sym(ctx.api.dl, "hipModuleGetFunction",  ctx.api.hipModuleGetFunction);
	ok &= load_sym(ctx.api.dl, "hipModuleLaunchKernel", ctx.api.hipModuleLaunchKernel);

	const bool has_memcpy =
		(ctx.api.hipMemcpyDtoDAsync && ctx.api.hipMemcpyHtoDAsync && ctx.api.hipMemcpyDtoHAsync) ||
		ctx.api.hipMemcpyAsync;
	const bool has_stream_create =
		ctx.api.hipStreamCreateWithFlags || ctx.api.hipStreamCreate;
	const bool has_sync =
		ctx.api.hipStreamSynchronize ||
		(ctx.api.hipEventCreateWithFlags && ctx.api.hipEventDestroy &&
		 ctx.api.hipEventRecord && ctx.api.hipEventSynchronize);
	const bool has_mod_load =
		ctx.api.hipModuleLoad || ctx.api.hipModuleLoadData;

	if (!ok || !has_memcpy || !has_stream_create || !has_sync || !has_mod_load) {
		set_err(err, "missing required HIP runtime symbols in " + resolved_hip);
		return -ENODEV;
	}

	hipError_t hrc = ctx.api.hipInit(0u);
	if (hrc != kHipSuccess) {
		set_err(err, std::string("hipInit(0) failed: ") + ctx.api.err_str(hrc) +
				     " (" + std::to_string(hrc) + ")");
		return -ENODEV;
	}

	int count = 0;
	hrc       = ctx.api.hipGetDeviceCount(&count);
	if (hrc != kHipSuccess || count <= 0) {
		set_err(err, "no HIP device available (rc=" + std::to_string(hrc) +
				     ", count=" + std::to_string(count) + ")");
		return -ENODEV;
	}

	hrc = ctx.api.hipSetDevice(0);
	if (hrc != kHipSuccess) {
		set_err(err, std::string("hipSetDevice(0) failed: ") + ctx.api.err_str(hrc) +
				     " (" + std::to_string(hrc) + ")");
		return -ENODEV;
	}

	if (ctx.api.hipModuleLoad) {
		hrc = ctx.api.hipModuleLoad(&ctx.module, resolved_hsaco.c_str());
	} else {
		std::vector<uint8_t> code_bytes;
		if (!read_binary_file(resolved_hsaco, code_bytes)) {
			set_err(err, "failed reading HSACO '" + resolved_hsaco + "'");
			return -ENODEV;
		}
		hrc = ctx.api.hipModuleLoadData(&ctx.module, code_bytes.data());
	}
	if (hrc != kHipSuccess || !ctx.module) {
		set_err(err, "hipModuleLoad(" + resolved_hsaco + ") failed: " +
				     ctx.api.err_str(hrc) + " (" + std::to_string(hrc) + ")");
		return -ENODEV;
	}

	if (ctx.api.hipStreamCreateWithFlags)
		hrc = ctx.api.hipStreamCreateWithFlags(&ctx.stream, kHipStreamNonBlocking);
	else
		hrc = ctx.api.hipStreamCreate(&ctx.stream);
	if (hrc != kHipSuccess || !ctx.stream) {
		set_err(err, "hipStreamCreate failed (" + std::to_string(hrc) + ")");
		return -ENODEV;
	}
	if (!ctx.api.hipStreamSynchronize) {
		hrc = ctx.api.hipEventCreateWithFlags(&ctx.sync_ev, kHipEventDisableTiming);
		if (hrc != kHipSuccess || !ctx.sync_ev) {
			set_err(err, "hipEventCreateWithFlags failed (" + std::to_string(hrc) + ")");
			return -ENODEV;
		}
	}

	char dev_name_buf[128];
	std::memset(dev_name_buf, 0, sizeof(dev_name_buf));
	std::string dev_name = "AMD GPU (HIP)";
	if (ctx.api.hipDeviceGetName &&
	    ctx.api.hipDeviceGetName(dev_name_buf, static_cast<int>(sizeof(dev_name_buf)), 0) == kHipSuccess &&
	    dev_name_buf[0] != '\0') {
		dev_name = dev_name_buf;
	}

	uint64_t total_vram = 0u;
	if (ctx.api.hipMemGetInfo) {
		size_t free_b  = 0u;
		size_t total_b = 0u;
		if (ctx.api.hipMemGetInfo(&free_b, &total_b) == kHipSuccess)
			total_vram = static_cast<uint64_t>(total_b);
	}

	host_out.hip_present          = true;
	host_out.hip_vram_total_bytes = total_vram;
	host_out.hip_device_name      = dev_name;

	int rc = measure_vram_bw(ctx, total_vram, quick, hip_out.vram_bw_gbps, err);
	if (rc != 0)
		return rc;

	rc = measure_hip_gemm(ctx, quick, hip_out.gemm_gflops, err);
	if (rc != 0)
		return rc;

	if (probe_tb5) {
		rc = measure_tb5_link(ctx, quick, tb5_out, err);
		if (rc != 0)
			return rc;
	}

	return 0;
}

} /* namespace cinder */
