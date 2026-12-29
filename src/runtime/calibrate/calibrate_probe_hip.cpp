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

#include "runtime/calibrate/calibrate_probe.h"

#include "backend/hip/quant/hip_quant_ops.h"
#include "backend/hip/hip_runtime.h"
#include "backend/metal/metal_runtime.h"
#include "quant/quant_format.h"

#include <macrdna/metal.h>
#include <macrdna/metal_hip.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cinder
{
namespace
{

constexpr int kHipMemcpyHostToDevice = 1;
constexpr int kHipMemcpyDeviceToHost = 2;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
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
	HipRuntime rt;
	HipQuantRegistry quant_reg;
	std::vector<void *> dev_allocs;
	macrdna_metal_ctx_t *mctx = nullptr;
	bool mctx_owned = false;
	macrdna_metal_buf_t *tb5_buf = nullptr;

	~ProbeCtx()
	{
		teardown();
	}

	void teardown()
	{
		/* Always drain in-flight stream copies before destroying TB5/device buffers. */
		if (rt.ready())
			(void)sync_stream();
		/* Reset HipQuantRegistry before dev_allocs cleanup so registry-owned buffers are freed once. */
		quant_reg.reset();
		if (tb5_buf) {
			(void)macrdna_metal_buf_destroy(tb5_buf);
			tb5_buf = nullptr;
		}
		for (auto it = dev_allocs.rbegin(); it != dev_allocs.rend(); ++it) {
			void *p = *it;
			if (p)
				rt.free_device(p);
		}
		dev_allocs.clear();
		if (mctx) {
			if (mctx_owned)
				macrdna_metal_ctx_destroy(mctx);
			mctx = nullptr;
			mctx_owned = false;
		}
		rt.shutdown();
	}

	int alloc_dev(size_t bytes, void *&out_dev)
	{
		out_dev = nullptr;
		if (bytes == 0u)
			bytes = 16u;
		void *ptr = nullptr;
		if (rt.malloc_device(&ptr, bytes, nullptr) != 0 || !ptr)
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
				dev_allocs.erase(dev_allocs.begin() +
				                 static_cast<std::ptrdiff_t>(i - 1u));
				break;
			}
		}
		rt.free_device(ptr);
	}

	int sync_stream() const
	{
		return rt.sync_stream(nullptr, nullptr);
	}

	int memcpy_d2d(void *dst, const void *src, size_t bytes) const
	{
		return rt.copy_d2d(dst, src, bytes, nullptr, nullptr);
	}

	int memcpy_h2d(void *dst, const void *src, size_t bytes) const
	{
		const HipRuntimeApi &api = rt.api();
		void *const s = rt.stream();
		int hrc = -1;
		if (api.hipMemcpyHtoDAsync)
			hrc = api.hipMemcpyHtoDAsync(dst, src, bytes, s);
		else if (api.hipMemcpyAsync)
			hrc = api.hipMemcpyAsync(dst, src, bytes, kHipMemcpyHostToDevice, s);
		return (hrc == 0) ? 0 : -EIO;
	}

	int memcpy_d2h(void *dst, const void *src, size_t bytes) const
	{
		const HipRuntimeApi &api = rt.api();
		void *const s = rt.stream();
		int hrc = -1;
		if (api.hipMemcpyDtoHAsync)
			hrc = api.hipMemcpyDtoHAsync(dst, src, bytes, s);
		else if (api.hipMemcpyAsync)
			hrc = api.hipMemcpyAsync(dst, src, bytes, kHipMemcpyDeviceToHost, s);
		return (hrc == 0) ? 0 : -EIO;
	}

	int alloc_zero_dev(size_t bytes, void *&out_dev)
	{
		int rc = alloc_dev(bytes, out_dev);
		if (rc != 0)
			return rc;
		if (rt.api().hipMemsetAsync) {
			if (rt.memset_async(out_dev, 0, bytes, nullptr, nullptr) != 0 ||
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
			if (rt.copy_h2d_chunked(dst + off, zeros.data(), chunk, nullptr, nullptr) !=
			    0) {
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
		if (rt.copy_h2d_chunked(ptr, src, bytes, nullptr, nullptr) != 0) {
			free_dev(ptr);
			return -EIO;
		}
		out_dev = ptr;
		return 0;
	}

	int get_kernel(const char *name, hipFunction_t &out, bool optional) const
	{
		if (rt.get_function(name, &out, nullptr) != 0 || !out) {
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

	static int launch_kernel_thunk(void *ctx, hipFunction_t fn, unsigned int gx,
	                               unsigned int gy, unsigned int gz, unsigned int bx,
	                               unsigned int by, unsigned int bz, unsigned int shared_bytes,
	                               void **params)
	{
		return static_cast<const ProbeCtx *>(ctx)->rt.launch_kernel(
			fn, gx, gy, gz, bx, by, bz, shared_bytes, params, nullptr, nullptr);
	}
};

int measure_vram_bw(ProbeCtx &ctx, uint64_t total_vram, bool quick, double &bw_gbps_out,
                    std::string *err)
{
	const size_t bytes = (total_vram > 0u && total_vram < (uint64_t{4} << 30))
	                             ? (size_t{16} << 20)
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
	const int n_timed = quick ? 4 : 8;
	std::vector<double> samples_s;
	samples_s.reserve(static_cast<size_t>(n_timed));

	int rc = 0;
	for (int i = 0; i < kWarmup + n_timed; ++i) {
		const auto t0 = std::chrono::steady_clock::now();
		if (ctx.memcpy_d2d(d_dst, d_src, bytes) != 0 || ctx.sync_stream() != 0) {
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
	bw_gbps_out = (med_s > 0.0) ? ((2.0 * static_cast<double>(bytes)) / med_s / 1.0e9) : 0.0;
	return 0;
}

int measure_hip_gemm(ProbeCtx &ctx, bool quick, std::vector<CalibrationGemmPoint> &out,
                     std::string *err)
{
	HipQuantDeviceOps dev_ops{};
	dev_ops.ctx = &ctx;
	dev_ops.alloc_upload = &ProbeCtx::alloc_upload_thunk;
	dev_ops.free_dev = &ProbeCtx::free_dev_thunk;
	dev_ops.alloc_dev = &ProbeCtx::alloc_dev_thunk;
	dev_ops.get_optional_fn = &ProbeCtx::get_optional_fn_thunk;

	int rc = ctx.quant_reg.load_functions(&ctx, &ProbeCtx::get_fn_thunk, &dev_ops);
	if (rc != 0) {
		set_err(err,
		        "HipQuantRegistry::load_functions failed (" + std::to_string(rc) + ")");
		return rc;
	}

	constexpr uint32_t kN = 4096u;
	constexpr uint32_t kK = 4096u;
	const uint32_t m_max = quick ? 1024u : 2048u;

	std::vector<uint16_t> w_host(size_t{kN} * kK, 0x3800u); /* 0.5f in IEEE-754 FP16 */
	TensorView tv{};
	tv.type = GgmlType::F16;
	tv.ndims = 2u;
	tv.dims[0] = kK;
	tv.dims[1] = kN;
	tv.data = reinterpret_cast<const uint8_t *>(w_host.data());
	tv.nbytes = w_host.size() * sizeof(uint16_t);

	const WeightBundle wb = weight_bundle_from_tensor_view(tv);
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes) {
		ctx.quant_reg.reset();
		set_err(err,
		        "weight_bundle_from_tensor_view failed for synthetic F16 probe matrix");
		return -EINVAL;
	}
	rc = ctx.quant_reg.validate_bundle(wb, kK, kN, false);
	if (rc != 0) {
		ctx.quant_reg.reset();
		set_err(err,
		        "HipQuantRegistry::validate_bundle failed (" + std::to_string(rc) + ")");
		return rc;
	}
	rc = ctx.quant_reg.prepare_format(wb.format);
	if (rc != 0) {
		ctx.quant_reg.reset();
		set_err(err,
		        "HipQuantRegistry::prepare_format failed (" + std::to_string(rc) + ")");
		return rc;
	}

	HipWeight w{};
	w.format = wb.format;
	w.type = wb.ggml_type;
	w.n_planes = wb.n_planes;
	w.bits = wb.bits;
	w.group_size = wb.group_size;
	w.format_flags = wb.format_flags;
	w.format_meta[0] = wb.format_meta[0];
	w.format_meta[1] = wb.format_meta[1];
	w.K = kK;
	w.R = kN;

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
		uint64_t pbytes = 0u;
		if (!pl.data || weight_plane_byte_span(pl, kN, false, pbytes) != 0 ||
		    pbytes == 0u ||
		    pbytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
			release_hip_weight();
			ctx.quant_reg.reset();
			set_err(err, "invalid synthetic F16 weight plane span");
			return -EINVAL;
		}
		w.plane_dtypes[p] = pl.dtype;
		w.plane_layouts[p] = pl.layout;
		w.row_bytes[p] = pl.row_bytes;
		w.plane_bytes[p] = static_cast<size_t>(pbytes);
		w.tile_r[p] = pl.tile_r;
		w.tile_k[p] = pl.tile_k;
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

	void *d_x = nullptr;
	void *d_y = nullptr;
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
	lc.ctx = &ctx;
	lc.dummy_buf = d_dummy;
	lc.matmul_path = MatmulPath::Auto;
	lc.fast_prefill_min_tokens = 0u;
	lc.launch_kernel = &ProbeCtx::launch_kernel_thunk;

	static constexpr uint32_t kFullMs[] = {1u, 16u, 128u, 256u, 512u, 1024u, 2048u};
	static constexpr uint32_t kQuickMs[] = {1u, 128u, 512u, 1024u};
	const uint32_t *ms = quick ? kQuickMs : kFullMs;
	const size_t n_ms = quick ? (sizeof(kQuickMs) / sizeof(kQuickMs[0]))
	                          : (sizeof(kFullMs) / sizeof(kFullMs[0]));

	constexpr int kWarmup = 2;
	const int n_timed = quick ? 3 : 6;
	out.clear();
	out.reserve(n_ms);

	for (size_t mi = 0u; mi < n_ms; ++mi) {
		const uint32_t m = ms[mi];
		std::vector<double> samples_s;
		samples_s.reserve(static_cast<size_t>(n_timed));

		for (int it = 0; it < kWarmup + n_timed; ++it) {
			const auto t0 = std::chrono::steady_clock::now();
			rc = ctx.quant_reg.launch_matmul(lc, d_x, m, w, nullptr, d_y);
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
			(med_s > 0.0) ? ((2.0 * static_cast<double>(m) * static_cast<double>(kN) *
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

int measure_tb5_buf(ProbeCtx &ctx, macrdna_metal_buf_t *buf, void *dev_buf, size_t bulk_bytes,
                    bool quick, double &rtt_us_out, double &h2d_gbps_out, double &d2h_gbps_out,
                    std::string *err)
{
	struct macrdna_metal_buf_info info = {};
	int rc = macrdna_metal_buf_get_info(buf, &info);
	if (rc != 0 || !info.cpu_ptr || info.size < bulk_bytes) {
		set_err(err, "macrdna_metal_buf_get_info failed during TB5 probe");
		return (rc != 0) ? rc : -EINVAL;
	}

	/* Use device-address DART GTT DMA (memcpy_d2d) when r9700_gpuva is mapped, matching HipBackend::copy_vram_and_shared. */
	void *shared_gpu_ptr =
		(info.r9700_gpuva != 0u)
			? reinterpret_cast<void *>(static_cast<uintptr_t>(info.r9700_gpuva))
			: nullptr;
	auto copy_shared_to_dev = [&](size_t bytes) -> int {
		return shared_gpu_ptr ? ctx.memcpy_d2d(dev_buf, shared_gpu_ptr, bytes)
		                      : ctx.memcpy_h2d(dev_buf, info.cpu_ptr, bytes);
	};
	auto copy_dev_to_shared = [&](size_t bytes) -> int {
		return shared_gpu_ptr ? ctx.memcpy_d2d(shared_gpu_ptr, dev_buf, bytes)
		                      : ctx.memcpy_d2h(info.cpu_ptr, dev_buf, bytes);
	};

	constexpr size_t kRttBytes = 4096u;
	constexpr int kRttWarmup = 4;
	const int rtt_timed = quick ? 8 : 16;
	constexpr int kBulkWarmup = 2;
	const int bulk_timed = quick ? 3 : 6;

	std::vector<double> rtt_us;
	rtt_us.reserve(static_cast<size_t>(rtt_timed));
	for (int i = 0; i < kRttWarmup + rtt_timed; ++i) {
		const auto t0 = std::chrono::steady_clock::now();
		if (macrdna_metal_buf_sync_to_r9700(buf, 0u, kRttBytes) != 0 ||
		    copy_shared_to_dev(kRttBytes) != 0 || copy_dev_to_shared(kRttBytes) != 0 ||
		    ctx.sync_stream() != 0 ||
		    macrdna_metal_buf_sync_to_metal(buf, 0u, kRttBytes) != 0) {
			(void)ctx.sync_stream();
			set_err(err, "TB5 4 KiB RTT probe failed");
			return -EIO;
		}
		const auto t1 = std::chrono::steady_clock::now();
		if (i >= kRttWarmup)
			rtt_us.push_back(
				std::chrono::duration<double, std::micro>(t1 - t0).count());
	}
	rtt_us_out = median_of(rtt_us);

	std::vector<double> h2d_s;
	h2d_s.reserve(static_cast<size_t>(bulk_timed));
	for (int i = 0; i < kBulkWarmup + bulk_timed; ++i) {
		const auto t0 = std::chrono::steady_clock::now();
		if (macrdna_metal_buf_sync_to_r9700(buf, 0u, bulk_bytes) != 0 ||
		    copy_shared_to_dev(bulk_bytes) != 0 || ctx.sync_stream() != 0) {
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
		if (copy_dev_to_shared(bulk_bytes) != 0 || ctx.sync_stream() != 0 ||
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

int measure_tb5_link(ProbeCtx &ctx, bool quick, CalibrationTb5Measurements &tb5_out,
                     std::string *err)
{
	const HipRuntimeApi &api = ctx.rt.api();
	if (!api.hipHostMalloc || !api.hipHostGetDevicePointer || !api.hipHostFree) {
		set_err(err, "HIP host-mapped allocation symbols unavailable for TB5 probe");
		return -ENODEV;
	}

	int rc = create_or_borrow_metal_ctx(nullptr, &ctx.mctx, &ctx.mctx_owned, err);
	if (rc != 0 || !ctx.mctx)
		return (rc != 0) ? rc : -ENODEV;

	struct macrdna_metal_hip_fns hip_fns = {};
	hip_fns.host_malloc = api.hipHostMalloc;
	hip_fns.host_get_device_pointer = api.hipHostGetDevicePointer;
	hip_fns.host_free = api.hipHostFree;

	constexpr size_t kTb5Bytes = size_t{16} << 20;
	void *dev_buf = nullptr;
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
		                     tb5_out.zero_copy_rtt_us, tb5_out.zero_copy_h2d_gbps,
		                     tb5_out.zero_copy_d2h_gbps, err);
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
	rc = macrdna_metal_hip_alloc(ctx.mctx, &hip_fns, kTb5Bytes, MACRDNA_METAL_FLAG_FORCE_STAGED,
	                             &ctx.tb5_buf);
	if (rc != 0 || !ctx.tb5_buf) {
		ctx.free_dev(dev_buf);
		set_err(err, "macrdna_metal_hip_alloc(FORCE_STAGED) failed (" + std::to_string(rc) +
		                     ")");
		return (rc != 0) ? rc : -ENOMEM;
	}
	rc = measure_tb5_buf(ctx, ctx.tb5_buf, dev_buf, kTb5Bytes, quick, tb5_out.staged_rtt_us,
	                     tb5_out.staged_h2d_gbps, tb5_out.staged_d2h_gbps, err);
	(void)macrdna_metal_buf_destroy(ctx.tb5_buf);
	ctx.tb5_buf = nullptr;
	ctx.free_dev(dev_buf);
	if (ctx.mctx_owned && ctx.mctx)
		macrdna_metal_ctx_destroy(ctx.mctx);
	ctx.mctx = nullptr;
	ctx.mctx_owned = false;
	return rc;
}

} /* namespace */

int run_hip_and_tb5_host_probe(const std::string &hip_lib_path, const std::string &hsaco_path,
                               bool quick, bool probe_tb5, CalibrationHostFingerprint &host_out,
                               CalibrationHipMeasurements &hip_out,
                               CalibrationTb5Measurements &tb5_out, std::string *err)
{
	host_out.hip_present = false;
	host_out.hip_device_name.clear();
	host_out.hip_vram_total_bytes = 0u;
	hip_out = CalibrationHipMeasurements{};
	tb5_out = CalibrationTb5Measurements{};

	ProbeCtx ctx;
	HipRuntimeConfig rcfg{};
	rcfg.flavor = GpuRuntimeFlavor::Hip;
	rcfg.lib_path = hip_lib_path;
	rcfg.module_path = hsaco_path;
	rcfg.require_memset = false;
	rcfg.load_module = true;

	int rc = ctx.rt.init(rcfg, err);
	if (rc != 0)
		return -ENODEV;

	const uint64_t total_vram = ctx.rt.total_vram_bytes();
	host_out.hip_present = true;
	host_out.hip_vram_total_bytes = total_vram;
	host_out.hip_device_name = ctx.rt.device_name();

	rc = measure_vram_bw(ctx, total_vram, quick, hip_out.vram_bw_gbps, err);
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
