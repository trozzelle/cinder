/*
 * Cinder: engine/calibrate_probe_metal.mm
 *
 * Metal 4 / Metal 3.1 host calibration probe (-fno-objc-arc, explicit
 * @autoreleasepool, manual retain/release):
 *   - Populates host CPU/RAM/OS fingerprint and live MTLDevice properties
 *   - Measures MTLBlitCommandEncoder shared-memory copy bandwidth (GB/s)
 *   - Measures production F16 4096x4096 GEMM throughput across batch M sizes
 *     via MetalQuantRegistry (WMMA and, when available, Metal 4 MPP)
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "artifact_paths.h"
#include "calibrate_probe.h"
#include "ggml_dequant.h"
#include "metal_ops_embedded.inc"
#include "metal_quant_ops.h"
#include "quant_format.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

namespace cinder
{
namespace
{

constexpr uint32_t kGemmK = 4096u;
constexpr uint32_t kGemmN = 4096u;
constexpr int kBwWarmup = 2;
constexpr int kGemmWarmup = 2;
constexpr double kMinSeconds = 1.0e-12;

struct MctxGuard {
	macrdna_metal_ctx_t *ctx = nullptr;
	MctxGuard() = default;
	explicit MctxGuard(macrdna_metal_ctx_t *c) : ctx(c) {}
	MctxGuard(const MctxGuard &) = delete;
	MctxGuard &operator=(const MctxGuard &) = delete;
	~MctxGuard()
	{
		if (ctx != nullptr) {
			macrdna_metal_ctx_destroy(ctx);
			ctx = nullptr;
		}
	}
};

template <typename T> struct MtlRef {
	T ptr = nil;
	MtlRef() = default;
	explicit MtlRef(T p) : ptr(p) {}
	MtlRef(const MtlRef &) = delete;
	MtlRef &operator=(const MtlRef &) = delete;
	~MtlRef()
	{
		reset();
	}

	void reset(T next = nil)
	{
		if (ptr != nil)
			[ptr release];
		ptr = next;
	}

	T get() const
	{
		return ptr;
	}
	explicit operator bool() const
	{
		return ptr != nil;
	}
};

struct MetalWeightGuard {
	MetalWeight &w;
	~MetalWeightGuard()
	{
		w.release();
	}
};

bool ends_with(const std::string &s, const char *suffix)
{
	const size_t n = std::strlen(suffix);
	return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

double median_seconds(std::vector<double> &samples)
{
	if (samples.empty())
		return 0.0;
	std::sort(samples.begin(), samples.end());
	const size_t n = samples.size();
	if ((n % 2u) != 0u)
		return samples[n / 2u];
	return 0.5 * (samples[n / 2u - 1u] + samples[n / 2u]);
}

std::string ns_error_desc(NSError *err, const char *fallback)
{
	if (err == nil)
		return fallback;
	const char *s = [[err localizedDescription] UTF8String];
	return (s != nullptr) ? std::string(s) : std::string(fallback);
}

id<MTLLibrary> retain_library_from_url(id<MTLDevice> dev, const std::string &path,
                                       std::string *err_out)
{
	NSString *ns_path = [[NSString alloc] initWithUTF8String:path.c_str()];
	if (ns_path == nil) {
		if (err_out)
			*err_out = "invalid library path";
		return nil;
	}
	NSURL *url = [NSURL fileURLWithPath:ns_path];
	[ns_path release];
	if (url == nil) {
		if (err_out)
			*err_out = "failed creating file URL for " + path;
		return nil;
	}
	NSError *ns_err = nil;
	id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&ns_err];
	if (lib == nil && err_out)
		*err_out = "loading " + path +
		           " failed: " + ns_error_desc(ns_err, "metallib load failed");
	return lib;
}

id<MTLLibrary> retain_embedded_metal_library(id<MTLDevice> dev, std::string *err_out)
{
	NSString *ns_src = [[NSString alloc]
		initWithBytes:reinterpret_cast<const char *>(kEmbeddedMetalOpsSource)
		       length:static_cast<NSUInteger>(sizeof(kEmbeddedMetalOpsSource) - 1u)
		     encoding:NSUTF8StringEncoding];
	if (ns_src == nil) {
		if (err_out)
			*err_out = "failed allocating embedded Metal source string";
		return nil;
	}
	MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
	opts.languageVersion = MTLLanguageVersion3_1;
	NSError *ns_err = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:ns_src options:opts error:&ns_err];
	[opts release];
	[ns_src release];
	if (lib == nil && err_out)
		*err_out = "compiling embedded metal_ops.metal failed: " +
		           ns_error_desc(ns_err, "Metal compile failed");
	return lib;
}

id<MTLLibrary> load_primary_metal_library(id<MTLDevice> dev, std::string *err_out)
{
	const char *env_path = std::getenv("CINDER_METAL_KERNELS_PATH");
	if (env_path != nullptr && env_path[0] != '\0') {
		const std::string p(env_path);
		if (ends_with(p, ".metallib"))
			return retain_library_from_url(dev, p, err_out);
	}

	const std::string exe_dir = engine::executable_dir();
	for (const std::string &p : engine::metallib_candidates(exe_dir, "metal_ops.metallib")) {
		if (::access(p.c_str(), R_OK) != 0)
			continue;
		id<MTLLibrary> lib = retain_library_from_url(dev, p, nullptr);
		if (lib != nil)
			return lib;
	}

	return retain_embedded_metal_library(dev, err_out);
}

id<MTLLibrary> load_optional_metal4_library(id<MTLDevice> dev)
{
	std::vector<std::string> candidates;
	const char *env_path = std::getenv("CINDER_METAL4_METALLIB");
	if (env_path != nullptr && env_path[0] != '\0')
		candidates.emplace_back(env_path);
	else
		candidates = engine::metallib_candidates(engine::executable_dir(),
		                                         "metal4_ops.metallib");

	for (const std::string &p : candidates) {
		if (::access(p.c_str(), R_OK) != 0)
			continue;
		id<MTLLibrary> lib = retain_library_from_url(dev, p, nullptr);
		if (lib != nil)
			return lib;
	}
	return nil;
}

} /* namespace */

bool probe_metal4_apple10_support()
{
	macrdna_metal_ctx_t *mctx = nullptr;
	if (macrdna_metal_ctx_create(&mctx) != 0 || mctx == nullptr) {
		if (mctx != nullptr)
			macrdna_metal_ctx_destroy(mctx);
		return false;
	}
	MctxGuard mctx_guard(mctx);
	bool supported = false;
	@autoreleasepool {
		void *raw_dev = macrdna_metal_ctx_mtl_device(mctx);
		if (raw_dev != nullptr) {
			id<MTLDevice> dev = (__bridge id<MTLDevice>)raw_dev;
#if defined(__MAC_26_0)
			if (@available(macOS 26.0, *))
				supported = [dev supportsFamily:MTLGPUFamilyApple10];
#else
			(void)dev;
#endif
		}
	}
	return supported;
}

int run_metal_host_probe(bool quick, CalibrationHostFingerprint &host_out,
                         CalibrationMetalMeasurements &out, std::string *err)
{
	if (err != nullptr)
		err->clear();
	out = CalibrationMetalMeasurements{};

	auto set_err = [&](const std::string &msg) {
		if (err != nullptr)
			*err = msg;
	};

	macrdna_metal_ctx_t *mctx = nullptr;
	int rc = macrdna_metal_ctx_create(&mctx);
	if (rc != 0 || mctx == nullptr) {
		if (mctx != nullptr)
			macrdna_metal_ctx_destroy(mctx);
		set_err("macrdna_metal_ctx_create failed");
		return (rc != 0) ? rc : -ENODEV;
	}
	MctxGuard mctx_guard(mctx);

	struct macrdna_metal_device_info dinfo;
	std::memset(&dinfo, 0, sizeof(dinfo));
	rc = macrdna_metal_get_device_info(mctx, &dinfo);
	if (rc != 0) {
		set_err("macrdna_metal_get_device_info failed");
		return (rc < 0) ? rc : -ENODEV;
	}
	dinfo.name[sizeof(dinfo.name) - 1u] = '\0';

	host_out = detect_local_host_fingerprint(false, "", 0u, 0u);
	host_out.metal_probed = true;
	host_out.metal_device = dinfo.name;
	host_out.metal_ws_bytes = dinfo.recommended_max_working_set_bytes;
	/* Only Apple10 GPUs on macOS 26+ support MetalBackend's Metal 4 MPP companion library. */
	host_out.supports_metal4 = false;

	@autoreleasepool {
		void *raw_dev = macrdna_metal_ctx_mtl_device(mctx);
		void *raw_queue = macrdna_metal_ctx_mtl_queue(mctx);
		if (raw_dev == nullptr || raw_queue == nullptr) {
			set_err("macrdna_metal_ctx missing Metal device or command queue");
			return -ENODEV;
		}
		id<MTLDevice> dev = (__bridge id<MTLDevice>)raw_dev;
		id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)raw_queue;

#if defined(__MAC_26_0)
		if (@available(macOS 26.0, *)) {
			if ([dev supportsFamily:MTLGPUFamilyApple10])
				host_out.supports_metal4 = true;
		}
#endif

		/* 1. Shared-memory blit bandwidth probe */
		const size_t copy_bytes = (dinfo.recommended_max_working_set_bytes > 0u &&
		                           dinfo.recommended_max_working_set_bytes < (4ull << 30))
		                                  ? (16ull << 20)
		                                  : (64ull << 20);
		{
			MtlRef<id<MTLBuffer>> bw_src([dev
				newBufferWithLength:static_cast<NSUInteger>(copy_bytes)
					    options:MTLResourceStorageModeShared]);
			MtlRef<id<MTLBuffer>> bw_dst([dev
				newBufferWithLength:static_cast<NSUInteger>(copy_bytes)
					    options:MTLResourceStorageModeShared]);
			if (!bw_src || !bw_dst) {
				set_err("Failed to allocate Metal shared buffers for bandwidth "
				        "probe");
				return -ENOMEM;
			}
			std::memset([bw_src.get() contents], 0x5A, copy_bytes);
			std::memset([bw_dst.get() contents], 0x00, copy_bytes);

			const int bw_iters = quick ? 4 : 8;
			std::vector<double> bw_samples;
			bw_samples.reserve(static_cast<size_t>(bw_iters));
			for (int i = 0; i < kBwWarmup + bw_iters; i++) {
				double elapsed_s = 0.0;
				int cb_rc = 0;
				std::string cb_err;
				@autoreleasepool {
					id<MTLCommandBuffer> cb = [queue commandBuffer];
					if (cb == nil) {
						cb_rc = -EIO;
						cb_err = "MTLCommandQueue commandBuffer returned "
							 "nil";
					} else {
						id<MTLBlitCommandEncoder> blit =
							[cb blitCommandEncoder];
						if (blit == nil) {
							cb_rc = -EIO;
							cb_err = "MTLCommandBuffer "
								 "blitCommandEncoder returned nil";
						} else {
							[blit copyFromBuffer:bw_src.get()
								     sourceOffset:0u
									 toBuffer:bw_dst.get()
								destinationOffset:0u
									     size:static_cast<
											  NSUInteger>(
											  copy_bytes)];
							[blit endEncoding];
							const auto t0 =
								std::chrono::steady_clock::now();
							[cb commit];
							[cb waitUntilCompleted];
							const auto t1 =
								std::chrono::steady_clock::now();
							if ([cb status] !=
							    MTLCommandBufferStatusCompleted) {
								cb_rc = -EIO;
								cb_err = "Metal blit probe "
								         "failed: " +
								         ns_error_desc(
										 [cb error],
										 "command buffer "
										 "error");
							} else {
								elapsed_s = std::chrono::duration<
										    double>(t1 - t0)
								                    .count();
							}
						}
					}
				}
				if (cb_rc != 0) {
					set_err(cb_err);
					return cb_rc;
				}
				if (i >= kBwWarmup)
					bw_samples.push_back(elapsed_s);
			}
			const double bw_med = std::max(median_seconds(bw_samples), kMinSeconds);
			out.mem_bw_gbps = (2.0 * static_cast<double>(copy_bytes)) / bw_med / 1.0e9;
		}

		/* 2. Production F16 4096x4096 GEMM sweep via MetalQuantRegistry */
		std::string lib_err;
		MtlRef<id<MTLLibrary>> lib(load_primary_metal_library(dev, &lib_err));
		if (!lib) {
			set_err(lib_err.empty() ? "Failed loading primary Metal library" : lib_err);
			return -ENOENT;
		}

		MtlRef<id<MTLLibrary>> metal4_lib(
			host_out.supports_metal4 ? load_optional_metal4_library(dev) : nil);

		MetalQuantRegistry quant_reg;
		rc = quant_reg.init_pipelines(dev, lib.get(), metal4_lib.get());
		if (rc != 0 && metal4_lib) {
			metal4_lib.reset();
			rc = quant_reg.init_pipelines(dev, lib.get(), nil);
		}
		if (rc != 0) {
			set_err("MetalQuantRegistry::init_pipelines failed");
			return rc;
		}

		std::vector<uint8_t> w_bytes(static_cast<size_t>(kGemmN) *
		                             static_cast<size_t>(kGemmK) * sizeof(uint16_t));
		{
			uint16_t lut[16];
			for (size_t k = 0u; k < 16u; k++)
				lut[k] = f32_to_f16(0.001f * static_cast<float>(k + 1u));
			uint16_t *w16 = reinterpret_cast<uint16_t *>(w_bytes.data());
			const size_t n_elems =
				static_cast<size_t>(kGemmN) * static_cast<size_t>(kGemmK);
			for (size_t i = 0u; i < n_elems; i++)
				w16[i] = lut[i & 15u];
		}

		TensorView tv;
		tv.type = GgmlType::F16;
		tv.ndims = 2u;
		tv.dims[0] = kGemmK;
		tv.dims[1] = kGemmN;
		tv.data = w_bytes.data();
		tv.nbytes = w_bytes.size();

		const WeightBundle wb = weight_bundle_from_tensor_view(tv);
		if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes) {
			set_err("Failed building synthetic F16 WeightBundle");
			return -EINVAL;
		}
		rc = quant_reg.validate_bundle(wb, kGemmK, kGemmN, false);
		if (rc != 0) {
			set_err("MetalQuantRegistry rejected synthetic F16 WeightBundle");
			return rc;
		}

		MetalWeight w{};
		MetalWeightGuard w_guard{w};
		w.format = wb.format;
		w.type = (wb.ggml_type != GgmlType::Unknown) ? wb.ggml_type : tv.type;
		w.n_planes = wb.n_planes;
		w.bits = wb.bits;
		w.group_size = wb.group_size;
		w.format_flags = wb.format_flags;
		w.format_meta[0] = wb.format_meta[0];
		w.format_meta[1] = wb.format_meta[1];
		w.K = kGemmK;
		w.R = kGemmN;

		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			const WeightPlane &pl = wb.planes[p];
			uint64_t total_bytes = 0u;
			if (!pl.data ||
			    weight_plane_byte_span(pl, kGemmN, false, total_bytes) != 0 ||
			    total_bytes == 0u || total_bytes > std::numeric_limits<size_t>::max()) {
				set_err("Invalid plane byte span for synthetic F16 weight");
				return -EINVAL;
			}
			id<MTLBuffer> buf =
				[dev newBufferWithBytes:pl.data
						 length:static_cast<NSUInteger>(total_bytes)
						options:MTLResourceStorageModeShared];
			if (buf == nil) {
				set_err("Failed to allocate Metal buffer for synthetic F16 weight");
				return -ENOMEM;
			}
			w.bufs[p] = buf;
			w.plane_dtypes[p] = pl.dtype;
			w.plane_layouts[p] = pl.layout;
			w.row_bytes[p] = pl.row_bytes;
			w.plane_bytes[p] = static_cast<size_t>(total_bytes);
			w.tile_r[p] = pl.tile_r;
			w.tile_k[p] = pl.tile_k;
			w.tile_row_phase[p] = pl.tile_row_phase;
		}
		if (!quant_reg.supports_weight(w)) {
			set_err("MetalQuantRegistry does not support synthetic F16 weight");
			return -ENOTSUP;
		}
		std::vector<uint8_t>{}.swap(w_bytes);

		static constexpr uint32_t kFullMs[] = {1u, 16u, 128u, 256u, 512u, 1024u};
		static constexpr uint32_t kQuickMs[] = {1u, 128u, 512u};
		const uint32_t *m_list = quick ? kQuickMs : kFullMs;
		const size_t n_ms = quick ? (sizeof(kQuickMs) / sizeof(kQuickMs[0]))
		                          : (sizeof(kFullMs) / sizeof(kFullMs[0]));
		const uint32_t m_max = m_list[n_ms - 1u];

		const size_t x_bytes =
			static_cast<size_t>(m_max) * static_cast<size_t>(kGemmK) * sizeof(float);
		const size_t y_bytes =
			static_cast<size_t>(m_max) * static_cast<size_t>(kGemmN) * sizeof(float);
		MtlRef<id<MTLBuffer>> x_buf([dev
			newBufferWithLength:static_cast<NSUInteger>(x_bytes)
				    options:MTLResourceStorageModeShared]);
		MtlRef<id<MTLBuffer>> y_buf([dev
			newBufferWithLength:static_cast<NSUInteger>(y_bytes)
				    options:MTLResourceStorageModeShared]);
		MtlRef<id<MTLBuffer>> dummy_buf(
			[dev newBufferWithLength:64u options:MTLResourceStorageModeShared]);
		if (!x_buf || !y_buf || !dummy_buf) {
			set_err("Failed to allocate Metal buffers for GEMM probe");
			return -ENOMEM;
		}

		{
			float *xp = static_cast<float *>([x_buf.get() contents]);
			const size_t x_elems =
				static_cast<size_t>(m_max) * static_cast<size_t>(kGemmK);
			for (size_t i = 0u; i < x_elems; i++)
				xp[i] = 0.01f * static_cast<float>((i & 15u) + 1u);
			std::memset([y_buf.get() contents], 0, y_bytes);
			std::memset([dummy_buf.get() contents], 0, 64u);
		}

		const int gemm_iters = quick ? 3 : 6;
		auto run_gemm_sweep = [&](MatmulPath path,
		                          std::vector<CalibrationGemmPoint> &pts_out) -> int {
			pts_out.clear();
			pts_out.reserve(n_ms);
			for (size_t mi = 0u; mi < n_ms; mi++) {
				const uint32_t m = m_list[mi];
				std::vector<double> samples;
				samples.reserve(static_cast<size_t>(gemm_iters));
				for (int it = 0; it < kGemmWarmup + gemm_iters; it++) {
					double elapsed_s = 0.0;
					int cb_rc = 0;
					std::string cb_err;
					@autoreleasepool {
						id<MTLCommandBuffer> cb = [queue commandBuffer];
						if (cb == nil) {
							cb_rc = -EIO;
							cb_err = "MTLCommandQueue commandBuffer "
								 "returned nil";
						} else {
							id<MTLComputeCommandEncoder> enc =
								[cb computeCommandEncoder];
							if (enc == nil) {
								cb_rc = -EIO;
								cb_err = "MTLCommandBuffer "
									 "computeCommandEncoder "
									 "returned nil";
							} else {
								const int enc_rc =
									quant_reg.encode_matmul(
										enc, x_buf.get(),
										0u, m, w, nil,
										dummy_buf.get(),
										y_buf.get(), path);
								[enc endEncoding];
								if (enc_rc != 0) {
									cb_rc = enc_rc;
									cb_err = "MetalQuantRegistr"
										 "y::encode_matmul "
										 "failed";
								} else {
									const auto t0 = std::chrono::
										steady_clock::now();
									[cb commit];
									[cb waitUntilCompleted];
									const auto t1 = std::chrono::
										steady_clock::now();
									if ([cb status] !=
									    MTLCommandBufferStatusCompleted) {
										cb_rc = -EIO;
										cb_err =
											"Metal "
											"GEMM "
											"probe "
											"failed: " +
											ns_error_desc(
												[cb error],
												"co"
												"mm"
												"an"
												"d "
												"bu"
												"ff"
												"er"
												" e"
												"rr"
												"o"
												"r");
									} else {
										elapsed_s =
											std::chrono::duration<
												double>(
												t1 -
												t0)
												.count();
									}
								}
							}
						}
					}
					if (cb_rc != 0) {
						set_err(cb_err);
						return cb_rc;
					}
					if (it >= kGemmWarmup)
						samples.push_back(elapsed_s);
				}
				const double med_s = std::max(median_seconds(samples), kMinSeconds);
				const double flops = 2.0 * static_cast<double>(m) *
				                     static_cast<double>(kGemmN) *
				                     static_cast<double>(kGemmK);
				pts_out.push_back(CalibrationGemmPoint{m, flops / med_s / 1.0e9});
			}
			return 0;
		};

		rc = run_gemm_sweep(MatmulPath::Wmma, out.wmma_gflops);
		if (rc != 0)
			return rc;

		if (host_out.supports_metal4 && quant_reg.has_metal4_mpp()) {
			rc = run_gemm_sweep(MatmulPath::Mpp, out.mpp_gflops);
			if (rc != 0)
				return rc;
		}
	}

	return 0;
}

} /* namespace cinder */
