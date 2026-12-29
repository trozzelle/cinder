/*
 * Cinder: engine/metal_runtime.mm
 *
 * Shared Apple Silicon Metal 4 runtime (-fno-objc-arc, explicit retain/release).
 */
#import <Foundation/Foundation.h>

#include "backend/metal/metal_runtime.h"

#include "base/artifact_paths.h"
#include "metal_ops_embedded.inc"

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cinder
{
namespace
{

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool ends_with(const std::string &s, const char *suffix)
{
	const size_t n = std::strlen(suffix);
	return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

bool read_file_to_string(const std::string &path, std::string &out)
{
	std::ifstream ifs(path, std::ios::in | std::ios::binary);
	if (!ifs.is_open())
		return false;
	std::ostringstream oss;
	oss << ifs.rdbuf();
	out = oss.str();
	return !out.empty();
}

bool path_within_dir(const std::string &path, const std::string &root)
{
	if (root == "/")
		return !path.empty() && path[0] == '/';
	return path.size() > root.size() && path.compare(0u, root.size(), root) == 0 &&
	       path[root.size()] == '/';
}

int expand_local_metal_includes(const std::string &src, const std::string &canonical_file,
                                const std::string &root, std::unordered_set<std::string> &active,
                                std::string &out, uint32_t depth, std::string *err)
{
	if (depth >= 16u) {
		set_err(err, "MetalRuntime: local #include nesting depth exceeded in '" +
		                     canonical_file + "'");
		return -ELOOP;
	}
	const std::string dir = canonical_file.substr(0u, canonical_file.find_last_of('/') + 1u);
	out.clear();
	out.reserve(src.size());

	size_t pos = 0u;
	while (pos < src.size()) {
		const size_t nl = src.find('\n', pos);
		const size_t line_end = (nl == std::string::npos) ? src.size() : nl;
		const std::string line = src.substr(pos, line_end - pos);

		size_t i = line.find_first_not_of(" \t");
		bool inlined = false;
		static constexpr char kInc[] = "#include";
		if (i != std::string::npos && line.compare(i, sizeof(kInc) - 1u, kInc) == 0) {
			size_t j = line.find_first_not_of(" \t", i + sizeof(kInc) - 1u);
			if (j != std::string::npos && line[j] == '"') {
				const size_t q_end = line.find('"', j + 1u);
				if (q_end == std::string::npos) {
					set_err(err,
					        "MetalRuntime: malformed #include directive in '" +
					                canonical_file + "'");
					return -EINVAL;
				}
				const std::string rel = line.substr(j + 1u, q_end - j - 1u);
				if (rel.empty() || rel[0] == '/') {
					set_err(err, "MetalRuntime: rejected empty or absolute "
					             "#include \"" +
					                     rel + "\" in '" + canonical_file +
					                     "'");
					return -EACCES;
				}
				char resolved[PATH_MAX];
				if (::realpath((dir + rel).c_str(), resolved) == nullptr) {
					set_err(err,
					        "MetalRuntime: cannot resolve local #include \"" +
					                rel + "\" from '" + canonical_file + "'");
					return -ENOENT;
				}
				const std::string canonical_inc(resolved);
				if (!path_within_dir(canonical_inc, root)) {
					set_err(err, "MetalRuntime: local #include \"" + rel +
					                     "\" escapes kernel root '" + root +
					                     "'");
					return -EACCES;
				}
				if (active.count(canonical_inc) != 0u) {
					set_err(err, "MetalRuntime: cyclic local #include \"" +
					                     rel + "\" in '" + canonical_file +
					                     "'");
					return -ELOOP;
				}
				std::string inc_src;
				if (!read_file_to_string(canonical_inc, inc_src)) {
					set_err(err,
					        "MetalRuntime: failed reading local #include '" +
					                canonical_inc + "'");
					return -ENOENT;
				}
				active.insert(canonical_inc);
				std::string inc_expanded;
				const int rc = expand_local_metal_includes(
					inc_src, canonical_inc, root, active, inc_expanded,
					depth + 1u, err);
				active.erase(canonical_inc);
				if (rc != 0)
					return rc;
				out.append(inc_expanded);
				if (!out.empty() && out.back() != '\n')
					out.push_back('\n');
				inlined = true;
			}
		}
		if (!inlined) {
			out.append(line);
			if (nl != std::string::npos)
				out.push_back('\n');
		}
		if (nl == std::string::npos)
			break;
		pos = nl + 1u;
	}
	return 0;
}

int inline_local_metal_includes(const std::string &src, const std::string &source_path,
                                std::string &out, std::string *err)
{
	char resolved[PATH_MAX];
	if (::realpath(source_path.c_str(), resolved) == nullptr) {
		set_err(err,
		        "MetalRuntime: cannot resolve kernel source path '" + source_path + "'");
		return -ENOENT;
	}
	const std::string canonical_src(resolved);
	const size_t slash = canonical_src.find_last_of('/');
	const std::string root = (slash == std::string::npos) ? std::string{}
	                         : (slash == 0u)              ? std::string("/")
	                                                      : canonical_src.substr(0u, slash);
	if (root.empty())
		return -EINVAL;
	std::unordered_set<std::string> active{canonical_src};
	return expand_local_metal_includes(src, canonical_src, root, active, out, 0u, err);
}

std::string file_cache_key(const std::string &prefix, const std::string &path)
{
	char resolved[PATH_MAX];
	std::string canon = path;
	if (::realpath(path.c_str(), resolved) != nullptr)
		canon = resolved;
	struct stat st = {};
	if (::stat(canon.c_str(), &st) == 0) {
		return prefix + ":" + canon + ":" + std::to_string(st.st_size) + ":" +
		       std::to_string(st.st_mtimespec.tv_sec) + "." +
		       std::to_string(st.st_mtimespec.tv_nsec);
	}
	return prefix + ":" + canon;
}

struct CachedLibraryEntry {
	id<MTLLibrary> lib = nil;
	CachedLibraryEntry() = default;
	explicit CachedLibraryEntry(id<MTLLibrary> l) : lib(l != nil ? [l retain] : nil) {}
	CachedLibraryEntry(const CachedLibraryEntry &o) : lib(o.lib != nil ? [o.lib retain] : nil)
	{
	}
	CachedLibraryEntry(CachedLibraryEntry &&o) noexcept : lib(o.lib)
	{
		o.lib = nil;
	}
	CachedLibraryEntry &operator=(const CachedLibraryEntry &) = delete;
	CachedLibraryEntry &operator=(CachedLibraryEntry &&) = delete;
	~CachedLibraryEntry()
	{
		if (lib != nil) {
			@autoreleasepool {
				[lib release];
				lib = nil;
			}
		}
	}
};

struct LibraryCache {
	std::mutex mu;
	std::unordered_map<std::string, CachedLibraryEntry> entries;
};

LibraryCache &library_cache()
{
	static LibraryCache cache;
	return cache;
}

std::string device_cache_key(id<MTLDevice> dev, const std::string &lib_key)
{
	char buf[32];
	std::snprintf(buf, sizeof(buf), "%p|", static_cast<const void *>(dev));
	return std::string(buf) + lib_key;
}

id<MTLLibrary> lookup_cached_library(id<MTLDevice> dev, const std::string &lib_key)
{
	LibraryCache &c = library_cache();
	std::lock_guard<std::mutex> lk(c.mu);
	const std::string full_key = device_cache_key(dev, lib_key);
	auto it = c.entries.find(full_key);
	if (it == c.entries.end() || it->second.lib == nil)
		return nil;
	return [it->second.lib retain];
}

void store_cached_library(id<MTLDevice> dev, const std::string &lib_key, id<MTLLibrary> lib)
{
	if (lib == nil)
		return;
	LibraryCache &c = library_cache();
	std::lock_guard<std::mutex> lk(c.mu);
	const std::string full_key = device_cache_key(dev, lib_key);
	if (c.entries.find(full_key) == c.entries.end())
		c.entries.emplace(full_key, CachedLibraryEntry(lib));
}

int load_metallib_file(id<MTLDevice> device, const std::string &path, id<MTLLibrary> &out_lib,
                       std::string *err)
{
	out_lib = nil;
	NSString *ns_path = [NSString stringWithUTF8String:path.c_str()];
	NSURL *url = (ns_path != nil) ? [NSURL fileURLWithPath:ns_path] : nil;
	if (url == nil) {
		set_err(err, "MetalRuntime: invalid metallib path '" + path + "'");
		return -EINVAL;
	}
	NSError *ns_err = nil;
	id<MTLLibrary> lib = [device newLibraryWithURL:url error:&ns_err];
	if (lib == nil) {
		const char *desc = ns_err != nil ? [[ns_err localizedDescription] UTF8String]
		                                 : "unknown error";
		set_err(err, "MetalRuntime: loading " + path + " failed: " + desc);
		return -EINVAL;
	}
	out_lib = lib;
	return 0;
}

int compile_msl_source(id<MTLDevice> device, const std::string &source, const std::string &label,
                       id<MTLLibrary> &out_lib, std::string *err)
{
	out_lib = nil;
	NSString *src = [[NSString alloc] initWithBytes:source.data()
						 length:source.size()
					       encoding:NSUTF8StringEncoding];
	if (src == nil) {
		set_err(err, "MetalRuntime: invalid UTF-8 in Metal source '" + label + "'");
		return -EINVAL;
	}
	NSError *ns_err = nil;
	MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
	opts.languageVersion = MTLLanguageVersion3_1;
	id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&ns_err];
	[opts release];
	[src release];
	if (lib == nil) {
		const char *desc = ns_err != nil ? [[ns_err localizedDescription] UTF8String]
		                                 : "unknown error";
		set_err(err, "MetalRuntime: compiling " + label + " failed: " + desc);
		return -EINVAL;
	}
	out_lib = lib;
	return 0;
}

int load_primary_library(id<MTLDevice> device, id<MTLLibrary> &out_lib, std::string *err)
{
	out_lib = nil;
	const char *env_path = std::getenv("CINDER_METAL_KERNELS_PATH");
	if (env_path != nullptr && env_path[0] != '\0') {
		const std::string p(env_path);
		const std::string key = file_cache_key("env", p);
		if (id<MTLLibrary> cached = lookup_cached_library(device, key); cached != nil) {
			out_lib = cached;
			return 0;
		}
		int rc = -EINVAL;
		if (ends_with(p, ".metallib")) {
			rc = load_metallib_file(device, p, out_lib, err);
		} else {
			std::string src;
			if (!read_file_to_string(p, src)) {
				set_err(err,
				        "MetalRuntime: failed reading CINDER_METAL_KERNELS_PATH '" +
				                p + "'");
				return -ENOENT;
			}
			std::string expanded;
			rc = inline_local_metal_includes(src, p, expanded, err);
			if (rc == 0)
				rc = compile_msl_source(device, expanded, p, out_lib, err);
		}
		if (rc == 0 && out_lib != nil)
			store_cached_library(device, key, out_lib);
		return rc;
	}

	for (const auto &p :
	     engine::metallib_candidates(engine::executable_dir(), "metal_ops.metallib")) {
		if (::access(p.c_str(), R_OK) != 0)
			continue;
		const std::string key = file_cache_key("metallib", p);
		if (id<MTLLibrary> cached = lookup_cached_library(device, key); cached != nil) {
			out_lib = cached;
			return 0;
		}
		if (load_metallib_file(device, p, out_lib, nullptr) == 0 && out_lib != nil) {
			store_cached_library(device, key, out_lib);
			return 0;
		}
	}

	static constexpr char kEmbeddedKey[] = "<embedded metal_ops.metal>";
	if (id<MTLLibrary> cached = lookup_cached_library(device, kEmbeddedKey); cached != nil) {
		out_lib = cached;
		return 0;
	}
	const std::string embedded(reinterpret_cast<const char *>(kEmbeddedMetalOpsSource),
	                           sizeof(kEmbeddedMetalOpsSource) - 1u);
	const int rc = compile_msl_source(device, embedded, kEmbeddedKey, out_lib, err);
	if (rc == 0 && out_lib != nil)
		store_cached_library(device, kEmbeddedKey, out_lib);
	return rc;
}

void load_optional_metal4_library(id<MTLDevice> device, id<MTLLibrary> &out_lib,
                                  std::string &out_status)
{
	out_lib = nil;
	out_status.clear();
#if defined(__MAC_26_0)
	if (@available(macOS 26.0, *)) {
		if (![device supportsFamily:MTLGPUFamilyApple10]) {
			out_status = "GPU does not support MTLGPUFamilyApple10";
			return;
		}
	} else {
		out_status = "requires macOS 26 or newer";
		return;
	}
#else
	out_status = "built with macOS SDK older than 26.0";
	return;
#endif

	std::vector<std::string> candidates;
	const char *env_path = std::getenv("CINDER_METAL4_METALLIB");
	const bool explicit_path = env_path != nullptr && env_path[0] != '\0';
	if (explicit_path) {
		candidates.emplace_back(env_path);
	} else {
		candidates = engine::metallib_candidates(engine::executable_dir(),
		                                         "metal4_ops.metallib");
	}

	for (const std::string &path : candidates) {
		if (::access(path.c_str(), R_OK) != 0) {
			if (explicit_path)
				out_status =
					"CINDER_METAL4_METALLIB '" + path + "' is not readable";
			continue;
		}
		const std::string key = file_cache_key("metal4", path);
		if (id<MTLLibrary> cached = lookup_cached_library(device, key); cached != nil) {
			out_lib = cached;
			return;
		}
		std::string load_err;
		if (load_metallib_file(device, path, out_lib, &load_err) == 0 && out_lib != nil) {
			store_cached_library(device, key, out_lib);
			return;
		}
		out_status = load_err;
	}
	if (out_status.empty())
		out_status = "metal4_ops.metallib not found";
}

} /* namespace */

struct MetalRuntime::Impl {
	bool ready = false;
	bool owns_mctx = false;
	macrdna_metal_ctx_t *mctx = nullptr;
	std::string device_name;
	uint64_t recommended_ws_bytes = 0u;
	uint64_t max_buffer_length = 0u;
	std::string metal4_status;
	id<MTLDevice> device = nil;
	id<MTLCommandQueue> queue = nil;
	id<MTLLibrary> library = nil;
	id<MTLLibrary> metal4_library = nil;
	MetalResidencyTracker residency;
};

MetalRuntime::MetalRuntime() : impl_(std::make_unique<Impl>()) {}

MetalRuntime::~MetalRuntime()
{
	shutdown();
}

int MetalRuntime::init(const MetalRuntimeConfig &cfg, std::string *err)
{
	shutdown();

	macrdna_metal_ctx_t *ctx = nullptr;
	bool owned = false;
	const int crc = create_or_borrow_metal_ctx(cfg.borrowed_mctx, &ctx, &owned, err);
	if (crc != 0 || ctx == nullptr)
		return crc != 0 ? crc : -ENODEV;

	impl_->mctx = ctx;
	impl_->owns_mctx = owned;

	struct macrdna_metal_device_info dinfo;
	std::memset(&dinfo, 0, sizeof(dinfo));
	if (macrdna_metal_get_device_info(ctx, &dinfo) == 0) {
		impl_->recommended_ws_bytes = dinfo.recommended_max_working_set_bytes;
		impl_->max_buffer_length = dinfo.max_buffer_length;
	}
	impl_->device_name = (dinfo.name[0] != '\0') ? dinfo.name : "Apple Silicon Metal";

	void *raw_dev = macrdna_metal_ctx_mtl_device(ctx);
	void *raw_queue = macrdna_metal_ctx_mtl_queue(ctx);
	if (raw_dev == nullptr || raw_queue == nullptr) {
		shutdown();
		set_err(err, "MetalRuntime: macrdna_metal_ctx missing device or queue");
		return -ENODEV;
	}

	int rc = 0;
	@autoreleasepool {
		impl_->device = [static_cast<id<MTLDevice>>(raw_dev) retain];
		impl_->queue = [static_cast<id<MTLCommandQueue>>(raw_queue) retain];
		impl_->residency.init(impl_->device, impl_->queue, cfg.residency_label);

		rc = load_primary_library(impl_->device, impl_->library, err);
		if (rc == 0 && cfg.load_metal4_library) {
			load_optional_metal4_library(impl_->device, impl_->metal4_library,
			                             impl_->metal4_status);
		}
	}
	if (rc != 0) {
		shutdown();
		return rc;
	}

	impl_->ready = true;
	return 0;
}

void MetalRuntime::shutdown()
{
	if (!impl_)
		return;
	@autoreleasepool {
		impl_->residency.shutdown();
		if (impl_->metal4_library != nil) {
			[impl_->metal4_library release];
			impl_->metal4_library = nil;
		}
		if (impl_->library != nil) {
			[impl_->library release];
			impl_->library = nil;
		}
		if (impl_->queue != nil) {
			[impl_->queue release];
			impl_->queue = nil;
		}
		if (impl_->device != nil) {
			[impl_->device release];
			impl_->device = nil;
		}
	}
	if (impl_->owns_mctx && impl_->mctx != nullptr)
		macrdna_metal_ctx_destroy(impl_->mctx);
	impl_->mctx = nullptr;
	impl_->owns_mctx = false;
	impl_->ready = false;
	impl_->recommended_ws_bytes = 0u;
	impl_->max_buffer_length = 0u;
	impl_->device_name.clear();
	impl_->metal4_status.clear();
}

void MetalRuntime::flush_residency()
{
	if (!ready())
		return;
	@autoreleasepool {
		impl_->residency.commit_if_dirty();
	}
}

bool MetalRuntime::ready() const

{
	return impl_ && impl_->ready;
}

macrdna_metal_ctx_t *MetalRuntime::mctx() const
{
	return impl_ ? impl_->mctx : nullptr;
}

const std::string &MetalRuntime::device_name() const
{
	static const std::string kEmpty;
	return impl_ ? impl_->device_name : kEmpty;
}

uint64_t MetalRuntime::recommended_max_working_set_bytes() const
{
	return impl_ ? impl_->recommended_ws_bytes : 0u;
}

uint64_t MetalRuntime::max_buffer_length() const
{
	return impl_ ? impl_->max_buffer_length : 0u;
}

const std::string &MetalRuntime::metal4_status() const
{
	static const std::string kEmpty;
	return impl_ ? impl_->metal4_status : kEmpty;
}

id<MTLDevice> MetalRuntime::device() const
{
	return impl_ ? impl_->device : nil;
}

id<MTLCommandQueue> MetalRuntime::queue() const
{
	return impl_ ? impl_->queue : nil;
}

id<MTLLibrary> MetalRuntime::library() const
{
	return impl_ ? impl_->library : nil;
}

id<MTLLibrary> MetalRuntime::metal4_library() const
{
	return impl_ ? impl_->metal4_library : nil;
}

MetalResidencyTracker &MetalRuntime::residency()
{
	return impl_->residency;
}

const MetalResidencyTracker &MetalRuntime::residency() const
{
	return impl_->residency;
}

id<MTLComputePipelineState> MetalRuntime::new_pso(const char *kernel_name, std::string *err)
{
	return new_pso(library(), kernel_name, err);
}

id<MTLComputePipelineState> MetalRuntime::new_pso(id<MTLLibrary> lib, const char *kernel_name,
                                                  std::string *err)
{
	if (!ready() || impl_->device == nil || lib == nil || kernel_name == nullptr ||
	    kernel_name[0] == '\0') {
		set_err(err, "MetalRuntime::new_pso called with invalid runtime or kernel name");
		return nil;
	}
	id<MTLComputePipelineState> pso = nil;
	@autoreleasepool {
		NSString *ns_name = [NSString stringWithUTF8String:kernel_name];
		if (ns_name == nil) {
			set_err(err, "MetalRuntime: invalid kernel name UTF-8");
			return nil;
		}
		id<MTLFunction> fn = [lib newFunctionWithName:ns_name];
		if (fn == nil) {
			set_err(err, std::string("MetalRuntime: kernel '") + kernel_name +
			                     "' not found in library");
			return nil;
		}
		NSError *ns_err = nil;
		pso = [impl_->device newComputePipelineStateWithFunction:fn error:&ns_err];
		[fn release];
		if (pso == nil) {
			const char *desc = ns_err != nil
			                           ? [[ns_err localizedDescription] UTF8String]
			                           : "unknown error";
			set_err(err, std::string("MetalRuntime: PSO '") + kernel_name +
			                     "' failed: " + desc);
		}
	}
	return pso;
}

id<MTLBuffer> MetalRuntime::alloc_shared_buffer(size_t nbytes, const void *init_data,
                                                std::string *err)
{
	if (!ready() || impl_->device == nil || nbytes == 0u) {
		set_err(err, "MetalRuntime::alloc_shared_buffer invalid state or zero size");
		return nil;
	}
	id<MTLBuffer> buf = nil;
	@autoreleasepool {
		if (init_data != nullptr) {
			buf = [impl_->device newBufferWithBytes:init_data
							 length:static_cast<NSUInteger>(nbytes)
							options:MTLResourceStorageModeShared];
		} else {
			buf = [impl_->device newBufferWithLength:static_cast<NSUInteger>(nbytes)
							 options:MTLResourceStorageModeShared];
		}
	}
	if (buf == nil) {
		set_err(err, "MetalRuntime: failed allocating shared MTLBuffer (" +
		                     std::to_string(nbytes) + " bytes)");
		return nil;
	}
	impl_->residency.track(buf);
	return buf;
}

void MetalRuntime::release_buffer(id<MTLBuffer> &buf)
{
	if (buf == nil)
		return;
	if (impl_)
		impl_->residency.untrack(buf);
	@autoreleasepool {
		[buf release];
		buf = nil;
	}
}

struct MetalCmdBatch::Impl {
	id<MTLCommandBuffer> cur = nil;
	id<MTLComputeCommandEncoder> enc = nil;
	std::vector<id<MTLCommandBuffer>> pending_cbs;
};

MetalCmdBatch::MetalCmdBatch(MetalRuntime &rt) : rt_(rt), impl_(std::make_unique<Impl>()) {}

MetalCmdBatch::~MetalCmdBatch()
{
	discard();
}

id<MTLComputeCommandEncoder> MetalCmdBatch::encoder()
{
	if (!rt_.ready() || rt_.queue() == nil)
		return nil;
	rt_.residency().commit_if_dirty();
	if (impl_->enc != nil)
		return impl_->enc;
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [rt_.queue() commandBuffer];
		if (cb == nil)
			return nil;
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return nil;
		impl_->cur = [cb retain];
		impl_->enc = [enc retain];
	}
	return impl_->enc;
}

int MetalCmdBatch::commit_step(std::string *err)
{
	(void)err;
	if (impl_->enc == nil)
		return 0;
	@autoreleasepool {
		[impl_->enc endEncoding];
		[impl_->enc release];
		impl_->enc = nil;
		[impl_->cur commit];
		impl_->pending_cbs.push_back(impl_->cur);
		impl_->cur = nil;
	}
	return 0;
}

int MetalCmdBatch::flush(std::string *err)
{
	int rc = commit_step(err);
	@autoreleasepool {
		for (id<MTLCommandBuffer> cb : impl_->pending_cbs) {
			[cb waitUntilCompleted];
			if ([cb status] != MTLCommandBufferStatusCompleted && rc == 0) {
				NSError *e = [cb error];
				const char *desc = (e != nil)
				                           ? [[e localizedDescription] UTF8String]
				                           : "unknown Metal error";
				set_err(err, std::string("MetalCmdBatch: command buffer failed: ") +
				                     desc);
				rc = -EIO;
			}
			[cb release];
		}
		impl_->pending_cbs.clear();
	}
	return rc;
}

void MetalCmdBatch::discard()
{
	if (!impl_)
		return;
	@autoreleasepool {
		if (impl_->enc != nil) {
			[impl_->enc endEncoding];
			[impl_->enc release];
			impl_->enc = nil;
		}
		if (impl_->cur != nil) {
			[impl_->cur release];
			impl_->cur = nil;
		}
		for (id<MTLCommandBuffer> cb : impl_->pending_cbs) {
			[cb waitUntilCompleted];
			[cb release];
		}
		impl_->pending_cbs.clear();
	}
}

int create_or_borrow_metal_ctx(macrdna_metal_ctx_t *borrowed, macrdna_metal_ctx_t **out_mctx,
                               bool *out_owned, std::string *err)
{
	if (out_mctx == nullptr) {
		set_err(err, "create_or_borrow_metal_ctx: out_mctx is null");
		return -EINVAL;
	}
	*out_mctx = nullptr;
	if (out_owned != nullptr)
		*out_owned = false;

	if (borrowed != nullptr) {
		*out_mctx = borrowed;
		return 0;
	}

	macrdna_metal_ctx_t *created = nullptr;
	const int rc = macrdna_metal_ctx_create(&created);
	if (rc != 0 || created == nullptr) {
		set_err(err, "macrdna_metal_ctx_create failed (" + std::to_string(rc) + ")");
		return (rc != 0) ? rc : -ENODEV;
	}
	*out_mctx = created;
	if (out_owned != nullptr)
		*out_owned = true;
	return 0;
}

} /* namespace cinder */
