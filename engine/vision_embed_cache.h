/*
 * Cinder: engine/vision_embed_cache.h
 *
 * Thread-safe bounded host-RAM LRU cache storing immutable VisionOutput
 * embeddings keyed by (vision_model_fingerprint, image_sha256, resized_w, resized_h).
 */
#ifndef CINDER_ENGINE_VISION_EMBED_CACHE_H
#define CINDER_ENGINE_VISION_EMBED_CACHE_H

#include "vision_backend.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace cinder {

struct VisionEmbedCacheKey {
	std::array<uint8_t, 16> model_fp{};
	std::array<uint8_t, 32> image_sha256{};
	uint32_t                resized_w = 0u;
	uint32_t                resized_h = 0u;
	uint32_t                grid_t    = 1u;

	bool operator==(const VisionEmbedCacheKey &o) const
	{
		return resized_w == o.resized_w && resized_h == o.resized_h && grid_t == o.grid_t &&
		       model_fp == o.model_fp && image_sha256 == o.image_sha256;
	}
};

struct VisionEmbedCacheStats {
	size_t   entries   = 0u;
	size_t   bytes     = 0u;
	size_t   max_bytes = 0u;
	uint64_t hits      = 0u;
	uint64_t misses    = 0u;
	uint64_t evictions = 0u;
};

class VisionEmbedCache {
public:
	explicit VisionEmbedCache(size_t max_bytes = 256ull * 1024ull * 1024ull);

	bool enabled() const { return max_bytes_ > 0u; }

	std::shared_ptr<const VisionOutput> get(const VisionEmbedCacheKey &key);
	void put(const VisionEmbedCacheKey &key, std::shared_ptr<const VisionOutput> val);
	void clear();
	VisionEmbedCacheStats stats() const;

private:
	struct KeyHash {
		size_t operator()(const VisionEmbedCacheKey &k) const noexcept;
	};

	struct Entry {
		VisionEmbedCacheKey                 key;
		std::shared_ptr<const VisionOutput> val;
		size_t                              bytes = 0u;
	};

	mutable std::mutex                                           mu_;
	size_t                                                       max_bytes_ = 0u;
	size_t                                                       cur_bytes_ = 0u;
	uint64_t                                                     hits_      = 0u;
	uint64_t                                                     misses_    = 0u;
	uint64_t                                                     evictions_ = 0u;
	std::list<Entry>                                             lru_;
	std::unordered_map<VisionEmbedCacheKey, std::list<Entry>::iterator, KeyHash> index_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_VISION_EMBED_CACHE_H */
