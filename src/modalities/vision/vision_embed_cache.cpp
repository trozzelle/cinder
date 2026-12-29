/*
 * Cinder: engine/vision_embed_cache.cpp
 *
 * Thread-safe bounded LRU cache of immutable VisionOutput embeddings.
 */
#include "modalities/vision/vision_embed_cache.h"

#include <utility>

namespace cinder {

namespace {

inline uint64_t fnv_mix(uint64_t h, const uint8_t *p, size_t n)
{
	for (size_t i = 0u; i < n; ++i) {
		h ^= p[i];
		h *= 0x100000001b3ull;
	}
	return h;
}

inline uint64_t final_mix(uint64_t x)
{
	x ^= x >> 33;
	x *= 0xff51afd7ed558ccdull;
	x ^= x >> 33;
	x *= 0xc4ceb9fe1a85ec53ull;
	x ^= x >> 33;
	return x;
}

} /* namespace */

size_t VisionEmbedCache::KeyHash::operator()(const VisionEmbedCacheKey &k) const noexcept
{
	uint64_t h = 0xcbf29ce484222325ull;
	h = fnv_mix(h, k.model_fp.data(), k.model_fp.size());
	h = fnv_mix(h, k.image_sha256.data(), k.image_sha256.size());
	h ^= (static_cast<uint64_t>(k.resized_w) << 32) | k.resized_h;
	const uint8_t gt_le[4] = {
		static_cast<uint8_t>(k.grid_t & 0xFFu),
		static_cast<uint8_t>((k.grid_t >> 8) & 0xFFu),
		static_cast<uint8_t>((k.grid_t >> 16) & 0xFFu),
		static_cast<uint8_t>((k.grid_t >> 24) & 0xFFu),
	};
	h = fnv_mix(h, gt_le, sizeof(gt_le));
	return static_cast<size_t>(final_mix(h));
}

VisionEmbedCache::VisionEmbedCache(size_t max_bytes) : max_bytes_(max_bytes) {}

std::shared_ptr<const VisionOutput> VisionEmbedCache::get(const VisionEmbedCacheKey &key)
{
	std::lock_guard<std::mutex> lk(mu_);
	auto it = index_.find(key);
	if (it == index_.end()) {
		++misses_;
		return nullptr;
	}
	lru_.splice(lru_.begin(), lru_, it->second);
	++hits_;
	return it->second->val;
}

void VisionEmbedCache::put(const VisionEmbedCacheKey &key, std::shared_ptr<const VisionOutput> val)
{
	if (!val || max_bytes_ == 0u)
		return;
	const size_t bytes = val->byte_size();
	if (bytes > max_bytes_)
		return;

	std::lock_guard<std::mutex> lk(mu_);
	auto it = index_.find(key);
	if (it != index_.end()) {
		cur_bytes_ -= it->second->bytes;
		lru_.erase(it->second);
		index_.erase(it);
	}
	while (!lru_.empty() && cur_bytes_ + bytes > max_bytes_) {
		const Entry &tail = lru_.back();
		cur_bytes_ -= tail.bytes;
		index_.erase(tail.key);
		lru_.pop_back();
		++evictions_;
	}
	lru_.push_front(Entry{key, std::move(val), bytes});
	index_[key] = lru_.begin();
	cur_bytes_ += bytes;
}

void VisionEmbedCache::clear()
{
	std::lock_guard<std::mutex> lk(mu_);
	lru_.clear();
	index_.clear();
	cur_bytes_ = 0u;
}

VisionEmbedCacheStats VisionEmbedCache::stats() const
{
	std::lock_guard<std::mutex> lk(mu_);
	VisionEmbedCacheStats s;
	s.entries   = lru_.size();
	s.bytes     = cur_bytes_;
	s.max_bytes = max_bytes_;
	s.hits      = hits_;
	s.misses    = misses_;
	s.evictions = evictions_;
	return s;
}

} /* namespace cinder */
