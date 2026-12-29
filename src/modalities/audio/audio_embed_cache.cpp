/*
 * Cinder: engine/audio_embed_cache.cpp
 *
 * Content-addressed LRU cache for Audio-in-VLM embeddings.
 */
#include "modalities/audio/audio_embed_cache.h"

#include <cstring>

namespace cinder
{

uint64_t audio_vlm_pcm_hash(const float *pcm, size_t n_samples, uint32_t sample_rate)
{
	/* 64-bit FNV-1a mixed with SplitMix64 finalizer over exact sample bits + metadata. */
	uint64_t h = 14695981039346656037ull;
	auto mix_u64 = [&h](uint64_t v) {
		h ^= v;
		h *= 1099511628211ull;
	};
	mix_u64(static_cast<uint64_t>(sample_rate));
	mix_u64(static_cast<uint64_t>(n_samples));
	if (pcm && n_samples > 0u) {
		const auto *bytes = reinterpret_cast<const uint8_t *>(pcm);
		const size_t nbytes = n_samples * sizeof(float);
		size_t i = 0u;
		while (i + 8u <= nbytes) {
			uint64_t word = 0u;
			std::memcpy(&word, bytes + i, 8u);
			mix_u64(word);
			i += 8u;
		}
		if (i < nbytes) {
			uint64_t tail = 0u;
			std::memcpy(&tail, bytes + i, nbytes - i);
			mix_u64(tail);
		}
	}
	h ^= h >> 30;
	h *= 0xbf58476d1ce4e5b9ull;
	h ^= h >> 27;
	h *= 0x94d049bb133111ebull;
	h ^= h >> 31;
	return h == 0ull ? 1ull : h;
}

AudioEmbedCache::AudioEmbedCache(size_t max_bytes) : max_bytes_(max_bytes) {}

void AudioEmbedCache::set_max_bytes(size_t max_bytes)
{
	std::lock_guard<std::mutex> lk(mu_);
	max_bytes_ = max_bytes;
	evict_locked();
}

void AudioEmbedCache::evict_locked()
{
	while (used_bytes_ > max_bytes_ && !lru_.empty()) {
		const Entry &back = lru_.back();
		used_bytes_ -= back.bytes;
		map_.erase(back.key);
		lru_.pop_back();
		++evictions_;
	}
}

std::shared_ptr<const AudioVlmOutput> AudioEmbedCache::get(uint64_t key)
{
	std::lock_guard<std::mutex> lk(mu_);
	auto it = map_.find(key);
	if (it == map_.end()) {
		++misses_;
		return nullptr;
	}
	lru_.splice(lru_.begin(), lru_, it->second);
	++hits_;
	return it->second->value;
}

void AudioEmbedCache::put(uint64_t key, std::shared_ptr<const AudioVlmOutput> value)
{
	if (!value || key == 0ull)
		return;
	std::lock_guard<std::mutex> lk(mu_);
	const size_t bytes = value->byte_size();
	if (max_bytes_ == 0u || bytes > max_bytes_)
		return;
	auto it = map_.find(key);
	if (it != map_.end()) {
		used_bytes_ -= it->second->bytes;
		lru_.erase(it->second);
		map_.erase(it);
	}
	lru_.push_front(Entry{key, std::move(value), bytes});
	map_[key] = lru_.begin();
	used_bytes_ += bytes;
	evict_locked();
}

void AudioEmbedCache::clear()
{
	std::lock_guard<std::mutex> lk(mu_);
	lru_.clear();
	map_.clear();
	used_bytes_ = 0u;
}

AudioEmbedCacheStats AudioEmbedCache::stats() const
{
	std::lock_guard<std::mutex> lk(mu_);
	AudioEmbedCacheStats s;
	s.hits = hits_;
	s.misses = misses_;
	s.evictions = evictions_;
	s.entries = lru_.size();
	s.used_bytes = used_bytes_;
	s.max_bytes = max_bytes_;
	return s;
}

} /* namespace cinder */
