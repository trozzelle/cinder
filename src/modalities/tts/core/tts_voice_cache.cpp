/*
 * Cinder: engine/tts_voice_cache.cpp
 *
 * Self-contained SHA-256 content key + thread-safe LRU and named voice-profile
 * cache for Qwen3-TTS Base voice cloning.
 */
#include "modalities/tts/core/tts_voice_cache.h"

#include "core/tts_config.h"

#include <algorithm>
#include <cerrno>
#include <cstring>

namespace cinder
{
namespace
{

/* Self-contained FIPS 180-4 SHA-256 (zero external OpenSSL/CommonCrypto dependency). */
struct Sha256 {
	uint32_t h[8] = {
		0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
		0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
	};
	uint8_t buf[64] = {};
	size_t buf_len = 0u;
	uint64_t total_bytes = 0u;

	static inline uint32_t rotr(uint32_t x, uint32_t n)
	{
		return (x >> n) | (x << (32u - n));
	}

	void compress(const uint8_t block[64])
	{
		static constexpr uint32_t K[64] = {
			0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
			0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
			0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
			0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
			0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
			0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
			0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
			0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
			0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
			0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
			0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
			0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
			0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
		};
		uint32_t w[64] = {};
		for (int i = 0; i < 16; ++i) {
			w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
			       (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
			       (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
			       static_cast<uint32_t>(block[i * 4 + 3]);
		}
		for (int i = 16; i < 64; ++i) {
			const uint32_t s0 =
				rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
			const uint32_t s1 =
				rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
			w[i] = w[i - 16] + s0 + w[i - 7] + s1;
		}
		uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
		uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
		for (int i = 0; i < 64; ++i) {
			const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
			const uint32_t ch = (e & f) ^ ((~e) & g);
			const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
			const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
			const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
			const uint32_t t2 = S0 + maj;
			hh = g;
			g = f;
			f = e;
			e = d + t1;
			d = c;
			c = b;
			b = a;
			a = t1 + t2;
		}
		h[0] += a;
		h[1] += b;
		h[2] += c;
		h[3] += d;
		h[4] += e;
		h[5] += f;
		h[6] += g;
		h[7] += hh;
	}

	void update(const void *data, size_t len)
	{
		const auto *p = static_cast<const uint8_t *>(data);
		total_bytes += len;
		while (len > 0u) {
			const size_t take = std::min(len, 64u - buf_len);
			std::memcpy(buf + buf_len, p, take);
			buf_len += take;
			p += take;
			len -= take;
			if (buf_len == 64u) {
				compress(buf);
				buf_len = 0u;
			}
		}
	}

	std::string finish_hex()
	{
		const uint64_t bit_len = total_bytes * 8ull;
		const uint8_t pad_one = 0x80u;
		update(&pad_one, 1u);
		const uint8_t zero = 0u;
		while (buf_len != 56u)
			update(&zero, 1u);
		uint8_t len_be[8] = {};
		for (int i = 0; i < 8; ++i)
			len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
		update(len_be, 8u);

		static constexpr char kHex[] = "0123456789abcdef";
		std::string out(64u, '0');
		for (int i = 0; i < 8; ++i) {
			for (int j = 0; j < 8; ++j) {
				const uint32_t nib = (h[i] >> (28 - 4 * j)) & 0xfu;
				out[static_cast<size_t>(i * 8 + j)] = kHex[nib];
			}
		}
		return out;
	}
};

} /* namespace */

std::string tts_voice_cache_key(const float *pcm_24k, size_t n_samples, std::string_view ref_text,
                                bool x_vector_only)
{
	Sha256 hasher;
	const uint8_t tag = x_vector_only ? 1u : 0u;
	hasher.update(&tag, 1u);
	const uint64_t n_u64 = static_cast<uint64_t>(n_samples);
	hasher.update(&n_u64, sizeof(n_u64));
	if (pcm_24k && n_samples > 0u)
		hasher.update(pcm_24k, n_samples * sizeof(float));
	const uint64_t tlen = static_cast<uint64_t>(ref_text.size());
	hasher.update(&tlen, sizeof(tlen));
	if (!ref_text.empty())
		hasher.update(ref_text.data(), ref_text.size());
	return hasher.finish_hex();
}

bool tts_valid_voice_profile_name(std::string_view name)
{
	if (name.empty() || name.size() > 64u)
		return false;
	for (unsigned char c : name) {
		const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
		                (c >= '0' && c <= '9') || c == '_' || c == '-';
		if (!ok)
			return false;
	}
	return true;
}

TtsVoiceCache::TtsVoiceCache(size_t max_bytes) : max_bytes_(max_bytes) {}

void TtsVoiceCache::set_max_bytes(size_t max_bytes)
{
	std::lock_guard<std::mutex> lk(mu_);
	max_bytes_ = max_bytes;
	evict_locked();
}

void TtsVoiceCache::evict_locked()
{
	while (lru_bytes_ > max_bytes_ && !lru_list_.empty()) {
		const LruNode &back = lru_list_.back();
		lru_bytes_ -= back.bytes;
		lru_map_.erase(back.key);
		lru_list_.pop_back();
		++evictions_;
	}
}

std::shared_ptr<const TtsVoiceProfile> TtsVoiceCache::lookup_lru(const std::string &key)
{
	std::lock_guard<std::mutex> lk(mu_);
	auto it = lru_map_.find(key);
	if (it == lru_map_.end()) {
		++misses_;
		return nullptr;
	}
	lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
	++hits_;
	return it->second->profile;
}

void TtsVoiceCache::insert_lru(const std::string &key,
                               std::shared_ptr<const TtsVoiceProfile> profile)
{
	if (!profile || key.empty())
		return;
	std::lock_guard<std::mutex> lk(mu_);
	const size_t bytes = profile->byte_size();
	if (max_bytes_ == 0u || bytes > max_bytes_)
		return;
	auto it = lru_map_.find(key);
	if (it != lru_map_.end()) {
		lru_bytes_ -= it->second->bytes;
		lru_list_.erase(it->second);
		lru_map_.erase(it);
	}
	lru_list_.push_front(LruNode{key, std::move(profile), bytes});
	lru_map_[key] = lru_list_.begin();
	lru_bytes_ += bytes;
	evict_locked();
}

int TtsVoiceCache::register_named(const std::string &name,
                                  std::shared_ptr<const TtsVoiceProfile> profile, std::string *err)
{
	const std::string key = tts_ascii_lower(tts_trim_sv(name));
	if (!tts_valid_voice_profile_name(key)) {
		if (err)
			*err = "invalid voice name (expected 1..64 ASCII [a-zA-Z0-9_-])";
		return -EINVAL;
	}
	if (!profile || profile->speaker_embedding.empty()) {
		if (err)
			*err = "voice profile missing speaker embedding";
		return -EINVAL;
	}
	std::lock_guard<std::mutex> lk(mu_);
	constexpr size_t kMaxNamedVoices = 256u;
	if (named_.find(key) == named_.end() && named_.size() >= kMaxNamedVoices) {
		if (err)
			*err = "maximum registered voice profiles (256) reached";
		return -ENOSPC;
	}
	named_[key] = std::move(profile);
	return 0;
}

std::shared_ptr<const TtsVoiceProfile> TtsVoiceCache::lookup_named(std::string_view name) const
{
	const std::string key = tts_ascii_lower(tts_trim_sv(name));
	std::lock_guard<std::mutex> lk(mu_);
	auto it = named_.find(key);
	return it == named_.end() ? nullptr : it->second;
}

bool TtsVoiceCache::remove_named(std::string_view name)
{
	const std::string key = tts_ascii_lower(tts_trim_sv(name));
	std::lock_guard<std::mutex> lk(mu_);
	return named_.erase(key) > 0u;
}

std::vector<std::shared_ptr<const TtsVoiceProfile>> TtsVoiceCache::list_named() const
{
	std::lock_guard<std::mutex> lk(mu_);
	std::vector<std::shared_ptr<const TtsVoiceProfile>> out;
	out.reserve(named_.size());
	for (const auto &kv : named_)
		out.push_back(kv.second);
	std::sort(out.begin(), out.end(),
	          [](const auto &a, const auto &b) { return a->name < b->name; });
	return out;
}

void TtsVoiceCache::clear()
{
	std::lock_guard<std::mutex> lk(mu_);
	lru_list_.clear();
	lru_map_.clear();
	named_.clear();
	lru_bytes_ = 0u;
}

TtsVoiceCacheStats TtsVoiceCache::stats() const
{
	std::lock_guard<std::mutex> lk(mu_);
	TtsVoiceCacheStats s;
	s.hits = hits_;
	s.misses = misses_;
	s.evictions = evictions_;
	s.lru_entries = lru_list_.size();
	s.named_entries = named_.size();
	s.lru_bytes = lru_bytes_;
	s.max_bytes = max_bytes_;
	return s;
}

} /* namespace cinder */
