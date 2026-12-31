/*
 * Cinder: formats/gguf/internal/gguf_internal.h
 *
 * Private shared helpers and internal decomposition declarations for
 * src/formats/gguf/. Never include outside src/formats/gguf/.
 */
#ifndef CINDER_FORMATS_GGUF_INTERNAL_H
#define CINDER_FORMATS_GGUF_INTERNAL_H

#include "formats/gguf.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace cinder::gguf_detail
{

constexpr uint32_t kGgufMagic = 0x46554747u; /* "GGUF" little-endian */
constexpr size_t kMinHeaderBytes = 24;       /* magic + version + n_tensors + n_kv */
constexpr int kMaxArrayDepth = 8;

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline bool ends_with(const std::string &s, const char *suffix)
{
	const size_t n = std::strlen(suffix);
	return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

inline bool is_ple_embd_weight_name(const std::string &name)
{
	return name == "per_layer_token_embd.weight" || name == "per_layer_tok_embd.weight";
}

inline bool is_ple_embd_scale_name(const std::string &name)
{
	return name == "per_layer_token_embd.scale" || name == "per_layer_tok_embd.scale";
}

class BufReader
{
public:
	BufReader(const uint8_t *base, size_t size) : base_(base), size_(size), pos_(0) {}

	size_t pos() const
	{
		return pos_;
	}
	size_t remaining() const
	{
		return size_ - pos_;
	}

	bool read_bytes(void *dst, size_t n)
	{
		if (n > remaining())
			return false;
		if (n > 0)
			std::memcpy(dst, base_ + pos_, n);
		pos_ += n;
		return true;
	}

	template <typename T> bool read_pod(T &out)
	{
		return read_bytes(&out, sizeof(T));
	}

	bool read_string(std::string &out)
	{
		uint64_t len = 0;
		if (!read_pod(len))
			return false;
		if (len > remaining())
			return false;
		out.assign(reinterpret_cast<const char *>(base_ + pos_), static_cast<size_t>(len));
		pos_ += static_cast<size_t>(len);
		return true;
	}

	bool skip(size_t n)
	{
		if (n > remaining())
			return false;
		pos_ += n;
		return true;
	}

private:
	const uint8_t *base_;
	size_t size_;
	size_t pos_;
};

struct ShardPathInfo {
	std::string prefix;
	std::string suffix_after_idx;
	uint32_t shard_idx_1based = 0;
	uint32_t shard_total = 0;
	size_t idx_width = 5;
};

bool is_valid_val_type(uint32_t raw);
size_t min_elem_bytes(GgufValType t);
int skip_value(BufReader &r, GgufValType t, int depth, std::string *err);
int read_meta_value(BufReader &r, GgufValType t, GgufMetaEntry &entry, std::string *err);
GgmlType decode_ggml_type(uint32_t raw);
bool raw_ggml_row_nbytes(uint32_t raw, uint64_t ne0, size_t &out_bytes);
bool align_up_checked(size_t value, size_t alignment, size_t &out);

bool parse_shard_path(const std::string &path, ShardPathInfo &info);
std::string make_shard_path(const ShardPathInfo &info, uint32_t idx_1based);
bool meta_entry_to_u32(const GgufMetaEntry &e, uint32_t &out);
bool is_model_tensor_name(const std::string &name, uint32_t total_blocks);

int parse_inkling2_params(const GgufFile &g, const std::string &p, ModelConfig &out,
                          std::string *err);

int parse_deepseek_mla_params(const GgufFile &g, const std::string &p, uint32_t first_moe_layer,
                              ModelConfig &out, std::string *err);

int parse_gguf_hybrid_and_encoder(const GgufFile &g, const std::string &p, bool is_hybrid_arch,
                                  bool has_linear, uint32_t first_linear_layer, bool has_mamba2,
                                  uint32_t first_mamba2_layer, uint32_t first_moe_layer,
                                  bool has_output_weight, ModelConfig &out, std::string *err);

int parse_gguf_swa_and_rope(const GgufFile &g, const std::string &p, const std::string &moe_blk,
                            uint32_t first_moe_layer, ModelConfig &out, std::string *err);

int parse_gguf_arch_variants(const GgufFile &g, const std::string &p, const std::string &moe_blk,
                             uint32_t first_moe_layer, const std::vector<uint32_t> &ff_arr_all,
                             bool has_ff_arr, ModelConfig &out, std::string *err);

int parse_gguf_gemma4_gemma3n(const GgufFile &g, const std::string &p, ModelConfig &out,
                              std::string *err);

} /* namespace cinder::gguf_detail */

#endif /* CINDER_FORMATS_GGUF_INTERNAL_H */
