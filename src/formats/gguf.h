/*
 * Cinder Stage 2b.1 / 2b.2: engine/gguf.h
 *
 * Zero-dependency, mmap-backed single- and multi-shard GGUF v2/v3 reader for
 * Llama, Qwen2, Qwen3, Qwen3.5/3.6 (dense + MoE), and Qwen3.8-Flash-Next
 * (qwen4exp) checkpoints.
 */
#ifndef CINDER_ENGINE_GGUF_H
#define CINDER_ENGINE_GGUF_H

#include "core/model_config.h"
#include "formats/model_store.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder {

enum class GgufValType : uint32_t {
	Uint8   = 0,
	Int8    = 1,
	Uint16  = 2,
	Int16   = 3,
	Uint32  = 4,
	Int32   = 5,
	Float32 = 6,
	Bool    = 7,
	String  = 8,
	Array   = 9,
	Uint64  = 10,
	Int64   = 11,
	Float64 = 12,
};

struct GgufMetaEntry {
	GgufValType type = GgufValType::Uint32;
	GgufValType elem_type = GgufValType::Uint32; /* valid when type == Array */
	uint64_t    u64 = 0;
	int64_t     i64 = 0;
	double      f64 = 0.0;
	bool        b   = false;
	std::string str;
	std::vector<std::string> str_arr;
	std::vector<int64_t>     i64_arr;
	std::vector<uint64_t>    u64_arr;
	std::vector<double>      f64_arr;
};

struct GgufRawTensorDesc {
	uint32_t raw_type = 0u;
	uint32_t raw_ndims = 0u;
	uint64_t raw_dims[4] = {1u, 1u, 1u, 1u};
};

class GgufFile : public ModelStore {
public:
	GgufFile() = default;
	~GgufFile() override;

	GgufFile(const GgufFile &) = delete;
	GgufFile &operator=(const GgufFile &) = delete;

	/*
	 * Open and validate a GGUF v2/v3 file. Automatically discovers and mmaps
	 * sibling shards when split.count > 1 (or *-00001-of-0000N.gguf naming).
	 * Returns 0 on success or negative errno.
	 */
	int  open(const std::string &path, std::string *err = nullptr);
	void close();

	bool     is_open() const override { return !shards_.empty(); }
	uint32_t version() const { return version_; }
	size_t alignment() const
	{
		return alignment_;
	}
	size_t   file_size() const override { return total_file_size_; }
	size_t   shard_count() const override { return shards_.size(); }
	bool     is_multi_shard() const { return shards_.size() > 1u; }
	size_t   tensor_count() const { return tensors_.size(); }

	const GgufMetaEntry *find_meta(const std::string &key) const;
	void for_each_meta(
		const std::function<void(const std::string &, const GgufMetaEntry &)> &fn) const;
	bool get_string(const std::string &key, std::string &out) const;
	bool get_u32(const std::string &key, uint32_t &out) const;
	bool get_i32(const std::string &key, int32_t &out) const;
	bool get_f32(const std::string &key, float &out) const;
	bool get_bool(const std::string &key, bool &out) const;
	bool get_string_array(const std::string &key, std::vector<std::string> &out) const;
	bool get_f32_array(const std::string &key, std::vector<float> &out) const;
	bool get_i32_array(const std::string &key, std::vector<int32_t> &out) const;
	bool get_u32_array(const std::string &key, std::vector<uint32_t> &out) const;
	bool get_u64_array(const std::string &key, std::vector<uint64_t> &out) const;

	const TensorView *find_tensor(const std::string &name) const override;
	void for_each_tensor(
		const std::function<void(const std::string &, const TensorView &)> &fn) const override;
	const std::vector<TensorView> &tensors() const { return tensors_; }
	const GgufRawTensorDesc *raw_tensor_desc(size_t idx) const;

	/* Populate ModelConfig from GGUF metadata + tensor shape inspection. */
	int parse_model_config(ModelConfig &out, std::string *err = nullptr) const override;

	bool has_vision_weights() const override;
	int  parse_vision_config(VisionConfig &out, std::string *err = nullptr) const override;
	int resolve_tokenizer_source(TokenizerSource &out,
	                             std::string *err = nullptr) const override;

	int materialize_tensor(const TensorView &tv,
			       std::vector<uint8_t> &scratch,
			       const uint8_t **out_ptr,
			       size_t *out_nbytes,
			       std::string *err = nullptr) const override;

	int materialize_bundle(const TensorView &tv,
			       std::vector<std::vector<uint8_t>> &plane_scratch,
			       WeightBundle &out,
			       std::string *err = nullptr) const override;

private:
	struct ShardMapping {
		int      fd     = -1;
		uint8_t *mapped = nullptr;
		size_t   size   = 0;
	};

	std::vector<ShardMapping>                      shards_;
	size_t                                         total_file_size_ = 0;
	uint32_t                                       version_         = 0;
	size_t                                         alignment_       = 32;

	std::unordered_map<std::string, GgufMetaEntry> meta_;
	std::vector<std::string> meta_order_;
	std::vector<TensorView>                        tensors_;
	std::vector<GgufRawTensorDesc> raw_tensors_;
	std::unordered_map<std::string, size_t>        tensor_index_;
	std::unordered_map<std::string, size_t>        scale_companion_index_;

	int open_single_shard(const std::string &path,
			      bool load_metadata,
			      std::string *err);
	int link_scale_companions(std::string *err);
	void register_vision_aliases();
	bool has_vision_weights_ = false;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_GGUF_H */
