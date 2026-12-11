/*
 * Cinder: engine/safetensors_hf.h
 *
 * Shared zero-dependency mmap-backed single- and multi-shard .safetensors
 * archive loader, HuggingFace config.json parser, tokenizer loader, and
 * canonical tensor-name mapper shared across safetensors-based ModelStore
 * implementations (MLX Affine, dense HF, EXL3, FP8, etc.).
 */
#ifndef CINDER_ENGINE_SAFETENSORS_HF_H
#define CINDER_ENGINE_SAFETENSORS_HF_H

#include "json.h"
#include "model_config.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder {

class Tokenizer;

struct SafetensorsRawTensor {
	std::string           raw_name;
	PlaneDtype            dtype   = PlaneDtype::Unknown;
	std::vector<uint64_t> shape;
	const uint8_t        *data    = nullptr;
	size_t                nbytes  = 0u;
};

class SafetensorsHfArchive {
public:
	SafetensorsHfArchive() = default;
	~SafetensorsHfArchive();

	SafetensorsHfArchive(const SafetensorsHfArchive &) = delete;
	SafetensorsHfArchive &operator=(const SafetensorsHfArchive &) = delete;

	int  open(const std::string &path, std::string *err = nullptr);
	void close();

	bool               is_open() const { return !shards_.empty(); }
	size_t             file_size() const { return total_file_size_; }
	size_t             shard_count() const { return shards_.size(); }
	const std::string &dir_path() const { return dir_path_; }
	const JsonValue   &config_json() const { return config_json_; }
	const ModelConfig &config() const { return cfg_; }
	ModelConfig       &mutable_config() { return cfg_; }
	const std::unordered_map<std::string, SafetensorsRawTensor> &raw_tensors() const
	{
		return raw_tensors_;
	}
	void for_each_fingerprint_source(
		const std::function<void(const std::string &, const uint8_t *, size_t)> &fn) const;

	int load_tokenizer(Tokenizer &tok, std::string *err = nullptr) const;

private:
	struct ShardMapping {
		int      fd     = -1;
		uint8_t *mapped = nullptr;
		size_t   size   = 0u;
	};

	std::string                                           dir_path_;
	std::vector<ShardMapping>                             shards_;
	size_t                                                total_file_size_ = 0u;
	JsonValue                                             config_json_;
	ModelConfig                                           cfg_;
	std::unordered_map<std::string, SafetensorsRawTensor> raw_tensors_;

	int open_shard(const std::string &file_path, std::string *err);
	int build_config_from_json(std::string *err);
};

/* Shared HuggingFace safetensors naming and filesystem utilities */
bool        hf_read_file_string(const std::string &path, std::string &out);
std::string hf_join_path(const std::string &dir, const std::string &name);
std::string hf_parent_dir(const std::string &path);
std::string hf_strip_prefix(const std::string &raw);
bool        hf_is_vision_key(const std::string &raw);
bool        hf_split_quant_suffix(const std::string &name,
				  std::string &stem,
				  std::string &suffix);
uint64_t    hf_expected_in_dim_for_canonical(const std::string &canon,
					     const ModelConfig &cfg);
bool        hf_map_to_canonical(const std::string &stripped,
				const ModelConfig &cfg,
				std::string &out_canon,
				int32_t *out_expert_idx = nullptr,
				std::string *out_expert_kind = nullptr,
				uint32_t *out_expert_layer = nullptr);
bool        hf_is_zero_centered_norm(ArchKind arch, const std::string &canon);

} /* namespace cinder */

#endif /* CINDER_ENGINE_SAFETENSORS_HF_H */
