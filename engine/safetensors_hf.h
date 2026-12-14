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

#include "hf_config.h"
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
	/* Open config.json + mmap shards without running hf_parse_model_config_json (for sidecar models like DFlash2). */
	int  open_raw(const std::string &path, std::string *err = nullptr);
	/* Mmap safetensors shard(s) without requiring config.json (for LoRA adapter safetensors). */
	int open_weights_only(const std::string &path, std::string *err = nullptr);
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

	int open_impl(const std::string &path, bool parse_model_config, bool require_config_json,
	              std::string *err);
	int open_shard(const std::string &file_path, std::string *err,
	               const std::string &name_prefix = "");
	int build_config_from_json(std::string *err);
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_SAFETENSORS_HF_H */
