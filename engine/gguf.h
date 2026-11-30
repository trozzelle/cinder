/*
 * Cinder Stage 2b.1: engine/gguf.h
 *
 * Zero-dependency, mmap-backed GGUF v2/v3 reader for Llama, Qwen2, Qwen3,
 * and Qwen3.5/3.6 hybrid Gated DeltaNet checkpoints.
 */
#ifndef CINDER_ENGINE_GGUF_H
#define CINDER_ENGINE_GGUF_H

#include "model_config.h"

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

class GgufFile {
public:
	GgufFile() = default;
	~GgufFile();

	GgufFile(const GgufFile &) = delete;
	GgufFile &operator=(const GgufFile &) = delete;

	/* Open and validate a GGUF v2/v3 file. Returns 0 on success or negative errno. */
	int  open(const std::string &path, std::string *err = nullptr);
	void close();

	bool     is_open() const { return mapped_ != nullptr; }
	uint32_t version() const { return version_; }
	size_t   file_size() const { return file_size_; }
	size_t   tensor_count() const { return tensors_.size(); }

	const GgufMetaEntry *find_meta(const std::string &key) const;
	bool get_string(const std::string &key, std::string &out) const;
	bool get_u32(const std::string &key, uint32_t &out) const;
	bool get_i32(const std::string &key, int32_t &out) const;
	bool get_f32(const std::string &key, float &out) const;
	bool get_bool(const std::string &key, bool &out) const;
	bool get_string_array(const std::string &key, std::vector<std::string> &out) const;
	bool get_f32_array(const std::string &key, std::vector<float> &out) const;
	bool get_i32_array(const std::string &key, std::vector<int32_t> &out) const;

	const TensorView *find_tensor(const std::string &name) const;
	const std::vector<TensorView> &tensors() const { return tensors_; }

	/* Populate ModelConfig from GGUF metadata + tensor shape inspection. */
	int parse_model_config(ModelConfig &out, std::string *err = nullptr) const;

private:
	int            fd_        = -1;
	uint8_t       *mapped_    = nullptr;
	size_t         file_size_ = 0;
	uint32_t       version_   = 0;
	size_t         alignment_ = 32;

	std::unordered_map<std::string, GgufMetaEntry> meta_;
	std::vector<TensorView>                        tensors_;
	std::unordered_map<std::string, size_t>        tensor_index_;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_GGUF_H */
