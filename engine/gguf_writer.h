/*
 * Cinder: engine/gguf_writer.h
 *
 * Zero-dependency streaming GGUF v3 writer with ordered KV metadata,
 * power-of-two tensor data alignment, and atomic temp-file rename.
 */
#ifndef CINDER_ENGINE_GGUF_WRITER_H
#define CINDER_ENGINE_GGUF_WRITER_H

#include "gguf.h"
#include "model_config.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cinder {

/* Map Cinder GgmlType to upstream GGUF raw type ID (returns UINT32_MAX if unsupported). */
uint32_t ggml_type_to_gguf_raw(GgmlType type);

class GgufWriter {
public:
	GgufWriter() = default;
	~GgufWriter();

	GgufWriter(const GgufWriter &) = delete;
	GgufWriter &operator=(const GgufWriter &) = delete;

	void set_meta(const std::string &key, const GgufMetaEntry &entry);
	void set_u32(const std::string &key, uint32_t v);
	void set_string(const std::string &key, const std::string &v);

	int add_tensor(const std::string &name,
		       const std::vector<uint64_t> &dims,
		       GgmlType type,
		       uint64_t nbytes,
		       std::string *err = nullptr);

	int add_tensor_raw(const std::string &name,
			   const std::vector<uint64_t> &dims,
			   uint32_t raw_type,
			   uint64_t nbytes,
			   std::string *err = nullptr);

	int begin_file(const std::string &out_path,
		       uint64_t alignment = 32u,
		       std::string *err = nullptr);

	int write_tensor_bytes(const void *data, size_t nbytes, std::string *err = nullptr);
	int finish_tensor(std::string *err = nullptr);
	int finish(std::string *err = nullptr);

private:
	struct PendingTensor {
		std::string           name;
		std::vector<uint64_t> dims;
		uint32_t              raw_type   = 0u;
		uint64_t              nbytes     = 0u;
		uint64_t              rel_offset = 0u;
	};

	std::vector<std::string>                       meta_order_;
	std::unordered_map<std::string, GgufMetaEntry> meta_map_;
	std::vector<PendingTensor>                     tensors_;
	std::unordered_set<std::string>                tensor_names_;

	std::string out_path_;
	std::string tmp_path_;
	uint64_t    alignment_          = 32u;
	int         fd_                 = -1;
	bool        begun_              = false;
	bool        finished_           = false;
	size_t      cur_tensor_idx_     = 0u;
	uint64_t    cur_tensor_written_ = 0u;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_GGUF_WRITER_H */
