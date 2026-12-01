/*
 * Cinder: engine/model_store.cpp
 *
 * Default ModelStore::materialize_bundle() implementation and standalone
 * open_model_store() format-detecting factory.
 */

#include "model_store.h"
#include "gguf.h"
#include "json.h"
#include "mlx_safetensors.h"
#include "quant_format.h"
#include "safetensors_hf.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cinder {
namespace {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool ends_with(const std::string &s, const std::string &suf)
{
	return s.size() >= suf.size() &&
	       s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool file_has_gguf_magic(const std::string &path)
{
	int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0)
		return false;
	char magic[4] = {};
	ssize_t n = ::read(fd, magic, sizeof(magic));
	::close(fd);
	return n == 4 && std::memcmp(magic, "GGUF", 4) == 0;
}

int inspect_safetensors_quant_method(const std::string &dir_path,
				     std::string &out_method,
				     std::string *err)
{
	out_method.clear();
	std::string cfg_raw;
	std::string cfg_path = hf_join_path(dir_path, "config.json");
	if (!hf_read_file_string(cfg_path, cfg_raw))
		return 0; /* let concrete store report missing config.json */

	JsonValue root;
	if (json_parse(cfg_raw, root, err) != 0 || !root.is_object())
		return 0; /* let concrete store report malformed config.json */

	const JsonValue *qcfg = root.find("quantization");
	if (!qcfg || !qcfg->is_object())
		qcfg = root.find("quantization_config");
	if (!qcfg || !qcfg->is_object())
		return 0;

	if (const JsonValue *qm = qcfg->find("quant_method"); qm && qm->is_string())
		out_method = qm->as_string();
	return 0;
}

} /* namespace */

int ModelStore::materialize_bundle(const TensorView &tv,
				   std::vector<std::vector<uint8_t>> &plane_scratch,
				   WeightBundle &out,
				   std::string *err) const
{
	plane_scratch.clear();
	std::vector<uint8_t> scratch;
	const uint8_t *ptr = nullptr;
	size_t nbytes = 0u;
	int rc = materialize_tensor(tv, scratch, &ptr, &nbytes, err);
	if (rc != 0)
		return rc;

	TensorView mv = tv;
	mv.data   = ptr;
	mv.nbytes = nbytes;
	mv.bundle = WeightBundle{};
	if (!scratch.empty() && ptr == scratch.data()) {
		plane_scratch.push_back(std::move(scratch));
		mv.data = plane_scratch[0].data();
	}
	out = weight_bundle_from_tensor_view(mv);
	if (out.n_planes == 0u) {
		out.format           = tv.format;
		out.ggml_type        = tv.type;
		out.n_planes         = 1u;
		out.planes[0].data   = mv.data;
		out.planes[0].nbytes = mv.nbytes;
		out.planes[0].dtype  = PlaneDtype::RawBlock;
	}
	return 0;
}

int open_model_store(const std::string &path,
		     std::unique_ptr<ModelStore> &out,
		     std::string *err)
{
	out.reset();
	struct stat st{};
	if (stat(path.c_str(), &st) != 0) {
		set_err(err, "model path does not exist: " + path);
		return -errno;
	}

	if (!S_ISDIR(st.st_mode) && file_has_gguf_magic(path)) {
		auto gguf = std::make_unique<GgufFile>();
		int rc = gguf->open(path, err);
		if (rc != 0)
			return rc;
		out = std::move(gguf);
		return 0;
	}

	const bool is_safetensors = S_ISDIR(st.st_mode) || ends_with(path, ".safetensors");
	if (is_safetensors) {
		const std::string dir = S_ISDIR(st.st_mode) ? path : hf_parent_dir(path);
		std::string qmethod;
		inspect_safetensors_quant_method(dir, qmethod, nullptr);
		if (qmethod == "exl3" || qmethod == "exl2" ||
		    qmethod == "awq" || qmethod == "gptq") {
			set_err(err, "unsupported safetensors quantization method '" + qmethod +
				     "' in " + dir + " (format handler not registered)");
			return -ENOTSUP;
		}
		auto store = std::make_unique<MlxSafetensorsStore>();
		int rc = store->open(path, err);
		if (rc != 0)
			return rc;
		out = std::move(store);
		return 0;
	}

	auto gguf = std::make_unique<GgufFile>();
	int rc = gguf->open(path, err);
	if (rc != 0)
		return rc;
	out = std::move(gguf);
	return 0;
}

} /* namespace cinder */
