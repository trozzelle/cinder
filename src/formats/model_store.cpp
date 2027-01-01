/*
 * Cinder: engine/model_store.cpp
 *
 * Default ModelStore::materialize_bundle() implementation, standalone
 * open_model_store() format-detecting factory, and its metadata-mode facade.
 */

#include "formats/model_store.h"
#include "formats/awq_gptq_safetensors.h"
#include "formats/compressed_tensors_safetensors.h"
#include "formats/exl3_safetensors.h"
#include "formats/fitq_store.h"
#include "formats/fp4_safetensors.h"
#include "formats/fp8_safetensors.h"
#include "formats/gguf.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "formats/mlx_safetensors.h"
#include "quant/quant_format.h"
#include "formats/safetensors_hf.h"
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

bool file_has_magic4(const std::string &path, const char magic4[4])
{
	int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0)
		return false;
	char magic[4] = {};
	ssize_t n = ::read(fd, magic, sizeof(magic));
	::close(fd);
	return n == 4 && std::memcmp(magic, magic4, 4) == 0;
}

std::string extract_quant_algo_from_obj(const JsonValue *qcfg)
{
	if (!qcfg || !qcfg->is_object())
		return {};
	if (const JsonValue *qa = qcfg->find("quant_algo"); qa && qa->is_string())
		return qa->as_string();
	if (const JsonValue *sub = qcfg->find("quantization"); sub && sub->is_object()) {
		if (const JsonValue *qa = sub->find("quant_algo"); qa && qa->is_string())
			return qa->as_string();
	}
	return {};
}

bool find_quant_info_in_obj(const JsonValue *obj,
			    std::string &out_method,
			    std::string &out_algo)
{
	if (!obj || !obj->is_object())
		return false;
	for (const char *key : {"quantization", "quantization_config"}) {
		if (const JsonValue *qcfg = obj->find(key); qcfg && qcfg->is_object()) {
			if (const JsonValue *qm = qcfg->find("quant_method");
			    qm && qm->is_string() && !qm->as_string().empty()) {
				out_method = qm->as_string();
				out_algo   = extract_quant_algo_from_obj(qcfg);
				return true;
			}
		}
	}
	return false;
}

void inspect_safetensors_quant_info(const std::string &dir_path,
				    std::string &out_method,
				    std::string &out_algo)
{
	out_method.clear();
	out_algo.clear();
	std::string cfg_raw;
	std::string cfg_path = hf_join_path(dir_path, "config.json");
	if (hf_read_file_string(cfg_path, cfg_raw)) {
		JsonValue root;
		JsonParseOptions cfg_opts{};
		cfg_opts.allow_nonfinite = true;
		if (json_parse(cfg_raw, root, nullptr, cfg_opts) == 0 && root.is_object()) {
			if (find_quant_info_in_obj(&root, out_method, out_algo))
				return;
			if (const JsonValue *tc = root.find("text_config"); tc && tc->is_object()) {
				if (find_quant_info_in_obj(tc, out_method, out_algo))
					return;
			}
		}
	}

	/* Fallback: standalone quantization_config.json (ExLlamaV3 / ModelOpt) or
	 * quantize_config.json (AutoGPTQ / AutoAWQ checkpoints). */
	for (const char *fname : {"quantization_config.json", "quantize_config.json"}) {
		std::string q_raw;
		if (!hf_read_file_string(hf_join_path(dir_path, fname), q_raw))
			continue;
		JsonValue q_root;
		if (json_parse(q_raw, q_root, nullptr) != 0 || !q_root.is_object())
			continue;
		if (const JsonValue *qm = q_root.find("quant_method");
		    qm && qm->is_string() && !qm->as_string().empty()) {
			out_method = qm->as_string();
			out_algo = extract_quant_algo_from_obj(&q_root);
			return;
		}
		if (find_quant_info_in_obj(&q_root, out_method, out_algo))
			return;
		/* Legacy AutoGPTQ / AutoAWQ quantize_config.json files may omit quant_method. */
		if (std::strcmp(fname, "quantize_config.json") == 0) {
			if (q_root.find("zero_point") != nullptr ||
			    q_root.find("version") != nullptr) {
				out_method = "awq";
				return;
			}
			if (q_root.find("bits") != nullptr &&
			    (q_root.find("desc_act") != nullptr || q_root.find("sym") != nullptr ||
			     q_root.find("damp_percent") != nullptr ||
			     q_root.find("checkpoint_format") != nullptr)) {
				out_method = "gptq";
				return;
			}
		}
	}
}

/* Metadata-mode facade: forwards config/tensor-shape queries and refuses weight access for every format. */
class MetadataOnlyStore final : public ModelStore {
public:
	explicit MetadataOnlyStore(std::unique_ptr<ModelStore> inner) : inner_(std::move(inner)) {}

	bool   is_open() const override { return inner_->is_open(); }
	size_t file_size() const override { return inner_->file_size(); }
	size_t shard_count() const override { return inner_->shard_count(); }

	const TensorView *find_tensor(const std::string &name) const override
	{
		return inner_->find_tensor(name);
	}
	void for_each_tensor(
		const std::function<void(const std::string &, const TensorView &)> &fn) const override
	{
		inner_->for_each_tensor(fn);
	}
	int parse_model_config(ModelConfig &out, std::string *err) const override
	{
		return inner_->parse_model_config(out, err);
	}
	bool has_vision_weights() const override { return inner_->has_vision_weights(); }
	int  parse_vision_config(VisionConfig &out, std::string *err) const override
	{
		return inner_->parse_vision_config(out, err);
	}
	int resolve_tokenizer_source(TokenizerSource &out, std::string *err) const override
	{
		return inner_->resolve_tokenizer_source(out, err);
	}
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &, const uint8_t **,
			       size_t *, std::string *err) const override
	{
		set_err(err, "model store opened in metadata mode; weight access refused: " + tv.name);
		return -EPERM;
	}
	int materialize_bundle(const TensorView &tv, std::vector<std::vector<uint8_t>> &plane_scratch,
			       WeightBundle &, std::string *err) const override
	{
		plane_scratch.clear();
		set_err(err, "model store opened in metadata mode; weight access refused: " + tv.name);
		return -EPERM;
	}
	int materialize_expert_slice(const TensorView &tv, uint32_t,
	                             std::vector<std::vector<uint8_t>> &plane_scratch,
	                             WeightBundle &out, std::string *err) const override
	{
		plane_scratch.clear();
		out = WeightBundle{};
		set_err(err,
		        "model store opened in metadata mode; weight access refused: " + tv.name);
		return -EPERM;
	}
	void for_each_fingerprint_source(
		const std::function<void(const std::string &, const uint8_t *, size_t)> &) const override {}

private:
	std::unique_ptr<ModelStore> inner_;
};

int open_detected_store(const std::string &path,
			std::unique_ptr<ModelStore> &out,
			std::string *err,
			ModelStoreOpenMode mode)
{
	struct stat st{};
	if (stat(path.c_str(), &st) != 0) {
		const int e = errno;
		set_err(err, "model path does not exist: " + path);
		return -e;
	}

	if (S_ISREG(st.st_mode) && file_has_magic4(path, "GGUF")) {
		auto gguf = std::make_unique<GgufFile>();
		int rc = gguf->open(path, err);
		if (rc != 0)
			return rc;
		out = std::move(gguf);
		return 0;
	}

	if (S_ISREG(st.st_mode) && (file_has_magic4(path, "FITQ") || ends_with(path, ".fitq"))) {
		auto fitq = std::make_unique<FitqStore>();
		int rc = fitq->open(path, err, mode);
		if (rc != 0)
			return rc;
		out = std::move(fitq);
		return 0;
	}

	if (S_ISDIR(st.st_mode)) {
		const size_t n_fitq = FitqStore::folder_candidates(path).size();
		if (n_fitq > 1u) {
			set_err(err, "ambiguous model folder with " + std::to_string(n_fitq) +
				     " .fitq files: " + path);
			return -EINVAL;
		}
		if (n_fitq == 1u) {
			auto fitq = std::make_unique<FitqStore>();
			int rc = fitq->open(path, err, mode);
			if (rc != 0)
				return rc;
			out = std::move(fitq);
			return 0;
		}
	}

	const bool is_safetensors = S_ISDIR(st.st_mode) ||
				    (S_ISREG(st.st_mode) && ends_with(path, ".safetensors"));
	if (is_safetensors) {
		const std::string dir = S_ISDIR(st.st_mode) ? path : hf_parent_dir(path);
		std::string qmethod;
		std::string qalgo;
		inspect_safetensors_quant_info(dir, qmethod, qalgo);
		if (qmethod == "fp8" || qmethod == "fbgemm_fp8") {
			auto store = std::make_unique<Fp8SafetensorsStore>();
			int rc = store->open(path, err);
			if (rc != 0)
				return rc;
			out = std::move(store);
			return 0;
		}
		if (qmethod == "exl3") {
			auto store = std::make_unique<Exl3SafetensorsStore>();
			int rc = store->open(path, err);
			if (rc != 0)
				return rc;
			out = std::move(store);
			return 0;
		}
		if (qmethod == "mxfp4" || qmethod == "nvfp4") {
			auto store = std::make_unique<Fp4SafetensorsStore>();
			int rc = store->open(path, err);
			if (rc != 0)
				return rc;
			out = std::move(store);
			return 0;
		}
		if (qmethod == "modelopt") {
			if (qalgo == "NVFP4" || qalgo == "nvfp4" ||
			    qalgo == "FP4" || qalgo == "fp4") {
				auto store = std::make_unique<Fp4SafetensorsStore>();
				int rc = store->open(path, err);
				if (rc != 0)
					return rc;
				out = std::move(store);
				return 0;
			}
			set_err(err, "unsupported modelopt quant_algo '" + qalgo +
				     "' in " + dir + " (only NVFP4/FP4 is supported)");
			return -ENOTSUP;
		}
		if (qmethod == "compressed-tensors") {
			auto store = std::make_unique<CompressedTensorsSafetensorsStore>();
			int rc = store->open(path, err);
			if (rc != 0)
				return rc;
			out = std::move(store);
			return 0;
		}
		if (qmethod == "awq" || qmethod == "gptq") {
			auto store = std::make_unique<AwqGptqSafetensorsStore>();
			int rc = store->open(path, err);
			if (rc != 0)
				return rc;
			out = std::move(store);
			return 0;
		}
		if (qmethod == "exl2") {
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
	if (!ptr && nbytes > 0u) {
		set_err(err, "materialize_tensor returned null data with non-zero size");
		return -EINVAL;
	}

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
		out.materialized     = (mv.data != nullptr);
		out.n_planes         = 1u;
		out.planes[0].data   = mv.data;
		out.planes[0].nbytes = mv.nbytes;
		out.planes[0].dtype  = PlaneDtype::RawBlock;
	}
	return 0;
}

int ModelStore::materialize_expert_slice(const TensorView &tv, uint32_t expert_id,
                                         std::vector<std::vector<uint8_t>> &plane_scratch,
                                         WeightBundle &out, std::string *err) const
{
	plane_scratch.clear();
	out = WeightBundle{};
	if (tv.ndims < 3u || tv.dims[0] == 0u || tv.dims[1] == 0u || expert_id >= tv.dims[2]) {
		set_err(err, "invalid expert slice request for tensor '" + tv.name + "'");
		return -EINVAL;
	}

	WeightBundle full{};
	int rc = materialize_bundle(tv, plane_scratch, full, err);
	if (rc != 0)
		return rc;
	if (!full.materialized || full.n_planes == 0u || full.n_planes > kMaxWeightPlanes) {
		set_err(err,
		        "unmaterialized bundle in materialize_expert_slice('" + tv.name + "')");
		return -EINVAL;
	}

	for (uint32_t p = 0u; p < full.n_planes; p++) {
		WeightPlane &pl = full.planes[p];
		uint64_t exp_stride = 0u;
		size_t byte_off = 0u, slice_bytes = 0u;
		if (!pl.data ||
		    weight_plane_expert_slice_span(pl, tv.dims[1], expert_id, 1u, exp_stride,
		                                   byte_off, slice_bytes) != 0 ||
		    slice_bytes == 0u) {
			set_err(err, "expert slice bounds check failed for '" + tv.name + "'");
			return -EINVAL;
		}
		pl.data += byte_off;
		pl.nbytes = slice_bytes;
		pl.expert_stride = (pl.expert_stride == 0u && byte_off == 0u && exp_stride == 0u)
		                           ? 0u
		                           : exp_stride;
	}
	out = full;
	return 0;
}

void ModelStore::for_each_fingerprint_source(
	const std::function<void(const std::string &, const uint8_t *, size_t)> &fn) const
{
	std::vector<std::vector<uint8_t>> scratch;
	for_each_tensor([&](const std::string &name, const TensorView &tv) {
		if (tv.total_nbytes() == 0u)
			return;
		WeightBundle wb{};
		if (materialize_bundle(tv, scratch, wb, nullptr) != 0 ||
		    wb.n_planes == 0u || !wb.planes[0].data)
			return;
		const uint64_t rows = (tv.ndims >= 2u) ? tv.dims[1] : 1u;
		uint64_t outer_slices = (tv.ndims >= 3u) ? tv.dims[2] : 1u;
		if (tv.ndims >= 4u) {
			if (outer_slices != 0u &&
			    tv.dims[3] > std::numeric_limits<uint64_t>::max() / outer_slices)
				return;
			outer_slices *= tv.dims[3];
		}
		size_t span_bytes = 0u;
		if (outer_slices > 1u) {
			uint64_t exp_stride = 0u;
			size_t byte_off = 0u, slice_len = 0u;
			if (outer_slices > std::numeric_limits<uint32_t>::max() ||
			    weight_plane_expert_slice_span(wb.planes[0], rows, 0u,
			                                   static_cast<uint32_t>(outer_slices),
			                                   exp_stride, byte_off, slice_len) != 0 ||
			    byte_off != 0u || slice_len == 0u)
				return;
			span_bytes = slice_len;
		} else {
			uint64_t plane_bytes = 0u;
			if (weight_plane_byte_span(wb.planes[0], rows, false, plane_bytes) != 0 ||
			    plane_bytes == 0u ||
			    plane_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
				return;
			span_bytes = static_cast<size_t>(plane_bytes);
		}
		fn(name, wb.planes[0].data, span_bytes);
	});
}

int open_model_store(const std::string &path,
		     std::unique_ptr<ModelStore> &out,
		     std::string *err,
		     ModelStoreOpenMode mode)
{
	out.reset();
	std::unique_ptr<ModelStore> store;
	const int rc = open_detected_store(path, store, err, mode);
	if (rc != 0)
		return rc;
	if (mode == ModelStoreOpenMode::Metadata)
		store = std::make_unique<MetadataOnlyStore>(std::move(store));
	out = std::move(store);
	return 0;
}

} /* namespace cinder */
