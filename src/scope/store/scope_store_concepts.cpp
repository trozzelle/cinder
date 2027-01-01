/*
 * Cinder Scope: scope/store/scope_store_concepts.cpp
 *
 * Concept steering artifacts, synthesized word vectors, and atomic
 * safetensors/JSON artifact persistence under checkpoint directories.
 */
#include "scope/store/scope_store.h"

#include "scope/store/internal/scope_store_internal.h"
#include "scope/store/scope_lens.h"
#include "base/json.h"
#include "core/scope_types.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace cinder::scope
{

namespace fs = std::filesystem;

using store_detail::ensure_non_symlink_dir_chain;
using store_detail::is_non_symlink_dir;
using store_detail::path_chain_has_no_symlink;
using store_detail::read_small_text_file;
using store_detail::sanitize_component;
using store_detail::set_err;
using store_detail::write_text_file_atomic;

uint32_t ScopeStore::count_concepts(const std::string &model_or_ckpt) const
{
	std::string root;
	std::string canon;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (root_dir_.empty())
			return 0u;
		root = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty())
		return 0u;
	const fs::path cdir =
		fs::path(root) / "checkpoints" / sanitize_component(canon) / "concepts";
	std::error_code ec;
	if (!fs::exists(cdir, ec) || !fs::is_directory(cdir, ec))
		return 0u;
	uint32_t count = 0u;
	for (const auto &ent : fs::directory_iterator(cdir, ec)) {
		if (ec || !ent.is_directory())
			continue;
		const fs::path dir = ent.path();
		if (fs::exists(dir / "vectors.safetensors", ec) ||
		    fs::exists(dir / "profile.json", ec))
			count++;
	}
	return count;
}

std::vector<ScopeConceptSummary> ScopeStore::list_concepts(const std::string &model_or_ckpt,
                                                           bool *missing_norms_out) const
{
	if (missing_norms_out)
		*missing_norms_out = false;
	std::vector<ScopeConceptSummary> out;
	std::string root;
	std::string canon;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (root_dir_.empty())
			return out;
		root = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty())
		return out;

	const fs::path cdir =
		fs::path(root) / "checkpoints" / sanitize_component(canon) / "concepts";
	if (!is_non_symlink_dir(cdir))
		return out;

	std::error_code ec;
	for (const auto &ent : fs::directory_iterator(cdir, ec)) {
		if (ec)
			break;
		if (ent.is_symlink(ec) || ec || !ent.is_directory(ec) || ec)
			continue;
		const fs::path dir = ent.path();
		const std::string name = dir.filename().string();
		if (!is_valid_steer_name(name))
			continue;
		const fs::path vec_path = dir / "vectors.safetensors";
		const fs::path prof_path = dir / "profile.json";
		const bool has_vec =
			fs::exists(vec_path, ec) && !ec && !fs::is_symlink(vec_path, ec);
		const bool has_prof =
			fs::exists(prof_path, ec) && !ec && !fs::is_symlink(prof_path, ec);
		if (!has_vec && !has_prof)
			continue;

		ScopeConceptSummary s;
		s.name = name;
		s.title = name;
		s.model = canon;
		s.has_vectors = has_vec;

		if (has_prof && read_small_text_file(prof_path, s.profile_json)) {
			JsonValue pj;
			std::string perr;
			if (json_parse(s.profile_json, pj, &perr) == 0 && pj.is_object()) {
				if (const JsonValue *v = pj.find("title");
				    v && v->is_string() && !v->as_string().empty())
					s.title = v->as_string();
				if (const JsonValue *v = pj.find("description");
				    v && v->is_string())
					s.description = v->as_string();
				if (const JsonValue *v = pj.find("model");
				    v && v->is_string() && !v->as_string().empty())
					s.model = v->as_string();
				if (const JsonValue *v = pj.find("texts"); v && v->is_string())
					s.texts = v->as_string();
				if (const JsonValue *v = pj.find("error"); v && v->is_string())
					s.error = v->as_string();
			} else {
				s.error = perr.empty() ? "invalid profile.json" : perr;
			}
		}

		(void)read_small_text_file(dir / "calibration.json", s.calibration_json);
		(void)read_small_text_file(dir / "chats.json", s.chats_json);

		if (has_vec) {
			std::map<std::string, ScopeTensor> tensors;
			std::string terr;
			if (read_scope_safetensors(vec_path.string(), tensors, &terr) == 0) {
				s.has_layer_norms = (tensors.find("layer_norms") != tensors.end());
				if (!s.has_layer_norms && missing_norms_out)
					*missing_norms_out = true;
			} else if (s.error.empty()) {
				s.error = terr.empty() ? "invalid vectors.safetensors" : terr;
			}
		}

		out.push_back(std::move(s));
	}

	std::sort(out.begin(), out.end(),
	          [](const ScopeConceptSummary &a, const ScopeConceptSummary &b) {
			  return a.name < b.name;
		  });
	return out;
}

int ScopeStore::get_concept_chats_json(const std::string &model_or_ckpt, const std::string &name,
                                       std::string &chats_json_out, std::string *err) const
{
	chats_json_out.clear();
	if (!is_valid_steer_name(name)) {
		set_err(err, "invalid concept name");
		return -EINVAL;
	}
	std::string root;
	std::string canon;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (root_dir_.empty()) {
			set_err(err, "scope store is not open");
			return -EINVAL;
		}
		root = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty()) {
		set_err(err, "unknown model or checkpoint");
		return -ENOENT;
	}
	const std::string safe_ckpt = sanitize_component(canon);
	if (!path_chain_has_no_symlink(
		    fs::path(root), {"checkpoints", safe_ckpt, "concepts", name, "chats.json"})) {
		set_err(err, "no saved calibration chats for concept: " + name);
		return -ENOENT;
	}
	const fs::path chats_path =
		fs::path(root) / "checkpoints" / safe_ckpt / "concepts" / name / "chats.json";
	if (!read_small_text_file(chats_path, chats_json_out)) {
		set_err(err, "no saved calibration chats for concept: " + name);
		return -ENOENT;
	}
	return 0;
}

int ScopeStore::delete_concept(const std::string &model_or_ckpt, const std::string &name,
                               std::string *canonical_ckpt_out, std::string *err)
{
	if (!is_valid_steer_name(name)) {
		set_err(err, "invalid concept name");
		return -EINVAL;
	}
	std::string root;
	std::string canon;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (root_dir_.empty()) {
			set_err(err, "scope store is not open");
			return -EINVAL;
		}
		root = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty()) {
		set_err(err, "unknown model or checkpoint");
		return -ENOENT;
	}
	if (canonical_ckpt_out)
		*canonical_ckpt_out = canon;

	const std::string safe_ckpt = sanitize_component(canon);
	if (!path_chain_has_no_symlink(fs::path(root),
	                               {"checkpoints", safe_ckpt, "concepts", name})) {
		set_err(err, "concept not found: " + name);
		return -ENOENT;
	}
	const fs::path target = fs::path(root) / "checkpoints" / safe_ckpt / "concepts" / name;
	if (!is_non_symlink_dir(target)) {
		set_err(err, "concept not found: " + name);
		return -ENOENT;
	}

	/* Remove only regular files inside target (refuse symlinks or nested subdirectories). */
	std::error_code ec;
	std::vector<fs::path> files_to_remove;
	for (const auto &ent : fs::directory_iterator(target, ec)) {
		if (ec) {
			set_err(err, "failed to enumerate concept directory: " + ec.message());
			return -EIO;
		}
		const fs::file_status st = ent.symlink_status(ec);
		if (ec || st.type() == fs::file_type::symlink ||
		    st.type() != fs::file_type::regular) {
			set_err(err,
			        "refusing to delete non-regular entry inside concept directory");
			return -EPERM;
		}
		files_to_remove.push_back(ent.path());
	}
	for (const fs::path &fp : files_to_remove) {
		(void)fs::remove(fp, ec);
		if (ec) {
			set_err(err, "failed to delete concept file: " + ec.message());
			return -EIO;
		}
	}
	(void)fs::remove(target, ec);
	if (ec) {
		set_err(err, "failed to delete concept directory: " + ec.message());
		return -EIO;
	}
	return 0;
}

int ScopeStore::save_word_vectors(const std::string &model_or_ckpt, const std::string &name,
                                  const std::string &word, int32_t token_id, uint32_t band_lo,
                                  uint32_t band_hi,
                                  const std::map<std::string, ScopeTensor> &tensors,
                                  std::string *err)
{
	if (!is_valid_steer_name(name) || tensors.empty()) {
		set_err(err, "invalid word vector name or empty tensors");
		return -EINVAL;
	}
	std::string root;
	std::string canon;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (root_dir_.empty()) {
			set_err(err, "scope store is not open");
			return -EINVAL;
		}
		root = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty()) {
		set_err(err, "unknown model or checkpoint");
		return -ENOENT;
	}

	const std::string safe_ckpt = sanitize_component(canon);
	const fs::path ckpt_dir = fs::path(root) / "checkpoints" / safe_ckpt;
	const fs::path concept_collision = ckpt_dir / "concepts" / name;
	std::error_code ec;
	const fs::file_status col_st = fs::symlink_status(concept_collision, ec);
	if (!ec && col_st.type() != fs::file_type::not_found) {
		set_err(err, "concept '" + name + "' already exists for this checkpoint");
		return -EEXIST;
	}

	if (!ensure_non_symlink_dir_chain(fs::path(root),
	                                  {"checkpoints", safe_ckpt, "words", name})) {
		set_err(err, "failed to create safe word vector directory");
		return -EIO;
	}
	const fs::path word_dir = ckpt_dir / "words" / name;

	const fs::path vec_tmp = word_dir / "vectors.safetensors.tmp";
	const fs::path vec_dst = word_dir / "vectors.safetensors";
	int rc = write_scope_safetensors(vec_tmp.string(), tensors, err);
	if (rc != 0)
		return rc;
	fs::rename(vec_tmp, vec_dst, ec);
	if (ec) {
		(void)fs::remove(vec_tmp, ec);
		set_err(err, "failed to commit word vectors.safetensors");
		return -EIO;
	}

	JsonValue meta = JsonValue::make_object();
	meta["name"] = name;
	meta["source"] = "words";
	meta["word"] = word;
	meta["token_id"] = static_cast<int64_t>(token_id);
	meta["model"] = canon;
	JsonValue band = JsonValue::make_array();
	band.push_back(JsonValue(static_cast<int64_t>(band_lo)));
	band.push_back(JsonValue(static_cast<int64_t>(band_hi)));
	meta["band"] = std::move(band);

	const fs::path meta_tmp = word_dir / "word.json.tmp";
	const fs::path meta_dst = word_dir / "word.json";
	{
		std::ofstream ofs(meta_tmp, std::ios::binary | std::ios::trunc);
		if (!ofs) {
			set_err(err, "failed to write word.json");
			return -EIO;
		}
		ofs << json_stringify(meta);
		if (!ofs.good()) {
			set_err(err, "failed to flush word.json");
			return -EIO;
		}
	}
	fs::rename(meta_tmp, meta_dst, ec);
	if (ec) {
		(void)fs::remove(meta_tmp, ec);
		set_err(err, "failed to commit word.json");
		return -EIO;
	}
	return 0;
}

int ScopeStore::load_steer_vectors(const std::string &model_or_ckpt, const std::string &name,
                                   std::map<std::string, ScopeTensor> &out_tensors,
                                   bool &is_word_vector_out, std::string *err) const
{
	out_tensors.clear();
	is_word_vector_out = false;
	if (!is_valid_steer_name(name)) {
		set_err(err, "invalid steer vector name");
		return -EINVAL;
	}
	std::string root;
	std::string canon;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (root_dir_.empty()) {
			set_err(err, "scope store is not open");
			return -EINVAL;
		}
		root = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty()) {
		set_err(err, "unknown model or checkpoint");
		return -ENOENT;
	}

	const std::string safe_ckpt = sanitize_component(canon);
	const fs::path ckpt_dir = fs::path(root) / "checkpoints" / safe_ckpt;
	const fs::path concept_vecs = ckpt_dir / "concepts" / name / "vectors.safetensors";
	const fs::path word_vecs = ckpt_dir / "words" / name / "vectors.safetensors";
	if (path_chain_has_no_symlink(fs::path(root), {"checkpoints", safe_ckpt, "concepts", name,
	                                               "vectors.safetensors"})) {
		is_word_vector_out = false;
		return read_scope_safetensors(concept_vecs.string(), out_tensors, err);
	}
	if (path_chain_has_no_symlink(fs::path(root), {"checkpoints", safe_ckpt, "words", name,
	                                               "vectors.safetensors"})) {
		is_word_vector_out = true;
		return read_scope_safetensors(word_vecs.string(), out_tensors, err);
	}
	set_err(err, "steer vector not found: " + name);
	return -ENOENT;
}

bool ScopeStore::has_word_vectors(const std::string &model_or_ckpt, const std::string &name) const
{
	if (!is_valid_steer_name(name))
		return false;
	const std::string cdir_s = checkpoint_dir(model_or_ckpt);
	if (cdir_s.empty())
		return false;
	std::error_code ec;
	return fs::exists(fs::path(cdir_s) / "words" / name, ec);
}

int ScopeStore::save_concept_artifacts(const std::string &model_or_ckpt, const std::string &name,
                                       const std::map<std::string, ScopeTensor> &vectors,
                                       const std::string &profile_json,
                                       const std::string &corpus_json, std::string *err)
{
	if (!is_valid_steer_name(name)) {
		set_err(err, "invalid concept name");
		return -EINVAL;
	}
	std::string root;
	std::string canon;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (root_dir_.empty()) {
			set_err(err, "scope store is not open");
			return -EINVAL;
		}
		root = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty()) {
		set_err(err, "unknown model or checkpoint");
		return -ENOENT;
	}
	const std::string safe_ckpt = sanitize_component(canon);
	{
		std::error_code wec;
		if (fs::exists(fs::path(root) / "checkpoints" / safe_ckpt / "words" / name, wec)) {
			set_err(err, "a word steer with the same name already exists: " + name);
			return -EEXIST;
		}
	}
	if (!ensure_non_symlink_dir_chain(fs::path(root),
	                                  {"checkpoints", safe_ckpt, "concepts", name})) {
		set_err(err, "failed to create safe concept directory");
		return -EIO;
	}
	const fs::path cdir = fs::path(root) / "checkpoints" / safe_ckpt / "concepts" / name;
	std::error_code ec;
	if (!vectors.empty()) {
		const fs::path vtmp = cdir / "vectors.safetensors.tmp";
		const fs::path vdst = cdir / "vectors.safetensors";
		int rc = write_scope_safetensors(vtmp.string(), vectors, err);
		if (rc != 0)
			return rc;
		fs::rename(vtmp, vdst, ec);
		if (ec) {
			(void)fs::remove(vtmp, ec);
			set_err(err, "failed to commit concept vectors.safetensors");
			return -EIO;
		}
	}
	if (!profile_json.empty()) {
		int rc = write_text_file_atomic(cdir / "profile.json", profile_json, err);
		if (rc != 0)
			return rc;
	}
	if (!corpus_json.empty()) {
		int rc = write_text_file_atomic(cdir / "corpus.json", corpus_json, err);
		if (rc != 0)
			return rc;
	}
	return 0;
}

int ScopeStore::save_concept_calibration(const std::string &model_or_ckpt, const std::string &name,
                                         const std::string &calibration_json,
                                         const std::string &chats_json, std::string *err)
{
	if (!is_valid_steer_name(name)) {
		set_err(err, "invalid concept name");
		return -EINVAL;
	}
	std::string root;
	std::string canon;
	{
		std::lock_guard<std::mutex> lk(db_mu_);
		if (root_dir_.empty()) {
			set_err(err, "scope store is not open");
			return -EINVAL;
		}
		root = root_dir_;
		canon = resolve_canonical_locked(model_or_ckpt);
	}
	if (canon.empty()) {
		set_err(err, "unknown model or checkpoint");
		return -ENOENT;
	}
	const std::string safe_ckpt = sanitize_component(canon);
	if (!ensure_non_symlink_dir_chain(fs::path(root),
	                                  {"checkpoints", safe_ckpt, "concepts", name})) {
		set_err(err, "failed to create safe concept directory");
		return -EIO;
	}
	const fs::path cdir = fs::path(root) / "checkpoints" / safe_ckpt / "concepts" / name;
	if (!calibration_json.empty()) {
		int rc = write_text_file_atomic(cdir / "calibration.json", calibration_json, err);
		if (rc != 0)
			return rc;
	}
	if (!chats_json.empty()) {
		int rc = write_text_file_atomic(cdir / "chats.json", chats_json, err);
		if (rc != 0)
			return rc;
	}
	return 0;
}

} /* namespace cinder::scope */
