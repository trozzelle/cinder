/*
 * Cinder CLI: src/cli/cinder_ollama_store.h
 *
 * Persistent store of custom Ollama models (`/api/create` with `from`): each entry names a backing
 * model id plus a system prompt, template, adapters and sampling defaults. Stored as
 * `<models_dir>/.cinder-ollama-models.json` (`{"version": 1, "models": [...]}`), written atomically
 * with mode 0600; symlinks at the directory or manifest are refused.
 */
#ifndef CINDER_CLI_OLLAMA_STORE_H
#define CINDER_CLI_OLLAMA_STORE_H

#include "cli/cinder_router_config.h"
#include "base/json.h"
#include "base/ollama_protocol.h"

#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cinder::cli {

/* 1..128 bytes of [A-Za-z0-9._:-]; not starting with '-' or '.'; no ".."; at most one ':' with non-empty sides. */
bool is_valid_custom_ollama_model_name(std::string_view name);

struct CustomOllamaModel {
	std::string              name;
	std::string              from;          /* canonical backing model id */
	std::string              created_at;    /* RFC 3339 */
	std::string              modified_at;   /* RFC 3339 */
	std::string              system_prompt;
	std::string              template_text;
	std::vector<std::string> adapters;      /* validated named LoRAs on base model */
	RouterProfile            profile;       /* sampling/thinking defaults (profile.name = name, profile.system_prompt = system_prompt) */
};

/* Copy every option present in `opts` (plus thinking controls) that RouterProfile can express into `dst`. */
void apply_ollama_options_to_profile(const OllamaOptions &opts, const std::optional<bool> &enable_thinking,
				     const std::string &reasoning_effort, RouterProfile &dst);

class OllamaModelStore {
public:
	explicit OllamaModelStore(std::string models_dir);

	const std::string &manifest_path() const { return manifest_path_; }

	/* Missing manifest is fine (empty store, returns 0). Returns 0 or a negative errno. */
	int load(std::string *err = nullptr);
	int save(std::string *err = nullptr) const;

	std::vector<CustomOllamaModel>   list() const;
	std::optional<CustomOllamaModel> find(std::string_view name) const;

	/* Insert or replace; persists atomically and restores the previous state when persisting fails. */
	int upsert(CustomOllamaModel model, std::string *err = nullptr);
	/* Absent names set *out_removed = false and return 0. */
	int erase(std::string_view name, bool *out_removed = nullptr, std::string *err = nullptr);

	/* Sorted names of custom models whose `from` equals base_id. */
	std::vector<std::string> dependents_of(std::string_view base_id) const;

private:
	int save_locked(std::string *err) const;

	std::string                              models_dir_;
	std::string                              manifest_path_;
	mutable std::mutex                       mu_;
	std::map<std::string, CustomOllamaModel> models_;
};

} /* namespace cinder::cli */

#endif
