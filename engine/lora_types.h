/*
 * Cinder: engine/lora_types.h
 *
 * Pure zero-GPU LoRA CLI specification and active adapter binding descriptors
 * shared by EngineOptions, engine_options parsing, and the LoRA adapter loader.
 */
#ifndef CINDER_ENGINE_LORA_TYPES_H
#define CINDER_ENGINE_LORA_TYPES_H

#include <cstdint>
#include <string>
#include <string_view>

namespace cinder {

/* CLI / router LoRA specification: "[<name>=]<path>[:<scale>]" */
struct LoraSpec {
	std::string name;
	std::string path;
	float       scale          = 1.0f;
	bool        default_active = true; /* true for unnamed specs, false for named specs */
};

/* Parse "[<name>=]<path>[:<scale>]"; validates name charset and finite scale. */
bool parse_lora_spec(std::string_view s, LoraSpec &out, std::string *err = nullptr);

/* Active runtime adapter binding handed to LoraCapability::set_active_loras(). */
struct ActiveLoraBinding {
	uint32_t adapter_id = 0u;
	float    scale      = 1.0f;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_LORA_TYPES_H */
