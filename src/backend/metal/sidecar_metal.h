/*
 * Cinder: engine/sidecar_metal.h
 *
 * Standalone Apple Silicon Metal 3.1 / Metal 4 SidecarDrafterHost adapter for
 * DFlash2 and EAGLE-3 speculative drafters (-fno-objc-arc), sharing
 * MetalRuntime and MetalQuantRegistry with the target MetalBackend via
 * MetalSidecarTargetBridge / SidecarTargetBridge.
 */
#ifndef CINDER_ENGINE_SIDECAR_METAL_H
#define CINDER_ENGINE_SIDECAR_METAL_H

#include "backend/metal/quant/metal_quant_ops.h"
#include "backend/metal/metal_runtime.h"
#include "backend/common/sidecar_host.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cinder
{

/*
 * Per-operation Metal trunk bridge passed to make_metal_sidecar_drafter_host().
 * Extends SidecarTargetBridge (non-owning target embed/head/tap-stage views)
 * with Metal-specific execution settings and target tap-layer hooks.
 */
struct MetalSidecarTargetBridge {
	std::function<SidecarTargetBridge()> target_view;
	std::function<int(const std::vector<uint32_t> &ids, std::string *why)> validate_tap_layers;
	std::function<void(const std::vector<uint32_t> &tap_layers)> on_drafter_loaded;
	std::function<void()> invalidate_tap_stage;
	std::function<int()> sync_target;
	std::function<MatmulPath()> matmul_path;
	std::function<HeadScreenMode()> head_screen_mode;
};

/*
 * Zero-copy Metal SidecarDrafterHost owning DFlash2 and EAGLE-3 drafter
 * pipelines, weights, KV caches, and scratch buffers through MetalRuntime and
 * MetalQuantRegistry.
 */
class SidecarMetalHost final : public SidecarDrafterHost
{
public:
	SidecarMetalHost(MetalRuntime &rt, MetalQuantRegistry &qreg,
	                 MetalSidecarTargetBridge bridge);
	~SidecarMetalHost() override;

	SidecarMetalHost(const SidecarMetalHost &) = delete;
	SidecarMetalHost &operator=(const SidecarMetalHost &) = delete;

	int load(SidecarDrafterKind kind, const std::string &dir,
	         std::string *err = nullptr) override;
	bool has_loaded(SidecarDrafterKind kind) const override;
	uint32_t max_draft_tokens() const override;
	uint32_t block_size() const override;
	int propose(int32_t anchor_token, uint32_t pos, uint32_t max_drafts,
	            SidecarDraftResult &out, bool want_logits = false,
	            std::string *err = nullptr) override;
	int commit_taps(const int32_t *accepted_tokens, uint32_t n_accepted) override;
	int rollback_kv(size_t new_kv_len, std::string *err = nullptr) override;
	int reset_state() override;

	const std::vector<uint32_t> &loaded_tap_layers() const;
	int sync();
	void clear();

private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

std::unique_ptr<SidecarDrafterHost>
make_metal_sidecar_drafter_host(MetalRuntime &rt, MetalQuantRegistry &qreg,
                                const MetalSidecarTargetBridge &bridge);

} /* namespace cinder */

#endif /* CINDER_ENGINE_SIDECAR_METAL_H */
