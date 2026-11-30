/*
 * Cinder Stage 1b.3: cinderd_hsa.cpp
 *
 * Implements the CINDER_OP_HSA_* daemon RPCs over mac_linuxgpu's upstream
 * KFD session engine (rt/kfd_session.h, rt/compute.h, rt/dispatch.h,
 * rt/queue.h) and tinygpu_bridge's zero-copy DART slab pool.
 */

#include "cinderd_device.h"
#include "cinderd_hsa.h"
#include "tinygpu_bridge.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <condition_variable>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rt/compute.h>
#include <rt/dispatch.h>
#include <rt/kfd_session.h>
#include <rt/queue.h>

#include "amdgpu_aql_packets.h"
#include "hsa/amd_hsa_queue.h"
#include "hsa/amd_hsa_signal.h"

extern "C" {
struct pci_dev;
struct amdgpu_device;
}

namespace {

constexpr uint32_t kDefaultMinPackets     = 64;
constexpr uint32_t kDefaultMaxPackets     = 4096;
constexpr uint64_t kMaxCopyBytes          = 16ULL << 20;
constexpr uint32_t kMaxPrivateBytes       = amdgpu::kAQLMaxPrivateBytes;
constexpr unsigned int kMaxActiveWaits    = 32;

/* Matches mac_linuxgpu dext/sources/dext_aql.h storage layout */
constexpr uint64_t kAQLStorageBytes   = 16384;
constexpr uint64_t kAQLInactiveOffset = 128;

/* Matches mac_linuxgpu MLG_DEVICE_SPEC layout (query tag 8, 32 x u64 = 256B) */
struct mlg_device_spec_wire {
	uint32_t version;
	uint32_t size;
	uint32_t present;
	uint32_t shader_engines;
	uint32_t shader_arrays_per_se;
	uint32_t backends_per_se;
	uint32_t cus_per_array;
	uint32_t wavefront_size;
	uint32_t max_waves_per_simd;
	uint32_t scratch_slots_per_cu;
	uint32_t lds_bytes;
	uint32_t active_cus;
	uint32_t cu_bitmap[4][4];
	uint32_t active_sa_bitmap;
	uint32_t cc_sa_disable;
	uint32_t user_sa_disable;
	uint32_t active_rb_bitmap;
	uint32_t active_rbs;
};
static_assert(sizeof(mlg_device_spec_wire) <= 32 * sizeof(uint64_t));

struct HsaBoRec {
	struct rt_kfd_bo *bo        = nullptr;
	uint64_t          va        = 0;
	uint64_t          size      = 0;
	uint32_t          domain    = 0;
	uint32_t          pin_count = 0;
};

struct HsaQueueRec {
	struct rt_kfd_queue *queue           = nullptr;
	struct rt_kfd_bo    *ring            = nullptr;
	struct rt_kfd_bo    *metadata        = nullptr;
	struct rt_kfd_bo    *storage         = nullptr;
	struct rt_kfd_bo    *scratch         = nullptr;
	uint64_t             ring_handle     = 0;
	uint64_t             metadata_handle = 0;
	uint64_t             storage_handle  = 0;
	uint64_t             ring_va         = 0;
	uint64_t             metadata_va     = 0;
	uint64_t             storage_va      = 0;
	uint32_t             packets         = 0;
};

} // namespace

struct cinder_hsa_client {
	struct cinder_peer         *peer = nullptr;
	struct rt_kfd_session      *session = nullptr;
	struct rt_queue_geometry    geometry{};
	struct rt_kfd_apertures     apertures{};
	struct rt_kfd_queue_limits  qlimits{};
	std::mutex                  lock;
	uint64_t                    next_bo_handle    = 1;
	uint64_t                    next_queue_handle = 1;
	std::unordered_map<uint64_t, HsaBoRec>    bos;
	std::unordered_map<uint64_t, HsaQueueRec> queues;

	std::mutex                  wait_lock;
	std::condition_variable     wait_cv;
	unsigned int                active_waits = 0;
	bool                        closing      = false;
};

namespace {

void unpin_bo_locked(cinder_hsa_client *c, uint64_t handle)
{
	if (handle == 0)
		return;
	auto it = c->bos.find(handle);
	if (it != c->bos.end() && it->second.pin_count > 0)
		it->second.pin_count--;
}

void unpin_queue_bos_locked(cinder_hsa_client *c, const HsaQueueRec &q)
{
	unpin_bo_locked(c, q.ring_handle);
	unpin_bo_locked(c, q.metadata_handle);
	unpin_bo_locked(c, q.storage_handle);
}

int scratch_allocate(cinder_hsa_client *c, HsaQueueRec &q, amd_queue_t &m, uint32_t lane_bytes)
{
	using namespace amdgpu;
	const auto &g = c->geometry;
	const IPVersion ip{uint8_t(g.gfx_major), uint8_t(g.gfx_minor), uint8_t(g.gfx_revision)};
	const TmpRingLayout tmpring{g.tmpring.waves_mask, g.tmpring.waves_shift,
				    g.tmpring.wave_size_mask, g.tmpring.wave_size_shift};
	uint32_t aligned = 0, waves = 0;
	uint64_t bytes = 0;
	if (!aql_scratch_geometry(ip, tmpring, lane_bytes, g.compute_units, g.engines,
				  g.waves_per_cu, aligned, waves, bytes))
		return -CINDER_LX_EINVAL;

	struct rt_kfd_bo *replacement = nullptr;
	uint64_t va = 0;
	for (; waves >= kAQLScratchMinimumWavesPerEngine; waves -= kAQLScratchMinimumWavesPerEngine) {
		bytes = uint64_t(aligned) * 64 * waves * g.engines;
		if (bytes <= UINT32_MAX &&
		    rt_kfd_bo_alloc(c->session, bytes, 16384, RT_KFD_VRAM,
				    RT_KFD_PLACE_PRIVATE, &replacement) == 0) {
			struct rt_kfd_bo_info bi{};
			if (rt_kfd_bo_info(c->session, replacement, &bi) == 0) {
				va = bi.va;
				break;
			}
			(void)rt_kfd_bo_free(c->session, replacement);
			replacement = nullptr;
		}
		replacement = nullptr;
	}
	if (!replacement)
		return -CINDER_LX_ENOMEM;

	amd_queue_t updated = m;
	if (!aql_scratch_metadata(ip, tmpring, updated, va, bytes, aligned, g.engines, waves)) {
		(void)rt_kfd_bo_free(c->session, replacement);
		return -CINDER_LX_EINVAL;
	}

	int r = rt_kfd_bo_write(c->session, q.metadata,
				offsetof(amd_queue_t, scratch_resource_descriptor),
				updated.scratch_resource_descriptor,
				sizeof(updated.scratch_resource_descriptor));
	if (!r)
		r = rt_kfd_bo_write(c->session, q.metadata,
				    offsetof(amd_queue_t, scratch_backing_memory_location),
				    &updated.scratch_backing_memory_location,
				    sizeof(updated.scratch_backing_memory_location));
	if (!r)
		r = rt_kfd_bo_write(c->session, q.metadata,
				    offsetof(amd_queue_t, scratch_wave64_lane_byte_size),
				    &updated.scratch_wave64_lane_byte_size,
				    sizeof(updated.scratch_wave64_lane_byte_size));
	if (!r)
		r = rt_kfd_bo_write(c->session, q.metadata,
				    offsetof(amd_queue_t, compute_tmpring_size),
				    &updated.compute_tmpring_size,
				    sizeof(updated.compute_tmpring_size));
	if (r) {
		(void)rt_kfd_bo_free(c->session, replacement);
		return r;
	}

	m = updated;
	if (q.scratch)
		(void)rt_kfd_bo_free(c->session, q.scratch);
	q.scratch = replacement;
	return 0;
}

void fill_device_fields(cinder_hsa_client *c, amd_queue_t &m, uint64_t inactive_signal)
{
	m.compute_tmpring_size = 0;
	std::memset(m.scratch_resource_descriptor, 0, sizeof(m.scratch_resource_descriptor));
	m.scratch_backing_memory_location = 0;
	m.scratch_wave64_lane_byte_size = 0;
	m.group_segment_aperture_base_hi = uint32_t(c->apertures.lds_base >> 32);
	m.private_segment_aperture_base_hi = uint32_t(c->apertures.scratch_base >> 32);
	m.max_cu_id = c->geometry.compute_units ? (c->geometry.compute_units - 1) : 0;
	m.max_wave_id = c->geometry.waves_per_cu ? (c->geometry.waves_per_cu - 1) : 0;
	m.queue_inactive_signal.handle = inactive_signal;
}

cinder_hsa_client *ensure_hsa_client(struct cinder_peer *peer,
				     cinder_hsa_client **slot,
				     int peer_pid, const char *peer_comm,
				     int *err_out)
{
	if (*slot) {
		if (err_out) *err_out = 0;
		return *slot;
	}
	struct rt_compute_ctx *cctx = cinderd_device_compute_ctx();
	struct amdgpu_device *adev = cinderd_device_adev();
	if (!cctx || !adev) {
		if (err_out) *err_out = -CINDER_LX_ENODEV;
		return nullptr;
	}

	auto *c = new (std::nothrow) cinder_hsa_client();
	if (!c) {
		if (err_out) *err_out = -CINDER_LX_ENOMEM;
		return nullptr;
	}
	c->peer = peer;

	int r = rt_queue_device_geometry(adev, &c->geometry);
	if (!r)
		r = rt_kfd_session_open(adev, cctx, peer_pid,
					(peer_comm && peer_comm[0]) ? peer_comm : "cinder-hsa",
					&c->session);
	if (!r)
		r = rt_kfd_session_apertures(c->session, &c->apertures);
	if (!r)
		r = rt_kfd_session_queue_limits(c->session, &c->qlimits);
	if (r) {
		if (c->session)
			(void)rt_kfd_session_close(c->session);
		delete c;
		if (err_out) *err_out = r;
		return nullptr;
	}

	fprintf(stderr,
		"[cinderd] client pid=%d (%s): opened KFD compute session (gpu_id=0x%x, slots=%u, win=%llu MiB)\n",
		peer_pid, (peer_comm && peer_comm[0]) ? peer_comm : "?",
		c->apertures.gpu_id, c->qlimits.slots,
		(unsigned long long)(rt_kfd_session_window_size(c->session) >> 20));
	*slot = c;
	if (err_out) *err_out = 0;
	return c;
}

int collect_gtt_range(void *arg, void *cpu, uint64_t bytes)
{
	return cinder_extents_add(static_cast<cinder_extents *>(arg),
				  CINDER_RANGE_CPU, 0, uintptr_t(cpu), bytes);
}

void handle_hsa_info(cinder_hsa_client *c, uint32_t req_id)
{
	struct cinder_kfd_device_facts facts{};
	int fr = cinderd_device_snapshot_facts(&facts);
	if (fr != 0) {
		(void)cinder_peer_reply_simple(c->peer, CINDER_OP_HSA_INFO, req_id, fr, nullptr, 0);
		return;
	}

	cinder_hsa_info_resp resp{};
	resp.registry_id           = 0xC1D3000000000001ULL;
	resp.vendor_id             = facts.vendor_id;
	resp.device_id             = facts.device_id;
	resp.revision_id           = facts.revision_id;
	resp.bdf                   = facts.location_id;
	resp.domain                = facts.domain;
	resp.gfx_major             = c->geometry.gfx_major;
	resp.gfx_minor             = c->geometry.gfx_minor;
	resp.gfx_revision          = c->geometry.gfx_revision;
	resp.gfx_target_version    = facts.gfx_target_version;
	resp.compute_units         = facts.compute_units;
	resp.shader_engines        = facts.shader_engines;
	resp.arrays_per_engine     = facts.arrays_per_engine;
	resp.wavefront_size        = facts.wavefront_size;
	resp.simd_per_cu           = facts.simd_per_cu;
	resp.max_waves_per_simd    = facts.max_waves_per_simd;
	resp.group_segment_bytes   = facts.lds_bytes;
	resp.private_segment_bytes = kMaxPrivateBytes;
	resp.scratch_slots_per_cu  = facts.scratch_slots_per_cu;
	resp.queue_slots           = c->qlimits.slots;
	resp.queue_min_packets     = kDefaultMinPackets;
	resp.queue_max_packets     = kDefaultMaxPackets;
	resp.max_clock_mhz         = facts.max_clock_mhz;
	resp.xnack                 = facts.xnack;
	resp.sramecc               = facts.sramecc;
	resp.xcc_count             = facts.xcc_count;
	resp.timestamp_frequency   = facts.timestamp_frequency_hz;
	resp.l1_bytes              = facts.l1_bytes;
	resp.l2_bytes              = facts.l2_bytes;
	resp.l3_bytes              = facts.l3_bytes;
	resp.total_vram            = facts.total_vram_bytes;
	resp.usable_vram           = facts.usable_vram_bytes;
	resp.visible_vram          = facts.visible_vram_bytes;
	resp.offered_window_bytes  = rt_kfd_session_window_size(c->session);
	resp.gpuvm_base            = c->apertures.gpuvm_base;
	resp.gpuvm_limit           = c->apertures.gpuvm_limit;
	resp.max_copy_bytes        = kMaxCopyBytes;
	std::strncpy(resp.product_name, facts.product_name, sizeof(resp.product_name) - 1);

	struct amdgpu_device *adev = cinderd_device_adev();
	struct rt_device_spec spec{};
	if (adev && rt_device_spec(adev, &spec) == 0) {
		mlg_device_spec_wire w{};
		w.version              = 1u;
		w.size                 = sizeof(w);
		w.present              = spec.present;
		w.shader_engines       = spec.shader_engines;
		w.shader_arrays_per_se = spec.shader_arrays_per_se;
		w.backends_per_se      = spec.backends_per_se;
		w.cus_per_array        = spec.cus_per_array;
		w.wavefront_size       = spec.wavefront_size;
		w.max_waves_per_simd   = spec.max_waves_per_simd;
		w.scratch_slots_per_cu = spec.scratch_slots_per_cu;
		w.lds_bytes            = spec.lds_bytes;
		w.active_cus           = spec.active_cus;
		std::memcpy(w.cu_bitmap, spec.cu_bitmap, sizeof(w.cu_bitmap));
		w.active_sa_bitmap     = spec.active_sa_bitmap;
		w.cc_sa_disable        = spec.cc_sa_disable;
		w.user_sa_disable      = spec.user_sa_disable;
		w.active_rb_bitmap     = spec.active_rb_bitmap;
		w.active_rbs           = spec.active_rbs;
		resp.has_device_spec   = 1u;
		std::memcpy(resp.device_spec_words, &w, sizeof(w));
	}

	(void)cinder_peer_reply_simple(c->peer, CINDER_OP_HSA_INFO, req_id, 0,
			  &resp, sizeof(resp));
}

} // namespace

extern "C" void cinderd_hsa_destroy(struct cinder_hsa_client *c)
{
	if (!c)
		return;
	{
		std::lock_guard<std::mutex> lk(c->wait_lock);
		c->closing = true;
	}

	/* Closing the KFD session destroys events (waking any active waiters),
	 * destroys all queues, unmaps/frees all BOs, and tears down the process. */
	{
		std::lock_guard<std::mutex> lk(c->lock);
		for (auto &kv : c->queues) {
			if (kv.second.queue)
				(void)rt_kfd_queue_destroy(c->session, kv.second.queue);
			if (kv.second.scratch)
				(void)rt_kfd_bo_free(c->session, kv.second.scratch);
			if (kv.second.storage)
				(void)rt_kfd_bo_free(c->session, kv.second.storage);
		}
		c->queues.clear();
		for (auto &kv : c->bos) {
			if (kv.second.bo)
				(void)rt_kfd_bo_free(c->session, kv.second.bo);
		}
		c->bos.clear();
	}

	if (c->session) {
		int r = rt_kfd_session_close(c->session);
		if (r != 0)
			fprintf(stderr, "[cinderd] warning: rt_kfd_session_close returned %d\n", r);
		c->session = nullptr;
	}

	/* Wait for any detached event-wait threads to exit before freeing c */
	{
		std::unique_lock<std::mutex> lk(c->wait_lock);
		c->wait_cv.wait(lk, [&]() { return c->active_waits == 0; });
	}
	delete c;
}

namespace {

void hsa_handle_impl(struct cinder_peer *peer,
		     const struct cinder_slab_ops *slab_ops,
		     struct cinder_hsa_client **slot,
		     int peer_pid, const char *peer_comm,
		     const struct cinder_msg_hdr *hdr,
		     const uint8_t *payload)
{
	int err = 0;
	cinder_hsa_client *c = ensure_hsa_client(peer, slot, peer_pid, peer_comm, &err);
	if (!c) {
		if (!(hdr->flags & CINDER_FLAG_NOREPLY))
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id,
					  err ? err : -CINDER_LX_ENODEV, nullptr, 0);
		return;
	}

	switch (hdr->op) {
	case CINDER_OP_HSA_INFO:
		handle_hsa_info(c, hdr->req_id);
		return;

	case CINDER_OP_HSA_SET_WINDOW: {
		if (hdr->payload_len < sizeof(cinder_hsa_set_window_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_set_window_req req{};
		std::memcpy(&req, payload, sizeof(req));
		int r = rt_kfd_session_set_window(c->session, req.base, req.size);
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_MEM_USAGE: {
		struct rt_compute_ctx *cctx = cinderd_device_compute_ctx();
		struct rt_compute_memory_usage mem{};
		int r = cctx ? rt_compute_memory_usage(cctx, &mem) : -CINDER_LX_ENODEV;
		if (r != 0) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}
		struct cinder_bridge_stats st{};
		cinder_bridge_get_stats(&st);
		cinder_hsa_mem_usage_resp resp{};
		resp.total_bytes    = mem.total_bytes;
		resp.usable_bytes   = mem.usable_bytes;
		resp.used_bytes     = mem.used_bytes;
		resp.free_bytes     = mem.free_bytes;
		resp.gtt_pool_bytes = st.dart_pool_bytes;
		resp.gtt_used_bytes = st.dart_used_bytes;
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_HSA_BO_ALLOC: {
		if (hdr->payload_len < sizeof(cinder_hsa_bo_alloc_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_bo_alloc_req req{};
		std::memcpy(&req, payload, sizeof(req));
		if (req.size == 0 || (req.domain != CINDER_HSA_DOMAIN_GTT &&
				      req.domain != CINDER_HSA_DOMAIN_VRAM &&
				      req.domain != CINDER_HSA_DOMAIN_VRAM_HOSTABLE)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}

		const bool is_gtt      = (req.domain == CINDER_HSA_DOMAIN_GTT);
		const bool in_window   = (req.domain == CINDER_HSA_DOMAIN_GTT ||
					  req.domain == CINDER_HSA_DOMAIN_VRAM_HOSTABLE);
		struct rt_kfd_bo *bo = nullptr;
		int r = rt_kfd_bo_alloc(c->session, req.size,
					req.alignment ? req.alignment : 16384u,
					is_gtt ? RT_KFD_GTT : RT_KFD_VRAM,
					in_window ? RT_KFD_PLACE_WINDOW : RT_KFD_PLACE_PRIVATE,
					&bo);
		if (r != 0) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}
		struct rt_kfd_bo_info bi{};
		r = rt_kfd_bo_info(c->session, bo, &bi);
		if (r != 0) {
			(void)rt_kfd_bo_free(c->session, bo);
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}

		cinder_extents ext;
		cinder_extents_init(&ext, slab_ops);
		if (is_gtt) {
			r = rt_kfd_bo_cpu_ranges(c->session, bo, collect_gtt_range, &ext);
			if (r != 0 || ext.err != 0 || ext.count == 0) {
				int32_t err_code = ext.err ? ext.err : (r ? r : -CINDER_LX_EFAULT);
				cinder_extents_destroy(&ext);
				(void)rt_kfd_bo_free(c->session, bo);
				(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, err_code, nullptr, 0);
				return;
			}
		}

		uint64_t handle = 0;
		try {
			std::lock_guard<std::mutex> lk(c->lock);
			handle = c->next_bo_handle++;
			c->bos.emplace(handle, HsaBoRec{bo, bi.va, bi.size, req.domain, 0u});
		} catch (...) {
			cinder_extents_destroy(&ext);
			(void)rt_kfd_bo_free(c->session, bo);
			throw;
		}

		cinder_hsa_bo_alloc_resp resp{};
		resp.handle   = handle;
		resp.gpu_va   = bi.va;
		resp.size     = bi.size;
		resp.reserved = 0;
		resp.nextents = ext.count;

		cinder_reply_spec rs{};
		rs.op        = hdr->op;
		rs.req_id    = hdr->req_id;
		rs.status    = 0;
		rs.part0     = &resp;
		rs.part0_len = sizeof(resp);
		if (is_gtt) {
			rs.part1     = ext.items;
			rs.part1_len = ext.count * uint32_t(sizeof(*ext.items));
			rs.slab_mask = ext.slab_mask;
		}
		int32_t sr = cinder_peer_reply(peer, &rs);
		cinder_extents_destroy(&ext);
		if (sr != 0) {
			{
				std::lock_guard<std::mutex> lk(c->lock);
				c->bos.erase(handle);
			}
			(void)rt_kfd_bo_free(c->session, bo);
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, sr, nullptr, 0);
		}
		return;
	}

	case CINDER_OP_HSA_BO_FREE: {
		if (hdr->payload_len < sizeof(cinder_hsa_bo_free_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_bo_free_req req{};
		std::memcpy(&req, payload, sizeof(req));
		struct rt_kfd_bo *bo = nullptr;
		int32_t free_err = 0;
		{
			std::lock_guard<std::mutex> lk(c->lock);
			auto it = c->bos.find(req.handle);
			if (it == c->bos.end()) {
				free_err = -CINDER_LX_ENOENT;
			} else if (it->second.pin_count > 0) {
				free_err = -CINDER_LX_EBUSY;
			} else {
				bo = it->second.bo;
				c->bos.erase(it);
			}
		}
		if (free_err != 0) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, free_err, nullptr, 0);
			return;
		}
		int r = rt_kfd_bo_free(c->session, bo);
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_BO_READ: {
		if (hdr->payload_len < sizeof(cinder_hsa_bo_read_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_bo_read_req req{};
		std::memcpy(&req, payload, sizeof(req));
		if (req.size > CINDER_MAX_PAYLOAD_BYTES) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_E2BIG, nullptr, 0);
			return;
		}
		struct rt_kfd_bo *bo = nullptr;
		{
			std::lock_guard<std::mutex> lk(c->lock);
			auto it = c->bos.find(req.handle);
			if (it != c->bos.end()) bo = it->second.bo;
		}
		if (!bo) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOENT, nullptr, 0);
			return;
		}
		std::vector<uint8_t> buf(req.size);
		int r = rt_kfd_bo_read(c->session, bo, req.offset, buf.data(), buf.size());
		if (r != 0)
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
		else
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, buf.data(), uint32_t(buf.size()));
		return;
	}

	case CINDER_OP_HSA_BO_WRITE: {
		if (hdr->payload_len < sizeof(cinder_hsa_bo_write_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_bo_write_req req{};
		std::memcpy(&req, payload, sizeof(req));
		if (hdr->payload_len - sizeof(req) < req.size) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		struct rt_kfd_bo *bo = nullptr;
		{
			std::lock_guard<std::mutex> lk(c->lock);
			auto it = c->bos.find(req.handle);
			if (it != c->bos.end()) bo = it->second.bo;
		}
		if (!bo) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOENT, nullptr, 0);
			return;
		}
		int r = rt_kfd_bo_write(c->session, bo, req.offset, payload + sizeof(req), size_t(req.size));
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_BO_COPY: {
		if (hdr->payload_len < sizeof(cinder_hsa_bo_copy_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_bo_copy_req req{};
		std::memcpy(&req, payload, sizeof(req));
		struct rt_kfd_bo *src = nullptr, *dst = nullptr;
		{
			std::lock_guard<std::mutex> lk(c->lock);
			auto is = c->bos.find(req.src_handle);
			auto id = c->bos.find(req.dst_handle);
			if (is != c->bos.end()) src = is->second.bo;
			if (id != c->bos.end()) dst = id->second.bo;
		}
		if (!src || !dst) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOENT, nullptr, 0);
			return;
		}
		int r = rt_kfd_bo_copy(c->session, src, req.src_offset, dst, req.dst_offset, req.size);
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_CODE_SYNC: {
		uint32_t timeout_us = 200000;
		if (hdr->payload_len >= sizeof(cinder_hsa_code_sync_req)) {
			cinder_hsa_code_sync_req req{};
			std::memcpy(&req, payload, sizeof(req));
			if (req.timeout_us > 0 && req.timeout_us <= 1000000u)
				timeout_us = req.timeout_us;
		}
		struct rt_compute_ctx *cctx = cinderd_device_compute_ctx();
		uint64_t seq = 0;
		int r = cctx ? rt_compute_cache_sync(cctx, timeout_us, &seq) : -CINDER_LX_ENODEV;
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_QUEUE_CREATE: {
		if (hdr->payload_len < sizeof(cinder_hsa_queue_create_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_queue_create_req req{};
		std::memcpy(&req, payload, sizeof(req));
		if (req.packets < kDefaultMinPackets || req.packets > kDefaultMaxPackets ||
		    (req.packets & (req.packets - 1)) != 0 ||
		    req.ring_handle == req.metadata_handle) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}

		HsaBoRec ring_rec{}, meta_rec{};
		int32_t lookup_err = 0;
		{
			std::lock_guard<std::mutex> lk(c->lock);
			auto ir = c->bos.find(req.ring_handle);
			auto im = c->bos.find(req.metadata_handle);
			if (ir == c->bos.end() || im == c->bos.end()) {
				lookup_err = -CINDER_LX_ENOENT;
			} else if (ir->second.domain != CINDER_HSA_DOMAIN_GTT ||
				   im->second.domain != CINDER_HSA_DOMAIN_GTT ||
				   ir->second.size < uint64_t(req.packets) * 64u ||
				   im->second.size < sizeof(amd_queue_t)) {
				lookup_err = -CINDER_LX_EINVAL;
			} else if (ir->second.pin_count == UINT32_MAX ||
				   im->second.pin_count == UINT32_MAX) {
				lookup_err = -CINDER_LX_EOVERFLOW;
			} else {
				ir->second.pin_count++;
				im->second.pin_count++;
				ring_rec = ir->second;
				meta_rec = im->second;
			}
		}
		if (lookup_err != 0) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, lookup_err, nullptr, 0);
			return;
		}

		HsaQueueRec q{};
		q.ring            = ring_rec.bo;
		q.metadata        = meta_rec.bo;
		q.ring_handle     = req.ring_handle;
		q.metadata_handle = req.metadata_handle;
		q.storage_handle  = 0;
		q.ring_va         = ring_rec.va;
		q.metadata_va     = meta_rec.va;
		q.packets         = req.packets;

		amd_queue_t m{};
		int r = rt_kfd_bo_read(c->session, meta_rec.bo, 0, &m, sizeof(m));
		if (r != 0) {
			{
				std::lock_guard<std::mutex> lk(c->lock);
				unpin_queue_bos_locked(c, q);
			}
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}

		r = rt_kfd_bo_alloc(c->session, kAQLStorageBytes, kAQLStorageBytes,
				    RT_KFD_GTT, RT_KFD_PLACE_PRIVATE, &q.storage);
		if (!r) {
			struct rt_kfd_bo_info si{};
			r = rt_kfd_bo_info(c->session, q.storage, &si);
			q.storage_va = si.va;
		}
		if (!r) {
			amd_signal_t inactive{};
			inactive.kind = AMD_SIGNAL_KIND_USER;
			r = rt_kfd_bo_write(c->session, q.storage, kAQLInactiveOffset,
					    &inactive, sizeof(inactive));
		}
		if (!r) {
			const uint32_t requested = m.scratch_wave64_lane_byte_size;
			fill_device_fields(c, m, q.storage_va + kAQLInactiveOffset);
			if (requested)
				r = scratch_allocate(c, q, m, requested);
		}
		if (!r)
			r = rt_kfd_bo_write(c->session, q.metadata, 0, &m, sizeof(m));
		if (!r) {
			struct rt_kfd_queue_desc desc{};
			desc.ring          = q.ring;
			desc.ring_bytes    = q.packets * 64u;
			desc.read_pointer  = q.metadata_va + offsetof(amd_queue_t, read_dispatch_id);
			desc.write_pointer = q.metadata_va + offsetof(amd_queue_t, write_dispatch_id);
			desc.priority      = 0;
			r = rt_kfd_queue_create(c->session, &desc, &q.queue);
		}
		if (r != 0) {
			if (q.scratch) (void)rt_kfd_bo_free(c->session, q.scratch);
			if (q.storage) (void)rt_kfd_bo_free(c->session, q.storage);
			{
				std::lock_guard<std::mutex> lk(c->lock);
				unpin_queue_bos_locked(c, q);
			}
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}

		uint64_t qh = 0;
		try {
			std::lock_guard<std::mutex> lk(c->lock);
			qh = c->next_queue_handle++;
			c->queues.emplace(qh, q);
		} catch (...) {
			(void)rt_kfd_queue_destroy(c->session, q.queue);
			if (q.scratch) (void)rt_kfd_bo_free(c->session, q.scratch);
			if (q.storage) (void)rt_kfd_bo_free(c->session, q.storage);
			{
				std::lock_guard<std::mutex> lk(c->lock);
				unpin_queue_bos_locked(c, q);
			}
			throw;
		}
		cinder_hsa_queue_create_resp resp{ .queue_handle = qh };
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_HSA_QUEUE_KICK: {
		if (hdr->payload_len < sizeof(cinder_hsa_queue_kick_req)) {
			if (!(hdr->flags & CINDER_FLAG_NOREPLY))
				(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_queue_kick_req req{};
		std::memcpy(&req, payload, sizeof(req));
		struct rt_kfd_queue *kq = nullptr;
		{
			std::lock_guard<std::mutex> lk(c->lock);
			auto it = c->queues.find(req.queue_handle);
			if (it != c->queues.end())
				kq = it->second.queue;
		}
		if (!kq) {
			if (!(hdr->flags & CINDER_FLAG_NOREPLY))
				(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOENT, nullptr, 0);
			return;
		}
		int r = rt_kfd_queue_kick_nowait(c->session, kq, req.packet_index);
		if (r == -CINDER_LX_EAGAIN)
			r = rt_kfd_queue_kick(c->session, kq, req.packet_index);
		if (!(hdr->flags & CINDER_FLAG_NOREPLY))
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_QUEUE_SERVICE: {
		if (hdr->payload_len < sizeof(cinder_hsa_queue_service_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_queue_service_req req{};
		std::memcpy(&req, payload, sizeof(req));

		cinder_hsa_queue_service_resp resp{};
		struct rt_kfd_fault fault{};
		int fr = rt_kfd_session_fault(c->session, &fault);
		if (fr == 1) {
			resp.fault_va = fault.va;
			resp.fault_flags = 1u |
				(fault.not_present ? 2u : 0u) |
				(fault.read_only   ? 4u : 0u) |
				(fault.no_execute  ? 8u : 0u) |
				(fault.imprecise   ? 16u : 0u);
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EFAULT, &resp, sizeof(resp));
			return;
		}

		std::lock_guard<std::mutex> lk(c->lock);
		auto it = c->queues.find(req.queue_handle);
		if (it == c->queues.end()) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOENT, nullptr, 0);
			return;
		}
		HsaQueueRec &q = it->second;
		uint64_t inactive = 0;
		int r = rt_kfd_bo_read(c->session, q.storage, kAQLInactiveOffset + 8, &inactive, 8);
		if (r != 0 || inactive == 0) {
			resp.inactive_value = inactive;
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, &resp, sizeof(resp));
			return;
		}

		if (!(inactive & 0x401u) || (inactive & ~uint64_t(0x401u))) {
			resp.inactive_value = inactive;
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOEXEC, &resp, sizeof(resp));
			return;
		}

		amd_queue_t m{};
		r = rt_kfd_bo_read(c->session, q.metadata, 0, &m, sizeof(m));
		uint32_t required = 0;
		if (!r && m.write_dispatch_id > m.read_dispatch_id) {
			uint64_t avail = m.write_dispatch_id - m.read_dispatch_id;
			if (avail > q.packets) avail = q.packets;
			for (uint64_t i = 0; i < avail; ++i) {
				hsa_kernel_dispatch_packet_t pkt{};
				r = rt_kfd_bo_read(c->session, q.ring,
						   ((m.read_dispatch_id + i) & (q.packets - 1)) * 64u,
						   &pkt, sizeof(pkt));
				if (r) break;
				uint16_t type = pkt.header & 0xFFu;
				if (type == HSA_PACKET_TYPE_INVALID) break;
				if (type == HSA_PACKET_TYPE_KERNEL_DISPATCH && pkt.private_segment_size) {
					required = pkt.private_segment_size;
					break;
				}
			}
		}
		if (!r && required) {
			r = scratch_allocate(c, q, m, required);
			if (!r) {
				uint64_t zero = 0;
				r = rt_kfd_bo_write(c->session, q.storage, kAQLInactiveOffset + 8, &zero, 8);
				if (!r) inactive = 0;
			}
		}
		resp.inactive_value = inactive;
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_HSA_QUEUE_DESTROY: {
		if (hdr->payload_len < sizeof(cinder_hsa_queue_destroy_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_queue_destroy_req req{};
		std::memcpy(&req, payload, sizeof(req));
		HsaQueueRec q{};
		bool found = false;
		{
			std::lock_guard<std::mutex> lk(c->lock);
			auto it = c->queues.find(req.queue_handle);
			if (it != c->queues.end()) {
				q = it->second;
				c->queues.erase(it);
				found = true;
			}
		}
		if (!found) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOENT, nullptr, 0);
			return;
		}
		int r = rt_kfd_queue_destroy(c->session, q.queue);
		if (r == 0) {
			if (q.scratch) (void)rt_kfd_bo_free(c->session, q.scratch);
			if (q.storage) (void)rt_kfd_bo_free(c->session, q.storage);
			std::lock_guard<std::mutex> lk(c->lock);
			unpin_queue_bos_locked(c, q);
		}
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_EVENT_CREATE: {
		struct rt_kfd_event ev{};
		int r = rt_kfd_event_create(c->session, &ev);
		if (r != 0) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}
		cinder_hsa_event_create_resp resp{
			.id         = ev.id,
			.trigger    = ev.trigger,
			.mailbox_va = ev.mailbox_va,
		};
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_HSA_EVENT_DESTROY: {
		if (hdr->payload_len < sizeof(cinder_hsa_event_id_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_event_id_req req{};
		std::memcpy(&req, payload, sizeof(req));
		int r = rt_kfd_event_destroy(c->session, req.id);
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_EVENT_SET: {
		if (hdr->payload_len < sizeof(cinder_hsa_event_id_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_event_id_req req{};
		std::memcpy(&req, payload, sizeof(req));
		int r = rt_kfd_event_set(c->session, req.id);
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_EVENT_WAIT: {
		if (hdr->payload_len < sizeof(cinder_hsa_event_wait_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_event_wait_req req{};
		std::memcpy(&req, payload, sizeof(req));
		if (req.count == 0 || req.count > RT_KFD_WAIT_EVENTS_MAX ||
		    req.count > (sizeof(req.ids) / sizeof(req.ids[0]))) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		struct rt_kfd_wait *w = nullptr;
		int r = rt_kfd_wait_begin(c->session, req.ids, req.count, int(req.all), req.timeout_ms, &w);
		if (r != 0) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}

		int32_t wait_err = 0;
		{
			std::lock_guard<std::mutex> lk(c->wait_lock);
			if (c->closing)
				wait_err = -CINDER_LX_ESHUTDOWN;
			else if (c->active_waits >= kMaxActiveWaits)
				wait_err = -CINDER_LX_EAGAIN;
			else
				c->active_waits++;
		}
		if (wait_err != 0) {
			rt_kfd_wait_cancel(w);
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, wait_err, nullptr, 0);
			return;
		}

		const uint16_t op = hdr->op;
		const uint32_t req_id = hdr->req_id;
		try {
			std::thread([c, peer, op, req_id, w]() {
				uint32_t wres = 0;
				int wr = rt_kfd_wait_run(w, &wres);
				cinder_hsa_event_wait_resp resp{ .result = wres, .reserved = 0 };
				(void)cinder_peer_reply_simple(peer, op, req_id, wr, &resp, sizeof(resp));
				{
					std::lock_guard<std::mutex> lk(c->wait_lock);
					c->active_waits--;
					if (c->active_waits == 0)
						c->wait_cv.notify_all();
				}
			}).detach();
		} catch (...) {
			{
				std::lock_guard<std::mutex> lk(c->wait_lock);
				if (c->active_waits > 0)
					c->active_waits--;
				c->wait_cv.notify_all();
			}
			rt_kfd_wait_cancel(w);
			(void)cinder_peer_reply_simple(peer, op, req_id, -CINDER_LX_ENOMEM, nullptr, 0);
		}
		return;
	}

	case CINDER_OP_HSA_FAULT_QUERY: {
		struct rt_kfd_fault fault{};
		int r = rt_kfd_session_fault(c->session, &fault);
		cinder_hsa_fault_resp resp{};
		if (r == 1) {
			resp.faulted = 1u;
			resp.fault_va = fault.va;
			resp.reason_flags =
				(fault.not_present ? 1u : 0u) |
				(fault.read_only   ? 2u : 0u) |
				(fault.no_execute  ? 4u : 0u) |
				(fault.imprecise   ? 8u : 0u);
		}
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r < 0 ? r : 0, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_HSA_BAR_ENABLE: {
		struct rt_kfd_hdp_flush hdp{};
		int r = rt_kfd_session_hdp_flush(c->session, &hdp);
		if (r != 0) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}
		cinder_hsa_bar_enable_resp resp{};
		resp.bar          = hdp.bar;
		resp.mem_flush    = hdp.mem_flush;
		resp.reg_flush    = hdp.reg_flush;
		resp.bar_offset   = hdp.bar_offset;
		resp.bytes        = hdp.bytes;
		resp.visible_vram = hdp.visible_vram;
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_HSA_BO_MAP_CPU: {
		if (hdr->payload_len < sizeof(cinder_hsa_bo_map_cpu_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_bo_map_cpu_req req{};
		std::memcpy(&req, payload, sizeof(req));
		struct rt_kfd_bo *bo = nullptr;
		{
			std::lock_guard<std::mutex> lk(c->lock);
			auto it = c->bos.find(req.handle);
			if (it != c->bos.end()) bo = it->second.bo;
		}
		if (!bo) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOENT, nullptr, 0);
			return;
		}
		int r = rt_kfd_bo_make_cpu_visible(c->session, bo);
		if (r != 0) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}
		cinder_extents ext;
		cinder_extents_init(&ext, nullptr);
		r = rt_kfd_bo_bar_ranges(
			c->session, bo,
			[](void *arg, uint32_t bar, uint64_t offset, uint64_t bytes) -> int {
				return cinder_extents_add(static_cast<cinder_extents *>(arg),
							  CINDER_RANGE_BAR, bar, offset, bytes);
			},
			&ext);
		if (r != 0 || ext.err != 0 || ext.count == 0) {
			int32_t err_code = ext.err ? ext.err : (r ? r : -CINDER_LX_EINVAL);
			cinder_extents_destroy(&ext);
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, err_code, nullptr, 0);
			return;
		}
		cinder_hsa_bo_map_cpu_resp resp{ ext.count, 0 };
		cinder_reply_spec rs{};
		rs.op        = hdr->op;
		rs.req_id    = hdr->req_id;
		rs.status    = 0;
		rs.part0     = &resp;
		rs.part0_len = sizeof(resp);
		rs.part1     = ext.items;
		rs.part1_len = ext.count * uint32_t(sizeof(*ext.items));
		int32_t sr = cinder_peer_reply(peer, &rs);
		cinder_extents_destroy(&ext);
		if (sr != 0)
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, sr, nullptr, 0);
		return;
	}

	default:
		if (!(hdr->flags & CINDER_FLAG_NOREPLY))
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOTTY, nullptr, 0);
		return;
	}
}

} // namespace

extern "C" void cinderd_hsa_handle(struct cinder_peer *peer,
				   const struct cinder_slab_ops *slab_ops,
				   struct cinder_hsa_client **slot,
				   int peer_pid, const char *peer_comm,
				   const struct cinder_msg_hdr *hdr,
				   const uint8_t *payload)
{
	try {
		hsa_handle_impl(peer, slab_ops, slot, peer_pid, peer_comm, hdr, payload);
	} catch (const std::bad_alloc &) {
		if (!(hdr->flags & CINDER_FLAG_NOREPLY))
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id,
						       -CINDER_LX_ENOMEM, nullptr, 0);
	} catch (...) {
		if (!(hdr->flags & CINDER_FLAG_NOREPLY))
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id,
						       -CINDER_LX_EIO, nullptr, 0);
	}
}
