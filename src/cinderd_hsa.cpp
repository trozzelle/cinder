/*
 * Cinder Stage 1b.3: cinderd_hsa.cpp
 *
 * Implements the CINDER_OP_HSA_* daemon RPCs over mac_linuxgpu's upstream
 * KFD session engine (rt/kfd_session.h, rt/compute.h, rt/dispatch.h,
 * rt/queue.h) and tinygpu_bridge's zero-copy DART slab pool.
 */

#include "cinderd_hsa.h"
#include "tinygpu_bridge.h"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <unordered_map>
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

constexpr uint32_t kDefaultMinPackets = 64;
constexpr uint32_t kDefaultMaxPackets = 4096;
constexpr uint64_t kMaxCopyBytes      = 16ULL << 20;
constexpr uint32_t kMaxPrivateBytes   = amdgpu::kAQLMaxPrivateBytes;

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

struct rt_compute_ctx *g_compute_ctx = nullptr;
struct amdgpu_device  *g_adev        = nullptr;

/* Cached static KFD facts populated once during cinderd_hsa_global_init() */
struct rt_kfd_apertures    g_kfd_ap{};
struct rt_kfd_queue_limits g_kfd_qlim{};
struct rt_kfd_hdp_flush    g_kfd_hdp{};
bool                       g_kfd_facts_valid = false;
bool                       g_kfd_hdp_valid   = false;

struct HsaBoRec {
	struct rt_kfd_bo *bo     = nullptr;
	uint64_t          va     = 0;
	uint64_t          size   = 0;
	uint32_t          domain = 0;
};

struct HsaQueueRec {
	struct rt_kfd_queue *queue       = nullptr;
	struct rt_kfd_bo    *ring        = nullptr;
	struct rt_kfd_bo    *metadata    = nullptr;
	struct rt_kfd_bo    *storage     = nullptr;
	struct rt_kfd_bo    *scratch     = nullptr;
	uint64_t             ring_va     = 0;
	uint64_t             metadata_va = 0;
	uint64_t             storage_va  = 0;
	uint32_t             packets     = 0;
	uint64_t             last_db     = 0;
	bool                 published   = false;
};

} // namespace

struct cinder_hsa_client {
	struct cinder_conn         *conn = nullptr;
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
		return -EINVAL;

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
		return -ENOMEM;

	amd_queue_t updated = m;
	if (!aql_scratch_metadata(ip, tmpring, updated, va, bytes, aligned, g.engines, waves)) {
		(void)rt_kfd_bo_free(c->session, replacement);
		return -EINVAL;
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

cinder_hsa_client *ensure_hsa_client(struct cinder_conn *conn,
				     cinder_hsa_client **slot,
				     int peer_pid, const char *peer_comm,
				     int *err_out)
{
	if (*slot) {
		if (err_out) *err_out = 0;
		return *slot;
	}
	if (!g_compute_ctx || !g_adev) {
		if (err_out) *err_out = -ENODEV;
		return nullptr;
	}

	auto *c = new (std::nothrow) cinder_hsa_client();
	if (!c) {
		if (err_out) *err_out = -ENOMEM;
		return nullptr;
	}
	c->conn = conn;

	int r = rt_queue_device_geometry(g_adev, &c->geometry);
	if (!r)
		r = rt_kfd_session_open(g_adev, g_compute_ctx, peer_pid,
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

struct GttRangeCollector {
	std::vector<cinder_mmap_extent> extents;
	uint32_t                        slab_mask = 0;
	int                             err       = 0;
};

int collect_gtt_range(void *arg, void *cpu, uint64_t bytes)
{
	auto *gc = static_cast<GttRangeCollector *>(arg);
	uint32_t slab_id = 0;
	uint64_t slab_off = 0, slab_rem = 0;
	if (cinder_bridge_va_to_slab(cpu, &slab_id, &slab_off, &slab_rem) != 0 ||
	    bytes > slab_rem || slab_id >= CINDER_MAX_WIRE_SLABS) {
		fprintf(stderr, "[cinderd] HSA GTT range cpu=%p bytes=%llu outside DART slabs\n",
			cpu, (unsigned long long)bytes);
		gc->err = -EFAULT;
		return gc->err;
	}

	gc->slab_mask |= (1u << slab_id);
	if (!gc->extents.empty()) {
		auto &prev = gc->extents.back();
		if (prev.backing == 1u && prev.slab_or_bar == slab_id &&
		    prev.offset + prev.bytes == slab_off) {
			prev.bytes += bytes;
			return 0;
		}
	}
	if (gc->extents.size() >= CINDER_MAX_MMAP_EXTENTS) {
		gc->err = -E2BIG;
		return gc->err;
	}
	cinder_mmap_extent ext{};
	ext.backing     = 1u; /* RT_LX_RANGE_CPU */
	ext.slab_or_bar = slab_id;
	ext.offset      = slab_off;
	ext.bytes       = bytes;
	gc->extents.push_back(ext);
	return 0;
}

void handle_hsa_info(cinder_hsa_client *c, uint32_t req_id)
{
	cinder_hsa_info_resp resp{};
	cinder_pci_identity id{};
	cinder_bridge_get_identity(&id);

	struct rt_compute_properties props{};
	struct rt_compute_topology topo{};
	struct rt_compute_memory_usage mem{};
	struct rt_device_spec spec{};

	(void)rt_compute_properties(g_compute_ctx, &props);
	(void)rt_device_topology(g_adev, &topo);
	(void)rt_compute_memory_usage(g_compute_ctx, &mem);

	resp.registry_id           = 0xC1D3000000000001ULL;
	resp.vendor_id             = id.vendor_id;
	resp.device_id             = id.device_id;
	resp.revision_id           = id.revision_id;
	resp.bdf                   = (uint32_t(id.bus) << 8) | (uint32_t(id.dev) << 3) | id.func;
	resp.domain                = id.domain;
	resp.gfx_major             = c->geometry.gfx_major;
	resp.gfx_minor             = c->geometry.gfx_minor;
	resp.gfx_revision          = c->geometry.gfx_revision;
	resp.gfx_target_version    = topo.gfx_target_version;
	resp.compute_units         = props.cu_count ? props.cu_count : c->geometry.compute_units;
	resp.shader_engines        = props.shader_engines ? props.shader_engines : c->geometry.engines;
	resp.arrays_per_engine     = props.shader_arrays_per_engine;
	resp.wavefront_size        = props.wavefront_size ? props.wavefront_size : 32u;
	resp.simd_per_cu           = topo.simd_per_cu ? topo.simd_per_cu : props.simd_per_cu;
	resp.max_waves_per_simd    = topo.max_waves_per_simd ? topo.max_waves_per_simd : props.max_waves_per_simd;
	resp.group_segment_bytes   = topo.lds_bytes;
	resp.private_segment_bytes = kMaxPrivateBytes;
	resp.scratch_slots_per_cu  = topo.scratch_slots_per_cu ? topo.scratch_slots_per_cu : props.scratch_slots_per_cu;
	resp.queue_slots           = c->qlimits.slots;
	resp.queue_min_packets     = kDefaultMinPackets;
	resp.queue_max_packets     = kDefaultMaxPackets;
	resp.max_clock_mhz         = topo.max_engine_clock_mhz;
	resp.xnack                 = topo.xnack;
	resp.sramecc               = topo.sramecc;
	resp.xcc_count             = topo.xcc_count ? topo.xcc_count : 1u;
	resp.timestamp_frequency   = props.timestamp_frequency_hz;
	resp.l1_bytes              = topo.l1_bytes;
	resp.l2_bytes              = topo.l2_bytes;
	resp.l3_bytes              = topo.l3_bytes;
	resp.total_vram            = mem.total_bytes;
	resp.usable_vram           = mem.usable_bytes;
	resp.visible_vram          = mem.visible_bytes;
	resp.offered_window_bytes  = rt_kfd_session_window_size(c->session);
	resp.gpuvm_base            = c->apertures.gpuvm_base;
	resp.gpuvm_limit           = c->apertures.gpuvm_limit;
	resp.max_copy_bytes        = kMaxCopyBytes;
	if (topo.product_name[0])
		std::strncpy(resp.product_name, topo.product_name, sizeof(resp.product_name) - 1);
	else
		std::strncpy(resp.product_name, "AMD Radeon AI PRO R9700", sizeof(resp.product_name) - 1);

	if (rt_device_spec(g_adev, &spec) == 0) {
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

	cinderd_conn_send_reply(c->conn, CINDER_OP_HSA_INFO, req_id, 0,
				&resp, sizeof(resp));
}

} // namespace

extern "C" int cinderd_hsa_global_init(struct pci_dev *pdev)
{
	if (!pdev)
		return -EINVAL;
	int r = rt_compute_open(pdev, &g_compute_ctx);
	if (r != 0) {
		fprintf(stderr, "[cinderd] rt_compute_open failed: %d\n", r);
		return r;
	}
	r = rt_compute_verify_host_memory(g_compute_ctx);
	if (r != 0) {
		fprintf(stderr, "[cinderd] rt_compute_verify_host_memory failed: %d\n", r);
		rt_compute_close(g_compute_ctx);
		g_compute_ctx = nullptr;
		return r;
	}
	g_adev = rt_compute_device(g_compute_ctx);
	if (!g_adev || rt_kfd_session_supported(g_adev) != 0) {
		fprintf(stderr, "[cinderd] KFD compute sessions not supported\n");
		rt_compute_close(g_compute_ctx);
		g_compute_ctx = nullptr;
		g_adev = nullptr;
		return -ENODEV;
	}

	/* Probe static KFD apertures, queue limits, and HDP flush once via a brief session */
	struct rt_kfd_session *probe_sess = nullptr;
	if (rt_kfd_session_open(g_adev, g_compute_ctx, 0, "cinderd-probe", &probe_sess) == 0) {
		if (rt_kfd_session_apertures(probe_sess, &g_kfd_ap) == 0 &&
		    rt_kfd_session_queue_limits(probe_sess, &g_kfd_qlim) == 0) {
			g_kfd_facts_valid = true;
		}
		if (rt_kfd_session_hdp_flush(probe_sess, &g_kfd_hdp) == 0) {
			g_kfd_hdp_valid = true;
		}
		(void)rt_kfd_session_close(probe_sess);
	}

	fprintf(stderr,
		"[cinderd] HSA/KFD compute subsystem ready (gpu_id=0x%x, hdp=%s)\n",
		g_kfd_ap.gpu_id, g_kfd_hdp_valid ? "ok" : "unavailable");
	return 0;
}

extern "C" int cinderd_hsa_get_hdp_flush(uint32_t *bar, uint64_t *bar_offset, uint64_t *bytes)
{
	if (!g_kfd_hdp_valid)
		return -ENODEV;
	if (bar)        *bar = g_kfd_hdp.bar;
	if (bar_offset) *bar_offset = g_kfd_hdp.bar_offset;
	if (bytes)      *bytes = g_kfd_hdp.bytes;
	return 0;
}

extern "C" int cinderd_build_kfd_sysfs_blob(uint8_t **out_buf, size_t *out_len, uint32_t *gpu_id_out)
{
	if (!out_buf || !out_len || !g_compute_ctx || !g_adev || !g_kfd_facts_valid)
		return -ENODEV;

	struct rt_compute_properties props{};
	struct rt_compute_topology topo{};
	struct rt_compute_memory_usage mem{};
	struct rt_queue_geometry geom{};
	struct cinder_pci_identity id{};
	cinder_bridge_get_identity(&id);

	if (rt_compute_properties(g_compute_ctx, &props) != 0 ||
	    rt_device_topology(g_adev, &topo) != 0 ||
	    rt_compute_memory_usage(g_compute_ctx, &mem) != 0 ||
	    rt_queue_device_geometry(g_adev, &geom) != 0)
		return -ENODEV;

	std::vector<std::pair<std::string, std::string>> files;
	auto add = [&](const std::string &path, const std::string &data) {
		files.emplace_back(path, data);
	};

	auto fmt_u64 = [](uint64_t v) {
		char b[32];
		snprintf(b, sizeof(b), "%llu\n", (unsigned long long)v);
		return std::string(b);
	};

	const uint32_t gpu_id = g_kfd_ap.gpu_id;
	const uint32_t simd_per_cu = topo.simd_per_cu ? topo.simd_per_cu : (props.simd_per_cu ? props.simd_per_cu : 2u);
	const uint32_t cus = props.cu_count ? props.cu_count : geom.compute_units;
	const uint32_t simd_count = cus * simd_per_cu;
	const uint32_t shader_engines = props.shader_engines ? props.shader_engines : geom.engines;
	const uint32_t sa_per_se = props.shader_arrays_per_engine ? props.shader_arrays_per_engine : 2u;
	const uint32_t array_count = shader_engines * sa_per_se;
	const uint32_t cu_per_sa = array_count ? (cus / array_count) : 8u;
	const uint32_t xcc_count = topo.xcc_count ? topo.xcc_count : 1u;
	const uint32_t lds_kb = topo.lds_bytes ? (topo.lds_bytes / 1024u) : 64u;
	const uint32_t wave_size = props.wavefront_size ? props.wavefront_size : 32u;
	const uint32_t max_waves_per_simd = topo.max_waves_per_simd ? topo.max_waves_per_simd :
					    (props.max_waves_per_simd ? props.max_waves_per_simd : 16u);
	const uint32_t scratch_slots = topo.scratch_slots_per_cu ? topo.scratch_slots_per_cu : 32u;
	const uint32_t location_id = (uint32_t(id.bus) << 8) | (uint32_t(id.dev) << 3) | id.func;
	/* HSA_CAP_DOORBELL_TYPE_2_0 (2 << 18) | HSA_CAP_AQL_QUEUE_DOUBLE_MAP(0) |
	 * HSA_CAP_MEM_EDCSUPPORTED(0) | revision in bits [7:4] */
	const uint32_t capability = (2u << 18) | ((uint32_t(props.chip_revision) & 0xFu) << 4);
	const uint64_t gtt_total = props.gart_bytes ? props.gart_bytes : (512ULL << 20);
	const uint64_t vram_total = mem.total_bytes ? mem.total_bytes : props.vram_bytes;
	const uint64_t vis_vram = mem.visible_bytes ? mem.visible_bytes : props.visible_vram_bytes;

	add("class/kfd/kfd/topology/generation_id", "1\n");

	/* Node 0: host CPU node */
	add("class/kfd/kfd/topology/nodes/0/gpu_id", "0\n");
	add("class/kfd/kfd/topology/nodes/0/properties",
	    "cpu_cores_count 36\n"
	    "simd_count 0\n"
	    "mem_banks_count 1\n"
	    "caches_count 0\n"
	    "io_links_count 1\n"
	    "p2p_links_count 0\n"
	    "cpu_core_id_base 0\n"
	    "simd_id_base 0\n"
	    "max_waves_per_simd 0\n"
	    "lds_size_in_kb 0\n"
	    "gds_size_in_kb 0\n"
	    "num_gws 0\n"
	    "wave_front_size 0\n"
	    "array_count 0\n"
	    "simd_arrays_per_engine 0\n"
	    "cu_per_simd_array 0\n"
	    "simd_per_cu 0\n"
	    "max_slots_scratch_cu 0\n"
	    "gfx_target_version 0\n"
	    "vendor_id 0\n"
	    "device_id 0\n"
	    "location_id 0\n"
	    "domain 0\n"
	    "drm_render_minor 0\n"
	    "capability 0\n");
	add("class/kfd/kfd/topology/nodes/0/io_links/0/properties",
	    "type 2\n"
	    "version_major 0\n"
	    "version_minor 0\n"
	    "node_from 0\n"
	    "node_to 1\n"
	    "weight 20\n"
	    "min_latency 0\n"
	    "max_latency 0\n"
	    "min_bandwidth 0\n"
	    "max_bandwidth 0\n"
	    "recommended_transfer_size 0\n"
	    "recommended_sdma_engine_id_mask 0\n"
	    "flags 6\n");

	/* Node 1: live RDNA 4 GPU node */
	add("class/kfd/kfd/topology/nodes/1/gpu_id", fmt_u64(gpu_id));
	char props_buf[2048];
	snprintf(props_buf, sizeof(props_buf),
		 "cpu_cores_count 0\n"
		 "simd_count %u\n"
		 "mem_banks_count 1\n"
		 "caches_count 0\n"
		 "io_links_count 1\n"
		 "p2p_links_count 0\n"
		 "cpu_core_id_base 0\n"
		 "simd_id_base 2147483648\n"
		 "max_waves_per_simd %u\n"
		 "lds_size_in_kb %u\n"
		 "gds_size_in_kb 0\n"
		 "num_gws 0\n"
		 "wave_front_size %u\n"
		 "array_count %u\n"
		 "simd_arrays_per_engine %u\n"
		 "cu_per_simd_array %u\n"
		 "simd_per_cu %u\n"
		 "max_slots_scratch_cu %u\n"
		 "gfx_target_version %u\n"
		 "vendor_id %u\n"
		 "device_id %u\n"
		 "location_id %u\n"
		 "domain %u\n"
		 "drm_render_minor 128\n"
		 "hive_id 0\n"
		 "num_sdma_engines 2\n"
		 "num_sdma_xgmi_engines 0\n"
		 "num_sdma_queues_per_engine 8\n"
		 "num_cp_queues %u\n"
		 "cwsr_size %u\n"
		 "ctl_stack_size %u\n"
		 "eop_buffer_size %u\n"
		 "debug_memory_size %u\n"
		 "max_engine_clk_fcompute %u\n"
		 "local_mem_size %llu\n"
		 "capability %u\n"
		 "capability2 0\n"
		 "debug_prop 0\n"
		 "unique_id 1\n"
		 "num_xcc %u\n",
		 simd_count, max_waves_per_simd, lds_kb, wave_size,
		 array_count, sa_per_se, cu_per_sa, simd_per_cu,
		 scratch_slots, topo.gfx_target_version,
		 id.vendor_id, id.device_id, location_id, id.domain,
		 g_kfd_qlim.slots, g_kfd_qlim.ctx_save_bytes, g_kfd_qlim.ctl_stack_bytes,
		 g_kfd_qlim.eop_bytes, g_kfd_qlim.debug_bytes,
		 topo.max_engine_clock_mhz, (unsigned long long)vram_total,
		 capability, xcc_count);
	add("class/kfd/kfd/topology/nodes/1/properties", props_buf);

	/* PCIe IO link (flags 6 = NO_ATOMICS_32_BIT | NO_ATOMICS_64_BIT over TB5) */
	add("class/kfd/kfd/topology/nodes/1/io_links/0/properties",
	    "type 2\n"
	    "version_major 0\n"
	    "version_minor 0\n"
	    "node_from 1\n"
	    "node_to 0\n"
	    "weight 20\n"
	    "min_latency 0\n"
	    "max_latency 0\n"
	    "min_bandwidth 0\n"
	    "max_bandwidth 0\n"
	    "recommended_transfer_size 0\n"
	    "recommended_sdma_engine_id_mask 0\n"
	    "flags 6\n");

	char mem_buf[256];
	snprintf(mem_buf, sizeof(mem_buf),
		 "heap_type 1\n"
		 "size_in_bytes %llu\n"
		 "flags 0\n"
		 "width 256\n"
		 "mem_clk_max 1250\n",
		 (unsigned long long)vram_total);
	add("class/kfd/kfd/topology/nodes/1/mem_banks/0/properties", mem_buf);

	/* DRM device memory totals and IP discovery (HWID 11 = GC, HWID 42 = SDMA) */
	add("dev/char/226:128/device/mem_info_vram_total", fmt_u64(vram_total));
	add("dev/char/226:128/device/mem_info_vis_vram_total", fmt_u64(vis_vram));
	add("dev/char/226:128/device/mem_info_gtt_total", fmt_u64(gtt_total));

	const uint32_t gc_ip = props.ip_versions[0];
	add("dev/char/226:128/device/ip_discovery/die/0/11/0/major", fmt_u64((gc_ip >> 24) & 0xFFu));
	add("dev/char/226:128/device/ip_discovery/die/0/11/0/minor", fmt_u64((gc_ip >> 16) & 0xFFu));
	add("dev/char/226:128/device/ip_discovery/die/0/11/0/revision", fmt_u64((gc_ip >> 8) & 0xFFu));

	const uint32_t sdma_ip = props.ip_versions[1];
	add("dev/char/226:128/device/ip_discovery/die/0/42/0/major", fmt_u64((sdma_ip >> 24) & 0xFFu));
	add("dev/char/226:128/device/ip_discovery/die/0/42/0/minor", fmt_u64((sdma_ip >> 16) & 0xFFu));
	add("dev/char/226:128/device/ip_discovery/die/0/42/0/revision", fmt_u64((sdma_ip >> 8) & 0xFFu));

	/* Serialize into wire payload */
	size_t total = sizeof(cinder_lx_kfd_topology_resp);
	for (const auto &kv : files)
		total += sizeof(cinder_sysfs_entry_hdr) + kv.first.size() + kv.second.size();

	uint8_t *buf = static_cast<uint8_t *>(std::malloc(total));
	if (!buf)
		return -ENOMEM;

	cinder_lx_kfd_topology_resp hdr{ uint32_t(files.size()), gpu_id };
	uint8_t *p = buf;
	std::memcpy(p, &hdr, sizeof(hdr));
	p += sizeof(hdr);
	for (const auto &kv : files) {
		cinder_sysfs_entry_hdr eh{ uint16_t(kv.first.size()), uint16_t(kv.second.size()) };
		std::memcpy(p, &eh, sizeof(eh));
		p += sizeof(eh);
		std::memcpy(p, kv.first.data(), kv.first.size());
		p += kv.first.size();
		std::memcpy(p, kv.second.data(), kv.second.size());
		p += kv.second.size();
	}

	*out_buf = buf;
	*out_len = total;
	if (gpu_id_out)
		*gpu_id_out = gpu_id;
	return 0;
}

extern "C" void cinderd_hsa_global_shutdown(void)
{
	if (g_compute_ctx) {
		(void)rt_compute_close(g_compute_ctx);
		g_compute_ctx = nullptr;
		g_adev = nullptr;
	}
}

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

extern "C" void cinderd_hsa_handle(struct cinder_conn *conn,
				   struct cinder_hsa_client **slot,
				   int peer_pid, const char *peer_comm,
				   const struct cinder_msg_hdr *hdr,
				   const uint8_t *payload)
{
	int err = 0;
	cinder_hsa_client *c = ensure_hsa_client(conn, slot, peer_pid, peer_comm, &err);
	if (!c) {
		if (!(hdr->flags & CINDER_FLAG_NOREPLY))
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id,
						err ? err : -ENODEV, nullptr, 0);
		return;
	}

	switch (hdr->op) {
	case CINDER_OP_HSA_INFO:
		handle_hsa_info(c, hdr->req_id);
		return;

	case CINDER_OP_HSA_SET_WINDOW: {
		if (hdr->payload_len < sizeof(cinder_hsa_set_window_req)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_set_window_req req{};
		std::memcpy(&req, payload, sizeof(req));
		int r = rt_kfd_session_set_window(c->session, req.base, req.size);
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_MEM_USAGE: {
		struct rt_compute_memory_usage mem{};
		int r = rt_compute_memory_usage(g_compute_ctx, &mem);
		if (r != 0) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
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
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_HSA_BO_ALLOC: {
		if (hdr->payload_len < sizeof(cinder_hsa_bo_alloc_req)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_bo_alloc_req req{};
		std::memcpy(&req, payload, sizeof(req));
		if (req.size == 0 || (req.domain != CINDER_HSA_DOMAIN_GTT &&
				      req.domain != CINDER_HSA_DOMAIN_VRAM &&
				      req.domain != CINDER_HSA_DOMAIN_VRAM_HOSTABLE)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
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
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}
		struct rt_kfd_bo_info bi{};
		r = rt_kfd_bo_info(c->session, bo, &bi);
		if (r != 0) {
			(void)rt_kfd_bo_free(c->session, bo);
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}

		GttRangeCollector gc;
		if (is_gtt) {
			r = rt_kfd_bo_cpu_ranges(c->session, bo, collect_gtt_range, &gc);
			if (r != 0 || gc.err != 0 || gc.extents.empty()) {
				int err_code = gc.err ? gc.err : (r ? r : -EFAULT);
				(void)rt_kfd_bo_free(c->session, bo);
				cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, err_code, nullptr, 0);
				return;
			}
		}

		uint64_t handle = 0;
		{
			std::lock_guard<std::mutex> lk(c->lock);
			handle = c->next_bo_handle++;
			c->bos[handle] = HsaBoRec{bo, bi.va, bi.size, req.domain};
		}

		cinder_hsa_bo_alloc_resp resp{};
		resp.handle   = handle;
		resp.gpu_va   = bi.va;
		resp.size     = bi.size;
		resp.nextents = uint32_t(gc.extents.size());

		if (is_gtt) {
			(void)cinderd_conn_send_bo_alloc_reply(
				conn, hdr->op, hdr->req_id, &resp,
				gc.extents.data(), uint32_t(gc.extents.size()), gc.slab_mask);
		} else {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
		}
		return;
	}

	case CINDER_OP_HSA_BO_FREE: {
		if (hdr->payload_len < sizeof(cinder_hsa_bo_free_req)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_bo_free_req req{};
		std::memcpy(&req, payload, sizeof(req));
		struct rt_kfd_bo *bo = nullptr;
		{
			std::lock_guard<std::mutex> lk(c->lock);
			auto it = c->bos.find(req.handle);
			if (it != c->bos.end()) {
				bo = it->second.bo;
				c->bos.erase(it);
			}
		}
		if (!bo) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -ENOENT, nullptr, 0);
			return;
		}
		int r = rt_kfd_bo_free(c->session, bo);
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_BO_READ: {
		if (hdr->payload_len < sizeof(cinder_hsa_bo_read_req)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_bo_read_req req{};
		std::memcpy(&req, payload, sizeof(req));
		if (req.size > CINDER_MAX_PAYLOAD_BYTES) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -E2BIG, nullptr, 0);
			return;
		}
		struct rt_kfd_bo *bo = nullptr;
		{
			std::lock_guard<std::mutex> lk(c->lock);
			auto it = c->bos.find(req.handle);
			if (it != c->bos.end()) bo = it->second.bo;
		}
		if (!bo) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -ENOENT, nullptr, 0);
			return;
		}
		std::vector<uint8_t> buf(req.size);
		int r = rt_kfd_bo_read(c->session, bo, req.offset, buf.data(), buf.size());
		if (r != 0)
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
		else
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, 0, buf.data(), uint32_t(buf.size()));
		return;
	}

	case CINDER_OP_HSA_BO_WRITE: {
		if (hdr->payload_len < sizeof(cinder_hsa_bo_write_req)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_bo_write_req req{};
		std::memcpy(&req, payload, sizeof(req));
		if (hdr->payload_len - sizeof(req) < req.size) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
			return;
		}
		struct rt_kfd_bo *bo = nullptr;
		{
			std::lock_guard<std::mutex> lk(c->lock);
			auto it = c->bos.find(req.handle);
			if (it != c->bos.end()) bo = it->second.bo;
		}
		if (!bo) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -ENOENT, nullptr, 0);
			return;
		}
		int r = rt_kfd_bo_write(c->session, bo, req.offset, payload + sizeof(req), size_t(req.size));
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_BO_COPY: {
		if (hdr->payload_len < sizeof(cinder_hsa_bo_copy_req)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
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
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -ENOENT, nullptr, 0);
			return;
		}
		int r = rt_kfd_bo_copy(c->session, src, req.src_offset, dst, req.dst_offset, req.size);
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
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
		uint64_t seq = 0;
		int r = rt_compute_cache_sync(g_compute_ctx, timeout_us, &seq);
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_QUEUE_CREATE: {
		if (hdr->payload_len < sizeof(cinder_hsa_queue_create_req)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_queue_create_req req{};
		std::memcpy(&req, payload, sizeof(req));
		if (req.packets < kDefaultMinPackets || req.packets > kDefaultMaxPackets ||
		    (req.packets & (req.packets - 1)) != 0 ||
		    req.ring_handle == req.metadata_handle) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
			return;
		}

		HsaBoRec ring_rec{}, meta_rec{};
		{
			std::lock_guard<std::mutex> lk(c->lock);
			auto ir = c->bos.find(req.ring_handle);
			auto im = c->bos.find(req.metadata_handle);
			if (ir == c->bos.end() || im == c->bos.end()) {
				cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -ENOENT, nullptr, 0);
				return;
			}
			ring_rec = ir->second;
			meta_rec = im->second;
		}

		if (ring_rec.domain != CINDER_HSA_DOMAIN_GTT ||
		    meta_rec.domain != CINDER_HSA_DOMAIN_GTT ||
		    ring_rec.size < uint64_t(req.packets) * 64u ||
		    meta_rec.size < sizeof(amd_queue_t)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
			return;
		}

		amd_queue_t m{};
		int r = rt_kfd_bo_read(c->session, meta_rec.bo, 0, &m, sizeof(m));
		if (r != 0) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}

		HsaQueueRec q{};
		q.ring        = ring_rec.bo;
		q.metadata    = meta_rec.bo;
		q.ring_va     = ring_rec.va;
		q.metadata_va = meta_rec.va;
		q.packets     = req.packets;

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
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}

		uint64_t qh = 0;
		{
			std::lock_guard<std::mutex> lk(c->lock);
			qh = c->next_queue_handle++;
			c->queues[qh] = q;
		}
		cinder_hsa_queue_create_resp resp{ .queue_handle = qh };
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_HSA_QUEUE_KICK: {
		if (hdr->payload_len < sizeof(cinder_hsa_queue_kick_req)) {
			if (!(hdr->flags & CINDER_FLAG_NOREPLY))
				cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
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
				cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -ENOENT, nullptr, 0);
			return;
		}
		int r = rt_kfd_queue_kick_nowait(c->session, kq, req.packet_index);
		if (r == -EAGAIN)
			r = rt_kfd_queue_kick(c->session, kq, req.packet_index);
		if (!(hdr->flags & CINDER_FLAG_NOREPLY))
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_QUEUE_SERVICE: {
		if (hdr->payload_len < sizeof(cinder_hsa_queue_service_req)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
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
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EFAULT, &resp, sizeof(resp));
			return;
		}

		std::lock_guard<std::mutex> lk(c->lock);
		auto it = c->queues.find(req.queue_handle);
		if (it == c->queues.end()) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -ENOENT, nullptr, 0);
			return;
		}
		HsaQueueRec &q = it->second;
		uint64_t inactive = 0;
		int r = rt_kfd_bo_read(c->session, q.storage, kAQLInactiveOffset + 8, &inactive, 8);
		if (r != 0 || inactive == 0) {
			resp.inactive_value = inactive;
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, &resp, sizeof(resp));
			return;
		}

		if (!(inactive & 0x401u) || (inactive & ~uint64_t(0x401u))) {
			resp.inactive_value = inactive;
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -ENOEXEC, &resp, sizeof(resp));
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
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_HSA_QUEUE_DESTROY: {
		if (hdr->payload_len < sizeof(cinder_hsa_queue_destroy_req)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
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
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -ENOENT, nullptr, 0);
			return;
		}
		int r = rt_kfd_queue_destroy(c->session, q.queue);
		if (r == 0) {
			if (q.scratch) (void)rt_kfd_bo_free(c->session, q.scratch);
			if (q.storage) (void)rt_kfd_bo_free(c->session, q.storage);
		}
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_EVENT_CREATE: {
		struct rt_kfd_event ev{};
		int r = rt_kfd_event_create(c->session, &ev);
		if (r != 0) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}
		cinder_hsa_event_create_resp resp{
			.id         = ev.id,
			.trigger    = ev.trigger,
			.mailbox_va = ev.mailbox_va,
		};
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_HSA_EVENT_DESTROY: {
		if (hdr->payload_len < sizeof(cinder_hsa_event_id_req)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_event_id_req req{};
		std::memcpy(&req, payload, sizeof(req));
		int r = rt_kfd_event_destroy(c->session, req.id);
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_EVENT_SET: {
		if (hdr->payload_len < sizeof(cinder_hsa_event_id_req)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_event_id_req req{};
		std::memcpy(&req, payload, sizeof(req));
		int r = rt_kfd_event_set(c->session, req.id);
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
		return;
	}

	case CINDER_OP_HSA_EVENT_WAIT: {
		if (hdr->payload_len < sizeof(cinder_hsa_event_wait_req)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
			return;
		}
		cinder_hsa_event_wait_req req{};
		std::memcpy(&req, payload, sizeof(req));
		if (req.count == 0 || req.count > RT_KFD_WAIT_EVENTS_MAX) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
			return;
		}
		struct rt_kfd_wait *w = nullptr;
		int r = rt_kfd_wait_begin(c->session, req.ids, req.count, int(req.all), req.timeout_ms, &w);
		if (r != 0) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}

		{
			std::lock_guard<std::mutex> lk(c->wait_lock);
			if (c->closing) {
				rt_kfd_wait_cancel(w);
				cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -ESHUTDOWN, nullptr, 0);
				return;
			}
			c->active_waits++;
		}

		const uint16_t op = hdr->op;
		const uint32_t req_id = hdr->req_id;
		std::thread([c, conn, op, req_id, w]() {
			uint32_t wres = 0;
			int wr = rt_kfd_wait_run(w, &wres);
			cinder_hsa_event_wait_resp resp{ .result = wres, .reserved = 0 };
			cinderd_conn_send_reply(conn, op, req_id, wr, &resp, sizeof(resp));
			{
				std::lock_guard<std::mutex> lk(c->wait_lock);
				c->active_waits--;
				if (c->active_waits == 0)
					c->wait_cv.notify_all();
			}
		}).detach();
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
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r < 0 ? r : 0, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_HSA_BAR_ENABLE: {
		struct rt_kfd_hdp_flush hdp{};
		int r = rt_kfd_session_hdp_flush(c->session, &hdp);
		if (r != 0) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}
		cinder_hsa_bar_enable_resp resp{};
		resp.bar          = hdp.bar;
		resp.mem_flush    = hdp.mem_flush;
		resp.reg_flush    = hdp.reg_flush;
		resp.bar_offset   = hdp.bar_offset;
		resp.bytes        = hdp.bytes;
		resp.visible_vram = hdp.visible_vram;
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_HSA_BO_MAP_CPU: {
		if (hdr->payload_len < sizeof(cinder_hsa_bo_map_cpu_req)) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -EINVAL, nullptr, 0);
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
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -ENOENT, nullptr, 0);
			return;
		}
		int r = rt_kfd_bo_make_cpu_visible(c->session, bo);
		if (r != 0) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, r, nullptr, 0);
			return;
		}
		struct BarRangeCollector {
			std::vector<cinder_mmap_extent> extents;
		} bc;
		r = rt_kfd_bo_bar_ranges(
			c->session, bo,
			[](void *arg, uint32_t bar, uint64_t offset, uint64_t bytes) -> int {
				auto *b = static_cast<BarRangeCollector *>(arg);
				if (!b->extents.empty()) {
					auto &prev = b->extents.back();
					if (prev.slab_or_bar == bar &&
					    prev.offset + prev.bytes == offset) {
						prev.bytes += bytes;
						return 0;
					}
				}
				cinder_mmap_extent e{};
				e.backing     = 2u; /* RT_LX_RANGE_BAR */
				e.slab_or_bar = bar;
				e.offset      = offset;
				e.bytes       = bytes;
				b->extents.push_back(e);
				return 0;
			},
			&bc);
		if (r != 0 || bc.extents.empty()) {
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id,
						r ? r : -EINVAL, nullptr, 0);
			return;
		}
		size_t total = sizeof(cinder_hsa_bo_map_cpu_resp) +
			       bc.extents.size() * sizeof(cinder_mmap_extent);
		std::vector<uint8_t> out(total);
		cinder_hsa_bo_map_cpu_resp resp{ uint32_t(bc.extents.size()), 0 };
		std::memcpy(out.data(), &resp, sizeof(resp));
		std::memcpy(out.data() + sizeof(resp), bc.extents.data(),
			    bc.extents.size() * sizeof(cinder_mmap_extent));
		cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, 0,
					out.data(), uint32_t(out.size()));
		return;
	}

	default:
		if (!(hdr->flags & CINDER_FLAG_NOREPLY))
			cinderd_conn_send_reply(conn, hdr->op, hdr->req_id, -ENOTTY, nullptr, 0);
		return;
	}
}
