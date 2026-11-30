/*
 * Cinder: cinderd_device.c
 *
 * Owns cinderd's single rt_compute_ctx, amdgpu_device handle, static KFD
 * aperture/queue-limit/HDP-flush facts, and normalized device-facts snapshots
 * consumed identically by Path 1 (KFD sysfs + HDP) and Path 2 (HSA_INFO).
 */

#include "cinderd_device.h"
#include "cinder_wire.h"
#include "tinygpu_bridge.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include <rt/compute.h>
#include <rt/kfd_session.h>
#include <rt/queue.h>

static struct rt_compute_ctx   *g_compute_ctx = NULL;
static struct amdgpu_device    *g_adev = NULL;
static struct rt_kfd_apertures  g_kfd_ap;
static struct rt_kfd_queue_limits g_kfd_qlim;
static struct rt_kfd_hdp_flush  g_kfd_hdp;
static bool                     g_kfd_facts_valid = false;
static bool                     g_kfd_hdp_valid = false;

int cinderd_device_init(struct pci_dev *pdev)
{
	if (!pdev)
		return -CINDER_LX_EINVAL;
	if (g_compute_ctx)
		return -CINDER_LX_EBUSY;

	int r = rt_compute_open(pdev, &g_compute_ctx);
	if (r != 0) {
		fprintf(stderr, "[cinderd] rt_compute_open failed: %d\n", r);
		return r;
	}
	r = rt_compute_verify_host_memory(g_compute_ctx);
	if (r != 0) {
		fprintf(stderr, "[cinderd] rt_compute_verify_host_memory failed: %d\n", r);
		rt_compute_close(g_compute_ctx);
		g_compute_ctx = NULL;
		return r;
	}
	g_adev = rt_compute_device(g_compute_ctx);
	if (!g_adev || rt_kfd_session_supported(g_adev) != 0) {
		fprintf(stderr, "[cinderd] KFD compute sessions not supported\n");
		rt_compute_close(g_compute_ctx);
		g_compute_ctx = NULL;
		g_adev = NULL;
		return -CINDER_LX_ENODEV;
	}

	memset(&g_kfd_ap, 0, sizeof(g_kfd_ap));
	memset(&g_kfd_qlim, 0, sizeof(g_kfd_qlim));
	memset(&g_kfd_hdp, 0, sizeof(g_kfd_hdp));
	g_kfd_facts_valid = false;
	g_kfd_hdp_valid = false;

	/* Probe static KFD apertures, queue limits, and HDP flush once via a brief session */
	struct rt_kfd_session *probe_sess = NULL;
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

	if (!g_kfd_facts_valid) {
		fprintf(stderr, "[cinderd] Failed to probe static KFD device facts\n");
		cinderd_device_shutdown();
		return -CINDER_LX_ENODEV;
	}

	fprintf(stderr,
		"[cinderd] KFD compute device ready (gpu_id=0x%x, hdp=%s)\n",
		g_kfd_ap.gpu_id, g_kfd_hdp_valid ? "ok" : "unavailable");
	return 0;
}

void cinderd_device_shutdown(void)
{
	if (g_compute_ctx) {
		(void)rt_compute_close(g_compute_ctx);
		g_compute_ctx = NULL;
		g_adev = NULL;
	}
	memset(&g_kfd_ap, 0, sizeof(g_kfd_ap));
	memset(&g_kfd_qlim, 0, sizeof(g_kfd_qlim));
	memset(&g_kfd_hdp, 0, sizeof(g_kfd_hdp));
	g_kfd_facts_valid = false;
	g_kfd_hdp_valid = false;
}

struct rt_compute_ctx *cinderd_device_compute_ctx(void)
{
	return g_compute_ctx;
}

struct amdgpu_device *cinderd_device_adev(void)
{
	return g_adev;
}

int cinderd_device_get_hdp_flush(uint32_t *bar, uint64_t *bar_offset, uint64_t *bytes)
{
	if (!g_kfd_hdp_valid)
		return -CINDER_LX_ENODEV;
	if (bar)        *bar = g_kfd_hdp.bar;
	if (bar_offset) *bar_offset = g_kfd_hdp.bar_offset;
	if (bytes)      *bytes = g_kfd_hdp.bytes;
	return 0;
}

int cinderd_device_snapshot_facts(struct cinder_kfd_device_facts *out)
{
	if (!out)
		return -CINDER_LX_EINVAL;
	if (!g_compute_ctx || !g_adev || !g_kfd_facts_valid)
		return -CINDER_LX_ENODEV;

	struct rt_compute_properties props;
	struct rt_compute_topology topo;
	struct rt_compute_memory_usage mem;
	struct rt_queue_geometry geom;
	struct cinder_pci_identity id;
	memset(&props, 0, sizeof(props));
	memset(&topo, 0, sizeof(topo));
	memset(&mem, 0, sizeof(mem));
	memset(&geom, 0, sizeof(geom));
	cinder_bridge_get_identity(&id);

	if (rt_compute_properties(g_compute_ctx, &props) != 0 ||
	    rt_device_topology(g_adev, &topo) != 0 ||
	    rt_compute_memory_usage(g_compute_ctx, &mem) != 0 ||
	    rt_queue_device_geometry(g_adev, &geom) != 0)
		return -CINDER_LX_ENODEV;

	memset(out, 0, sizeof(*out));
	out->domain                = id.domain;
	out->bus                   = id.bus;
	out->dev                   = id.dev;
	out->func                  = id.func;
	out->vendor_id             = id.vendor_id;
	out->device_id             = id.device_id;
	out->revision_id           = id.revision_id;
	out->chip_revision         = (uint8_t)props.chip_revision;

	out->gpu_id                = g_kfd_ap.gpu_id;
	out->queue_slots           = g_kfd_qlim.slots;
	out->cwsr_size             = g_kfd_qlim.ctx_save_bytes;
	out->ctl_stack_size        = g_kfd_qlim.ctl_stack_bytes;
	out->eop_buffer_size       = g_kfd_qlim.eop_bytes;
	out->debug_memory_size     = g_kfd_qlim.debug_bytes;

	out->gfx_target_version    = topo.gfx_target_version;
	out->compute_units         = props.cu_count ? props.cu_count : geom.compute_units;
	out->shader_engines        = props.shader_engines ? props.shader_engines : geom.engines;
	out->arrays_per_engine     = props.shader_arrays_per_engine;
	out->simd_per_cu           = topo.simd_per_cu ? topo.simd_per_cu : props.simd_per_cu;
	out->wavefront_size        = props.wavefront_size;
	out->max_waves_per_simd    = topo.max_waves_per_simd ? topo.max_waves_per_simd : props.max_waves_per_simd;
	out->lds_bytes             = topo.lds_bytes;
	out->scratch_slots_per_cu  = topo.scratch_slots_per_cu ? topo.scratch_slots_per_cu : props.scratch_slots_per_cu;
	out->max_clock_mhz         = topo.max_engine_clock_mhz;
	out->xcc_count             = topo.xcc_count;
	out->xnack                 = topo.xnack;
	out->sramecc               = topo.sramecc;
	out->timestamp_frequency_hz = props.timestamp_frequency_hz;

	out->l1_bytes              = topo.l1_bytes;
	out->l2_bytes              = topo.l2_bytes;
	out->l3_bytes              = topo.l3_bytes;
	out->total_vram_bytes      = mem.total_bytes ? mem.total_bytes : props.vram_bytes;
	out->usable_vram_bytes     = mem.usable_bytes;
	out->visible_vram_bytes    = mem.visible_bytes ? mem.visible_bytes : props.visible_vram_bytes;
	out->gtt_total_bytes       = props.gart_bytes;

	out->gc_ip_version         = props.ip_versions[0];
	out->sdma_ip_version       = props.ip_versions[1];

	if (topo.product_name[0])
		snprintf(out->product_name, sizeof(out->product_name), "%s", topo.product_name);

	cinder_kfd_facts_normalize(out);
	return 0;
}
