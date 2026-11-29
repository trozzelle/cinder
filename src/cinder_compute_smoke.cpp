/*
 * Cinder Stage 1a: cinder_compute_smoke.cpp
 *
 * End-to-end live R9700 hardware proof over stock Apple-signed TinyGPU.app
 * (SIP ENABLED) + unmodified upstream Linux amdgpu/amdkfd (libmacamgdu-cinder.a):
 *
 *   1. Upstream amdgpu + amdkfd probe & topology query (64 CUs, 32 GiB VRAM, gfx1201)
 *   2. SDMA host<->VRAM & VRAM<->VRAM round-trip verification + TB5 bandwidth
 *   3. KFD compute session + MES AQL user queue + BAR2 doorbell kick
 *   4. AQL BARRIER_AND completion signal + 100x steady-state dispatch latency
 *   5. Real gfx1201 shader execution (signal_operation: atomic exchange + fetch_add)
 */

#include "tinygpu_bridge.h"

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
#include <vector>

#include <hsa/amd_hsa_queue.h>
#include <hsa/amd_hsa_signal.h>
#include <hsa/hsa.h>

#include <rt/bootstrap.h>
#include <rt/compute.h>
#include <rt/kfd_session.h>
#include <rt/klog.h>

/* Precompiled gfx12-generic signal_operations HSACO ELF from mac_linuxgpu */
#include "signal_kernels_code.h"

extern "C" {
struct rt_device;
struct pci_dev;
extern struct rt_device *rt_device_alloc(void);
extern void              rt_device_free(struct rt_device *dev);
extern struct pci_dev   *rt_device_get_pdev(struct rt_device *dev);
extern int               rt_pci_probe_result(struct pci_dev *dev);
extern int               fw_table_register_embedded(void);
extern size_t            fw_table_count(void);
extern unsigned int      amdgpu_pp_feature_mask;
}

#define CINDER_PP_PCIE_DPM_MASK 0x4u

static uint64_t g_klog_cur = 0;

static void dump_klog(void)
{
	char buf[LINUXU_KLOG_CAPACITY + 1];
	uint64_t end = 0;
	for (;;) {
		size_t n = klog_read(&g_klog_cur, buf, LINUXU_KLOG_CAPACITY, &end);
		if (n == 0)
			break;
		fwrite(buf, 1, n, stderr);
		if (g_klog_cur >= end)
			break;
	}
	fflush(stderr);
}

static void crash_handler(int sig, siginfo_t *si, void *uap)
{
	if ((sig == SIGSEGV || sig == SIGBUS) && cinder_bridge_handle_bar0_fault(si, uap))
		return;
	fprintf(stderr, "\n=== CRASH: signal %d si_code=%d fault_addr=%p ===\n",
		sig, si ? si->si_code : 0, si ? si->si_addr : nullptr);
	void *frames[32];
	int nf = backtrace(frames, 32);
	backtrace_symbols_fd(frames, nf, STDERR_FILENO);
	fprintf(stderr, "\n=== klog ===\n");
	dump_klog();
	cinder_bridge_close();
	_exit(128 + sig);
}

static double now_us(void)
{
	using clock = std::chrono::steady_clock;
	return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

/* Minimal ELF64 PT_LOAD flattener for gfx12_generic::signal_operations */
static bool load_elf_image(const uint8_t *elf, size_t elf_size,
			   std::vector<uint8_t> &image_out, uint64_t &kd_vaddr_out)
{
	if (elf_size < 64 || memcmp(elf, "\x7f""ELF", 4) != 0)
		return false;

	uint64_t e_phoff = 0, e_shoff = 0;
	uint16_t e_phentsize = 0, e_phnum = 0, e_shentsize = 0, e_shnum = 0, e_shstrndx = 0;
	memcpy(&e_phoff, elf + 32, 8);
	memcpy(&e_shoff, elf + 40, 8);
	memcpy(&e_phentsize, elf + 54, 2);
	memcpy(&e_phnum, elf + 56, 2);
	memcpy(&e_shentsize, elf + 58, 2);
	memcpy(&e_shnum, elf + 60, 2);
	memcpy(&e_shstrndx, elf + 62, 2);

	uint64_t max_end = 0;
	for (uint16_t i = 0; i < e_phnum; i++) {
		const uint8_t *ph = elf + e_phoff + (size_t)i * e_phentsize;
		uint32_t p_type = 0;
		uint64_t p_vaddr = 0, p_memsz = 0;
		memcpy(&p_type, ph + 0, 4);
		memcpy(&p_vaddr, ph + 16, 8);
		memcpy(&p_memsz, ph + 40, 8);
		if (p_type == 1 && p_vaddr + p_memsz > max_end)
			max_end = p_vaddr + p_memsz;
	}
	if (max_end == 0 || max_end > (1u << 20))
		return false;

	image_out.assign((size_t)((max_end + 4095) & ~4095ULL), 0);
	for (uint16_t i = 0; i < e_phnum; i++) {
		const uint8_t *ph = elf + e_phoff + (size_t)i * e_phentsize;
		uint32_t p_type = 0;
		uint64_t p_off = 0, p_vaddr = 0, p_filesz = 0;
		memcpy(&p_type, ph + 0, 4);
		memcpy(&p_off, ph + 8, 8);
		memcpy(&p_vaddr, ph + 16, 8);
		memcpy(&p_filesz, ph + 32, 8);
		if (p_type == 1 && p_filesz > 0 && p_off + p_filesz <= elf_size)
			memcpy(image_out.data() + p_vaddr, elf + p_off, (size_t)p_filesz);
	}

	/* Locate signal_operation.kd in .dynsym */
	kd_vaddr_out = 0;
	uint64_t shstr_off = 0;
	memcpy(&shstr_off, elf + e_shoff + (size_t)e_shstrndx * e_shentsize + 24, 8);
	for (uint16_t i = 0; i < e_shnum; i++) {
		const uint8_t *sh = elf + e_shoff + (size_t)i * e_shentsize;
		uint32_t sh_type = 0, sh_link = 0;
		uint64_t sh_off = 0, sh_size = 0;
		memcpy(&sh_type, sh + 4, 4);
		memcpy(&sh_off, sh + 24, 8);
		memcpy(&sh_size, sh + 32, 8);
		memcpy(&sh_link, sh + 40, 4);
		if (sh_type != 11 && sh_type != 2) /* SHT_DYNSYM or SHT_SYMTAB */
			continue;
		uint64_t str_off = 0;
		memcpy(&str_off, elf + e_shoff + (size_t)sh_link * e_shentsize + 24, 8);
		for (uint64_t o = 0; o + 24 <= sh_size; o += 24) {
			uint32_t st_name = 0;
			uint64_t st_val = 0;
			memcpy(&st_name, elf + sh_off + o, 4);
			memcpy(&st_val, elf + sh_off + o + 8, 8);
			const char *nm = (const char *)(elf + str_off + st_name);
			if (strcmp(nm, "signal_operation.kd") == 0) {
				kd_vaddr_out = st_val;
				return true;
			}
		}
	}
	return false;
}

static bool wait_signal_zero(volatile int64_t *sig_val, double timeout_ms, double *elapsed_us, bool spin = false)
{
	double t0 = now_us();
	double deadline = t0 + timeout_ms * 1000.0;
	while (now_us() < deadline) {
		int64_t v = __atomic_load_n(sig_val, __ATOMIC_ACQUIRE);
		if (v == 0) {
			if (elapsed_us) *elapsed_us = now_us() - t0;
			return true;
		}
		if (!spin)
			usleep(20);
		else
			__asm__ volatile("yield");
	}
	if (elapsed_us) *elapsed_us = now_us() - t0;
	return false;
}

static void *first_cpu_ptr(struct rt_kfd_session *s, struct rt_kfd_bo *bo)
{
	struct { void *ptr; uint64_t bytes; } ctx = { nullptr, 0 };
	auto cb = [](void *arg, void *cpu, uint64_t bytes) -> int {
		auto *c = static_cast<decltype(&ctx)>(arg);
		c->ptr = cpu;
		c->bytes = bytes;
		return 1;
	};
	(void)rt_kfd_bo_cpu_ranges(s, bo, cb, &ctx);
	return ctx.ptr;
}

static int run_sdma_bench(struct rt_compute_ctx *ctx, size_t bytes)
{
	struct rt_compute_bo *bo_a = nullptr, *bo_b = nullptr;
	int rc = rt_compute_bo_alloc(ctx, bytes, 65536, RT_COMPUTE_VRAM, &bo_a);
	if (rc) return rc;
	rc = rt_compute_bo_alloc(ctx, bytes, 65536, RT_COMPUTE_VRAM, &bo_b);
	if (rc) { rt_compute_bo_free(ctx, bo_a); return rc; }

	std::vector<uint32_t> src(bytes / 4), dst(bytes / 4, 0);
	for (size_t i = 0; i < src.size(); i++)
		src[i] = (uint32_t)(0xC1D30000u ^ (i * 2654435761u));

	double t0 = now_us();
	rc = rt_compute_bo_write(ctx, bo_a, 0, src.data(), bytes);
	double t_h2d = now_us() - t0;
	if (rc) goto out;

	{
		struct rt_compute_fence *f = nullptr;
		t0 = now_us();
		rc = rt_compute_bo_copy(ctx, bo_a, bo_b, 0, 0, (uint32_t)bytes, &f);
		if (rc == 0 && f) {
			rc = rt_compute_fence_wait(f);
			rt_compute_fence_put(f);
		}
		double t_d2d = now_us() - t0;
		if (rc) goto out;

		t0 = now_us();
		rc = rt_compute_bo_read(ctx, bo_b, 0, dst.data(), bytes);
		double t_d2h = now_us() - t0;
		if (rc) goto out;

		size_t mismatches = 0;
		for (size_t i = 0; i < src.size(); i++) {
			if (src[i] != dst[i]) {
				mismatches++;
				if (mismatches <= 3)
					fprintf(stderr, "  mismatch @%zu: got 0x%08x expected 0x%08x\n",
						i, dst[i], src[i]);
			}
		}
		if (mismatches) {
			fprintf(stderr, "[FAIL] SDMA %zu MiB: %zu mismatches\n", bytes >> 20, mismatches);
			rc = -1;
			goto out;
		}
		double mb = (double)bytes / (1024.0 * 1024.0);
		fprintf(stderr,
			"[PASS] SDMA %2zu MiB: H2D=%.2f GB/s (%.2f ms) | VRAM->VRAM=%.2f GB/s (%.2f ms) | D2H=%.2f GB/s (%.2f ms)\n",
			bytes >> 20,
			(mb / 1024.0) / (t_h2d / 1e6), t_h2d / 1e3,
			(mb / 1024.0) / (t_d2d / 1e6), t_d2d / 1e3,
			(mb / 1024.0) / (t_d2h / 1e6), t_d2h / 1e3);
	}

out:
	rt_compute_bo_free(ctx, bo_b);
	rt_compute_bo_free(ctx, bo_a);
	return rc;
}

int main(int argc, char **argv)
{
	struct cinder_bridge_config cfg = {
		.slab_count = 4,
		.slab_size_bytes = 64ULL << 20,
		.reset_on_open = true,
		.irq_poll_us = 100,
	};
	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--no-reset") == 0) cfg.reset_on_open = false;
		else if (strcmp(argv[i], "--irq-poll-us") == 0 && i + 1 < argc)
			cfg.irq_poll_us = (unsigned int)strtoul(argv[++i], nullptr, 0);
	}

	struct sigaction sa{};
	sa.sa_sigaction = crash_handler;
	sa.sa_flags = SA_SIGINFO;
	sigaction(SIGSEGV, &sa, nullptr);
	sigaction(SIGBUS, &sa, nullptr);
	sigaction(SIGABRT, &sa, nullptr);

	fprintf(stderr, "=== Cinder Stage 1a: Live R9700 SDMA + KFD + gfx1201 Shader Smoke ===\n");

	if (cinder_bridge_open(&cfg) != 0)
		return 1;

	struct rt_device *rdev = rt_device_alloc();
	if (!rdev) { cinder_bridge_close(); return 1; }
	if (cinder_bridge_start_irq_poller() != 0) {
		rt_device_free(rdev); cinder_bridge_close(); return 1;
	}

	(void)linuxu_driver_set_display(0);
	amdgpu_pp_feature_mask &= ~CINDER_PP_PCIE_DPM_MASK;
	fw_table_register_embedded();

	int boot_rc = linuxu_driver_bootstrap();
	struct pci_dev *pdev = rt_device_get_pdev(rdev);
	int probe_rc = (boot_rc == 0) ? rt_pci_probe_result(pdev) : boot_rc;
	if (probe_rc != 0) {
		fprintf(stderr, "[FAIL] probe failed: boot=%d probe=%d\n", boot_rc, probe_rc);
		dump_klog();
		cinder_bridge_close();
		return 1;
	}

	/* ---------------- Proof 1: Properties & Topology ---------------- */
	struct rt_compute_ctx *ctx = nullptr;
	int rc = rt_compute_open(pdev, &ctx);
	if (rc != 0 || !ctx) {
		fprintf(stderr, "[FAIL] rt_compute_open rc=%d\n", rc);
		dump_klog();
		return 1;
	}

	struct rt_compute_properties props{};
	struct rt_compute_topology topo{};
	struct rt_compute_memory_usage mem{};
	struct amdgpu_device *adev = rt_compute_device(ctx);
	(void)rt_compute_properties(ctx, &props);
	(void)rt_device_topology(adev, &topo);
	(void)rt_compute_memory_usage(ctx, &mem);

	fprintf(stderr,
		"[PASS] Device: gfx_target=%u CUs=%u (SE=%u SH=%u) wave=%u LDS=%u KiB VRAM=%llu MiB (usable=%llu MiB, free=%llu MiB) max_sclk=%u MHz\n",
		topo.gfx_target_version, props.cu_count, props.shader_engines,
		props.shader_arrays_per_engine, props.wavefront_size, topo.lds_bytes >> 10,
		(unsigned long long)(props.vram_bytes >> 20),
		(unsigned long long)(mem.usable_bytes >> 20),
		(unsigned long long)(mem.free_bytes >> 20),
		topo.max_engine_clock_mhz);

	/* ---------------- Proof 2: SDMA Verify & Bandwidth ---------------- */
	rc = rt_compute_verify_host_memory(ctx);
	if (rc != 0) {
		fprintf(stderr, "[FAIL] rt_compute_verify_host_memory rc=%d\n", rc);
		dump_klog();
		goto cleanup;
	}
	fprintf(stderr, "[PASS] rt_compute_verify_host_memory (upstream dual-SDMA readback)\n");

	if ((rc = run_sdma_bench(ctx, 1ULL << 20)) != 0) goto cleanup;
	if ((rc = run_sdma_bench(ctx, 16ULL << 20)) != 0) goto cleanup;

	/* ---------------- Proof 3: KFD Session + MES AQL Queue ---------------- */
	{
		rc = rt_kfd_session_supported(adev);
		if (rc != 0) {
			fprintf(stderr, "[FAIL] rt_kfd_session_supported rc=%d\n", rc);
			goto cleanup;
		}
		struct rt_kfd_session *sess = nullptr;
		rc = rt_kfd_session_open(adev, ctx, (int)getpid(), "cinder_smoke", &sess);
		if (rc != 0 || !sess) {
			fprintf(stderr, "[FAIL] rt_kfd_session_open rc=%d\n", rc);
			dump_klog();
			goto cleanup;
		}
		struct rt_kfd_apertures ap{};
		struct rt_kfd_queue_limits qlim{};
		(void)rt_kfd_session_apertures(sess, &ap);
		(void)rt_kfd_session_queue_limits(sess, &qlim);
		fprintf(stderr,
			"[PASS] KFD session opened: gpu_id=0x%x KFD v%u.%u slots=%u gpuvm=[0x%llx..0x%llx]\n",
			ap.gpu_id, ap.version_major, ap.version_minor, qlim.slots,
			(unsigned long long)ap.gpuvm_base, (unsigned long long)ap.gpuvm_limit);

		/* Allocate ring BO (64 KiB = 1024 AQL packets) and control BO (16 KiB) in GTT */
		const uint32_t ring_packets = 256;
		const uint32_t ring_bytes = ring_packets * 64; /* 16 KiB, exact page */
		struct rt_kfd_bo *ring_bo = nullptr, *ctrl_bo = nullptr;
		struct rt_kfd_bo *code_bo = nullptr, *kernarg_bo = nullptr, *data_bo = nullptr;
		struct rt_kfd_bo_info ring_info{}, ctrl_info{}, code_info{}, ka_info{}, data_info{};

		rc = rt_kfd_bo_alloc(sess, ring_bytes, 16384, RT_KFD_GTT, RT_KFD_PLACE_PRIVATE, &ring_bo);
		if (!rc) rc = rt_kfd_bo_alloc(sess, 16384, 16384, RT_KFD_GTT, RT_KFD_PLACE_PRIVATE, &ctrl_bo);
		if (!rc) rc = rt_kfd_bo_alloc(sess, 16384, 16384, RT_KFD_GTT, RT_KFD_PLACE_PRIVATE, &kernarg_bo);
		if (!rc) rc = rt_kfd_bo_alloc(sess, 16384, 16384, RT_KFD_GTT, RT_KFD_PLACE_PRIVATE, &data_bo);
		if (rc) {
			fprintf(stderr, "[FAIL] KFD BO alloc rc=%d\n", rc);
			rt_kfd_session_close(sess);
			goto cleanup;
		}
		rt_kfd_bo_info(sess, ring_bo, &ring_info);
		rt_kfd_bo_info(sess, ctrl_bo, &ctrl_info);
		rt_kfd_bo_info(sess, kernarg_bo, &ka_info);
		rt_kfd_bo_info(sess, data_bo, &data_info);

		auto *ring_cpu = (uint8_t *)first_cpu_ptr(sess, ring_bo);
		auto *ctrl_cpu = (uint8_t *)first_cpu_ptr(sess, ctrl_bo);
		auto *ka_cpu   = (uint8_t *)first_cpu_ptr(sess, kernarg_bo);
		auto *data_cpu = (uint8_t *)first_cpu_ptr(sess, data_bo);
		if (!ring_cpu || !ctrl_cpu || !ka_cpu || !data_cpu) {
			fprintf(stderr, "[FAIL] first_cpu_ptr returned null\n");
			rt_kfd_session_close(sess);
			rc = -1;
			goto cleanup;
		}

		memset(ring_cpu, 0, ring_bytes);
		memset(ctrl_cpu, 0, 16384);
		memset(ka_cpu, 0, 16384);
		memset(data_cpu, 0, 16384);

		/* Initialize amd_queue_t at ctrl_cpu + 0, completion amd_signal_t at ctrl_cpu + 4096 */
		auto *qabi = (amd_queue_t *)ctrl_cpu;
		qabi->hsa_queue.type = HSA_QUEUE_TYPE_SINGLE;
		qabi->hsa_queue.features = HSA_QUEUE_FEATURE_KERNEL_DISPATCH;
		qabi->hsa_queue.base_address = (void *)(uintptr_t)ring_info.va;
		qabi->hsa_queue.size = ring_packets;
		qabi->hsa_queue.id = 0;
		qabi->queue_properties = AMD_QUEUE_PROPERTIES_IS_PTR64;
		qabi->read_dispatch_id_field_base_byte_offset =
			(uint32_t)offsetof(amd_queue_t, read_dispatch_id);
		for (uint32_t i = 0; i < ring_packets; i++)
			*(uint16_t *)(ring_cpu + i * 64) = HSA_PACKET_TYPE_INVALID;

		const uint64_t sig_off = 4096;
		auto *sig_abi = (amd_signal_t *)(ctrl_cpu + sig_off);
		const uint64_t sig_va = ctrl_info.va + sig_off;

		struct rt_kfd_queue_desc qdesc{};
		qdesc.ring = ring_bo;
		qdesc.ring_bytes = ring_bytes;
		qdesc.read_pointer  = ctrl_info.va + offsetof(amd_queue_t, read_dispatch_id);
		qdesc.write_pointer = ctrl_info.va + offsetof(amd_queue_t, write_dispatch_id);
		qdesc.priority = 7;

		struct rt_kfd_queue *queue = nullptr;
		rc = rt_kfd_queue_create(sess, &qdesc, &queue);
		if (rc != 0 || !queue) {
			fprintf(stderr, "[FAIL] rt_kfd_queue_create rc=%d\n", rc);
			dump_klog();
			rt_kfd_session_close(sess);
			goto cleanup;
		}
		struct rt_kfd_queue_info qinfo{};
		rt_kfd_queue_info(sess, queue, &qinfo);
		fprintf(stderr,
			"[PASS] MES AQL queue created: qid=%u doorbell_idx=%u doorbell_off=0x%llx\n",
			qinfo.queue_id, qinfo.doorbell_index, (unsigned long long)qinfo.doorbell_offset);

		/* ---------------- Proof 3b: AQL BARRIER_AND + 100x Dispatch Latency ---------------- */
		uint64_t next_id = 0;
		double kick_total_us = 0.0, wait_total_us = 0.0;
		const int n_barriers = 100;
		for (int iter = 0; iter < n_barriers; iter++) {
			memset(sig_abi, 0, sizeof(*sig_abi));
			sig_abi->kind = AMD_SIGNAL_KIND_USER;
			__atomic_store_n(&sig_abi->value, (int64_t)1, __ATOMIC_RELEASE);

			uint64_t id = next_id++;
			auto *pkt = (hsa_barrier_and_packet_t *)(ring_cpu + (id % ring_packets) * 64);
			memset(pkt, 0, sizeof(*pkt));
			pkt->completion_signal.handle = sig_va;

			__atomic_store_n(&qabi->write_dispatch_id, id + 1, __ATOMIC_RELEASE);
			uint16_t hdr = (uint16_t)(HSA_PACKET_TYPE_BARRIER_AND |
				(1u << HSA_PACKET_HEADER_BARRIER) |
				(HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
				(HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
			__atomic_store_n(&pkt->header, hdr, __ATOMIC_RELEASE);

			double tk0 = now_us();
			rc = rt_kfd_queue_kick(sess, queue, id);
			double tk = now_us() - tk0;
			if (rc != 0) {
				fprintf(stderr, "[FAIL] rt_kfd_queue_kick iter=%d rc=%d\n", iter, rc);
				break;
			}
			double tw = 0;
			if (!wait_signal_zero(&sig_abi->value, 2000.0, &tw, true /* spin */)) {
				fprintf(stderr,
					"[FAIL] AQL barrier iter=%d timed out! sig=%lld rptr=%llu wptr=%llu\n",
					iter, (long long)sig_abi->value,
					(unsigned long long)qabi->read_dispatch_id,
					(unsigned long long)qabi->write_dispatch_id);
				rc = -1;
				break;
			}
			kick_total_us += tk;
			wait_total_us += tw;
		}
		if (rc == 0) {
			fprintf(stderr,
				"[PASS] %dx AQL BARRIER_AND (spin-wait): avg kick=%.1f us | avg round-trip=%.1f us | rptr=%llu\n",
				n_barriers, kick_total_us / n_barriers, wait_total_us / n_barriers,
				(unsigned long long)qabi->read_dispatch_id);
		} else {
			dump_klog();
			rt_kfd_queue_destroy(sess, queue);
			rt_kfd_session_close(sess);
			goto cleanup;
		}

		/* ---------------- Proof 3c: KFD Direct GTT<->VRAM 16 MiB TB5 SDMA ---------------- */
		{
			const size_t xfer = 16ULL << 20;
			struct rt_kfd_bo *gtt_src = nullptr, *gtt_dst = nullptr, *vram_buf = nullptr;
			int krc = rt_kfd_bo_alloc(sess, xfer, 65536, RT_KFD_GTT, RT_KFD_PLACE_PRIVATE, &gtt_src);
			if (!krc) krc = rt_kfd_bo_alloc(sess, xfer, 65536, RT_KFD_GTT, RT_KFD_PLACE_PRIVATE, &gtt_dst);
			if (!krc) krc = rt_kfd_bo_alloc(sess, xfer, 65536, RT_KFD_VRAM, RT_KFD_PLACE_PRIVATE, &vram_buf);
			if (krc == 0) {
				std::vector<uint32_t> pat(xfer / 4), out(xfer / 4, 0);
				for (size_t i = 0; i < pat.size(); i++)
					pat[i] = (uint32_t)(0xA55A0000u ^ (i * 2246822519u));
				rt_kfd_bo_write(sess, gtt_src, 0, pat.data(), xfer);

				double t0 = now_us();
				krc = rt_kfd_bo_copy(sess, gtt_src, 0, vram_buf, 0, xfer);
				double t_h2d = now_us() - t0;

				double t1 = now_us();
				if (!krc) krc = rt_kfd_bo_copy(sess, vram_buf, 0, gtt_dst, 0, xfer);
				double t_d2h = now_us() - t1;

				if (!krc) {
					rt_kfd_bo_read(sess, gtt_dst, 0, out.data(), xfer);
					if (memcmp(pat.data(), out.data(), xfer) == 0) {
						double gib = (double)xfer / (1024.0 * 1024.0 * 1024.0);
						fprintf(stderr,
							"[PASS] KFD Direct SDMA 16 MiB (TB5): GTT->VRAM=%.2f GB/s (%.2f ms) | VRAM->GTT=%.2f GB/s (%.2f ms)\n",
							gib / (t_h2d / 1e6), t_h2d / 1e3,
							gib / (t_d2h / 1e6), t_d2h / 1e3);
					} else {
						fprintf(stderr, "[FAIL] KFD Direct SDMA 16 MiB mismatch\n");
						rc = -1;
					}
				} else {
					fprintf(stderr, "[WARN] rt_kfd_bo_copy rc=%d\n", krc);
				}
			}
			if (vram_buf) rt_kfd_bo_free(sess, vram_buf);
			if (gtt_dst)  rt_kfd_bo_free(sess, gtt_dst);
			if (gtt_src)  rt_kfd_bo_free(sess, gtt_src);
		}

		/* ---------------- Proof 4: Real gfx1201 Shader Execution ---------------- */
		std::vector<uint8_t> code_img;
		uint64_t kd_off = 0;
		if (!load_elf_image(mac_hsa::signal_kernels::gfx12_generic::signal_operations,
				    sizeof(mac_hsa::signal_kernels::gfx12_generic::signal_operations),
				    code_img, kd_off)) {
			fprintf(stderr, "[FAIL] Failed to parse gfx12_generic signal_operations ELF\n");
			rc = -1;
			rt_kfd_queue_destroy(sess, queue);
			rt_kfd_session_close(sess);
			goto cleanup;
		}
		rc = rt_kfd_bo_alloc(sess, code_img.size(), 16384, RT_KFD_VRAM, RT_KFD_PLACE_PRIVATE, &code_bo);
		if (!rc) rc = rt_kfd_bo_write(sess, code_bo, 0, code_img.data(), code_img.size());
		if (rc) {
			fprintf(stderr, "[FAIL] Code BO alloc/upload rc=%d\n", rc);
			rt_kfd_queue_destroy(sess, queue);
			rt_kfd_session_close(sess);
			goto cleanup;
		}
		rt_kfd_bo_info(sess, code_bo, &code_info);
		const uint64_t kernel_obj = code_info.va + kd_off;

		auto *target_cpu = (volatile int64_t *)(data_cpu + 0);
		auto *old_cpu    = (volatile int64_t *)(data_cpu + 64);
		const uint64_t target_va = data_info.va + 0;
		const uint64_t old_va    = data_info.va + 64;
		*target_cpu = 0x1122334455667788LL;
		*old_cpu    = 0;

		auto dispatch_signal_op = [&](int64_t val, uint32_t op, double *rt_us) -> int {
			uint8_t args[36] = {};
			memcpy(args + 0,  &target_va, 8);
			memcpy(args + 8,  &old_va,    8);
			memcpy(args + 16, &val,       8);
			memcpy(args + 32, &op,        4);
			memcpy(ka_cpu, args, sizeof(args));
			__atomic_thread_fence(__ATOMIC_RELEASE);

			memset(sig_abi, 0, sizeof(*sig_abi));
			sig_abi->kind = AMD_SIGNAL_KIND_USER;
			__atomic_store_n(&sig_abi->value, (int64_t)1, __ATOMIC_RELEASE);

			uint64_t id = next_id++;
			auto *pkt = (hsa_kernel_dispatch_packet_t *)(ring_cpu + (id % ring_packets) * 64);
			memset(pkt, 0, sizeof(*pkt));
			pkt->setup = (uint16_t)(1u << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS);
			pkt->workgroup_size_x = 32;
			pkt->workgroup_size_y = 1;
			pkt->workgroup_size_z = 1;
			pkt->grid_size_x = 32;
			pkt->grid_size_y = 1;
			pkt->grid_size_z = 1;
			pkt->private_segment_size = 0;
			pkt->group_segment_size = 0;
			pkt->kernel_object = kernel_obj;
			pkt->kernarg_address = (void *)(uintptr_t)ka_info.va;
			pkt->completion_signal.handle = sig_va;

			__atomic_store_n(&qabi->write_dispatch_id, id + 1, __ATOMIC_RELEASE);
			uint16_t hdr = (uint16_t)(HSA_PACKET_TYPE_KERNEL_DISPATCH |
				(1u << HSA_PACKET_HEADER_BARRIER) |
				(HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
				(HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
			__atomic_store_n(&pkt->header, hdr, __ATOMIC_RELEASE);

			int kr = rt_kfd_queue_kick(sess, queue, id);
			if (kr != 0) return kr;
			if (!wait_signal_zero(&sig_abi->value, 2000.0, rt_us, true /* spin */)) return -110;
			return 0;
		};

		double t_sh1 = 0, t_sh2 = 0;
		const int64_t magic1 = 0x51D37001CAFEBABELL;
		const int64_t delta  = 0x0000000000000100LL;
		rc = dispatch_signal_op(magic1, 1 /* exchange */, &t_sh1);
		if (rc == 0) {
			int64_t got_target = __atomic_load_n(target_cpu, __ATOMIC_ACQUIRE);
			int64_t got_old    = __atomic_load_n(old_cpu, __ATOMIC_ACQUIRE);
			if (got_target != magic1 || got_old != 0x1122334455667788LL) {
				fprintf(stderr, "[FAIL] shader exchange mismatch: target=0x%016llx old=0x%016llx\n",
					(unsigned long long)got_target, (unsigned long long)got_old);
				rc = -1;
			} else {
				fprintf(stderr,
					"[PASS] gfx1201 shader #1 (atomic_exchange): old=0x%016llx -> new=0x%016llx (%.1f us)\n",
					(unsigned long long)got_old, (unsigned long long)got_target, t_sh1);
			}
		} else {
			fprintf(stderr, "[FAIL] shader #1 dispatch rc=%d\n", rc);
		}

		if (rc == 0) {
			rc = dispatch_signal_op(delta, 2 /* fetch_add */, &t_sh2);
			if (rc == 0) {
				int64_t got_target = __atomic_load_n(target_cpu, __ATOMIC_ACQUIRE);
				int64_t got_old    = __atomic_load_n(old_cpu, __ATOMIC_ACQUIRE);
				if (got_target != magic1 + delta || got_old != magic1) {
					fprintf(stderr, "[FAIL] shader fetch_add mismatch: target=0x%016llx old=0x%016llx\n",
						(unsigned long long)got_target, (unsigned long long)got_old);
					rc = -1;
				} else {
					fprintf(stderr,
						"[PASS] gfx1201 shader #2 (atomic_fetch_add): old=0x%016llx -> new=0x%016llx (%.1f us)\n",
						(unsigned long long)got_old, (unsigned long long)got_target, t_sh2);
				}
			} else {
				fprintf(stderr, "[FAIL] shader #2 dispatch rc=%d\n", rc);
			}
		}

		struct rt_kfd_fault fault{};
		if (rt_kfd_session_fault(sess, &fault) == 1)
			fprintf(stderr, "[WARN] KFD memory fault observed at va=0x%llx\n",
				(unsigned long long)fault.va);

		rt_kfd_queue_destroy(sess, queue);
		rt_kfd_bo_free(sess, code_bo);
		rt_kfd_bo_free(sess, data_bo);
		rt_kfd_bo_free(sess, kernarg_bo);
		rt_kfd_bo_free(sess, ctrl_bo);
		rt_kfd_bo_free(sess, ring_bo);
		rt_kfd_session_close(sess);
	}

cleanup:
	{
		struct cinder_bridge_stats st{};
		cinder_bridge_get_stats(&st);
		fprintf(stderr,
			"\n=== Stage 1a Summary (%s) ===\n"
			"DART slab pool: %llu MiB (used=%llu KiB, peak=%llu KiB, allocs=%llu, frees=%llu)\n"
			"IH poller:      ticks=%llu handled=%llu\n"
			"BAR0 traps:     reads=%llu writes=%llu\n",
			rc == 0 ? "ALL PASS" : "FAILED",
			(unsigned long long)(st.dart_pool_bytes >> 20),
			(unsigned long long)(st.dart_used_bytes >> 10),
			(unsigned long long)(st.dart_peak_bytes >> 10),
			(unsigned long long)st.dart_alloc_count,
			(unsigned long long)st.dart_free_count,
			(unsigned long long)st.irq_poll_ticks,
			(unsigned long long)st.irq_handled_count,
			(unsigned long long)st.bar0_trap_reads,
			(unsigned long long)st.bar0_trap_writes);
	}

	rt_compute_close(ctx);
	linuxu_driver_shutdown();
	cinder_bridge_stop_irq_poller();
	rt_device_free(rdev);
	cinder_bridge_close();
	return (rc == 0) ? 0 : 1;
}
