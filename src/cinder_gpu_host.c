/*
 * Cinder: cinder_gpu_host.c
 *
 * Shared 9-step TinyGPU + linuxu amdgpu/amdkfd bring-up, BAR0-trapping crash
 * handler, klog drain, and exact reverse 5-step teardown.
 */

#include "cinder_gpu_host.h"
#include "cinder_firmware.h"

#include <errno.h>
#include <execinfo.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <rt/bootstrap.h>
#include <rt/klog.h>

struct rt_device;

extern struct rt_device *rt_device_alloc(void);
extern void              rt_device_free(struct rt_device *dev);
extern struct pci_dev   *rt_device_get_pdev(struct rt_device *dev);
extern int               rt_pci_probe_result(struct pci_dev *dev);
extern int               fw_table_register_embedded(void);
extern int               fw_table_adopt(const char *name, uint8_t *blob, size_t size);
extern size_t            fw_table_count(void);
extern unsigned int      amdgpu_pp_feature_mask;

struct cinder_gpu_host {
	char              tag[32];
	struct rt_device *rdev;
	struct pci_dev   *pdev;
	uint64_t          klog_cur;
	bool              bridge_opened;
	bool              irq_poller_started;
	bool              bootstrapped;
	bool              log_klog_events;
	bool              crash_handlers_installed;
	struct sigaction  prev_segv;
	struct sigaction  prev_bus;
	struct sigaction  prev_abrt;
};

static _Atomic(struct cinder_gpu_host *) g_active_host = NULL;
static atomic_bool                       g_in_crash_handler = false;

static void write_all_stderr(const void *buf, size_t len)
{
	const uint8_t *p = (const uint8_t *)buf;
	while (len > 0) {
		ssize_t n = write(STDERR_FILENO, p, len);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (n == 0)
			break;
		p += (size_t)n;
		len -= (size_t)n;
	}
}

static void write_str_stderr(const char *s)
{
	if (!s)
		return;
	size_t n = 0;
	while (s[n] != '\0')
		n++;
	write_all_stderr(s, n);
}

static void write_dec_stderr(int v)
{
	char tmp[24];
	size_t pos = sizeof(tmp);
	unsigned int mag = (v < 0) ? (0u - (unsigned int)v) : (unsigned int)v;
	do {
		tmp[--pos] = (char)('0' + (mag % 10u));
		mag /= 10u;
	} while (mag > 0);
	if (v < 0)
		tmp[--pos] = '-';
	write_all_stderr(tmp + pos, sizeof(tmp) - pos);
}

static void write_hex_stderr(uintptr_t v)
{
	static const char hex[] = "0123456789abcdef";
	char tmp[2 + sizeof(uintptr_t) * 2];
	size_t pos = sizeof(tmp);
	do {
		tmp[--pos] = hex[v & 0xfu];
		v >>= 4;
	} while (v > 0);
	tmp[--pos] = 'x';
	tmp[--pos] = '0';
	write_all_stderr(tmp + pos, sizeof(tmp) - pos);
}

static void dump_klog_cursor(uint64_t *cursor)
{
	char buf[LINUXU_KLOG_CAPACITY + 1];
	uint64_t end = 0;
	for (;;) {
		size_t n = klog_read(cursor, buf, LINUXU_KLOG_CAPACITY, &end);
		if (n == 0)
			break;
		fwrite(buf, 1, n, stderr);
		if (*cursor >= end)
			break;
	}
	fflush(stderr);
}

static void dump_klog_cursor_async_safe(uint64_t *cursor)
{
	static char buf[LINUXU_KLOG_CAPACITY];
	uint64_t end = 0;
	for (;;) {
		size_t n = klog_read(cursor, buf, sizeof(buf), &end);
		if (n == 0)
			break;
		write_all_stderr(buf, n);
		if (*cursor >= end)
			break;
	}
}

static void host_klog_event_sink(const char *text)
{
	if (text)
		fprintf(stderr, "[klog-event] %s\n", text);
}

static void host_crash_handler(int sig, siginfo_t *si, void *uap)
{
	if ((sig == SIGSEGV || sig == SIGBUS) &&
	    cinder_bridge_handle_bar0_fault(si, uap))
		return;

	if (atomic_exchange(&g_in_crash_handler, true))
		_exit(128 + sig);

	/* Terminate TinyGPU server and unlink its socket immediately before any
	 * diagnostic backtrace/klog calls that might fault or deadlock. */
	cinder_bridge_crash_cleanup_async_safe();

	struct cinder_gpu_host *h =
		atomic_load_explicit(&g_active_host, memory_order_acquire);
	const char *tag = (h && h->tag[0]) ? h->tag : "cinder";
	write_str_stderr("\n=== ");
	write_str_stderr(tag);
	write_str_stderr(" CRASH: signal ");
	write_dec_stderr(sig);
	write_str_stderr(" si_code=");
	write_dec_stderr(si ? si->si_code : 0);
	write_str_stderr(" fault_addr=");
	write_hex_stderr(si ? (uintptr_t)si->si_addr : 0u);
	write_str_stderr(" ===\n");
	void *frames[32];
	int nf = backtrace(frames, 32);
	backtrace_symbols_fd(frames, nf, STDERR_FILENO);
	if (h) {
		write_str_stderr("\n=== klog up to crash ===\n");
		dump_klog_cursor_async_safe(&h->klog_cur);
	}
	_exit(128 + sig);
}

static void restore_crash_handlers(struct cinder_gpu_host *host)
{
	if (!host || !host->crash_handlers_installed)
		return;
	sigaction(SIGSEGV, &host->prev_segv, NULL);
	sigaction(SIGBUS, &host->prev_bus, NULL);
	sigaction(SIGABRT, &host->prev_abrt, NULL);
	host->crash_handlers_installed = false;
}

void cinder_gpu_host_config_init(struct cinder_gpu_host_config *cfg)
{
	if (!cfg)
		return;
	memset(cfg, 0, sizeof(*cfg));
	cfg->bridge.slab_count      = 4;
	cfg->bridge.max_slab_count  = 0;
	cfg->bridge.slab_size_bytes = 64ULL << 20;
	cfg->bridge.reset_on_open   = false;
	cfg->bridge.irq_poll_us     = 200;
	cfg->tag                    = "cinder";
	cfg->allow_pcie_dpm         = false;
	cfg->enable_overdrive       = false;
	cfg->override_pp_mask       = false;
	cfg->pp_feature_mask        = 0;
	cfg->enable_display         = false;
	cfg->log_klog_events        = true;
	cfg->install_crash_handlers = true;
}

int cinder_gpu_host_open(const struct cinder_gpu_host_config *cfg,
			 struct cinder_gpu_host **out,
			 struct cinder_gpu_host_open_info *info_out)
{
	struct cinder_gpu_host_open_info local_info;
	memset(&local_info, 0, sizeof(local_info));
	local_info.boot_rc  = -1;
	local_info.probe_rc = -1;
	if (info_out)
		*info_out = local_info;

	if (!out)
		return -1;
	*out = NULL;
	if (atomic_load_explicit(&g_active_host, memory_order_acquire) != NULL)
		return -1;

	struct cinder_gpu_host_config eff;
	if (cfg) {
		eff = *cfg;
	} else {
		cinder_gpu_host_config_init(&eff);
	}
	const char *tag = (eff.tag && eff.tag[0]) ? eff.tag : "cinder";

	struct cinder_gpu_host *host =
		(struct cinder_gpu_host *)calloc(1, sizeof(*host));
	if (!host)
		return -1;
	snprintf(host->tag, sizeof(host->tag), "%s", tag);
	struct cinder_gpu_host *expected = NULL;
	if (!atomic_compare_exchange_strong_explicit(&g_active_host, &expected, host,
						     memory_order_acq_rel,
						     memory_order_acquire)) {
		free(host);
		return -1;
	}

	/* 1. Install fatal + BAR0-trapping signal handlers before touching BAR0 */
	if (eff.install_crash_handlers) {
		struct sigaction sa;
		memset(&sa, 0, sizeof(sa));
		sa.sa_sigaction = host_crash_handler;
		sa.sa_flags = SA_SIGINFO;
		sigaction(SIGSEGV, &sa, &host->prev_segv);
		sigaction(SIGBUS, &sa, &host->prev_bus);
		sigaction(SIGABRT, &sa, &host->prev_abrt);
		host->crash_handlers_installed = true;
	}

	/* 2. Open TinyGPU server bridge + DART slab pool */
	if (cinder_bridge_open(&eff.bridge) != 0)
		goto err;
	host->bridge_opened = true;

	/* 3. Allocate linuxu PCI device slot */
	host->rdev = rt_device_alloc();
	if (!host->rdev) {
		fprintf(stderr, "[%s] rt_device_alloc() failed\n", host->tag);
		goto err;
	}

	/* 4. Start userspace IH-ring poller before amdgpu_pci_probe */
	if (cinder_bridge_start_irq_poller() != 0) {
		fprintf(stderr, "[%s] Failed to start IH-ring poller\n", host->tag);
		goto err;
	}
	host->irq_poller_started = true;

	/* 5. Configure display mode and TB5 PCIe DPM mask */
	(void)linuxu_driver_set_display(eff.enable_display ? 1 : 0);
	if (eff.override_pp_mask) {
		amdgpu_pp_feature_mask = eff.pp_feature_mask;
	} else {
		if (eff.enable_overdrive)
			amdgpu_pp_feature_mask |= CINDER_PP_OVERDRIVE_MASK;
		if (!eff.allow_pcie_dpm)
			amdgpu_pp_feature_mask &= ~CINDER_PP_PCIE_DPM_MASK;
	}
	local_info.pp_feature_mask = amdgpu_pp_feature_mask;

	/* 6. Wire klog event sink & cursor */
	if (eff.log_klog_events) {
		klog_set_event_sink(host_klog_event_sink);
		host->log_klog_events = true;
	}
	host->klog_cur = 0;

	/* 7. Load external AMD firmware images from disk (plus any embedded fallback if compiled in) */
	int emb_errs = fw_table_register_embedded();
	struct cinder_firmware_load_stats fw_stats;
	const char *env_fw = getenv("CINDER_FIRMWARE_DIR");
	const bool explicit_fw = (eff.firmware_dir && eff.firmware_dir[0]) || (env_fw && env_fw[0]);
	int fw_rc = cinder_firmware_load_default(eff.firmware_dir, fw_table_adopt, &fw_stats);
	local_info.fw_errs  = emb_errs + fw_stats.errs;
	local_info.fw_count = fw_table_count();
	if (fw_rc == 0) {
		fprintf(stderr, "[%s] Loaded %zu external firmware images from %s\n",
			host->tag, fw_stats.loaded, fw_stats.resolved_dir);
	} else if (explicit_fw || local_info.fw_count == 0u || fw_stats.errs > 0) {
		fprintf(stderr,
			"[%s] Failed to load AMD firmware images (%s); set CINDER_FIRMWARE_DIR or pass --firmware-dir (or run 'make lib-cinder')\n",
			host->tag, strerror(-fw_rc));
		goto err;
	} else {
		fprintf(stderr, "[%s] Using %zu pre-registered firmware images (external lookup: %s)\n",
			host->tag, local_info.fw_count, strerror(-fw_rc));
	}
	/* 8. Boot upstream amdgpu + amdkfd driver and check probe result */
	local_info.boot_rc = linuxu_driver_bootstrap();
	host->bootstrapped = (local_info.boot_rc == 0);
	host->pdev = rt_device_get_pdev(host->rdev);
	local_info.probe_rc = (local_info.boot_rc == 0)
				      ? rt_pci_probe_result(host->pdev)
				      : local_info.boot_rc;

	/* 9. Drain probe klog and snapshot bridge stats */
	dump_klog_cursor(&host->klog_cur);
	cinder_bridge_get_stats(&local_info.stats);
	if (info_out)
		*info_out = local_info;

	if (local_info.boot_rc != 0 || local_info.probe_rc != 0) {
		fprintf(stderr, "[%s] GPU probe failed: boot_rc=%d probe_rc=%d\n",
			host->tag, local_info.boot_rc, local_info.probe_rc);
		goto err;
	}

	*out = host;
	return 0;

err:
	if (info_out)
		*info_out = local_info;
	cinder_gpu_host_close(host);
	return -1;
}

struct pci_dev *cinder_gpu_host_pdev(const struct cinder_gpu_host *host)
{
	return host ? host->pdev : NULL;
}

void cinder_gpu_host_dump_klog(struct cinder_gpu_host *host)
{
	if (!host)
		return;
	dump_klog_cursor(&host->klog_cur);
}

void cinder_gpu_host_close(struct cinder_gpu_host *host)
{
	if (!host)
		return;
	if (host->bootstrapped) {
		linuxu_driver_shutdown();
		host->bootstrapped = false;
	}
	if (host->irq_poller_started) {
		cinder_bridge_stop_irq_poller();
		host->irq_poller_started = false;
	}
	if (host->rdev) {
		rt_device_free(host->rdev);
		host->rdev = NULL;
	}
	if (host->bridge_opened) {
		cinder_bridge_close();
		host->bridge_opened = false;
	}
	if (host->log_klog_events) {
		klog_set_event_sink(NULL);
		host->log_klog_events = false;
	}
	restore_crash_handlers(host);
	if (atomic_load_explicit(&g_active_host, memory_order_acquire) == host)
		atomic_store_explicit(&g_active_host, NULL, memory_order_release);
	free(host);
}
