/*
 * Cinder: cinder_stat.c
 *
 * Zero-dependency CLI querying CINDER_OP_TELEMETRY over cinderd's Unix socket.
 * Supports human-readable display, --json (for scripts and dock agents), and
 * --watch [seconds].
 */

#include "cinder_wire.h"

#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int32_t query_telemetry(const char *sock_path, struct cinder_telemetry_resp *out)
{
	int32_t r = cinder_rpc_once(sock_path, 3000, CINDER_OP_TELEMETRY,
				    NULL, 0, out, sizeof(*out));
	if (r == 0) {
		out->product_name[sizeof(out->product_name) - 1] = '\0';
		out->client_names[sizeof(out->client_names) - 1] = '\0';
	}
	return r;
}

static void print_json_escaped(const char *s, size_t max_len)
{
	putchar('"');
	for (size_t i = 0; i < max_len && s[i]; i++) {
		unsigned char c = (unsigned char)s[i];
		if (c == '"' || c == '\\') {
			putchar('\\');
			putchar((char)c);
		} else if (c >= 0x20 && c < 0x7f) {
			putchar((char)c);
		}
	}
	putchar('"');
}

static void print_json_opt_u32(const char *key, bool valid, uint32_t val)
{
	if (valid)
		printf(",\"%s\":%u", key, val);
	else
		printf(",\"%s\":null", key);
}

static void print_json_opt_u64(const char *key, bool valid, uint64_t val)
{
	if (valid)
		printf(",\"%s\":%llu", key, (unsigned long long)val);
	else
		printf(",\"%s\":null", key);
}

static void print_json_opt_f1(const char *key, bool valid, double val)
{
	if (valid)
		printf(",\"%s\":%.1f", key, val);
	else
		printf(",\"%s\":null", key);
}

static void print_json(const struct cinder_telemetry_resp *t)
{
	uint32_t mask = t->sensor_valid_mask;
	bool mem_valid = (mask & CINDER_SENSOR_MEM_VALID) != 0;
	double vram_pct = (mem_valid && t->vram_total_bytes > 0)
			      ? (double)t->vram_used_bytes * 100.0 / (double)t->vram_total_bytes
			      : 0.0;

	printf("{\"ok\":true,\"product_name\":");
	print_json_escaped(t->product_name, sizeof(t->product_name));
	printf(",\"pci_id\":\"%04x:%04x\",\"revision\":\"0x%02x\"",
	       t->vendor_id, t->device_id, t->revision_id);
	printf(",\"uptime_s\":%.1f", (double)t->uptime_ms / 1000.0);
	printf(",\"active_clients\":%u", t->active_clients);
	printf(",\"client_names\":");
	print_json_escaped(t->client_names, sizeof(t->client_names));

	print_json_opt_f1("gpu_temp_c", (mask & CINDER_SENSOR_TEMP_VALID) != 0,
			  (double)t->gpu_temp_mc / 1000.0);
	print_json_opt_u32("gpu_load_pct", (mask & CINDER_SENSOR_LOAD_VALID) != 0, t->gpu_load_pct);
	print_json_opt_u32("gpu_power_w", (mask & CINDER_SENSOR_POWER_VALID) != 0, t->gpu_power_w);
	print_json_opt_u32("gfx_sclk_mhz", (mask & CINDER_SENSOR_SCLK_VALID) != 0, t->gfx_sclk_mhz);
	print_json_opt_u32("gfx_mclk_mhz", (mask & CINDER_SENSOR_MCLK_VALID) != 0, t->gfx_mclk_mhz);
	print_json_opt_u32("power_cap_w", (mask & CINDER_SENSOR_POWER_CAP_VALID) != 0, t->power_cap_w);
	print_json_opt_u32("power_cap_default_w", (mask & CINDER_SENSOR_POWER_CAP_VALID) != 0, t->power_cap_default_w);
	print_json_opt_u32("fan_rpm", (mask & CINDER_SENSOR_FAN_VALID) != 0, t->fan_rpm);
	print_json_opt_u32("fan_pwm_pct", (mask & CINDER_SENSOR_FAN_VALID) != 0, t->fan_pwm_pct);
	print_json_opt_u32("vddgfx_mv", (mask & CINDER_SENSOR_VDDGFX_VALID) != 0, t->vddgfx_mv);

	print_json_opt_u64("vram_total_bytes", mem_valid, t->vram_total_bytes);
	print_json_opt_u64("vram_used_bytes", mem_valid, t->vram_used_bytes);
	print_json_opt_f1("vram_pct", mem_valid, vram_pct);
	print_json_opt_u64("gtt_total_bytes", mem_valid, t->gtt_total_bytes);
	print_json_opt_u64("gtt_used_bytes", mem_valid, t->gtt_used_bytes);

	printf(",\"dart_pool_bytes\":%llu,\"dart_used_bytes\":%llu,\"dart_peak_bytes\":%llu",
	       (unsigned long long)t->dart_pool_bytes,
	       (unsigned long long)t->dart_used_bytes,
	       (unsigned long long)t->dart_peak_bytes);
	printf(",\"dart_allocs\":%llu,\"dart_frees\":%llu,\"ih_irqs\":%llu",
	       (unsigned long long)t->dart_alloc_count,
	       (unsigned long long)t->dart_free_count,
	       (unsigned long long)t->irq_handled_count);
	printf("}\n");
	fflush(stdout);
}

static void print_human_opt_u32(bool valid, uint32_t val, const char *unit)
{
	if (valid)
		printf("%u%s", val, unit);
	else
		printf("--%s", unit);
}

static void print_human_opt_f1(bool valid, double val, const char *unit)
{
	if (valid)
		printf("%.1f%s", val, unit);
	else
		printf("--%s", unit);
}

static void print_human(const struct cinder_telemetry_resp *t)
{
	const double gib = 1024.0 * 1024.0 * 1024.0;
	const double mib = 1024.0 * 1024.0;
	uint32_t mask = t->sensor_valid_mask;
	const bool is_nvidia = (t->vendor_id == 0x10deu);
	const char *fallback_name = "AMD GPU";
	if (is_nvidia)
		fallback_name = (t->device_id == 0x2204u) ? "NVIDIA GeForce RTX 3090" : "NVIDIA GPU";

	printf("GPU:     %s (PCI %04x:%04x rev 0x%02x)\n",
	       t->product_name[0] ? t->product_name : fallback_name,
	       t->vendor_id, t->device_id, t->revision_id);
	printf("Sensors: ");
	print_human_opt_f1((mask & CINDER_SENSOR_TEMP_VALID) != 0,
			   (double)t->gpu_temp_mc / 1000.0, " C");
	printf(" | ");
	print_human_opt_u32((mask & CINDER_SENSOR_POWER_VALID) != 0, t->gpu_power_w, " W");
	if (mask & CINDER_SENSOR_POWER_CAP_VALID)
		printf(" (cap %u W)", t->power_cap_w);
	printf(" | load ");
	print_human_opt_u32((mask & CINDER_SENSOR_LOAD_VALID) != 0, t->gpu_load_pct, "%");
	printf(" | sclk ");
	print_human_opt_u32((mask & CINDER_SENSOR_SCLK_VALID) != 0, t->gfx_sclk_mhz, " MHz");
	printf(" | mclk ");
	print_human_opt_u32((mask & CINDER_SENSOR_MCLK_VALID) != 0, t->gfx_mclk_mhz, " MHz");
	if (mask & CINDER_SENSOR_VDDGFX_VALID)
		printf(" | vddgfx %u mV", t->vddgfx_mv);
	else if (is_nvidia)
		printf(" | vddgfx n/a");
	if (mask & CINDER_SENSOR_FAN_VALID)
		printf(" | fan %u RPM (%u%%)", t->fan_rpm, t->fan_pwm_pct);
	else if (is_nvidia)
		printf(" | fan n/a");
	printf("\n");

	if (mask & CINDER_SENSOR_MEM_VALID) {
		double vram_pct = t->vram_total_bytes > 0
				      ? (double)t->vram_used_bytes * 100.0 / (double)t->vram_total_bytes
				      : 0.0;
		printf("VRAM:    %.2f / %.2f GiB (%.1f%%) | GTT: %.2f / %.2f GiB\n",
		       (double)t->vram_used_bytes / gib,
		       (double)t->vram_total_bytes / gib,
		       vram_pct,
		       (double)t->gtt_used_bytes / gib,
		       (double)t->gtt_total_bytes / gib);
	} else {
		printf("VRAM:    -- | GTT: --\n");
	}

	printf("DART:    %.1f / %.1f MiB (peak %.1f MiB, allocs=%llu frees=%llu, IH=%llu)\n",
	       (double)t->dart_used_bytes / mib,
	       (double)t->dart_pool_bytes / mib,
	       (double)t->dart_peak_bytes / mib,
	       (unsigned long long)t->dart_alloc_count,
	       (unsigned long long)t->dart_free_count,
	       (unsigned long long)t->irq_handled_count);

	if (t->client_names[0]) {
		printf("Daemon:  uptime %.1fs | clients=%u (%s)\n",
		       (double)t->uptime_ms / 1000.0,
		       t->active_clients,
		       t->client_names);
	} else {
		printf("Daemon:  uptime %.1fs | clients=%u\n",
		       (double)t->uptime_ms / 1000.0,
		       t->active_clients);
	}
	fflush(stdout);
}

static void sleep_seconds(double sec)
{
	struct timespec ts;
	time_t whole = (time_t)sec;
	long nsec = (long)((sec - (double)whole) * 1000000000.0);
	if (nsec < 0)
		nsec = 0;
	if (nsec >= 1000000000L) {
		whole += 1;
		nsec -= 1000000000L;
	}
	ts.tv_sec = whole;
	ts.tv_nsec = nsec;
	(void)nanosleep(&ts, NULL);
}

static void usage(const char *argv0)
{
	fprintf(stderr, "Usage: %s [--socket PATH] [--json] [--watch [SEC]]\n", argv0);
}

int main(int argc, char **argv)
{
	signal(SIGPIPE, SIG_IGN);

	const char *sock_path = getenv("CINDER_SOCKET");
	if (!sock_path || !sock_path[0])
		sock_path = CINDER_DEFAULT_SOCK_PATH;

	bool as_json = false;
	bool watch = false;
	double interval_s = 1.0;

	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--socket") == 0 && i + 1 < argc) {
			sock_path = argv[++i];
		} else if (strcmp(argv[i], "--json") == 0) {
			as_json = true;
		} else if (strcmp(argv[i], "--watch") == 0) {
			watch = true;
			if (i + 1 < argc && argv[i + 1][0] != '-') {
				const char *arg = argv[++i];
				char *endptr = NULL;
				errno = 0;
				double val = strtod(arg, &endptr);
				if (errno == ERANGE || endptr == arg || *endptr != '\0' ||
				    !isfinite(val) || val <= 0.0) {
					fprintf(stderr,
						"cinder-stat: invalid --watch interval: %s\n", arg);
					usage(argv[0]);
					return 2;
				}
				if (val < 0.2)
					val = 0.2;
				else if (val > 3600.0)
					val = 3600.0;
				interval_s = val;
			}
		} else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
			usage(argv[0]);
			return 0;
		} else {
			usage(argv[0]);
			return 2;
		}
	}

	do {
		struct cinder_telemetry_resp t;
		memset(&t, 0, sizeof(t));
		int32_t r = query_telemetry(sock_path, &t);
		if (r != 0) {
			char errbuf[128];
			const char *emsg = cinder_wire_strerror(r, errbuf, sizeof(errbuf));
			if (as_json) {
				printf("{\"ok\":false,\"error\":");
				print_json_escaped(emsg, strlen(emsg));
				printf(",\"socket\":");
				print_json_escaped(sock_path, strlen(sock_path));
				printf("}\n");
				fflush(stdout);
			} else {
				fprintf(stderr, "cinder-stat: failed to query %s: %s\n",
					sock_path, emsg);
			}
			if (!watch)
				return 1;
		} else {
			if (watch && !as_json)
				printf("\033[2J\033[H");
			if (as_json)
				print_json(&t);
			else
				print_human(&t);
		}
		if (watch)
			sleep_seconds(interval_s);
	} while (watch);

	return 0;
}
