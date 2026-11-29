/*
 * Cinder: cinder_stat.c
 *
 * Zero-dependency CLI querying CINDER_OP_TELEMETRY over cinderd's Unix socket.
 * Supports human-readable display, --json (for scripts and dock agents), and
 * --watch [seconds].
 */

#include "cinder_wire.h"

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

static int send_all(int fd, const void *buf, size_t len)
{
	const uint8_t *p = (const uint8_t *)buf;
	while (len > 0) {
		ssize_t n = send(fd, p, len, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		if (n == 0)
			return -1;
		p += (size_t)n;
		len -= (size_t)n;
	}
	return 0;
}

static int recv_all(int fd, void *buf, size_t len)
{
	uint8_t *p = (uint8_t *)buf;
	while (len > 0) {
		ssize_t n = recv(fd, p, len, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		if (n == 0)
			return -1;
		p += (size_t)n;
		len -= (size_t)n;
	}
	return 0;
}

static int query_telemetry(const char *sock_path, struct cinder_telemetry_resp *out)
{
	int fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0)
		return -errno;

	struct timeval tv = { .tv_sec = 3, .tv_usec = 0 };
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

	struct sockaddr_un addr;
	memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	if (strlen(sock_path) >= sizeof(addr.sun_path)) {
		close(fd);
		return -ENAMETOOLONG;
	}
	strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);

	if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
		int e = errno;
		close(fd);
		return -e;
	}

	struct cinder_msg_hdr req = {
		.magic       = CINDER_WIRE_MAGIC,
		.version     = CINDER_WIRE_VERSION,
		.op          = CINDER_OP_TELEMETRY,
		.flags       = 0,
		.req_id      = 1,
		.payload_len = 0,
		.status      = 0,
	};
	if (send_all(fd, &req, sizeof(req)) != 0) {
		int e = errno ? errno : EIO;
		close(fd);
		return -e;
	}

	struct cinder_msg_hdr rep;
	if (recv_all(fd, &rep, sizeof(rep)) != 0) {
		int e = errno ? errno : EIO;
		close(fd);
		return -e;
	}
	if (rep.magic != CINDER_WIRE_MAGIC || rep.version != CINDER_WIRE_VERSION) {
		close(fd);
		return -EPROTO;
	}
	if (rep.status != 0) {
		close(fd);
		return rep.status;
	}
	if (rep.payload_len < sizeof(*out)) {
		close(fd);
		return -EPROTO;
	}
	if (recv_all(fd, out, sizeof(*out)) != 0) {
		int e = errno ? errno : EIO;
		close(fd);
		return -e;
	}
	close(fd);
	return 0;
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

static void print_json(const struct cinder_telemetry_resp *t)
{
	double vram_pct = 0.0;
	if ((t->sensor_valid_mask & CINDER_SENSOR_MEM_VALID) && t->vram_total_bytes > 0) {
		vram_pct = (double)t->vram_used_bytes * 100.0 / (double)t->vram_total_bytes;
	}

	printf("{");
	printf("\"ok\":true");
	printf(",\"product_name\":");
	print_json_escaped(t->product_name, sizeof(t->product_name));
	printf(",\"pci_id\":\"%04x:%04x\",\"revision\":\"0x%02x\"",
	       t->vendor_id, t->device_id, t->revision_id);
	printf(",\"uptime_s\":%.1f", (double)t->uptime_ms / 1000.0);
	printf(",\"active_clients\":%u", t->active_clients);
	printf(",\"client_names\":");
	print_json_escaped(t->client_names, sizeof(t->client_names));

	if (t->sensor_valid_mask & CINDER_SENSOR_TEMP_VALID)
		printf(",\"gpu_temp_c\":%.1f", (double)t->gpu_temp_mc / 1000.0);
	else
		printf(",\"gpu_temp_c\":null");

	if (t->sensor_valid_mask & CINDER_SENSOR_LOAD_VALID)
		printf(",\"gpu_load_pct\":%u", t->gpu_load_pct);
	else
		printf(",\"gpu_load_pct\":null");

	if (t->sensor_valid_mask & CINDER_SENSOR_POWER_VALID)
		printf(",\"gpu_power_w\":%u", t->gpu_power_w);
	else
		printf(",\"gpu_power_w\":null");

	if (t->sensor_valid_mask & CINDER_SENSOR_SCLK_VALID)
		printf(",\"gfx_sclk_mhz\":%u", t->gfx_sclk_mhz);
	else
		printf(",\"gfx_sclk_mhz\":null");

	if (t->sensor_valid_mask & CINDER_SENSOR_MCLK_VALID)
		printf(",\"gfx_mclk_mhz\":%u", t->gfx_mclk_mhz);
	else
		printf(",\"gfx_mclk_mhz\":null");

	if (t->sensor_valid_mask & CINDER_SENSOR_VDDGFX_VALID)
		printf(",\"vddgfx_mv\":%u", t->vddgfx_mv);
	else
		printf(",\"vddgfx_mv\":null");

	printf(",\"vram_total_bytes\":%llu,\"vram_used_bytes\":%llu,\"vram_pct\":%.1f",
	       (unsigned long long)t->vram_total_bytes,
	       (unsigned long long)t->vram_used_bytes,
	       vram_pct);
	printf(",\"gtt_total_bytes\":%llu,\"gtt_used_bytes\":%llu",
	       (unsigned long long)t->gtt_total_bytes,
	       (unsigned long long)t->gtt_used_bytes);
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

static void print_human(const struct cinder_telemetry_resp *t)
{
	const double gib = 1024.0 * 1024.0 * 1024.0;
	const double mib = 1024.0 * 1024.0;
	double vram_pct = t->vram_total_bytes > 0
			      ? (double)t->vram_used_bytes * 100.0 / (double)t->vram_total_bytes
			      : 0.0;

	printf("GPU:     %s (PCI %04x:%04x rev 0x%02x)\n",
	       t->product_name[0] ? t->product_name : "AMD GPU",
	       t->vendor_id, t->device_id, t->revision_id);

	printf("Sensors: ");
	if (t->sensor_valid_mask & CINDER_SENSOR_TEMP_VALID)
		printf("%.1f C", (double)t->gpu_temp_mc / 1000.0);
	else
		printf("-- C");
	printf(" | ");
	if (t->sensor_valid_mask & CINDER_SENSOR_POWER_VALID)
		printf("%u W", t->gpu_power_w);
	else
		printf("-- W");
	printf(" | load ");
	if (t->sensor_valid_mask & CINDER_SENSOR_LOAD_VALID)
		printf("%u%%", t->gpu_load_pct);
	else
		printf("--%%");
	printf(" | sclk ");
	if (t->sensor_valid_mask & CINDER_SENSOR_SCLK_VALID)
		printf("%u MHz", t->gfx_sclk_mhz);
	else
		printf("-- MHz");
	printf(" | mclk ");
	if (t->sensor_valid_mask & CINDER_SENSOR_MCLK_VALID)
		printf("%u MHz", t->gfx_mclk_mhz);
	else
		printf("-- MHz");
	if (t->sensor_valid_mask & CINDER_SENSOR_VDDGFX_VALID)
		printf(" | vddgfx %u mV", t->vddgfx_mv);
	printf("\n");

	printf("VRAM:    %.2f / %.2f GiB (%.1f%%) | GTT: %.2f / %.2f GiB\n",
	       (double)t->vram_used_bytes / gib,
	       (double)t->vram_total_bytes / gib,
	       vram_pct,
	       (double)t->gtt_used_bytes / gib,
	       (double)t->gtt_total_bytes / gib);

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

static void usage(const char *argv0)
{
	fprintf(stderr, "Usage: %s [--socket PATH] [--json] [--watch [SEC]]\n", argv0);
}

int main(int argc, char **argv)
{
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
				interval_s = strtod(argv[++i], NULL);
				if (interval_s < 0.2)
					interval_s = 0.2;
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
		int r = query_telemetry(sock_path, &t);
		if (r != 0) {
			if (as_json) {
				printf("{\"ok\":false,\"error\":\"%s\",\"socket\":\"%s\"}\n",
				       strerror(-r), sock_path);
			} else {
				fprintf(stderr, "cinder-stat: failed to query %s: %s\n",
					sock_path, strerror(-r));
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
			usleep((useconds_t)(interval_s * 1000000.0));
	} while (watch);

	return 0;
}
