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
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <time.h>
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
		if (n == 0) {
			errno = ECONNRESET;
			return -1;
		}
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
		if (n == 0) {
			errno = ECONNRESET;
			return -1;
		}
		p += (size_t)n;
		len -= (size_t)n;
	}
	return 0;
}

struct cinder_query_err {
	bool    is_wire;
	int32_t code; /* local macOS errno (is_wire=false) or wire rep.status (is_wire=true) */
};

static const char *cinder_err_str(struct cinder_query_err err, char *buf, size_t bufsz)
{
	if (!buf || bufsz == 0)
		return "unknown error";
	if (err.code == 0) {
		snprintf(buf, bufsz, "ok");
		return buf;
	}

	if (!err.is_wire) {
		buf[0] = '\0';
		if (strerror_r((int)err.code, buf, bufsz) != 0 || !buf[0])
			snprintf(buf, bufsz, "local error %d", (int)err.code);
		return buf;
	}

	if (err.code > 0) {
		snprintf(buf, bufsz, "wire protocol error (%d)", (int)err.code);
		return buf;
	}

	/* Compute unsigned magnitude safely without negating INT32_MIN */
	uint32_t lx_err = (uint32_t)(-(err.code + 1)) + 1u;
	const char *msg = NULL;
	switch (lx_err) {
	case 1:   msg = "Operation not permitted"; break;
	case 2:   msg = "No such file or directory"; break;
	case 4:   msg = "Interrupted system call"; break;
	case 5:   msg = "Input/output error"; break;
	case 6:   msg = "No such device or address"; break;
	case 7:   msg = "Argument list too long"; break;
	case 9:   msg = "Bad file descriptor"; break;
	case 11:  msg = "Resource temporarily unavailable"; break; /* Linux EAGAIN */
	case 12:  msg = "Cannot allocate memory"; break;
	case 13:  msg = "Permission denied"; break;
	case 14:  msg = "Bad address"; break;
	case 16:  msg = "Device or resource busy"; break;
	case 17:  msg = "File exists"; break;
	case 19:  msg = "No such device"; break;
	case 20:  msg = "Not a directory"; break;
	case 22:  msg = "Invalid argument"; break;
	case 25:  msg = "Inappropriate ioctl for device"; break;
	case 28:  msg = "No space left on device"; break;
	case 32:  msg = "Broken pipe"; break;
	case 35:  msg = "Resource deadlock avoided"; break;        /* Linux EDEADLK */
	case 36:  msg = "File name too long"; break;               /* Linux ENAMETOOLONG */
	case 38:  msg = "Function not implemented"; break;         /* Linux ENOSYS */
	case 71:  msg = "Protocol error"; break;                   /* Linux EPROTO */
	case 95:  msg = "Operation not supported"; break;          /* Linux EOPNOTSUPP */
	case 104: msg = "Connection reset by peer"; break;         /* Linux ECONNRESET */
	case 110: msg = "Connection timed out"; break;             /* Linux ETIMEDOUT */
	case 111: msg = "Connection refused"; break;               /* Linux ECONNREFUSED */
	case 125: msg = "Operation canceled"; break;               /* Linux ECANCELED */
	default:  break;
	}
	if (msg)
		snprintf(buf, bufsz, "%s", msg);
	else
		snprintf(buf, bufsz, "daemon error %d", (int)err.code);
	return buf;
}

static struct cinder_query_err query_telemetry(const char *sock_path,
					       struct cinder_telemetry_resp *out)
{
	struct cinder_query_err err = { .is_wire = false, .code = 0 };
	int fd = -1;

	if (!sock_path || !sock_path[0]) {
		err.code = EINVAL;
		goto out;
	}

	struct sockaddr_un addr;
	memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	if (strlen(sock_path) >= sizeof(addr.sun_path)) {
		err.code = ENAMETOOLONG;
		goto out;
	}
	strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);

	fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0) {
		err.code = errno ? errno : EIO;
		goto out;
	}

#ifdef SO_NOSIGPIPE
	int one = 1;
	(void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
	struct timeval tv = { .tv_sec = 3, .tv_usec = 0 };
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

	if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
		err.code = errno ? errno : EIO;
		goto out;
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
		err.code = errno ? errno : EIO;
		goto out;
	}

	struct cinder_msg_hdr rep;
	if (recv_all(fd, &rep, sizeof(rep)) != 0) {
		err.code = errno ? errno : EIO;
		goto out;
	}
	if (rep.magic != CINDER_WIRE_MAGIC || rep.version != CINDER_WIRE_VERSION ||
	    rep.op != req.op || rep.req_id != req.req_id) {
		err.code = EPROTO;
		goto out;
	}
	if (rep.status != 0) {
		err.is_wire = true;
		err.code = rep.status;
		goto out;
	}
	if (rep.payload_len < sizeof(*out)) {
		err.code = EPROTO;
		goto out;
	}
	if (recv_all(fd, out, sizeof(*out)) != 0) {
		err.code = errno ? errno : EIO;
		goto out;
	}
	out->product_name[sizeof(out->product_name) - 1] = '\0';
	out->client_names[sizeof(out->client_names) - 1] = '\0';

out:
	if (fd >= 0)
		close(fd);
	return err;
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

	printf("GPU:     %s (PCI %04x:%04x rev 0x%02x)\n",
	       t->product_name[0] ? t->product_name : "AMD GPU",
	       t->vendor_id, t->device_id, t->revision_id);

	printf("Sensors: ");
	print_human_opt_f1((mask & CINDER_SENSOR_TEMP_VALID) != 0,
			   (double)t->gpu_temp_mc / 1000.0, " C");
	printf(" | ");
	print_human_opt_u32((mask & CINDER_SENSOR_POWER_VALID) != 0, t->gpu_power_w, " W");
	printf(" | load ");
	print_human_opt_u32((mask & CINDER_SENSOR_LOAD_VALID) != 0, t->gpu_load_pct, "%");
	printf(" | sclk ");
	print_human_opt_u32((mask & CINDER_SENSOR_SCLK_VALID) != 0, t->gfx_sclk_mhz, " MHz");
	printf(" | mclk ");
	print_human_opt_u32((mask & CINDER_SENSOR_MCLK_VALID) != 0, t->gfx_mclk_mhz, " MHz");
	if (mask & CINDER_SENSOR_VDDGFX_VALID)
		printf(" | vddgfx %u mV", t->vddgfx_mv);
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
		struct cinder_query_err r = query_telemetry(sock_path, &t);
		if (r.code != 0) {
			char errbuf[128];
			const char *emsg = cinder_err_str(r, errbuf, sizeof(errbuf));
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
