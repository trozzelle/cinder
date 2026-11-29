/*
 * Cinder Stage 1b: mlg_transport_cinder.c
 *
 * Implements mac_linuxgpu's pluggable libmlg_drm transport (struct mlg_transport
 * in libmlg_drm/include/mlg_drm.h) over cinderd's Unix domain socket + lazy
 * SCM_RIGHTS DART slab shm_fds, plus Cinder extensions (cinder_mlg_ext.h) for
 * libamdf's MAP_FIXED KFD mappings and live KFD sysfs materialization.
 */

#include "cinder_mlg_ext.h"
#include "cinder_wire.h"
#include "mlg_transport.h"
#include <rt/lx_abi.h>

#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/ucontext.h>
#include <sys/un.h>
#include <unistd.h>

#include <linux/types.h>
#include <linux/ioctl.h>
#include <drm/drm.h>
#include <linux/sync_file.h>

#define RT_LX_RANGE_CPU 1u
#define RT_LX_RANGE_BAR 2u

#define CINDER_MAX_BAR_MAPS 128u

struct pending_req {
	struct pending_req  *next;
	uint32_t             req_id;
	pthread_cond_t       cv;
	bool                 done;
	int                  err;
	struct cinder_msg_hdr rhdr;
	uint8_t             *rpayload;
};

struct bar_map_entry {
	atomic_bool in_use;
	uintptr_t   va_base;
	uint64_t    length;
	uint64_t    handle;
	uint32_t    bar;
	uint64_t    bar_offset;
};

struct fixed_map_rec {
	struct fixed_map_rec *next;
	void                 *addr;
	uint64_t              length;
	uint64_t              span;
	uint64_t              handle;
};

static pthread_mutex_t     g_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t     g_send_lock = PTHREAD_MUTEX_INITIALIZER;
static int                 g_sock = -1;
static bool                g_reader_started = false;
static pthread_t           g_reader_thread;
static uint32_t            g_next_req_id = 1;
static atomic_int          g_gone = 0;
static struct pending_req *g_pending = NULL;

static int                 g_slab_fds[CINDER_MAX_WIRE_SLABS];
static uint64_t            g_slab_sizes[CINDER_MAX_WIRE_SLABS];
static bool                g_slabs_inited = false;

static pthread_mutex_t      g_bar_lock = PTHREAD_MUTEX_INITIALIZER;
static struct bar_map_entry g_bar_maps[CINDER_MAX_BAR_MAPS];
static bool                 g_bar_sig_installed = false;
static struct sigaction     g_prev_segv;
static struct sigaction     g_prev_bus;

static pthread_mutex_t      g_fixed_lock = PTHREAD_MUTEX_INITIALIZER;
static struct fixed_map_rec *g_fixed_maps = NULL;

/* ------------------------------------------------------------------------- */
/* Low-level socket helpers                                                  */
/* ------------------------------------------------------------------------- */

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

static int recv_hdr_with_fds(int fd, struct cinder_msg_hdr *hdr, int *fds, unsigned int *nfds)
{
	uint8_t *dst = (uint8_t *)hdr;
	size_t got = 0;
	unsigned int fcount = 0;

	while (got < sizeof(*hdr)) {
		struct iovec iov = { .iov_base = dst + got, .iov_len = sizeof(*hdr) - got };
		uint8_t cbuf[CMSG_SPACE(sizeof(int) * CINDER_MAX_WIRE_SLABS)];
		struct msghdr msg = {0};
		msg.msg_iov = &iov;
		msg.msg_iovlen = 1;
		msg.msg_control = cbuf;
		msg.msg_controllen = sizeof(cbuf);

		ssize_t n = recvmsg(fd, &msg, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			for (unsigned int i = 0; i < fcount; i++)
				close(fds[i]);
			return -1;
		}
		if (n == 0) {
			for (unsigned int i = 0; i < fcount; i++)
				close(fds[i]);
			return -1;
		}
		got += (size_t)n;

		for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
			if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
				size_t bytes = cm->cmsg_len - CMSG_LEN(0);
				size_t count = bytes / sizeof(int);
				const int *in_fds = (const int *)CMSG_DATA(cm);
				for (size_t i = 0; i < count; i++) {
					if (fcount < CINDER_MAX_WIRE_SLABS)
						fds[fcount++] = in_fds[i];
					else
						close(in_fds[i]);
				}
			}
		}
	}

	*nfds = fcount;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Background reply demultiplexer thread                                     */
/* ------------------------------------------------------------------------- */

static void *client_reader_main(void *arg)
{
	int sock = (int)(intptr_t)arg;

	for (;;) {
		struct cinder_msg_hdr hdr;
		int rfds[CINDER_MAX_WIRE_SLABS];
		unsigned int nrfds = 0;

		if (recv_hdr_with_fds(sock, &hdr, rfds, &nrfds) != 0)
			break;
		if (hdr.magic != CINDER_WIRE_MAGIC || hdr.version != CINDER_WIRE_VERSION ||
		    hdr.payload_len > CINDER_MAX_PAYLOAD_BYTES) {
			for (unsigned int i = 0; i < nrfds; i++)
				close(rfds[i]);
			break;
		}

		uint8_t *payload = NULL;
		if (hdr.payload_len > 0) {
			payload = (uint8_t *)malloc(hdr.payload_len);
			if (!payload || recv_all(sock, payload, hdr.payload_len) != 0) {
				free(payload);
				for (unsigned int i = 0; i < nrfds; i++)
					close(rfds[i]);
				break;
			}
		}

		pthread_mutex_lock(&g_lock);

		if (nrfds > 0) {
			bool paired = false;
			if (hdr.op == CINDER_OP_LX_MMAP && hdr.status == 0 && payload &&
			    hdr.payload_len >= sizeof(struct cinder_lx_mmap_resp)) {
				struct cinder_lx_mmap_resp mr;
				memcpy(&mr, payload, sizeof(mr));
				if (mr.nslab_fds == nrfds &&
				    hdr.payload_len >= sizeof(mr) +
				    mr.nslab_fds * sizeof(struct cinder_slab_desc)) {
					const struct cinder_slab_desc *descs =
						(const struct cinder_slab_desc *)(payload + sizeof(mr));
					for (unsigned int i = 0; i < nrfds; i++) {
						uint32_t sid = descs[i].slab_id;
						if (sid < CINDER_MAX_WIRE_SLABS) {
							if (g_slab_fds[sid] >= 0)
								close(g_slab_fds[sid]);
							g_slab_fds[sid] = rfds[i];
							g_slab_sizes[sid] = descs[i].slab_size;
						} else {
							close(rfds[i]);
						}
					}
					paired = true;
				}
			}
			if (!paired) {
				for (unsigned int i = 0; i < nrfds; i++)
					close(rfds[i]);
			}
		}

		struct pending_req *match = NULL;
		for (struct pending_req **link = &g_pending; *link; link = &(*link)->next) {
			if ((*link)->req_id == hdr.req_id) {
				match = *link;
				*link = match->next;
				break;
			}
		}
		if (match) {
			match->rhdr = hdr;
			match->rpayload = payload;
			match->err = 0;
			match->done = true;
			pthread_cond_signal(&match->cv);
		} else {
			free(payload);
		}
		pthread_mutex_unlock(&g_lock);
	}

	atomic_store(&g_gone, 1);
	pthread_mutex_lock(&g_lock);
	while (g_pending) {
		struct pending_req *p = g_pending;
		g_pending = p->next;
		p->err = -MLG_LX_ENODEV;
		p->done = true;
		pthread_cond_signal(&p->cv);
	}
	pthread_mutex_unlock(&g_lock);
	return NULL;
}

static int ensure_connected(void)
{
	pthread_mutex_lock(&g_lock);
	if (!g_slabs_inited) {
		for (unsigned int i = 0; i < CINDER_MAX_WIRE_SLABS; i++)
			g_slab_fds[i] = -1;
		g_slabs_inited = true;
	}
	if (g_sock >= 0 && !atomic_load(&g_gone)) {
		pthread_mutex_unlock(&g_lock);
		return 0;
	}
	if (atomic_load(&g_gone)) {
		pthread_mutex_unlock(&g_lock);
		return -MLG_LX_ENODEV;
	}

	const char *path = getenv("CINDER_SOCKET");
	if (!path || !path[0])
		path = CINDER_DEFAULT_SOCK_PATH;

	int fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0) {
		pthread_mutex_unlock(&g_lock);
		return -MLG_LX_ENODEV;
	}
	struct sockaddr_un addr = {0};
	addr.sun_family = AF_UNIX;
	if (strlen(path) >= sizeof(addr.sun_path)) {
		close(fd);
		pthread_mutex_unlock(&g_lock);
		return -MLG_LX_EINVAL;
	}
	strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
	if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
		close(fd);
		pthread_mutex_unlock(&g_lock);
		return -MLG_LX_ENODEV;
	}

	int one = 1;
	(void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
	int bufsize = 4 << 20;
	(void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bufsize, sizeof(bufsize));
	(void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bufsize, sizeof(bufsize));

	g_sock = fd;
	if (!g_reader_started) {
		pthread_attr_t attr;
		pthread_attr_init(&attr);
		pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
		if (pthread_create(&g_reader_thread, &attr, client_reader_main,
				   (void *)(intptr_t)fd) != 0) {
			pthread_attr_destroy(&attr);
			close(fd);
			g_sock = -1;
			pthread_mutex_unlock(&g_lock);
			return -MLG_LX_ENOMEM;
		}
		pthread_attr_destroy(&attr);
		g_reader_started = true;
	}
	pthread_mutex_unlock(&g_lock);
	return 0;
}

static int rpc_send_noreply(uint16_t op, const void *p1, size_t len1)
{
	int r = ensure_connected();
	if (r != 0)
		return r;

	pthread_mutex_lock(&g_lock);
	int sock = g_sock;
	bool gone = (sock < 0 || atomic_load(&g_gone) != 0);
	pthread_mutex_unlock(&g_lock);
	if (gone)
		return -MLG_LX_ENODEV;

	struct cinder_msg_hdr hdr = {
		.magic       = CINDER_WIRE_MAGIC,
		.version     = CINDER_WIRE_VERSION,
		.op          = op,
		.flags       = CINDER_FLAG_NOREPLY,
		.req_id      = 0,
		.payload_len = (uint32_t)len1,
		.status      = 0,
	};

	pthread_mutex_lock(&g_send_lock);
	int sr = send_all(sock, &hdr, sizeof(hdr));
	if (sr == 0 && len1 > 0)
		sr = send_all(sock, p1, len1);
	pthread_mutex_unlock(&g_send_lock);
	return (sr == 0) ? 0 : -MLG_LX_ENODEV;
}

static int rpc_call(uint16_t op, uint32_t flags,
		    const void *p1, size_t len1,
		    const void *p2, size_t len2,
		    struct cinder_msg_hdr *rhdr_out, uint8_t **rpayload_out)
{
	int r = ensure_connected();
	if (r != 0)
		return r;

	struct pending_req req = {0};
	pthread_cond_init(&req.cv, NULL);

	pthread_mutex_lock(&g_lock);
	if (g_sock < 0 || atomic_load(&g_gone)) {
		pthread_mutex_unlock(&g_lock);
		pthread_cond_destroy(&req.cv);
		return -MLG_LX_ENODEV;
	}
	int sock = g_sock;
	uint32_t id = g_next_req_id++;
	if (g_next_req_id == 0)
		g_next_req_id = 1;
	req.req_id = id;
	req.next = g_pending;
	g_pending = &req;
	pthread_mutex_unlock(&g_lock);

	struct cinder_msg_hdr hdr = {
		.magic       = CINDER_WIRE_MAGIC,
		.version     = CINDER_WIRE_VERSION,
		.op          = op,
		.flags       = flags,
		.req_id      = id,
		.payload_len = (uint32_t)(len1 + len2),
		.status      = 0,
	};

	pthread_mutex_lock(&g_send_lock);
	int sr = send_all(sock, &hdr, sizeof(hdr));
	if (sr == 0 && len1 > 0)
		sr = send_all(sock, p1, len1);
	if (sr == 0 && len2 > 0)
		sr = send_all(sock, p2, len2);
	pthread_mutex_unlock(&g_send_lock);

	if (sr != 0) {
		atomic_store(&g_gone, 1);
		pthread_mutex_lock(&g_lock);
		for (struct pending_req **link = &g_pending; *link; link = &(*link)->next) {
			if (*link == &req) {
				*link = req.next;
				break;
			}
		}
		pthread_mutex_unlock(&g_lock);
		pthread_cond_destroy(&req.cv);
		return -MLG_LX_ENODEV;
	}

	pthread_mutex_lock(&g_lock);
	while (!req.done)
		pthread_cond_wait(&req.cv, &g_lock);
	pthread_mutex_unlock(&g_lock);
	pthread_cond_destroy(&req.cv);

	if (req.err != 0) {
		free(req.rpayload);
		return req.err;
	}
	if (rhdr_out)
		*rhdr_out = req.rhdr;
	if (rpayload_out)
		*rpayload_out = req.rpayload;
	else
		free(req.rpayload);
	return 0;
}

/* ------------------------------------------------------------------------- */
/* ARM64 fault trap for RT_LX_RANGE_BAR (BAR0 VRAM, BAR2 doorbells, BAR5 HDP)*/
/* ------------------------------------------------------------------------- */

#if defined(__aarch64__)
static bool find_bar_mapping(uintptr_t addr, uint32_t *bar_out, uint64_t *off_out)
{
	for (unsigned int i = 0; i < CINDER_MAX_BAR_MAPS; i++) {
		if (!atomic_load_explicit(&g_bar_maps[i].in_use, memory_order_acquire))
			continue;
		if (addr >= g_bar_maps[i].va_base &&
		    addr < g_bar_maps[i].va_base + g_bar_maps[i].length) {
			*bar_out = g_bar_maps[i].bar;
			*off_out = g_bar_maps[i].bar_offset + (uint64_t)(addr - g_bar_maps[i].va_base);
			return true;
		}
	}
	return false;
}

static uint64_t get_xreg(const _STRUCT_ARM_THREAD_STATE64 *ss, unsigned int r, bool sp_ok)
{
	if (r == 31)
		return sp_ok ? ss->__sp : 0;
	return (r < 29) ? ss->__x[r] : (r == 29 ? ss->__fp : ss->__lr);
}

static void set_xreg(_STRUCT_ARM_THREAD_STATE64 *ss, unsigned int r, uint64_t val, bool sp_ok)
{
	if (r == 31) {
		if (sp_ok)
			ss->__sp = val;
		return;
	}
	if (r < 29)
		ss->__x[r] = val;
	else if (r == 29)
		ss->__fp = val;
	else if (r == 30)
		ss->__lr = val;
}

static int bar_rw_rpc(uint32_t bar, uint64_t offset, uint32_t width, bool is_write, uint64_t *val)
{
	struct cinder_lx_bar_rw_req req = {
		.bar      = bar,
		.width    = width,
		.is_write = is_write ? 1u : 0u,
		.reserved = 0,
		.offset   = offset,
		.value    = is_write ? *val : 0u,
	};
	if (is_write)
		return rpc_send_noreply(CINDER_OP_LX_BAR_RW, &req, sizeof(req));

	struct cinder_msg_hdr rhdr = {0};
	uint8_t *rpayload = NULL;
	int rc = rpc_call(CINDER_OP_LX_BAR_RW, 0, &req, sizeof(req), NULL, 0, &rhdr, &rpayload);
	if (rc == 0 && rhdr.status == 0 && rpayload &&
	    rhdr.payload_len >= sizeof(struct cinder_lx_bar_rw_resp)) {
		struct cinder_lx_bar_rw_resp resp;
		memcpy(&resp, rpayload, sizeof(resp));
		*val = resp.value;
		free(rpayload);
		return 0;
	}
	free(rpayload);
	return -5;
}

static void bar_fault_handler(int sig, siginfo_t *si, void *uap)
{
	if (si && uap) {
		uintptr_t fault = (uintptr_t)si->si_addr;
		uint32_t bar = 0;
		uint64_t off = 0;
		if (find_bar_mapping(fault, &bar, &off)) {
			ucontext_t *uc = (ucontext_t *)uap;
			_STRUCT_ARM_THREAD_STATE64 *ss = &uc->uc_mcontext->__ss;
			_STRUCT_ARM_NEON_STATE64 *ns = &uc->uc_mcontext->__ns;
			uint32_t insn = *(const uint32_t *)(uintptr_t)ss->__pc;
			bool handled = false;

			/* 1. GP single-register load/store (1/2/4/8B) */
			if ((insn & 0x3B000000u) == 0x39000000u ||
			    (insn & 0x3B200C00u) == 0x38200800u ||
			    (insn & 0x3B200400u) == 0x38000400u ||
			    (insn & 0x3B200C00u) == 0x38000000u) {
				unsigned int width = 1u << ((insn >> 30) & 3u);
				unsigned int opc = (insn >> 22) & 3u;
				unsigned int rt = insn & 0x1Fu;
				unsigned int rn = (insn >> 5) & 0x1Fu;
				if (opc <= 1) {
					bool is_write = (opc == 0);
					uint64_t v = is_write ? get_xreg(ss, rt, false) : 0;
					if (bar_rw_rpc(bar, off, width, is_write, &v) == 0 && !is_write)
						set_xreg(ss, rt, v, false);
					if ((insn & 0x3B200400u) == 0x38000400u) {
						int32_t imm9 = (int32_t)((insn >> 12) & 0x1FFu);
						if (imm9 & 0x100)
							imm9 |= ~0x1FF;
						set_xreg(ss, rn, (uint64_t)((int64_t)get_xreg(ss, rn, true) + imm9), true);
					}
					handled = true;
				}
			}
			/* 2. LDAR / STLR */
			else if ((insn & 0x3FBFFC00u) == 0x089FFC00u) {
				unsigned int width = 1u << ((insn >> 30) & 3u);
				bool is_write = ((insn >> 22) & 1u) == 0;
				unsigned int rt = insn & 0x1Fu;
				uint64_t v = is_write ? get_xreg(ss, rt, false) : 0;
				if (bar_rw_rpc(bar, off, width, is_write, &v) == 0 && !is_write)
					set_xreg(ss, rt, v, false);
				handled = true;
			}
			/* 3. GP STP / LDP */
			else if ((insn & 0x3E000000u) == 0x28000000u) {
				bool is_64 = ((insn >> 31) & 1u) != 0;
				bool is_load = ((insn >> 22) & 1u) != 0;
				unsigned int width = is_64 ? 8u : 4u;
				unsigned int rt = insn & 0x1Fu;
				unsigned int rn = (insn >> 5) & 0x1Fu;
				unsigned int rt2 = (insn >> 10) & 0x1Fu;
				unsigned int mode = (insn >> 23) & 3u;
				uint64_t v1 = is_load ? 0 : get_xreg(ss, rt, false);
				uint64_t v2 = is_load ? 0 : get_xreg(ss, rt2, false);
				(void)bar_rw_rpc(bar, off, width, !is_load, &v1);
				(void)bar_rw_rpc(bar, off + width, width, !is_load, &v2);
				if (is_load) {
					set_xreg(ss, rt, v1, false);
					set_xreg(ss, rt2, v2, false);
				}
				if (mode == 1 || mode == 3) {
					int32_t imm7 = (int32_t)((insn >> 15) & 0x7Fu);
					if (imm7 & 0x40)
						imm7 |= ~0x7F;
					set_xreg(ss, rn,
						 (uint64_t)((int64_t)get_xreg(ss, rn, true) + (int64_t)imm7 * width),
						 true);
				}
				handled = true;
			}
			/* 4. SIMD/FP single-register LDR/STR Q/D/S */
			else if ((insn & 0x3F000000u) == 0x3D000000u ||
				 (insn & 0x3F200C00u) == 0x3C000000u ||
				 (insn & 0x3F200400u) == 0x3C000400u ||
				 (insn & 0x3F200C00u) == 0x3C200800u) {
				unsigned int sz_bits = (insn >> 30) & 3u;
				unsigned int opc = (insn >> 22) & 3u;
				bool is_128 = (sz_bits == 0 && opc >= 2);
				bool is_load = (opc & 1u) != 0;
				unsigned int width = is_128 ? 16u : (1u << sz_bits);
				unsigned int rt = insn & 0x1Fu;
				unsigned int rn = (insn >> 5) & 0x1Fu;
				if (width == 16u) {
					uint64_t lo = 0, hi = 0;
					if (!is_load) {
						memcpy(&lo, &ns->__v[rt], 8);
						memcpy(&hi, (const uint8_t *)&ns->__v[rt] + 8, 8);
					}
					(void)bar_rw_rpc(bar, off, 8, !is_load, &lo);
					(void)bar_rw_rpc(bar, off + 8, 8, !is_load, &hi);
					if (is_load) {
						memcpy(&ns->__v[rt], &lo, 8);
						memcpy((uint8_t *)&ns->__v[rt] + 8, &hi, 8);
					}
				} else {
					uint64_t v = 0;
					if (!is_load)
						memcpy(&v, &ns->__v[rt], width);
					(void)bar_rw_rpc(bar, off, width, !is_load, &v);
					if (is_load) {
						memset(&ns->__v[rt], 0, 16);
						memcpy(&ns->__v[rt], &v, width);
					}
				}
				if ((insn & 0x3F200400u) == 0x3C000400u) {
					int32_t imm9 = (int32_t)((insn >> 12) & 0x1FFu);
					if (imm9 & 0x100)
						imm9 |= ~0x1FF;
					set_xreg(ss, rn, (uint64_t)((int64_t)get_xreg(ss, rn, true) + imm9), true);
				}
				handled = true;
			}
			/* 5. SIMD/FP STP/LDP Q/D/S */
			else if ((insn & 0x3E000000u) == 0x2C000000u) {
				unsigned int opc = (insn >> 30) & 3u;
				unsigned int width = (opc == 2) ? 16u : ((opc == 1) ? 8u : 4u);
				bool is_load = ((insn >> 22) & 1u) != 0;
				unsigned int rt = insn & 0x1Fu;
				unsigned int rn = (insn >> 5) & 0x1Fu;
				unsigned int rt2 = (insn >> 10) & 0x1Fu;
				unsigned int mode = (insn >> 23) & 3u;
				unsigned int regs[2] = { rt, rt2 };
				for (unsigned int k = 0; k < 2; k++) {
					uint64_t cur_off = off + (uint64_t)k * width;
					if (width == 16u) {
						uint64_t lo = 0, hi = 0;
						if (!is_load) {
							memcpy(&lo, &ns->__v[regs[k]], 8);
							memcpy(&hi, (const uint8_t *)&ns->__v[regs[k]] + 8, 8);
						}
						(void)bar_rw_rpc(bar, cur_off, 8, !is_load, &lo);
						(void)bar_rw_rpc(bar, cur_off + 8, 8, !is_load, &hi);
						if (is_load) {
							memcpy(&ns->__v[regs[k]], &lo, 8);
							memcpy((uint8_t *)&ns->__v[regs[k]] + 8, &hi, 8);
						}
					} else {
						uint64_t v = 0;
						if (!is_load)
							memcpy(&v, &ns->__v[regs[k]], width);
						(void)bar_rw_rpc(bar, cur_off, width, !is_load, &v);
						if (is_load) {
							memset(&ns->__v[regs[k]], 0, 16);
							memcpy(&ns->__v[regs[k]], &v, width);
						}
					}
				}
				if (mode == 1 || mode == 3) {
					int32_t imm7 = (int32_t)((insn >> 15) & 0x7Fu);
					if (imm7 & 0x40)
						imm7 |= ~0x7F;
					set_xreg(ss, rn,
						 (uint64_t)((int64_t)get_xreg(ss, rn, true) + (int64_t)imm7 * width),
						 true);
				}
				handled = true;
			}

			if (handled) {
				ss->__pc += 4;
				return;
			}
			fprintf(stderr, "[cinder-mlg] UNHANDLED BAR%u fault insn=0x%08x off=0x%llx\n",
				bar, insn, (unsigned long long)off);
		}
	}

	struct sigaction *prev = (sig == SIGBUS) ? &g_prev_bus : &g_prev_segv;
	if ((prev->sa_flags & SA_SIGINFO) && prev->sa_sigaction) {
		prev->sa_sigaction(sig, si, uap);
		return;
	}
	if (prev->sa_handler != SIG_DFL && prev->sa_handler != SIG_IGN && prev->sa_handler) {
		prev->sa_handler(sig);
		return;
	}
	signal(sig, SIG_DFL);
	raise(sig);
}
#endif

static void ensure_bar_sig_handler(void)
{
#if defined(__aarch64__)
	pthread_mutex_lock(&g_bar_lock);
	if (!g_bar_sig_installed) {
		struct sigaction sa;
		memset(&sa, 0, sizeof(sa));
		sa.sa_sigaction = bar_fault_handler;
		sa.sa_flags = SA_SIGINFO;
		sigaction(SIGSEGV, &sa, &g_prev_segv);
		sigaction(SIGBUS, &sa, &g_prev_bus);
		g_bar_sig_installed = true;
	}
	pthread_mutex_unlock(&g_bar_lock);
#endif
}

static bool register_bar_region(uintptr_t va_base, uint64_t length, uint64_t handle,
				uint32_t bar, uint64_t bar_offset)
{
	pthread_mutex_lock(&g_bar_lock);
	for (unsigned int i = 0; i < CINDER_MAX_BAR_MAPS; i++) {
		if (!atomic_load_explicit(&g_bar_maps[i].in_use, memory_order_acquire)) {
			g_bar_maps[i].va_base    = va_base;
			g_bar_maps[i].length     = length;
			g_bar_maps[i].handle     = handle;
			g_bar_maps[i].bar        = bar;
			g_bar_maps[i].bar_offset = bar_offset;
			atomic_store_explicit(&g_bar_maps[i].in_use, true, memory_order_release);
			pthread_mutex_unlock(&g_bar_lock);
			return true;
		}
	}
	pthread_mutex_unlock(&g_bar_lock);
	return false;
}

static void unregister_bar_handle(uint64_t handle)
{
	pthread_mutex_lock(&g_bar_lock);
	for (unsigned int i = 0; i < CINDER_MAX_BAR_MAPS; i++) {
		if (atomic_load_explicit(&g_bar_maps[i].in_use, memory_order_acquire) &&
		    g_bar_maps[i].handle == handle) {
			atomic_store_explicit(&g_bar_maps[i].in_use, false, memory_order_release);
		}
	}
	pthread_mutex_unlock(&g_bar_lock);
}

/* ------------------------------------------------------------------------- */
/* Core mmap helper (supports both unplaced and MAP_FIXED placed mappings)   */
/* ------------------------------------------------------------------------- */

static int cinder_mmap_impl(void *fixed_target, int fd, uint64_t offset, uint64_t length,
			    uint32_t linux_prot, uint32_t linux_flags,
			    void **addr_out, uint64_t *handle_out)
{
	struct cinder_lx_mmap_req req = {
		.fd       = fd,
		.prot     = linux_prot,
		.flags    = linux_flags,
		.reserved = 0,
		.offset   = offset,
		.length   = length,
	};
	struct cinder_msg_hdr rhdr = {0};
	uint8_t *rpayload = NULL;

	int r = rpc_call(CINDER_OP_LX_MMAP, 0, &req, sizeof(req), NULL, 0, &rhdr, &rpayload);
	if (r != 0)
		return r;
	if (rhdr.status != 0) {
		free(rpayload);
		return rhdr.status;
	}
	if (!rpayload || rhdr.payload_len < sizeof(struct cinder_lx_mmap_resp)) {
		free(rpayload);
		return -5;
	}

	struct cinder_lx_mmap_resp resp;
	memcpy(&resp, rpayload, sizeof(resp));
	size_t need = sizeof(resp) +
		      resp.nslab_fds * sizeof(struct cinder_slab_desc) +
		      resp.nextents * sizeof(struct cinder_mmap_extent);
	if (rhdr.payload_len < need || resp.nextents == 0) {
		free(rpayload);
		return -5;
	}

	const struct cinder_mmap_extent *ext = (const struct cinder_mmap_extent *)
		(rpayload + sizeof(resp) + resp.nslab_fds * sizeof(struct cinder_slab_desc));

	int mac_prot = 0;
	if (linux_prot & MLG_LX_PROT_READ)
		mac_prot |= PROT_READ;
	if (linux_prot & MLG_LX_PROT_WRITE)
		mac_prot |= PROT_WRITE;

	void *mapped = MAP_FAILED;
	if (resp.backing == RT_LX_RANGE_CPU) {
		if (!fixed_target && resp.nextents == 1) {
			uint32_t sid = ext[0].slab_or_bar;
			pthread_mutex_lock(&g_lock);
			int sfd = (sid < CINDER_MAX_WIRE_SLABS) ? g_slab_fds[sid] : -1;
			pthread_mutex_unlock(&g_lock);
			if (sfd >= 0) {
				mapped = mmap(NULL, (size_t)length, mac_prot, MAP_SHARED,
					      sfd, (off_t)ext[0].offset);
			}
		} else {
			void *base = fixed_target ? fixed_target :
				mmap(NULL, (size_t)length, PROT_NONE,
				     MAP_PRIVATE | MAP_ANON, -1, 0);
			if (base != MAP_FAILED) {
				uint64_t dst = 0;
				bool ok = true;
				for (uint32_t i = 0; i < resp.nextents; i++) {
					uint32_t sid = ext[i].slab_or_bar;
					pthread_mutex_lock(&g_lock);
					int sfd = (sid < CINDER_MAX_WIRE_SLABS) ? g_slab_fds[sid] : -1;
					pthread_mutex_unlock(&g_lock);
					if (sfd < 0 || dst + ext[i].bytes > length) {
						ok = false;
						break;
					}
					void *p = mmap((uint8_t *)base + dst, (size_t)ext[i].bytes,
						       mac_prot, MAP_SHARED | MAP_FIXED,
						       sfd, (off_t)ext[i].offset);
					if (p != (uint8_t *)base + dst) {
						ok = false;
						break;
					}
					dst += ext[i].bytes;
				}
				if (ok && dst == length)
					mapped = base;
				else if (!fixed_target)
					munmap(base, (size_t)length);
			}
		}
	} else if (resp.backing == RT_LX_RANGE_BAR) {
		int mflags = MAP_PRIVATE | MAP_ANON | (fixed_target ? MAP_FIXED : 0);
		void *base = mmap(fixed_target, (size_t)length, PROT_NONE, mflags, -1, 0);
		if (base != MAP_FAILED && (!fixed_target || base == fixed_target)) {
			ensure_bar_sig_handler();
			uint64_t dst = 0;
			bool ok = true;
			for (uint32_t i = 0; i < resp.nextents; i++) {
				if (!register_bar_region((uintptr_t)base + dst, ext[i].bytes,
							 resp.handle, ext[i].slab_or_bar,
							 ext[i].offset)) {
					ok = false;
					break;
				}
				dst += ext[i].bytes;
			}
			if (ok && dst == length) {
				mapped = base;
			} else {
				unregister_bar_handle(resp.handle);
				if (!fixed_target)
					munmap(base, (size_t)length);
			}
		}
	}

	free(rpayload);

	if (mapped == MAP_FAILED) {
		struct cinder_lx_munmap_req un = { .handle = resp.handle };
		(void)rpc_call(CINDER_OP_LX_MUNMAP, 0, &un, sizeof(un), NULL, 0, NULL, NULL);
		return -MLG_LX_ENOMEM;
	}

	struct cinder_lx_mmap_commit_req commit = {
		.handle    = resp.handle,
		.client_va = (uint64_t)(uintptr_t)mapped,
	};
	struct cinder_msg_hdr chdr = {0};
	r = rpc_call(CINDER_OP_LX_MMAP_COMMIT, 0, &commit, sizeof(commit), NULL, 0, &chdr, NULL);
	if (r != 0 || chdr.status != 0) {
		unregister_bar_handle(resp.handle);
		if (!fixed_target)
			munmap(mapped, (size_t)length);
		struct cinder_lx_munmap_req un = { .handle = resp.handle };
		(void)rpc_call(CINDER_OP_LX_MUNMAP, 0, &un, sizeof(un), NULL, 0, NULL, NULL);
		return r ? r : chdr.status;
	}

	*addr_out = mapped;
	*handle_out = resp.handle;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* struct mlg_transport implementation                                       */
/* ------------------------------------------------------------------------- */

static int cinder_open(void *ctx, uint32_t dev, uint32_t linux_flags)
{
	(void)ctx;
	struct cinder_lx_open_req req = { .dev = dev, .linux_flags = linux_flags };
	struct cinder_msg_hdr rhdr = {0};
	uint8_t *rpayload = NULL;

	int r = rpc_call(CINDER_OP_LX_OPEN, 0, &req, sizeof(req), NULL, 0, &rhdr, &rpayload);
	if (r != 0)
		return r;
	if (rhdr.status != 0) {
		free(rpayload);
		return rhdr.status;
	}
	if (!rpayload || rhdr.payload_len < sizeof(struct cinder_lx_open_resp)) {
		free(rpayload);
		return -5;
	}
	struct cinder_lx_open_resp resp;
	memcpy(&resp, rpayload, sizeof(resp));
	free(rpayload);
	return resp.fd;
}

static int cinder_close(void *ctx, int fd)
{
	(void)ctx;
	struct cinder_lx_close_req req = { .fd = fd, .reserved = 0 };
	struct cinder_msg_hdr rhdr = {0};
	int r = rpc_call(CINDER_OP_LX_CLOSE, 0, &req, sizeof(req), NULL, 0, &rhdr, NULL);
	return r ? r : rhdr.status;
}

static int cinder_ioctl(void *ctx, int fd, uint32_t cmd, const void *frame, size_t frame_bytes,
			void *rbuf, size_t rbuf_cap, size_t *reply_bytes, int64_t *result,
			int async)
{
	(void)ctx;
	struct cinder_lx_ioctl_req req = { .fd = fd, .cmd = cmd };
	struct cinder_msg_hdr rhdr = {0};
	uint8_t *rpayload = NULL;
	uint32_t flags = async ? CINDER_FLAG_ASYNC : 0u;

	int r = rpc_call(CINDER_OP_LX_IOCTL, flags,
			 &req, sizeof(req), frame, frame_bytes,
			 &rhdr, &rpayload);
	if (r != 0)
		return r;
	if (rhdr.status != 0) {
		free(rpayload);
		return rhdr.status;
	}
	if (!rpayload || rhdr.payload_len < sizeof(struct cinder_lx_ioctl_resp)) {
		free(rpayload);
		return -5;
	}

	struct cinder_lx_ioctl_resp resp;
	memcpy(&resp, rpayload, sizeof(resp));
	size_t out_bytes = rhdr.payload_len - sizeof(resp);
	if (out_bytes > rbuf_cap) {
		free(rpayload);
		return -MLG_LX_ENOSPC;
	}
	if (out_bytes > 0 && rbuf)
		memcpy(rbuf, rpayload + sizeof(resp), out_bytes);
	if (reply_bytes)
		*reply_bytes = out_bytes;
	if (result)
		*result = resp.result;
	free(rpayload);
	return 0;
}

static int cinder_mmap(void *ctx, int fd, uint64_t offset, uint64_t length, uint32_t linux_prot,
		       uint32_t linux_flags, void **addr, uint64_t *handle)
{
	(void)ctx;
	return cinder_mmap_impl(NULL, fd, offset, length, linux_prot, linux_flags, addr, handle);
}

static int cinder_munmap(void *ctx, uint64_t handle, void *addr, uint64_t length)
{
	(void)ctx;
	unregister_bar_handle(handle);
	if (addr && length > 0)
		munmap(addr, (size_t)length);

	struct cinder_lx_munmap_req req = { .handle = handle };
	struct cinder_msg_hdr rhdr = {0};
	int r = rpc_call(CINDER_OP_LX_MUNMAP, 0, &req, sizeof(req), NULL, 0, &rhdr, NULL);
	return r ? r : rhdr.status;
}

static int cinder_identity(void *ctx, struct mlg_pci_identity *out)
{
	(void)ctx;
	struct cinder_msg_hdr rhdr = {0};
	uint8_t *rpayload = NULL;
	int r = rpc_call(CINDER_OP_LX_IDENTITY, 0, NULL, 0, NULL, 0, &rhdr, &rpayload);
	if (r != 0)
		return r;
	if (rhdr.status != 0) {
		free(rpayload);
		return rhdr.status;
	}
	if (!rpayload || rhdr.payload_len < sizeof(struct cinder_lx_identity_resp)) {
		free(rpayload);
		return -5;
	}
	struct cinder_lx_identity_resp resp;
	memcpy(&resp, rpayload, sizeof(resp));
	free(rpayload);

	out->domain       = resp.domain;
	out->bus          = resp.bus;
	out->dev          = resp.dev;
	out->func         = resp.func;
	out->vendor_id    = resp.vendor_id;
	out->device_id    = resp.device_id;
	out->subvendor_id = resp.subvendor_id;
	out->subdevice_id = resp.subdevice_id;
	out->revision_id  = resp.revision_id;
	return 0;
}

static int cinder_gone(void *ctx)
{
	(void)ctx;
	return atomic_load(&g_gone);
}

int mlg_default_transport(struct mlg_transport *out)
{
	if (!out)
		return -MLG_LX_EINVAL;
	memset(out, 0, sizeof(*out));
	out->open     = cinder_open;
	out->close    = cinder_close;
	out->ioctl    = cinder_ioctl;
	out->mmap     = cinder_mmap;
	out->munmap   = cinder_munmap;
	out->identity = cinder_identity;
	out->gone     = cinder_gone;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Public Cinder extensions (cinder_mlg_ext.h) for libamdf/macos             */
/* ------------------------------------------------------------------------- */

static void release_fixed_maps_in_range(uintptr_t start, uintptr_t end)
{
	struct fixed_map_rec *detached = NULL;
	pthread_mutex_lock(&g_fixed_lock);
	struct fixed_map_rec **link = &g_fixed_maps;
	while (*link) {
		struct fixed_map_rec *cur = *link;
		uintptr_t cstart = (uintptr_t)cur->addr;
		uintptr_t cend = cstart + (uintptr_t)cur->span;
		if (cstart < end && cend > start) {
			*link = cur->next;
			cur->next = detached;
			detached = cur;
		} else {
			link = &cur->next;
		}
	}
	pthread_mutex_unlock(&g_fixed_lock);

	while (detached) {
		struct fixed_map_rec *cur = detached;
		detached = cur->next;
		unregister_bar_handle(cur->handle);
		struct cinder_lx_munmap_req req = { .handle = cur->handle };
		struct cinder_msg_hdr rhdr = {0};
		(void)rpc_call(CINDER_OP_LX_MUNMAP, 0, &req, sizeof(req), NULL, 0, &rhdr, NULL);
		free(cur);
	}
}

void *cinder_mlg_mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset)
{
	/* Anonymous reservations (e.g., PROT_NONE GPUVM VA reservations or
	 * MAP_FIXED unmap-in-place) go straight to macOS mmap(), releasing
	 * any tracked KFD/DRM fixed mappings overwritten by MAP_FIXED. */
	if (fd < 0 || (flags & MAP_ANON)) {
		if ((flags & MAP_FIXED) && addr && length > 0) {
			const uint64_t page = (uint64_t)getpagesize();
			const uint64_t span = ((uint64_t)length + page - 1) & ~(page - 1);
			release_fixed_maps_in_range((uintptr_t)addr,
						    (uintptr_t)addr + (uintptr_t)span);
		}
		return mmap(addr, length, prot, flags, fd, offset);
	}

	void *fixed_target = (flags & MAP_FIXED) ? addr : NULL;
	if ((fixed_target == NULL && (flags & MAP_FIXED)) || !length ||
	    !(flags & MAP_SHARED) || (prot & ~(PROT_READ | PROT_WRITE))) {
		errno = EINVAL;
		return MAP_FAILED;
	}
	uint32_t lprot = 0;
	if (prot & PROT_READ)
		lprot |= MLG_LX_PROT_READ;
	if (prot & PROT_WRITE)
		lprot |= MLG_LX_PROT_WRITE;

	const uint64_t page = (uint64_t)getpagesize();
	const uint64_t span = ((uint64_t)length + page - 1) & ~(page - 1);
	if (fixed_target) {
		/* Release any prior fixed KFD/DRM mapping at this VA before replacing. */
		release_fixed_maps_in_range((uintptr_t)fixed_target,
					    (uintptr_t)fixed_target + (uintptr_t)span);
	}

	void *mapped = NULL;
	uint64_t handle = 0;
	int r = cinder_mmap_impl(fixed_target, fd, (uint64_t)offset, span, lprot,
				 MLG_LX_MAP_SHARED, &mapped, &handle);
	if (r != 0) {
		errno = mlg_errno_from_linux(-r);
		return MAP_FAILED;
	}

	struct fixed_map_rec *rec = (struct fixed_map_rec *)calloc(1, sizeof(*rec));
	if (!rec) {
		(void)cinder_munmap(NULL, handle, mapped, span);
		errno = ENOMEM;
		return MAP_FAILED;
	}
	rec->addr   = mapped;
	rec->length = length;
	rec->span   = span;
	rec->handle = handle;
	pthread_mutex_lock(&g_fixed_lock);
	rec->next = g_fixed_maps;
	g_fixed_maps = rec;
	pthread_mutex_unlock(&g_fixed_lock);
	return mapped;
}

int cinder_mlg_munmap(void *addr, size_t length)
{
	if (!addr || length == 0) {
		errno = EINVAL;
		return -1;
	}
	const uint64_t page = (uint64_t)getpagesize();
	const uint64_t span = ((uint64_t)length + page - 1) & ~(page - 1);
	uintptr_t ustart = (uintptr_t)addr;
	uintptr_t uend = ustart + (uintptr_t)span;

	struct fixed_map_rec *detached = NULL;
	pthread_mutex_lock(&g_fixed_lock);
	struct fixed_map_rec **link = &g_fixed_maps;
	while (*link) {
		struct fixed_map_rec *cur = *link;
		uintptr_t cstart = (uintptr_t)cur->addr;
		uintptr_t cend = cstart + (uintptr_t)cur->span;
		if (cstart >= ustart && cend <= uend) {
			*link = cur->next;
			cur->next = detached;
			detached = cur;
		} else {
			link = &cur->next;
		}
	}
	pthread_mutex_unlock(&g_fixed_lock);

	if (detached) {
		int err = 0;
		while (detached) {
			struct fixed_map_rec *cur = detached;
			detached = cur->next;
			unregister_bar_handle(cur->handle);
			struct cinder_lx_munmap_req req = { .handle = cur->handle };
			struct cinder_msg_hdr rhdr = {0};
			int r = rpc_call(CINDER_OP_LX_MUNMAP, 0, &req, sizeof(req),
					 NULL, 0, &rhdr, NULL);
			if (!err)
				err = r ? r : rhdr.status;
			free(cur);
		}
		int ur = munmap(addr, length);
		if (ur != 0)
			return ur;
		if (err != 0) {
			errno = mlg_errno_from_linux(-err);
			return -1;
		}
		return 0;
	}

	if (mlg_munmap(addr, length) == 0)
		return 0;
	if (errno == EINVAL)
		return munmap(addr, length);
	return -1;
}

static int emulate_sync_file_info(int sync_fd, struct sync_file_info *info)
{
	if (!info) {
		errno = EFAULT;
		return -1;
	}
	int dev = mlg_open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
	if (dev < 0)
		return -1;

	struct drm_syncobj_create cr = {0};
	int r = mlg_ioctl(dev, DRM_IOCTL_SYNCOBJ_CREATE, &cr);
	if (r != 0) {
		int e = errno;
		(void)mlg_close(dev);
		errno = e;
		return -1;
	}

	struct drm_syncobj_handle imp = {
		.handle = cr.handle,
		.flags  = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE,
		.fd     = sync_fd,
	};
	r = mlg_ioctl(dev, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imp);
	if (r != 0) {
		int e = errno;
		struct drm_syncobj_destroy ds = { .handle = cr.handle };
		(void)mlg_ioctl(dev, DRM_IOCTL_SYNCOBJ_DESTROY, &ds);
		(void)mlg_close(dev);
		errno = e;
		return -1;
	}

	struct drm_syncobj_wait w = {
		.handles       = (uintptr_t)&cr.handle,
		.timeout_nsec  = 0,
		.count_handles = 1,
		.flags         = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
	};
	r = mlg_ioctl(dev, DRM_IOCTL_SYNCOBJ_WAIT, &w);
	int wait_err = (r == 0) ? 0 : errno;

	struct drm_syncobj_destroy ds = { .handle = cr.handle };
	(void)mlg_ioctl(dev, DRM_IOCTL_SYNCOBJ_DESTROY, &ds);
	(void)mlg_close(dev);

	if (wait_err != 0 && wait_err != ETIME && wait_err != ETIMEDOUT) {
		errno = wait_err;
		return -1;
	}

	int32_t st = (wait_err == 0) ? 1 : 0;
	snprintf(info->name, sizeof(info->name), "cinder_sync");
	info->status = st;
	info->flags  = 0;
	if (info->num_fences > 0 && info->sync_fence_info != 0) {
		struct sync_fence_info *fi =
			(struct sync_fence_info *)(uintptr_t)info->sync_fence_info;
		memset(fi, 0, sizeof(*fi));
		snprintf(fi->obj_name, sizeof(fi->obj_name), "cinder_sync");
		snprintf(fi->driver_name, sizeof(fi->driver_name), "amdgpu");
		fi->status = st;
	}
	info->num_fences = 1;
	return 0;
}

int cinder_mlg_ioctl(int fd, uint32_t linux_cmd, void *arg)
{
	if (linux_cmd == (uint32_t)SYNC_IOC_FILE_INFO)
		return emulate_sync_file_info(fd, (struct sync_file_info *)arg);
	return mlg_ioctl(fd, linux_cmd, arg);
}

static int mkdirs_parent(const char *fullpath)
{
	char tmp[512];
	if (strlen(fullpath) >= sizeof(tmp))
		return -1;
	strcpy(tmp, fullpath);
	for (char *p = tmp + 1; *p; p++) {
		if (*p == '/') {
			*p = '\0';
			(void)mkdir(tmp, 0755);
			*p = '/';
		}
	}
	return 0;
}

int cinder_mlg_materialize_kfd_sysfs(char *dir_out, size_t dir_cap, uint32_t *gpu_id_out)
{
	if (!dir_out || dir_cap < 32) {
		errno = EINVAL;
		return -1;
	}
	struct cinder_msg_hdr rhdr = {0};
	uint8_t *rpayload = NULL;
	int r = rpc_call(CINDER_OP_LX_KFD_TOPOLOGY, 0, NULL, 0, NULL, 0, &rhdr, &rpayload);
	if (r != 0 || rhdr.status != 0 || !rpayload ||
	    rhdr.payload_len < sizeof(struct cinder_lx_kfd_topology_resp)) {
		free(rpayload);
		errno = mlg_errno_from_linux(r ? -r : (rhdr.status ? -rhdr.status : EIO));
		return -1;
	}

	char tmpl[64];
	snprintf(tmpl, sizeof(tmpl), "/tmp/cinder-sysfs-XXXXXX");
	char *root = mkdtemp(tmpl);
	if (!root) {
		free(rpayload);
		return -1;
	}
	if (strlen(root) + 1 > dir_cap) {
		free(rpayload);
		cinder_mlg_cleanup_kfd_sysfs(root);
		errno = ENAMETOOLONG;
		return -1;
	}

	struct cinder_lx_kfd_topology_resp resp;
	memcpy(&resp, rpayload, sizeof(resp));
	const uint8_t *p = rpayload + sizeof(resp);
	const uint8_t *end = rpayload + rhdr.payload_len;

	for (uint32_t i = 0; i < resp.nfiles; i++) {
		if ((size_t)(end - p) < sizeof(struct cinder_sysfs_entry_hdr))
			break;
		struct cinder_sysfs_entry_hdr eh;
		memcpy(&eh, p, sizeof(eh));
		p += sizeof(eh);
		if ((size_t)(end - p) < (size_t)eh.path_len + (size_t)eh.data_len)
			break;

		char full[512];
		int n = snprintf(full, sizeof(full), "%s/%.*s", root, (int)eh.path_len, (const char *)p);
		p += eh.path_len;
		if (n > 0 && (size_t)n < sizeof(full)) {
			mkdirs_parent(full);
			int f = open(full, O_CREAT | O_WRONLY | O_TRUNC, 0644);
			if (f >= 0) {
				ssize_t w = write(f, p, eh.data_len);
				(void)w;
				close(f);
			}
		}
		p += eh.data_len;
	}

	free(rpayload);
	strcpy(dir_out, root);
	if (gpu_id_out)
		*gpu_id_out = resp.gpu_id;
	return 0;
}

static int unlink_cb(const char *fpath, const struct stat *sb, int typeflag, struct FTW *ftwbuf)
{
	(void)sb;
	(void)typeflag;
	(void)ftwbuf;
	return remove(fpath);
}

void cinder_mlg_cleanup_kfd_sysfs(const char *dir)
{
	if (dir && strncmp(dir, "/tmp/cinder-sysfs-", 18) == 0)
		(void)nftw(dir, unlink_cb, 16, FTW_DEPTH | FTW_PHYS);
}
