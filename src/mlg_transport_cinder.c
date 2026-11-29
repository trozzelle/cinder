/*
 * Cinder Stage 1b: mlg_transport_cinder.c
 *
 * Implements mac_linuxgpu's pluggable libmlg_drm transport (struct mlg_transport
 * in libmlg_drm/include/mlg_drm.h) over cinderd's Unix domain socket + lazy
 * SCM_RIGHTS DART slab shm_fds.
 *
 * Drop-in replacement for mlg_transport_iokit.c: requires zero IOKit/DriverKit
 * calls and works with SIP enabled.
 */

#include "cinder_wire.h"
#include "mlg_transport.h"
#include <rt/lx_abi.h>

#include <errno.h>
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
#include <sys/ucontext.h>
#include <sys/un.h>
#include <unistd.h>

#define RT_LX_RANGE_CPU 1u
#define RT_LX_RANGE_BAR 2u

#define CINDER_MAX_BAR_MAPS 32u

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
	bool     in_use;
	uintptr_t va_base;
	uint64_t length;
	uint64_t handle;
	uint32_t bar;
	uint64_t bar_offset;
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

static pthread_mutex_t     g_bar_lock = PTHREAD_MUTEX_INITIALIZER;
static struct bar_map_entry g_bar_maps[CINDER_MAX_BAR_MAPS];
static bool                g_bar_sig_installed = false;
static struct sigaction    g_prev_segv;
static struct sigaction    g_prev_bus;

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

		/*
		 * Install any newly attached slab shm_fds in arrival order BEFORE
		 * waking waiters, so concurrent LX_MMAP replies referencing the
		 * same slab always observe g_slab_fds[slab_id] >= 0.
		 */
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

	/* Daemon closed or disconnected */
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
/* Optional ARM64 fault trap for RT_LX_RANGE_BAR (BAR2 doorbells / BAR5 HDP) */
/* ------------------------------------------------------------------------- */

#if defined(__aarch64__)
static bool find_bar_mapping(uintptr_t addr, uint32_t *bar_out, uint64_t *off_out)
{
	for (unsigned int i = 0; i < CINDER_MAX_BAR_MAPS; i++) {
		if (!g_bar_maps[i].in_use)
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

static uint64_t get_xreg(const _STRUCT_ARM_THREAD_STATE64 *ss, unsigned int rt)
{
	if (rt == 31)
		return 0;
	return (rt < 29) ? ss->__x[rt] : (rt == 29 ? ss->__fp : ss->__lr);
}

static void set_xreg(_STRUCT_ARM_THREAD_STATE64 *ss, unsigned int rt, uint64_t val)
{
	if (rt == 31)
		return;
	if (rt < 29)
		ss->__x[rt] = val;
	else if (rt == 29)
		ss->__fp = val;
	else if (rt == 30)
		ss->__lr = val;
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
			uint32_t insn = *(const uint32_t *)(uintptr_t)ss->__pc;
			unsigned int sz_bits = (insn >> 30) & 3u;
			unsigned int width = 1u << sz_bits;
			unsigned int rt = insn & 0x1Fu;
			bool handled = false;
			bool is_write = false;

			if ((insn & 0x3B000000u) == 0x39000000u ||
			    (insn & 0x3B200C00u) == 0x38200800u ||
			    (insn & 0x3B200400u) == 0x38000400u ||
			    (insn & 0x3B200C00u) == 0x38000000u) {
				unsigned int opc = (insn >> 22) & 3u;
				is_write = (opc == 0);
				handled = (opc <= 1);
			} else if ((insn & 0x3FBFFC00u) == 0x089FFC00u) {
				is_write = ((insn >> 22) & 1u) == 0;
				handled = true;
			}

			if (handled) {
				struct cinder_lx_bar_rw_req req = {
					.bar      = bar,
					.width    = width,
					.is_write = is_write ? 1u : 0u,
					.reserved = 0,
					.offset   = off,
					.value    = is_write ? get_xreg(ss, rt) : 0,
				};
				struct cinder_msg_hdr rhdr = {0};
				uint8_t *rpayload = NULL;
				int rc = rpc_call(CINDER_OP_LX_BAR_RW, 0,
						  &req, sizeof(req), NULL, 0,
						  &rhdr, &rpayload);
				if (rc == 0 && rhdr.status == 0 && !is_write && rpayload &&
				    rhdr.payload_len >= sizeof(struct cinder_lx_bar_rw_resp)) {
					struct cinder_lx_bar_rw_resp resp;
					memcpy(&resp, rpayload, sizeof(resp));
					set_xreg(ss, rt, resp.value);
				}
				free(rpayload);
				ss->__pc += 4;
				return;
			}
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
		return -5; /* EIO */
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
		return -5; /* EIO */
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
		if (resp.nextents == 1) {
			uint32_t sid = ext[0].slab_or_bar;
			pthread_mutex_lock(&g_lock);
			int sfd = (sid < CINDER_MAX_WIRE_SLABS) ? g_slab_fds[sid] : -1;
			pthread_mutex_unlock(&g_lock);
			if (sfd >= 0) {
				mapped = mmap(NULL, (size_t)length, mac_prot, MAP_SHARED,
					      sfd, (off_t)ext[0].offset);
			}
		} else {
			void *base = mmap(NULL, (size_t)length, PROT_NONE,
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
					if (p == MAP_FAILED) {
						ok = false;
						break;
					}
					dst += ext[i].bytes;
				}
				if (ok && dst == length)
					mapped = base;
				else
					munmap(base, (size_t)length);
			}
		}
	} else if (resp.backing == RT_LX_RANGE_BAR && resp.nextents == 1) {
		void *base = mmap(NULL, (size_t)length, PROT_NONE,
				  MAP_PRIVATE | MAP_ANON, -1, 0);
		if (base != MAP_FAILED) {
			ensure_bar_sig_handler();
			pthread_mutex_lock(&g_bar_lock);
			bool placed = false;
			for (unsigned int i = 0; i < CINDER_MAX_BAR_MAPS; i++) {
				if (!g_bar_maps[i].in_use) {
					g_bar_maps[i].in_use     = true;
					g_bar_maps[i].va_base    = (uintptr_t)base;
					g_bar_maps[i].length     = length;
					g_bar_maps[i].handle     = resp.handle;
					g_bar_maps[i].bar        = ext[0].slab_or_bar;
					g_bar_maps[i].bar_offset = ext[0].offset;
					placed = true;
					break;
				}
			}
			pthread_mutex_unlock(&g_bar_lock);
			if (placed)
				mapped = base;
			else
				munmap(base, (size_t)length);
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
		munmap(mapped, (size_t)length);
		struct cinder_lx_munmap_req un = { .handle = resp.handle };
		(void)rpc_call(CINDER_OP_LX_MUNMAP, 0, &un, sizeof(un), NULL, 0, NULL, NULL);
		return r ? r : chdr.status;
	}

	*addr = mapped;
	*handle = resp.handle;
	return 0;
}

static int cinder_munmap(void *ctx, uint64_t handle, void *addr, uint64_t length)
{
	(void)ctx;
	pthread_mutex_lock(&g_bar_lock);
	for (unsigned int i = 0; i < CINDER_MAX_BAR_MAPS; i++) {
		if (g_bar_maps[i].in_use && g_bar_maps[i].handle == handle) {
			g_bar_maps[i].in_use = false;
			break;
		}
	}
	pthread_mutex_unlock(&g_bar_lock);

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
