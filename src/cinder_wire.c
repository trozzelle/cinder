/*
 * Cinder Stage 1b: cinder_wire.c
 *
 * Plain-C11 implementation of the deepened Cinder Wire v2 module:
 *   - SOCK_STREAM + SCM_RIGHTS exact framing (header-attached fds, MSG_CTRUNC, FD_CLOEXEC)
 *   - Uniform Wire v2 Slab Bundle prefix encoding & opcode-agnostic client fd caching
 *   - Inline-16 auto-spilling contiguous extent coalescer
 *   - Scoped daemon peer loop with structural two-phase teardown
 *   - Multiplexed (background reader) & sync-only client RPC engine
 *   - Pre-validated MAP_SHARED | MAP_FIXED slab extent stitching with UNMAP / RESTORE_NONE rollback
 *   - Bidirectional Darwin <-> Linux asm-generic errno translation & INT32_MIN-safe formatting
 */

#include "cinder_wire.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <unistd.h>

#define CINDER_SCRATCH_RETAIN_MAX (256u * 1024u)
#define CINDER_DEFAULT_SOCK_BUF   (4u << 20)

/* ------------------------------------------------------------------------- */
/* Bidirectional Darwin <-> Linux asm-generic errno translation              */
/* ------------------------------------------------------------------------- */

struct errno_pair {
	int host_err;
	int lx_err;
};

static const struct errno_pair k_errno_map[] = {
	{ EPERM,        CINDER_LX_EPERM        },
	{ ENOENT,       CINDER_LX_ENOENT       },
	{ ESRCH,        CINDER_LX_ESRCH        },
	{ EINTR,        CINDER_LX_EINTR        },
	{ EIO,          CINDER_LX_EIO          },
	{ ENXIO,        CINDER_LX_ENXIO        },
	{ E2BIG,        CINDER_LX_E2BIG        },
	{ ENOEXEC,      CINDER_LX_ENOEXEC      },
	{ EBADF,        CINDER_LX_EBADF        },
	{ ECHILD,       CINDER_LX_ECHILD       },
	{ EAGAIN,       CINDER_LX_EAGAIN       },
	{ ENOMEM,       CINDER_LX_ENOMEM       },
	{ EACCES,       CINDER_LX_EACCES       },
	{ EFAULT,       CINDER_LX_EFAULT       },
	{ EBUSY,        CINDER_LX_EBUSY        },
	{ EEXIST,       CINDER_LX_EEXIST       },
	{ EXDEV,        CINDER_LX_EXDEV        },
	{ ENODEV,       CINDER_LX_ENODEV       },
	{ ENOTDIR,      CINDER_LX_ENOTDIR      },
	{ EISDIR,       CINDER_LX_EISDIR       },
	{ EINVAL,       CINDER_LX_EINVAL       },
	{ ENFILE,       CINDER_LX_ENFILE       },
	{ EMFILE,       CINDER_LX_EMFILE       },
	{ ENOTTY,       CINDER_LX_ENOTTY       },
	{ EFBIG,        CINDER_LX_EFBIG        },
	{ ENOSPC,       CINDER_LX_ENOSPC       },
	{ ESPIPE,       CINDER_LX_ESPIPE       },
	{ EROFS,        CINDER_LX_EROFS        },
	{ EMLINK,       CINDER_LX_EMLINK       },
	{ EPIPE,        CINDER_LX_EPIPE        },
	{ EDOM,         CINDER_LX_EDOM         },
	{ ERANGE,       CINDER_LX_ERANGE       },
	{ EDEADLK,      CINDER_LX_EDEADLK      },
	{ ENAMETOOLONG, CINDER_LX_ENAMETOOLONG },
	{ ENOSYS,       CINDER_LX_ENOSYS       },
#ifdef ETIME
	{ ETIME,        CINDER_LX_ETIME        },
#endif
	{ EPROTO,       CINDER_LX_EPROTO       },
	{ EOVERFLOW,    CINDER_LX_EOVERFLOW    },
	{ ENOTSOCK,     CINDER_LX_ENOTSOCK     },
	{ EMSGSIZE,     CINDER_LX_EMSGSIZE     },
	{ EOPNOTSUPP,   CINDER_LX_EOPNOTSUPP   },
#if defined(ENOTSUP) && (ENOTSUP != EOPNOTSUPP)
	{ ENOTSUP,      CINDER_LX_EOPNOTSUPP   },
#endif
	{ ECONNABORTED, CINDER_LX_ECONNABORTED },
	{ ECONNRESET,   CINDER_LX_ECONNRESET   },
	{ ENOBUFS,      CINDER_LX_ENOBUFS      },
	{ ESHUTDOWN,    CINDER_LX_ESHUTDOWN    },
	{ ETIMEDOUT,    CINDER_LX_ETIMEDOUT    },
	{ ECONNREFUSED, CINDER_LX_ECONNREFUSED },
	{ EALREADY,     CINDER_LX_EALREADY     },
	{ EINPROGRESS,  CINDER_LX_EINPROGRESS  },
	{ EDQUOT,       CINDER_LX_EDQUOT       },
	{ ECANCELED,    CINDER_LX_ECANCELED    },
};

int32_t cinder_wire_errno(int32_t err, enum cinder_errno_dir dir)
{
	if (err == 0)
		return 0;

	bool neg = (err < 0);
	uint32_t mag = neg ? ((uint32_t)(-(err + 1)) + 1u) : (uint32_t)err;
	int mapped = (dir == CINDER_ERRNO_HOST_TO_WIRE) ? CINDER_LX_EIO : EIO;

	for (size_t i = 0; i < sizeof(k_errno_map) / sizeof(k_errno_map[0]); i++) {
		if (dir == CINDER_ERRNO_HOST_TO_WIRE) {
			if ((uint32_t)k_errno_map[i].host_err == mag) {
				mapped = k_errno_map[i].lx_err;
				break;
			}
		} else {
			if ((uint32_t)k_errno_map[i].lx_err == mag) {
				mapped = k_errno_map[i].host_err;
				break;
			}
		}
	}

	return neg ? -(int32_t)mapped : (int32_t)mapped;
}

static int32_t wire_err_from_sys(int host_errno, bool has_timeout)
{
	if (host_errno == 0)
		return -CINDER_LX_EIO;
	if (has_timeout && (host_errno == EAGAIN || host_errno == EWOULDBLOCK))
		return -CINDER_LX_ETIMEDOUT;
	return cinder_wire_errno(-host_errno, CINDER_ERRNO_HOST_TO_WIRE);
}

const char *cinder_wire_strerror(int32_t wire_status, char *buf, size_t bufsz)
{
	if (!buf || bufsz == 0)
		return "unknown error";
	if (wire_status == 0) {
		snprintf(buf, bufsz, "ok");
		return buf;
	}
	if (wire_status > 0) {
		snprintf(buf, bufsz, "wire protocol error (%d)", (int)wire_status);
		return buf;
	}

	uint32_t lx_err = (uint32_t)(-(wire_status + 1)) + 1u;
	const char *msg = NULL;
	switch (lx_err) {
	case CINDER_LX_EPERM:        msg = "Operation not permitted"; break;
	case CINDER_LX_ENOENT:       msg = "No such file or directory"; break;
	case CINDER_LX_ESRCH:        msg = "No such process"; break;
	case CINDER_LX_EINTR:        msg = "Interrupted system call"; break;
	case CINDER_LX_EIO:          msg = "Input/output error"; break;
	case CINDER_LX_ENXIO:        msg = "No such device or address"; break;
	case CINDER_LX_E2BIG:        msg = "Argument list too long"; break;
	case CINDER_LX_ENOEXEC:      msg = "Exec format error"; break;
	case CINDER_LX_EBADF:        msg = "Bad file descriptor"; break;
	case CINDER_LX_ECHILD:       msg = "No child processes"; break;
	case CINDER_LX_EAGAIN:       msg = "Resource temporarily unavailable"; break;
	case CINDER_LX_ENOMEM:       msg = "Cannot allocate memory"; break;
	case CINDER_LX_EACCES:       msg = "Permission denied"; break;
	case CINDER_LX_EFAULT:       msg = "Bad address"; break;
	case CINDER_LX_EBUSY:        msg = "Device or resource busy"; break;
	case CINDER_LX_EEXIST:       msg = "File exists"; break;
	case CINDER_LX_EXDEV:        msg = "Invalid cross-device link"; break;
	case CINDER_LX_ENODEV:       msg = "No such device"; break;
	case CINDER_LX_ENOTDIR:      msg = "Not a directory"; break;
	case CINDER_LX_EISDIR:       msg = "Is a directory"; break;
	case CINDER_LX_EINVAL:       msg = "Invalid argument"; break;
	case CINDER_LX_ENFILE:       msg = "Too many open files in system"; break;
	case CINDER_LX_EMFILE:       msg = "Too many open files"; break;
	case CINDER_LX_ENOTTY:       msg = "Inappropriate ioctl for device"; break;
	case CINDER_LX_EFBIG:        msg = "File too large"; break;
	case CINDER_LX_ENOSPC:       msg = "No space left on device"; break;
	case CINDER_LX_ESPIPE:       msg = "Illegal seek"; break;
	case CINDER_LX_EROFS:        msg = "Read-only file system"; break;
	case CINDER_LX_EMLINK:       msg = "Too many links"; break;
	case CINDER_LX_EPIPE:        msg = "Broken pipe"; break;
	case CINDER_LX_EDOM:         msg = "Numerical argument out of domain"; break;
	case CINDER_LX_ERANGE:       msg = "Numerical result out of range"; break;
	case CINDER_LX_EDEADLK:      msg = "Resource deadlock avoided"; break;
	case CINDER_LX_ENAMETOOLONG: msg = "File name too long"; break;
	case CINDER_LX_ENOSYS:       msg = "Function not implemented"; break;
	case CINDER_LX_ETIME:        msg = "Timer expired"; break;
	case CINDER_LX_EPROTO:       msg = "Protocol error"; break;
	case CINDER_LX_EOVERFLOW:    msg = "Value too large for defined data type"; break;
	case CINDER_LX_ENOTSOCK:     msg = "Socket operation on non-socket"; break;
	case CINDER_LX_EMSGSIZE:     msg = "Message too long"; break;
	case CINDER_LX_EOPNOTSUPP:   msg = "Operation not supported"; break;
	case CINDER_LX_ECONNABORTED: msg = "Software caused connection abort"; break;
	case CINDER_LX_ECONNRESET:   msg = "Connection reset by peer"; break;
	case CINDER_LX_ENOBUFS:      msg = "No buffer space available"; break;
	case CINDER_LX_ESHUTDOWN:    msg = "Cannot send after transport endpoint shutdown"; break;
	case CINDER_LX_ETIMEDOUT:    msg = "Connection timed out"; break;
	case CINDER_LX_ECONNREFUSED: msg = "Connection refused"; break;
	case CINDER_LX_EALREADY:     msg = "Operation already in progress"; break;
	case CINDER_LX_EINPROGRESS:  msg = "Operation now in progress"; break;
	case CINDER_LX_EDQUOT:       msg = "Disk quota exceeded"; break;
	case CINDER_LX_ECANCELED:    msg = "Operation canceled"; break;
	default: break;
	}
	if (msg)
		snprintf(buf, bufsz, "%s", msg);
	else
		snprintf(buf, bufsz, "daemon error %d", (int)wire_status);
	return buf;
}

/* ------------------------------------------------------------------------- */
/* Inline-16 auto-spilling contiguous extent coalescer                       */
/* ------------------------------------------------------------------------- */

void cinder_extents_init(struct cinder_extents *ext, const struct cinder_slab_ops *slab_ops)
{
	if (!ext)
		return;
	ext->items     = ext->inline_buf_;
	ext->count     = 0;
	ext->slab_mask = 0;
	ext->err       = 0;
	ext->cap_      = CINDER_EXTENTS_INLINE_CAP;
	ext->slab_ops_ = slab_ops;
}

int32_t cinder_extents_add(struct cinder_extents *ext, uint32_t backing, uint32_t bar,
			   uint64_t addr_or_off, uint64_t bytes)
{
	if (!ext)
		return -CINDER_LX_EINVAL;
	if (ext->err != 0)
		return ext->err;
	if (bytes == 0)
		return 0;

	struct cinder_mmap_extent cur = {0};
	cur.backing = backing;
	cur.bytes   = bytes;

	if (backing == CINDER_RANGE_CPU) {
		if (!ext->slab_ops_ || !ext->slab_ops_->va_to_slab) {
			ext->err = -CINDER_LX_EFAULT;
			return ext->err;
		}
		uint32_t slab_id = 0;
		uint64_t slab_off = 0, slab_rem = 0;
		if (ext->slab_ops_->va_to_slab(ext->slab_ops_->ctx,
					       (const void *)(uintptr_t)addr_or_off,
					       &slab_id, &slab_off, &slab_rem) != 0 ||
		    bytes > slab_rem || slab_id >= CINDER_MAX_WIRE_SLABS) {
			ext->err = -CINDER_LX_EFAULT;
			return ext->err;
		}
		cur.slab_or_bar = slab_id;
		cur.offset      = slab_off;
		ext->slab_mask |= (1u << slab_id);
	} else if (backing == CINDER_RANGE_BAR) {
		cur.slab_or_bar = bar;
		cur.offset      = addr_or_off;
	} else {
		ext->err = -CINDER_LX_EINVAL;
		return ext->err;
	}

	/* Coalesce before checking capacity to avoid false -E2BIG on final contiguous run */
	if (ext->count > 0) {
		struct cinder_mmap_extent *prev = &ext->items[ext->count - 1];
		if (prev->backing == cur.backing &&
		    prev->slab_or_bar == cur.slab_or_bar &&
		    prev->offset <= UINT64_MAX - prev->bytes &&
		    prev->offset + prev->bytes == cur.offset &&
		    prev->bytes <= UINT64_MAX - cur.bytes) {
			prev->bytes += cur.bytes;
			return 0;
		}
	}

	if (ext->count >= CINDER_MAX_MMAP_EXTENTS) {
		ext->err = -CINDER_LX_E2BIG;
		return ext->err;
	}

	if (ext->count == ext->cap_) {
		uint32_t new_cap = ext->cap_ * 2u;
		if (new_cap < ext->cap_ || new_cap > CINDER_MAX_MMAP_EXTENTS)
			new_cap = CINDER_MAX_MMAP_EXTENTS;

		struct cinder_mmap_extent *next_items = NULL;
		if (ext->items == ext->inline_buf_) {
			next_items = (struct cinder_mmap_extent *)malloc(
				(size_t)new_cap * sizeof(*next_items));
			if (next_items) {
				memcpy(next_items, ext->inline_buf_,
				       (size_t)ext->count * sizeof(*next_items));
			}
		} else {
			next_items = (struct cinder_mmap_extent *)realloc(
				ext->items, (size_t)new_cap * sizeof(*next_items));
		}
		if (!next_items) {
			ext->err = -CINDER_LX_ENOMEM;
			return ext->err;
		}
		ext->items = next_items;
		ext->cap_  = new_cap;
	}

	ext->items[ext->count++] = cur;
	return 0;
}

void cinder_extents_destroy(struct cinder_extents *ext)
{
	if (!ext)
		return;
	if (ext->items && ext->items != ext->inline_buf_)
		free(ext->items);
	ext->items = ext->inline_buf_;
	ext->count = 0;
	ext->cap_  = CINDER_EXTENTS_INLINE_CAP;
}

/* ------------------------------------------------------------------------- */
/* Internal SOCK_STREAM + SCM_RIGHTS framing helpers                         */
/* ------------------------------------------------------------------------- */

static void configure_socket(int fd, uint32_t sock_buf_bytes, uint32_t timeout_ms)
{
	(void)fcntl(fd, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
	int one = 1;
	(void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
	if (sock_buf_bytes > 0) {
		int bs = (int)sock_buf_bytes;
		(void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bs, sizeof(bs));
		(void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bs, sizeof(bs));
	}
	if (timeout_ms > 0) {
		struct timeval tv;
		tv.tv_sec  = (time_t)(timeout_ms / 1000u);
		tv.tv_usec = (suseconds_t)((timeout_ms % 1000u) * 1000u);
		(void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
		(void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
	}
}

static int32_t send_all(int fd, const void *buf, size_t len, bool has_timeout)
{
	const uint8_t *p = (const uint8_t *)buf;
	while (len > 0) {
		ssize_t n = send(fd, p, len, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return wire_err_from_sys(errno, has_timeout);
		}
		if (n == 0)
			return -CINDER_LX_ECONNRESET;
		p   += (size_t)n;
		len -= (size_t)n;
	}
	return 0;
}

static int32_t send_iov_all(int fd, struct iovec *iov, int iovcnt, bool has_timeout)
{
	int idx = 0;
	while (idx < iovcnt) {
		if (iov[idx].iov_len == 0) {
			idx++;
			continue;
		}
		struct msghdr msg;
		memset(&msg, 0, sizeof(msg));
		msg.msg_iov    = &iov[idx];
		msg.msg_iovlen = iovcnt - idx;

		ssize_t n = sendmsg(fd, &msg, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return wire_err_from_sys(errno, has_timeout);
		}
		if (n == 0)
			return -CINDER_LX_ECONNRESET;

		size_t rem = (size_t)n;
		while (idx < iovcnt && rem > 0) {
			if (rem < iov[idx].iov_len) {
				iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
				iov[idx].iov_len -= rem;
				rem = 0;
			} else {
				rem -= iov[idx].iov_len;
				idx++;
			}
		}
	}
	return 0;
}

static int32_t send_hdr_with_fds(int fd, const struct cinder_msg_hdr *hdr,
				 const int *fds, unsigned int nfds, bool has_timeout)
{
	if (nfds == 0)
		return send_all(fd, hdr, sizeof(*hdr), has_timeout);
	if (nfds > CINDER_MAX_WIRE_SLABS)
		return -CINDER_LX_EINVAL;

	struct iovec iov = {
		.iov_base = (void *)hdr,
		.iov_len  = sizeof(*hdr),
	};
	uint8_t cbuf[CMSG_SPACE(sizeof(int) * CINDER_MAX_WIRE_SLABS)];
	memset(cbuf, 0, sizeof(cbuf));

	struct msghdr msg;
	memset(&msg, 0, sizeof(msg));
	msg.msg_iov        = &iov;
	msg.msg_iovlen     = 1;
	msg.msg_control    = cbuf;
	msg.msg_controllen = (socklen_t)CMSG_SPACE(sizeof(int) * nfds);

	struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
	cm->cmsg_level = SOL_SOCKET;
	cm->cmsg_type  = SCM_RIGHTS;
	cm->cmsg_len   = (socklen_t)CMSG_LEN(sizeof(int) * nfds);
	memcpy(CMSG_DATA(cm), fds, sizeof(int) * nfds);

	size_t sent = 0;
	while (sent < sizeof(*hdr)) {
		ssize_t n;
		if (sent == 0) {
			n = sendmsg(fd, &msg, 0);
		} else {
			n = send(fd, (const uint8_t *)hdr + sent, sizeof(*hdr) - sent, 0);
		}
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return wire_err_from_sys(errno, has_timeout);
		}
		if (n == 0)
			return -CINDER_LX_ECONNRESET;
		sent += (size_t)n;
	}
	return 0;
}

static int32_t recv_all(int fd, void *buf, size_t len, bool has_timeout)
{
	uint8_t *p = (uint8_t *)buf;
	while (len > 0) {
		ssize_t n = recv(fd, p, len, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return wire_err_from_sys(errno, has_timeout);
		}
		if (n == 0)
			return -CINDER_LX_ECONNRESET;
		p   += (size_t)n;
		len -= (size_t)n;
	}
	return 0;
}

static int32_t recv_discard(int fd, size_t len, bool has_timeout)
{
	uint8_t sink[4096];
	while (len > 0) {
		size_t chunk = (len < sizeof(sink)) ? len : sizeof(sink);
		int32_t rc = recv_all(fd, sink, chunk, has_timeout);
		if (rc != 0)
			return rc;
		len -= chunk;
	}
	return 0;
}

static void close_fd_array(int *fds, unsigned int nfds)
{
	for (unsigned int i = 0; i < nfds; i++) {
		if (fds[i] >= 0) {
			close(fds[i]);
			fds[i] = -1;
		}
	}
}

static int32_t recv_hdr_with_fds(int fd, struct cinder_msg_hdr *hdr,
				 int *fds, unsigned int max_fds,
				 unsigned int *nfds_out, bool has_timeout)
{
	uint8_t *dst = (uint8_t *)hdr;
	size_t got = 0;
	unsigned int fcount = 0;
	bool proto_err = false;

	while (got < sizeof(*hdr)) {
		struct iovec iov = {
			.iov_base = dst + got,
			.iov_len  = sizeof(*hdr) - got,
		};
		uint8_t cbuf[CMSG_SPACE(sizeof(int) * CINDER_MAX_WIRE_SLABS)];
		struct msghdr msg;
		memset(&msg, 0, sizeof(msg));
		msg.msg_iov        = &iov;
		msg.msg_iovlen     = 1;
		msg.msg_control    = cbuf;
		msg.msg_controllen = sizeof(cbuf);

		ssize_t n = recvmsg(fd, &msg, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			int err = errno;
			close_fd_array(fds, fcount);
			return wire_err_from_sys(err, has_timeout);
		}
		if (n == 0) {
			close_fd_array(fds, fcount);
			return -CINDER_LX_ECONNRESET;
		}
		got += (size_t)n;

		if (msg.msg_flags & MSG_CTRUNC)
			proto_err = true;

		for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
			if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
				if (cm->cmsg_len < CMSG_LEN(0)) {
					proto_err = true;
					continue;
				}
				size_t bytes = (size_t)(cm->cmsg_len - CMSG_LEN(0));
				size_t count = bytes / sizeof(int);
				const int *in_fds = (const int *)CMSG_DATA(cm);
				for (size_t i = 0; i < count; i++) {
					if (fds && fcount < max_fds && !proto_err) {
						(void)fcntl(in_fds[i], F_SETFD, FD_CLOEXEC);
						fds[fcount++] = in_fds[i];
					} else {
						close(in_fds[i]);
						proto_err = true;
					}
				}
			}
		}
	}

	if (proto_err) {
		close_fd_array(fds, fcount);
		return -CINDER_LX_EPROTO;
	}
	if (nfds_out)
		*nfds_out = fcount;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Daemon Peer Seam                                                          */
/* ------------------------------------------------------------------------- */

struct cinder_peer {
	int                           fd;
	const struct cinder_slab_ops *slab_ops;
	pthread_mutex_t               write_lock;
	uint32_t                      sent_slabs_mask;
	atomic_bool                   closed;
};

int32_t cinder_peer_serve(int fd,
			  const struct cinder_slab_ops *slab_ops,
			  const struct cinder_peer_callbacks *cb,
			  void *user_ctx)
{
	if (fd < 0 || !cb || !cb->on_request) {
		if (fd >= 0)
			close(fd);
		return -CINDER_LX_EINVAL;
	}

	configure_socket(fd, CINDER_DEFAULT_SOCK_BUF, 0);

	struct cinder_peer peer;
	memset(&peer, 0, sizeof(peer));
	peer.fd       = fd;
	peer.slab_ops = slab_ops;
	pthread_mutex_init(&peer.write_lock, NULL);
	atomic_store(&peer.closed, false);

	if (cb->on_open)
		cb->on_open(&peer, user_ctx);

	uint8_t *scratch = NULL;
	size_t scratch_cap = 0;
	int32_t exit_reason = 0;

	for (;;) {
		struct cinder_msg_hdr hdr;
		int stray_fds[CINDER_MAX_WIRE_SLABS];
		unsigned int nstray = 0;
		int32_t rc = recv_hdr_with_fds(peer.fd, &hdr, stray_fds,
					       CINDER_MAX_WIRE_SLABS, &nstray, false);
		if (rc != 0) {
			exit_reason = rc;
			break;
		}
		if (nstray > 0) {
			close_fd_array(stray_fds, nstray);
			exit_reason = -CINDER_LX_EPROTO;
			break;
		}
		if (hdr.magic != CINDER_WIRE_MAGIC ||
		    hdr.version != CINDER_WIRE_VERSION ||
		    hdr.payload_len > CINDER_MAX_PAYLOAD_BYTES) {
			exit_reason = -CINDER_LX_EPROTO;
			break;
		}

		const uint8_t *payload = NULL;
		if (hdr.payload_len > 0) {
			if (hdr.payload_len > scratch_cap) {
				uint8_t *next = (uint8_t *)realloc(scratch, hdr.payload_len);
				if (!next) {
					exit_reason = -CINDER_LX_ENOMEM;
					break;
				}
				scratch = next;
				scratch_cap = hdr.payload_len;
			}
			rc = recv_all(peer.fd, scratch, hdr.payload_len, false);
			if (rc != 0) {
				exit_reason = rc;
				break;
			}
			payload = scratch;
		}

		cb->on_request(&peer, &hdr, payload, user_ctx);

		if (scratch_cap > CINDER_SCRATCH_RETAIN_MAX) {
			free(scratch);
			scratch = NULL;
			scratch_cap = 0;
		}
	}

	/* Phase 1: mark closed and wake any blocked I/O before joining async workers */
	atomic_store_explicit(&peer.closed, true, memory_order_release);
	(void)shutdown(peer.fd, SHUT_RDWR);

	if (cb->on_disconnect)
		cb->on_disconnect(&peer, exit_reason, user_ctx);

	/* Phase 2: all async workers have joined; safe to close fd and destroy mutex */
	pthread_mutex_lock(&peer.write_lock);
	if (peer.fd >= 0) {
		close(peer.fd);
		peer.fd = -1;
	}
	pthread_mutex_unlock(&peer.write_lock);

	pthread_mutex_destroy(&peer.write_lock);
	free(scratch);

	return (exit_reason == -CINDER_LX_ECONNRESET) ? 0 : exit_reason;
}

int32_t cinder_peer_reply(struct cinder_peer *peer, const struct cinder_reply_spec *spec)
{
	if (!peer || !spec)
		return -CINDER_LX_EINVAL;
	if ((spec->part0_len > 0 && !spec->part0) ||
	    (spec->part1_len > 0 && !spec->part1))
		return -CINDER_LX_EINVAL;

	pthread_mutex_lock(&peer->write_lock);
	if (atomic_load_explicit(&peer->closed, memory_order_acquire) || peer->fd < 0) {
		pthread_mutex_unlock(&peer->write_lock);
		return -CINDER_LX_ECONNRESET;
	}

	uint32_t new_mask = (spec->status == 0) ? (spec->slab_mask & ~peer->sent_slabs_mask) : 0u;
	struct cinder_slab_desc slab_descs[CINDER_MAX_WIRE_SLABS];
	int slab_fds[CINDER_MAX_WIRE_SLABS];
	unsigned int nslabs = 0;

	if (new_mask != 0) {
		if (!peer->slab_ops || !peer->slab_ops->slab_fd) {
			pthread_mutex_unlock(&peer->write_lock);
			return -CINDER_LX_EFAULT;
		}
		for (uint32_t s = 0; s < CINDER_MAX_WIRE_SLABS; s++) {
			if (!(new_mask & (1u << s)))
				continue;
			size_t ssz = 0;
			int sfd = peer->slab_ops->slab_fd(peer->slab_ops->ctx, s, &ssz);
			if (sfd < 0 || ssz == 0) {
				pthread_mutex_unlock(&peer->write_lock);
				return -CINDER_LX_EFAULT;
			}
			slab_descs[nslabs].slab_id   = s;
			slab_descs[nslabs].reserved  = 0;
			slab_descs[nslabs].slab_size = (uint64_t)ssz;
			slab_fds[nslabs]             = sfd;
			nslabs++;
		}
	}

	struct cinder_slab_bundle_hdr bundle_hdr = {
		.nslab_fds = nslabs,
		.reserved  = 0,
	};
	uint64_t bundle_bytes = (nslabs > 0)
		? (sizeof(bundle_hdr) + (uint64_t)nslabs * sizeof(struct cinder_slab_desc))
		: 0u;
	uint64_t total_payload = bundle_bytes + (uint64_t)spec->part0_len + (uint64_t)spec->part1_len;
	if (total_payload > CINDER_MAX_PAYLOAD_BYTES) {
		pthread_mutex_unlock(&peer->write_lock);
		return -CINDER_LX_E2BIG;
	}

	struct cinder_msg_hdr hdr = {
		.magic       = CINDER_WIRE_MAGIC,
		.version     = CINDER_WIRE_VERSION,
		.op          = spec->op,
		.flags       = (spec->flags & ~CINDER_FLAG_HAS_SLAB_FDS) |
			       (nslabs > 0 ? CINDER_FLAG_HAS_SLAB_FDS : 0u),
		.req_id      = spec->req_id,
		.payload_len = (uint32_t)total_payload,
		.status      = spec->status,
	};

	int32_t rc = send_hdr_with_fds(peer->fd, &hdr, slab_fds, nslabs, false);
	if (rc == 0 && total_payload > 0) {
		struct iovec iov[4];
		int iovcnt = 0;
		if (nslabs > 0) {
			iov[iovcnt].iov_base = &bundle_hdr;
			iov[iovcnt].iov_len  = sizeof(bundle_hdr);
			iovcnt++;
			iov[iovcnt].iov_base = slab_descs;
			iov[iovcnt].iov_len  = (size_t)nslabs * sizeof(struct cinder_slab_desc);
			iovcnt++;
		}
		if (spec->part0_len > 0) {
			iov[iovcnt].iov_base = (void *)spec->part0;
			iov[iovcnt].iov_len  = spec->part0_len;
			iovcnt++;
		}
		if (spec->part1_len > 0) {
			iov[iovcnt].iov_base = (void *)spec->part1;
			iov[iovcnt].iov_len  = spec->part1_len;
			iovcnt++;
		}
		rc = send_iov_all(peer->fd, iov, iovcnt, false);
	}

	if (rc == 0) {
		peer->sent_slabs_mask |= new_mask;
	} else {
		/* Transport failed mid-frame; close stream so no corrupt trailing bytes follow */
		atomic_store_explicit(&peer->closed, true, memory_order_release);
		(void)shutdown(peer->fd, SHUT_RDWR);
	}

	pthread_mutex_unlock(&peer->write_lock);
	return rc;
}

void cinder_peer_shutdown(struct cinder_peer *peer)
{
	if (!peer)
		return;
	atomic_store_explicit(&peer->closed, true, memory_order_release);
	int fd = peer->fd;
	if (fd >= 0)
		(void)shutdown(fd, SHUT_RDWR);
}

/* ------------------------------------------------------------------------- */
/* Client Seam (Multiplexed Reader Thread & Sync-Only Engine)                */
/* ------------------------------------------------------------------------- */

struct pending_req {
	struct pending_req      *next;
	uint32_t                 req_id;
	pthread_cond_t           cv;
	bool                     in_list;
	bool                     done;
	int32_t                  err;
	struct cinder_rpc_reply *rep;
};

struct cinder_client {
	int                 sock;
	bool                sync_only;
	bool                has_timeout;
	bool                reader_started;
	pthread_t           reader_thread;
	pthread_mutex_t     lock;
	pthread_mutex_t     send_lock;
	pthread_mutex_t     slab_lock;
	atomic_bool         gone;
	uint32_t            next_req_id;
	struct pending_req *pending;
	int                 slab_fds[CINDER_MAX_WIRE_SLABS];
	uint64_t            slab_sizes[CINDER_MAX_WIRE_SLABS];
};

static bool is_recoverable_payload_err(int32_t rc)
{
	return rc == -CINDER_LX_ENOSPC || rc == -CINDER_LX_ENOMEM || rc == -CINDER_LX_EINVAL;
}

static int32_t read_and_install_slabs(struct cinder_client *cli, int fd,
				      const struct cinder_msg_hdr *hdr,
				      int *rfds, unsigned int nrfds,
				      uint32_t *op_len_out, bool has_timeout)
{
	if (!(hdr->flags & CINDER_FLAG_HAS_SLAB_FDS)) {
		if (nrfds > 0) {
			close_fd_array(rfds, nrfds);
			return -CINDER_LX_EPROTO;
		}
		*op_len_out = hdr->payload_len;
		return 0;
	}

	if (nrfds == 0 || nrfds > CINDER_MAX_WIRE_SLABS ||
	    hdr->payload_len < sizeof(struct cinder_slab_bundle_hdr)) {
		close_fd_array(rfds, nrfds);
		return -CINDER_LX_EPROTO;
	}

	struct cinder_slab_bundle_hdr bh;
	int32_t rc = recv_all(fd, &bh, sizeof(bh), has_timeout);
	if (rc != 0) {
		close_fd_array(rfds, nrfds);
		return rc;
	}

	uint64_t desc_bytes = (uint64_t)bh.nslab_fds * sizeof(struct cinder_slab_desc);
	uint64_t bundle_bytes = sizeof(bh) + desc_bytes;
	if (bh.nslab_fds != nrfds || bh.reserved != 0 || bundle_bytes > hdr->payload_len) {
		close_fd_array(rfds, nrfds);
		return -CINDER_LX_EPROTO;
	}

	struct cinder_slab_desc descs[CINDER_MAX_WIRE_SLABS];
	rc = recv_all(fd, descs, (size_t)desc_bytes, has_timeout);
	if (rc != 0) {
		close_fd_array(rfds, nrfds);
		return rc;
	}

	for (unsigned int i = 0; i < nrfds; i++) {
		if (descs[i].slab_id >= CINDER_MAX_WIRE_SLABS || descs[i].slab_size == 0) {
			close_fd_array(rfds, nrfds);
			return -CINDER_LX_EPROTO;
		}
	}

	pthread_mutex_lock(&cli->slab_lock);
	for (unsigned int i = 0; i < nrfds; i++) {
		uint32_t sid = descs[i].slab_id;
		if (cli->slab_fds[sid] >= 0)
			close(cli->slab_fds[sid]);
		cli->slab_fds[sid]   = rfds[i];
		cli->slab_sizes[sid] = descs[i].slab_size;
		rfds[i] = -1;
	}
	pthread_mutex_unlock(&cli->slab_lock);

	*op_len_out = hdr->payload_len - (uint32_t)bundle_bytes;
	return 0;
}

static int32_t read_op_payload(int fd, uint32_t op_len,
			       struct cinder_rpc_reply *rep, bool has_timeout)
{
	if (!rep)
		return (op_len > 0) ? recv_discard(fd, op_len, has_timeout) : 0;

	rep->payload_len = op_len;

	if (rep->part0_cap > 0) {
		if (!rep->part0 || (rep->part1_cap > 0 && !rep->part1)) {
			int32_t drc = (op_len > 0) ? recv_discard(fd, op_len, has_timeout) : 0;
			return drc ? drc : -CINDER_LX_EINVAL;
		}
		uint32_t n0 = (op_len < rep->part0_cap) ? op_len : rep->part0_cap;
		if (n0 > 0) {
			int32_t rc = recv_all(fd, rep->part0, n0, has_timeout);
			if (rc != 0)
				return rc;
		}
		uint32_t rem = op_len - n0;
		uint32_t n1 = (rem < rep->part1_cap) ? rem : rep->part1_cap;
		if (n1 > 0) {
			int32_t rc = recv_all(fd, rep->part1, n1, has_timeout);
			if (rc != 0)
				return rc;
		}
		rem -= n1;
		if (rem > 0) {
			int32_t drc = recv_discard(fd, rem, has_timeout);
			return drc ? drc : -CINDER_LX_ENOSPC;
		}
		return 0;
	}

	/* Heap-allocated reply mode (part0_cap == 0) */
	rep->part0 = NULL;
	if (op_len == 0)
		return 0;

	uint8_t *buf = (uint8_t *)malloc(op_len);
	if (!buf) {
		int32_t drc = recv_discard(fd, op_len, has_timeout);
		return drc ? drc : -CINDER_LX_ENOMEM;
	}
	int32_t rc = recv_all(fd, buf, op_len, has_timeout);
	if (rc != 0) {
		free(buf);
		return rc;
	}
	rep->part0 = buf;
	return 0;
}

static void *client_reader_main(void *arg)
{
	struct cinder_client *cli = (struct cinder_client *)arg;
	int fd = cli->sock;

	for (;;) {
		struct cinder_msg_hdr hdr;
		int rfds[CINDER_MAX_WIRE_SLABS];
		unsigned int nrfds = 0;

		int32_t rc = recv_hdr_with_fds(fd, &hdr, rfds, CINDER_MAX_WIRE_SLABS,
					       &nrfds, false);
		if (rc != 0)
			break;
		if (hdr.magic != CINDER_WIRE_MAGIC ||
		    hdr.version != CINDER_WIRE_VERSION ||
		    hdr.payload_len > CINDER_MAX_PAYLOAD_BYTES) {
			close_fd_array(rfds, nrfds);
			break;
		}

		/*
		 * Always install Wire v2 Slab Bundle BEFORE req_id demux so
		 * cached slab fds stay synchronized with cinderd's sent_slabs_mask
		 * and are visible before the waiter wakes up.
		 */
		uint32_t op_len = 0;
		rc = read_and_install_slabs(cli, fd, &hdr, rfds, nrfds, &op_len, false);
		if (rc != 0)
			break;

		/* Claim matching pending waiter while keeping its stack buffers alive */
		struct pending_req *match = NULL;
		pthread_mutex_lock(&cli->lock);
		for (struct pending_req **link = &cli->pending; *link; link = &(*link)->next) {
			if ((*link)->req_id == hdr.req_id) {
				match = *link;
				*link = match->next;
				match->in_list = false;
				break;
			}
		}
		pthread_mutex_unlock(&cli->lock);

		struct cinder_rpc_reply *rep = match ? match->rep : NULL;
		if (rep) {
			rep->status = hdr.status;
			rep->flags  = hdr.flags;
		}

		int32_t prc = read_op_payload(fd, op_len, rep, false);
		bool fatal = (prc != 0 && !is_recoverable_payload_err(prc));

		if (match) {
			pthread_mutex_lock(&cli->lock);
			match->err  = fatal ? -CINDER_LX_ENODEV : prc;
			match->done = true;
			pthread_cond_signal(&match->cv);
			pthread_mutex_unlock(&cli->lock);
		}
		if (fatal)
			break;
	}

	atomic_store_explicit(&cli->gone, true, memory_order_release);
	pthread_mutex_lock(&cli->lock);
	while (cli->pending) {
		struct pending_req *p = cli->pending;
		cli->pending = p->next;
		p->in_list = false;
		p->err     = -CINDER_LX_ENODEV;
		p->done    = true;
		pthread_cond_signal(&p->cv);
	}
	pthread_mutex_unlock(&cli->lock);
	return NULL;
}

int32_t cinder_client_open(const struct cinder_client_opts *opts, struct cinder_client **out)
{
	if (!out)
		return -CINDER_LX_EINVAL;
	*out = NULL;

	struct cinder_client_opts def = {0};
	if (!opts)
		opts = &def;

	bool sync_only = (opts->flags & CINDER_CLIENT_SYNC_ONLY) != 0;
	bool adopt_fd  = (opts->flags & CINDER_CLIENT_ADOPT_FD) != 0;
	int fd = -1;

	if (adopt_fd) {
		if (opts->adopted_fd < 0)
			return -CINDER_LX_EBADF;
		fd = opts->adopted_fd;
	} else {
		const char *path = opts->sock_path;
		if (!path || !path[0])
			path = getenv("CINDER_SOCKET");
		if (!path || !path[0])
			path = CINDER_DEFAULT_SOCK_PATH;

		struct sockaddr_un addr;
		memset(&addr, 0, sizeof(addr));
		addr.sun_family = AF_UNIX;
		if (strlen(path) >= sizeof(addr.sun_path))
			return -CINDER_LX_ENAMETOOLONG;
		strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);

		fd = socket(AF_UNIX, SOCK_STREAM, 0);
		if (fd < 0)
			return wire_err_from_sys(errno, false);
		if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
			int err = errno;
			close(fd);
			return wire_err_from_sys(err, false);
		}
	}

	uint32_t buf_bytes = opts->sock_buf_bytes;
	if (buf_bytes == 0 && !sync_only)
		buf_bytes = CINDER_DEFAULT_SOCK_BUF;
	configure_socket(fd, buf_bytes, opts->timeout_ms);

	struct cinder_client *cli = (struct cinder_client *)calloc(1, sizeof(*cli));
	if (!cli) {
		if (!adopt_fd)
			close(fd);
		return -CINDER_LX_ENOMEM;
	}

	cli->sock        = fd;
	cli->sync_only   = sync_only;
	cli->has_timeout = (opts->timeout_ms > 0);
	cli->next_req_id = 1;
	atomic_store(&cli->gone, false);
	pthread_mutex_init(&cli->lock, NULL);
	pthread_mutex_init(&cli->send_lock, NULL);
	pthread_mutex_init(&cli->slab_lock, NULL);
	for (unsigned int i = 0; i < CINDER_MAX_WIRE_SLABS; i++) {
		cli->slab_fds[i]   = -1;
		cli->slab_sizes[i] = 0;
	}

	if (!sync_only) {
		if (pthread_create(&cli->reader_thread, NULL, client_reader_main, cli) != 0) {
			pthread_mutex_destroy(&cli->slab_lock);
			pthread_mutex_destroy(&cli->send_lock);
			pthread_mutex_destroy(&cli->lock);
			if (!adopt_fd)
				close(fd);
			free(cli);
			return -CINDER_LX_ENOMEM;
		}
		cli->reader_started = true;
	}

	*out = cli;
	return 0;
}

static int32_t send_request_frame(int fd, const struct cinder_msg_hdr *hdr,
				  const struct cinder_rpc_req *req, bool has_timeout)
{
	struct iovec iov[3];
	int iovcnt = 0;
	iov[iovcnt].iov_base = (void *)hdr;
	iov[iovcnt].iov_len  = sizeof(*hdr);
	iovcnt++;
	if (req->part0_len > 0) {
		iov[iovcnt].iov_base = (void *)req->part0;
		iov[iovcnt].iov_len  = req->part0_len;
		iovcnt++;
	}
	if (req->part1_len > 0) {
		iov[iovcnt].iov_base = (void *)req->part1;
		iov[iovcnt].iov_len  = req->part1_len;
		iovcnt++;
	}
	return send_iov_all(fd, iov, iovcnt, has_timeout);
}

int32_t cinder_client_call_ex(struct cinder_client *cli,
			      const struct cinder_rpc_req *req,
			      struct cinder_rpc_reply *rep)
{
	if (!cli || !req)
		return -CINDER_LX_EINVAL;
	if ((req->part0_len > 0 && !req->part0) ||
	    (req->part1_len > 0 && !req->part1))
		return -CINDER_LX_EINVAL;
	uint64_t total_req = (uint64_t)req->part0_len + (uint64_t)req->part1_len;
	if (total_req > CINDER_MAX_PAYLOAD_BYTES)
		return -CINDER_LX_E2BIG;

	bool noreply = (req->flags & CINDER_FLAG_NOREPLY) != 0;
	if (!noreply && !rep)
		return -CINDER_LX_EINVAL;
	if (!noreply) {
		rep->status      = 0;
		rep->flags       = 0;
		rep->payload_len = 0;
		if (rep->part0_cap == 0)
			rep->part0 = NULL;
	}

	if (cli->sync_only) {
		pthread_mutex_lock(&cli->send_lock);
		if (atomic_load_explicit(&cli->gone, memory_order_acquire) || cli->sock < 0) {
			pthread_mutex_unlock(&cli->send_lock);
			return -CINDER_LX_ENODEV;
		}

		uint32_t id = 0;
		if (!noreply) {
			id = cli->next_req_id++;
			if (cli->next_req_id == 0)
				cli->next_req_id = 1;
		}
		struct cinder_msg_hdr hdr = {
			.magic       = CINDER_WIRE_MAGIC,
			.version     = CINDER_WIRE_VERSION,
			.op          = req->op,
			.flags       = req->flags,
			.req_id      = id,
			.payload_len = (uint32_t)total_req,
			.status      = 0,
		};

		int32_t rc = send_request_frame(cli->sock, &hdr, req, cli->has_timeout);
		if (rc != 0) {
			atomic_store_explicit(&cli->gone, true, memory_order_release);
			pthread_mutex_unlock(&cli->send_lock);
			return rc;
		}
		if (noreply) {
			pthread_mutex_unlock(&cli->send_lock);
			return 0;
		}

		struct cinder_msg_hdr rhdr;
		int rfds[CINDER_MAX_WIRE_SLABS];
		unsigned int nrfds = 0;
		rc = recv_hdr_with_fds(cli->sock, &rhdr, rfds, CINDER_MAX_WIRE_SLABS,
				       &nrfds, cli->has_timeout);
		if (rc != 0) {
			atomic_store_explicit(&cli->gone, true, memory_order_release);
			pthread_mutex_unlock(&cli->send_lock);
			return rc;
		}
		if (rhdr.magic != CINDER_WIRE_MAGIC ||
		    rhdr.version != CINDER_WIRE_VERSION ||
		    rhdr.op != req->op ||
		    rhdr.req_id != id ||
		    rhdr.payload_len > CINDER_MAX_PAYLOAD_BYTES) {
			close_fd_array(rfds, nrfds);
			atomic_store_explicit(&cli->gone, true, memory_order_release);
			pthread_mutex_unlock(&cli->send_lock);
			return -CINDER_LX_EPROTO;
		}

		uint32_t op_len = 0;
		rc = read_and_install_slabs(cli, cli->sock, &rhdr, rfds, nrfds,
					    &op_len, cli->has_timeout);
		if (rc != 0) {
			atomic_store_explicit(&cli->gone, true, memory_order_release);
			pthread_mutex_unlock(&cli->send_lock);
			return rc;
		}

		rep->status = rhdr.status;
		rep->flags  = rhdr.flags;
		rc = read_op_payload(cli->sock, op_len, rep, cli->has_timeout);
		if (rc != 0 && !is_recoverable_payload_err(rc))
			atomic_store_explicit(&cli->gone, true, memory_order_release);
		pthread_mutex_unlock(&cli->send_lock);
		return rc;
	}

	/* Multiplexed async mode */
	if (noreply) {
		if (atomic_load_explicit(&cli->gone, memory_order_acquire) || cli->sock < 0)
			return -CINDER_LX_ENODEV;

		struct cinder_msg_hdr hdr = {
			.magic       = CINDER_WIRE_MAGIC,
			.version     = CINDER_WIRE_VERSION,
			.op          = req->op,
			.flags       = req->flags,
			.req_id      = 0,
			.payload_len = (uint32_t)total_req,
			.status      = 0,
		};

		pthread_mutex_lock(&cli->send_lock);
		int32_t sr = -CINDER_LX_ENODEV;
		if (!atomic_load_explicit(&cli->gone, memory_order_acquire) && cli->sock >= 0) {
			sr = send_request_frame(cli->sock, &hdr, req, cli->has_timeout);
			if (sr != 0) {
				atomic_store_explicit(&cli->gone, true, memory_order_release);
				(void)shutdown(cli->sock, SHUT_RDWR);
				sr = -CINDER_LX_ENODEV;
			}
		}
		pthread_mutex_unlock(&cli->send_lock);
		return sr;
	}

	struct pending_req pending;
	memset(&pending, 0, sizeof(pending));
	pthread_cond_init(&pending.cv, NULL);
	pending.rep = rep;

	pthread_mutex_lock(&cli->lock);
	if (atomic_load_explicit(&cli->gone, memory_order_acquire) || cli->sock < 0) {
		pthread_mutex_unlock(&cli->lock);
		pthread_cond_destroy(&pending.cv);
		return -CINDER_LX_ENODEV;
	}
	uint32_t id = cli->next_req_id++;
	if (cli->next_req_id == 0)
		cli->next_req_id = 1;
	pending.req_id  = id;
	pending.in_list = true;
	pending.next    = cli->pending;
	cli->pending    = &pending;
	pthread_mutex_unlock(&cli->lock);

	struct cinder_msg_hdr hdr = {
		.magic       = CINDER_WIRE_MAGIC,
		.version     = CINDER_WIRE_VERSION,
		.op          = req->op,
		.flags       = req->flags,
		.req_id      = id,
		.payload_len = (uint32_t)total_req,
		.status      = 0,
	};

	pthread_mutex_lock(&cli->send_lock);
	int32_t sr = send_request_frame(cli->sock, &hdr, req, cli->has_timeout);
	if (sr != 0) {
		atomic_store_explicit(&cli->gone, true, memory_order_release);
		(void)shutdown(cli->sock, SHUT_RDWR);
	}
	pthread_mutex_unlock(&cli->send_lock);

	if (sr != 0) {
		pthread_mutex_lock(&cli->lock);
		if (pending.in_list) {
			for (struct pending_req **link = &cli->pending; *link;
			     link = &(*link)->next) {
				if (*link == &pending) {
					*link = pending.next;
					break;
				}
			}
			pending.in_list = false;
			pthread_mutex_unlock(&cli->lock);
			pthread_cond_destroy(&pending.cv);
			return -CINDER_LX_ENODEV;
		}
		/* Reader thread already claimed pending; wait until it finishes touching rep */
		while (!pending.done)
			pthread_cond_wait(&pending.cv, &cli->lock);
		pthread_mutex_unlock(&cli->lock);
		pthread_cond_destroy(&pending.cv);
		return pending.err ? pending.err : -CINDER_LX_ENODEV;
	}

	pthread_mutex_lock(&cli->lock);
	while (!pending.done)
		pthread_cond_wait(&pending.cv, &cli->lock);
	pthread_mutex_unlock(&cli->lock);
	pthread_cond_destroy(&pending.cv);
	return pending.err;
}

int32_t cinder_client_call(struct cinder_client *cli, uint16_t op,
			   const void *req, uint32_t req_len,
			   void *resp, uint32_t resp_len)
{
	struct cinder_rpc_req rpc = {
		.op        = op,
		.flags     = 0,
		.part0     = req,
		.part0_len = req_len,
		.part1     = NULL,
		.part1_len = 0,
	};
	struct cinder_rpc_reply rep = {
		.part0     = (uint8_t *)resp,
		.part0_cap = resp_len,
	};

	int32_t rc = cinder_client_call_ex(cli, &rpc, &rep);
	if (resp_len == 0 && rep.part0)
		free(rep.part0);
	if (rc != 0)
		return rc;
	if (rep.status != 0)
		return rep.status;
	if (resp_len > 0 && rep.payload_len < resp_len)
		return -CINDER_LX_EPROTO;
	return 0;
}

int32_t cinder_rpc_once(const char *sock_path, uint32_t timeout_ms, uint16_t op,
			const void *req, uint32_t req_len,
			void *resp, uint32_t resp_len)
{
	struct cinder_client *cli = NULL;
	struct cinder_client_opts opts = {
		.sock_path  = sock_path,
		.flags      = CINDER_CLIENT_SYNC_ONLY,
		.timeout_ms = timeout_ms,
	};
	int32_t rc = cinder_client_open(&opts, &cli);
	if (rc != 0)
		return rc;

	rc = cinder_client_call(cli, op, req, req_len, resp, resp_len);
	cinder_client_close(cli);
	return rc;
}

int32_t cinder_client_map(struct cinder_client *cli,
			  const struct cinder_map_req *req,
			  void **va_out)
{
	if (!cli || !req || !va_out)
		return -CINDER_LX_EINVAL;
	if (req->length == 0 || req->nextents == 0 ||
	    req->nextents > CINDER_MAX_MMAP_EXTENTS || !req->extents)
		return -CINDER_LX_EINVAL;

	/* Snapshot slab fds & sizes once so pre-validation and mmap run lock-free */
	int fds[CINDER_MAX_WIRE_SLABS];
	uint64_t sizes[CINDER_MAX_WIRE_SLABS];
	pthread_mutex_lock(&cli->slab_lock);
	memcpy(fds, cli->slab_fds, sizeof(fds));
	memcpy(sizes, cli->slab_sizes, sizeof(sizes));
	pthread_mutex_unlock(&cli->slab_lock);

	uint64_t total = 0;
	for (uint32_t i = 0; i < req->nextents; i++) {
		const struct cinder_mmap_extent *e = &req->extents[i];
		if (e->backing != CINDER_RANGE_CPU || e->bytes == 0)
			return -CINDER_LX_EINVAL;
		if (e->slab_or_bar >= CINDER_MAX_WIRE_SLABS || fds[e->slab_or_bar] < 0)
			return -CINDER_LX_EBADF;
		uint64_t ssz = sizes[e->slab_or_bar];
		if (e->offset > ssz || e->bytes > ssz - e->offset)
			return -CINDER_LX_EINVAL;
		if (total > UINT64_MAX - e->bytes)
			return -CINDER_LX_EOVERFLOW;
		total += e->bytes;
	}
	if (total != req->length)
		return -CINDER_LX_EINVAL;

	/* Fast path: single unplaced extent directly maps the slab shm fd */
	if (!req->fixed_target && req->nextents == 1) {
		const struct cinder_mmap_extent *e = &req->extents[0];
		void *p = mmap(NULL, (size_t)req->length, req->prot, MAP_SHARED,
			       fds[e->slab_or_bar], (off_t)e->offset);
		if (p == MAP_FAILED)
			return wire_err_from_sys(errno, false);
		*va_out = p;
		return 0;
	}

	void *base = req->fixed_target;
	if (!base) {
		base = mmap(NULL, (size_t)req->length, PROT_NONE,
			    MAP_PRIVATE | MAP_ANON, -1, 0);
		if (base == MAP_FAILED)
			return wire_err_from_sys(errno, false);
	}

	uint64_t dst = 0;
	int32_t map_err = 0;
	for (uint32_t i = 0; i < req->nextents; i++) {
		const struct cinder_mmap_extent *e = &req->extents[i];
		void *target = (uint8_t *)base + dst;
		void *p = mmap(target, (size_t)e->bytes, req->prot,
			       MAP_SHARED | MAP_FIXED,
			       fds[e->slab_or_bar], (off_t)e->offset);
		if (p != target) {
			map_err = wire_err_from_sys(errno, false);
			break;
		}
		dst += e->bytes;
	}

	if (map_err != 0) {
		if (!req->fixed_target) {
			(void)munmap(base, (size_t)req->length);
		} else if (dst > 0) {
			if (req->flags & CINDER_MAP_ROLLBACK_RESTORE_NONE) {
				void *r = mmap(base, (size_t)dst, PROT_NONE,
					       MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
				if (r == MAP_FAILED)
					(void)munmap(base, (size_t)dst);
			} else {
				(void)munmap(base, (size_t)dst);
			}
		}
		return map_err;
	}

	*va_out = base;
	return 0;
}

bool cinder_client_is_gone(const struct cinder_client *cli)
{
	if (!cli)
		return true;
	return atomic_load_explicit(&cli->gone, memory_order_acquire);
}

void cinder_client_close(struct cinder_client *cli)
{
	if (!cli)
		return;

	atomic_store_explicit(&cli->gone, true, memory_order_release);
	if (cli->sock >= 0)
		(void)shutdown(cli->sock, SHUT_RDWR);

	if (cli->reader_started) {
		pthread_join(cli->reader_thread, NULL);
		cli->reader_started = false;
	}

	if (cli->sock >= 0) {
		close(cli->sock);
		cli->sock = -1;
	}

	for (unsigned int i = 0; i < CINDER_MAX_WIRE_SLABS; i++) {
		if (cli->slab_fds[i] >= 0) {
			close(cli->slab_fds[i]);
			cli->slab_fds[i] = -1;
		}
	}

	pthread_mutex_destroy(&cli->slab_lock);
	pthread_mutex_destroy(&cli->send_lock);
	pthread_mutex_destroy(&cli->lock);
	free(cli);
}
