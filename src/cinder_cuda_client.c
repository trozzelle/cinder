/*
 * Cinder: cinder_cuda_client.c
 *
 * Thin userspace CUDA runtime client (libcinder_cuda.dylib) speaking
 * Cinder Wire v2 CINDER_OP_CUDA_* opcodes (0x300..0x315) to cinderd.
 */

#include "cinder_wire.h"

#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>

#define CINDER_CUDA_EXPORT __attribute__((visibility("default")))

#define CINDER_CUDA_MAX_KERNEL_NAME_LEN 4096u
#define CINDER_CUDA_MAX_LAUNCH_PARAMS   (64u * 1024u)

/* ------------------------------------------------------------------------- */
/* Client-side handle wrappers & caches                                      */
/* ------------------------------------------------------------------------- */

struct cinder_cuda_module {
	uint64_t                   module_id;
	struct cinder_cuda_module *next;
};

struct cinder_cuda_kernel {
	uint64_t                      kernel_id;
	uint64_t                      module_id;
	uint32_t                      num_params;
	uint32_t                      params_len;
	struct cinder_cuda_param_desc params[CINDER_CUDA_MAX_KERNEL_PARAMS];
	struct cinder_cuda_kernel    *next;
};

enum captured_node_kind {
	NODE_LAUNCH      = 0,
	NODE_MEMCPY_DTOD = 1,
	NODE_MEMSET      = 2,
};

struct captured_node {
	enum captured_node_kind kind;
	union {
		struct {
			uint64_t kernel_id;
			uint32_t gx, gy, gz;
			uint32_t bx, by, bz;
			uint32_t dyn_smem;
			uint32_t params_len;
			uint8_t *params;
		} launch;
		struct {
			uint64_t dst;
			uint64_t src;
			uint64_t nbytes;
		} dtod;
		struct {
			uint64_t dst;
			uint64_t nbytes;
			uint32_t value;
		} memset_op;
	} u;
};

struct cinder_cuda_stream {
	uint64_t                   stream_id;
	bool                       capturing;
	bool                       capture_invalid;
	uint32_t                   capture_mode;
	struct captured_node      *nodes;
	size_t                     nnodes;
	size_t                     cap_nodes;
	struct cinder_cuda_stream *next;
};

struct cinder_cuda_event {
	uint64_t event_id;
	uint64_t last_stream_id;
};

struct cinder_cuda_graph {
	bool                  initialized;
	bool                  can_driver_capture;
	bool                  use_driver;
	uint32_t              capture_mode;
	uint64_t              daemon_graph_id;
	size_t                leading_count;
	struct captured_node *nodes;
	size_t                nnodes;
	size_t                refcount;
};

struct cinder_cuda_graph_exec {
	struct cinder_cuda_graph *graph;
};

static pthread_mutex_t             g_lock        = PTHREAD_MUTEX_INITIALIZER;
static struct cinder_client       *g_cli         = NULL;
static int                         g_adopted_fd  = -1;
static bool                        g_has_info    = false;
static struct cinder_cuda_info_resp g_info;
static size_t                      g_chunk_bytes = CINDER_CUDA_MAX_CHUNK_BYTES;
static struct cinder_cuda_module  *g_modules     = NULL;
static struct cinder_cuda_kernel  *g_kernels     = NULL;
static struct cinder_cuda_stream  *g_streams     = NULL;
/* ------------------------------------------------------------------------- */
/* Internal helpers                                                          */
/* ------------------------------------------------------------------------- */

static int ensure_connected(struct cinder_client **cli_out)
{
	pthread_mutex_lock(&g_lock);
	if (g_cli && cinder_client_is_gone(g_cli)) {
		pthread_mutex_unlock(&g_lock);
		return -CINDER_LX_ENODEV;
	}
	if (!g_cli) {
		struct cinder_client_opts opts;
		memset(&opts, 0, sizeof(opts));
		if (g_adopted_fd >= 0) {
			opts.flags      = CINDER_CLIENT_ADOPT_FD;
			opts.adopted_fd = g_adopted_fd;
			g_adopted_fd    = -1;
		}
		int32_t rc = cinder_client_open(&opts, &g_cli);
		if (rc != 0) {
			pthread_mutex_unlock(&g_lock);
			return rc;
		}
	}
	if (!g_has_info) {
		struct cinder_cuda_info_resp info;
		memset(&info, 0, sizeof(info));
		int32_t rc = cinder_client_call(g_cli, CINDER_OP_CUDA_INFO,
						NULL, 0, &info, sizeof(info));
		if (rc != 0) {
			pthread_mutex_unlock(&g_lock);
			return rc;
		}
		info.name[sizeof(info.name) - 1] = '\0';
		g_info     = info;
		g_has_info = true;
	}
	if (cli_out)
		*cli_out = g_cli;
	pthread_mutex_unlock(&g_lock);
	return 0;
}

static uint16_t rd_le16(const uint8_t *p)
{
	return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t rd_le32(const uint8_t *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
	       ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t rd_le64(const uint8_t *p)
{
	return (uint64_t)rd_le32(p) | ((uint64_t)rd_le32(p + 4) << 32);
}

static int compute_elf64_size(const uint8_t *img, size_t *len_out)
{
	if (!img || !len_out)
		return -CINDER_LX_EINVAL;
	if (memcmp(img, "\x7f""ELF", 4) != 0 || img[4] != 2 || img[5] != 1)
		return -CINDER_LX_EINVAL;

	uint64_t e_phoff     = rd_le64(img + 0x20);
	uint64_t e_shoff     = rd_le64(img + 0x28);
	uint16_t e_ehsize    = rd_le16(img + 0x34);
	uint16_t e_phentsize = rd_le16(img + 0x36);
	uint16_t e_phnum     = rd_le16(img + 0x38);
	uint16_t e_shentsize = rd_le16(img + 0x3a);
	uint16_t e_shnum     = rd_le16(img + 0x3c);

	if (e_ehsize < 64u || (e_phnum == 0 && e_shnum == 0))
		return -CINDER_LX_EINVAL;

	uint64_t max_len = e_ehsize;

	if (e_phoff > 0 && e_phnum > 0) {
		if (e_phentsize < 56u ||
		    (uint64_t)e_phnum > (UINT64_MAX - e_phoff) / e_phentsize)
			return -CINDER_LX_EINVAL;
		uint64_t ph_end = e_phoff + (uint64_t)e_phnum * e_phentsize;
		if (ph_end > CINDER_CUDA_MAX_CHUNK_BYTES)
			return -CINDER_LX_E2BIG;
		if (ph_end > max_len)
			max_len = ph_end;
		for (uint16_t i = 0; i < e_phnum; i++) {
			const uint8_t *ph = img + e_phoff + (uint64_t)i * e_phentsize;
			uint64_t p_offset = rd_le64(ph + 0x08);
			uint64_t p_filesz = rd_le64(ph + 0x20);
			if (p_filesz > UINT64_MAX - p_offset)
				return -CINDER_LX_EINVAL;
			uint64_t end = p_offset + p_filesz;
			if (end > CINDER_CUDA_MAX_CHUNK_BYTES)
				return -CINDER_LX_E2BIG;
			if (end > max_len)
				max_len = end;
		}
	}

	if (e_shoff > 0 && e_shnum > 0) {
		if (e_shentsize < 64u ||
		    (uint64_t)e_shnum > (UINT64_MAX - e_shoff) / e_shentsize)
			return -CINDER_LX_EINVAL;
		uint64_t sh_end = e_shoff + (uint64_t)e_shnum * e_shentsize;
		if (sh_end > CINDER_CUDA_MAX_CHUNK_BYTES)
			return -CINDER_LX_E2BIG;
		if (sh_end > max_len)
			max_len = sh_end;
		for (uint16_t i = 0; i < e_shnum; i++) {
			const uint8_t *sh = img + e_shoff + (uint64_t)i * e_shentsize;
			uint32_t sh_type   = rd_le32(sh + 0x04);
			uint64_t sh_offset = rd_le64(sh + 0x18);
			uint64_t sh_size   = rd_le64(sh + 0x20);
			if (sh_type == 8u /* SHT_NOBITS */ || sh_size == 0)
				continue;
			if (sh_size > UINT64_MAX - sh_offset)
				return -CINDER_LX_EINVAL;
			uint64_t end = sh_offset + sh_size;
			if (end > CINDER_CUDA_MAX_CHUNK_BYTES)
				return -CINDER_LX_E2BIG;
			if (end > max_len)
				max_len = end;
		}
	}

	*len_out = (size_t)max_len;
	return 0;
}

static void free_captured_nodes(struct captured_node *nodes, size_t n)
{
	if (!nodes)
		return;
	for (size_t i = 0; i < n; i++) {
		if (nodes[i].kind == NODE_LAUNCH)
			free(nodes[i].u.launch.params);
	}
	free(nodes);
}

static int append_captured_node(struct cinder_cuda_stream *s,
				const struct captured_node *node)
{
	if (s->nnodes == s->cap_nodes) {
		size_t ncap = s->cap_nodes ? (s->cap_nodes * 2u) : 16u;
		struct captured_node *arr = (struct captured_node *)realloc(
			s->nodes, ncap * sizeof(*arr));
		if (!arr)
			return -CINDER_LX_ENOMEM;
		s->nodes     = arr;
		s->cap_nodes = ncap;
	}
	s->nodes[s->nnodes++] = *node;
	return 0;
}

static int send_captured_node_noreply(struct cinder_client *cli,
				      uint64_t sid,
				      const struct captured_node *node)
{
	if (node->kind == NODE_LAUNCH) {
		struct cinder_cuda_launch_req req = {
			.stream_id  = sid,
			.kernel_id  = node->u.launch.kernel_id,
			.gx         = node->u.launch.gx,
			.gy         = node->u.launch.gy,
			.gz         = node->u.launch.gz,
			.bx         = node->u.launch.bx,
			.by         = node->u.launch.by,
			.bz         = node->u.launch.bz,
			.dyn_smem   = node->u.launch.dyn_smem,
			.params_len = node->u.launch.params_len,
		};
		struct cinder_rpc_req rpc = {
			.op        = CINDER_OP_CUDA_LAUNCH,
			.flags     = CINDER_FLAG_NOREPLY,
			.part0     = &req,
			.part0_len = sizeof(req),
			.part1     = node->u.launch.params_len ? node->u.launch.params : NULL,
			.part1_len = node->u.launch.params_len,
		};
		return cinder_client_call_ex(cli, &rpc, NULL);
	}
	if (node->kind == NODE_MEMCPY_DTOD) {
		struct cinder_cuda_memcpy_dtod_req req = {
			.stream_id  = sid,
			.dst_devptr = node->u.dtod.dst,
			.src_devptr = node->u.dtod.src,
			.nbytes     = node->u.dtod.nbytes,
		};
		struct cinder_rpc_req rpc = {
			.op        = CINDER_OP_CUDA_MEMCPY_DTOD,
			.flags     = CINDER_FLAG_NOREPLY,
			.part0     = &req,
			.part0_len = sizeof(req),
		};
		return cinder_client_call_ex(cli, &rpc, NULL);
	}
	if (node->kind == NODE_MEMSET) {
		struct cinder_cuda_memset_req req = {
			.stream_id  = sid,
			.dst_devptr = node->u.memset_op.dst,
			.nbytes     = node->u.memset_op.nbytes,
			.value      = node->u.memset_op.value,
			.reserved   = 0,
		};
		struct cinder_rpc_req rpc = {
			.op        = CINDER_OP_CUDA_MEMSET,
			.flags     = CINDER_FLAG_NOREPLY,
			.part0     = &req,
			.part0_len = sizeof(req),
		};
		return cinder_client_call_ex(cli, &rpc, NULL);
	}
	return -CINDER_LX_EINVAL;
}

static int graph_release(struct cinder_cuda_graph *g)
{
	if (!g)
		return -CINDER_LX_EINVAL;
	pthread_mutex_lock(&g_lock);
	if (g->refcount > 1) {
		g->refcount--;
		pthread_mutex_unlock(&g_lock);
		return 0;
	}
	struct cinder_client *cli = g_cli;
	pthread_mutex_unlock(&g_lock);

	int rc = 0;
	if (g->use_driver && g->daemon_graph_id != 0) {
		if (cli && !cinder_client_is_gone(cli)) {
			struct cinder_cuda_handle_req req = { .handle = g->daemon_graph_id };
			rc = cinder_client_call(cli, CINDER_OP_CUDA_GRAPH_DESTROY,
						&req, sizeof(req), NULL, 0);
		}
	}
	free_captured_nodes(g->nodes, g->nnodes);
	free(g);
	return rc;
}

/* ------------------------------------------------------------------------- */
/* Optional test seams (compiled only in unit tests)                         */
/* ------------------------------------------------------------------------- */

#ifdef CINDER_CUDA_CLIENT_TEST_SEAMS
int cinder_cuda_client_adopt_fd(int fd)
{
	if (fd < 0)
		return -CINDER_LX_EBADF;
	pthread_mutex_lock(&g_lock);
	if (g_cli) {
		cinder_client_close(g_cli);
		g_cli = NULL;
	}
	if (g_adopted_fd >= 0)
		close(g_adopted_fd);
	g_adopted_fd = fd;
	g_has_info   = false;
	memset(&g_info, 0, sizeof(g_info));
	pthread_mutex_unlock(&g_lock);
	return 0;
}

void cinder_cuda_client_reset(void)
{
	pthread_mutex_lock(&g_lock);
	if (g_cli) {
		cinder_client_close(g_cli);
		g_cli = NULL;
	}
	if (g_adopted_fd >= 0) {
		close(g_adopted_fd);
		g_adopted_fd = -1;
	}
	while (g_kernels) {
		struct cinder_cuda_kernel *k = g_kernels;
		g_kernels = k->next;
		free(k);
	}
	while (g_modules) {
		struct cinder_cuda_module *m = g_modules;
		g_modules = m->next;
		free(m);
	}
	while (g_streams) {
		struct cinder_cuda_stream *s = g_streams;
		g_streams = s->next;
		free_captured_nodes(s->nodes, s->nnodes);
		free(s);
	}
	g_has_info    = false;
	g_chunk_bytes = CINDER_CUDA_MAX_CHUNK_BYTES;
	memset(&g_info, 0, sizeof(g_info));
	pthread_mutex_unlock(&g_lock);
}

void cinder_cuda_client_set_chunk_bytes(size_t chunk_bytes)
{
	pthread_mutex_lock(&g_lock);
	if (chunk_bytes == 0 || chunk_bytes > CINDER_CUDA_MAX_CHUNK_BYTES)
		g_chunk_bytes = CINDER_CUDA_MAX_CHUNK_BYTES;
	else
		g_chunk_bytes = chunk_bytes;
	pthread_mutex_unlock(&g_lock);
}
#endif

/* ------------------------------------------------------------------------- */
/* Locked C ABI Contract (31 exported cinder_cuda_* symbols)                 */
/* ------------------------------------------------------------------------- */

CINDER_CUDA_EXPORT int cinder_cuda_init(unsigned int flags)
{
	(void)flags;
	return ensure_connected(NULL);
}

CINDER_CUDA_EXPORT int cinder_cuda_get_device_count(int *count)
{
	if (!count)
		return -CINDER_LX_EINVAL;
	int rc = ensure_connected(NULL);
	if (rc != 0) {
		*count = 0;
		return rc;
	}
	*count = 1;
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_set_device(int device)
{
	if (device != 0)
		return -CINDER_LX_ENODEV;
	return ensure_connected(NULL);
}

CINDER_CUDA_EXPORT int cinder_cuda_device_get_name(char *name, int len, int device)
{
	if (!name || len <= 0)
		return -CINDER_LX_EINVAL;
	if (device != 0)
		return -CINDER_LX_ENODEV;
	int rc = ensure_connected(NULL);
	if (rc != 0)
		return rc;
	pthread_mutex_lock(&g_lock);
	snprintf(name, (size_t)len, "%s", g_info.name);
	pthread_mutex_unlock(&g_lock);
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_device_get_cc(int *major, int *minor, int device)
{
	if (!major || !minor)
		return -CINDER_LX_EINVAL;
	if (device != 0)
		return -CINDER_LX_ENODEV;
	int rc = ensure_connected(NULL);
	if (rc != 0)
		return rc;
	pthread_mutex_lock(&g_lock);
	*major = (int)g_info.cc_major;
	*minor = (int)g_info.cc_minor;
	pthread_mutex_unlock(&g_lock);
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_mem_get_info(size_t *free_bytes, size_t *total_bytes)
{
	if (!free_bytes || !total_bytes)
		return -CINDER_LX_EINVAL;
	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc != 0)
		return rc;
	struct cinder_cuda_mem_info_resp resp;
	memset(&resp, 0, sizeof(resp));
	rc = cinder_client_call(cli, CINDER_OP_CUDA_MEM_INFO, NULL, 0, &resp, sizeof(resp));
	if (rc != 0)
		return rc;
	*free_bytes  = (size_t)resp.free_bytes;
	*total_bytes = (size_t)resp.total_bytes;
	return 0;
}

CINDER_CUDA_EXPORT const char *cinder_cuda_get_error_name(int err)
{
	static _Thread_local char tls_buf[128];
	return cinder_wire_strerror((int32_t)err, tls_buf, sizeof(tls_buf));
}

CINDER_CUDA_EXPORT int cinder_cuda_malloc(void **ptr, size_t size)
{
	if (!ptr)
		return -CINDER_LX_EINVAL;
	*ptr = NULL;
	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc != 0)
		return rc;

	struct cinder_cuda_malloc_req req = { .nbytes = (uint64_t)size };
	struct cinder_cuda_malloc_resp resp = {0};
	rc = cinder_client_call(cli, CINDER_OP_CUDA_MALLOC, &req, sizeof(req),
				&resp, sizeof(resp));
	if (rc != 0)
		return rc;
	*ptr = (void *)(uintptr_t)resp.devptr;
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_free(void *ptr)
{
	if (!ptr)
		return 0;
	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc != 0)
		return rc;

	struct cinder_cuda_free_req req = { .devptr = (uint64_t)(uintptr_t)ptr };
	return cinder_client_call(cli, CINDER_OP_CUDA_FREE, &req, sizeof(req), NULL, 0);
}

CINDER_CUDA_EXPORT int cinder_cuda_host_malloc(void **ptr, size_t size, unsigned int flags)
{
	(void)flags;
	if (!ptr)
		return -CINDER_LX_EINVAL;
	*ptr = NULL;
	void *p = NULL;
	if (posix_memalign(&p, 64, size ? size : 1u) != 0 || !p)
		return -CINDER_LX_ENOMEM;
	*ptr = p;
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_host_get_device_pointer(void **dev_ptr,
							   void *host_ptr,
							   unsigned int flags)
{
	(void)host_ptr;
	(void)flags;
	if (dev_ptr)
		*dev_ptr = NULL;
	return -CINDER_LX_EOPNOTSUPP;
}

CINDER_CUDA_EXPORT int cinder_cuda_host_free(void *ptr)
{
	free(ptr);
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_memcpy_async(void *dst, const void *src,
						size_t size, int kind, void *stream)
{
	if (size == 0)
		return 0;
	if (!dst || !src)
		return -CINDER_LX_EINVAL;

	struct cinder_cuda_stream *s = (struct cinder_cuda_stream *)stream;
	if (s && s->capturing) {
		if (kind == 1 || kind == 2) {
			s->capture_invalid = true;
			return -CINDER_LX_EOPNOTSUPP;
		}
		if (kind != 3)
			return -CINDER_LX_EINVAL;
		if (s->capture_invalid)
			return -CINDER_LX_EOPNOTSUPP;
		struct captured_node node = { .kind = NODE_MEMCPY_DTOD };
		node.u.dtod.dst    = (uint64_t)(uintptr_t)dst;
		node.u.dtod.src    = (uint64_t)(uintptr_t)src;
		node.u.dtod.nbytes = (uint64_t)size;
		return append_captured_node(s, &node);
	}

	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc != 0)
		return rc;

	uint64_t stream_id = stream ? ((struct cinder_cuda_stream *)stream)->stream_id : 0u;
	pthread_mutex_lock(&g_lock);
	size_t max_chunk = g_chunk_bytes;
	pthread_mutex_unlock(&g_lock);

	if (kind == 1) { /* H2D */
		const uint8_t *sptr = (const uint8_t *)src;
		uint64_t dptr = (uint64_t)(uintptr_t)dst;
		for (size_t off = 0; off < size; ) {
			size_t chunk = (size - off < max_chunk) ? (size - off) : max_chunk;
			struct cinder_cuda_memcpy_htod_req req = {
				.stream_id  = stream_id,
				.dst_devptr = dptr + (uint64_t)off,
				.nbytes     = (uint64_t)chunk,
			};
			struct cinder_rpc_req rpc = {
				.op        = CINDER_OP_CUDA_MEMCPY_HTOD,
				.flags     = 0,
				.part0     = &req,
				.part0_len = sizeof(req),
				.part1     = sptr + off,
				.part1_len = (uint32_t)chunk,
			};
			struct cinder_rpc_reply rep = {
				.part0     = NULL,
				.part0_cap = 0,
			};
			rc = cinder_client_call_ex(cli, &rpc, &rep);
			if (rep.part0)
				free(rep.part0);
			if (rc != 0)
				return rc;
			if (rep.status != 0)
				return rep.status;
			off += chunk;
		}
		return 0;
	}

	if (kind == 2) { /* D2H */
		uint8_t *dptr = (uint8_t *)dst;
		uint64_t sptr = (uint64_t)(uintptr_t)src;
		for (size_t off = 0; off < size; ) {
			size_t chunk = (size - off < max_chunk) ? (size - off) : max_chunk;
			struct cinder_cuda_memcpy_dtoh_req req = {
				.stream_id  = stream_id,
				.src_devptr = sptr + (uint64_t)off,
				.nbytes     = (uint64_t)chunk,
			};
			struct cinder_rpc_req rpc = {
				.op        = CINDER_OP_CUDA_MEMCPY_DTOH,
				.flags     = 0,
				.part0     = &req,
				.part0_len = sizeof(req),
			};
			struct cinder_rpc_reply rep = {
				.part0     = dptr + off,
				.part0_cap = (uint32_t)chunk,
			};
			rc = cinder_client_call_ex(cli, &rpc, &rep);
			if (rc != 0)
				return rc;
			if (rep.status != 0)
				return rep.status;
			if (rep.payload_len != (uint32_t)chunk)
				return -CINDER_LX_EPROTO;
			off += chunk;
		}
		return 0;
	}

	if (kind == 3) { /* D2D */
		struct cinder_cuda_memcpy_dtod_req req = {
			.stream_id  = stream_id,
			.dst_devptr = (uint64_t)(uintptr_t)dst,
			.src_devptr = (uint64_t)(uintptr_t)src,
			.nbytes     = (uint64_t)size,
		};
		return cinder_client_call(cli, CINDER_OP_CUDA_MEMCPY_DTOD,
					  &req, sizeof(req), NULL, 0);
	}

	return -CINDER_LX_EINVAL;
}

CINDER_CUDA_EXPORT int cinder_cuda_memset_async(void *dst, int value,
						size_t size, void *stream)
{
	if (size == 0)
		return 0;
	if (!dst)
		return -CINDER_LX_EINVAL;

	struct cinder_cuda_stream *s = (struct cinder_cuda_stream *)stream;
	if (s && s->capturing) {
		if (s->capture_invalid)
			return -CINDER_LX_EOPNOTSUPP;
		struct captured_node node = { .kind = NODE_MEMSET };
		node.u.memset_op.dst    = (uint64_t)(uintptr_t)dst;
		node.u.memset_op.nbytes = (uint64_t)size;
		node.u.memset_op.value  = (uint32_t)(uint8_t)value;
		return append_captured_node(s, &node);
	}

	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc != 0)
		return rc;
	uint64_t stream_id = stream ? ((struct cinder_cuda_stream *)stream)->stream_id : 0u;
	struct cinder_cuda_memset_req req = {
		.stream_id  = stream_id,
		.dst_devptr = (uint64_t)(uintptr_t)dst,
		.nbytes     = (uint64_t)size,
		.value      = (uint32_t)(uint8_t)value,
		.reserved   = 0,
	};
	return cinder_client_call(cli, CINDER_OP_CUDA_MEMSET, &req, sizeof(req), NULL, 0);
}

CINDER_CUDA_EXPORT int cinder_cuda_module_load_data_ex(void **module,
						       const void *image,
						       size_t image_len);

CINDER_CUDA_EXPORT int cinder_cuda_module_load_data(void **module, const void *image)
{
	if (!module || !image)
		return -CINDER_LX_EINVAL;
	size_t len = 0;
	int rc = compute_elf64_size((const uint8_t *)image, &len);
	if (rc != 0)
		return rc;
	return cinder_cuda_module_load_data_ex(module, image, len);
}

CINDER_CUDA_EXPORT int cinder_cuda_module_load_data_ex(void **module,
						       const void *image,
						       size_t image_len)
{
	if (!module || !image || image_len == 0)
		return -CINDER_LX_EINVAL;
	if (image_len > CINDER_CUDA_MAX_CHUNK_BYTES)
		return -CINDER_LX_E2BIG;
	*module = NULL;

	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc != 0)
		return rc;

	struct cinder_cuda_module_load_req req = { .nbytes = (uint64_t)image_len };
	struct cinder_cuda_handle_resp resp = {0};
	struct cinder_rpc_req rpc = {
		.op        = CINDER_OP_CUDA_MODULE_LOAD,
		.flags     = 0,
		.part0     = &req,
		.part0_len = sizeof(req),
		.part1     = image,
		.part1_len = (uint32_t)image_len,
	};
	struct cinder_rpc_reply rep = {
		.part0     = (uint8_t *)&resp,
		.part0_cap = sizeof(resp),
	};
	rc = cinder_client_call_ex(cli, &rpc, &rep);
	if (rc != 0)
		return rc;
	if (rep.status != 0)
		return rep.status;
	if (rep.payload_len != sizeof(resp))
		return -CINDER_LX_EPROTO;

	struct cinder_cuda_module *m =
		(struct cinder_cuda_module *)calloc(1, sizeof(*m));
	if (!m) {
		struct cinder_cuda_handle_req ureq = { .handle = resp.handle };
		(void)cinder_client_call(cli, CINDER_OP_CUDA_MODULE_UNLOAD,
					 &ureq, sizeof(ureq), NULL, 0);
		return -CINDER_LX_ENOMEM;
	}
	m->module_id = resp.handle;
	pthread_mutex_lock(&g_lock);
	m->next   = g_modules;
	g_modules = m;
	pthread_mutex_unlock(&g_lock);

	*module = m;
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_module_unload(void *module)
{
	if (!module)
		return -CINDER_LX_EINVAL;
	struct cinder_cuda_module *m = (struct cinder_cuda_module *)module;

	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc != 0)
		return rc;

	struct cinder_cuda_handle_req req = { .handle = m->module_id };
	rc = cinder_client_call(cli, CINDER_OP_CUDA_MODULE_UNLOAD,
				&req, sizeof(req), NULL, 0);
	if (rc != 0)
		return rc;

	pthread_mutex_lock(&g_lock);
	for (struct cinder_cuda_kernel **lk = &g_kernels; *lk; ) {
		if ((*lk)->module_id == m->module_id) {
			struct cinder_cuda_kernel *dead = *lk;
			*lk = dead->next;
			free(dead);
		} else {
			lk = &(*lk)->next;
		}
	}
	for (struct cinder_cuda_module **lm = &g_modules; *lm; lm = &(*lm)->next) {
		if (*lm == m) {
			*lm = m->next;
			break;
		}
	}
	pthread_mutex_unlock(&g_lock);

	free(m);
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_module_get_function(void **fn,
						       void *module,
						       const char *name)
{
	if (!fn || !module || !name || !name[0])
		return -CINDER_LX_EINVAL;
	*fn = NULL;

	size_t name_len = strlen(name);
	if (name_len > CINDER_CUDA_MAX_KERNEL_NAME_LEN)
		return -CINDER_LX_EINVAL;

	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc != 0)
		return rc;

	struct cinder_cuda_module *m = (struct cinder_cuda_module *)module;
	struct cinder_cuda_get_kernel_req req = {
		.module_id = m->module_id,
		.name_len  = (uint32_t)name_len,
		.reserved  = 0,
	};
	struct cinder_cuda_get_kernel_resp resp;
	memset(&resp, 0, sizeof(resp));

	struct cinder_rpc_req rpc = {
		.op        = CINDER_OP_CUDA_GET_KERNEL,
		.flags     = 0,
		.part0     = &req,
		.part0_len = sizeof(req),
		.part1     = name,
		.part1_len = (uint32_t)name_len,
	};
	struct cinder_rpc_reply rep = {
		.part0     = (uint8_t *)&resp,
		.part0_cap = sizeof(resp),
	};
	rc = cinder_client_call_ex(cli, &rpc, &rep);
	if (rc != 0)
		return rc;
	if (rep.status != 0)
		return rep.status;
	if (rep.payload_len != sizeof(resp))
		return -CINDER_LX_EPROTO;
	if (resp.num_params > CINDER_CUDA_MAX_KERNEL_PARAMS)
		return -CINDER_LX_EPROTO;

	uint32_t params_len = 0;
	for (uint32_t i = 0; i < resp.num_params; i++) {
		uint32_t off = resp.params[i].offset;
		uint32_t sz  = resp.params[i].size;
		if (sz > CINDER_CUDA_MAX_LAUNCH_PARAMS ||
		    off > CINDER_CUDA_MAX_LAUNCH_PARAMS - sz)
			return -CINDER_LX_EPROTO;
		if (off + sz > params_len)
			params_len = off + sz;
	}

	struct cinder_cuda_kernel *k =
		(struct cinder_cuda_kernel *)calloc(1, sizeof(*k));
	if (!k)
		return -CINDER_LX_ENOMEM;
	k->kernel_id  = resp.kernel_id;
	k->module_id  = m->module_id;
	k->num_params = resp.num_params;
	k->params_len = params_len;
	if (resp.num_params > 0)
		memcpy(k->params, resp.params, resp.num_params * sizeof(k->params[0]));

	pthread_mutex_lock(&g_lock);
	k->next   = g_kernels;
	g_kernels = k;
	pthread_mutex_unlock(&g_lock);

	*fn = k;
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_module_launch_kernel(void *fn,
							  unsigned int gx,
							  unsigned int gy,
							  unsigned int gz,
							  unsigned int bx,
							  unsigned int by,
							  unsigned int bz,
							  unsigned int shared_bytes,
							  void *stream,
							  void **kernel_params,
							  void **extra)
{
	(void)extra;
	if (!fn || gx == 0 || gy == 0 || gz == 0 || bx == 0 || by == 0 || bz == 0)
		return -CINDER_LX_EINVAL;

	struct cinder_cuda_kernel *k = (struct cinder_cuda_kernel *)fn;
	if (k->num_params > 0 && !kernel_params)
		return -CINDER_LX_EINVAL;

	uint8_t stack_buf[512];
	uint8_t *packed = NULL;
	if (k->params_len > 0) {
		if (k->params_len <= sizeof(stack_buf)) {
			packed = stack_buf;
			memset(packed, 0, k->params_len);
		} else {
			packed = (uint8_t *)calloc(1, k->params_len);
			if (!packed)
				return -CINDER_LX_ENOMEM;
		}
		for (uint32_t i = 0; i < k->num_params; i++) {
			if (!kernel_params[i]) {
				if (packed != stack_buf)
					free(packed);
				return -CINDER_LX_EINVAL;
			}
			memcpy(packed + k->params[i].offset, kernel_params[i], k->params[i].size);
		}
	}

	struct cinder_cuda_stream *s = (struct cinder_cuda_stream *)stream;
	if (s && s->capturing) {
		if (s->capture_invalid) {
			if (packed != stack_buf)
				free(packed);
			return -CINDER_LX_EOPNOTSUPP;
		}
		uint8_t *copy = NULL;
		if (k->params_len > 0) {
			copy = (uint8_t *)malloc(k->params_len);
			if (!copy) {
				if (packed != stack_buf)
					free(packed);
				return -CINDER_LX_ENOMEM;
			}
			memcpy(copy, packed, k->params_len);
		}
		if (packed != stack_buf)
			free(packed);
		struct captured_node node = { .kind = NODE_LAUNCH };
		node.u.launch.kernel_id  = k->kernel_id;
		node.u.launch.gx         = gx;
		node.u.launch.gy         = gy;
		node.u.launch.gz         = gz;
		node.u.launch.bx         = bx;
		node.u.launch.by         = by;
		node.u.launch.bz         = bz;
		node.u.launch.dyn_smem   = shared_bytes;
		node.u.launch.params_len = k->params_len;
		node.u.launch.params     = copy;
		int nrc = append_captured_node(s, &node);
		if (nrc != 0) {
			free(copy);
			return nrc;
		}
		return 0;
	}

	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc != 0) {
		if (packed != stack_buf)
			free(packed);
		return rc;
	}

	struct cinder_cuda_launch_req req = {
		.stream_id  = s ? s->stream_id : 0u,
		.kernel_id  = k->kernel_id,
		.gx         = gx,
		.gy         = gy,
		.gz         = gz,
		.bx         = bx,
		.by         = by,
		.bz         = bz,
		.dyn_smem   = shared_bytes,
		.params_len = k->params_len,
	};
	struct cinder_rpc_req rpc = {
		.op        = CINDER_OP_CUDA_LAUNCH,
		.flags     = CINDER_FLAG_NOREPLY,
		.part0     = &req,
		.part0_len = sizeof(req),
		.part1     = k->params_len ? packed : NULL,
		.part1_len = k->params_len,
	};
	rc = cinder_client_call_ex(cli, &rpc, NULL);
	if (packed != stack_buf)
		free(packed);
	return rc;
}

CINDER_CUDA_EXPORT int cinder_cuda_stream_create_with_flags(void **stream, unsigned int flags)
{
	if (!stream)
		return -CINDER_LX_EINVAL;
	*stream = NULL;

	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc != 0)
		return rc;

	struct cinder_cuda_create_req req = { .flags = flags, .reserved = 0 };
	struct cinder_cuda_handle_resp resp = {0};
	rc = cinder_client_call(cli, CINDER_OP_CUDA_STREAM_CREATE,
				&req, sizeof(req), &resp, sizeof(resp));
	if (rc != 0)
		return rc;

	struct cinder_cuda_stream *s =
		(struct cinder_cuda_stream *)calloc(1, sizeof(*s));
	if (!s) {
		struct cinder_cuda_handle_req dreq = { .handle = resp.handle };
		(void)cinder_client_call(cli, CINDER_OP_CUDA_STREAM_DESTROY,
					 &dreq, sizeof(dreq), NULL, 0);
		return -CINDER_LX_ENOMEM;
	}
	s->stream_id = resp.handle;
	pthread_mutex_lock(&g_lock);
	s->next   = g_streams;
	g_streams = s;
	pthread_mutex_unlock(&g_lock);
	*stream = s;
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_stream_destroy(void *stream)
{
	if (!stream)
		return -CINDER_LX_EINVAL;
	struct cinder_cuda_stream *s = (struct cinder_cuda_stream *)stream;

	pthread_mutex_lock(&g_lock);
	for (struct cinder_cuda_stream **ls = &g_streams; *ls; ls = &(*ls)->next) {
		if (*ls == s) {
			*ls = s->next;
			break;
		}
	}
	pthread_mutex_unlock(&g_lock);

	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc == 0) {
		struct cinder_cuda_handle_req req = { .handle = s->stream_id };
		rc = cinder_client_call(cli, CINDER_OP_CUDA_STREAM_DESTROY,
					&req, sizeof(req), NULL, 0);
	}
	free_captured_nodes(s->nodes, s->nnodes);
	free(s);
	return rc;
}

CINDER_CUDA_EXPORT int cinder_cuda_event_create_with_flags(void **event, unsigned int flags)
{
	if (!event)
		return -CINDER_LX_EINVAL;
	*event = NULL;

	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc != 0)
		return rc;

	struct cinder_cuda_create_req req = { .flags = flags, .reserved = 0 };
	struct cinder_cuda_handle_resp resp = {0};
	rc = cinder_client_call(cli, CINDER_OP_CUDA_EVENT_CREATE,
				&req, sizeof(req), &resp, sizeof(resp));
	if (rc != 0)
		return rc;

	struct cinder_cuda_event *e =
		(struct cinder_cuda_event *)calloc(1, sizeof(*e));
	if (!e) {
		struct cinder_cuda_handle_req dreq = { .handle = resp.handle };
		(void)cinder_client_call(cli, CINDER_OP_CUDA_EVENT_DESTROY,
					 &dreq, sizeof(dreq), NULL, 0);
		return -CINDER_LX_ENOMEM;
	}
	e->event_id = resp.handle;
	*event = e;
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_event_destroy(void *event)
{
	if (!event)
		return -CINDER_LX_EINVAL;
	struct cinder_cuda_event *e = (struct cinder_cuda_event *)event;

	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc == 0) {
		struct cinder_cuda_handle_req req = { .handle = e->event_id };
		rc = cinder_client_call(cli, CINDER_OP_CUDA_EVENT_DESTROY,
					&req, sizeof(req), NULL, 0);
	}
	free(e);
	return rc;
}

CINDER_CUDA_EXPORT int cinder_cuda_event_record(void *event, void *stream)
{
	if (!event)
		return -CINDER_LX_EINVAL;
	struct cinder_cuda_event *e  = (struct cinder_cuda_event *)event;
	struct cinder_cuda_stream *s = (struct cinder_cuda_stream *)stream;

	pthread_mutex_lock(&g_lock);
	e->last_stream_id = s ? s->stream_id : 0u;
	pthread_mutex_unlock(&g_lock);

	if (s && s->capturing)
		return s->capture_invalid ? -CINDER_LX_EOPNOTSUPP : 0;

	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc != 0)
		return rc;

	struct cinder_cuda_event_record_req req = {
		.event_id  = e->event_id,
		.stream_id = s ? s->stream_id : 0u,
	};
	struct cinder_rpc_req rpc = {
		.op        = CINDER_OP_CUDA_EVENT_RECORD,
		.flags     = CINDER_FLAG_NOREPLY,
		.part0     = &req,
		.part0_len = sizeof(req),
	};
	return cinder_client_call_ex(cli, &rpc, NULL);
}

CINDER_CUDA_EXPORT int cinder_cuda_event_synchronize(void *event)
{
	if (!event)
		return -CINDER_LX_EINVAL;
	struct cinder_cuda_event *e = (struct cinder_cuda_event *)event;

	pthread_mutex_lock(&g_lock);
	uint64_t sid = e->last_stream_id;
	if (sid != 0) {
		for (struct cinder_cuda_stream *cs = g_streams; cs; cs = cs->next) {
			if (cs->stream_id == sid && cs->capturing) {
				cs->capture_invalid = true;
				pthread_mutex_unlock(&g_lock);
				return -CINDER_LX_EOPNOTSUPP;
			}
		}
	}
	pthread_mutex_unlock(&g_lock);

	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc != 0)
		return rc;

	struct cinder_cuda_handle_req req = { .handle = e->event_id };
	return cinder_client_call(cli, CINDER_OP_CUDA_EVENT_SYNC,
				  &req, sizeof(req), NULL, 0);
}

CINDER_CUDA_EXPORT int cinder_cuda_stream_begin_capture(void *stream, int mode)
{
	if (!stream)
		return -CINDER_LX_EINVAL;
	struct cinder_cuda_stream *s = (struct cinder_cuda_stream *)stream;
	if (s->capturing)
		return -CINDER_LX_EINVAL;

	free_captured_nodes(s->nodes, s->nnodes);
	s->nodes           = NULL;
	s->nnodes          = 0;
	s->cap_nodes       = 0;
	s->capturing       = true;
	s->capture_invalid = false;
	s->capture_mode    = (uint32_t)mode;
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_stream_end_capture(void *stream, void **graph)
{
	if (!stream || !graph)
		return -CINDER_LX_EINVAL;
	*graph = NULL;
	struct cinder_cuda_stream *s = (struct cinder_cuda_stream *)stream;
	if (!s->capturing)
		return -CINDER_LX_EINVAL;

	if (s->capture_invalid) {
		free_captured_nodes(s->nodes, s->nnodes);
		s->nodes           = NULL;
		s->nnodes          = 0;
		s->cap_nodes       = 0;
		s->capturing       = false;
		s->capture_invalid = false;
		return -CINDER_LX_EOPNOTSUPP;
	}

	struct cinder_cuda_graph *g =
		(struct cinder_cuda_graph *)calloc(1, sizeof(*g));
	if (!g)
		return -CINDER_LX_ENOMEM;

	size_t leading = 0;
	while (leading < s->nnodes && s->nodes[leading].kind != NODE_LAUNCH)
		leading++;
	bool has_launch = (leading < s->nnodes);
	bool post_launch_nonlaunch = false;
	for (size_t i = leading; i < s->nnodes; i++) {
		if (s->nodes[i].kind != NODE_LAUNCH) {
			post_launch_nonlaunch = true;
			break;
		}
	}

	g->initialized        = false;
	g->can_driver_capture = has_launch && !post_launch_nonlaunch;
	g->use_driver         = false;
	g->capture_mode       = s->capture_mode;
	g->leading_count      = leading;
	g->nodes              = s->nodes;
	g->nnodes             = s->nnodes;
	g->refcount           = 1;

	s->nodes           = NULL;
	s->nnodes          = 0;
	s->cap_nodes       = 0;
	s->capturing       = false;
	s->capture_invalid = false;
	*graph = g;
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_graph_instantiate(void **exec,
						     void *graph,
						     void *err_node,
						     char *log,
						     size_t log_size)
{
	(void)err_node;
	if (log && log_size > 0)
		log[0] = '\0';
	if (!exec || !graph)
		return -CINDER_LX_EINVAL;
	*exec = NULL;

	struct cinder_cuda_graph *g = (struct cinder_cuda_graph *)graph;
	struct cinder_cuda_graph_exec *e =
		(struct cinder_cuda_graph_exec *)calloc(1, sizeof(*e));
	if (!e)
		return -CINDER_LX_ENOMEM;

	pthread_mutex_lock(&g_lock);
	g->refcount++;
	pthread_mutex_unlock(&g_lock);

	e->graph = g;
	*exec = e;
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_graph_launch(void *exec, void *stream)
{
	if (!exec)
		return -CINDER_LX_EINVAL;
	struct cinder_cuda_graph_exec *e = (struct cinder_cuda_graph_exec *)exec;
	struct cinder_cuda_graph *g = e->graph;
	if (!g)
		return -CINDER_LX_EINVAL;

	struct cinder_client *cli = NULL;
	int rc = ensure_connected(&cli);
	if (rc != 0)
		return rc;

	uint64_t sid = stream ? ((struct cinder_cuda_stream *)stream)->stream_id : 0u;

	if (!g->initialized) {
		if (g->can_driver_capture) {
			struct cinder_cuda_graph_begin_req breq = {
				.stream_id = sid,
				.mode      = g->capture_mode,
				.reserved  = 0,
			};
			rc = cinder_client_call(cli, CINDER_OP_CUDA_GRAPH_BEGIN,
						&breq, sizeof(breq), NULL, 0);
			if (rc == 0) {
				for (size_t i = 0; i < g->nnodes; i++) {
					rc = send_captured_node_noreply(cli, sid, &g->nodes[i]);
					if (rc != 0)
						return rc;
				}
				struct cinder_cuda_handle_req ereq = { .handle = sid };
				struct cinder_cuda_handle_resp eresp = {0};
				rc = cinder_client_call(cli, CINDER_OP_CUDA_GRAPH_END,
							&ereq, sizeof(ereq),
							&eresp, sizeof(eresp));
				if (rc != 0)
					return rc;
				g->use_driver      = true;
				g->daemon_graph_id = eresp.handle;
				g->initialized     = true;
				return 0;
			}
			if (rc != -CINDER_LX_EOPNOTSUPP)
				return rc;
		}
		g->use_driver  = false;
		g->initialized = true;
	}

	if (g->use_driver) {
		for (size_t i = 0; i < g->leading_count; i++) {
			rc = send_captured_node_noreply(cli, sid, &g->nodes[i]);
			if (rc != 0)
				return rc;
		}
		struct cinder_cuda_graph_launch_req lreq = {
			.graph_id  = g->daemon_graph_id,
			.stream_id = sid,
		};
		return cinder_client_call(cli, CINDER_OP_CUDA_GRAPH_LAUNCH,
					  &lreq, sizeof(lreq), NULL, 0);
	}

	for (size_t i = 0; i < g->nnodes; i++) {
		rc = send_captured_node_noreply(cli, sid, &g->nodes[i]);
		if (rc != 0)
			return rc;
	}
	return 0;
}

CINDER_CUDA_EXPORT int cinder_cuda_graph_destroy(void *graph)
{
	return graph_release((struct cinder_cuda_graph *)graph);
}

CINDER_CUDA_EXPORT int cinder_cuda_graph_exec_destroy(void *exec)
{
	if (!exec)
		return -CINDER_LX_EINVAL;
	struct cinder_cuda_graph_exec *e = (struct cinder_cuda_graph_exec *)exec;
	int rc = graph_release(e->graph);
	free(e);
	return rc;
}
