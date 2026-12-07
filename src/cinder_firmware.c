/*
 * Cinder: cinder_firmware.c
 *
 * External AMD GPU firmware directory resolution and runtime loader.
 */
#include "cinder_firmware.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

static bool has_suffix(const char *s, const char *suf)
{
	size_t slen = strlen(s);
	size_t flen = strlen(suf);
	return slen >= flen && strcmp(s + slen - flen, suf) == 0;
}

static bool ends_with_bin_ext(const char *name)
{
	return has_suffix(name, ".bin") && strlen(name) > 4u;
}

static size_t stripped_len(const char *path)
{
	size_t n = strlen(path);
	while (n > 1u && path[n - 1u] == '/')
		n--;
	return n;
}

static bool join_path(char *dst, size_t dst_sz, const char *base, size_t base_len, const char *rel)
{
	if (!dst || dst_sz == 0u || !base || !rel)
		return false;
	int n;
	if (base_len == 1u && base[0] == '/')
		n = snprintf(dst, dst_sz, "/%s", rel);
	else
		n = snprintf(dst, dst_sz, "%.*s/%s", (int)base_len, base, rel);
	return n > 0 && (size_t)n < dst_sz;
}

/* Returns true if dir_fd contains at least one regular .bin file (recursing when recurse is true). */
static bool dir_has_bin_files_at(int dir_fd, unsigned int depth, bool recurse)
{
	if (depth > CINDER_FW_MAX_DEPTH)
		return false;
	int dup_fd = dup(dir_fd);
	if (dup_fd < 0)
		return false;
	(void)fcntl(dup_fd, F_SETFD, FD_CLOEXEC);
	DIR *d = fdopendir(dup_fd);
	if (!d) {
		close(dup_fd);
		return false;
	}

	bool found = false;
	struct dirent *de;
	while ((de = readdir(d)) != NULL) {
		if (de->d_name[0] == '.')
			continue;
		struct stat st;
		if (fstatat(dir_fd, de->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0)
			continue;
		if (S_ISREG(st.st_mode) && ends_with_bin_ext(de->d_name)) {
			found = true;
			break;
		}
		if (recurse && S_ISDIR(st.st_mode) && depth < CINDER_FW_MAX_DEPTH) {
			int sub_fd = openat(dir_fd, de->d_name,
					    O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
			if (sub_fd >= 0) {
				bool sub_found = dir_has_bin_files_at(sub_fd, depth + 1u, true);
				close(sub_fd);
				if (sub_found) {
					found = true;
					break;
				}
			}
		}
	}
	closedir(d);
	return found;
}

static bool dir_has_direct_bin_files(const char *path)
{
	if (!path || !path[0])
		return false;
	int fd = open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
	if (fd < 0)
		return false;
	bool found = dir_has_bin_files_at(fd, 0u, false);
	close(fd);
	return found;
}

static bool dir_has_bin_files(const char *path)
{
	if (!path || !path[0])
		return false;
	int fd = open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
	if (fd < 0)
		return false;
	bool found = dir_has_bin_files_at(fd, 0u, true);
	close(fd);
	return found;
}

/* Accept <dir> with direct .bin files, <dir>/amdgpu with .bin files, or nested .bin files under <dir>. */
static int normalize_candidate_dir(const char *cand, char *out_dir, size_t out_dir_sz)
{
	if (!cand || !cand[0])
		return -ENOENT;
	size_t clen = stripped_len(cand);
	char direct[PATH_MAX];
	if (clen >= sizeof(direct))
		return -ENAMETOOLONG;
	memcpy(direct, cand, clen);
	direct[clen] = '\0';

	if (dir_has_direct_bin_files(direct)) {
		if (clen + 1u > out_dir_sz)
			return -ENAMETOOLONG;
		memcpy(out_dir, direct, clen + 1u);
		return 0;
	}

	char nested[PATH_MAX];
	if (join_path(nested, sizeof(nested), direct, clen, "amdgpu") &&
	    dir_has_bin_files(nested)) {
		size_t nlen = strlen(nested);
		if (nlen + 1u > out_dir_sz)
			return -ENAMETOOLONG;
		memcpy(out_dir, nested, nlen + 1u);
		return 0;
	}

	if (dir_has_bin_files(direct)) {
		if (clen + 1u > out_dir_sz)
			return -ENAMETOOLONG;
		memcpy(out_dir, direct, clen + 1u);
		return 0;
	}

	return -ENOENT;
}

static bool current_exe_dir(char *out, size_t out_sz)
{
#if defined(__APPLE__)
	uint32_t sz = 0;
	(void)_NSGetExecutablePath(NULL, &sz);
	if (sz == 0 || sz > PATH_MAX * 4u)
		return false;
	char *raw = (char *)malloc(sz);
	if (!raw)
		return false;
	if (_NSGetExecutablePath(raw, &sz) != 0) {
		free(raw);
		return false;
	}
	char resolved[PATH_MAX];
	const char *use = raw;
	if (realpath(raw, resolved) != NULL)
		use = resolved;
	const char *slash = strrchr(use, '/');
	bool ok = false;
	if (slash && slash > use) {
		size_t dlen = (size_t)(slash - use);
		if (dlen < out_sz) {
			memcpy(out, use, dlen);
			out[dlen] = '\0';
			ok = true;
		}
	} else if (slash == use && out_sz >= 2u) {
		out[0] = '/';
		out[1] = '\0';
		ok = true;
	}
	free(raw);
	return ok;
#else
	(void)out;
	(void)out_sz;
	return false;
#endif
}

/* Accept <root> containing nvidia/<...>.bin, or <root>/nvidia itself (normalizing back to <root>). */
static int normalize_nvidia_candidate_dir(const char *cand, char *out_dir, size_t out_dir_sz)
{
	if (!cand || !cand[0])
		return -ENOENT;
	size_t clen = stripped_len(cand);
	char direct[PATH_MAX];
	if (clen >= sizeof(direct))
		return -ENAMETOOLONG;
	memcpy(direct, cand, clen);
	direct[clen] = '\0';

	char nested[PATH_MAX];
	if (join_path(nested, sizeof(nested), direct, clen, "nvidia") &&
	    dir_has_bin_files(nested)) {
		if (clen + 1u > out_dir_sz)
			return -ENAMETOOLONG;
		memcpy(out_dir, direct, clen + 1u);
		return 0;
	}

	if (strcmp(direct, "nvidia") == 0 && dir_has_bin_files(direct)) {
		if (out_dir_sz < 2u)
			return -ENAMETOOLONG;
		out_dir[0] = '.';
		out_dir[1] = '\0';
		return 0;
	}

	static const char k_nvidia[] = "/nvidia";
	if (has_suffix(direct, k_nvidia) && dir_has_bin_files(direct)) {
		size_t plen = clen - strlen(k_nvidia);
		if (plen == 0u) {
			if (out_dir_sz < 2u)
				return -ENAMETOOLONG;
			out_dir[0] = '/';
			out_dir[1] = '\0';
			return 0;
		}
		if (plen + 1u > out_dir_sz)
			return -ENAMETOOLONG;
		memcpy(out_dir, direct, plen);
		out_dir[plen] = '\0';
		return 0;
	}

	return -ENOENT;
}

typedef int (*normalize_dir_fn)(const char *cand, char *out_dir, size_t out_dir_sz);

static int resolve_firmware_dir_common(const char *override_dir,
				       const char *env_dir,
				       const char *exe_dir,
				       const char *installed_rel,
				       const char *intree_rel,
				       normalize_dir_fn normalize_fn,
				       char *out_dir,
				       size_t out_dir_sz)
{
	if (!out_dir || out_dir_sz == 0u)
		return -EINVAL;
	out_dir[0] = '\0';

	/* 1. Explicit CLI override (fail fast if set and invalid) */
	if (override_dir && override_dir[0])
		return normalize_fn(override_dir, out_dir, out_dir_sz);

	/* 2. Explicit environment override (fail fast if set and invalid) */
	if (env_dir && env_dir[0])
		return normalize_fn(env_dir, out_dir, out_dir_sz);

	/* 3. Executable-relative candidates (no CWD probes) */
	char exe_buf[PATH_MAX];
	const char *ed = exe_dir;
	if (!ed || !ed[0]) {
		if (!current_exe_dir(exe_buf, sizeof(exe_buf)))
			return -ENOENT;
		ed = exe_buf;
	}

	size_t elen = stripped_len(ed);
	char clean_ed[PATH_MAX];
	if (elen >= sizeof(clean_ed))
		return -ENAMETOOLONG;
	memcpy(clean_ed, ed, elen);
	clean_ed[elen] = '\0';

	char cand[PATH_MAX];

	/* Installed: <prefix>/libexec/cinder -> <prefix>/<installed_rel> */
	static const char k_libexec[] = "/libexec/cinder";
	if (has_suffix(clean_ed, k_libexec)) {
		size_t plen = elen - strlen(k_libexec);
		const char *base = (plen == 0u) ? "/" : clean_ed;
		size_t blen = (plen == 0u) ? 1u : plen;
		if (join_path(cand, sizeof(cand), base, blen, installed_rel) &&
		    normalize_fn(cand, out_dir, out_dir_sz) == 0)
			return 0;
		return -ENOENT;
	}

	/* Installed bin: <prefix>/bin -> <prefix>/<installed_rel> */
	static const char k_bin[] = "/bin";
	if (has_suffix(clean_ed, k_bin)) {
		size_t plen = elen - strlen(k_bin);
		const char *base = (plen == 0u) ? "/" : clean_ed;
		size_t blen = (plen == 0u) ? 1u : plen;
		if (join_path(cand, sizeof(cand), base, blen, installed_rel) &&
		    normalize_fn(cand, out_dir, out_dir_sz) == 0)
			return 0;
		return -ENOENT;
	}

	/* In-tree build: <repo>/build -> <repo>/<intree_rel> */
	static const char k_build[] = "/build";
	if (has_suffix(clean_ed, k_build)) {
		size_t rlen = elen - strlen(k_build);
		if (rlen > 0u &&
		    join_path(cand, sizeof(cand), clean_ed, rlen, intree_rel) &&
		    normalize_fn(cand, out_dir, out_dir_sz) == 0)
			return 0;
		return -ENOENT;
	}

	/* In-tree subdir: <repo>/build/<subdir> -> <repo>/<intree_rel> */
	const char *last_slash = strrchr(clean_ed, '/');
	if (last_slash && last_slash > clean_ed) {
		size_t parent_len = (size_t)(last_slash - clean_ed);
		size_t kblen = strlen(k_build);
		if (parent_len > kblen &&
		    memcmp(clean_ed + parent_len - kblen, k_build, kblen) == 0) {
			size_t rlen = parent_len - kblen;
			if (rlen > 0u &&
			    join_path(cand, sizeof(cand), clean_ed, rlen, intree_rel) &&
			    normalize_fn(cand, out_dir, out_dir_sz) == 0)
				return 0;
		}
	}

	return -ENOENT;
}

int cinder_firmware_resolve_dir(const char *override_dir,
				const char *env_dir,
				const char *exe_dir,
				char *out_dir,
				size_t out_dir_sz)
{
	return resolve_firmware_dir_common(override_dir, env_dir, exe_dir,
					   "share/cinder/firmware/amdgpu",
					   "third_party/mac_linuxgpu/build/firmware/amdgpu",
					   normalize_candidate_dir,
					   out_dir, out_dir_sz);
}

int cinder_nvidia_firmware_resolve_dir(const char *override_dir,
				       const char *env_dir,
				       const char *exe_dir,
				       char *out_dir,
				       size_t out_dir_sz)
{
	return resolve_firmware_dir_common(override_dir, env_dir, exe_dir,
					   "share/cinder/firmware",
					   "third_party/macuda/cuda-shim/libtinynv/third_party/firmware",
					   normalize_nvidia_candidate_dir,
					   out_dir, out_dir_sz);
}

static int load_one_file(int dir_fd,
			 const char *entry_name,
			 const char *req_name,
			 cinder_fw_adopt_fn adopt_fn)
{
	int fd = openat(dir_fd, entry_name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
	if (fd < 0)
		return -errno;

	struct stat st;
	if (fstat(fd, &st) != 0) {
		int e = errno;
		close(fd);
		return -e;
	}
	if (!S_ISREG(st.st_mode)) {
		close(fd);
		return -EINVAL;
	}
	if (st.st_size < (off_t)CINDER_FW_MIN_BYTES) {
		close(fd);
		return -EINVAL;
	}
	if ((uint64_t)st.st_size > (uint64_t)CINDER_FW_MAX_BYTES) {
		close(fd);
		return -EFBIG;
	}

	size_t expected = (size_t)st.st_size;
	uint8_t *buf = (uint8_t *)malloc(expected);
	if (!buf) {
		close(fd);
		return -ENOMEM;
	}

	size_t got = 0u;
	while (got < expected) {
		ssize_t n = read(fd, buf + got, expected - got);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			int e = errno;
			free(buf);
			close(fd);
			return -e;
		}
		if (n == 0) {
			/* File shrank concurrently */
			free(buf);
			close(fd);
			return -EIO;
		}
		got += (size_t)n;
	}
	/* Verify EOF (reject concurrent growth) */
	uint8_t extra = 0;
	ssize_t tail;
	do {
		tail = read(fd, &extra, 1u);
	} while (tail < 0 && errno == EINTR);
	close(fd);
	if (tail != 0) {
		free(buf);
		return -EIO;
	}

	if (adopt_fn(req_name, buf, expected) != 0) {
		free(buf);
		return -EIO;
	}
	return 0;
}

static void walk_and_load_dir(int dir_fd,
			      const char *rel_prefix,
			      unsigned int depth,
			      cinder_fw_adopt_fn adopt_fn,
			      struct cinder_firmware_load_stats *stats)
{
	if (depth > CINDER_FW_MAX_DEPTH)
		return;

	int dup_fd = dup(dir_fd);
	if (dup_fd < 0) {
		stats->errs++;
		return;
	}
	(void)fcntl(dup_fd, F_SETFD, FD_CLOEXEC);
	DIR *d = fdopendir(dup_fd);
	if (!d) {
		close(dup_fd);
		stats->errs++;
		return;
	}

	struct dirent *de;
	while ((de = readdir(d)) != NULL) {
		if (de->d_name[0] == '.')
			continue;

		struct stat st;
		if (fstatat(dir_fd, de->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) {
			stats->skipped++;
			continue;
		}

		if (S_ISDIR(st.st_mode)) {
			if (depth >= CINDER_FW_MAX_DEPTH) {
				stats->skipped++;
				continue;
			}
			char next_prefix[512];
			int pn = rel_prefix[0]
				? snprintf(next_prefix, sizeof(next_prefix), "%s/%s", rel_prefix, de->d_name)
				: snprintf(next_prefix, sizeof(next_prefix), "%s", de->d_name);
			if (pn <= 0 || (size_t)pn >= sizeof(next_prefix)) {
				stats->errs++;
				continue;
			}
			int sub_fd = openat(dir_fd, de->d_name,
					    O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
			if (sub_fd < 0) {
				stats->errs++;
				continue;
			}
			walk_and_load_dir(sub_fd, next_prefix, depth + 1u, adopt_fn, stats);
			close(sub_fd);
			continue;
		}

		if (!S_ISREG(st.st_mode) || !ends_with_bin_ext(de->d_name)) {
			stats->skipped++;
			continue;
		}

		char req_name[640];
		int rn = rel_prefix[0]
			? snprintf(req_name, sizeof(req_name), "amdgpu/%s/%s", rel_prefix, de->d_name)
			: snprintf(req_name, sizeof(req_name), "amdgpu/%s", de->d_name);
		if (rn <= 0 || (size_t)rn >= sizeof(req_name)) {
			stats->errs++;
			continue;
		}

		int rc = load_one_file(dir_fd, de->d_name, req_name, adopt_fn);
		if (rc == 0) {
			stats->loaded++;
		} else {
			fprintf(stderr, "[cinder-fw] Failed loading %s: %s\n",
				req_name, strerror(-rc));
			stats->errs++;
		}
	}

	closedir(d);
}

int cinder_firmware_load_dir(const char *amdgpu_dir,
			     cinder_fw_adopt_fn adopt_fn,
			     struct cinder_firmware_load_stats *stats_out)
{
	struct cinder_firmware_load_stats local;
	memset(&local, 0, sizeof(local));
	if (stats_out)
		*stats_out = local;

	if (!amdgpu_dir || !amdgpu_dir[0] || !adopt_fn)
		return -EINVAL;

	int dir_fd = open(amdgpu_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
	if (dir_fd < 0)
		return -errno;

	snprintf(local.resolved_dir, sizeof(local.resolved_dir), "%s", amdgpu_dir);
	walk_and_load_dir(dir_fd, "", 0u, adopt_fn, &local);
	close(dir_fd);

	if (stats_out)
		*stats_out = local;

	if (local.errs > 0)
		return -EIO;
	if (local.loaded == 0u)
		return -ENOENT;
	return 0;
}

int cinder_firmware_load_default(const char *override_dir,
				 cinder_fw_adopt_fn adopt_fn,
				 struct cinder_firmware_load_stats *stats_out)
{
	if (stats_out)
		memset(stats_out, 0, sizeof(*stats_out));
	if (!adopt_fn)
		return -EINVAL;

	char dir[1024];
	const char *env_dir = getenv("CINDER_FIRMWARE_DIR");
	int rc = cinder_firmware_resolve_dir(override_dir, env_dir, NULL, dir, sizeof(dir));
	if (rc != 0)
		return rc;

	return cinder_firmware_load_dir(dir, adopt_fn, stats_out);
}
