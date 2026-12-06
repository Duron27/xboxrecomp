/* host_smb.h: smb:// paths read over the network, for hosts with no way to
 * mount a share (the PS4; later the 360). The PC mounts shares through the
 * desktop (gvfs, kio-fuse) and reads plain files instead (xiso.c
 * xf_resolve_game_path), so it does not use this.
 *
 * URLs: smb://[user@]server[:port]/share/path, %XX escapes allowed. Read
 * only. Passwords come from a credentials file, one share login per line:
 *
 *   server user password        (server as in the URL; '#' starts a comment)
 *
 * A server named *.local that the resolver does not know is looked up with
 * mDNS. Built with libsmb2 (RECOMP_HAVE_SMB2); without it every call fails
 * with ENOSYS. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HsmbFile HsmbFile;
typedef struct HsmbDir HsmbDir;

/* Whether `path` is an smb:// URL (any case). */
int hsmb_is_url(const char *path);
/* The credentials file (see above). Read on each new connection. */
void hsmb_set_credentials_file(const char *path);

HsmbFile *hsmb_open(const char *url);
/* Bytes read (fewer only at the end of the file), or -1 with errno. */
int64_t hsmb_pread(HsmbFile *f, void *buf, size_t n, uint64_t off);
uint64_t hsmb_size(const HsmbFile *f);
void hsmb_close(HsmbFile *f);

/* 0, or -1 with errno. mtime in seconds since 1970. Any out pointer may be NULL. */
int hsmb_stat(const char *url, uint64_t *size, int *isdir, int64_t *mtime);

HsmbDir *hsmb_opendir(const char *url);
/* 1 with the next entry's name ("." and ".." skipped), 0 at the end. */
int hsmb_readdir(HsmbDir *d, char *name, size_t n, int *isdir);
void hsmb_closedir(HsmbDir *d);

#ifdef __cplusplus
}
#endif
