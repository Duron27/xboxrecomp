/*
 * orbis_stat_fix.h - FreeBSD 9 kernel struct stat translation for OpenOrbis (PS4).
 *
 * The PS4 kernel populates a FreeBSD 9 struct stat (16-bit st_mode and
 * st_nlink), whereas OpenOrbis's <bits/alltypes.h> declares mode_t as 32-bit.
 * Every field after st_mode is therefore misaligned in user-space struct stat
 * (in particular st_size reads st_blocks, making sparse files such as the
 * Xbox partition images report size 0).  In addition, OpenOrbis's lstat()
 * forwards to a stubbed fstatat() that always fails with ENOSYS.
 *
 * Redirecting stat/fstat/lstat calls through a kernel-layout temporary buffer
 * fixes every call site in xboxrecomp without overriding the global libc
 * symbols (so embedders such as Theseus that also wrap stat() are unaffected).
 */
#ifndef XBOXRECOMP_ORBIS_STAT_FIX_H
#define XBOXRECOMP_ORBIS_STAT_FIX_H

#if defined(__ORBIS__)

#include <stdint.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>

#ifdef __cplusplus
extern "C" {
#endif

struct xbox_ps4_kernel_stat {
    uint32_t st_dev;
    uint32_t st_ino;
    uint16_t st_mode;
    uint16_t st_nlink;
    uint32_t st_uid;
    uint32_t st_gid;
    uint32_t st_rdev;
    struct timespec st_atim;
    struct timespec st_mtim;
    struct timespec st_ctim;
    int64_t  st_size;
    int64_t  st_blocks;
    uint32_t st_blksize;
    uint32_t st_flags;
    uint32_t st_gen;
    int32_t  st_lspare;
    struct timespec st_birthtim;
    uint8_t  pad[16];
};

static inline void xbox_orbis_stat_from_kernel(
    const struct xbox_ps4_kernel_stat *k, struct stat *st)
{
    memset(st, 0, sizeof(*st));
    st->st_dev      = k->st_dev;
    st->st_ino      = k->st_ino;
    st->st_mode     = k->st_mode;
    st->st_nlink    = k->st_nlink;
    st->st_uid      = k->st_uid;
    st->st_gid      = k->st_gid;
    st->st_rdev     = k->st_rdev;
    st->st_atim     = k->st_atim;
    st->st_mtim     = k->st_mtim;
    st->st_ctim     = k->st_ctim;
    st->st_size     = (off_t)k->st_size;
    st->st_blocks   = (blkcnt_t)k->st_blocks;
    st->st_blksize  = (blksize_t)k->st_blksize;
    st->st_flags    = k->st_flags;
    st->st_gen      = k->st_gen;
    st->st_birthtim = k->st_birthtim;
}

static inline int xbox_orbis_stat(const char *path, struct stat *st)
{
    struct xbox_ps4_kernel_stat k;
    int r = (stat)(path, (struct stat *)&k);
    if (r == 0)
        xbox_orbis_stat_from_kernel(&k, st);
    return r;
}

static inline int xbox_orbis_fstat(int fd, struct stat *st)
{
    struct xbox_ps4_kernel_stat k;
    int r = (fstat)(fd, (struct stat *)&k);
    if (r == 0)
        xbox_orbis_stat_from_kernel(&k, st);
    return r;
}

static inline int xbox_orbis_lstat(const char *path, struct stat *st)
{
    /* OpenOrbis's lstat() calls an unimplemented fstatat() stub (ENOSYS);
     * PS4 app data filesystems do not carry symlinks, so stat() matches. */
    return xbox_orbis_stat(path, st);
}

#ifdef __cplusplus
}
#endif

#ifndef stat
#define stat(p, s)  xbox_orbis_stat((p), (s))
#endif
#ifndef fstat
#define fstat(f, s) xbox_orbis_fstat((f), (s))
#endif
#ifndef lstat
#define lstat(p, s) xbox_orbis_lstat((p), (s))
#endif

#endif /* __ORBIS__ */
#endif /* XBOXRECOMP_ORBIS_STAT_FIX_H */
