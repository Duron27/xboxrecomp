/*
 * xiso.h - a game run straight from an Xbox disc image (XISO / XDVDFS).
 *
 * The disc is the title's D: (\Device\CdRom0). Here an image is "mounted" by
 * its host path, and every host path under it -- "<image>.iso/Data/x.bin" --
 * is answered from the image's directory tree instead of the host file
 * system. The file layer (kernel_file.c, kernel_path.c) reaches the host
 * through the xf_* wrappers below, which pass every other path straight to
 * POSIX. A file opened inside the image is a fresh open() of the image
 * itself, with its start sector and size kept beside the fd, so the
 * fd-based plumbing (handles, lseek, read, fstat) carries on unchanged.
 * Read only, as the disc is.
 *
 * POSIX hosts only (Linux PC); the 360 and Windows builds compile it out.
 */
#ifndef XBOXRECOMP_XISO_H
#define XBOXRECOMP_XISO_H

#if !defined(_WIN32) && !defined(__XSDK__)
#define XBOXRECOMP_HAS_XISO 1

#include <dirent.h>
#include <stddef.h>
#include <sys/stat.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when path names a regular file holding an XDVDFS image. */
int xiso_is_image(const char *path);
/* Mounts the image at path (idempotent); 0 on success, -1 with errno. */
int xiso_mount(const char *path);
/* 1 when host_path is a mounted image or lies inside one. */
int xiso_owns(const char *host_path);

/* POSIX stand-ins: inside a mounted image they answer from it, elsewhere
 * they are the POSIX calls themselves. */
int     xf_stat(const char *path, struct stat *st);
int     xf_open(const char *path, int flags, ...);
int     xf_fstat(int fd, struct stat *st);
off_t   xf_lseek(int fd, off_t off, int whence);
ssize_t xf_read(int fd, void *buf, size_t n);
/* Before an fd from xf_open is closed (or handed back by its handle). */
void    xf_forget(int fd);

typedef struct XfDir XfDir;
XfDir         *xf_opendir(const char *path);
struct dirent *xf_readdir(XfDir *d);
void           xf_closedir(XfDir *d);

/* Reads a whole file (in an image or not) into malloc'd memory. */
int xf_load(const char *path, unsigned char **data, size_t *size);

/* A game path the user gave, made into a host path: smb://server/share/...
 * and \\server\share\... are mounted through gio (GNOME gvfs) and become
 * /run/user/<uid>/gvfs/smb-share:server=...,share=.../...; anything else is
 * copied as is. 0 on success. */
int xf_resolve_game_path(const char *in, char *out, size_t n);

#ifdef __cplusplus
}
#endif

#else  /* no XISO: plain POSIX (or nothing, on Windows) */
#define xf_stat     stat
#define xf_open     open
#define xf_fstat    fstat
#define xf_lseek    lseek
#define xf_read     read
#define xf_forget(fd) ((void)(fd))
#define XfDir       DIR
#define xf_opendir  opendir
#define xf_readdir  readdir
#define xf_closedir closedir
#define xiso_owns(p) ((void)(p), 0)
#include <stdio.h>
/* Windows opens \\server\share paths itself; elsewhere a path is a path. */
static inline int xf_resolve_game_path(const char *in, char *out, size_t n)
{
    return (in && out && n && snprintf(out, n, "%s", in) < (int)n) ? 0 : -1;
}
#endif

#endif
