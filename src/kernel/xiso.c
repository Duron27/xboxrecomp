/*
 * xiso.c - a game run straight from an Xbox disc image (XISO / XDVDFS).
 * See xiso.h for the idea; tools/xiso/xdvdfs.py for the format notes.
 *
 * Layout: the game partition starts at one of a few known bases; its sector
 * 32 holds "MICROSOFT*XBOX*MEDIA" and, at +0x14, the root directory's sector
 * and size. A directory is a run of sectors holding entries
 *   u16 left, u16 right, u32 sector, u32 size, u8 attributes, u8 name length,
 *   name
 * each 4-byte aligned. The entries form a binary tree, but within each sector
 * they also lie one after another, so a linear walk per sector reads them all
 * without trusting the tree links (as xdvdfs.py does). Names match ignoring
 * case, as the console's driver does.
 *
 * Built into the platform library (not the kernel's), since win32_compat.c's
 * ReadFile/GetFileSize/CloseHandle reach file descriptors through it too and
 * the platform library cannot call into the kernel's.
 */
#define _GNU_SOURCE
#include "xiso.h"

#ifdef XBOXRECOMP_HAS_XISO

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/sysmacros.h>
#include <sys/wait.h>
#include <unistd.h>
#include "../platform/orbis_stat_fix.h"
#include "../platform/host_smb.h"

extern char **environ;

#define XSECTOR 2048u
#define XMAGIC  "MICROSOFT*XBOX*MEDIA"
#define XATTR_DIR      0x10
#define XATTR_READONLY 0x01
#define XISO_MAX_IMAGES 4

static const uint64_t s_bases[] = {
    0x00000000ull, 0x0000FD90ull, 0x00030600ull, 0x0FD90000ull, 0x18300000ull,
};

typedef struct {
    char    *name;
    uint32_t sector, size;
    uint8_t  attr;
    uint64_t ino;
} XEnt;

typedef struct {
    uint32_t sector;
    XEnt    *e;
    int      n;
} XDirBlob;

typedef struct {
    char       path[PATH_MAX];
    size_t     plen;
    int        fd;              /* the mount's own descriptor, for directory reads */
    HsmbFile  *smb;             /* or, for an smb:// image, its network file */
    uint64_t   base;
    uint32_t   root_sector, root_size;
    struct stat st;             /* the image file's, for times */
    dev_t      dev;             /* synthesized, so no disc file shares a host file's dev/ino */
    XDirBlob  *dirs;
    int        ndirs, capdirs;
} XImage;

static XImage s_img[XISO_MAX_IMAGES];
static int    s_nimg;
static pthread_mutex_t s_lock = PTHREAD_MUTEX_INITIALIZER;

/* An fd opened inside an image: where its bytes are and where it is. */
typedef struct {
    uint8_t  used, isdir;
    XImage  *im;
    uint64_t start, size, pos;
    struct stat st;
} XFd;
static XFd  *s_fds;
static int   s_nfds;

/* ---------------------------------------------------------------- image */

/* An image's bytes: from its file, or over the network (host_smb.c). */
static ssize_t src_pread(int fd, HsmbFile *smb, void *buf, size_t n, uint64_t off)
{
    if (smb)
        return (ssize_t)hsmb_pread(smb, buf, n, off);
    return pread(fd, buf, n, (off_t)off);
}

static ssize_t img_pread(XImage *im, void *buf, size_t n, uint64_t off)
{
    return src_pread(im->fd, im->smb, buf, n, off);
}

static int find_base(int fd, HsmbFile *smb, uint64_t *base)
{
    char m[sizeof XMAGIC - 1];
    size_t i;
    for (i = 0; i < sizeof s_bases / sizeof s_bases[0]; i++)
        if (src_pread(fd, smb, m, sizeof m, s_bases[i] + 32 * XSECTOR) == (ssize_t)sizeof m
                && !memcmp(m, XMAGIC, sizeof m)) {
            *base = s_bases[i];
            return 1;
        }
    return 0;
}

int xiso_is_image(const char *path)
{
    struct stat st;
    uint64_t base;
    int fd, ok;
    if (hsmb_is_url(path)) {
        uint64_t sz;
        int isdir;
        HsmbFile *f;
        if (hsmb_stat(path, &sz, &isdir, NULL) != 0 || isdir || !(f = hsmb_open(path)))
            return 0;
        ok = find_base(-1, f, &base);
        hsmb_close(f);
        return ok;
    }
    if (!path || stat(path, &st) != 0 || !S_ISREG(st.st_mode))
        return 0;
    if ((fd = open(path, O_RDONLY | O_CLOEXEC)) < 0)
        return 0;
    ok = find_base(fd, NULL, &base);
    close(fd);
    return ok;
}

/* The mounted image `path` names or lies in; *rest gets what follows it
 * (no leading '/'). Caller holds s_lock. */
static XImage *image_for(const char *path, const char **rest)
{
    int i;
    if (!path)
        return NULL;
    for (i = 0; i < s_nimg; i++) {
        XImage *im = &s_img[i];
        if (!strncmp(path, im->path, im->plen)
                && (path[im->plen] == 0 || path[im->plen] == '/')) {
            const char *r = path + im->plen;
            while (*r == '/') r++;
            if (rest) *rest = r;
            return im;
        }
    }
    return NULL;
}

int xiso_mount(const char *path)
{
    char p[PATH_MAX];
    size_t len;
    unsigned char desc[0x1C];
    XImage *im;
    int fd;

    if (!path || (len = strlen(path)) == 0 || len >= sizeof p) {
        errno = EINVAL;
        return -1;
    }
    memcpy(p, path, len + 1);
    while (len > 1 && p[len - 1] == '/')
        p[--len] = 0;

    pthread_mutex_lock(&s_lock);
    for (int i = 0; i < s_nimg; i++)
        if (!strcmp(s_img[i].path, p)) {
            pthread_mutex_unlock(&s_lock);
            return 0;
        }
    if (s_nimg >= XISO_MAX_IMAGES) {
        pthread_mutex_unlock(&s_lock);
        errno = ENFILE;
        return -1;
    }
    im = &s_img[s_nimg];
    memset(im, 0, sizeof *im);
    if (hsmb_is_url(p)) {
        /* Over the network: no descriptor; the stat is made up. */
        int64_t mt = 0;
        fd = -1;
        if (!(im->smb = hsmb_open(p))) {
            int e = errno;
            pthread_mutex_unlock(&s_lock);
            errno = e;
            return -1;
        }
        hsmb_stat(p, NULL, NULL, &mt);
        im->st.st_mode = S_IFREG | 0444;
        im->st.st_size = (off_t)hsmb_size(im->smb);
        im->st.st_nlink = 1;
        im->st.st_mtime = im->st.st_ctime = im->st.st_atime = (time_t)mt;
    } else if ((fd = open(p, O_RDONLY | O_CLOEXEC)) < 0 || fstat(fd, &im->st) != 0) {
        int e = errno;
        if (fd >= 0) close(fd);
        pthread_mutex_unlock(&s_lock);
        errno = e;
        return -1;
    }
    if (!find_base(fd, im->smb, &im->base)
            || src_pread(fd, im->smb, desc, sizeof desc, im->base + 32 * XSECTOR) != (ssize_t)sizeof desc) {
        if (fd >= 0) close(fd);
        if (im->smb) hsmb_close(im->smb);
        im->smb = NULL;
        pthread_mutex_unlock(&s_lock);
        errno = EINVAL;
        return -1;
    }
    im->root_sector = (uint32_t)desc[0x14] | (uint32_t)desc[0x15] << 8
                    | (uint32_t)desc[0x16] << 16 | (uint32_t)desc[0x17] << 24;
    im->root_size   = (uint32_t)desc[0x18] | (uint32_t)desc[0x19] << 8
                    | (uint32_t)desc[0x1A] << 16 | (uint32_t)desc[0x1B] << 24;
    im->fd = fd;
    memcpy(im->path, p, len + 1);
    im->plen = len;
    im->dev = makedev(0x7150, (unsigned)s_nimg);
    s_nimg++;
    pthread_mutex_unlock(&s_lock);
    fprintf(stderr, "[xiso] mounted %s (game partition at 0x%llX, root sector %u, %u bytes)\n",
            p, (unsigned long long)im->base, im->root_sector, im->root_size);
    return 0;
}

int xiso_owns(const char *host_path)
{
    int r;
    if (!s_nimg)
        return 0;
    pthread_mutex_lock(&s_lock);
    r = image_for(host_path, NULL) != NULL;
    pthread_mutex_unlock(&s_lock);
    return r;
}

/* A directory's entries, parsed once and kept. Caller holds s_lock. */
static XDirBlob *dir_blob(XImage *im, uint32_t sector, uint32_t size)
{
    unsigned char *data;
    XDirBlob *b;
    int i, cap = 0;

    for (i = 0; i < im->ndirs; i++)
        if (im->dirs[i].sector == sector)
            return &im->dirs[i];
    if (im->ndirs == im->capdirs) {
        int nc = im->capdirs ? im->capdirs * 2 : 64;
        XDirBlob *nd = realloc(im->dirs, (size_t)nc * sizeof *nd);
        if (!nd) return NULL;
        im->dirs = nd;
        im->capdirs = nc;
    }
    b = &im->dirs[im->ndirs];
    memset(b, 0, sizeof *b);
    b->sector = sector;
    if (size) {
        if (!(data = malloc(size)))
            return NULL;
        if (img_pread(im, data, size, im->base + (uint64_t)sector * XSECTOR) != (ssize_t)size) {
            free(data);
            return NULL;
        }
        for (uint32_t s = 0; s < size; s += XSECTOR) {
            uint32_t end = size - s < XSECTOR ? size - s : XSECTOR, off = 0;
            while (off + 0x0E <= end) {
                const unsigned char *e = data + s + off;
                uint16_t l = (uint16_t)(e[0] | e[1] << 8), r = (uint16_t)(e[2] | e[3] << 8);
                uint8_t nlen = e[0x0D];
                if ((l == 0xFFFF && r == 0xFFFF) || nlen == 0 || off + 0x0E + nlen > end)
                    break;
                if (b->n == cap) {
                    int nc = cap ? cap * 2 : 16;
                    XEnt *ne = realloc(b->e, (size_t)nc * sizeof *ne);
                    if (!ne) break;
                    b->e = ne;
                    cap = nc;
                }
                {
                    XEnt *x = &b->e[b->n];
                    x->sector = (uint32_t)e[4] | (uint32_t)e[5] << 8 | (uint32_t)e[6] << 16 | (uint32_t)e[7] << 24;
                    x->size   = (uint32_t)e[8] | (uint32_t)e[9] << 8 | (uint32_t)e[10] << 16 | (uint32_t)e[11] << 24;
                    x->attr   = e[0x0C];
                    x->name   = strndup((const char *)e + 0x0E, nlen);
                    /* Unique per entry: where it sits in its directory. */
                    x->ino    = ((uint64_t)sector << 24) + s + off + 2;
                    if (x->name) b->n++;
                }
                off = (off + 0x0E + nlen + 3) & ~3u;
            }
        }
        free(data);
    }
    im->ndirs++;
    return b;
}

/* Resolves `rest` in the image. 0 and *out on success, else an errno. */
static int lookup(XImage *im, const char *rest, XEnt *out)
{
    XEnt cur = { NULL, im->root_sector, im->root_size, XATTR_DIR, 1 };
    const char *p = rest;
    char comp[256];

    while (*p) {
        size_t n = strcspn(p, "/");
        XDirBlob *b;
        int i, hit = -1;
        if (n == 0) { p++; continue; }
        if (n >= sizeof comp)
            return ENAMETOOLONG;
        memcpy(comp, p, n);
        comp[n] = 0;
        p += n;
        if (!strcmp(comp, "."))
            continue;
        if (!(cur.attr & XATTR_DIR))
            return ENOTDIR;
        if (!(b = dir_blob(im, cur.sector, cur.size)))
            return EIO;
        for (i = 0; i < b->n; i++)
            if (!strcasecmp(b->e[i].name, comp)) { hit = i; break; }
        if (hit < 0)
            return ENOENT;
        cur = b->e[hit];
    }
    *out = cur;
    return 0;
}

static void fill_stat(const XImage *im, const XEnt *x, struct stat *st)
{
    int dir = (x->attr & XATTR_DIR) != 0;
    memset(st, 0, sizeof *st);
    st->st_dev   = im->dev;
    st->st_ino   = (ino_t)x->ino;
    st->st_mode  = dir ? (S_IFDIR | 0755) : (S_IFREG | 0644);
    if (x->attr & XATTR_READONLY)
        st->st_mode &= ~(mode_t)0222;
    st->st_nlink = 1;
    st->st_uid   = im->st.st_uid;
    st->st_gid   = im->st.st_gid;
    st->st_size  = dir ? 0 : (off_t)x->size;
    st->st_blksize = XSECTOR;
    st->st_blocks  = ((off_t)x->size + 511) / 512;
    st->st_atim  = im->st.st_atim;
    st->st_mtim  = im->st.st_mtim;
    st->st_ctim  = im->st.st_ctim;
}

/* ---------------------------------------------------------------- POSIX stand-ins */

int xf_stat(const char *path, struct stat *st)
{
    XImage *im;
    const char *rest;
    XEnt x;
    int e;
    if (!s_nimg)
        return stat(path, st);
    pthread_mutex_lock(&s_lock);
    if (!(im = image_for(path, &rest))) {
        pthread_mutex_unlock(&s_lock);
        return stat(path, st);
    }
    e = lookup(im, rest, &x);
    if (!e) fill_stat(im, &x, st);
    pthread_mutex_unlock(&s_lock);
    if (e) { errno = e; return -1; }
    return 0;
}

static XFd *fd_slot(int fd, int grow)
{
    if (fd < 0)
        return NULL;
    if (fd >= s_nfds) {
        int n;
        XFd *nf;
        if (!grow) return NULL;
        n = s_nfds ? s_nfds : 256;
        while (n <= fd) n *= 2;
        if (!(nf = realloc(s_fds, (size_t)n * sizeof *nf)))
            return NULL;
        memset(nf + s_nfds, 0, (size_t)(n - s_nfds) * sizeof *nf);
        s_fds = nf;
        s_nfds = n;
    }
    return &s_fds[fd];
}

/* A readable local file to hold a descriptor for a file inside an image on
 * a share: <Xbox root>/System/xiso-standin, made empty once. */
static int open_standin(void)
{
    char p[PATH_MAX];
    const char *root = getenv("RECOMP_XBOX_ROOT");
    int fd;
    snprintf(p, sizeof p, "%s/System/xiso-standin", root && *root ? root : ".");
    fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0 && (fd = open(p, O_RDWR | O_CREAT | O_CLOEXEC, 0644)) >= 0) {
        close(fd);
        fd = open(p, O_RDONLY | O_CLOEXEC);
    }
    return fd;
}

int xf_open(const char *path, int flags, ...)
{
    XImage *im;
    const char *rest;
    XEnt x;
    int e, fd, acc = flags & O_ACCMODE;
    mode_t mode = 0;

    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    if (!s_nimg)
        return open(path, flags, mode);
    pthread_mutex_lock(&s_lock);
    if (!(im = image_for(path, &rest))) {
        pthread_mutex_unlock(&s_lock);
        return open(path, flags, mode);
    }
    e = lookup(im, rest, &x);
    if (e == ENOENT && (flags & O_CREAT))
        e = EROFS;                          /* a new file on a disc */
    else if (!e && (flags & O_CREAT) && (flags & O_EXCL))
        e = EEXIST;
    else if (!e && (acc != O_RDONLY || (flags & O_TRUNC)))
        e = (x.attr & XATTR_DIR) && acc != O_RDONLY ? EISDIR : EROFS;
    else if (!e && (flags & O_DIRECTORY) && !(x.attr & XATTR_DIR))
        e = ENOTDIR;
    if (e) {
        pthread_mutex_unlock(&s_lock);
        errno = e;
        return -1;
    }
    /* A descriptor of its own (the image, again), so the handle layer has a
     * real fd to keep, close and hand to fstatvfs. An image on a share has
     * no file here: a stand-in does (reads go to the image, not to it). */
    fd = im->smb ? open_standin() : open(im->path, O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        XFd *s = fd_slot(fd, 1);
        if (!s) {
            close(fd);
            pthread_mutex_unlock(&s_lock);
            errno = ENOMEM;
            return -1;
        }
        s->used  = 1;
        s->im    = im;
        s->isdir = (x.attr & XATTR_DIR) != 0;
        s->start = im->base + (uint64_t)x.sector * XSECTOR;
        s->size  = s->isdir ? 0 : x.size;
        s->pos   = 0;
        fill_stat(im, &x, &s->st);
    }
    pthread_mutex_unlock(&s_lock);
    return fd;
}

int xf_fstat(int fd, struct stat *st)
{
    XFd *s;
    if (!s_nimg)
        return fstat(fd, st);
    pthread_mutex_lock(&s_lock);
    s = fd_slot(fd, 0);
    if (s && s->used) {
        *st = s->st;
        pthread_mutex_unlock(&s_lock);
        return 0;
    }
    pthread_mutex_unlock(&s_lock);
    return fstat(fd, st);
}

off_t xf_lseek(int fd, off_t off, int whence)
{
    XFd *s;
    int64_t np;
    if (!s_nimg)
        return lseek(fd, off, whence);
    pthread_mutex_lock(&s_lock);
    s = fd_slot(fd, 0);
    if (!s || !s->used) {
        pthread_mutex_unlock(&s_lock);
        return lseek(fd, off, whence);
    }
    switch (whence) {
    case SEEK_SET: np = off; break;
    case SEEK_CUR: np = (int64_t)s->pos + off; break;
    case SEEK_END: np = (int64_t)s->size + off; break;
    default:       np = -1; break;
    }
    if (np < 0) {
        pthread_mutex_unlock(&s_lock);
        errno = EINVAL;
        return -1;
    }
    s->pos = (uint64_t)np;
    pthread_mutex_unlock(&s_lock);
    return (off_t)np;
}

ssize_t xf_read(int fd, void *buf, size_t n)
{
    XFd *s;
    XImage *im;
    uint64_t start, size, pos;
    ssize_t got;
    if (!s_nimg)
        return read(fd, buf, n);
    pthread_mutex_lock(&s_lock);
    s = fd_slot(fd, 0);
    if (!s || !s->used) {
        pthread_mutex_unlock(&s_lock);
        return read(fd, buf, n);
    }
    if (s->isdir) {
        pthread_mutex_unlock(&s_lock);
        errno = EISDIR;
        return -1;
    }
    start = s->start; size = s->size; pos = s->pos; im = s->im;
    pthread_mutex_unlock(&s_lock);

    if (pos >= size)
        return 0;
    if (n > size - pos)
        n = (size_t)(size - pos);
    got = im && im->smb ? img_pread(im, buf, n, start + pos) : pread(fd, buf, n, (off_t)(start + pos));
    if (got > 0) {
        pthread_mutex_lock(&s_lock);
        if ((s = fd_slot(fd, 0)) && s->used)
            s->pos = pos + (uint64_t)got;
        pthread_mutex_unlock(&s_lock);
    }
    return got;
}

void xf_forget(int fd)
{
    XFd *s;
    if (!s_nimg || fd < 0)
        return;
    pthread_mutex_lock(&s_lock);
    if ((s = fd_slot(fd, 0)))
        s->used = 0;
    pthread_mutex_unlock(&s_lock);
}

/* ---------------------------------------------------------------- directories */

struct XfDir {
    DIR          *host;     /* not in an image */
    /* In one: its parsed entries, kept for the run. Not the XDirBlob: those
     * sit in an array that moves as it grows, and a listing still open when
     * the 65th directory was parsed read the old copy, freed. */
    const XEnt   *e;
    int           n;
    int           next;
    struct dirent de;
};

XfDir *xf_opendir(const char *path)
{
    XfDir *d = calloc(1, sizeof *d);
    XImage *im = NULL;
    const char *rest;
    XEnt x;
    int e = 0;
    if (!d) return NULL;
    if (s_nimg) {
        pthread_mutex_lock(&s_lock);
        if ((im = image_for(path, &rest)) != NULL) {
            e = lookup(im, rest, &x);
            if (!e && !(x.attr & XATTR_DIR))
                e = ENOTDIR;
            if (!e) {
                const XDirBlob *b = dir_blob(im, x.sector, x.size);
                if (b) {
                    d->e = b->e;
                    d->n = b->n;
                } else
                    e = EIO;
            }
        }
        pthread_mutex_unlock(&s_lock);
    }
    if (!im && !(d->host = opendir(path)))
        e = errno ? errno : ENOENT;
    if (e) {
        free(d);
        errno = e;
        return NULL;
    }
    return d;
}

struct dirent *xf_readdir(XfDir *d)
{
    const XEnt *x;
    if (!d) return NULL;
    if (d->host)
        return readdir(d->host);
    if (d->next >= d->n)
        return NULL;
    x = &d->e[d->next++];
    memset(&d->de, 0, sizeof d->de);
#ifdef __ORBIS__
    /* OpenOrbis's musl bits/dirent.h names the field d_fileno while dirent.h
     * defines d_fileno -> d_ino. */
#ifdef d_fileno
#undef d_fileno
#endif
    d->de.d_fileno = (unsigned int)x->ino;
#else
    d->de.d_ino  = (ino_t)x->ino;
#endif
    d->de.d_type = (x->attr & XATTR_DIR) ? DT_DIR : DT_REG;
    snprintf(d->de.d_name, sizeof d->de.d_name, "%s", x->name);
    return &d->de;
}

void xf_closedir(XfDir *d)
{
    if (!d) return;
    if (d->host) closedir(d->host);
    free(d);
}

int xf_load(const char *path, unsigned char **data, size_t *size)
{
    struct stat st;
    unsigned char *buf;
    size_t got = 0;
    int fd = xf_open(path, O_RDONLY);
    if (fd < 0)
        return -1;
    if (xf_fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)
            || !(buf = malloc(st.st_size ? (size_t)st.st_size : 1))) {
        xf_forget(fd);
        close(fd);
        return -1;
    }
    while (got < (size_t)st.st_size) {
        ssize_t n = xf_read(fd, buf + got, (size_t)st.st_size - got);
        if (n <= 0) break;
        got += (size_t)n;
    }
    xf_forget(fd);
    close(fd);
    if (got != (size_t)st.st_size) {
        free(buf);
        errno = EIO;
        return -1;
    }
    *data = buf;
    *size = got;
    return 0;
}

/* ---------------------------------------------------------------- network shares */

/* Where gvfs mounts: $XDG_RUNTIME_DIR/gvfs, else /run/user/<uid>/gvfs.
 * RECOMP_GVFS_DIR overrides it (tests). */
static void gvfs_root(char *out, size_t n)
{
    const char *ov = getenv("RECOMP_GVFS_DIR"), *rt = getenv("XDG_RUNTIME_DIR");
    if (ov && *ov) snprintf(out, n, "%s", ov);
    else if (rt && *rt) snprintf(out, n, "%s/gvfs", rt);
    else snprintf(out, n, "/run/user/%u/gvfs", (unsigned)getuid());
}

/* Whether a gvfs entry name ("smb-share:server=nas,share=games,user=bob")
 * is server/share, ignoring case. */
static int gvfs_entry_matches(const char *name, const char *server, const char *share)
{
    char buf[512], *tok, *save = NULL;
    int sv = 0, sh = 0;
    if (strncasecmp(name, "smb-share:", 10) != 0)
        return 0;
    snprintf(buf, sizeof buf, "%s", name + 10);
    for (tok = strtok_r(buf, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        if (!strncasecmp(tok, "server=", 7) && !strcasecmp(tok + 7, server)) sv = 1;
        if (!strncasecmp(tok, "share=", 6) && !strcasecmp(tok + 6, share)) sh = 1;
    }
    return sv && sh;
}

static int gvfs_find(const char *server, const char *share, char *out, size_t n)
{
    char root[PATH_MAX];
    DIR *d;
    struct dirent *e;
    int found = 0;
    gvfs_root(root, sizeof root);
    if (!(d = opendir(root)))
        return 0;
    while ((e = readdir(d)) != NULL)
        if (gvfs_entry_matches(e->d_name, server, share)) {
            snprintf(out, n, "%s/%s", root, e->d_name);
            found = 1;
            break;
        }
    closedir(d);
    return found;
}

static int on_path(const char *prog)
{
    const char *path = getenv("PATH");
    char buf[PATH_MAX];
    while (path && *path) {
        size_t n = strcspn(path, ":");
        if (n && snprintf(buf, sizeof buf, "%.*s/%s", (int)n, path, prog) < (int)sizeof buf
                && access(buf, X_OK) == 0)
            return 1;
        path += n;
        if (*path == ':') path++;
    }
    return 0;
}

/* gio mount smb://[user@]server/share: argv, no shell. 0 when it exited 0. */
static int gio_mount(const char *url)
{
    char *argv[] = { (char *)"gio", (char *)"mount", (char *)url, NULL };
    pid_t pid;
    int status;
    if (posix_spawnp(&pid, "gio", NULL, NULL, argv, environ) != 0)
        return -1;
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR) return -1;
    return WIFEXITED(status) && WEXITSTATUS(status) == 0 ? 0 : -1;
}

static int hexval(int c)
{
    if (c >= '0' && c <= '9') return c - '0';
    c = tolower(c);
    return c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
}

/* Percent-encodes what a URL component may not carry as is (gio wants
 * smb://server/my%20games, not a raw space). */
static void url_escape(const char *in, char *out, size_t n)
{
    static const char hex[] = "0123456789ABCDEF";
    size_t k = 0;
    for (; *in && k + 4 < n; in++) {
        unsigned char c = (unsigned char)*in;
        if (isalnum(c) || strchr("-._~;$", c)) out[k++] = (char)c;
        else { out[k++] = '%'; out[k++] = hex[c >> 4]; out[k++] = hex[c & 15]; }
    }
    out[k] = 0;
}

int xf_resolve_game_path(const char *in, char *out, size_t n)
{
    char buf[PATH_MAX], user[128] = "", server[256], share[256], rest[PATH_MAX], url[1024], mnt[PATH_MAX];
    const char *p;
    char *w, *s;
    int is_url;
    size_t k;

    if (!in || !out || !n)
        return -1;
    is_url = !strncasecmp(in, "smb://", 6);
#ifdef RECOMP_HAVE_SMB2
    /* No desktop to mount the share (the PS4): host_smb.c reads it as is. */
    if (is_url) {
        if (snprintf(out, n, "%s", in) >= (int)n) return -1;
        return 0;
    }
#endif
    if (!is_url && !(in[0] == '\\' && in[1] == '\\')) {
        if (snprintf(out, n, "%s", in) >= (int)n) return -1;
        return 0;
    }
    /* server/share/rest with '/' separators; %XX decoded in a URL. */
    p = in + (is_url ? 6 : 2);
    for (w = buf, k = 0; *p && k + 1 < sizeof buf; p++) {
        char c = *p;
        if (c == '\\') c = '/';
        if (is_url && c == '%' && hexval(p[1]) >= 0 && hexval(p[2]) >= 0) {
            c = (char)(hexval(p[1]) * 16 + hexval(p[2]));
            p += 2;
        }
        w[k++] = c;
    }
    w[k] = 0;
    /* user@ (or domain;user@) before the server, URL form only. */
    s = buf;
    if (is_url) {
        char *at = strchr(buf, '@'), *sl = strchr(buf, '/');
        if (at && (!sl || at < sl)) {
            *at = 0;
            snprintf(user, sizeof user, "%s", buf);
            s = at + 1;
        }
    }
    k = strcspn(s, "/");
    if (!k || k >= sizeof server) goto bad;
    memcpy(server, s, k); server[k] = 0;
    s += k;
    while (*s == '/') s++;
    k = strcspn(s, "/");
    if (!k || k >= sizeof share) goto bad;
    memcpy(share, s, k); share[k] = 0;
    s += k;
    while (*s == '/') s++;
    snprintf(rest, sizeof rest, "%s", s);
    k = strlen(rest);
    while (k && rest[k - 1] == '/') rest[--k] = 0;
    { char *colon = strchr(server, ':'); if (colon) *colon = 0; }   /* a port: gvfs names drop it */

    if (!gvfs_find(server, share, mnt, sizeof mnt)) {
        char eu[384], es[768], esh[768];
        url_escape(user, eu, sizeof eu);
        url_escape(server, es, sizeof es);
        url_escape(share, esh, sizeof esh);
        if (user[0]) snprintf(url, sizeof url, "smb://%s@%s/%s", eu, es, esh);
        else snprintf(url, sizeof url, "smb://%s/%s", es, esh);
        if (!on_path("gio")) {
            fprintf(stderr, "[share] %s is not mounted, and there is no 'gio' (GNOME gvfs) to "
                            "mount it: mount the share yourself and give its local path\n", url);
            return -1;
        }
        fprintf(stderr, "[share] mounting %s with gio\n", url);
        if (gio_mount(url) != 0 || !gvfs_find(server, share, mnt, sizeof mnt)) {
            fprintf(stderr, "[share] could not mount %s (gio mount failed, or gvfs shows no "
                            "smb-share:server=%s,share=%s): check the address and credentials "
                            "(try 'gio mount %s' in a terminal)\n", url, server, share, url);
            return -1;
        }
    }
    if ((rest[0] ? snprintf(out, n, "%s/%s", mnt, rest) : snprintf(out, n, "%s", mnt)) >= (int)n)
        return -1;
    fprintf(stderr, "[share] %s -> %s\n", in, out);
    return 0;
bad:
    fprintf(stderr, "[share] %s: expected smb://server/share/path or \\\\server\\share\\path\n", in);
    return -1;
}

#endif /* XBOXRECOMP_HAS_XISO */
