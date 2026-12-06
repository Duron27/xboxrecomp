/* host_smb.c: smb:// paths over libsmb2 (host_smb.h). */
#include "host_smb.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

int hsmb_is_url(const char *path)
{
    return path && !strncasecmp(path, "smb://", 6);
}

#ifndef RECOMP_HAVE_SMB2

void hsmb_set_credentials_file(const char *path) { (void)path; }
HsmbFile *hsmb_open(const char *url) { (void)url; errno = ENOSYS; return NULL; }
int64_t hsmb_pread(HsmbFile *f, void *buf, size_t n, uint64_t off)
{ (void)f; (void)buf; (void)n; (void)off; errno = ENOSYS; return -1; }
uint64_t hsmb_size(const HsmbFile *f) { (void)f; return 0; }
void hsmb_close(HsmbFile *f) { (void)f; }
int hsmb_stat(const char *url, uint64_t *size, int *isdir, int64_t *mtime)
{ (void)url; (void)size; (void)isdir; (void)mtime; errno = ENOSYS; return -1; }
HsmbDir *hsmb_opendir(const char *url) { (void)url; errno = ENOSYS; return NULL; }
int hsmb_readdir(HsmbDir *d, char *name, size_t n, int *isdir)
{ (void)d; (void)name; (void)n; (void)isdir; return 0; }
void hsmb_closedir(HsmbDir *d) { (void)d; }

#else

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <sys/socket.h>
#include <unistd.h>
#include <smb2/smb2.h>
#include <smb2/libsmb2.h>

/* ------------------------------------------------------------------ URLs */

typedef struct {
    char user[128], server[256], share[256], path[1024];
} Url;

static int hexv(int c)
{
    c = tolower(c);
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
}

/* smb://[user@]server/share/path: decoded, '/' separators, no slash at
 * either end of the path ("" is the share's root). */
static int parse_url(const char *in, Url *u)
{
    char buf[2048], *s, *at, *sl;
    size_t k = 0, n;
    const char *p;

    memset(u, 0, sizeof *u);
    if (!hsmb_is_url(in))
        return -1;
    for (p = in + 6; *p && k + 1 < sizeof buf; p++) {
        char c = *p == '\\' ? '/' : *p;
        if (c == '%' && hexv(p[1]) >= 0 && hexv(p[2]) >= 0) {
            c = (char)(hexv(p[1]) * 16 + hexv(p[2]));
            p += 2;
        }
        buf[k++] = c;
    }
    buf[k] = 0;
    s = buf;
    at = strchr(buf, '@');
    sl = strchr(buf, '/');
    if (at && (!sl || at < sl)) {
        *at = 0;
        snprintf(u->user, sizeof u->user, "%s", buf);
        s = at + 1;
    }
    n = strcspn(s, "/");
    if (!n || n >= sizeof u->server)
        return -1;
    memcpy(u->server, s, n);
    s += n;
    while (*s == '/') s++;
    n = strcspn(s, "/");
    if (!n || n >= sizeof u->share)
        return -1;
    memcpy(u->share, s, n);
    s += n;
    while (*s == '/') s++;
    snprintf(u->path, sizeof u->path, "%s", s);
    n = strlen(u->path);
    while (n && u->path[n - 1] == '/')
        u->path[--n] = 0;
    return 0;
}

/* ----------------------------------------------------------- credentials */

static char s_cred_file[512];
static pthread_mutex_t s_cred_lock = PTHREAD_MUTEX_INITIALIZER;

void hsmb_set_credentials_file(const char *path)
{
    pthread_mutex_lock(&s_cred_lock);
    snprintf(s_cred_file, sizeof s_cred_file, "%s", path ? path : "");
    pthread_mutex_unlock(&s_cred_lock);
}

/* The login for `server` (and `user`, when the URL names one). */
static int creds_for(const char *server, const char *user, char *uout, size_t un,
                     char *pout, size_t pn)
{
    char line[1024], file[512];
    FILE *f;
    int found = 0;

    pthread_mutex_lock(&s_cred_lock);
    snprintf(file, sizeof file, "%s", s_cred_file);
    pthread_mutex_unlock(&s_cred_lock);
    if (!file[0] || !(f = fopen(file, "r")))
        return 0;
    while (!found && fgets(line, sizeof line, f)) {
        char *sv, *us, *pw, *save = NULL;
        size_t l;
        line[strcspn(line, "\r\n")] = 0;
        sv = strtok_r(line, " \t", &save);
        if (!sv || sv[0] == '#')
            continue;
        us = strtok_r(NULL, " \t", &save);
        pw = save;                          /* the rest: a password may hold spaces */
        if (!us || !pw)
            continue;
        while (*pw == ' ' || *pw == '\t') pw++;
        l = strlen(pw);
        while (l && (pw[l - 1] == ' ' || pw[l - 1] == '\t')) pw[--l] = 0;
        if (strcasecmp(sv, server) || (user[0] && strcmp(us, user)))
            continue;
        snprintf(uout, un, "%s", us);
        snprintf(pout, pn, "%s", pw);
        found = 1;
    }
    fclose(f);
    return found;
}

/* ------------------------------------------------------------ host names */

/* Skips a DNS name (labels or a compression pointer). 0 past the packet. */
static size_t dns_skip(const uint8_t *p, size_t n, size_t o)
{
    while (o < n) {
        uint8_t l = p[o];
        if (l == 0) return o + 1;
        if ((l & 0xC0) == 0xC0) return o + 2 <= n ? o + 2 : 0;
        o += 1 + l;
    }
    return 0;
}

/* An mDNS A lookup of name (".local"), answered to our own port (RFC 6762
 * section 6.7, the "legacy unicast" reply). */
static int mdns_lookup(const char *name, char *ip, size_t ipn)
{
    uint8_t q[512], r[1500];
    size_t k = 12;
    const char *p = name;
    struct sockaddr_in to;
    int s, tries, ok = 0;

    memset(q, 0, 12);
    q[5] = 1;                                       /* one question */
    while (*p) {
        size_t l = strcspn(p, ".");
        if (!l || l > 63 || k + l + 6 > sizeof q) return 0;
        q[k++] = (uint8_t)l;
        memcpy(q + k, p, l);
        k += l;
        p += l;
        if (*p == '.') p++;
    }
    q[k++] = 0;
    q[k++] = 0; q[k++] = 1;                         /* type A */
    q[k++] = 0; q[k++] = 1;                         /* class IN */

    if ((s = socket(AF_INET, SOCK_DGRAM, 0)) < 0)
        return 0;
    memset(&to, 0, sizeof to);
    to.sin_family = AF_INET;
    to.sin_port = htons(5353);
    to.sin_addr.s_addr = inet_addr("224.0.0.251");
    for (tries = 0; tries < 3 && !ok; tries++) {
        struct pollfd pf;
        if (sendto(s, q, k, 0, (struct sockaddr *)&to, sizeof to) < 0)
            break;
        pf.fd = s;
        pf.events = POLLIN;
        while (!ok && poll(&pf, 1, 700) > 0) {
            ssize_t n = recv(s, r, sizeof r, 0);
            size_t o = 12;
            unsigned qd, an, i;
            if (n < 12) break;
            qd = (unsigned)r[4] << 8 | r[5];
            an = (unsigned)r[6] << 8 | r[7];
            for (i = 0; i < qd && o; i++)
                o = (o = dns_skip(r, (size_t)n, o)) ? o + 4 : 0;
            for (i = 0; i < an && o && o < (size_t)n; i++) {
                unsigned type, rdlen;
                if (!(o = dns_skip(r, (size_t)n, o)) || o + 10 > (size_t)n) break;
                type = (unsigned)r[o] << 8 | r[o + 1];
                rdlen = (unsigned)r[o + 8] << 8 | r[o + 9];
                o += 10;
                if (o + rdlen > (size_t)n) break;
                if (type == 1 && rdlen == 4) {
                    snprintf(ip, ipn, "%u.%u.%u.%u", r[o], r[o + 1], r[o + 2], r[o + 3]);
                    ok = 1;
                    break;
                }
                o += rdlen;
            }
        }
    }
    close(s);
    return ok;
}

/* server[:port] as an address libsmb2 can connect to. */
static int resolve(const char *server, char *out, size_t n)
{
    char host[256], port[16] = "", ip[64];
    const char *c = strchr(server, ':');
    struct addrinfo hints, *ai = NULL;
    struct in_addr a;
    size_t hl = c ? (size_t)(c - server) : strlen(server);

    if (hl >= sizeof host)
        return 0;
    memcpy(host, server, hl);
    host[hl] = 0;
    if (c) snprintf(port, sizeof port, "%s", c);
    if (inet_pton(AF_INET, host, &a) == 1) {
        snprintf(out, n, "%s", server);
        return 1;
    }
    /* A .local name is mDNS's: asked first, since the resolver's DNS
     * lookup of one only times out (24 s on the PS4). */
    hl = strlen(host);
    if (hl > 6 && !strcasecmp(host + hl - 6, ".local") && mdns_lookup(host, ip, sizeof ip)) {
        fprintf(stderr, "[smb] %s is %s (mDNS)\n", host, ip);
        snprintf(out, n, "%s%s", ip, port);
        return 1;
    }
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, NULL, &hints, &ai) == 0 && ai) {
        inet_ntop(AF_INET, &((struct sockaddr_in *)ai->ai_addr)->sin_addr, ip, sizeof ip);
        freeaddrinfo(ai);
        snprintf(out, n, "%s%s", ip, port);
        return 1;
    }
    fprintf(stderr, "[smb] can't find the server %s\n", host);
    return 0;
}

/* RECOMP_SMB_TRACE (or the PS4 for now, where a connect hung): each step
 * of making a connection, with the time it took. */
#include <time.h>
static int smb_trace(void)
{
#if defined(__ORBIS__)
    return 1;
#else
    static int on = -1;
    if (on < 0) on = getenv("RECOMP_SMB_TRACE") != NULL;
    return on;
#endif
}

static long ms_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long)(ts.tv_sec * 1000 + ts.tv_nsec / 1000000);
}

#define SMB_STEP(...) do { if (smb_trace()) { fprintf(stderr, "[smb] %ld ms: ", ms_now()); \
    fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

/* ----------------------------------------------------------- connections */

/* One connection per login and share. libsmb2's calls aren't safe on one
 * context from two threads, so each is used under its lock. A failed call
 * drops the connection; `gen` tells files their handles went with it. */
typedef struct {
    char user[128], server[256], share[256];
    struct smb2_context *ctx;
    uint32_t maxread;
    unsigned gen;
    pthread_mutex_t lock;
} Conn;

#define MAX_CONN 8
static Conn s_conn[MAX_CONN];
static int s_nconn;
static pthread_mutex_t s_tab = PTHREAD_MUTEX_INITIALIZER;

static void conn_drop(Conn *c)
{
    if (c->ctx) {
        smb2_destroy_context(c->ctx);
        c->ctx = NULL;
    }
    c->gen++;
}

static int conn_up(Conn *c)
{
    char user[128] = "", pass[256] = "", addr[300];
    int r;

    if (c->ctx)
        return 0;
    if (!resolve(c->server, addr, sizeof addr))
        return -EHOSTUNREACH;
    if (!creds_for(c->server, c->user, user, sizeof user, pass, sizeof pass))
        snprintf(user, sizeof user, "%s", c->user);
    SMB_STEP("init context (login %s)", user[0] ? user : "guest");
    if (!(c->ctx = smb2_init_context()))
        return -ENOMEM;
    SMB_STEP("context made; connecting to %s share %s", addr, c->share);
    smb2_set_security_mode(c->ctx, SMB2_NEGOTIATE_SIGNING_ENABLED);
    smb2_set_timeout(c->ctx, 20);
    if (user[0]) smb2_set_user(c->ctx, user);
    if (pass[0]) smb2_set_password(c->ctx, pass);
    r = smb2_connect_share(c->ctx, addr, c->share, user[0] ? user : NULL);
    SMB_STEP("connect returned %d", r);
    if (r < 0) {
        fprintf(stderr, "[smb] can't connect to //%s/%s as %s: %s\n", c->server, c->share,
                user[0] ? user : "guest", smb2_get_error(c->ctx));
        conn_drop(c);
        return r;
    }
    c->maxread = smb2_get_max_read_size(c->ctx);
    if (!c->maxread || c->maxread > (1u << 20))
        c->maxread = c->maxread ? 1u << 20 : 65536;
    fprintf(stderr, "[smb] connected to //%s/%s (%s) as %s, reads up to %u KB\n", c->server,
            c->share, addr, user[0] ? user : "guest", c->maxread >> 10);
    return 0;
}

/* The connection for u, locked. NULL with errno when it can't be made. */
static Conn *conn_get(const Url *u)
{
    Conn *c = NULL;
    int i, r;

    pthread_mutex_lock(&s_tab);
    for (i = 0; i < s_nconn; i++)
        if (!strcasecmp(s_conn[i].server, u->server) && !strcasecmp(s_conn[i].share, u->share)
                && !strcmp(s_conn[i].user, u->user)) {
            c = &s_conn[i];
            break;
        }
    if (!c) {
        if (s_nconn == MAX_CONN) {
            pthread_mutex_unlock(&s_tab);
            errno = EMFILE;
            return NULL;
        }
        c = &s_conn[s_nconn++];
        memset(c, 0, sizeof *c);
        snprintf(c->user, sizeof c->user, "%s", u->user);
        snprintf(c->server, sizeof c->server, "%s", u->server);
        snprintf(c->share, sizeof c->share, "%s", u->share);
        pthread_mutex_init(&c->lock, NULL);
    }
    pthread_mutex_unlock(&s_tab);
    pthread_mutex_lock(&c->lock);
    if ((r = conn_up(c)) < 0) {
        pthread_mutex_unlock(&c->lock);
        errno = -r;
        return NULL;
    }
    return c;
}

/* ----------------------------------------------------------------- files */

struct HsmbFile {
    Conn *c;
    struct smb2fh *fh;
    unsigned gen;
    char path[1024];
    uint64_t size;
};

/* f's handle on its (locked, connected) connection, reopened after a drop. */
static int file_ready(HsmbFile *f)
{
    if (f->fh && f->gen == f->c->gen)
        return 0;
    f->fh = smb2_open(f->c->ctx, f->path, O_RDONLY);
    f->gen = f->c->gen;
    return f->fh ? 0 : -1;
}

HsmbFile *hsmb_open(const char *url)
{
    Url u;
    HsmbFile *f;
    struct smb2_stat_64 st;
    int tries;

    if (parse_url(url, &u) || !u.path[0]) {
        errno = EINVAL;
        return NULL;
    }
    if (!(f = calloc(1, sizeof *f))) {
        errno = ENOMEM;
        return NULL;
    }
    snprintf(f->path, sizeof f->path, "%s", u.path);
    for (tries = 0; tries < 2; tries++) {
        if (!(f->c = conn_get(&u)))
            break;
        if (file_ready(f) == 0 && smb2_fstat(f->c->ctx, f->fh, &st) == 0) {
            f->size = st.smb2_size;
            pthread_mutex_unlock(&f->c->lock);
            return f;
        }
        if (f->fh) {
            /* Opened, so the connection is fine: not a file. */
            smb2_close(f->c->ctx, f->fh);
            pthread_mutex_unlock(&f->c->lock);
            errno = EISDIR;
            free(f);
            return NULL;
        }
        fprintf(stderr, "[smb] open %s: %s\n", url, smb2_get_error(f->c->ctx));
        if (tries == 0 && !strstr(smb2_get_error(f->c->ctx), "STATUS_OBJECT"))
            conn_drop(f->c);              /* maybe a dead connection: once more */
        else
            tries = 2;
        pthread_mutex_unlock(&f->c->lock);
    }
    free(f);
    errno = ENOENT;
    return NULL;
}

uint64_t hsmb_size(const HsmbFile *f)
{
    return f ? f->size : 0;
}

/* Straight from the server, in pieces the server allows. */
static int64_t raw_read(HsmbFile *f, uint8_t *buf, size_t n, uint64_t off)
{
    size_t done = 0;
    int retried = 0;
    Url u;

    memset(&u, 0, sizeof u);
    snprintf(u.user, sizeof u.user, "%s", f->c->user);
    snprintf(u.server, sizeof u.server, "%s", f->c->server);
    snprintf(u.share, sizeof u.share, "%s", f->c->share);
    if (!conn_get(&u))
        return -1;
    while (done < n) {
        uint32_t chunk = n - done > f->c->maxread ? f->c->maxread : (uint32_t)(n - done);
        int r = file_ready(f) == 0
                ? smb2_pread(f->c->ctx, f->fh, buf + done, chunk, off + done) : -EIO;
        if (r > 0) {
            done += (size_t)r;
            continue;
        }
        if (r == 0)
            break;                                  /* end of file */
        if (retried) {
            pthread_mutex_unlock(&f->c->lock);
            errno = -r;
            return -1;
        }
        fprintf(stderr, "[smb] read %s at %llu: %s; reconnecting\n", f->path,
                (unsigned long long)(off + done), smb2_get_error(f->c->ctx));
        retried = 1;
        conn_drop(f->c);
        if (conn_up(f->c) < 0) {
            pthread_mutex_unlock(&f->c->lock);
            errno = EIO;
            return -1;
        }
    }
    pthread_mutex_unlock(&f->c->lock);
    return (int64_t)done;
}

/* A block cache in front of the server: disc images are read in small
 * scattered pieces, each a round trip. RECOMP_SMB_CACHE_MB (default 8). */
#define BLK ((size_t)256 << 10)
typedef struct {
    HsmbFile *f;
    uint64_t idx, used;
    size_t len;
    uint8_t *data;
} Block;
static Block *s_blk;
static int s_nblk = -1;
static uint64_t s_tick;
static pthread_mutex_t s_cache = PTHREAD_MUTEX_INITIALIZER;

static void cache_init(void)
{
    const char *e = getenv("RECOMP_SMB_CACHE_MB");
    int mb = e ? atoi(e) : 8;
    s_nblk = mb > 0 ? (int)(((size_t)mb << 20) / BLK) : 0;
    if (s_nblk && !(s_blk = calloc((size_t)s_nblk, sizeof *s_blk)))
        s_nblk = 0;
}

int64_t hsmb_pread(HsmbFile *f, void *buf, size_t n, uint64_t off)
{
    uint8_t *out = buf;
    size_t done = 0;

    if (!f) {
        errno = EBADF;
        return -1;
    }
    if (off >= f->size)
        return 0;
    if (n > f->size - off)
        n = (size_t)(f->size - off);
    pthread_mutex_lock(&s_cache);
    if (s_nblk < 0)
        cache_init();
    if (!s_nblk) {
        pthread_mutex_unlock(&s_cache);
        return raw_read(f, out, n, off);
    }
    while (done < n) {
        uint64_t pos = off + done, idx = pos / BLK;
        size_t in = (size_t)(pos - idx * BLK), take;
        Block *b = NULL, *lru = &s_blk[0];
        int i;
        for (i = 0; i < s_nblk; i++) {
            if (s_blk[i].f == f && s_blk[i].idx == idx && s_blk[i].data) {
                b = &s_blk[i];
                break;
            }
            if (s_blk[i].used < lru->used)
                lru = &s_blk[i];
        }
        if (!b) {
            int64_t got;
            b = lru;
            if (!b->data && !(b->data = malloc(BLK))) {
                pthread_mutex_unlock(&s_cache);
                errno = ENOMEM;
                return done ? (int64_t)done : -1;
            }
            b->f = NULL;
            got = raw_read(f, b->data, BLK, idx * BLK);
            if (got <= 0) {
                pthread_mutex_unlock(&s_cache);
                return done ? (int64_t)done : got;
            }
            b->f = f;
            b->idx = idx;
            b->len = (size_t)got;
        }
        b->used = ++s_tick;
        if (in >= b->len)
            break;
        take = b->len - in < n - done ? b->len - in : n - done;
        memcpy(out + done, b->data + in, take);
        done += take;
    }
    pthread_mutex_unlock(&s_cache);
    return (int64_t)done;
}

void hsmb_close(HsmbFile *f)
{
    int i;

    if (!f)
        return;
    pthread_mutex_lock(&s_cache);
    for (i = 0; i < s_nblk; i++)
        if (s_blk[i].f == f)
            s_blk[i].f = NULL;
    pthread_mutex_unlock(&s_cache);
    pthread_mutex_lock(&f->c->lock);
    if (f->fh && f->gen == f->c->gen && f->c->ctx)
        smb2_close(f->c->ctx, f->fh);
    pthread_mutex_unlock(&f->c->lock);
    free(f);
}

int hsmb_stat(const char *url, uint64_t *size, int *isdir, int64_t *mtime)
{
    Url u;
    Conn *c;
    struct smb2_stat_64 st;
    int r;

    if (parse_url(url, &u)) {
        errno = EINVAL;
        return -1;
    }
    if (!(c = conn_get(&u)))
        return -1;
    if (!u.path[0]) {                               /* the share itself */
        pthread_mutex_unlock(&c->lock);
        if (size) *size = 0;
        if (isdir) *isdir = 1;
        if (mtime) *mtime = 0;
        return 0;
    }
    r = smb2_stat(c->ctx, u.path, &st);
    pthread_mutex_unlock(&c->lock);
    if (r < 0) {
        errno = -r;
        return -1;
    }
    if (size) *size = st.smb2_size;
    if (isdir) *isdir = st.smb2_type == SMB2_TYPE_DIRECTORY;
    if (mtime) *mtime = (int64_t)st.smb2_mtime;
    return 0;
}

/* ----------------------------------------------------------- directories */

struct HsmbDir {
    Conn *c;
    struct smb2dir *d;
    unsigned gen;
};

HsmbDir *hsmb_opendir(const char *url)
{
    Url u;
    HsmbDir *d;

    if (parse_url(url, &u)) {
        errno = EINVAL;
        return NULL;
    }
    if (!(d = calloc(1, sizeof *d))) {
        errno = ENOMEM;
        return NULL;
    }
    if (!(d->c = conn_get(&u))) {
        free(d);
        return NULL;
    }
    d->d = smb2_opendir(d->c->ctx, u.path);
    d->gen = d->c->gen;
    if (!d->d)
        fprintf(stderr, "[smb] list %s: %s\n", url, smb2_get_error(d->c->ctx));
    pthread_mutex_unlock(&d->c->lock);
    if (!d->d) {
        free(d);
        errno = ENOENT;
        return NULL;
    }
    return d;
}

int hsmb_readdir(HsmbDir *d, char *name, size_t n, int *isdir)
{
    struct smb2dirent *e;
    int got = 0;

    if (!d)
        return 0;
    pthread_mutex_lock(&d->c->lock);
    while (d->gen == d->c->gen && d->c->ctx && (e = smb2_readdir(d->c->ctx, d->d))) {
        if (!strcmp(e->name, ".") || !strcmp(e->name, ".."))
            continue;
        snprintf(name, n, "%s", e->name);
        if (isdir) *isdir = e->st.smb2_type == SMB2_TYPE_DIRECTORY;
        got = 1;
        break;
    }
    pthread_mutex_unlock(&d->c->lock);
    return got;
}

void hsmb_closedir(HsmbDir *d)
{
    if (!d)
        return;
    pthread_mutex_lock(&d->c->lock);
    if (d->gen == d->c->gen && d->c->ctx)
        smb2_closedir(d->c->ctx, d->d);
    pthread_mutex_unlock(&d->c->lock);
    free(d);
}

#endif /* RECOMP_HAVE_SMB2 */
