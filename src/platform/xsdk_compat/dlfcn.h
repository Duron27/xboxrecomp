/* xsdk_compat: one static image, no dynamic loader. */
#ifndef XSDK_COMPAT_DLFCN_H
#define XSDK_COMPAT_DLFCN_H
typedef struct { const char *dli_fname; void *dli_fbase; const char *dli_sname; void *dli_saddr; } Dl_info;
static inline int dladdr(const void *a, Dl_info *i) { (void)a; (void)i; return 0; }
static inline void *dlsym(void *h, const char *s) { (void)h; (void)s; return 0; }
static inline void *dlopen(const char *f, int m) { (void)f; (void)m; return 0; }
#define RTLD_DEFAULT ((void *)0)
#define RTLD_NEXT ((void *)-1l)
#define RTLD_NOW 2
#define RTLD_LAZY 1
#endif
