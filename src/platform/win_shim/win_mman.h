/*
 * win_mman.h - the anonymous-memory subset of <sys/mman.h> on Windows.
 *
 * The guest-address-table model (XBOX_GUEST_TABLE) takes its host blocks
 * with mmap(NULL, n, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0),
 * and that model is the one the Windows loader runs (xbeloader-interp). The
 * build force-includes this file on Windows table builds
 * (xboxrecomp/CMakeLists.txt), so those sources need no #ifdef of their own.
 * Anonymous mappings only: an fd-backed mmap fails.
 */
#ifndef XBOXRECOMP_WIN_MMAN_H
#define XBOXRECOMP_WIN_MMAN_H
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <stddef.h>

#ifndef PROT_NONE
#define PROT_NONE     0
#define PROT_READ     1
#define PROT_WRITE    2
#define PROT_EXEC     4
#define MAP_SHARED    0x01
#define MAP_PRIVATE   0x02
#define MAP_FIXED     0x10
#define MAP_ANONYMOUS 0x20
#define MAP_ANON      MAP_ANONYMOUS
#define MAP_NORESERVE 0
#define MAP_FAILED    ((void *)-1)

static __inline DWORD xbr_win_prot(int prot)
{
    if (prot & PROT_EXEC)
        return (prot & PROT_WRITE) ? PAGE_EXECUTE_READWRITE
             : (prot & PROT_READ) ? PAGE_EXECUTE_READ : PAGE_EXECUTE;
    if (prot & PROT_WRITE) return PAGE_READWRITE;
    if (prot & PROT_READ)  return PAGE_READONLY;
    return PAGE_NOACCESS;
}

static __inline void *mmap(void *addr, size_t len, int prot, int flags, int fd, long long off)
{
    void *p;
    (void)off;
    if (fd != -1 || !(flags & MAP_ANONYMOUS))
        return MAP_FAILED;
    p = VirtualAlloc((flags & MAP_FIXED) ? addr : NULL, len,
                     prot == PROT_NONE ? MEM_RESERVE : MEM_RESERVE | MEM_COMMIT,
                     xbr_win_prot(prot));
    return p ? p : MAP_FAILED;
}

static __inline int munmap(void *addr, size_t len)
{
    (void)len;
    return VirtualFree(addr, 0, MEM_RELEASE) ? 0 : -1;
}

static __inline int mprotect(void *addr, size_t len, int prot)
{
    DWORD old;
    if (prot != PROT_NONE && !VirtualAlloc(addr, len, MEM_COMMIT, xbr_win_prot(prot)))
        return -1;
    return VirtualProtect(addr, len, xbr_win_prot(prot), &old) ? 0 : -1;
}
#endif /* PROT_NONE */
#endif /* _WIN32 */
#endif
