/*
 * Byte order at the bridge boundary. The kernel's host functions (kernel_*.c,
 * shared with the native PC build) fill and read Xbox structures in host
 * order. Guest code wants them little-endian. On a little-endian host every
 * helper here is empty; on the Xbox 360 the bridge swaps a structure in place
 * after a host function filled it (or before one reads it, and back after),
 * driven by a layout string of field sizes: '1' byte (skipped), '2', '4',
 * '8'. Classes whose host code already writes explicit little-endian bytes
 * (the FATX volume answers in kernel_file.c) are left out on purpose.
 */
#ifndef XBOX_GUEST_SWAP_H
#define XBOX_GUEST_SWAP_H

#include <stdint.h>
#include <string.h>

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define XBOX_GUEST_SWAP 1

/* Swaps the fields of `layout` at p, as far as `len` bytes reach. Returns the
 * layout's size. Symmetric: the same call converts either way. */
static inline uint32_t xbox_swap_layout(void *p, const char *layout, uint32_t len)
{
    uint8_t *b = (uint8_t *)p;
    uint32_t off = 0;

    for (; *layout; layout++) {
        uint32_t n = (uint32_t)(*layout - '0');
        if (off + n > len)
            break;
        if (n == 2) { uint16_t v; memcpy(&v, b + off, 2); v = __builtin_bswap16(v); memcpy(b + off, &v, 2); }
        else if (n == 4) { uint32_t v; memcpy(&v, b + off, 4); v = __builtin_bswap32(v); memcpy(b + off, &v, 4); }
        else if (n == 8) { uint64_t v; memcpy(&v, b + off, 8); v = __builtin_bswap64(v); memcpy(b + off, &v, 8); }
        off += n;
    }
    return off;
}
#endif

/* NtQueryInformationFile / NtSetInformationFile classes the host code fills
 * as structures. NULL: nothing to swap (unknown class, or bytes already LE). */
static inline const char *xbox_file_info_layout(uint32_t cls)
{
    switch (cls) {
    case 4:  return "88884";     /* Basic: 4 times, attributes */
    case 5:  return "88411";     /* Standard: allocation, EOF, links, delete, dir */
    case 6:  return "8";         /* Internal: index number */
    case 7:  return "4";         /* Ea: size */
    case 13: return "1";         /* Disposition */
    case 14: return "8";         /* Position */
    case 16: return "4";         /* Mode */
    case 17: return "4";         /* Alignment */
    case 19: return "8";         /* Allocation */
    case 20: return "8";         /* EndOfFile */
    case 34: return "8888884";   /* NetworkOpen: 4 times, allocation, EOF, attributes */
    default: return NULL;
    }
}

/* NtQueryVolumeInformationFile: only Size is a host-filled structure. */
static inline const char *xbox_fs_info_layout(uint32_t cls)
{
    return cls == 3 ? "8844" : NULL;   /* total, available, sectors/unit, bytes/sector */
}

#ifdef XBOX_GUEST_SWAP
static inline void xbox_swap_file_info(void *p, uint32_t cls, uint32_t len)
{
    const char *l = p ? xbox_file_info_layout(cls) : NULL;
    if (l) xbox_swap_layout(p, l, len);
}
static inline void xbox_swap_fs_info(void *p, uint32_t cls, uint32_t len)
{
    const char *l = p ? xbox_fs_info_layout(cls) : NULL;
    if (l) xbox_swap_layout(p, l, len);
}
/* FileDirectoryInformation entries, host order to guest, following the chain
 * (NextEntryOffset is read before its entry is swapped). The name is CHAR. */
static inline void xbox_swap_dir_info(void *p, uint32_t len)
{
    uint8_t *b = (uint8_t *)p;
    uint32_t off = 0;

    while (b && off + 64 <= len) {
        uint32_t next;
        memcpy(&next, b + off, 4);
        xbox_swap_layout(b + off, "4488888844", len - off);
        if (!next) break;
        off += next;
    }
}
static inline void xbox_swap_u64(void *p) { if (p) xbox_swap_layout(p, "8", 8); }
static inline void xbox_swap_u32s(void *p, uint32_t n)
{ uint32_t i; for (i = 0; p && i < n; i++) xbox_swap_layout((uint8_t *)p + 4 * i, "4", 4); }
static inline void xbox_swap_u16s(void *p, uint32_t n)
{ uint32_t i; for (i = 0; p && i < n; i++) xbox_swap_layout((uint8_t *)p + 2 * i, "2", 2); }
#else
#define xbox_swap_u16s(p, n)             ((void)0)
#define xbox_swap_file_info(p, cls, len) ((void)0)
#define xbox_swap_fs_info(p, cls, len)   ((void)0)
#define xbox_swap_dir_info(p, len)       ((void)0)
#define xbox_swap_u64(p)                 ((void)0)
#define xbox_swap_u32s(p, n)             ((void)0)
#endif

#endif
