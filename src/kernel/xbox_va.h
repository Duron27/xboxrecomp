#pragma once
/*
 * Guest address -> host pointer, for every runtime file that touches guest
 * memory. Two models:
 *
 *   offset (default; PC native and recompiled targets)
 *       Guest memory is one window at a fixed host offset, so host = va +
 *       g_xbox_mem_offset (0 for xbeloader's native layout). Exactly what the
 *       runtime always did.
 *
 *   table (XBOX_GUEST_TABLE; the Xbox 360, and the PC build that tests it)
 *       Host pointers are 32-bit there and nothing can be mapped at a chosen
 *       address, so the 4 GB guest space cannot be one window. It is split
 *       into 1 MB chunks, each with its own offset: RAM and its 0x80000000 /
 *       0xF0000000 mirrors all point at one host block, the device apertures
 *       at theirs. A buffer is contiguous on the host as long as it stays in
 *       one region, which is true of everything the hardware itself could
 *       address in one transfer.
 *
 * Never form `base + va` from a "memory base" pointer: that only works in the
 * offset model. Use xbox_va_ptr(va) for each address.
 */
#include <stddef.h>
#include <stdint.h>

#ifdef XBOX_GUEST_TABLE
#define XBOX_VA_CHUNK_SHIFT 20
#define XBOX_VA_CHUNKS      (1u << (32 - XBOX_VA_CHUNK_SHIFT))
extern ptrdiff_t g_xbox_va_off[XBOX_VA_CHUNKS];

static inline void *xbox_va_ptr(uint32_t va)
{
    return (void *)((uintptr_t)va + g_xbox_va_off[va >> XBOX_VA_CHUNK_SHIFT]);
}

/* Host pointer -> guest VA (the lowest alias: RAM below the mirrors). 0 when
 * p is not guest memory. */
uint32_t xbox_host_to_va(const void *p);

/* Map [va, va + size) (1 MB aligned) to host block `host`. */
void xbox_va_map(uint32_t va, uint32_t size, void *host);
#else
extern ptrdiff_t g_xbox_mem_offset;

static inline void *xbox_va_ptr(uint32_t va)
{
    return (void *)((uintptr_t)va + g_xbox_mem_offset);
}

static inline uint32_t xbox_host_to_va(const void *p)
{
    return (uint32_t)((uintptr_t)p - (uintptr_t)g_xbox_mem_offset);
}
#endif

/* Set by a CPU that translates guest code (the 360's JIT, xbox360/jit):
 * guest bytes written behind the guest's back (file reads), and guest
 * mappings that changed. NULL where nothing caches translations. */
extern void (*g_xbox_code_written)(uint32_t va, uint32_t len);
extern void (*g_xbox_mem_changed)(void);

/* Byte pointer at guest VA va (the common case). */
#define XBOX_VA8(va) ((uint8_t *)xbox_va_ptr((uint32_t)(va)))

/*
 * Guest words are little-endian. These read and write one at guest VA va in
 * any host byte order: on a little-endian host they are the plain volatile
 * load/store the runtime always did; on the Xbox 360 (big-endian) the swap
 * fuses with the access into lwbrx/stwbrx. Use them, not a cast of
 * xbox_va_ptr(), for every multi-byte guest value.
 */
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define XBOX_LE16(v) __builtin_bswap16(v)
#define XBOX_LE32(v) __builtin_bswap32(v)
#define XBOX_LE64(v) __builtin_bswap64(v)
#else
#define XBOX_LE16(v) (v)
#define XBOX_LE32(v) (v)
#define XBOX_LE64(v) (v)
#endif

static inline uint8_t xbox_rd8(uint32_t va)
{ return *(volatile const uint8_t *)xbox_va_ptr(va); }
static inline uint16_t xbox_rd16(uint32_t va)
{ return (uint16_t)XBOX_LE16(*(volatile const uint16_t *)xbox_va_ptr(va)); }
static inline uint32_t xbox_rd32(uint32_t va)
{ return (uint32_t)XBOX_LE32(*(volatile const uint32_t *)xbox_va_ptr(va)); }
static inline void xbox_wr8(uint32_t va, uint8_t v)
{ *(volatile uint8_t *)xbox_va_ptr(va) = v; }
static inline void xbox_wr16(uint32_t va, uint16_t v)
{ *(volatile uint16_t *)xbox_va_ptr(va) = (uint16_t)XBOX_LE16(v); }
static inline void xbox_wr32(uint32_t va, uint32_t v)
{ *(volatile uint32_t *)xbox_va_ptr(va) = (uint32_t)XBOX_LE32(v); }

/* The same for a host pointer into guest memory (a struct the runtime
 * already holds a pointer to). */
static inline uint16_t xbox_le16(const void *p)
{ return (uint16_t)XBOX_LE16(*(volatile const uint16_t *)p); }
static inline uint32_t xbox_le32(const void *p)
{ return (uint32_t)XBOX_LE32(*(volatile const uint32_t *)p); }
static inline void xbox_st_le16(void *p, uint16_t v)
{ *(volatile uint16_t *)p = (uint16_t)XBOX_LE16(v); }
static inline void xbox_st_le32(void *p, uint32_t v)
{ *(volatile uint32_t *)p = (uint32_t)XBOX_LE32(v); }

/* Atomic read-modify-write of a little-endian guest word through a host
 * pointer. Values in and out are host order. Full barriers, as the Win32
 * Interlocked* calls they replace. On a little-endian host each is one
 * __atomic builtin; on the 360 a compare-exchange loop over swapped words
 * (lwarx/stwcx. underneath). */
static inline uint32_t xbox_atomic_cas32(volatile void *p, uint32_t cmp, uint32_t xchg)
{
    uint32_t want = (uint32_t)XBOX_LE32(cmp);
    __atomic_compare_exchange_n((uint32_t *)p, &want, (uint32_t)XBOX_LE32(xchg), 0,
                                __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return (uint32_t)XBOX_LE32(want);          /* the old value either way */
}
static inline uint32_t xbox_atomic_xchg32(volatile void *p, uint32_t v)
{
    return (uint32_t)XBOX_LE32(__atomic_exchange_n((uint32_t *)p, (uint32_t)XBOX_LE32(v),
                                                   __ATOMIC_SEQ_CST));
}
/* Returns the old value. */
static inline uint32_t xbox_atomic_add32(volatile void *p, uint32_t add)
{
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    uint32_t old = __atomic_load_n((uint32_t *)p, __ATOMIC_RELAXED), nv;
    do {
        nv = (uint32_t)XBOX_LE32((uint32_t)XBOX_LE32(old) + add);
    } while (!__atomic_compare_exchange_n((uint32_t *)p, &old, nv, 0,
                                          __ATOMIC_SEQ_CST, __ATOMIC_RELAXED));
    return (uint32_t)XBOX_LE32(old);
#else
    return __atomic_fetch_add((uint32_t *)p, add, __ATOMIC_SEQ_CST);
#endif
}
/* AND/OR commute with the byte swap: swap the mask once. Return the old value. */
static inline uint32_t xbox_atomic_and32(volatile void *p, uint32_t m)
{ return (uint32_t)XBOX_LE32(__atomic_fetch_and((uint32_t *)p, (uint32_t)XBOX_LE32(m), __ATOMIC_SEQ_CST)); }
static inline uint32_t xbox_atomic_or32(volatile void *p, uint32_t m)
{ return (uint32_t)XBOX_LE32(__atomic_fetch_or((uint32_t *)p, (uint32_t)XBOX_LE32(m), __ATOMIC_SEQ_CST)); }
/* A little-endian float / signed 16-bit value at host pointer p. */
static inline float xbox_lef(const void *p)
{ union { uint32_t u; float f; } v; v.u = xbox_le32(p); return v.f; }
static inline int16_t xbox_les16(const void *p)
{ return (int16_t)xbox_le16(p); }
