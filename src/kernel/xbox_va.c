/* Guest address table (XBOX_GUEST_TABLE): see xbox_va.h. */
#include "xbox_va.h"

void (*g_xbox_code_written)(uint32_t va, uint32_t len);
void (*g_xbox_mem_changed)(void);

#ifdef XBOX_GUEST_TABLE
#include <stdio.h>

ptrdiff_t g_xbox_va_off[XBOX_VA_CHUNKS];
/* 1 for a chunk that is mapped; the interpreter's guest_ptr faults on 0. */
unsigned char g_xbox_va_mapped[XBOX_VA_CHUNKS];

/* The regions, for the reverse lookup (host -> guest). The first mapping of
 * a host block wins, so RAM resolves below its mirrors. */
#define MAX_REGIONS 32
static struct { uint32_t va, size; uintptr_t host; } s_regions[MAX_REGIONS];
static int s_nregions;

void xbox_va_map(uint32_t va, uint32_t size, void *host)
{
    uint32_t c, first = va >> XBOX_VA_CHUNK_SHIFT;
    uint32_t n = (size + (1u << XBOX_VA_CHUNK_SHIFT) - 1) >> XBOX_VA_CHUNK_SHIFT;

    if (va & ((1u << XBOX_VA_CHUNK_SHIFT) - 1))
        fprintf(stderr, "xbox_va_map: 0x%08X is not chunk aligned\n", va);
    for (c = first; c < first + n && c < XBOX_VA_CHUNKS; c++) {
        g_xbox_va_off[c] = (ptrdiff_t)((uintptr_t)host - (uintptr_t)va);
        g_xbox_va_mapped[c] = 1;
    }
    if (g_xbox_mem_changed)
        g_xbox_mem_changed();
    if (s_nregions < MAX_REGIONS) {
        s_regions[s_nregions].va = va;
        s_regions[s_nregions].size = size;
        s_regions[s_nregions].host = (uintptr_t)host;
        s_nregions++;
    }
}

uint32_t xbox_host_to_va(const void *p)
{
    uintptr_t h = (uintptr_t)p;
    int i;
    for (i = 0; i < s_nregions; i++)
        if (h - s_regions[i].host < s_regions[i].size)
            return s_regions[i].va + (uint32_t)(h - s_regions[i].host);
    return 0;
}
#endif
